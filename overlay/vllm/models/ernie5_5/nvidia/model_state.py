# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker ModelState for ERNIE 5.5: adds per-request GLP row marking."""

import torch
import torch.nn as nn

from vllm import weightless
from vllm.config import VllmConfig
from vllm.models.ernie5_5.nvidia.model import Ernie5_5Model
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState


class Ernie5_5ModelState(DefaultModelState):
    """DefaultModelState plus GPU row marking when GLP steering is active.

    Intentionally does NOT override ``prepare_attn`` so ``cudagraph_utils``
    keeps full compact CUDA-graph capture eligibility unchanged.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.steering = next(
            (
                module.glp
                for module in model.modules()
                if isinstance(module, Ernie5_5Model) and module.glp is not None
            ),
            None,
        )
        self.steered_requests: UvaBackedTensor | None = None
        self._steered_req_ids: set[str] = set()
        self._steering_rows_dirty_len: int = 0
        if self.steering is not None:
            self.steered_requests = UvaBackedTensor(self.max_num_reqs, torch.int32)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if self.steered_requests is not None:
            steered = weightless.is_marked(new_req_data.sampling_params)
            self.steered_requests.np[req_index] = int(steered)
            if steered:
                self._steered_req_ids.add(new_req_data.req_id)
            else:
                self._steered_req_ids.discard(new_req_data.req_id)

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self._steered_req_ids.discard(req_id)

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self.steering is not None:
            num_reqs = input_batch.num_reqs
            num_tokens_padded = input_batch.num_tokens_after_padding
            if self._steered_req_ids:
                has_steered = any(
                    req_id in self._steered_req_ids for req_id in input_batch.req_ids
                )
            else:
                idx_np = getattr(input_batch, "idx_mapping_np", None)
                has_steered = bool(
                    idx_np is not None
                    and self.steered_requests is not None
                    and self.steered_requests.np[idx_np[:num_reqs]].any()
                )
            self.steering.step_active = has_steered
            if has_steered and self.steered_requests is not None:
                from vllm.models.ernie5_5.tilelang_glp import mark_rows

                mark_rows(
                    self.steering.step_rows(num_tokens_padded),
                    input_batch.idx_mapping[:num_reqs],
                    input_batch.query_start_loc[: num_reqs + 1],
                    self.steered_requests.copy_to_uva(),
                )
                self._steering_rows_dirty_len = max(
                    self._steering_rows_dirty_len,
                    num_tokens_padded,
                )
            elif self._steering_rows_dirty_len > 0:
                self.steering.rows[: self._steering_rows_dirty_len].zero_()
                self._steering_rows_dirty_len = 0
        return model_inputs
