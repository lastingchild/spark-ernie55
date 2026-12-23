# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime loader for AOT-compiled SM121 zero-spill ERNIE 5.5 native CUDA ops."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

_LOADED: Optional[bool] = None
_ENABLED = os.environ.get("SPARK_ERNIE_SM121_OPS", "1").strip() != "0"
_OP_CACHE: dict[str, bool] = {}

EXPECTED_SM121_OPS: tuple[str, ...] = (
    "split_sigmoid_sum",
    "topk10_routing",
    "fused_split_sigmoid_topk10_routing",
    "mxfp4_markov_greedy_pairs",
    "inv_rope_mxfp8_cast",
    "gated_mxfp8_cast",
    "situ_mxfp8_cast",
    "rmsnorm_mxfp8_cast",
    "vocab_embed_masked_bf16",
    "rmsnorm_fp8_quant_deepgemm",
    "situ_mul_fp8_quant_deepgemm",
    "mhc_post_mean_bf16",
    "roce_stage_v4",
    "roce_copy_sys_to_gpu_v4",
    "roce_add_sys_bf16_v4",
    "prepare_mhc_fn_bf16x2",
    "mhc_sp_fused_post_pre_rmsnorm_fp8",
    "vha_tp2_fp8_inv_rope_quant_noz",
    "sigmoid_mul_fp8_quant_deepgemm",
    "sp_unpack_peer_fp8_dbo",
    "dsa_sparse_mla_extend_bf16",
    "build_moe_w2_window_tiles",
)


def ensure_sm121_ops_loaded() -> bool:
    """Load `/opt/spark-ernie55/native/ernie55_sm121_ops.so` once if present."""
    global _LOADED
    if _LOADED is not None:
        return _LOADED
    if not _ENABLED:
        _LOADED = False
        return False
    if hasattr(torch.ops, "ernie55_sm121") and hasattr(
        torch.ops.ernie55_sm121, "fused_split_sigmoid_topk10_routing"
    ):
        _LOADED = True
        return True

    candidates = []
    env_so = os.environ.get("SPARK_ERNIE_SM121_SO", "").strip()
    if env_so:
        candidates.append(Path(env_so))
    native_dir = os.environ.get("VLLM_NATIVE_CACHE_DIR", "/opt/spark-ernie55/native")
    candidates.append(Path(native_dir) / "ernie55_sm121_ops.so")
    candidates.append(Path("/opt/spark-ernie55/native/ernie55_sm121_ops.so"))

    for so_path in candidates:
        if so_path.is_file():
            try:
                torch.ops.load_library(str(so_path))
                _LOADED = hasattr(torch.ops, "ernie55_sm121")
                return _LOADED
            except OSError:
                continue
    _LOADED = False
    return False


def has_sm121_op(op_name: str) -> bool:
    """Return True when `torch.ops.ernie55_sm121.<op_name>` is loaded and enabled."""
    cached = _OP_CACHE.get(op_name)
    if cached is not None:
        return cached
    ok = ensure_sm121_ops_loaded() and hasattr(torch.ops.ernie55_sm121, op_name)
    _OP_CACHE[op_name] = ok
    return ok
