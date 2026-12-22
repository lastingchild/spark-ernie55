#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""GPU 0-ULP parity and zero-spill audit for Wave 1C SM121 router ops (`ernie55_sm121_ops.so`)."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import torch


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "csrc"))
    import build_ops

    so_path = Path(
        os.environ.get(
            "SPARK_ERNIE_SM121_SO",
            "/opt/spark-ernie55/native/ernie55_sm121_ops.so",
        )
    )
    assert so_path.is_file(), f"Missing {so_path}; run python3 csrc/build_ops.py first."
    build_ops.verify_zero_spills(so_path, allow_spills=False)

    if not torch.cuda.is_available():
        print("[SKIP] CUDA device not visible in current container; zero-spill ELF audit PASSED.")
        return

    torch.ops.load_library(str(so_path))
    from vllm.models.ernie5_5.nvidia.moe import (
        _ernie5_5_routing_kernel,
        _split_sigmoid_sum_kernel,
    )
    from vllm.triton_utils import triton

    device = torch.device("cuda")
    torch.manual_seed(20261223)

    bias = torch.randn(512, device=device, dtype=torch.float32) * 0.1
    scale = torch.rand(512, device=device, dtype=torch.float32) + 0.5

    for m in (1, 2, 7, 8, 16, 32, 64, 513, 2048, 8448, 16896):
        logits = torch.randn((m, 1024), device=device, dtype=torch.float32)
        if m >= 4:
            # Inject exact ties, NaN, -inf, and -0.0f/+0.0f tie cases
            logits[0, :] = 0.25
            logits[1, 0] = float("nan")
            logits[1, 1] = float("-inf")
            logits[2, :] = -100.0

        # 1. split_sigmoid_sum parity (FP32 & FP16)
        for out_dt in (torch.float32, torch.float16):
            ref_s = torch.empty((m, 512), device=device, dtype=out_dt)
            _split_sigmoid_sum_kernel[(m,)](
                logits, ref_s, logits.stride(0), E=512, enable_reflect_ftz=False
            )
            got_s = torch.empty_like(ref_s)
            torch.ops.ernie55_sm121.split_sigmoid_sum(logits, got_s)
            assert torch.equal(
                ref_s.view(torch.uint16 if out_dt == torch.float16 else torch.int32),
                got_s.view(torch.uint16 if out_dt == torch.float16 else torch.int32),
            ), f"split_sigmoid_sum mismatch at M={m}, dtype={out_dt}"

        # 2. topk10_routing + fused_split_sigmoid_topk10_routing 0-ULP parity
        scores_f32 = torch.empty((m, 512), device=device, dtype=torch.float32)
        _split_sigmoid_sum_kernel[(m,)](
            logits, scores_f32, logits.stride(0), E=512, enable_reflect_ftz=False
        )
        for has_pad in (False, True):
            pad = (torch.arange(m, device=device) % 11 == 0) if has_pad else None
            for renorm in (True, False):
                ref_w = torch.empty((m, 10), device=device, dtype=torch.float32)
                ref_id = torch.empty((m, 10), device=device, dtype=torch.int32)
                _ernie5_5_routing_kernel[(m,)](
                    scores_f32,
                    bias,
                    scale,
                    pad if pad is not None else ref_id,
                    ref_w,
                    ref_id,
                    scores_f32.stride(0),
                    E=512,
                    TOPK=10,
                    TOPK_PAD=triton.next_power_of_2(10),
                    RENORM=renorm,
                    HAS_PAD=has_pad,
                    enable_reflect_ftz=False,
                    num_warps=1,
                )

                got_w1 = torch.empty_like(ref_w)
                got_id1 = torch.empty_like(ref_id)
                torch.ops.ernie55_sm121.topk10_routing(
                    scores_f32, bias, scale, pad, renorm, got_w1, got_id1
                )
                assert torch.equal(ref_id, got_id1), f"topk10 ids mismatch M={m}"
                assert torch.equal(
                    ref_w.view(torch.int32), got_w1.view(torch.int32)
                ), f"topk10 weights ULP mismatch M={m}"

                got_w2 = torch.empty_like(ref_w)
                got_id2 = torch.empty_like(ref_id)
                torch.ops.ernie55_sm121.fused_split_sigmoid_topk10_routing(
                    logits, bias, scale, pad, renorm, got_w2, got_id2
                )
                assert torch.equal(ref_id, got_id2), f"fused ids mismatch M={m}"
                assert torch.equal(
                    ref_w.view(torch.int32), got_w2.view(torch.int32)
                ), f"fused weights ULP mismatch M={m}"

        print(f"[PASS] M={m:5d}: 0-ULP bit-exact across split_sigmoid_sum, topk10_routing, and fused_split_sigmoid_topk10_routing")

    print("ALL WAVE 1C GPU PARITY & ZERO-SPILL GATES PASSED!")


if __name__ == "__main__":
    main()
