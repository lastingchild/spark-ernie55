#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""GPU parity & microbenchmark verifier for Wave 3A SM121 mHC SP pipeline."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch


def _load_ops() -> None:
    so_path = os.environ.get(
        "SPARK_ERNIE_SM121_SO", "/opt/spark-ernie55/native/ernie55_sm121_ops.so"
    )
    assert Path(so_path).is_file(), f"Missing SM121 ops library: {so_path}"
    torch.ops.load_library(so_path)
    assert hasattr(torch.ops.ernie55_sm121, "prepare_mhc_fn_bf16x2")
    assert hasattr(torch.ops.ernie55_sm121, "mhc_sp_fused_post_pre_rmsnorm_fp8")


def _ref_mhc_post_pre_fp8(
    x: torch.Tensor,
    x1: torch.Tensor | None,
    x2: torch.Tensor | None,
    residual: torch.Tensor,
    post_prev: torch.Tensor,
    comb_prev: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    my_rows: int,
    out_w: int,
):
    """Exact reference using live TileLang mhc_prefill + mhc_kernels + Triton _quant_pack_fp8_dbo."""
    from vllm.models.ernie5_5.mhc import _get_l2_tiled_mhc_post_pre_exec
    from vllm.models.ernie5_5.nvidia.mhc_prefill import get_fn_bf16x2
    from vllm.models.ernie5_5.nvidia.sp_prefill import (
        _alloc_tma_scale,
        _quant_pack_fp8_dbo_kernel,
    )

    m = x.shape[0]
    h = 4096
    dev = x.device
    post_k, raw_pre, _, _ = _get_l2_tiled_mhc_post_pre_exec(
        dev.index or 0,
        h,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_eps,
        extra_pair=(x1 is not None),
    )
    fn_hi, fn_lo = get_fn_bf16x2(fn)
    r_out = torch.empty_like(residual)
    post_out = torch.empty((m, 4), dtype=torch.float32, device=dev)
    comb_out = torch.empty((m, 16), dtype=torch.float32, device=dev)
    layer_out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    gm = torch.empty((16, m, 24), dtype=torch.float32, device=dev)
    gs = torch.empty((16, m), dtype=torch.float32, device=dev)

    if x1 is not None and x2 is not None:
        post_k(
            x,
            x1,
            x2,
            residual.view(m, 4 * h),
            post_prev,
            comb_prev,
            fn_hi,
            fn_lo,
            r_out.view(m, 4 * h),
            gm,
            gs,
        )
    else:
        post_k(
            x,
            residual.view(m, 4 * h),
            post_prev,
            comb_prev,
            fn_hi,
            fn_lo,
            r_out.view(m, 4 * h),
            gm,
            gs,
        )
    raw_pre(
        gm,
        gs,
        hc_scale,
        hc_base,
        r_out,
        post_out,
        comb_out,
        layer_out,
        norm_weight,
        post_out,
        post_out,
        layer_out,
    )

    send_slot = torch.zeros((m, out_w * 4), dtype=torch.uint8, device=dev)
    q_mine = torch.empty((my_rows, h), dtype=torch.float8_e4m3fn, device=dev)
    s_mine = _alloc_tma_scale(my_rows, 8, dev)
    dummy_e = q_mine.view(torch.int32)
    _quant_pack_fp8_dbo_kernel[(m,)](
        layer_out,
        dummy_e,
        send_slot.data_ptr(),
        q_mine,
        s_mine,
        dummy_e,
        layer_out.stride(0),
        s_mine.stride(1),
        my_rows,
        0,
        H=h,
        S_COLS=8,
        E_W=0,
        OUT_W=out_w,
        HAS_EXTRA=False,
        FP8_MIN=-448.0,
        FP8_MAX=448.0,
        EPS=1e-10,
        num_warps=4,
    )
    return r_out, post_out, comb_out, layer_out, send_slot, q_mine, s_mine


def run_parity() -> None:
    from vllm.models.ernie5_5.nvidia.sp_prefill import _alloc_tma_scale

    dev = torch.device("cuda:0")
    torch.manual_seed(20261223)

    h = 4096
    rms_eps = 1e-6
    hc_pre_eps = 1e-6
    hc_sinkhorn_eps = 1e-6
    hc_post_mult_value = 2.0
    sinkhorn_repeat = 20
    norm_eps = 1e-6
    out_w = ((h // 4 + 8 + 3) // 4) * 4  # 1032

    fn = (torch.randn((24, 4 * h), dtype=torch.float32, device=dev) * 0.02).contiguous()
    fn_packed = torch.ops.ernie55_sm121.prepare_mhc_fn_bf16x2(fn)
    hc_scale = torch.tensor([0.12, 0.15, 0.08], dtype=torch.float32, device=dev)
    hc_base = (torch.randn((24,), dtype=torch.float32, device=dev) * 0.1).contiguous()
    norm_weight = (
        torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.25 + 1.0
    ).contiguous()
    p_scr = torch.empty((16, 384, 24), dtype=torch.float32, device=dev)
    s_scr = torch.empty((16, 384), dtype=torch.float32, device=dev)

    cases = [
        (1, False, False, 1, True),
        (17, True, True, 16, True),
        (32, False, True, 32, True),
        (384, True, True, 384, True),
        (385, False, True, 384, True),
        (513, True, True, 513, False),
        (1024, False, True, 1024, True),
        (4096, True, True, 4095, True),
    ]

    for m, use_extra, inplace, my_rows, emit_bf16 in cases:
        x = (torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
        x1 = (
            (torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
            if use_extra
            else None
        )
        x2 = (
            (torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
            if use_extra
            else None
        )
        residual = (
            torch.randn((m, 4, h), dtype=torch.bfloat16, device=dev) * 0.5
        ).contiguous()
        post_prev = torch.rand((m, 4), dtype=torch.float32, device=dev) * 2.0
        comb_prev = torch.softmax(
            torch.randn((m, 4, 4), dtype=torch.float32, device=dev), dim=-1
        ).contiguous()

        ref_r, ref_post, ref_comb, ref_layer, ref_slot, ref_qm, ref_sm = (
            _ref_mhc_post_pre_fp8(
                x,
                x1,
                x2,
                residual,
                post_prev,
                comb_prev,
                fn,
                hc_scale,
                hc_base,
                norm_weight,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                norm_eps,
                my_rows,
                out_w,
            )
        )

        r_in = residual.clone()
        r_out = r_in if inplace else torch.empty_like(r_in)
        post_out = torch.empty((m, 4), dtype=torch.float32, device=dev)
        comb_out = torch.empty((m, 16), dtype=torch.float32, device=dev)
        layer_out = torch.full((m, h), -77.0, dtype=torch.bfloat16, device=dev)
        send_slot = torch.zeros((m, out_w * 4), dtype=torch.uint8, device=dev)
        q_mine = torch.empty((my_rows, h), dtype=torch.float8_e4m3fn, device=dev)
        s_mine = _alloc_tma_scale(my_rows, 8, dev)

        torch.ops.ernie55_sm121.mhc_sp_fused_post_pre_rmsnorm_fp8(
            x,
            x1,
            x2,
            r_in,
            r_out,
            post_prev,
            comb_prev,
            fn_packed,
            hc_scale,
            hc_base,
            norm_weight,
            post_out,
            comb_out,
            layer_out,
            p_scr,
            s_scr,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_eps,
            int(send_slot.data_ptr()),
            q_mine,
            s_mine,
            my_rows,
            out_w,
            emit_bf16,
            384,
        )
        torch.cuda.synchronize()

        r_bit_diff = (r_out.view(torch.uint16) != ref_r.view(torch.uint16)).sum().item()
        post_max = (post_out - ref_post).abs().max().item()
        comb_max = (comb_out - ref_comb).abs().max().item()
        if emit_bf16:
            lf = layer_out.float()
            rf = ref_layer.float()
            layer_diff = (lf - rf).abs()
            layer_max = layer_diff.max().item()
            layer_mean = layer_diff.mean().item()
            # Exact BF16 1-ULP upper bound (up to 2^-7 * next_pow2 <= 0.016 * |ref|)
            ulp_bound = torch.clamp(rf.abs() * 0.016, min=1e-4)
            layer_gt_1ulp = int((layer_diff > ulp_bound).sum().item())
            layer_bit_diff = int(
                (layer_out.view(torch.uint16) != ref_layer.view(torch.uint16)).sum().item()
            )
        else:
            layer_max = 0.0
            layer_mean = 0.0
            layer_gt_1ulp = 0
            layer_bit_diff = 0
        # Compare valid q (first 4096 B) + s (next 32 B) per row
        slot_q_diff = int((send_slot[:, :h] != ref_slot[:, :h]).sum().item())
        slot_s_diff = int((send_slot[:, h : h + 32] != ref_slot[:, h : h + 32]).sum().item())
        qm_diff = int((q_mine.view(torch.uint8) != ref_qm.view(torch.uint8)).sum().item())
        sm_diff = int((s_mine != ref_sm).sum().item())

        print(
            f"[M={m:4d} extra={int(use_extra)} inplace={int(inplace)} my={my_rows:4d} bf16={int(emit_bf16)}] "
            f"R_bit={r_bit_diff} post={post_max:.2e} comb={comb_max:.2e} "
            f"layer_gt1ulp={layer_gt_1ulp} (bit_diff={layer_bit_diff}/{m*h}, mae={layer_mean:.2e}) "
            f"slot_q={slot_q_diff} slot_s={slot_s_diff} qm={qm_diff} sm={sm_diff}",
            flush=True,
        )
        assert r_bit_diff == 0, f"R_out bit mismatch: {r_bit_diff}"
        assert post_max < 2e-5, f"post_out max diff too large: {post_max}"
        assert comb_max < 2e-5, f"comb_out max diff too large: {comb_max}"
        assert layer_gt_1ulp == 0 and layer_mean < 1e-5, (
            f"layer_out diff too large: gt1ulp={layer_gt_1ulp} max={layer_max} mae={layer_mean}"
        )
        assert slot_s_diff == 0, f"send_slot scale diff: {slot_s_diff}"
        assert sm_diff == 0, f"s_mine scale diff: {sm_diff}"
        assert slot_q_diff <= max(16, int(m * h * 1e-4)), f"slot_q_diff too high: {slot_q_diff}"
        assert qm_diff <= max(16, int(my_rows * h * 1e-4)), f"qm_diff too high: {qm_diff}"

    # Microbenchmark at M=8448 (16K SP chunk per rank)
    m = 8448
    x = (torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
    x1 = (torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    x2 = (torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    residual = (
        torch.randn((m, 4, h), dtype=torch.bfloat16, device=dev) * 0.5
    ).contiguous()
    post_prev = torch.rand((m, 4), dtype=torch.float32, device=dev) * 2.0
    comb_prev = torch.softmax(
        torch.randn((m, 4, 4), dtype=torch.float32, device=dev), dim=-1
    ).contiguous()
    post_out = torch.empty((m, 4), dtype=torch.float32, device=dev)
    comb_out = torch.empty((m, 16), dtype=torch.float32, device=dev)
    layer_out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    send_slot = torch.empty((m, out_w * 4), dtype=torch.uint8, device=dev)
    q_mine = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=dev)
    s_mine = _alloc_tma_scale(m, 8, dev)

    from vllm.models.ernie5_5.mhc import mhc_fused_post_pre_tilelang
    from vllm.models.ernie5_5.nvidia.sp_prefill import _quant_pack_fp8_dbo_kernel

    def run_tl():
        os.environ["SPARK_ERNIE_SM121_MHC_SP"] = "0"
        _, _, _, lo = mhc_fused_post_pre_tilelang(
            x,
            residual,
            post_prev,
            comb_prev,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            extra_pair=(x1, x2),
            allow_inplace=True,
        )
        dummy_e = q_mine.view(torch.int32)
        _quant_pack_fp8_dbo_kernel[(m,)](
            lo,
            dummy_e,
            send_slot.data_ptr(),
            q_mine,
            s_mine,
            dummy_e,
            lo.stride(0),
            s_mine.stride(1),
            m,
            0,
            H=h,
            S_COLS=8,
            E_W=0,
            OUT_W=out_w,
            HAS_EXTRA=False,
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            EPS=1e-10,
            num_warps=4,
        )

    def run_w3a():
        torch.ops.ernie55_sm121.mhc_sp_fused_post_pre_rmsnorm_fp8(
            x,
            x1,
            x2,
            residual,
            residual,
            post_prev,
            comb_prev,
            fn_packed,
            hc_scale,
            hc_base,
            norm_weight,
            post_out,
            comb_out,
            layer_out,
            p_scr,
            s_scr,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_eps,
            int(send_slot.data_ptr()),
            q_mine,
            s_mine,
            m,
            out_w,
            True,
            384,
        )

    # Warmup
    for _ in range(3):
        run_tl()
        run_w3a()
    torch.cuda.synchronize()

    iters = 15
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        run_tl()
    ev1.record()
    torch.cuda.synchronize()
    tl_ms = ev0.elapsed_time(ev1) / iters

    ev0.record()
    for _ in range(iters):
        run_w3a()
    ev1.record()
    torch.cuda.synchronize()
    w3a_ms = ev0.elapsed_time(ev1) / iters

    print(
        f"BENCH [M=8448, extra_pair=1, fuse_dbo=1]: TileLang+Triton={tl_ms:.3f} ms | "
        f"Wave3A SM121={w3a_ms:.3f} ms | speedup={tl_ms / w3a_ms:.2f}x | "
        f"85x chunk saving={(tl_ms - w3a_ms) * 85:.1f} ms/chunk",
        flush=True,
    )
    print("PASS: Wave 3A mHC SP GPU parity & microbenchmark succeeded")


if __name__ == "__main__":
    _load_ops()
    run_parity()
