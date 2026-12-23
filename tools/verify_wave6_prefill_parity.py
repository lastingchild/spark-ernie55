#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Standalone GPU 0-ULP parity, register-spill, and microbenchmark suite for:
  1. TileLang v0.1.16 packed-FP4 SMEM TMA W1/W3 (moe_ws_gate_up_fused_2bit)
     + L2-resident ticket-combine W2 (moe_w2_l2_ticket_2bit)
  2. HCA SP Full-Heads 64-head local BF16 kernel (_hca_bf16_local_64h_kernel)
     + 64-head local VHA/inv-RoPE/FP8 quant (_vha_local64_fp8_inv_rope_quant_kernel)
"""

from __future__ import annotations

import os
import sys
import time

import torch


def _bench_ms(fn, warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        s_ev[i].record()
        fn()
        e_ev[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(s_ev, e_ev))
    return times[len(times) // 2]


def _make_routing(rows: int, num_experts: int, topk: int, dev: torch.device, pad_tail: int = 0):
    scores = torch.randn((rows, num_experts), dtype=torch.float32, device=dev)
    vals, ids = torch.topk(scores, topk, dim=-1, sorted=False)
    weights = vals.sigmoid()
    weights = (weights / weights.sum(dim=-1, keepdim=True)).contiguous()
    ids = ids.to(torch.int32).contiguous()
    if pad_tail > 0:
        ids[-pad_tail:] = -1
        weights[-pad_tail:] = 0.0
    # Sort per-row ascending by expert id for 0-ULP reference against rank_by_expert
    order = torch.argsort(
        torch.where(ids >= 0, ids, torch.full_like(ids, num_experts + 1)), dim=-1
    )
    ids_asc = ids.gather(1, order).contiguous()
    weights_asc = weights.gather(1, order).contiguous()
    return ids, weights, ids_asc, weights_asc


def verify_moe_packed_fp4_and_l2_ticket() -> None:
    os.environ["VLLM_TILELANG_DEV_UNFREEZE"] = "1"
    from vllm.models.deepseek_v4_1.tilelang import moe, prepare
    from vllm.models.deepseek_v4_1.tilelang.linear import cast_mxfp8

    dev = torch.device("cuda:0")
    torch.manual_seed(20261223)

    E, topk, H, I = 512, 10, 2048, 1024
    print(f"[Track 1] Preparing ERNIE-5.5 TP=2 MoE plans (E={E}, topk={topk}, H={H}, I={I})...")

    common_kw = dict(
        activation="situ",
        situ_beta=4.0,
        situ_linear_beta=25.0,
        prefill_swizzle_panel=8,
        prefill_gate_up_threads=256,
        num_stages=3,
        down_num_stages=3,
        decode_num_stages=2,
        decode_down_num_stages=2,
        fuse_decode_swiglu=True,
        out_dtype=torch.bfloat16,
        idx_dtypes=(torch.int32,),
        max_rows=16896,
    )

    plan_ref = moe.MoeExpertsV41Plan(
        E, topk, H, I, prefill_block_M=96,
        use_packed_fp4_prefill=False, use_l2_ticket_w2=False, **common_kw
    )
    plan_ws_only = moe.MoeExpertsV41Plan(
        E, topk, H, I, prefill_block_M=96,
        use_packed_fp4_prefill=True, use_l2_ticket_w2=False, **common_kw
    )
    plan_full_96 = moe.MoeExpertsV41Plan(
        E, topk, H, I, prefill_block_M=96,
        use_packed_fp4_prefill=True, use_l2_ticket_w2=True, **common_kw
    )

    t0 = time.perf_counter()
    for p in (plan_ref, plan_ws_only, plan_full_96):
        p.declare_kernels()
    if hasattr(prepare, "prepare_declared") and not hasattr(plan_full_96, "prefill_gate_up"):
        prepare.prepare_declared()
        prepare.bind_declared()
    print(f"[Track 1] Compiled & bound all MoE TileLang kernels in {time.perf_counter() - t0:.2f}s")

    # Workspace monotonicity & savings check
    probe_rows = [1, 16, 64, 512, 1024, 1638, 1639, 2048, 4096, 8192, 16384, 16896]
    prev_b = 0
    for r in probe_rows:
        cur_b = moe.workspace_bytes(plan_full_96.workspace_specs(r, torch.int32))
        assert cur_b >= prev_b, f"Non-monotonic workspace at rows={r}: {cur_b} < {prev_b}"
        prev_b = cur_b
    ref_max_b = moe.workspace_bytes(plan_ref.workspace_specs(16896, torch.int32))
    new_max_b = moe.workspace_bytes(plan_full_96.workspace_specs(16896, torch.int32))
    print(
        f"[Track 1] Workspace @ 16896: ref={ref_max_b / (1 << 20):.1f} MiB -> "
        f"new(M=96)={new_max_b / (1 << 20):.1f} MiB (saved {(ref_max_b - new_max_b) / (1 << 20):.1f} MiB, monotonicity PASS)"
    )

    # Test BOTH 100%-narrow (delta <= 3, as in real ERNIE-5.5) AND mixed narrow+wide (delta up to 9)
    for mode in ("all_narrow_2bit", "mixed_2bit_and_4bit"):
        w13_raw = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
        w2_raw = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
        s13_base = torch.randint(118, 126, (E, 2 * I, 1), dtype=torch.uint8, device=dev)
        s2_base = torch.randint(118, 126, (E, H, 1), dtype=torch.uint8, device=dev)
        d13 = torch.randint(0, 4, (E, 2 * I, H // 32), dtype=torch.uint8, device=dev)
        d2 = torch.randint(0, 4, (E, H, I // 32), dtype=torch.uint8, device=dev)
        if mode == "mixed_2bit_and_4bit":
            d13[::7] = torch.randint(0, 10, d13[::7].shape, dtype=torch.uint8, device=dev)
            d2[::5] = torch.randint(0, 10, d2[::5].shape, dtype=torch.uint8, device=dev)
        s13_raw = (s13_base + d13).contiguous()
        s2_raw = (s2_base + d2).contiguous()

        weights = plan_full_96.prepare_weights(w13_raw, s13_raw, w2_raw, s2_raw)
        del w13_raw, w2_raw, s13_raw, s2_raw

        test_cases = [
            (1639, 0, False),
            (2048, 5, True),
            (4096, 0, False),
        ]
        for rows, pad_tail, with_shared in test_cases:
            x_bf16 = torch.randn((rows, H), dtype=torch.bfloat16, device=dev)
            x_mx = cast_mxfp8(x_bf16)
            ids, wts, ids_asc, wts_asc = _make_routing(rows, E, topk, dev, pad_tail=pad_tail)
            sh = torch.randn((rows, H), dtype=torch.bfloat16, device=dev) if with_shared else None

            out_ref_raw = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)
            out_ws = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)
            out_ref_asc = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)
            out_96 = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)

            plan_ref.run(x_mx, ids, wts, weights, out_ref_raw, shared=sh)
            plan_ws_only.run(x_mx, ids, wts, weights, out_ws, shared=sh)
            diff_ws = (out_ref_raw.view(torch.uint16) != out_ws.view(torch.uint16)).sum().item()
            assert diff_ws == 0, f"[{mode} rows={rows}] WS gate_up mismatch: {diff_ws} elements!"

            plan_ref.run(x_mx, ids_asc, wts_asc, weights, out_ref_asc, shared=sh)
            plan_full_96.run(x_mx, ids, wts, weights, out_96, shared=sh)

            valid = rows - pad_tail
            diff_96 = (
                out_ref_asc[:valid].view(torch.uint16) != out_96[:valid].view(torch.uint16)
            ).sum().item()
            assert diff_96 == 0, f"[{mode} rows={rows}] Full M=96 mismatch: {diff_96} elements!"
            print(
                f"  PASS [{mode}] rows={rows} pad={pad_tail} shared={with_shared}: "
                f"ws_diff=0/ULP, full96_diff=0/ULP"
            )

        if mode == "all_narrow_2bit":
            print("\n[Track 1] Microbenchmarking ERNIE-5.5 TP=2 single MoE layer (4K / 8K / 16K):")
            ws_ref = torch.empty(ref_max_b, dtype=torch.uint8, device=dev)
            ws_96 = torch.empty(new_max_b, dtype=torch.uint8, device=dev)
            for rows in (4096, 8192, 16384):
                x_bf16 = torch.randn((rows, H), dtype=torch.bfloat16, device=dev)
                x_mx = cast_mxfp8(x_bf16)
                ids, wts, _, _ = _make_routing(rows, E, topk, dev)
                out_b = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
                # Total routed MoE GEMM FLOPs = 2 * rows * topk * (2*I*H + H*I) = 6 * rows * topk * H * I
                flops = 6.0 * rows * topk * H * I

                ms_ref = _bench_ms(lambda: plan_ref.run(x_mx, ids, wts, weights, out_b, workspace=ws_ref))
                ms_ws = _bench_ms(lambda: plan_ws_only.run(x_mx, ids, wts, weights, out_b, workspace=ws_ref))
                ms_96 = _bench_ms(lambda: plan_full_96.run(x_mx, ids, wts, weights, out_b, workspace=ws_96))
                print(
                    f"  M={rows:5d} | ref={ms_ref:6.3f} ms ({flops / (ms_ref * 1e9):5.1f} TF/s, 42L={42*ms_ref:6.1f} ms) "
                    f"| ws_only={ms_ws:6.3f} ms (42L={42*ms_ws:6.1f} ms) "
                    f"| full_M96={ms_96:6.3f} ms ({flops / (ms_96 * 1e9):5.1f} TF/s, 42L={42*ms_96:6.1f} ms, {ms_ref/ms_96:.2f}x)"
                )
            del ws_ref, ws_96
        del weights
        torch.cuda.empty_cache()


def verify_hca_sp_full_heads_kernels() -> None:
    os.environ["VLLM_TILELANG_DEV_UNFREEZE"] = "1"
    import triton
    from vllm.utils.deep_gemm import get_tma_aligned_size
    from vllm.models.ernie5_5.nvidia.attention import (
        _vha_inv_rope_quant_kernel,
        _vha_local64_fp8_inv_rope_quant_kernel,
    )
    from vllm.models.ernie5_5.nvidia.hca_sm120 import (
        hca_fused_qnorm_local_64h_bf16,
        hca_fused_qnorm_vha_send_bf16,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(20261224)

    rows = 512
    n_swa_flat = 1024
    n_comp_flat = 64
    q_raw = torch.randn((rows, 64, 512), dtype=torch.bfloat16, device=dev)
    pos = torch.arange(rows, dtype=torch.int64, device=dev)
    cos_sin = torch.randn((2048, 64), dtype=torch.float32, device=dev)
    swa_bf16 = torch.randn((n_swa_flat, 512), dtype=torch.bfloat16, device=dev)
    comp_bf16 = torch.randn((n_comp_flat, 512), dtype=torch.bfloat16, device=dev)
    swa_start = torch.zeros((rows,), dtype=torch.int32, device=dev)
    swa_lens = torch.arange(1, rows + 1, dtype=torch.int32, device=dev)
    comp_start = torch.zeros((rows,), dtype=torch.int32, device=dev)
    comp_lens = (pos.to(torch.int32) + 1) // 128
    sinks = torch.randn((64,), dtype=torch.float32, device=dev)
    u_t_0 = torch.randn((16, 32), dtype=torch.bfloat16, device=dev)
    u_t_1 = torch.randn((16, 32), dtype=torch.bfloat16, device=dev)
    send_dummy = torch.empty((rows * 16 * 528,), dtype=torch.uint8, device=dev)

    o_ref = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device=dev)
    o_ref_0 = torch.empty((rows, 32, 512), dtype=torch.bfloat16, device=dev)
    o_ref_1 = torch.empty((rows, 32, 512), dtype=torch.bfloat16, device=dev)
    hca_fused_qnorm_vha_send_bf16(
        q_raw[:, :32, :].contiguous(), pos, cos_sin,
        swa_bf16, swa_start, swa_lens, comp_bf16, comp_start, comp_lens,
        sinks[:32].contiguous(), u_t_0, o_ref_0, send_dummy.data_ptr(), 1.0 / 22.627417, 1e-6,
    )
    hca_fused_qnorm_vha_send_bf16(
        q_raw[:, 32:, :].contiguous(), pos, cos_sin,
        swa_bf16, swa_start, swa_lens, comp_bf16, comp_start, comp_lens,
        sinks[32:].contiguous(), u_t_1, o_ref_1, send_dummy.data_ptr(), 1.0 / 22.627417, 1e-6,
    )
    o_ref[:, :32, :] = o_ref_0
    o_ref[:, 32:, :] = o_ref_1

    o_new = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device=dev)
    hca_fused_qnorm_local_64h_bf16(
        q_raw, pos, cos_sin,
        swa_bf16, swa_start, swa_lens, comp_bf16, comp_start, comp_lens,
        sinks, o_new, 1.0 / 22.627417, 1e-6,
    )
    diff_hca = (o_ref.view(torch.uint16) != o_new.view(torch.uint16)).sum().item()
    assert diff_hca == 0, f"HCA 64h BF16 mismatch: {diff_hca} elements!"
    print(f"\n[Track 2] PASS hca_fused_qnorm_local_64h_bf16: 0/{o_new.numel()} bit mismatches (0-ULP)")

    # Verify _vha_local64_fp8_inv_rope_quant_kernel spill=0 and numerical accuracy
    u_full = (torch.randn((64, 16), dtype=torch.float32, device=dev) * 0.05)
    v_full = (torch.randn((64, 16), dtype=torch.float32, device=dev) * 0.05)
    u_t_bf16 = u_full.t().to(torch.bfloat16).contiguous()
    v_bf16 = v_full.to(torch.bfloat16).contiguous()
    aligned_m = get_tma_aligned_size(rows, 4)
    o_in = torch.empty((8, rows, 4096), dtype=torch.float8_e4m3fn, device=dev)
    o_sc = torch.empty((8, 8, aligned_m), dtype=torch.int32, device=dev)
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)

    compiled = _vha_local64_fp8_inv_rope_quant_kernel[(triton.cdiv(aligned_m, 2),)](
        o_new, u_t_bf16, v_bf16, pos, cos_sin, o_in, o_sc,
        rows, aligned_m, o_new.stride(0), o_new.stride(1), cos_sin.stride(0),
        o_in.stride(0), o_sc.stride(0), o_sc.stride(1),
        NUM_HEADS=64, RANK=16, HEADS_PER_GROUP=8, HEAD_DIM=512,
        NOPE_DIM=448, HALF_ROPE=32, FP8_MAX=fp8_max, TOKENS_PER_CTA=2, num_warps=8,
    )
    n_spills = getattr(compiled, "n_spills", 0)
    n_regs = getattr(compiled, "n_regs", -1)
    assert n_spills == 0, f"_vha_local64_fp8_inv_rope_quant_kernel spilled {n_spills} bytes!"

    # Exact PyTorch reference matching _vha_local64_fp8_inv_rope_quant_kernel math
    z_ref = torch.matmul(u_t_bf16.float(), o_new.permute(0, 1, 2).float()).to(torch.bfloat16).float()
    y_ref = o_new.float() + torch.matmul(v_bf16.float(), z_ref)
    cs_rows = cos_sin[pos]
    cos_v = cs_rows[:, None, :32]
    sin_v = cs_rows[:, None, 32:]
    y_rope = y_ref[:, :, 448:].view(rows, 64, 32, 2)
    ye, yo = y_rope[..., 0], y_rope[..., 1]
    y_ref_out = y_ref.clone()
    y_ref_out[:, :, 448:] = torch.stack([ye * cos_v + yo * sin_v, yo * cos_v - ye * sin_v], dim=-1).view(rows, 64, 64)
    # Dequant o_in with o_sc and verify relative error <= FP8 E4M3 quantization bound
    sc_bytes = o_sc[:, :, :rows].permute(2, 0, 1).contiguous().view(rows, 64, 1)
    # Unpack 4 UE8M0 bytes from int32
    b0 = (o_sc[:, :, :rows] & 0xFF)
    b1 = ((o_sc[:, :, :rows] >> 8) & 0xFF)
    b2 = ((o_sc[:, :, :rows] >> 16) & 0xFF)
    b3 = ((o_sc[:, :, :rows] >> 24) & 0xFF)
    exps = torch.stack([b0, b1, b2, b3], dim=-1).permute(2, 0, 1, 3).reshape(rows, 64, 4)
    scales_f = torch.ldexp(torch.ones_like(exps, dtype=torch.float32), exps - 127)
    deq = (
        o_in.permute(1, 0, 2).reshape(rows, 64, 4, 128).float() * scales_f.unsqueeze(-1)
    ).reshape(rows, 64, 512)
    rel_err = (deq - y_ref_out).abs().amax().item() / max(y_ref_out.abs().amax().item(), 1e-6)
    assert rel_err < 0.08, f"Unexpected VHA local64 FP8 quant error: rel_err={rel_err}"
    print(
        f"[Track 2] PASS _vha_local64_fp8_inv_rope_quant_kernel: "
        f"regs={n_regs}, spills={n_spills}, max_rel_fp8_err={rel_err:.5f}"
    )


if __name__ == "__main__":
    verify_moe_packed_fp4_and_l2_ticket()
    verify_hca_sp_full_heads_kernels()
    print("\nALL WAVE 6 STANDALONE PARITY & SPILL CHECKS PASSED!")
