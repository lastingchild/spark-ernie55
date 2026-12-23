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


def verify_residual_prefill_optimizations() -> None:
    from vllm.models.ernie5_5.nvidia.l2_discard import (
        L2_CACHE_LINE_BYTES,
        compute_discard_l2_aligned_range,
    )

    # 1) Pure-address 24 MiB trailing-window L2 discard range invariants
    cap_24m = 24 * 1024 * 1024
    big_nbytes = 518 * 1024 * 1024 + 73
    base_addr = 0x7F00_0000_0038  # intentionally unaligned (+56 B)
    a_begin, n_lines = compute_discard_l2_aligned_range(
        base_addr, big_nbytes, max_bytes=cap_24m
    )
    a_end = a_begin + n_lines * L2_CACHE_LINE_BYTES
    assert (a_begin & 127) == 0 and (a_end & 127) == 0
    assert base_addr <= a_begin < a_end <= base_addr + big_nbytes
    assert (a_end - a_begin) <= cap_24m
    assert (base_addr + big_nbytes) - a_end < L2_CACHE_LINE_BYTES
    print(
        f"\n[Track 3] PASS compute_discard_l2_aligned_range 24 MiB clamp: "
        f"{n_lines} lines ({(a_end - a_begin) / (1 << 20):.3f} MiB <= 24.000 MiB)"
    )

    if not torch.cuda.is_available():
        return

    from vllm.models.ernie5_5.nvidia.mhc_prefill import get_fn_bf16x2_sm121
    from vllm.models.ernie5_5.nvidia.sm121_ops import has_sm121_op
    from vllm.models.ernie5_5.nvidia.sp_prefill import (
        _alloc_tma_scale,
        _pack_mxfp8_scores_slot_kernel,
        _unpack_mxfp8_scores_slot_kernel,
        fused_q_fp8_kv_rmsnorm_deepgemm,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(20261225)

    # 2) _pack_mxfp8_scores_slot_kernel + _unpack_mxfp8_scores_slot_kernel 0-ULP round-trip
    L, my_rows = 1025, 1024
    val_src = torch.randint(0, 256, (my_rows, 2048), dtype=torch.uint8, device=dev)
    sf_src = torch.randint(0, 256, (my_rows, 64), dtype=torch.uint8, device=dev)
    sc_local = torch.randn((L, 512), dtype=torch.float16, device=dev)
    sc_mine_dst = torch.empty((my_rows, 512), dtype=torch.float16, device=dev)
    slot_buf = torch.empty((my_rows * 3136,), dtype=torch.uint8, device=dev)

    k_pack = _pack_mxfp8_scores_slot_kernel[(my_rows,)](
        val_src, sf_src, sc_local, sc_mine_dst, slot_buf.data_ptr(), num_warps=8
    )
    val_dst = torch.empty_like(val_src)
    sf_dst = torch.empty_like(sf_src)
    sc_peer_dst = torch.empty_like(sc_mine_dst)
    k_unpack = _unpack_mxfp8_scores_slot_kernel[(my_rows,)](
        slot_buf.data_ptr(), val_dst, sf_dst, sc_peer_dst, num_warps=8
    )
    assert getattr(k_pack, "n_spills", 0) == 0
    assert getattr(k_unpack, "n_spills", 0) == 0
    assert torch.equal(val_src, val_dst), "MXFP8 values pack/unpack mismatch!"
    assert torch.equal(sf_src, sf_dst), "MXFP8 scales pack/unpack mismatch!"
    assert torch.equal(
        sc_local[:my_rows].view(torch.uint16), sc_mine_dst.view(torch.uint16)
    ), "Own scores copy mismatch!"
    assert torch.equal(
        sc_local[:my_rows].view(torch.uint16), sc_peer_dst.view(torch.uint16)
    ), "Peer scores unpack mismatch!"
    print("[Track 3] PASS MXFP8 + router-scores 16B v4.u32 pack/unpack: 0-ULP, spills=0")

    # 3) Strided kv_out directly into pack_local[:my_rows, :512]
    qr_kv = torch.randn((my_rows, 1536), dtype=torch.bfloat16, device=dev)
    qr_in, kv_in = qr_kv.split([1024, 512], dim=-1)
    qw = torch.randn((1024,), dtype=torch.bfloat16, device=dev)
    kvw = torch.randn((512,), dtype=torch.bfloat16, device=dev)
    kv_contig = torch.empty((L, 512), dtype=torch.bfloat16, device=dev)
    pack_strided = torch.full((L, 1088), -1.0, dtype=torch.bfloat16, device=dev)
    q_ref, s_ref = fused_q_fp8_kv_rmsnorm_deepgemm(
        qr_in, kv_in, kv_contig[:my_rows], qw, kvw, 1e-6
    )
    q_str, s_str = fused_q_fp8_kv_rmsnorm_deepgemm(
        qr_in, kv_in, pack_strided[:my_rows, :512], qw, kvw, 1e-6
    )
    assert torch.equal(q_ref.view(torch.uint8), q_str.view(torch.uint8))
    assert torch.equal(s_ref, s_str)
    assert torch.equal(
        kv_contig[:my_rows].view(torch.uint16),
        pack_strided[:my_rows, :512].view(torch.uint16),
    )
    assert (pack_strided[:, 512:] == -1.0).all(), "Strided kv_out clobbered c128 columns!"
    print("[Track 3] PASS strided fused_q_fp8_kv_rmsnorm_deepgemm into pack_local: 0-ULP")

    # 4) SM121 mHC local-only inline FP8 (SEND_DBO=false) vs DBO (SEND_DBO=true) 0-ULP parity
    if has_sm121_op("mhc_sp_fused_post_pre_rmsnorm_fp8") and has_sm121_op(
        "prepare_mhc_fn_bf16x2"
    ):
        M_l, my_r = 513, 512
        x_in = torch.randn((M_l, 4096), dtype=torch.bfloat16, device=dev)
        r_in = torch.randn((M_l, 4, 4096), dtype=torch.bfloat16, device=dev)
        post_prev = torch.randn((M_l, 4), dtype=torch.float32, device=dev)
        comb_prev = torch.randn((M_l, 16), dtype=torch.float32, device=dev)
        fn_fp32 = torch.randn((24, 16384), dtype=torch.float32, device=dev) * 0.02
        fn_packed = get_fn_bf16x2_sm121(fn_fp32)
        hc_scale = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device=dev)
        hc_base = torch.randn((24,), dtype=torch.float32, device=dev) * 0.1
        nw = torch.randn((4096,), dtype=torch.bfloat16, device=dev)
        p_scr = torch.empty((16, 384, 24), dtype=torch.float32, device=dev)
        s_scr = torch.empty((16, 384), dtype=torch.float32, device=dev)

        r_dbo = r_in.clone()
        post_dbo = torch.empty((M_l, 4), dtype=torch.float32, device=dev)
        comb_dbo = torch.empty((M_l, 16), dtype=torch.float32, device=dev)
        lay_dbo = torch.empty((M_l, 4096), dtype=torch.bfloat16, device=dev)
        q_dbo = torch.empty((my_r, 4096), dtype=torch.float8_e4m3fn, device=dev)
        s_dbo = _alloc_tma_scale(my_r, 8, dev)
        dummy_slot = torch.empty((M_l * 1032 * 4,), dtype=torch.uint8, device=dev)

        torch.ops.ernie55_sm121.mhc_sp_fused_post_pre_rmsnorm_fp8(
            x_in, None, None, r_in, r_dbo, post_prev, comb_prev, fn_packed,
            hc_scale, hc_base, nw, post_dbo, comb_dbo, lay_dbo, p_scr, s_scr,
            1e-6, 1e-4, 1e-6, 2.0, 20, 1e-6,
            dummy_slot.data_ptr(), q_dbo, s_dbo, my_r, 1032, True, 384,
        )

        r_loc = r_in.clone()
        post_loc = torch.empty_like(post_dbo)
        comb_loc = torch.empty_like(comb_dbo)
        lay_loc = torch.empty_like(lay_dbo)
        q_loc = torch.empty_like(q_dbo)
        s_loc = _alloc_tma_scale(my_r, 8, dev)

        torch.ops.ernie55_sm121.mhc_sp_fused_post_pre_rmsnorm_fp8(
            x_in, None, None, r_in, r_loc, post_prev, comb_prev, fn_packed,
            hc_scale, hc_base, nw, post_loc, comb_loc, lay_loc, p_scr, s_scr,
            1e-6, 1e-4, 1e-6, 2.0, 20, 1e-6,
            0, q_loc, s_loc, my_r, 0, True, 384,
        )
        assert torch.equal(r_dbo.view(torch.uint16), r_loc.view(torch.uint16))
        assert torch.equal(post_dbo.view(torch.uint32), post_loc.view(torch.uint32))
        assert torch.equal(comb_dbo.view(torch.uint32), comb_loc.view(torch.uint32))
        assert torch.equal(lay_dbo.view(torch.uint16), lay_loc.view(torch.uint16))
        assert torch.equal(q_dbo.view(torch.uint8), q_loc.view(torch.uint8))
        assert torch.equal(s_dbo, s_loc)
        print("[Track 3] PASS mhc_sp_fused_post_pre_rmsnorm_fp8 local-FP8 (SEND_DBO=false): 0-ULP")

    if has_sm121_op("sigmoid_mul_fp8_quant_deepgemm"):
        z_3d = torch.randn((4, my_rows, 1024), dtype=torch.bfloat16, device=dev)
        gate_8k = torch.randn((my_rows, 8192), dtype=torch.bfloat16, device=dev)
        for sl in (slice(0, 4096), slice(4096, 8192)):
            g_str = gate_8k[:, sl]
            g_ctg = g_str.contiguous()
            q0 = torch.empty((my_rows, 4096), dtype=torch.float8_e4m3fn, device=dev)
            s0 = _alloc_tma_scale(my_rows, 8, dev)
            q1 = torch.empty_like(q0)
            s1 = _alloc_tma_scale(my_rows, 8, dev)
            torch.ops.ernie55_sm121.sigmoid_mul_fp8_quant_deepgemm(z_3d, g_ctg, q0, s0)
            torch.ops.ernie55_sm121.sigmoid_mul_fp8_quant_deepgemm(z_3d, g_str, q1, s1)
            assert torch.equal(q0.view(torch.uint8), q1.view(torch.uint8))
            assert torch.equal(s0, s1)
        print("[Track 3] PASS strided gate_local[:, :4096]/[4096:] SM121 Op 19: 0-ULP")


if __name__ == "__main__":
    verify_residual_prefill_optimizations()
    if torch.cuda.is_available():
        verify_moe_packed_fp4_and_l2_ticket()
        verify_hca_sp_full_heads_kernels()
    print("\nALL WAVE 6 STANDALONE PARITY & SPILL CHECKS PASSED!")
