#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Standalone GPU 0-ULP parity, zero-spill, and GB10 microbenchmark suite for Wave 7:
  1. MoE W2 L2-Ticket multi-subband `hq` L2 reuse (`group_sb = 1, 2, 4`) +
     zero-copy split `(out_lo, out_hi)` DirectMesh Reduce-Scatter output
     + stream-shared `BandFP32` / `Tickets` arena.
  2. 37-layer HCA SP Full-Heads `288`-row (`18.0 MiB`) L2 strip interleaving
     (`hca_fused_qnorm_local_64h_bf16` -> `_vha_local64_fp8_inv_rope_quant_kernel`).
  3. 85-call SM121 4-Stream mHC single-launch 96-CTA cooperative persistent grid
     (`SPARK_ERNIE_MHC_COOP_GRID=1` vs legacy host 384-row loop `=0`).
"""

from __future__ import annotations

import os
import time

import torch


def _bench_ms(fn, warmup: int = 5, iters: int = 15) -> float:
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


def _make_routing(
    rows: int, num_experts: int, topk: int, dev: torch.device, pad_tail: int = 0
):
    scores = torch.randn((rows, num_experts), dtype=torch.float32, device=dev)
    vals, ids = torch.topk(scores, topk, dim=-1, sorted=False)
    weights = vals.sigmoid()
    weights = (weights / weights.sum(dim=-1, keepdim=True)).contiguous()
    ids = ids.to(torch.int32).contiguous()
    if pad_tail > 0:
        ids[-pad_tail:] = -1
        weights[-pad_tail:] = 0.0
    order = torch.argsort(
        torch.where(ids >= 0, ids, torch.full_like(ids, num_experts + 1)), dim=-1
    )
    ids_asc = ids.gather(1, order).contiguous()
    weights_asc = weights.gather(1, order).contiguous()
    return ids, weights, ids_asc, weights_asc


def verify_mhc_coop_grid() -> None:
    from vllm.models.ernie5_5.nvidia.mhc_prefill import get_fn_bf16x2_sm121
    from vllm.models.ernie5_5.nvidia.sm121_ops import has_sm121_op
    from vllm.models.ernie5_5.nvidia.sp_prefill import _alloc_tma_scale

    assert has_sm121_op("mhc_sp_fused_post_pre_rmsnorm_fp8")
    assert has_sm121_op("prepare_mhc_fn_bf16x2")

    dev = torch.device("cuda:0")
    torch.manual_seed(20261227)

    fn_fp32 = torch.randn((24, 16384), dtype=torch.float32, device=dev) * 0.02
    fn_packed = get_fn_bf16x2_sm121(fn_fp32)
    hc_scale = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device=dev)
    hc_base = torch.randn((24,), dtype=torch.float32, device=dev) * 0.1
    nw = torch.randn((4096,), dtype=torch.bfloat16, device=dev)

    for m_l, my_r, has_extra, mode in (
        (513, 512, False, "local_fp8"),
        (1025, 1024, True, "dbo_fp8"),
        (2048, 2048, True, "no_fp8"),
        (7866, 7866, True, "local_fp8"),
    ):
        x_in = torch.randn((m_l, 4096), dtype=torch.bfloat16, device=dev)
        x1 = torch.randn((m_l, 4096), dtype=torch.bfloat16, device=dev) if has_extra else None
        x2 = torch.randn((m_l, 4096), dtype=torch.bfloat16, device=dev) if has_extra else None
        r_orig = torch.randn((m_l, 4, 4096), dtype=torch.bfloat16, device=dev)
        post_prev = torch.randn((m_l, 4), dtype=torch.float32, device=dev)
        comb_prev = torch.randn((m_l, 16), dtype=torch.float32, device=dev)
        p_scr = torch.empty((16, 384, 24), dtype=torch.float32, device=dev)
        s_scr = torch.empty((16, 384), dtype=torch.float32, device=dev)

        def _run_once(coop_flag: str):
            os.environ["SPARK_ERNIE_MHC_COOP_GRID"] = coop_flag
            # Test in-place r_in == r_out aliasing exactly as production mhc.py uses!
            r_buf = r_orig.clone()
            post_o = torch.empty((m_l, 4), dtype=torch.float32, device=dev)
            comb_o = torch.empty((m_l, 16), dtype=torch.float32, device=dev)
            lay_o = torch.empty((m_l, 4096), dtype=torch.bfloat16, device=dev)
            if mode == "dbo_fp8":
                q_m = torch.empty((my_r, 4096), dtype=torch.float8_e4m3fn, device=dev)
                s_m = _alloc_tma_scale(my_r, 8, dev)
                slot = torch.zeros((m_l * 1032 * 4,), dtype=torch.uint8, device=dev)
                s_addr, out_w, mr = slot.data_ptr(), 1032, my_r
            elif mode == "local_fp8":
                q_m = torch.empty((my_r, 4096), dtype=torch.float8_e4m3fn, device=dev)
                s_m = _alloc_tma_scale(my_r, 8, dev)
                slot = None
                s_addr, out_w, mr = 0, 0, my_r
            else:
                q_m, s_m, slot = None, None, None
                s_addr, out_w, mr = 0, 0, 0
            torch.ops.ernie55_sm121.mhc_sp_fused_post_pre_rmsnorm_fp8(
                x_in, x1, x2, r_buf.view(m_l, 16384), r_buf,
                post_prev, comb_prev, fn_packed,
                hc_scale, hc_base, nw, post_o, comb_o, lay_o, p_scr, s_scr,
                1e-6, 1e-4, 1e-6, 2.0, 20, 1e-6,
                s_addr, q_m, s_m, mr, out_w, True, 384,
            )
            return r_buf, post_o, comb_o, lay_o, q_m, s_m, slot

        ref = _run_once("0")
        # Run 5 back-to-back calls to stress monotonic grid barrier across epochs
        for _ in range(4):
            _run_once("1")
        got = _run_once("1")

        assert torch.equal(ref[0].view(torch.uint16), got[0].view(torch.uint16)), f"r_out mismatch ({m_l},{mode})"
        assert torch.equal(ref[1].view(torch.uint32), got[1].view(torch.uint32)), f"post mismatch ({m_l},{mode})"
        assert torch.equal(ref[2].view(torch.uint32), got[2].view(torch.uint32)), f"comb mismatch ({m_l},{mode})"
        assert torch.equal(ref[3].view(torch.uint16), got[3].view(torch.uint16)), f"layer mismatch ({m_l},{mode})"
        if ref[4] is not None:
            assert torch.equal(ref[4].view(torch.uint8), got[4].view(torch.uint8)), f"q_mine mismatch ({m_l},{mode})"
            assert torch.equal(ref[5], got[5]), f"s_mine mismatch ({m_l},{mode})"
        if ref[6] is not None:
            assert torch.equal(ref[6], got[6]), f"send_slot mismatch ({m_l},{mode})"
        print(f"[mHC Coop] PASS M_local={m_l:4d} extra={has_extra!s:5s} mode={mode:9s}: 0-ULP bit-exact")

    print("\n[mHC Coop] Microbenchmarking 85 calls (16K SP L=7866 & 8K SP L=4096):")
    for m_l, label in ((4096, "8K SP (L=4096)"), (7866, "16K SP (L=7866)")):
        x_in = torch.randn((m_l, 4096), dtype=torch.bfloat16, device=dev)
        x1 = torch.randn((m_l, 4096), dtype=torch.bfloat16, device=dev)
        x2 = torch.randn((m_l, 4096), dtype=torch.bfloat16, device=dev)
        r_buf = torch.randn((m_l, 4, 4096), dtype=torch.bfloat16, device=dev)
        post_prev = torch.randn((m_l, 4), dtype=torch.float32, device=dev)
        comb_prev = torch.randn((m_l, 16), dtype=torch.float32, device=dev)
        post_o = torch.empty((m_l, 4), dtype=torch.float32, device=dev)
        comb_o = torch.empty((m_l, 16), dtype=torch.float32, device=dev)
        lay_o = torch.empty((m_l, 4096), dtype=torch.bfloat16, device=dev)
        q_m = torch.empty((m_l, 4096), dtype=torch.float8_e4m3fn, device=dev)
        s_m = _alloc_tma_scale(m_l, 8, dev)
        p_scr = torch.empty((16, 512, 24), dtype=torch.float32, device=dev)
        s_scr = torch.empty((16, 512), dtype=torch.float32, device=dev)

        for coop_flag in ("0", "1"):
            os.environ["SPARK_ERNIE_MHC_COOP_GRID"] = coop_flag
            for tr in (192, 256, 384):
                ms = _bench_ms(
                    lambda: torch.ops.ernie55_sm121.mhc_sp_fused_post_pre_rmsnorm_fp8(
                        x_in, x1, x2, r_buf.view(m_l, 16384), r_buf,
                        post_prev, comb_prev, fn_packed,
                        hc_scale, hc_base, nw, post_o, comb_o, lay_o, p_scr, s_scr,
                        1e-6, 1e-4, 1e-6, 2.0, 20, 1e-6,
                        0, q_m, s_m, m_l, 0, True, tr,
                    )
                )
                print(
                    f"  {label} | COOP={coop_flag} tile={tr:3d} -> {ms:6.3f} ms/call (85 calls = {85 * ms:6.1f} ms)"
                )
    os.environ["SPARK_ERNIE_MHC_COOP_GRID"] = "1"
    torch.cuda.empty_cache()


def verify_hca_o_strip_interleaving() -> None:
    os.environ["VLLM_TILELANG_DEV_UNFREEZE"] = "1"
    import triton
    from vllm.models.ernie5_5.nvidia.attention import (
        _get_hca_o_strip_workspace,
        _vha_local64_fp8_inv_rope_quant_kernel,
    )
    from vllm.models.ernie5_5.nvidia.hca_sm120 import hca_fused_qnorm_local_64h_bf16
    from vllm.utils.deep_gemm import get_tma_aligned_size

    dev = torch.device("cuda:0")
    torch.manual_seed(20261228)

    for my_rows in (1, 193, 513, 769, 4096, 7866):
        n_swa_flat = my_rows + 128
        n_comp_flat = max(16, (my_rows + 128) // 128 + 2)
        q_raw = torch.randn((my_rows, 64, 512), dtype=torch.bfloat16, device=dev)
        pos = torch.arange(my_rows, dtype=torch.int64, device=dev)
        cos_sin = torch.randn((16384, 64), dtype=torch.float32, device=dev)
        swa_bf16 = torch.randn((n_swa_flat, 512), dtype=torch.bfloat16, device=dev)
        comp_bf16 = torch.randn((n_comp_flat, 512), dtype=torch.bfloat16, device=dev)
        swa_start = torch.arange(my_rows, dtype=torch.int32, device=dev)
        swa_lens = torch.full((my_rows,), 128, dtype=torch.int32, device=dev)
        comp_start = torch.zeros((my_rows,), dtype=torch.int32, device=dev)
        comp_lens = (pos.to(torch.int32) + 1) // 128
        sinks = torch.randn((64,), dtype=torch.float32, device=dev)
        u_t_bf16 = (torch.randn((16, 64), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16).contiguous()
        v_bf16 = (torch.randn((64, 16), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16).contiguous()

        aligned_m = get_tma_aligned_size(my_rows, 4)
        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
        scale_f = 1.0 / 22.627417

        def _run_full(o_in_dst, o_sc_dst):
            o_full = torch.empty((my_rows, 64, 512), dtype=torch.bfloat16, device=dev)
            hca_fused_qnorm_local_64h_bf16(
                q_raw, pos, cos_sin, swa_bf16, swa_start, swa_lens,
                comp_bf16, comp_start, comp_lens, sinks, o_full, scale_f, 1e-6
            )
            _vha_local64_fp8_inv_rope_quant_kernel[(triton.cdiv(aligned_m, 2),)](
                o_full, u_t_bf16, v_bf16, pos, cos_sin, o_in_dst, o_sc_dst,
                my_rows, aligned_m, o_full.stride(0), o_full.stride(1), cos_sin.stride(0),
                o_in_dst.stride(0), o_sc_dst.stride(0), o_sc_dst.stride(1),
                NUM_HEADS=64, RANK=16, HEADS_PER_GROUP=8, HEAD_DIM=512,
                NOPE_DIM=448, HALF_ROPE=32, FP8_MAX=fp8_max, TOKENS_PER_CTA=2, num_warps=8,
            )

        def _run_strip(strip: int, o_in_dst, o_sc_dst):
            o_strip = _get_hca_o_strip_workspace(dev, min(my_rows, strip), torch.bfloat16)
            for s in range(0, my_rows, strip):
                e = min(s + strip, my_rows)
                n_s = e - s
                n_al = (aligned_m - s) if (e == my_rows) else n_s
                o_cur = o_strip[:n_s]
                hca_fused_qnorm_local_64h_bf16(
                    q_raw[s:e], pos[s:e], cos_sin, swa_bf16, swa_start[s:e], swa_lens[s:e],
                    comp_bf16, comp_start[s:e], comp_lens[s:e], sinks, o_cur, scale_f, 1e-6
                )
                _vha_local64_fp8_inv_rope_quant_kernel[(triton.cdiv(n_al, 2),)](
                    o_cur, u_t_bf16, v_bf16, pos[s:e], cos_sin,
                    o_in_dst[:, s:e, :], o_sc_dst[:, :, s : s + n_al],
                    n_s, n_al, o_cur.stride(0), o_cur.stride(1), cos_sin.stride(0),
                    o_in_dst.stride(0), o_sc_dst.stride(0), o_sc_dst.stride(1),
                    NUM_HEADS=64, RANK=16, HEADS_PER_GROUP=8, HEAD_DIM=512,
                    NOPE_DIM=448, HALF_ROPE=32, FP8_MAX=fp8_max, TOKENS_PER_CTA=2, num_warps=8,
                )

        o_in_ref = torch.zeros((8, my_rows, 4096), dtype=torch.float8_e4m3fn, device=dev)
        o_sc_ref = torch.full((8, 8, aligned_m), -99, dtype=torch.int32, device=dev)
        o_in_st = torch.ones((8, my_rows, 4096), dtype=torch.float8_e4m3fn, device=dev)
        o_sc_st = torch.full((8, 8, aligned_m), 77, dtype=torch.int32, device=dev)

        _run_full(o_in_ref, o_sc_ref)
        for strip_sz in (192, 288):
            o_in_st.fill_(1.0)
            o_sc_st.fill_(77)
            _run_strip(strip_sz, o_in_st, o_sc_st)
            assert torch.equal(
                o_in_ref.view(torch.uint8), o_in_st.view(torch.uint8)
            ), f"o_in diff @ my_rows={my_rows}, strip={strip_sz}"
            assert torch.equal(
                o_sc_ref, o_sc_st
            ), f"o_sc diff (incl tail!) @ my_rows={my_rows}, strip={strip_sz}"
        print(
            f"\n[HCA Strip] PASS my_rows={my_rows:4d} (aligned={aligned_m}): "
            "0-ULP bit-exact on o_in & o_sc (strip=192, 288)"
        )

        if my_rows in (4096, 7866):
            ms_full = _bench_ms(lambda: _run_full(o_in_ref, o_sc_ref))
            for st_rows in (192, 288, 384):
                ms_st = _bench_ms(lambda: _run_strip(st_rows, o_in_st, o_sc_st))
                print(
                    f"  my_rows={my_rows:4d} | full={ms_full:6.3f} ms (37L={37*ms_full:6.1f} ms) "
                    f"| strip={st_rows:3d} -> {ms_st:6.3f} ms (37L={37*ms_st:6.1f} ms, delta={37*(ms_st - ms_full):+6.1f} ms)"
                )
    torch.cuda.empty_cache()


def verify_moe_w2_multi_subband_and_split_rs() -> None:
    os.environ["VLLM_TILELANG_DEV_UNFREEZE"] = "1"
    os.environ["SPARK_ERNIE_MOE_W2_G4_MAX_ROWS"] = "6144"
    from vllm.models.deepseek_v4_1.tilelang import moe, prepare
    from vllm.models.deepseek_v4_1.tilelang.linear import cast_mxfp8

    dev = torch.device("cuda:0")
    torch.manual_seed(20261229)

    E, topk, H, I = 512, 10, 2048, 1024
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
    plan_l2 = moe.MoeExpertsV41Plan(
        E, topk, H, I, prefill_block_M=96,
        use_packed_fp4_prefill=True, use_l2_ticket_w2=True, **common_kw
    )
    t0 = time.perf_counter()
    for p in (plan_ref, plan_l2):
        p.declare_kernels()
    if hasattr(prepare, "prepare_declared") and not hasattr(plan_l2, "prefill_down_l2_ticket_g2"):
        prepare.prepare_declared()
        prepare.bind_declared()
    print(f"\n[MoE W2 GroupSB] Compiled & bound kernels in {time.perf_counter() - t0:.2f}s")

    w13_raw = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    w2_raw = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
    s13_base = torch.randint(118, 126, (E, 2 * I, 1), dtype=torch.uint8, device=dev)
    s2_base = torch.randint(118, 126, (E, H, 1), dtype=torch.uint8, device=dev)
    d13 = torch.randint(0, 4, (E, 2 * I, H // 32), dtype=torch.uint8, device=dev)
    d2 = torch.randint(0, 4, (E, H, I // 32), dtype=torch.uint8, device=dev)
    weights = plan_l2.prepare_weights(
        w13_raw, (s13_base + d13).contiguous(), w2_raw, (s2_base + d2).contiguous()
    )
    del w13_raw, w2_raw

    for rows, split_row in ((2049, 1025), (4096, 2048)):
        x_mx = cast_mxfp8(torch.randn((rows, H), dtype=torch.bfloat16, device=dev))
        ids, wts, ids_asc, wts_asc = _make_routing(rows, E, topk, dev)
        out_ref = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)
        plan_ref.run(x_mx, ids_asc, wts_asc, weights, out_ref)

        for gmode in ("1", "2", "4"):
            os.environ["SPARK_ERNIE_MOE_W2_GROUP_SB"] = gmode
            out_g = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)
            plan_l2.run(x_mx, ids, wts, weights, out_g)
            assert torch.equal(out_ref.view(torch.uint16), out_g.view(torch.uint16)), (
                f"group_sb={gmode} mismatch @ rows={rows}"
            )
            out_lo = torch.zeros((split_row, H), dtype=torch.bfloat16, device=dev)
            out_hi = torch.zeros((rows - split_row, H), dtype=torch.bfloat16, device=dev)
            plan_l2.run(
                x_mx,
                ids,
                wts,
                weights,
                None,
                split_out_hook=lambda: (out_lo, out_hi, split_row),
            )
            assert torch.equal(out_ref[:split_row].view(torch.uint16), out_lo.view(torch.uint16))
            assert torch.equal(out_ref[split_row:].view(torch.uint16), out_hi.view(torch.uint16))
        print(f"  PASS rows={rows:4d} split={split_row:4d}: group_sb=1/2/4 + split_out 0-ULP bit-exact")

    print("\n[MoE W2 GroupSB] Microbenchmarking ERNIE-5.5 TP=2 single MoE layer (4K / 8K / 16K):")
    ws_b = moe.workspace_bytes(plan_l2.workspace_specs(16896, torch.int32))
    ws = torch.empty(ws_b, dtype=torch.uint8, device=dev)
    for rows in (4096, 8192, 16384):
        x_mx = cast_mxfp8(torch.randn((rows, H), dtype=torch.bfloat16, device=dev))
        ids, wts, _, _ = _make_routing(rows, E, topk, dev)
        out_b = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
        res_line = []
        base_ms = None
        for gmode in ("1", "2", "4"):
            os.environ["SPARK_ERNIE_MOE_W2_GROUP_SB"] = gmode
            ms = _bench_ms(lambda: plan_l2.run(x_mx, ids, wts, weights, out_b, workspace=ws))
            if base_ms is None:
                base_ms = ms
            res_line.append(
                f"g{gmode}={ms:6.3f}ms (42L={42*ms:6.1f}ms, {42*(ms - base_ms):+5.1f}ms)"
            )
        print(f"  M={rows:5d} | " + " | ".join(res_line))
    os.environ["SPARK_ERNIE_MOE_W2_GROUP_SB"] = "auto"


if __name__ == "__main__":
    verify_mhc_coop_grid()
    verify_hca_o_strip_interleaving()
    verify_moe_w2_multi_subband_and_split_rs()
    print("\nALL WAVE 7 STANDALONE 0-ULP PARITY & BENCHMARK CHECKS COMPLETED!")
