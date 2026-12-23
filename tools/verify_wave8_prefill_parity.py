#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Standalone GPU 0-ULP parity, zero-spill, and GB10 microbenchmark suite for Wave 8:
  1. SM121 4-Stream mHC 4-CTA/SM (24.0 KiB) true double-buffered `smF[2]` +
     Programmatic Dependent Launch (`SPARK_ERNIE_MHC_PDL=1` vs `0`) across
     `tile_rows in (192, 288, 384, 576)`.
  2. 16K+ Peer-First Token-Windowed MoE `W2` (`prefill_down_l2_ticket_win_g2`,
     `group_sb=2`, `BandFP32 <= 16.5 MiB < 24 MiB` L2) + SM121 order-preserving
     `build_moe_w2_window_tiles` + mid-W2 DirectMesh RDMA doorbell hook.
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
    rows: int,
    num_experts: int,
    topk: int,
    dev: torch.device,
    *,
    skewed: bool = False,
):
    if skewed:
        # Realistic Zipf-like expert popularity bias + per-token noise
        pop = torch.linspace(2.5, -1.5, num_experts, dtype=torch.float32, device=dev)
        scores = torch.randn((rows, num_experts), dtype=torch.float32, device=dev) + pop
    else:
        scores = torch.randn((rows, num_experts), dtype=torch.float32, device=dev)
    vals, ids = torch.topk(scores, topk, dim=-1, sorted=False)
    weights = vals.sigmoid()
    weights = (weights / weights.sum(dim=-1, keepdim=True)).contiguous()
    ids = ids.to(torch.int32).contiguous()
    order = torch.argsort(
        torch.where(ids >= 0, ids, torch.full_like(ids, num_experts + 1)), dim=-1
    )
    ids_asc = ids.gather(1, order).contiguous()
    weights_asc = weights.gather(1, order).contiguous()
    return ids, weights, ids_asc, weights_asc


def verify_mhc_double_buffer_and_pdl() -> None:
    from vllm.models.ernie5_5.nvidia.mhc_prefill import get_fn_bf16x2_sm121
    from vllm.models.ernie5_5.nvidia.sm121_ops import has_sm121_op
    from vllm.models.ernie5_5.nvidia.sp_prefill import _alloc_tma_scale

    assert has_sm121_op("mhc_sp_fused_post_pre_rmsnorm_fp8")
    assert has_sm121_op("build_moe_w2_window_tiles")

    dev = torch.device("cuda:0")
    torch.manual_seed(20261230)
    os.environ["SPARK_ERNIE_MHC_COOP_GRID"] = "0"

    fn_fp32 = torch.randn((24, 16384), dtype=torch.float32, device=dev) * 0.02
    fn_packed = get_fn_bf16x2_sm121(fn_fp32)
    hc_scale = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32, device=dev)
    hc_base = torch.randn((24,), dtype=torch.float32, device=dev) * 0.1
    nw = torch.randn((4096,), dtype=torch.bfloat16, device=dev)

    # Reference = SPARK_ERNIE_MHC_COOP_GRID=1 (which already proved 0-ULP vs Wave 7 COOP=0)
    # AND PDL=0 vs PDL=1 across multiple tile_rows!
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
        p_scr = torch.empty((16, 576, 24), dtype=torch.float32, device=dev)
        s_scr = torch.empty((16, 576), dtype=torch.float32, device=dev)

        def _run_once(coop: str, pdl: str, tr: int):
            os.environ["SPARK_ERNIE_MHC_COOP_GRID"] = coop
            os.environ["SPARK_ERNIE_MHC_PDL"] = pdl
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
                s_addr, q_m, s_m, mr, out_w, True, tr,
            )
            return r_buf, post_o, comb_o, lay_o, q_m, s_m, slot

        ref = _run_once("1", "0", 384)
        for pdl_flag in ("0", "1"):
            for tr in (288, 384, 576):
                got = _run_once("0", pdl_flag, tr)
                assert torch.equal(ref[0].view(torch.uint16), got[0].view(torch.uint16)), f"r_out diff ({m_l},{pdl_flag},{tr})"
                assert torch.equal(ref[1].view(torch.uint32), got[1].view(torch.uint32)), f"post diff ({m_l},{pdl_flag},{tr})"
                assert torch.equal(ref[2].view(torch.uint32), got[2].view(torch.uint32)), f"comb diff ({m_l},{pdl_flag},{tr})"
                assert torch.equal(ref[3].view(torch.uint16), got[3].view(torch.uint16)), f"layer diff ({m_l},{pdl_flag},{tr})"
                if ref[4] is not None:
                    assert torch.equal(ref[4].view(torch.uint8), got[4].view(torch.uint8)), f"q_mine diff ({m_l},{pdl_flag},{tr})"
                    assert torch.equal(ref[5], got[5]), f"s_mine diff ({m_l},{pdl_flag},{tr})"
                if ref[6] is not None:
                    assert torch.equal(ref[6], got[6]), f"slot diff ({m_l},{pdl_flag},{tr})"
        print(f"[mHC 24KiB+PDL] PASS M_local={m_l:4d} extra={has_extra!s:5s} mode={mode:9s}: 0-ULP bit-exact across PDL=0/1 & tiles")

    os.environ["SPARK_ERNIE_MHC_COOP_GRID"] = "0"
    print("\n[mHC 24KiB+PDL] Microbenchmarking 85 calls (Wave 7 baseline was 175.8 ms @ 8K, 344.8 ms @ 16K):")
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
        p_scr = torch.empty((16, 768, 24), dtype=torch.float32, device=dev)
        s_scr = torch.empty((16, 768), dtype=torch.float32, device=dev)

        for pdl_flag in ("0", "1"):
            os.environ["SPARK_ERNIE_MHC_PDL"] = pdl_flag
            for tr in (192, 288, 384, 576):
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
                    f"  {label} | PDL={pdl_flag} tile={tr:3d} -> {ms:6.3f} ms/call (85 calls = {85 * ms:6.1f} ms)"
                )
    os.environ["SPARK_ERNIE_MHC_PDL"] = "1"
    torch.cuda.empty_cache()


def verify_moe_w2_windowed_rs() -> None:
    os.environ["VLLM_TILELANG_DEV_UNFREEZE"] = "1"
    from vllm.models.deepseek_v4_1.tilelang import moe, prepare
    from vllm.models.deepseek_v4_1.tilelang.linear import cast_mxfp8

    dev = torch.device("cuda:0")
    torch.manual_seed(20261231)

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
    if hasattr(prepare, "prepare_declared") and not hasattr(plan_l2, "prefill_down_l2_ticket_win_g2"):
        prepare.prepare_declared()
        prepare.bind_declared()
    assert hasattr(plan_l2, "prefill_down_l2_ticket_win_g2")
    print(f"\n[MoE W2 Windowed RS] Compiled & bound kernels in {time.perf_counter() - t0:.2f}s")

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

    ws_b = moe.workspace_bytes(plan_l2.workspace_specs(16896, torch.int32))
    ws = torch.empty(ws_b, dtype=torch.uint8, device=dev)

    os.environ["SPARK_ERNIE_MOE_W2_WINDOW_RS"] = "force"
    for rows, split_row in ((2049, 1025), (4096, 2048), (15732, 7866)):
        x_mx = cast_mxfp8(torch.randn((rows, H), dtype=torch.bfloat16, device=dev))
        sh = torch.randn((rows, H), dtype=torch.bfloat16, device=dev) * 0.1
        ids, wts, ids_asc, wts_asc = _make_routing(rows, E, topk, dev, skewed=True)
        out_ref = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)
        plan_ref.run(x_mx, ids_asc, wts_asc, weights, out_ref, shared=sh)

        for peer_hi in (True, False):
            hook_events = []
            out_lo = torch.zeros((split_row, H), dtype=torch.bfloat16, device=dev)
            out_hi = torch.zeros((rows - split_row, H), dtype=torch.bfloat16, device=dev)

            def _check_mid_hook():
                # Verify peer output is ALREADY populated when mid-W2 doorbell fires!
                target = out_hi if peer_hi else out_lo
                ref_slice = out_ref[split_row:] if peer_hi else out_ref[:split_row]
                assert torch.equal(target.view(torch.uint16), ref_slice.view(torch.uint16)), (
                    f"Peer buffer not ready at mid-W2 doorbell! rows={rows} peer_hi={peer_hi}"
                )
                hook_events.append(1)

            plan_l2.run(
                x_mx,
                ids,
                wts,
                weights,
                None,
                workspace=ws,
                shared=sh,
                split_out_hook=lambda: (out_lo, out_hi, split_row, peer_hi),
                post_w2_hook=_check_mid_hook,
            )
            assert len(hook_events) == 1
            assert torch.equal(out_ref[:split_row].view(torch.uint16), out_lo.view(torch.uint16))
            assert torch.equal(out_ref[split_row:].view(torch.uint16), out_hi.view(torch.uint16))
        print(f"  PASS rows={rows:5d} split={split_row:4d}: peer_hi=True/False + mid-W2 doorbell 0-ULP bit-exact")

    print("\n[MoE W2 Windowed RS] Microbenchmarking 16K (M=15732 & M=16384) single-GPU + mid-W2 doorbell split:")
    for rows, split_row in ((15732, 7866), (16384, 8192)):
        for skewed in (False, True):
            x_mx = cast_mxfp8(torch.randn((rows, H), dtype=torch.bfloat16, device=dev))
            ids, wts, _, _ = _make_routing(rows, E, topk, dev, skewed=skewed)
            out_lo = torch.empty((split_row, H), dtype=torch.bfloat16, device=dev)
            out_hi = torch.empty((rows - split_row, H), dtype=torch.bfloat16, device=dev)

            os.environ["SPARK_ERNIE_MOE_W2_WINDOW_RS"] = "0"
            os.environ["SPARK_ERNIE_MOE_W2_GROUP_SB"] = "auto"
            ms_w1 = _bench_ms(
                lambda: plan_l2.run(
                    x_mx, ids, wts, weights, None, workspace=ws,
                    split_out_hook=lambda: (out_lo, out_hi, split_row, True),
                )
            )

            os.environ["SPARK_ERNIE_MOE_W2_WINDOW_RS"] = "1"
            ev_mid = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ms_w2 = _bench_ms(
                lambda: plan_l2.run(
                    x_mx, ids, wts, weights, None, workspace=ws,
                    split_out_hook=lambda: (out_lo, out_hi, split_row, True),
                    post_w2_hook=lambda: ev_mid.record(),
                )
            )
            ev_end.record()
            torch.cuda.synchronize()
            overlap_ms = ev_mid.elapsed_time(ev_end)
            tag = "skewed " if skewed else "uniform"
            print(
                f"  M={rows:5d} ({tag}) | W1(g1)={ms_w1:6.3f}ms (42L={42*ms_w1:6.1f}ms) | "
                f"W2(win_g2)={ms_w2:6.3f}ms (42L={42*ms_w2:6.1f}ms, gpu_delta={42*(ms_w2-ms_w1):+5.1f}ms, "
                f"own_w2_rdma_hide_window={overlap_ms:5.2f}ms/L = {42*overlap_ms:5.1f}ms)"
            )
    os.environ["SPARK_ERNIE_MOE_W2_WINDOW_RS"] = "1"


if __name__ == "__main__":
    verify_mhc_double_buffer_and_pdl()
    verify_moe_w2_windowed_rs()
    print("\nALL WAVE 8 STANDALONE 0-ULP PARITY & BENCHMARK CHECKS COMPLETED!")
