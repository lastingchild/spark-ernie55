# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-pass SM120/SM121 TileLang HCA prefill + QNorm/RoPE + VHA U^T kernel."""

import functools

import tilelang
import tilelang.language as T
import torch
import triton
import triton.language as tl

HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
DATA_BYTES = 576  # 448 E4M3 + 128 B (64x bf16 RoPE)
SCALE_BYTES = 8  # 7 valid UE8M0 bytes + 1 pad
REC_BYTES = 584
LOG2E = 1.4426950408889634


@triton.jit
def _hca_kv_only_insert_kernel(
    kv_ptr,
    k_cache_ptr,
    slot_mapping_ptr,
    positions_ptr,
    cos_sin_ptr,
    kv_stride_tok,
    cs_stride_pos,
    kv_block_stride,
    num_tokens,
    CACHE_BLOCK_SIZE: tl.constexpr,
    KV_MXFP8: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr = 4,
):
    """Apply GPT-J RoPE + FP8 quant to HCA KV and insert into SWA paged cache."""
    pid = tl.program_id(0).to(tl.int64)
    base_tok = pid * TOKENS_PER_CTA
    c512 = tl.arange(0, 512)
    half = tl.arange(0, 32)
    r64 = tl.arange(0, 64)
    for dt in range(TOKENS_PER_CTA):
        tok = base_tok + dt
        if tok < num_tokens:
            slot_id = tl.load(slot_mapping_ptr + tok).to(tl.int64)
            if slot_id >= 0:
                pos = tl.load(positions_ptr + tok).to(tl.int64)
                cos = tl.load(cos_sin_ptr + pos * cs_stride_pos + half).to(tl.float32)
                sin = tl.load(cos_sin_ptr + pos * cs_stride_pos + 32 + half).to(
                    tl.float32
                )
                block_idx = slot_id // CACHE_BLOCK_SIZE
                pos_in_blk = slot_id % CACHE_BLOCK_SIZE
                blk_base = k_cache_ptr + block_idx * kv_block_stride

                kv_rope_in = tl.load(kv_ptr + tok * kv_stride_tok + 448 + r64).to(
                    tl.float32
                )
                ke, ko = tl.split(tl.reshape(kv_rope_in, (32, 2)))
                kv_rope_bf16 = tl.reshape(
                    tl.join(ke * cos - ko * sin, ke * sin + ko * cos), (64,)
                ).to(tl.bfloat16)

                kv_512 = (
                    tl.load(kv_ptr + tok * kv_stride_tok + c512)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                if KV_MXFP8:
                    kv_n16x32 = tl.reshape(kv_512, (16, 32))
                    an = tl.maximum(tl.max(tl.abs(kv_n16x32), axis=1), 1e-4)
                    en = tl.ceil(tl.log2(an * (1.0 / 448.0)))
                    qn = tl.reshape(
                        tl.clamp(
                            kv_n16x32 * tl.math.exp2(-en)[:, None], -448.0, 448.0
                        ),
                        (512,),
                    ).to(tl.float8e4nv)
                    tl.store(
                        (blk_base + pos_in_blk * 512).to(tl.pointer_type(tl.float8e4nv))
                        + c512,
                        qn,
                        mask=c512 < 448,
                    )
                    kv_r2x32 = tl.reshape(kv_rope_bf16.to(tl.float32), (2, 32))
                    ar = tl.maximum(tl.max(tl.abs(kv_r2x32), axis=1), 1e-4)
                    er = tl.ceil(tl.log2(ar * (1.0 / 448.0)))
                    qr_kv = tl.reshape(
                        tl.clamp(
                            kv_r2x32 * tl.math.exp2(-er)[:, None], -448.0, 448.0
                        ),
                        (64,),
                    ).to(tl.float8e4nv)
                    tl.store(
                        (blk_base + pos_in_blk * 512 + 448).to(
                            tl.pointer_type(tl.float8e4nv)
                        )
                        + r64,
                        qr_kv,
                    )
                    sc_base = blk_base + CACHE_BLOCK_SIZE * 512 + pos_in_blk * 16
                    b16 = tl.arange(0, 16)
                    tl.store(
                        sc_base + b16,
                        tl.clamp(en + 127.0, 0.0, 255.0).to(tl.uint8),
                        mask=b16 < 14,
                    )
                    tl.store(
                        sc_base + 14 + tl.arange(0, 2),
                        tl.clamp(er + 127.0, 0.0, 255.0).to(tl.uint8),
                    )
                else:
                    kv_8x64 = tl.reshape(kv_512, (8, 64))
                    a8 = tl.maximum(tl.max(tl.abs(kv_8x64), axis=1), 1e-4)
                    e8 = tl.ceil(tl.log2(a8 * (1.0 / 448.0)))
                    q8 = tl.reshape(
                        tl.clamp(kv_8x64 * tl.math.exp2(-e8)[:, None], -448.0, 448.0),
                        (512,),
                    ).to(tl.float8e4nv)
                    tl.store(
                        (blk_base + pos_in_blk * 576).to(tl.pointer_type(tl.float8e4nv))
                        + c512,
                        q8,
                        mask=c512 < 448,
                    )
                    tl.store(
                        (blk_base + pos_in_blk * 576 + 448).to(
                            tl.pointer_type(tl.bfloat16)
                        )
                        + r64,
                        kv_rope_bf16,
                    )
                    b8 = tl.arange(0, 8)
                    enc8 = tl.where(
                        b8 < 7, tl.clamp(e8 + 127.0, 0.0, 255.0).to(tl.uint8), 0
                    )
                    tl.store(
                        blk_base + CACHE_BLOCK_SIZE * 576 + pos_in_blk * 8 + b8, enc8
                    )


def hca_kv_only_insert(
    kv: torch.Tensor,
    swa_kc_2d: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    cache_block_size: int,
    kv_mxfp8: bool = False,
) -> None:
    """Launch Triton KV-only RoPE + FP8 quant + paged insert into SWA KV cache."""
    num_tokens = int(slot_mapping.shape[0])
    if num_tokens <= 0:
        return
    tpc = 4
    _hca_kv_only_insert_kernel[(triton.cdiv(num_tokens, tpc),)](
        kv,
        swa_kc_2d,
        slot_mapping,
        positions,
        cos_sin_cache,
        kv.stride(0),
        cos_sin_cache.stride(0),
        swa_kc_2d.stride(0),
        num_tokens,
        CACHE_BLOCK_SIZE=cache_block_size,
        KV_MXFP8=kv_mxfp8,
        TOKENS_PER_CTA=tpc,
        num_warps=4,
    )


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _hca_fused_vha_ut_kernel(
    heads: int,
    rank_vha: int,
    swa_blk_sz: int,
    comp_blk_sz: int,
    sm_scale: float,
    q_eps: float,
    block_I: int = 32,
    threads: int = 256,
):
    """Fused QNorm+RoPE -> SWA+C128 Sparse MLA -> VHA U^T @ O + FP8 RDMA send-slot pack."""
    rows, n_swa_blk, swa_stride = T.dynamic("rows, n_swa_blk, swa_stride")
    n_comp_blk, comp_stride = T.dynamic("n_comp_blk, comp_stride")
    max_swa, max_comp, max_pos = T.dynamic("max_swa, max_comp, max_pos")
    scale_log2 = sm_scale * LOG2E
    BI = block_I
    segs = DATA_BYTES // 16
    data_copies = BI * segs
    data_iters = tilelang.cdiv(data_copies, threads)
    FP8_MAX = 448.0

    @T.macro
    def stage_kv(KV, blk_sz, idx_arr, row, base, valid_len, slots_buf, staged_d, staged_s, tx):
        for i in T.Parallel(BI):
            pos_k = base + i
            slots_buf[i] = T.if_then_else(
                pos_k < valid_len, idx_arr[row, T.min(pos_k, valid_len - 1)], -1
            )
        T.sync_threads()
        for k in T.unroll(data_iters):
            e = k * threads + tx
            if e < data_copies:
                ri = e // segs
                si = e % segs
                sl = slots_buf[ri]
                s_pos = T.max(sl, 0)
                T.ptx_cp_async(
                    T.access_ptr(staged_d[ri, si * 16], "w", 16),
                    T.access_ptr(
                        KV[s_pos // blk_sz, (s_pos % blk_sz) * DATA_BYTES + si * 16],
                        "r",
                        16,
                    ),
                    16,
                    sl >= 0,
                )
        if tx < BI:
            sl = slots_buf[tx]
            s_pos = T.max(sl, 0)
            T.ptx_cp_async(
                T.access_ptr(staged_s[tx, 0], "w", 8),
                T.access_ptr(
                    KV[s_pos // blk_sz, blk_sz * DATA_BYTES + (s_pos % blk_sz) * SCALE_BYTES],
                    "r",
                    8,
                ),
                8,
                sl >= 0,
            )
        T.ptx_commit_group()

    @T.macro
    def dequant_k(K_bf16, staged_fp8, staged_bf16, staged_s):
        for i, d in T.Parallel(BI, NOPE_DIM):
            sc_f = T.reinterpret(
                T.float32, T.cast(staged_s[i, d // 64], T.uint32) << 23
            )
            K_bf16[i, d] = T.cast(
                T.cast(staged_fp8[i, d], T.float32) * sc_f, T.bfloat16
            )
        for i, d in T.Parallel(BI, ROPE_DIM):
            K_bf16[i, NOPE_DIM + d] = staged_bf16[i, 224 + d]

    @T.macro
    def compute_tile(
        Q_buf, K_bf16, P_shared, cur_slots, acc_s, acc_o, m_val, l_val, m_prev, alpha, rs
    ):
        T.gemm(
            Q_buf,
            K_bf16,
            acc_s,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow,
            clear_accum=True,
        )
        for h, i in T.Parallel(heads, BI):
            acc_s[h, i] = T.if_then_else(
                cur_slots[i] >= 0, acc_s[h, i] * scale_log2, -T.infinity(T.float32)
            )
        T.copy(m_val, m_prev)
        T.reduce_max(acc_s, m_val, dim=1, clear=True)
        for h in T.Parallel(heads):
            m_val[h] = T.max(m_val[h], m_prev[h])
            alpha[h] = T.exp2(m_prev[h] - m_val[h])
        for h, i in T.Parallel(heads, BI):
            acc_s[h, i] = T.if_then_else(
                cur_slots[i] >= 0, T.exp2(acc_s[h, i] - m_val[h]), 0.0
            )
        T.reduce_sum(acc_s, rs, dim=1)
        for h in T.Parallel(heads):
            l_val[h] = l_val[h] * alpha[h] + rs[h]
        for h, d in T.Parallel(heads, HEAD_DIM):
            acc_o[h, d] = acc_o[h, d] * alpha[h]
        T.copy(acc_s, P_shared)
        T.gemm(P_shared, K_bf16, acc_o, policy=T.GemmWarpPolicy.FullRow)

    @T.prim_func
    def hca_fused_vha_ut(
        Q_in: T.Tensor((rows, heads, HEAD_DIM), T.bfloat16),
        Pos: T.Tensor((rows,), T.int64),
        CosSin: T.Tensor((max_pos, ROPE_DIM), T.float32),
        SWA_KV: T.StridedTensor(
            (n_swa_blk, swa_blk_sz * REC_BYTES), (swa_stride, 1), T.uint8
        ),
        SWA_IDX: T.Tensor((rows, max_swa), T.int32),
        SWA_LENS: T.Tensor((rows,), T.int32),
        COMP_KV: T.StridedTensor(
            (n_comp_blk, comp_blk_sz * REC_BYTES), (comp_stride, 1), T.uint8
        ),
        COMP_IDX: T.Tensor((rows, max_comp), T.int32),
        COMP_LENS: T.Tensor((rows,), T.int32),
        Sinks: T.Tensor((heads,), T.float32),
        U_T: T.Tensor((rank_vha, heads), T.bfloat16),
        Output: T.Tensor((rows, heads, HEAD_DIM), T.bfloat16),
        SendFP8: T.Tensor((rows, rank_vha, HEAD_DIM), T.float8_e4m3fn),
        SendSC: T.Tensor((rows, 4, rank_vha), T.float32),
    ):
        with T.Kernel(rows, threads=threads) as row:
            Q_s = T.alloc_shared((heads, HEAD_DIM), T.bfloat16)
            K_bf16 = T.alloc_shared((BI, HEAD_DIM), T.bfloat16)
            P_shared = T.alloc_shared((heads, BI), T.bfloat16)
            staged_d = T.alloc_shared((BI, DATA_BYTES), T.uint8)
            staged_fp8 = T.view(staged_d, (BI, DATA_BYTES), T.float8_e4m3fn)
            staged_bf16 = T.view(staged_d, (BI, DATA_BYTES // 2), T.bfloat16)
            staged_s = T.alloc_shared((BI, 8), T.uint8)
            slots_cur = T.alloc_shared((BI,), T.int32)
            slots_nxt = T.alloc_shared((BI,), T.int32)
            U_s = T.alloc_shared((rank_vha, heads), T.bfloat16)
            cs_s = T.alloc_shared((ROPE_DIM,), T.float32)

            acc_s = T.alloc_fragment((heads, BI), T.float32)
            acc_o = T.alloc_fragment((heads, HEAD_DIM), T.float32)
            m_val = T.alloc_fragment((heads,), T.float32)
            l_val = T.alloc_fragment((heads,), T.float32)
            m_prev = T.alloc_fragment((heads,), T.float32)
            alpha = T.alloc_fragment((heads,), T.float32)
            rs = T.alloc_fragment((heads,), T.float32)
            q_loc = T.alloc_local((16,), T.float32)

            tx = T.get_thread_binding()
            n_swa = SWA_LENS[row]
            n_comp = COMP_LENS[row]
            swa_chunks = T.ceildiv(n_swa, BI)
            comp_chunks = T.ceildiv(n_comp, BI)

            # Prefetch chunk 0 overlapped with QNorm+RoPE
            if swa_chunks > 0:
                stage_kv(
                    SWA_KV,
                    swa_blk_sz,
                    SWA_IDX,
                    row,
                    0,
                    n_swa,
                    slots_nxt,
                    staged_d,
                    staged_s,
                    tx,
                )
            elif comp_chunks > 0:
                stage_kv(
                    COMP_KV,
                    comp_blk_sz,
                    COMP_IDX,
                    row,
                    0,
                    n_comp,
                    slots_nxt,
                    staged_d,
                    staged_s,
                    tx,
                )

            p_row = Pos[row]
            if tx < ROPE_DIM:
                cs_s[tx] = CosSin[p_row, tx]
            for h in T.Parallel(heads):
                m_val[h] = Sinks[h] * LOG2E
                l_val[h] = 1.0
            T.fill(acc_o, 0.0)
            T.sync_threads()

            # Warp-Direct Global->Reg->Q_s QNorm + GPT-J RoPE (8 warps x 4 heads/warp, 16 elems/lane)
            warp_id = tx // 32
            lane_id = tx % 32
            d0 = lane_id * 16
            for h_iter in T.unroll(4):
                hh = warp_id * 4 + h_iter
                ss = T.alloc_var(T.float32, init=0.0)
                for k in T.unroll(16):
                    v = T.cast(Q_in[row, hh, d0 + k], T.float32)
                    q_loc[k] = v
                    ss = ss + v * v
                ss = ss + T.shfl_xor(ss, 1)
                ss = ss + T.shfl_xor(ss, 2)
                ss = ss + T.shfl_xor(ss, 4)
                ss = ss + T.shfl_xor(ss, 8)
                ss = ss + T.shfl_xor(ss, 16)
                inv_rms = T.rsqrt(ss * (1.0 / 512.0) + q_eps)
                if lane_id < 28:
                    for k in T.unroll(16):
                        Q_s[hh, d0 + k] = T.cast(q_loc[k] * inv_rms, T.bfloat16)
                else:
                    r_base = (lane_id - 28) * 8
                    for k in T.unroll(8):
                        v0 = q_loc[2 * k] * inv_rms
                        v1 = q_loc[2 * k + 1] * inv_rms
                        cv = cs_s[r_base + k]
                        sv = cs_s[32 + r_base + k]
                        Q_s[hh, d0 + 2 * k] = T.cast(v0 * cv - v1 * sv, T.bfloat16)
                        Q_s[hh, d0 + 2 * k + 1] = T.cast(v0 * sv + v1 * cv, T.bfloat16)
            T.sync_threads()

            for c in T.serial(swa_chunks):
                T.ptx_wait_group(0)
                T.sync_threads()
                for i in T.Parallel(BI):
                    slots_cur[i] = slots_nxt[i]
                dequant_k(K_bf16, staged_fp8, staged_bf16, staged_s)
                T.sync_threads()
                if c + 1 < swa_chunks:
                    stage_kv(
                        SWA_KV,
                        swa_blk_sz,
                        SWA_IDX,
                        row,
                        (c + 1) * BI,
                        n_swa,
                        slots_nxt,
                        staged_d,
                        staged_s,
                        tx,
                    )
                elif comp_chunks > 0:
                    stage_kv(
                        COMP_KV,
                        comp_blk_sz,
                        COMP_IDX,
                        row,
                        0,
                        n_comp,
                        slots_nxt,
                        staged_d,
                        staged_s,
                        tx,
                    )
                compute_tile(
                    Q_s, K_bf16, P_shared, slots_cur, acc_s, acc_o, m_val, l_val, m_prev, alpha, rs
                )
                T.sync_threads()

            for c in T.serial(comp_chunks):
                T.ptx_wait_group(0)
                T.sync_threads()
                for i in T.Parallel(BI):
                    slots_cur[i] = slots_nxt[i]
                dequant_k(K_bf16, staged_fp8, staged_bf16, staged_s)
                T.sync_threads()
                if c + 1 < comp_chunks:
                    stage_kv(
                        COMP_KV,
                        comp_blk_sz,
                        COMP_IDX,
                        row,
                        (c + 1) * BI,
                        n_comp,
                        slots_nxt,
                        staged_d,
                        staged_s,
                        tx,
                    )
                compute_tile(
                    Q_s, K_bf16, P_shared, slots_cur, acc_s, acc_o, m_val, l_val, m_prev, alpha, rs
                )
                T.sync_threads()

            for h in T.Parallel(heads):
                l_val[h] = 1.0 / l_val[h]
            for h, d in T.Parallel(heads, HEAD_DIM):
                o_v = T.cast(acc_o[h, d] * l_val[h], T.bfloat16)
                Output[row, h, d] = o_v
                Q_s[h, d] = o_v
            for r, h in T.Parallel(rank_vha, heads):
                U_s[r, h] = U_T[r, h]
            T.sync_threads()

            z_frag = T.alloc_fragment((rank_vha, HEAD_DIM), T.float32)
            T.gemm(U_s, Q_s, z_frag, policy=T.GemmWarpPolicy.FullRow, clear_accum=True)
            z_s = T.view(K_bf16, (rank_vha, HEAD_DIM), T.float32)
            for r, d in T.Parallel(rank_vha, HEAD_DIM):
                z_s[r, d] = z_frag[r, d]
            T.sync_threads()

            sc_s = T.view(P_shared, (heads // 2, BI), T.float32)
            rg = tx // 4
            lane4 = tx % 4
            if rg < rank_vha * 4:
                rr = rg // 4
                gg = rg % 4
                d0 = gg * 128 + lane4 * 32
                mx = T.alloc_var(T.float32, init=1e-10)
                for k in T.unroll(32):
                    mx = T.max(mx, T.abs(z_s[rr, d0 + k]))
                mx = T.max(mx, T.shfl_xor(mx, 1))
                mx = T.max(mx, T.shfl_xor(mx, 2))
                sc = mx * (1.0 / FP8_MAX)
                inv_sc = 1.0 / sc
                if lane4 == 0:
                    sc_s[gg, rr] = sc
                for k in T.unroll(32):
                    staged_fp8[rr, d0 + k] = T.cast(
                        T.clamp(z_s[rr, d0 + k] * inv_sc, -FP8_MAX, FP8_MAX),
                        T.float8_e4m3fn,
                    )
            T.sync_threads()
            for r, d in T.Parallel(rank_vha, HEAD_DIM):
                SendFP8[row, r, d] = staged_fp8[r, d]
            for g, r in T.Parallel(4, rank_vha):
                SendSC[row, g, r] = sc_s[g, r]

    return hca_fused_vha_ut


@functools.lru_cache(maxsize=16)
def _get_hca_fused_kernel(
    heads: int,
    rank_vha: int,
    swa_blk_sz: int,
    comp_blk_sz: int,
    sm_scale: float,
    q_eps: float,
):
    return _hca_fused_vha_ut_kernel(
        heads,
        rank_vha,
        swa_blk_sz,
        comp_blk_sz,
        sm_scale,
        q_eps,
    )


def hca_fused_qnorm_vha_send(
    q_raw_sl: torch.Tensor,
    pos_sl: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    swa_kc_2d: torch.Tensor,
    swa_idx_sl: torch.Tensor,
    swa_lens_sl: torch.Tensor,
    comp_kc_2d: torch.Tensor,
    comp_idx_sl: torch.Tensor,
    comp_lens_sl: torch.Tensor,
    sinks: torch.Tensor,
    u_t: torch.Tensor,
    out_sl: torch.Tensor,
    send_addr: int,
    swa_blk_sz: int,
    comp_blk_sz: int,
    sm_scale: float,
    q_eps: float,
) -> None:
    """Run single-pass TileLang HCA + QNorm/RoPE + VHA U^T packing directly to send_addr."""
    from .sp_prefill import ptr_as_cuda_tensor

    s_rows, heads, _ = q_raw_sl.shape
    rank_vha = int(u_t.shape[0])
    dev = q_raw_sl.device
    pos_i64 = pos_sl if pos_sl.dtype == torch.int64 else pos_sl.to(torch.int64)
    q_bytes = s_rows * rank_vha * HEAD_DIM
    send_fp8 = ptr_as_cuda_tensor(
        send_addr, (s_rows, rank_vha, HEAD_DIM), torch.float8_e4m3fn, dev
    )
    send_sc = ptr_as_cuda_tensor(
        send_addr + q_bytes, (s_rows, 4, rank_vha), torch.float32, dev
    )
    swa_kc_view = swa_kc_2d[:, : swa_blk_sz * REC_BYTES]
    comp_kc_view = comp_kc_2d[:, : comp_blk_sz * REC_BYTES]
    kern = _get_hca_fused_kernel(
        int(heads),
        rank_vha,
        int(swa_blk_sz),
        int(comp_blk_sz),
        float(sm_scale),
        float(q_eps),
    )
    kern(
        q_raw_sl,
        pos_i64,
        cos_sin_cache,
        swa_kc_view,
        swa_idx_sl,
        swa_lens_sl,
        comp_kc_view,
        comp_idx_sl,
        comp_lens_sl,
        sinks,
        u_t,
        out_sl,
        send_fp8,
        send_sc,
    )
