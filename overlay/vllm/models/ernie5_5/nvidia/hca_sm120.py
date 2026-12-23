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


@triton.jit
def _hca_fill_flat_slots_kernel(
    swa_bt_ptr,
    comp_bt_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    req_meta_ptr,
    swa_slots_ptr,
    comp_slots_ptr,
    swa_bt_stride,
    comp_bt_stride,
    num_reqs,
    window_size,
    swa_blk_sz,
    comp_blk_sz,
    max_comp_cap,
    BLOCK: tl.constexpr,
):
    """Map active logical SWA and C128A positions to flat physical slot lists."""
    r = tl.program_id(0)
    b = tl.program_id(1)
    if r >= num_reqs:
        return
    offs = b * BLOCK + tl.arange(0, BLOCK)

    seq_len = tl.load(seq_lens_ptr + r)
    q_start = tl.load(query_start_loc_ptr + r)
    q_end = tl.load(query_start_loc_ptr + r + 1)
    q_len = q_end - q_start
    pfx_len = tl.maximum(seq_len - q_len, 0)

    # req_meta layout: [4, num_reqs] = (swa_base, swa_cap, comp_base, comp_cap)
    swa_base = tl.load(req_meta_ptr + r)
    swa_cap = tl.load(req_meta_ptr + num_reqs + r)
    comp_base = tl.load(req_meta_ptr + 2 * num_reqs + r)
    comp_cap = tl.load(req_meta_ptr + 3 * num_reqs + r)

    swa_lo = tl.maximum(pfx_len - (window_size - 1), 0)
    swa_cnt = tl.maximum(seq_len - swa_lo, 0)
    m_swa = offs < swa_cap
    valid_swa = offs < swa_cnt
    pos_swa = swa_lo + offs
    blk_idx_s = tl.where(valid_swa, pos_swa // swa_blk_sz, 0)
    blk_num_s = tl.load(
        swa_bt_ptr + r * swa_bt_stride + blk_idx_s, mask=m_swa & valid_swa, other=0
    )
    slot_s = tl.where(valid_swa, blk_num_s * swa_blk_sz + (pos_swa % swa_blk_sz), -1)
    tl.store(swa_slots_ptr + swa_base + offs, slot_s, mask=m_swa)

    comp_cnt = tl.minimum(seq_len // 128, max_comp_cap)
    m_comp = offs < comp_cap
    valid_comp = offs < comp_cnt
    blk_idx_c = tl.where(valid_comp, offs // comp_blk_sz, 0)
    blk_num_c = tl.load(
        comp_bt_ptr + r * comp_bt_stride + blk_idx_c, mask=m_comp & valid_comp, other=0
    )
    slot_c = tl.where(valid_comp, blk_num_c * comp_blk_sz + (offs % comp_blk_sz), -1)
    tl.store(comp_slots_ptr + comp_base + offs, slot_c, mask=m_comp)


@triton.jit
def _hca_fill_token_ranges_kernel(
    token_to_req_ptr,
    is_valid_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_meta_ptr,
    swa_start_ptr,
    swa_lens_ptr,
    comp_start_ptr,
    comp_lens_ptr,
    num_tokens,
    num_reqs,
    window_size,
    max_comp_cap,
    BLOCK: tl.constexpr,
):
    """Compute per-token flat SWA/C128A start offsets and lengths."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_tokens
    valid = tl.load(is_valid_ptr + offs, mask=mask, other=0).to(tl.int1)
    r = tl.load(token_to_req_ptr + offs, mask=mask & valid, other=0)
    r_safe = tl.minimum(tl.maximum(r, 0), num_reqs - 1)

    seq_len = tl.load(seq_lens_ptr + r_safe, mask=mask & valid, other=0)
    q_start = tl.load(query_start_loc_ptr + r_safe, mask=mask & valid, other=0)
    q_end = tl.load(query_start_loc_ptr + r_safe + 1, mask=mask & valid, other=0)
    q_len = q_end - q_start
    pfx_len = tl.maximum(seq_len - q_len, 0)

    swa_base = tl.load(req_meta_ptr + r_safe, mask=mask & valid, other=0)
    comp_base = tl.load(req_meta_ptr + 2 * num_reqs + r_safe, mask=mask & valid, other=0)
    comp_cap = tl.load(req_meta_ptr + 3 * num_reqs + r_safe, mask=mask & valid, other=0)

    pos = pfx_len + (offs - q_start)
    swa_lo = tl.maximum(pfx_len - (window_size - 1), 0)
    start_pos = tl.maximum(pos - (window_size - 1), 0)
    s_start = tl.where(valid, swa_base + (start_pos - swa_lo), 0)
    s_len = tl.where(valid, (pos + 1) - start_pos, 0)

    pos_c = tl.load(positions_ptr + offs, mask=mask & valid, other=0).to(tl.int32)
    comp_lim = tl.minimum(tl.minimum(seq_len // 128, max_comp_cap), comp_cap)
    c_len = tl.where(valid, tl.minimum(tl.maximum((pos_c + 1) // 128, 0), comp_lim), 0)
    c_start = tl.where(valid, comp_base, 0)

    tl.store(swa_start_ptr + offs, s_start, mask=mask)
    tl.store(swa_lens_ptr + offs, s_len, mask=mask)
    tl.store(comp_start_ptr + offs, c_start, mask=mask)
    tl.store(comp_lens_ptr + offs, c_len, mask=mask)


@triton.jit
def _hca_expand_kv_bf16_kernel(
    kv_ptr,
    slots_ptr,
    out_bf16_ptr,
    kv_stride_blk,
    blk_sz: tl.constexpr,
    num_slots,
):
    """Expand paged FP8+UE8M0+BF16 HCA KV records into flat contiguous BF16."""
    idx = tl.program_id(0).to(tl.int64)
    if idx >= num_slots:
        return
    sl = tl.load(slots_ptr + idx).to(tl.int64)
    c512 = tl.arange(0, 512)
    if sl < 0:
        tl.store(out_bf16_ptr + idx * 512 + c512, tl.zeros((512,), dtype=tl.bfloat16))
        return
    blk = sl // blk_sz
    pos = sl % blk_sz
    base = kv_ptr + blk * kv_stride_blk
    data_off = pos * 576
    sc_off = blk_sz * 576 + pos * 8

    mask_n = c512 < 448
    fp8_vals = tl.load(
        (base + data_off).to(tl.pointer_type(tl.float8e4nv)) + c512,
        mask=mask_n,
        other=0.0,
    ).to(tl.float32)
    sc_idx = tl.minimum(c512 // 64, 6)
    sc_u8 = tl.load(base + sc_off + sc_idx, mask=mask_n, other=0).to(tl.uint32)
    sc_f = (sc_u8 << 23).to(tl.float32, bitcast=True)
    tl.store(
        out_bf16_ptr + idx * 512 + c512,
        (fp8_vals * sc_f).to(tl.bfloat16),
        mask=mask_n,
    )

    r64 = tl.arange(0, 64)
    rope_bf16 = tl.load((base + data_off + 448).to(tl.pointer_type(tl.bfloat16)) + r64)
    tl.store(out_bf16_ptr + idx * 512 + 448 + r64, rope_bf16)


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _hca_bf16_1tok_1sync_kernel(
    heads: int,
    rank_vha: int,
    sm_scale: float,
    q_eps: float,
    block_I: int = 32,
    threads: int = 256,
):
    """Fused QNorm+RoPE -> flat BF16 SWA+C128A HCA -> VHA U^T FP8 pack (2-stage BI=32, 1 sync/chunk)."""
    rows, n_swa_flat, n_comp_flat = T.dynamic("rows, n_swa_flat, n_comp_flat")
    max_pos = T.dynamic("max_pos")
    scale_log2 = sm_scale * LOG2E
    BI = block_I
    FP8_MAX = 448.0
    segs_per_row = HEAD_DIM // 8
    tile_copies = BI * segs_per_row
    copy_iters = tilelang.cdiv(tile_copies, threads)
    num_warps = threads // 32
    heads_per_warp = heads // num_warps
    quant_iters = tilelang.cdiv(rank_vha * 16, threads)

    @T.macro
    def stage_2d(K_flat, K_dst, start_idx, valid_end, tx):
        for k in T.unroll(copy_iters):
            e = k * threads + tx
            if e < tile_copies:
                ri = e // segs_per_row
                si = e % segs_per_row
                pos_k = start_idx + ri
                T.ptx_cp_async(
                    T.access_ptr(K_dst[ri, si * 8], "w", 8),
                    T.access_ptr(K_flat[T.min(pos_k, valid_end - 1), si * 8], "r", 8),
                    8,
                    pos_k < valid_end,
                )
        T.ptx_commit_group()

    @T.macro
    def compute_tile(
        Q_op, K_tile, P_shared, valid_cnt, acc_s, acc_o, m_val, l_val, m_prev, alpha, rs
    ):
        T.gemm(
            Q_op,
            K_tile,
            acc_s,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow,
            clear_accum=True,
        )
        for h, i in T.Parallel(heads, BI):
            acc_s[h, i] = T.if_then_else(
                i < valid_cnt, acc_s[h, i] * scale_log2, -T.infinity(T.float32)
            )
        T.copy(m_val, m_prev)
        T.reduce_max(acc_s, m_val, dim=1, clear=True)
        for h in T.Parallel(heads):
            m_val[h] = T.max(m_val[h], m_prev[h])
            alpha[h] = T.exp2(m_prev[h] - m_val[h])
        for h, i in T.Parallel(heads, BI):
            acc_s[h, i] = T.if_then_else(
                i < valid_cnt, T.exp2(acc_s[h, i] - m_val[h]), 0.0
            )
        T.reduce_sum(acc_s, rs, dim=1)
        for h in T.Parallel(heads):
            l_val[h] = l_val[h] * alpha[h] + rs[h]
        for h, d in T.Parallel(heads, HEAD_DIM):
            acc_o[h, d] = acc_o[h, d] * alpha[h]
        T.copy(acc_s, P_shared)
        T.gemm(P_shared, K_tile, acc_o, policy=T.GemmWarpPolicy.FullRow)

    @T.prim_func
    def hca_bf16_1tok_1sync(
        Q_in: T.Tensor((rows, heads, HEAD_DIM), T.bfloat16),
        Pos: T.Tensor((rows,), T.int64),
        CosSin: T.Tensor((max_pos, ROPE_DIM), T.float32),
        SWA_BF16: T.Tensor((n_swa_flat, HEAD_DIM), T.bfloat16),
        SWA_START: T.Tensor((rows,), T.int32),
        SWA_LENS: T.Tensor((rows,), T.int32),
        COMP_BF16: T.Tensor((n_comp_flat, HEAD_DIM), T.bfloat16),
        COMP_START: T.Tensor((rows,), T.int32),
        COMP_LENS: T.Tensor((rows,), T.int32),
        Sinks: T.Tensor((heads,), T.float32),
        U_T: T.Tensor((rank_vha, heads), T.bfloat16),
        Output: T.Tensor((rows, heads, HEAD_DIM), T.bfloat16),
        SendFP8: T.Tensor((rows, rank_vha, HEAD_DIM), T.float8_e4m3fn),
        SendSC: T.Tensor((rows, 4, rank_vha), T.float32),
    ):
        with T.Kernel(rows, threads=threads) as row:
            K0 = T.alloc_shared((BI, HEAD_DIM), T.bfloat16)  # 32 KiB (aliased Q_s)
            K1 = T.alloc_shared((BI, HEAD_DIM), T.bfloat16)  # 32 KiB
            Q_s = K0
            P_shared = T.alloc_shared((heads, BI), T.bfloat16)  # 2 KiB
            U_s = T.alloc_shared((rank_vha, heads), T.bfloat16)  # 1 KiB
            cs_s = T.alloc_shared((ROPE_DIM,), T.float32)

            acc_s = T.alloc_fragment((heads, BI), T.float32)
            acc_o = T.alloc_fragment((heads, HEAD_DIM), T.float32)
            m_val = T.alloc_fragment((heads,), T.float32)
            l_val = T.alloc_fragment((heads,), T.float32)
            m_prev = T.alloc_fragment((heads,), T.float32)
            alpha = T.alloc_fragment((heads,), T.float32)
            rs = T.alloc_fragment((heads,), T.float32)
            q_loc = T.alloc_local((16,), T.float32)
            Q_frag = T.alloc_fragment((heads, HEAD_DIM), T.bfloat16)

            tx = T.get_thread_binding()
            swa_s0 = SWA_START[row]
            n_swa = SWA_LENS[row]
            comp_s0 = COMP_START[row]
            n_comp = COMP_LENS[row]
            swa_chunks = T.ceildiv(n_swa, BI)
            comp_chunks = T.ceildiv(n_comp, BI)

            p_row = Pos[row]
            if tx < ROPE_DIM:
                cs_s[tx] = CosSin[p_row, tx]
            for h in T.Parallel(heads):
                m_val[h] = Sinks[h] * LOG2E
                l_val[h] = 1.0
            T.fill(acc_o, 0.0)
            T.sync_threads()

            warp_id = tx // 32
            lane_id = tx % 32
            d0 = lane_id * 16
            for h_iter in T.unroll(heads_per_warp):
                hh = warp_id * heads_per_warp + h_iter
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
            T.copy(Q_s, Q_frag)
            T.sync_threads()

            if swa_chunks > 0:
                stage_2d(SWA_BF16, K0, swa_s0, swa_s0 + n_swa, tx)
            elif comp_chunks > 0:
                stage_2d(COMP_BF16, K0, comp_s0, comp_s0 + n_comp, tx)

            total_chunks = swa_chunks + comp_chunks
            for idx_c in T.serial(total_chunks):
                T.ptx_wait_group(0)
                T.sync_threads()
                nxt = idx_c + 1
                if nxt < total_chunks:
                    if nxt < swa_chunks:
                        if (nxt & 1) == 0:
                            stage_2d(
                                SWA_BF16, K0, swa_s0 + nxt * BI, swa_s0 + n_swa, tx
                            )
                        else:
                            stage_2d(
                                SWA_BF16, K1, swa_s0 + nxt * BI, swa_s0 + n_swa, tx
                            )
                    else:
                        nc = nxt - swa_chunks
                        if (nxt & 1) == 0:
                            stage_2d(
                                COMP_BF16, K0, comp_s0 + nc * BI, comp_s0 + n_comp, tx
                            )
                        else:
                            stage_2d(
                                COMP_BF16, K1, comp_s0 + nc * BI, comp_s0 + n_comp, tx
                            )
                vcnt = T.if_then_else(
                    idx_c < swa_chunks,
                    T.min(BI, n_swa - idx_c * BI),
                    T.min(BI, n_comp - (idx_c - swa_chunks) * BI),
                )
                if (idx_c & 1) == 0:
                    compute_tile(
                        Q_frag,
                        K0,
                        P_shared,
                        vcnt,
                        acc_s,
                        acc_o,
                        m_val,
                        l_val,
                        m_prev,
                        alpha,
                        rs,
                    )
                else:
                    compute_tile(
                        Q_frag,
                        K1,
                        P_shared,
                        vcnt,
                        acc_s,
                        acc_o,
                        m_val,
                        l_val,
                        m_prev,
                        alpha,
                        rs,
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
            z_s = T.view(K1, (rank_vha, HEAD_DIM), T.float32)
            for r, d in T.Parallel(rank_vha, HEAD_DIM):
                z_s[r, d] = z_frag[r, d]
            T.sync_threads()

            staged_fp8 = T.view(K0, (BI * 2, HEAD_DIM), T.float8_e4m3fn)
            sc_s = T.view(P_shared, (heads // 2, BI), T.float32)
            for qi in T.unroll(quant_iters):
                tid = qi * threads + tx
                rg = tid // 4
                lane4 = tid % 4
                if rg < rank_vha * 4:
                    rr = rg // 4
                    gg = rg % 4
                    dd0 = gg * 128 + lane4 * 32
                    mx = T.alloc_var(T.float32, init=1e-10)
                    for k in T.unroll(32):
                        mx = T.max(mx, T.abs(z_s[rr, dd0 + k]))
                    mx = T.max(mx, T.shfl_xor(mx, 1))
                    mx = T.max(mx, T.shfl_xor(mx, 2))
                    sc = mx * (1.0 / FP8_MAX)
                    inv_sc = 1.0 / sc
                    if lane4 == 0:
                        sc_s[gg, rr] = sc
                    for k in T.unroll(32):
                        staged_fp8[rr, dd0 + k] = T.cast(
                            T.clamp(z_s[rr, dd0 + k] * inv_sc, -FP8_MAX, FP8_MAX),
                            T.float8_e4m3fn,
                        )
            T.sync_threads()
            for r, d in T.Parallel(rank_vha, HEAD_DIM):
                SendFP8[row, r, d] = staged_fp8[r, d]
            for g, r in T.Parallel(4, rank_vha):
                SendSC[row, g, r] = sc_s[g, r]

    return hca_bf16_1tok_1sync


@functools.lru_cache(maxsize=16)
def _get_hca_bf16_kernel(
    heads: int,
    rank_vha: int,
    sm_scale: float,
    q_eps: float,
):
    return _hca_bf16_1tok_1sync_kernel(heads, rank_vha, sm_scale, q_eps)


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def _hca_bf16_local_64h_kernel(
    total_heads: int,
    sm_scale: float,
    q_eps: float,
    heads_per_cta: int = 32,
    block_I: int = 32,
    threads: int = 256,
):
    """Rank-local 64-head BF16 SWA+C128A HCA prefill kernel (2x32h CTAs/row, 0 RDMA staging)."""
    assert total_heads % heads_per_cta == 0
    head_blocks = total_heads // heads_per_cta
    heads = heads_per_cta
    rows, n_swa_flat, n_comp_flat = T.dynamic("rows, n_swa_flat, n_comp_flat")
    max_pos = T.dynamic("max_pos")
    scale_log2 = sm_scale * LOG2E
    BI = block_I
    segs_per_row = HEAD_DIM // 8
    tile_copies = BI * segs_per_row
    copy_iters = tilelang.cdiv(tile_copies, threads)
    num_warps = threads // 32
    heads_per_warp = heads // num_warps

    @T.macro
    def stage_2d(K_flat, K_dst, start_idx, valid_end, tx):
        for k in T.unroll(copy_iters):
            e = k * threads + tx
            if e < tile_copies:
                ri = e // segs_per_row
                si = e % segs_per_row
                pos_k = start_idx + ri
                T.ptx_cp_async(
                    T.access_ptr(K_dst[ri, si * 8], "w", 8),
                    T.access_ptr(K_flat[T.min(pos_k, valid_end - 1), si * 8], "r", 8),
                    8,
                    pos_k < valid_end,
                )
        T.ptx_commit_group()

    @T.macro
    def compute_tile(
        Q_op, K_tile, P_shared, valid_cnt, acc_s, acc_o, m_val, l_val, m_prev, alpha, rs
    ):
        T.gemm(
            Q_op,
            K_tile,
            acc_s,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow,
            clear_accum=True,
        )
        for h, i in T.Parallel(heads, BI):
            acc_s[h, i] = T.if_then_else(
                i < valid_cnt, acc_s[h, i] * scale_log2, -T.infinity(T.float32)
            )
        T.copy(m_val, m_prev)
        T.reduce_max(acc_s, m_val, dim=1, clear=True)
        for h in T.Parallel(heads):
            m_val[h] = T.max(m_val[h], m_prev[h])
            alpha[h] = T.exp2(m_prev[h] - m_val[h])
        for h, i in T.Parallel(heads, BI):
            acc_s[h, i] = T.if_then_else(
                i < valid_cnt, T.exp2(acc_s[h, i] - m_val[h]), 0.0
            )
        T.reduce_sum(acc_s, rs, dim=1)
        for h in T.Parallel(heads):
            l_val[h] = l_val[h] * alpha[h] + rs[h]
        for h, d in T.Parallel(heads, HEAD_DIM):
            acc_o[h, d] = acc_o[h, d] * alpha[h]
        T.copy(acc_s, P_shared)
        T.gemm(P_shared, K_tile, acc_o, policy=T.GemmWarpPolicy.FullRow)

    @T.prim_func
    def hca_bf16_local_64h(
        Q_in: T.Tensor((rows, total_heads, HEAD_DIM), T.bfloat16),
        Pos: T.Tensor((rows,), T.int64),
        CosSin: T.Tensor((max_pos, ROPE_DIM), T.float32),
        SWA_BF16: T.Tensor((n_swa_flat, HEAD_DIM), T.bfloat16),
        SWA_START: T.Tensor((rows,), T.int32),
        SWA_LENS: T.Tensor((rows,), T.int32),
        COMP_BF16: T.Tensor((n_comp_flat, HEAD_DIM), T.bfloat16),
        COMP_START: T.Tensor((rows,), T.int32),
        COMP_LENS: T.Tensor((rows,), T.int32),
        Sinks: T.Tensor((total_heads,), T.float32),
        Output: T.Tensor((rows, total_heads, HEAD_DIM), T.bfloat16),
    ):
        with T.Kernel(head_blocks, rows, threads=threads) as (hb, row):
            K0 = T.alloc_shared((BI, HEAD_DIM), T.bfloat16)
            K1 = T.alloc_shared((BI, HEAD_DIM), T.bfloat16)
            Q_s = K0
            P_shared = T.alloc_shared((heads, BI), T.bfloat16)
            cs_s = T.alloc_shared((ROPE_DIM,), T.float32)

            acc_s = T.alloc_fragment((heads, BI), T.float32)
            acc_o = T.alloc_fragment((heads, HEAD_DIM), T.float32)
            m_val = T.alloc_fragment((heads,), T.float32)
            l_val = T.alloc_fragment((heads,), T.float32)
            m_prev = T.alloc_fragment((heads,), T.float32)
            alpha = T.alloc_fragment((heads,), T.float32)
            rs = T.alloc_fragment((heads,), T.float32)
            q_loc = T.alloc_local((16,), T.float32)
            Q_frag = T.alloc_fragment((heads, HEAD_DIM), T.bfloat16)

            tx = T.get_thread_binding()
            h_off = hb * heads
            swa_s0 = SWA_START[row]
            n_swa = SWA_LENS[row]
            comp_s0 = COMP_START[row]
            n_comp = COMP_LENS[row]
            swa_chunks = T.ceildiv(n_swa, BI)
            comp_chunks = T.ceildiv(n_comp, BI)

            p_row = Pos[row]
            if tx < ROPE_DIM:
                cs_s[tx] = CosSin[p_row, tx]
            for h in T.Parallel(heads):
                m_val[h] = Sinks[h_off + h] * LOG2E
                l_val[h] = 1.0
            T.fill(acc_o, 0.0)
            T.sync_threads()

            warp_id = tx // 32
            lane_id = tx % 32
            d0 = lane_id * 16
            for h_iter in T.unroll(heads_per_warp):
                hh = warp_id * heads_per_warp + h_iter
                ss = T.alloc_var(T.float32, init=0.0)
                for k in T.unroll(16):
                    v = T.cast(Q_in[row, h_off + hh, d0 + k], T.float32)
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
            T.copy(Q_s, Q_frag)
            T.sync_threads()

            if swa_chunks > 0:
                stage_2d(SWA_BF16, K0, swa_s0, swa_s0 + n_swa, tx)
            elif comp_chunks > 0:
                stage_2d(COMP_BF16, K0, comp_s0, comp_s0 + n_comp, tx)

            total_chunks = swa_chunks + comp_chunks
            for idx_c in T.serial(total_chunks):
                T.ptx_wait_group(0)
                T.sync_threads()
                nxt = idx_c + 1
                if nxt < total_chunks:
                    if nxt < swa_chunks:
                        if (nxt & 1) == 0:
                            stage_2d(
                                SWA_BF16, K0, swa_s0 + nxt * BI, swa_s0 + n_swa, tx
                            )
                        else:
                            stage_2d(
                                SWA_BF16, K1, swa_s0 + nxt * BI, swa_s0 + n_swa, tx
                            )
                    else:
                        nc = nxt - swa_chunks
                        if (nxt & 1) == 0:
                            stage_2d(
                                COMP_BF16, K0, comp_s0 + nc * BI, comp_s0 + n_comp, tx
                            )
                        else:
                            stage_2d(
                                COMP_BF16, K1, comp_s0 + nc * BI, comp_s0 + n_comp, tx
                            )
                vcnt = T.if_then_else(
                    idx_c < swa_chunks,
                    T.min(BI, n_swa - idx_c * BI),
                    T.min(BI, n_comp - (idx_c - swa_chunks) * BI),
                )
                if (idx_c & 1) == 0:
                    compute_tile(
                        Q_frag,
                        K0,
                        P_shared,
                        vcnt,
                        acc_s,
                        acc_o,
                        m_val,
                        l_val,
                        m_prev,
                        alpha,
                        rs,
                    )
                else:
                    compute_tile(
                        Q_frag,
                        K1,
                        P_shared,
                        vcnt,
                        acc_s,
                        acc_o,
                        m_val,
                        l_val,
                        m_prev,
                        alpha,
                        rs,
                    )
            T.sync_threads()

            for h in T.Parallel(heads):
                l_val[h] = 1.0 / l_val[h]
            for h, d in T.Parallel(heads, HEAD_DIM):
                Output[row, h_off + h, d] = T.cast(
                    acc_o[h, d] * l_val[h], T.bfloat16
                )

    return hca_bf16_local_64h


@functools.lru_cache(maxsize=16)
def _get_hca_bf16_local_64h_kernel(
    total_heads: int,
    sm_scale: float,
    q_eps: float,
):
    return _hca_bf16_local_64h_kernel(total_heads, sm_scale, q_eps)


_HCA_BF16_WORKSPACE: dict[tuple[torch.device, str], torch.Tensor] = {}


def _get_hca_bf16_workspace(
    device: torch.device, tag: str, min_rows: int
) -> torch.Tensor:
    key = (device, tag)
    buf = _HCA_BF16_WORKSPACE.get(key)
    need = max(min_rows, 1)
    if buf is None or buf.shape[0] < need:
        cap = max(need, 1024)
        buf = torch.empty((cap, HEAD_DIM), dtype=torch.bfloat16, device=device)
        _HCA_BF16_WORKSPACE[key] = buf
    return buf[:need]


def build_hca_bf16_plan(
    swa_meta,
    flashmla_meta,
    positions: torch.Tensor,
    swa_blk_sz: int,
    comp_blk_sz: int,
    num_tokens: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build or fetch cached per-step contiguous SWA+C128A slot lists and token ranges."""
    cache = getattr(swa_meta, "flashinfer_sparse_index_cache", None)
    cache_key = f"hca_bf16_plan_{swa_blk_sz}_{comp_blk_sz}_{num_tokens}"
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    dev = positions.device
    num_reqs = int(swa_meta.num_prefills)
    window = int(swa_meta.prefill_window_size)
    max_comp_cap = int(flashmla_meta.c128a_prefill_topk_indices.shape[1])

    seq_ub = swa_meta.prefill_seq_lens_cpu.tolist()
    q_lens = swa_meta.prefill_query_lens_cpu.tolist()
    swa_bases: list[int] = []
    swa_caps: list[int] = []
    comp_bases: list[int] = []
    comp_caps: list[int] = []
    s_off = 0
    c_off = 0
    max_cap = 1
    for sl_ub, ql in zip(seq_ub, q_lens):
        ql_i = int(ql)
        pfx_ub = max(int(sl_ub) - ql_i, 0)
        s_cap = ql_i + min(pfx_ub, window - 1)
        c_cap = min(int(sl_ub) // 128, max_comp_cap)
        swa_bases.append(s_off)
        swa_caps.append(s_cap)
        comp_bases.append(c_off)
        comp_caps.append(c_cap)
        s_off += s_cap
        c_off += c_cap
        if s_cap > max_cap:
            max_cap = s_cap
        if c_cap > max_cap:
            max_cap = c_cap

    req_meta_gpu = torch.tensor(
        swa_bases + swa_caps + comp_bases + comp_caps,
        dtype=torch.int32,
        device=dev,
    )
    swa_slots = torch.empty((s_off,), dtype=torch.int32, device=dev)
    comp_slots = torch.empty((c_off,), dtype=torch.int32, device=dev)
    if s_off > 0 or c_off > 0:
        _hca_fill_flat_slots_kernel[(num_reqs, triton.cdiv(max_cap, 256))](
            swa_meta.block_table,
            flashmla_meta.block_table,
            swa_meta.seq_lens,
            swa_meta.query_start_loc,
            req_meta_gpu,
            swa_slots,
            comp_slots,
            swa_meta.block_table.stride(0),
            flashmla_meta.block_table.stride(0),
            num_reqs,
            window,
            swa_blk_sz,
            comp_blk_sz,
            max_comp_cap,
            BLOCK=256,
            num_warps=4,
        )

    swa_start = torch.empty((num_tokens,), dtype=torch.int32, device=dev)
    swa_lens = torch.empty((num_tokens,), dtype=torch.int32, device=dev)
    comp_start = torch.empty((num_tokens,), dtype=torch.int32, device=dev)
    comp_lens = torch.empty((num_tokens,), dtype=torch.int32, device=dev)
    _hca_fill_token_ranges_kernel[(triton.cdiv(num_tokens, 256),)](
        swa_meta.token_to_req_indices,
        swa_meta.is_valid_token,
        swa_meta.seq_lens,
        swa_meta.query_start_loc,
        positions,
        req_meta_gpu,
        swa_start,
        swa_lens,
        comp_start,
        comp_lens,
        num_tokens,
        num_reqs,
        window,
        max_comp_cap,
        BLOCK=256,
        num_warps=4,
    )

    plan = (swa_slots, swa_start, swa_lens, comp_slots, comp_start, comp_lens)
    if cache is not None:
        cache[cache_key] = plan
    return plan


def expand_hca_layer_kv_bf16(
    swa_kc_2d: torch.Tensor,
    swa_slots: torch.Tensor,
    swa_blk_sz: int,
    comp_kc_2d: torch.Tensor,
    comp_slots: torch.Tensor,
    comp_blk_sz: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand one HCA layer's active SWA + C128A slots into contiguous BF16 workspaces."""
    dev = swa_kc_2d.device
    n_swa = int(swa_slots.shape[0])
    n_comp = int(comp_slots.shape[0])
    swa_bf16 = _get_hca_bf16_workspace(dev, "swa", n_swa)
    comp_bf16 = _get_hca_bf16_workspace(dev, "comp", n_comp)
    if n_swa > 0:
        _hca_expand_kv_bf16_kernel[(n_swa,)](
            swa_kc_2d,
            swa_slots,
            swa_bf16,
            swa_kc_2d.stride(0),
            blk_sz=swa_blk_sz,
            num_slots=n_swa,
            num_warps=4,
        )
    if n_comp > 0:
        _hca_expand_kv_bf16_kernel[(n_comp,)](
            comp_kc_2d,
            comp_slots,
            comp_bf16,
            comp_kc_2d.stride(0),
            blk_sz=comp_blk_sz,
            num_slots=n_comp,
            num_warps=4,
        )
    return swa_bf16, comp_bf16


def hca_fused_qnorm_vha_send_bf16(
    q_raw_sl: torch.Tensor,
    pos_sl: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    swa_bf16: torch.Tensor,
    swa_start_sl: torch.Tensor,
    swa_lens_sl: torch.Tensor,
    comp_bf16: torch.Tensor,
    comp_start_sl: torch.Tensor,
    comp_lens_sl: torch.Tensor,
    sinks: torch.Tensor,
    u_t: torch.Tensor,
    out_sl: torch.Tensor,
    send_addr: int,
    sm_scale: float,
    q_eps: float,
) -> None:
    """Run contiguous BF16 TileLang HCA + QNorm/RoPE + VHA U^T packing directly to send_addr."""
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
    kern = _get_hca_bf16_kernel(
        int(heads),
        rank_vha,
        float(sm_scale),
        float(q_eps),
    )
    kern(
        q_raw_sl,
        pos_i64,
        cos_sin_cache,
        swa_bf16,
        swa_start_sl,
        swa_lens_sl,
        comp_bf16,
        comp_start_sl,
        comp_lens_sl,
        sinks,
        u_t,
        out_sl,
        send_fp8,
        send_sc,
    )


def hca_fused_qnorm_local_64h_bf16(
    q_raw_local: torch.Tensor,
    pos_local: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    swa_bf16: torch.Tensor,
    swa_start_local: torch.Tensor,
    swa_lens_local: torch.Tensor,
    comp_bf16: torch.Tensor,
    comp_start_local: torch.Tensor,
    comp_lens_local: torch.Tensor,
    sinks_full: torch.Tensor,
    out_local: torch.Tensor,
    sm_scale: float,
    q_eps: float,
) -> None:
    """Run rank-local 64-head contiguous BF16 TileLang HCA + QNorm/RoPE with zero VHA RDMA."""
    s_rows, total_heads, _ = q_raw_local.shape
    if s_rows <= 0:
        return
    pos_i64 = (
        pos_local if pos_local.dtype == torch.int64 else pos_local.to(torch.int64)
    )
    kern = _get_hca_bf16_local_64h_kernel(
        int(total_heads),
        float(sm_scale),
        float(q_eps),
    )
    kern(
        q_raw_local,
        pos_i64,
        cos_sin_cache,
        swa_bf16,
        swa_start_local,
        swa_lens_local,
        comp_bf16,
        comp_start_local,
        comp_lens_local,
        sinks_full,
        out_local,
    )

