# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused prefill mHC post + projection kernel for ERNIE 5.5 on SM120/SM121.

Replaces the 2-kernel prefill fallback (``_MHC_POST_TILELANG_KERNEL`` +
``_hc_prenorm_gemm_outputs``) with a single-pass TileLang kernel that folds
``post_mix * x + comb_mix @ residual`` in registers, writes ``residual_cur``
once, and computes the exact ``residual_cur @ fn^T`` projection via 2-part BF16
(``Fn_hi``, ``Fn_lo``) tensor-core GEMMs plus ``sqrsum``, emitting
``n_splits = H // 256`` partials directly compatible with
``_MHC_PRE_BIG_FUSE_TILELANG_KERNEL``.
"""

import os
from functools import cache

import tilelang
import tilelang.language as T
import torch

from vllm.model_executor.kernels.mhc.tilelang_kernels import tilelang_jit
from vllm.triton_utils import tl, triton

MULT = 4
MIXES = 24
BLOCK_H = 128
STEPS_PER_SPLIT = 2  # 2 * 128 = 256 -> splits = 4096 // 256 = 16
BLOCK_M = 16
LANES = 8
COLS = BLOCK_H // LANES  # 16
_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
}
_MHC_FN_SCRATCH_MODE = os.environ.get("SPARK_ERNIE_MHC_FN_SCRATCH", "0") != "0"
_FN_BF16X2_CACHE: dict[
    tuple[int, tuple[int, ...], int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, int],
] = {}
_FN_BF16X2_SCRATCH: dict[
    tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]
] = {}
_FN_SM121_CACHE: dict[tuple[int, tuple[int, ...], int], tuple[torch.Tensor, torch.Tensor, int]] = {}


def get_fn_bf16x2_sm121(fn: torch.Tensor) -> torch.Tensor:
    """Return cached packed `[16, 4, 4, 2, 24, 64]` BF16 `(fn_hi, fn_lo)` for SM121 Wave 3A."""
    fnc = fn if fn.is_contiguous() else fn.contiguous()
    if _MHC_FN_SCRATCH_MODE:
        return torch.ops.ernie55_sm121.prepare_mhc_fn_bf16x2(fnc)
    dev_idx = fnc.device.index if fnc.device.index is not None else -1
    key = (fnc.data_ptr(), tuple(fnc.shape), dev_idx)
    ver = int(fnc._version)
    entry = _FN_SM121_CACHE.get(key)
    if entry is not None and entry[0] is fnc and entry[2] == ver:
        return entry[1]
    packed = torch.ops.ernie55_sm121.prepare_mhc_fn_bf16x2(fnc)
    _FN_SM121_CACHE[key] = (fnc, packed, ver)
    return packed


@triton.jit
def _split_fp32_to_bf16x2_kernel(
    fn_ptr,
    hi_ptr,
    lo_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    val = tl.load(fn_ptr + offs, mask=m, other=0.0).to(tl.float32)
    hi = val.to(tl.bfloat16)
    lo = (val - hi.to(tl.float32)).to(tl.bfloat16)
    tl.store(hi_ptr + offs, hi, mask=m)
    tl.store(lo_ptr + offs, lo, mask=m)


def split_fn_bf16x2_scratch(fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split FP32 ``fn`` into a single reusable per-device ``(fn_hi, fn_lo)`` pair.

    Reclaims ~258 MiB/rank of permanent `_FN_BF16X2_CACHE` buffers when
    `SPARK_ERNIE_MHC_FN_SCRATCH=1` while keeping the 1.5 MiB scratch hot in L2.
    """
    fnc = fn if fn.is_contiguous() else fn.contiguous()
    dev_idx = fnc.device.index if fnc.device.index is not None else -1
    skey = (dev_idx, tuple(fnc.shape))
    pair = _FN_BF16X2_SCRATCH.get(skey)
    if pair is None:
        pair = (
            torch.empty(fnc.shape, dtype=torch.bfloat16, device=fnc.device),
            torch.empty(fnc.shape, dtype=torch.bfloat16, device=fnc.device),
        )
        _FN_BF16X2_SCRATCH[skey] = pair
    fn_hi, fn_lo = pair
    if fnc.is_cuda and not torch.cuda.is_current_stream_capturing():
        n_elems = fnc.numel()
        _split_fp32_to_bf16x2_kernel[(triton.cdiv(n_elems, 512),)](
            fnc, fn_hi, fn_lo, n_elems, BLOCK=512, num_warps=4
        )
    else:
        fn_f32 = fnc.float()
        fn_hi.copy_(fn_f32.to(torch.bfloat16))
        fn_lo.copy_((fn_f32 - fn_hi.float()).to(torch.bfloat16))
    return fn_hi, fn_lo


def get_fn_bf16x2(fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (or L2-scratch) ``(fn_hi, fn_lo)`` BF16 split of FP32 ``fn``."""
    if _MHC_FN_SCRATCH_MODE:
        return split_fn_bf16x2_scratch(fn)
    dev_idx = fn.device.index if fn.device.index is not None else -1
    key = (fn.data_ptr(), tuple(fn.shape), dev_idx)
    ver = int(fn._version)
    entry = _FN_BF16X2_CACHE.get(key)
    if entry is not None and entry[0] is fn and entry[3] == ver:
        return entry[1], entry[2]
    fn_f32 = fn.float()
    fn_hi = fn_f32.to(torch.bfloat16).contiguous()
    fn_lo = (fn_f32 - fn_hi.float()).to(torch.bfloat16).contiguous()
    _FN_BF16X2_CACHE[key] = (fn, fn_hi, fn_lo, ver)
    return fn_hi, fn_lo


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def _build_mhc_post_project_prefill(
    hidden_size: int = 4096, block_m: int = BLOCK_M, extra_pair: bool = False
):
    assert hidden_size % (BLOCK_H * STEPS_PER_SPLIT) == 0
    splits = hidden_size // (BLOCK_H * STEPS_PER_SPLIT)
    N = 32  # padded MIXES=24 for tensor cores
    H = hidden_size
    M = T.dynamic("M")

    @T.macro
    def _body(X, X1, X2, R, post, comb, Fn_hi, Fn_lo, R_out, P, S):
        with T.Kernel(splits, T.ceildiv(M, block_m), threads=block_m * LANES) as (
            sp,
            by,
        ):
            A_shared = T.alloc_shared((block_m, BLOCK_H), T.bfloat16)
            F_hi_s = T.alloc_shared((N, BLOCK_H), T.bfloat16)
            F_lo_s = T.alloc_shared((N, BLOCK_H), T.bfloat16)
            C_local = T.alloc_fragment((block_m, N), T.float32)
            xv = T.alloc_local((COLS,), T.bfloat16)
            rv = T.alloc_local((MULT * COLS,), T.bfloat16)
            nv = T.alloc_local((COLS,), T.bfloat16)
            av = T.alloc_local((COLS,), T.float32)
            sq = T.alloc_local((COLS,), T.float32)
            coef_post = T.alloc_local((MULT,), T.float32)
            coef_comb = T.alloc_local((MULT * MULT,), T.float32)
            red = T.alloc_local((1,), T.float32)

            tx = T.get_thread_binding()
            row = tx // LANES
            c0 = (tx % LANES) * COLS
            token = by * block_m + row
            src = T.min(token, M - 1)
            T.clear(C_local)
            for i, j in T.Parallel(N - MIXES, BLOCK_H):
                F_hi_s[MIXES + i, j] = T.bfloat16(0.0)
                F_lo_s[MIXES + i, j] = T.bfloat16(0.0)
            for k in T.unroll(MULT):
                coef_post[k] = post[src, k]
            for k in T.unroll(MULT * MULT):
                coef_comb[k] = comb[src, k // MULT, k % MULT]
            for v in T.unroll(COLS):
                sq[v] = 0.0

            for st in T.serial(STEPS_PER_SPLIT):
                h0 = (sp * STEPS_PER_SPLIT + st) * BLOCK_H
                for m in T.unroll(MULT):
                    for v in T.vectorized(COLS):
                        rv[m * COLS + v] = R[src, m * H + h0 + c0 + v]
                for v in T.vectorized(COLS):
                    if extra_pair:
                        xv[v] = T.Cast(
                            T.bfloat16,
                            T.Cast(
                                T.float32,
                                T.Cast(
                                    T.bfloat16,
                                    T.Cast(T.float32, X1[src, h0 + c0 + v])
                                    + T.Cast(T.float32, X2[src, h0 + c0 + v]),
                                ),
                            )
                            + T.Cast(T.float32, X[src, h0 + c0 + v]),
                        )
                    else:
                        xv[v] = X[src, h0 + c0 + v]
                for n in T.unroll(MULT):
                    k0 = n * H + h0
                    for i, j in T.Parallel(MIXES, BLOCK_H):
                        F_hi_s[i, j] = Fn_hi[i, k0 + j]
                        F_lo_s[i, j] = Fn_lo[i, k0 + j]
                    for v in T.unroll(COLS):
                        av[v] = coef_comb[n] * T.Cast(T.float32, rv[v])
                        av[v] = T.fma(
                            coef_post[n], T.Cast(T.float32, xv[v]), av[v]
                        )
                        for m in T.unroll(1, MULT):
                            av[v] = T.fma(
                                coef_comb[m * MULT + n],
                                T.Cast(T.float32, rv[m * COLS + v]),
                                av[v],
                            )
                        nv[v] = T.Cast(T.bfloat16, av[v])
                        av[v] = T.Cast(T.float32, nv[v])
                        A_shared[row, c0 + v] = nv[v]
                        sq[v] += av[v] * av[v]
                    if token < M:
                        for v in T.vectorized(COLS):
                            R_out[token, n * H + h0 + c0 + v] = nv[v]
                    T.sync_threads()
                    T.gemm(A_shared, F_hi_s, C_local, transpose_B=True)
                    T.gemm(A_shared, F_lo_s, C_local, transpose_B=True)
                    T.sync_threads()

            red[0] = 0.0
            for v in T.unroll(COLS):
                red[0] += sq[v]
            red[0] += T.shfl_xor(red[0], 4)
            red[0] += T.shfl_xor(red[0], 2)
            red[0] += T.shfl_xor(red[0], 1)
            if tx % LANES == 0 and token < M:
                S[sp, token] = red[0]
            for i, j in T.Parallel(block_m, MIXES):
                if by * block_m + i < M:
                    P[sp, by * block_m + i, j] = C_local[i, j]

    if extra_pair:

        @T.prim_func
        def mhc_post_project_prefill(
            X: T.Tensor((M, H), T.bfloat16),
            X1: T.Tensor((M, H), T.bfloat16),
            X2: T.Tensor((M, H), T.bfloat16),
            R: T.Tensor((M, MULT * H), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            Fn_hi: T.Tensor((MIXES, MULT * H), T.bfloat16),
            Fn_lo: T.Tensor((MIXES, MULT * H), T.bfloat16),
            R_out: T.Tensor((M, MULT * H), T.bfloat16),
            P: T.Tensor((splits, M, MIXES), T.float32),
            S: T.Tensor((splits, M), T.float32),
        ):
            _body(X, X1, X2, R, post, comb, Fn_hi, Fn_lo, R_out, P, S)

    else:

        @T.prim_func
        def mhc_post_project_prefill(
            X: T.Tensor((M, H), T.bfloat16),
            R: T.Tensor((M, MULT * H), T.bfloat16),
            post: T.Tensor((M, MULT), T.float32),
            comb: T.Tensor((M, MULT, MULT), T.float32),
            Fn_hi: T.Tensor((MIXES, MULT * H), T.bfloat16),
            Fn_lo: T.Tensor((MIXES, MULT * H), T.bfloat16),
            R_out: T.Tensor((M, MULT * H), T.bfloat16),
            P: T.Tensor((splits, M, MIXES), T.float32),
            S: T.Tensor((splits, M), T.float32),
        ):
            _body(X, X, X, R, post, comb, Fn_hi, Fn_lo, R_out, P, S)

    return mhc_post_project_prefill


@cache
def _get_kernel(hidden_size: int, extra_pair: bool = False):
    return _build_mhc_post_project_prefill(hidden_size, BLOCK_M, extra_pair=extra_pair)


def mhc_post_project_prefill(
    x_flat: torch.Tensor,
    residual_flat: torch.Tensor,
    post_mix_flat: torch.Tensor,
    comb_mix_flat: torch.Tensor,
    fn: torch.Tensor,
    extra_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post + projection for prefill (``num_tokens > 32``, ``hc_mult == 4``).

    Returns ``(residual_cur, gemm_out_mul [splits, M, 24], gemm_out_sqrsum [splits, M])``.
    """
    num_tokens, hc_mult, hidden_size = residual_flat.shape
    assert hc_mult == MULT
    splits = hidden_size // (BLOCK_H * STEPS_PER_SPLIT)
    residual_cur = torch.empty_like(residual_flat)
    gemm_out_mul = torch.empty(
        (splits, num_tokens, MIXES), dtype=torch.float32, device=residual_flat.device
    )
    gemm_out_sqrsum = torch.empty(
        (splits, num_tokens), dtype=torch.float32, device=residual_flat.device
    )
    fn_hi, fn_lo = get_fn_bf16x2(fn)
    if extra_pair is not None:
        _get_kernel(hidden_size, extra_pair=True)(
            x_flat,
            extra_pair[0],
            extra_pair[1],
            residual_flat.view(num_tokens, MULT * hidden_size),
            post_mix_flat,
            comb_mix_flat,
            fn_hi,
            fn_lo,
            residual_cur.view(num_tokens, MULT * hidden_size),
            gemm_out_mul,
            gemm_out_sqrsum,
        )
    else:
        _get_kernel(hidden_size)(
            x_flat,
            residual_flat.view(num_tokens, MULT * hidden_size),
            post_mix_flat,
            comb_mix_flat,
            fn_hi,
            fn_lo,
            residual_cur.view(num_tokens, MULT * hidden_size),
            gemm_out_mul,
            gemm_out_sqrsum,
        )
    return residual_cur, gemm_out_mul, gemm_out_sqrsum
