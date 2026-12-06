# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless SM120/SM121 TileLang kernels for ERNIE 5.5 DSpark & decode epilogues:
1. ``ernie_ctx_kv_3layer``: fused 3-layer kv_norm + GPT-J RoPE + 7x64 UE8M0 E4M3 NoPE
   + BF16 RoPE insert into V4 584-byte/token SWA pages (bit-exact vs C++ reference).
2. ``gather_block_anchors`` + ``expand_anchor_and_mask_bf16``: PDL-chained helpers for
   7x-smaller cached mask-token query block embedding (``embed_query_block``).
3. ``pack_pair_flat_bf16`` + ``add_pair_bf16``: PDL-chained flat-1D MoE all-reduce
   packing (eliminating ``torch.cat`` and ``packed[..., :r_dim].contiguous()``) and
   BF16 output sum.
4. ``mhc_fused_bm``: 2-token-blocked decode mHC post + pre-norm projection
   (``4 <= num_tokens <= 64``, bit-exact vs ``mhc_fused_tilelang``).
"""

# No `from __future__ import annotations`: TileLang inspects prim_func annotations.
from functools import cache

import tilelang
import tilelang.language as T
import torch

from vllm.models.deepseek_v4_1.tilelang import pdl, prepare

_PASS_NO_WS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}

_ERNIE_KERNELS_HEADER = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ void vllm_ernie_copy_b128(const void* dst, const void* src) {
  *reinterpret_cast<uint4*>(const_cast<void*>(dst)) =
      *reinterpret_cast<const uint4*>(src);
}

__device__ __forceinline__ void vllm_ernie_add_bf16_b128(
    const void* dst, const void* a, const void* b) {
  const uint4 ua = *reinterpret_cast<const uint4*>(a);
  const uint4 ub = *reinterpret_cast<const uint4*>(b);
  const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&ua);
  const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&ub);
  uint4 uo;
  __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&uo);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    po[i] = __hadd2(pa[i], pb[i]);
  }
  *reinterpret_cast<uint4*>(const_cast<void*>(dst)) = uo;
}

__device__ __forceinline__ void ernie_ctx_kv_insert_row(
    const void* __restrict__ kv_raw_ptr,
    const void* __restrict__ norm_w_ptr,
    float eps,
    int64_t pos,
    const void* __restrict__ cos_sin_ptr,
    const void* __restrict__ k_cache_ptr,
    int64_t slot_id,
    int cache_block_size,
    int64_t kv_block_stride) {
  const __nv_bfloat16* kv_raw = reinterpret_cast<const __nv_bfloat16*>(kv_raw_ptr);
  const __nv_bfloat16* norm_w = reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr);
  const float* cos_sin_cache = reinterpret_cast<const float*>(cos_sin_ptr);
  uint8_t* k_cache = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(k_cache_ptr));

  const int lane = (int)threadIdx.x;
  const int dim_base = lane * 16;

  const uint4 raw0 = *reinterpret_cast<const uint4*>(kv_raw + dim_base);
  const uint4 raw1 = *reinterpret_cast<const uint4*>(kv_raw + dim_base + 8);
  const uint4 nw0  = *reinterpret_cast<const uint4*>(norm_w + dim_base);
  const uint4 nw1  = *reinterpret_cast<const uint4*>(norm_w + dim_base + 8);

  const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
  const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
  const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
  const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);

  float elems[16];
  float wt[16];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 rf0 = __bfloat1622float2(r0[i]);
    float2 rf1 = __bfloat1622float2(r1[i]);
    float2 wf0 = __bfloat1622float2(w0[i]);
    float2 wf1 = __bfloat1622float2(w1[i]);
    elems[2 * i]         = rf0.x;
    elems[2 * i + 1]     = rf0.y;
    elems[8 + 2 * i]     = rf1.x;
    elems[8 + 2 * i + 1] = rf1.y;
    wt[2 * i]            = wf0.x;
    wt[2 * i + 1]        = wf0.y;
    wt[8 + 2 * i]        = wf1.x;
    wt[8 + 2 * i + 1]    = wf1.y;
  }

  float sq = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sq += elems[i] * elems[i];
  }
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, mask);
  }
  const float rms_rcp = rsqrtf(sq * (1.0f / 512.0f) + eps);
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    __nv_bfloat16 normed_bf16 = __float2bfloat16_rn(elems[i] * rms_rcp * wt[i]);
    elems[i] = __bfloat162float(normed_bf16);
  }

  if (slot_id < 0) {
    return;
  }

  const bool is_rope_lane = (dim_base >= 448);
  if (is_rope_lane) {
    const float* cos_ptr = cos_sin_cache + pos * 64;
    const float* sin_ptr = cos_ptr + 32;
    const int half_base = (dim_base - 448) >> 1;
    const float4 c0 = *reinterpret_cast<const float4*>(cos_ptr + half_base);
    const float4 c1 = *reinterpret_cast<const float4*>(cos_ptr + half_base + 4);
    const float4 s0 = *reinterpret_cast<const float4*>(sin_ptr + half_base);
    const float4 s1 = *reinterpret_cast<const float4*>(sin_ptr + half_base + 4);
    const float cos_arr[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    const float sin_arr[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float x_even = elems[2 * p];
      const float x_odd  = elems[2 * p + 1];
      elems[2 * p]     = x_even * cos_arr[p] - x_odd * sin_arr[p];
      elems[2 * p + 1] = x_even * sin_arr[p] + x_odd * cos_arr[p];
    }
  }

  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    elems[i] = __bfloat162float(__float2bfloat16_rn(elems[i]));
  }

  float local_absmax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    local_absmax = fmaxf(local_absmax, fabsf(elems[i]));
  }
  local_absmax = fmaxf(local_absmax, __shfl_xor_sync(0xffffffffu, local_absmax, 2));
  local_absmax = fmaxf(local_absmax, __shfl_xor_sync(0xffffffffu, local_absmax, 1));
  const float absmax = fmaxf(local_absmax, 1e-4f);
  const float exponent = ceilf(log2f(absmax / 448.0f));
  const float inv_scale = exp2f(-exponent);

  const int64_t block_idx = slot_id / cache_block_size;
  const int64_t pos_in_block = slot_id % cache_block_size;
  uint8_t* block_base = k_cache + block_idx * kv_block_stride;
  uint8_t* token_fp8_ptr = block_base + pos_in_block * 576;
  uint8_t* token_bf16_ptr = token_fp8_ptr + 448;
  uint8_t* token_scale_ptr =
      block_base + (int64_t)cache_block_size * 576 + pos_in_block * 8;

  if (!is_rope_lane) {
    uint8_t out_bytes[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      float scaled = elems[i] * inv_scale;
      scaled = fminf(fmaxf(scaled, -448.0f), 448.0f);
      __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
      out_bytes[i] = static_cast<uint8_t>(s);
    }
    *reinterpret_cast<uint4*>(token_fp8_ptr + dim_base) =
        *reinterpret_cast<const uint4*>(out_bytes);
    const float encoded = fmaxf(fminf(exponent + 127.0f, 255.0f), 0.0f);
    if ((lane & 3) == 0) {
      token_scale_ptr[lane >> 2] = static_cast<uint8_t>(encoded);
    }
    if (lane == 0) {
      token_scale_ptr[7] = 0;
    }
  } else {
    uint4 out0, out1;
    __nv_bfloat162* po0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* po1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      po0[i] = __float22bfloat162_rn(make_float2(elems[2 * i], elems[2 * i + 1]));
      po1[i] = __float22bfloat162_rn(
          make_float2(elems[8 + 2 * i], elems[8 + 2 * i + 1]));
    }
    __nv_bfloat16* bf16_dst =
        reinterpret_cast<__nv_bfloat16*>(token_bf16_ptr) + (dim_base - 448);
    *reinterpret_cast<uint4*>(bf16_dst) = out0;
    *reinterpret_cast<uint4*>(bf16_dst + 8) = out1;
  }
}
"""

_SLOT_DTYPES = {torch.int32: "int32", torch.int64: "int64"}
_ID_DTYPES = {torch.int32: "int32", torch.int64: "int64"}


# ---------------------------------------------------------------------------
# 1. Fused 3-layer V4 (584 B/token) Context KV Insert
# ---------------------------------------------------------------------------


@tilelang.jit(pass_configs=_PASS_NO_WS)
def ernie_ctx_kv_3layer_kernel(block_size: int, slot_dtype: str = "int64"):
    rows, nb0, nb1, nb2, st0, st1, st2, cos_rows = T.dynamic(
        "rows, nb0, nb1, nb2, st0, st1, st2, cos_rows"
    )
    block_bytes = block_size * 584

    @T.prim_func
    def ernie_ctx_kv_3layer(
        all_kv: T.Tensor((rows, 3, 512), T.bfloat16),
        w0: T.Tensor((512,), T.bfloat16),
        w1: T.Tensor((512,), T.bfloat16),
        w2: T.Tensor((512,), T.bfloat16),
        eps: T.float32,
        positions: T.Tensor((rows,), T.int64),
        cos_sin: T.Tensor((cos_rows, 64), T.float32),
        c0: T.StridedTensor((nb0, block_bytes), (st0, 1), T.uint8),
        c1: T.StridedTensor((nb1, block_bytes), (st1, 1), T.uint8),
        c2: T.StridedTensor((nb2, block_bytes), (st2, 1), T.uint8),
        c0_stride: T.int64,
        c1_stride: T.int64,
        c2_stride: T.int64,
        s0: T.Tensor((rows,), slot_dtype),
        s1: T.Tensor((rows,), slot_dtype),
        s2: T.Tensor((rows,), slot_dtype),
    ):
        with T.Kernel(rows, 3, threads=32) as (r, lyr):
            pdl.chain()
            T.import_source(_ERNIE_KERNELS_HEADER)
            if lyr == 0:
                T.call_extern(
                    "handle",
                    "ernie_ctx_kv_insert_row",
                    T.address_of(all_kv[r, 0, 0]),
                    T.address_of(w0[0]),
                    eps,
                    positions[r],
                    T.address_of(cos_sin[0, 0]),
                    T.address_of(c0[0, 0]),
                    T.cast(s0[r], T.int64),
                    T.int32(block_size),
                    c0_stride,
                )
            elif lyr == 1:
                T.call_extern(
                    "handle",
                    "ernie_ctx_kv_insert_row",
                    T.address_of(all_kv[r, 1, 0]),
                    T.address_of(w1[0]),
                    eps,
                    positions[r],
                    T.address_of(cos_sin[0, 0]),
                    T.address_of(c1[0, 0]),
                    T.cast(s1[r], T.int64),
                    T.int32(block_size),
                    c1_stride,
                )
            else:
                T.call_extern(
                    "handle",
                    "ernie_ctx_kv_insert_row",
                    T.address_of(all_kv[r, 2, 0]),
                    T.address_of(w2[0]),
                    eps,
                    positions[r],
                    T.address_of(cos_sin[0, 0]),
                    T.address_of(c2[0, 0]),
                    T.cast(s2[r], T.int64),
                    T.int32(block_size),
                    c2_stride,
                )

    return ernie_ctx_kv_3layer


@cache
def _get_ctx_kv_3layer(block_size: int, slot_dtype: str):
    return ernie_ctx_kv_3layer_kernel(block_size, slot_dtype)


def ernie_context_kv_front_3layer(
    all_kv: torch.Tensor,
    weights: list[torch.Tensor],
    eps: float,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    caches: list[torch.Tensor],
    slots: list[torch.Tensor],
    block_size: int,
) -> None:
    rows = int(all_kv.shape[0])
    if rows == 0:
        return
    slot_dtype = _SLOT_DTYPES[slots[0].dtype]
    c0, c1, c2 = (c.view(c.shape[0], -1) for c in caches)
    cos_2d = cos_sin_cache.view(-1, 64)
    _get_ctx_kv_3layer(int(block_size), slot_dtype)(
        all_kv,
        weights[0],
        weights[1],
        weights[2],
        float(eps),
        positions,
        cos_2d,
        c0,
        c1,
        c2,
        int(c0.stride(0)),
        int(c1.stride(0)),
        int(c2.stride(0)),
        slots[0],
        slots[1],
        slots[2],
    )


# ---------------------------------------------------------------------------
# 2. Cached Mask-Token Query Block Embedding Helpers (0870)
# ---------------------------------------------------------------------------


@tilelang.jit(pass_configs=_PASS_NO_WS)
def gather_block_anchors_kernel(block_size: int, id_dtype: str = "int32"):
    num_reqs = T.dynamic("num_reqs")

    @T.prim_func
    def gather_block_anchors(
        query_ids: T.Tensor((num_reqs * block_size,), id_dtype),
        anchors: T.Tensor((num_reqs,), id_dtype),
    ):
        with T.Kernel(T.ceildiv(num_reqs, 128), threads=128) as bx:
            pdl.chain()
            idx = bx * 128 + T.get_thread_binding()
            if idx < num_reqs:
                anchors[idx] = query_ids[idx * block_size]

    return gather_block_anchors


@tilelang.jit(pass_configs=_PASS_NO_WS)
def expand_anchor_and_mask_bf16_kernel(hidden: int, block_size: int):
    assert hidden % 8 == 0
    num_reqs = T.dynamic("num_reqs")
    span = 128 * 8

    @T.prim_func
    def expand_anchor_and_mask_bf16(
        anchors: T.Tensor((num_reqs, hidden), T.bfloat16),
        mask_vec: T.Tensor((hidden,), T.bfloat16),
        out: T.Tensor((num_reqs * block_size, hidden), T.bfloat16),
    ):
        with T.Kernel(num_reqs * block_size, T.ceildiv(hidden, span), threads=128) as (
            row,
            bx,
        ):
            pdl.chain()
            T.import_source(_ERNIE_KERNELS_HEADER)
            col = bx * span + T.get_thread_binding() * 8
            if col < hidden:
                if row % block_size == 0:
                    T.call_extern(
                        "handle",
                        "vllm_ernie_copy_b128",
                        T.address_of(out[row, col]),
                        T.address_of(anchors[row // block_size, col]),
                    )
                else:
                    T.call_extern(
                        "handle",
                        "vllm_ernie_copy_b128",
                        T.address_of(out[row, col]),
                        T.address_of(mask_vec[col]),
                    )

    return expand_anchor_and_mask_bf16


@cache
def _get_gather_anchors(block_size: int, id_dtype: str):
    return gather_block_anchors_kernel(block_size, id_dtype)


@cache
def _get_expand_anchor_mask(hidden: int, block_size: int):
    return expand_anchor_and_mask_bf16_kernel(hidden, block_size)


def gather_block_anchors(query_ids: torch.Tensor, block_size: int) -> torch.Tensor:
    num_reqs = query_ids.numel() // block_size
    out = torch.empty((num_reqs,), dtype=query_ids.dtype, device=query_ids.device)
    if num_reqs > 0:
        _get_gather_anchors(block_size, _ID_DTYPES[query_ids.dtype])(query_ids, out)
    return out


def expand_anchor_and_mask_bf16(
    anchor_embeds: torch.Tensor, mask_embed: torch.Tensor, block_size: int
) -> torch.Tensor:
    num_reqs, hidden = anchor_embeds.shape
    out = torch.empty(
        (num_reqs * block_size, hidden),
        dtype=anchor_embeds.dtype,
        device=anchor_embeds.device,
    )
    if num_reqs > 0:
        _get_expand_anchor_mask(hidden, block_size)(
            anchor_embeds, mask_embed.view(hidden), out
        )
    return out


# ---------------------------------------------------------------------------
# 3. PDL-Chained Flat-1D MoE Epilogue Pack & BF16 Add
# ---------------------------------------------------------------------------


@tilelang.jit(pass_configs=_PASS_NO_WS)
def pack_pair_flat_bf16_kernel():
    na, nb = T.dynamic("na, nb")
    vec = 8
    span = 128 * vec

    @T.prim_func
    def pack_pair_flat_bf16(
        a: T.Tensor((na,), T.bfloat16),
        b: T.Tensor((nb,), T.bfloat16),
        out: T.Tensor((na + nb,), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(na + nb, span), threads=128) as bx:
            pdl.chain()
            T.import_source(_ERNIE_KERNELS_HEADER)
            idx = bx * span + T.get_thread_binding() * vec
            if idx < na:
                T.call_extern(
                    "handle",
                    "vllm_ernie_copy_b128",
                    T.address_of(out[idx]),
                    T.address_of(a[idx]),
                )
            elif idx < na + nb:
                T.call_extern(
                    "handle",
                    "vllm_ernie_copy_b128",
                    T.address_of(out[idx]),
                    T.address_of(b[idx - na]),
                )

    return pack_pair_flat_bf16


@tilelang.jit(pass_configs=_PASS_NO_WS)
def add_pair_bf16_kernel():
    n = T.dynamic("n")
    vec = 8
    span = 128 * vec

    @T.prim_func
    def add_pair_bf16(
        a: T.Tensor((n,), T.bfloat16),
        b: T.Tensor((n,), T.bfloat16),
        out: T.Tensor((n,), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(n, span), threads=128) as bx:
            pdl.chain()
            T.import_source(_ERNIE_KERNELS_HEADER)
            idx = bx * span + T.get_thread_binding() * vec
            if idx < n:
                T.call_extern(
                    "handle",
                    "vllm_ernie_add_bf16_b128",
                    T.address_of(out[idx]),
                    T.address_of(a[idx]),
                    T.address_of(b[idx]),
                )

    return add_pair_bf16


@cache
def _get_pack_pair_flat_bf16():
    return pack_pair_flat_bf16_kernel()


@cache
def _get_add_pair_bf16():
    return add_pair_bf16_kernel()


def pack_pair_flat_bf16(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pack two 16B-aligned contiguous BF16 tensors head-to-tail into ``[M, D_a + D_b]``."""
    rows = a.shape[0]
    total_cols = a.shape[-1] + b.shape[-1]
    out = torch.empty((rows, total_cols), dtype=torch.bfloat16, device=a.device)
    if out.numel() > 0:
        _get_pack_pair_flat_bf16()(a.view(-1), b.view(-1), out.view(-1))
    return out


def add_pair_bf16(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Elementwise BF16 ``a + b`` in one PDL-chained 128-bit launch."""
    if out is None:
        out = torch.empty_like(a)
    if out.numel() > 0:
        _get_add_pair_bf16()(a.view(-1), b.view(-1), out.view(-1))
    return out


# ---------------------------------------------------------------------------
# 4. 2-Token-Blocked Decode mHC Fused Post + Pre-Norm Projection (4 <= M <= 64)
# ---------------------------------------------------------------------------


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
)
def build_mhc_fused_bm_kernel(
    hc: int = 4,
    hidden: int = 4096,
    n_out: int = 24,
    n_thr: int = 128,
    tile_n: int = 8,
    split_k: int = 8,
    block_m: int = 2,
):
    m = T.dynamic("num_tokens")
    h = hidden
    h_per_split = h // split_k
    n_tiles = n_out // tile_n
    h_iters = h_per_split // n_thr
    num_warps = n_thr // 32

    @T.prim_func
    def mhc_fused_bm(
        comb_mix: T.Tensor((m, hc, hc), T.float32),
        residual_in: T.Tensor((m, hc, h), T.bfloat16),
        post_mix: T.Tensor((m, hc), T.float32),
        x_in: T.Tensor((m, h), T.bfloat16),
        weight_t: T.Tensor((n_out, hc, h), T.float32),
        yp_out: T.Tensor((split_k, m, n_out), T.float32),
        rp_out: T.Tensor((split_k, m), T.float32),
        residual_out: T.Tensor((m, hc, h), T.bfloat16),
    ):
        with T.Kernel(
            T.ceildiv(m, block_m), n_tiles, split_k, threads=n_thr
        ) as (i_mb, i_nt, i_ks):
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32

            s_warp = T.alloc_shared((num_warps, block_m, tile_n + 1), T.float32)
            s_post = T.alloc_shared((block_m, hc), T.float32)
            s_comb = T.alloc_shared((block_m, hc, hc), T.float32)

            acc = T.alloc_local((block_m, tile_n), T.float32)
            sqr = T.alloc_local((block_m,), T.float32)
            new_r = T.alloc_local((block_m, hc), T.float32)
            w_val = T.alloc_local((hc,), T.float32)

            T.clear(acc)
            T.clear(sqr)
            h_split_start = i_ks * h_per_split

            T.pdl_sync()

            if tid < block_m * hc:
                bm_i = tid // hc
                jc = tid % hc
                tok = i_mb * block_m + bm_i
                if tok < m:
                    s_post[bm_i, jc] = post_mix[tok, jc]
            if tid < block_m * hc * hc:
                bm_i = tid // (hc * hc)
                rem = tid % (hc * hc)
                kc = rem // hc
                jc = rem % hc
                tok = i_mb * block_m + bm_i
                if tok < m:
                    s_comb[bm_i, kc, jc] = comb_mix[tok, kc, jc]
            T.sync_threads()

            for it in T.serial(h_iters):
                h_idx = h_split_start + it * n_thr + tid
                for bm_i in T.unroll(block_m):
                    tok = i_mb * block_m + bm_i
                    if tok < m:
                        x_v = T.cast(x_in[tok, h_idx], T.float32)
                        for j in T.unroll(hc):
                            new_r[bm_i, j] = s_post[bm_i, j] * x_v
                            for k in T.unroll(hc):
                                new_r[bm_i, j] += s_comb[bm_i, k, j] * T.cast(
                                    residual_in[tok, k, h_idx], T.float32
                                )
                        if i_nt == 0:
                            for j in T.unroll(hc):
                                residual_out[tok, j, h_idx] = T.cast(
                                    new_r[bm_i, j], T.bfloat16
                                )
                                sqr[bm_i] += new_r[bm_i, j] * new_r[bm_i, j]
                    else:
                        for j in T.unroll(hc):
                            new_r[bm_i, j] = 0.0

                for n in T.unroll(tile_n):
                    for j in T.unroll(hc):
                        w_val[j] = weight_t[i_nt * tile_n + n, j, h_idx]
                    for bm_i in T.unroll(block_m):
                        for j in T.unroll(hc):
                            acc[bm_i, n] += w_val[j] * new_r[bm_i, j]

            for bm_i in T.unroll(block_m):
                for n in T.unroll(tile_n):
                    acc[bm_i, n] = T.warp_reduce_sum(acc[bm_i, n])
                if i_nt == 0:
                    sqr[bm_i] = T.warp_reduce_sum(sqr[bm_i])

            if lane == 0:
                for bm_i in T.unroll(block_m):
                    for n in T.unroll(tile_n):
                        s_warp[warp_id, bm_i, n] = acc[bm_i, n]
                    if i_nt == 0:
                        s_warp[warp_id, bm_i, tile_n] = sqr[bm_i]
            T.sync_threads()

            if warp_id == 0:
                for bm_i in T.unroll(block_m):
                    tok = i_mb * block_m + bm_i
                    if tok < m:
                        if lane < tile_n:
                            v = T.alloc_var(T.float32, init=0.0)
                            for w in T.unroll(num_warps):
                                v += s_warp[w, bm_i, lane]
                            yp_out[i_ks, tok, i_nt * tile_n + lane] = v
                        if i_nt == 0 and lane == 0:
                            v2 = T.alloc_var(T.float32, init=0.0)
                            for w in T.unroll(num_warps):
                                v2 += s_warp[w, bm_i, tile_n]
                            rp_out[i_ks, tok] = v2

            T.pdl_trigger()

    return mhc_fused_bm


@cache
def _get_mhc_fused_bm(hidden: int, hc: int = 4):
    return build_mhc_fused_bm_kernel(hc=hc, hidden=hidden)


def mhc_fused_bm_decode(
    comb_mix: torch.Tensor,
    residual_in: torch.Tensor,
    post_mix: torch.Tensor,
    x_in: torch.Tensor,
    weight_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens, hc, hidden = residual_in.shape
    n_out = hc * (2 + hc)
    split_k = 8
    yp_out = residual_in.new_empty((split_k, num_tokens, n_out), dtype=torch.float32)
    rp_out = residual_in.new_empty((split_k, num_tokens), dtype=torch.float32)
    residual_out = torch.empty_like(residual_in)
    _get_mhc_fused_bm(hidden, hc)(
        comb_mix, residual_in, post_mix, x_in, weight_t, yp_out, rp_out, residual_out
    )
    return yp_out, rp_out, residual_out


_MHC_BM_READY: bool = False


def declare_ernie_decode_kernels(hidden: int) -> tuple[list, callable]:
    """Return ``(calls, bind_fn)`` for target + DSpark decode epilogue & mHC kernels."""
    calls = [
        prepare.call(pack_pair_flat_bf16_kernel),
        prepare.call(add_pair_bf16_kernel),
    ]
    can_mhc_bm = hidden == 4096
    if can_mhc_bm:
        calls.append(prepare.call(build_mhc_fused_bm_kernel, 4, hidden))

    def bind() -> None:
        global _MHC_BM_READY
        _get_pack_pair_flat_bf16()
        _get_add_pair_bf16()
        if can_mhc_bm:
            _get_mhc_fused_bm(hidden, 4)
            _MHC_BM_READY = True

    return calls, bind


def declare_ernie_dspark_kernels(
    hidden: int, block_sizes: tuple[int, ...], query_block_sizes: tuple[int, ...]
) -> tuple[list, callable]:
    """Return ``(calls, bind_fn)`` for DSpark context KV & mask-embed kernels."""
    calls, base_bind = declare_ernie_decode_kernels(hidden)
    for bs in sorted(set(block_sizes)):
        for sdtype in ("int32", "int64"):
            calls.append(prepare.call(ernie_ctx_kv_3layer_kernel, bs, sdtype))
    for qbs in sorted(set(query_block_sizes)):
        if qbs > 1:
            for idtype in ("int32", "int64"):
                calls.append(prepare.call(gather_block_anchors_kernel, qbs, idtype))
            if hidden % 8 == 0:
                calls.append(
                    prepare.call(expand_anchor_and_mask_bf16_kernel, hidden, qbs)
                )

    def bind() -> None:
        base_bind()
        for bs in sorted(set(block_sizes)):
            for sdtype in ("int32", "int64"):
                _get_ctx_kv_3layer(bs, sdtype)
        for qbs in sorted(set(query_block_sizes)):
            if qbs > 1:
                for idtype in ("int32", "int64"):
                    _get_gather_anchors(qbs, idtype)
                if hidden % 8 == 0:
                    _get_expand_anchor_mask(hidden, qbs)

    return calls, bind
