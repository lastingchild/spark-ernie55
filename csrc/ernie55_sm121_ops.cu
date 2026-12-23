// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Zero-spill SM121 (GB10) native CUDA ops for spark-ernie55 (`ernie55_sm121_ops.so`).
//
// All kernels are engineered with explicit scalar registers (zero runtime-indexed
// local arrays) to guarantee `STACK = 0, LOCAL = 0` (`0 B` register spills) under
// `nvcc -O3 -gencode arch=compute_121a,code=sm_121a` and 0-ULP bit-exact parity:
//
// Wave 1C -- Dual-feature 512-expert MoE router:
//   1. `split_sigmoid_sum`
//   2. `topk10_routing`
//   3. `fused_split_sigmoid_topk10_routing`
//
// Wave 2A -- DSpark sequential Markov MXFP4 greedy head (`[N, 256]` MXFP4):
//   4. `mxfp4_markov_greedy_pairs`: fuses `markov_embed` block-32 MXFP8 cast +
//      `markov_w2` MXFP4 projection + BF16 `base_logits + bias` top-1/top-2 shard
//      reduction without `block_M=64` padding or `[B, 100608]` bias DRAM traffic.
//
// Wave 2B -- Decode & prefill fused block-32 UE8M0 MXFP8 casts (`177` launches/step):
//   5. `inv_rope_mxfp8_cast`: 1-pass `head_dim=512 (nope=448, rope=64)` inverse RoPE
//      + MXFP8 cast with padded tail UE8M0 scale zeroing.
//   6. `gated_mxfp8_cast`: 16B-vectorized `(z * sigmoid(gate)) -> MXFP8` cast.
//   7. `situ_mxfp8_cast`: 16B-vectorized `SituAndMul(gate_up) -> MXFP8` cast.
//   8. `rmsnorm_mxfp8_cast`: single-read 16B-vectorized `RMSNorm -> MXFP8` cast.
//
// Wave 2C -- Eager SP-prefill & Zero-SM RoCE staging ops:
//   9.  `vocab_embed_masked_bf16`: 1-launch 16B-vectorized masked shard embedding.
//   10. `rmsnorm_fp8_quant_deepgemm`: single-read `RMSNorm -> 1x128 UE8M0 FP8` quant.
//   11. `situ_mul_fp8_quant_deepgemm`: 4-warp/512-col `SituAndMul -> 1x128 FP8` quant.
//   12. `mhc_post_mean_bf16`: 16B-vectorized 4-stream mHC post-mix + stream mean.
//   13. `roce_stage_v4`: 16B `v4.u32` GPU -> DirectMesh RDMA send_slot staging.
//   14. `roce_copy_sys_to_gpu_v4`: 16B `ld.relaxed.sys.global.v4.u32` NIC -> GPU copy.
//   15. `roce_add_sys_bf16_v4`: 16B system-scope `add.rn.bf16x2` RDMA reduce-scatter.
//
// Wave 3A -- 4-Stream Dynamic mHC M/2 SP Native SM121 2-Kernel Pipeline (0-ULP):
//   16. `prepare_mhc_fn_bf16x2`: packs FP32 Fn [24, 16384] -> [16, 4, 4, 2, 24, 64] BF16
//       (hi/lo split, 0 B extra weight memory vs TileLang cache).
//   17. `mhc_sp_fused_post_pre_rmsnorm_fp8`: 384-row L2-resident C++ tiled pipeline:
//       Kernel 3A-1 (exact N=24 m16n8k16 bf16x2 MMA, in-place R_out, optional extra_pair)
//       + Kernel 3A-2 (deterministic 16-split sum, 16-lane register Sinkhorn, single-pass
//       register collapse + RMSNorm + optional inline 1x128 UE8M0 FP8 DBO send_slot pack).
//
// Wave 4 Track A -- Zero-Spill SM121 Tensor-Core VHA/FP8 & 2-CTA/SM DSA Sparse MLA:
//   18. `vha_tp2_fp8_inv_rope_quant_noz`: 32-head rank-16 TP2 HCA VHA m16n8k16 + inv-RoPE +
//       1x128 UE8M0 FP8 quant with cp.async double-buffered O and 8-tok coalesced scales.
//   19. `sigmoid_mul_fp8_quant_deepgemm`: 2D/3D BF16 x*sigmoid(gate) -> 1x128 UE8M0 FP8 +
//       8-row coalesced column-major TMA int32 scales (4 CTAs/SM).
//   20. `sp_unpack_peer_fp8_dbo`: 16-row DirectMesh ld.relaxed.sys.global.v4.u32 unpack +
//       16-row coalesced column-major TMA int32 scale transpose (4 CTAs/SM).
//   21. `dsa_sparse_mla_extend_bf16`: 2-CTA/SM (46.5 KiB SMEM, <=128 regs, 0 spills)
//       single-gather BI=32 BF16 m16n8k16 sparse MLA prefill kernel.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace ernie55_sm121 {

namespace {

constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
constexpr float kNegFltMax = -3.4028234663852886e38f;  // -FLT_MAX
constexpr int kGreedyBlock = 2048;
constexpr int32_t kInt32Max = 2147483647;

__device__ __forceinline__ float exact_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float bf16_round_to_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint8_t cvt_f32_to_e4m3_u8(float x) {
    float clamped = fminf(fmaxf(x, -448.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float decode_e4m3_u8(uint8_t b) {
    __nv_fp8_storage_t st = static_cast<__nv_fp8_storage_t>(b);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(st, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ float decode_e2m1_nibble(uint32_t nib) {
    const uint32_t s = (nib & 8u) << 28;
    const uint32_t mag = nib & 7u;
    const uint32_t body = (mag == 0u)
                              ? 0u
                              : ((mag == 1u)
                                     ? 0x3f000000u
                                     : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22)));
    return __uint_as_float(s | body);
}

// Compute block-32 MXFP8 UE8M0 biased exponent (clamped to <= 254) from positive `amax`.
// Matches `moe.py` / `attention.py`:
//   bits = bitcast_u32(max(amax, 1e-4f) * (1.0f / 448.0f))
//   ue8m0 = min((bits & 0x7fffffu) != 0 ? ((bits >> 23) & 0xff) + 1 : ((bits >> 23) & 0xff), 254)
__device__ __forceinline__ uint32_t compute_mxfp8_ue8m0(float amax, float min_eps) {
    const float clamped = fmaxf(amax, min_eps);
    const uint32_t bits = __float_as_uint(__fmul_rn(clamped, 1.0f / 448.0f));
    const uint32_t mant = bits & 0x7fffffu;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t rounded = (mant != 0u) ? (exp + 1u) : exp;
    return (rounded < 254u) ? rounded : 254u;
}

__device__ __forceinline__ float ue8m0_inv_scale(uint32_t ue8m0) {
    return __uint_as_float((254u - ue8m0) << 23);
}

// Exact total order from `tilelang_sampling.py` (`vllm_first_argmax_keep`):
// NaNs win over finite/-inf values (preserving PyTorch `torch.argmax` semantics),
// and ties break strictly toward the smaller vocabulary index.
__device__ __forceinline__ bool first_argmax_keep(float av, int32_t ai, float bv, int32_t bi) {
    const bool a_nan = (av != av);
    const bool b_nan = (bv != bv);
    return (a_nan && (!b_nan || (ai < bi))) ||
           (!a_nan && !b_nan && ((av > bv) || ((av == bv) && (ai < bi))));
}

__device__ __forceinline__ void update_top1(
    float& best_v, int32_t& best_i, float val, int32_t idx
) {
    if (!first_argmax_keep(best_v, best_i, val, idx)) {
        best_v = val;
        best_i = idx;
    }
}

__device__ __forceinline__ void update_top2(
    float& best_v, int32_t& best_i, float& sec_v, int32_t& sec_i, float val, int32_t idx
) {
    if (idx == best_i || idx == sec_i || idx >= kInt32Max) {
        return;
    }
    const bool keep_best = first_argmax_keep(best_v, best_i, val, idx);
    const float cand_v = keep_best ? val : best_v;
    const int32_t cand_i = keep_best ? idx : best_i;
    if (!keep_best) {
        best_v = val;
        best_i = idx;
    }
    if (!first_argmax_keep(sec_v, sec_i, cand_v, cand_i)) {
        sec_v = cand_v;
        sec_i = cand_i;
    }
}

// Order-isomorphic mapping from IEEE-754 float (with -0.0f canonicalized to +0.0f)
// to uint32_t so `a == b` and `a > b` match IEEE float comparisons across [-inf, +inf].
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = (f == 0.0f) ? 0x00000000u : __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float clamp_router_sel(float score, float bias) {
    float sel = __fadd_rn(score, bias);
    return (sel == sel && sel > kNegFltMax) ? sel : kNegFltMax;
}

template <typename OutT>
__device__ __forceinline__ void store_score_scalar(OutT* dst, float val);

template <>
__device__ __forceinline__ void store_score_scalar<float>(float* dst, float val) {
    *dst = val;
}

template <>
__device__ __forceinline__ void store_score_scalar<__half>(__half* dst, float val) {
    *dst = __float2half_rn(val);
}

template <typename InT>
__device__ __forceinline__ float load_float_scalar(const InT* src);

template <>
__device__ __forceinline__ float load_float_scalar<float>(const float* src) {
    return *src;
}

template <>
__device__ __forceinline__ float load_float_scalar<__half>(const __half* src) {
    return __half2float(*src);
}

template <>
__device__ __forceinline__ float load_float_scalar<__nv_bfloat16>(const __nv_bfloat16* src) {
    return __bfloat162float(*src);
}

inline void verify_launch(const char* op_name) {
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, op_name, " CUDA launch error: ", cudaGetErrorString(err));
}

// ============================================================================
// Wave 1C: Dual-Feature 512-Expert MoE Router Ops
// ============================================================================

template <typename InT, typename OutT>
__global__ __launch_bounds__(256) void split_sigmoid_sum_kernel(
    const InT* __restrict__ logits,
    OutT* __restrict__ out,
    int64_t num_tokens,
    int64_t logits_row_stride,
    int num_experts
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_tokens) {
        return;
    }
    const InT* row_in = logits + row * logits_row_stride;
    OutT* row_out = out + row * static_cast<int64_t>(num_experts);
    for (int e = static_cast<int>(threadIdx.x); e < num_experts; e += static_cast<int>(blockDim.x)) {
        float l0 = load_float_scalar<InT>(row_in + e);
        float l1 = load_float_scalar<InT>(row_in + num_experts + e);
        float val = __fadd_rn(exact_sigmoid(l0), exact_sigmoid(l1));
        store_score_scalar<OutT>(row_out + e, val);
    }
}

__device__ __forceinline__ void warp_topk10_from_regs(
    int lane,
    int64_t row,
    float s0, float s1, float s2, float s3,
    float s4, float s5, float s6, float s7,
    float s8, float s9, float s10, float s11,
    float s12, float s13, float s14, float s15,
    uint32_t o0, uint32_t o1, uint32_t o2, uint32_t o3,
    uint32_t o4, uint32_t o5, uint32_t o6, uint32_t o7,
    uint32_t o8, uint32_t o9, uint32_t o10, uint32_t o11,
    uint32_t o12, uint32_t o13, uint32_t o14, uint32_t o15,
    const float* __restrict__ scale_ptr,
    const uint8_t* __restrict__ pad_ptr,
    bool renormalize,
    float* __restrict__ weights_out,
    int32_t* __restrict__ ids_out
) {
    const int b0 = lane * 4;
    const int b1 = 128 + b0;
    const int b2 = 256 + b0;
    const int b3 = 384 + b0;

    int sel_id = kExperts;
    uint32_t sel_ord = 0u;
    float sel_w = 0.0f;
    uint32_t kth_ord = 0u;

    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        uint64_t best_pack = (static_cast<uint64_t>(o0) << 32) | static_cast<uint64_t>(511 - (b0 + 0));
        auto cand = [&](uint32_t ord, int idx) {
            uint64_t p = (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(511 - idx);
            if (p > best_pack) {
                best_pack = p;
            }
        };
        cand(o1, b0 + 1);
        cand(o2, b0 + 2);
        cand(o3, b0 + 3);
        cand(o4, b1 + 0);
        cand(o5, b1 + 1);
        cand(o6, b1 + 2);
        cand(o7, b1 + 3);
        cand(o8, b2 + 0);
        cand(o9, b2 + 1);
        cand(o10, b2 + 2);
        cand(o11, b2 + 3);
        cand(o12, b3 + 0);
        cand(o13, b3 + 1);
        cand(o14, b3 + 2);
        cand(o15, b3 + 3);

        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, best_pack, mask);
            if (other > best_pack) {
                best_pack = other;
            }
        }

        const uint32_t win_ord = static_cast<uint32_t>(best_pack >> 32);
        const int win_idx = 511 - static_cast<int>(static_cast<uint32_t>(best_pack));
        const int owner_lane = (win_idx >> 2) & 31;

        float lane_win_score = 0.0f;
        if (lane == owner_lane) {
            if (win_idx == b0 + 0) { lane_win_score = s0; o0 = 0u; }
            else if (win_idx == b0 + 1) { lane_win_score = s1; o1 = 0u; }
            else if (win_idx == b0 + 2) { lane_win_score = s2; o2 = 0u; }
            else if (win_idx == b0 + 3) { lane_win_score = s3; o3 = 0u; }
            else if (win_idx == b1 + 0) { lane_win_score = s4; o4 = 0u; }
            else if (win_idx == b1 + 1) { lane_win_score = s5; o5 = 0u; }
            else if (win_idx == b1 + 2) { lane_win_score = s6; o6 = 0u; }
            else if (win_idx == b1 + 3) { lane_win_score = s7; o7 = 0u; }
            else if (win_idx == b2 + 0) { lane_win_score = s8; o8 = 0u; }
            else if (win_idx == b2 + 1) { lane_win_score = s9; o9 = 0u; }
            else if (win_idx == b2 + 2) { lane_win_score = s10; o10 = 0u; }
            else if (win_idx == b2 + 3) { lane_win_score = s11; o11 = 0u; }
            else if (win_idx == b3 + 0) { lane_win_score = s12; o12 = 0u; }
            else if (win_idx == b3 + 1) { lane_win_score = s13; o13 = 0u; }
            else if (win_idx == b3 + 2) { lane_win_score = s14; o14 = 0u; }
            else { lane_win_score = s15; o15 = 0u; }
        }
        const float win_score = __shfl_sync(0xffffffffu, lane_win_score, owner_lane);

        if (lane == k) {
            sel_id = win_idx;
            sel_ord = win_ord;
            sel_w = win_score;
        }
        if (k == kTopK - 1) {
            kth_ord = win_ord;
        }
    }

    int my_key = 0x7fffffff;
    if (lane < kTopK) {
        my_key = (sel_ord > kth_ord) ? sel_id : (sel_id + kExperts);
    }

    int my_slot = 0;
    #pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        int kj = __shfl_sync(0xffffffffu, my_key, j);
        if (lane < kTopK && kj < my_key) {
            my_slot += 1;
        }
    }

    int out_id = 0;
    float out_w = 0.0f;
    #pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        int slot_j = __shfl_sync(0xffffffffu, my_slot, j);
        int id_j = __shfl_sync(0xffffffffu, sel_id, j);
        float w_j = __shfl_sync(0xffffffffu, sel_w, j);
        if (lane < kTopK && slot_j == lane) {
            out_id = id_j;
            out_w = w_j;
        }
    }

    if (renormalize) {
        float acc = (lane < kTopK) ? out_w : 0.0f;
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
        float total = fmaxf(acc, 1e-20f);
        if (lane < kTopK) {
            out_w = __fdiv_rn(out_w, total);
        }
    }

    if (lane < kTopK) {
        out_w = __fmul_rn(out_w, __ldg(scale_ptr + out_id));
        if (pad_ptr != nullptr && pad_ptr[row] != 0) {
            out_w = 0.0f;
            out_id = -1;
        }
        weights_out[row * kTopK + lane] = out_w;
        ids_out[row * kTopK + lane] = out_id;
    }
}

template <typename ScoreT>
__global__ __launch_bounds__(kThreadsPerBlock) void topk10_routing_512_kernel(
    const ScoreT* __restrict__ scores_ptr,
    const float* __restrict__ bias_ptr,
    const float* __restrict__ scale_ptr,
    const uint8_t* __restrict__ pad_ptr,
    float* __restrict__ weights_out,
    int32_t* __restrict__ ids_out,
    int64_t num_tokens,
    int64_t scores_row_stride,
    bool renormalize
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= num_tokens) {
        return;
    }

    const ScoreT* row_scores = scores_ptr + row * scores_row_stride;
    const int b0 = lane * 4;
    const int b1 = 128 + b0;
    const int b2 = 256 + b0;
    const int b3 = 384 + b0;

    const float4 bias0 = *reinterpret_cast<const float4*>(bias_ptr + b0);
    const float4 bias1 = *reinterpret_cast<const float4*>(bias_ptr + b1);
    const float4 bias2 = *reinterpret_cast<const float4*>(bias_ptr + b2);
    const float4 bias3 = *reinterpret_cast<const float4*>(bias_ptr + b3);

    float s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    if constexpr (std::is_same_v<ScoreT, float>) {
        if ((scores_row_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u) {
            const float4 v0 = *reinterpret_cast<const float4*>(row_scores + b0);
            const float4 v1 = *reinterpret_cast<const float4*>(row_scores + b1);
            const float4 v2 = *reinterpret_cast<const float4*>(row_scores + b2);
            const float4 v3 = *reinterpret_cast<const float4*>(row_scores + b3);
            s0 = v0.x; s1 = v0.y; s2 = v0.z; s3 = v0.w;
            s4 = v1.x; s5 = v1.y; s6 = v1.z; s7 = v1.w;
            s8 = v2.x; s9 = v2.y; s10 = v2.z; s11 = v2.w;
            s12 = v3.x; s13 = v3.y; s14 = v3.z; s15 = v3.w;
        } else {
            s0 = row_scores[b0 + 0]; s1 = row_scores[b0 + 1]; s2 = row_scores[b0 + 2]; s3 = row_scores[b0 + 3];
            s4 = row_scores[b1 + 0]; s5 = row_scores[b1 + 1]; s6 = row_scores[b1 + 2]; s7 = row_scores[b1 + 3];
            s8 = row_scores[b2 + 0]; s9 = row_scores[b2 + 1]; s10 = row_scores[b2 + 2]; s11 = row_scores[b2 + 3];
            s12 = row_scores[b3 + 0]; s13 = row_scores[b3 + 1]; s14 = row_scores[b3 + 2]; s15 = row_scores[b3 + 3];
        }
    } else {
        s0 = load_float_scalar<ScoreT>(row_scores + b0 + 0);
        s1 = load_float_scalar<ScoreT>(row_scores + b0 + 1);
        s2 = load_float_scalar<ScoreT>(row_scores + b0 + 2);
        s3 = load_float_scalar<ScoreT>(row_scores + b0 + 3);
        s4 = load_float_scalar<ScoreT>(row_scores + b1 + 0);
        s5 = load_float_scalar<ScoreT>(row_scores + b1 + 1);
        s6 = load_float_scalar<ScoreT>(row_scores + b1 + 2);
        s7 = load_float_scalar<ScoreT>(row_scores + b1 + 3);
        s8 = load_float_scalar<ScoreT>(row_scores + b2 + 0);
        s9 = load_float_scalar<ScoreT>(row_scores + b2 + 1);
        s10 = load_float_scalar<ScoreT>(row_scores + b2 + 2);
        s11 = load_float_scalar<ScoreT>(row_scores + b2 + 3);
        s12 = load_float_scalar<ScoreT>(row_scores + b3 + 0);
        s13 = load_float_scalar<ScoreT>(row_scores + b3 + 1);
        s14 = load_float_scalar<ScoreT>(row_scores + b3 + 2);
        s15 = load_float_scalar<ScoreT>(row_scores + b3 + 3);
    }

    const uint32_t o0 = float_to_ordered_u32(clamp_router_sel(s0, bias0.x));
    const uint32_t o1 = float_to_ordered_u32(clamp_router_sel(s1, bias0.y));
    const uint32_t o2 = float_to_ordered_u32(clamp_router_sel(s2, bias0.z));
    const uint32_t o3 = float_to_ordered_u32(clamp_router_sel(s3, bias0.w));
    const uint32_t o4 = float_to_ordered_u32(clamp_router_sel(s4, bias1.x));
    const uint32_t o5 = float_to_ordered_u32(clamp_router_sel(s5, bias1.y));
    const uint32_t o6 = float_to_ordered_u32(clamp_router_sel(s6, bias1.z));
    const uint32_t o7 = float_to_ordered_u32(clamp_router_sel(s7, bias1.w));
    const uint32_t o8 = float_to_ordered_u32(clamp_router_sel(s8, bias2.x));
    const uint32_t o9 = float_to_ordered_u32(clamp_router_sel(s9, bias2.y));
    const uint32_t o10 = float_to_ordered_u32(clamp_router_sel(s10, bias2.z));
    const uint32_t o11 = float_to_ordered_u32(clamp_router_sel(s11, bias2.w));
    const uint32_t o12 = float_to_ordered_u32(clamp_router_sel(s12, bias3.x));
    const uint32_t o13 = float_to_ordered_u32(clamp_router_sel(s13, bias3.y));
    const uint32_t o14 = float_to_ordered_u32(clamp_router_sel(s14, bias3.z));
    const uint32_t o15 = float_to_ordered_u32(clamp_router_sel(s15, bias3.w));

    warp_topk10_from_regs(
        lane, row,
        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15,
        o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,
        scale_ptr, pad_ptr, renormalize, weights_out, ids_out
    );
}

__global__ __launch_bounds__(kThreadsPerBlock) void fused_split_sigmoid_topk10_512_kernel(
    const float* __restrict__ logits_ptr,
    const float* __restrict__ bias_ptr,
    const float* __restrict__ scale_ptr,
    const uint8_t* __restrict__ pad_ptr,
    float* __restrict__ weights_out,
    int32_t* __restrict__ ids_out,
    int64_t num_tokens,
    int64_t logits_row_stride,
    bool renormalize
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= num_tokens) {
        return;
    }

    const float* row_l0 = logits_ptr + row * logits_row_stride;
    const float* row_l1 = row_l0 + kExperts;
    const int b0 = lane * 4;
    const int b1 = 128 + b0;
    const int b2 = 256 + b0;
    const int b3 = 384 + b0;

    const float4 bias0 = *reinterpret_cast<const float4*>(bias_ptr + b0);
    const float4 bias1 = *reinterpret_cast<const float4*>(bias_ptr + b1);
    const float4 bias2 = *reinterpret_cast<const float4*>(bias_ptr + b2);
    const float4 bias3 = *reinterpret_cast<const float4*>(bias_ptr + b3);

    auto sig_sum = [](float a, float b) {
        return __fadd_rn(exact_sigmoid(a), exact_sigmoid(b));
    };

    float s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    if ((logits_row_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(row_l0) & 15u) == 0u) {
        const float4 a0 = *reinterpret_cast<const float4*>(row_l0 + b0);
        const float4 c0 = *reinterpret_cast<const float4*>(row_l1 + b0);
        s0 = sig_sum(a0.x, c0.x); s1 = sig_sum(a0.y, c0.y);
        s2 = sig_sum(a0.z, c0.z); s3 = sig_sum(a0.w, c0.w);

        const float4 a1 = *reinterpret_cast<const float4*>(row_l0 + b1);
        const float4 c1 = *reinterpret_cast<const float4*>(row_l1 + b1);
        s4 = sig_sum(a1.x, c1.x); s5 = sig_sum(a1.y, c1.y);
        s6 = sig_sum(a1.z, c1.z); s7 = sig_sum(a1.w, c1.w);

        const float4 a2 = *reinterpret_cast<const float4*>(row_l0 + b2);
        const float4 c2 = *reinterpret_cast<const float4*>(row_l1 + b2);
        s8 = sig_sum(a2.x, c2.x); s9 = sig_sum(a2.y, c2.y);
        s10 = sig_sum(a2.z, c2.z); s11 = sig_sum(a2.w, c2.w);

        const float4 a3 = *reinterpret_cast<const float4*>(row_l0 + b3);
        const float4 c3 = *reinterpret_cast<const float4*>(row_l1 + b3);
        s12 = sig_sum(a3.x, c3.x); s13 = sig_sum(a3.y, c3.y);
        s14 = sig_sum(a3.z, c3.z); s15 = sig_sum(a3.w, c3.w);
    } else {
        s0 = sig_sum(row_l0[b0 + 0], row_l1[b0 + 0]);
        s1 = sig_sum(row_l0[b0 + 1], row_l1[b0 + 1]);
        s2 = sig_sum(row_l0[b0 + 2], row_l1[b0 + 2]);
        s3 = sig_sum(row_l0[b0 + 3], row_l1[b0 + 3]);
        s4 = sig_sum(row_l0[b1 + 0], row_l1[b1 + 0]);
        s5 = sig_sum(row_l0[b1 + 1], row_l1[b1 + 1]);
        s6 = sig_sum(row_l0[b1 + 2], row_l1[b1 + 2]);
        s7 = sig_sum(row_l0[b1 + 3], row_l1[b1 + 3]);
        s8 = sig_sum(row_l0[b2 + 0], row_l1[b2 + 0]);
        s9 = sig_sum(row_l0[b2 + 1], row_l1[b2 + 1]);
        s10 = sig_sum(row_l0[b2 + 2], row_l1[b2 + 2]);
        s11 = sig_sum(row_l0[b2 + 3], row_l1[b2 + 3]);
        s12 = sig_sum(row_l0[b3 + 0], row_l1[b3 + 0]);
        s13 = sig_sum(row_l0[b3 + 1], row_l1[b3 + 1]);
        s14 = sig_sum(row_l0[b3 + 2], row_l1[b3 + 2]);
        s15 = sig_sum(row_l0[b3 + 3], row_l1[b3 + 3]);
    }

    const uint32_t o0 = float_to_ordered_u32(clamp_router_sel(s0, bias0.x));
    const uint32_t o1 = float_to_ordered_u32(clamp_router_sel(s1, bias0.y));
    const uint32_t o2 = float_to_ordered_u32(clamp_router_sel(s2, bias0.z));
    const uint32_t o3 = float_to_ordered_u32(clamp_router_sel(s3, bias0.w));
    const uint32_t o4 = float_to_ordered_u32(clamp_router_sel(s4, bias1.x));
    const uint32_t o5 = float_to_ordered_u32(clamp_router_sel(s5, bias1.y));
    const uint32_t o6 = float_to_ordered_u32(clamp_router_sel(s6, bias1.z));
    const uint32_t o7 = float_to_ordered_u32(clamp_router_sel(s7, bias1.w));
    const uint32_t o8 = float_to_ordered_u32(clamp_router_sel(s8, bias2.x));
    const uint32_t o9 = float_to_ordered_u32(clamp_router_sel(s9, bias2.y));
    const uint32_t o10 = float_to_ordered_u32(clamp_router_sel(s10, bias2.z));
    const uint32_t o11 = float_to_ordered_u32(clamp_router_sel(s11, bias2.w));
    const uint32_t o12 = float_to_ordered_u32(clamp_router_sel(s12, bias3.x));
    const uint32_t o13 = float_to_ordered_u32(clamp_router_sel(s13, bias3.y));
    const uint32_t o14 = float_to_ordered_u32(clamp_router_sel(s14, bias3.z));
    const uint32_t o15 = float_to_ordered_u32(clamp_router_sel(s15, bias3.w));

    warp_topk10_from_regs(
        lane, row,
        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15,
        o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,
        scale_ptr, pad_ptr, renormalize, weights_out, ids_out
    );
}

// ============================================================================
// Wave 2A: Fused SM121 MXFP4 Sequential Markov Greedy Shard Pairs (`K = 256`)
// ============================================================================

__device__ __forceinline__ float dot8_e2m1_word(uint32_t w, const float* __restrict__ act8) {
    float acc = 0.0f;
    acc = __fmaf_rn(act8[0], decode_e2m1_nibble((w >> 0) & 0xfu), acc);
    acc = __fmaf_rn(act8[1], decode_e2m1_nibble((w >> 4) & 0xfu), acc);
    acc = __fmaf_rn(act8[2], decode_e2m1_nibble((w >> 8) & 0xfu), acc);
    acc = __fmaf_rn(act8[3], decode_e2m1_nibble((w >> 12) & 0xfu), acc);
    acc = __fmaf_rn(act8[4], decode_e2m1_nibble((w >> 16) & 0xfu), acc);
    acc = __fmaf_rn(act8[5], decode_e2m1_nibble((w >> 20) & 0xfu), acc);
    acc = __fmaf_rn(act8[6], decode_e2m1_nibble((w >> 24) & 0xfu), acc);
    acc = __fmaf_rn(act8[7], decode_e2m1_nibble((w >> 28) & 0xfu), acc);
    return acc;
}

template <bool kTop2>
__global__ __launch_bounds__(256) void mxfp4_markov_partials_256_kernel(
    const __nv_bfloat16* __restrict__ markov_embed,
    const uint8_t* __restrict__ w_q4,
    const uint32_t* __restrict__ w_sf,
    const __nv_bfloat16* __restrict__ base_logits,
    float* __restrict__ partial_values,
    int32_t* __restrict__ partial_indices,
    int64_t embed_row_stride,
    int64_t base_row_stride,
    int vocab,
    int num_parts
) {
    __shared__ float s_act[256];
    __shared__ int s_sfa[8];
    __shared__ float s_best_v[8];
    __shared__ int32_t s_best_i[8];
    __shared__ float s_sec_v[8];
    __shared__ int32_t s_sec_i[8];

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int part = static_cast<int>(blockIdx.x);
    const int64_t row = static_cast<int64_t>(blockIdx.y);

    // 1. Cooperative 1-element/thread block-32 MXFP8 cast of `markov_embed[row, 0..255]`,
    //    matching `quant_common.py` (`round_sf=True, use_packed_ue8m0=True, sf_inv_dtype=bfloat16`).
    const __nv_bfloat16 x_bf16 = markov_embed[row * embed_row_stride + tx];
    const float x_f = __bfloat162float(x_bf16);
    float amax = fabsf(x_f);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float clamped_amax = fmaxf(amax, 1e-4f);
    const uint32_t sf_bits = __float_as_uint(__fmul_rn(clamped_amax, 1.0f / 448.0f));
    const int exp_sf = static_cast<int>(((sf_bits - 1u) >> 23) + 1u) - 127;
    const uint16_t inv_bf16_raw = static_cast<uint16_t>(127 - exp_sf) << 7;
    const __nv_bfloat16 sf_inv_bf16 = *reinterpret_cast<const __nv_bfloat16*>(&inv_bf16_raw);
    const __nv_bfloat16 prod_bf16 = __hmul(x_bf16, sf_inv_bf16);
    const uint8_t q_e4m3 = cvt_f32_to_e4m3_u8(__bfloat162float(prod_bf16));
    s_act[tx] = decode_e4m3_u8(q_e4m3);
    if (lane == 0) {
        s_sfa[warp_id] = exp_sf;
    }
    __syncthreads();

    // 2. Coalesced 8-lane/row (`128B` cache line per vocab row, `4` rows/warp = `32` rows/CTA)
    //    streaming `MXFP8 x MXFP4` projection + inline BF16 `base + bias` top-1/top-2 reduction.
    const int sub_lane = lane & 7;        // block g in 0..7 (`k = g*32 .. g*32+31`)
    const int row_in_warp = lane >> 3;    // 0..3
    const int row_in_cta = warp_id * 4 + row_in_warp;  // 0..31
    const int group_base = lane & 24;     // 0, 8, 16, 24
    const float* act_g = s_act + sub_lane * 32;
    const int exp_a = s_sfa[sub_lane];
    const __nv_bfloat16* base_row = base_logits + row * base_row_stride;

    float best_v = -INFINITY;
    int32_t best_i = kInt32Max;
    float sec_v = -INFINITY;
    int32_t sec_i = kInt32Max;

    const int part_start = part * kGreedyBlock;
    for (int off = 0; off < kGreedyBlock; off += 32) {
        const int col = part_start + off + row_in_cta;
        float blk_scaled = 0.0f;
        if (col < vocab) {
            const uint4 w16 = reinterpret_cast<const uint4*>(
                w_q4 + static_cast<int64_t>(col) * 128
            )[sub_lane];
            const uint8_t ew_u8 = reinterpret_cast<const uint8_t*>(
                w_sf + static_cast<int64_t>(col) * 2
            )[sub_lane];
            float blk = 0.0f;
            blk = __fadd_rn(blk, dot8_e2m1_word(w16.x, act_g + 0));
            blk = __fadd_rn(blk, dot8_e2m1_word(w16.y, act_g + 8));
            blk = __fadd_rn(blk, dot8_e2m1_word(w16.z, act_g + 16));
            blk = __fadd_rn(blk, dot8_e2m1_word(w16.w, act_g + 24));
            blk_scaled = ldexpf(blk, exp_a + (static_cast<int>(ew_u8) - 127));
        }

        // Sequential k-block accumulation `b0 + b1 + ... + b7` matching MMA k-loop order.
        const float b1 = __shfl_sync(0xffffffffu, blk_scaled, group_base + 1);
        const float b2 = __shfl_sync(0xffffffffu, blk_scaled, group_base + 2);
        const float b3 = __shfl_sync(0xffffffffu, blk_scaled, group_base + 3);
        const float b4 = __shfl_sync(0xffffffffu, blk_scaled, group_base + 4);
        const float b5 = __shfl_sync(0xffffffffu, blk_scaled, group_base + 5);
        const float b6 = __shfl_sync(0xffffffffu, blk_scaled, group_base + 6);
        const float b7 = __shfl_sync(0xffffffffu, blk_scaled, group_base + 7);

        if (sub_lane == 0 && col < vocab) {
            float acc = blk_scaled;
            acc = __fadd_rn(acc, b1);
            acc = __fadd_rn(acc, b2);
            acc = __fadd_rn(acc, b3);
            acc = __fadd_rn(acc, b4);
            acc = __fadd_rn(acc, b5);
            acc = __fadd_rn(acc, b6);
            acc = __fadd_rn(acc, b7);
            const __nv_bfloat16 bias_bf16 = __float2bfloat16_rn(acc);
            const __nv_bfloat16 sum_bf16 = __hadd(base_row[col], bias_bf16);
            const float val = __bfloat162float(sum_bf16);
            if constexpr (kTop2) {
                update_top2(best_v, best_i, sec_v, sec_i, val, col);
            } else {
                update_top1(best_v, best_i, val, col);
            }
        }
    }

    // Reduce across all 32 lanes of each warp (non-owner `sub_lane != 0` hold `-inf, INT32_MAX`).
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
        if constexpr (kTop2) {
            const float ov2 = __shfl_xor_sync(0xffffffffu, sec_v, mask);
            const int32_t oi2 = __shfl_xor_sync(0xffffffffu, sec_i, mask);
            update_top2(best_v, best_i, sec_v, sec_i, ov, oi);
            update_top2(best_v, best_i, sec_v, sec_i, ov2, oi2);
        } else {
            update_top1(best_v, best_i, ov, oi);
        }
    }

    if (lane == 0) {
        s_best_v[warp_id] = best_v;
        s_best_i[warp_id] = best_i;
        if constexpr (kTop2) {
            s_sec_v[warp_id] = sec_v;
            s_sec_i[warp_id] = sec_i;
        }
    }
    __syncthreads();

    if (tx == 0) {
        float fv = s_best_v[0];
        int32_t fi = s_best_i[0];
        float sv = kTop2 ? s_sec_v[0] : -INFINITY;
        int32_t si = kTop2 ? s_sec_i[0] : kInt32Max;
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if constexpr (kTop2) {
                update_top2(fv, fi, sv, si, s_best_v[w], s_best_i[w]);
                update_top2(fv, fi, sv, si, s_sec_v[w], s_sec_i[w]);
            } else {
                update_top1(fv, fi, s_best_v[w], s_best_i[w]);
            }
        }
        if constexpr (kTop2) {
            const int64_t slot = (row * static_cast<int64_t>(num_parts) + part) * 2;
            partial_values[slot] = fv;
            partial_values[slot + 1] = sv;
            partial_indices[slot] = fi;
            partial_indices[slot + 1] = si;
        } else {
            const int64_t slot = row * static_cast<int64_t>(num_parts) + part;
            partial_values[slot] = fv;
            partial_indices[slot] = fi;
        }
    }
}

template <bool kTop2>
__global__ __launch_bounds__(32) void mxfp4_markov_finish_kernel(
    const float* __restrict__ partial_values,
    const int32_t* __restrict__ partial_indices,
    float* __restrict__ pairs,
    int slots_per_row,
    int64_t pairs_row_stride,
    int vocab_start
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t row_base = row * static_cast<int64_t>(slots_per_row);

    float best_v = -INFINITY;
    int32_t best_i = kInt32Max;
    float sec_v = -INFINITY;
    int32_t sec_i = kInt32Max;

    for (int s = lane; s < slots_per_row; s += 32) {
        const float v = partial_values[row_base + s];
        const int32_t idx = partial_indices[row_base + s];
        if constexpr (kTop2) {
            update_top2(best_v, best_i, sec_v, sec_i, v, idx);
        } else {
            update_top1(best_v, best_i, v, idx);
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
        if constexpr (kTop2) {
            const float ov2 = __shfl_xor_sync(0xffffffffu, sec_v, mask);
            const int32_t oi2 = __shfl_xor_sync(0xffffffffu, sec_i, mask);
            update_top2(best_v, best_i, sec_v, sec_i, ov, oi);
            update_top2(best_v, best_i, sec_v, sec_i, ov2, oi2);
        } else {
            update_top1(best_v, best_i, ov, oi);
        }
    }

    if (lane == 0) {
        float* dst = pairs + row * pairs_row_stride;
        dst[0] = best_v;
        dst[1] = static_cast<float>(best_i + vocab_start);
        if constexpr (kTop2) {
            const bool has_sec = (sec_i < kInt32Max);
            dst[2] = has_sec ? sec_v : -INFINITY;
            dst[3] = has_sec ? static_cast<float>(sec_i + vocab_start)
                             : static_cast<float>(1 << 30);
        }
    }
}

// ============================================================================
// Wave 2B: Decode & Prefill Fused Block-32 UE8M0 MXFP8 Cast Kernels
// ============================================================================

__global__ __launch_bounds__(256) void zero_tail_sf_u32_kernel(
    uint32_t* __restrict__ sf_u32,
    int64_t start_row,
    int64_t end_row,
    int64_t sf_stride_u32,
    int64_t sf_cols_u32
) {
    const int64_t r = start_row + static_cast<int64_t>(blockIdx.y);
    const int64_t c = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (r < end_row && c < sf_cols_u32) {
        sf_u32[r * sf_stride_u32 + c] = 0u;
    }
}

inline void maybe_zero_tail_sf(
    at::Tensor& out_sf_u8,
    int64_t valid_rows,
    int64_t logical_cols_k,
    cudaStream_t stream
) {
    const int64_t total_rows = out_sf_u8.size(0);
    if (total_rows <= valid_rows) {
        return;
    }
    const int64_t sf_cols_u32 = logical_cols_k / 128;
    const int64_t sf_stride_u32 = out_sf_u8.stride(0) / 4;
    const dim3 grid(
        static_cast<unsigned int>((sf_cols_u32 + 255) / 256),
        static_cast<unsigned int>(total_rows - valid_rows)
    );
    zero_tail_sf_u32_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<uint32_t*>(out_sf_u8.data_ptr()),
        valid_rows,
        total_rows,
        sf_stride_u32,
        sf_cols_u32
    );
}

// 1-pass `head_dim = 512 (nope = 448, rope = 64)` inverse RoPE + block-32 MXFP8 cast.
// 128 threads/CTA = 4 elements/thread (`uint2` = 4x BF16). Every 8 consecutive lanes
// form one 32-element MXFP8 group (`4` groups/warp = `1` packed uint32 scale word/warp).
template <typename PosT, typename CosT>
__global__ __launch_bounds__(128) void inv_rope_mxfp8_cast_512_kernel(
    const __nv_bfloat16* __restrict__ o_ptr,
    const PosT* __restrict__ positions_ptr,
    const CosT* __restrict__ cos_sin_ptr,
    uint8_t* __restrict__ out_q_ptr,
    uint32_t* __restrict__ out_sf_u32_ptr,
    int64_t o_stride_tok,
    int64_t o_stride_head,
    int64_t cs_stride_pos,
    int64_t out_q_stride_m,
    int64_t out_sf_u32_stride_m
) {
    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    const int64_t head = static_cast<int64_t>(blockIdx.y);
    const int tx = static_cast<int>(threadIdx.x);  // 0..127 -> cols tx*4 .. tx*4 + 3
    const int warp_id = tx >> 5;                   // 0..3 -> 128-col quadrant
    const int lane = tx & 31;
    const int col0 = tx * 4;

    const __nv_bfloat16* src = o_ptr + tok * o_stride_tok + head * o_stride_head + col0;
    float v0, v1, v2, v3;
    if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) {
        const uint2 raw = *reinterpret_cast<const uint2*>(src);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f01 = __bfloat1622float2(p2[0]);
        const float2 f23 = __bfloat1622float2(p2[1]);
        v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
    } else {
        v0 = __bfloat162float(src[0]);
        v1 = __bfloat162float(src[1]);
        v2 = __bfloat162float(src[2]);
        v3 = __bfloat162float(src[3]);
    }

    if (tx >= 112) {
        const int64_t pos = static_cast<int64_t>(positions_ptr[tok]);
        const int pair_idx = (tx - 112) * 2;  // 0..30 (2 RoPE pairs per thread)
        const CosT* cs_base = cos_sin_ptr + pos * cs_stride_pos;
        const float c0 = load_float_scalar<CosT>(cs_base + pair_idx + 0);
        const float c1 = load_float_scalar<CosT>(cs_base + pair_idx + 1);
        const float s0 = load_float_scalar<CosT>(cs_base + 32 + pair_idx + 0);
        const float s1 = load_float_scalar<CosT>(cs_base + 32 + pair_idx + 1);

        const float r0_e = __fadd_rn(__fmul_rn(v0, c0), __fmul_rn(v1, s0));
        const float r0_o = __fsub_rn(__fmul_rn(v1, c0), __fmul_rn(v0, s0));
        const float r1_e = __fadd_rn(__fmul_rn(v2, c1), __fmul_rn(v3, s1));
        const float r1_o = __fsub_rn(__fmul_rn(v3, c1), __fmul_rn(v2, s1));
        v0 = bf16_round_to_f32(r0_e);
        v1 = bf16_round_to_f32(r0_o);
        v2 = bf16_round_to_f32(r1_e);
        v3 = bf16_round_to_f32(r1_o);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const uint32_t ue8m0 = compute_mxfp8_ue8m0(amax, 1e-4f);
    const float inv_s = ue8m0_inv_scale(ue8m0);

    const uint32_t q0 = cvt_f32_to_e4m3_u8(__fmul_rn(v0, inv_s));
    const uint32_t q1 = cvt_f32_to_e4m3_u8(__fmul_rn(v1, inv_s));
    const uint32_t q2 = cvt_f32_to_e4m3_u8(__fmul_rn(v2, inv_s));
    const uint32_t q3 = cvt_f32_to_e4m3_u8(__fmul_rn(v3, inv_s));
    const uint32_t q_pack = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    *reinterpret_cast<uint32_t*>(out_q_ptr + tok * out_q_stride_m + head * 512 + col0) = q_pack;

    const uint32_t s_b0 = __shfl_sync(0xffffffffu, ue8m0, 0);
    const uint32_t s_b1 = __shfl_sync(0xffffffffu, ue8m0, 8);
    const uint32_t s_b2 = __shfl_sync(0xffffffffu, ue8m0, 16);
    const uint32_t s_b3 = __shfl_sync(0xffffffffu, ue8m0, 24);
    if (lane == 0) {
        out_sf_u32_ptr[tok * out_sf_u32_stride_m + head * 4 + warp_id] =
            (s_b0 & 0xffu) | ((s_b1 & 0xffu) << 8) | ((s_b2 & 0xffu) << 16) | ((s_b3 & 0xffu) << 24);
    }
}

// Helper: quantize 8 FP32 values per thread (`4` lanes = `32` elements, `16` lanes = `128` elements = `1` uint32 scale)
// and write `uint2` (`8` FP8 bytes) + `uint32_t` packed UE8M0 scale.
__device__ __forceinline__ void quant8_mxfp8_store(
    int lane,
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    uint8_t* __restrict__ dst_q8,
    uint32_t* __restrict__ dst_sf_u32_base,
    int sf_u32_idx_base
) {
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
        fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)))
    );
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const uint32_t ue8m0 = compute_mxfp8_ue8m0(amax, 1e-4f);
    const float inv_s = ue8m0_inv_scale(ue8m0);

    const uint32_t lo = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y0, inv_s))) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y1, inv_s))) << 8) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y2, inv_s))) << 16) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y3, inv_s))) << 24);
    const uint32_t hi = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y4, inv_s))) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y5, inv_s))) << 8) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y6, inv_s))) << 16) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y7, inv_s))) << 24);
    *reinterpret_cast<uint2*>(dst_q8) = make_uint2(lo, hi);

    // Lanes 0..15 form 128-element group 0 (sub-groups at lanes 0, 4, 8, 12);
    // Lanes 16..31 form 128-element group 1 (sub-groups at lanes 16, 20, 24, 28).
    const int half_base = lane & 16;
    const uint32_t b0 = __shfl_sync(0xffffffffu, ue8m0, half_base + 0);
    const uint32_t b1 = __shfl_sync(0xffffffffu, ue8m0, half_base + 4);
    const uint32_t b2 = __shfl_sync(0xffffffffu, ue8m0, half_base + 8);
    const uint32_t b3 = __shfl_sync(0xffffffffu, ue8m0, half_base + 12);
    if ((lane & 15) == 0) {
        dst_sf_u32_base[sf_u32_idx_base + (lane >> 4)] =
            (b0 & 0xffu) | ((b1 & 0xffu) << 8) | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
    }
}

__device__ __forceinline__ void load8_bf16_as_f32(
    const __nv_bfloat16* src,
    float& f0, float& f1, float& f2, float& f3,
    float& f4, float& f5, float& f6, float& f7
) {
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        const uint4 u = *reinterpret_cast<const uint4*>(src);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 a = __bfloat1622float2(p[0]);
        const float2 b = __bfloat1622float2(p[1]);
        const float2 c = __bfloat1622float2(p[2]);
        const float2 d = __bfloat1622float2(p[3]);
        f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
        f4 = c.x; f5 = c.y; f6 = d.x; f7 = d.y;
    } else {
        f0 = __bfloat162float(src[0]); f1 = __bfloat162float(src[1]);
        f2 = __bfloat162float(src[2]); f3 = __bfloat162float(src[3]);
        f4 = __bfloat162float(src[4]); f5 = __bfloat162float(src[5]);
        f6 = __bfloat162float(src[6]); f7 = __bfloat162float(src[7]);
    }
}

__device__ __forceinline__ void load4_bf16_as_f32(
    const __nv_bfloat16* src,
    float& f0, float& f1, float& f2, float& f3
) {
    if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2*>(src);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 a = __bfloat1622float2(p[0]);
        const float2 b = __bfloat1622float2(p[1]);
        f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
    } else {
        f0 = __bfloat162float(src[0]); f1 = __bfloat162float(src[1]);
        f2 = __bfloat162float(src[2]); f3 = __bfloat162float(src[3]);
    }
}

// Quantize 4 FP32 values/thread (`32` lanes = `128` elements = `4` x 32-elem MXFP8 groups = `1` uint32 scale).
// Because `cols % 128 == 0`, every warp is 100% converged (`0` partial-warp exits).
__device__ __forceinline__ void quant4_mxfp8_warp128_store(
    int lane,
    float y0, float y1, float y2, float y3,
    uint8_t* __restrict__ dst_q4,
    uint32_t* __restrict__ dst_sf_u32_word
) {
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const uint32_t ue8m0 = compute_mxfp8_ue8m0(amax, 1e-4f);
    const float inv_s = ue8m0_inv_scale(ue8m0);

    const uint32_t q_pack = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y0, inv_s))) |
                            (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y1, inv_s))) << 8) |
                            (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y2, inv_s))) << 16) |
                            (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y3, inv_s))) << 24);
    *reinterpret_cast<uint32_t*>(dst_q4) = q_pack;

    const uint32_t b0 = __shfl_sync(0xffffffffu, ue8m0, 0);
    const uint32_t b1 = __shfl_sync(0xffffffffu, ue8m0, 8);
    const uint32_t b2 = __shfl_sync(0xffffffffu, ue8m0, 16);
    const uint32_t b3 = __shfl_sync(0xffffffffu, ue8m0, 24);
    if (lane == 0) {
        *dst_sf_u32_word = (b0 & 0xffu) | ((b1 & 0xffu) << 8) | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
    }
}

template <bool kApplySigmoid>
__global__ __launch_bounds__(128) void gated_mxfp8_cast_kernel(
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ g_ptr,
    uint8_t* __restrict__ out_q_ptr,
    uint32_t* __restrict__ out_sf_u32_ptr,
    int64_t z_stride_m,
    int64_t g_stride_m,
    int64_t out_q_stride_m,
    int64_t out_sf_u32_stride_m,
    int cols
) {
    const int tx = static_cast<int>(threadIdx.x);  // 4 warps * 128 cols/warp = 512 cols/CTA
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int warp_col = static_cast<int>(blockIdx.x) * 512 + warp_id * 128;
    if (warp_col >= cols) {
        return;
    }
    const int col0 = warp_col + lane * 4;
    const int64_t row = static_cast<int64_t>(blockIdx.y);

    float z0, z1, z2, z3, g0, g1, g2, g3;
    load4_bf16_as_f32(z_ptr + row * z_stride_m + col0, z0, z1, z2, z3);
    load4_bf16_as_f32(g_ptr + row * g_stride_m + col0, g0, g1, g2, g3);

    auto eval_one = [](float zv, float gv) {
        const float sv = kApplySigmoid ? bf16_round_to_f32(exact_sigmoid(gv)) : gv;
        return bf16_round_to_f32(__fmul_rn(zv, sv));
    };

    quant4_mxfp8_warp128_store(
        lane,
        eval_one(z0, g0), eval_one(z1, g1), eval_one(z2, g2), eval_one(z3, g3),
        out_q_ptr + row * out_q_stride_m + col0,
        out_sf_u32_ptr + row * out_sf_u32_stride_m + static_cast<int>(blockIdx.x) * 4 + warp_id
    );
}

__device__ __forceinline__ float eval_situ_mul_elem(
    float gv, float uv, float half_beta, float inv_beta, float linear_beta, float inv_linear_beta, bool clamp_up
) {
    const float t1 = tanhf(__fmul_rn(gv, inv_beta));
    const float t2 = tanhf(__fmul_rn(gv, 0.5f));
    const float gate_out = __fmul_rn(__fmul_rn(half_beta, t1), __fadd_rn(1.0f, t2));
    const float up_out = clamp_up ? __fmul_rn(linear_beta, tanhf(__fmul_rn(uv, inv_linear_beta))) : uv;
    return bf16_round_to_f32(__fmul_rn(gate_out, up_out));
}

template <bool kClampUp>
__global__ __launch_bounds__(128) void situ_mxfp8_cast_kernel(
    const __nv_bfloat16* __restrict__ gu_ptr,
    uint8_t* __restrict__ out_q_ptr,
    uint32_t* __restrict__ out_sf_u32_ptr,
    int64_t gu_stride_m,
    int64_t out_q_stride_m,
    int64_t out_sf_u32_stride_m,
    int inter,
    float half_beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta
) {
    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int warp_col = static_cast<int>(blockIdx.x) * 512 + warp_id * 128;
    if (warp_col >= inter) {
        return;
    }
    const int col0 = warp_col + lane * 4;
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const __nv_bfloat16* row_gu = gu_ptr + row * gu_stride_m;

    float g0, g1, g2, g3, u0, u1, u2, u3;
    load4_bf16_as_f32(row_gu + col0, g0, g1, g2, g3);
    load4_bf16_as_f32(row_gu + inter + col0, u0, u1, u2, u3);

    quant4_mxfp8_warp128_store(
        lane,
        eval_situ_mul_elem(g0, u0, half_beta, inv_beta, linear_beta, inv_linear_beta, kClampUp),
        eval_situ_mul_elem(g1, u1, half_beta, inv_beta, linear_beta, inv_linear_beta, kClampUp),
        eval_situ_mul_elem(g2, u2, half_beta, inv_beta, linear_beta, inv_linear_beta, kClampUp),
        eval_situ_mul_elem(g3, u3, half_beta, inv_beta, linear_beta, inv_linear_beta, kClampUp),
        out_q_ptr + row * out_q_stride_m + col0,
        out_sf_u32_ptr + row * out_sf_u32_stride_m + static_cast<int>(blockIdx.x) * 4 + warp_id
    );
}

template <int kThreads, int kPacksPerThread>
__global__ __launch_bounds__(kThreads) void rmsnorm_mxfp8_cast_reg_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    uint8_t* __restrict__ out_q_ptr,
    uint32_t* __restrict__ out_sf_u32_ptr,
    int64_t x_stride_m,
    int64_t out_q_stride_m,
    int64_t out_sf_u32_stride_m,
    float eps
) {
    constexpr int kWarps = kThreads / 32;
    constexpr int kHidden = kThreads * 8 * kPacksPerThread;
    __shared__ float s_warp_sq[kWarps];

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const __nv_bfloat16* row_x = x_ptr + row * x_stride_m;

    float x0, x1, x2, x3, x4, x5, x6, x7;
    float w0, w1, w2, w3, w4, w5, w6, w7;
    const int c0 = tx * 8;
    load8_bf16_as_f32(row_x + c0, x0, x1, x2, x3, x4, x5, x6, x7);
    load8_bf16_as_f32(w_ptr + c0, w0, w1, w2, w3, w4, w5, w6, w7);

    float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;

    float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f, xa3 = 0.0f;
    float xa4 = 0.0f, xa5 = 0.0f, xa6 = 0.0f, xa7 = 0.0f;
    float wa0 = 0.0f, wa1 = 0.0f, wa2 = 0.0f, wa3 = 0.0f;
    float wa4 = 0.0f, wa5 = 0.0f, wa6 = 0.0f, wa7 = 0.0f;
    if constexpr (kPacksPerThread == 2) {
        const int c1 = (kThreads * 8) + tx * 8;
        load8_bf16_as_f32(row_x + c1, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7);
        load8_bf16_as_f32(w_ptr + c1, wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7);
        sq += xa0 * xa0 + xa1 * xa1 + xa2 * xa2 + xa3 * xa3 +
              xa4 * xa4 + xa5 * xa5 + xa6 * xa6 + xa7 * xa7;
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) {
        s_warp_sq[warp_id] = sq;
    }
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        total_sq += s_warp_sq[w];
    }
    const float rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(kHidden)) + eps);

    auto norm_elem = [rstd](float xv, float wv) {
        return bf16_round_to_f32(__fmul_rn(__fmul_rn(xv, rstd), wv));
    };

    uint8_t* row_q = out_q_ptr + row * out_q_stride_m;
    uint32_t* row_sf = out_sf_u32_ptr + row * out_sf_u32_stride_m;
    quant8_mxfp8_store(
        lane,
        norm_elem(x0, w0), norm_elem(x1, w1), norm_elem(x2, w2), norm_elem(x3, w3),
        norm_elem(x4, w4), norm_elem(x5, w5), norm_elem(x6, w6), norm_elem(x7, w7),
        row_q + c0,
        row_sf,
        warp_id * 2
    );
    if constexpr (kPacksPerThread == 2) {
        const int c1 = (kThreads * 8) + tx * 8;
        quant8_mxfp8_store(
            lane,
            norm_elem(xa0, wa0), norm_elem(xa1, wa1), norm_elem(xa2, wa2), norm_elem(xa3, wa3),
            norm_elem(xa4, wa4), norm_elem(xa5, wa5), norm_elem(xa6, wa6), norm_elem(xa7, wa7),
            row_q + c1,
            row_sf,
            kWarps * 2 + warp_id * 2
        );
    }
}

// ============================================================================
// Wave 2C: Eager SP-Prefill & Zero-SM RoCE Staging Kernels
// ============================================================================

template <typename IdT>
__global__ __launch_bounds__(256) void vocab_embed_masked_bf16_kernel(
    const IdT* __restrict__ input_ids,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ dst,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t valid_rows,
    int64_t total_rows,
    int64_t cols_vec8
) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int64_t vcol = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (row >= total_rows || vcol >= cols_vec8) {
        return;
    }

    uint4 out_val = make_uint4(0u, 0u, 0u, 0u);
    if (row < valid_rows) {
        const int64_t tok = static_cast<int64_t>(input_ids[row]);
        if (tok >= vocab_start && tok < vocab_end) {
            const uint4* w_row = reinterpret_cast<const uint4*>(
                weight + (tok - vocab_start) * (cols_vec8 * 8)
            );
            out_val = w_row[vcol];
        }
    }
    reinterpret_cast<uint4*>(dst + row * (cols_vec8 * 8))[vcol] = out_val;
}

// Helper: 1x128 DeepGEMM UE8M0 quantization across half-warp (`16` lanes * `8` elems = `128` elems).
// `2` groups of `128` per warp -> `4` groups (`512` cols) per `2` warps = `1` TMA col-major `int32` scale word.
__device__ __forceinline__ void quant8_deepgemm_1x128_store(
    int lane,
    int warp_id,
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    uint8_t* __restrict__ dst_q8,
    uint32_t* __restrict__ s_exp_sub
) {
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
        fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)))
    );
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const uint32_t ue8m0 = compute_mxfp8_ue8m0(amax, 1e-10f);
    const float inv_s = ue8m0_inv_scale(ue8m0);

    const uint32_t lo = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y0, inv_s))) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y1, inv_s))) << 8) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y2, inv_s))) << 16) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y3, inv_s))) << 24);
    const uint32_t hi = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y4, inv_s))) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y5, inv_s))) << 8) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y6, inv_s))) << 16) |
                        (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y7, inv_s))) << 24);
    *reinterpret_cast<uint2*>(dst_q8) = make_uint2(lo, hi);

    if ((lane & 15) == 0) {
        s_exp_sub[warp_id * 2 + (lane >> 4)] = ue8m0 & 0xffu;
    }
}

template <int kThreads, int kPacksPerThread>
__global__ __launch_bounds__(kThreads) void rmsnorm_fp8_quant_deepgemm_reg_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    uint8_t* __restrict__ q_ptr,
    int32_t* __restrict__ s_ptr,
    int64_t x_stride_row,
    int64_t s_stride_col,
    float eps
) {
    constexpr int kWarps = kThreads / 32;
    constexpr int kHidden = kThreads * 8 * kPacksPerThread;
    constexpr int kSCols = kHidden / 512;
    __shared__ float s_warp_sq[kWarps];
    __shared__ uint32_t s_exp_u8[kSCols * 4];

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const __nv_bfloat16* row_x = x_ptr + row * x_stride_row;

    float x0, x1, x2, x3, x4, x5, x6, x7;
    float w0, w1, w2, w3, w4, w5, w6, w7;
    const int c0 = tx * 8;
    load8_bf16_as_f32(row_x + c0, x0, x1, x2, x3, x4, x5, x6, x7);
    load8_bf16_as_f32(w_ptr + c0, w0, w1, w2, w3, w4, w5, w6, w7);
    float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;

    float xa0 = 0.0f, xa1 = 0.0f, xa2 = 0.0f, xa3 = 0.0f;
    float xa4 = 0.0f, xa5 = 0.0f, xa6 = 0.0f, xa7 = 0.0f;
    float wa0 = 0.0f, wa1 = 0.0f, wa2 = 0.0f, wa3 = 0.0f;
    float wa4 = 0.0f, wa5 = 0.0f, wa6 = 0.0f, wa7 = 0.0f;
    if constexpr (kPacksPerThread == 2) {
        const int c1 = (kThreads * 8) + tx * 8;
        load8_bf16_as_f32(row_x + c1, xa0, xa1, xa2, xa3, xa4, xa5, xa6, xa7);
        load8_bf16_as_f32(w_ptr + c1, wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7);
        sq += xa0 * xa0 + xa1 * xa1 + xa2 * xa2 + xa3 * xa3 +
              xa4 * xa4 + xa5 * xa5 + xa6 * xa6 + xa7 * xa7;
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) {
        s_warp_sq[warp_id] = sq;
    }
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        total_sq += s_warp_sq[w];
    }
    const float rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(kHidden)) + eps);
    auto norm_elem = [rstd](float xv, float wv) {
        return bf16_round_to_f32(__fmul_rn(__fmul_rn(xv, rstd), wv));
    };

    uint8_t* row_q = q_ptr + row * kHidden;
    quant8_deepgemm_1x128_store(
        lane, warp_id,
        norm_elem(x0, w0), norm_elem(x1, w1), norm_elem(x2, w2), norm_elem(x3, w3),
        norm_elem(x4, w4), norm_elem(x5, w5), norm_elem(x6, w6), norm_elem(x7, w7),
        row_q + c0,
        s_exp_u8
    );
    if constexpr (kPacksPerThread == 2) {
        const int c1 = (kThreads * 8) + tx * 8;
        quant8_deepgemm_1x128_store(
            lane, kWarps + warp_id,
            norm_elem(xa0, wa0), norm_elem(xa1, wa1), norm_elem(xa2, wa2), norm_elem(xa3, wa3),
            norm_elem(xa4, wa4), norm_elem(xa5, wa5), norm_elem(xa6, wa6), norm_elem(xa7, wa7),
            row_q + c1,
            s_exp_u8
        );
    }
    __syncthreads();

    if (tx < kSCols) {
        const uint32_t packed = s_exp_u8[tx * 4 + 0] |
                                (s_exp_u8[tx * 4 + 1] << 8) |
                                (s_exp_u8[tx * 4 + 2] << 16) |
                                (s_exp_u8[tx * 4 + 3] << 24);
        s_ptr[static_cast<int64_t>(tx) * s_stride_col + row] = static_cast<int32_t>(packed);
    }
}

// 4 warps/CTA = 4 `1x128` groups (`512` cols/CTA) = 1 packed `int32` TMA scale word.
template <bool kClampUp>
__global__ __launch_bounds__(128) void situ_mul_fp8_quant_deepgemm_kernel(
    const __nv_bfloat16* __restrict__ gu_ptr,
    uint8_t* __restrict__ q_ptr,
    int32_t* __restrict__ s_ptr,
    int64_t gu_stride_row,
    int64_t s_stride_col,
    int inter,
    int num_groups,
    float half_beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta
) {
    __shared__ uint32_t s_exp[4];
    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;  // sub in 0..3
    const int lane = tx & 31;     // 4 elems/lane -> 128 elems/warp
    const int sg = static_cast<int>(blockIdx.x);
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int g = sg * 4 + warp_id;

    if (lane == 0) {
        s_exp[warp_id] = 0u;
    }

    if (g < num_groups) {
        const int col0 = g * 128 + lane * 4;
        const __nv_bfloat16* g_src = gu_ptr + row * gu_stride_row + col0;
        const __nv_bfloat16* u_src = g_src + inter;

        float g0, g1, g2, g3, u0, u1, u2, u3;
        if ((reinterpret_cast<uintptr_t>(g_src) & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(u_src) & 7u) == 0u) {
            const uint2 gr = *reinterpret_cast<const uint2*>(g_src);
            const uint2 ur = *reinterpret_cast<const uint2*>(u_src);
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gr);
            const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&ur);
            const float2 gf0 = __bfloat1622float2(gp[0]);
            const float2 gf1 = __bfloat1622float2(gp[1]);
            const float2 uf0 = __bfloat1622float2(up[0]);
            const float2 uf1 = __bfloat1622float2(up[1]);
            g0 = gf0.x; g1 = gf0.y; g2 = gf1.x; g3 = gf1.y;
            u0 = uf0.x; u1 = uf0.y; u2 = uf1.x; u3 = uf1.y;
        } else {
            g0 = __bfloat162float(g_src[0]); g1 = __bfloat162float(g_src[1]);
            g2 = __bfloat162float(g_src[2]); g3 = __bfloat162float(g_src[3]);
            u0 = __bfloat162float(u_src[0]); u1 = __bfloat162float(u_src[1]);
            u2 = __bfloat162float(u_src[2]); u3 = __bfloat162float(u_src[3]);
        }

        const float y0 = eval_situ_mul_elem(g0, u0, half_beta, inv_beta, linear_beta, inv_linear_beta, kClampUp);
        const float y1 = eval_situ_mul_elem(g1, u1, half_beta, inv_beta, linear_beta, inv_linear_beta, kClampUp);
        const float y2 = eval_situ_mul_elem(g2, u2, half_beta, inv_beta, linear_beta, inv_linear_beta, kClampUp);
        const float y3 = eval_situ_mul_elem(g3, u3, half_beta, inv_beta, linear_beta, inv_linear_beta, kClampUp);

        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        }

        const uint32_t ue8m0 = compute_mxfp8_ue8m0(amax, 1e-10f);
        const float inv_s = ue8m0_inv_scale(ue8m0);

        const uint32_t q4 = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y0, inv_s))) |
                            (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y1, inv_s))) << 8) |
                            (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y2, inv_s))) << 16) |
                            (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y3, inv_s))) << 24);
        *reinterpret_cast<uint32_t*>(q_ptr + row * static_cast<int64_t>(inter) + col0) = q4;
        if (lane == 0) {
            s_exp[warp_id] = ue8m0 & 0xffu;
        }
    }
    __syncthreads();

    if (tx == 0) {
        const uint32_t packed = s_exp[0] | (s_exp[1] << 8) | (s_exp[2] << 16) | (s_exp[3] << 24);
        s_ptr[static_cast<int64_t>(sg) * s_stride_col + row] = static_cast<int32_t>(packed);
    }
}

__global__ __launch_bounds__(128) void mhc_post_mean_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const float* __restrict__ pm_ptr,
    const float* __restrict__ cm_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t x_stride_tok,
    int64_t r_stride_tok,
    int64_t r_stride_stream,
    int64_t out_stride_tok,
    int cols
) {
    __shared__ float s_pm[4];
    __shared__ float s_cm[16];

    const int tx = static_cast<int>(threadIdx.x);
    const int64_t tok = static_cast<int64_t>(blockIdx.y);
    if (tx < 4) {
        s_pm[tx] = pm_ptr[tok * 4 + tx];
    }
    if (tx < 16) {
        s_cm[tx] = cm_ptr[tok * 16 + tx];
    }
    __syncthreads();

    const int col0 = static_cast<int>(blockIdx.x) * 1024 + tx * 8;
    if (col0 >= cols) {
        return;
    }

    float x0, x1, x2, x3, x4, x5, x6, x7;
    float r00, r01, r02, r03, r04, r05, r06, r07;
    float r10, r11, r12, r13, r14, r15, r16, r17;
    float r20, r21, r22, r23, r24, r25, r26, r27;
    float r30, r31, r32, r33, r34, r35, r36, r37;

    const __nv_bfloat16* r_tok = r_ptr + tok * r_stride_tok;
    load8_bf16_as_f32(x_ptr + tok * x_stride_tok + col0, x0, x1, x2, x3, x4, x5, x6, x7);
    load8_bf16_as_f32(r_tok + 0 * r_stride_stream + col0, r00, r01, r02, r03, r04, r05, r06, r07);
    load8_bf16_as_f32(r_tok + 1 * r_stride_stream + col0, r10, r11, r12, r13, r14, r15, r16, r17);
    load8_bf16_as_f32(r_tok + 2 * r_stride_stream + col0, r20, r21, r22, r23, r24, r25, r26, r27);
    load8_bf16_as_f32(r_tok + 3 * r_stride_stream + col0, r30, r31, r32, r33, r34, r35, r36, r37);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const float pn = s_pm[n];
        const float c0 = s_cm[0 * 4 + n];
        const float c1 = s_cm[1 * 4 + n];
        const float c2 = s_cm[2 * 4 + n];
        const float c3 = s_cm[3 * 4 + n];
        auto mix1 = [&](float xv, float v0, float v1, float v2, float v3) {
            float t = __fmul_rn(pn, xv);
            t = __fadd_rn(t, __fmul_rn(c0, v0));
            t = __fadd_rn(t, __fmul_rn(c1, v1));
            t = __fadd_rn(t, __fmul_rn(c2, v2));
            t = __fadd_rn(t, __fmul_rn(c3, v3));
            return bf16_round_to_f32(t);
        };
        a0 = __fadd_rn(a0, mix1(x0, r00, r10, r20, r30));
        a1 = __fadd_rn(a1, mix1(x1, r01, r11, r21, r31));
        a2 = __fadd_rn(a2, mix1(x2, r02, r12, r22, r32));
        a3 = __fadd_rn(a3, mix1(x3, r03, r13, r23, r33));
        a4 = __fadd_rn(a4, mix1(x4, r04, r14, r24, r34));
        a5 = __fadd_rn(a5, mix1(x5, r05, r15, r25, r35));
        a6 = __fadd_rn(a6, mix1(x6, r06, r16, r26, r36));
        a7 = __fadd_rn(a7, mix1(x7, r07, r17, r27, r37));
    }

    __nv_bfloat16* dst = out_ptr + tok * out_stride_tok + col0;
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        uint4 out_u;
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&out_u);
        p[0] = __float22bfloat162_rn(make_float2(a0 * 0.25f, a1 * 0.25f));
        p[1] = __float22bfloat162_rn(make_float2(a2 * 0.25f, a3 * 0.25f));
        p[2] = __float22bfloat162_rn(make_float2(a4 * 0.25f, a5 * 0.25f));
        p[3] = __float22bfloat162_rn(make_float2(a6 * 0.25f, a7 * 0.25f));
        *reinterpret_cast<uint4*>(dst) = out_u;
    } else {
        dst[0] = __float2bfloat16_rn(a0 * 0.25f);
        dst[1] = __float2bfloat16_rn(a1 * 0.25f);
        dst[2] = __float2bfloat16_rn(a2 * 0.25f);
        dst[3] = __float2bfloat16_rn(a3 * 0.25f);
        dst[4] = __float2bfloat16_rn(a4 * 0.25f);
        dst[5] = __float2bfloat16_rn(a5 * 0.25f);
        dst[6] = __float2bfloat16_rn(a6 * 0.25f);
        dst[7] = __float2bfloat16_rn(a7 * 0.25f);
    }
}

__global__ __launch_bounds__(256) void roce_stage_v4_kernel(
    const uint8_t* __restrict__ src_ptr,
    uint8_t* __restrict__ send_ptr,
    int64_t n_packs
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (idx < n_packs) {
        const uint64_t s_addr = reinterpret_cast<uint64_t>(src_ptr + idx * 16);
        const uint64_t d_addr = reinterpret_cast<uint64_t>(send_ptr + idx * 16);
        uint32_t w0, w1, w2, w3;
        asm volatile(
            "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t"
            "st.global.v4.u32 [%5], {%0, %1, %2, %3};"
            : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
            : "l"(s_addr), "l"(d_addr)
            : "memory"
        );
    }
}

__global__ __launch_bounds__(256) void roce_copy_sys_to_gpu_v4_kernel(
    const uint8_t* __restrict__ recv_ptr,
    uint8_t* __restrict__ dst_ptr,
    int64_t n_packs
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (idx < n_packs) {
        const uint64_t s_addr = reinterpret_cast<uint64_t>(recv_ptr + idx * 16);
        const uint64_t d_addr = reinterpret_cast<uint64_t>(dst_ptr + idx * 16);
        uint32_t w0, w1, w2, w3;
        asm volatile(
            "ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t"
            "st.global.v4.u32 [%5], {%0, %1, %2, %3};"
            : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
            : "l"(s_addr), "l"(d_addr)
            : "memory"
        );
    }
}

__global__ __launch_bounds__(256) void roce_add_sys_bf16_v4_kernel(
    const uint8_t* __restrict__ mine_ptr,
    const uint8_t* __restrict__ recv_ptr,
    uint8_t* __restrict__ out_ptr,
    int64_t n_packs
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (idx < n_packs) {
        const uint64_t m_addr = reinterpret_cast<uint64_t>(mine_ptr + idx * 16);
        const uint64_t r_addr = reinterpret_cast<uint64_t>(recv_ptr + idx * 16);
        const uint64_t o_addr = reinterpret_cast<uint64_t>(out_ptr + idx * 16);
        uint32_t c0, c1, c2, c3;
        asm volatile(
            "{\n\t"
            ".reg .b32 %%a0, %%a1, %%a2, %%a3, %%b0, %%b1, %%b2, %%b3;\n\t"
            "ld.global.v4.u32 {%%a0, %%a1, %%a2, %%a3}, [%4];\n\t"
            "ld.relaxed.sys.global.v4.u32 {%%b0, %%b1, %%b2, %%b3}, [%5];\n\t"
            "add.rn.bf16x2 %0, %%a0, %%b0;\n\t"
            "add.rn.bf16x2 %1, %%a1, %%b1;\n\t"
            "add.rn.bf16x2 %2, %%a2, %%b2;\n\t"
            "add.rn.bf16x2 %3, %%a3, %%b3;\n\t"
            "st.global.v4.u32 [%6], {%0, %1, %2, %3};\n\t"
            "}"
            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
            : "l"(m_addr), "l"(r_addr), "l"(o_addr)
            : "memory"
        );
    }
}

// ============================================================================
// Wave 3A: 4-Stream Dynamic mHC M/2 SP Native SM121 Pipeline (0-ULP, 0-Spill)
// ============================================================================

__global__ void prepare_mhc_fn_bf16x2_kernel(
    const float* __restrict__ fn_fp32,  // [24, 16384]
    __nv_bfloat16* __restrict__ out     // [16, 2, 4, 2, 24, 128]
) {
    // Grid: (16 splits, 2 steps, 4 streams), Block: 256 threads
    // Each block packs 24 * 128 = 3072 elements into hi [24, 128] and lo [24, 128].
    const int sp = static_cast<int>(blockIdx.x);
    const int st = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.z);
    const int h0 = s * 4096 + sp * 256 + st * 128;
    const int64_t block_base =
        ((static_cast<int64_t>(sp) * 2 + st) * 4 + s) * (2 * 24 * 128);

    for (int idx = static_cast<int>(threadIdx.x); idx < 24 * 128; idx += 256) {
        const int n = idx >> 7;
        const int k = idx & 127;
        const float v = fn_fp32[static_cast<int64_t>(n) * 16384 + (h0 + k)];
        const __nv_bfloat16 hi = __float2bfloat16_rn(v);
        const __nv_bfloat16 lo = __float2bfloat16_rn(v - __bfloat162float(hi));
        out[block_base + idx] = hi;
        out[block_base + (24 * 128) + idx] = lo;
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void cp_async_16b(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
}

__device__ __forceinline__ uint4 add3_bf16_vec8(uint4 x_v, uint4 x1_v, uint4 x2_v) {
    uint4 out_v;
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_v);
    const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&x1_v);
    const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(&x2_v);
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 xf = __bfloat1622float2(xp[i]);
        const float2 x1f = __bfloat1622float2(x1p[i]);
        const float2 x2f = __bfloat1622float2(x2p[i]);
        const float s0 = bf16_round_to_f32(x1f.x + x2f.x);
        const float s1 = bf16_round_to_f32(x1f.y + x2f.y);
        op[i] = __floats2bfloat162_rn(s0 + xf.x, s1 + xf.y);
    }
    return out_v;
}

__device__ __forceinline__ uint4 mhc_post_stream_vec8(
    uint4 r0_v, uint4 r1_v, uint4 r2_v, uint4 r3_v, uint4 x_v,
    float p_n, float c0, float c1, float c2, float c3,
    float& sq_acc
) {
    uint4 out_v;
    const __nv_bfloat162* r0p = reinterpret_cast<const __nv_bfloat162*>(&r0_v);
    const __nv_bfloat162* r1p = reinterpret_cast<const __nv_bfloat162*>(&r1_v);
    const __nv_bfloat162* r2p = reinterpret_cast<const __nv_bfloat162*>(&r2_v);
    const __nv_bfloat162* r3p = reinterpret_cast<const __nv_bfloat162*>(&r3_v);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_v);
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(r0p[i]);
        const float2 f1 = __bfloat1622float2(r1p[i]);
        const float2 f2 = __bfloat1622float2(r2p[i]);
        const float2 f3 = __bfloat1622float2(r3p[i]);
        const float2 fx = __bfloat1622float2(xp[i]);

        float a0 = c0 * f0.x;
        a0 = fmaf(p_n, fx.x, a0);
        a0 = fmaf(c1, f1.x, a0);
        a0 = fmaf(c2, f2.x, a0);
        a0 = fmaf(c3, f3.x, a0);

        float a1 = c0 * f0.y;
        a1 = fmaf(p_n, fx.y, a1);
        a1 = fmaf(c1, f1.y, a1);
        a1 = fmaf(c2, f2.y, a1);
        a1 = fmaf(c3, f3.y, a1);

        const __nv_bfloat162 nv = __floats2bfloat162_rn(a0, a1);
        op[i] = nv;
        const float2 nf = __bfloat1622float2(nv);
        sq_acc = fmaf(nf.x, nf.x, sq_acc);
        sq_acc = fmaf(nf.y, nf.y, sq_acc);
    }
    return out_v;
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

template <bool HAS_EXTRA_PAIR, bool USE_PDL_LAUNCH = false>
__global__ void __launch_bounds__(128, 4) mhc_sp_post_project_bf16x2_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,       // [M_tile, 4096]
    const __nv_bfloat16* __restrict__ x1_ptr,      // [M_tile, 4096] or nullptr
    const __nv_bfloat16* __restrict__ x2_ptr,      // [M_tile, 4096] or nullptr
    const __nv_bfloat16* __restrict__ r_in_ptr,    // [M_tile, 4, 4096]
    const float* __restrict__ post_prev,           // [M_tile, 4]
    const float* __restrict__ comb_prev,           // [M_tile, 16]
    const __nv_bfloat16* __restrict__ fn_packed,   // [16, 2, 4, 2, 24, 128]
    __nv_bfloat16* __restrict__ r_out_ptr,         // [M_tile, 4, 4096] (may alias r_in_ptr)
    float* __restrict__ p_out,                     // [16, M_tile, 24]
    float* __restrict__ s_out,                     // [16, M_tile]
    int m_tile
) {
    // Grid: (16 splits, ceil(m_tile / 16)) -> sp = blockIdx.x, by = blockIdx.y.
    // Block: 128 threads (4 warps), BLOCK_H = 128, STEPS_PER_SPLIT = 2.
    // Static SMEM = ONLY smF[2][48][16] = 24,576 B (24.00 KiB -> up to 4 CTAs/SM = 16 warps/SM)!
    // During Step A, smF[1] temporarily stages A tiles into 32 scalar registers per thread
    // while smF[0] receives s=0 Fn via cp.async; Step B then true-double-buffers s=0..3 Fn
    // via cp.async.wait_group 1 with 100% 0-ULP FMA accumulation order and STACK=0, LOCAL=0.
    __shared__ uint4 smF[2][48][16];

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;  // 0..3 -> each warp owns 32 cols = 2 x k16 slices
    const int lane = tx & 31;
    const int sp = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int row_base = by * 16;

    // 12 scalar FP32 MMA accumulators (3 x m16n8k16 covering exact N = 24, 0 wasted cols).
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float sq_acc = 0.0f;

    // 8 contiguous threads per row -> two 128 B cache-line coalesced sweeps (sub=0: 0..7, sub=1: 8..15).
    const int post_row = tx >> 3;        // 0..15
    const int post_col_base = tx & 7;    // 0..7
    const int post_tok = row_base + post_row;
    const bool post_valid = (post_tok < m_tile);
    const int64_t r_tok_base = static_cast<int64_t>(post_tok) * 16384;
    const int64_t x_tok_base = static_cast<int64_t>(post_tok) * 4096;

    const float4 post_v = post_valid
        ? *reinterpret_cast<const float4*>(post_prev + static_cast<int64_t>(post_tok) * 4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 comb_v0 = post_valid
        ? *reinterpret_cast<const float4*>(comb_prev + static_cast<int64_t>(post_tok) * 16)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 comb_v1 = post_valid
        ? *reinterpret_cast<const float4*>(comb_prev + static_cast<int64_t>(post_tok) * 16 + 4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 comb_v2 = post_valid
        ? *reinterpret_cast<const float4*>(comb_prev + static_cast<int64_t>(post_tok) * 16 + 8)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 comb_v3 = post_valid
        ? *reinterpret_cast<const float4*>(comb_prev + static_cast<int64_t>(post_tok) * 16 + 12)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int a_r = lane & 15;
    const int a_c_lane = lane >> 4;
    const int b01_n_off = ((lane >> 4) * 8) + (lane & 7);
    const int b2_n_off = 16 + (lane & 7);
    const int b_c_lane = (lane >> 3) & 1;
    const int k_vec8_0 = warp_id * 4 + a_c_lane;
    const int k_vec8_1 = warp_id * 4 + 2 + a_c_lane;

    const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);

    auto issue_fn_cp_async = [&](int buf, const uint4* g_fn) {
        #pragma unroll
        for (int fi = 0; fi < 6; ++fi) {
            const int idx = tx + fi * 128;
            const int fr = idx >> 4;
            const int fc = idx & 15;
            cp_async_16b(
                static_cast<uint32_t>(__cvta_generic_to_shared(&smF[buf][fr][fc ^ (fr & 7)])),
                g_fn + idx
            );
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto run_stream_mma = [&](int buf,
                              uint32_t ak0_0, uint32_t ak0_1, uint32_t ak0_2, uint32_t ak0_3,
                              uint32_t ak1_0, uint32_t ak1_1, uint32_t ak1_2, uint32_t ak1_3) {
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const uint32_t a0 = (ki == 0) ? ak0_0 : ak1_0;
            const uint32_t a1 = (ki == 0) ? ak0_1 : ak1_1;
            const uint32_t a2 = (ki == 0) ? ak0_2 : ak1_2;
            const uint32_t a3 = (ki == 0) ? ak0_3 : ak1_3;
            const int b_c = warp_id * 4 + ki * 2 + b_c_lane;
            #pragma unroll
            for (int p_off = 0; p_off <= 24; p_off += 24) {
                const int b01_n = p_off + b01_n_off;
                const int b2_n = p_off + b2_n_off;
                uint32_t b0, b1, b2, b3, b4, b5;
                const uint32_t b01_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&smF[buf][b01_n][b_c ^ (b01_n & 7)])
                );
                const uint32_t b2_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&smF[buf][b2_n][b_c ^ (b2_n & 7)])
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                    : "r"(b01_addr)
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b4), "=r"(b5)
                    : "r"(b2_addr)
                );
                mma_m16n8k16_bf16_f32(c00, c01, c02, c03, a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16_f32(c10, c11, c12, c13, a0, a1, a2, a3, b2, b3);
                mma_m16n8k16_bf16_f32(c20, c21, c22, c23, a0, a1, a2, a3, b4, b5);
            }
        }
    };

    #pragma unroll 1
    for (int st = 0; st < 2; ++st) {
        const int h0 = sp * 256 + st * 128;
        const int64_t fn_st_base =
            (static_cast<int64_t>(sp) * 2 + st) * (4 * 2 * 24 * 128);

        // Prefetch stream 0 Fn into smF[0] while Step A computes R_out and stages A in smF[1]!
        issue_fn_cp_async(0, reinterpret_cast<const uint4*>(fn_packed + fn_st_base));

        uint32_t s0_k0_0, s0_k0_1, s0_k0_2, s0_k0_3, s0_k1_0, s0_k1_1, s0_k1_2, s0_k1_3;
        uint32_t s1_k0_0, s1_k0_1, s1_k0_2, s1_k0_3, s1_k1_0, s1_k1_1, s1_k1_2, s1_k1_3;
        uint32_t s2_k0_0, s2_k0_1, s2_k0_2, s2_k0_3, s2_k1_0, s2_k1_1, s2_k1_2, s2_k1_3;
        uint32_t s3_k0_0, s3_k0_1, s3_k0_2, s3_k0_3, s3_k1_0, s3_k1_1, s3_k1_2, s3_k1_3;

        {
            uint4 nv3_sub0 = zero_v;
            uint4 nv3_sub1 = zero_v;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int post_col = post_col_base + sub * 8;
                const int sw_c = post_col ^ (post_row & 7);
                if (post_valid) {
                    const int c_glob = h0 + post_col * 8;
                    const uint4 r0_v = *reinterpret_cast<const uint4*>(r_in_ptr + r_tok_base + c_glob);
                    const uint4 r1_v = *reinterpret_cast<const uint4*>(r_in_ptr + r_tok_base + 4096 + c_glob);
                    const uint4 r2_v = *reinterpret_cast<const uint4*>(r_in_ptr + r_tok_base + 8192 + c_glob);
                    const uint4 r3_v = *reinterpret_cast<const uint4*>(r_in_ptr + r_tok_base + 12288 + c_glob);
                    uint4 x_v = __ldcs(reinterpret_cast<const uint4*>(x_ptr + x_tok_base + c_glob));
                    if constexpr (HAS_EXTRA_PAIR) {
                        const uint4 x1_v = __ldcs(reinterpret_cast<const uint4*>(x1_ptr + x_tok_base + c_glob));
                        const uint4 x2_v = __ldcs(reinterpret_cast<const uint4*>(x2_ptr + x_tok_base + c_glob));
                        x_v = add3_bf16_vec8(x_v, x1_v, x2_v);
                    }
                    const uint4 nv0 = mhc_post_stream_vec8(
                        r0_v, r1_v, r2_v, r3_v, x_v, post_v.x,
                        comb_v0.x, comb_v1.x, comb_v2.x, comb_v3.x, sq_acc
                    );
                    *reinterpret_cast<uint4*>(r_out_ptr + r_tok_base + c_glob) = nv0;
                    smF[1][post_row][sw_c] = nv0;

                    const uint4 nv1 = mhc_post_stream_vec8(
                        r0_v, r1_v, r2_v, r3_v, x_v, post_v.y,
                        comb_v0.y, comb_v1.y, comb_v2.y, comb_v3.y, sq_acc
                    );
                    *reinterpret_cast<uint4*>(r_out_ptr + r_tok_base + 4096 + c_glob) = nv1;
                    smF[1][16 + post_row][sw_c] = nv1;

                    const uint4 nv2 = mhc_post_stream_vec8(
                        r0_v, r1_v, r2_v, r3_v, x_v, post_v.z,
                        comb_v0.z, comb_v1.z, comb_v2.z, comb_v3.z, sq_acc
                    );
                    *reinterpret_cast<uint4*>(r_out_ptr + r_tok_base + 8192 + c_glob) = nv2;
                    smF[1][32 + post_row][sw_c] = nv2;

                    const uint4 nv3 = mhc_post_stream_vec8(
                        r0_v, r1_v, r2_v, r3_v, x_v, post_v.w,
                        comb_v0.w, comb_v1.w, comb_v2.w, comb_v3.w, sq_acc
                    );
                    *reinterpret_cast<uint4*>(r_out_ptr + r_tok_base + 12288 + c_glob) = nv3;
                    if (sub == 0) nv3_sub0 = nv3;
                    else nv3_sub1 = nv3;
                } else {
                    smF[1][post_row][sw_c] = zero_v;
                    smF[1][16 + post_row][sw_c] = zero_v;
                    smF[1][32 + post_row][sw_c] = zero_v;
                }
            }
            __syncthreads();

            const int sw_a0 = k_vec8_0 ^ (a_r & 7);
            const int sw_a1 = k_vec8_1 ^ (a_r & 7);
            ldmatrix_x4_b16(s0_k0_0, s0_k0_1, s0_k0_2, s0_k0_3,
                            static_cast<uint32_t>(__cvta_generic_to_shared(&smF[1][a_r][sw_a0])));
            ldmatrix_x4_b16(s0_k1_0, s0_k1_1, s0_k1_2, s0_k1_3,
                            static_cast<uint32_t>(__cvta_generic_to_shared(&smF[1][a_r][sw_a1])));
            ldmatrix_x4_b16(s1_k0_0, s1_k0_1, s1_k0_2, s1_k0_3,
                            static_cast<uint32_t>(__cvta_generic_to_shared(&smF[1][16 + a_r][sw_a0])));
            ldmatrix_x4_b16(s1_k1_0, s1_k1_1, s1_k1_2, s1_k1_3,
                            static_cast<uint32_t>(__cvta_generic_to_shared(&smF[1][16 + a_r][sw_a1])));
            ldmatrix_x4_b16(s2_k0_0, s2_k0_1, s2_k0_2, s2_k0_3,
                            static_cast<uint32_t>(__cvta_generic_to_shared(&smF[1][32 + a_r][sw_a0])));
            ldmatrix_x4_b16(s2_k1_0, s2_k1_1, s2_k1_2, s2_k1_3,
                            static_cast<uint32_t>(__cvta_generic_to_shared(&smF[1][32 + a_r][sw_a1])));
            __syncthreads();

            smF[1][post_row][post_col_base ^ (post_row & 7)] = nv3_sub0;
            smF[1][post_row][(post_col_base + 8) ^ (post_row & 7)] = nv3_sub1;
            __syncthreads();

            ldmatrix_x4_b16(s3_k0_0, s3_k0_1, s3_k0_2, s3_k0_3,
                            static_cast<uint32_t>(__cvta_generic_to_shared(&smF[1][a_r][sw_a0])));
            ldmatrix_x4_b16(s3_k1_0, s3_k1_1, s3_k1_2, s3_k1_3,
                            static_cast<uint32_t>(__cvta_generic_to_shared(&smF[1][a_r][sw_a1])));
            __syncthreads();
        }

        // Step B: True ping-pong double-buffered Fn cp.async (wait_group 1) behind Tensor-Core MMA!
        issue_fn_cp_async(1, reinterpret_cast<const uint4*>(fn_packed + fn_st_base + 1 * (2 * 24 * 128)));
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        run_stream_mma(0, s0_k0_0, s0_k0_1, s0_k0_2, s0_k0_3, s0_k1_0, s0_k1_1, s0_k1_2, s0_k1_3);
        __syncthreads();

        issue_fn_cp_async(0, reinterpret_cast<const uint4*>(fn_packed + fn_st_base + 2 * (2 * 24 * 128)));
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        run_stream_mma(1, s1_k0_0, s1_k0_1, s1_k0_2, s1_k0_3, s1_k1_0, s1_k1_1, s1_k1_2, s1_k1_3);
        __syncthreads();

        issue_fn_cp_async(1, reinterpret_cast<const uint4*>(fn_packed + fn_st_base + 3 * (2 * 24 * 128)));
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        run_stream_mma(0, s2_k0_0, s2_k0_1, s2_k0_2, s2_k0_3, s2_k1_0, s2_k1_1, s2_k1_2, s2_k1_3);

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        run_stream_mma(1, s3_k0_0, s3_k0_1, s3_k0_2, s3_k0_3, s3_k1_0, s3_k1_1, s3_k1_2, s3_k1_3);
        __syncthreads();
    }

    // Reduce sq_acc across the 8 contiguous threads per row and store S[sp, token].
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 4);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 2);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 1);
    if (post_col_base == 0 && post_valid) {
        s_out[static_cast<int64_t>(sp) * m_tile + post_tok] = sq_acc;
    }

    // Reduce MMA accumulators across all 4 warps using aliased smF[0] -> smOut[4][16][24] (6144 B).
    float* smOut = reinterpret_cast<float*>(&smF[0][0][0]);
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int r_lo = grp;
    const int r_hi = grp + 8;
    const int c_0 = tig * 2;
    if (warp_id > 0) {
        float* w_dst = smOut + static_cast<int64_t>(warp_id) * (16 * 24);
        w_dst[r_lo * 24 + c_0] = c00;
        w_dst[r_lo * 24 + c_0 + 1] = c01;
        w_dst[r_hi * 24 + c_0] = c02;
        w_dst[r_hi * 24 + c_0 + 1] = c03;
        w_dst[r_lo * 24 + 8 + c_0] = c10;
        w_dst[r_lo * 24 + 8 + c_0 + 1] = c11;
        w_dst[r_hi * 24 + 8 + c_0] = c12;
        w_dst[r_hi * 24 + 8 + c_0 + 1] = c13;
        w_dst[r_lo * 24 + 16 + c_0] = c20;
        w_dst[r_lo * 24 + 16 + c_0 + 1] = c21;
        w_dst[r_hi * 24 + 16 + c_0] = c22;
        w_dst[r_hi * 24 + 16 + c_0 + 1] = c23;
    }
    __syncthreads();
    if (warp_id == 0) {
        const float* w1 = smOut + 1 * (16 * 24);
        const float* w2 = smOut + 2 * (16 * 24);
        const float* w3 = smOut + 3 * (16 * 24);
        const int64_t p_sp_base = static_cast<int64_t>(sp) * m_tile * 24;
        const int tok_lo = row_base + r_lo;
        const int tok_hi = row_base + r_hi;
        if (tok_lo < m_tile) {
            float* dst = p_out + p_sp_base + static_cast<int64_t>(tok_lo) * 24;
            dst[c_0]      = c00 + w1[r_lo * 24 + c_0]      + w2[r_lo * 24 + c_0]      + w3[r_lo * 24 + c_0];
            dst[c_0 + 1]  = c01 + w1[r_lo * 24 + c_0 + 1]  + w2[r_lo * 24 + c_0 + 1]  + w3[r_lo * 24 + c_0 + 1];
            dst[8 + c_0]  = c10 + w1[r_lo * 24 + 8 + c_0]  + w2[r_lo * 24 + 8 + c_0]  + w3[r_lo * 24 + 8 + c_0];
            dst[9 + c_0]  = c11 + w1[r_lo * 24 + 9 + c_0]  + w2[r_lo * 24 + 9 + c_0]  + w3[r_lo * 24 + 9 + c_0];
            dst[16 + c_0] = c20 + w1[r_lo * 24 + 16 + c_0] + w2[r_lo * 24 + 16 + c_0] + w3[r_lo * 24 + 16 + c_0];
            dst[17 + c_0] = c21 + w1[r_lo * 24 + 17 + c_0] + w2[r_lo * 24 + 17 + c_0] + w3[r_lo * 24 + 17 + c_0];
        }
        if (tok_hi < m_tile) {
            float* dst = p_out + p_sp_base + static_cast<int64_t>(tok_hi) * 24;
            dst[c_0]      = c02 + w1[r_hi * 24 + c_0]      + w2[r_hi * 24 + c_0]      + w3[r_hi * 24 + c_0];
            dst[c_0 + 1]  = c03 + w1[r_hi * 24 + c_0 + 1]  + w2[r_hi * 24 + c_0 + 1]  + w3[r_hi * 24 + c_0 + 1];
            dst[8 + c_0]  = c12 + w1[r_hi * 24 + 8 + c_0]  + w2[r_hi * 24 + 8 + c_0]  + w3[r_hi * 24 + 8 + c_0];
            dst[9 + c_0]  = c13 + w1[r_hi * 24 + 9 + c_0]  + w2[r_hi * 24 + 9 + c_0]  + w3[r_hi * 24 + 9 + c_0];
            dst[16 + c_0] = c22 + w1[r_hi * 24 + 16 + c_0] + w2[r_hi * 24 + 16 + c_0] + w3[r_hi * 24 + 16 + c_0];
            dst[17 + c_0] = c23 + w1[r_hi * 24 + 17 + c_0] + w2[r_hi * 24 + 17 + c_0] + w3[r_hi * 24 + 17 + c_0];
        }
    }
    if constexpr (USE_PDL_LAUNCH) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
}

__device__ __forceinline__ uint32_t pack_4_e4m3_from_bf16x2(
    __nv_bfloat162 a, __nv_bfloat162 b, float scale_pow2
) {
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    const uint32_t b0 = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fdiv_rn(fa.x, scale_pow2)));
    const uint32_t b1 = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fdiv_rn(fa.y, scale_pow2)));
    const uint32_t b2 = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fdiv_rn(fb.x, scale_pow2)));
    const uint32_t b3 = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fdiv_rn(fb.y, scale_pow2)));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint32_t ue8m0_exp_from_amax128(float amax_128) {
    const float scale_raw = __fdiv_rn(fmaxf(amax_128, 1e-10f), 448.0f);
    const uint32_t bits = __float_as_uint(scale_raw);
    const uint32_t mant = bits & 0x7fffffu;
    uint32_t exp_u = (bits >> 23) & 0xffu;
    exp_u = (mant != 0u) ? (exp_u + 1u) : exp_u;
    return (exp_u < 254u) ? exp_u : 254u;
}

template <bool FUSE_FP8, bool SEND_DBO, bool EMIT_BF16, bool USE_PDL_WAIT = false, bool USE_PDL_LAUNCH = false>
__global__ void __launch_bounds__(256, 4) mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel(
    const float* __restrict__ p_in,                // [16, m_tile, 24]
    const float* __restrict__ s_in,                // [16, m_tile]
    const float* __restrict__ hc_scale,            // [3]
    const float* __restrict__ hc_base,             // [24]
    const __nv_bfloat16* __restrict__ r_cur,       // [m_tile, 4, 4096]
    const __nv_bfloat16* __restrict__ norm_weight, // [4096]
    float* __restrict__ post_out,                  // [m_tile, 4]
    float* __restrict__ comb_out,                  // [m_tile, 16]
    __nv_bfloat16* __restrict__ layer_out,         // [m_tile, 4096] (may be unused if !EMIT_BF16)
    uint8_t* __restrict__ send_slot_ptr,           // RDMA send_slot base or nullptr
    uint8_t* __restrict__ q_mine_ptr,              // [my_rows, 4096] or nullptr
    int32_t* __restrict__ s_mine_ptr,              // col-major [my_rows, 8] or nullptr
    int64_t row_offset,                            // tile start row in [0, L)
    int64_t my_rows,
    int64_t out_w_i32,
    int64_t s_mine_stride_col,
    int m_tile,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult_value,
    int sinkhorn_repeat,
    float norm_eps
) {
    // 1 CTA per token row in tile, 256 threads (8 warps = 8 x 512-col groups).
    // Each warp performs TWO 100%-coalesced 512 B (32 lanes x 16 B) sweeps:
    //   c_a = warp_id * 512 + lane * 8        (cols 0..255: lanes 0..15=sub0, 16..31=sub1)
    //   c_b = warp_id * 512 + 256 + lane * 8  (cols 256..511: lanes 0..15=sub2, 16..31=sub3)
    // Static SMEM = 48 B -> 4 CTAs/SM (1024 threads/SM).
    __shared__ float smPreW[4];
    __shared__ float smWarpSq[8];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if constexpr (USE_PDL_WAIT) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }

    // Phase 1a: Warp 0 deterministic 16-split reduction -> immediately publish smPreW[0..3]
    // and defer 20-iter Sinkhorn to Phase 3 (after all CTA barriers) so Warps 1..7 never stall!
    float cm_in_reg = 0.0f;
    if (warp_id == 0) {
        float rms = 0.0f;
        if (lane == 0) {
            float s_sum = 0.0f;
            #pragma unroll
            for (int sp = 0; sp < 16; ++sp) {
                s_sum += s_in[static_cast<int64_t>(sp) * m_tile + row];
            }
            rms = __fdiv_rn(1.0f, sqrtf(s_sum * (1.0f / 16384.0f)) + rms_eps);
        }
        rms = __shfl_sync(0xffffffffu, rms, 0);

        float mix_val = 0.0f;
        if (lane < 24) {
            float p_sum = 0.0f;
            #pragma unroll
            for (int sp = 0; sp < 16; ++sp) {
                p_sum += p_in[(static_cast<int64_t>(sp) * m_tile + row) * 24 + lane];
            }
            mix_val = p_sum * rms;
        }
        if (lane < 4) {
            smPreW[lane] = exact_sigmoid(mix_val * hc_scale[0] + hc_base[lane]) + hc_pre_eps;
        } else if (lane < 8) {
            post_out[static_cast<int64_t>(row) * 4 + (lane - 4)] =
                exact_sigmoid(mix_val * hc_scale[1] + hc_base[lane]) * hc_post_mult_value;
        }

        const float cm_mix = __shfl_sync(0xffffffffu, mix_val, (lane < 16) ? (8 + lane) : 0);
        if (lane < 16) {
            cm_in_reg = cm_mix * hc_scale[2] + hc_base[8 + lane];
        }
    }
    __syncthreads();

    // Phase 2: Coalesced 512 B/sweep 4-stream collapse + RMSNorm + optional inline FP8 DBO pack.
    const float pw0 = smPreW[0];
    const float pw1 = smPreW[1];
    const float pw2 = smPreW[2];
    const float pw3 = smPreW[3];

    const int c_a = warp_id * 512 + lane * 8;
    const int c_b = c_a + 256;
    const int64_t r_row_base = static_cast<int64_t>(row) * 16384;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float o8 = 0.0f, o9 = 0.0f, o10 = 0.0f, o11 = 0.0f;
    float o12 = 0.0f, o13 = 0.0f, o14 = 0.0f, o15 = 0.0f;

    auto accum_stream = [&](int64_t s_off, float pw) {
        uint4 va, vb;
        uint64_t pol_ef;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));
        asm volatile(
            "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
            : "=r"(va.x), "=r"(va.y), "=r"(va.z), "=r"(va.w)
            : "l"(r_cur + r_row_base + s_off + c_a), "l"(pol_ef)
        );
        asm volatile(
            "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
            : "=r"(vb.x), "=r"(vb.y), "=r"(vb.z), "=r"(vb.w)
            : "l"(r_cur + r_row_base + s_off + c_b), "l"(pol_ef)
        );
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        float2 f;
        f = __bfloat1622float2(pa[0]); o0 = fmaf(pw, f.x, o0); o1 = fmaf(pw, f.y, o1);
        f = __bfloat1622float2(pa[1]); o2 = fmaf(pw, f.x, o2); o3 = fmaf(pw, f.y, o3);
        f = __bfloat1622float2(pa[2]); o4 = fmaf(pw, f.x, o4); o5 = fmaf(pw, f.y, o5);
        f = __bfloat1622float2(pa[3]); o6 = fmaf(pw, f.x, o6); o7 = fmaf(pw, f.y, o7);
        f = __bfloat1622float2(pb[0]); o8 = fmaf(pw, f.x, o8); o9 = fmaf(pw, f.y, o9);
        f = __bfloat1622float2(pb[1]); o10 = fmaf(pw, f.x, o10); o11 = fmaf(pw, f.y, o11);
        f = __bfloat1622float2(pb[2]); o12 = fmaf(pw, f.x, o12); o13 = fmaf(pw, f.y, o13);
        f = __bfloat1622float2(pb[3]); o14 = fmaf(pw, f.x, o14); o15 = fmaf(pw, f.y, o15);
    };
    accum_stream(0, pw0);
    accum_stream(4096, pw1);
    accum_stream(8192, pw2);
    accum_stream(12288, pw3);

    if constexpr (USE_PDL_LAUNCH) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }

    float local_sq =
        o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3 +
        o4 * o4 + o5 * o5 + o6 * o6 + o7 * o7 +
        o8 * o8 + o9 * o9 + o10 * o10 + o11 * o11 +
        o12 * o12 + o13 * o13 + o14 * o14 + o15 * o15;

    const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(o4, o5);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(o6, o7);
    const __nv_bfloat162 b4 = __floats2bfloat162_rn(o8, o9);
    const __nv_bfloat162 b5 = __floats2bfloat162_rn(o10, o11);
    const __nv_bfloat162 b6 = __floats2bfloat162_rn(o12, o13);
    const __nv_bfloat162 b7 = __floats2bfloat162_rn(o14, o15);

    local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 16);
    local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 8);
    local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 4);
    local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 2);
    local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 1);
    if (lane == 0) {
        smWarpSq[warp_id] = local_sq;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wsq = (lane < 8) ? smWarpSq[lane] : 0.0f;
        wsq += __shfl_xor_sync(0xffffffffu, wsq, 4);
        wsq += __shfl_xor_sync(0xffffffffu, wsq, 2);
        wsq += __shfl_xor_sync(0xffffffffu, wsq, 1);
        if (lane == 0) {
            smWarpSq[0] = rsqrtf(wsq * (1.0f / 4096.0f) + norm_eps);
        }
    }
    __syncthreads();
    const float inv_rms = smWarpSq[0];

    const uint4 wa = *reinterpret_cast<const uint4*>(norm_weight + c_a);
    const uint4 wb = *reinterpret_cast<const uint4*>(norm_weight + c_b);
    const __nv_bfloat162* wpa = reinterpret_cast<const __nv_bfloat162*>(&wa);
    const __nv_bfloat162* wpb = reinterpret_cast<const __nv_bfloat162*>(&wb);

    auto norm_pair = [&](__nv_bfloat162 bx, __nv_bfloat162 bw) -> __nv_bfloat162 {
        const float2 fx = __bfloat1622float2(bx);
        const float2 fw = __bfloat1622float2(bw);
        return __floats2bfloat162_rn((fx.x * inv_rms) * fw.x, (fx.y * inv_rms) * fw.y);
    };

    uint4 ya, yb;
    __nv_bfloat162* ypa = reinterpret_cast<__nv_bfloat162*>(&ya);
    __nv_bfloat162* ypb = reinterpret_cast<__nv_bfloat162*>(&yb);
    ypa[0] = norm_pair(b0, wpa[0]);
    ypa[1] = norm_pair(b1, wpa[1]);
    ypa[2] = norm_pair(b2, wpa[2]);
    ypa[3] = norm_pair(b3, wpa[3]);
    ypb[0] = norm_pair(b4, wpb[0]);
    ypb[1] = norm_pair(b5, wpb[1]);
    ypb[2] = norm_pair(b6, wpb[2]);
    ypb[3] = norm_pair(b7, wpb[3]);

    if constexpr (EMIT_BF16) {
        const int64_t out_row = static_cast<int64_t>(row) * 4096;
        // Retain layer_out tail in GB10 24 MiB L2 for immediate consumer GEMMs
        // (compressor.fused_wkv_wgate, wk_weights_proj, gate).
        *reinterpret_cast<uint4*>(layer_out + out_row + c_a) = ya;
        *reinterpret_cast<uint4*>(layer_out + out_row + c_b) = yb;
    }

    if constexpr (FUSE_FP8) {
        // 16 consecutive lanes (0..15 or 16..31) cover 16 * 8 = 128 contiguous cols!
        float amax_a = 0.0f, amax_b = 0.0f;
        auto upd_amax = [](float& am, __nv_bfloat162 y) {
            const float2 f = __bfloat1622float2(y);
            am = fmaxf(am, fabsf(f.x));
            am = fmaxf(am, fabsf(f.y));
        };
        upd_amax(amax_a, ypa[0]); upd_amax(amax_a, ypa[1]); upd_amax(amax_a, ypa[2]); upd_amax(amax_a, ypa[3]);
        upd_amax(amax_b, ypb[0]); upd_amax(amax_b, ypb[1]); upd_amax(amax_b, ypb[2]); upd_amax(amax_b, ypb[3]);

        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 4));
        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 8));

        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 4));
        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 8));

        const uint32_t exp_a = ue8m0_exp_from_amax128(amax_a);
        const uint32_t exp_b = ue8m0_exp_from_amax128(amax_b);
        const float scale_a = __uint_as_float(exp_a << 23);
        const float scale_b = __uint_as_float(exp_b << 23);

        uint2 qa, qb;
        qa.x = pack_4_e4m3_from_bf16x2(ypa[0], ypa[1], scale_a);
        qa.y = pack_4_e4m3_from_bf16x2(ypa[2], ypa[3], scale_a);
        qb.x = pack_4_e4m3_from_bf16x2(ypb[0], ypb[1], scale_b);
        qb.y = pack_4_e4m3_from_bf16x2(ypb[2], ypb[3], scale_b);

        const int64_t g_row = row_offset + row;
        const bool is_valid_mine = (g_row < my_rows);

        if constexpr (SEND_DBO) {
            uint8_t* slot_row_u8 = send_slot_ptr + g_row * (out_w_i32 * 4);
            __stcs(reinterpret_cast<uint2*>(slot_row_u8 + c_a), qa);
            __stcs(reinterpret_cast<uint2*>(slot_row_u8 + c_b), qb);
        }
        if (is_valid_mine) {
            *reinterpret_cast<uint2*>(q_mine_ptr + g_row * 4096 + c_a) = qa;
            *reinterpret_cast<uint2*>(q_mine_ptr + g_row * 4096 + c_b) = qb;
        }

        const uint32_t e0 = __shfl_sync(0xffffffffu, exp_a, 0);
        const uint32_t e1 = __shfl_sync(0xffffffffu, exp_a, 16);
        const uint32_t e2 = __shfl_sync(0xffffffffu, exp_b, 0);
        const uint32_t e3 = __shfl_sync(0xffffffffu, exp_b, 16);
        if (lane == 0) {
            const int32_t packed_s = static_cast<int32_t>(
                (e0 & 0xffu) | ((e1 & 0xffu) << 8) | ((e2 & 0xffu) << 16) | ((e3 & 0xffu) << 24)
            );
            if constexpr (SEND_DBO) {
                int32_t* slot_row_i32 =
                    reinterpret_cast<int32_t*>(send_slot_ptr + g_row * (out_w_i32 * 4));
                slot_row_i32[1024 + warp_id] = packed_s;  // q_w = 4096 / 4 = 1024
            }
            if (is_valid_mine) {
                s_mine_ptr[static_cast<int64_t>(warp_id) * s_mine_stride_col + g_row] = packed_s;
            }
        }
    }

    // Phase 3: Post-barrier 16-lane register-butterfly Sinkhorn (Warps 1..7 already retired!).
    if (warp_id == 0 && lane < 16) {
        float rmax = cm_in_reg;
        rmax = fmaxf(rmax, __shfl_xor_sync(0x0000ffffu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0x0000ffffu, rmax, 2));
        float w = expf(cm_in_reg - rmax);
        float rsum = w + __shfl_xor_sync(0x0000ffffu, w, 1);
        rsum += __shfl_xor_sync(0x0000ffffu, rsum, 2);
        w = __fdiv_rn(w, rsum) + hc_sinkhorn_eps;

        float csum = w + __shfl_xor_sync(0x0000ffffu, w, 4);
        csum += __shfl_xor_sync(0x0000ffffu, csum, 8);
        w = __fdiv_rn(w, csum + hc_sinkhorn_eps);

        for (int it = 1; it < sinkhorn_repeat; ++it) {
            rsum = w + __shfl_xor_sync(0x0000ffffu, w, 1);
            rsum += __shfl_xor_sync(0x0000ffffu, rsum, 2);
            w = __fdiv_rn(w, rsum + hc_sinkhorn_eps);
            csum = w + __shfl_xor_sync(0x0000ffffu, w, 4);
            csum += __shfl_xor_sync(0x0000ffffu, csum, 8);
            w = __fdiv_rn(w, csum + hc_sinkhorn_eps);
        }
        comb_out[static_cast<int64_t>(row) * 16 + lane] = w;
    }
}

struct alignas(16) MhcCoopSmem {
    uint4 smA[2][4][16][16];  // 32,768 B (2 x 16-row sub-tiles)
    uint4 smF[48][16];        // 12,288 B (shared across both sub-tiles; aliased in reduce & Phase B)
    float smPost[2][16][4];   //    512 B
    float smComb[2][16][16];  //  2,048 B
};  // Total = 47,616 B (46.50 KiB -> 2 CTAs/SM = 96 CTAs, 16 warps/SM on GB10)

__device__ __forceinline__ void mhc_coop_grid_sync(
    uint32_t* bar_cnt,
    uint32_t* bar_rel,
    uint32_t& goal,
    int tx,
    uint32_t num_ctas
) {
    __syncthreads();
    if (tx == 0) {
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        uint32_t old_c;
        asm volatile(
            "atom.global.add.u32 %0, [%1], 1;\n"
            : "=r"(old_c)
            : "l"(bar_cnt)
            : "memory"
        );
        goal += num_ctas;
        if (old_c + 1u == goal) {
            asm volatile(
                "st.release.gpu.global.u32 [%0], %1;\n"
                :: "l"(bar_rel), "r"(goal)
                : "memory"
            );
        } else {
            uint32_t cur = 0u;
            do {
                asm volatile(
                    "ld.acquire.gpu.global.u32 %0, [%1];\n"
                    : "=r"(cur)
                    : "l"(bar_rel)
                    : "memory"
                );
            } while (cur != goal);
        }
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
    __syncthreads();
}

template <bool HAS_EXTRA_PAIR, bool FUSE_FP8, bool SEND_DBO, bool EMIT_BF16>
__global__ void __launch_bounds__(256, 2) mhc_sp_coop_post_pre_rmsnorm_dbo_kernel(
    const __nv_bfloat16* __restrict__ x_all,
    const __nv_bfloat16* __restrict__ x1_all,
    const __nv_bfloat16* __restrict__ x2_all,
    const __nv_bfloat16* __restrict__ r_in_all,
    const float* __restrict__ post_prev_all,
    const float* __restrict__ comb_prev_all,
    const __nv_bfloat16* __restrict__ fn_packed,
    __nv_bfloat16* __restrict__ r_out_all,
    float* __restrict__ p_scr,
    float* __restrict__ s_scr,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ post_out_all,
    float* __restrict__ comb_out_all,
    __nv_bfloat16* __restrict__ layer_out_all,
    uint8_t* __restrict__ send_slot_ptr,
    uint8_t* __restrict__ q_mine_ptr,
    int32_t* __restrict__ s_mine_ptr,
    uint32_t* __restrict__ bar_state,
    int64_t num_tokens,
    int64_t tile_rows,
    int64_t my_rows,
    int64_t out_w_i32,
    int64_t s_mine_stride_col,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult_value,
    int sinkhorn_repeat,
    float norm_eps
) {
    extern __shared__ __align__(16) uint8_t mhc_coop_smem_raw[];
    MhcCoopSmem& sm = *reinterpret_cast<MhcCoopSmem*>(mhc_coop_smem_raw);

    const int tx = static_cast<int>(threadIdx.x);
    const uint32_t num_ctas = static_cast<uint32_t>(gridDim.x);
    uint32_t* bar_cnt = bar_state;
    uint32_t* bar_rel = bar_state + 1;
    uint32_t bar_goal = bar_rel[0];

    for (int64_t s_off = 0; s_off < num_tokens; s_off += tile_rows) {
        const int m_tile = static_cast<int>(
            (s_off + tile_rows <= num_tokens) ? tile_rows : (num_tokens - s_off)
        );
        const __nv_bfloat16* x_ptr = x_all + s_off * 4096;
        const __nv_bfloat16* x1_ptr = HAS_EXTRA_PAIR ? (x1_all + s_off * 4096) : nullptr;
        const __nv_bfloat16* x2_ptr = HAS_EXTRA_PAIR ? (x2_all + s_off * 4096) : nullptr;
        const __nv_bfloat16* r_in_ptr = r_in_all + s_off * 16384;
        __nv_bfloat16* r_out_ptr = r_out_all + s_off * 16384;
        const float* post_prev = post_prev_all + s_off * 4;
        const float* comb_prev = comb_prev_all + s_off * 16;
        float* post_out = post_out_all + s_off * 4;
        float* comb_out = comb_out_all + s_off * 16;
        __nv_bfloat16* layer_out = layer_out_all + s_off * 4096;

        // --------------------------------------------------------------------
        // Phase A: 2x16-row sub-CTA post_project sharing smF (0-ULP exact!)
        // --------------------------------------------------------------------
        {
            const int sub = tx >> 7;               // 0..1 (warps 0..3 vs 4..7)
            const int ltx = tx & 127;              // 0..127
            const int warp_in_sub = ltx >> 5;      // 0..3
            const int lane = ltx & 31;
            const int n_blocks16 = (m_tile + 15) >> 4;
            const int n_pairs = (n_blocks16 + 1) >> 1;
            const int total_tiles = 16 * n_pairs;

            const int a_r = lane & 15;
            const int a_c_lane = lane >> 4;
            const int b01_n_off = ((lane >> 4) * 8) + (lane & 7);
            const int b2_n_off = 16 + (lane & 7);
            const int b_c_lane = (lane >> 3) & 1;
            const int post_row = ltx >> 3;         // 0..15
            const int post_col_base = ltx & 7;     // 0..7
            const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);

            for (int tile_id = static_cast<int>(blockIdx.x);
                 tile_id < total_tiles;
                 tile_id += static_cast<int>(gridDim.x)) {
                const int by_pair = tile_id >> 4;
                const int sp = tile_id & 15;
                const int by = by_pair * 2 + sub;
                const int row_base = by * 16;

                if (ltx < 64) {
                    const int pr = ltx >> 2;
                    const int pc = ltx & 3;
                    const int tok = row_base + pr;
                    sm.smPost[sub][pr][pc] =
                        (tok < m_tile) ? post_prev[static_cast<int64_t>(tok) * 4 + pc] : 0.0f;
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int idx = ltx + i * 128;
                    const int cr = idx >> 4;
                    const int cc = idx & 15;
                    const int tok = row_base + cr;
                    sm.smComb[sub][cr][cc] =
                        (tok < m_tile) ? comb_prev[static_cast<int64_t>(tok) * 16 + cc] : 0.0f;
                }
                __syncthreads();

                float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
                float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
                float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
                float sq_acc = 0.0f;

                const int post_tok = row_base + post_row;
                const bool post_valid = (post_tok < m_tile);
                const int64_t r_tok_base = static_cast<int64_t>(post_tok) * 16384;
                const int64_t x_tok_base = static_cast<int64_t>(post_tok) * 4096;

                #pragma unroll 1
                for (int st = 0; st < 2; ++st) {
                    const int h0 = sp * 256 + st * 128;
                    const int64_t fn_st_base =
                        (static_cast<int64_t>(sp) * 2 + st) * (4 * 2 * 24 * 128);

                    {
                        const uint4* g_fn0 = reinterpret_cast<const uint4*>(fn_packed + fn_st_base);
                        #pragma unroll
                        for (int fi = 0; fi < 3; ++fi) {
                            const int idx = tx + fi * 256;
                            const int fr = idx >> 4;
                            const int fc = idx & 15;
                            cp_async_16b(
                                static_cast<uint32_t>(
                                    __cvta_generic_to_shared(&sm.smF[fr][fc ^ (fr & 7)])
                                ),
                                g_fn0 + idx
                            );
                        }
                        asm volatile("cp.async.commit_group;\n" ::: "memory");
                    }

                    #pragma unroll
                    for (int sub_c = 0; sub_c < 2; ++sub_c) {
                        const int post_col = post_col_base + sub_c * 8;
                        const int sw_c = post_col ^ (post_row & 7);
                        if (post_valid) {
                            const int c_glob = h0 + post_col * 8;
                            const uint4 r0_v = *reinterpret_cast<const uint4*>(
                                r_in_ptr + r_tok_base + c_glob
                            );
                            const uint4 r1_v = *reinterpret_cast<const uint4*>(
                                r_in_ptr + r_tok_base + 4096 + c_glob
                            );
                            const uint4 r2_v = *reinterpret_cast<const uint4*>(
                                r_in_ptr + r_tok_base + 8192 + c_glob
                            );
                            const uint4 r3_v = *reinterpret_cast<const uint4*>(
                                r_in_ptr + r_tok_base + 12288 + c_glob
                            );
                            uint4 x_v = __ldcs(
                                reinterpret_cast<const uint4*>(x_ptr + x_tok_base + c_glob)
                            );
                            if constexpr (HAS_EXTRA_PAIR) {
                                const uint4 x1_v = __ldcs(
                                    reinterpret_cast<const uint4*>(x1_ptr + x_tok_base + c_glob)
                                );
                                const uint4 x2_v = __ldcs(
                                    reinterpret_cast<const uint4*>(x2_ptr + x_tok_base + c_glob)
                                );
                                x_v = add3_bf16_vec8(x_v, x1_v, x2_v);
                            }
                            #pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const uint4 nv = mhc_post_stream_vec8(
                                    r0_v,
                                    r1_v,
                                    r2_v,
                                    r3_v,
                                    x_v,
                                    sm.smPost[sub][post_row][n],
                                    sm.smComb[sub][post_row][n],
                                    sm.smComb[sub][post_row][4 + n],
                                    sm.smComb[sub][post_row][8 + n],
                                    sm.smComb[sub][post_row][12 + n],
                                    sq_acc
                                );
                                *reinterpret_cast<uint4*>(
                                    r_out_ptr + r_tok_base + static_cast<int64_t>(n) * 4096 + c_glob
                                ) = nv;
                                sm.smA[sub][n][post_row][sw_c] = nv;
                            }
                        } else {
                            sm.smA[sub][0][post_row][sw_c] = zero_v;
                            sm.smA[sub][1][post_row][sw_c] = zero_v;
                            sm.smA[sub][2][post_row][sw_c] = zero_v;
                            sm.smA[sub][3][post_row][sw_c] = zero_v;
                        }
                    }

                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        if (s > 0) {
                            const uint4* g_fn = reinterpret_cast<const uint4*>(
                                fn_packed + fn_st_base + static_cast<int64_t>(s) * (2 * 24 * 128)
                            );
                            #pragma unroll
                            for (int fi = 0; fi < 3; ++fi) {
                                const int idx = tx + fi * 256;
                                const int fr = idx >> 4;
                                const int fc = idx & 15;
                                cp_async_16b(
                                    static_cast<uint32_t>(
                                        __cvta_generic_to_shared(&sm.smF[fr][fc ^ (fr & 7)])
                                    ),
                                    g_fn + idx
                                );
                            }
                            asm volatile("cp.async.commit_group;\n" ::: "memory");
                        }
                        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                        __syncthreads();

                        #pragma unroll
                        for (int ki = 0; ki < 2; ++ki) {
                            const int k_vec8 = warp_in_sub * 4 + ki * 2;
                            const int a_c = k_vec8 + a_c_lane;
                            uint32_t a0, a1, a2, a3;
                            const uint32_t a_addr = static_cast<uint32_t>(
                                __cvta_generic_to_shared(
                                    &sm.smA[sub][s][a_r][a_c ^ (a_r & 7)]
                                )
                            );
                            asm volatile(
                                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                : "r"(a_addr)
                            );

                            const int b_c = k_vec8 + b_c_lane;
                            #pragma unroll
                            for (int p_off = 0; p_off <= 24; p_off += 24) {
                                const int b01_n = p_off + b01_n_off;
                                const int b2_n = p_off + b2_n_off;
                                uint32_t b0, b1, b2, b3, b4, b5;
                                const uint32_t b01_addr = static_cast<uint32_t>(
                                    __cvta_generic_to_shared(
                                        &sm.smF[b01_n][b_c ^ (b01_n & 7)]
                                    )
                                );
                                const uint32_t b2_addr = static_cast<uint32_t>(
                                    __cvta_generic_to_shared(
                                        &sm.smF[b2_n][b_c ^ (b2_n & 7)]
                                    )
                                );
                                asm volatile(
                                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                                    : "r"(b01_addr)
                                );
                                asm volatile(
                                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                    : "=r"(b4), "=r"(b5)
                                    : "r"(b2_addr)
                                );
                                mma_m16n8k16_bf16_f32(c00, c01, c02, c03, a0, a1, a2, a3, b0, b1);
                                mma_m16n8k16_bf16_f32(c10, c11, c12, c13, a0, a1, a2, a3, b2, b3);
                                mma_m16n8k16_bf16_f32(c20, c21, c22, c23, a0, a1, a2, a3, b4, b5);
                            }
                        }
                        __syncthreads();
                    }
                }

                sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 4);
                sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 2);
                sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 1);
                if (post_col_base == 0 && post_valid) {
                    s_scr[static_cast<int64_t>(sp) * m_tile + post_tok] = sq_acc;
                }

                float* smOutSub =
                    reinterpret_cast<float*>(sm.smF) + sub * (4 * 16 * 24);
                const int grp = lane >> 2;
                const int tig = lane & 3;
                const int r_lo = grp;
                const int r_hi = grp + 8;
                const int c_0 = tig * 2;
                if (warp_in_sub > 0) {
                    float* w_dst = smOutSub + static_cast<int64_t>(warp_in_sub) * (16 * 24);
                    w_dst[r_lo * 24 + c_0] = c00;
                    w_dst[r_lo * 24 + c_0 + 1] = c01;
                    w_dst[r_hi * 24 + c_0] = c02;
                    w_dst[r_hi * 24 + c_0 + 1] = c03;
                    w_dst[r_lo * 24 + 8 + c_0] = c10;
                    w_dst[r_lo * 24 + 8 + c_0 + 1] = c11;
                    w_dst[r_hi * 24 + 8 + c_0] = c12;
                    w_dst[r_hi * 24 + 8 + c_0 + 1] = c13;
                    w_dst[r_lo * 24 + 16 + c_0] = c20;
                    w_dst[r_lo * 24 + 16 + c_0 + 1] = c21;
                    w_dst[r_hi * 24 + 16 + c_0] = c22;
                    w_dst[r_hi * 24 + 16 + c_0 + 1] = c23;
                }
                __syncthreads();
                if (warp_in_sub == 0) {
                    const float* w1 = smOutSub + 1 * (16 * 24);
                    const float* w2 = smOutSub + 2 * (16 * 24);
                    const float* w3 = smOutSub + 3 * (16 * 24);
                    const int64_t p_sp_base = static_cast<int64_t>(sp) * m_tile * 24;
                    const int tok_lo = row_base + r_lo;
                    const int tok_hi = row_base + r_hi;
                    if (tok_lo < m_tile) {
                        float* dst = p_scr + p_sp_base + static_cast<int64_t>(tok_lo) * 24;
                        dst[c_0]      = c00 + w1[r_lo * 24 + c_0]      + w2[r_lo * 24 + c_0]      + w3[r_lo * 24 + c_0];
                        dst[c_0 + 1]  = c01 + w1[r_lo * 24 + c_0 + 1]  + w2[r_lo * 24 + c_0 + 1]  + w3[r_lo * 24 + c_0 + 1];
                        dst[8 + c_0]  = c10 + w1[r_lo * 24 + 8 + c_0]  + w2[r_lo * 24 + 8 + c_0]  + w3[r_lo * 24 + 8 + c_0];
                        dst[9 + c_0]  = c11 + w1[r_lo * 24 + 9 + c_0]  + w2[r_lo * 24 + 9 + c_0]  + w3[r_lo * 24 + 9 + c_0];
                        dst[16 + c_0] = c20 + w1[r_lo * 24 + 16 + c_0] + w2[r_lo * 24 + 16 + c_0] + w3[r_lo * 24 + 16 + c_0];
                        dst[17 + c_0] = c21 + w1[r_lo * 24 + 17 + c_0] + w2[r_lo * 24 + 17 + c_0] + w3[r_lo * 24 + 17 + c_0];
                    }
                    if (tok_hi < m_tile) {
                        float* dst = p_scr + p_sp_base + static_cast<int64_t>(tok_hi) * 24;
                        dst[c_0]      = c02 + w1[r_hi * 24 + c_0]      + w2[r_hi * 24 + c_0]      + w3[r_hi * 24 + c_0];
                        dst[c_0 + 1]  = c03 + w1[r_hi * 24 + c_0 + 1]  + w2[r_hi * 24 + c_0 + 1]  + w3[r_hi * 24 + c_0 + 1];
                        dst[8 + c_0]  = c12 + w1[r_hi * 24 + 8 + c_0]  + w2[r_hi * 24 + 8 + c_0]  + w3[r_hi * 24 + 8 + c_0];
                        dst[9 + c_0]  = c13 + w1[r_hi * 24 + 9 + c_0]  + w2[r_hi * 24 + 9 + c_0]  + w3[r_hi * 24 + 9 + c_0];
                        dst[16 + c_0] = c22 + w1[r_hi * 24 + 16 + c_0] + w2[r_hi * 24 + 16 + c_0] + w3[r_hi * 24 + 16 + c_0];
                        dst[17 + c_0] = c23 + w1[r_hi * 24 + 17 + c_0] + w2[r_hi * 24 + 17 + c_0] + w3[r_hi * 24 + 17 + c_0];
                    }
                }
                __syncthreads();
            }
        }

        mhc_coop_grid_sync(bar_cnt, bar_rel, bar_goal, tx, num_ctas);

        // --------------------------------------------------------------------
        // Phase B: 8-warp pre_sinkhorn + RMSNorm + inline FP8 with r_cur evict_first
        // --------------------------------------------------------------------
        {
            float* smPreW = reinterpret_cast<float*>(sm.smF);
            float* smWarpSq = smPreW + 4;
            const int warp_id = tx >> 5;
            const int lane = tx & 31;
            const int c_a = warp_id * 512 + lane * 8;
            const int c_b = c_a + 256;

            const uint4 wa = *reinterpret_cast<const uint4*>(norm_weight + c_a);
            const uint4 wb = *reinterpret_cast<const uint4*>(norm_weight + c_b);
            const __nv_bfloat162* wpa = reinterpret_cast<const __nv_bfloat162*>(&wa);
            const __nv_bfloat162* wpb = reinterpret_cast<const __nv_bfloat162*>(&wb);

            uint64_t pol_ef;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));

            for (int row = static_cast<int>(blockIdx.x);
                 row < m_tile;
                 row += static_cast<int>(gridDim.x)) {
                float cm_in_reg = 0.0f;
                if (warp_id == 0) {
                    float rms = 0.0f;
                    if (lane == 0) {
                        float s_sum = 0.0f;
                        #pragma unroll
                        for (int sp = 0; sp < 16; ++sp) {
                            s_sum += s_scr[static_cast<int64_t>(sp) * m_tile + row];
                        }
                        rms = __fdiv_rn(1.0f, sqrtf(s_sum * (1.0f / 16384.0f)) + rms_eps);
                    }
                    rms = __shfl_sync(0xffffffffu, rms, 0);

                    float mix_val = 0.0f;
                    if (lane < 24) {
                        float p_sum = 0.0f;
                        #pragma unroll
                        for (int sp = 0; sp < 16; ++sp) {
                            p_sum += p_scr[(static_cast<int64_t>(sp) * m_tile + row) * 24 + lane];
                        }
                        mix_val = p_sum * rms;
                    }
                    if (lane < 4) {
                        smPreW[lane] = exact_sigmoid(mix_val * hc_scale[0] + hc_base[lane]) + hc_pre_eps;
                    } else if (lane < 8) {
                        post_out[static_cast<int64_t>(row) * 4 + (lane - 4)] =
                            exact_sigmoid(mix_val * hc_scale[1] + hc_base[lane]) * hc_post_mult_value;
                    }
                    const float cm_mix = __shfl_sync(0xffffffffu, mix_val, (lane < 16) ? (8 + lane) : 0);
                    if (lane < 16) {
                        cm_in_reg = cm_mix * hc_scale[2] + hc_base[8 + lane];
                    }
                }
                __syncthreads();

                const float pw0 = smPreW[0];
                const float pw1 = smPreW[1];
                const float pw2 = smPreW[2];
                const float pw3 = smPreW[3];
                const int64_t r_row_base = static_cast<int64_t>(row) * 16384;

                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
                float o8 = 0.0f, o9 = 0.0f, o10 = 0.0f, o11 = 0.0f;
                float o12 = 0.0f, o13 = 0.0f, o14 = 0.0f, o15 = 0.0f;

                auto accum_stream = [&](int64_t st_off, float pw) {
                    uint4 va, vb;
                    asm volatile(
                        "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                        : "=r"(va.x), "=r"(va.y), "=r"(va.z), "=r"(va.w)
                        : "l"(r_out_ptr + r_row_base + st_off + c_a), "l"(pol_ef)
                    );
                    asm volatile(
                        "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                        : "=r"(vb.x), "=r"(vb.y), "=r"(vb.z), "=r"(vb.w)
                        : "l"(r_out_ptr + r_row_base + st_off + c_b), "l"(pol_ef)
                    );
                    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
                    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
                    float2 f;
                    f = __bfloat1622float2(pa[0]); o0 = fmaf(pw, f.x, o0); o1 = fmaf(pw, f.y, o1);
                    f = __bfloat1622float2(pa[1]); o2 = fmaf(pw, f.x, o2); o3 = fmaf(pw, f.y, o3);
                    f = __bfloat1622float2(pa[2]); o4 = fmaf(pw, f.x, o4); o5 = fmaf(pw, f.y, o5);
                    f = __bfloat1622float2(pa[3]); o6 = fmaf(pw, f.x, o6); o7 = fmaf(pw, f.y, o7);
                    f = __bfloat1622float2(pb[0]); o8 = fmaf(pw, f.x, o8); o9 = fmaf(pw, f.y, o9);
                    f = __bfloat1622float2(pb[1]); o10 = fmaf(pw, f.x, o10); o11 = fmaf(pw, f.y, o11);
                    f = __bfloat1622float2(pb[2]); o12 = fmaf(pw, f.x, o12); o13 = fmaf(pw, f.y, o13);
                    f = __bfloat1622float2(pb[3]); o14 = fmaf(pw, f.x, o14); o15 = fmaf(pw, f.y, o15);
                };
                accum_stream(0, pw0);
                accum_stream(4096, pw1);
                accum_stream(8192, pw2);
                accum_stream(12288, pw3);

                float local_sq =
                    o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3 +
                    o4 * o4 + o5 * o5 + o6 * o6 + o7 * o7 +
                    o8 * o8 + o9 * o9 + o10 * o10 + o11 * o11 +
                    o12 * o12 + o13 * o13 + o14 * o14 + o15 * o15;

                const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(o4, o5);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(o6, o7);
                const __nv_bfloat162 b4 = __floats2bfloat162_rn(o8, o9);
                const __nv_bfloat162 b5 = __floats2bfloat162_rn(o10, o11);
                const __nv_bfloat162 b6 = __floats2bfloat162_rn(o12, o13);
                const __nv_bfloat162 b7 = __floats2bfloat162_rn(o14, o15);

                local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 16);
                local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 8);
                local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 4);
                local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 2);
                local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 1);
                if (lane == 0) {
                    smWarpSq[warp_id] = local_sq;
                }
                __syncthreads();
                if (warp_id == 0) {
                    float wsq = (lane < 8) ? smWarpSq[lane] : 0.0f;
                    wsq += __shfl_xor_sync(0xffffffffu, wsq, 4);
                    wsq += __shfl_xor_sync(0xffffffffu, wsq, 2);
                    wsq += __shfl_xor_sync(0xffffffffu, wsq, 1);
                    if (lane == 0) {
                        smWarpSq[0] = rsqrtf(wsq * (1.0f / 4096.0f) + norm_eps);
                    }
                }
                __syncthreads();
                const float inv_rms = smWarpSq[0];

                auto norm_pair = [&](__nv_bfloat162 bx, __nv_bfloat162 bw) -> __nv_bfloat162 {
                    const float2 fx = __bfloat1622float2(bx);
                    const float2 fw = __bfloat1622float2(bw);
                    return __floats2bfloat162_rn((fx.x * inv_rms) * fw.x, (fx.y * inv_rms) * fw.y);
                };

                uint4 ya, yb;
                __nv_bfloat162* ypa = reinterpret_cast<__nv_bfloat162*>(&ya);
                __nv_bfloat162* ypb = reinterpret_cast<__nv_bfloat162*>(&yb);
                ypa[0] = norm_pair(b0, wpa[0]);
                ypa[1] = norm_pair(b1, wpa[1]);
                ypa[2] = norm_pair(b2, wpa[2]);
                ypa[3] = norm_pair(b3, wpa[3]);
                ypb[0] = norm_pair(b4, wpb[0]);
                ypb[1] = norm_pair(b5, wpb[1]);
                ypb[2] = norm_pair(b6, wpb[2]);
                ypb[3] = norm_pair(b7, wpb[3]);

                if constexpr (EMIT_BF16) {
                    const int64_t out_row = static_cast<int64_t>(row) * 4096;
                    *reinterpret_cast<uint4*>(layer_out + out_row + c_a) = ya;
                    *reinterpret_cast<uint4*>(layer_out + out_row + c_b) = yb;
                }

                if constexpr (FUSE_FP8) {
                    float amax_a = 0.0f, amax_b = 0.0f;
                    auto upd_amax = [](float& am, __nv_bfloat162 y) {
                        const float2 f = __bfloat1622float2(y);
                        am = fmaxf(am, fabsf(f.x));
                        am = fmaxf(am, fabsf(f.y));
                    };
                    upd_amax(amax_a, ypa[0]); upd_amax(amax_a, ypa[1]); upd_amax(amax_a, ypa[2]); upd_amax(amax_a, ypa[3]);
                    upd_amax(amax_b, ypb[0]); upd_amax(amax_b, ypb[1]); upd_amax(amax_b, ypb[2]); upd_amax(amax_b, ypb[3]);

                    amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
                    amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
                    amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 4));
                    amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 8));

                    amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
                    amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
                    amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 4));
                    amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 8));

                    const uint32_t exp_a = ue8m0_exp_from_amax128(amax_a);
                    const uint32_t exp_b = ue8m0_exp_from_amax128(amax_b);
                    const float scale_a = __uint_as_float(exp_a << 23);
                    const float scale_b = __uint_as_float(exp_b << 23);

                    uint2 qa, qb;
                    qa.x = pack_4_e4m3_from_bf16x2(ypa[0], ypa[1], scale_a);
                    qa.y = pack_4_e4m3_from_bf16x2(ypa[2], ypa[3], scale_a);
                    qb.x = pack_4_e4m3_from_bf16x2(ypb[0], ypb[1], scale_b);
                    qb.y = pack_4_e4m3_from_bf16x2(ypb[2], ypb[3], scale_b);

                    const int64_t g_row = s_off + row;
                    const bool is_valid_mine = (g_row < my_rows);

                    if constexpr (SEND_DBO) {
                        uint8_t* slot_row_u8 = send_slot_ptr + g_row * (out_w_i32 * 4);
                        __stcs(reinterpret_cast<uint2*>(slot_row_u8 + c_a), qa);
                        __stcs(reinterpret_cast<uint2*>(slot_row_u8 + c_b), qb);
                    }
                    if (is_valid_mine) {
                        *reinterpret_cast<uint2*>(q_mine_ptr + g_row * 4096 + c_a) = qa;
                        *reinterpret_cast<uint2*>(q_mine_ptr + g_row * 4096 + c_b) = qb;
                    }

                    const uint32_t e0 = __shfl_sync(0xffffffffu, exp_a, 0);
                    const uint32_t e1 = __shfl_sync(0xffffffffu, exp_a, 16);
                    const uint32_t e2 = __shfl_sync(0xffffffffu, exp_b, 0);
                    const uint32_t e3 = __shfl_sync(0xffffffffu, exp_b, 16);
                    if (lane == 0) {
                        const int32_t packed_s = static_cast<int32_t>(
                            (e0 & 0xffu) | ((e1 & 0xffu) << 8) | ((e2 & 0xffu) << 16) | ((e3 & 0xffu) << 24)
                        );
                        if constexpr (SEND_DBO) {
                            int32_t* slot_row_i32 =
                                reinterpret_cast<int32_t*>(send_slot_ptr + g_row * (out_w_i32 * 4));
                            slot_row_i32[1024 + warp_id] = packed_s;
                        }
                        if (is_valid_mine) {
                            s_mine_ptr[static_cast<int64_t>(warp_id) * s_mine_stride_col + g_row] = packed_s;
                        }
                    }
                }

                if (warp_id == 0 && lane < 16) {
                    float rmax = cm_in_reg;
                    rmax = fmaxf(rmax, __shfl_xor_sync(0x0000ffffu, rmax, 1));
                    rmax = fmaxf(rmax, __shfl_xor_sync(0x0000ffffu, rmax, 2));
                    float w = expf(cm_in_reg - rmax);
                    float rsum = w + __shfl_xor_sync(0x0000ffffu, w, 1);
                    rsum += __shfl_xor_sync(0x0000ffffu, rsum, 2);
                    w = __fdiv_rn(w, rsum) + hc_sinkhorn_eps;

                    float csum = w + __shfl_xor_sync(0x0000ffffu, w, 4);
                    csum += __shfl_xor_sync(0x0000ffffu, csum, 8);
                    w = __fdiv_rn(w, csum + hc_sinkhorn_eps);

                    for (int it = 1; it < sinkhorn_repeat; ++it) {
                        rsum = w + __shfl_xor_sync(0x0000ffffu, w, 1);
                        rsum += __shfl_xor_sync(0x0000ffffu, rsum, 2);
                        w = __fdiv_rn(w, rsum + hc_sinkhorn_eps);
                        csum = w + __shfl_xor_sync(0x0000ffffu, w, 4);
                        csum += __shfl_xor_sync(0x0000ffffu, csum, 8);
                        w = __fdiv_rn(w, csum + hc_sinkhorn_eps);
                    }
                    comb_out[static_cast<int64_t>(row) * 16 + lane] = w;
                }
                __syncthreads();
            }
        }

        if (s_off + tile_rows < num_tokens) {
            mhc_coop_grid_sync(bar_cnt, bar_rel, bar_goal, tx, num_ctas);
        }
    }
}

template <bool HAS_EXTRA_PAIR, bool FUSE_FP8, bool SEND_DBO, bool EMIT_BF16>
bool try_launch_mhc_sp_coop(
    int dev,
    cudaStream_t stream,
    const __nv_bfloat16* x_p,
    const __nv_bfloat16* x1_p,
    const __nv_bfloat16* x2_p,
    const __nv_bfloat16* rin_p,
    const float* post_in_p,
    const float* comb_in_p,
    const __nv_bfloat16* fn_p,
    __nv_bfloat16* rout_p,
    float* p_scr,
    float* s_scr,
    const float* scale_p,
    const float* base_p,
    const __nv_bfloat16* nw_p,
    float* post_out_p,
    float* comb_out_p,
    __nv_bfloat16* layer_out_p,
    uint8_t* slot_ptr,
    uint8_t* q_mine_ptr,
    int32_t* s_mine_ptr,
    uint32_t* bar_ptr,
    int64_t num_tokens,
    int64_t tile_rows,
    int64_t my_rows,
    int64_t out_w_i32,
    int64_t s_mine_stride_col,
    float rms_eps_f,
    float pre_eps_f,
    float sk_eps_f,
    float post_mult_f,
    int sk_rep_i,
    float norm_eps_f
) {
    constexpr int kCoopDynSmem = static_cast<int>(sizeof(MhcCoopSmem));
    auto kern = mhc_sp_coop_post_pre_rmsnorm_dbo_kernel<
        HAS_EXTRA_PAIR,
        FUSE_FP8,
        SEND_DBO,
        EMIT_BF16
    >;
    static int cached_ctas[16] = {0};
    int grid_ctas = (dev >= 0 && dev < 16) ? cached_ctas[dev] : 0;
    if (grid_ctas == 0) {
        cudaError_t aerr = cudaFuncSetAttribute(
            kern,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            kCoopDynSmem
        );
        if (aerr != cudaSuccess) {
            cudaGetLastError();
            if (dev >= 0 && dev < 16) cached_ctas[dev] = -1;
            return false;
        }
        int blocks_per_sm = 0;
        cudaError_t oerr = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, kern, 256, kCoopDynSmem
        );
        int sm_count = 0;
        cudaError_t derr = cudaDeviceGetAttribute(
            &sm_count, cudaDevAttrMultiProcessorCount, dev
        );
        int coop_ok = 0;
        cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev);
        if (oerr != cudaSuccess || derr != cudaSuccess || !coop_ok ||
            blocks_per_sm <= 0 || sm_count <= 0) {
            cudaGetLastError();
            if (dev >= 0 && dev < 16) cached_ctas[dev] = -1;
            return false;
        }
        grid_ctas = blocks_per_sm * sm_count;
        if (dev >= 0 && dev < 16) cached_ctas[dev] = grid_ctas;
    }
    if (grid_ctas <= 0) {
        return false;
    }
    void* args[] = {
        const_cast<__nv_bfloat16**>(&x_p),
        const_cast<__nv_bfloat16**>(&x1_p),
        const_cast<__nv_bfloat16**>(&x2_p),
        const_cast<__nv_bfloat16**>(&rin_p),
        const_cast<float**>(&post_in_p),
        const_cast<float**>(&comb_in_p),
        const_cast<__nv_bfloat16**>(&fn_p),
        &rout_p,
        &p_scr,
        &s_scr,
        const_cast<float**>(&scale_p),
        const_cast<float**>(&base_p),
        const_cast<__nv_bfloat16**>(&nw_p),
        &post_out_p,
        &comb_out_p,
        &layer_out_p,
        &slot_ptr,
        &q_mine_ptr,
        &s_mine_ptr,
        &bar_ptr,
        &num_tokens,
        &tile_rows,
        &my_rows,
        &out_w_i32,
        &s_mine_stride_col,
        &rms_eps_f,
        &pre_eps_f,
        &sk_eps_f,
        &post_mult_f,
        &sk_rep_i,
        &norm_eps_f,
    };
    cudaError_t lerr = cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(kern),
        dim3(static_cast<unsigned int>(grid_ctas)),
        dim3(256u),
        args,
        static_cast<size_t>(kCoopDynSmem),
        stream
    );
    if (lerr != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

// ============================================================================
// Host Entry Points
// ============================================================================

void split_sigmoid_sum(const at::Tensor& logits, at::Tensor& out) {
    TORCH_CHECK(logits.is_cuda() && out.is_cuda(), "split_sigmoid_sum requires CUDA tensors");
    TORCH_CHECK(logits.dim() == 2 && out.dim() == 2, "split_sigmoid_sum expects 2D tensors");
    const int64_t num_tokens = logits.size(0);
    const int64_t num_experts = out.size(1);
    TORCH_CHECK(out.size(0) == num_tokens, "split_sigmoid_sum row mismatch");
    TORCH_CHECK(logits.size(1) == 2 * num_experts, "split_sigmoid_sum expects logits [M, 2*E]");
    TORCH_CHECK(logits.stride(1) == 1 && out.is_contiguous(), "split_sigmoid_sum requires stride(1)==1");
    if (num_tokens == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(num_tokens));
    const dim3 block(256);

    if (logits.scalar_type() == at::kFloat && out.scalar_type() == at::kFloat) {
        split_sigmoid_sum_kernel<float, float><<<grid, block, 0, stream>>>(
            logits.data_ptr<float>(), out.data_ptr<float>(), num_tokens, logits.stride(0), static_cast<int>(num_experts)
        );
    } else if (logits.scalar_type() == at::kFloat && out.scalar_type() == at::kHalf) {
        split_sigmoid_sum_kernel<float, __half><<<grid, block, 0, stream>>>(
            logits.data_ptr<float>(), reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            num_tokens, logits.stride(0), static_cast<int>(num_experts)
        );
    } else if (logits.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kFloat) {
        split_sigmoid_sum_kernel<__nv_bfloat16, float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
            out.data_ptr<float>(), num_tokens, logits.stride(0), static_cast<int>(num_experts)
        );
    } else if (logits.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kHalf) {
        split_sigmoid_sum_kernel<__nv_bfloat16, __half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            num_tokens, logits.stride(0), static_cast<int>(num_experts)
        );
    } else {
        TORCH_CHECK(false, "Unsupported dtype pair in split_sigmoid_sum");
    }
    verify_launch("split_sigmoid_sum");
}

void topk10_routing(
    const at::Tensor& scores,
    const at::Tensor& bias,
    const at::Tensor& scale,
    const c10::optional<at::Tensor>& is_padding,
    bool renormalize,
    at::Tensor& weights,
    at::Tensor& ids
) {
    TORCH_CHECK(scores.is_cuda() && bias.is_cuda() && scale.is_cuda(), "topk10_routing requires CUDA tensors");
    TORCH_CHECK(scores.dim() == 2 && scores.size(1) == kExperts && scores.stride(1) == 1,
                "topk10_routing expects [M, 512] stride(1)==1 scores");
    TORCH_CHECK(bias.is_contiguous() && bias.numel() == kExperts && bias.scalar_type() == at::kFloat,
                "topk10_routing expects contiguous float32 bias[512]");
    TORCH_CHECK(scale.is_contiguous() && scale.numel() == kExperts && scale.scalar_type() == at::kFloat,
                "topk10_routing expects contiguous float32 scale[512]");
    const int64_t num_tokens = scores.size(0);
    TORCH_CHECK(weights.is_contiguous() && weights.size(0) == num_tokens && weights.size(1) == kTopK &&
                weights.scalar_type() == at::kFloat, "topk10_routing weights must be float32 [M, 10]");
    TORCH_CHECK(ids.is_contiguous() && ids.size(0) == num_tokens && ids.size(1) == kTopK &&
                ids.scalar_type() == at::kInt, "topk10_routing ids must be int32 [M, 10]");
    if (num_tokens == 0) {
        return;
    }

    const uint8_t* pad_ptr = nullptr;
    if (is_padding.has_value() && is_padding->defined()) {
        TORCH_CHECK(is_padding->is_cuda() && is_padding->is_contiguous() && is_padding->numel() >= num_tokens &&
                    is_padding->element_size() == 1, "topk10_routing expects contiguous 1-byte is_padding");
        pad_ptr = static_cast<const uint8_t*>(is_padding->data_ptr());
    }

    const c10::cuda::CUDAGuard guard(scores.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreadsPerBlock);

    if (scores.scalar_type() == at::kFloat) {
        topk10_routing_512_kernel<float><<<grid, block, 0, stream>>>(
            scores.data_ptr<float>(), bias.data_ptr<float>(), scale.data_ptr<float>(), pad_ptr,
            weights.data_ptr<float>(), ids.data_ptr<int32_t>(), num_tokens, scores.stride(0), renormalize
        );
    } else if (scores.scalar_type() == at::kHalf) {
        topk10_routing_512_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(scores.data_ptr<at::Half>()),
            bias.data_ptr<float>(), scale.data_ptr<float>(), pad_ptr,
            weights.data_ptr<float>(), ids.data_ptr<int32_t>(), num_tokens, scores.stride(0), renormalize
        );
    } else {
        TORCH_CHECK(false, "Unsupported scores dtype in topk10_routing");
    }
    verify_launch("topk10_routing");
}

void fused_split_sigmoid_topk10_routing(
    const at::Tensor& logits,
    const at::Tensor& bias,
    const at::Tensor& scale,
    const c10::optional<at::Tensor>& is_padding,
    bool renormalize,
    at::Tensor& weights,
    at::Tensor& ids
) {
    TORCH_CHECK(logits.is_cuda() && bias.is_cuda() && scale.is_cuda(),
                "fused_split_sigmoid_topk10_routing requires CUDA tensors");
    TORCH_CHECK(logits.dim() == 2 && logits.size(1) == 2 * kExperts && logits.stride(1) == 1 &&
                logits.scalar_type() == at::kFloat,
                "fused_split_sigmoid_topk10_routing expects float32 [M, 1024] stride(1)==1 logits");
    TORCH_CHECK(bias.is_contiguous() && bias.numel() == kExperts && bias.scalar_type() == at::kFloat,
                "fused_split_sigmoid_topk10_routing expects contiguous float32 bias[512]");
    TORCH_CHECK(scale.is_contiguous() && scale.numel() == kExperts && scale.scalar_type() == at::kFloat,
                "fused_split_sigmoid_topk10_routing expects contiguous float32 scale[512]");
    const int64_t num_tokens = logits.size(0);
    TORCH_CHECK(weights.is_contiguous() && weights.size(0) == num_tokens && weights.size(1) == kTopK &&
                weights.scalar_type() == at::kFloat, "weights must be float32 [M, 10]");
    TORCH_CHECK(ids.is_contiguous() && ids.size(0) == num_tokens && ids.size(1) == kTopK &&
                ids.scalar_type() == at::kInt, "ids must be int32 [M, 10]");
    if (num_tokens == 0) {
        return;
    }

    const uint8_t* pad_ptr = nullptr;
    if (is_padding.has_value() && is_padding->defined()) {
        TORCH_CHECK(is_padding->is_cuda() && is_padding->is_contiguous() && is_padding->numel() >= num_tokens &&
                    is_padding->element_size() == 1, "expects contiguous 1-byte is_padding");
        pad_ptr = static_cast<const uint8_t*>(is_padding->data_ptr());
    }

    const c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreadsPerBlock);

    fused_split_sigmoid_topk10_512_kernel<<<grid, block, 0, stream>>>(
        logits.data_ptr<float>(), bias.data_ptr<float>(), scale.data_ptr<float>(), pad_ptr,
        weights.data_ptr<float>(), ids.data_ptr<int32_t>(), num_tokens, logits.stride(0), renormalize
    );
    verify_launch("fused_split_sigmoid_topk10_routing");
}

void mxfp4_markov_greedy_pairs(
    const at::Tensor& markov_embed,
    const at::Tensor& w_q4,
    const at::Tensor& w_sf,
    const at::Tensor& base_logits,
    int64_t vocab,
    int64_t vocab_start,
    bool top2,
    at::Tensor& partial_values,
    at::Tensor& partial_indices,
    at::Tensor& pairs
) {
    TORCH_CHECK(markov_embed.is_cuda() && w_q4.is_cuda() && w_sf.is_cuda() && base_logits.is_cuda(),
                "mxfp4_markov_greedy_pairs requires CUDA tensors");
    TORCH_CHECK(markov_embed.dim() == 2 && markov_embed.size(1) == 256 && markov_embed.stride(1) == 1 &&
                markov_embed.scalar_type() == at::kBFloat16,
                "mxfp4_markov_greedy_pairs expects BF16 markov_embed [rows, 256]");
    const int64_t rows = markov_embed.size(0);
    TORCH_CHECK(w_q4.dim() == 2 && w_q4.size(1) == 128 && w_q4.is_contiguous() && w_q4.scalar_type() == at::kByte &&
                w_q4.size(0) >= vocab,
                "mxfp4_markov_greedy_pairs expects contiguous uint8 w_q4 [>=vocab, 128]");
    TORCH_CHECK(w_sf.dim() == 2 && w_sf.size(1) == 2 && w_sf.is_contiguous() && w_sf.element_size() == 4 &&
                w_sf.size(0) >= vocab,
                "mxfp4_markov_greedy_pairs expects contiguous 32-bit w_sf [>=vocab, 2]");
    TORCH_CHECK(base_logits.dim() == 2 && base_logits.size(0) == rows && base_logits.size(1) >= vocab &&
                base_logits.stride(1) == 1 && base_logits.scalar_type() == at::kBFloat16,
                "mxfp4_markov_greedy_pairs expects BF16 base_logits [rows, >=vocab]");
    TORCH_CHECK(vocab > 0 && vocab_start >= 0 && (vocab_start + vocab) <= (1LL << 24),
                "mxfp4_markov_greedy_pairs invalid vocab range");
    TORCH_CHECK(pairs.is_cuda() && pairs.dim() == 2 && pairs.size(0) == rows &&
                pairs.size(1) >= (top2 ? 4 : 2) && pairs.stride(1) == 1 && pairs.scalar_type() == at::kFloat,
                "mxfp4_markov_greedy_pairs expects float32 pairs [rows, >=2/4]");
    if (rows == 0) {
        return;
    }

    const int num_parts = static_cast<int>((vocab + kGreedyBlock - 1) / kGreedyBlock);
    const int slots_per_row = num_parts * (top2 ? 2 : 1);
    TORCH_CHECK(partial_values.is_cuda() && partial_values.is_contiguous() &&
                partial_values.scalar_type() == at::kFloat &&
                partial_values.numel() >= rows * slots_per_row,
                "mxfp4_markov_greedy_pairs partial_values scratch too small");
    TORCH_CHECK(partial_indices.is_cuda() && partial_indices.is_contiguous() &&
                partial_indices.scalar_type() == at::kInt &&
                partial_indices.numel() >= rows * slots_per_row,
                "mxfp4_markov_greedy_pairs partial_indices scratch too small");

    const c10::cuda::CUDAGuard guard(markov_embed.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 part_grid(static_cast<unsigned int>(num_parts), static_cast<unsigned int>(rows));
    const dim3 fin_grid(static_cast<unsigned int>(rows));

    if (top2) {
        mxfp4_markov_partials_256_kernel<true><<<part_grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(markov_embed.data_ptr<at::BFloat16>()),
            w_q4.data_ptr<uint8_t>(),
            reinterpret_cast<const uint32_t*>(w_sf.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(base_logits.data_ptr<at::BFloat16>()),
            partial_values.data_ptr<float>(),
            partial_indices.data_ptr<int32_t>(),
            markov_embed.stride(0),
            base_logits.stride(0),
            static_cast<int>(vocab),
            num_parts
        );
        mxfp4_markov_finish_kernel<true><<<fin_grid, 32, 0, stream>>>(
            partial_values.data_ptr<float>(),
            partial_indices.data_ptr<int32_t>(),
            pairs.data_ptr<float>(),
            slots_per_row,
            pairs.stride(0),
            static_cast<int>(vocab_start)
        );
    } else {
        mxfp4_markov_partials_256_kernel<false><<<part_grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(markov_embed.data_ptr<at::BFloat16>()),
            w_q4.data_ptr<uint8_t>(),
            reinterpret_cast<const uint32_t*>(w_sf.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(base_logits.data_ptr<at::BFloat16>()),
            partial_values.data_ptr<float>(),
            partial_indices.data_ptr<int32_t>(),
            markov_embed.stride(0),
            base_logits.stride(0),
            static_cast<int>(vocab),
            num_parts
        );
        mxfp4_markov_finish_kernel<false><<<fin_grid, 32, 0, stream>>>(
            partial_values.data_ptr<float>(),
            partial_indices.data_ptr<int32_t>(),
            pairs.data_ptr<float>(),
            slots_per_row,
            pairs.stride(0),
            static_cast<int>(vocab_start)
        );
    }
    verify_launch("mxfp4_markov_greedy_pairs");
}

void inv_rope_mxfp8_cast(
    const at::Tensor& o,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    at::Tensor& out_q,
    at::Tensor& out_sf
) {
    TORCH_CHECK(o.is_cuda() && positions.is_cuda() && cos_sin_cache.is_cuda() &&
                out_q.is_cuda() && out_sf.is_cuda(),
                "inv_rope_mxfp8_cast requires CUDA tensors");
    TORCH_CHECK(o.dim() == 3 && o.size(2) == 512 && o.stride(2) == 1 && o.scalar_type() == at::kBFloat16,
                "inv_rope_mxfp8_cast expects BF16 o [T, H, 512] with stride(2)==1");
    const int64_t num_tokens = o.size(0);
    const int64_t num_heads = o.size(1);
    const int64_t width = num_heads * 512;
    TORCH_CHECK(positions.is_contiguous() && positions.numel() >= num_tokens,
                "inv_rope_mxfp8_cast expects contiguous positions");
    TORCH_CHECK(cos_sin_cache.dim() >= 2 && cos_sin_cache.stride(-1) == 1 && cos_sin_cache.size(-1) >= 64,
                "inv_rope_mxfp8_cast expects cos_sin_cache [..., >=64]");
    TORCH_CHECK(out_q.dim() == 2 && out_q.size(0) >= num_tokens && out_q.size(1) == width &&
                out_q.stride(1) == 1 && out_q.element_size() == 1,
                "inv_rope_mxfp8_cast expects FP8 out_q [>=T, H*512]");
    TORCH_CHECK(out_sf.dim() == 2 && out_sf.size(0) >= num_tokens && out_sf.stride(1) == 1 &&
                out_sf.size(1) * out_sf.element_size() == (width / 32) &&
                (out_sf.stride(0) * out_sf.element_size()) % 4 == 0,
                "inv_rope_mxfp8_cast expects packed UE8M0 out_sf");
    if (num_tokens == 0 || num_heads == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(o.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(num_heads));
    const int64_t sf_u32_stride = (out_sf.stride(0) * out_sf.element_size()) / 4;

    auto dispatch_cos = [&](const auto* pos_ptr) {
        using PosT = std::remove_cv_t<std::remove_pointer_t<decltype(pos_ptr)>>;
        if (cos_sin_cache.scalar_type() == at::kFloat) {
            inv_rope_mxfp8_cast_512_kernel<PosT, float><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(o.data_ptr<at::BFloat16>()),
                pos_ptr,
                cos_sin_cache.data_ptr<float>(),
                static_cast<uint8_t*>(out_q.data_ptr()),
                reinterpret_cast<uint32_t*>(out_sf.data_ptr()),
                o.stride(0),
                o.stride(1),
                cos_sin_cache.stride(0),
                out_q.stride(0),
                sf_u32_stride
            );
        } else if (cos_sin_cache.scalar_type() == at::kBFloat16) {
            inv_rope_mxfp8_cast_512_kernel<PosT, __nv_bfloat16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(o.data_ptr<at::BFloat16>()),
                pos_ptr,
                reinterpret_cast<const __nv_bfloat16*>(cos_sin_cache.data_ptr<at::BFloat16>()),
                static_cast<uint8_t*>(out_q.data_ptr()),
                reinterpret_cast<uint32_t*>(out_sf.data_ptr()),
                o.stride(0),
                o.stride(1),
                cos_sin_cache.stride(0),
                out_q.stride(0),
                sf_u32_stride
            );
        } else {
            TORCH_CHECK(false, "inv_rope_mxfp8_cast unsupported cos_sin_cache dtype");
        }
    };

    if (positions.scalar_type() == at::kLong) {
        dispatch_cos(positions.data_ptr<int64_t>());
    } else if (positions.scalar_type() == at::kInt) {
        dispatch_cos(positions.data_ptr<int32_t>());
    } else {
        TORCH_CHECK(false, "inv_rope_mxfp8_cast positions must be int32 or int64");
    }
    if (out_sf.element_size() == 1) {
        maybe_zero_tail_sf(out_sf, num_tokens, width, stream);
    }
    verify_launch("inv_rope_mxfp8_cast");
}

void gated_mxfp8_cast(
    const at::Tensor& z,
    const at::Tensor& gate,
    at::Tensor& out_q,
    at::Tensor& out_sf,
    bool apply_sigmoid
) {
    TORCH_CHECK(z.is_cuda() && gate.is_cuda() && out_q.is_cuda() && out_sf.is_cuda(),
                "gated_mxfp8_cast requires CUDA tensors");
    TORCH_CHECK(z.dim() == 2 && gate.dim() == 2 && z.sizes() == gate.sizes() &&
                z.stride(1) == 1 && gate.stride(1) == 1 &&
                z.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16,
                "gated_mxfp8_cast expects BF16 2D z, gate with stride(1)==1");
    const int64_t m = z.size(0);
    const int64_t k = z.size(1);
    TORCH_CHECK((k % 128) == 0, "gated_mxfp8_cast requires cols divisible by 128");
    TORCH_CHECK(out_q.dim() == 2 && out_q.size(0) >= m && out_q.size(1) == k &&
                out_q.stride(1) == 1 && out_q.element_size() == 1,
                "gated_mxfp8_cast invalid out_q");
    TORCH_CHECK(out_sf.dim() == 2 && out_sf.size(0) >= m && out_sf.stride(1) == 1 &&
                out_sf.size(1) * out_sf.element_size() == (k / 32),
                "gated_mxfp8_cast invalid out_sf");
    if (m == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(z.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((k + 511) / 512), static_cast<unsigned int>(m));
    const int64_t sf_u32_stride = (out_sf.stride(0) * out_sf.element_size()) / 4;

    if (apply_sigmoid) {
        gated_mxfp8_cast_kernel<true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(out_q.data_ptr()),
            reinterpret_cast<uint32_t*>(out_sf.data_ptr()),
            z.stride(0), gate.stride(0), out_q.stride(0), sf_u32_stride, static_cast<int>(k)
        );
    } else {
        gated_mxfp8_cast_kernel<false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(out_q.data_ptr()),
            reinterpret_cast<uint32_t*>(out_sf.data_ptr()),
            z.stride(0), gate.stride(0), out_q.stride(0), sf_u32_stride, static_cast<int>(k)
        );
    }
    if (out_sf.element_size() == 1) {
        maybe_zero_tail_sf(out_sf, m, k, stream);
    }
    verify_launch("gated_mxfp8_cast");
}

void situ_mxfp8_cast(
    const at::Tensor& gate_up,
    at::Tensor& out_q,
    at::Tensor& out_sf,
    double beta,
    double linear_beta,
    bool clamp_up
) {
    TORCH_CHECK(gate_up.is_cuda() && out_q.is_cuda() && out_sf.is_cuda(),
                "situ_mxfp8_cast requires CUDA tensors");
    TORCH_CHECK(gate_up.dim() == 2 && gate_up.stride(1) == 1 && gate_up.scalar_type() == at::kBFloat16,
                "situ_mxfp8_cast expects BF16 2D gate_up with stride(1)==1");
    const int64_t m = gate_up.size(0);
    const int64_t inter = gate_up.size(1) / 2;
    TORCH_CHECK(gate_up.size(1) == 2 * inter && (inter % 128) == 0,
                "situ_mxfp8_cast requires inter divisible by 128");
    TORCH_CHECK(out_q.dim() == 2 && out_q.size(0) >= m && out_q.size(1) == inter &&
                out_q.stride(1) == 1 && out_q.element_size() == 1,
                "situ_mxfp8_cast invalid out_q");
    TORCH_CHECK(out_sf.dim() == 2 && out_sf.size(0) >= m && out_sf.stride(1) == 1 &&
                out_sf.size(1) * out_sf.element_size() == (inter / 32),
                "situ_mxfp8_cast invalid out_sf");
    if (m == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(gate_up.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((inter + 511) / 512), static_cast<unsigned int>(m));
    const int64_t sf_u32_stride = (out_sf.stride(0) * out_sf.element_size()) / 4;
    const float beta_f = static_cast<float>(beta);
    const float lb_f = clamp_up ? static_cast<float>(linear_beta) : 1.0f;

    if (clamp_up) {
        situ_mxfp8_cast_kernel<true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(out_q.data_ptr()),
            reinterpret_cast<uint32_t*>(out_sf.data_ptr()),
            gate_up.stride(0), out_q.stride(0), sf_u32_stride, static_cast<int>(inter),
            0.5f * beta_f, 1.0f / beta_f, lb_f, 1.0f / lb_f
        );
    } else {
        situ_mxfp8_cast_kernel<false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(out_q.data_ptr()),
            reinterpret_cast<uint32_t*>(out_sf.data_ptr()),
            gate_up.stride(0), out_q.stride(0), sf_u32_stride, static_cast<int>(inter),
            0.5f * beta_f, 1.0f / beta_f, 1.0f, 1.0f
        );
    }
    if (out_sf.element_size() == 1) {
        maybe_zero_tail_sf(out_sf, m, inter, stream);
    }
    verify_launch("situ_mxfp8_cast");
}

void rmsnorm_mxfp8_cast(
    const at::Tensor& x,
    const at::Tensor& weight,
    at::Tensor& out_q,
    at::Tensor& out_sf,
    double eps
) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && out_q.is_cuda() && out_sf.is_cuda(),
                "rmsnorm_mxfp8_cast requires CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.scalar_type() == at::kBFloat16,
                "rmsnorm_mxfp8_cast expects BF16 2D x with stride(1)==1");
    const int64_t m = x.size(0);
    const int64_t h = x.size(1);
    TORCH_CHECK(weight.is_contiguous() && weight.numel() == h && weight.scalar_type() == at::kBFloat16,
                "rmsnorm_mxfp8_cast expects contiguous BF16 weight[H]");
    TORCH_CHECK(out_q.dim() == 2 && out_q.size(0) >= m && out_q.size(1) == h &&
                out_q.stride(1) == 1 && out_q.element_size() == 1,
                "rmsnorm_mxfp8_cast invalid out_q");
    TORCH_CHECK(out_sf.dim() == 2 && out_sf.size(0) >= m && out_sf.stride(1) == 1 &&
                out_sf.size(1) * out_sf.element_size() == (h / 32),
                "rmsnorm_mxfp8_cast invalid out_sf");
    if (m == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(m));
    const int64_t sf_u32_stride = (out_sf.stride(0) * out_sf.element_size()) / 4;
    const float eps_f = static_cast<float>(eps);

    if (h == 1024) {
        rmsnorm_mxfp8_cast_reg_kernel<128, 1><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(out_q.data_ptr()),
            reinterpret_cast<uint32_t*>(out_sf.data_ptr()),
            x.stride(0), out_q.stride(0), sf_u32_stride, eps_f
        );
    } else if (h == 2048) {
        rmsnorm_mxfp8_cast_reg_kernel<256, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(out_q.data_ptr()),
            reinterpret_cast<uint32_t*>(out_sf.data_ptr()),
            x.stride(0), out_q.stride(0), sf_u32_stride, eps_f
        );
    } else if (h == 4096) {
        rmsnorm_mxfp8_cast_reg_kernel<256, 2><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(out_q.data_ptr()),
            reinterpret_cast<uint32_t*>(out_sf.data_ptr()),
            x.stride(0), out_q.stride(0), sf_u32_stride, eps_f
        );
    } else {
        TORCH_CHECK(false, "rmsnorm_mxfp8_cast supports H in {1024, 2048, 4096}, got ", h);
    }
    if (out_sf.element_size() == 1) {
        maybe_zero_tail_sf(out_sf, m, h, stream);
    }
    verify_launch("rmsnorm_mxfp8_cast");
}

void vocab_embed_masked_bf16(
    const at::Tensor& input_ids,
    const at::Tensor& weight,
    at::Tensor& dst,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t valid_rows
) {
    TORCH_CHECK(input_ids.is_cuda() && weight.is_cuda() && dst.is_cuda(),
                "vocab_embed_masked_bf16 requires CUDA tensors");
    TORCH_CHECK(input_ids.dim() == 1 && input_ids.is_contiguous(),
                "vocab_embed_masked_bf16 expects 1D contiguous input_ids");
    TORCH_CHECK(weight.dim() == 2 && weight.is_contiguous() && weight.scalar_type() == at::kBFloat16 &&
                dst.dim() == 2 && dst.is_contiguous() && dst.scalar_type() == at::kBFloat16,
                "vocab_embed_masked_bf16 expects contiguous 2D BF16 weight and dst");
    const int64_t total_rows = dst.size(0);
    const int64_t cols = weight.size(1);
    TORCH_CHECK(dst.size(1) == cols && (cols & 7) == 0,
                "vocab_embed_masked_bf16 requires matching cols divisible by 8");
    TORCH_CHECK(valid_rows >= 0 && valid_rows <= input_ids.numel() && valid_rows <= total_rows,
                "vocab_embed_masked_bf16 invalid valid_rows");
    TORCH_CHECK(vocab_end >= vocab_start && (vocab_end - vocab_start) <= weight.size(0),
                "vocab_embed_masked_bf16 shard range exceeds weight rows");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(dst.data_ptr()) & 15u) == 0u,
                "vocab_embed_masked_bf16 requires 16-byte alignment");
    if (total_rows == 0 || cols == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(weight.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int64_t cols_vec8 = cols / 8;
    const dim3 grid(
        static_cast<unsigned int>((cols_vec8 + 255) / 256),
        static_cast<unsigned int>(total_rows)
    );

    if (input_ids.scalar_type() == at::kInt) {
        vocab_embed_masked_bf16_kernel<int32_t><<<grid, 256, 0, stream>>>(
            input_ids.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dst.data_ptr<at::BFloat16>()),
            vocab_start, vocab_end, valid_rows, total_rows, cols_vec8
        );
    } else if (input_ids.scalar_type() == at::kLong) {
        vocab_embed_masked_bf16_kernel<int64_t><<<grid, 256, 0, stream>>>(
            input_ids.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dst.data_ptr<at::BFloat16>()),
            vocab_start, vocab_end, valid_rows, total_rows, cols_vec8
        );
    } else {
        TORCH_CHECK(false, "vocab_embed_masked_bf16 input_ids must be int32 or int64");
    }
    verify_launch("vocab_embed_masked_bf16");
}

void rmsnorm_fp8_quant_deepgemm(
    const at::Tensor& x,
    const at::Tensor& weight,
    at::Tensor& q_out,
    at::Tensor& s_out,
    double eps
) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && q_out.is_cuda() && s_out.is_cuda(),
                "rmsnorm_fp8_quant_deepgemm requires CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.scalar_type() == at::kBFloat16,
                "rmsnorm_fp8_quant_deepgemm expects BF16 2D x with stride(1)==1");
    const int64_t m = x.size(0);
    const int64_t h = x.size(1);
    TORCH_CHECK(h == 512 || h == 1024 || h == 2048 || h == 4096,
                "rmsnorm_fp8_quant_deepgemm supports H in {512, 1024, 2048, 4096}, got ", h);
    TORCH_CHECK(weight.is_contiguous() && weight.numel() == h && weight.scalar_type() == at::kBFloat16,
                "rmsnorm_fp8_quant_deepgemm expects contiguous BF16 weight[H]");
    TORCH_CHECK(q_out.is_contiguous() && q_out.size(0) == m && q_out.size(1) == h && q_out.element_size() == 1,
                "rmsnorm_fp8_quant_deepgemm invalid q_out");
    TORCH_CHECK(s_out.dim() == 2 && s_out.size(0) == m && s_out.size(1) == (h / 512) &&
                s_out.stride(0) == 1 && s_out.scalar_type() == at::kInt,
                "rmsnorm_fp8_quant_deepgemm expects col-major int32 s_out [M, H/512]");
    if (m == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(m));
    const float eps_f = static_cast<float>(eps);

    if (h == 512) {
        rmsnorm_fp8_quant_deepgemm_reg_kernel<64, 1><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(q_out.data_ptr()),
            s_out.data_ptr<int32_t>(),
            x.stride(0), s_out.stride(1), eps_f
        );
    } else if (h == 1024) {
        rmsnorm_fp8_quant_deepgemm_reg_kernel<128, 1><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(q_out.data_ptr()),
            s_out.data_ptr<int32_t>(),
            x.stride(0), s_out.stride(1), eps_f
        );
    } else if (h == 2048) {
        rmsnorm_fp8_quant_deepgemm_reg_kernel<256, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(q_out.data_ptr()),
            s_out.data_ptr<int32_t>(),
            x.stride(0), s_out.stride(1), eps_f
        );
    } else {
        rmsnorm_fp8_quant_deepgemm_reg_kernel<256, 2><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(q_out.data_ptr()),
            s_out.data_ptr<int32_t>(),
            x.stride(0), s_out.stride(1), eps_f
        );
    }
    verify_launch("rmsnorm_fp8_quant_deepgemm");
}

void situ_mul_fp8_quant_deepgemm(
    const at::Tensor& gu,
    at::Tensor& q_out,
    at::Tensor& s_out,
    double beta,
    double linear_beta,
    bool clamp_up
) {
    TORCH_CHECK(gu.is_cuda() && q_out.is_cuda() && s_out.is_cuda(),
                "situ_mul_fp8_quant_deepgemm requires CUDA tensors");
    TORCH_CHECK(gu.dim() == 2 && gu.stride(1) == 1 && gu.scalar_type() == at::kBFloat16,
                "situ_mul_fp8_quant_deepgemm expects BF16 2D gu with stride(1)==1");
    const int64_t m = gu.size(0);
    const int64_t inter = gu.size(1) / 2;
    TORCH_CHECK(gu.size(1) == 2 * inter && (inter % 128) == 0,
                "situ_mul_fp8_quant_deepgemm requires inter divisible by 128");
    const int64_t num_groups = inter / 128;
    const int64_t s_cols = (num_groups + 3) / 4;
    TORCH_CHECK(q_out.is_contiguous() && q_out.size(0) == m && q_out.size(1) == inter &&
                q_out.element_size() == 1,
                "situ_mul_fp8_quant_deepgemm invalid q_out");
    TORCH_CHECK(s_out.dim() == 2 && s_out.size(0) == m && s_out.size(1) == s_cols &&
                s_out.stride(0) == 1 && s_out.scalar_type() == at::kInt,
                "situ_mul_fp8_quant_deepgemm expects col-major int32 s_out");
    if (m == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(gu.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(s_cols), static_cast<unsigned int>(m));
    const float beta_f = static_cast<float>(beta);
    const float lb_f = clamp_up ? static_cast<float>(linear_beta) : 1.0f;

    if (clamp_up) {
        situ_mul_fp8_quant_deepgemm_kernel<true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(q_out.data_ptr()),
            s_out.data_ptr<int32_t>(),
            gu.stride(0), s_out.stride(1), static_cast<int>(inter), static_cast<int>(num_groups),
            0.5f * beta_f, 1.0f / beta_f, lb_f, 1.0f / lb_f
        );
    } else {
        situ_mul_fp8_quant_deepgemm_kernel<false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr<at::BFloat16>()),
            static_cast<uint8_t*>(q_out.data_ptr()),
            s_out.data_ptr<int32_t>(),
            gu.stride(0), s_out.stride(1), static_cast<int>(inter), static_cast<int>(num_groups),
            0.5f * beta_f, 1.0f / beta_f, 1.0f, 1.0f
        );
    }
    verify_launch("situ_mul_fp8_quant_deepgemm");
}

void mhc_post_mean_bf16(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_mix,
    const at::Tensor& comb_mix,
    at::Tensor& out
) {
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && post_mix.is_cuda() &&
                comb_mix.is_cuda() && out.is_cuda(),
                "mhc_post_mean_bf16 requires CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.scalar_type() == at::kBFloat16,
                "mhc_post_mean_bf16 expects BF16 x [M, H] with stride(1)==1");
    const int64_t m = x.size(0);
    const int64_t h = x.size(1);
    TORCH_CHECK((h & 7) == 0, "mhc_post_mean_bf16 requires H divisible by 8");
    TORCH_CHECK(residual.dim() == 3 && residual.size(0) == m && residual.size(1) == 4 &&
                residual.size(2) == h && residual.stride(2) == 1 && residual.scalar_type() == at::kBFloat16,
                "mhc_post_mean_bf16 expects BF16 residual [M, 4, H] with stride(2)==1");
    TORCH_CHECK(post_mix.is_contiguous() && post_mix.numel() == m * 4 && post_mix.scalar_type() == at::kFloat,
                "mhc_post_mean_bf16 expects contiguous float32 post_mix [M, 4]");
    TORCH_CHECK(comb_mix.is_contiguous() && comb_mix.numel() == m * 16 && comb_mix.scalar_type() == at::kFloat,
                "mhc_post_mean_bf16 expects contiguous float32 comb_mix [M, 4, 4]");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == m && out.size(1) == h &&
                out.stride(1) == 1 && out.scalar_type() == at::kBFloat16,
                "mhc_post_mean_bf16 expects BF16 out [M, H] with stride(1)==1");
    if (m == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((h + 1023) / 1024), static_cast<unsigned int>(m));
    mhc_post_mean_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
        post_mix.data_ptr<float>(),
        comb_mix.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        x.stride(0),
        residual.stride(0),
        residual.stride(1),
        out.stride(0),
        static_cast<int>(h)
    );
    verify_launch("mhc_post_mean_bf16");
}

void roce_stage_v4(const at::Tensor& src, int64_t send_addr, int64_t n_packs) {
    if (n_packs <= 0) {
        return;
    }
    TORCH_CHECK(src.is_cuda() && src.is_contiguous(), "roce_stage_v4 requires contiguous CUDA src");
    TORCH_CHECK(send_addr != 0 && (send_addr & 15LL) == 0LL &&
                (reinterpret_cast<uintptr_t>(src.data_ptr()) & 15u) == 0u &&
                static_cast<int64_t>(src.nbytes()) >= n_packs * 16,
                "roce_stage_v4 requires 16B-aligned buffers sized >= n_packs*16");
    const c10::cuda::CUDAGuard guard(src.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((n_packs + 255) / 256));
    roce_stage_v4_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(src.data_ptr()),
        reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(send_addr)),
        n_packs
    );
    verify_launch("roce_stage_v4");
}

void roce_copy_sys_to_gpu_v4(int64_t recv_addr, at::Tensor& dst, int64_t n_packs) {
    if (n_packs <= 0) {
        return;
    }
    TORCH_CHECK(dst.is_cuda() && dst.is_contiguous(), "roce_copy_sys_to_gpu_v4 requires contiguous CUDA dst");
    TORCH_CHECK(recv_addr != 0 && (recv_addr & 15LL) == 0LL &&
                (reinterpret_cast<uintptr_t>(dst.data_ptr()) & 15u) == 0u &&
                static_cast<int64_t>(dst.nbytes()) >= n_packs * 16,
                "roce_copy_sys_to_gpu_v4 requires 16B-aligned buffers sized >= n_packs*16");
    const c10::cuda::CUDAGuard guard(dst.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((n_packs + 255) / 256));
    roce_copy_sys_to_gpu_v4_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(recv_addr)),
        static_cast<uint8_t*>(dst.data_ptr()),
        n_packs
    );
    verify_launch("roce_copy_sys_to_gpu_v4");
}

void roce_add_sys_bf16_v4(const at::Tensor& mine, int64_t recv_addr, at::Tensor& out, int64_t n_packs) {
    if (n_packs <= 0) {
        return;
    }
    TORCH_CHECK(mine.is_cuda() && mine.is_contiguous() && out.is_cuda() && out.is_contiguous() &&
                mine.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
                "roce_add_sys_bf16_v4 requires contiguous CUDA BF16 mine and out");
    TORCH_CHECK(recv_addr != 0 && (recv_addr & 15LL) == 0LL &&
                (reinterpret_cast<uintptr_t>(mine.data_ptr()) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u &&
                static_cast<int64_t>(mine.nbytes()) >= n_packs * 16 &&
                static_cast<int64_t>(out.nbytes()) >= n_packs * 16,
                "roce_add_sys_bf16_v4 requires 16B-aligned buffers sized >= n_packs*16");
    const c10::cuda::CUDAGuard guard(mine.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((n_packs + 255) / 256));
    roce_add_sys_bf16_v4_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(mine.data_ptr()),
        reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(recv_addr)),
        static_cast<uint8_t*>(out.data_ptr()),
        n_packs
    );
    verify_launch("roce_add_sys_bf16_v4");
}

at::Tensor prepare_mhc_fn_bf16x2(const at::Tensor& fn_fp32) {
    TORCH_CHECK(fn_fp32.is_cuda() && fn_fp32.is_contiguous() && fn_fp32.scalar_type() == at::kFloat,
                "prepare_mhc_fn_bf16x2 expects contiguous CUDA float32 fn [24, 16384]");
    TORCH_CHECK(fn_fp32.dim() == 2 && fn_fp32.size(0) == 24 && fn_fp32.size(1) == 16384,
                "prepare_mhc_fn_bf16x2 expects shape [24, 16384]");
    const c10::cuda::CUDAGuard guard(fn_fp32.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    at::Tensor out = at::empty(
        {16, 2, 4, 2, 24, 128},
        fn_fp32.options().dtype(at::kBFloat16)
    );
    const dim3 grid(16, 2, 4);
    prepare_mhc_fn_bf16x2_kernel<<<grid, 256, 0, stream>>>(
        fn_fp32.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
    );
    verify_launch("prepare_mhc_fn_bf16x2");
    return out;
}

// ============================================================================
// Wave 4 Track A: SM121 Tensor-Core VHA/FP8 Ops & 2-CTA/SM DSA Sparse MLA
// ============================================================================

__device__ __forceinline__ uint4 ld_sys_v4_u32(const void* ptr) {
    uint4 v;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    asm volatile(
        "ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(addr)
        : "memory"
    );
    return v;
}

__device__ __forceinline__ uint32_t ld_sys_u32(const void* ptr) {
    uint32_t v;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    asm volatile(
        "ld.relaxed.sys.global.u32 %0, [%1];\n"
        : "=r"(v)
        : "l"(addr)
        : "memory"
    );
    return v;
}

__device__ __forceinline__ void cp_async_16b_pred(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes
) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_16b_cond(
    uint32_t smem_addr, const void* gmem_ptr, int pred
) {
    asm volatile(
        "{\n\t"
        ".reg .pred %%p;\n\t"
        "setp.ne.s32 %%p, %2, 0;\n\t"
        "@%%p cp.async.cg.shared.global [%0], [%1], 16;\n\t"
        "}\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(pred)
        : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ float ptx_ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_mul_ftz_f32(float a, float b) {
    float c;
    asm("mul.ftz.f32 %0, %1, %2;\n" : "=f"(c) : "f"(a), "f"(b));
    return c;
}

__device__ __forceinline__ uint4 dequant_fp8x8_to_bf16_u4_ftz(uint2 fp8_8, float scale) {
    uint4 out_v;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&fp8_8);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2_raw hr2 = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(p16[i]), __NV_E4M3
        );
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr2));
        op[i] = __floats2bfloat162_rn(ptx_mul_ftz_f32(f2.x, scale), ptx_mul_ftz_f32(f2.y, scale));
    }
    return out_v;
}

__device__ __forceinline__ void ldmatrix_x2_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

// Op 18: 32-head, rank-16, head_dim=512 (nope=448, rope=64) TP=2 HCA VHA + inv-RoPE +
// 1x128 UE8M0 FP8 quant with double-buffered cp.async O and 8-token coalesced scale store.
// Static SMEM = 26,496 B (25.88 KiB -> 3 CTAs/SM), REG <= 84, STACK = 0, LOCAL = 0.
template <typename PosT, typename CosT>
__global__ void __launch_bounds__(128, 3) vha_tp2_fp8_inv_rope_quant_noz_kernel(
    const __nv_bfloat16* __restrict__ o_ptr,
    const __nv_bfloat16* __restrict__ u_ptr,       // [16, 32]
    const __nv_bfloat16* __restrict__ v_ptr,       // [32, 16]
    const uint8_t* __restrict__ recv_q_ptr,        // [T * 16 * 512] in DirectMesh UMA
    const float* __restrict__ recv_sc_ptr,         // [T * 4 * 16] in DirectMesh UMA
    const PosT* __restrict__ positions_ptr,        // [T]
    const CosT* __restrict__ cos_sin_ptr,          // [max_pos, >=64]
    uint8_t* __restrict__ out_ptr,                 // [4, T, 4096]
    int32_t* __restrict__ scale_i32_ptr,           // [4, 8, aligned_tokens]
    int64_t num_tokens,
    int64_t aligned_tokens,
    int64_t o_stride_tok,
    int64_t o_stride_head,
    int64_t cs_stride_pos,
    int64_t out_stride_group,
    int64_t scale_stride_group,
    int64_t scale_stride_k
) {
    constexpr int kTokensPerCta = 8;
    __shared__ uint4 smO[2][32][16];
    __shared__ uint4 smZ[16][16];
    __shared__ uint4 smRQ[16][8];
    __shared__ uint4 smU[16][4];
    __shared__ uint4 smV[32][2];
    __shared__ int32_t smScale[32][9];
    __shared__ float smRS[4][16];
    __shared__ float smCosSin[64];
    __shared__ float smHalfAmax[2][32];

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int64_t base_tok = static_cast<int64_t>(blockIdx.x) * kTokensPerCta;
    const int aligned_cnt = static_cast<int>(
        (base_tok < aligned_tokens)
            ? ((aligned_tokens - base_tok < kTokensPerCta) ? (aligned_tokens - base_tok) : kTokensPerCta)
            : 0
    );
    if (aligned_cnt <= 0) {
        return;
    }
    const int valid_cnt = static_cast<int>(
        (base_tok < num_tokens)
            ? ((num_tokens - base_tok < kTokensPerCta) ? (num_tokens - base_tok) : kTokensPerCta)
            : 0
    );

    if (tx < 64) {
        const int r = tx >> 2;
        const int c = tx & 3;
        smU[r][c ^ ((r >> 1) & 3)] = reinterpret_cast<const uint4*>(u_ptr)[tx];
    } else {
        const int idx = tx - 64;
        const int h = idx >> 1;
        const int c = idx & 1;
        smV[h][c ^ ((h >> 2) & 1)] = reinterpret_cast<const uint4*>(v_ptr)[idx];
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tx + i * 128;
        smScale[idx >> 3][idx & 7] = 0;
    }

    auto stage_o_chunk = [&](int buf, int64_t tok, int w) {
        const int col_base = w * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tx + i * 128;
            const int h = idx >> 4;
            const int c_v8 = idx & 15;
            const __nv_bfloat16* gsrc =
                o_ptr + tok * o_stride_tok + static_cast<int64_t>(h) * o_stride_head + col_base + c_v8 * 8;
            cp_async_16b(
                static_cast<uint32_t>(__cvta_generic_to_shared(&smO[buf][h][c_v8 ^ (h & 7)])),
                gsrc
            );
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int total_steps = valid_cnt * 4;
    if (total_steps > 0) {
        stage_o_chunk(0, base_tok, 0);
    } else {
        __syncthreads();
    }

    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int a_r = lane & 15;
    const int a_c_lane = lane >> 4;

    #pragma unroll 1
    for (int step = 0; step < total_steps; ++step) {
        const int buf = step & 1;
        const int dt = step >> 2;
        const int w = step & 3;
        const int64_t tok = base_tok + dt;

        if (step + 1 < total_steps) {
            // Wait for buf (leaving nothing pending yet), then issue next step's cp.async!
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }

        if (w == 0) {
            if (tx < 16) {
                const uint4 sc_v = ld_sys_v4_u32(recv_sc_ptr + tok * 64 + tx * 4);
                reinterpret_cast<uint4*>(&smRS[0][0])[tx] = sc_v;
            } else if (tx >= 64) {
                const int cs_idx = tx - 64;
                const int64_t pos = static_cast<int64_t>(positions_ptr[tok]);
                smCosSin[cs_idx] = load_float_scalar<CosT>(cos_sin_ptr + pos * cs_stride_pos + cs_idx);
            }
        }

        {
            const int r_q = tx >> 3;
            const int c_q = tx & 7;
            smRQ[r_q][c_q] = ld_sys_v4_u32(
                recv_q_ptr + (tok * 16 + r_q) * 512 + w * 128 + c_q * 16
            );
        }

        if (step + 1 < total_steps) {
            stage_o_chunk(buf ^ 1, base_tok + ((step + 1) >> 2), (step + 1) & 3);
        }
        __syncthreads();

        // Phase A: U^T [16, 32] @ O [32, 128] -> Z [16, 128] BF16 (4 n8 tiles/warp = 32 cols/warp).
        {
            float z00 = 0.0f, z01 = 0.0f, z02 = 0.0f, z03 = 0.0f;
            float z10 = 0.0f, z11 = 0.0f, z12 = 0.0f, z13 = 0.0f;
            float z20 = 0.0f, z21 = 0.0f, z22 = 0.0f, z23 = 0.0f;
            float z30 = 0.0f, z31 = 0.0f, z32 = 0.0f, z33 = 0.0f;

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t ua0, ua1, ua2, ua3;
                const int u_col = kh * 2 + a_c_lane;
                ldmatrix_x4_b16(
                    ua0, ua1, ua2, ua3,
                    static_cast<uint32_t>(__cvta_generic_to_shared(&smU[a_r][u_col ^ ((a_r >> 1) & 3)]))
                );
                const int h_row = kh * 16 + a_r;
                uint32_t b0, b1;

                ldmatrix_x2_trans_b16(
                    b0, b1,
                    static_cast<uint32_t>(__cvta_generic_to_shared(&smO[buf][h_row][(warp_id * 4 + 0) ^ (h_row & 7)]))
                );
                mma_m16n8k16_bf16_f32(z00, z01, z02, z03, ua0, ua1, ua2, ua3, b0, b1);

                ldmatrix_x2_trans_b16(
                    b0, b1,
                    static_cast<uint32_t>(__cvta_generic_to_shared(&smO[buf][h_row][(warp_id * 4 + 1) ^ (h_row & 7)]))
                );
                mma_m16n8k16_bf16_f32(z10, z11, z12, z13, ua0, ua1, ua2, ua3, b0, b1);

                ldmatrix_x2_trans_b16(
                    b0, b1,
                    static_cast<uint32_t>(__cvta_generic_to_shared(&smO[buf][h_row][(warp_id * 4 + 2) ^ (h_row & 7)]))
                );
                mma_m16n8k16_bf16_f32(z20, z21, z22, z23, ua0, ua1, ua2, ua3, b0, b1);

                ldmatrix_x2_trans_b16(
                    b0, b1,
                    static_cast<uint32_t>(__cvta_generic_to_shared(&smO[buf][h_row][(warp_id * 4 + 3) ^ (h_row & 7)]))
                );
                mma_m16n8k16_bf16_f32(z30, z31, z32, z33, ua0, ua1, ua2, ua3, b0, b1);
            }

            const int r_lo = grp;
            const int r_hi = grp + 8;
            const float sc_lo = smRS[w][r_lo];
            const float sc_hi = smRS[w][r_hi];

            auto pack_z_pair = [&](int r_idx, int ni, float zl0, float zl1, float sc) {
                const int pair_col = warp_id * 16 + ni * 4 + tig;
                const uint16_t rq_u16 = reinterpret_cast<const uint16_t*>(smRQ[r_idx])[pair_col];
                const float rq0 = decode_e4m3_u8(static_cast<uint8_t>(rq_u16 & 0xffu));
                const float rq1 = decode_e4m3_u8(static_cast<uint8_t>(rq_u16 >> 8));
                const float v0 = __fmaf_rn(rq0, sc, bf16_round_to_f32(zl0));
                const float v1 = __fmaf_rn(rq1, sc, bf16_round_to_f32(zl1));
                reinterpret_cast<__nv_bfloat162*>(
                    &smZ[r_idx][(warp_id * 4 + ni) ^ (r_idx & 7)]
                )[tig] = __floats2bfloat162_rn(v0, v1);
            };

            pack_z_pair(r_lo, 0, z00, z01, sc_lo);
            pack_z_pair(r_hi, 0, z02, z03, sc_hi);
            pack_z_pair(r_lo, 1, z10, z11, sc_lo);
            pack_z_pair(r_hi, 1, z12, z13, sc_hi);
            pack_z_pair(r_lo, 2, z20, z21, sc_lo);
            pack_z_pair(r_hi, 2, z22, z23, sc_hi);
            pack_z_pair(r_lo, 3, z30, z31, sc_lo);
            pack_z_pair(r_hi, 3, z32, z33, sc_hi);
        }
        __syncthreads();

        // Phase B: O + V [32, 16] @ Z [16, 128] -> inv-RoPE -> 1x128 UE8M0 FP8 quant.
        const int hb = warp_id >> 1;
        const int cb = warp_id & 1;
        const int h_lo = hb * 16 + grp;
        const int h_hi = h_lo + 8;

        float y00, y01, y02, y03, y10, y11, y12, y13;
        float y20, y21, y22, y23, y30, y31, y32, y33;
        float y40, y41, y42, y43, y50, y51, y52, y53;
        float y60, y61, y62, y63, y70, y71, y72, y73;

        auto load_o_acc = [&](int ni, float& d0, float& d1, float& d2, float& d3) {
            const int v8 = cb * 8 + ni;
            const __nv_bfloat162 blo = reinterpret_cast<const __nv_bfloat162*>(
                &smO[buf][h_lo][v8 ^ (h_lo & 7)]
            )[tig];
            const __nv_bfloat162 bhi = reinterpret_cast<const __nv_bfloat162*>(
                &smO[buf][h_hi][v8 ^ (h_hi & 7)]
            )[tig];
            const float2 flo = __bfloat1622float2(blo);
            const float2 fhi = __bfloat1622float2(bhi);
            d0 = flo.x; d1 = flo.y; d2 = fhi.x; d3 = fhi.y;
        };
        load_o_acc(0, y00, y01, y02, y03);
        load_o_acc(1, y10, y11, y12, y13);
        load_o_acc(2, y20, y21, y22, y23);
        load_o_acc(3, y30, y31, y32, y33);
        load_o_acc(4, y40, y41, y42, y43);
        load_o_acc(5, y50, y51, y52, y53);
        load_o_acc(6, y60, y61, y62, y63);
        load_o_acc(7, y70, y71, y72, y73);

        {
            const int vh = hb * 16 + a_r;
            uint32_t va0, va1, va2, va3;
            ldmatrix_x4_b16(
                va0, va1, va2, va3,
                static_cast<uint32_t>(__cvta_generic_to_shared(&smV[vh][a_c_lane ^ ((vh >> 2) & 1)]))
            );
            auto vz_tile = [&](int ni, float& d0, float& d1, float& d2, float& d3) {
                uint32_t zb0, zb1;
                ldmatrix_x2_trans_b16(
                    zb0, zb1,
                    static_cast<uint32_t>(__cvta_generic_to_shared(&smZ[a_r][(cb * 8 + ni) ^ (a_r & 7)]))
                );
                mma_m16n8k16_bf16_f32(d0, d1, d2, d3, va0, va1, va2, va3, zb0, zb1);
            };
            vz_tile(0, y00, y01, y02, y03);
            vz_tile(1, y10, y11, y12, y13);
            vz_tile(2, y20, y21, y22, y23);
            vz_tile(3, y30, y31, y32, y33);
            vz_tile(4, y40, y41, y42, y43);
            vz_tile(5, y50, y51, y52, y53);
            vz_tile(6, y60, y61, y62, y63);
            vz_tile(7, y70, y71, y72, y73);
        }

        if (w == 3 && cb == 1) {
            auto apply_inv_rope = [&](int ni, float& d0, float& d1, float& d2, float& d3) {
                const int rp = ni * 4 + tig;
                const float cv = smCosSin[rp];
                const float sv = smCosSin[32 + rp];
                const float ne0 = __fmaf_rn(d0, cv, __fmul_rn(d1, sv));
                const float no0 = __fmaf_rn(d1, cv, -__fmul_rn(d0, sv));
                const float ne1 = __fmaf_rn(d2, cv, __fmul_rn(d3, sv));
                const float no1 = __fmaf_rn(d3, cv, -__fmul_rn(d2, sv));
                d0 = ne0; d1 = no0; d2 = ne1; d3 = no1;
            };
            apply_inv_rope(0, y00, y01, y02, y03);
            apply_inv_rope(1, y10, y11, y12, y13);
            apply_inv_rope(2, y20, y21, y22, y23);
            apply_inv_rope(3, y30, y31, y32, y33);
            apply_inv_rope(4, y40, y41, y42, y43);
            apply_inv_rope(5, y50, y51, y52, y53);
            apply_inv_rope(6, y60, y61, y62, y63);
            apply_inv_rope(7, y70, y71, y72, y73);
        }

        float am_lo = fmaxf(
            fmaxf(
                fmaxf(fmaxf(fabsf(y00), fabsf(y01)), fmaxf(fabsf(y10), fabsf(y11))),
                fmaxf(fmaxf(fabsf(y20), fabsf(y21)), fmaxf(fabsf(y30), fabsf(y31)))
            ),
            fmaxf(
                fmaxf(fmaxf(fabsf(y40), fabsf(y41)), fmaxf(fabsf(y50), fabsf(y51))),
                fmaxf(fmaxf(fabsf(y60), fabsf(y61)), fmaxf(fabsf(y70), fabsf(y71)))
            )
        );
        float am_hi = fmaxf(
            fmaxf(
                fmaxf(fmaxf(fabsf(y02), fabsf(y03)), fmaxf(fabsf(y12), fabsf(y13))),
                fmaxf(fmaxf(fabsf(y22), fabsf(y23)), fmaxf(fabsf(y32), fabsf(y33)))
            ),
            fmaxf(
                fmaxf(fmaxf(fabsf(y42), fabsf(y43)), fmaxf(fabsf(y52), fabsf(y53))),
                fmaxf(fmaxf(fabsf(y62), fabsf(y63)), fmaxf(fabsf(y72), fabsf(y73)))
            )
        );
        am_lo = fmaxf(am_lo, __shfl_xor_sync(0xffffffffu, am_lo, 2));
        am_lo = fmaxf(am_lo, __shfl_xor_sync(0xffffffffu, am_lo, 1));
        am_hi = fmaxf(am_hi, __shfl_xor_sync(0xffffffffu, am_hi, 2));
        am_hi = fmaxf(am_hi, __shfl_xor_sync(0xffffffffu, am_hi, 1));
        if (tig == 0) {
            smHalfAmax[cb][h_lo] = am_lo;
            smHalfAmax[cb][h_hi] = am_hi;
        }
        __syncthreads();

        const uint32_t exp_lo = compute_mxfp8_ue8m0(
            fmaxf(smHalfAmax[0][h_lo], smHalfAmax[1][h_lo]), 1e-10f
        );
        const uint32_t exp_hi = compute_mxfp8_ue8m0(
            fmaxf(smHalfAmax[0][h_hi], smHalfAmax[1][h_hi]), 1e-10f
        );
        const float inv_lo = ue8m0_inv_scale(exp_lo);
        const float inv_hi = ue8m0_inv_scale(exp_hi);

        if (cb == 0 && tig == 0) {
            const int shift = w * 8;
            smScale[h_lo][dt] |= static_cast<int32_t>((exp_lo & 0xffu) << shift);
            smScale[h_hi][dt] |= static_cast<int32_t>((exp_hi & 0xffu) << shift);
        }

        auto stage_q_pair = [&](int ni, float d0, float d1, float d2, float d3) {
            const int pair_off = cb * 32 + ni * 4 + tig;
            const uint16_t qlo = static_cast<uint16_t>(cvt_f32_to_e4m3_u8(__fmul_rn(d0, inv_lo))) |
                                 (static_cast<uint16_t>(cvt_f32_to_e4m3_u8(__fmul_rn(d1, inv_lo))) << 8);
            const uint16_t qhi = static_cast<uint16_t>(cvt_f32_to_e4m3_u8(__fmul_rn(d2, inv_hi))) |
                                 (static_cast<uint16_t>(cvt_f32_to_e4m3_u8(__fmul_rn(d3, inv_hi))) << 8);
            reinterpret_cast<uint16_t*>(&smO[buf][h_lo][0])[pair_off] = qlo;
            reinterpret_cast<uint16_t*>(&smO[buf][h_hi][0])[pair_off] = qhi;
        };
        stage_q_pair(0, y00, y01, y02, y03);
        stage_q_pair(1, y10, y11, y12, y13);
        stage_q_pair(2, y20, y21, y22, y23);
        stage_q_pair(3, y30, y31, y32, y33);
        stage_q_pair(4, y40, y41, y42, y43);
        stage_q_pair(5, y50, y51, y52, y53);
        stage_q_pair(6, y60, y61, y62, y63);
        stage_q_pair(7, y70, y71, y72, y73);
        __syncthreads();

        #pragma unroll
        for (int si = 0; si < 2; ++si) {
            const int idx = tx + si * 128;
            const int h = idx >> 3;
            const int c16 = idx & 7;
            const int grp_h = h >> 3;
            const int hig = h & 7;
            uint8_t* dst = out_ptr + static_cast<int64_t>(grp_h) * out_stride_group +
                           tok * 4096 + hig * 512 + w * 128 + c16 * 16;
            __stcs(reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(&smO[buf][h][0])[c16]);
        }
        if (step + 1 < total_steps) {
            __syncthreads();
        }
    }

    __syncthreads();
    #pragma unroll
    for (int si = 0; si < 2; ++si) {
        const int h = (tx >> 3) + si * 16;
        const int dt = tx & 7;
        if (dt < aligned_cnt) {
            const int grp_h = h >> 3;
            const int hig = h & 7;
            scale_i32_ptr[
                static_cast<int64_t>(grp_h) * scale_stride_group +
                static_cast<int64_t>(hig) * scale_stride_k +
                base_tok + dt
            ] = smScale[h][dt];
        }
    }
}

// Op 19: 2D [M, H] or 3D [G, M, N] BF16 x * sigmoid(gate) -> 1x128 UE8M0 FP8 +
// 8-row coalesced col-major int32 TMA scales (`4 CTAs/SM`, STACK = 0, LOCAL = 0).
__global__ void __launch_bounds__(128, 4) sigmoid_mul_fp8_quant_deepgemm_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    uint8_t* __restrict__ out_ptr,
    int32_t* __restrict__ scale_ptr,
    int64_t num_rows,
    int64_t hidden,
    int64_t x_stride_g,
    int64_t x_stride_m,
    int64_t gate_stride_m,
    int64_t scale_stride_k,
    int packs_per_group
) {
    __shared__ alignas(4) uint8_t s_exp[8][4];

    const int tx = static_cast<int>(threadIdx.x);
    const int row_half = tx >> 6;        // 0..1 (64 threads per 512-col row!)
    const int tid64 = tx & 63;           // 0..63 -> 8 cols/thread = 512 cols
    const int q_sub = tid64 >> 4;        // 0..3 (128-col quant group)
    const int lane16 = tid64 & 15;       // 0..15 (half-warp)
    const int pid_pack = static_cast<int>(blockIdx.x);
    const int64_t row_base = static_cast<int64_t>(blockIdx.y) * 8;

    const int64_t g_idx = pid_pack / packs_per_group;
    const int64_t local_col = static_cast<int64_t>(pid_pack % packs_per_group) * 512 + tid64 * 8;
    const int64_t global_col = static_cast<int64_t>(pid_pack) * 512 + tid64 * 8;

    auto eval_sm = [](float xv, float gv) {
        const float s = bf16_round_to_f32(exact_sigmoid(gv));
        return bf16_round_to_f32(__fmul_rn(xv, s));
    };

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r_loc = step * 2 + row_half;
        const int64_t row = row_base + r_loc;
        if (row < num_rows) {
            float x0, x1, x2, x3, x4, x5, x6, x7;
            float g0, g1, g2, g3, g4, g5, g6, g7;
            load8_bf16_as_f32(x_ptr + g_idx * x_stride_g + row * x_stride_m + local_col,
                              x0, x1, x2, x3, x4, x5, x6, x7);
            load8_bf16_as_f32(gate_ptr + row * gate_stride_m + global_col,
                              g0, g1, g2, g3, g4, g5, g6, g7);

            const float y0 = eval_sm(x0, g0);
            const float y1 = eval_sm(x1, g1);
            const float y2 = eval_sm(x2, g2);
            const float y3 = eval_sm(x3, g3);
            const float y4 = eval_sm(x4, g4);
            const float y5 = eval_sm(x5, g5);
            const float y6 = eval_sm(x6, g6);
            const float y7 = eval_sm(x7, g7);

            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)))
            );
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

            const uint32_t ue8m0 = compute_mxfp8_ue8m0(amax, 1e-10f);
            const float inv_s = ue8m0_inv_scale(ue8m0);

            const uint32_t lo = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y0, inv_s))) |
                                (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y1, inv_s))) << 8) |
                                (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y2, inv_s))) << 16) |
                                (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y3, inv_s))) << 24);
            const uint32_t hi = static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y4, inv_s))) |
                                (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y5, inv_s))) << 8) |
                                (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y6, inv_s))) << 16) |
                                (static_cast<uint32_t>(cvt_f32_to_e4m3_u8(__fmul_rn(y7, inv_s))) << 24);
            *reinterpret_cast<uint2*>(out_ptr + row * hidden + global_col) = make_uint2(lo, hi);

            if (lane16 == 0) {
                s_exp[r_loc][q_sub] = static_cast<uint8_t>(ue8m0);
            }
        }
    }
    __syncthreads();

    if (tx < 8 && (row_base + tx) < num_rows) {
        scale_ptr[static_cast<int64_t>(pid_pack) * scale_stride_k + row_base + tx] =
            *reinterpret_cast<const int32_t*>(s_exp[tx]);
    }
}

// Op 20: 16-row DirectMesh system-scope v4.u32 unpack + 16-row coalesced col-major
// scale transpose (`4 CTAs/SM`, STACK = 0, LOCAL = 0).
template <bool kHasExtra>
__global__ void __launch_bounds__(256, 4) sp_unpack_peer_fp8_dbo_kernel(
    const uint8_t* __restrict__ recv_ptr,
    uint8_t* __restrict__ q_ptr,
    int32_t* __restrict__ s_ptr,
    uint8_t* __restrict__ e_ptr,
    int64_t peer_rows,
    int64_t s_stride_col,
    int64_t e_row_offset,
    int q_w,
    int s_w,
    int e_w,
    int in_w
) {
    __shared__ int32_t smSc[64][17];

    const int tx = static_cast<int>(threadIdx.x);
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 16;
    const int valid_rows = static_cast<int>(
        (row_base < peer_rows)
            ? ((peer_rows - row_base < 16) ? (peer_rows - row_base) : 16)
            : 0
    );
    if (valid_rows <= 0) {
        return;
    }

    const int q_packs = q_w >> 2;
    const int64_t in_row_bytes = static_cast<int64_t>(in_w) * 4;
    const int64_t q_row_bytes = static_cast<int64_t>(q_w) * 4;

    int r_loc = 0;
    for (; r_loc + 3 < valid_rows; r_loc += 4) {
        const int64_t row = row_base + r_loc;
        const uint8_t* s0 = recv_ptr + (row + 0) * in_row_bytes;
        const uint8_t* s1 = recv_ptr + (row + 1) * in_row_bytes;
        const uint8_t* s2 = recv_ptr + (row + 2) * in_row_bytes;
        const uint8_t* s3 = recv_ptr + (row + 3) * in_row_bytes;
        uint8_t* d0 = q_ptr + (row + 0) * q_row_bytes;
        uint8_t* d1 = q_ptr + (row + 1) * q_row_bytes;
        uint8_t* d2 = q_ptr + (row + 2) * q_row_bytes;
        uint8_t* d3 = q_ptr + (row + 3) * q_row_bytes;
        for (int p = tx; p < q_packs; p += 256) {
            const uint4 v0 = ld_sys_v4_u32(s0 + p * 16);
            const uint4 v1 = ld_sys_v4_u32(s1 + p * 16);
            const uint4 v2 = ld_sys_v4_u32(s2 + p * 16);
            const uint4 v3 = ld_sys_v4_u32(s3 + p * 16);
            *reinterpret_cast<uint4*>(d0 + p * 16) = v0;
            *reinterpret_cast<uint4*>(d1 + p * 16) = v1;
            *reinterpret_cast<uint4*>(d2 + p * 16) = v2;
            *reinterpret_cast<uint4*>(d3 + p * 16) = v3;
        }
    }
    for (; r_loc < valid_rows; ++r_loc) {
        const int64_t row = row_base + r_loc;
        const uint8_t* src_row = recv_ptr + row * in_row_bytes;
        uint8_t* dst_q = q_ptr + row * q_row_bytes;
        for (int p = tx; p < q_packs; p += 256) {
            *reinterpret_cast<uint4*>(dst_q + p * 16) = ld_sys_v4_u32(src_row + p * 16);
        }
    }

    const int r_lane = tx & 15;
    const int c_grp = tx >> 4;  // 0..15
    for (int c_base = 0; c_base < s_w; c_base += 64) {
        const int chunk_cols = (s_w - c_base < 64) ? (s_w - c_base) : 64;
        for (int c = c_grp; c < chunk_cols; c += 16) {
            if (r_lane < valid_rows) {
                const uint8_t* s_src =
                    recv_ptr + (row_base + r_lane) * in_row_bytes + (q_w + c_base + c) * 4;
                smSc[c][r_lane] = static_cast<int32_t>(ld_sys_u32(s_src));
            }
        }
        __syncthreads();
        for (int c = c_grp; c < chunk_cols; c += 16) {
            if (r_lane < valid_rows) {
                s_ptr[static_cast<int64_t>(c_base + c) * s_stride_col + row_base + r_lane] =
                    smSc[c][r_lane];
            }
        }
        if (c_base + 64 < s_w) {
            __syncthreads();
        }
    }

    if constexpr (kHasExtra) {
        const int64_t e_off_bytes = static_cast<int64_t>(q_w + s_w) * 4;
        const int64_t e_row_bytes = static_cast<int64_t>(e_w) * 4;
        if (((q_w + s_w) & 3) == 0 && (e_w & 3) == 0) {
            const int e_packs = e_w >> 2;
            int er = 0;
            for (; er + 3 < valid_rows; er += 4) {
                const int64_t row = row_base + er;
                const uint8_t* s0 = recv_ptr + (row + 0) * in_row_bytes + e_off_bytes;
                const uint8_t* s1 = recv_ptr + (row + 1) * in_row_bytes + e_off_bytes;
                const uint8_t* s2 = recv_ptr + (row + 2) * in_row_bytes + e_off_bytes;
                const uint8_t* s3 = recv_ptr + (row + 3) * in_row_bytes + e_off_bytes;
                uint8_t* d0 = e_ptr + (row + e_row_offset + 0) * e_row_bytes;
                uint8_t* d1 = e_ptr + (row + e_row_offset + 1) * e_row_bytes;
                uint8_t* d2 = e_ptr + (row + e_row_offset + 2) * e_row_bytes;
                uint8_t* d3 = e_ptr + (row + e_row_offset + 3) * e_row_bytes;
                for (int p = tx; p < e_packs; p += 256) {
                    const uint4 v0 = ld_sys_v4_u32(s0 + p * 16);
                    const uint4 v1 = ld_sys_v4_u32(s1 + p * 16);
                    const uint4 v2 = ld_sys_v4_u32(s2 + p * 16);
                    const uint4 v3 = ld_sys_v4_u32(s3 + p * 16);
                    __stcs(reinterpret_cast<uint4*>(d0 + p * 16), v0);
                    __stcs(reinterpret_cast<uint4*>(d1 + p * 16), v1);
                    __stcs(reinterpret_cast<uint4*>(d2 + p * 16), v2);
                    __stcs(reinterpret_cast<uint4*>(d3 + p * 16), v3);
                }
            }
            for (; er < valid_rows; ++er) {
                const int64_t row = row_base + er;
                const uint8_t* src_e = recv_ptr + row * in_row_bytes + e_off_bytes;
                uint8_t* dst_e = e_ptr + (row + e_row_offset) * e_row_bytes;
                for (int p = tx; p < e_packs; p += 256) {
                    __stcs(reinterpret_cast<uint4*>(dst_e + p * 16), ld_sys_v4_u32(src_e + p * 16));
                }
            }
        } else {
            for (int r_loc = 0; r_loc < valid_rows; ++r_loc) {
                const int64_t row = row_base + r_loc;
                const uint8_t* src_e = recv_ptr + row * in_row_bytes + e_off_bytes;
                uint32_t* dst_e32 = reinterpret_cast<uint32_t*>(
                    e_ptr + (row + e_row_offset) * e_row_bytes
                );
                for (int w_i = tx; w_i < e_w; w_i += 256) {
                    dst_e32[w_i] = ld_sys_u32(src_e + w_i * 4);
                }
            }
        }
    }
}

// Op 21: 2-CTA/SM (47,624 B = 46.51 KiB static SMEM, <=128 regs, STACK=0, LOCAL=0)
// single-gather (`grid=(rows)`) BI=32 BF16 m16n8k16 DSA sparse MLA prefill kernel.
__device__ __forceinline__ uint4 dequant_fp8x8_to_bf16_u4(uint2 fp8_8, float scale) {
    uint4 out_v;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&fp8_8);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2_raw hr2 = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(p16[i]), __NV_E4M3
        );
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr2));
        op[i] = __floats2bfloat162_rn(__fmul_rn(f2.x, scale), __fmul_rn(f2.y, scale));
    }
    return out_v;
}

#define ERNIE55_DSA_16_TILES(OP) \
    OP(0); OP(1); OP(2); OP(3); OP(4); OP(5); OP(6); OP(7); \
    OP(8); OP(9); OP(10); OP(11); OP(12); OP(13); OP(14); OP(15)

#define ERNIE55_DSA_9_QTILES(OP) \
    OP(0); OP(1); OP(2); OP(3); OP(4); OP(5); OP(6); OP(7); OP(8)

struct DsaQSharedSmem {
    uint4 smQ[32][72];       // 36,864 B ([32 heads, 576 dims] BF16, swizzled v8 ^ (h & 7))
    uint4 smK_nope[32][64];  // 32,768 B ([32 keys, 512 dims] BF16, swizzled v8 ^ (k & 7))
    uint4 smK_rope[32][8];   //  4,096 B ([32 keys, 64 dims] BF16, swizzled v8 ^ (k & 7))
    uint4 smStaged[32][41];  // 20,992 B (full 32 KV records x 656 B double-buffered!)
    uint4 smP[32][4];        //  2,048 B ([32 heads, 32 keys] BF16, swizzled v8 ^ ((h >> 1) & 3))
    float smMax[32][4];      //    512 B
    float smSum[32][4];      //    512 B
    int32_t smSlotsCur[32];  //    128 B
    int32_t smSlotsNxt[32];  //    128 B
    uint32_t smFlags[2];     //      8 B
};  // Total = 98,056 B (95.76 KiB <= 99.0 KiB SM121 dynamic SMEM!)

// Variant 21-A: Zero-spill Q_shared + full 32-key cp.async double-buffered kernel
// (0 Q reloads, 0 K-split reduction, 4 barriers/32 keys, REG ~ 88, STACK = 0, LOCAL = 0).
__global__ void __launch_bounds__(256, 1) dsa_sparse_mla_extend_bf16_qshared_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,       // [rows, 32, 576]
    const uint8_t* __restrict__ kv_ptr,            // [num_pages, >= 64 * 656]
    const int32_t* __restrict__ indices_ptr,       // [rows, capacity]
    const float* __restrict__ sinks_ptr,           // [32]
    __nv_bfloat16* __restrict__ out_h_major_ptr,   // [32, rows, 512]
    int64_t rows,
    int64_t num_pages,
    int64_t page_stride_bytes,
    int64_t q_stride_row,
    int64_t q_stride_h,
    int64_t idx_stride_row,
    int capacity,
    float scale_log2
) {
    constexpr int kBI = 32;
    constexpr int kSegsPerRec = 41;
    constexpr int kFullCopies = kBI * kSegsPerRec;  // 1312
    constexpr float kLog2e = 1.4426950408889634f;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    DsaQSharedSmem& sm = *reinterpret_cast<DsaQSharedSmem*>(smem_raw);

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int m_warp = warp_id >> 2;  // 0..1 -> 16 heads
    const int n_warp = warp_id & 3;   // 0..3 -> 8 keys in QK^T, 128 dims in PV
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int a_r = lane & 15;
    const int a_c_lane = lane >> 4;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int h_lo = m_warp * 16 + grp;
    const int h_hi = h_lo + 8;

    float m_lo = __ldg(sinks_ptr + h_lo) * kLog2e;
    float m_hi = __ldg(sinks_ptr + h_hi) * kLog2e;
    float l_lo = 1.0f;
    float l_hi = 1.0f;

    float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
    float o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;
    float o3_0 = 0.0f, o3_1 = 0.0f, o3_2 = 0.0f, o3_3 = 0.0f;
    float o4_0 = 0.0f, o4_1 = 0.0f, o4_2 = 0.0f, o4_3 = 0.0f;
    float o5_0 = 0.0f, o5_1 = 0.0f, o5_2 = 0.0f, o5_3 = 0.0f;
    float o6_0 = 0.0f, o6_1 = 0.0f, o6_2 = 0.0f, o6_3 = 0.0f;
    float o7_0 = 0.0f, o7_1 = 0.0f, o7_2 = 0.0f, o7_3 = 0.0f;
    float o8_0 = 0.0f, o8_1 = 0.0f, o8_2 = 0.0f, o8_3 = 0.0f;
    float o9_0 = 0.0f, o9_1 = 0.0f, o9_2 = 0.0f, o9_3 = 0.0f;
    float o10_0 = 0.0f, o10_1 = 0.0f, o10_2 = 0.0f, o10_3 = 0.0f;
    float o11_0 = 0.0f, o11_1 = 0.0f, o11_2 = 0.0f, o11_3 = 0.0f;
    float o12_0 = 0.0f, o12_1 = 0.0f, o12_2 = 0.0f, o12_3 = 0.0f;
    float o13_0 = 0.0f, o13_1 = 0.0f, o13_2 = 0.0f, o13_3 = 0.0f;
    float o14_0 = 0.0f, o14_1 = 0.0f, o14_2 = 0.0f, o14_3 = 0.0f;
    float o15_0 = 0.0f, o15_1 = 0.0f, o15_2 = 0.0f, o15_3 = 0.0f;

    const int32_t* row_idx = indices_ptr + row * idx_stride_row;

    auto load_slots_nxt = [&](int base_idx) {
        if (warp_id == 0) {
            const int pos = base_idx + lane;
            const int32_t sl = (pos < capacity) ? row_idx[pos] : -1;
            sm.smSlotsNxt[lane] = sl;
            const uint32_t valid_mask = __ballot_sync(0xffffffffu, sl >= 0 && (sl >> 6) < num_pages);
            if (lane == 0) {
                sm.smFlags[0] = valid_mask;
            }
        }
    };

    auto stage_kv_full = [&](const int32_t* slots_arr) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int e = k * 256 + tx;
            if (e < kFullCopies) {
                const int ri = e / kSegsPerRec;
                const int si = e - ri * kSegsPerRec;
                const int32_t sl = slots_arr[ri];
                const uint32_t dst_s = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smStaged[ri][si]));
                if (sl >= 0 && (sl >> 6) < num_pages) {
                    const uint8_t* gsrc =
                        kv_ptr + static_cast<int64_t>(sl >> 6) * page_stride_bytes +
                        static_cast<int64_t>(sl & 63) * 656 + si * 16;
                    cp_async_16b_pred(dst_s, gsrc, 16);
                } else {
                    cp_async_16b_pred(dst_s, kv_ptr, 0);
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (capacity > 0 && row_idx[0] >= 0) {
        load_slots_nxt(0);
        __syncthreads();
        if (sm.smFlags[0] != 0u) {
            // Prefetch Chunk 0's 32 KV records while loading Q [32, 576] ONCE into smQ!
            stage_kv_full(sm.smSlotsNxt);

            const __nv_bfloat16* q_row = q_ptr + row * q_stride_row;
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                const int idx = tx + i * 256;  // 0..2303 (32 * 72 = 2304 uint4s!)
                const int h = idx / 72;
                const int v8 = idx - h * 72;
                const __nv_bfloat16* gq = q_row + static_cast<int64_t>(h) * q_stride_h + v8 * 8;
                uint4 qv;
                if ((reinterpret_cast<uintptr_t>(gq) & 15u) == 0u) {
                    qv = *reinterpret_cast<const uint4*>(gq);
                } else {
                    const uint2 lo2 = *reinterpret_cast<const uint2*>(gq);
                    const uint2 hi2 = *reinterpret_cast<const uint2*>(gq + 4);
                    qv = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
                }
                sm.smQ[h][v8 ^ (h & 7)] = qv;
            }

            const int num_chunks = (capacity + kBI - 1) / kBI;
            const int qh_r = m_warp * 16 + a_r;
            const int key_r_qkt = n_warp * 8 + (lane & 7);
            const int b_c_lane = (lane >> 3) & 1;

            #pragma unroll 1
            for (int chunk = 0; chunk < num_chunks; ++chunk) {
                const uint32_t cur_mask32 = sm.smFlags[0];
                if (cur_mask32 == 0u) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    break;
                }

                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();

                // Unpack all 32 KV records (2 halves of 16 records = 8 uint4s/thread) + load next slots!
                if (tx < 32) {
                    sm.smSlotsCur[tx] = sm.smSlotsNxt[tx];
                }
                const int next_base = (chunk + 1) * kBI;
                if (next_base < capacity && row_idx[next_base] >= 0) {
                    load_slots_nxt(next_base);
                } else if (tx == 0) {
                    sm.smFlags[0] = 0u;
                }

                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int key_row = half * 16 + (tx >> 4);
                    const int sub = tx & 15;
                    const bool valid = ((cur_mask32 >> key_row) & 1u) != 0u;
                    const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
                    if (valid) {
                        const float4 sc4 = *reinterpret_cast<const float4*>(&sm.smStaged[key_row][32]);
                        const uint2* fp8_base = reinterpret_cast<const uint2*>(&sm.smStaged[key_row][0]);
                        sm.smK_nope[key_row][(0 + sub) ^ (key_row & 7)]  = dequant_fp8x8_to_bf16_u4(fp8_base[0 + sub],  sc4.x);
                        sm.smK_nope[key_row][(16 + sub) ^ (key_row & 7)] = dequant_fp8x8_to_bf16_u4(fp8_base[16 + sub], sc4.y);
                        sm.smK_nope[key_row][(32 + sub) ^ (key_row & 7)] = dequant_fp8x8_to_bf16_u4(fp8_base[32 + sub], sc4.z);
                        sm.smK_nope[key_row][(48 + sub) ^ (key_row & 7)] = dequant_fp8x8_to_bf16_u4(fp8_base[48 + sub], sc4.w);
                        if (sub < 8) {
                            sm.smK_rope[key_row][sub ^ (key_row & 7)] = sm.smStaged[key_row][33 + sub];
                        }
                    } else {
                        sm.smK_nope[key_row][(0 + sub) ^ (key_row & 7)]  = zero_v;
                        sm.smK_nope[key_row][(16 + sub) ^ (key_row & 7)] = zero_v;
                        sm.smK_nope[key_row][(32 + sub) ^ (key_row & 7)] = zero_v;
                        sm.smK_nope[key_row][(48 + sub) ^ (key_row & 7)] = zero_v;
                        if (sub < 8) {
                            sm.smK_rope[key_row][sub ^ (key_row & 7)] = zero_v;
                        }
                    }
                }
                __syncthreads();

                // Kick off next chunk's full 32-record cp.async BEFORE Q@K^T + Softmax + P@V!
                if (sm.smFlags[0] != 0u) {
                    stage_kv_full(sm.smSlotsNxt);
                }

                float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
                #pragma unroll 4
                for (int ks = 0; ks < 32; ++ks) {
                    uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
                    ldmatrix_x4_b16(
                        qa0, qa1, qa2, qa3,
                        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smQ[qh_r][(ks * 2 + a_c_lane) ^ (qh_r & 7)]))
                    );
                    ldmatrix_x2_b16(
                        kb0, kb1,
                        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smK_nope[key_r_qkt][(ks * 2 + b_c_lane) ^ (key_r_qkt & 7)]))
                    );
                    mma_m16n8k16_bf16_f32(sc0, sc1, sc2, sc3, qa0, qa1, qa2, qa3, kb0, kb1);
                }
                #pragma unroll
                for (int kr = 0; kr < 4; ++kr) {
                    uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
                    ldmatrix_x4_b16(
                        qa0, qa1, qa2, qa3,
                        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smQ[qh_r][(64 + kr * 2 + a_c_lane) ^ (qh_r & 7)]))
                    );
                    ldmatrix_x2_b16(
                        kb0, kb1,
                        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smK_rope[key_r_qkt][(kr * 2 + b_c_lane) ^ (key_r_qkt & 7)]))
                    );
                    mma_m16n8k16_bf16_f32(sc0, sc1, sc2, sc3, qa0, qa1, qa2, qa3, kb0, kb1);
                }

                const int k0 = n_warp * 8 + tig * 2;
                const int k1 = k0 + 1;
                const bool v0 = ((cur_mask32 >> k0) & 1u) != 0u;
                const bool v1 = ((cur_mask32 >> k1) & 1u) != 0u;
                sc0 = v0 ? (sc0 * scale_log2) : -INFINITY;
                sc1 = v1 ? (sc1 * scale_log2) : -INFINITY;
                sc2 = v0 ? (sc2 * scale_log2) : -INFINITY;
                sc3 = v1 ? (sc3 * scale_log2) : -INFINITY;

                float wmax_lo = fmaxf(sc0, sc1);
                float wmax_hi = fmaxf(sc2, sc3);
                wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 2));
                wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 1));
                wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 2));
                wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 1));
                if (tig == 0) {
                    sm.smMax[h_lo][n_warp] = wmax_lo;
                    sm.smMax[h_hi][n_warp] = wmax_hi;
                }
                __syncthreads();

                const float cm_lo = fmaxf(
                    fmaxf(sm.smMax[h_lo][0], sm.smMax[h_lo][1]),
                    fmaxf(sm.smMax[h_lo][2], sm.smMax[h_lo][3])
                );
                const float cm_hi = fmaxf(
                    fmaxf(sm.smMax[h_hi][0], sm.smMax[h_hi][1]),
                    fmaxf(sm.smMax[h_hi][2], sm.smMax[h_hi][3])
                );
                const float m_new_lo = fmaxf(m_lo, cm_lo);
                const float m_new_hi = fmaxf(m_hi, cm_hi);
                const float alpha_lo = exp2f(m_lo - m_new_lo);
                const float alpha_hi = exp2f(m_hi - m_new_hi);
                m_lo = m_new_lo;
                m_hi = m_new_hi;

                const float p0 = v0 ? exp2f(sc0 - m_lo) : 0.0f;
                const float p1 = v1 ? exp2f(sc1 - m_lo) : 0.0f;
                const float p2 = v0 ? exp2f(sc2 - m_hi) : 0.0f;
                const float p3 = v1 ? exp2f(sc3 - m_hi) : 0.0f;

                reinterpret_cast<__nv_bfloat162*>(
                    &sm.smP[h_lo][n_warp ^ ((h_lo >> 1) & 3)]
                )[tig] = __floats2bfloat162_rn(p0, p1);
                reinterpret_cast<__nv_bfloat162*>(
                    &sm.smP[h_hi][n_warp ^ ((h_hi >> 1) & 3)]
                )[tig] = __floats2bfloat162_rn(p2, p3);

                float wsum_lo = p0 + p1;
                float wsum_hi = p2 + p3;
                wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 2);
                wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 1);
                wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 2);
                wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 1);
                if (tig == 0) {
                    sm.smSum[h_lo][n_warp] = wsum_lo;
                    sm.smSum[h_hi][n_warp] = wsum_hi;
                }

                #define ERNIE55_RESCALE_QA(NI) \
                    o##NI##_0 *= alpha_lo; o##NI##_1 *= alpha_lo; \
                    o##NI##_2 *= alpha_hi; o##NI##_3 *= alpha_hi
                ERNIE55_DSA_16_TILES(ERNIE55_RESCALE_QA);
                #undef ERNIE55_RESCALE_QA

                __syncthreads();

                l_lo = l_lo * alpha_lo + ((sm.smSum[h_lo][0] + sm.smSum[h_lo][1]) + (sm.smSum[h_lo][2] + sm.smSum[h_lo][3]));
                l_hi = l_hi * alpha_hi + ((sm.smSum[h_hi][0] + sm.smSum[h_hi][1]) + (sm.smSum[h_hi][2] + sm.smSum[h_hi][3]));

                const int k_steps_pv = ((cur_mask32 >> 16) != 0u) ? 2 : 1;
                for (int ki = 0; ki < k_steps_pv; ++ki) {
                    uint32_t pa0, pa1, pa2, pa3;
                    ldmatrix_x4_b16(
                        pa0, pa1, pa2, pa3,
                        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smP[qh_r][(ki * 2 + a_c_lane) ^ ((qh_r >> 1) & 3)]))
                    );
                    const int kn_row = ki * 16 + a_r;
                    #define ERNIE55_PV_MMA_QA(NI) \
                        do { \
                            uint32_t kb0, kb1; \
                            ldmatrix_x2_trans_b16( \
                                kb0, kb1, \
                                static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smK_nope[kn_row][(n_warp * 16 + (NI)) ^ (kn_row & 7)])) \
                            ); \
                            mma_m16n8k16_bf16_f32( \
                                o##NI##_0, o##NI##_1, o##NI##_2, o##NI##_3, \
                                pa0, pa1, pa2, pa3, kb0, kb1 \
                            ); \
                        } while (0)
                    ERNIE55_DSA_16_TILES(ERNIE55_PV_MMA_QA);
                    #undef ERNIE55_PV_MMA_QA
                }
            }
        }
    }

    __syncthreads();
    const float inv_l_lo = 1.0f / l_lo;
    const float inv_l_hi = 1.0f / l_hi;
    #define ERNIE55_STAGE_OUT_QA(NI) \
        reinterpret_cast<__nv_bfloat162*>(&sm.smK_nope[h_lo][n_warp * 16 + (NI)])[tig] = \
            __floats2bfloat162_rn(o##NI##_0 * inv_l_lo, o##NI##_1 * inv_l_lo); \
        reinterpret_cast<__nv_bfloat162*>(&sm.smK_nope[h_hi][n_warp * 16 + (NI)])[tig] = \
            __floats2bfloat162_rn(o##NI##_2 * inv_l_hi, o##NI##_3 * inv_l_hi)
    ERNIE55_DSA_16_TILES(ERNIE55_STAGE_OUT_QA);
    #undef ERNIE55_STAGE_OUT_QA
    __syncthreads();

    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const int h = warp_id * 4 + hi;
        __nv_bfloat16* dst_row = out_h_major_ptr + (static_cast<int64_t>(h) * rows + row) * 512;
        __stcs(reinterpret_cast<uint4*>(dst_row) + lane, sm.smK_nope[h][lane]);
        __stcs(reinterpret_cast<uint4*>(dst_row) + 32 + lane, sm.smK_nope[h][32 + lane]);
    }
}

// Variant 21-B: 2-CTA/SM (48,136 B static SMEM, <=128 regs, STACK=0, LOCAL=0)
// with 4-way K-sharded register-resident Q (36 regs/thread = 0 Q reloads, 0 Q SMEM!).
__global__ void __launch_bounds__(256, 2) dsa_sparse_mla_extend_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,       // [rows, 32, 576]
    const uint8_t* __restrict__ kv_ptr,            // [num_pages, >= 64 * 656]
    const int32_t* __restrict__ indices_ptr,       // [rows, capacity]
    const float* __restrict__ sinks_ptr,           // [32]
    __nv_bfloat16* __restrict__ out_h_major_ptr,   // [32, rows, 512]
    int64_t rows,
    int64_t num_pages,
    int64_t page_stride_bytes,
    int64_t q_stride_row,
    int64_t q_stride_h,
    int64_t idx_stride_row,
    int capacity,
    float scale_log2
) {
    constexpr int kBI = 32;
    constexpr int kHalfBI = 16;
    constexpr int kSegsPerRec = 41;
    constexpr int kHalfCopies = kHalfBI * kSegsPerRec;
    constexpr float kLog2e = 1.4426950408889634f;

    __shared__ uint4 smK_nope[32][64];          // 32,768 B
    __shared__ uint4 smK_rope[16][8];           //  2,048 B (reused per 16-key half)
    __shared__ alignas(16) uint8_t smAux[2560]; //  2,560 B (2048 B reduction/smP + 512 B stats)
    __shared__ uint4 smStaged[16][41];          // 10,496 B
    __shared__ int32_t smSlotsNxt[32];          //    128 B
    __shared__ uint32_t smFlags[1];             //      4 B -> total + 1024 B = 49,040 B <= 49,152 B!

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int m_warp = warp_id >> 2;   // 0..1 -> 16 heads
    const int n_warp = warp_id & 3;    // 0..3 -> 9 k16 Q-tiles in QK^T, 128 dims in PV
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int a_r = lane & 15;
    const int a_c_lane = lane >> 4;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int h_lo = m_warp * 16 + grp;
    const int h_hi = h_lo + 8;

    float m_lo = __ldg(sinks_ptr + h_lo) * kLog2e;
    float m_hi = __ldg(sinks_ptr + h_hi) * kLog2e;
    float l_lo = 1.0f;
    float l_hi = 1.0f;

    float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
    float o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;
    float o3_0 = 0.0f, o3_1 = 0.0f, o3_2 = 0.0f, o3_3 = 0.0f;
    float o4_0 = 0.0f, o4_1 = 0.0f, o4_2 = 0.0f, o4_3 = 0.0f;
    float o5_0 = 0.0f, o5_1 = 0.0f, o5_2 = 0.0f, o5_3 = 0.0f;
    float o6_0 = 0.0f, o6_1 = 0.0f, o6_2 = 0.0f, o6_3 = 0.0f;
    float o7_0 = 0.0f, o7_1 = 0.0f, o7_2 = 0.0f, o7_3 = 0.0f;
    float o8_0 = 0.0f, o8_1 = 0.0f, o8_2 = 0.0f, o8_3 = 0.0f;
    float o9_0 = 0.0f, o9_1 = 0.0f, o9_2 = 0.0f, o9_3 = 0.0f;
    float o10_0 = 0.0f, o10_1 = 0.0f, o10_2 = 0.0f, o10_3 = 0.0f;
    float o11_0 = 0.0f, o11_1 = 0.0f, o11_2 = 0.0f, o11_3 = 0.0f;
    float o12_0 = 0.0f, o12_1 = 0.0f, o12_2 = 0.0f, o12_3 = 0.0f;
    float o13_0 = 0.0f, o13_1 = 0.0f, o13_2 = 0.0f, o13_3 = 0.0f;
    float o14_0 = 0.0f, o14_1 = 0.0f, o14_2 = 0.0f, o14_3 = 0.0f;
    float o15_0 = 0.0f, o15_1 = 0.0f, o15_2 = 0.0f, o15_3 = 0.0f;

    auto load_slots_nxt = [&](int base_idx) {
        if (warp_id == 0) {
            const int pos = base_idx + lane;
            const int32_t sl = (pos < capacity) ? indices_ptr[row * idx_stride_row + pos] : -1;
            smSlotsNxt[lane] = sl;
            const uint32_t valid_mask = __ballot_sync(0xffffffffu, sl >= 0 && (sl >> 6) < num_pages);
            if (lane == 0) {
                smFlags[0] = valid_mask;
            }
        }
    };

    auto stage_kv_half = [&](int half_off) {
        const int e0 = tx;
        const int e1 = 256 + tx;
        const int e2 = 512 + tx;
        const int32_t sl0 = smSlotsNxt[half_off + (e0 / kSegsPerRec)];
        const int32_t sl1 = smSlotsNxt[half_off + (e1 / kSegsPerRec)];
        const int32_t sl2 = (e2 < kHalfCopies) ? smSlotsNxt[half_off + (e2 / kSegsPerRec)] : -1;

        auto issue_one = [&](int e, int32_t sl) {
            const int ri = e / kSegsPerRec;
            const int si = e - ri * kSegsPerRec;
            const uint32_t dst_s = static_cast<uint32_t>(__cvta_generic_to_shared(&smStaged[ri][si]));
            if (sl >= 0 && (sl >> 6) < num_pages) {
                const uint8_t* gsrc =
                    kv_ptr + static_cast<int64_t>(sl >> 6) * page_stride_bytes +
                    static_cast<int64_t>(sl & 63) * 656 + si * 16;
                cp_async_16b_pred(dst_s, gsrc, 16);
            } else {
                cp_async_16b_pred(dst_s, kv_ptr, 0);
            }
        };
        issue_one(e0, sl0);
        issue_one(e1, sl1);
        if (e2 < kHalfCopies) {
            issue_one(e2, sl2);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto unpack_staged_half = [&](int half_off, uint32_t mask16) {
        const int ri = tx >> 4;
        const int sub = tx & 15;
        const int key_row = half_off + ri;
        const int sw_c = ri & 7;
        if (((mask16 >> ri) & 1u) != 0u) {
            const float* scp = reinterpret_cast<const float*>(&smStaged[ri][32]);
            const uint2* fp8_base = reinterpret_cast<const uint2*>(&smStaged[ri][0]);
            smK_nope[key_row][(0 + sub) ^ sw_c] = dequant_fp8x8_to_bf16_u4(fp8_base[0 + sub], scp[0]);
            asm volatile("" ::: "memory");
            smK_nope[key_row][(16 + sub) ^ sw_c] = dequant_fp8x8_to_bf16_u4(fp8_base[16 + sub], scp[1]);
            asm volatile("" ::: "memory");
            smK_nope[key_row][(32 + sub) ^ sw_c] = dequant_fp8x8_to_bf16_u4(fp8_base[32 + sub], scp[2]);
            asm volatile("" ::: "memory");
            smK_nope[key_row][(48 + sub) ^ sw_c] = dequant_fp8x8_to_bf16_u4(fp8_base[48 + sub], scp[3]);
            asm volatile("" ::: "memory");
            if (sub < 8) {
                smK_rope[ri][sub ^ sw_c] = smStaged[ri][33 + sub];
            }
        } else {
            const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
            smK_nope[key_row][(0 + sub) ^ sw_c]  = zero_v;
            smK_nope[key_row][(16 + sub) ^ sw_c] = zero_v;
            smK_nope[key_row][(32 + sub) ^ sw_c] = zero_v;
            smK_nope[key_row][(48 + sub) ^ sw_c] = zero_v;
            if (sub < 8) {
                smK_rope[ri][sub ^ sw_c] = zero_v;
            }
        }
    };

    if (capacity > 0 && indices_ptr[row * idx_stride_row] >= 0) {
        load_slots_nxt(0);
        __syncthreads();
        if (smFlags[0] != 0u) {
            stage_kv_half(0);

            uint32_t qa0_0, qa0_1, qa0_2, qa0_3;
            uint32_t qa1_0, qa1_1, qa1_2, qa1_3;
            uint32_t qa2_0, qa2_1, qa2_2, qa2_3;
            uint32_t qa3_0, qa3_1, qa3_2, qa3_3;
            uint32_t qa4_0, qa4_1, qa4_2, qa4_3;
            const __nv_bfloat16* q_lo_base = q_ptr + row * q_stride_row + static_cast<int64_t>(h_lo) * q_stride_h;
            const __nv_bfloat16* q_hi_base = q_ptr + row * q_stride_row + static_cast<int64_t>(h_hi) * q_stride_h;
            {
                const int ks_base = n_warp * 9;
                #define ERNIE55_LOAD_Q5(TI) \
                    do { \
                        const int c_lo = (ks_base + (TI)) * 16 + tig * 2; \
                        qa##TI##_0 = __ldg(reinterpret_cast<const uint32_t*>(q_lo_base + c_lo)); \
                        qa##TI##_1 = __ldg(reinterpret_cast<const uint32_t*>(q_hi_base + c_lo)); \
                        qa##TI##_2 = __ldg(reinterpret_cast<const uint32_t*>(q_lo_base + c_lo + 8)); \
                        qa##TI##_3 = __ldg(reinterpret_cast<const uint32_t*>(q_hi_base + c_lo + 8)); \
                    } while (0)
                ERNIE55_LOAD_Q5(0); ERNIE55_LOAD_Q5(1); ERNIE55_LOAD_Q5(2);
                ERNIE55_LOAD_Q5(3); ERNIE55_LOAD_Q5(4);
                #undef ERNIE55_LOAD_Q5
            }

            // Compute 1 n8 key-tile (8 keys) at a time -> 5/9 Q in regs (20 regs) + 4/9 Q in L1!
            auto qkt_8keys_reduce = [&](int nope_base, int rope_base, int target_nwarp,
                                        float& my0, float& my1, float& my2, float& my3) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                const int r_loc = lane & 7;
                const int kr_nope = nope_base + r_loc;
                const int kr_rope = rope_base + r_loc;
                const int sw_mask = r_loc;
                const int b_c_lane = (lane >> 3) & 1;
                const int ks_base = n_warp * 9;

                #define ERNIE55_QKT8_REG(TI) \
                    do { \
                        const int ks = ks_base + (TI); \
                        uint32_t b0, b1; \
                        ldmatrix_x2_b16(b0, b1, static_cast<uint32_t>(__cvta_generic_to_shared(&smK_nope[kr_nope][(ks * 2 + b_c_lane) ^ sw_mask]))); \
                        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, qa##TI##_0, qa##TI##_1, qa##TI##_2, qa##TI##_3, b0, b1); \
                    } while (0)
                ERNIE55_QKT8_REG(0); ERNIE55_QKT8_REG(1); ERNIE55_QKT8_REG(2);
                ERNIE55_QKT8_REG(3); ERNIE55_QKT8_REG(4);
                #undef ERNIE55_QKT8_REG

                #pragma unroll 1
                for (int ti = 5; ti < 9; ++ti) {
                    const int ks = ks_base + ti;
                    const int c_lo = ks * 16 + tig * 2;
                    const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(q_lo_base + c_lo));
                    const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(q_hi_base + c_lo));
                    const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(q_lo_base + c_lo + 8));
                    const uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(q_hi_base + c_lo + 8));
                    uint32_t b0, b1;
                    if (ks < 32) {
                        ldmatrix_x2_b16(b0, b1, static_cast<uint32_t>(__cvta_generic_to_shared(&smK_nope[kr_nope][(ks * 2 + b_c_lane) ^ sw_mask])));
                    } else {
                        ldmatrix_x2_b16(b0, b1, static_cast<uint32_t>(__cvta_generic_to_shared(&smK_rope[kr_rope][((ks - 32) * 2 + b_c_lane) ^ sw_mask])));
                    }
                    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }

                float4* smR = reinterpret_cast<float4*>(smAux);  // 4 * 2 * 32 = 256 -> use 128 float4s (2048 B)
                // 3 non-owner warps write to smR[m_warp * 96 + slot * 32 + lane] (2 * 96 * 16 = 3072 > 2048, so 2-step tree in 1024 B!)
                if (n_warp >= 2) {
                    smR[(m_warp * 2 + (n_warp - 2)) * 32 + lane] = make_float4(d0, d1, d2, d3);
                }
                __syncthreads();
                if (n_warp < 2) {
                    const float4 o = smR[(m_warp * 2 + n_warp) * 32 + lane];
                    d0 += o.x; d1 += o.y; d2 += o.z; d3 += o.w;
                    smR[(m_warp * 2 + n_warp) * 32 + lane] = make_float4(d0, d1, d2, d3);
                }
                __syncthreads();
                if (n_warp == target_nwarp) {
                    const float4 a = smR[(m_warp * 2 + 0) * 32 + lane];
                    const float4 b = smR[(m_warp * 2 + 1) * 32 + lane];
                    my0 = a.x + b.x;
                    my1 = a.y + b.y;
                    my2 = a.z + b.z;
                    my3 = a.w + b.w;
                }
                __syncthreads();
            };

            const int num_chunks = (capacity + kBI - 1) / kBI;

            #pragma unroll 1
            for (int chunk = 0; chunk < num_chunks; ++chunk) {
                const uint32_t cur_mask32 = smFlags[0];
                if (cur_mask32 == 0u) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    break;
                }

                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();

                unpack_staged_half(0, cur_mask32 & 0xffffu);
                __syncthreads();

                const uint32_t h1_mask16 = (cur_mask32 >> 16) & 0xffffu;
                const bool has_h1 = (h1_mask16 != 0u);
                if (has_h1) {
                    stage_kv_half(kHalfBI);
                }

                float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
                qkt_8keys_reduce(0, 0, 0, sc0, sc1, sc2, sc3);
                qkt_8keys_reduce(8, 8, 1, sc0, sc1, sc2, sc3);

                const int next_base = (chunk + 1) * kBI;
                if (next_base < capacity && indices_ptr[row * idx_stride_row + next_base] >= 0) {
                    load_slots_nxt(next_base);
                } else if (tx == 0) {
                    smFlags[0] = 0u;
                }

                if (has_h1) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    __syncthreads();
                    unpack_staged_half(kHalfBI, h1_mask16);
                    __syncthreads();
                    if (smFlags[0] != 0u) {
                        stage_kv_half(0);
                    }
                    qkt_8keys_reduce(16, 0, 2, sc0, sc1, sc2, sc3);
                    qkt_8keys_reduce(24, 8, 3, sc0, sc1, sc2, sc3);
                } else {
                    __syncthreads();
                    if (smFlags[0] != 0u) {
                        stage_kv_half(0);
                    }
                }

                const int k0 = n_warp * 8 + tig * 2;
                const int k1 = k0 + 1;
                const bool v0 = ((cur_mask32 >> k0) & 1u) != 0u;
                const bool v1 = ((cur_mask32 >> k1) & 1u) != 0u;
                sc0 = v0 ? (sc0 * scale_log2) : -INFINITY;
                sc1 = v1 ? (sc1 * scale_log2) : -INFINITY;
                sc2 = v0 ? (sc2 * scale_log2) : -INFINITY;
                sc3 = v1 ? (sc3 * scale_log2) : -INFINITY;

                float wmax_lo = fmaxf(sc0, sc1);
                float wmax_hi = fmaxf(sc2, sc3);
                wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 2));
                wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 1));
                wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 2));
                wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 1));

                uint4 (*smP)[4] = reinterpret_cast<uint4(*)[4]>(smAux);
                float (*smStats)[4] = reinterpret_cast<float(*)[4]>(smAux + 2048);

                if (tig == 0) {
                    smStats[h_lo][n_warp] = wmax_lo;
                    smStats[h_hi][n_warp] = wmax_hi;
                }
                __syncthreads();

                const float cm_lo = fmaxf(
                    fmaxf(smStats[h_lo][0], smStats[h_lo][1]),
                    fmaxf(smStats[h_lo][2], smStats[h_lo][3])
                );
                const float cm_hi = fmaxf(
                    fmaxf(smStats[h_hi][0], smStats[h_hi][1]),
                    fmaxf(smStats[h_hi][2], smStats[h_hi][3])
                );
                const float m_new_lo = fmaxf(m_lo, cm_lo);
                const float m_new_hi = fmaxf(m_hi, cm_hi);
                const float alpha_lo = exp2f(m_lo - m_new_lo);
                const float alpha_hi = exp2f(m_hi - m_new_hi);
                m_lo = m_new_lo;
                m_hi = m_new_hi;

                const float p0 = v0 ? exp2f(sc0 - m_lo) : 0.0f;
                const float p1 = v1 ? exp2f(sc1 - m_lo) : 0.0f;
                const float p2 = v0 ? exp2f(sc2 - m_hi) : 0.0f;
                const float p3 = v1 ? exp2f(sc3 - m_hi) : 0.0f;

                reinterpret_cast<__nv_bfloat162*>(
                    &smP[h_lo][n_warp ^ ((h_lo >> 1) & 3)]
                )[tig] = __floats2bfloat162_rn(p0, p1);
                reinterpret_cast<__nv_bfloat162*>(
                    &smP[h_hi][n_warp ^ ((h_hi >> 1) & 3)]
                )[tig] = __floats2bfloat162_rn(p2, p3);

                float wsum_lo = p0 + p1;
                float wsum_hi = p2 + p3;
                wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 2);
                wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 1);
                wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 2);
                wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 1);
                __syncthreads();

                if (tig == 0) {
                    smStats[h_lo][n_warp] = wsum_lo;
                    smStats[h_hi][n_warp] = wsum_hi;
                }

                #define ERNIE55_RESCALE_O(NI) \
                    o##NI##_0 *= alpha_lo; o##NI##_1 *= alpha_lo; \
                    o##NI##_2 *= alpha_hi; o##NI##_3 *= alpha_hi
                ERNIE55_DSA_16_TILES(ERNIE55_RESCALE_O);
                #undef ERNIE55_RESCALE_O

                __syncthreads();

                l_lo = l_lo * alpha_lo + ((smStats[h_lo][0] + smStats[h_lo][1]) + (smStats[h_lo][2] + smStats[h_lo][3]));
                l_hi = l_hi * alpha_hi + ((smStats[h_hi][0] + smStats[h_hi][1]) + (smStats[h_hi][2] + smStats[h_hi][3]));

                const int k_steps_pv = has_h1 ? 2 : 1;
                #pragma unroll 1
                for (int ki = 0; ki < k_steps_pv; ++ki) {
                    const int ph = m_warp * 16 + a_r;
                    uint32_t pa0, pa1, pa2, pa3;
                    ldmatrix_x4_b16(
                        pa0, pa1, pa2, pa3,
                        static_cast<uint32_t>(__cvta_generic_to_shared(&smP[ph][(ki * 2 + a_c_lane) ^ ((ph >> 1) & 3)]))
                    );
                    const int kn_row = ki * 16 + a_r;
                    #define ERNIE55_PV_MMA(NI) \
                        do { \
                            uint32_t kb0, kb1; \
                            ldmatrix_x2_trans_b16( \
                                kb0, kb1, \
                                static_cast<uint32_t>(__cvta_generic_to_shared(&smK_nope[kn_row][(n_warp * 16 + (NI)) ^ (kn_row & 7)])) \
                            ); \
                            mma_m16n8k16_bf16_f32( \
                                o##NI##_0, o##NI##_1, o##NI##_2, o##NI##_3, \
                                pa0, pa1, pa2, pa3, kb0, kb1 \
                            ); \
                            asm volatile("" ::: "memory"); \
                        } while (0)
                    ERNIE55_DSA_16_TILES(ERNIE55_PV_MMA);
                    #undef ERNIE55_PV_MMA
                }
                __syncthreads();
            }
        }
    }

    const float inv_l_lo = 1.0f / l_lo;
    const float inv_l_hi = 1.0f / l_hi;
    #define ERNIE55_STAGE_OUT(NI) \
        reinterpret_cast<__nv_bfloat162*>(&smK_nope[h_lo][n_warp * 16 + (NI)])[tig] = \
            __floats2bfloat162_rn(o##NI##_0 * inv_l_lo, o##NI##_1 * inv_l_lo); \
        reinterpret_cast<__nv_bfloat162*>(&smK_nope[h_hi][n_warp * 16 + (NI)])[tig] = \
            __floats2bfloat162_rn(o##NI##_2 * inv_l_hi, o##NI##_3 * inv_l_hi)
    ERNIE55_DSA_16_TILES(ERNIE55_STAGE_OUT);
    #undef ERNIE55_STAGE_OUT
    __syncthreads();

    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const int h = warp_id * 4 + hi;
        __nv_bfloat16* dst_row = out_h_major_ptr + (static_cast<int64_t>(h) * rows + row) * 512;
        __stcs(reinterpret_cast<uint4*>(dst_row) + lane, smK_nope[h][lane]);
        __stcs(reinterpret_cast<uint4*>(dst_row) + 32 + lane, smK_nope[h][32 + lane]);
    }
}

#undef ERNIE55_DSA_9_QTILES
#undef ERNIE55_DSA_16_TILES

// Variant 21-C (Mode 3): BI=64 zero-spill (`REG <= 255, STACK = 0, LOCAL = 0`) SM121 kernel:
//   - Holds 100% of Q [16, 576] in 144 explicit scalar registers (0 Q ldmatrix, 0 __ldg reloads, 0 spills!)
//   - Double-buffered Half-0 (K0_nope) & Half-1 (K1_nope) overlapped with predicated @p cp.async
//     using exact 2-instruction magic reciprocal `(e * 1599) >> 16` for `/ 41`
//   - 64-thread-per-record bank-conflict-free KV unpack
//   - Unified 64-key online softmax (5 barriers/64 keys vs TileLang's 16 barriers!)
//   - `ldmatrix.m8n8.x4.trans.shared.b16` PV MMA (1-pair streaming = -28 regs vs TileLang -> 0 spills!)
//   - 100%-coalesced 16B `__stcs` streaming epilogue (92,176 B dynamic SMEM = 38 KiB free L1!).
struct DsaBi64QRegSmem {
    uint4 smK0_nope[32][64];   // 32,768 B
    uint4 smK1_nope[32][64];   // 32,768 B
    uint4 smQ_tail[32][16];    //  8,192 B: last 64 nope cols + 64 rope cols ([32, 128] BF16, 0 spills!)
    uint4 smAux4K[32][8];      //  4,096 B: smK_rope[32][8] aliased with smP0[32][4] + smP1[32][4]
    uint4 smStaged[32][41];    // 20,992 B
    float smMax[32][4];        //    512 B
    float smSum[32][4];        //    512 B
    int32_t smSlotsCurH1[32];  //    128 B (Half-1 slots 32..63)
    int32_t smSlotsNxt[64];    //    256 B
    uint32_t smMaskNxt[2];     //      8 B
};  // Total = 100,232 B (+ 1,024 B runtime = 101,256 B <= 101,376 B = 99.0 KiB SM121 max!)

#define ERNIE55_DSA_28_STEPS(OP) \
    OP(0);  OP(1);  OP(2);  OP(3);  OP(4);  OP(5);  OP(6);  OP(7);  \
    OP(8);  OP(9);  OP(10); OP(11); OP(12); OP(13); OP(14); OP(15); \
    OP(16); OP(17); OP(18); OP(19); OP(20); OP(21); OP(22); OP(23); \
    OP(24); OP(25); OP(26); OP(27)

#define ERNIE55_DSA_16_TILES_M3(OP) \
    OP(0); OP(1); OP(2); OP(3); OP(4); OP(5); OP(6); OP(7); \
    OP(8); OP(9); OP(10); OP(11); OP(12); OP(13); OP(14); OP(15)

__global__ void __launch_bounds__(256, 1) dsa_sparse_mla_extend_bf16_bi64_qreg_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,       // [rows, 32, 576]
    const uint8_t* __restrict__ kv_ptr,            // [num_pages, >= 64 * 656]
    const int32_t* __restrict__ indices_ptr,       // [rows, capacity]
    const float* __restrict__ sinks_ptr,           // [32]
    __nv_bfloat16* __restrict__ out_h_major_ptr,   // [32, rows, 512]
    int64_t rows,
    int64_t num_pages,
    int64_t page_stride_bytes,
    int64_t q_stride_row,
    int64_t q_stride_h,
    int64_t idx_stride_row,
    int capacity,
    float scale_log2
) {
    constexpr int kBI = 64;
    constexpr int kHalfBI = 32;
    constexpr int kHalfCopies = 32 * 41;  // 1312
    constexpr float kLog2e = 1.4426950408889634f;

    extern __shared__ __align__(16) uint8_t smem_bi64_raw[];
    DsaBi64QRegSmem& sm = *reinterpret_cast<DsaBi64QRegSmem*>(smem_bi64_raw);

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int m_warp = warp_id >> 2;  // 0..1 -> 16 heads
    const int n_warp = warp_id & 3;   // 0..3 -> 8 keys per half in QK^T, 128 dims in PV
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int a_r = lane & 15;
    const int a_c_lane = lane >> 4;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int h_lo = m_warp * 16 + grp;
    const int h_hi = h_lo + 8;

    float m_lo = __ldg(sinks_ptr + h_lo) * kLog2e;
    float m_hi = __ldg(sinks_ptr + h_hi) * kLog2e;
    float l_lo = 1.0f;
    float l_hi = 1.0f;

    float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
    float o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;
    float o3_0 = 0.0f, o3_1 = 0.0f, o3_2 = 0.0f, o3_3 = 0.0f;
    float o4_0 = 0.0f, o4_1 = 0.0f, o4_2 = 0.0f, o4_3 = 0.0f;
    float o5_0 = 0.0f, o5_1 = 0.0f, o5_2 = 0.0f, o5_3 = 0.0f;
    float o6_0 = 0.0f, o6_1 = 0.0f, o6_2 = 0.0f, o6_3 = 0.0f;
    float o7_0 = 0.0f, o7_1 = 0.0f, o7_2 = 0.0f, o7_3 = 0.0f;
    float o8_0 = 0.0f, o8_1 = 0.0f, o8_2 = 0.0f, o8_3 = 0.0f;
    float o9_0 = 0.0f, o9_1 = 0.0f, o9_2 = 0.0f, o9_3 = 0.0f;
    float o10_0 = 0.0f, o10_1 = 0.0f, o10_2 = 0.0f, o10_3 = 0.0f;
    float o11_0 = 0.0f, o11_1 = 0.0f, o11_2 = 0.0f, o11_3 = 0.0f;
    float o12_0 = 0.0f, o12_1 = 0.0f, o12_2 = 0.0f, o12_3 = 0.0f;
    float o13_0 = 0.0f, o13_1 = 0.0f, o13_2 = 0.0f, o13_3 = 0.0f;
    float o14_0 = 0.0f, o14_1 = 0.0f, o14_2 = 0.0f, o14_3 = 0.0f;
    float o15_0 = 0.0f, o15_1 = 0.0f, o15_2 = 0.0f, o15_3 = 0.0f;

    auto load_slots64_nxt = [&](int base_idx) {
        if (warp_id < 2) {
            const int idx64 = warp_id * 32 + lane;
            const int pos = base_idx + idx64;
            const int32_t sl = (pos < capacity) ? indices_ptr[row * idx_stride_row + pos] : -1;
            sm.smSlotsNxt[idx64] = sl;
            const uint32_t vmask = __ballot_sync(0xffffffffu, sl >= 0 && (sl >> 6) < num_pages);
            if (lane == 0) {
                sm.smMaskNxt[warp_id] = vmask;
            }
        }
    };

    // Issue predicated @p cp.async for 32 KV records using 2-instruction `(e * 1599) >> 16`!
    auto stage_half32 = [&](const int32_t* slots_arr) {
        int32_t sl0 = -1, sl1 = -1, sl2 = -1, sl3 = -1, sl4 = -1, sl5 = -1;
        sl0 = slots_arr[((0 * 256 + tx) * 1599) >> 16];
        sl1 = slots_arr[((1 * 256 + tx) * 1599) >> 16];
        sl2 = slots_arr[((2 * 256 + tx) * 1599) >> 16];
        sl3 = slots_arr[((3 * 256 + tx) * 1599) >> 16];
        sl4 = slots_arr[((4 * 256 + tx) * 1599) >> 16];
        if (5 * 256 + tx < kHalfCopies) {
            sl5 = slots_arr[((5 * 256 + tx) * 1599) >> 16];
        }
        auto fire = [&](int k, int32_t sl) {
            const int e = k * 256 + tx;
            if (e < kHalfCopies) {
                const int ri = (e * 1599) >> 16;
                const int si = e - ri * 41;
                const int pred = (sl >= 0 && (sl >> 6) < num_pages) ? 1 : 0;
                const int32_t safe_sl = pred ? sl : 0;
                const uint8_t* gsrc =
                    kv_ptr + static_cast<int64_t>(safe_sl >> 6) * page_stride_bytes +
                    static_cast<int64_t>(safe_sl & 63) * 656 + si * 16;
                cp_async_16b_cond(
                    static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smStaged[ri][si])),
                    gsrc,
                    pred
                );
            }
        };
        fire(0, sl0);
        fire(1, sl1);
        fire(2, sl2);
        fire(3, sl3);
        fire(4, sl4);
        fire(5, sl5);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // 64-thread-per-record bank-conflict-free KV unpack with FTZ f32x2 SIMD!
    auto unpack_half32 = [&](uint4 (*dst_nope)[64], uint32_t mask32) {
        const int rec_sub = tx >> 6;   // 0..3
        const int col_v8 = tx & 63;    // 0..63 (full 512 B contiguous per record!)
        const int sc_idx = col_v8 >> 4;
        const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll 2
        for (int s = 0; s < 8; ++s) {
            const int ri = s * 4 + rec_sub;
            const int sw_c = col_v8 ^ (ri & 7);
            if (((mask32 >> ri) & 1u) != 0u) {
                const float sc = reinterpret_cast<const float*>(&sm.smStaged[ri][32])[sc_idx];
                const uint2 fp8_8 = reinterpret_cast<const uint2*>(&sm.smStaged[ri][0])[col_v8];
                dst_nope[ri][sw_c] = dequant_fp8x8_to_bf16_u4_ftz(fp8_8, sc);
            } else {
                dst_nope[ri][sw_c] = zero_v;
            }
        }

        const int ri_r = tx >> 3;  // 0..31
        const int v8_r = tx & 7;   // 0..7
        sm.smAux4K[ri_r][v8_r ^ (ri_r & 7)] =
            (((mask32 >> ri_r) & 1u) != 0u) ? sm.smStaged[ri_r][33 + v8_r] : zero_v;
    };

    if (capacity > 0 && indices_ptr[row * idx_stride_row] >= 0) {
        load_slots64_nxt(0);
        __syncthreads();
        if ((sm.smMaskNxt[0] | sm.smMaskNxt[1]) != 0u) {
            stage_half32(sm.smSlotsNxt);

            // Hold 28/36 k16 tiles of Q (112 regs) in registers + 8/36 tiles (128 cols = 8 KiB) in smQ_tail!
            #define ERNIE55_DECL_QN(K) uint32_t qn##K##_0, qn##K##_1, qn##K##_2, qn##K##_3
            ERNIE55_DSA_28_STEPS(ERNIE55_DECL_QN);
            #undef ERNIE55_DECL_QN

            {
                const __nv_bfloat16* q_row = q_ptr + row * q_stride_row;
                const __nv_bfloat16* q_lo = q_row + static_cast<int64_t>(h_lo) * q_stride_h;
                const __nv_bfloat16* q_hi = q_row + static_cast<int64_t>(h_hi) * q_stride_h;
                #define ERNIE55_LD_QN(K) \
                    do { \
                        const int c = (K) * 16 + tig * 2; \
                        qn##K##_0 = __ldg(reinterpret_cast<const uint32_t*>(q_lo + c)); \
                        qn##K##_1 = __ldg(reinterpret_cast<const uint32_t*>(q_hi + c)); \
                        qn##K##_2 = __ldg(reinterpret_cast<const uint32_t*>(q_lo + c + 8)); \
                        qn##K##_3 = __ldg(reinterpret_cast<const uint32_t*>(q_hi + c + 8)); \
                    } while (0)
                ERNIE55_DSA_28_STEPS(ERNIE55_LD_QN);
                #undef ERNIE55_LD_QN

                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int idx = tx + i * 256;
                    const int h = idx >> 4;
                    const int v8 = idx & 15;
                    const __nv_bfloat16* gq = q_row + static_cast<int64_t>(h) * q_stride_h + 448 + v8 * 8;
                    uint4 qv;
                    if ((reinterpret_cast<uintptr_t>(gq) & 15u) == 0u) {
                        qv = *reinterpret_cast<const uint4*>(gq);
                    } else {
                        const uint2 lo2 = *reinterpret_cast<const uint2*>(gq);
                        const uint2 hi2 = *reinterpret_cast<const uint2*>(gq + 4);
                        qv = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
                    }
                    sm.smQ_tail[h][v8 ^ (h & 7)] = qv;
                }
            }

            // 14-step grouped ldmatrix pipelining (hides 24-cycle ldmatrix latency with 0 spills!)
            auto qkt_half32 = [&](uint4 (*k_nope_buf)[64],
                                  float& s0, float& s1, float& s2, float& s3) {
                s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
                const int key_r = n_warp * 8 + (lane & 7);
                const int sw_k = lane & 7;
                const int b_c = (lane >> 3) & 1;
                const int qh = m_warp * 16 + a_r;

                #define ERNIE55_MMA_QN1(K) \
                    do { \
                        uint32_t b0, b1; \
                        ldmatrix_x2_b16(b0, b1, static_cast<uint32_t>(__cvta_generic_to_shared(&k_nope_buf[key_r][((K) * 2 + b_c) ^ sw_k]))); \
                        mma_m16n8k16_bf16_f32(s0, s1, s2, s3, qn##K##_0, qn##K##_1, qn##K##_2, qn##K##_3, b0, b1); \
                    } while (0)
                ERNIE55_MMA_QN1(0);  ERNIE55_MMA_QN1(1);  ERNIE55_MMA_QN1(2);  ERNIE55_MMA_QN1(3);
                ERNIE55_MMA_QN1(4);  ERNIE55_MMA_QN1(5);  ERNIE55_MMA_QN1(6);  ERNIE55_MMA_QN1(7);
                ERNIE55_MMA_QN1(8);  ERNIE55_MMA_QN1(9);  ERNIE55_MMA_QN1(10); ERNIE55_MMA_QN1(11);
                ERNIE55_MMA_QN1(12); ERNIE55_MMA_QN1(13);
                asm volatile("" ::: "memory");
                ERNIE55_MMA_QN1(14); ERNIE55_MMA_QN1(15); ERNIE55_MMA_QN1(16); ERNIE55_MMA_QN1(17);
                ERNIE55_MMA_QN1(18); ERNIE55_MMA_QN1(19); ERNIE55_MMA_QN1(20); ERNIE55_MMA_QN1(21);
                ERNIE55_MMA_QN1(22); ERNIE55_MMA_QN1(23); ERNIE55_MMA_QN1(24); ERNIE55_MMA_QN1(25);
                ERNIE55_MMA_QN1(26); ERNIE55_MMA_QN1(27);
                asm volatile("" ::: "memory");
                #undef ERNIE55_MMA_QN1

                #pragma unroll 4
                for (int kt = 0; kt < 8; ++kt) {
                    uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
                    ldmatrix_x4_b16(
                        qa0, qa1, qa2, qa3,
                        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smQ_tail[qh][(kt * 2 + a_c_lane) ^ (qh & 7)]))
                    );
                    if (kt < 4) {
                        const int ks = 28 + kt;
                        ldmatrix_x2_b16(kb0, kb1, static_cast<uint32_t>(__cvta_generic_to_shared(&k_nope_buf[key_r][(ks * 2 + b_c) ^ sw_k])));
                    } else {
                        const int kr = kt - 4;
                        ldmatrix_x2_b16(kb0, kb1, static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smAux4K[key_r][(kr * 2 + b_c) ^ sw_k])));
                    }
                    mma_m16n8k16_bf16_f32(s0, s1, s2, s3, qa0, qa1, qa2, qa3, kb0, kb1);
                }
            };

            const int num_chunks = (capacity + kBI - 1) / kBI;

            #pragma unroll 1
            for (int chunk = 0; chunk < num_chunks; ++chunk) {
                const uint32_t mask0 = sm.smMaskNxt[0];
                const uint32_t mask1 = sm.smMaskNxt[1];
                if ((mask0 | mask1) == 0u) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    break;
                }

                // Barrier 1: Half-0 KV records arrived in smStaged
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();

                if (tx < 32) {
                    sm.smSlotsCurH1[tx] = sm.smSlotsNxt[kHalfBI + tx];
                }
                unpack_half32(sm.smK0_nope, mask0);
                // Barrier 2: smK0_nope + smK_rope ready, smStaged free for Half-1!
                __syncthreads();

                const bool has_h1 = (mask1 != 0u);
                if (has_h1) {
                    stage_half32(sm.smSlotsCurH1);
                }

                // Overlap Half-0 Q@K0^T + next-chunk Indices load with Half-1 cp.async!
                float s0_0, s0_1, s0_2, s0_3;
                qkt_half32(sm.smK0_nope, s0_0, s0_1, s0_2, s0_3);

                const int next_base = (chunk + 1) * kBI;
                if (next_base < capacity && indices_ptr[row * idx_stride_row + next_base] >= 0) {
                    load_slots64_nxt(next_base);
                } else if (tx < 2) {
                    sm.smMaskNxt[tx] = 0u;
                }

                float s1_0 = -INFINITY, s1_1 = -INFINITY, s1_2 = -INFINITY, s1_3 = -INFINITY;
                if (has_h1) {
                    // Barrier 3: Half-1 KV records arrived in smStaged
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    __syncthreads();
                    unpack_half32(sm.smK1_nope, mask1);
                    // Barrier 4: smK1_nope + smK_rope ready, smStaged free for next chunk Half-0!
                    __syncthreads();
                    if ((sm.smMaskNxt[0] | sm.smMaskNxt[1]) != 0u) {
                        stage_half32(sm.smSlotsNxt);
                    }
                    qkt_half32(sm.smK1_nope, s1_0, s1_1, s1_2, s1_3);
                } else {
                    __syncthreads();
                    if ((sm.smMaskNxt[0] | sm.smMaskNxt[1]) != 0u) {
                        stage_half32(sm.smSlotsNxt);
                    }
                }

                // Unified 64-key online softmax (2 barriers total instead of TileLang's 6!)
                const int k0 = n_warp * 8 + tig * 2;
                const int k1 = k0 + 1;
                const bool v00 = ((mask0 >> k0) & 1u) != 0u;
                const bool v01 = ((mask0 >> k1) & 1u) != 0u;
                const bool v10 = ((mask1 >> k0) & 1u) != 0u;
                const bool v11 = ((mask1 >> k1) & 1u) != 0u;

                s0_0 = v00 ? (s0_0 * scale_log2) : -INFINITY;
                s0_1 = v01 ? (s0_1 * scale_log2) : -INFINITY;
                s0_2 = v00 ? (s0_2 * scale_log2) : -INFINITY;
                s0_3 = v01 ? (s0_3 * scale_log2) : -INFINITY;

                s1_0 = v10 ? (s1_0 * scale_log2) : -INFINITY;
                s1_1 = v11 ? (s1_1 * scale_log2) : -INFINITY;
                s1_2 = v10 ? (s1_2 * scale_log2) : -INFINITY;
                s1_3 = v11 ? (s1_3 * scale_log2) : -INFINITY;

                float wmax_lo = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
                float wmax_hi = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
                wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 2));
                wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 1));
                wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 2));
                wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 1));
                if (tig == 0) {
                    sm.smMax[h_lo][n_warp] = wmax_lo;
                    sm.smMax[h_hi][n_warp] = wmax_hi;
                }
                // Barrier 5: publish smMax AND ensure all warps finished reading smK_rope before smP aliases smAux4K!
                __syncthreads();

                const float cm_lo = fmaxf(
                    fmaxf(sm.smMax[h_lo][0], sm.smMax[h_lo][1]),
                    fmaxf(sm.smMax[h_lo][2], sm.smMax[h_lo][3])
                );
                const float cm_hi = fmaxf(
                    fmaxf(sm.smMax[h_hi][0], sm.smMax[h_hi][1]),
                    fmaxf(sm.smMax[h_hi][2], sm.smMax[h_hi][3])
                );
                const float m_new_lo = fmaxf(m_lo, cm_lo);
                const float m_new_hi = fmaxf(m_hi, cm_hi);
                const float alpha_lo = ptx_ex2_ftz(m_lo - m_new_lo);
                const float alpha_hi = ptx_ex2_ftz(m_hi - m_new_hi);
                m_lo = m_new_lo;
                m_hi = m_new_hi;

                const float p0_0 = v00 ? ptx_ex2_ftz(s0_0 - m_lo) : 0.0f;
                const float p0_1 = v01 ? ptx_ex2_ftz(s0_1 - m_lo) : 0.0f;
                const float p0_2 = v00 ? ptx_ex2_ftz(s0_2 - m_hi) : 0.0f;
                const float p0_3 = v01 ? ptx_ex2_ftz(s0_3 - m_hi) : 0.0f;

                const float p1_0 = v10 ? ptx_ex2_ftz(s1_0 - m_lo) : 0.0f;
                const float p1_1 = v11 ? ptx_ex2_ftz(s1_1 - m_lo) : 0.0f;
                const float p1_2 = v10 ? ptx_ex2_ftz(s1_2 - m_hi) : 0.0f;
                const float p1_3 = v11 ? ptx_ex2_ftz(s1_3 - m_hi) : 0.0f;

                uint4 (*smP0)[4] = reinterpret_cast<uint4(*)[4]>(&sm.smAux4K[0][0]);
                uint4 (*smP1)[4] = reinterpret_cast<uint4(*)[4]>(&sm.smAux4K[16][0]);
                const int sw_p_lo = n_warp ^ ((h_lo >> 1) & 3);
                const int sw_p_hi = n_warp ^ ((h_hi >> 1) & 3);
                reinterpret_cast<__nv_bfloat162*>(&smP0[h_lo][sw_p_lo])[tig] = __floats2bfloat162_rn(p0_0, p0_1);
                reinterpret_cast<__nv_bfloat162*>(&smP0[h_hi][sw_p_hi])[tig] = __floats2bfloat162_rn(p0_2, p0_3);
                if (has_h1) {
                    reinterpret_cast<__nv_bfloat162*>(&smP1[h_lo][sw_p_lo])[tig] = __floats2bfloat162_rn(p1_0, p1_1);
                    reinterpret_cast<__nv_bfloat162*>(&smP1[h_hi][sw_p_hi])[tig] = __floats2bfloat162_rn(p1_2, p1_3);
                }

                float wsum_lo = (p0_0 + p0_1) + (p1_0 + p1_1);
                float wsum_hi = (p0_2 + p0_3) + (p1_2 + p1_3);
                wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 2);
                wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 1);
                wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 2);
                wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 1);
                if (tig == 0) {
                    sm.smSum[h_lo][n_warp] = wsum_lo;
                    sm.smSum[h_hi][n_warp] = wsum_hi;
                }

                #define ERNIE55_RESCALE_M3(NI) \
                    o##NI##_0 = ptx_mul_ftz_f32(o##NI##_0, alpha_lo); \
                    o##NI##_1 = ptx_mul_ftz_f32(o##NI##_1, alpha_lo); \
                    o##NI##_2 = ptx_mul_ftz_f32(o##NI##_2, alpha_hi); \
                    o##NI##_3 = ptx_mul_ftz_f32(o##NI##_3, alpha_hi)
                ERNIE55_DSA_16_TILES_M3(ERNIE55_RESCALE_M3);
                #undef ERNIE55_RESCALE_M3

                // Barrier 6: smP0, smP1, smSum ready!
                __syncthreads();

                l_lo = l_lo * alpha_lo + ((sm.smSum[h_lo][0] + sm.smSum[h_lo][1]) + (sm.smSum[h_lo][2] + sm.smSum[h_lo][3]));
                l_hi = l_hi * alpha_hi + ((sm.smSum[h_hi][0] + sm.smSum[h_hi][1]) + (sm.smSum[h_hi][2] + sm.smSum[h_hi][3]));

                auto pv_half32 = [&](uint4 (*smP_buf)[4], uint4 (*smK_buf)[64]) {
                    const int ph = m_warp * 16 + a_r;
                    #pragma unroll 1
                    for (int ki = 0; ki < 2; ++ki) {
                        uint32_t pa0, pa1, pa2, pa3;
                        ldmatrix_x4_b16(
                            pa0, pa1, pa2, pa3,
                            static_cast<uint32_t>(__cvta_generic_to_shared(&smP_buf[ph][(ki * 2 + a_c_lane) ^ ((ph >> 1) & 3)]))
                        );
                        const int kn_row = ki * 16 + a_r;
                        const int sw_kn = lane & 7;
                        #define ERNIE55_PV_PAIR(N0, N1) \
                            do { \
                                uint32_t a0, a1, a2, a3; \
                                ldmatrix_x4_trans_b16(a0, a1, a2, a3, static_cast<uint32_t>(__cvta_generic_to_shared(&smK_buf[kn_row][(n_warp * 16 + (N0) + a_c_lane) ^ sw_kn]))); \
                                mma_m16n8k16_bf16_f32(o##N0##_0, o##N0##_1, o##N0##_2, o##N0##_3, pa0, pa1, pa2, pa3, a0, a1); \
                                mma_m16n8k16_bf16_f32(o##N1##_0, o##N1##_1, o##N1##_2, o##N1##_3, pa0, pa1, pa2, pa3, a2, a3); \
                            } while (0)
                        ERNIE55_PV_PAIR(0, 1);
                        ERNIE55_PV_PAIR(2, 3);
                        ERNIE55_PV_PAIR(4, 5);
                        ERNIE55_PV_PAIR(6, 7);
                        asm volatile("" ::: "memory");
                        ERNIE55_PV_PAIR(8, 9);
                        ERNIE55_PV_PAIR(10, 11);
                        ERNIE55_PV_PAIR(12, 13);
                        ERNIE55_PV_PAIR(14, 15);
                        #undef ERNIE55_PV_PAIR
                    }
                };

                pv_half32(smP0, sm.smK0_nope);
                if (has_h1) {
                    pv_half32(smP1, sm.smK1_nope);
                }
            }
        }
    }

    __syncthreads();
    const float inv_l_lo = 1.0f / l_lo;
    const float inv_l_hi = 1.0f / l_hi;
    #define ERNIE55_STAGE_OUT_M3(NI) \
        reinterpret_cast<__nv_bfloat162*>(&sm.smK0_nope[h_lo][n_warp * 16 + (NI)])[tig] = \
            __floats2bfloat162_rn(o##NI##_0 * inv_l_lo, o##NI##_1 * inv_l_lo); \
        reinterpret_cast<__nv_bfloat162*>(&sm.smK0_nope[h_hi][n_warp * 16 + (NI)])[tig] = \
            __floats2bfloat162_rn(o##NI##_2 * inv_l_hi, o##NI##_3 * inv_l_hi)
    ERNIE55_DSA_16_TILES_M3(ERNIE55_STAGE_OUT_M3);
    #undef ERNIE55_STAGE_OUT_M3
    __syncthreads();

    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const int h = warp_id * 4 + hi;
        __nv_bfloat16* dst_row = out_h_major_ptr + (static_cast<int64_t>(h) * rows + row) * 512;
        __stcs(reinterpret_cast<uint4*>(dst_row) + lane, sm.smK0_nope[h][lane]);
        __stcs(reinterpret_cast<uint4*>(dst_row) + 32 + lane, sm.smK0_nope[h][32 + lane]);
    }
}

#undef ERNIE55_DSA_16_TILES_M3
#undef ERNIE55_DSA_28_STEPS

void vha_tp2_fp8_inv_rope_quant_noz(
    const at::Tensor& o,
    const at::Tensor& u_t,
    const at::Tensor& v,
    const at::Tensor& recv_q,
    const at::Tensor& recv_sc,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    at::Tensor& out,
    at::Tensor& scale_i32,
    int64_t num_tokens,
    int64_t aligned_tokens
) {
    if (aligned_tokens <= 0) {
        return;
    }
    TORCH_CHECK(o.is_cuda() && u_t.is_cuda() && v.is_cuda() &&
                recv_q.is_cuda() && recv_sc.is_cuda() &&
                positions.is_cuda() && cos_sin_cache.is_cuda() &&
                out.is_cuda() && scale_i32.is_cuda(),
                "vha_tp2_fp8_inv_rope_quant_noz requires CUDA tensors");
    TORCH_CHECK(o.dim() == 3 && o.size(0) >= num_tokens && o.size(1) == 32 && o.size(2) == 512 &&
                o.stride(2) == 1 && o.scalar_type() == at::kBFloat16 &&
                (reinterpret_cast<uintptr_t>(o.data_ptr()) & 15u) == 0u &&
                (o.stride(0) & 7) == 0 && (o.stride(1) & 7) == 0,
                "vha_tp2_fp8_inv_rope_quant_noz expects 16B-aligned BF16 o [>=T, 32, 512]");
    TORCH_CHECK(u_t.is_contiguous() && u_t.dim() == 2 && u_t.size(0) == 16 && u_t.size(1) == 32 &&
                u_t.scalar_type() == at::kBFloat16 &&
                (reinterpret_cast<uintptr_t>(u_t.data_ptr()) & 15u) == 0u,
                "vha_tp2_fp8_inv_rope_quant_noz expects contiguous BF16 u_t [16, 32]");
    TORCH_CHECK(v.is_contiguous() && v.dim() == 2 && v.size(0) == 32 && v.size(1) == 16 &&
                v.scalar_type() == at::kBFloat16 &&
                (reinterpret_cast<uintptr_t>(v.data_ptr()) & 15u) == 0u,
                "vha_tp2_fp8_inv_rope_quant_noz expects contiguous BF16 v [32, 16]");
    TORCH_CHECK(recv_q.is_contiguous() && recv_q.element_size() == 1 &&
                recv_q.numel() >= num_tokens * 16 * 512 &&
                (num_tokens == 0 || (reinterpret_cast<uintptr_t>(recv_q.data_ptr()) & 15u) == 0u),
                "vha_tp2_fp8_inv_rope_quant_noz expects 16B-aligned FP8 recv_q");
    TORCH_CHECK(recv_sc.is_contiguous() && recv_sc.scalar_type() == at::kFloat &&
                recv_sc.numel() >= num_tokens * 4 * 16 &&
                (num_tokens == 0 || (reinterpret_cast<uintptr_t>(recv_sc.data_ptr()) & 15u) == 0u),
                "vha_tp2_fp8_inv_rope_quant_noz expects 16B-aligned FP32 recv_sc");
    TORCH_CHECK(positions.is_contiguous() && positions.numel() >= num_tokens,
                "vha_tp2_fp8_inv_rope_quant_noz expects contiguous positions");
    TORCH_CHECK(cos_sin_cache.dim() >= 2 && cos_sin_cache.stride(-1) == 1 && cos_sin_cache.size(-1) >= 64,
                "vha_tp2_fp8_inv_rope_quant_noz expects cos_sin_cache [..., >=64]");
    TORCH_CHECK(out.dim() == 3 && out.size(0) == 4 && out.size(1) >= num_tokens && out.size(2) == 4096 &&
                out.stride(1) == 4096 && out.stride(2) == 1 && out.element_size() == 1 &&
                (num_tokens == 0 || ((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u &&
                                     (out.stride(0) & 15) == 0)),
                "vha_tp2_fp8_inv_rope_quant_noz expects 16B-aligned FP8 out [4, >=T, 4096]");
    TORCH_CHECK(scale_i32.dim() == 3 && scale_i32.size(0) == 4 && scale_i32.size(1) == 8 &&
                scale_i32.size(2) >= aligned_tokens && scale_i32.stride(2) == 1 &&
                scale_i32.scalar_type() == at::kInt,
                "vha_tp2_fp8_inv_rope_quant_noz expects int32 scale_i32 [4, 8, >=aligned]");

    const c10::cuda::CUDAGuard guard(o.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((aligned_tokens + 7) / 8));

    auto dispatch_cos = [&](const auto* pos_ptr) {
        using PosT = std::remove_cv_t<std::remove_pointer_t<decltype(pos_ptr)>>;
        if (cos_sin_cache.scalar_type() == at::kFloat) {
            vha_tp2_fp8_inv_rope_quant_noz_kernel<PosT, float><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(o.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(u_t.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
                static_cast<const uint8_t*>(recv_q.data_ptr()),
                recv_sc.data_ptr<float>(),
                pos_ptr,
                cos_sin_cache.data_ptr<float>(),
                static_cast<uint8_t*>(out.data_ptr()),
                scale_i32.data_ptr<int32_t>(),
                num_tokens,
                aligned_tokens,
                o.stride(0),
                o.stride(1),
                cos_sin_cache.stride(0),
                out.stride(0),
                scale_i32.stride(0),
                scale_i32.stride(1)
            );
        } else if (cos_sin_cache.scalar_type() == at::kBFloat16) {
            vha_tp2_fp8_inv_rope_quant_noz_kernel<PosT, __nv_bfloat16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(o.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(u_t.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
                static_cast<const uint8_t*>(recv_q.data_ptr()),
                recv_sc.data_ptr<float>(),
                pos_ptr,
                reinterpret_cast<const __nv_bfloat16*>(cos_sin_cache.data_ptr<at::BFloat16>()),
                static_cast<uint8_t*>(out.data_ptr()),
                scale_i32.data_ptr<int32_t>(),
                num_tokens,
                aligned_tokens,
                o.stride(0),
                o.stride(1),
                cos_sin_cache.stride(0),
                out.stride(0),
                scale_i32.stride(0),
                scale_i32.stride(1)
            );
        } else {
            TORCH_CHECK(false, "vha_tp2_fp8_inv_rope_quant_noz unsupported cos_sin_cache dtype");
        }
    };

    if (positions.scalar_type() == at::kLong) {
        dispatch_cos(positions.data_ptr<int64_t>());
    } else if (positions.scalar_type() == at::kInt) {
        dispatch_cos(positions.data_ptr<int32_t>());
    } else {
        TORCH_CHECK(false, "vha_tp2_fp8_inv_rope_quant_noz positions must be int32 or int64");
    }
    verify_launch("vha_tp2_fp8_inv_rope_quant_noz");
}

void sigmoid_mul_fp8_quant_deepgemm(
    const at::Tensor& x,
    const at::Tensor& gate,
    at::Tensor& out,
    at::Tensor& scale
) {
    TORCH_CHECK(x.is_cuda() && gate.is_cuda() && out.is_cuda() && scale.is_cuda(),
                "sigmoid_mul_fp8_quant_deepgemm requires CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16 &&
                x.stride(-1) == 1 && gate.dim() == 2 && gate.stride(1) == 1,
                "sigmoid_mul_fp8_quant_deepgemm expects BF16 x (2D/3D) and 2D BF16 gate with stride(-1)==1");
    int64_t num_rows = 0;
    int64_t hidden = 0;
    int64_t x_stride_g = 0;
    int64_t x_stride_m = 0;
    int packs_per_group = 0;
    if (x.dim() == 3) {
        const int64_t n_groups = x.size(0);
        num_rows = x.size(1);
        const int64_t group_n = x.size(2);
        hidden = n_groups * group_n;
        TORCH_CHECK((group_n % 512) == 0, "sigmoid_mul_fp8_quant_deepgemm 3D group_n must be % 512 == 0");
        x_stride_g = x.stride(0);
        x_stride_m = x.stride(1);
        packs_per_group = static_cast<int>(group_n / 512);
    } else if (x.dim() == 2) {
        num_rows = x.size(0);
        hidden = x.size(1);
        TORCH_CHECK((hidden % 512) == 0, "sigmoid_mul_fp8_quant_deepgemm hidden must be % 512 == 0");
        x_stride_g = 0;
        x_stride_m = x.stride(0);
        packs_per_group = static_cast<int>(hidden / 512);
    } else {
        TORCH_CHECK(false, "sigmoid_mul_fp8_quant_deepgemm expects 2D or 3D x");
    }
    const int64_t packs = hidden / 512;
    TORCH_CHECK(gate.size(0) == num_rows && gate.size(1) == hidden,
                "sigmoid_mul_fp8_quant_deepgemm gate shape mismatch");
    TORCH_CHECK(out.is_contiguous() && out.dim() == 2 && out.size(0) == num_rows &&
                out.size(1) == hidden && out.element_size() == 1,
                "sigmoid_mul_fp8_quant_deepgemm invalid out");
    TORCH_CHECK(scale.dim() == 2 && scale.size(0) == num_rows && scale.size(1) == packs &&
                scale.stride(0) == 1 && scale.scalar_type() == at::kInt,
                "sigmoid_mul_fp8_quant_deepgemm expects col-major int32 scale [M, H/512]");
    if (num_rows == 0 || packs == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(
        static_cast<unsigned int>(packs),
        static_cast<unsigned int>((num_rows + 7) / 8)
    );
    sigmoid_mul_fp8_quant_deepgemm_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>()),
        static_cast<uint8_t*>(out.data_ptr()),
        scale.data_ptr<int32_t>(),
        num_rows,
        hidden,
        x_stride_g,
        x_stride_m,
        gate.stride(0),
        scale.stride(1),
        packs_per_group
    );
    verify_launch("sigmoid_mul_fp8_quant_deepgemm");
}

void sp_unpack_peer_fp8_dbo(
    int64_t recv_addr,
    at::Tensor& q_peer,
    at::Tensor& s_peer,
    const c10::optional<at::Tensor>& e_full,
    int64_t e_row_offset,
    int64_t q_w,
    int64_t s_w,
    int64_t e_w,
    int64_t in_w
) {
    const int64_t peer_rows = q_peer.size(0);
    if (peer_rows <= 0) {
        return;
    }
    TORCH_CHECK(q_peer.is_cuda() && s_peer.is_cuda(),
                "sp_unpack_peer_fp8_dbo requires CUDA q_peer and s_peer");
    TORCH_CHECK(recv_addr != 0 && (recv_addr & 15LL) == 0LL && (in_w & 3LL) == 0LL && (q_w & 3LL) == 0LL,
                "sp_unpack_peer_fp8_dbo requires 16B-aligned recv_addr, in_w, and q_w");
    TORCH_CHECK(q_peer.is_contiguous() && q_peer.element_size() == 1 &&
                q_peer.nbytes() == static_cast<size_t>(peer_rows * q_w * 4) &&
                (reinterpret_cast<uintptr_t>(q_peer.data_ptr()) & 15u) == 0u,
                "sp_unpack_peer_fp8_dbo invalid q_peer");
    TORCH_CHECK(s_peer.dim() == 2 && s_peer.size(0) == peer_rows && s_peer.size(1) == s_w &&
                s_peer.stride(0) == 1 && s_peer.scalar_type() == at::kInt,
                "sp_unpack_peer_fp8_dbo expects col-major int32 s_peer");

    const bool has_extra = e_full.has_value() && e_full->defined() && e_w > 0;
    uint8_t* e_ptr = nullptr;
    if (has_extra) {
        TORCH_CHECK(e_full->is_cuda() && e_full->is_contiguous() &&
                    static_cast<int64_t>(e_full->nbytes()) >= (e_row_offset + peer_rows) * e_w * 4,
                    "sp_unpack_peer_fp8_dbo invalid e_full");
        e_ptr = static_cast<uint8_t*>(e_full->data_ptr());
        if (((q_w + s_w) & 3LL) == 0LL && (e_w & 3LL) == 0LL) {
            TORCH_CHECK((reinterpret_cast<uintptr_t>(e_ptr) & 15u) == 0u,
                        "sp_unpack_peer_fp8_dbo requires 16B-aligned e_full");
        }
    }

    const c10::cuda::CUDAGuard guard(q_peer.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>((peer_rows + 15) / 16));
    const uint8_t* recv_ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(recv_addr));

    if (has_extra) {
        sp_unpack_peer_fp8_dbo_kernel<true><<<grid, 256, 0, stream>>>(
            recv_ptr,
            static_cast<uint8_t*>(q_peer.data_ptr()),
            s_peer.data_ptr<int32_t>(),
            e_ptr,
            peer_rows,
            s_peer.stride(1),
            e_row_offset,
            static_cast<int>(q_w),
            static_cast<int>(s_w),
            static_cast<int>(e_w),
            static_cast<int>(in_w)
        );
    } else {
        sp_unpack_peer_fp8_dbo_kernel<false><<<grid, 256, 0, stream>>>(
            recv_ptr,
            static_cast<uint8_t*>(q_peer.data_ptr()),
            s_peer.data_ptr<int32_t>(),
            nullptr,
            peer_rows,
            s_peer.stride(1),
            0,
            static_cast<int>(q_w),
            static_cast<int>(s_w),
            0,
            static_cast<int>(in_w)
        );
    }
    verify_launch("sp_unpack_peer_fp8_dbo");
}

void dsa_sparse_mla_extend_bf16(
    const at::Tensor& q,
    const at::Tensor& kv_flat,
    const at::Tensor& indices,
    const at::Tensor& sinks,
    at::Tensor& out_h_major,
    double sm_scale
) {
    const int64_t rows = q.size(0);
    if (rows <= 0) {
        return;
    }
    TORCH_CHECK(q.is_cuda() && kv_flat.is_cuda() && indices.is_cuda() &&
                sinks.is_cuda() && out_h_major.is_cuda(),
                "dsa_sparse_mla_extend_bf16 requires CUDA tensors");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == 32 && q.size(2) == 576 &&
                q.stride(2) == 1 && q.scalar_type() == at::kBFloat16 &&
                (reinterpret_cast<uintptr_t>(q.data_ptr()) & 3u) == 0u &&
                (q.stride(0) & 1) == 0 && (q.stride(1) & 1) == 0,
                "dsa_sparse_mla_extend_bf16 expects BF16 q [rows, 32, 576]");
    TORCH_CHECK(kv_flat.dim() == 2 && kv_flat.size(1) >= 64 * 656 &&
                kv_flat.stride(1) == 1 && kv_flat.scalar_type() == at::kByte &&
                (reinterpret_cast<uintptr_t>(kv_flat.data_ptr()) & 15u) == 0u &&
                (kv_flat.stride(0) & 15) == 0,
                "dsa_sparse_mla_extend_bf16 expects 16B-aligned uint8 kv_flat [num_pages, >=41984]");
    TORCH_CHECK(indices.dim() == 2 && indices.size(0) == rows &&
                indices.stride(1) == 1 && indices.scalar_type() == at::kInt,
                "dsa_sparse_mla_extend_bf16 expects int32 indices [rows, capacity]");
    TORCH_CHECK(sinks.is_contiguous() && sinks.numel() == 32 && sinks.scalar_type() == at::kFloat,
                "dsa_sparse_mla_extend_bf16 expects contiguous float32 sinks [32]");
    TORCH_CHECK(out_h_major.is_contiguous() && out_h_major.dim() == 3 &&
                out_h_major.size(0) == 32 && out_h_major.size(1) == rows && out_h_major.size(2) == 512 &&
                out_h_major.scalar_type() == at::kBFloat16 &&
                (reinterpret_cast<uintptr_t>(out_h_major.data_ptr()) & 15u) == 0u,
                "dsa_sparse_mla_extend_bf16 expects contiguous 16B-aligned BF16 out_h_major [32, rows, 512]");

    const c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned int>(rows));
    const float scale_log2 = static_cast<float>(sm_scale * 1.4426950408889634);

    static int mode_cached = -1;
    int mode = mode_cached;
    const char* env_m = std::getenv("SPARK_ERNIE_DSA_SM121_MODE");
    if (env_m != nullptr) {
        mode = (env_m[0] == '2') ? 2 : ((env_m[0] == '1') ? 1 : 3);
    } else if (mode < 0) {
        mode_cached = 3;
        mode = 3;
    }

    if (mode == 3) {
        constexpr int kDynSmem64 = static_cast<int>(sizeof(DsaBi64QRegSmem));
        static int attr_set_dev64 = -1;
        const int dev = q.get_device();
        if (attr_set_dev64 != dev) {
            cudaError_t aerr = cudaFuncSetAttribute(
                dsa_sparse_mla_extend_bf16_bi64_qreg_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kDynSmem64
            );
            TORCH_CHECK(aerr == cudaSuccess,
                        "dsa_sparse_mla_extend_bf16_bi64_qreg_kernel smem attr error: ",
                        cudaGetErrorString(aerr));
            attr_set_dev64 = dev;
        }
        dsa_sparse_mla_extend_bf16_bi64_qreg_kernel<<<grid, 256, kDynSmem64, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            kv_flat.data_ptr<uint8_t>(),
            indices.data_ptr<int32_t>(),
            sinks.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out_h_major.data_ptr<at::BFloat16>()),
            rows,
            kv_flat.size(0),
            kv_flat.stride(0),
            q.stride(0),
            q.stride(1),
            indices.stride(0),
            static_cast<int>(indices.size(1)),
            scale_log2
        );
    } else if (mode == 1) {
        constexpr int kDynSmem = static_cast<int>(sizeof(DsaQSharedSmem));
        static int attr_set_dev = -1;
        const int dev = q.get_device();
        if (attr_set_dev != dev) {
            cudaError_t aerr = cudaFuncSetAttribute(
                dsa_sparse_mla_extend_bf16_qshared_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kDynSmem
            );
            TORCH_CHECK(aerr == cudaSuccess,
                        "dsa_sparse_mla_extend_bf16_qshared_kernel smem attr error: ",
                        cudaGetErrorString(aerr));
            attr_set_dev = dev;
        }
        dsa_sparse_mla_extend_bf16_qshared_kernel<<<grid, 256, kDynSmem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            kv_flat.data_ptr<uint8_t>(),
            indices.data_ptr<int32_t>(),
            sinks.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out_h_major.data_ptr<at::BFloat16>()),
            rows,
            kv_flat.size(0),
            kv_flat.stride(0),
            q.stride(0),
            q.stride(1),
            indices.stride(0),
            static_cast<int>(indices.size(1)),
            scale_log2
        );
    } else {
        dsa_sparse_mla_extend_bf16_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            kv_flat.data_ptr<uint8_t>(),
            indices.data_ptr<int32_t>(),
            sinks.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out_h_major.data_ptr<at::BFloat16>()),
            rows,
            kv_flat.size(0),
            kv_flat.stride(0),
            q.stride(0),
            q.stride(1),
            indices.stride(0),
            static_cast<int>(indices.size(1)),
            scale_log2
        );
    }
    verify_launch("dsa_sparse_mla_extend_bf16");
}

void mhc_sp_fused_post_pre_rmsnorm_fp8(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& x1,
    const c10::optional<at::Tensor>& x2,
    const at::Tensor& r_in,
    at::Tensor& r_out,
    const at::Tensor& post_prev,
    const at::Tensor& comb_prev,
    const at::Tensor& fn_packed,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_weight,
    at::Tensor& post_out,
    at::Tensor& comb_out,
    at::Tensor& layer_out,
    at::Tensor& p_scratch,
    at::Tensor& s_scratch,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    double norm_eps,
    int64_t send_addr,
    const c10::optional<at::Tensor>& q_mine,
    const c10::optional<at::Tensor>& s_mine,
    int64_t my_rows,
    int64_t out_w_i32,
    bool emit_bf16,
    int64_t tile_rows
) {
    TORCH_CHECK(x.is_cuda() && r_in.is_cuda() && r_out.is_cuda() &&
                post_prev.is_cuda() && comb_prev.is_cuda() && fn_packed.is_cuda() &&
                hc_scale.is_cuda() && hc_base.is_cuda() && norm_weight.is_cuda() &&
                post_out.is_cuda() && comb_out.is_cuda() && layer_out.is_cuda() &&
                p_scratch.is_cuda() && s_scratch.is_cuda(),
                "mhc_sp_fused_post_pre_rmsnorm_fp8 requires CUDA tensors");
    const int64_t num_tokens = x.size(0);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 4096 && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
                "mhc_sp_fused_post_pre_rmsnorm_fp8 expects contiguous BF16 x [M, 4096]");
    TORCH_CHECK(r_in.is_contiguous() && r_in.scalar_type() == at::kBFloat16 &&
                r_in.numel() == num_tokens * 16384 &&
                r_out.is_contiguous() && r_out.scalar_type() == at::kBFloat16 &&
                r_out.numel() == num_tokens * 16384,
                "mhc_sp_fused_post_pre_rmsnorm_fp8 expects contiguous BF16 r_in/r_out [M, 4, 4096]");
    TORCH_CHECK(post_prev.is_contiguous() && post_prev.scalar_type() == at::kFloat &&
                post_prev.numel() == num_tokens * 4 &&
                comb_prev.is_contiguous() && comb_prev.scalar_type() == at::kFloat &&
                comb_prev.numel() == num_tokens * 16,
                "mhc_sp_fused_post_pre_rmsnorm_fp8 expects contiguous float32 post_prev/comb_prev");
    TORCH_CHECK(fn_packed.is_contiguous() && fn_packed.scalar_type() == at::kBFloat16 &&
                fn_packed.numel() == 16 * 4 * 4 * 2 * 24 * 64,
                "mhc_sp_fused_post_pre_rmsnorm_fp8 expects packed BF16 fn_packed");
    TORCH_CHECK(hc_scale.is_contiguous() && hc_scale.scalar_type() == at::kFloat && hc_scale.numel() == 3 &&
                hc_base.is_contiguous() && hc_base.scalar_type() == at::kFloat && hc_base.numel() == 24 &&
                norm_weight.is_contiguous() && norm_weight.scalar_type() == at::kBFloat16 && norm_weight.numel() == 4096,
                "mhc_sp_fused_post_pre_rmsnorm_fp8 invalid hc_scale/hc_base/norm_weight");
    TORCH_CHECK(post_out.is_contiguous() && post_out.scalar_type() == at::kFloat && post_out.numel() == num_tokens * 4 &&
                comb_out.is_contiguous() && comb_out.scalar_type() == at::kFloat && comb_out.numel() == num_tokens * 16 &&
                layer_out.is_contiguous() && layer_out.scalar_type() == at::kBFloat16 && layer_out.numel() == num_tokens * 4096,
                "mhc_sp_fused_post_pre_rmsnorm_fp8 invalid output shapes");
    TORCH_CHECK(tile_rows > 0 && tile_rows <= 1024, "mhc_sp_fused_post_pre_rmsnorm_fp8 invalid tile_rows");
    TORCH_CHECK(p_scratch.is_contiguous() && p_scratch.scalar_type() == at::kFloat &&
                p_scratch.numel() >= 16 * tile_rows * 24 &&
                s_scratch.is_contiguous() && s_scratch.scalar_type() == at::kFloat &&
                s_scratch.numel() >= 16 * tile_rows,
                "mhc_sp_fused_post_pre_rmsnorm_fp8 scratch too small for tile_rows");
    if (num_tokens == 0) {
        return;
    }

    const bool has_extra = x1.has_value() && x1->defined() && x2.has_value() && x2->defined();
    const __nv_bfloat16* x1_ptr = nullptr;
    const __nv_bfloat16* x2_ptr = nullptr;
    if (has_extra) {
        TORCH_CHECK(x1->is_cuda() && x1->is_contiguous() && x1->scalar_type() == at::kBFloat16 &&
                    x1->numel() == num_tokens * 4096 &&
                    x2->is_cuda() && x2->is_contiguous() && x2->scalar_type() == at::kBFloat16 &&
                    x2->numel() == num_tokens * 4096,
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 invalid extra_pair");
        x1_ptr = reinterpret_cast<const __nv_bfloat16*>(x1->data_ptr<at::BFloat16>());
        x2_ptr = reinterpret_cast<const __nv_bfloat16*>(x2->data_ptr<at::BFloat16>());
    }

    const bool fuse_dbo = (send_addr != 0);
    const bool fuse_local_fp8 = (!fuse_dbo && q_mine.has_value() && q_mine->defined());
    const bool fuse_fp8 = (fuse_dbo || fuse_local_fp8);
    uint8_t* slot_ptr = nullptr;
    uint8_t* q_mine_ptr = nullptr;
    int32_t* s_mine_ptr = nullptr;
    int64_t s_mine_stride_col = 0;
    if (fuse_dbo) {
        TORCH_CHECK((send_addr & 15LL) == 0LL && out_w_i32 >= 1032 && (out_w_i32 % 4) == 0,
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 invalid send_addr/out_w_i32");
        TORCH_CHECK(q_mine.has_value() && q_mine->defined(),
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 requires q_mine when send_addr != 0");
        slot_ptr = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(send_addr));
    }
    if (fuse_fp8) {
        TORCH_CHECK(s_mine.has_value() && s_mine->defined(),
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 requires s_mine when q_mine is provided");
        TORCH_CHECK(my_rows >= 0 && my_rows <= num_tokens,
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 invalid my_rows");
        TORCH_CHECK(q_mine->is_cuda() && q_mine->is_contiguous() && q_mine->element_size() == 1 &&
                    q_mine->dim() == 2 && q_mine->size(0) == my_rows && q_mine->size(1) == 4096,
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 invalid q_mine");
        TORCH_CHECK(s_mine->is_cuda() && s_mine->scalar_type() == at::kInt &&
                    s_mine->dim() == 2 && s_mine->size(0) == my_rows && s_mine->size(1) == 8 &&
                    s_mine->stride(0) == 1,
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 expects col-major int32 s_mine [my_rows, 8]");
        q_mine_ptr = static_cast<uint8_t*>(q_mine->data_ptr());
        s_mine_ptr = s_mine->data_ptr<int32_t>();
        s_mine_stride_col = s_mine->stride(1);
    }

    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    const __nv_bfloat16* x_p = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const __nv_bfloat16* rin_p = reinterpret_cast<const __nv_bfloat16*>(r_in.data_ptr<at::BFloat16>());
    __nv_bfloat16* rout_p = reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr<at::BFloat16>());
    const float* post_in_p = post_prev.data_ptr<float>();
    const float* comb_in_p = comb_prev.data_ptr<float>();
    const __nv_bfloat16* fn_p = reinterpret_cast<const __nv_bfloat16*>(fn_packed.data_ptr<at::BFloat16>());
    const float* scale_p = hc_scale.data_ptr<float>();
    const float* base_p = hc_base.data_ptr<float>();
    const __nv_bfloat16* nw_p = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    float* post_out_p = post_out.data_ptr<float>();
    float* comb_out_p = comb_out.data_ptr<float>();
    __nv_bfloat16* layer_out_p = reinterpret_cast<__nv_bfloat16*>(layer_out.data_ptr<at::BFloat16>());
    float* p_scr = p_scratch.data_ptr<float>();
    float* s_scr = s_scratch.data_ptr<float>();

    const float rms_eps_f = static_cast<float>(rms_eps);
    const float pre_eps_f = static_cast<float>(hc_pre_eps);
    const float sk_eps_f = static_cast<float>(hc_sinkhorn_eps);
    const float post_mult_f = static_cast<float>(hc_post_mult_value);
    const int sk_rep_i = static_cast<int>(sinkhorn_repeat);
    const float norm_eps_f = static_cast<float>(norm_eps);

    const char* env_coop = std::getenv("SPARK_ERNIE_MHC_COOP_GRID");
    const bool allow_coop = (env_coop != nullptr && env_coop[0] == '1');
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_status);
    if (allow_coop && cap_status == cudaStreamCaptureStatusNone) {
        const int dev = x.get_device();
        static uint32_t* coop_bars[16] = {nullptr};
        uint32_t* bar_ptr = (dev >= 0 && dev < 16) ? coop_bars[dev] : nullptr;
        if (bar_ptr == nullptr && dev >= 0 && dev < 16) {
            if (cudaMalloc(&bar_ptr, 64) == cudaSuccess &&
                cudaMemset(bar_ptr, 0, 64) == cudaSuccess) {
                coop_bars[dev] = bar_ptr;
            } else {
                cudaGetLastError();
                bar_ptr = nullptr;
            }
        }
        if (bar_ptr != nullptr) {
            bool launched = false;
            auto dispatch_coop = [&](auto extra_tag) {
                constexpr bool kExtra = decltype(extra_tag)::value;
                if (fuse_dbo) {
                    if (emit_bf16) {
                        launched = try_launch_mhc_sp_coop<kExtra, true, true, true>(
                            dev, stream, x_p, x1_ptr, x2_ptr, rin_p, post_in_p, comb_in_p, fn_p,
                            rout_p, p_scr, s_scr, scale_p, base_p, nw_p, post_out_p, comb_out_p,
                            layer_out_p, slot_ptr, q_mine_ptr, s_mine_ptr, bar_ptr,
                            num_tokens, tile_rows, my_rows, out_w_i32, s_mine_stride_col,
                            rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                        );
                    } else {
                        launched = try_launch_mhc_sp_coop<kExtra, true, true, false>(
                            dev, stream, x_p, x1_ptr, x2_ptr, rin_p, post_in_p, comb_in_p, fn_p,
                            rout_p, p_scr, s_scr, scale_p, base_p, nw_p, post_out_p, comb_out_p,
                            layer_out_p, slot_ptr, q_mine_ptr, s_mine_ptr, bar_ptr,
                            num_tokens, tile_rows, my_rows, out_w_i32, s_mine_stride_col,
                            rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                        );
                    }
                } else if (fuse_local_fp8) {
                    if (emit_bf16) {
                        launched = try_launch_mhc_sp_coop<kExtra, true, false, true>(
                            dev, stream, x_p, x1_ptr, x2_ptr, rin_p, post_in_p, comb_in_p, fn_p,
                            rout_p, p_scr, s_scr, scale_p, base_p, nw_p, post_out_p, comb_out_p,
                            layer_out_p, nullptr, q_mine_ptr, s_mine_ptr, bar_ptr,
                            num_tokens, tile_rows, my_rows, 0, s_mine_stride_col,
                            rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                        );
                    } else {
                        launched = try_launch_mhc_sp_coop<kExtra, true, false, false>(
                            dev, stream, x_p, x1_ptr, x2_ptr, rin_p, post_in_p, comb_in_p, fn_p,
                            rout_p, p_scr, s_scr, scale_p, base_p, nw_p, post_out_p, comb_out_p,
                            layer_out_p, nullptr, q_mine_ptr, s_mine_ptr, bar_ptr,
                            num_tokens, tile_rows, my_rows, 0, s_mine_stride_col,
                            rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                        );
                    }
                } else {
                    launched = try_launch_mhc_sp_coop<kExtra, false, false, true>(
                        dev, stream, x_p, x1_ptr, x2_ptr, rin_p, post_in_p, comb_in_p, fn_p,
                        rout_p, p_scr, s_scr, scale_p, base_p, nw_p, post_out_p, comb_out_p,
                        layer_out_p, nullptr, nullptr, nullptr, bar_ptr,
                        num_tokens, tile_rows, 0, 0, 0,
                        rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                    );
                }
            };
            if (has_extra) {
                dispatch_coop(std::true_type{});
            } else {
                dispatch_coop(std::false_type{});
            }
            if (launched) {
                verify_launch("mhc_sp_fused_post_pre_rmsnorm_fp8_coop");
                return;
            }
        }
    }

    const char* env_pdl = std::getenv("SPARK_ERNIE_MHC_PDL");
    const bool allow_pdl =
        (env_pdl == nullptr || env_pdl[0] != '0') &&
        (cap_status == cudaStreamCaptureStatusNone) &&
        (tile_rows > 0 && tile_rows <= 1024);

    float* p_bufs[2] = {p_scr, p_scr};
    float* s_bufs[2] = {s_scr, s_scr};
    bool use_pdl = false;
    if (allow_pdl) {
        const int dev = x.get_device();
        static float* pdl_ping_bufs[16] = {nullptr};
        if (dev >= 0 && dev < 16) {
            float* buf = pdl_ping_bufs[dev];
            // 2 slots * (16 * 1024 * 24 + 16 * 1024) floats = 819,200 floats (~3.125 MiB)
            constexpr size_t kSlotP = 16ull * 1024ull * 24ull;
            constexpr size_t kSlotS = 16ull * 1024ull;
            constexpr size_t kTotalFloats = 2ull * (kSlotP + kSlotS);
            if (buf == nullptr) {
                if (cudaMalloc(&buf, kTotalFloats * sizeof(float)) == cudaSuccess) {
                    pdl_ping_bufs[dev] = buf;
                } else {
                    cudaGetLastError();
                    buf = nullptr;
                }
            }
            if (buf != nullptr) {
                p_bufs[0] = buf;
                s_bufs[0] = buf + kSlotP;
                p_bufs[1] = buf + (kSlotP + kSlotS);
                s_bufs[1] = buf + (kSlotP + kSlotS) + kSlotP;
                use_pdl = true;
            }
        }
    }

    auto launch_pdl_kernel = [&](auto kern, dim3 grid, dim3 block, bool programmatic, auto... kargs) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        if (programmatic) {
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
        } else {
            cfg.attrs = nullptr;
            cfg.numAttrs = 0;
        }
        cudaError_t err = cudaLaunchKernelEx(&cfg, kern, kargs...);
        TORCH_CHECK(err == cudaSuccess, "mHC PDL cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
    };

    int tile_idx = 0;
    for (int64_t s = 0; s < num_tokens; s += tile_rows, ++tile_idx) {
        const int n = static_cast<int>(std::min<int64_t>(tile_rows, num_tokens - s));
        const bool has_next = (s + tile_rows < num_tokens);
        const dim3 post_grid(16u, static_cast<unsigned int>((n + 15) / 16));
        float* cur_p = p_bufs[tile_idx & 1];
        float* cur_s = s_bufs[tile_idx & 1];

        if (use_pdl) {
            const bool dep_from_prev = (tile_idx > 0);
            if (has_extra) {
                launch_pdl_kernel(
                    mhc_sp_post_project_bf16x2_kernel<true, true>, post_grid, dim3(128u), dep_from_prev,
                    x_p + s * 4096, x1_ptr + s * 4096, x2_ptr + s * 4096, rin_p + s * 16384,
                    post_in_p + s * 4, comb_in_p + s * 16, fn_p, rout_p + s * 16384, cur_p, cur_s, n
                );
            } else {
                launch_pdl_kernel(
                    mhc_sp_post_project_bf16x2_kernel<false, true>, post_grid, dim3(128u), dep_from_prev,
                    x_p + s * 4096, static_cast<const __nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr),
                    rin_p + s * 16384, post_in_p + s * 4, comb_in_p + s * 16, fn_p, rout_p + s * 16384, cur_p, cur_s, n
                );
            }
        } else {
            if (has_extra) {
                mhc_sp_post_project_bf16x2_kernel<true, false><<<post_grid, 128, 0, stream>>>(
                    x_p + s * 4096, x1_ptr + s * 4096, x2_ptr + s * 4096, rin_p + s * 16384,
                    post_in_p + s * 4, comb_in_p + s * 16, fn_p, rout_p + s * 16384, cur_p, cur_s, n
                );
            } else {
                mhc_sp_post_project_bf16x2_kernel<false, false><<<post_grid, 128, 0, stream>>>(
                    x_p + s * 4096, nullptr, nullptr, rin_p + s * 16384,
                    post_in_p + s * 4, comb_in_p + s * 16, fn_p, rout_p + s * 16384, cur_p, cur_s, n
                );
            }
        }

        const dim3 pre_grid(static_cast<unsigned int>(n));
        auto dispatch_pre = [&](auto wait_tag, auto launch_tag) {
            constexpr bool kW = decltype(wait_tag)::value;
            constexpr bool kL = decltype(launch_tag)::value;
            if (fuse_dbo) {
                if (emit_bf16) {
                    launch_pdl_kernel(
                        mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<true, true, true, kW, kL>, pre_grid, dim3(256u), kW,
                        cur_p, cur_s, scale_p, base_p, static_cast<const __nv_bfloat16*>(rout_p + s * 16384), nw_p,
                        post_out_p + s * 4, comb_out_p + s * 16, layer_out_p + s * 4096,
                        slot_ptr, q_mine_ptr, s_mine_ptr, s, my_rows, out_w_i32, s_mine_stride_col,
                        n, rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                    );
                } else {
                    launch_pdl_kernel(
                        mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<true, true, false, kW, kL>, pre_grid, dim3(256u), kW,
                        cur_p, cur_s, scale_p, base_p, static_cast<const __nv_bfloat16*>(rout_p + s * 16384), nw_p,
                        post_out_p + s * 4, comb_out_p + s * 16, layer_out_p + s * 4096,
                        slot_ptr, q_mine_ptr, s_mine_ptr, s, my_rows, out_w_i32, s_mine_stride_col,
                        n, rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                    );
                }
            } else if (fuse_local_fp8) {
                if (emit_bf16) {
                    launch_pdl_kernel(
                        mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<true, false, true, kW, kL>, pre_grid, dim3(256u), kW,
                        cur_p, cur_s, scale_p, base_p, static_cast<const __nv_bfloat16*>(rout_p + s * 16384), nw_p,
                        post_out_p + s * 4, comb_out_p + s * 16, layer_out_p + s * 4096,
                        static_cast<uint8_t*>(nullptr), q_mine_ptr, s_mine_ptr, s, my_rows, int64_t{0}, s_mine_stride_col,
                        n, rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                    );
                } else {
                    launch_pdl_kernel(
                        mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<true, false, false, kW, kL>, pre_grid, dim3(256u), kW,
                        cur_p, cur_s, scale_p, base_p, static_cast<const __nv_bfloat16*>(rout_p + s * 16384), nw_p,
                        post_out_p + s * 4, comb_out_p + s * 16, layer_out_p + s * 4096,
                        static_cast<uint8_t*>(nullptr), q_mine_ptr, s_mine_ptr, s, my_rows, int64_t{0}, s_mine_stride_col,
                        n, rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                    );
                }
            } else {
                launch_pdl_kernel(
                    mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<false, false, true, kW, kL>, pre_grid, dim3(256u), kW,
                    cur_p, cur_s, scale_p, base_p, static_cast<const __nv_bfloat16*>(rout_p + s * 16384), nw_p,
                    post_out_p + s * 4, comb_out_p + s * 16, layer_out_p + s * 4096,
                    static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), static_cast<int32_t*>(nullptr),
                    s, int64_t{0}, int64_t{0}, int64_t{0},
                    n, rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                );
            }
        };

        if (use_pdl) {
            if (has_next) {
                dispatch_pre(std::true_type{}, std::true_type{});
            } else {
                dispatch_pre(std::true_type{}, std::false_type{});
            }
        } else {
            dispatch_pre(std::false_type{}, std::false_type{});
        }
    }
    verify_launch("mhc_sp_fused_post_pre_rmsnorm_fp8");
}

__global__ void __launch_bounds__(512, 1) build_moe_w2_window_tiles_kernel(
    const int32_t* __restrict__ order_ptr,
    const int32_t* __restrict__ num_tiles_ptr,
    int block_m,
    int topk,
    int split_row,
    int32_t* __restrict__ tiles_lo,
    int32_t* __restrict__ tiles_hi,
    int32_t* __restrict__ win_counts
) {
    __shared__ int smWarpLo[16];
    __shared__ int smWarpHi[16];

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;

    const int total_tiles = num_tiles_ptr[0];
    int base_lo = 0;
    int base_hi = 0;

    for (int b = 0; b < total_tiles; b += 512) {
        const int t = b + tx;
        bool has_lo = false;
        bool has_hi = false;
        if (t < total_tiles) {
            const int32_t* tile_ord = order_ptr + static_cast<int64_t>(t) * block_m;
            if (((block_m & 3) == 0) && ((reinterpret_cast<uintptr_t>(tile_ord) & 15u) == 0u)) {
                const int4* v4 = reinterpret_cast<const int4*>(tile_ord);
                const int n4 = block_m >> 2;
                for (int i = 0; i < n4; ++i) {
                    const int4 q = v4[i];
                    if (q.x >= 0) { if ((q.x / topk) < split_row) has_lo = true; else has_hi = true; }
                    if (q.y >= 0) { if ((q.y / topk) < split_row) has_lo = true; else has_hi = true; }
                    if (q.z >= 0) { if ((q.z / topk) < split_row) has_lo = true; else has_hi = true; }
                    if (q.w >= 0) { if ((q.w / topk) < split_row) has_lo = true; else has_hi = true; }
                    if (has_lo && has_hi) break;
                }
            } else {
                for (int i = 0; i < block_m; ++i) {
                    const int r = tile_ord[i];
                    if (r >= 0) {
                        if ((r / topk) < split_row) has_lo = true;
                        else has_hi = true;
                        if (has_lo && has_hi) break;
                    }
                }
            }
        }

        const uint32_t m_lo = __ballot_sync(0xffffffffu, has_lo);
        const uint32_t m_hi = __ballot_sync(0xffffffffu, has_hi);
        const int l_off_lo = __popc(m_lo & lane_mask);
        const int l_off_hi = __popc(m_hi & lane_mask);
        if (lane == 31) {
            smWarpLo[warp] = __popc(m_lo);
            smWarpHi[warp] = __popc(m_hi);
        }
        __syncthreads();

        int w_lo = (lane < 16) ? smWarpLo[lane] : 0;
        int w_hi = (lane < 16) ? smWarpHi[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int n_lo = __shfl_up_sync(0xffffffffu, w_lo, off);
            const int n_hi = __shfl_up_sync(0xffffffffu, w_hi, off);
            if (lane >= off) {
                w_lo += n_lo;
                w_hi += n_hi;
            }
        }
        const int w_off_lo = (warp > 0) ? __shfl_sync(0xffffffffu, w_lo, warp - 1) : 0;
        const int w_off_hi = (warp > 0) ? __shfl_sync(0xffffffffu, w_hi, warp - 1) : 0;
        const int batch_lo = __shfl_sync(0xffffffffu, w_lo, 15);
        const int batch_hi = __shfl_sync(0xffffffffu, w_hi, 15);

        if (has_lo) {
            tiles_lo[base_lo + w_off_lo + l_off_lo] = t;
        }
        if (has_hi) {
            tiles_hi[base_hi + w_off_hi + l_off_hi] = t;
        }
        base_lo += batch_lo;
        base_hi += batch_hi;
        __syncthreads();
    }

    if (tx == 0) {
        win_counts[0] = base_lo;
        win_counts[1] = base_hi;
    }
}

void build_moe_w2_window_tiles(
    const at::Tensor& order,
    const at::Tensor& num_tiles,
    int64_t block_m,
    int64_t topk,
    int64_t split_row,
    at::Tensor& tiles_lo,
    at::Tensor& tiles_hi,
    at::Tensor& win_counts
) {
    TORCH_CHECK(order.is_cuda() && num_tiles.is_cuda() &&
                tiles_lo.is_cuda() && tiles_hi.is_cuda() && win_counts.is_cuda(),
                "build_moe_w2_window_tiles requires CUDA tensors");
    TORCH_CHECK(order.is_contiguous() && order.scalar_type() == at::kInt &&
                num_tiles.is_contiguous() && num_tiles.scalar_type() == at::kInt &&
                tiles_lo.is_contiguous() && tiles_lo.scalar_type() == at::kInt &&
                tiles_hi.is_contiguous() && tiles_hi.scalar_type() == at::kInt &&
                win_counts.is_contiguous() && win_counts.scalar_type() == at::kInt &&
                win_counts.numel() >= 2,
                "build_moe_w2_window_tiles expects contiguous int32 tensors");
    const c10::cuda::CUDAGuard guard(order.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    build_moe_w2_window_tiles_kernel<<<1, 512, 0, stream>>>(
        order.data_ptr<int32_t>(),
        num_tiles.data_ptr<int32_t>(),
        static_cast<int>(block_m),
        static_cast<int>(topk),
        static_cast<int>(split_row),
        tiles_lo.data_ptr<int32_t>(),
        tiles_hi.data_ptr<int32_t>(),
        win_counts.data_ptr<int32_t>()
    );
    verify_launch("build_moe_w2_window_tiles");
}

}  // namespace

TORCH_LIBRARY(ernie55_sm121, m) {
    m.def("split_sigmoid_sum(Tensor logits, Tensor(a!) out) -> ()");
    m.def("topk10_routing(Tensor scores, Tensor bias, Tensor scale, Tensor? is_padding, bool renormalize, Tensor(a!) weights, Tensor(b!) ids) -> ()");
    m.def("fused_split_sigmoid_topk10_routing(Tensor logits, Tensor bias, Tensor scale, Tensor? is_padding, bool renormalize, Tensor(a!) weights, Tensor(b!) ids) -> ()");
    m.def("mxfp4_markov_greedy_pairs(Tensor markov_embed, Tensor w_q4, Tensor w_sf, Tensor base_logits, int vocab, int vocab_start, bool top2, Tensor(a!) partial_values, Tensor(b!) partial_indices, Tensor(c!) pairs) -> ()");
    m.def("inv_rope_mxfp8_cast(Tensor o, Tensor positions, Tensor cos_sin_cache, Tensor(a!) out_q, Tensor(b!) out_sf) -> ()");
    m.def("gated_mxfp8_cast(Tensor z, Tensor gate, Tensor(a!) out_q, Tensor(b!) out_sf, bool apply_sigmoid) -> ()");
    m.def("situ_mxfp8_cast(Tensor gate_up, Tensor(a!) out_q, Tensor(b!) out_sf, float beta, float linear_beta, bool clamp_up) -> ()");
    m.def("rmsnorm_mxfp8_cast(Tensor x, Tensor weight, Tensor(a!) out_q, Tensor(b!) out_sf, float eps) -> ()");
    m.def("vocab_embed_masked_bf16(Tensor input_ids, Tensor weight, Tensor(a!) dst, int vocab_start, int vocab_end, int valid_rows) -> ()");
    m.def("rmsnorm_fp8_quant_deepgemm(Tensor x, Tensor weight, Tensor(a!) q_out, Tensor(b!) s_out, float eps) -> ()");
    m.def("situ_mul_fp8_quant_deepgemm(Tensor gu, Tensor(a!) q_out, Tensor(b!) s_out, float beta, float linear_beta, bool clamp_up) -> ()");
    m.def("mhc_post_mean_bf16(Tensor x, Tensor residual, Tensor post_mix, Tensor comb_mix, Tensor(a!) out) -> ()");
    m.def("roce_stage_v4(Tensor src, int send_addr, int n_packs) -> ()");
    m.def("roce_copy_sys_to_gpu_v4(int recv_addr, Tensor(a!) dst, int n_packs) -> ()");
    m.def("roce_add_sys_bf16_v4(Tensor mine, int recv_addr, Tensor(a!) out, int n_packs) -> ()");
    m.def("prepare_mhc_fn_bf16x2(Tensor fn_fp32) -> Tensor");
    m.def("mhc_sp_fused_post_pre_rmsnorm_fp8(Tensor x, Tensor? x1, Tensor? x2, Tensor r_in, Tensor(a!) r_out, Tensor post_prev, Tensor comb_prev, Tensor fn_packed, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, Tensor(b!) post_out, Tensor(c!) comb_out, Tensor(d!) layer_out, Tensor(e!) p_scratch, Tensor(f!) s_scratch, float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult_value, int sinkhorn_repeat, float norm_eps, int send_addr, Tensor(g!)? q_mine, Tensor(h!)? s_mine, int my_rows, int out_w_i32, bool emit_bf16, int tile_rows) -> ()");
    m.def("vha_tp2_fp8_inv_rope_quant_noz(Tensor o, Tensor u_t, Tensor v, Tensor recv_q, Tensor recv_sc, Tensor positions, Tensor cos_sin_cache, Tensor(a!) out, Tensor(b!) scale_i32, int num_tokens, int aligned_tokens) -> ()");
    m.def("sigmoid_mul_fp8_quant_deepgemm(Tensor x, Tensor gate, Tensor(a!) out, Tensor(b!) scale) -> ()");
    m.def("sp_unpack_peer_fp8_dbo(int recv_addr, Tensor(a!) q_peer, Tensor(b!) s_peer, Tensor(c!)? e_full, int e_row_offset, int q_w, int s_w, int e_w, int in_w) -> ()");
    m.def("dsa_sparse_mla_extend_bf16(Tensor q, Tensor kv_flat, Tensor indices, Tensor sinks, Tensor(a!) out_h_major, float sm_scale) -> ()");
    m.def("build_moe_w2_window_tiles(Tensor order, Tensor num_tiles, int block_m, int topk, int split_row, Tensor(a!) tiles_lo, Tensor(b!) tiles_hi, Tensor(c!) win_counts) -> ()");
}

TORCH_LIBRARY_IMPL(ernie55_sm121, CUDA, m) {
    m.impl("split_sigmoid_sum", &split_sigmoid_sum);
    m.impl("topk10_routing", &topk10_routing);
    m.impl("fused_split_sigmoid_topk10_routing", &fused_split_sigmoid_topk10_routing);
    m.impl("mxfp4_markov_greedy_pairs", &mxfp4_markov_greedy_pairs);
    m.impl("inv_rope_mxfp8_cast", &inv_rope_mxfp8_cast);
    m.impl("gated_mxfp8_cast", &gated_mxfp8_cast);
    m.impl("situ_mxfp8_cast", &situ_mxfp8_cast);
    m.impl("rmsnorm_mxfp8_cast", &rmsnorm_mxfp8_cast);
    m.impl("vocab_embed_masked_bf16", &vocab_embed_masked_bf16);
    m.impl("rmsnorm_fp8_quant_deepgemm", &rmsnorm_fp8_quant_deepgemm);
    m.impl("situ_mul_fp8_quant_deepgemm", &situ_mul_fp8_quant_deepgemm);
    m.impl("mhc_post_mean_bf16", &mhc_post_mean_bf16);
    m.impl("roce_stage_v4", &roce_stage_v4);
    m.impl("roce_copy_sys_to_gpu_v4", &roce_copy_sys_to_gpu_v4);
    m.impl("roce_add_sys_bf16_v4", &roce_add_sys_bf16_v4);
    m.impl("prepare_mhc_fn_bf16x2", &prepare_mhc_fn_bf16x2);
    m.impl("mhc_sp_fused_post_pre_rmsnorm_fp8", &mhc_sp_fused_post_pre_rmsnorm_fp8);
    m.impl("vha_tp2_fp8_inv_rope_quant_noz", &vha_tp2_fp8_inv_rope_quant_noz);
    m.impl("sigmoid_mul_fp8_quant_deepgemm", &sigmoid_mul_fp8_quant_deepgemm);
    m.impl("sp_unpack_peer_fp8_dbo", &sp_unpack_peer_fp8_dbo);
    m.impl("dsa_sparse_mla_extend_bf16", &dsa_sparse_mla_extend_bf16);
    m.impl("build_moe_w2_window_tiles", &build_moe_w2_window_tiles);
}

}  // namespace ernie55_sm121
