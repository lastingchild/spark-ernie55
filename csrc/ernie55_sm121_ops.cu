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

template <bool HAS_EXTRA_PAIR>
__global__ void __launch_bounds__(128, 3) mhc_sp_post_project_bf16x2_kernel(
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
    // Grid: (16 splits, ceil(m_tile / 16)) -> sp = blockIdx.x, by = blockIdx.y for L2 & DRAM row locality!
    // Block: 128 threads (4 warps), BLOCK_H = 128, STEPS_PER_SPLIT = 2.
    // Static SMEM = 16384 (smA[4]) + 12288 (smF) + 256 (smPost) + 1024 (smComb) = 29952 B (29.25 KiB -> 3 CTAs/SM).
    // r0..r3/x registers die before the MMA loop -> REG <= 80, STACK=0, LOCAL=0!
    __shared__ uint4 smA[4][16][16];
    __shared__ uint4 smF[48][16];
    __shared__ float smPost[16][4];
    __shared__ float smComb[16][16];

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;  // 0..3 -> each warp owns 32 cols = 2 x k16 slices
    const int lane = tx & 31;
    const int sp = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int row_base = by * 16;

    // Load post_prev [16, 4] and comb_prev [16, 16].
    if (tx < 64) {
        const int pr = tx >> 2;
        const int pc = tx & 3;
        const int tok = row_base + pr;
        smPost[pr][pc] = (tok < m_tile) ? post_prev[static_cast<int64_t>(tok) * 4 + pc] : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tx + i * 128;
        const int cr = idx >> 4;
        const int cc = idx & 15;
        const int tok = row_base + cr;
        smComb[cr][cc] = (tok < m_tile) ? comb_prev[static_cast<int64_t>(tok) * 16 + cc] : 0.0f;
    }
    __syncthreads();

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

    const int a_r = lane & 15;
    const int a_c_lane = lane >> 4;
    const int b01_n_off = ((lane >> 4) * 8) + (lane & 7);
    const int b2_n_off = 16 + (lane & 7);
    const int b_c_lane = (lane >> 3) & 1;

    const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);

    #pragma unroll 1
    for (int st = 0; st < 2; ++st) {
        const int h0 = sp * 256 + st * 128;
        const int64_t fn_st_base =
            (static_cast<int64_t>(sp) * 2 + st) * (4 * 2 * 24 * 128);

        // Kick off cp.async for stream 0 Fn [48, 128] overlapped with Step A!
        {
            const uint4* g_fn0 = reinterpret_cast<const uint4*>(fn_packed + fn_st_base);
            #pragma unroll
            for (int fi = 0; fi < 6; ++fi) {
                const int idx = tx + fi * 128;
                const int fr = idx >> 4;
                const int fc = idx & 15;
                cp_async_16b(
                    static_cast<uint32_t>(__cvta_generic_to_shared(&smF[fr][fc ^ (fr & 7)])),
                    g_fn0 + idx
                );
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

        // Step A: Two 128B-coalesced sweeps (sub=0, 1) -> in-place R_out + smA[4][16][16] + sq_acc.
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
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint4 nv = mhc_post_stream_vec8(
                        r0_v, r1_v, r2_v, r3_v, x_v, smPost[post_row][n],
                        smComb[post_row][n], smComb[post_row][4 + n],
                        smComb[post_row][8 + n], smComb[post_row][12 + n], sq_acc
                    );
                    *reinterpret_cast<uint4*>(r_out_ptr + r_tok_base + static_cast<int64_t>(n) * 4096 + c_glob) = nv;
                    smA[n][post_row][sw_c] = nv;
                }
            } else {
                smA[0][post_row][sw_c] = zero_v;
                smA[1][post_row][sw_c] = zero_v;
                smA[2][post_row][sw_c] = zero_v;
                smA[3][post_row][sw_c] = zero_v;
            }
        }

        // Step B: Stream s = 0..3 exact N=24 MMA (all r/x registers already dead!).
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s > 0) {
                const uint4* g_fn = reinterpret_cast<const uint4*>(
                    fn_packed + fn_st_base + static_cast<int64_t>(s) * (2 * 24 * 128)
                );
                #pragma unroll
                for (int fi = 0; fi < 6; ++fi) {
                    const int idx = tx + fi * 128;
                    const int fr = idx >> 4;
                    const int fc = idx & 15;
                    cp_async_16b(
                        static_cast<uint32_t>(__cvta_generic_to_shared(&smF[fr][fc ^ (fr & 7)])),
                        g_fn + idx
                    );
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int k_vec8 = warp_id * 4 + ki * 2;
                const int a_c = k_vec8 + a_c_lane;
                uint32_t a0, a1, a2, a3;
                const uint32_t a_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&smA[s][a_r][a_c ^ (a_r & 7)])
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
                        __cvta_generic_to_shared(&smF[b01_n][b_c ^ (b01_n & 7)])
                    );
                    const uint32_t b2_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&smF[b2_n][b_c ^ (b2_n & 7)])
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

    // Reduce sq_acc across the 8 contiguous threads per row and store S[sp, token].
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 4);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 2);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 1);
    if (post_col_base == 0 && post_valid) {
        s_out[static_cast<int64_t>(sp) * m_tile + post_tok] = sq_acc;
    }

    // Reduce MMA accumulators across all 4 warps using aliased smF -> smOut[4][16][24] (6144 B).
    float* smOut = reinterpret_cast<float*>(smF);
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

template <bool FUSE_FP8_DBO, bool EMIT_BF16>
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
        const uint4 va = *reinterpret_cast<const uint4*>(r_cur + r_row_base + s_off + c_a);
        const uint4 vb = *reinterpret_cast<const uint4*>(r_cur + r_row_base + s_off + c_b);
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
        __stcs(reinterpret_cast<uint4*>(layer_out + out_row + c_a), ya);
        __stcs(reinterpret_cast<uint4*>(layer_out + out_row + c_b), yb);
    }

    if constexpr (FUSE_FP8_DBO) {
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

        uint8_t* slot_row_u8 = send_slot_ptr + g_row * (out_w_i32 * 4);
        __stcs(reinterpret_cast<uint2*>(slot_row_u8 + c_a), qa);
        __stcs(reinterpret_cast<uint2*>(slot_row_u8 + c_b), qb);
        if (is_valid_mine) {
            __stcs(reinterpret_cast<uint2*>(q_mine_ptr + g_row * 4096 + c_a), qa);
            __stcs(reinterpret_cast<uint2*>(q_mine_ptr + g_row * 4096 + c_b), qb);
        }

        const uint32_t e0 = __shfl_sync(0xffffffffu, exp_a, 0);
        const uint32_t e1 = __shfl_sync(0xffffffffu, exp_a, 16);
        const uint32_t e2 = __shfl_sync(0xffffffffu, exp_b, 0);
        const uint32_t e3 = __shfl_sync(0xffffffffu, exp_b, 16);
        if (lane == 0) {
            const int32_t packed_s = static_cast<int32_t>(
                (e0 & 0xffu) | ((e1 & 0xffu) << 8) | ((e2 & 0xffu) << 16) | ((e3 & 0xffu) << 24)
            );
            int32_t* slot_row_i32 = reinterpret_cast<int32_t*>(slot_row_u8);
            slot_row_i32[1024 + warp_id] = packed_s;  // q_w = 4096 / 4 = 1024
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
    uint8_t* slot_ptr = nullptr;
    uint8_t* q_mine_ptr = nullptr;
    int32_t* s_mine_ptr = nullptr;
    int64_t s_mine_stride_col = 0;
    if (fuse_dbo) {
        TORCH_CHECK((send_addr & 15LL) == 0LL && out_w_i32 >= 1032 && (out_w_i32 % 4) == 0,
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 invalid send_addr/out_w_i32");
        TORCH_CHECK(q_mine.has_value() && q_mine->defined() && s_mine.has_value() && s_mine->defined(),
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 requires q_mine and s_mine when send_addr != 0");
        TORCH_CHECK(q_mine->is_cuda() && q_mine->is_contiguous() && q_mine->element_size() == 1 &&
                    q_mine->dim() == 2 && q_mine->size(0) == my_rows && q_mine->size(1) == 4096,
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 invalid q_mine");
        TORCH_CHECK(s_mine->is_cuda() && s_mine->scalar_type() == at::kInt &&
                    s_mine->dim() == 2 && s_mine->size(0) == my_rows && s_mine->size(1) == 8 &&
                    s_mine->stride(0) == 1,
                    "mhc_sp_fused_post_pre_rmsnorm_fp8 expects col-major int32 s_mine [my_rows, 8]");
        slot_ptr = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(send_addr));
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

    for (int64_t s = 0; s < num_tokens; s += tile_rows) {
        const int n = static_cast<int>(std::min<int64_t>(tile_rows, num_tokens - s));
        const dim3 post_grid(16u, static_cast<unsigned int>((n + 15) / 16));
        if (has_extra) {
            mhc_sp_post_project_bf16x2_kernel<true><<<post_grid, 128, 0, stream>>>(
                x_p + s * 4096,
                x1_ptr + s * 4096,
                x2_ptr + s * 4096,
                rin_p + s * 16384,
                post_in_p + s * 4,
                comb_in_p + s * 16,
                fn_p,
                rout_p + s * 16384,
                p_scr,
                s_scr,
                n
            );
        } else {
            mhc_sp_post_project_bf16x2_kernel<false><<<post_grid, 128, 0, stream>>>(
                x_p + s * 4096,
                nullptr,
                nullptr,
                rin_p + s * 16384,
                post_in_p + s * 4,
                comb_in_p + s * 16,
                fn_p,
                rout_p + s * 16384,
                p_scr,
                s_scr,
                n
            );
        }

        const dim3 pre_grid(static_cast<unsigned int>(n));
        if (fuse_dbo) {
            if (emit_bf16) {
                mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<true, true><<<pre_grid, 256, 0, stream>>>(
                    p_scr, s_scr, scale_p, base_p, rout_p + s * 16384, nw_p,
                    post_out_p + s * 4, comb_out_p + s * 16, layer_out_p + s * 4096,
                    slot_ptr, q_mine_ptr, s_mine_ptr, s, my_rows, out_w_i32, s_mine_stride_col,
                    n, rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                );
            } else {
                mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<true, false><<<pre_grid, 256, 0, stream>>>(
                    p_scr, s_scr, scale_p, base_p, rout_p + s * 16384, nw_p,
                    post_out_p + s * 4, comb_out_p + s * 16, layer_out_p + s * 4096,
                    slot_ptr, q_mine_ptr, s_mine_ptr, s, my_rows, out_w_i32, s_mine_stride_col,
                    n, rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
                );
            }
        } else {
            mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<false, true><<<pre_grid, 256, 0, stream>>>(
                p_scr, s_scr, scale_p, base_p, rout_p + s * 16384, nw_p,
                post_out_p + s * 4, comb_out_p + s * 16, layer_out_p + s * 4096,
                nullptr, nullptr, nullptr, s, 0, 0, 0,
                n, rms_eps_f, pre_eps_f, sk_eps_f, post_mult_f, sk_rep_i, norm_eps_f
            );
        }
    }
    verify_launch("mhc_sp_fused_post_pre_rmsnorm_fp8");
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
}

}  // namespace ernie55_sm121
