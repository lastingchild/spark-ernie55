// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Zero-spill SM121 (GB10) native CUDA ops for spark-ernie55 (`ernie55_sm121_ops.so`).
//
// Implements 0-ULP bit-exact replacements for ERNIE 5.5's dual-feature MoE router:
//   1. `split_sigmoid_sum`: `[M, 2*E]` -> `[M, E]` (`FP32` or `FP16`) with IEEE-754
//      round-to-nearest-even `1.0f / (1.0f + expf(-x))` and denormals preserved.
//   2. `topk10_routing`: 1-warp/row (`4` rows/CTA, `0 B` shared memory, `0` local arrays)
//      512-expert `top-10` selection with `-FLT_MAX` NaN/-inf clamp, `-0.0f` canonical
//      lowest-index tie-break, `torch.topk(sorted=False)` slot ordering, 16-slot butterfly
//      tree sum, IEEE `__fdiv_rn` renormalization, per-expert `scale`, and padding mask.
//   3. `fused_split_sigmoid_topk10_routing`: fuses `split_sigmoid_sum` + `topk10_routing`
//      directly in registers (`[M, 1024]` FP32 -> `[M, 10]` weights & ids in 1 launch,
//      eliminating 45 kernel launches and 45 intermediate `[M, 512]` buffers per step).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>

namespace ernie55_sm121 {

namespace {

constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
constexpr float kNegFltMax = -3.4028234663852886e38f;  // -FLT_MAX

__device__ __forceinline__ float exact_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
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

// Shared 0-spill 1-warp core: each lane holds 16 scalar score registers + 16 scalar
// ordered-key registers (`e = g * 128 + lane * 4 + c`, `g = 0..3`, `c = 0..3`).
// Zero C arrays are indexed dynamically; selected top-10 tuples live in 1 scalar
// register triple (`sel_id`, `sel_ord`, `sel_w`) on lanes `0..9`, guaranteeing
// `STACK = 0, LOCAL = 0` under `nvcc -O3`.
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

    // Reorder to torch.topk(sorted=False) slot convention:
    // strictly-above-kth experts sorted by ascending expert id, followed by
    // equal-to-kth experts sorted by ascending expert id.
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
        // 16-slot butterfly tree sum (+8, +4, +2, +1) matches Triton TOPK_PAD=16
        // and torch.sum(-1) reduction tree bit-for-bit.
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

inline void verify_launch(const char* op_name) {
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, op_name, " CUDA launch error: ", cudaGetErrorString(err));
}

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

}  // namespace

TORCH_LIBRARY(ernie55_sm121, m) {
    m.def("split_sigmoid_sum(Tensor logits, Tensor(a!) out) -> ()");
    m.def("topk10_routing(Tensor scores, Tensor bias, Tensor scale, Tensor? is_padding, bool renormalize, Tensor(a!) weights, Tensor(b!) ids) -> ()");
    m.def("fused_split_sigmoid_topk10_routing(Tensor logits, Tensor bias, Tensor scale, Tensor? is_padding, bool renormalize, Tensor(a!) weights, Tensor(b!) ids) -> ()");
}

TORCH_LIBRARY_IMPL(ernie55_sm121, CUDA, m) {
    m.impl("split_sigmoid_sum", &split_sigmoid_sum);
    m.impl("topk10_routing", &topk10_routing);
    m.impl("fused_split_sigmoid_topk10_routing", &fused_split_sigmoid_topk10_routing);
}

}  // namespace ernie55_sm121
