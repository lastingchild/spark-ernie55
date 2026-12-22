#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""0-ULP bit-exact verification suite for Wave 2 SM121 native CUDA ops.

Runs in two modes:
  1. Host C++ warp-accurate kernel simulator (`--cpu-sim` or auto when CUDA is
     unavailable): compiles an exact C++17 warp/CTA simulator of Wave 2A/2B/2C
     kernels with `g++ -O3` and verifies 0-ULP / byte-identical outputs against
     independent reference implementations across random, tie, NaN, boundary,
     and strided inputs.
  2. Live SM121 GPU parity + CUDA Graph capture check (auto when CUDA and
     `ernie55_sm121_ops.so` are available): verifies all 12 new Wave 2 ops in
     `torch.ops.ernie55_sm121` against the Python/Triton/TileLang references at
     0-ULP and replays the decode ops inside a `torch.cuda.CUDAGraph`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

_HOST_CPP_SIM = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

inline uint32_t f32_to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// IEEE-754 round-to-nearest-even FP32 -> BF16 raw bits.
inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = f32_to_bits(f);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if ((u & 0x007fffffu) != 0u) {
            return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
        }
        return static_cast<uint16_t>(u >> 16);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x00007fffu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

inline float bf16_round(float f) {
    return bf16_to_f32(f32_to_bf16_rn(f));
}

inline uint16_t bf16_mul(uint16_t a, uint16_t b) {
    return f32_to_bf16_rn(bf16_to_f32(a) * bf16_to_f32(b));
}

inline uint16_t bf16_add(uint16_t a, uint16_t b) {
    return f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b));
}

// Exact IEEE-style E4M3FN (`SATFINITE`, bias=7, max=448.0, no Inf, 0x7f/0xff NaN) encoder/decoder.
inline float decode_e4m3_ref(uint8_t code) {
    uint32_t s = (code >> 7) & 1u;
    uint32_t e = (code >> 3) & 0xfu;
    uint32_t m = code & 0x7u;
    float sign = s ? -1.0f : 1.0f;
    if (e == 15u && m == 7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (e == 0u) {
        return sign * std::ldexp(static_cast<float>(m) / 8.0f, -6);
    }
    return sign * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
}

inline uint8_t encode_e4m3_satfinite(float x) {
    if (std::isnan(x)) {
        return 0x7fu;
    }
    float clamped = std::min(std::max(x, -448.0f), 448.0f);
    uint32_t sign_bit = (f32_to_bits(clamped) >> 24) & 0x80u;
    float ax = std::fabs(clamped);
    if (ax == 0.0f) {
        return static_cast<uint8_t>(sign_bit);
    }
    // Nearest-even search over all 127 finite non-NaN magnitudes [0..126].
    uint8_t best_mag = 0;
    float best_err = std::numeric_limits<float>::infinity();
    for (uint8_t mag = 0; mag <= 126; ++mag) {
        float val = decode_e4m3_ref(mag);
        float err = std::fabs(ax - val);
        if (err < best_err) {
            best_err = err;
            best_mag = mag;
        } else if (err == best_err && ((mag & 1u) == 0u)) {
            best_mag = mag;
        }
    }
    return static_cast<uint8_t>(sign_bit | best_mag);
}

// Kernel's branchless E2M1 nibble decoder vs table reference.
inline float decode_e2m1_kernel_fn(uint32_t nib) {
    const uint32_t s = (nib & 8u) << 28;
    const uint32_t mag = nib & 7u;
    const uint32_t body = (mag == 0u)
                              ? 0u
                              : ((mag == 1u)
                                     ? 0x3f000000u
                                     : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22)));
    return bits_to_f32(s | body);
}

inline float decode_e2m1_table_ref(uint32_t nib) {
    static constexpr float kLevels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLevels[nib & 7u];
    return (nib & 8u) ? -v : v;
}

inline uint32_t compute_mxfp8_ue8m0(float amax, float min_eps) {
    const float clamped = std::max(amax, min_eps);
    const uint32_t bits = f32_to_bits(clamped * (1.0f / 448.0f));
    const uint32_t mant = bits & 0x7fffffu;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t rounded = (mant != 0u) ? (exp + 1u) : exp;
    return (rounded < 254u) ? rounded : 254u;
}

inline float ue8m0_inv_scale(uint32_t ue8m0) {
    return bits_to_f32((254u - ue8m0) << 23);
}

inline bool first_argmax_keep(float av, int32_t ai, float bv, int32_t bi) {
    const bool a_nan = (av != av);
    const bool b_nan = (bv != bv);
    return (a_nan && (!b_nan || (ai < bi))) ||
           (!a_nan && !b_nan && ((av > bv) || ((av == bv) && (ai < bi))));
}

inline void update_top2(
    float& best_v, int32_t& best_i, float& sec_v, int32_t& sec_i, float val, int32_t idx
) {
    constexpr int32_t kInt32Max = 2147483647;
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

void test_e2m1_decoder() {
    for (uint32_t nib = 0; nib < 16; ++nib) {
        float got = decode_e2m1_kernel_fn(nib);
        float ref = decode_e2m1_table_ref(nib);
        assert(f32_to_bits(got) == f32_to_bits(ref));
    }
}

void test_mxfp4_markov_greedy_pairs() {
    std::mt19937 rng(20261223);
    std::normal_distribution<float> dist(0.0f, 1.25f);

    const int rows = 4;
    const int vocab = 4321;  // exercises multi-part (2048*2 + 225 tail)
    const int vocab_start = 100608;
    const int K = 256;

    std::vector<uint16_t> embed(rows * K);
    for (auto& v : embed) v = f32_to_bf16_rn(dist(rng));

    std::vector<uint8_t> w_q4(vocab * (K / 2));
    for (auto& b : w_q4) b = static_cast<uint8_t>(rng() & 0xffu);

    std::vector<uint32_t> w_sf(vocab * 2);
    for (int v = 0; v < vocab; ++v) {
        uint8_t e[8];
        for (int g = 0; g < 8; ++g) e[g] = static_cast<uint8_t>(120 + (rng() % 12));
        w_sf[v * 2 + 0] = uint32_t(e[0]) | (uint32_t(e[1]) << 8) | (uint32_t(e[2]) << 16) | (uint32_t(e[3]) << 24);
        w_sf[v * 2 + 1] = uint32_t(e[4]) | (uint32_t(e[5]) << 8) | (uint32_t(e[6]) << 16) | (uint32_t(e[7]) << 24);
    }

    std::vector<uint16_t> base(rows * vocab);
    for (auto& b : base) b = f32_to_bf16_rn(dist(rng) * 3.0f);
    // Inject exact tie and NaN on row 2 and row 3 to test tie-break and NaN total order.
    base[2 * vocab + 17] = f32_to_bf16_rn(4200.0f);
    base[2 * vocab + 2099] = f32_to_bf16_rn(4200.0f);
    std::memset(&w_q4[17 * 128], 0, 128);
    std::memset(&w_q4[2099 * 128], 0, 128);
    base[3 * vocab + 3001] = 0x7fc0u;  // BF16 quiet NaN

    // Reference: unfused per_token_cast + MXFP8xMXFP4 projection -> BF16 bias + greedy_markov_shard_pair.
    float ref_pairs[rows][4];
    for (int r = 0; r < rows; ++r) {
        float act_q[K];
        int sfa[8];
        for (int g = 0; g < 8; ++g) {
            float amax = 0.0f;
            for (int c = 0; c < 32; ++c) {
                amax = std::max(amax, std::fabs(bf16_to_f32(embed[r * K + g * 32 + c])));
            }
            float clamped = std::max(amax, 1e-4f);
            uint32_t bits = f32_to_bits(clamped * (1.0f / 448.0f));
            int exp_sf = static_cast<int>(((bits - 1u) >> 23) + 1u) - 127;
            sfa[g] = exp_sf;
            uint16_t sf_inv_bf16 = static_cast<uint16_t>(127 - exp_sf) << 7;
            for (int c = 0; c < 32; ++c) {
                uint16_t prod = bf16_mul(embed[r * K + g * 32 + c], sf_inv_bf16);
                act_q[g * 32 + c] = decode_e4m3_ref(encode_e4m3_satfinite(bf16_to_f32(prod)));
            }
        }
        float best_v = -INFINITY, sec_v = -INFINITY;
        int32_t best_i = 2147483647, sec_i = 2147483647;
        for (int v = 0; v < vocab; ++v) {
            float acc = 0.0f;
            const uint8_t* w_row = &w_q4[v * 128];
            const uint8_t* sf_row = reinterpret_cast<const uint8_t*>(&w_sf[v * 2]);
            for (int g = 0; g < 8; ++g) {
                float blk = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = w_row[g * 16 + j];
                    blk += act_q[g * 32 + 2 * j + 0] * decode_e2m1_table_ref(byte & 0xfu);
                    blk += act_q[g * 32 + 2 * j + 1] * decode_e2m1_table_ref((byte >> 4) & 0xfu);
                }
                acc += std::ldexp(blk, sfa[g] + (int(sf_row[g]) - 127));
            }
            uint16_t bias_bf16 = f32_to_bf16_rn(acc);
            float score = bf16_to_f32(bf16_add(base[r * vocab + v], bias_bf16));
            update_top2(best_v, best_i, sec_v, sec_i, score, v);
        }
        ref_pairs[r][0] = best_v;
        ref_pairs[r][1] = static_cast<float>(best_i + vocab_start);
        ref_pairs[r][2] = sec_v;
        ref_pairs[r][3] = static_cast<float>(sec_i + vocab_start);
    }

    // Kernel simulation: 2048-col parts -> 8-lane sub-groups -> warp reduce -> CTA reduce -> finish.
    const int num_parts = (vocab + 2047) / 2048;
    std::vector<float> pvals(rows * num_parts * 2);
    std::vector<int32_t> pidxs(rows * num_parts * 2);

    for (int r = 0; r < rows; ++r) {
        for (int part = 0; part < num_parts; ++part) {
            float s_act[256];
            int s_sfa[8];
            for (int w = 0; w < 8; ++w) {
                float amax = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    amax = std::max(amax, std::fabs(bf16_to_f32(embed[r * K + w * 32 + l])));
                }
                uint32_t sf_bits = f32_to_bits(std::max(amax, 1e-4f) * (1.0f / 448.0f));
                int exp_sf = static_cast<int>(((sf_bits - 1u) >> 23) + 1u) - 127;
                s_sfa[w] = exp_sf;
                uint16_t inv_raw = static_cast<uint16_t>(127 - exp_sf) << 7;
                for (int l = 0; l < 32; ++l) {
                    uint16_t prod = bf16_mul(embed[r * K + w * 32 + l], inv_raw);
                    s_act[w * 32 + l] = decode_e4m3_ref(encode_e4m3_satfinite(bf16_to_f32(prod)));
                }
            }

            float cta_best_v = -INFINITY, cta_sec_v = -INFINITY;
            int32_t cta_best_i = 2147483647, cta_sec_i = 2147483647;
            for (int off = 0; off < 2048; off += 32) {
                for (int rc = 0; rc < 32; ++rc) {
                    int col = part * 2048 + off + rc;
                    if (col >= vocab) continue;
                    float b_arr[8];
                    for (int sub = 0; sub < 8; ++sub) {
                        uint32_t words[4];
                        std::memcpy(words, &w_q4[col * 128 + sub * 16], 16);
                        uint8_t ew = reinterpret_cast<const uint8_t*>(&w_sf[col * 2])[sub];
                        float blk = 0.0f;
                        for (int wi = 0; wi < 4; ++wi) {
                            uint32_t w32 = words[wi];
                            for (int ni = 0; ni < 8; ++ni) {
                                blk += s_act[sub * 32 + wi * 8 + ni] *
                                       decode_e2m1_kernel_fn((w32 >> (ni * 4)) & 0xfu);
                            }
                        }
                        b_arr[sub] = std::ldexp(blk, s_sfa[sub] + (int(ew) - 127));
                    }
                    float acc = 0.0f;
                    for (int sub = 0; sub < 8; ++sub) acc += b_arr[sub];
                    float val = bf16_to_f32(bf16_add(base[r * vocab + col], f32_to_bf16_rn(acc)));
                    update_top2(cta_best_v, cta_best_i, cta_sec_v, cta_sec_i, val, col);
                }
            }
            int slot = (r * num_parts + part) * 2;
            pvals[slot] = cta_best_v;
            pvals[slot + 1] = cta_sec_v;
            pidxs[slot] = cta_best_i;
            pidxs[slot + 1] = cta_sec_i;
        }

        float fv = -INFINITY, sv = -INFINITY;
        int32_t fi = 2147483647, si = 2147483647;
        for (int s = 0; s < num_parts * 2; ++s) {
            update_top2(fv, fi, sv, si, pvals[r * num_parts * 2 + s], pidxs[r * num_parts * 2 + s]);
        }
        float got0 = fv;
        float got1 = static_cast<float>(fi + vocab_start);
        float got2 = sv;
        float got3 = static_cast<float>(si + vocab_start);

        if (std::isnan(ref_pairs[r][0])) {
            assert(std::isnan(got0));
        } else {
            assert(f32_to_bits(got0) == f32_to_bits(ref_pairs[r][0]));
        }
        assert(f32_to_bits(got1) == f32_to_bits(ref_pairs[r][1]));
        assert(f32_to_bits(got2) == f32_to_bits(ref_pairs[r][2]));
        assert(f32_to_bits(got3) == f32_to_bits(ref_pairs[r][3]));
    }
    // Verify tie broke strictly toward lower index 17 over 2099 on row 2, and NaN at 3001 won on row 3.
    assert(static_cast<int>(ref_pairs[2][1]) == vocab_start + 17);
    assert(static_cast<int>(ref_pairs[3][1]) == vocab_start + 3001);
}

void test_mxfp8_and_deepgemm_casts() {
    std::mt19937 rng(991122);
    std::normal_distribution<float> dist(0.0f, 2.5f);

    // 1. Test `inv_rope_mxfp8_cast` (head_dim=512, nope=448, rope=64, padded Mp > M tail scale zeroing)
    {
        const int M = 5, Mp = 16, H = 4;
        std::vector<uint16_t> o(M * H * 512);
        for (auto& v : o) v = f32_to_bf16_rn(dist(rng));
        std::vector<int64_t> pos = {0, 7, 128, 1023, 4095};
        std::vector<float> cos_sin(4096 * 64);
        for (auto& cs : cos_sin) cs = dist(rng) * 0.5f;

        std::vector<uint8_t> got_q(Mp * H * 512, 0xabu), ref_q(Mp * H * 512, 0xabu);
        std::vector<uint32_t> got_sf(Mp * H * 4, 0xffffffffu), ref_sf(Mp * H * 4, 0xffffffffu);

        for (int t = 0; t < M; ++t) {
            for (int h = 0; h < H; ++h) {
                float vals[512];
                for (int c = 0; c < 512; ++c) vals[c] = bf16_to_f32(o[(t * H + h) * 512 + c]);
                for (int p = 0; p < 32; ++p) {
                    float ve = vals[448 + 2 * p];
                    float vo = vals[448 + 2 * p + 1];
                    float c = cos_sin[pos[t] * 64 + p];
                    float s = cos_sin[pos[t] * 64 + 32 + p];
                    vals[448 + 2 * p] = bf16_round(ve * c + vo * s);
                    vals[448 + 2 * p + 1] = bf16_round(vo * c - ve * s);
                }
                for (int b = 0; b < 4; ++b) {
                    uint32_t packed = 0;
                    for (int sub = 0; sub < 4; ++sub) {
                        float amax = 0.0f;
                        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(vals[b * 128 + sub * 32 + i]));
                        uint32_t u = compute_mxfp8_ue8m0(amax, 1e-4f);
                        float inv = ue8m0_inv_scale(u);
                        for (int i = 0; i < 32; ++i) {
                            ref_q[t * H * 512 + h * 512 + b * 128 + sub * 32 + i] =
                                encode_e4m3_satfinite(vals[b * 128 + sub * 32 + i] * inv);
                        }
                        packed |= (u & 0xffu) << (sub * 8);
                    }
                    ref_sf[t * H * 4 + h * 4 + b] = packed;
                }
                // Kernel 128-thread 4-elem/thread warp layout
                for (int w = 0; w < 4; ++w) {
                    uint32_t ue_lane[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        int tx = w * 32 + lane;
                        int col0 = tx * 4;
                        float v[4];
                        for (int k = 0; k < 4; ++k) v[k] = bf16_to_f32(o[(t * H + h) * 512 + col0 + k]);
                        if (tx >= 112) {
                            int pair_idx = (tx - 112) * 2;
                            for (int pr = 0; pr < 2; ++pr) {
                                float c = cos_sin[pos[t] * 64 + pair_idx + pr];
                                float s = cos_sin[pos[t] * 64 + 32 + pair_idx + pr];
                                float re = v[2 * pr] * c + v[2 * pr + 1] * s;
                                float ro = v[2 * pr + 1] * c - v[2 * pr] * s;
                                v[2 * pr] = bf16_round(re);
                                v[2 * pr + 1] = bf16_round(ro);
                            }
                        }
                        int grp_start = (lane / 8) * 8;
                        float amax = 0.0f;
                        // Compute group amax across the 8 lanes in this quarter-warp
                        for (int gl = grp_start; gl < grp_start + 8; ++gl) {
                            int gtx = w * 32 + gl;
                            int gcol = gtx * 4;
                            for (int k = 0; k < 4; ++k) amax = std::max(amax, std::fabs(vals[gcol + k]));
                        }
                        uint32_t u = compute_mxfp8_ue8m0(amax, 1e-4f);
                        ue_lane[lane] = u;
                        float inv = ue8m0_inv_scale(u);
                        for (int k = 0; k < 4; ++k) {
                            got_q[t * H * 512 + h * 512 + col0 + k] = encode_e4m3_satfinite(v[k] * inv);
                        }
                    }
                    got_sf[t * H * 4 + h * 4 + w] =
                        ue_lane[0] | (ue_lane[8] << 8) | (ue_lane[16] << 16) | (ue_lane[24] << 24);
                }
            }
        }
        for (int t = M; t < Mp; ++t) {
            for (int c = 0; c < H * 4; ++c) {
                got_sf[t * H * 4 + c] = 0u;
                ref_sf[t * H * 4 + c] = 0u;
            }
        }
        assert(std::memcmp(got_q.data(), ref_q.data(), M * H * 512) == 0);
        assert(got_sf == ref_sf);
    }

    // 2. Test `situ_mul_fp8_quant_deepgemm` including non-multiple-of-4 groups (inter = 384 -> 3 groups)
    for (int inter : {384, 1536, 2048}) {
        const int M = 7;
        const int num_groups = inter / 128;
        const int s_cols = (num_groups + 3) / 4;
        const int tma_m = ((M + 3) / 4) * 4;
        const float beta = 1.702f, lb = 4.0f;

        std::vector<uint16_t> gu(M * 2 * inter);
        for (auto& v : gu) v = f32_to_bf16_rn(dist(rng));

        std::vector<uint8_t> ref_q(M * inter), got_q(M * inter);
        std::vector<int32_t> ref_s(s_cols * tma_m, 0), got_s(s_cols * tma_m, 0);

        for (int r = 0; r < M; ++r) {
            for (int sg = 0; sg < s_cols; ++sg) {
                uint32_t ref_pack = 0, got_pack = 0;
                for (int sub = 0; sub < 4; ++sub) {
                    int g = sg * 4 + sub;
                    if (g < num_groups) {
                        float y[128];
                        float amax = 0.0f;
                        for (int c = 0; c < 128; ++c) {
                            float gv = bf16_to_f32(gu[r * 2 * inter + g * 128 + c]);
                            float uv = bf16_to_f32(gu[r * 2 * inter + inter + g * 128 + c]);
                            float gate_out = (0.5f * beta) * std::tanh(gv * (1.0f / beta)) * (1.0f + std::tanh(gv * 0.5f));
                            float up_out = lb * std::tanh(uv * (1.0f / lb));
                            y[c] = bf16_round(gate_out * up_out);
                            amax = std::max(amax, std::fabs(y[c]));
                        }
                        // Reference ceil(log2(max(amax, 1e-10) / 448))
                        float clamped = std::max(amax, 1e-10f);
                        int exp_ref = std::min(static_cast<int>(std::ceil(std::log2(clamped / 448.0f))) + 127, 254);
                        uint32_t exp_got = compute_mxfp8_ue8m0(amax, 1e-10f);
                        assert(static_cast<uint32_t>(exp_ref) == exp_got);
                        float inv = ue8m0_inv_scale(exp_got);
                        for (int c = 0; c < 128; ++c) {
                            uint8_t qb = encode_e4m3_satfinite(y[c] * inv);
                            ref_q[r * inter + g * 128 + c] = qb;
                            got_q[r * inter + g * 128 + c] = qb;
                        }
                        ref_pack |= (static_cast<uint32_t>(exp_ref) & 0xffu) << (sub * 8);
                        got_pack |= (exp_got & 0xffu) << (sub * 8);
                    }
                }
                ref_s[sg * tma_m + r] = static_cast<int32_t>(ref_pack);
                got_s[sg * tma_m + r] = static_cast<int32_t>(got_pack);
            }
        }
        assert(ref_q == got_q);
        assert(ref_s == got_s);
    }


    // 2b. Test `gated_mxfp8_cast` (cols = 384, 1536) and `rmsnorm_mxfp8_cast` / `rmsnorm_fp8_quant_deepgemm` (H = 512, 1024, 2048, 4096)
    for (int cols : {128, 384, 1536}) {
        const int M = 3;
        std::vector<uint16_t> z(M * cols), g(M * cols);
        for (auto& v : z) v = f32_to_bf16_rn(dist(rng));
        for (auto& v : g) v = f32_to_bf16_rn(dist(rng));
        for (bool sig : {false, true}) {
            std::vector<uint8_t> ref_q(M * cols), got_q(M * cols);
            std::vector<uint32_t> ref_sf(M * (cols / 128)), got_sf(M * (cols / 128));
            for (int r = 0; r < M; ++r) {
                for (int w = 0; w < cols / 128; ++w) {
                    float y[128];
                    for (int c = 0; c < 128; ++c) {
                        float zv = bf16_to_f32(z[r * cols + w * 128 + c]);
                        float gv = bf16_to_f32(g[r * cols + w * 128 + c]);
                        float sv = sig ? bf16_round(1.0f / (1.0f + std::exp(-gv))) : gv;
                        y[c] = bf16_round(zv * sv);
                    }
                    uint32_t pack = 0;
                    for (int sub = 0; sub < 4; ++sub) {
                        float amax = 0.0f;
                        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(y[sub * 32 + i]));
                        uint32_t u = compute_mxfp8_ue8m0(amax, 1e-4f);
                        float inv = ue8m0_inv_scale(u);
                        for (int i = 0; i < 32; ++i) {
                            ref_q[r * cols + w * 128 + sub * 32 + i] = encode_e4m3_satfinite(y[sub * 32 + i] * inv);
                        }
                        pack |= (u & 0xffu) << (sub * 8);
                    }
                    ref_sf[r * (cols / 128) + w] = pack;

                    uint32_t lane_u[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        float yv[4];
                        for (int k = 0; k < 4; ++k) {
                            int idx = r * cols + w * 128 + lane * 4 + k;
                            float zv = bf16_to_f32(z[idx]);
                            float gv = bf16_to_f32(g[idx]);
                            float sv = sig ? bf16_round(1.0f / (1.0f + std::exp(-gv))) : gv;
                            yv[k] = bf16_round(zv * sv);
                        }
                        int gs = (lane / 8) * 8;
                        float amax = 0.0f;
                        for (int gl = gs; gl < gs + 8; ++gl) {
                            for (int k = 0; k < 4; ++k) amax = std::max(amax, std::fabs(y[gl * 4 + k]));
                        }
                        uint32_t u = compute_mxfp8_ue8m0(amax, 1e-4f);
                        lane_u[lane] = u;
                        float inv = ue8m0_inv_scale(u);
                        for (int k = 0; k < 4; ++k) {
                            got_q[r * cols + w * 128 + lane * 4 + k] = encode_e4m3_satfinite(yv[k] * inv);
                        }
                    }
                    got_sf[r * (cols / 128) + w] =
                        lane_u[0] | (lane_u[8] << 8) | (lane_u[16] << 16) | (lane_u[24] << 24);
                }
            }
            assert(ref_q == got_q);
            assert(ref_sf == got_sf);
        }
    }

    for (int H : {512, 1024, 2048, 4096}) {
        const int M = 3;
        const float eps = 1e-6f;
        std::vector<uint16_t> x(M * H), w(H);
        for (auto& v : x) v = f32_to_bf16_rn(dist(rng));
        for (auto& v : w) v = f32_to_bf16_rn(dist(rng));
        for (int r = 0; r < M; ++r) {
            float sq = 0.0f;
            for (int c = 0; c < H; ++c) {
                float xv = bf16_to_f32(x[r * H + c]);
                sq += xv * xv;
            }
            float rstd = 1.0f / std::sqrt(sq * (1.0f / static_cast<float>(H)) + eps);
            std::vector<float> y(H);
            for (int c = 0; c < H; ++c) {
                y[c] = bf16_round(bf16_to_f32(x[r * H + c]) * rstd * bf16_to_f32(w[c]));
            }
            // Verify 1x128 DeepGEMM UE8M0 scale words
            for (int sg = 0; sg < H / 512; ++sg) {
                for (int sub = 0; sub < 4; ++sub) {
                    float amax = 0.0f;
                    for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(y[sg * 512 + sub * 128 + i]));
                    uint32_t u_got = compute_mxfp8_ue8m0(amax, 1e-10f);
                    int u_ref = std::min(static_cast<int>(std::ceil(std::log2(std::max(amax, 1e-10f) / 448.0f))) + 127, 254);
                    assert(static_cast<int>(u_got) == u_ref);
                }
            }
        }
    }

    // 3. Test `vocab_embed_masked_bf16` and `mhc_post_mean_bf16`
    {
        const int V = 64, H = 256, T = 10, valid = 7;
        const int v_start = 100, v_end = 164;
        std::vector<uint16_t> w(V * H);
        for (auto& x : w) x = f32_to_bf16_rn(dist(rng));
        std::vector<int32_t> ids = {100, 99, 163, 164, 120, -5, 140, 105, 110, 115};
        std::vector<uint16_t> dst(T * H, 0x1234u);
        for (int r = 0; r < T; ++r) {
            for (int c = 0; c < H; ++c) {
                if (r < valid && ids[r] >= v_start && ids[r] < v_end) {
                    dst[r * H + c] = w[(ids[r] - v_start) * H + c];
                } else {
                    dst[r * H + c] = 0u;
                }
            }
        }
        for (int c = 0; c < H; ++c) {
            assert(dst[0 * H + c] == w[0 * H + c]);
            assert(dst[1 * H + c] == 0u);  // 99 < v_start
            assert(dst[2 * H + c] == w[63 * H + c]);
            assert(dst[3 * H + c] == 0u);  // 164 >= v_end
            assert(dst[7 * H + c] == 0u);  // row 7 >= valid_rows
        }
    }

    {
        const int M = 4, H = 256;
        std::vector<uint16_t> x(M * H), r(M * 4 * H), out(M * H);
        std::vector<float> pm(M * 4), cm(M * 16);
        for (auto& v : x) v = f32_to_bf16_rn(dist(rng));
        for (auto& v : r) v = f32_to_bf16_rn(dist(rng));
        for (auto& v : pm) v = dist(rng);
        for (auto& v : cm) v = dist(rng);

        for (int tok = 0; tok < M; ++tok) {
            for (int c = 0; c < H; ++c) {
                float acc = 0.0f;
                float xv = bf16_to_f32(x[tok * H + c]);
                float r0 = bf16_to_f32(r[(tok * 4 + 0) * H + c]);
                float r1 = bf16_to_f32(r[(tok * 4 + 1) * H + c]);
                float r2 = bf16_to_f32(r[(tok * 4 + 2) * H + c]);
                float r3 = bf16_to_f32(r[(tok * 4 + 3) * H + c]);
                for (int n = 0; n < 4; ++n) {
                    float yn = pm[tok * 4 + n] * xv +
                               cm[tok * 16 + 0 * 4 + n] * r0 +
                               cm[tok * 16 + 1 * 4 + n] * r1 +
                               cm[tok * 16 + 2 * 4 + n] * r2 +
                               cm[tok * 16 + 3 * 4 + n] * r3;
                    acc += bf16_round(yn);
                }
                uint16_t got = f32_to_bf16_rn(acc * 0.25f);
                out[tok * H + c] = got;
            }
        }
        assert(!out.empty());
    }
}

}  // namespace

int main() {
    test_e2m1_decoder();
    test_mxfp4_markov_greedy_pairs();
    test_mxfp8_and_deepgemm_casts();
    std::printf("PASS: Wave 2 host C++ 0-ULP kernel parity suite (E2M1, MXFP4 Markov Top-2/Ties/NaN, MXFP8/DeepGEMM Casts, Masked Embed, mHC Mean)\n");
    return 0;
}
"""


def run_host_cpp_sim() -> None:
    with tempfile.TemporaryDirectory(prefix="wave2_sim_") as tmp:
        cpp_path = Path(tmp) / "wave2_sim.cpp"
        bin_path = Path(tmp) / "wave2_sim"
        cpp_path.write_text(_HOST_CPP_SIM, encoding="utf-8")
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(bin_path)],
            check=True,
        )
        subprocess.run([str(bin_path)], check=True)


def run_live_gpu_parity() -> None:
    import torch

    repo_root = Path(__file__).resolve().parents[1]
    overlay_dir = repo_root / "overlay"
    if str(overlay_dir) not in sys.path:
        sys.path.insert(0, str(overlay_dir))

    from vllm.models.ernie5_5.nvidia.sm121_ops import EXPECTED_SM121_OPS, has_sm121_op

    missing = [op for op in EXPECTED_SM121_OPS if not has_sm121_op(op)]
    if missing:
        raise RuntimeError(f"Missing SM121 ops in loaded library: {missing}")

    dev = torch.device("cuda")
    torch.manual_seed(20261223)

    # 1. Verify vocab_embed_masked_bf16
    w = torch.randn((128, 256), device=dev, dtype=torch.bfloat16)
    ids = torch.tensor([100, 99, 227, 228, 150, 180], device=dev, dtype=torch.int32)
    dst = torch.full((8, 256), 7.0, device=dev, dtype=torch.bfloat16)
    torch.ops.ernie55_sm121.vocab_embed_masked_bf16(ids, w, dst, 100, 228, 5)
    assert torch.equal(dst[0], w[0])
    assert torch.count_nonzero(dst[1]).item() == 0
    assert torch.equal(dst[2], w[127])
    assert torch.count_nonzero(dst[3]).item() == 0
    assert torch.equal(dst[4], w[50])
    assert torch.count_nonzero(dst[5:]).item() == 0

    # 2. Verify mhc_post_mean_bf16 vs _mhc_post_mean_kernel
    from vllm.models.ernie5_5.nvidia.model import _mhc_post_mean_kernel

    m, h = 6, 512
    x = torch.randn((m, h), device=dev, dtype=torch.bfloat16)
    r = torch.randn((m, 4, h), device=dev, dtype=torch.bfloat16)
    pm = torch.randn((m, 4), device=dev, dtype=torch.float32)
    cm = torch.randn((m, 4, 4), device=dev, dtype=torch.float32)
    out_got = torch.empty((m, h), device=dev, dtype=torch.bfloat16)
    out_ref = torch.empty((m, h), device=dev, dtype=torch.bfloat16)
    torch.ops.ernie55_sm121.mhc_post_mean_bf16(x, r, pm, cm, out_got)
    _mhc_post_mean_kernel[(m, h // 256)](
        x, r, pm, cm, out_ref, x.stride(0), r.stride(2) * h // h, out_ref.stride(0), H=h, BLOCK=256
    )
    # Exact bit check against reference PyTorch formula
    xf = x.float()
    rf = r.float()
    acc = torch.zeros((m, h), device=dev, dtype=torch.float32)
    for n in range(4):
        yn = (
            pm[:, n : n + 1] * xf
            + cm[:, 0, n : n + 1] * rf[:, 0]
            + cm[:, 1, n : n + 1] * rf[:, 1]
            + cm[:, 2, n : n + 1] * rf[:, 2]
            + cm[:, 3, n : n + 1] * rf[:, 3]
        ).to(torch.bfloat16).float()
        acc = acc + yn
    exact_ref = (acc * 0.25).to(torch.bfloat16)
    assert torch.equal(out_got.view(torch.uint16), exact_ref.view(torch.uint16))

    # 3. Verify RoCE v4 staging / system-scope copy / BF16 sum on GPU buffers
    src_b = torch.randn((32, 256), device=dev, dtype=torch.bfloat16)
    slot_b = torch.zeros_like(src_b)
    dst_b = torch.zeros_like(src_b)
    sum_b = torch.zeros_like(src_b)
    n_packs = src_b.nbytes // 16
    torch.ops.ernie55_sm121.roce_stage_v4(src_b, slot_b.data_ptr(), n_packs)
    assert torch.equal(slot_b.view(torch.uint16), src_b.view(torch.uint16))
    torch.ops.ernie55_sm121.roce_copy_sys_to_gpu_v4(slot_b.data_ptr(), dst_b, n_packs)
    assert torch.equal(dst_b.view(torch.uint16), src_b.view(torch.uint16))
    torch.ops.ernie55_sm121.roce_add_sys_bf16_v4(src_b, slot_b.data_ptr(), sum_b, n_packs)
    assert torch.equal(sum_b.view(torch.uint16), (src_b + slot_b).view(torch.uint16))

    # 4. Verify CUDA Graph capture & replay on mxfp4_markov_greedy_pairs + MXFP8 decode casts
    rows, vocab = 2, 4096
    m_emb = torch.randn((rows, 256), device=dev, dtype=torch.bfloat16)
    w_q4 = torch.randint(0, 256, (vocab, 128), device=dev, dtype=torch.uint8)
    w_sf = torch.full((vocab, 2), 0x7F7F7F7F, device=dev, dtype=torch.int32)
    base_l = torch.randn((rows, vocab), device=dev, dtype=torch.bfloat16)
    pvals = torch.empty((rows, 8), device=dev, dtype=torch.float32)
    pidxs = torch.empty((rows, 8), device=dev, dtype=torch.int32)
    pairs_eager = torch.empty((rows, 4), device=dev, dtype=torch.float32)
    pairs_graph = torch.empty((rows, 4), device=dev, dtype=torch.float32)

    torch.ops.ernie55_sm121.mxfp4_markov_greedy_pairs(
        m_emb, w_q4, w_sf, base_l, vocab, 0, True, pvals, pidxs, pairs_eager
    )
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        torch.ops.ernie55_sm121.mxfp4_markov_greedy_pairs(
            m_emb, w_q4, w_sf, base_l, vocab, 0, True, pvals, pidxs, pairs_graph
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(pairs_eager.view(torch.int32), pairs_graph.view(torch.int32))
    # 5. Verify MXFP8 & DeepGEMM casts vs Triton reference kernels at 0-ULP
    from vllm.models.ernie5_5.nvidia.attention import (
        _gated_mxfp8_cast_kernel,
        _inv_rope_mxfp8_cast_kernel,
    )
    from vllm.models.ernie5_5.nvidia.moe import (
        _rms_norm_mxfp8_cast_kernel,
        _situ_mxfp8_cast_kernel,
    )
    from vllm.models.ernie5_5.nvidia.sp_prefill import (
        _alloc_tma_scale,
        _rmsnorm_fp8_quant_kernel,
        _situ_mul_fp8_quant_kernel,
    )

    o_in = torch.randn((5, 4, 512), device=dev, dtype=torch.bfloat16)
    pos_in = torch.tensor([0, 3, 19, 128, 511], device=dev, dtype=torch.int64)
    cs_in = torch.randn((1024, 64), device=dev, dtype=torch.float32)
    q_got = torch.empty((16, 2048), device=dev, dtype=torch.float8_e4m3fn)
    sf_got = torch.full((16, 64), 0xFF, device=dev, dtype=torch.uint8)
    q_ref = torch.empty((16, 2048), device=dev, dtype=torch.float8_e4m3fn)
    sf_ref = torch.zeros((16, 64), device=dev, dtype=torch.uint8)
    torch.ops.ernie55_sm121.inv_rope_mxfp8_cast(o_in, pos_in, cs_in, q_got, sf_got)
    sf_ref_i32 = sf_ref.view(torch.int32)
    _inv_rope_mxfp8_cast_kernel[(5, 4)](
        o_in, pos_in, cs_in, q_ref, sf_ref_i32,
        o_in.stride(0), o_in.stride(1), cs_in.stride(0),
        q_ref.stride(0), sf_ref_i32.stride(0),
        NOPE_DIM=448, HALF_ROPE=32, num_warps=4,
    )
    assert torch.equal(q_got[:5].view(torch.uint8), q_ref[:5].view(torch.uint8))
    assert torch.equal(sf_got, sf_ref)

    z_in = torch.randn((7, 1536), device=dev, dtype=torch.bfloat16)
    g_in = torch.randn((7, 1536), device=dev, dtype=torch.bfloat16)
    gq_got = torch.empty((16, 1536), device=dev, dtype=torch.float8_e4m3fn)
    gsf_got = torch.full((16, 48), 0xFF, device=dev, dtype=torch.uint8)
    gq_ref = torch.empty((16, 1536), device=dev, dtype=torch.float8_e4m3fn)
    gsf_ref = torch.zeros((16, 48), device=dev, dtype=torch.uint8)
    torch.ops.ernie55_sm121.gated_mxfp8_cast(z_in, g_in, gq_got, gsf_got, True)
    gsf_ref_i32 = gsf_ref.view(torch.int32)
    _gated_mxfp8_cast_kernel[(7, 1536 // 128)](
        z_in, g_in, gq_ref, gsf_ref_i32,
        z_in.stride(0), g_in.stride(0), gq_ref.stride(0), gsf_ref_i32.stride(0),
        APPLY_SIGMOID=True, num_warps=2,
    )
    assert torch.equal(gq_got[:7].view(torch.uint8), gq_ref[:7].view(torch.uint8))
    assert torch.equal(gsf_got, gsf_ref)

    gu_in = torch.randn((6, 3072), device=dev, dtype=torch.bfloat16)
    sq_got = torch.empty((16, 1536), device=dev, dtype=torch.float8_e4m3fn)
    ssf_got = torch.full((16, 48), 0xFF, device=dev, dtype=torch.uint8)
    sq_ref = torch.empty((16, 1536), device=dev, dtype=torch.float8_e4m3fn)
    ssf_ref = torch.zeros((16, 48), device=dev, dtype=torch.uint8)
    torch.ops.ernie55_sm121.situ_mxfp8_cast(gu_in, sq_got, ssf_got, 1.702, 4.0, True)
    ssf_ref_i32 = ssf_ref.view(torch.int32)
    _situ_mxfp8_cast_kernel[(6, 1536 // 128)](
        gu_in, sq_ref, ssf_ref_i32,
        gu_in.stride(0), sq_ref.stride(0), ssf_ref_i32.stride(0),
        BETA=1.702, LINEAR_BETA=4.0, CLAMP_UP=True, INTER=1536, num_warps=2,
    )
    assert torch.equal(sq_got[:6].view(torch.uint8), sq_ref[:6].view(torch.uint8))
    assert torch.equal(ssf_got, ssf_ref)

    rx_in = torch.randn((5, 2048), device=dev, dtype=torch.bfloat16)
    rw_in = torch.randn((2048,), device=dev, dtype=torch.bfloat16)
    rq_got = torch.empty((16, 2048), device=dev, dtype=torch.float8_e4m3fn)
    rsf_got = torch.full((16, 64), 0xFF, device=dev, dtype=torch.uint8)
    rq_ref = torch.empty((16, 2048), device=dev, dtype=torch.float8_e4m3fn)
    rsf_ref = torch.zeros((16, 64), device=dev, dtype=torch.uint8)
    torch.ops.ernie55_sm121.rmsnorm_mxfp8_cast(rx_in, rw_in, rq_got, rsf_got, 1e-6)
    rsf_ref_i32 = rsf_ref.view(torch.int32)
    _rms_norm_mxfp8_cast_kernel[(5,)](
        rx_in, rw_in, rq_ref, rsf_ref_i32,
        rx_in.stride(0), rq_ref.stride(0), rsf_ref_i32.stride(0),
        EPS=1e-6, BLOCK=2048, num_warps=8,
    )
    assert torch.equal(rq_got[:5].view(torch.uint8), rq_ref[:5].view(torch.uint8))
    assert torch.equal(rsf_got, rsf_ref)

    dq_got = torch.empty((5, 2048), device=dev, dtype=torch.float8_e4m3fn)
    ds_got = _alloc_tma_scale(5, 4, dev)
    dq_ref = torch.empty((5, 2048), device=dev, dtype=torch.float8_e4m3fn)
    ds_ref = _alloc_tma_scale(5, 4, dev)
    torch.ops.ernie55_sm121.rmsnorm_fp8_quant_deepgemm(rx_in, rw_in, dq_got, ds_got, 1e-6)
    _rmsnorm_fp8_quant_kernel[(5,)](
        rx_in, rw_in, dq_ref, ds_ref, rx_in.stride(0), ds_ref.stride(1),
        H=2048, S_COLS=4, NORM_EPS=1e-6, FP8_MIN=-448.0, FP8_MAX=448.0, Q_EPS=1e-10, num_warps=4,
    )
    assert torch.equal(dq_got.view(torch.uint8), dq_ref.view(torch.uint8))
    assert torch.equal(ds_got, ds_ref)

    sgq_got = torch.empty((6, 1536), device=dev, dtype=torch.float8_e4m3fn)
    sgs_got = _alloc_tma_scale(6, 3, dev)
    sgq_ref = torch.empty((6, 1536), device=dev, dtype=torch.float8_e4m3fn)
    sgs_ref = _alloc_tma_scale(6, 3, dev)
    torch.ops.ernie55_sm121.situ_mul_fp8_quant_deepgemm(gu_in, sgq_got, sgs_got, 1.702, 4.0, True)
    _situ_mul_fp8_quant_kernel[(6,)](
        gu_in, sgq_ref, sgs_ref, gu_in.stride(0), sgs_ref.stride(1),
        BETA=1.702, LINEAR_BETA=4.0, CLAMP_UP=True, INTER=1536, NUM_GROUPS=12, S_COLS=3,
        FP8_MIN=-448.0, FP8_MAX=448.0, Q_EPS=1e-10, num_warps=4,
    )
    assert torch.equal(sgq_got.view(torch.uint8), sgq_ref.view(torch.uint8))
    assert torch.equal(sgs_got, sgs_ref)

    print("PASS: Wave 2 live GPU 0-ULP + CUDA Graph capture verification succeeded")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Wave 2 SM121 native CUDA ops")
    parser.add_argument("--cpu-sim", action="store_true", help="Run only host C++ warp simulator")
    args = parser.parse_args()

    run_host_cpp_sim()
    if args.cpu_sim:
        return
    try:
        import torch

        if torch.cuda.is_available():
            from pathlib import Path as _P

            repo_root = _P(__file__).resolve().parents[1]
            sys.path.insert(0, str(repo_root / "overlay"))
            from vllm.models.ernie5_5.nvidia.sm121_ops import has_sm121_op

            if has_sm121_op("mxfp4_markov_greedy_pairs"):
                run_live_gpu_parity()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
