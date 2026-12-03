# 2026-12-03 Overnight Lossless Tuning Plan (FLARE `gb10` Synthesis + ERNIE Code Audit)

- **Created:** 2026-12-03 13:15 KST
- **Scheduled Window:** 2026-12-03 night ~ 2026-12-04 early morning KST (overnight autonomous run)
- **Status:** Ready for execution (code-audited against `v0.4.2` `d84ef2898` / `150bd89cc` + `local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE@gb10` + `flashinfer#175` / `#191` + `hyperflare-recipes#24`)
- **Target Environment:** 2x NVIDIA DGX Spark (GB10, `sm_121a`, TP2, direct dual-rail ConnectX-7 RoCE twin-x4, `MemTotal 123.18 GiB` UMA, default `MAX_MODEL_LEN=1048576` `1M`, `GPU_MEM_UTIL=0.90`, `--cpuset-cpus=5-19`)
- **Baseline:** `spark-ernie55:d84ef2898` (`v0.4.2`, bench `150bd89cc`, `DEV_TREE=0 DEV_UNFREEZE=0`, unlocked clocks GPU `3,003 MHz` / CPU `3.9 GHz` `performance`, serving proxy isolated)
  - `sparkDash DecodeBench` (`1M`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `n=3` median):
    - `structured`: `142.2 / 232.1 / 378.5 / 609.5 tok/s` (`C=1 / C=2 / C=4 / C=8`; `ITL p50: 55.1 / 64.4 / 80.7 / 102.7 ms`)
    - `code`: `91.5 / 131.5 / 184.7 / 267.9 tok/s` (`ITL p50: 59.5 / 74.7 / 100.8 / 142.6 ms`)
    - `prose`: `45.5 / 70.1 / 112.1 / 169.2 tok/s` (`ITL p50: 48.0 / 54.9 / 69.0 / 88.7 ms`)
  - Post-`DecodeBench` `T=0` (`max_tokens=256`): `C=1 49.3 tok/s (50.6 ms)` / `C=2 76.0` / `C=4 126.6 (85.1 ms)` / `C=8 177.1 tok/s (119.4 ms)`
  - `sparkDash PrefillBench` (`1M`, raw): `4K 3,663.7` / `8K 3,861.7` / `16K 3,931.8` / `32K 3,972.5` / `64K 3,861.5` / `128K 3,591.0 tok/s`
  - Memory & Integrity: KV pool **`3,445,094` tokens** (`3.29x` @ `1M`, `6.57x` @ `524K`); `head MemAvailable` idle `6.01-6.12 GiB` / stress min `4.00-4.15 GiB`; `quality_gate (256)` `10/10 exact`, `KL=0.00000`, `dPPL=+0.00%`, `loops=0/10`; `verify_c4_m64` `0.000000 max_dlp`; `0 B` spills across modified kernels.
- **Pre-Verified Codebase & Checkpoint Geometry Facts:**
  - **Already Present in `v0.4.2` (Do Not Re-Implement):**
    1. Sun et al. Exact Block Verification + TP2 row-sharded control verification (`rejection_sample_method="block"` + `SPARK_ERNIE_SHARD_CTRL_VERIFY=1`, preserving `top_p=0.95` and `multimax` unlike FLARE's `top_p=1.0`-locked path).
    2. SP row-sharded prefill (`ernie5_5/nvidia/sp_prefill.py` Peer-Half `rs_direct_send` for `M > 256`).
    3. Async-proxy consumer fence before TMA buffer release (`patches/tilelang/0009-consumer-fences.patch`, matching the correctness fix in `flashinfer#175`).
    4. MoE decode `evict_first` + row-banded `L2PF` (`L2`) + 2-bank IRLS confidence estimator.
  - **Newly Uncovered Lossless Opportunities from Code Audit:**
    1. **Expert Scale Granularity & Bit-Width Gap (`tilelang/scale_codes.py:157`):** Target has `42` MoE layers x `512` experts; per TP2 rank, `w13` (`[512, 2048, 2048]`, `64` scales/row) + `w2` (`[512, 2048, 1024]`, `32` scales/row) = `100,663,296` UE8M0 bytes/layer = **`4,032 MiB` (`3.9375 GiB` / `4.23 GB`) raw UE8M0 per rank** (`+3` DSpark MoE layers). Currently `pack_expert_scale_codes` tests `expert_delta <= 3` across **all `196,608` scales of an entire expert**: a single outlier scale forces the whole expert from `2-bit` (`narrow=1`) back to `4-bit` (`narrow=0`, `2x` bytes). Even at 100% `2-bit`, resident scales take `1,008 MiB + 84 MiB base = 1,092 MiB` (`1.07 GiB`/rank). Moving to **1-bit CSF (`optimal row_base` `84 MiB` + `1-bit` delta plane `504 MiB` + sparse tile-indexed exception patch `< 30 MiB` ~= `0.60 GiB`/rank)** reclaims **`~0.47 GiB` to `~1.45 GiB` per rank** (`100%` bit-exact) and cuts decode scale `cp.async` staging traffic by `2x-4x`.
    2. **`markov_w2` L2 Overflow at `C >= 2` (`dspark.py:160` & `speculator.py:628`):** TP2 12-bit `packed_bf16` `markov_w2` (`[100608, 256]`) is **`36.84 MiB` (`38.63 MB`)**, exceeding GB10's `24 MiB` L2. Cauchy-Schwarz screening (`use_screened_markov`) only activates at `num_reqs == 1` (`C=1`); at **`C=2, 4, 8`**, screening is OFF and the 7-step sequential Markov loop streams `36.84 MiB` repeatedly from LPDDR5X. Quantizing `markov_w2` to **NVFP4 (`13.82 MiB`/rank << `24 MiB` L2)** or **Row-Scaled FP8 (`24.95 MiB`/rank)** **reduces resident memory by `11.9-23.0 MiB`/rank** AND keeps NVFP4 `markov_w2` resident in L2 across steps `1..6`, while target Block Verification keeps output distributions **100% lossless (`KL = 0.00000`)**.
    3. **Shared `589.5 MiB` `draft_head` Bandwidth Floor (`dspark.py:516, 616`):** `Ernie5_5DSparkForCausalLM` shares target's 12-bit `packed_bf16` `lm_head` (`[100608, 4096]` = `618.14 MB` / `589.5 MiB` per rank -> `~2.72 ms/step` pure DRAM floor). Investing **`221.1 MiB`/rank** of Track 1's CSF memory savings into a dedicated **NVFP4 `draft_head`** (`206.0 MB` E2M1 + `25.8 MB` E4M3 scales = `231.8 MB`) cuts `compute_draft_logits_local` weight traffic by **`-62.5%` (`-386.3 MB/step`, `~1.7 ms/step`)** while keeping `target.lm_head` untouched (`100%` lossless output) and still leaving net positive UMA/KV gains from Track 1.
    4. **Unfused Decode `cast_mxfp8` Round-Trips (`ernie5_5/nvidia/moe.py:1185-1203`):** On every decode/verify step (`M <= 64`), `fc1_latent_proj(x_2d)[0]` writes `[M, 2048]` BF16 to DRAM without `provide_mxfp8`, forcing `TileLangExperts._mxfp8_input` (`fused_moe/tilelang.py:55`) to launch a standalone `cast_mxfp8` kernel **`45` times/step** (`42` target + `3` DSpark MoE layers). Similarly, `mhc_fused_post_pre_tilelang` writes `[M, 4096]` BF16 followed by standalone `cast_mxfp8` **`92` times/step** (`~137` extra launches + PDL breaks/step).

---

## 1. Executive Summary & Execution Pipeline

All Python / TileLang tracks (**Phase 0, Tracks 1 to 4**) iterate rapidly via `DEV_TREE=1 DEV_UNFREEZE=1` (`./scripts/dev-sync.sh`). **Phase 5** consolidates all accepted wins into a single standalone Docker build, clean node reboot, and full `DEV_TREE=0 DEV_UNFREEZE=0` production qualification.

| Order | Track | Inspiration / Source | Iteration Mode | Expected Impact | Risk |
|---:|---|---|---|---|---|
| 0 | Offline checkpoint E8M0 CSF histogram + offline draft-head acceptance audit + live `v0.4.2` decode/prefill kernel trace | Code audit + `flashinfer#191` | Read-only + offline scripts | Exact byte savings & `E[accepted]` gate before writing kernels | None |
| 1 | Lossless **1-bit CSF** expert scale compression (`optimal mode base` + 1-bit plane + sparse tile exceptions) + inline TileLang MoE decode | FLARE `gb10` + `flashinfer#191` + `scale_codes.py` audit | `DEV_TREE=1` | **`+0.47 to +1.45 GiB/rank` UMA/KV reclaimed** (`+65K..+205K` KV tok @ `1M`) + `2x-4x` lower scale `cp.async` traffic, `100%` bit-exact | Low-Medium |
| 2 | Lossless-output DSpark proposal head quantization: **2A** L2-resident `NVFP4`/`FP8` `markov_w2` (`36.8 -> 13.8 MiB`) + **2B** dedicated `NVFP4` `draft_head` (`589.5 -> 221.1 MiB`, funded by Track 1) | FLARE `gb10` (`--markov-head-quantization fp8 --draft-head-quantization nvfp4`) | `DEV_TREE=1` | **`-1.5 to -3.5 ms/step` at `C=2..8`** + **`-1.0 to -1.7 ms/step` at `C=1`**, `100%` lossless target verification (`KL=0.00000`) | Medium (gated on `E[accepted]`) |
| 3 | Decode epilogue MXFP8 fusion: **3A** `fc1_latent_proj` -> `MXFP8Rows` (`-45` launches/step) + **3B** `mhc_fused_post_pre` dual BF16+MXFP8 output (`-92` launches/step) | FLARE `gb10` (`attention_hc` MXFP8 fusion) + `moe.py:1192` audit | `DEV_TREE=1` | **`-0.8 to -2.0 ms/step` across `C=1..8`** (`~137` fewer launches/PDL breaks per step), `100%` bit-exact (`0` ULP) | Low |
| 4 | SM121 HCA/DSA prefill 2-stage `K_bf16` / warp-specialized register-budget audit (`240/32` `setmaxnreg`) | FLARE `gb10` (`flashinfer#175` register-recycled MLA prefill) | `DEV_TREE=1` | **`+4%..+12%` `PrefillBench (8K..64K)`** (`4.0K..4.4K+ tok/s` raw), `0` byte diffs | Medium (time-boxed) |
| 5 | Single standalone Docker rebuild, clean reboot, full `DEV_TREE=0` suite, KV pool expansion check & docs | Standard workflow | Docker build | Reproducible `v0.4.3` production image + expanded KV pool | Low |

**Combined Realistic Target (`1M` context, unlocked clocks, `KL = 0.00000`):**
- **Memory / KV Pool:** Net **`+0.30 to +1.20 GiB/rank`** even WITH Track 2B's dedicated NVFP4 draft head (`+0.50 to +1.45 GiB/rank` if Track 2A only), expanding the `1M` KV cache pool from `3.45M` toward **`3.65M-3.95M` tokens** while keeping `head` stress min `MemAvailable >= 4.0 GiB`.
- **Decode (`T=1.0, top_p=0.95` & `T=0`):** `-2.5 to -5.5 ms/step` at `C=2..8` (`+4%..+10%` across `structured`, `code`, `prose`) and `-1.5 to -3.0 ms/step` at `C=1`.
- **Prefill (`8K..64K`):** `+4%..+10%` if Track 4 passes spill/exactness gates (`0%` regression floor otherwise).

---

## 2. Mandatory Global Rules, Clocks & Quality Gates

Every track must pass all gates below before merging into the working `vllm-ernie` branch (`ernie55`):

1. **Unlocked Clocks, Thermal Gating & Proxy Isolation (Zero Exceptions):**
   - Before every benchmark on both `head` and `worker`: unlock GPU clocks (`sudo nvidia-smi -rgc`, verify `3,003 MHz` ceiling) and CPU `performance` governor (`3.9 GHz` big cores).
   - Run with `--cool-nodes` (`GPU <= 60°C, CPU <= 70°C`) and isolate external serving-proxy traffic during `bench_sparkdash_protocol.py`.
2. **Strict Lossless & Register-Spill Gates:**
   - **Register Spills:** `tools/check_spills.py --max-spills 0` must report **`0 B` (`STK=0, LOC=0`)** on every new or modified TileLang/CUDA kernel.
   - **`T=0` Exactness:** `tools/quality_gate.py collect --max-tokens 256` vs `v0.4.2` (`150bd89cc`) baseline must pass **`10/10 exact`, `KL(p50/p95/max)=0.00000`, `dPPL=+0.00%`, `loops=0/10`** (Note: even under Track 2's quantized proposal heads, `T=0` greedy target verification with batch-invariant target forward MUST produce 100% identical committed token sequences!).
   - **Batch Invariance:** `verify_c4_m64` (`T1`-`T6`, `C=1..4`, `seq > 128`) must pass **`OVERALL_M64_C4_PASS=True` (`0.000000 max_dlp`)** on all target-model kernels (Tracks 1, 3, 4).
   - **Stochastic Verification Integrity (Track 2):** Confirm `draft_probs` stays `None` (one-hot deterministic proposal `q(x_d) = 1.0`) or matches the exact sampling law so `RejectionSampler` / `tilelang_rejection` preserves the exact target law `p` without touching `target.lm_head`.
3. **Adoption / Revert Gate:**
   - Adopt a track/sub-track only if all quality gates pass AND target metrics improve by `>= 1.0%` throughput (or `>= 0.5 ms/step` decode reduction, or `>= 400 MiB/rank` lossless memory reclamation in Track 1 with `<= 0.5%` speed noise) and no cell in `DecodeBench` (`C=1..8`) or `PrefillBench` (`4K..128K`) regresses by `> 1.0%`.
   - Revert failed sub-tracks immediately and log measured numbers + root cause in [docs/rejected.md](../rejected.md).
4. **Do-Not-Repeat Guardrails (from [rejected.md](../rejected.md) & `v0.4.2` Audit):**
   - **Never** emit `cp.async.cg.shared.global.L2::cache_hint` on `sm_90+` (CUDA 13 `ptxas` bug) -> do NOT attach `evict_first` to `cp.async` kernels (`mxfp8_gemm_decode`, `vocab_packed_projection_kernel`).
   - **Never** quantize target attention QK to FP8/NVFP4 (`#47`), target MoE activations to W4A4 (`#16`), or target RoCE AllReduce wire payload to FP8 on decode (`#11`).
   - **Never** break `C=1` Cauchy-Schwarz screening (`use_screened_markov` at `num_reqs == 1`) unless a replacement kernel beats `C=1` end-to-end wall time on `prose`, `code`, and `structured` simultaneously.
   - **Never** read extra global/sys DRAM flags inside hot decode loops on GB10 UMA (`2026-12-02` Track 6B lesson: pass mode switches as launch-time scalars / constexprs).

---

## 3. Detailed Phase-by-Phase Execution Plan

### Phase 0: Checkpoint Scale Histogram, Proposal Head Audit & Live `v0.4.2` Trace (~20 min)

**Goal:** Measure exact ERNIE-5.5 scale compressibility and offline DSpark proposal acceptance impact before modifying GPU kernels.

1. **0A: Offline Routed-Expert E8M0 Scale Compression Audit (`tools/audit_csf_scales.py`):**
   - Read only the `w1_weight_scale_inv` / `w3_weight_scale_inv` / `w2_weight_scale_inv` (or repacked block-32 UE8M0) tensors from the local `ERNIE-5.5-Flash-Preview` safetensors shards across all `42` target MoE layers + `3` DSpark layers (takes `< 15 s` on NVMe, zero GPU server downtime).
   - Compute and print for TP2 (`rank 0` and `rank 1`):
     1. Raw UE8M0 bytes (`expected: 4,032.0 MiB/rank` across 42 target layers + DSpark).
     2. Current `pack_expert_scale_codes` (`scale_codes.py:146`): fraction of experts with `expert_delta <= 3` (`narrow=1`, 2-bit) vs `expert_delta > 3` (`narrow=0`, 4-bit), and exact current resident bytes per rank.
     3. **Tile-granularity 2-bit** (`tile_delta <= 3` per `[block_N=128, 4]` K-block) + sparse exception count.
     4. **1-bit CSF (`optimal row_base`)**: for each row `r`, choose `base[r] = argmax_b count(e[r, :] in {b, b + 1})` (handling TP zero-padded columns identically to `_row_deltas`), count total exception entries `e not in {base, base + 1}` across `(expert, bx, ko)` tiles, and compute exact resident bytes for:
        - `base`: `[E, N]` `uint8` (`84.0 MiB` across 42L)
        - `bits_1b`: `[E * n_blocks * k_blocks, block_N // 2]` `uint8` (`4` K32 1-bit deltas per row -> `64 B` per `128`-row tile = `504.0 MiB` across 42L)
        - `tile_exc_offsets` (`uint32` `[num_tiles + 1]` = `10.5 MiB` or `uint16` per-expert delta offsets = `5.25 MiB`) + `exc_entries` (`uint16` `(row_in_tile << 9) | (k_in_4 << 7) | exact_exp_or_delta` or `uint32`).
   - Record exact net MiB saved per rank vs current `v0.4.2`.

2. **0B: Offline DSpark Quantized-Head Acceptance Audit (`tools/audit_draft_heads.py`):**
   - Load `lm_head.weight` (`[201216, 4096]` BF16 + `multimax_ranges`/`ts`) and `model.mtp.markov_head` (`embed` + `head.weight` `[201216, 256]` BF16) on GPU (standalone quick script before or alongside server trace).
   - Over saved hidden states `(sample_hidden, prev_tokens, target_greedy_tokens)` collected from 12 representative prompts (`4 prose`, `4 code`, `4 structured/Korean`, `128` steps each):
     - Measure exact top-1 draft agreement and simulated 7-step accepted prefix length `E[accepted]` under:
       1. Baseline: `12-bit packed_bf16` `draft_head` + `12-bit packed_bf16` `markov_w2`
       2. `markov_w2` = **Row-Scaled FP8** (`E4M3` + `FP32` row amax/448, `24.95 MiB`/rank)
       3. `markov_w2` = **Block-32 MXFP8** (`25.35 MiB`/rank) and **Group-16 NVFP4** (`E2M1` + `E4M3` scale + `FP32` global gain, `13.82 MiB`/rank)
       4. `draft_head` = **Block-32 MXFP8** (`399.1 MiB`/rank) and **Group-16 NVFP4** (`221.1 MiB`/rank), combined with the winning `markov_w2` format.
   - **Decision Rule:** Break-even budget for `draft_head` NVFP4 (`~1.7 ms/step` faster on a `~55 ms` step = `-3.1%` step time) tolerates at most `-1.5%` relative change in `1 + E[accepted]`; `markov_w2` NVFP4/FP8 (`~1.0-2.0 ms/step` faster at `C=2..8`) tolerates at most `-1.0%` change in `1 + E[accepted]`. Pick only formats whose simulated `(1 + E[accepted]) / step_ms` is strictly positive!

3. **0C: Short `v0.4.2` Per-Kernel Baseline Trace (`C=1, C=8` Decode & `8K` Prefill):**
   - Run `tools/profile_run.py` / `trace_top.py` on `v0.4.2` (`150bd89cc`) to record exact baseline µs/step for `grouped_fp8_fp4_gemm`, `cast_mxfp8`, `mhc_fused_post_pre_tilelang`, `fc1_latent_proj`, `compute_draft_logits_local`, `markov_greedy_pairs_local` / `markov_bias_local`, and `_hca_bf16_1tok_1sync_kernel`.

---

### Track 1: Lossless 1-Bit CSF Expert Scale Compression + Inline TileLang MoE Decode (~75 min, `DEV_TREE=1`)

**Why:**
- Reclaims **`~0.47 to ~1.45 GiB/rank`** of resident GPU/UMA weight memory with **zero numerical loss (`0` bit difference)**, directly expanding the `1M` KV cache pool (and funding Track 2B's dedicated draft head with net memory surplus), while shrinking per-tile scale `cp.async` reads in `grouped_fp8_fp4_gemm` to **`64 B` per `(128-row, K128)` stage** (only `4` threads issuing one `16 B` `cp.async` each!).

**Exact Design & Implementation Steps:**

1. **1A: Optimal-Mode 1-Bit CSF Encoder & Bit-Exact Verifier (`overlay/vllm/models/deepseek_v4_1/tilelang/scale_codes.py`):**
   - **Critical Pitfall Fix (Mode vs Minimum):** Do **NOT** set `row_base = row_min` for 1-bit encoding! A single downward outlier (`e.g., 118` when 63 other blocks are `121..122`) would turn 63 blocks into exceptions if `base = 118`. Instead, find the optimal `base[e, r]` maximizing count in `{base, base + 1}` (vectorized over candidate offsets or 2-wide sliding histogram over `delta_from_min in 0..15` - only `15` window positions to check in pure PyTorch tensor ops, taking `< 50 ms`/layer!).
   - **Tile-Major Storage Layout (`block_N = 128`, `4` K32 scales per `block_K = 128` stage):**
     - `base`: `uint8 [E, N]` (`1 B/row`, identical to today's `SFBase`).
     - `bits_1b`: `uint8 [num_tiles, 64]` where `num_tiles = E * (N // 128) * k_blocks`. Each pair of rows `(2*p, 2*p+1)` packs its `2 x 4 = 8` 1-bit flags (`0` if `e == base`, `1` if `e == base + 1`, `0` if exception) into **one `uint8` byte** (`low nibble = row 2*p`, `high nibble = row 2*p+1`). Total = `64 B` (`4 x 16 B`) per tile!
     - **Sparse Exception Table (Zero-Overhead Fast Path on Clean Tiles):**
       - `tile_exc_bounds`: `int32 [num_tiles + 1]` prefix sum of exceptions per `(expert, bx, ko)` tile (`~6.7 MiB` for `w13` + `~3.4 MiB` for `w2` across 42L, or `uint16` local offsets per `(expert, bx)` + `int32 [E * n_blocks + 1]` = `~3.5 MiB` total).
       - `exc_records`: `uint16 [total_exceptions]` packing `(row_in_tile_7b << 9) | (byte_in_word_2b << 7) | signed_or_unsigned_replacement` (since `0 <= e - row_min <= 15` already holds across 100% of blocks, `4` bits of `delta_from_base` or raw `8-bit` exponent in a `uint32` `(row_in_tile << 16) | (byte_idx << 8) | exact_ue8m0_byte` takes only `4 B` per exception - even at `1%` exceptions across `100.6M` scales, `1M x 4 B = 4 MiB`/layer? Wait: `1%` across **all 42 layers** (`4.23B` scales) = `42M x 4 B = 168 MiB`, or with `uint16` `(row_7b << 9) | (k_2b << 7) | raw_exp_7b` - check UE8M0 range in Phase 0A: UE8M0 exponents cluster in `105..135`, easily fitting `uint16` `(row_7b << 9) | (k_2b << 7) | (exp - 64)_7b` = **`2 B/exception` -> `84 MiB` at 1%, `17 MiB` at 0.2%!**). Use Phase 0A's exact measured span to pick `uint16` (2B) vs `uint32` (4B).
   - Add unit self-check in `pack_expert_csf_1bit` verifying reconstructed `uint32` scale words match raw `pack_scale_words(exponents)` **100% bit-for-bit** on layer 1 before freeing raw scales.

2. **1B: Inline 1-Bit CSF Staging & Expansion in `grouped_fp8_fp4_gemm` (`tilelang/moe.py` & `fused_moe/tilelang.py`):**
   - Gate behind `SPARK_ERNIE_MOE_CSF_1BIT=1` (default `1` once qualified; `0` falls back to existing `coded_scales + narrow_codes`).
   - In `load_weight_tile`:
     - Only `tx < 4` issue a single `16 B` `T.ptx_cp_async` from `SFB_1bit[tile_idx, tx * 16]` into `SFC1_shared[s, tx * 16]` (`64 B` SMEM/stage instead of `256 B`!).
   - After `cp_async_barrier` wait on stage `s`, expand `SFB_shared[s, j, 0]` (`uint32` for `j in 0..127`):
     - Thread `j` (`tx < 128`, or loop for `threads=64`) reads `byte_val = SFC1_shared[s, j >> 1]`, shifts `nibble = (byte_val >> ((j & 1) * 4)) & 0xF`, spreads the 4 bits into bytes:
       `spread = ((nibble * 0x00204081) >> 7) & 0x01010101` (Wait: verify bit positions! Bit 0 -> byte 0 (`<<0`), bit 1 -> byte 1 (`<<7`), bit 2 -> byte 2 (`<<14`), bit 3 -> byte 3 (`<<21`): `(nibble & 1) | ((nibble & 2) << 7) | ((nibble & 4) << 14) | ((nibble & 8) << 21)` - **4 simple PTX bitwise ops, 100% exact, 0 LUT, 0 branches!**), and writes `SFB_shared[s, j, 0] = base_word + spread`!
     - Then, check tile exception bounds `e_start = ExcOffsets[tile_idx]`, `e_end = ExcOffsets[tile_idx + 1]`. Because `(expert, bx, ko)` is **uniform across the entire CTA**, `if e_start < e_end:` is a **warp-uniform branch** (zero cost on exception-free tiles!). When taken, `T.sync_threads()` (or warp-synchronous write before MMA fence), threads `tx < (e_end - e_start)` patch the exact byte `SFB_shared_u8[s, rec_row, rec_k] = rec_exp`!
   - Wire `csf_1bit` across all 3 tile heights (`decode_block_M=16`, `block_M=32`, `prefill_block_M=96`, including `fuse_swiglu=True` + `situ`), and update `expert_slots` metadata only if `slot_cache` is unused (`slot_cfg is None` on ERNIE TP2 resident mode).

3. **1C: Verification & Benchmark Gate:**
   - Run `tools/check_spills.py --max-spills 0` on all compiled `grouped_fp8_fp4_gemm` cubins (`decode`, `mid`, `prefill`, `w13`, `w2`).
   - Run `verify_c4_m64` (`0.000000 max_dlp`) and `quality_gate (256)` (`10/10 exact`, `KL=0.00000`).
   - Record exact KV cache token count increase at `GPU_MEM_UTIL=0.90` (`expected: 3.45M -> 3.60M-3.90M+ tokens`) and verify `DecodeBench` (`C=1..8`) + `PrefillBench` (`4K..128K`).

---

### Track 2: Lossless-Output DSpark Proposal Head Quantization (`markov_w2` + Optional `draft_head`) (~70 min, `DEV_TREE=1`)

**Why:**
- Shrinks DSpark `markov_w2` (`36.84 MiB` -> `13.82 MiB` NVFP4 or `24.95 MiB` FP8) so it **fits inside GB10's `24 MiB` L2 cache** across the 7 sequential Markov steps at `C=2..8` (saving `12-23 MiB`/rank of memory too), and optionally replaces DSpark's `589.5 MiB` shared `packed_bf16` head read with a `221.1 MiB` NVFP4 `draft_head` (`-62.5%` DRAM bytes/step) while keeping `target.lm_head` untouched (`100%` lossless output).

**Implementation Steps:**

1. **2A: L2-Resident `NVFP4` / Row-Scaled `FP8` `markov_w2` (`ernie5_5/nvidia/dspark.py` + `tilelang/vocab.py`):**
   - Select the winning `markov_w2` format from Phase 0B (`nvfp4` `13.82 MiB` preferred if `E[accepted]` drop `< 0.5%`, else `fp8` `24.95 MiB`).
   - Gate behind `SPARK_ERNIE_MARKOV_HEAD_QUANT` (`nvfp4` | `fp8` | `packed_bf16`).
   - In `tilelang/vocab.py`:
     - Add `nvfp4_vocab_markov_greedy_partials` (or `fp8_vocab_markov_greedy_partials`) mirroring `packed_vocab_markov_greedy_partials` (`vocab.py:2643`): loads `markov_embed` (`[M, 256]` BF16) + quantized `markov_w2` (`[100608, 256]`), adds `base_logits` (`[M, 100608]`), and emits shard top-1 / top-2 `(value, index)` pairs in a **single fused pass** (`no bias tensor` written to DRAM!).
     - Because `13.82 MiB < 24 MiB` L2 (unlike 12-bit `36.84 MiB`), enable fused all-step execution (`steps 0..6`) at `C=1..8` (`_use_fused_markov_greedy_step` returns `True` when `markov_w2_bytes <= 20 MiB`!) **without** evicting L2!
     - **Preserve `C=1` Cauchy-Schwarz Screening:** Build `markov_w2`'s low-rank Cauchy-Schwarz screen weights (`build_screen_weights` in `vocab.py:4589`) from the **dequantized** `markov_w2` rows so the Cauchy-Schwarz upper bound remains 100% mathematically sound for the quantized `markov_w2`, and add a matching quantized `refine` path (or benchmark `C=1` full L2-resident `13.8 MiB` NVFP4 scan vs screened `packed_bf16` directly - `13.8 MiB` at L2 bandwidth `> 1 TB/s` is `< 15 us/step`!).
   - Register all new kernels in `register_warmups` (`0` post-startup JIT compilations).

2. **2B: Dedicated `NVFP4` (or `MXFP8`) DSpark `draft_head` (Gated on Phase 0B `E[accepted]` & Track 1 UMA Surplus):**
   - Proceed ONLY if Phase 0B showed positive net `(1 + E[accepted]) / step_ms` AND Track 1 reclaimed `>= 450 MiB/rank`.
   - Gate behind `SPARK_ERNIE_DRAFT_HEAD_QUANT` (`shared` | `nvfp4` | `mxfp8`).
   - In `Ernie5_5DSparkForCausalLM.process_weights_after_loading` (`ernie5_5/nvidia/dspark.py`):
     - Keep `self.lm_head` pointing to `target.lm_head` for metadata/shard alignment, and create `self.draft_lm_head` holding on-device quantized weights (`nvfp4`: `100,608 x 2048 B` `uint8` + `100,608 x 256 B` `E4M3` scales + `FP32` global scale = `221.1 MiB`/rank; or `mxfp8`: `100,608 x 4096 B` `E4M3` + `100,608 x 128 B` `UE8M0` = `399.1 MiB`/rank, reusing `mxfp8_gemm_decode` native SM121 Tensor Cores!).
     - **Key Hardware Insight (`NVFP4` vs `MXFP8` `draft_head`):** Check `vocab.py:3540`! Existing `nvfp4_vocab_projection` dequantizes E2M1 -> BF16 in SMEM (`66.8 TFLOP/s` BF16 MMA), which is bandwidth-optimal at `C=1..2` (`M=7..14`) but compute-limited at `C=8` (`M=56`), whereas native SM121 `mma_gemm_blockscaled` (`W4A8` NVFP4/MXFP4 or `W8A8` `mxfp8_gemm_decode`) runs on `145-289 TFLOP/s` FP8/FP4 Tensor Cores! Benchmark **both** `nvfp4_vocab_projection` (or block-scaled `W4A8` `draft_head`) and `mxfp8_gemm_decode` on `C=1, 2, 4, 8`!
     - Never modify `target_model.lm_head` or `RejectionSampler` target logits!

3. **2C: Verification & Benchmark Gate:**
   - `tools/check_spills.py --max-spills 0`.
   - `quality_gate (256)` (`T=0`): MUST still be **`10/10 exact`, `KL=0.00000`, `dPPL=+0.00%`** (proving target greedy verification + batch invariance keeps `T=0` output 100% unchanged even when draft proposals change slightly!).
   - `verify_c4_m64`: `0.000000 max_dlp`.
   - `DecodeBench` (`C=1, 2, 4, 8` across `structured`, `code`, `prose`): log **both** `tok/s` (`ITL p50/p95`) and `mean accepted tokens/step`. Keep `2A` and `2B` independently only where wall-clock `tok/s` improves with zero regressions `> 1.0%`.

---

### Track 3: Decode `fc1_latent_proj` & `mHC` Epilogue MXFP8 Fusion (~55 min, `DEV_TREE=1`)

**Why:**
- Eliminates up to **`137` standalone `cast_mxfp8` kernel launches + DRAM round-trips + PDL breaks per decode/verify step** (`45x` after `fc1_latent_proj` `[M, 2048]` + `92x` after `mhc_fused_post_pre_tilelang` `[M, 4096]`), directly mirroring FLARE `gb10`'s `attention_hc` MXFP8 fusion and `flashinfer#191`'s inline latent staging with **zero ULP numerical change**.

**Exact Bit-Identical Implementation Steps:**

1. **3A: `fc1_latent_proj` Decode Epilogue MXFP8 Emission (`moe.py:1192` + `tilelang/gemm.py`):**
   - Inspect `cast_mxfp8` in `vllm/models/deepseek_v4_1/tilelang/linear.py` to match its exact rounding formula bit-for-bit:
     1. Accumulator `C_local` (`fp32`) -> round to `bfloat16` -> cast back to `fp32` (`yv`), exactly as standalone `gemm -> bf16 DRAM -> cast_mxfp8` does!
     2. Over each contiguous `32`-column group (`8` lanes x `4` elements or `16` lanes x `2` elements via `shfl_xor`), compute `amax = max(max_abs, 1e-4)`, `bits = bitcast_i32(amax * (1.0f / 448.0f))`, `ue8m0 = min((bits & 0x7FFFFF) != 0 ? (bits >> 23) + 1 : (bits >> 23), 254)`, `inv_scale = bitcast_f32((254 - ue8m0) << 23)`, and clamp/cast `yv * inv_scale` to `float8_e4m3fn`!
   - Gate behind `SPARK_ERNIE_FUSE_FC1_MXFP8=1`. When `0 < M <= 64` and `not STRICT=1` (actually bit-identical under `STRICT=1` too - verify!), have `fc1_latent_proj` emit `MXFP8Rows(values, scales)` directly (no `[M, 2048]` BF16 buffer read needed by `TileLangExperts`, since neither router nor shared expert reads `routed_hidden_states`!) and pass `with provide_mxfp8(mxfp8_routed): self.experts(...)` in `ernie5_5/nvidia/moe.py:1198`!
   - Verify 0-ULP tensor equality `(values, scales)` vs standalone `fc1_latent_proj + cast_mxfp8` across `M in {1, 7, 8, 16, 32, 64}` before full benchmark.

2. **3B: `mhc_fused_post_pre_tilelang` Dual BF16 + MXFP8 Output (`ernie5_5/mhc.py` + `attention.py` + `moe.py`):**
   - At `M <= 64`, `normed` (`[M, 4096]` BF16) is consumed BOTH as `MXFP8Rows` (by `wq_a+wkv` in attention and `fc1_latent_proj` + `shared_experts.gate_up_proj` in MoE) AND as BF16 (by `index_weights` on DSA layers and `12-bit packed_bf16` router `gate` on MoE layers).
   - Extend `mhc_fused_post_pre_tilelang` (`SPARK_ERNIE_FUSE_MHC_MXFP8=1`) to write **both** `normed_bf16` (`[M, 4096]`, stays hot in L2 for `gate` / `index_weights`) and `(mxfp8_vals [M, 4096], mxfp8_scales [M, 128])` from registers in the same epilogue pass, attaching `provide_mxfp8` into attention and MoE entries (`-92` `cast_mxfp8` launches/step!).

3. **3C: Verification & Benchmark Gate:**
   - `tools/check_spills.py --max-spills 0` (hard gate: if fusing MXFP8 epilogue into `mxfp8_gemm_decode` or `mhc_fused_post_pre` causes register spills or drops occupancy, revert that half and keep only the spill-free half).
   - `verify_c4_m64` (`0.000000 max_dlp`) + `quality_gate (256)` (`10/10 exact`, `KL=0.00000`).
   - `DecodeBench` (`C=1, 2, 4, 8`) + `bench_ernie.py` (`T=0`).

---

### Track 4: SM121 HCA Prefill Double-Buffered `K_bf16` / Register-Budget Optimization (~50 min, Time-Boxed, `DEV_TREE=1`)

**Why:**
- FLARE `gb10` gained `+16.7%..+17.7%` faster MLA prefill on GB10 via `flashinfer#175`'s SM121 register-recycled async pipeline.
- In `ernie5_5/nvidia/hca_sm120.py`, `_hca_bf16_1tok_1sync_kernel` (`SPARK_ERNIE_HCA_BF16=1`, 37 layers) currently runs `1` row per CTA (`256` threads) with a single `K_bf16` shared buffer (`32 x 512 x 2 B = 32 KiB`), `Q_s` (`64 x 512 x 2 B = 64 KiB`), and `P_shared` (`64 x 32 x 2 B = 4 KiB`) -> **`100 KiB` total SMEM**, hitting GB10's `99 KiB/block` ceiling and serializing `wait_group(0) -> sync_threads() -> dequant_k -> sync_threads() -> compute_tile` in every `BI=32` chunk!

**Implementation Steps (Strict 50-min Time-Box):**
1. **4A: Inspect `_hca_bf16_1tok_1sync_kernel` Resource Usage (`hca_sm120.py`):**
   - Dump exact `REG`, `SMEM`, and `SPILL` of `_hca_bf16_1tok_1sync_kernel` via `cuobjdump --dump-resource-usage`.
   - Check why SMEM is near `99 KiB`: `Q_s` (`64 x 512` BF16 = `64 KiB`) stays in SMEM even though math warps can hold `Q` in fragments or reuse `P_shared` (`4 KiB`) / `U_s` (`2 KiB`) lifetimes, OR for flat `SPARK_ERNIE_HCA_BF16=1` (where KV is already expanded to flat BF16 before the kernel!), check whether `T.Pipelined(..., num_stages=2)` with `BI=16` (`K_bf16`: `2 x 16 x 512 x 2 B = 32 KiB` total, same SMEM as single-buffered `BI=32`!) or warp-specialized TMA (`threads=256+32` or `128+32` with `setmaxnreg` `240/32`) hides global KV load latency behind `Q@K^T` and `P@V` MMAs!
2. **4B: A/B Prototype (`SPARK_ERNIE_HCA_BF16=2`):**
   - Implement clean opt-in `SPARK_ERNIE_HCA_BF16=2` in `hca_sm120.py` without touching the default `=1` path until verified.
   - Verify **bit-exact or `0` `quality_gate` diffs** (`10/10 exact`, `KL=0.00000`, `16K/64K/128K` needles `3/3 PASS`), `0 B` spills (`check_spills.py`), and benchmark `PrefillBench` (`4K..128K`) + `bench_multiprefill.py` (`1x8K`, `2x8K`, `4x4K`).
   - If speedup `< +2.0%` or compile/spill issues exceed the 50-minute time-box, cleanly drop `=2` and log in `docs/rejected.md`.

---

### Phase 5: Standalone Docker Build, Clean Reboot & Full `v0.4.3` Production Qualification (~45 min)

1. **Sync & Build:**
   - Sync overlay (`./scripts/sync-overlay.sh`), verify `overlay/VLLM_REV` matches the clean `vllm-ernie` commit hash, build standalone `spark-ernie55:<rev>` on `head`, and stream image to `worker`.
   - Clean-reboot both `head` and `worker` (`DEV_TREE=0 DEV_UNFREEZE=0`), unlock GPU (`3,003 MHz`) and CPU (`3.9 GHz` `performance`) clocks, and verify `memguard` active on both nodes.
2. **KV Pool & Headroom Tuning Check:**
   - Boot at default `MAX_MODEL_LEN=1048576` (`1M`), `GPU_MEM_UTIL=0.90`.
   - Record exact new KV cache token capacity (`baseline: 3,445,094 tokens`) and `head` / `worker` `MemAvailable` at boot, idle (`>= 5.8 GiB`), and `DecodeBench C=8 + 128K` stress min (`>= 4.0 GiB`).
3. **Full Qualification Matrix (Must Pass 100%):**
   - `tools/check_spills.py --max-spills 0` -> `0 B` spills across all kernels; `0` post-startup JIT warnings in server logs.
   - `verify_c4_m64` (`T1`-`T6`) -> `0.000000 max_dlp` (`OVERALL_M64_C4_PASS=True`).
   - `tools/quality_gate.py --max-tokens 256` -> `10/10 exact`, `dPPL=0.00%`, `KL(p50/p95/max)=0.00000`, `loops=0/10`.
   - `tools/bench_sparkdash_protocol.py --mode all` (`n=3` median, `--cool-nodes`, external serving proxy isolated) -> full `DecodeBench` (`C=1, 2, 4, 8` x `structured`, `code`, `prose`) + `PrefillBench` (`4K..128K`).
   - Regression suite: `tools/bench_copy_drafter.py` (`T=0`), `tools/bench_mixed_itl.py` (`C2+32K/64K`, `C4+32K/64K`), `16K/64K/128K` needles (`3/3 PASS`), and `>= 262K` (`292K`) FlashIndexer + short-request preemption check.
4. **Documentation Updates (100% English per `AGENTS.md`):**
   - Write full session report in `docs/sessions/2026-12-04-overnight-flare-tuning.md`.
   - Update [docs/kernel-map.md](../kernel-map.md), [docs/README.md](../README.md) milestones table, `README.md` top-level benchmark tables, and [docs/rejected.md](../rejected.md) for any rejected sub-tracks.
