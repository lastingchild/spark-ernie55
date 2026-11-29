# ERNIE-5.5-Flash TP2 Next Update Plan (+5,000 tok/s Hardware Ceiling · Decode +5–10 tok/s · Freeze Prevention · memguard)

- **Created**: 2026-11-28 21:55 KST
- **Baseline**: `vllm-ernie` `ernie55` `9eb4356d4` (`spark-ernie55:9eb4356d4`, verified 2026-11-28 20:52 KST)
- **Hardware**: 2x NVIDIA DGX Spark GB10 (`head` + `worker`, `TP=2`, `sm_121a`, 48 SMs, 24 MiB L2, 99 KiB dynamic SMEM/block, LPDDR5X theoretical 273 GB/s · measured copy 216.6 GB/s, FP8/W4A8 measured 145–165 TFLOP/s, BF16 measured 66.8 TFLOP/s, dual CX7 200G RoCE ~23 GB/s)
- **Targets (100% lossless, `quality_gate.py` 0/10 new loops · zero PPL degradation · 4K/8K Needle 14/14 pass required)**:
  - **Prefill**: Current 1-chunk 8K `3,645 tok/s` (`~2,200 ms`) -> 1st milestone `4,000+ tok/s` (`<= 2,004 ms`) -> 2x GB10 practical ceiling **8K `4,700–5,150 tok/s` (`1,550–1,700 ms`)** and **16K / `2x8K` `5,050–5,550 tok/s` (`2,950–3,250 ms`)**
  - **Decode (c1)**: Current `decode-code 60.2` (`step 55.8 ms`, `acc 3.34`) / `decode-ko 55.8` (`step 52.5 ms`, `acc 2.97`) / `decode-en 45.8 tok/s` (`step 50.7 ms`, `acc 2.33`) -> **`+5 to +10 tok/s`** (`code 65–72` / `ko 61–68` / `en 51–58 tok/s`)
  - **Responsiveness · Operational Safety · KV Pool**: `ds41f` 1126 anti-freeze scheduler (`--prefill-yield short` + dynamic 16K prefill amortization switch) + permanent 2-stage `memguard` on `head` / `worker` + wasted memory reclamation (`M1~M7`) · KV pool expansion (`1.22M -> 1.9–2.1M`, or `2.4–2.7M tok` with `direct` + `memguard`)

---

## 1. 2x GB10 Prefill Hardware Ceiling and MoE 69.7 GB Amortization Mechanics

### 1.1 Three-Tier Hardware Ceiling Table (100% Lossless W4A8 Baseline)

| Tier | 1-Chunk 8K (`8,016 tok`) | 16K / `2x8K` (`16,384 tok`) | Preconditions |
|---|---:|---:|---|
| **Current (`9eb4356d4`)** | **`~2,200 ms` (`3,645 tok/s`)** | *(When split into two 8K chunks: `~3,500 tok/s`)* | Current measurements (`3,617–3,655 tok/s`) |
| **Near-Term Milestone (Phases 1–2)** | **`1,850–2,000 ms` (`4,000–4,330 tok/s`)** | **`3,600–3,850 ms` (`4,250–4,550 tok/s`)** | `mHC` wiring + TileLang MoE padding/`Y` removal + HCA/DSA FP8 transition |
| **Practical Engineering Ceiling (Phases 3–4)** | **`1,550–1,700 ms` (`4,700–5,150 tok/s`)** | **`2,950–3,250 ms` (`5,050–5,550 tok/s`)** | All kernels at GB10 measured limits (`165 TF` / `216.6 GB/s`) + extreme DBO tuning |
| **Theoretical Physical Lower Bound** | **`~1,000–1,180 ms` (`6,800–8,000 tok/s`)** | **`~2,050–2,400 ms` (`6,800–8,000 tok/s`)** | Spec peak (`200 TF` / `273 GB/s`), 0% padding, zero exposed RoCE or launch overhead |

*(Note: The earlier [2026-11-28-post-3500-phase-plan.md](2026-11-28-post-3500-phase-plan.md) conservatively estimated the practical ceiling at `3,980–4,150 tok/s` because it treated `b12x` MoE (`605 ms` fixed) and HCA (`232 ms` fixed) as immutable. Factoring in `9eb4356d4`'s switch to TileLang MoE and `sliding_window=128` HCA's true FLOPs floor (`3.1 TFLOP`) opens the 8K practical ceiling to `4,700–5,150 tok/s` and `5,050–5,550 tok/s` under dynamic 16K amortization.)*

### 1.2 Per-Block 8K (`8,016 tok`) Physical Floor (Per Rank)

On GB10, total compute (`111 TFLOP`) and memory transfer (`~145 GB`) do not overlap globally; each operator has a different dominant bottleneck axis (DRAM bandwidth vs Tensor Core), so total latency is **`sum of max(Compute, DRAM)`**.

| Block (Per Rank) | Dominant Bottleneck | Physical Volume (8K) | Theoretical Floor (200T/273GBs) | Measured Floor (165T/216.6GBs) | Notes |
|---|---|---|---:|---:|---|
| **Routed MoE (42L)** | **DRAM (Weights)** | Weights **`69.7 GB`** (512 experts) + `42.4 TFLOP` | `291 ms` | **`370–430 ms`** | After removing `Y[80400,2048]` + fixing `block_M` padding |
| **Dense FP8 + BF16 (43L)** | **Compute (TC)** | `56.0 TFLOP` FP8 + `2.7 TFLOP` BF16 | `307 ms` | **`380–420 ms`** | Includes 48-SM wave loss on `K=1024`/`N=1024` |
| **mHC Residual (86 calls)** | **DRAM** | **`26.9 GB`** (`[4008, 4, 4096]` R+W) | `98 ms` | **`125–140 ms`** | DRAM round-trips unavoidable due to 4-stream residual layout |
| **HCA Attn (37L)** | **DRAM (Q+O)** | Q+O **`19.4 GB`** + `3.1 TFLOP` (`swa=128, comp=62`) | `71 ms` | **`105–145 ms`** | Assuming MXFP8 (`1x32` UE8M0) conversion |
| **DSA Attn + Idx (6L)** | **Compute (TC)** | `9.2 TFLOP` (`top-2048 + swa=128`, KV L2 resident) | `60 ms` | **`105–140 ms`** | Assuming 4x128 E4M3 MMA conversion |
| **VHA Post-Mix (43L)** | **DRAM** | `~10–15 GB` | `58 ms` | **`50–75 ms`** | Includes inv_rope + FP8 quant |
| **Exposed RoCE · Contention · Misc** | **Comm/Launch** | Send `7.8 GB` (`~340 ms` wire) + DSpark ctx + `lm_head` | `15 ms` | **`100–160 ms`** | LPDDR5X contention + barriers remain even with DBO hiding |
| **Total** | | | **`~900–1,040 ms`** | **`~1,250–1,510 ms`** *(floor)*<br>**`~1,550–1,700 ms`** *(practical ceiling)* | |

### 1.3 Per-Token Amortization Mechanics of the 69.7 GB MoE Weight Read Cost

- Total Routed MoE weights per TP2 node (`42 layers x 512 experts`) are **`69.7 GB`** (coded MXFP4)—~3,000x larger than the 24 MiB L2 cache—so every prefill chunk must stream the entire **`69.7 GB`** from LPDDR5X (`216.6 GB/s`), incurring a **`~322 ms` fixed cost**.
- GB10 measured ridge point: `165 TFLOP/s / 216.6 GB/s ≈ 762 FLOP/Byte`. For MXFP4 (`~0.515 B/param`, `~3.88 FLOP/B` per token), saturating the Tensor Cores requires **`762 / 3.88 ≈ 196 tok/expert`**, giving a break-even token count of **`T_ridge ≈ 10,050 tokens`** across 512 experts with `topk=10`.
- **`8K (8,016 tok)`**: `157 tok/expert < 196` -> **DRAM-bound regime** (`69.7 GB` amortized at `40.2 us/tok`). Splitting a 16K input into two 8K chunks reads the `69.7 GB` **twice (`644 ms`)**.
- **`16K (16,384 tok)`**: `320 tok/expert > 196` -> **Compute-bound regime**. Reading `69.7 GB` **only once (`322 ms`)** halves per-token weight read cost to **`19.6 us/tok`** and halves tile padding overhead, pushing throughput into the **`5,050–5,550 tok/s`** range.

### 1.4 Items Already Completed in `9eb4356d4` vs Prior `post-3500-phase-plan.md`

- Removed `b12x` MoE and completed migration to TileLang W4A8 MoE (`__tl_fused_situ_epilogue`)
- Completed horizontal fusion of MoE `fc1_latent_proj + shared_experts.gate_up_proj` (prefill) and DSA `q_b_proj + o_gate`
- Completed HCA `kv_score_local` RoCE overlap (`overlap_kvs`)
- Completed `mhc_prefill.py` `BLOCK_M=32` BF16 2-part + `extra_pair` (absorbing `_add3`) + `_MHC_L2_TILE_ROWS=384`
- Completed `hca_sm120.py` single-pass (QNorm+RoPE+HCA+VHA `U^T`->`SendFP8`), `vha_zc`, `rs_direct_send`, and `hca_rs_sym`
- Completed `add_sys_rmsnorm_fp8_quant_deepgemm` (routed RS `sys` add + `latent_norm` + FP8 quant)
- Completed decode MoE `routed + shared` single `all_reduce` (`moe_runner.py:1211`) and `Ernie5_5Compressor` 12-bit `packed_bf16`

---

## 2. Phase 0: Operational Safety (`memguard`) Rollout and Baseline Profile Capture

### 2.1 [Phase 0A · Top Priority] `head` & `worker` `memguard` Rollout

- **Current Audit Results (Measured 2026-11-28 21:54 KST)**:
  - On both `head` and `worker`, `memguard` systemd units and resident processes are **neither installed nor running**, and [`scripts/tp2.sh`](../../scripts/tp2.sh) lacks wiring.
  - However, the host kernel prerequisite `vm.watermark_boost_factor = 0` is already applied on both nodes (`MemTotal ≈ 123.2 GiB`).
- **Implementation Spec (Porting `ds41f` `scripts/memguard.sh` & `scripts/memguard-start.sh`)**:
  - Add `memguard.sh` and `memguard-start.sh` to `spark-ernie55/scripts/` and wire them into `up` / `down` / `status` in `scripts/tp2.sh`.
  - **Startup**: `THRESHOLD_GIB=5`, `INTERVAL=0.25`s, `WAIT_FOR_CONTAINER_SECONDS=120`s, `mode=prelaunch`, `MEMGUARD_WARN_GIB=0`. Arm both `head` and `worker` right before `docker run`; if `MemAvailable < 5 GiB` during startup/loading, immediately run `docker kill --signal KILL` and save diagnostics.
  - **Steady-State**: `THRESHOLD_GIB=3`, `INTERVAL=2`s, `WAIT_FOR_CONTAINER_SECONDS=0`, `mode=running`, `MEMGUARD_WARN_GIB=0`. Transition both nodes to `steady` immediately after API `/health` returns HTTP 200.
  - **Runtime Protection & Overhead Suppression**:
    - Launch via `systemd-run --collect` as a transient unit (`${CONTAINER_NAME}-memguard.service`) with `OOMScoreAdjust=-1000`, `MemoryMin=64M`, `CPUWeight=1000`.
    - Isolate to GB10 Cortex-A725 little cores with **`AllowedCPUs=0-4`** to prevent interference with X925 P-core Python/scheduler threads.
    - Pure bash built-in reads (`/proc/meminfo` & `/proc/<pid>/stat`, 0 forks per tick) keep CPU overhead virtually zero.
    - On kill, automatically dump `meminfo.txt`, `ps-rss.txt`, `inspect.json`, and `container.log` to `/var/log/spark-memguard/<container>-<timestamp>/`.
    - Clean up the guard unit in `tp2.sh down` and print guard status for both nodes in `tp2.sh status`.
    - Pair with `--load-format direct` (`M5`) and `--kv-cache-memory-bytes` (`M6`, [Section 7](#7-memory-and-kv-pool-reclamation-and-waste-loading-audit)) in startup flags to prevent EXT4 page-cache bloat (`33–43 GiB`) and secure both `MemAvailable` headroom and KV pool capacity.

### 2.2 [Phase 0B] Capture One Baseline Torch Profiler Trace on `9eb4356d4`

Both `/tmp/prof_stage1` (pre-Stage 2D/2E) and `/tmp/prof_f40f` (from the `b12x` MoE + `k=5` era) remaining on `head` are stale traces. Before modifying kernels in Phase 2, capture **one 8K prefill + one `bench_ernie` decode** profile on `9eb4356d4` to pin exact current latencies for `hca_sm120.py`, `vha_zc`, and TileLang MoE decode.

---

## 3. Phase 1: Low-Risk Immediate Improvements (`ds41f` 1126 Anti-Freeze + `D1`/`D5` + `P4`)

Expected impact: **Prefill `~3,730 tok/s` (8K)** / **Immediate amortization entry on solo 16K prefill** / **Decode `+3 to +6 tok/s`** / **Eliminates concurrent prefill freezes** / **Phase-1 Memory & KV Pool Reclamation (`M2~M5`, [Section 7](#7-memory-and-kv-pool-reclamation-and-waste-loading-audit))**

### 3.1 [1A] `ds41f` 1126 Anti-Freeze Scheduler + Dynamic 16K Amortization Switch

The scheduler logic from `ds41f` 1126 (`890f8654`) that improved prefill tail responsiveness from `4.50s -> 0.43s` is already implemented in `vllm-ernie` (`vllm/v1/core/sched/scheduler.py`); only the flags in [`scripts/tp2.sh`](../../scripts/tp2.sh) are missing.

- **Key Flags (`scripts/tp2.sh`)**:
  - `--prefill-yield short --prefill-yield-limit-s 10`: During long multi-chunk prefills, (1) prioritize short waiting requests that finish in 1 chunk, (2) force-interleave `K=2` pure decode steps when cumulative prefill stall hits `1.0s`, and (3) prioritize emitting the first decode step for a request that just finished prefill.
  - `--long-prefill-token-threshold`: Guarantee decode row slots when concurrent decodes exist and automatically shrink chunk sizes at 256K (`4096`) / 512K (`2048`) or above.
  - `--max-num-batched-tokens 16640` + `--max-num-scheduled-tokens 8192` (or `4096`) + `VLLM_SCHEDULER_UNCAP_PREFILL_ONLY_STEPS=1`:
    - **When no decodes are running**: Automatically uncaps to **`16K (16,640)` full chunks**, amortizing the `69.7 GB` MoE weights in 1 pass.
    - **When decodes are running concurrently**: Automatically caps at `4K/8K` + `--prefill-yield short` to prevent decode freezes.
    - *(Reflecting Stage 1 measurement: before Phase 2 `P1a`/`P1b`, setting `16,640` expands SWA/workspace allocations and shrinks the KV pool from `2.45M -> 1.33M` tokens, so Stage 1 keeps `--max-num-batched-tokens 8448` + `--max-num-scheduled-tokens 4096` + `--prefill-yield short`, deferring `16,640` until after `P1a`/`P1b`.)*
  - Verify `--async-scheduling` + `--enable-prefix-caching`.
- **4 Pre-Flight ERNIE Safety Checks**:
  1. Raise `sp_prefill.py` `SP_ASYNC_ROCE_SLOT_BYTES` from `72 MiB -> 80 MiB` (securing VHA `67.03 MiB` headroom at `T=16,640`) and align `_HCA_Q_PAD_SCRATCH` default cap to `16,640`.
  2. Open `num_prefills != 1` guards in `sp_prefill.py`, `attention.py:1783` `_sp_c128_can_run`, and `flashinfer_sparse.py:948` `prepare_prefill_mqa_slices` (preserving HCA DBO during multi-request batching like `2x8K`).
  3. **Verify Mixed-Step (`prefill + decode`) Safety**: Validate `adaptive_verification`, DSpark `CopyDrafter`, and CUDA Graph bucket boundaries across `sp_prefill` and `prefill_only` uncap transitions.
  4. Evaluate cherry-picking `ds41f` 1126's **vLLM `0869` patch (fixes consecutive CUDA pool allocation stalls)** (`vllm-ernie` branched right after `0857`).

### 3.2 [1B · Decode `D1` + `D5`] On-Device `DeadRows` · ERNIE Calibration · DSpark L2 Prefetch

- **`D1` (`+2.5 to +5.5 tok/s`, minimal code changes)**:
  - Because ERNIE has `E=512, topk=10`, each additional verification row activates ~7–9 unique experts (`+3.5 to +4.5 ms/row`). `Ernie5_5MoE` (`moe.py:278-331`) already supports `VLLM_MOE_SKIP_PADDING=1` (`is_padding -> ids=-1`), but the current server disables it with `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0`, forcing the host to make conservative cuts based on 1-step-stale confidence. (`ds41f` 1126 uses `tp4=0.2`, `tp2=0.45` in production.)
  - **Actions**: (1) Sweep and enable `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU` (`0.10–0.30`); (2) refit the DeepSeek 5-step cold-start intercepts (`-1.41..-2.23`) in `acceptance_estimator.py:34-57` to ERNIE's 7-step + `multimax` margin distribution and shorten `REFIT_INTERVAL=100` (so online IRLS adapts in time within 256-token generations); (3) sweep `adaptive_verification_row_cost` / `single_req_row_cost_scale` (`2.5`) calibrated to ERNIE's 3.25 MB expert size.
- **`D5` (`-0.5 to -1.2 ms/step`)**:
  - Wire `build_l2_prefetch` for the 3 missing draft layers in `Ernie5_5DSparkForCausalLM.process_weights_after_loading()` (`dspark.py:806`) + add `compressor._packed_wkv_wgate` to Target's `NEXT` prefetch window (`model.py:380-396`) + sweep `VLLM_DS41_L2_PREFETCH_{WO,FFN,NEXT}_MB` for TP2.

### 3.3 [1C · Prefill `P4`] Wire Unconnected `begin_mhc_fused_gather_fp8_dbo` + `mhc_post` `BLOCK_M=64`

- **Impact**: **`-35 to -50 ms`** (`~2,200 -> ~2,155 ms`, 100% lossless).
- `begin_mhc_fused_gather_fp8_dbo` / `finish_mhc_fused_gather_fp8_dbo`, already implemented at `sp_prefill.py:1844-1942`, currently have 0 callers (dead code). Wiring them into `mhc_pre_big_fuse_with_norm_tilelang` eliminates `_quant_pack_fp8_dbo_kernel` (`35.9 ms`) and the `layer_input` BF16 round-trip (`2.75 GB`) (`-25 to -35 ms`).
- Increasing `BLOCK_M=32 -> 64` in `mhc_post_project_prefill` (`mhc_prefill.py:55`) halves duplicate reads of 1.57 MB `Fn_hi/lo` from 126x -> 63x (`-12 to -18 ms`).

---

## 4. Phase 2: Two-Sided MoE Optimization & Decode SM Occupancy Recovery (`4,000+ tok/s` · Decode `+6 to +9 tok/s`)

Expected cumulative impact: **Prefill 8K `~1,940–2,000 ms` (`4,000–4,130 tok/s`)** / **Decode `+6 to +9 tok/s`**

### 4.1 [2A · Prefill `P1a` + Decode `D2`] TileLang MoE Pipeline & Tile Size Decoupling

- **Prefill `P1a` (`-60 to -100 ms`)**: At `E=512, topk=10, T=8,040`, `prefill_block_M=128` (`fused_moe/tilelang.py:242`) pads +64 rows on average—causing 1.41x MMA inflation—and `C_shared` (32 KB) occupancy traps the kernel at `num_stages=2` (`gate_up` `9.35 ms/L` vs DRAM floor `5.27 ms/L`). Switching to `prefill_block_M=64` (or aliasing `C_shared` with `A/B_shared` SMEM after the K-loop to unlock `num_stages=3` + L2 swizzle for expert weight reuse) eliminates both compute bloat and pipeline stalls.
- **Decode `D2` (`-1.5 to -2.8 ms/step`, `+1.7 to +3.2 tok/s`)**: In `deepseek_v4_1/tilelang/moe.py:2317`, `fuse_swiglu` is gated on `prefix == "prefill_"`, forcing decode to run separate `moe_swiglu_cast` (45 calls) and `H[L, 2048]` round-trips every layer. Additionally, `fused_moe/tilelang.py:244` enforces `num_stages=2` even on decode (`decode_block_M=16`) due to `block_M=128` SMEM limits. Enabling `fuse_situ` for `decode` + decoupling `decode_num_stages=3..4` hides LPDDR5X random-read latency across 30–50 scattered experts.

### 4.2 [2B · Prefill `P1b`] Eliminate 27.6 GB `Y` DRAM Round-Trip in TileLang MoE `down` -> `moe_combine`

- **Impact**: **`-65 to -95 ms`** (eliminates `moe_combine` `71.8 ms` + `down` write `~64 ms` -> single pass of `out_fp32` `65.9 MB/L`).
- `down` writes `Y[80400, 2048]` BF16 (`329 MB/L`, 14x larger than 24 MB L2 -> 100% DRAM spill) and `moe_combine_kernel` reads `13.8 GB` back (`15.5 GB / 216.6 GB/s = 71.6 ms`). Performing FP32 atomic scatter-add into `out_fp32[T, 2048]` in the `down` epilogue followed by a single `fp32 -> bf16 + peer send_slot` pass eliminates this round-trip. *(Must pass `quality_gate.py` and 100% lossless needle checks; `EP=2` is prohibited as 200G RoCE A2A traffic explodes 15x for `+500 ms` regression.)*

### 4.3 [2C · Decode `D3`] Three Fixes for Decode 48-SM Idling (33–50%)

- **Impact**: **`-2.0 to -3.5 ms/step`** (`+2.2 to +4.0 tok/s`).
  1. **Decode Horizontal Fusion of MoE `fc1_latent + shared.gate_up`** (`moe.py:653`): Extend `_merged_fc1_sh_gu` (currently prefill-only) to decode (`g=[32]` 90x -> `g=[128]` 45x, `-0.8 to -1.3 ms/step`).
  2. **Narrow-N MXFP8 `block_N=32` / `SPLIT_FP8`** (`gemm.py:2906-2996`): Sweep `block_N=32` / split-K for `(1536, 4096)` (`g=[24]`, 50% SM idle) and `(1600, 4096)` (`g=[25]`, 48% idle) (`-0.5 to -0.9 ms/step`). *(Caution: Because row-major `layer.weight` is shared with DeepGEMM prefill, do not change to `TILE_CONTIGUOUS_FP8` layout without decoupling prefill compatibility.)*
  3. **Router (45x) & Compressor (37x) `packed_bf16_gemm_splitk`** (`linear.py:1270`): Enable existing `packed_bf16_gemm_splitk` (`shards=4` -> 128 CTAs) on `[1024, 4096]` (`g=[1,32,1]`, 33% idle) + relax the `rows <= 16` guard to `<= 32` to block CopyDrafter `M=17` cuBLAS fallbacks (`-0.8 to -1.4 ms/step`).

---

## 5. Phase 3: Attention FP8/MXFP8 MMA Transition & Decode Micro-Fusion (`4,300–4,600 tok/s` · Decode `+8 to +13 tok/s`)

Expected cumulative impact: **Prefill 8K `~1,740–1,860 ms` (`4,300–4,600 tok/s`)** / **Decode `+8 to +13 tok/s`**

### 5.1 [3A · Prefill `P2`] Native MXFP8 (`1x32` UE8M0) MMA Migration in `hca_sm120.py`

- **Impact**: **`-55 to -85 ms` (initial)**, with long-term headroom down to the Q+O DRAM floor (`105–145 ms`).
- `hca_sm120.py:210-280` currently runs QK/PV via BF16 MMA (`66.8 TFLOP/s`) + per-32-key 448-dim E4M3->BF16 SIMT dequantization.
- **Core Mechanism**: The HCA KV cache already stores **E4M3 + `1x64` UE8M0 scales (`staged_s[i, d // 64]`)**. Duplicating each UE8M0 byte twice produces zero-error `1x32` MXFP8 scales, allowing GB10's hardware `T.mma_gemm_blockscaled` (`mma.sync.m16n8k32.kind::mxf8f6f4`, `150–180 TFLOP/s`) to execute directly without SIMT dequantization while halving `K_nope` SMEM to unlock a 2-stage pipeline.

### 5.2 [3B · Prefill `P3`] `dsa_sm120.py` 4x128 FP8 MMA + 64-Row 2-Stage Pipeline

- **Impact**: **`-55 to -80 ms`** (`182.8 ms` -> `~105–128 ms`, 6L).
- Because the DSA KV cache (`fp8_ds_mla`) uses `1x128` **FP32** scales, avoid UE8M0 conversion and instead accumulate **4 unscaled 128-K `mma_m16n8k32` E4M3xE4M3 sub-blocks** scaled in registers by exact FP32 `scale_k[g] * scale_q[g]` into `acc_s`. Eliminates 32,768 SIMT dequants + shrinks `K_nope` SMEM `64 -> 32 KB` to achieve full 64-row 2-stage `cp.async` overlap.

### 5.3 [3C · Prefill `P5` + Decode `D4`] VHA TileLang Rewrite + 5 Decode Micro-Fusions (Eliminating 49 Launches/Layer)

- **Prefill `P5` (`-30 to -40 ms`)**: Rewrite Triton VHA (`_vha_tp2_fp8_inv_rope_quant_noz` `81.7` + DSA gated `9.9` = `91.6 ms` vs DRAM floor `~44 ms`) using TileLang SM121 MMA + IEEE exponent bit-tricks + 1D coalesced SMEM `recv_slot` staging.
- **Decode `D4` (`-1.8 to -2.8 ms/step`, `+2.0 to +3.2 tok/s`)**:
  1. `mhc_pre + mxfp8_cast` fusion (92x/step, `-0.5 to -0.8 ms`)
  2. Shared expert `situ_and_mul_cast` (replicating `deepseek_v4_1/tilelang/activation.py:67`, 45x/step, `-0.5 to -0.7 ms`)
  3. Decode VHA `_vha_add_v + _inv_rope + mxfp8_cast`: 3 kernels -> 1 kernel (120 -> 40 launches, `-0.4 to -0.6 ms`)
  4. Immediately after MoE AR, reuse `norm_forward_and_per_token_cast` (`deepseek_v4_1/tilelang/norm.py:582`) reading `packed[..., :2048]` strided directly (eliminates `.contiguous()+rms_norm+cast`, `-0.3 to -0.5 ms`)
  5. HCA `sigmoid * wo_a + mxfp8_cast` fusion (`-0.2 to -0.3 ms`)

---

## 6. Phase 4: Reaching the `+5,000 tok/s` Hardware Ceiling (`8K 4,700–5,150` / `16K 5,050–5,550 tok/s`)

After Phases 1–3, 8K reaches `~4,400–4,600 tok/s` and 16K (dynamic uncap) reaches `~4,700–4,950 tok/s`. To break the **`+5,000 tok/s` ceiling**, shave down remaining Dense/I/O/comm floors:

- **4A. Prefill `P6` (Compressing Dense/BF16 Floor, `-35 to -65 ms`)**:
  - Switch DSA `W_UV` cuBLAS BF16 BMM (`23.5 ms`) -> FP8 BMM (`-10 to -12 ms`)
  - Own-half horizontal fusion of HCA `wq_b` (`92.6 ms`) + `o_gate` and `TMA / tile` wave tuning (`-10 to -18 ms`)
  - Evaluate splitting `fc1_latent_proj` to SP `L=T/2` (currently merged with `shared.gate_up` running at full `T` for 21.2 TFLOP; verify halving `10.6 TFLOP` vs AG trade-off)
  - Absorb residual `_add_v4_bf16` (`29.7 ms`) & residual `_stage_v4` into `mhc_post` / DBO (`-15 to -25 ms`)
- **4B. HCA Q+O Bandwidth Compression Combined with 16K Dynamic Amortization (`8K 4,700–5,050` · `16K 5,050–5,550 tok/s`)**:
  - Compressing the 37-layer HCA `wq_b -> Q[T,32,512]` BF16 -> `hca_sm120` Q+O DRAM round-trip (`19.4 GB`, `90 ms`) (direct quant/fusion of BF16 output `o` via VHA) + minimizing 0-SM CPU-proxy RoCE contention drives 8K to **`1,580–1,680 ms` (`4,770–5,070 tok/s`)**.
  - Combined with Phase 1A's `VLLM_SCHEDULER_UNCAP_PREFILL_ONLY_STEPS=1` (`16,640`), solo 16K and `2x8K` batching settle at **`2,950–3,220 ms` (`5,090–5,550 tok/s`)** thanks to MoE weight amortization.
- **4C. Decode `D6` (Optional, `-0.4 to -0.9 ms/step`)**:
  - Target `lm_head` (`2.56 ms`, `241 GB/s`) and `vocab_screen` (`1.60 ms`, `257 GB/s`) are already at 88–94% of GB10's 273 GB/s theoretical peak; instead of kernel tuning, exit remaining DSpark Markov steps early (up to `7-i` `markov_screen + allgather` calls) when cumulative survival probability at step `i` drops below `tau`.

---

## 7. Memory and KV Pool Reclamation and Waste-Loading Audit

### 7.1 Current Measured Baseline (`9eb4356d4`, `--gpu-memory-utilization 0.82`)
- **Checkpoints & Loading**: `$HOME/models/ERNIE-5.5-Flash-Preview` has 128 files totaling `154.51 GiB` (EXT4) + `flashindexer/flashindexer.safetensors` (`3.15 MB`), `140,457` keys total (including `9,216` `model.mtp.<N>.block_sparse_moe.experts` + `18` `shared_experts`). Currently running `load_format=auto`, which disables EXT4 prefetch (`154.51 GiB` > 90% of available RAM) and scans checkpoints twice for Target and DSpark.
- **KV Pool & Memory Breakdown**: Model residency `~78 GiB/node` (TP2). KV pool is `12.4 GiB (head) / 11.28 GiB (worker)` = **`1,221,335` tokens** (`2.33x` at `524K`), down `-753K` tokens from `b12x` peak (`1,974,099` tokens) (`workspace=3.33 GiB`, `cudagraph=3.51 / 2.82 GiB`, `free_memory=12.88 / 13.22 GiB`).
- **Host RAM Status (`MemTotal ~ 123.2 GiB`)**: Steady-state `MemAvailable` after load is `28.7–39.2 GiB` (`head`) / `33.1–39.4 GiB` (`worker`), `Cached` `31.5–41.7 GiB` (fluctuating `33–43 GiB`), `Shmem` `2.4–2.9 GiB`. `vm.watermark_boost_factor = 0` is already applied on both nodes; `memguard` is not installed.

### 7.2 Wasted Memory & Duplicate Loading Audit Items (`M1–M7`)

| ID | Target & Code Location | Observed Cause of Waste | Est. Reclamation / Gain | Action Phase |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | TileLang MoE workspace (`tilelang.py:242,433`, `deepseek_v4_1/tilelang/moe.py:2488`) | `prefill_block_M=128` reserves up to `layout_rows=172,800`, permanently holding `y[172800, 2048]` BF16 (`~708 MB`) etc. for `workspace=3.33 GiB` (`+1.82 GiB` vs 32K) | `+1.0 to +1.8 GiB` | Phase 2 (`P1a` `block_M=64` + `P1b` scatter-add) |
| **M2** | CUDA Graph · Autotune (`VLLM_USE_BREAKABLE_CUDAGRAPH=1`) | Auto-enabled breakable cudagraph + `FULL_AND_PIECEWISE` + 12 buckets `[1..72]` (`3.51 / 2.82 GiB`) + FlashInfer/b12x autotune *(Stage 1 measurement: `VLLM_USE_BREAKABLE_CUDAGRAPH=0` / `FULL_DECODE_ONLY` triggers `cudaErrorStreamCaptureInvalidated`, so keep default Breakable CUDA graph; measured `cudagraph=-0.03 / +0.02 GiB`)* | `+1.5 to +2.3 GiB` -> Stage 1 N/A | Keep default Breakable CUDA graph (`--max-cudagraph-capture-size 64`) |
| **M3** | DSpark init duplication · topk buffers · display carveout (`dspark.py:89,108,438`, `display_carveout.py:85`) | (1) Pre-allocates `embed_tokens`/`lm_head` at `824 MB` each (`~786 MiB`, `1,648 MB` = `1.54 GiB` total) then replaces with shared Target weights (freed blocks stay process-resident on GB10 UMA; `deepseek_v4_1/nvidia/dspark.py:307-315` initializes to `None`); (2) Allocates `topk_buffers` `143 MB` (`~136 MiB`, `282 MB` at 16K) despite 3 DSpark layers being pure SWA; (3) *(Stage 1 measurement: `head`/`worker` use UEFI Display Reserved Memory `0.5 GB` (`MemTotal 123.2 GiB`, `+1.5 GiB` general DRAM already reclaimed), so `SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1` returns `NV_ESC_RM_ALLOC status=0x51` — N/A)* | `dspark.py` dedup/topk cleanup (combined into `+1.46 GiB` KV recovery) | Phase 1 code patch complete (`display_carveout` N/A on `0.5 GB` UEFI) |
| **M4** | BF16 packing clones · lazy merges (`moe.py:567,680`, `attention.py:1508,4431`) | (1) Dual retention in `pack_gate_bf16` (`.clone()`, original `377 MB`/`360 MiB` + packed `270 MiB`) and `pack_wkv_wgate_bf16` (`.clone()`, original `310 MB`/`296 MiB` + packed `222 MiB`); (2) `_merged_fc1_sh_gu` (`42 * (2048+2048)*4096 = 705 MB`) + `_get_merged_qb_ogate` (`6 * 16384 * 1024 = 101 MB`) = `806 MB` lazily allocated on first SP prefill after KV pool sizing, directly eating into `MemAvailable` without freeing originals | `+1.46 to +1.63 GiB` + removes runtime spike | `linear.py:1239` pattern in-place packing + pre-merge in `process_weights_after_loading()` and replace with slice views |
| **M5** | EXT4 page-cache bloat (`direct_loader.py`) | Two scans of `154.51 GiB` under `load_format=auto` consume `38–43.7 GiB` host `Cached`. Need to verify DSpark shard scan scope | Startup page cache `-35+ GiB` | Phase 0A / Phase 1 (`--load-format direct`, `reclaim_uma_memory()`, `trim_host_heap()`, `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=1048576`, DSpark `model.mtp.*` shard filter) |
| **M7** | Residual tail · Shmem · `kv_b_proj` (`attention.py`) | `1/4` tail after `lm_head` in-place pack (`206 MB` / `~197 MiB`, linked to `M3` `display_carveout.compact()`), audit `Shmem` (`2.4–2.9 GiB`) usage, verify `kv_b_proj` (`6 * 14336 * 512 * 1 B = 44 MB`) release after MLA weight absorption | `+0.25 to +0.5 GiB` | Phase 1 follow-up audit |

### 7.3 KV Pool Expansion Roadmap (M6)
1. **Stage 1 (Waste reclamation only, keep `--gpu-memory-utilization 0.82`)**: Cleaning up `M1–M4` immediately restores **`1.22M -> 1.9–2.1M tokens` (`17.5–19.5 GiB`)** (recovering and exceeding the `b12x` peak of `1.97M`).
2. **Stage 2 (`memguard` + `--load-format direct` + `--kv-cache-memory-bytes`)**: With page-cache elimination and Phase 0A 2-stage memory guard (`startup 5 GiB` / `steady 3 GiB`), explicitly setting `--kv-cache-memory-bytes` secures **`2.4–2.7M tokens` (`22–25 GiB`, `4.6–5.2x` at 524K, `75–85x` at 32K)**. Specifying fixed KV bytes also enables `8d06b8b0d`'s duplicate `profile_run` skip path.
3. **Additional Audit Options**: `--no-scheduler-reserve-full-isl`, `--mm-processor-cache-gb 0`, sizing `_HCA_Q_PAD_SCRATCH` (`attention.py:2008`, `8448*32*512*2 = 277 MB` / `~264 MiB`, `554 MB` at 16K), and verifying HCA/DSA KV group packing (`9` groups) alignment. Evaluate `--kv-offloading-backend` / `VLLM_DS41_EXPERT_SLOTS` separately only if `40+ GiB` KV is needed for multiple concurrent 524K sessions.

## 8. Lossless Quality Gate and Do-Not-Retry Guardrails

### 8.1 Mandatory Gates Per Wave
1. `quality_gate.py`: `0/10` new loops, zero PPL degradation (`dPPL <= +0.2%`)
2. 4K / 8K even & odd needles: `14/14` pass (0 numeric corruptions)
3. `bench_ernie.py`: Zero regression on `decode-code T=0`, `decode-ko T=0`, `decode-ko T=0.6`, `decode-en T=0` + record `tok/s` and `acc`
4. Concurrency regression test (from Phase 1A onward): Verify short-decode / short-prompt preemption TTFT and ITL p99 during long prefill + `MemAvailable` on both nodes (`>= 5 GiB` startup / `>= 3 GiB` steady)

### 8.2 Do-Not-Retry Guardrails ([`docs/rejected.md`](../rejected.md))
- **MoE `W4A4 MXFP4` Activations**: `ko_long_1` loop (1/10) and needle digit corruption -> permanently excluded.
- **Switching MoE to `EP=2`**: Over 200G RoCE, A2A traffic explodes 15x (`16.5 -> 247 MB/L`, `+500 ms` regression) -> keep `TP=2, EP=1`.
- **Splitting MoE into `2x4K` (classic TBO)**: Double weight streaming adds `+104 ms` -> prohibited.
- **FP8 ReduceScatter (MoE Residual)**: Wrong answer on 4K needle -> keep BF16 RS.
- **`vha_sys` 2D strided `ld.relaxed.sys` / HCA scalar 1B sysmem write**: C2C serialization `+400–512 ms` -> allow 1D contiguous transfers only.
- **Blindly Adding `TILE_CONTIGUOUS_FP8`**: Because `Ernie5_5TileLangFP8LinearMethod` shares row-major `layer.weight` with DeepGEMM prefill, do not alter layout without decoupling the prefill path.
- **Micro-Tuning Target `lm_head` / `vocab_screen` Kernels**: Already at 88–94% of peak bandwidth -> low ROI.
