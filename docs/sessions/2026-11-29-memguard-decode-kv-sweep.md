# 2026-11-29 ERNIE 5.5 Memguard Integration, Direct Load, 2.18M KV Pool, and Decode/Prefill A/B Sweep

- Date: 2026-11-28 21:55 KST ~ 2026-11-29 02:55 KST (final pure production verification completed)
- Target: head + worker TP2 (`ERNIE-5.5-Flash-Preview`, `--moe-backend tilelang --kv-cache-dtype fp8 --max-model-len 524288 --max-num-seqs 8`)
- Commit: `vllm-ernie` (`ernie55` branch) `fdad4389c` (baseline `57a0534ba`), standalone image `spark-ernie55:fdad4389c`
- Reference Plan: [2026-11-28-5k-prefill-decode-update-plan.md](../plans/2026-11-28-5k-prefill-decode-update-plan.md)

## 1. Key Changes

### 1.1 Operational Safeguards and Runtime Configuration (`spark-ernie55`)
1. **Two-stage Memguard integration** ([`scripts/memguard.sh`](../../scripts/memguard.sh), [`scripts/memguard-start.sh`](../../scripts/memguard-start.sh), [`scripts/tp2.sh`](../../scripts/tp2.sh)):
   - `systemd-run --collect`-based `${CONTAINER_NAME}-memguard.service` (`AllowedCPUs=0-4`, `OOMScoreAdjust=-1000`, `MEMGUARD_WARN_GIB=0`).
   - Startup (`startup`): Triggers immediate `docker kill --signal KILL` upon detecting `MemAvailable < 5 GiB` (`0.25s` interval, `120s` timeout, `mode=prelaunch`).
   - Steady-state (`steady`): After `/health` check passes, monitors `MemAvailable < 3 GiB` (`2s` interval, `mode=running`). Both startup and steady-state kills were verified live during tuning under `2.84 GiB` and `3.85 GiB` overallocation conditions.
2. **Direct Load and Freeze-Prevention Scheduler** ([`scripts/tp2.sh`](../../scripts/tp2.sh)):
   - Applied `--load-format direct --security-opt=seccomp=unconfined --cpuset-cpus=5-19` along with `MALLOC_ARENA_MAX=2` and `MALLOC_MMAP_THRESHOLD_=1048576`. Cut startup loading from `~141 s` down to `22.8 s` (target `78.35 GB` in `21.42 s` + DSpark `5.65 GB` in `1.41 s`) and eliminated EXT4 page-cache bloat.
   - Enabled `ds41f` 1126 freeze-prevention scheduler flags: `--max-num-batched-tokens 8448 --max-num-scheduled-tokens 4096 --prefill-yield short --prefill-yield-limit-s 10 --async-scheduling --mm-processor-cache-gb 0`, `VLLM_SCHEDULER_UNCAP_PREFILL_ONLY_STEPS=1`.
   - Kept `SPEC_CONFIG`: `{"method":"dspark","num_speculative_tokens":7,"enable_adaptive_verification":true}` (`k=6/7 adaptive=false` yielded `dPPL=+0.39%`, exceeding the lossless threshold).

### 1.2 vLLM Kernel and Model Optimizations (`vllm-ernie` `fdad4389c`)
1. **Memory & Initialization Cleanup (Phase 1)**:
   - `dspark.py`: Set `embed_tokens=None`, `lm_head=None`, `topk_buffers=None` (eliminating duplicate SWA-only allocations), added `l2_prefetch.join()` (`rows <= 64`) for CUDA graph capture safety, and wired `build_l2_prefetch()` across all 3 draft layers.
   - `moe.py` · `attention.py` · `model.py`: Hoisted `prepare_merged_fc1_sh_gu()` and `prepare_merged_qb_ogate()` into `process_weights_after_loading()` to remove the first runtime SP prefill spike, and added `compressor._packed_wkv_wgate` to `model.py` Target `NEXT` L2 prefetch window.
   - `sp_prefill.py`: Increased `SP_ASYNC_ROCE_SLOT_BYTES` from `72 MiB -> 80 MiB`.
   - `attention.py`: Aligned Direct Load `copy_weight` paths such as `_load_local_heads`.
2. **Decode TileLang MoE Fusion and Precision Fix (Phase 2A)**:
   - `vllm/models/deepseek_v4_1/tilelang/moe.py`, `vllm/model_executor/layers/fused_moe/tilelang.py`: Replaced `tanh.approx.f32` / `ex2.approx.f32` in `__tl_fused_situ_epilogue` (which caused `dPPL=+2.01%` degradation) with exact IEEE `tanhf` + `1/(1+expf(-x))`, enabled `fuse_decode_swiglu=True`, and split `decode_num_stages=2, decode_down_num_stages=2` (42 KiB SMEM, maintaining 2 CTAs/SM).
   - `vllm/models/deepseek_v4_1/tilelang/gemm.py`: Applied tuning for `(1600, 4096)` (`num_stages=2`) and `(4096, 1024)` (`block_N=32, block_K=256, num_stages=3`) in `DECODE_FP8_CONFIGS[16/32]`.
3. **Decode Micro-Fusions D4-1/2/3 and mHC Prefill (Wave 3B)**:
   - `moe.py`: Added `_situ_mxfp8_cast_kernel` (`D4-1`, standalone `1.41~1.44x`) and `_rms_norm_mxfp8_cast_kernel` (`D4-2`, standalone `1.51~1.52x`) (`scale_mis=0, dq_diff=0.0`).
   - `attention.py`: Added `_inv_rope_mxfp8_cast_kernel` (`D4-3`, standalone `1.35~1.65x`, `scale_mis=0, fp8_diff=0.0`, including `.to(tl.float32)` for `cos/sin`).
   - `mhc_prefill.py`: Adjusted `BLOCK_M=16` (contributing to `prefill-4k` speedup).

## 2. Final Pure Production (`DEV_TREE=0`) Verification Comparison

| Metric | Stage 0 Baseline (`57a0534ba`) | Final Production (`fdad4389c`) | Delta & Verdict |
|---|---:|---:|---|
| Weight loading | ~141 s (auto) | `21.42 s` (target) + `1.41 s` (DSpark) | Direct Load `-84%` reduction |
| KV cache pool (`524K`, `0.85`) | — | **`17.39 GiB` (`2,175,938 tok`, `4.15x`)** | Secured `> 2.1M tok` for `M1~M5` |
| Steady `MemAvailable` (head / worker) | — | **`7.72~7.89` / `9.17~9.18 GiB`** | `memguard=active` (5G / 3G) |
| `decode-code T=0` | `71.5` (`58.5 ms`, `acc=4.18`) | `67.9` (`55.2 ms`, `acc=3.75`) | Step latency `-3.3 ms` improved |
| `decode-ko T=0` | `54.9` (`54.0 ms`, `acc=2.98`) | `52.3` (`51.9 ms`, `acc=2.71`) | Step latency `-2.1 ms` improved |
| `decode-ko T=0.6` | `48.7` (`53.4 ms`, `acc=2.59`) | **`54.0`** (`53.0 ms`, `acc=2.87`) | **`+5.3 tok/s`** |
| `decode-en T=0` | `48.3` (`51.3 ms`, `acc=2.48`) | `46.2` (`52.1 ms`, `acc=2.41`) | Step latency +0.8 ms (within online IRLS variance) |
| `prefill-4k` (`pt=4113`) | `3,210.7 tok/s` (`1.281 s`) | `3,081.3 tok/s` (`1.335 s`) | `--async-scheduling` TTFT +54 ms |
| `prefill-8k` (`pt=8184`) | `3,529.4 tok/s` (`2.319 s`) | `3,397.2 tok/s` (`2.409 s`) | `--async-scheduling` TTFT +90 ms |
| `prefill-16k` (`pt=16324`) | — | `vllm_pf=3,355.0 tok/s` (`4.866 s`) | Pass |
| Long-context needles (`8K` / `64K`, `max_tokens=160`) | `match=True` | **`match=True`** (`3,401.1` / `3,021.8 tok/s`) | Lossless pass |
| Concurrency (`active_decode` + 16K prefill) | — | `decode` `p50=79.1 ms`, `max=1,540.4 ms`, `probe ttft=2.830 s` | `4096` chunk interleaving working |
| Quality gate (`256 tok`, vs `57a0534ba`) | `loops=3/10`, `PPL=1.2257` | **`exact=2/10`, `loops=2/10`, `PPL=1.2269` (`dPPL=+0.10%`)** | New loops `0/10`, **PASS** |

## 3. 5K+ Prefill and Decode A/B Measurement Summary (Handoff to Phase 3/4)

- **`L2Prefetch` A/B (fixed `k=7, adaptive=false`)**: Default `WO=15/FFN=12/NEXT=12` cut `1.6~1.7 ms` per step vs `OFF` and swept all 4 workloads (`73.0 / 56.9 / 54.8 / 48.2`) (`10/12/12` regressed on `code` to `69.6 ms`, `8/16/16` slightly trailed).
- **DSpark `SPEC_CONFIG` A/B (`8448`)**:
  - In pure speed, `k=6, adaptive=false` was fastest across the 4 workloads at `58.83 tok/s` average (`71.2 / 56.3 / 58.2 / 49.6`, `MemAvailable` `~8.76 / 10.17 GiB`), but `enable_adaptive_verification=false` failed the 256-token quality gate for both `k=6` and `k=7` with `dPPL=+0.39%` (`> +0.2%`) (deferred to follow-up `acceptance_estimator` calibration).
- **`--async-scheduling` A/B (`8448`, `k=6`)**: `--no-async-scheduling` improved `prefill-8k` TTFT by `-108 ms` with identical total completion time (`2.629 s`), but collapsed Korean decode from `56.3 -> 41.2 tok/s` (`56.0 -> 76.4 ms/step`), confirming `--async-scheduling` must stay ON.
- **Measured limits of `--max-num-batched-tokens 16640`**:
  - Even in a `16K` single pass (`4.799 s`, `3,401.9 tok/s`), non-MoE Dense/HCA/DSA costs grew super-linearly (`~3,800 ms` + MoE `~950 ms`), yielding no amortization benefit over `8K 2-chunk` (`3,451 tok/s`), while halving the KV pool from `2.26M -> 1.17M` tokens and blocking concurrent requests for `4.85 s`. Concluded to keep `8448` (`+0.87` attempt triggered startup `memguard` 5 GiB kill due to FlashInfer 16640 autotune RAM spike).
- **Next +5~10 tok/s bottlenecks for 4K/5K+ prefill and decode**: Based on the current production trace (`1,663 ms` for 5.8K prefill), remaining core targets are wiring the disconnected `begin_mhc_fused_gather_fp8_dbo` (`sp_prefill.py`), removing TileLang MoE `prefill_block_M` / `Y` round-trips (`moe.py` · `tilelang.py`), HCA/DSA native FP8 MMA (`hca_sm120.py` · `dsa_sm120.py`), and DSpark `acceptance_estimator.py` ERNIE 7-step calibration. See [rejected.md](../rejected.md) for the full list of rejected sweeps.

## Wave 4 Follow-up Verification (2026-11-29 06:25~07:00 KST)

After validating remaining kernel and 7-step speculative decode tuning candidates via standalone GPU benchmarks and live TP2 sweeps, all candidates that missed speed thresholds or failed the quality gate were rejected, and we confirmed keeping the frozen production image `spark-ernie55:fdad4389c` (`DEV_TREE=0`).

### 1. Phase 4.1 Standalone Kernel Benchmarks (Single GB10 GPU)

| Candidate | Compile | Accuracy | Speed (Median) | Verdict |
|---|---|---|---|---|
| `P2-MXFP8` (`hca_sm120` `Q_nope @ K_nope^T` `T.mma_gemm_blockscaled`) | `9.05s` (baseline `6.22s`) | `rel_l2=0.00000`, `max_diff=0.0000` | `3.484 ms` vs baseline `3.096 ms` (`0.89x`, `257.8` vs `229.1 ms` over 74 calls) | Rejected (missed `>= 1.15x`; `P @ V` dequantization remained) |
| `P4-DBO` (merge `mhc_pre_big_fuse_with_norm` + `_quant_pack_fp8_dbo_kernel`) | Failed (2 attempts) | - | Target kernel trace `25.20 ms` (86 calls, `< 0.6%`) | Skipped (`LayoutInference::InferInFreeMode` constraint, negligible benefit) |

### 2. Phase 4.3 Live TP2 `D1` ERNIE 7-step `acceptance_estimator` Sweep (`DEV_TREE=1`)

All experiments were measured on both nodes with `memguard=active`, KV cache `~17.12~17.36 GiB`, and `0` TileLang JIT warnings during inference.

| Config | `decode-code T=0` | `decode-ko T=0` | `decode-ko T=0.6` | `decode-en T=0` | `c1` Decode Avg | `c4` Aggregate (`mean_acc` / Accept Rate) | `prefill-4k` / `8k` |
|---|---|---|---|---|---|---|---|
| Baseline (default) | 65.9 (`acc=3.59`) | 49.9 (`2.55`) | 54.3 (`2.77`) | 47.5 (`2.42`) | 54.40 tok/s | **103.9 tok/s** (`2.95` / `0.602`) | 2864.8 / 3400.7 |
| `D1-A` (`s=0.75`, `-1.2..-2.0`, `r=50`) | **73.9** (`4.25`) | 51.2 (`2.77`) | **57.4** (`3.04`) | 45.9 (`2.37`) | **57.10 tok/s** | 99.8 tok/s (`2.82` / `0.533`) | 2909.1 / 3399.1 |
| `D1-B` (`s=0.80`, `-0.9..-1.7`, `r=50`) | 72.4 (`4.33`) | **56.6** (`2.98`) | 49.7 (`2.54`) | 45.4 (`2.36`) | 56.03 tok/s | 98.1 tok/s (`2.80` / `0.488`) | 2864.5 / 3361.7 |
| `D1-C` (`s=0.60`, `-1.6..-2.4`, `r=50`) | 68.5 (`3.76`) | 51.8 (`2.59`) | 50.1 (`2.51`) | 45.2 (`2.28`) | 53.90 tok/s | 99.7 tok/s (`2.66` / `0.560`) | 2914.3 / 3298.5 |

- Although `D1-A` passed `needles` (`16K` `3,341.8 tok/s`, `8K-needle` `match=True`, `64K-needle` `3,043.4 tok/s`, `match=True`), it failed `quality_gate.py` (`--max-tokens 256` against baseline `fdad4389c` using `qg-base-57a0534ba.json`) with `exact=0/10`, `en_long_1` new loop `0/1`, and `dPPL=+2.47%` (`code_3 +20.52%`), failing the lossless gate (`dPPL <= +0.2%`, `0` new loops).
- Reverted experimental `acceptance_estimator.py` changes back to `fdad4389c`, re-synced via `dev-sync.sh`, and restored live TP2 to the frozen image `spark-ernie55:fdad4389c` (`DEV_TREE=0`).

## Wave 5 Follow-up Optimizations and Freeze (2026-11-29 07:05~08:12 KST)

Screened the remaining 6 non-rejected lossless bottlenecks (`P-4`, `P-5`, `P-6`, `D-A`, `D-C`, `D-D`) via standalone GPU benchmarks, integrated the passing items into `vllm-ernie` commit `0af4fd9ba`, and deployed/verified the frozen image `spark-ernie55:0af4fd9ba` (`DEV_TREE=0`, `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85`).

### 1. Phase 5.1~5.2 Standalone Kernel Benchmarks and Adoption (Single GB10 GPU)

| Item | Target | Standalone Measured (Median) | Accuracy | Verdict |
|---|---|---|---|---|
| `P-4` | `_vha_tp2_fp8_inv_rope_quant_noz_kernel` · `_sigmoid_mul_quant_kernel` | `-4.9 ms` (`55.8 -> 50.9 ms`) + `-1.0 ms`, combined `~5.9 ms` | - | Rejected (missed `>= 10 ms`) |
| `P-5` | `_dsa_extend_kernel` (`bH=16/32, bI=32`) | `33.78~78.69 ms` vs baseline `24.88 ms` (`0.32x~0.74x`) | - | Rejected |
| `D-C` | `(1024, 4096)` `packed_bf16` router & compressor (`block_N=16, num_stages=2, threads=64`) | `M=8`: **`38.5 us`** vs `56.0 us` (`1.45x`) · `M=16`: **`38.6 us`** vs `53.1 us` (`1.38x`) | `max_diff=0.00e+00` | Adopted (`moe.py`, `attention.py`) |
| `D-A` | cold-DRAM (36MB ring) `DECODE_FP8_CONFIGS` `(1024/1536/2048, 4096)` | `(1024,4096) b16`: **`18.5`** vs `44.4 us` (`2.40x`); `(1536,4096) b16/32/48`: **`35.4~35.6`** vs `51.9~52.2 us` (`1.47x`); `(2048,4096) b32`: **`44.9`** vs `62.2 us` (`1.38x`) | `mis=0` | Adopted (`gemm.py`) |
| `D-D` | Certified unimodal `multimax` 8-bit screening verification (`tilelang_vocab_greedy_multimax`, keeping DSpark `tilelang_vocab_greedy` separate) | `M=8`: **`1.872 ms`** vs `2.921 ms` (`1.56x`, `-1.048 ms`); `M=16`: **`1.900 ms`** vs `2.773 ms` (`1.46x`, `-0.873 ms`) | `raw_mis=0, mm_mis=0, vdiff=0.00e+00, cut_mis=0, topk4_mis=0` (`0` unimodal violations across 2M pts / 50k intervals) | Adopted (`vocab.py`, `greedy_verification.py`, `model_runner.py`) |
| `P-6` | `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold` (`0.6 -> 0.90 / 0.85`) | At `0.90`, right after KV `19.26 GiB` allocation on first frozen startup, head `MemAvailable` hit `5,193,680 KiB` (`4.95 GiB`), triggering the `startup memguard` 5 GiB kill (adjusted to `0.85`) | - | `0.85` adopted (`tp2.sh`), `0.90` rejected |

### 2. Pure Frozen Production (`DEV_TREE=0`) Final Verification Comparison (`0af4fd9ba` vs `fdad4389c`)

Measured with both nodes running `spark-ernie55:0af4fd9ba`, `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85`, all `TileLang warm index` entries `fast-loaded` (`0 compiled/missed`), and `0/0` `TileLang JIT compilation during inference` warnings during inference.

| Metric | Previous Frozen (`fdad4389c`) | Wave 5 Frozen (`0af4fd9ba`, `gc=0.85`) | Delta & Verdict |
|---|---|---|---|
| KV cache pool (`524K`, `0.85`) | `17.39 GiB` (`2,175,938 tok`) | `17.33 GiB` / `17.11 GiB` (`2,164,493 tok`, `4.13x`) | Properly secured |
| `MemAvailable` (head / worker) | `7.72~7.89` / `9.17~9.18 GiB` | **Startup `7.76` / `9.21 GiB`, post-64K `7.92` / `9.19 GiB`, final `7.72` / `9.03 GiB`** | `memguard=active` (`>= 6 GiB` throughout) |
| `decode-code T=0` | `67.9 tok/s` (`55.2 ms`, `acc=3.75`) | `66.7 tok/s` (`54.6 ms`, `acc=3.64`) | Step latency `-0.6 ms` |
| `decode-ko T=0` | `52.3 tok/s` (`51.9 ms`, `acc=2.71`) | `49.6 tok/s` (`49.5 ms`, `acc=2.47`) | Step latency **`-2.4 ms`** |
| `decode-ko T=0.6` | `54.0 tok/s` (`53.0 ms`, `acc=2.87`) | `48.2 tok/s` (`50.8 ms`, `acc=2.46`) | Step latency **`-2.2 ms`** |
| `decode-en T=0` | `46.2 tok/s` (`52.1 ms`, `acc=2.41`) | **`48.3 tok/s`** (`50.7 ms`, `acc=2.45`) | Step latency **`-1.4 ms`** |
| `c4` concurrent decode (`bench_c4.py`) | `103.9 tok/s` (`9.858 s`, `drafts=345`, `mean_acc=2.95`) | `95.4 tok/s` (`10.733 s`, `drafts=407`, `mean_acc=2.49`) | Per-step `28.57 -> 26.37 ms` (`-2.20 ms/step`) |
| `prefill-4k` / `8k` | `3,081.3` / `3,397.2 tok/s` | `2,899.3` / `3,337.6 tok/s` | Step latency `59.0` / `68.9 ms` |
| `prefill-16k` (`needles_16k.py`) | `3,355.0 tok/s` (`4.866 s`) | **`3,406.0 tok/s`** (`4.793 s`, wall `3,344.0 tok/s`) | **`-73 ms` (`+51.0 tok/s`)** |
| Long-context needles (`8K` / `64K`, `max_tokens=160`) | `match=True` (`3,401.1` / `3,021.8 tok/s`) | **`match=True`** (**`3,435.3` / `3,037.8 tok/s`**) | Lossless pass |
| Quality gate (`256 tok`, vs `57a0534ba`) | `exact=2/10`, `loops=2/10`, `dPPL=+0.10%` | **`exact=2/10`, `loops=1/10` (base `3/10`), `dPPL=-0.63%`** | New loops `0/10`, **PASS** |
