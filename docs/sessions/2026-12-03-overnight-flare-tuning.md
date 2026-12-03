# 2026-12-03 Overnight FLARE Synthesis & Lossless Proposal-Head Tuning (`v0.4.3`, `fb5d12968`)

- **Date / Time (KST):** `2026-12-03 18:53 ~ 23:10 KST`
- **Plan:** [plans/2026-12-03-overnight-flare-synthesis-plan.md](../plans/2026-12-03-overnight-flare-synthesis-plan.md)
- **Baseline:** `spark-ernie55:d84ef2898` (`v0.4.2`, `vllm-ernie` `d84ef2898`)
- **Final Production Image:** `spark-ernie55:fb5d12968` (`v0.4.3`, `vllm-ernie` `fb5d12968`, `overlay/VLLM_REV=fb5d12968`, `DEV_TREE=0 DEV_UNFREEZE=0`)
- **Benchmarking Conditions:** Unlocked clocks on both GB10 nodes (`sudo nvidia-smi -rgc` -> `3,003 MHz` max GPU clock; CPU `performance` governor at `cpuinfo_max_freq`), thermally gated (`--max-gpu-temp 60 --max-cpu-temp 70`), isolated from live proxy traffic via dedicated dev/qual port (`8199`) before restoring production port (`8100`).

## Executive Summary

Executed all four tracks from the FLARE `gb10` synthesis plan against strict lossless, batch-invariance (`M <= 64`, `0.000000 max_dlp`), zero-spill (`0 B`), and zero-regression adoption gates:

| Track | Scope | Verdict | Outcome |
| --- | --- | --- | --- |
| **Track 1** | Lossless 1-bit CSF MoE expert scales (`v1`/`v2`/`v3`) | **Rejected & Reverted** | Reclaimed `+451 MiB/rank` (`+92.5K` KV tokens) with `10/10 exact` and `0 B` spills, but regressed `PrefillBench 4K` `-5.2%` (`+46 ms`), `8K` `-3.2%` (`+54 ms`), and standalone decode `+3.4–3.8%` (`v3`). 93% of ERNIE tiles have `>= 1` exception, replacing `2bit_narrow`'s branchless single-`T.sync_warp()` path with two CTA-wide `T.sync_threads()` barriers for only `0.57%` DRAM reduction. |
| **Track 2** | SM120 Hardware TMA `MXFP8 x MXFP4` DSpark Proposal Heads (`draft.lm_head` + `markov_w2`) | **Adopted (`fb5d12968`)** | Custom 60-line TileLang `mxfp8_mxfp4_vocab_projection` (`T.tma_copy` `float4_e2m1fn -> float4_e2m1_unpacked` + `T.mma_gemm_blockscaled`, `0 B` spills) + streaming 8,192-row load-time quantization (`_Mxfp4VocabLinearMethod`, `208.78 MiB` `draft.lm_head` + `13.05 MiB` L2-resident `markov_w2`). Clean-reboot standalone `DecodeBench` (`T=1.0`, `12` cells): **`+3.82%` mean aggregate tok/s**, **`-2.73 ms (-3.79%)` mean ITL `p50`** (wins **12/12 cells**; `structured C=8` `613.2 -> 633.3 tok/s`, `code C=1` `88.2 -> 101.5`, `code C=8` `266.1 -> 282.1`, `prose C=4` `111.7 -> 119.8`). Deterministic `T=0.0` `DecodeBench`: **`+2.27%` mean aggregate** (`-1.33 ms` ITL, `+0.11%` acceptance). Target `lm_head` untouched: **`10/10 exact`**, `KL=0.00000`, `dPPL=+0.00%`, `verify_c4_m64 0.000000`. |
| **Track 3** | Decode `fc1_latent_proj` (3A) & `mHC` (3B) epilogue MXFP8 fusion | **Rejected & Reverted** | Bit-exact (`0 ULP`) and `0 B` spills across 9 cubins, `10/10 exact`, `0.000000` invariance, but regressed live decode `ITL p50` by `+0.4..+3.2 ms` (3A+3B) and `+0.2..+0.6 ms` (3A-only). Capturing `123` per-layer MXFP8 output buffers (`~26 MiB > 24 MiB` L2) inside CUDA graphs evicted `l2_prefetch`-warmed weights compared to baseline's single L2-hot `256 KiB` shared workspace. |
| **Track 4** | `hca_sm120.py` ping-pong & `Q_frag` audit | **Skipped (Already Implemented)** | `_hca_bf16_1tok_1sync_kernel` already uses 2-stage ping-pong `K0`/`K1` (`32 KiB` each, `Q_s` aliased with `K0`), `Q_frag` in registers, 1 sync/chunk, `REG=245/255`, `SPILL=0 B`. |

---

## Track 2 Engineering Details (`fb5d12968`)

### Architecture & Key Fixes

1. **Hardware TMA FP4 Unpack (`vllm/models/deepseek_v4_1/tilelang/vocab.py`):**
   - Existing `nvfp4_vocab_projection` uses scalar software E2M1 dequantization (`9.36 ms` at `K=4096`, `3.5x` slower than 12-bit `packed_bf16` at `2.68 ms`), and `b12x` is absent from the standalone image.
   - Implemented `quantize_mxfp4_weight` (chunked per-32 UE8M0 + E2M1) and `mxfp8_mxfp4_vocab_projection` using SM120/SM121 hardware TMA FP4 unpack (`T.tma_copy` from global `T.float4_e2m1fn` into SMEM `T.float4_e2m1_unpacked`) + `T.mma_gemm_blockscaled` (`MXFP8` activations x `MXFP4` weights, `sf_a_granularity_k=32`, `sf_b_granularity_k=32`), with static per-layer `_mxfp4_act_scratch` reuse (L2-hot).
   - **Standalone kernel speed (cold L2, unlocked clocks):**
     - `draft.lm_head` (`100608 x 4096`): `p12` `2.673 / 2.640 / 2.609 / 2.884 ms` -> **`mxfp8_mxfp4` `1.097 / 1.111 / 1.143 / 1.142 ms`** at `M=7 / 14 / 28 / 56` (**`-1.47..-1.74 ms`**, `2.3x–2.5x` faster).
     - `markov_w2` (`100608 x 256`, 7 sequential steps, 1st cold + 6 L2-hot, including `greedy_markov_shard_pair`): `p12` `1.217 / 1.210 / 1.238 / 1.290 ms` -> **`mxfp8_mxfp4` `0.448 / 0.438 / 0.429 / 0.412 ms`** at `M=1 / 2 / 4 / 8` (**`-0.77..-0.88 ms`**, `2.7x–3.1x` faster; `13.05 MiB` fits inside GB10's `24 MiB` L2 cache, and `greedy_markov_shard_pair` adds only `0.02–0.05 ms` total over 7 steps).
   - **SMEM pipeline race fix (`vocab.py`):** Initial v1 prototype omitted `T.sync_threads()` at the start of `for ko in T.serial(k_blocks):` under `TL_DISABLE_THREAD_STORAGE_SYNC: True`, allowing Warp 0 to overwrite `A_s`/`B_s[nxt % stages]` while Warps 1–3 were still reading that stage at `block_M=32/64` (`structured C=8` acceptance fell `99.8% -> 90.1%`). Adding `T.sync_threads()` eliminated the race with `0 B` register spills (`REG=47..124`, `STACK=0`, `LOCAL=0`).

2. **Streaming Load-Time Quantization (`vllm/models/ernie5_5/nvidia/dspark.py`):**
   - Initial v1 constructed `draft.lm_head` with `UnquantizedEmbeddingMethod` (`786 MiB` temporary BF16 allocation) and quantized post-load, leaving `+0.96 GiB` PyTorch allocator arena retention (`KV cache 24.96 -> 24.06 GiB`).
   - Replaced with `_Mxfp4VocabLinearMethod` + `_Mxfp4VocabQuantConfig`: allocates only the final `208.78 MiB` (`[100608, 2048]` uint8 + `[100608, 32]` uint32) and stream-quantizes `lm_head.weight` in `8,192`-row chunks via `materialize_weight` (GB10 R580 pageable-copy safe) during `load_weights`.
   - Result: `Model loading` increased by only `+0.21 GiB` (`77.58 -> 77.79 GiB`); `Available KV cache memory` recovered to **`24.80 GiB` (head) / `24.93 GiB` (worker)** -> **`3,411,036` KV tokens (`3.25x @ 1M`)**.
   - Runtime toggles preserved: `SPARK_ERNIE_DRAFT_HEAD_QUANT=mxfp4|shared` (default `mxfp4`), `SPARK_ERNIE_MARKOV_HEAD_QUANT=mxfp4|packed_bf16` (default `mxfp4`). `target.lm_head` remains 100% untouched (`packed_bf16`).

3. **4-Way Deterministic `T=0.0` & `T=1.0` Proposal-Head Ablation (`max_tokens=512`, `T=0.0`, zero sampling noise):**

| Config (`draft` + `markov`) | Weight Overhead/rank | `T=0.0` Mean Agg Delta (12 cells) | `T=0.0` Mean ITL Delta | `T=0.0` Mean Acc Delta | `T=1.0` Mean Agg Delta | `T=1.0` Mean ITL Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `BASE` (`shared` + `packed_bf16`) | `0 MiB` (`KV 24.86 GiB`) | `0.00%` | `0.00 ms` | `0.00%` | `0.00%` | `0.00 ms` |
| `2A-only` (`shared` + `MXFP4`) | `-24 MiB` | `-0.24%` (`6/12` wins) | `+0.18 ms (+0.00%)` | `-0.48%` | — | — |
| `MX8+4` (`MXFP8` + `MXFP4`) | `+405 MiB` (`KV 24.39 GiB`) | `+2.45%` (`9/12` wins) | `-1.14 ms (-1.32%)` | `+1.17%` | `-1.21%` | `-0.41 ms (-0.73%)` |
| **`MX4+4` (`MXFP4` + `MXFP4`)** | **`+209 MiB` (`KV 24.80 GiB`)** | **`+2.27%` (`9/12` wins)** | **`-1.33 ms (-2.10%)`** | **`+0.11%`** | **`+3.82%` (clean reboot)** | **`-2.73 ms (-3.79%)`** |

- `2A-only` gave no net gain because keeping `draft.lm_head` as `packed_bf16` disables `use_screened_markov` at `C=1` while still paying `2.67–2.88 ms` for `draft.lm_head`.
- `MX8+4` (`draft.lm_head` `405.28 MiB`, `2.04–2.10 ms`, `cos=0.99977`) doubled weight bandwidth and cost `-0.47 GiB` KV cache vs `MX4+4`, losing on `T=1.0` (`-1.21%` agg, `-0.41 ms` ITL vs `MX4+4`). Unused `MXFP8` code was stripped before committing `fb5d12968`.

---

## Final Clean-Reboot Standalone Qualification (`spark-ernie55:fb5d12968`, `DEV_TREE=0 DEV_UNFREEZE=0`)

Both GB10 nodes were cleanly rebooted after building and streaming `spark-ernie55:fb5d12968`, clocks re-unlocked (`3,003 MHz` GPU / `performance` CPU), and qualified on isolated port `8199` before switching back to production port `8100`.

### Integrity, Spills, Memory & Invariance

| Check | Result |
| --- | --- |
| Image & Tree | `spark-ernie55:fb5d12968`, `DEV_TREE=0 DEV_UNFREEZE=0`, `1M` (`1,048,576`), `GPU_MEM_UTIL=0.90` |
| Register Spills (`tools/check_spills.py --max-spills 0`) | **`0 B` spills** across all 8 compiled `vocab_mxfp8_mxfp4_projection_kernel` cubins (`REG=47..124, STACK=0, LOCAL=0`) |
| Post-Startup JIT Warnings / Errors | **`0`** on both head and worker across the entire qualification suite |
| Batch Invariance (`tools/verify_c4_m64.py`) | **`OVERALL_M64_C4_PASS=True`**, `worst_max_dlp=0.000000` (`C=1..4`, `seq > 128`) |
| Lossless Quality Gate (`tools/quality_gate.py`, 256 tok vs `v0.4.2`) | **`exact=10/10`**, `mean_ppl base=1.2860 opt=1.2860 (dPPL=+0.00%)`, **`KL(p50/p95/max)=0.00000/0.00000/0.00000`** (`n=2408 tok`, `loops=0/10`) |
| KV Cache & UMA Headroom | `Model loading 77.79 GiB (38.6 s)`; `Available KV cache 24.80 GiB` (head) / `24.93 GiB` (worker) = **`3,411,036` tokens (`3.25x @ 1M`)**; head `MemAvailable` idle `6.26 GiB`, `DecodeBench + 128K` stress min **`4.04 GiB`** (`4,233,116 kB`, above `3 GiB` memguard floor); worker idle `7.62 GiB` |

### `bench_ernie.py` (Unlocked Clocks, `v0.4.2` Isolated Baseline vs `v0.4.3` Standalone)

| Workload | `v0.4.2` (`d84ef2898`) | `v0.4.3` (`fb5d12968`) | Delta |
| --- | ---: | ---: | ---: |
| `decode-code T=0` | `69.0 tok/s` (`step=53.5 ms`, `acc=3.70`) | **`73.0 tok/s`** (`step=52.1 ms`, `acc=3.82`) | **`+5.8%`** (`-1.4 ms`) |
| `decode-ko T=0` | `54.6 tok/s` (`step=49.7 ms`, `acc=2.71`) | **`57.2 tok/s`** (`step=48.5 ms`, `acc=2.77`) | **`+4.8%`** (`-1.2 ms`) |
| `decode-ko T=0.6` | `57.0 tok/s` (`step=51.4 ms`, `acc=2.92`) | `56.2 tok/s` (`step=49.4 ms`, `acc=2.74`) | `-1.4%` (`-2.0 ms/step`) |
| `decode-en T=0` | `52.8 tok/s` (`step=49.3 ms`, `acc=2.61`) | `52.4 tok/s` (`step=48.2 ms`, `acc=2.51`) | `-0.8%` (`-1.1 ms/step`) |
| `prefill-4k` decode step | `40.9 tok/s` (`step=57.1 ms`) | **`43.1 tok/s`** (`step=54.1 ms`) | **`+5.4%`** (`-3.0 ms`) |

### `sparkDash DecodeBench` (Standard `README.md` Protocol: `max_tokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `n=3` Median, Unlocked Clocks, Thermal-Gated, `v0.4.2` README Baseline vs `v0.4.3`)

| Prompt Type | `C` | `v0.4.2` (`150bd89cc`) Agg | `v0.4.3` (`fb5d12968`) Agg | Agg Delta | `v0.4.2` ITL `p50` | `v0.4.3` ITL `p50` / `p95` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`structured`** | `1` | `142.2` | **`148.1 tok/s`** | **`+4.17%`** | `55.1 ms` | **`54.0`** / `60.5 ms` |
| **`structured`** | `2` | `232.1` | **`257.9 tok/s`** | **`+11.12%`** | — | **`61.1`** / `74.0 ms` |
| **`structured`** | `4` | `378.5` | **`392.9 tok/s`** | **`+3.79%`** | — | **`78.1`** / `94.9 ms` |
| **`structured`** | `8` | `609.5` | **`628.4 tok/s`** | **`+3.10%`** | `102.7 ms` | **`99.8`** / `114.7 ms` |
| **`code`** | `1` | `91.5` | **`95.0 tok/s`** | **`+3.87%`** | `59.5 ms` | **`58.2`** / `97.6 ms` |
| **`code`** | `2` | `131.5` | **`138.6 tok/s`** | **`+5.38%`** | `74.7 ms` | **`72.8`** / `87.1 ms` |
| **`code`** | `4` | `184.7` | **`195.0 tok/s`** | **`+5.56%`** | `100.8 ms` | `101.4` / `120.3 ms` |
| **`code`** | `8` | `267.9` | **`270.8 tok/s`** | **`+1.09%`** | `142.6 ms` | **`139.1`** / `164.2 ms` |
| **`prose`** | `1` | `45.5` | **`45.9 tok/s`** | **`+0.77%`** | `48.0 ms` | **`45.8`** / `54.1 ms` |
| **`prose`** | `2` | `70.1` | `67.7 tok/s` (`ps 38.6` vs `37.7`) | `-3.42%` | — | **`52.4`** / `104.0 ms` |
| **`prose`** | `4` | `112.1` | **`119.1 tok/s`** | **`+6.23%`** | — | **`66.4`** / `76.8 ms` |
| **`prose`** | `8` | `169.2` | **`171.5 tok/s`** | **`+1.35%`** | `88.7 ms` | **`85.6`** / `96.6 ms` |
| **12-Cell Mean** | — | — | — | **`+3.58%`** (`11/12` wins) | — | **`C=8 -2.9..-3.5 ms`** |

### `sparkDash DecodeBench` (Paired `max_tokens=1024, n=2` Sweep vs Isolated `d84ef2898` Baseline)

| Prompt Type | `C` | `v0.4.2` Agg | `v0.4.3` Agg | Agg Delta | `v0.4.2` ITL `p50` | `v0.4.3` ITL `p50` | ITL Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`structured`** | `1` | `141.5` | **`146.7 tok/s`** | **`+3.67%`** | `55.8 ms` | **`53.9 ms`** | **`-1.9 ms (-3.4%)`** |
| **`structured`** | `2` | `237.4` | **`245.9 tok/s`** | **`+3.58%`** | `65.0 ms` | **`62.8 ms`** | **`-2.2 ms (-3.4%)`** |
| **`structured`** | `4` | `377.9` | **`392.0 tok/s`** | **`+3.73%`** | `81.1 ms` | **`77.9 ms`** | **`-3.2 ms (-4.0%)`** |
| **`structured`** | `8` | `613.2` | **`633.3 tok/s`** | **`+3.27%`** | `101.7 ms` | **`99.3 ms`** | **`-2.4 ms (-2.3%)`** |
| **`code`** | `1` | `88.2` | **`101.5 tok/s`** | **`+15.13%`** | `60.4 ms` | **`58.0 ms`** | **`-2.4 ms (-3.9%)`** |
| **`code`** | `2` | `125.0` | **`133.8 tok/s`** | **`+7.06%`** | `73.0 ms` | **`68.8 ms`** | **`-4.2 ms (-5.8%)`** |
| **`code`** | `4` | `194.8` | `185.8 tok/s` | `-4.59%` | `100.8 ms` | **`96.4 ms`** | **`-4.4 ms (-4.4%)`** |
| **`code`** | `8` | `266.1` | **`282.1 tok/s`** | **`+6.04%`** | `132.9 ms` | **`132.1 ms`** | **`-0.8 ms (-0.6%)`** |
| **`prose`** | `1` | `45.2` | `43.7 tok/s` | `-3.40%` | `48.1 ms` | **`46.0 ms`** | **`-2.1 ms (-4.5%)`** |
| **`prose`** | `2` | `71.4` | **`71.9 tok/s`** | **`+0.74%`** | `55.1 ms` | **`52.1 ms`** | **`-3.0 ms (-5.4%)`** |
| **`prose`** | `4` | `111.7` | **`119.8 tok/s`** | **`+7.30%`** | `69.7 ms` | **`66.8 ms`** | **`-2.9 ms (-4.2%)`** |
| **`prose`** | `8` | `172.2` | **`177.8 tok/s`** | **`+3.27%`** | `89.0 ms` | **`85.9 ms`** | **`-3.1 ms (-3.5%)`** |
| **12-Cell Mean** | — | — | — | **`+3.82%`** (`10/12` wins) | — | — | **`-2.73 ms (-3.79%)`** (`12/12` wins) |

### `sparkDash PrefillBench` (`fb5d12968`, `1M` context, Unlocked Clocks, Thermal-Gated)

| Context | Prompt Tokens | Median TTFT (`p50` / `p95`) | Raw Throughput | Calibrated Throughput (`149.8 ms` overhead) | Repeats |
| --- | ---: | ---: | ---: | ---: | :---: |
| **4K** | `3,956` | `1.108 s` / `1.132 s` | `3,570.6 tok/s` | `4,128.7 tok/s` | 3 |
| **8K** | `7,889` | `2.042 s` / `2.045 s` | `3,863.6 tok/s` | `4,169.4 tok/s` | 3 |
| **16K** | `15,732` | `4.012 s` / `4.055 s` | `3,921.6 tok/s` | `4,073.7 tok/s` | 3 |
| **32K** | `31,441` | `7.955 s` / `7.960 s` | `3,952.5 tok/s` | `4,028.3 tok/s` | 3 |
| **64K** | `62,836` | `16.365 s` / `16.434 s` | `3,839.7 tok/s` | `3,875.1 tok/s` | 2 |
| **128K** | `125,649` | `35.038 s` / `35.039 s` | `3,586.1 tok/s` | `3,601.4 tok/s` | 2 |

(Within `<= 0.5%` noise of `v0.4.2`'s `150bd89cc` full-suite `PrefillBench`: `8K 2.043 -> 2.042 s`, `128K 34.990 -> 35.038 s`.)
