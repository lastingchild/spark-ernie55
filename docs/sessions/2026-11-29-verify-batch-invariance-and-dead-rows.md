# 2026-11-29 Verify Path Batch-Invariance (`M <= 64`), `DEAD_ROWS_TAU=0.15`, and `M > 64` Prefill Boundary Audit

- **Date**: 2026-11-29 (KST)
- **Cluster**: `spark-head` + `spark-worker` (`2x NVIDIA DGX Spark GB10`, `sm_121a`, `TP=2`)
- **Commit (`vllm-ernie`)**: [`5aa73fa55`](https://github.com/seoulinfomaster/vllm-ernie) (`ernie55` branch, synced into `overlay/` at `5aa73fa55`, tested live via `DEV_TREE=1` on `spark-ernie55:d34b4d570`)
- **Clocks During Live Verification & Decode Matrix**: Capped at **`GPU 0,2000 MHz / CPU 3.0 GHz`** (earlier prefill micro-audit & initial unlocked baseline measured at `GPU 0,3003 MHz / CPU 3.9 GHz performance`; both clock regimes are explicitly labeled below)
- **Artifact Archive**: `/home/kt/repos/silver-brick/.claude/work/20261129-ernie-audit/session_20261129_empirical_results.json`

## 1. Objective & Root Cause

Previously, speculative verification tuning (`enable_adaptive_verification=false` at `dPPL=+0.39%`, `D1-A` estimator warm-prior at `dPPL=+2.47%`, and `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.15/0.25` at `exact=1/10`, `dPPL=+1.75%`, `KL_max=1.70359`) failed the lossless `quality_gate.py` check because varying verification step lengths (`M = 1..64`) triggered numerical drift inside the target model's forward pass. Changing speculative pruning (`DEAD_ROWS_TAU`) or draft count `k` alters the effective active/batch row geometry across decode/verify steps, amplifying tiny kernel differences across greedy token boundaries.

## 2. Prefill Audit Measurements (`GPU 0,3003 MHz / CPU 3.9 GHz`, Read-Only Checks)

Before focusing on the decode/verify batch-invariance fix, two standalone micro-audits checked remaining Wave 6 prefill gaps on `spark-head`:

1. **MoE Grouped GEMM (`bm=96, num_stages=3, swizzle=6, rows=8192`)**:
   - **Uniform routing**: `gate_up=8.025 ms`, `down=4.415 ms`, `combine=1.637 ms`, `full=13.916 ms`, `live_tiles=1026`. Nsight Compute: DRAM/L2 miss read bytes (`lts__t_sectors_op_read_lookup_miss.sum * 32`) `1.258 GB` (`gate_up`, `1.14x` of `1.106 GB` weight floor), `0.642 GB` (`down`, `1.16x`); L2 hit `75.0%` (`gate_up`) / `69.3%` (`down`); `long_scoreboard` stall `74.9%`.
   - **Zipf routing** (`max_expert_tokens=5720`, `live_tiles=1101`): `gate_up=9.201 ms`, `down=4.852 ms`, `combine=1.653 ms`, `full=15.730 ms`; DRAM/L2 miss reads `1.244 GB` (`1.12x` floor) / `0.642 GB`; L2 hit `76.0%` / `70.4%`; `long_scoreboard` stall `99.2%`. Overall `Memory Throughput 27.0-30.4%`, `SM Compute 40.8-43.8%`, `sm__warps_active 15.2-16.7%`.
2. **DeepGEMM `M=4199` Shape Efficiency**:
   - `K >= 2048` shapes all hit `167.9-182.1 TFLOP/s` (`101.8-110.4%` of the `165 TFLOP/s` reference).
   - `K = 1024` shapes (`16384x1024` = `88.00` waves, `8192x1024` = `44.00` waves, `4096x1024` = `22.00` waves) show **zero** 48-SM wave quantization loss and hit `117.4 / 122.1 / 130.1 TFLOP/s` (limited by short-K pipeline/epilogue overhead rather than SM wave imbalance).

## 3. Standalone Operator Batch-Invariance Diagnosis (`M = 1..64`)

Exhaustive standalone auditing (`step0_results.txt`, `step1_opt_c4_results.txt`) isolated all `M`-dependent sources in `M <= 64`:

| Operator | File | Baseline M-Drift (`M=1..64`) | Initial v1 Fix Overhead | Final Fix (`T1`-`T6`, `5aa73fa55`) | Final `max_abs_diff` (`M=1..64`) | Final Latency (`M=1..64`) |
|---|---|---|---|---|---|---|
| `T1`: DSA `W_UK_T` & `W_UV` BMM (`[32, M, K]`, 6L+6L) | `mla_attention.py` | `torch.bmm` cuBLAS `2.50e-01` (`M=1` vs `>=2`), `7.81e-03` (`M=8` vs `48/64`) | `bmm_batch_invariant`: `0.215-0.274 ms` (`M<=16` padded to `128`) | `_bmm_small_m_invariant_kernel` (`BM=16, BN=64, BK=64, nw=4, ns=3`) | `0.00e+00` | `0.175-0.254 ms / 12 calls` |
| `T2`: DSA `wk_weights_proj` (`[M, 4096] -> 192`, 6L) | `ernie5_5/nvidia/attention.py` | `F.linear` cuBLAS `1.00e+00` (`M=1,2,24..64` vs `M=3..16`) | `matmul_batch_invariant`: `0.507-0.516 ms` (`+0.44 ms`, 2 CTAs/SM) | `_linear_splitk` (`SPLIT_K=8, BN=32, BK=64, nw=4, ns=2`) + static partial buffer | `0.00e+00` | `0.173-0.180 ms / 6L` (`-0.33 ms` vs `matmul_bi`) |
| `T3`: Indexer `merge_swa_topk` | `ernie5_5/nvidia/attention.py` | `persistent_topk` emits non-deterministic order -> `dsa_sm120` reduction diff `6.10e-05` (`seq=4096`) | Single `torch.sort` + `masked_fill` | Canonical ascending `torch.sort` (`<0` -> `0x7FFFFFFF`, one `masked_fill`) | `0.00e+00` | `0.112-0.158 ms / 6L` |
| `T4`: FlashInfer SM120 HCA (`37L`) & DSpark SWA | `flashinfer_sparse.py` | Autotuner switches `cpb` splits `(3,13,27,33,66)` across buckets -> `4.88e-04` | Fixed cache pin | `_pin_sm120_dsv4_decode_cpb` across buckets `(1,4,8,16,32,64)` to `min(13, num_splits)` (HCA) / `1` (SWA) | `0.00e+00` | `~0 ms` extra at `M<=32`, `+0.13-1.09 ms` at `M=64, seq>=32K` |
| `T5`: HCA Compressor (`37L`) & MoE Router (`42L`) | `ernie5_5/nvidia/{attention,moe}.py` | `torch.mm` cuBLAS `5.19e-06` (`comp`), `1.55e-06` (`router`) when `M > 16` | `cublas_mm` `0.773-1.638 ms / 79L` | Extended `packed_vocab_projection` guard `M <= 16` -> `M <= 64` | `0.00e+00` | `1.188-3.149 ms / 79L` (`+0.22-1.51 ms` at `M=24..64`) |
| `T6`: mHC post+prenorm (`43L` x 2) | `kernels/mhc/tilelang_kernels.py` | `M=32->33` cliff (`0.359020` live logprob jump): fused FP32 (`n_splits=8`) -> TF32 `hc_prenorm_gemm` | `_FUSED_POST_PRE_MAX_TOKENS=32` | Raised `_FUSED_POST_PRE_MAX_TOKENS = 64` (guarded by `SPARK_ERNIE_BATCH_INVARIANT_VERIFY`) | `0.00e+00` | — |
| `C4-B..E` (Already Invariant `M=1..64`) | `quant_config.py`, `model.py`, `deepseek_v4_1/tilelang/moe.py` | Verified clean: Dense MXFP8 (4 shapes), `lm_head packed_vocab`, `MoeExpertsV41Plan (E=512, situ)` | — | No changes needed (`DECODE_FP8_CONFIGS[64]` kept as-is for speed) | `0.00e+00` | — |

All six fixes (`T1`-`T6`) are active by default (`SPARK_ERNIE_BATCH_INVARIANT_VERIFY=1`) and can be disabled with `SPARK_ERNIE_BATCH_INVARIANT_VERIFY=0`. With `M <= 64` batch-invariant verification enabled, `_DEAD_ROWS_TAU` in `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py` was promoted from `"0"` to **`"0.15"`** by default.

## 4. Live `ernie-tp2` Verification (`GPU 0,2000 MHz / CPU 3.0 GHz`)

### 4.1 `verify_c4_m64.py` (`T1`-`T6`, `tau=0` and default `tau=0.15`)

- **Check 1 (`total_M = 9..69` prefill `tok0` sweep)**: `100% 0.000000` (`p0_first` & `p0_last`) across ALL tested `total_M <= 64` (`9, 15, 19, 23, 27, 31, 35, 39, 43, 47, 53, 61`); first divergence appears immediately at `total_M = 69 > 64` (`p0_first dlp = 0.634861`).
- **Check 2 (`C=1` vs `C=2, 3, 4` single-request batch, `sum_pt=18/27/36 <= 64`, `max_tokens=64`)**: All streams `exact=True`, `first_tok_diff=64/64`, `first_lp_diff=64`, `tok0_dlp=0.000000`, `max_dlp=0.000000`.
- **Check 3 (`ThreadPoolExecutor(4)` concurrent `C=4`, `sum_pt=36`, `max_tokens=64`)**: `4/4 exact=True`, `max_dlp=0.000000`.
- **Check 4 (`seq > 128` DSA/HCA active, `C=1` vs `C=2, 3, 4`, `max_tokens=160`)**: All streams across `C=2, 3, 4` (`640` total generated tokens) `exact=True`, `max_dlp=0.000000`.
- **Repeatability (`live_probe.py 1A`, 10 prompts, `max_tokens=64`)**: Improved from `7/10 exact` (unpatched unlocked baseline) to **`10/10 exact`** (`tok0_max|dlp|=0.000000`, `dec_max|dlp|=0.000000`).

### 4.2 `quality_gate.py` Lossless Equivalence (`max_tokens=256`, 10 Prompts, `2,408` Tokens)

| Comparison | `exact` | `mean_ppl` (base -> opt) | `dPPL` | `KL(p50 / p95 / max)` | `loops (base / opt)` |
|---|---:|---:|---:|---:|---:|
| Unpatched `tau=0` vs `tau=0.15` | `1/10` | `1.2094 -> 1.2306` | `+1.75%` | `0.00000 / 0.01624 / 1.70359` | `0 / 0` |
| Unpatched `tau=0` vs `tau=0.25` | `1/10` | `1.2094 -> 1.2305` | `+1.74%` | `0.00000 / 0.01624 / 1.70359` | `0 / 0` |
| `T1`-`T4` `tau=0` vs `tau=0.15` (`2,482 tok`) | **`10/10`** | `1.2305 -> 1.2305` | **`+0.00%`** | **`0.00000 / 0.00000 / 0.00000`** | `0 / 0` |
| `T1`-`T4` `tau=0` vs `k=6, adaptive=false` (`2,482 tok`) | **`10/10`** | `1.2305 -> 1.2305` | **`+0.00%`** | **`0.00000 / 0.00000 / 0.00000`** | `0 / 0` |
| `T1`-`T6` `tau=0` vs `tau=0.15` (new default, `2,408 tok`) | **`10/10`** | `1.2913 -> 1.2913` | **`+0.00%`** | **`0.00000 / 0.00000 / 0.00000`** | `0 / 0` |
| `T1`-`T6` `tau=0` vs `tau=0.25` (`2,408 tok`) | **`10/10`** | `1.2913 -> 1.2913` | **`+0.00%`** | **`0.00000 / 0.00000 / 0.00000`** | `0 / 0` |

### 4.3 `bench_ernie.py` & `C=4` Throughput Matrix (`GPU 0,2000 MHz / CPU 3.0 GHz`)

| Workload | `VERIFY=0` (unpatched, `tau=0`) | `T1`-`T6` (`tau=0`) | **`T1`-`T6` (`tau=0.15`, Default)** | `T1`-`T6` (`tau=0.25`) |
|---|---:|---:|---:|---:|
| `decode-code T=0` | `64.0 tok/s` (`acc=3.45`, `53.8 ms`) | `62.8` (`acc=3.54`, `56.4 ms`) | **`65.7 tok/s`** (`acc=3.70`, `56.2 ms`) | `65.6` (`acc=3.70`, `56.3 ms`) |
| `decode-ko T=0` | `57.0 tok/s` (`acc=2.88`, `50.3 ms`) | `55.3` (`acc=2.92`, `52.4 ms`) | **`59.0 tok/s`** (`acc=3.08`, `52.1 ms`) | `58.8` (`acc=3.08`, `52.2 ms`) |
| `decode-ko T=0.6` | `53.1 tok/s` (`acc=2.77`, `52.2 ms`) | `54.9` (`acc=3.00`, `54.6 ms`) | **`55.8 tok/s`** (`acc=3.07`, `54.4 ms`) | `55.7` (`acc=3.07`, `54.5 ms`) |
| `decode-en T=0` | `46.2 tok/s` (`acc=2.32`, `50.1 ms`) | `49.3` (`acc=2.54`, `51.2 ms`) | **`51.2 tok/s`** (`acc=2.63`, `51.4 ms`) | `51.0` (`acc=2.63`, `51.6 ms`) |
| `prefill-4k` | `2,834.7 tok/s` | `2,920.9 tok/s` | `2,863.6 tok/s` | `2,867.3 tok/s` |
| `prefill-8k` | `3,354.0 tok/s` | `3,375.3 tok/s` | `3,377.5 tok/s` | `3,362.2 tok/s` |
| `C=4 code T=0` (agg) | `171.6` (`44.3/s`, `acc=4.63`, `26.9 ms`) | `151.8` (`40.6/s`, `26.3 ms`) | `160.8` (`43.0/s`, `acc=4.32`, `26.8 ms`) | `159.1` (`43.6/s`, `27.0 ms`) |
| `C=4 prose T=0` (agg) | `115.3` (`29.2/s`, `acc=2.16`, `19.0 ms`) | `113.7` (`29.5/s`, `19.6 ms`) | **`117.4`** (`30.1/s`, `acc=2.24`, `19.3 ms`) | **`117.6`** (`30.0/s`, `19.6 ms`) |
| `C=4 prose T=1.0` (agg) | `115.2` (`29.0/s`, `acc=2.21`, `19.5 ms`) | `108.4` (`29.0/s`, `20.5 ms`) | `110.6` (`29.4/s`, `acc=2.24`, `20.3 ms`) | `109.1` (`28.3/s`, `20.1 ms`) |

(`T1`-`T6` + `DEAD_ROWS_TAU=0.15` improves single-stream `decode-ko T=0` by `+2.0 tok/s`, `decode-en T=0` by `+5.0 tok/s`, `decode-code T=0` by `+1.7 tok/s`, and `C=4 prose T=0` by `+2.1 tok/s` over unpatched `VERIFY=0` under capped clocks, with `10/10` bitwise `quality_gate` invariance against `tau=0`.)

## 5. `M > 64` Prefill Boundary Investigation

To explain why `live_probe.py 1B` (`sum_pt = 248`) still diverged (`0/4 exact`), we probed `total_M = 9..2048` on the live `5aa73fa55` server with prefix cache hits verified at `0` (`cache_salt`, `/metrics` delta `0`):

### 5.1 Coalesced `total_M = 9..2048` Cliff Sweep (`probe_m_gt64_coalesced.py`, Short `p0 pt=9`)

Using a background 1,024-token prefill blocker (`+30 ms` offset) so `[p0, filler]` coalesced cleanly into a single scheduler forward step, exact logprob plateaus emerged:

| `total_M` Band | `tok0` Logprob (`lp0`) | `dlp_vs_base` | `dlp_prev` | Code Thresholds Crossing Into This Band |
|---|---:|---:|---:|---|
| `9..64` | `-2.624687` | `0.000000` | `0.000000` | Batch-invariant decode/verify region (`T1`-`T6`) |
| `65..80` | `-2.688153` | `0.086118` | `0.086118` | `M > 64`: Dense FP8 (`quant_config.py:180` TileLang MXFP8 b32 -> DeepGEMM b128), `wo_a` (`attention.py:3455` grouped -> `fp8_einsum`/`fp8_gemm_nt`), VHA (`attention.py:309,3218` BF16 -> FP8 RoCE), HCA MLA (`attention.py:3827` FlashInfer decode -> prefill), DSA MLA (`dsa_sm120.py:804` split-KV -> extend), `T1`/`T2`/`T3`/`T5` (`M<=64` -> cuBLAS / unsorted topk), `T6` mHC (`>64` -> separate post + TF32 GEMM) |
| `96..128` | `-2.582405` | `0.108626` | `0.141452` | M-dependent cuBLAS BF16 / DeepGEMM `fp8_gemm_nt` tiling |
| `129..160` | `-2.747956` | `0.285009` | `0.327291` | DeepGEMM / cuBLAS tile transition above `128`; `hc_prenorm_gemm` switches at `128` (`tilelang_kernels.py:1134`: `<128` `n_thr=1024,tile_n=4` -> `>=128` `n_thr=512,tile_n=12`) |
| `255` | `-2.681473` | `0.152774` | `0.204630` | Pre-`256` tile change (`mhc` / DeepGEMM / cuBLAS) |
| `256` | `-2.686125` | `0.214417` | `0.329989` | `mhc.py:604`: `num_tokens >= 256` -> BF16x2 `mhc_post_project_prefill` |
| `257..384` | `-2.581962` | `0.162773` | `0.181635` | `sp_prefill.py:850,3056`: `SP_MIN_TOKENS=256` -> SP ON (`M > 256`), switching TP to split-row HCA TileLang `hca_sm120` + FP8 SP AllGather/ReduceScatter and cutting linear `M` to `ceil(M/2)` |
| `511..512` | `-2.716167` | `0.134854` | `0.147061` | `sp_prefill` per-rank rows cross `256` / `attention.py:2603` `s0,s1 >= 256` at `512` |
| `513..640` | `-2.575201` | `0.201606` | `0.140966` | `mhc.py:470`: `num_tokens > 512` -> L2-tiled `384`-token `mhc` + SP `a2_eligible` active |
| `820..1025` | `-2.650094` | `0.247828` | `0.291115` | `deepseek_v4_1/tilelang/moe.py:2198`: `M*10 >= 16*512 = 8192` -> MoE `decode_block_M=16` (`ns=2`) -> `block_M=32` (`ns=3`), plus SP DeepGEMM heuristic shifts |
| `1536` | `-2.771899` | `0.242841` | `0.121805` | DeepGEMM / SP `local_rows = 768` tiling transition |
| `1640..2048` | `-2.788844` | `0.222266` | `0.322482` | `deepseek_v4_1/tilelang/moe.py:2199`: `M*10 >= 32*512 = 16384` -> MoE `block_M=32` -> `prefill_block_M=96` |

(Also confirmed independently in uncoalesced `probe_m_gt64.py` Sweep A2 with `pt=80` filler batches: `M=80` vs `128/129/256/640/1024` showed `dlp=1.07-1.75`.)

### 5.2 Multi-Token Prose Batching (`C=1` vs Coalesced `C=4`, `pt > 64`) & Mixed Prefill+Decode Interference

- **Sweep B-prose (`sum_pt = 525`, `max_tokens = 64`, `hits = 0`)**:
  - `ko_long_1 (pt=214)`: `exact=False`, `first_tok=1/64`, `tok0_dlp=0.465912`
  - `ko_long_2 (pt=132)`: `exact=False`, `first_tok=2/64`, `tok0_dlp=0.690779`, `dec_matched_dlp=1.128075`
  - `en_long_1 (pt=122)`: `exact=False`, `first_tok=0/64`, `tok0_dlp=0.389744`
  - `cpp_ring (pt=57)`: `exact=False`, `first_tok=5/64`, `tok0_dlp=0.300898`, `dec_matched_dlp=0.721702`
- **Sweep C-prose (Ongoing `C=1` decode + concurrent cold prefill mid-decode, `hits = 0`)**:
  - `ko_short_1 (pt=42)` + `prefill_pt=24` (`M_mix <= 64`): **`exact=True (160/160)`**, `first_lp=160`, `max_dlp=0.000000`.
  - `ko_short_1 (pt=42)` + `prefill_pt=80` (`M_mix > 64`): **`exact=False`**, `first_tok=24/160`, `first_lp=14`, **`max_dlp=23.247386`**.
  - `ko_short_1 (pt=42)` + `prefill_pt=512` (`M_mix > 64`): **`exact=False`**, `first_tok=24/160`, `first_lp=14`, **`max_dlp=12.370769`**.
  - `code_1 (pt=30)` + `prefill_pt=24`: **`exact=True (90/90)`**, `max_dlp=0.000000`.
  - `code_1 (pt=30)` + `prefill_pt=80 / 512`: `exact=True (90/90)`, `first_lp=7`, `max_dlp=2.750937 / 2.985250`.

### 5.3 Architectural Implications & Tradeoffs

1. **Why `M > 64` prefill differs from `M <= 64` decode (and from other `M > 64` sizes)**: At `M > 64`, every major subsystem deliberately trades exact M-invariance for prefill throughput (DeepGEMM block-128 vs TileLang MXFP8 block-32 up to `1.8x` faster Dense GEMMs, FP8 VHA vs BF16 VHA, TileLang `hca_sm120` + SP `>256`, `mhc_post_project_prefill` BF16x2 `>=256`, `prefill_block_M=96` MoE). Forcing prefill onto the `M <= 64` decode kernels would carry severe prefill throughput regression.
2. **Why Sweep C breaks running decode streams**: When vLLM's continuous batcher mixes a new `pt > 64` prefill (or prefill chunk) into a step with active decode streams (`M_mix > 64`), the decode tokens in that mixed step leave the `M <= 64` invariant path and execute DeepGEMM/FP8-VHA/cuBLAS/prefill-MLA just for that one step, shifting their KV/logits (`first_lp=14`, `max_dlp=23.25`).
3. **Practical mitigation options if strict `M <= 64` decode determinism under concurrent prefill traffic is desired**:
   - **Scheduler-level decode/prefill separation**: Avoid mixing decode tokens with `> 64`-token prefill chunks in the same forward batch (or cap mixed steps at `<= 64` scheduled tokens) — preserves 100% of pure prefill throughput and 100% of `M <= 64` decode invariance with only a small scheduling delay when prefill yields or runs separately.
   - **Intra-`>64` vs Cross-`64`**: Unifying `M <= 64` and `M > 64` at the kernel level is *not* recommended for production serving due to the large prefill speed penalty (~1.8x Dense + SP/HCA/mHC losses).
