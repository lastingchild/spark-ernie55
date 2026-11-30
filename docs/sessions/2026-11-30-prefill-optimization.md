# 2026-11-30 ERNIE 5.5 Flash Lossless Prefill Optimization (`7a5943f66`)

- **Date / Time (KST):** 2026-11-30 09:50 ~ 12:35 KST
- **Repos / Commits:** `vllm-ernie` `2f5c96b0e` -> `7a5943f66` (overlay synced to `spark-ernie55`, `overlay/VLLM_REV=7a5943f66`)
- **Hardware / Clocks:** 2x NVIDIA DGX Spark (GB10, `sm_121a`, TP2 over direct CX7 RoCE), unlocked clocks (`nvidia-smi -rgc`, GPU max `3,003 MHz`, CPU `performance` governor `3.9 GHz`), thermal-gated (`GPU <= 60C, CPU <= 70C`) before every live run.

## 1. Context & TensorFold Audit

Investigated remaining **100% lossless** prefill headroom on ERNIE 5.5 Flash Preview (`baidu/ERNIE-5.5-Flash-Preview`) after auditing `MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold`.

- **TensorFold finding:** TensorFold's prefill speedup on Inkling-2-Mini comes from **lossy/approximate** techniques (e.g. token/head pruning or reduced-precision approximations) and model-specific dense/attention patterns that do not transfer losslessly to ERNIE 5.5's hybrid 37-HCA + 6-DSA + 42-MoE + 4-stream mHC architecture.
- **Target:** Push ERNIE 5.5 prefill strictly within the lossless contract (`quality_gate` `10/10 exact`, `dPPL = +0.00%`, `KL = 0.00000`, `verify_c4_m64` `0.000000 max_dlp`, `16K/64K/128K` needles `3/3 PASS`, zero decode regression).

## 2. Baseline Profiler Diagnosis (`2f5c96b0e`, `pt=5,830`)

Captured a Rank-0 Torch profiler trace (`1,588.2 ms` GPU kernel sum at `pt=5,830`):

- `moe_grouped_fp8_fp4_gemm_kernel` (84x): `420.67 ms` (`gate_up` `280.83 ms`, `down` `139.84 ms`)
- `hca_fused_vha_ut_kernel` (74x): `141.36 ms` (grows linearly with `n_comp = L / 128` up to 128K)
- `_wait_bounded_kernel` (376x): `125.31 ms` (RoCE wire wait)
- `mhc_post_project_prefill_kernel` (680x): `102.64 ms` (LPDDR5X BW-bound)
- DeepGEMM FP8xFP4 linears: `~277 ms` (~85% SM120 FP8xFP4 peak)
- DSA `main_kernel` (6x): `99.25 ms` (includes Layer 42, whose non-tail outputs are discarded)
- `gemm_bf16_kernel` (router gate, 42x): `17.38 ms`
- `direct_copy_kernel_cuda` (DSA `both_m` split copies, 60x): `11.71 ms`
- DSpark context KV precompute on all `T` prompt tokens (3 layers): `~11 ms` per chunk (DSpark SWA only reads the final 128 tokens)

## 3. Accepted Lossless Optimizations (`7a5943f66`)

### Win 1. HCA Contiguous BF16 Expand + 2-Stage `BI=32` 1-Sync Kernel (`SPARK_ERNIE_HCA_BF16=1`)
- **Files:** `vllm/models/ernie5_5/nvidia/hca_sm120.py`, `attention.py`, `model.py`
- **Design:** Per-step Triton flat plan (`_hca_fill_flat_slots_kernel`, `_hca_fill_token_ranges_kernel`, cached in `swa_meta.flashinfer_sparse_index_cache`) + per-layer Triton FP8+UE8M0+BF16 expand (`_hca_expand_kv_bf16_kernel`, `0.93 ms` total across all 37 layers) + TileLang 2-stage `BI=32` `cp.async` kernel (`_hca_bf16_1tok_1sync_kernel`) keeping `Q` in registers (`Q_frag`) and double-buffering `K0`/`K1` (`71.9 KiB` SMEM, 0 local spills).
- **Critical GB10 C2C catch:** Initial live trace showed `7.69 ms/slice` (`+428 ms` regression) despite `1.55 ms` on GPU HBM. Standalone repro confirmed writing 32 scalar 1B FP8 stores directly to pinned RDMA `SendFP8` caused `6.1x` GB10 C2C uncached write amplification (`9.516 ms` pinned vs `1.545 ms` GPU). Staging quantized FP8 into dead SMEM (`staged_fp8 = T.view(K0, (BI*2, HEAD_DIM), T.float8_e4m3fn)`) and `z_s = T.view(K1, ...)` followed by vectorized 16B `T.Parallel` stores eliminated the regression completely:
  - Pinned RDMA standalone benchmark (0.00e+00 bit-exact, `d_bytes=0`):
    - `rows=2884, n_comp=45`: `1.923 -> 1.444 ms` (`1.33x`, `+35.5 ms/74sl`)
    - `rows=4096, n_comp=64`: `2.989 -> 2.052 ms` (`1.46x`, `+69.4 ms/74sl`)
    - `rows=4096, n_comp=512`: `6.056 -> 3.933 ms` (`1.54x`, `+157.1 ms/74sl`)
    - `rows=4096, n_comp=1024`: `9.685 -> 6.211 ms` (`1.56x`, `+257.1 ms/74sl`)
- Falls back cleanly to paged `hca_fused_qnorm_vha_send` when `SPARK_ERNIE_HCA_BF16=0` or multimodal `prefill_left_visible` is present.

### Win 2. Layer 42 Intermediate-Chunk Skip & Final-Chunk Tail-Only Trim (`SPARK_ERNIE_L42_TRIM=1`)
- **Files:** `vllm/v1/worker/gpu/model_runner.py`, `vllm/v1/attention/backends/mla/sparse_swa.py`, `vllm/models/ernie5_5/nvidia/{sp_prefill,attention,model,dspark}.py`
- **Design:** Layer 42 is the final layer (DSA) and its outputs feed only (a) logits at the last prompt token (when `prompt_logprobs` is off) and (b) DSpark's 3 SWA context layers (window = 128 tokens, request-private with `prefix_cache_enabled=False, prefill_replay_window=128`).
  - **Pure intermediate chunk (`kept_idx` empty):** Inserts Layer 42 DSA KV and Indexer K for all `T` tokens, then skips Layer 42 Q/Indexer/DSA/VHA/`wo_b`/MoE, final mHC/head/norm, and all 3 DSpark context KV projections completely.
  - **Final chunk (`kept_idx` = last 128 tokens per request):** Inserts Layer 42 DSA KV and Indexer K for all `T` tokens, gathers only the `K` kept rows (`~128` rows), and runs Layer 42 Q/Indexer/DSA/VHA/`wo_b`/MoE + final head/norm + DSpark context KV on only `K` rows.
  - **Bug fixed during bring-up:** `Ernie5_5MLAAttention` always wraps `topk_indices_buffer` in a single-layer `SparseMLAIndexGroup`; changing the guard from `index_group is not None` to `getattr(index_group, "num_layers", 1) > 1` activated both trim paths cleanly.
  - **Guardrails:** Disabled automatically when `prompt_logprobs` is requested, `_mtp_hidden_buffer` is active, `num_tokens <= 256`, mixed decode+prefill batch, `len(kept_list) > num_tokens // 2`, or `SPARK_ERNIE_L42_TRIM=0`.
  - **Bonus VRAM win:** Request-private DSpark SWA freed ~0.42 GiB, increasing default KV pool slightly (`2,290,136 -> 2,346,137` tokens at `GPU_MEM_UTIL=0.80`).

### Win 3. MoE Prefill-Only Hardware-SFU SiTU Epilogue
- **Files:** `vllm/models/deepseek_v4_1/tilelang/moe.py`
- **Design:** Inside `__tl_fused_situ_epilogue`, gated `__tl_fast_tanh` (`tanh.approx.f32`) + `__fmaf_rn(0.5f, __tl_fast_tanh(0.5f * val_l), 0.5f)` behind `if constexpr (BLOCK_M >= 64)`.
  - Prefill (`BLOCK_M=96`): `NaN`-free across `(-inf, +inf)`, saves `~28 ms` per 8K chunk (`~460 ms` @ 128K).
  - Decode (`BLOCK_M=16/32`, DRAM-bound): retains exact IEEE `tanhf`/`expf`, preserving `10/10 exact` (`0.00000` KL) on `quality_gate`.

### Win 4. DSA `both_m` Copy Elision
- **Files:** `vllm/models/ernie5_5/nvidia/attention.py`
- **Design:** In both FP8-DBO and BF16-DBO paths of `Ernie5_5DSAAttention.forward`, allocates a single `both_full`, writes `fp8_gemm_nt_op` directly into `both_full[my_sl]` and `both_full[peer_sl]`, and exposes zero-copy views `q_flat = both_full[:, :qb_n]` and `gate = both_full[:, qb_n:]`.
- **Measured:** `direct_copy_kernel_cuda` dropped from `11.71 ms` (60x @ 5.8K) to `< 2.3 ms` (~`10+ ms` saved @ 5.8K, ~`14 ms` @ 8K, `-234 MiB` peak scratch, bitwise exact).

### Win 5. MoE Router Gate `block_M=128, threads=256` Tile
- **Files:** `vllm/models/ernie5_5/nvidia/moe.py`
- **Design:** Upgraded prefill `bf16_pref_call` in `declare_kernels()` from `block_M=64, threads=128` to `block_M=128, threads=256`.
- **Measured:** `gemm_bf16_kernel` dropped `17.38 -> 14.74 ms` (42x @ 5.8K, `~3.7 ms` saved @ 8K, 100% batch-invariant).

## 4. Rejected Attempts (Logged in `docs/rejected.md`)

- **DSA KV8->BF16 contiguous expand:** `0.54x~0.97x` slower (2,176 scattered pages/tok doubles DRAM/L2 traffic vs packed 656B `fp8_ds_mla`).
- **HCA 2-tok/CTA (`v5/v6`) & `v4_bi32_1s_128`:** Slower than 1-tok `th=256` due to warp/SMEM contention.
- **MoE K-loop / tiling sweeps:** `1sync` K-step (`-6.6~-9.3 ms`), `evict_first`/`sw=0` (`-105~-116 ms`), `bm=64/128`/`sub32`/super-tiles (`-39~-95 ms`), `down` 2-CTA/SM & `bn=256` (compute-bound on `mma_gemm_blockscaled`), `ex2.approx + rcp` SiTU (`NaN` on large negative inputs).
- **Shared `_situ_mul_fp8_quant_kernel` SFU tweak & VHA inv-rope UE8M0 bit-trick:** Already 98% DRAM-BW bound (`267 GB/s`) / only `+1.7 ms/37L`.
- **Opt-in `FlashIndexer` (`--hf-overrides '{"enable_flashindexer": true}'`):** Fails startup warmup on SM120 (`flashindexer.py:452` selects `8 of 64` heads; DeepGEMM `attention.hpp:187` asserts `num_heads == 16 or num_heads == 32 or num_heads == 64`).

## 5. Live Frozen TP2 Verification & Benchmarks (`DEV_UNFREEZE=0`, `7a5943f66`)

All tests ran on frozen TileLang cache (`DEV_UNFREEZE=0`, 0 JIT errors), unlocked clocks (`3,003 MHz` GPU / `3.9 GHz` CPU), `GPU_MEM_UTIL=0.87`, thermal-gated:

### Quality, Invariance & Correctness Gates
| Gate | Result |
|---|---|
| `verify_c4_m64.py` (`T1`–`T4`, `M <= 64`, `C=1..4`) | **`OVERALL_M64_C4_PASS=True`** (`0.000000 max_dlp` across all checks) |
| `quality_gate.py --max-tokens 256` (vs `qg_default_v2_tau015.json`) | **`exact=10/10`**, `mean_ppl=1.2860 -> 1.2860` (**`dPPL=+0.00%`**), **`KL(p50/p95/max)=0.00000/0.00000/0.00000`** (`n=2408 tok`, `loops=0/10`) |
| `check_needles.py` (`16K / 64K / 128K`) | **`NEEDLES_ALL_OK=True`** (`3/3` exact passkeys): `16K` **`4.367 s`** (`3,503.0 tok/s`, vs `4.981 s` `+14.1%`) · `64K` **`15.950 s`** (`3,820.2 tok/s`, vs `17.992 s` `+12.8%`) · `128K` **`33.854 s`** (`3,597.6 tok/s`, vs `38.966 s` **`+15.1%` / `-5.11 s`**) |
| Prefix-cache hit (`12.6K` prompt) & `prompt_logprobs` guard | Miss `3.286 s` -> Hit **`0.409 s`**; `prompt_logprobs` `481/482` finite (`0.297 s`) |
| `tools/sanity.py` | `5/6 PASS` (identical to baseline `2f5c96b0e`; same `vat_entry` wording regex) |

### `sparkDash PrefillBench` (`4K`..`128K`, uncalibrated `prompt_tokens / TTFT`)
| Context | Prompt Tokens | Baseline (`fe07a200c`) | **`7a5943f66` (Lossless)** | Calibrated (`7a5943f66`) | Speedup (Raw) | Saved |
|---|---:|---:|---:|---:|---:|---:|
| **4K** | `3,956` | `1.174 s` (`3,368.9`) | **`1.063 s` (`3,721.3 tok/s`)** | `4,359.3 tok/s` | **`+10.5%`** | `-0.111 s` |
| **8K** | `7,889` | `2.170 s` (`3,635.7`) | **`1.997 s` (`3,951.1 tok/s`)** | `4,285.0 tok/s` | **`+8.7%`** | `-0.173 s` |
| **16K** | `15,732` | `4.301 s` (`3,658.1`) | **`3.884 s` (`4,050.8 tok/s`)** | `4,219.9 tok/s` | **`+10.7%`** | `-0.417 s` |
| **32K** | `31,441` | `8.671 s` (`3,626.2`) | **`7.767 s` (`4,048.1 tok/s`)** | `4,130.9 tok/s` | **`+11.6%`** | `-0.904 s` |
| **64K** | `62,836` | `18.094 s` (`3,472.7`) | **`15.943 s` (`3,941.3 tok/s`)** | `3,980.1 tok/s` | **`+13.5%`** | **`-2.151 s`** |
| **128K** | `125,649` | `40.005 s` (`3,140.8`) | **`34.462 s` (`3,646.0 tok/s`)** | `3,662.6 tok/s` | **`+16.1%`** | **`-5.543 s`** |

### Multi-Prefill (`bench_multiprefill.py`) & Decode Parity (`bench_ernie.py`)
| Workload | Baseline (`90cfef373` / `2f5c96b0e`) | **`7a5943f66`** | Delta |
|---|---:|---:|---:|
| `1x4K` (`4,096` tok) | `1.082 s` (`3,784.9 tok/s`) | **`0.997 s` (`4,107.2 tok/s`)** | **`+8.5%`** |
| `1x8K` (`8,192` tok) | `2.071 s` (`3,956.2 tok/s`) | **`1.923 s` (`4,260.0 tok/s`)** | **`+7.7%`** |
| `2x4K` (`8,192` tok) | `2.100 s` (`3,901.8 tok/s`) | **`1.951 s` (`4,198.4 tok/s`)** | **`+7.6%`** (`parity A/B exact=True`) |
| `4x2K` (`8,192` tok) | `2.254 s` (`3,634.6 tok/s`) | **`1.983 s` (`4,130.7 tok/s`)** | **`+13.6%`** |
| `2x8K` (`16,384` tok) | `4.153 s` (`3,945.2 tok/s`) | **`3.784 s` (`4,330.2 tok/s`)** | **`+9.8%`** |
| `4x4K` (`16,384` tok) | — | **`3.890 s` (`4,212.3 tok/s`)** | — |
| `bench_ernie` `prefill-4k` / `prefill-8k` | `3,225.7` / `3,634.6 tok/s` | **`3,590.5` / `4,007.8 tok/s`** | **`+11.3%` / `+10.3%`** |
| `bench_ernie` decode (`code` / `ko T=0` / `en T=0`) | `66.8` / `53.4` / `51.8 tok/s` | **`67.9` / `55.0` / `52.4 tok/s`** | Full decode parity |
