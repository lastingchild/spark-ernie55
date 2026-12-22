# 2026-12-23 - Wave 1.1 + Wave 2: CPU 19/18/9 RoCE Isolation, Multi-CTA >512 KiB, 12-bit MoE Gate, and 15-Kernel SM121 DSpark/MXFP8/SP Suite

- **Date (KST)**: 2026-12-23
- **Base commit**: `e1e514d` (Wave 0 + Wave 1)
- **Commits**: `2b09a5b` (Wave 1.1), `d5ed299` (Wave 2 + Wave 3 plan), follow-up `21.00 GiB` KV cap + verification log
- **Target**: `baidu/ERNIE-5.5-Flash-Preview` TP2 on 2x NVIDIA DGX Spark (`GB10`, `sm_121a`, dual ConnectX-7 200GbE RoCEv2)

## 1. Summary of Changes

### Wave 1.1 (Decode Regression Recovery & Affinity Hardening)
1. **GB10 `CPU 19/18/9` Thread Isolation (`overlay/vllm/utils/cpu_affinity.py`, `patches/sparknet-v0.9.4-multicta.patch`)**:
   - Eliminated the `CPU 18` collision between `VLLM::Worker_TP*` and `sparknet-mesh` (`SPARKNET_ROCE_MESH_WORKER_CPU=fast` now resolves to Cluster 0 `CPU 9`, leaving `worker_aux=5..8`, `api=15..16`, `engine_core=17`, `worker_main=18`, `sparknet-proxy=19`).
   - Ported `0004` `isolate_other_threads` (`SPARKNET_ROCE_PROXY_ISOLATE=1`, `proxy_cpu_isolated_threads`) to `sparknet v0.9.4`.
2. **Multi-CTA Threshold Raised to `> 512 KiB` (`SPARKNET_MULTI_CTA_MIN_BYTES=524289`)**:
   - Prevents `M=5..64` (`64..512 KiB`) decode CUDA Graph AllReduces from splitting into 3 kernels (`+88 launches/step`).
3. **12-bit Lossless Packed MoE Router Restored (`SPARK_ERNIE_PACK_MOE_GATE=1`)**:
   - Restores `-84 MiB/step` router DRAM savings and tightens Stage 3a greedy parity (`KL p50 0.00043 -> 0.00018`).
   - Startup `spark-memguard` (`4.0 GiB`) dipped to `3.96 GiB` (37 MiB short) during the 1-second post-CUDA-graph dummy warmup spike when combining `PACK_MOE_GATE=1` (`+0.35 GiB`) with `22.00 GiB` KV cap. Setting `KV_CACHE_MAX_BYTES=22548578304` (`21.00 GiB`) restores `+1.0 GiB` startup margin and `7.87 / 9.29 GiB` steady idle `MemAvailable` (head / worker).
4. **Repeatability Salt (`tools/quality_gate.py`)**:
   - Added `--cache-salt auto` for `fidelity --repeats` prefix-cache path isolation.

### Wave 2 (15-Kernel SM121 Zero-Spill Suite, `csrc/ernie55_sm121_ops.cu`)
- Expanded `ernie55_sm121_ops.so` from 7 to 15 `torch.ops.ernie55_sm121.*` kernels (`35` compiled symbols, `max_reg=128`, `max_static_smem=2,208 B`, **`spilling=0`, `STACK=0, LOCAL=0`**):
  - DSpark MXFP4 Markov greedy pairs (`mxfp4_markov_greedy_pairs`), masked BF16 vocab embed (`vocab_embed_masked_bf16`), mHC post mean (`mhc_post_mean_bf16`).
  - Decode/prefill MXFP8 & DeepGEMM FP8 casts (`inv_rope_mxfp8_cast`, `gated_mxfp8_cast`, `situ_mxfp8_cast`, `rmsnorm_mxfp8_cast`, `rmsnorm_fp8_quant_deepgemm`, `situ_mul_fp8_quant_deepgemm`).
  - System-scope RoCE v4 staging/copy/BF16 add (`roce_stage_v4`, `roce_copy_sys_to_gpu_v4`, `roce_add_sys_bf16_v4`).

## 2. Quality & Parity Gates (`PROFILE=lossless`)

| Gate | Command / Scope | Measured Result | Verdict |
| --- | --- | --- | --- |
| **AOT Zero-Spill Audit** | `csrc/build_ops.py --check-only` | `35` symbols, `max_reg=128`, `max_static_smem=2,208 B`, `spilling=0` (`STACK=0, LOCAL=0`) | **PASS** |
| **15-Kernel GPU Parity** | `tools/verify_wave2_sm121_parity.py` | Host C++ 0-ULP + Live GPU 0-ULP + CUDA Graph capture | **PASS** |
| **Stage 1: Prompt NLL Fidelity** | `quality_gate.py fidelity` (`51,278` tok vs `docs/nll_reference.json`) | `short 1.368210` (`+0.000113`), `long_32k 0.619029` (`+0.000689`), **`overall 0.943638` (`dNLL +0.000440 <= +0.000500`)**, `non_finite=0` | **PASS** |
| **Stage 2: TF Distribution Audit** | `quality_gate.py --tf-compare` (`46` short chunks, `22,218` tok vs `v0.4.7`) | **`MAE=0.000000`, `KLD=0.000000`, `TVD=0.00%`, `flips=0/22,218 (100.00% agree)`** | **PASS (0-ULP)** |
| **Stage 3a: Greedy Rollout** | `quality_gate.py --compare` (`10` prompts, `160` tok vs `v0.4.7`) | `loops=0/10`, `dPPL=-1.81%`, `KL(mean/p50/p95/max)=0.00480 / 0.00018 / 0.02679 / 0.09386` | **PASS** |
| **Stage 3b: Batch Invariance** | `tools/verify_c4_m64.py` (`C=1..4, M<=64, seq>128`) | **`OVERALL_M64_C4_PASS=True`, `worst_max_dlp=0.000000`** | **PASS** |
| **Stage 3c: Y-Tree & KV X-Ray** | `tools/verify_ytree_decode.py check` (`C=1..4`, 300 tok, 256-block reuse, `T=1.0`) | **`OVERALL_YTREE_CHECK_PASS=True`, `worst_max_dlp=0.000000`** | **PASS** |

## 3. Unlocked-Clock Benchmarks (`3,003 MHz` GPU / `3.9 GHz` X925 CPU, `GPU <= 60C, CPU <= 70C`)

Measured on isolated `:8199` with Wave 2 image + 3-way Wave 1.1 runtime settings (`PROXY_CPU=19`, `MESH_WORKER_CPU=9`, `MULTI_CTA_MIN_BYTES=524289`, `PACK_MOE_GATE=1`, `KV=21.00 GiB`).

### 3.1 PrefillBench (`tools/bench_sparkdash_protocol.py --mode prefill`)

| Context | Prompt Tokens | `v0.4.7` (raw) | Wave 1 (`e1e514d`) | **Wave 2 + 1.1 (raw / cal)** | vs Wave 1 | vs `v0.4.7` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | `3,956` | `3,730.9` (`1.060 s`) | `3,748.5` (`1.055 s`) | **`3,777.3` / `4,488.6`** (`1.047 s`) | `+0.77%` | **`+1.24%`** |
| **8K** | `7,889` | `4,032.7` (`1.956 s`) | `4,006.4` (`1.969 s`) | **`4,008.4` / `4,377.6`** (`1.968 s`) | `+0.05%` | `-0.60%` |
| **16K** | `15,732` | `4,079.1` (`3.857 s`) | `4,106.1` (`3.831 s`) | **`4,138.9` / `4,327.8`** (`3.801 s`) | `+0.80%` | **`+1.47%` (`-56 ms`)** |
| **32K** | `31,441` | `4,027.8` (`7.807 s`) | `4,095.7` (`7.677 s`) | **`4,118.4` / `4,209.9`** (`7.634 s`) | `+0.55%` | **`+2.25%` (`-173 ms`)** |
| **64K** | `62,836` | `3,951.6` (`15.901 s`) | `3,980.3` (`15.787 s`) | **`4,017.9` / `4,061.0`** (`15.639 s`) | `+0.95%` | **`+1.68%` (`-262 ms`)** |
| **128K** | `125,649` | `3,670.2` (`34.235 s`) | `3,691.8` (`34.035 s`) | **`3,717.7` / `3,736.1`** (`33.797 s`) | `+0.70%` | **`+1.29%` (`-438 ms`)** |

### 3.2 DecodeBench (`tools/bench_sparkdash_protocol.py --mode decode`, `thinking=false, max_tokens=2048, T=1.0, top_p=0.95`, `min_samples=6`)

| Workload | `C=1` (avg/med) | `C=2` (avg/med) | `C=4` (avg/med) | `C=8` (avg/med) | ITL p50 (`C=1..8`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **structured** | `146.7 / 147.1` (`+3.8%` vs W1) | `249.6 / 252.8` (`+3.9%`) | **`394.9 / 395.0`** (`+4.1%`, `+2.5%` vs `v0.4.6`) | **`633.7 / 634.4`** (`+1.8%`, `+3.0%` vs `v0.4.6`) | `54.0 / 62.0 / 77.8 / 99.0 ms` |
| **code** | **`95.8 / 95.4`** (`+5.5%`, `+2.5%` vs `v0.4.6`) | `127.0 / 131.3` (`+3.5%`) | **`197.7 / 198.4`** (`+5.8%`, `+1.6%` vs `v0.4.6`) | `280.5 / 280.1` (`+1.3%`) | `59.0 / 69.9 / 100.2 / 137.3 ms` |
| **prose** | **`48.2 / 48.7`** (`+6.1%`, `+2.3%` vs `v0.4.6`) | `75.3 / 77.8` (`+5.1%`) | `115.4 / 117.5` (`+1.6%`) | **`178.7 / 176.6`** (`+4.3%`, `+1.8%` vs `v0.4.6`) | `48.1 / 52.9 / 66.1 / 85.2 ms` |

## 4. Verdict & Next Step

- **Accepted** on `main` (`PROFILE=lossless`, `0-ULP` TF parity, `0 B` spills, all-depth prefill records breaking `4,000+` @ 64K and `3,700+` @ 128K, full Wave 1 decode recovery surpassing `v0.4.6` across `prose C=1/8`, `code C=1/4`, `structured C=4/8`).
- Next: **Wave 3A (`PROFILE=lossless` only)**: 4-stream dynamic mHC `M/2` SP native SM121 2-kernel pipeline (`-214` launches/chunk, `-11.21 GiB/chunk` UMA traffic).
