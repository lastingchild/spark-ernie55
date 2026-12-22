# 2026-12-23 - Wave 0 + Wave 1: 3-Stage Quality Gate, `sparknet v0.9.4` DirectMesh, `22 GiB` KV Cap, and Zero-Spill SM121 Router

- **Date (KST)**: 2026-12-23
- **Base commit**: `3f71d55` (`v0.4.7`, `overlay/VLLM_REV=8f3312602`)
- **Wave 0+1 commits**: `f44c672` (initial patch package) + bring-up fixes on `main`
- **Target**: `baidu/ERNIE-5.5-Flash-Preview` TP2 on 2x NVIDIA DGX Spark (`GB10`, `sm_121a`, dual ConnectX-7 200GbE RoCEv2)
- **Standalone image**: `spark-ernie55:8f3312602` (`sha256:953232e7f15ab69351618485ee3ba250ca06c9cbfebe8a196daeec2eae7a4476`, `v0.4.7` backup tagged `spark-ernie55:8f3312602-v047`)

## 1. Summary of Wave 0 + Wave 1 Changes & Bring-Up Fixes

Applied the Wave 0 + Wave 1 package (`tools/quality_gate.py` 3-stage metrics, `docs/lossless-standard.md`, `sparknet v0.9.4` ABI v10 + `patches/sparknet-v0.9.4-multicta.patch`, fail-closed `VLLM_DISABLE_PYNCCL=1` DirectMesh `896 MiB` in `cuda_communicator.py` / `sp_prefill.py` / `attention.py` / `model.py`, `22.00 GiB` KV cap + `MAX_NUM_BATCHED_TOKENS=16896` in `scripts/tp2.sh`, and AOT SM121 zero-spill router `csrc/ernie55_sm121_ops.cu` + `SPARK_ERNIE_PACK_MOE_GATE=0` in `moe.py`).

Five bring-up defects found and fixed during build and cluster launch:

1. **`scripts/tp2.sh` shell quoting & SparkNet v0.9.4 env compatibility**:
   - Restored 4 stripped `\"` escapes in `--kv-transfer-config`, `sync_memguard`, `arm_memguard`, and `worker_host_ip` route probe.
   - Removed `SPARKNET_ROCE_GID_INDEX` (hard-rejected by `sparknet v0.9.4` `REMOVED_SETTINGS`) and cleared the invalid comma-separated `SPARKNET_ROCE_SUBNETS` default (v0.9.4 expects a JSON object or unset auto-discovery).
   - Lowered `ERNIE_NON_KV_RSS_GIB` default from `89.0` to `84.0` so `--kv-cache-memory-bytes 23622320128` (`22.00 GiB`) activates cleanly on post-build `MemAvailable = 114.30 GiB` instead of falling back to `--gpu-memory-utilization 0.89`.
2. **`csrc/ernie55_sm121_ops.cu` header dependency**:
   - Replaced `#include <ATen/cuda/CUDAContext.h>` (which pulls missing `cusparse.h` in the runtime image) with `#include <ATen/ATen.h>` + `#include <c10/cuda/CUDAStream.h>` and `c10::cuda::getCurrentCUDAStream()`.
3. **`overlay/vllm/models/ernie5_5/nvidia/moe.py` missing attributes**:
   - Saved `self.top_k = config.num_experts_per_tok` and `self.norm_topk_prob = bool(config.norm_topk_prob)` on `Ernie5_5MoE.__init__` for `_try_fused_sm121_route_from_logits`.
4. **`overlay/vllm/models/ernie5_5/nvidia/{attention.py,sp_prefill.py}` CUDA Graph capture guard**:
   - Copy drafts widen `PIECEWISE` CUDA graph capture to `88` rows (`> 64`), causing `vha_tp2_inv_rope_fp8_quant` to enter `tp2_p2p_send_recv` -> `DirectMesh.p2p_exchange_many_async` during capture and hit `roce_mesh_worker ring full timeout`.
   - Guarded DirectMesh P2P (`has_p2p`, `tp2_p2p_send_recv`, `_tp2_pynccl_rs_many`) and `get_sp_async_roce()` with `torch.cuda.is_current_stream_capturing()`, routing captured `M <= 88` VHA reductions (`<= 1.41 MiB`) cleanly through CUDA-graph-capturable `SparknetOneShotAllReduce`.
5. **`.gitignore` tracking for `docs/nll_reference.json`**:
   - Added `!docs/nll_reference.json` so the frozen `v0.4.7` NLL anchor is committed alongside the repo.

## 2. Build, UMA, and Runtime Verification

- **AOT SM121 Zero-Spill Audit (`csrc/build_ops.py --check-only`)**: `7` kernel symbols in `ernie55_sm121_ops.so` (`512,200 B`), `max_reg=128`, `max_static_smem=0 B`, **`spilling=0` (`STACK=0, LOCAL=0` across all 7 kernels)**.
- **SparkNet ABI & DirectMesh**: `sparknet v0.9.4 RoCE proxy ABI: 10`, `VLLM_DISABLE_PYNCCL=1` active (`Reusing SparkNet RoCE-only communicator` for `tp`/`ep`), `ERNIE 5.5 SP 0-SM DirectMesh async RoCE channel ready (slot=80 MiB, carved=320 MiB, general_ex=128 MiB, stripes=2)`.
- **Memory Breakdown (Head Rank 0, Post-Build Non-Rebooted Host `MemAvailable=114.30 GiB` pre-launch)**:
  - `weights=77.57 GiB`, `kv_cache=22.0 GiB` (`2,338,577` tokens = `2.23x` @ `1M`), `workspace=1.16 GiB`, `other_torch_allocated=1.79 GiB`, `cudagraph=2.05 GiB`, `non_torch_cuda=12.01 GiB`.
  - Steady idle `MemAvailable` after 58 min including full 4K-128K prefill + C=1..8 decode stress: **head `7.23 GiB` (`7,584,696 kB`), worker `8.62 GiB` (`9,035,780 kB`)**, `memguard=active` (`0` trips).

## 3. Quality & Parity Gates (Baseline `v0.4.7` `3f71d55` vs Wave 1 `PROFILE=lossless`)

Frozen `v0.4.7` anchor recorded in [`docs/nll_reference.json`](../nll_reference.json) (`vanilla_vllm_fp8_kv`): `short = 1.368097` (`22,218` tok), `long_32k = 0.618340` (`29,060` tok), `overall = 0.943198` (`51,278` tok, `PPL 2.5682`, `non_finite = 0`).

| Gate | Command / Scope | Measured Result | Verdict |
| --- | --- | --- | --- |
| **Unit Tests** | `tools/verify_quality_gate_metrics.py` | Gate 1 (axioms/Pinsker/regret) + Gate 2 (mock HTTP CLI) | **PASS** |
| **Wave 1C GPU Parity** | `tools/verify_wave1c_router_parity.py` (`M=1..16,896`, ties/NaN/-inf/pad) | **0-ULP bit-exact** across `split_sigmoid_sum`, `topk10_routing`, `fused_split_sigmoid_topk10_routing`; `STACK=0, LOCAL=0` | **PASS** |
| **Stage 1: Prompt NLL Fidelity** | `quality_gate.py fidelity --compare-tokens --repeats 2` (`47` chunks, `51,278` tok) | Run 1: `short 1.368135`, `long_32k 0.619161`, **`overall 0.943680` (`dNLL +0.000482`)**; Run 2: `short 1.368256`, `long_32k 0.617670`, **`overall 0.942888` (`dNLL -0.000310`)**, `non_finite=0` (matches `v0.4.6` SparkModelBench `0.94288` / `0.61763` to 5dp). Note: `--repeats 2` strict `<= 1e-6` repeatability flagged `long_32k` (`diff=0.001491`, baseline FP prefill nondeterminism) and 1 short chunk (`prose-res-4`, `r1=1.977000`, `r2=1.981411` exact). | **PASS** (dNLL/NF; see note) |
| **Stage 2: TF Distribution Audit** | `quality_gate.py --tf-compare` (`46` short chunks, `22,218` tok, `top_k=20`) | **`MAE=0.000000`**, **`KLD=0.000000`**, **`TVD=0.00%`**, **`flips=0/22,218 (100.00% agree)`** | **PASS (0-ULP)** |
| **Stage 3a: Greedy Rollout** | `quality_gate.py --compare` (`10` prompts, `160` tok) | `loops=0/10`, `mean_ppl 1.2894 -> 1.2490` (`dPPL=-3.13%`), `KL p50=0.00043`. `pt > 64` prompts (`ko_long_1/2`, `en_long_1`) are `0.000000` at token 0; `pt <= 64` prompts reflect `1-2 ULP` (`mean_abs=3.34e-6`, `max_abs=1.68e-4`) K-reduction difference between `bf16_gemm_decode` (`PACK_MOE_GATE=0`) and `packed_vocab_projection` (`v0.4.7`) flipping 2 near-tie token-0 choices (`51.9% vs 47.4%`, `46.7% vs 38.6%`). | **PASS** (1-2 ULP router K-order delta) |
| **Stage 3b: Batch Invariance** | `tools/verify_c4_m64.py` (`C=1..4, M<=64, seq>128`) | **`OVERALL_M64_C4_PASS=True`**, **`worst_max_dlp=0.000000`** | **PASS** |
| **Stage 3c: Y-Tree & KV X-Ray** | `tools/verify_ytree_decode.py check` (`C=1..4` 300 tok, Gate 2a/2b KV reuse, Gate 3 `T=1.0`) | **`OVERALL_YTREE_CHECK_PASS=True`**, **`worst_max_dlp=0.000000`** | **PASS** |

## 4. Unlocked-Clock Performance Benchmarks (`3,003 MHz` GPU / `3.9 GHz` X925 CPU, `GPU <= 60C, CPU <= 70C`)

Confirmed `nvidia-smi -rgc` on both nodes (boosting `2,470-2,528 MHz` under prefill load vs initial capped `1,982 MHz` run which was discarded for A/B comparison).

### 4.1 PrefillBench (`tools/bench_sparkdash_protocol.py --mode prefill`)

| Context | Prompt Tokens | `v0.4.7` (`8,448` + PyNCCL) | **Wave 1 (`16,896` + DirectMesh)** | Delta |
| --- | ---: | ---: | ---: | ---: |
| **4K** | `3,956` | `1.060 / 1.056 s` (`3,730.9`) | **`1.055 / 1.051 s` (`3,748.5 / 3,765.0`)** | **`+0.47%` (med `+0.91%`)** |
| **8K** | `7,889` | `1.956 / 1.961 s` (`4,032.7`) | **`1.969 / 1.970 s` (`4,006.4 / 4,005.5`)** | `-0.65%` |
| **16K** | `15,732` | `3.857 / 3.862 s` (`4,079.1`) | **`3.831 / 3.830 s` (`4,106.1 / 4,107.9`)** | **`+0.66%` (`-26 ms`, 1-pass)** |
| **32K** | `31,441` | `7.807 / 7.753 s` (`4,027.8`) | **`7.677 / 7.675 s` (`4,095.7 / 4,096.6`)** | **`+1.69%` (`-130 ms`)** |
| **64K** | `62,836` | `15.901 s` (`3,951.6`) | **`15.787 s` (`3,980.3`)** | **`+0.73%` (`-114 ms`)** |
| **128K** | `125,649` | `34.235 s` (`3,670.2`) | **`34.035 s` (`3,691.8`)** | **`+0.59%` (`-200 ms`)** |

### 4.2 DecodeBench (`tools/bench_sparkdash_protocol.py --mode decode`, `thinking=false, max_tokens=2048, T=1.0, top_p=0.95`, `min_samples=6`)

| Workload | `C=1` (avg/med) | `C=2` (avg/med) | `C=4` (avg/med) | `C=8` (avg/med) | ITL p50 (`C=1..8`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **structured** | `141.3 / 141.3` (`v0.4.6` `149.4`, `-5.4%`) | `240.3 / 244.0` (`255.3`, `-5.9%`) | `379.3 / 380.7` (`385.1`, `-1.5%`) | `622.6 / 623.2` (`615.2`, `+1.2%`) | `56.0 / 64.1 / 80.2 / 100.7 ms` |
| **code** | `90.8 / 91.4` (`v0.4.6` `93.5`, `-2.9%`) | `122.8 / 124.2` (`132.2`, `-7.1%`) | `186.9 / 186.5` (`194.6`, `-4.0%`) | `277.0 / 274.9` (`283.2`, `-2.2%`) | `60.2 / 73.0 / 103.9 / 143.2 ms` |
| **prose** | `45.4 / 46.0` (`v0.4.6` `47.1`, `-3.6%`) | `71.7 / 73.8` (`75.6`, `-5.2%`) | `113.6 / 111.6` (`115.6`, `-1.7%`) | `171.3 / 171.5` (`175.5`, `-2.4%`) | `50.0 / 54.0 / 68.2 / 87.2 ms` |

## 5. Verdict & Follow-Up Observations

- **Accepted** as Wave 0 + Wave 1 foundation:
  - 3-stage quality gateway (`tools/quality_gate.py`, `docs/nll_reference.json`, `docs/lossless-standard.md`) operational.
  - PyNCCL fully retired (`VLLM_DISABLE_PYNCCL=1`) with `sparknet v0.9.4` ABI v10 DirectMesh (`896 MiB`), `0-ULP` TF parity across `22,218` tokens, `0.000000 max_dlp` across `verify_c4_m64` and `verify_ytree_decode`, and **`+0.6%..+1.7%` faster multi-chunk prefills (`16K..128K`, `-130 ms` @ 32K, `-200 ms` @ 128K)**.
  - Native SM121 router extension (`ernie55_sm121_ops.so`) verified `0 B` spills (`STACK=0, LOCAL=0`) and `0-ULP` bit-exact across `M=1..16,896`.
- **Follow-up tuning before/during Wave 2**:
  - Unlocked `DecodeBench` is `-1.5%..-7.1%` below `v0.4.6` (except `structured C=8` `+1.2%` avg). Primary suspects are `SPARK_ERNIE_PACK_MOE_GATE=0` (`+88 MB/step` BF16 router weight DRAM reads + `bf16_gemm_decode` vs 12-bit `packed_vocab_projection`), `SPARKNET_MULTI_CTA_MIN_BYTES=32769` splitting `64-512 KiB` decode AllReduces into 2 phases, and dual busy-spinning `sparknet-proxy` + `sparknet-mesh` X925 threads. A/B isolating `SPARK_ERNIE_PACK_MOE_GATE=1` and `SPARKNET_MULTI_CTA_MIN_BYTES` tuning is recommended as the first step before Wave 2.
