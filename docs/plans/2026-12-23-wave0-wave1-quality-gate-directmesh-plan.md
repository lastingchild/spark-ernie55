# spark-ernie55 Wave 0 & Wave 1 Implementation Specification

* **Target Model**: `baidu/ERNIE-5.5-Flash-Preview` (`280B` total / `14B` active MoE, `43` layers: `37 HCA + 6 MLA-DSA`, `4-stream mHC`, `3-layer DSpark k=7`, `hidden_size=4096`, `vocab_size=201,216`, `1M` context)

* **Target Hardware**: `2x NVIDIA DGX Spark` (`GB10`, `sm_121a`, `48` SMs, `99 KiB` SMEM/CTA, `24 MiB` L2, `123.18 GiB` UMA LPDDR5X @ `273 GB/s`, dual-port ConnectX-7 200GbE RoCEv2)

* **Baseline**: `spark-ernie55` `v0.4.4` / `v0.4.5` (`MAX_MODEL_LEN=1048576`, `GPU_MEM_UTIL=0.90`, `KV=24.51 GiB` / `3.364M` tok, `MAX_NUM_BATCHED_TOKENS=8448`, `sparknet 0.5.0` + `PyNCCL 2.30.7`)

* **Recommended Repo Path**: `docs/plans/2026-12-23-wave0-wave1-quality-gate-directmesh-plan.md`

## 1. Design Goals & GB10 UMA Memory Re-Architecture

Capping the GPU KV cache pool at **`22.00 GiB` (`23,622,320,128 B`, `~3.02M` tokens = `2.88x` at `1M` / `5.76x` at `524K`)** and combining it with Wave 1 memory reclamations shifts **`+4.3 to +4.7 GiB/node`** into active UMA headroom and prefill/decode optimization budgets while keeping steady memory far safer than `v0.4.4`.

| UMA Memory Component (per Node, TP=2) | `v0.4.4` Baseline (`0.90` util) | Wave 1 Target (`22 GiB` KV Cap) | Net Delta / Purpose | 
| ----- | ----- | ----- | ----- | 
| Model Weights (`MXFP4` experts + `FP8` trunk + `BF16` heads/norms + `DSpark`) | `77.60 GiB` | `77.41 GiB` | **`-0.19 GiB`** (remove duplicate 12-bit packed MoE router weights) | 
| GPU FP8 KV Cache Pool (`1M` max context) | `24.51 GiB` (`3.364M` tok) | `22.00 GiB` (`~3.020M` tok) | **`-2.51 GiB`** (explicit `--kv-cache-memory-bytes` cap; includes `256 MiB` NVMe staging if enabled) | 
| Communication Buffers (`PyNCCL` + async RoCE slots vs `DirectMesh`) | `~2.60-3.00 GiB` | `0.88 GiB` (`896 MiB` DirectMesh) | **`-1.72 to -2.12 GiB`** (`VLLM_DISABLE_PYNCCL=1` + retire legacy `40/80 MiB` RoCE slots) | 
| OS + vLLM Runtime + `35` CUDA Graphs + `16,896` Prefill Workspaces | `~12.32 GiB` | `~12.45 GiB` | **`+0.13 GiB`** (`8,448 -> 16,896` single-pass prefill scratch) | 
| **Steady Idle `MemAvailable` (Head Node)** | **`6.15 GiB`** (stress min `4.01 GiB`) | **`~10.44 GiB`** (stress min `> 7.5 GiB`) | **`+4.29 GiB`** (`+4.5 GiB` margin above `3 GiB` steady `memguard`, unlocking Wave 2 `CG128`) | 

## 2. Wave 0 Specification — 3-Stage Quality Gateway & ERNIE NLL Reference

ERNIE-5.5 exhibits an unusually sharp logit cutoff (`-1e-15` vs `-34` outside top candidates), which causes harmless near-tie (`50.01% vs 49.99%`) flips to trigger `10+ nat` spikes in unbounded mean KL on `~5%` of tokens even when median KL is `< 0.0001 nats`. Wave 0 ports `spark-m5nano`'s 3-stage mathematical quality gateway before any kernel or collective changes.

### 2.1 Port `tools/quality_gate.py` & `PROFILE` Contract

1. **Port `tools/quality_gate.py`** from `spark-m5nano` (`collect`/`compare`, `fidelity`/`fidelity-diff`, `tf-collect`/`tf-compare`) with three ERNIE-5.5 adaptations:

   * **Endpoint & Model Defaults**: Set default port to `8100` (`default_api_url`) and auto-resolve `DEFAULT_MODEL` from `GET /v1/models` (fallback `baidu/ERNIE-5.5-Flash-Preview`).

   * **Deterministic Non-Thinking & Thinking Modes**: In `collect` and `tf-collect`, send `chat_template_kwargs={"enable_thinking": False}` (falling back cleanly if rejected by older endpoints) by default so `ernie5` reasoning parser runs deterministic answer tokens, and add `--enable-thinking` to optionally audit thinking-chain parity.

   * **Corpus Preservation**: Keep the identical 47-chunk text corpus (`fidelity_corpus.json`, `corpus_sha256 = 123bf1032502b16d02e0c01ba0f8939c204de16c8a2fa1b87e1921aa439e7fa2`, `skip_tokens = 32`), recording ERNIE-5.5's exact `201,216`-vocab token counts (`short` 46 chunks + `long_32k` \~30K tokens) in `docs/nll_reference.json`.

2. **Establish `PROFILE=lossless` vs `PROFILE=fast` in `scripts/tp2.sh` & `docs/lossless-standard.md`**:

   * `PROFILE=lossless` (default): Zero target weight requantization (`W4A8 QAT MXFP4` routed experts + `128x128` power-of-2 `FP8` dense/latent projections + unmodified `BF16` compressors/indexers/routers/`lm_head` + `fp8` KV cache).

   * `PROFILE=fast` (scaffolded in `tp2.sh` for Wave 4): Isolates any opt-in approximate paths so `PROFILE=lossless` never compromises `dNLL = 0.0000`.

### 2.2 Mandatory ERNIE-5.5 `SPARK_ERNIE_L42_TRIM` Audit & Frozen Anchor Capture

Before freezing `docs/nll_reference.json`, run two baseline fidelity sweeps on unmodified `v0.4.4`/`v0.4.5` (`NO_SPEC=1`) to verify that Layer 42 intermediate-chunk skip (`SPARK_ERNIE_L42_TRIM=1`) properly disables itself whenever `echo=True` (`prompt_logprobs`) is requested across multi-chunk `32K` prompts:

```
# Run A: Reference anchor (NO_SPEC=1, L42_TRIM=0, strict full-layer evaluation)
NO_SPEC=1 EXTRA_ENV="SPARK_ERNIE_L42_TRIM=0" ./scripts/tp2.sh up
python3 tools/quality_gate.py fidelity --url http://127.0.0.1:8100 \
  --save-tokens artifacts/ernie55_ref_l42full_nll.json
python3 tools/quality_gate.py tf-collect --url http://127.0.0.1:8100 \
  --out artifacts/ernie55_ref_tf.json
python3 tools/quality_gate.py collect --url http://127.0.0.1:8100 \
  --max-tokens 256 --out artifacts/ernie55_ref_greedy.json

# Run B: Default serving mode check (DSpark k=7, L42_TRIM=1)
./scripts/tp2.sh up
python3 tools/quality_gate.py fidelity --url http://127.0.0.1:8100 \
  --compare-tokens artifacts/ernie55_ref_l42full_nll.json \
  --save-tokens artifacts/ernie55_serve_default_nll.json

```

* **Guard**: If Run B differs from Run A on `long_32k` (`|dNLL| > 0.0001`), add an explicit `prompt_logprobs_requested` bypass guard around `SPARK_ERNIE_L42_TRIM` in `overlay/vllm/models/ernie5_5/nvidia/model.py` so `echo=True` always evaluates all 43 layers across all chunks.

* Freeze Run A's `short`, `long_32k`, and `overall` `mean_nll` + `scored_tokens` into `docs/nll_reference.json`.

### 2.3 Quantitative Acceptance Thresholds (Every Wave Must Pass All 3)

| Stage | Command | `PROFILE=lossless` Pass Criteria | `PROFILE=fast` (Wave 4) Criteria | 
| ----- | ----- | ----- | ----- | 
| **1. Teacher-Forced Fidelity (47 chunks, \~52K tok)** | `quality_gate.py fidelity --compare-tokens ref_nll.json` | `non_finite == 0`, **`|dNLL_overall| <= 0.0005`**, token `|dNLL|` `MAE <= 0.0020`, `p99 <= 0.015`, 32K Q4-Q1 drift `<= 0.0005` | `non_finite == 0`, `dNLL_overall <= +0.0040`, token `MAE <= 0.015`, `p99 <= 0.080` | 
| **2. Truncation-Free TF Distribution (`top_logprobs=20`)** | `quality_gate.py tf-compare ref_tf.json cand_tf.json` | **`KL p50 == 0.00000`**, **`Mean TVD <= 0.005` (`0.5%`)**, **`Mean Top-1 Regret <= 0.0005` (`0.05%p`)**, `sqrt(JSD) <= 0.010` | `KL p50 <= 0.00010`, `Mean TVD <= 0.035` (`3.5%`), `Mean Top-1 Regret <= 0.0020` | 
| **3. Greedy Rollout & Batch Invariance** | `quality_gate.py compare` + `tools/verify_c4_m64.py` | `loops == 0/10`, **`KL p50 == 0.00000`**, `verify_c4_m64` (`T1..T6`) `max_dlp == 0.000000` (under batch-invariant verify) | `loops == 0/10`, `|dPPL| <= 1.0%` | 

## 3. Wave 1 Specification — `sparknet v0.9.4 DirectMesh`, `16,896` Chunking & Router Cleanup

Execute Wave 1 in four atomic commits (`1A -> 1B -> 1C -> 1D`), validating Gate 1–3 after each step.

### 3.1 Wave 1A: Upgrade `sparknet 0.5.0` to `sparknet v0.9.4` (ABI v10) + Multi-CTA Patch

**Why this unlocks ERNIE-5.5 Decode & Prefill simultaneously**:
In ERNIE-5.5, `hidden_size = 4096` BF16 = **`8,192 B/row`**. `sparknet 0.5.0`'s `12 KiB` single-lane inline path only covered `M = 1` (`8 KiB`) and missed every `M >= 2` batch (including `DSpark k=7` verification `M = 8` `64 KiB`, `C=4` `M = 32` `256 KiB`, `C=8` `M = 64` `512 KiB`). `sparknet v0.9.4` (`ABI == 10`) with `patches/sparknet-v0.9.4-multicta.patch` provides:

* `<= 32 KiB` (`M = 1..4`): 1-kernel 256B BlueFlame one-shot AllReduce (`REG <= 40`, `SPILL = 0 B`).

* `32,769 B .. 2,097,152 B` (`M = 5..128`, including future Wave 2 packed `[attn(4096) | routed(2048)]` = `1.50 MiB` at `M = 128`): Split-Phase Multi-CTA (`SPARKNET_MULTI_CTA=1`, `GRID=16`) one-shot AllReduce.

* Zero-SM `DirectMesh` (`SPARKNET_ROCE_DIRECT_MESH_MB=896`): `448 MiB` cyclic `ROCE_MESH_OP_ALLGATHER_RING` + `448 MiB` cyclic `ROCE_MESH_OP_P2P_TP2` with `+2,048 B` (`L2_ALIAS_OFFSET_BYTES`) GB10 24 MiB L2 set anti-aliasing shift + `ROCE_MESH_OP_ALLTOALL`.

**Files Modified**:

* `patches/sparknet-v0.9.4-multicta.patch`: Copy directly from `spark-m5nano/patches/sparknet-v0.9.4-multicta.patch`, retiring `spark-ernie55`'s old `0.5.0` patches (`0004`, `0005`, whose dual-stage proxy CPU isolation and zero-spill scalar paths are superseded in `v0.9.4` + `multicta.patch`).

* `Dockerfile`:

  * Pin `SPARKNET_UPSTREAM=https://github.com/christopherowen/dgx-spark-networking.git`, `SPARKNET_REV=6838c9b796f3ad38044fdf71eb7baf6b8021b04f`, `SPARKNET_VERSION=0.9.4`.

  * Clear `/opt/sparknet/roce/*` before installing the wheel and add a build-time verification block asserting `load_sparknet().roce_abi_version() == 10` and `get_split_launcher` importable.

### 3.2 Wave 1B: Fail-Closed RoCE-Only `cuda_communicator.py` & Legacy RoCE Slot Retirement

**Files Modified**:

1. `overlay/vllm/distributed/device_communicators/cuda_communicator.py`:

   * Port `_SHARED_ROCE` and `_roce_only_requested()` (`VLLM_DISABLE_PYNCCL=1` and `SPARKNET_ROCE_DIRECT_MESH_MB > 0`) from `spark-m5nano`.

   * Route `all_reduce`, `all_gather`, `all_gatherv`, `reduce_scatter`, `reduce_scatterv`, and `all_to_all_rows` exclusively through `SparknetOneShotAllReduce` (`b12x_ar_comm`) without instantiating `PyNcclCommunicator` (`/dev/zero` mappings drop to `0 B`).

2. `overlay/vllm/models/ernie5_5/nvidia/` (`model.py`, `hca_sm120.py`, `dsa_sm120.py`, SP async RoCE helper):

   * Rebind ERNIE-5.5's SP prefill DBO collectives (`get_sp_async_roce()`, `hca_rs_sym`, `vha_zc`, `rs_direct_send`, DSA SP half-split) onto `tp_group.device_communicator.b12x_ar_comm.direct_mesh` (`allgather_many_async`, `p2p_exchange_many_async`, `reserve_p2p_exchange_views`), disabling allocation of the legacy `40 MiB / 80 MiB` per-slot async RoCE buffers.

   * **Mandatory Guard A — `all_to_all_rows` Ceiling (`32 MiB`)**: Until Wave 2 replaces `SPARK_ERNIE_SHARD_CTRL_VERIFY=1` (`all_to_all_rows` on `[M, 100608]` BF16 = `12.28 MiB` at `M=64`, `24.56 MiB` at `M=128`) with `SafePrefixTopP` (`2,080 B/row`), set `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=33554432` (`32 MiB`, up from `m5nano`'s `16 MiB`) so fail-closed RoCE-only mode handles every `T > 0` verify batch cleanly.

   * **Mandatory Guard B — DirectMesh Cyclic Arena Escape Prevention**: Any `DirectMesh` zero-copy view (`allgather_many_async` / `p2p_exchange_many_async`) is strictly layer-local. At the exit of `Ernie5_5Model.forward()` (and on any hidden state tap saved for `DSpark` across `self.sample()` / `PromptLogprobsWorker`), **always return `final_hidden_states.clone()`** (or `all_gather_into` a fresh `torch.empty` tensor). Never allow a raw `_ag_end` view to escape `forward()`, preventing `PromptLogprobsWorker` (`[512, 201216]` BF16 = `196.5 MiB`/chunk) from wrapping the `448 MiB` cyclic arena and corrupting `hidden_states[512:]` into `NaN`.

### 3.3 Wave 1C: Native `sm_121a` Zero-Spill Build Harness & 12-Bit Router Removal (`-190 MiB/node`)

**Files Created / Modified**:

1. `csrc/build_ops.py` & `csrc/ernie55_sm121_ops.cu` -> `/opt/spark-ernie55/native/ernie55_sm121_ops.so` (added to `Dockerfile` right before `COPY overlay/vllm/` so Python edits remain \~7-second incremental builds):

   * Compile with `-gencode arch=compute_121a,code=sm_121a -O3 --use_fast_math` (keeping IEEE intrinsics `__fadd_rn` / `expf` where bit-exactness requires it).

   * Enforce `verify_zero_spills()` via `cuobjdump --dump-resource-usage`: **build fails hard if any kernel reports `STACK > 0` or `LOCAL > 0`**.

2. **MoE Router Replacement (`overlay/vllm/models/ernie5_5/nvidia/moe.py` + `csrc/ernie55_sm121_ops.cu`)**:

   * **Remove 12-bit packed MoE router weights**: Stop creating the duplicate 12-bit `packed_bf16` copy for the `43` `[512, 4096]` MoE router gates (reclaiming **`~190 MiB/node`** immediately).

   * **Router GEMM**: Execute native BF16 weight `[512, 4096]` via `cuBLAS` FP32-output GEMM (`torch.mm(x_bf16, w_bf16.T, out_dtype=torch.float32)` / `sm120_cublas_router_gemm` with CUDA-graph memory-pool lifetime guard).

   * **Top-10 Selection Kernel**: Add 0-spill native `sm_121a` 1-warp `uint64_t`-packed `512`-expert `top-10` routing kernel (`ernie55_sm121::moe_topk10_routing`), preserving `v0.4.4`'s `-inf` / `NaN` gate-score clamp for bit-exact `top-10` parity across `M = 1..16,896`.

   * **Scope Boundary**: Keep HCA's 37-layer 12-bit `packed_bf16` projections untouched in Wave 1C; evaluate HCA 12-bit vs `cuBLASLt` / native BF16 small-M GEMV separately in Wave 2 via isolated `273 GB/s` GB10 decode microbenchmarks.

### 3.4 Wave 1D: Coexistence-Safe `22 GiB` KV Pool Cap & `16,896` Single-Pass Chunking (`scripts/tp2.sh`)

#### `DirectMesh` `896 MiB` (`448 MiB` AG + `448 MiB` P2P) Geometry Check at `M = 16,896` (`m0 = 8,448`, `H = 4,096`)

| Collective Operation at `M = 16,896` | Allocation Formula | Required Slab Bytes | Arena Limit | Headroom | 
| ----- | ----- | ----- | ----- | ----- | 
| Full-Row BF16 AllGather (`[16896, 4096]`) | `16896 * 4096 * 2 B` | `132.00 MiB` | `448.00 MiB` (`_ag_end`) | `3.39x` | 
| Full-Row FP8 + Scale AllGather (`[16896, 4096]`) | `16896 * (4096 + 32) B` | `66.52 MiB` | `448.00 MiB` (`_ag_end`) | `6.73x` | 
| Single BF16 Peer P2P (`[8448, 4096]` TX + RX + `2 KiB` L2 shift) | `2 * (8448 * 4096 * 2 B + 4 KiB)` | `132.01 MiB` | `224.00 MiB` (`_ex_bytes / 2`) | `1.70x` | 
| Grouped FP8 + Scale Peer P2P (`[8448, 4096]` TX + RX) | `2 * (8448 * 4128 B + 8 KiB)` | `66.53 MiB` | `224.00 MiB` (`_ex_bytes / 2`) | `3.37x` | 

*Note*: Do not bundle two `[8448, 4096]` BF16 tensors into a single `p2p_exchange_many_async` call (`264 MiB > 224 MiB` half-cap); either transmit quantized FP8 (`66.5 MiB`) or issue sequential single-tensor BF16 P2P exchanges (`132 MiB <= 224 MiB`).

#### Physical-UMA Coexistence Probe & Scheduler Knobs (`scripts/tp2.sh`)

Because vLLM's `--gpu-memory-utilization` measures CUDA allocations (`~82 GiB`) rather than total Linux host RSS (`~88.5 GiB` non-KV on head after Wave 1), compute `allow_kv` directly from post-defrag physical `MemAvailable` on both nodes:

```
# KV cache budget: 22.00 GiB (~3.02M tokens @ 1M ctx; subtract NVMe staging when active)
GPU_MEM_UTIL_LIMIT="${GPU_MEM_UTIL_LIMIT:-${GPU_MEM_UTIL:-0.90}}"
KV_CACHE_TARGET_BYTES="${KV_CACHE_MAX_BYTES:-23622320128}"          # 22.00 GiB
KV_OFFLOAD_STAGING_BYTES="${KV_OFFLOAD_STAGING_BYTES:-268435456}"   # 256 MiB if KV_OFFLOAD_DIR set
ERNIE_NON_KV_RSS_GIB="${ERNIE_NON_KV_RSS_GIB:-89.0}"                # Post-Wave-1 container non-KV RSS
MIN_STEADY_HEADROOM_GIB="${MIN_STEADY_HEADROOM_GIB:-8.0}"           # Target >= 8 GiB free (>= 5 GiB above 3 GiB memguard)

# Single-pass 16K prefill when idle, preserving 2048-token interleave when decodes are active
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16896}"
MAX_NUM_SCHEDULED_TOKENS="${MAX_NUM_SCHEDULED_TOKENS:-2048}"

# SparkNet v0.9.4 RoCE-only DirectMesh environment
env_args+=(
  -e "VLLM_DISABLE_PYNCCL=${VLLM_DISABLE_PYNCCL:-1}"
  -e "VLLM_SCHEDULER_UNCAP_PREFILL_ONLY_STEPS=${VLLM_SCHEDULER_UNCAP_PREFILL_ONLY_STEPS:-1}"
  -e "SPARKNET_ROCE_HCAS=${SPARKNET_ROCE_HCAS:-rocep1s0f0,roceP2p1s0f0}"
  -e "SPARKNET_ROCE_GID_INDEX=${SPARKNET_ROCE_GID_INDEX:-3}"
  -e "SPARKNET_ROCE_PROXY_CPU=${SPARKNET_ROCE_PROXY_CPU:-fast}"
  -e "SPARKNET_ROCE_MESH_WORKER_CPU=${SPARKNET_ROCE_MESH_WORKER_CPU:-fast}"
  -e "SPARKNET_ROCE_DIRECT_MESH_MB=${SPARKNET_ROCE_DIRECT_MESH_MB:-896}"
  -e "SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=${SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES:-4194304}"
  -e "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=${SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES:-2097152}"
  -e "SPARKNET_ROCE_ALLGATHER_MAX_BYTES=${SPARKNET_ROCE_ALLGATHER_MAX_BYTES:-4194304}"
  -e "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=${SPARKNET_ROCE_MAX_COLLECTIVE_BYTES:-33554432}"
  -e "SPARKNET_ROCE_HOST_WAKE=${SPARKNET_ROCE_HOST_WAKE:-0}"
  -e "SPARKNET_ROCE_IDLE_SPIN_MS=${SPARKNET_ROCE_IDLE_SPIN_MS:-25}"
  -e "SPARKNET_ROCE_PREFILL_POLL_BUSY=${SPARKNET_ROCE_PREFILL_POLL_BUSY:-1}"
  -e "SPARKNET_ROCE_TIMEOUT_MS=${SPARKNET_ROCE_TIMEOUT_MS:-60000}"
  -e "SPARKNET_MULTI_CTA=${SPARKNET_MULTI_CTA:-1}"
  -e "SPARKNET_MULTI_CTA_MIN_BYTES=${SPARKNET_MULTI_CTA_MIN_BYTES:-32769}"
  -e "SPARKNET_MULTI_CTA_GRID=${SPARKNET_MULTI_CTA_GRID:-16}"
)

```

And in the `up)` pre-launch memory probe (after `drop_caches` + `compact_memory` on both nodes):

```
eff_cap_bytes="$KV_CACHE_TARGET_BYTES"
if [ -n "${KV_OFFLOAD_DIR:-}" ] && [ "$eff_cap_bytes" -gt "$KV_OFFLOAD_STAGING_BYTES" ]; then
  eff_cap_bytes=$(( eff_cap_bytes - KV_OFFLOAD_STAGING_BYTES ))
fi

kv_decision="$(awk \
  -v avail_kb="$min_avail_kb" \
  -v non_kv_gib="$ERNIE_NON_KV_RSS_GIB" \
  -v headroom_gib="$MIN_STEADY_HEADROOM_GIB" \
  -v cap_bytes="$eff_cap_bytes" \
  'BEGIN {
    avail_b = avail_kb * 1024.0;
    allow_b = avail_b - (non_kv_gib + headroom_gib) * 1073741824.0;
    mode = (cap_bytes > 0 && allow_b >= cap_bytes) ? "cap" : "coexist";
    safe_b = (allow_b > 4294967296.0) ? int(allow_b) : 0;
    printf "%s %d %.2f %.2f %.2f", mode, safe_b, avail_b/1073741824.0, allow_b/1073741824.0, cap_bytes/1073741824.0;
  }')"
read -r kv_mode safe_coexist_bytes min_avail_gib allow_kv_gib cap_kv_gib <<<"$kv_decision"
if [ "$kv_mode" = "cap" ]; then
  serve+=(--kv-cache-memory-bytes "$eff_cap_bytes")
  echo "INFO: KV pool cap active: --kv-cache-memory-bytes ${eff_cap_bytes} (${cap_kv_gib} GiB, ~3.02M tok; min_avail=${min_avail_gib} GiB, allow_kv=${allow_kv_gib} GiB)" >&2
elif [ "$safe_coexist_bytes" -gt 0 ]; then
  serve+=(--kv-cache-memory-bytes "$safe_coexist_bytes")
  echo "INFO: Coexistence KV cap active: --kv-cache-memory-bytes ${safe_coexist_bytes} (${allow_kv_gib} GiB < ${cap_kv_gib} GiB; min_avail=${min_avail_gib} GiB)" >&2
else
  echo "ERROR: Insufficient free UMA (${min_avail_gib} GiB) for safe ERNIE-5.5 launch" >&2
  exit 1
fi

```

*Why keep `MAX_NUM_SCHEDULED_TOKENS=2048` alongside `MAX_NUM_BATCHED_TOKENS=16896` + `VLLM_SCHEDULER_UNCAP_PREFILL_ONLY_STEPS=1`*:
When no decode requests are active (`PrefillBench`), `VLLM_SCHEDULER_UNCAP_PREFILL_ONLY_STEPS=1` schedules the full **`16,896` tokens in a single pass** (`16K` in 1 pass vs 2, `32K` in 2 passes vs 4, `128K` in 8 passes vs 16). When active decodes are running (`bench_mixed_itl.py` `C4+64K`), mixed steps remain capped at `2,048` tokens (`stall=0.5s, steps=3`) so active decode ITL p95 stays at `~600 ms` instead of stalling `3+ seconds` behind a 16K prefill chunk.

## 4. Verification & Promotion Runbook

1. **Zero-Spill & ABI Gate (Build Time)**:

   * Confirm `sparknet v0.9.4 RoCE proxy ABI: 10` and `verify_zero_spills` (`STACK=0, LOCAL=0` on all `ernie55_sm121_ops.so` kernels) during `./scripts/build.sh spark-head --sync-to spark-worker`.

2. **Clean Reboot & UMA Headroom Audit**:

   * Reboot both nodes, run `./scripts/tp2.sh up`, and check `./scripts/tp2.sh status`:

     * Verify KV cache pool logs `~3.00M - 3.05M` tokens (`22.00 GiB`).

     * Verify `/dev/zero` NCCL mappings are gone (`0 B`) and head idle `MemAvailable >= 10.0 GiB` (`memguard=active`, `0` trips).

3. **3-Stage Quality Gate (Wave 0 Anchors)**:

   * `python3 tools/quality_gate.py fidelity --url http://127.0.0.1:8100 --compare-tokens artifacts/ernie55_ref_l42full_nll.json` -> verify **`short` AND `long_32k` (`~30K` tok, > `16,896` 2-chunk boundary)** pass with `non_finite == 0` and `|dNLL_overall| <= 0.0005`.

   * `python3 tools/quality_gate.py --tf-compare artifacts/ernie55_ref_tf.json --url http://127.0.0.1:8100 --out artifacts/wave1_tf.json` -> verify `KL p50 == 0.00000`, `Mean TVD <= 0.005`, `Mean Top-1 Regret <= 0.0005`.

   * `python3 tools/verify_c4_m64.py` -> verify `max_dlp == 0.000000`.

4. **Performance & Mixed-Load Regression Suite (Unlocked `3,003 MHz`, Thermal-Gated `GPU <= 60C, CPU <= 70C`)**:

   * `python3 tools/bench_sparkdash_protocol.py --url http://127.0.0.1:8100 --mode all --min-decode-samples 10 --markdown --out artifacts/wave1_sparkdash.json`

   * `python3 tools/bench_mixed_itl.py --url http://127.0.0.1:8100` (`C4+64K` ITL p95 parity check + steady `MemAvailable >= 7.5 GiB` during 16K/128K prefills).

   * Record commit, measured numbers, and UMA footprint in `docs/sessions/2026-12-23-wave0-wave1-directmesh-kv22g.md` before starting **Wave 2 (`SafePrefixTopP` + `DSpark` BF16 rescoring + `CG128` `M <= 128` graphs)**.