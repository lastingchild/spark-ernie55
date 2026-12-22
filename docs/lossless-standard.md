# Lossless Serving Standard (`PROFILE=lossless`)

`spark-ernie55` targets **`dNLL = 0.0000`** relative to the unmodified `baidu/ERNIE-5.5-Flash-Preview` serving baseline and **`0.000000 max_dlp`** batch invariance across `M <= 64` (`C=1..4`). Every optimization enabled by default under `PROFILE=lossless` must satisfy the contract below.

## 1. Weight, Activation, KV Cache, and Memory Contract

| Component | Official Checkpoint (`baidu/ERNIE-5.5-Flash-Preview`) | `PROFILE=lossless` (Default) | `PROFILE=fast` (Opt-In) |
| --- | --- | --- | --- |
| Dense trunk (`L0` dense MLP, `37 HCA`, `6 MQA-DSA`, `mHC` 4-stream, `shared_experts`, latent `fc1`/`fc2`) | `FP8` (`E4M3` block-128) + `BF16` norms/mHC/gates | **Unmodified `FP8` + `BF16`** (`SPARK_ERNIE_BATCH_INVARIANT_VERIFY=1` across `M <= 64`) | Relaxed non-invariant cuBLAS/TileLang dispatch + aggressive prefill overlap |
| MoE router (`[1024, 4096]` dual-sigmoid + `top-10` of `512` experts) | `BF16` weights -> `FP32` logits | **Unmodified `BF16 -> FP32`** (`bf16_gemm_decode` for `M <= 64`, `cuBLAS` for `M > 64`, 0-spill SM121 fused `split_sigmoid_sum + topk10_routing`, duplicate 12-bit `_packed_gate` retired saving `~285 MiB/node`) | Native `cuBLAS` `BF16 -> FP32` for all `M` + 0-spill SM121 fused router |
| Routed MoE experts (`42` layers, `512` experts, `top-10`) | `MXFP4` (`E2M1` + `UE8M0`) | **Unmodified `MXFP4`** (TileLang block-scaled `mma.sync.aligned.m16n8k64.block_scale`) | Unmodified `MXFP4` |
| Target `lm_head` (`201,216` vocab) | `BF16` (`TP=2` sharded `[100608, 4096]`) | **Untouched `BF16`** | Untouched `BF16` |
| KV cache (`37 HCA` SWA+C128 + `6 MQA-DSA` MLA+Indexer) | `FP8` (`7,814 B/token/node`) | **`KV_CACHE_MAX_BYTES = 22.00 GiB` (`23,622,320,128 B`, `~3.02M` tokens at `1M` max context)** | Same (`22.00 GiB`, `~3.02M` tokens) |
| `DSpark` `k=7` 3-layer drafter + 1-Split Dynamic Y-Tree | Draft-only (target-verified) | Every emitted token is **target-verified** (`SPARK_ERNIE_TREE_VERIFY=1` at `C=1`; `verify_ytree_decode.py` `0.000000 max_dlp` at `T=0`, Gumbel-Max exactness at `T>0`) | Same |

## 2. Three-Stage Quantitative Acceptance Gates

### Stage 1: Teacher-Forced Prompt NLL & Token-Wise `|dNLL|` (`tools/quality_gate.py fidelity`)

Prompt NLL is **independent of DSpark speculative decoding and greedy trajectory flips**: it executes a teacher-forced prefill pass (`/v1/completions`, `echo=true`, `logprobs=1`, `skip_tokens=32`) over the frozen 47-chunk `fidelity_corpus.json` (`52,384` scored tokens: `46` short chunks + `1` `32K` long chunk).

Frozen reference anchors live in [`docs/nll_reference.json`](nll_reference.json). Record the initial cluster anchor once on the unmodified baseline server via:

```bash
python3 tools/quality_gate.py fidelity \
  --url http://127.0.0.1:8100 \
  --record-reference vanilla_vllm_fp8_kv \
  --save-tokens /tmp/ernie_base_nll.json
```

Acceptance thresholds against `vanilla_vllm_fp8_kv`:
- **`PROFILE=lossless` (Default)**:
  - `|dNLL_overall| <= 0.0005` (`0.0000` at 4 decimal places)
  - Token-wise cancellation-free `|dNLL| MAE <= 0.0010`, `p99 <= 0.0050`
  - `non_finite == 0`, repeatability `max_rep_chunk_diff <= 1e-6`, `long_32k` `Q4 - Q1` quartile drift `<= 0.0005`
- **`PROFILE=fast` (Opt-In)**:
  - `dNLL_overall <= +0.0150` (SparkModelBench full-credit boundary), `non_finite == 0`

### Stage 2: Truncation-Free Teacher-Forced Distribution Audit (`tools/quality_gate.py tf-collect` / `tf-compare`)

Eliminates greedy trajectory divergence by evaluating top-20 logprob distributions across 100% of shared teacher-forced token positions:
- **`PROFILE=lossless`**: `TVD mean <= 0.15%` (`0.0015`), `Bounded KLD p50 = 0.000000`, `Top-1 Mean Regret <= 0.02%p` (`0.0002`).
- **`PROFILE=fast`**: `TVD mean <= 1.50%` (`0.0150`), `Bounded KLD mean <= 0.0080`, `Top-1 Mean Regret <= 0.25%p` (`0.0025`).

### Stage 3: Greedy Rollout, Batch Invariance & Y-Tree Exactness

1. `tools/quality_gate.py --compare`: `KL p50 = 0.00000`, `loops = 0/10`.
2. `tools/verify_c4_m64.py`: `OVERALL_M64_C4_PASS=True` (`worst_max_dlp = 0.000000` across `C=1..4`, `seq > 128`).
3. `tools/verify_ytree_decode.py`: Gate 1 (`T=0.0`, `0.000000 max_dlp`), Gate 2 (`T=0.6` Gumbel-Max exactness), Gate 3 (JSON Schema FSM compatibility).

## 3. Native SM121 Kernel Zero-Spill Gate

Every compiled SM121 kernel in `/opt/spark-ernie55/native/ernie55_sm121_ops.so` must pass **`STACK=0, LOCAL=0`** (`python3 csrc/build_ops.py --check-only`). Any kernel with `STACK > 0` or `LOCAL > 0` fails the Docker build immediately.
