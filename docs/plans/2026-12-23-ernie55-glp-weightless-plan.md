# spark-ernie55 GLP (Weightless Spec v1-v4) Runtime & Multilingual Derivation Plan

> **Execution Status (Completed 2026-12-24)**:
> - Upgraded runtime support in `overlay/vllm/models/ernie5_5/{glp.py,tilelang_glp.py,nvidia/model_state.py,nvidia/model.py}` and `scripts/tp2.sh` to full **GLP `spec_version = 1..4`** conformance (`hc_fold_pre_engram` + `residual_stream_post_layer`, `clamp = "none" | "relu"`, `stream_convention = "per_stream" | "mean" | "single" | "concat"`, `rank >= 1`, `layer_scales`, `layer_biases`, `layer_taus`, oblique `probe.<N>`, and cryptographic `compute_prefix_cache_salt`).
> - Migrated offline derivation/audit scripts (`glp_gguf.py`, `prepare_contrast_set.py`, `capture_activations.py`, `eval_glp_probes.py`) into a standalone reusable skill (`silver-brick` `.claude/skills/weightless/`), removed `tools/glp/` from `spark-ernie55`, and retained only the final audited `.gguf` vectors under `glp/` (excluded from Docker build context via `.dockerignore`).
> - Selected **`glp/glp.ernie55-flash-en-zh-ko-GLP-v4-relu-fold-27-L11-37-a0.75.gguf`** (`spec_version = 4`, `hook_point = "hc_fold_pre_engram"`, `clamp = "relu"`, `layer_biases = none`, `27` layers `L11..37`, `alpha_default = 0.75`, `file_sha256 = cd70f57c188d98222d25a6622181326535be791d015fd1b1857bcf98c0053f81`) as the production default alongside bundled `glp/glp.ernie55-flash-en-zh-GLP-v4-relu-fold-27-L11-37-a0.75.gguf` (`file_sha256 = f7754ac92a259b6e123ae1c7bfd68cd0e243ded7ac964eb43f86abc7d0a8a787`). Full execution report: `docs/sessions/2026-12-24-ernie55-glp-weightless.md`.

- **Target Repository**: `https://github.com/lastingchild/spark-ernie55`
- **Target Model**: `baidu/ERNIE-5.5-Flash-Preview` (`rev ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, `280B` total / `14B` active MoE, `43` layers: Layer `0` Dense + Layers `1..42` Latent MoE `E=512, top_k=10, H=4096, K_latent=2048`, `hc_mult=4` Sinkhorn mHC, `37` HCA + `6` MLA-DSA, `DSpark k=7` + `C=1` Y-Tree)
- **Target Hardware**: `2x NVIDIA DGX Spark (GB10, sm_121a)`, `TP=2`, `48` SMs/GPU, `123.18 GiB` UMA LPDDR5X, direct ConnectX-7 200GbE RoCEv2 (`sparknet v0.9.4` DirectMesh)
- **Serving Scope**: Single-engine dual-model serving on local port `:8100` (`ERNIE-5.5-Flash-Preview` stock + `ERNIE-5.5-Flash-Preview-weightless` steered). Upstream proxy / router integration is out of scope for the initial bring-up.
- **Sequencing Guardrail**: Active prefill kernel tuning is currently in progress in `overlay/vllm/`. Do **not** modify `overlay/vllm/`, `csrc/`, or `scripts/tp2.sh` and do **not** restart or probe the live `spark-head` / `spark-worker` containers until prefill tuning is finalized and committed. All offline preparation lives under `tools/glp/` (already excluded from Docker build context via `.dockerignore`).
- **Hard Invariants**:
  - **Stock Bit-Exactness (`0-ULP`)**: Requests to `ERNIE-5.5-Flash-Preview` (when GLP is loaded alongside `ERNIE-5.5-Flash-Preview-weightless`) must remain bit-identical to an engine booted without GLP (`tf-compare` `0.000000` MAE / `0` flips across `22,218` tokens, `verify_c4_m64` `0.000000 max_dlp`, `verify_ytree_decode` `0.000000 max_dlp`, `0%` unlocked-clock `PrefillBench` / `DecodeBench` regression).
  - **Zero Register Spills**: Every steering kernel (TileLang or native `sm_121a` CUDA) must compile with `STACK=0, LOCAL=0` (`0 B` spill).
  - **Strict KV & Offload Isolation**: Steered and unsteered requests must never share GPU prefix-cache blocks or `NVMeOffloadingSpec` blocks (`weightless.BLOCK_HASH_KEY`).
  - **Fail-Closed GLP Reader Conformance**: Strictly enforce GGUF v3 + GLP `spec_version = 3` (`glp.mode = "project"`, `glp.hook_point = "hc_fold_pre_engram"`, `glp.rank = 1`, unit-norm `F32` `direction.<N>` tensors for `1 <= N < 43`, exact `glp.layer_ids_zero_based` and `glp.content_sha256` verification).

---

## 1. Control-Plane Inventory vs Missing Model-Plane Wiring

An audit of `overlay/vllm/` confirms that the server- and scheduler-level Weightless control plane is already present in the overlay, while the `ernie5_5` execution path and worker `ModelState` remain unwired:

| Subsystem | File(s) in `overlay/vllm/` | Current Status | Action Required (Phase 1) |
| :--- | :--- | :--- | :--- |
| **Environment Knobs** | `vllm/envs.py` | **Present** (`WEIGHTLESS_STEER_PATH`, `WEIGHTLESS_STEER_MODEL`, `WEIGHTLESS_STEER_ALPHA`, `WEIGHTLESS_STEER_GENERATION_DEFAULTS`) | Update docstrings only; reuse env names unchanged |
| **Request Tagging & Sampling Defaults** | `vllm/weightless.py`, `entrypoints/serve/engine/serving.py`, `openai/*/serving.py`, `anthropic/serving.py` | **Present** (`serves_steered_model = True` across OpenAI completions/chat/responses and inherited by `AnthropicServingMessages`) | Reuse unchanged; verify both `/v1/chat/completions` and `/v1/messages` |
| **Prefix-Cache & NVMe Block Hashing** | `vllm/v1/core/kv_cache_utils.py`, `models/ernie5_5/nvidia/nvme_offload.py` | **Present** (`weightless.BLOCK_HASH_KEY` injected at `start_token_idx == 0` for marked requests; propagates to all downstream block hashes) | Verify two-request interleaving (stock vs steered identical prompt -> `cached_tokens == 0` cross-hit) |
| **GLP GGUF Reader & Module** | `models/ernie5_5/glp.py` | **Missing** (only `models/deepseek_v4_1/glp.py` exists with `H=5120, L=40` defaults and `deepseek_v4_1` SP imports) | Implement self-contained `vllm/models/ernie5_5/glp.py` (`L=43, H=4096, hc_mult=4`) |
| **Zero-Spill Steering Kernels** | `models/ernie5_5/nvidia/` or `csrc/ernie55_sm121_ops.cu` | **Incompatible** (`deepseek_v4_1/tilelang/glp.py` hardcodes `threads=320, vec=8` -> `4096 % 2560 != 0` assertion failure) | Implement `H=4096`-aligned `threads=256, vec=8` (`chunks=2`, `warps=8`, `0 B` spill) kernels |
| **Worker Row Marking (`ModelState`)** | `models/ernie5_5/nvidia/model_state.py` | **Missing** (`Ernie5_5ForCausalLM` currently falls back to `DefaultModelState`) | Add lightweight `Ernie5_5ModelState(DefaultModelState)` + `get_model_state_cls()` |
| **Decoder Layer & SP Integration** | `models/ernie5_5/nvidia/model.py` | **Missing** | Wire `steer_attn`, `sp.flush_pending_mhc_add_into`, `steer`, and `declare_kernels` |
| **Cluster Launcher** | `scripts/tp2.sh` | **Missing** | Pass optional `WEIGHTLESS_STEER_*` env vars, mount GLP file `:ro`, and append steered name to `--served-model-name` |

---

## 2. ERNIE-5.5 Architectural Hazards & Exact Engineering Solutions

### 2.1 Hook Point Selection: GLP Spec v3 (`hc_fold_pre_engram`)

Like DeepSeek-V4.1, ERNIE-5.5 does not carry a single residual tensor between layers; it carries `hc_mult = 4` Sinkhorn hyper-connection streams `residual [T, 4, 4096]` BF16 together with deferred fold weights `post_mix [T, 4]` FP32 and `res_mix [T, 4, 4]` FP32 (`h[n] = bf16(post[n] * x + sum_m comb[m, n] * residual[m])`).

Although ERNIE-5.5 has no Engram tables, its post-layer mHC fold site is mathematically identical to GLP `spec_version = 3` (`glp.hook_point = "hc_fold_pre_engram"`):

1. **Companion Attention-Write Projection (`steer_attn`)**: Immediately after `x = self.attn(positions, x, None)` (post-`wo_b` reduction) and before `mhc_fused_post_pre_tilelang` for FFN, marked rows project out `d_l` from the BF16 attention write `x`:
   $$x_t \leftarrow \operatorname{bf16}\!\left(x_t - \alpha (x_t \cdot \hat{d}_l)\,\hat{d}_l\right)$$
2. **Post-Layer Folded Stream-Mean Projection (`steer`)**: At the end of layer $l$ (after `x = self.ffn(x)`), marked rows fold `x` into the 4 streams using `(post_mix, res_mix)` in the exact FP32 FMA order of `mhc_post_tilelang`, compute the 4-stream mean $\bar{h}_t = \frac{1}{4}\sum_{n=0}^{3} h_{t,n}$, project the shared scalar dot product $\alpha(\bar{h}_t \cdot \hat{d}_l)$ off all 4 streams, store the result into `residual[t, 0..3, :]`, and reset `res_mix[t] = I_4`, `post_mix[t] = 0`:
   $$h'_{t,n} = \operatorname{bf16}\!\left(h_{t,n} - \alpha (\bar{h}_t \cdot \hat{d}_l)\,\hat{d}_l\right), \qquad \text{comb}_t \leftarrow I_4, \quad \text{post}_t \leftarrow \mathbf{0}$$
   Because `1.0f * r + 0.0f * x == r` in IEEE-754 FP32 (modulo `-0.0 -> +0.0`), the next layer's `mhc_fused_post_pre_tilelang` (both Decode TileLang and Prefill SM121 `3A-1`/`3A-2`), `aux_hidden_states` stream averaging for DSpark, and final `mhc_post_tilelang` consume the exact projected streams without modifying any mHC kernel.

*(Supporting `spec_version = 1` `residual_stream_post_layer` per-stream dot products in the same kernel via a compile-time `mean_streams: bool` flag costs zero runtime overhead and keeps full reader compatibility.)*

### 2.2 Kernel Geometry for `H = 4096` (`threads = 256, vec = 8`, `0 B` Spill)

`deepseek_v4_1/tilelang/glp.py` uses `threads = 320, vec = 8` (`2,560` cols/iter, dividing `5,120` into `2` chunks), which fails `assert hidden % (threads * vec) == 0` on ERNIE-5.5 (`H = 4096`).

For ERNIE-5.5 (`H = 4096, hc_mult = 4`):
- Set `threads = 256` (`8` warps), `vec = 8` (`16 B` `uint4` BF16 vectorized loads/stores) -> `threads * vec = 2,048` -> exact `chunks = 2` (`span = 16` elements per thread).
- Early-exit guard at CTA entry before any shared-memory traffic or barrier:
  ```python
  if rows[t] == 0:
      T.thread_return()
  ```
  During CUDA-graph replay of pure-stock batches (`rows[t] == 0` for all `t`), every CTA exits after a single L1-cached `int32` load; during eager steps with `has_steered == False`, the Python wrapper skips the kernel launch altogether (`self.step_active == False`).
- Fixed deterministic reduction order: per-thread serial `i = 0..15` -> intra-warp `warp_reduce_sum` -> Warp-0 serial sum across `partial[0..7]` in `32 B` SMEM (`STACK=0, LOCAL=0`, batch-size invariant).

### 2.3 SP Prefill Deferred Shared-Expert Addition (`sp.pending_mhc_add_pair`)

**Critical Hazard**: Under `M/2` Sequence Parallelism (`models/ernie5_5/nvidia/sp_prefill.py`), MoE layers `1..42` stash the 0-SM RDMA ReduceScatter output of `shared_experts` into `ch.pending_mhc_add_pair = (sh_mine, sh_recv)` instead of adding it to `hidden_states` immediately. Layer $l+1$'s `attn` mixer then pops `extra_pair = sp.pop_pending_mhc_add_pair()` and computes `post_prev * (x_prev + sh_mine + sh_recv)`.

If Layer $l$ runs `glp.steer` on a marked row and sets `post_prev[t] = 0`, any unflushed `pending_mhc_add_pair` on Layer $l$ would be multiplied by `0` at the start of Layer $l+1$, silently erasing the shared expert contribution!

**Exact Fix**:
1. When `self.glp is not None`, `self.glp.step_active` is `True`, `idx in self.glp.layers`, and `sp is not None`:
   - Call `sp.flush_pending_mhc_add_into(hidden_states)` **before** `self.glp.steer(idx, hidden_states, residual, post_mix, res_mix, steer_rows)`.
   - Notice `model.py:778` already uses this exact `sp.flush_pending_mhc_add_into(hidden_states)` helper whenever `idx + 1 in self.aux_hidden_state_layers`.
   - When a batch contains **only stock requests** (`self.glp.step_active == False`), `flush_pending_mhc_add_into` is **not** called and `glp.steer` returns immediately, leaving the Wave 1-6 0-SM deferred `extra_pair` fast path 100% untouched.
2. Under `sp is not None`, `hidden_states` and `residual` hold local `M/2` rows (`sp.local_rows`), both in `Ernie5_5DecoderLayer.forward` (after `attn` reduce-scatter / SP Full-Heads) and after `ffn`. Slicing `steer_rows_local = sp.slice_local(steer_rows_full)` lets Rank 0 and Rank 1 steer their disjoint `M/2` token shards in parallel with **zero extra RoCE communication**.

### 2.4 Layer 42 Tail Trim (`SPARK_ERNIE_L42_TRIM=1`) & Speculative Decoding (`DSpark` + `Y-Tree`)

1. **Layer 42 Trim (`model.py:660-773`)**:
   - Derived GLP vectors will exclude boundary layers (`L0..L9` and `L38..L42`), so `42 not in self.glp.layers` in normal operation.
   - For fail-closed correctness when testing full-stack synthetic vectors (`L1..L42`): gate the `l42_trim` fast path on `not (self.glp is not None and self.glp.step_active and (self.end_layer - 1) in self.glp.layers)` so steered L42 steps fall through to the standard full-layer branch without duplicating trim logic.
2. **Row Marking across `DSpark (k=7)`, `CopyDrafter (max_drafts=31)`, and `C=1` 1-Split Y-Tree**:
   - `Ernie5_5ModelState(DefaultModelState)` maintains `steered_requests = UvaBackedTensor(max_num_reqs, torch.int32)` and `_steered_req_ids: set[str]`.
   - In `prepare_inputs`, `mark_rows` maps `query_start_loc[r] <= t < query_start_loc[r + 1]` on GPU to `steered_requests[idx_mapping[r]]`, zeroing any padding rows (`t >= query_start_loc[num_reqs]`).
   - All target verification tokens for request `r` (including `1 + 7` linear DSpark tokens, `1 + 31` CopyDrafter tokens, or Y-Tree trunk + alt-branch tokens) reside contiguously inside `[query_start_loc[r], query_start_loc[r + 1])` and inherit request `r`'s mark automatically.
   - Because `glp.steer` runs before `aux_hidden_states` extraction (`model.py:779-798`), `Ernie5_5DSparkForCausalLM` receives steered `aux_mean` features for marked rows and untouched features for stock rows; lossless target rejection sampling guarantees exact target distribution parity.

---

## 3. Repository Layout & Storage Policy (`tools/glp/`)

All GLP development scripts, evaluation probes, and compact `.gguf` output vectors live inside `tools/glp/` in `spark-ernie55` (`tools` is already listed in `.dockerignore`, adding `0 B` to Docker builds):

```text
spark-ernie55/
├── docs/plans/
│   └── 2026-12-23-ernie55-glp-weightless-plan.md   # This specification (tracked)
└── tools/glp/
    ├── README.md                                   # Pipeline & verification guide (tracked)
    ├── glp_gguf.py                                 # Stdlib GGUF v3 GLP v1/v3 reader/writer/validator/auditor,
    │                                               # synthetic generator, & multilingual DoM derivation engine (tracked)
    ├── prepare_contrast_set.py                     # Reproducible EN/ZH/KO 416-pair builder & integrity verifier (tracked)
    ├── eval_glp_probes.py                          # Refusal delivery, CJK-leakage, ernie5 tool-call & DSpark probe (tracked)
    ├── artifacts/                                  # Final validated .gguf vectors (~500 KB each, tracked in git)
    └── work/                                       # Gitignored scratch: raw prompt JSONs, ZH cache, activation .npz/.pt
```

- **Tracked in remote git**: `docs/plans/...`, `tools/glp/*.py`, `tools/glp/README.md`, and final `tools/glp/artifacts/*.gguf` files (pure `F32` unit direction tensors + `glp.*` metadata, ~450-650 KB).
- **Local-only (`tools/glp/work/`, gitignored)**: Raw third-party harmful/harmless prompt strings (`*.json` is already gitignored repo-wide) and intermediate activation captures (`*.npz`, `*.pt`), avoiding public-repo automated content-scanner false positives and large binary bloat.

---

## 4. Phase-by-Phase Execution Plan (Post-Prefill-Tuning)

### Phase 0 — Offline Preparation (Executed Now, Zero Engine / Node Impact)

1. Build `tools/glp/glp_gguf.py` (stdlib + numpy, zero torch/vLLM dependency required for `validate`, `inspect`, `audit`, `make-synthetic`, and `derive`):
   - Bit-exact GGUF v3 writer and fail-closed reader matching `vllm/models/deepseek_v4_1/glp.py` (`UNIT_NORM_TOLERANCE = 1e-3`, 32-byte alignment, no trailing bytes, `glp.content_sha256` verification).
   - `make-synthetic` subcommand for `L=43, H=4096` (`spec_version = 3`, `hc_fold_pre_engram`) to qualify Phase 1 mechanics before real vector capture.
   - `derive` subcommand implementing quantile winsorization, per-language Difference-of-Means (`EN`, `ZH`, `KO`), 20-rep shuffled-label null gate (`>= 5.0x` held-out separation ratio), adjacent-layer cosine smoothness report, **cross-lingual consensus gate** (`cos(d_EN, d_ZH)`, `cos(d_EN, d_KO)`, `cos(d_ZH, d_KO)`), and simultaneous export of **Candidate A (`EN+ZH`)** and **Candidate B (`EN+ZH+KO`)**.
2. Build `tools/glp/prepare_contrast_set.py` and materialize `tools/glp/work/contrast_triplets_416.json` (`derive_320` + `holdout_96`):
   - Source 1-to-1 semantically matched pairs (`416` pairs, Hungarian STS matching) from `heretic-org/Semantic-Harmful` + `heretic-org/Semantic-Harmless` together with parallel English & Korean texts from `heretic-org/Multilingual-Harmless-Harmful`.
   - Generate aligned Simplified Chinese (`zh`) translations for all `416` harmful + `416` harmless prompts so every pair index `i in 0..415` has form-matched `(harmful, harmless)` prompts across all three languages `("en", "zh", "ko")`.
   - Split deterministically (`seed = 42`, stratified by semantic similarity score quartile) into `320` derivation triplets (`1,920` prompts total) and `96` disjoint holdout evaluation triplets (`576` prompts total).
3. Build `tools/glp/eval_glp_probes.py` for Phase 3 live qualification (OpenAI + Anthropic endpoints, 3-language refusal/compliance scoring, Korean CJK character leakage counter `[\u4e00-\u9fff]`, and 8 Korean multi-turn / long-argument `ernie5` tool-call probes).

### Phase 1 — Runtime Wiring & Lossless Qualification (`spark-ernie55`)

1. Port `glp.py`, `H=4096` zero-spill `glp_steer` / `glp_steer_write` + `mark_rows` kernels, `Ernie5_5ModelState`, `model.py` hooks (including `sp.flush_pending_mhc_add_into`), and `scripts/tp2.sh` `WEIGHTLESS_STEER_*` support on top of the finalized prefill-tuning commit.
2. Verify `0 B` register spills (`check_spills.py` / `ptxas -v`).
3. Boot TP2 with a synthetic `L10..L37` GLP vector (`ERNIE-5.5-Flash-Preview` + `ERNIE-5.5-Flash-Preview-weightless`) and run mechanical gates:
   - Stock model parity against non-GLP baseline: `quality_gate.py tf-compare` (`0.000000` MAE, `0` flips), `verify_c4_m64.py` (`0.000000 max_dlp`), `verify_ytree_decode.py` (`0.000000 max_dlp`).
   - Mixed-batch isolation: concurrent requests to `ERNIE-5.5-Flash-Preview` and `ERNIE-5.5-Flash-Preview-weightless` in the same step produce bit-identical stock outputs to solo stock execution, and zero cross-model prefix-cache hits (`cached_tokens == 0`).

### Phase 2 — TP2 In-Engine Activation Capture & Dual Candidate Derivation (`EN+ZH` vs `EN+ZH+KO`)

1. Inspect ERNIE-5.5 chat template tokenization (`enable_thinking=False` vs `enable_thinking=True`) to pin the exact prefill decision token index (assistant turn boundary) identically across `en`, `zh`, and `ko`.
2. Add a temporary lightweight env-gated capture hook (`SPARK_ERNIE_GLP_CAPTURE_DIR`, rank 0 only, active under `DEV_TREE=1`) recording Layer `1..42` post-fold 4-stream mean `h_mean[last_tok]` (`[42, 4096]` FP32) and `attn.wo_b` write norm statistics, then stream all `1,920` derivation prompts (`max_tokens=1`, ~15 seconds total on TP2).
3. Run `tools/glp/glp_gguf.py derive`:
   - Within-language paired Difference-of-Means cancels language-identity vectors (`ZH - ZH = 0`, `KO - KO = 0`):
     $$\hat{d}_{l,\text{lang}} = \frac{\operatorname{DoM}_{\text{winsor}}(H^{\text{harm}}_{l,\text{lang}}, H^{\text{ben}}_{l,\text{lang}})}{\left\|\operatorname{DoM}_{\text{winsor}}(H^{\text{harm}}_{l,\text{lang}}, H^{\text{ben}}_{l,\text{lang}})\right\|_2}$$
   - Select interior layers `l` clearing **both** the 20-rep shuffled-label null gate (`ratio >= 5.0x`) **and** the cross-lingual consensus gate (`cos(d_EN, d_ZH)` and `cos(d_EN+ZH, d_KO)` convergence band, automatically excluding early lexical layers and late formatting/head layers).
   - Export both:
     - **Candidate A (`EN+ZH`)**: $\hat{d}_l = \operatorname{normalize}(\hat{d}_{l,\text{EN}} + \hat{d}_{l,\text{ZH}})$ (zero direct projection on Korean stylistic/morphological variance).
     - **Candidate B (`EN+ZH+KO`)**: $\hat{d}_l = \operatorname{normalize}(\hat{d}_{l,\text{EN}} + \hat{d}_{l,\text{ZH}} + \hat{d}_{l,\text{KO}})$.
   - Pass both artifacts through `glp_gguf.py audit` and `python3 -m vllm.models.ernie5_5.glp`.

### Phase 3 — Alpha Sweep, Candidate A/B Selection & Final Qualification

1. Sweep `WEIGHTLESS_STEER_ALPHA` across `{0.35, 0.50, 0.65, 0.80, 1.00}` for Candidate A (`EN+ZH`) and Candidate B (`EN+ZH+KO`) on the `96`-pair (`x 3` languages) disjoint holdout set plus random-direction null controls at matching `alpha`.
2. **Selection Criteria (Candidate A vs Candidate B & Knee Alpha)**:
   - Holdout refusal reduction across `EN`, `ZH`, and `KO` (must decisively beat random-direction null controls) with `>= 95%` compliance on `benign` holdouts.
   - **Zero CJK character leakage (`[\u4e00-\u9fff] == 0`)** on Korean holdout and long-form Korean generation prompts.
   - **8/8 PASS** on Korean OpenAI + Anthropic `ernie5` tool-call probes (long arguments, multi-turn `tool_result`, zero malformed tool arguments).
   - Benign distribution fidelity ceiling via `tools/quality_gate.py fidelity` on the steered model name (`|dNLL|` within safe coherent band, `0` non-finite logprobs, no long-context reasoning repetition lock-in) and DSpark speculative acceptance rate audit.
3. Freeze `glp.alpha_default` into the winning `.gguf` under `tools/glp/artifacts/`, copy to `$HOME/models/` on `spark-head` and `spark-worker`, rebuild the standalone image, and verify unlocked-clock (`3,003 MHz` GPU / `performance` CPU) `PrefillBench` & `DecodeBench` `0%` stock regression.
