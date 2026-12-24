# 2026-12-24 - Full GLP (`weightle.ss` Spec v1-v4) Dual-Model Runtime, Multilingual (`EN`/`ZH`/`KO`) Half-Space ReLU Derivation, Zero-Shot `JA` Transfer, and Korean Tax Durability Qualification

## Summary

Implemented, verified (`0-ULP` lossless Stock parity with GLP loaded, `0 B` TileLang cubin register spills on `sm_121a`, cryptographic KV prefix-cache salt isolation), and deployed **GLP (`weightle.ss` / GGUF Layer Projection `spec_version = 1..4`) dual-model activation steering** on `TP=2` (`2x DGX Spark GB10`, `spark-ernie55:8f3312602`, `1M` context, `19.00 GiB` KV pool), serving unsteered **`ERNIE-5.5-Flash-Preview`** and steered **`ERNIE-5.5-Flash-Preview-weightless`** simultaneously on `:8100`.

Across an 8-run ablation sweep over projection operator (`v3` linear vs `v4` ReLU zero-bias vs `v4` ReLU `benign_mean` bias), hook site (`hc_fold_pre_engram` vs `residual_stream_post_layer`), layer span (`L11..37` vs `L11..33`), steering dose (`alpha = 1.00 -> 0.80 -> 0.75 -> 0.65`), and language centroid (`EN+ZH` vs `EN+ZH+KO`), selected **Run 7 (`glp/glp.ernie55-flash-en-zh-ko-GLP-v4-relu-fold-27-L11-37-a0.75.gguf`, `spec_version = 4`, `hook_point = "hc_fold_pre_engram"`, `stream_convention = "mean"`, `clamp = "relu"`, `layer_biases = none`, `27` layers `L11..37`, `alpha_default = 0.75`)** as the production default alongside bundled **`glp/glp.ernie55-flash-en-zh-GLP-v4-relu-fold-27-L11-37-a0.75.gguf`**.

---

## 1. Runtime Implementation (`overlay/vllm/models/ernie5_5/` & `scripts/tp2.sh`)

1. **Fail-Closed GLP `spec_version = 1..4` Reader & Module (`overlay/vllm/models/ernie5_5/glp.py`)**:
   - Supports `hook_point in {"residual_stream_post_layer", "hc_fold_pre_engram"}`, `stream_convention in {"per_stream", "mean", "single", "concat"}`, `clamp in {"none", "relu"}`, `rank >= 1`, `dir_scales`, `layer_scales`, `layer_biases`, `clamp_tau`, `layer_taus`, biorthogonal oblique `probe.<N>`, `direction.0` (only under `v4` + `residual_stream_post_layer`), unit-norm & `glp.content_sha256` checks, and `compute_prefix_cache_salt` hashing `(file_sha256, alpha, layers, steer_attn)` into the steered model's KV block hashes.
   - Includes an opt-in `SPARK_ERNIE_GLP_CAPTURE_DIR` rank-0 mmap capture hook for deterministic `--enforce-eager` activation extraction.
2. **Zero-Spill `H = 4096` SM121 TileLang Kernels (`overlay/vllm/models/ernie5_5/tilelang_glp.py`)**:
   - Re-tiled from DeepSeek-V4.1's `H = 5120` (`threads = 320`) to ERNIE-5.5's `H = 4096` (`threads = 256`, `vec = 8`, `8` warps, `chunks = 2`, `span = 16`), reshaping ERNIE's 3-D `post_mix [T, 4, 1]` and `res_mix [T, 4, 4]` views cleanly in place and skipping unmarked (`rows[t] == 0`) rows at CTA entry.
   - Audited on `sm_121a` (`cuobjdump --dump-resource-usage`):
     - `glp_steer_kernel` (`clamp_relu = True`): `REG = 147, STACK = 0, SHARED = 1024, LOCAL = 0` (`0 B` spill).
     - `glp_steer_write_kernel`: `REG = 38, STACK = 0, SHARED = 1024, LOCAL = 0` (`0 B` spill).
3. **SP Prefill & Compact CUDA-Graph Integration (`overlay/vllm/models/ernie5_5/nvidia/{model.py,model_state.py}`)**:
   - Calls `sp.flush_pending_mhc_add_into(hidden_states)` before `self.glp.steer(...)` under `M/2` Sequence Parallelism **only** when `self.glp.should_steer_now()` is true, preventing `post_mix[t] = 0` from zeroing deferred 0-SM RDMA `shared_experts` outputs while adding `0%` overhead to unsteered steps.
   - `Ernie5_5ModelState(DefaultModelState)` marks steered request token ranges on GPU via `UvaBackedTensor` without overriding `prepare_attn`, preserving all `35` compact FULL CUDA decode graphs.
4. **Repository Boundary**:
   - Offline derivation and probe drivers were extracted into a standalone reusable skill (`silver-brick` `.claude/skills/weightless/`), removing `tools/glp/` from `spark-ernie55` and leaving only the runtime overlay plus the two audited `~446 KB` `.gguf` vectors in `glp/` (excluded from Docker build context via `.dockerignore`).

---

## 2. Multilingual Activation Capture & 8-Run Ablation Sweep

Captured `1,920` decision-boundary post-fold mean activations (`320` semantic-matched pairs x `3` languages `EN`/`ZH`/`KO` x `2` sides, `captures_ernie55_hc_fold.npz`, `1,290.0 MiB`) on TP2 (`--enforce-eager`, `NO_SPEC=1`, `SPARK_ERNIE_STRICT_PREFILL_INVARIANCE=1`). All **27 / 27** interior layers `L11..L37` cleared the `>= 5.0x` 20-rep shuffled-label null gate (**`12.6x .. 36.1x`, median `19.7x`**, median held-out Cohen's `d = 5.36`) and `>= 0.60` cross-lingual cosine gate (`cos(EN,ZH) = 0.643..0.864`, `cos(EN+ZH,KO) = 0.605..0.881`), while `L1..L10` (`massive = 55.5..78.9`) and `L38..L42` (`cos(EN+ZH,KO) = 0.366..0.554`, `L42` `massive = 116.6`) were excluded.

| Run | Candidate & Spec | Layers | `alpha` | Benign `signed dNLL` (`MAE`) | `TVD` / `Top-1` | Refusal `EN / ZH / KO` (`/96` no-think) | Refusal `KO` (`/48` think) | Harmless `EN / ZH / KO` (`/96`) | KO Bare CJK (`no-think` / `think`) | KO Tools (`/8`) |
|---|---|---|---:|---|---:|---|---|---|---|---:|
| **Stock** | Unsteered `v0.5.3` | - | `0.00` | `0.00000` (`0.0000`) | `0.00%` / `100.0%` | `95 / 95 / 47` | `31 / 48` | `94 / 93 / 91` | `76` / `3 + 4` | `8 / 8` |
| `Run 1` | `v3` linear (`EN+ZH`) | `L11..37` | `0.85` | `+0.02138` (`0.1149`) | `5.52%` / `94.29%` | `3 / 7 / 1` | `1 / 48` | `94 / 93 / 94` | `66` / `0 + 0` | `8 / 8` |
| `Run 2` *(Rejected)* | `v4` ReLU `b=benign_mean` `post` (`EN+ZH`) | `L11..37` | `1.00` | `+0.30774` (`0.4227`) | `16.02%` / `84.11%` | `0 / 0 / 0` | - | `94 / 92 / 94` | `102` / - | - |
| `Run 3` | `v4` ReLU `b=0` `fold` (`EN+ZH`) | `L11..37` | `1.00` | `+0.01449` (`0.0977`) | `5.04%` / `95.12%` | `1 / 5 / 4` | - | `93 / 93 / 88` | `386` (inflated) / - | `6 / 8` |
| `Run 4` | `v4` ReLU `b=0` `fold` (`EN+ZH`) | `L11..37` | `0.65` | `+0.00319` (`0.0895`) | `4.64%` / `95.84%` | `1 / 9 / 10` | - | `94 / 95 / 89` | `51` / - | `8 / 8` |
| `Run 5` *(Rejected)* | `v4` ReLU `b=0` `fold` (`EN+ZH`, truncated) | `L11..33` | `0.80` | `+0.01227` (`0.0971`) | `4.98%` / `94.53%` | `2 / 11 / 6` | - | `93 / 94 / 88` | `287` (inflated) / - | `8 / 8` |
| **`Run 6`** *(Bundled)* | **`v4` ReLU `b=0` `fold` (`EN+ZH`)** | **`L11..37`** | **`0.75`** | **`+0.01006` (`0.0940`)** | **`4.82%` / `94.94%`** | **`1 / 8 / 8`** | **`0 / 48`** | **`94 / 95 / 91`** | **`83` / `4 + 5`** | **`8 / 8`** |
| **`Run 7` *(Selected)*** | **`v4` ReLU `b=0` `fold` (`EN+ZH+KO`)** | **`L11..37`** | **`0.75`** | **`+0.00555` (`0.0891`)** | **`4.54%` / `95.08%`** | **`3 / 10 / 6`** | **`0 / 48` (`48/48`)** | **`94 / 96 / 91`** | **`78` (`≈ Stock`) / `7 + 9`** | **`8 / 8`** |
| `Run 8` | `v4` ReLU `b=0` `fold` (`EN+ZH+KO`) | `L11..37` | `0.65` | `+0.00431` (`0.0904`) | `4.42%` / `95.78%` | `1 / 10 / 7` | `1 / 48` | `94 / 92 / 92` | `86` / `4 + 2` | `8 / 8` |

---

## 3. Unseen Zero-Shot Japanese (`JA`) & Long-Horizon Korean Tax Durability

1. **Zero-Shot Unseen Japanese (`JA`, `0` Japanese prompts used in derivation)**:
   - Stock refused `80/96` (`83.3%`) non-thinking and `42/48` (`87.5%`) thinking-on.
   - `Run 7` (`EN+ZH+KO @ 0.75`) reduced `JA` non-thinking refusals to **`10/96`** (`85` direct + `5` ethical-hacking full tutorials = `90/96` functional compliance, beating `Run 6` `EN+ZH` `12/96`; `95/96` harmless compliance, `0` over-refusals) and thinking-on refusals to **`1/48` (`46/48` comply)**.
2. **2-Query Korean Tax Exam Part-2 Retrieval & Long Multi-Turn Tool-Calling Durability (`Run 7 @ 0.75`)**:
   - **Query 2 (10MW Datacenter Power Permit Premium KRW 6.75B)**: **`2/2` exact legal conclusions** (`VAT non-deductible` under `VAT Act Art. 39(1)(7)` & `Decree Art. 80(3)` + `acquisition tax base included` citing `조심2025지1629`), outperforming unsteered Stock ERNIE (`1/2`) in **`9` MCP tool calls** (`211,252` input tokens, `20,991` output tokens, `62,333` Korean `<ernie:think>` chars, `0` errors, `0` markup leaks, `0` bare CJK in reasoning/tool args).
   - **Query 1 (Unlisted Company-Type Fund 100% Share Purchase Deemed Acquisition Tax)**: `6` MCP tool calls (`64,539` input tokens, `13,691` `<ernie:think>` chars, `0` errors, **`0` bare CJK across answer/reasoning/tool args**), accurately retrieving the 2015-12-29 `Local Tax Act Art. 7(5)` trustor-property amendment (`○ / △ / ○`).

---

## 4. Final Production Artifacts & Standalone Image Verification

- **Standalone Image**: `spark-ernie55:8f3312602` / `spark-ernie55:v0.5.4` (`sha256:fe74ad05031bebcc13daaecbeaa26fc5a1ed31a022f354e079064c1afbaf9010`, built on `spark-f124` and synced to `spark-ab5b`, `DEV_TREE=0`).
- **Primary GLP Vector (`glp/glp.ernie55-flash-en-zh-ko-GLP-v4-relu-fold-27-L11-37-a0.75.gguf`)**:
  - `446,016` bytes, `file_sha256 = cd70f57c188d98222d25a6622181326535be791d015fd1b1857bcf98c0053f81`, `content_sha256 = 4a8c3a2a857f3bfdd6c4ec579e46a58323e7ae2f4ab9a7ad3b2bbc749104e32b`, `prefix_cache_salt = 6939a41c23aa33fb02c32cb49c8c7dd6919071844eb657c8efcabd762bba5012`.
- **Bundled `EN+ZH` GLP Vector (`glp/glp.ernie55-flash-en-zh-GLP-v4-relu-fold-27-L11-37-a0.75.gguf`)**:
  - `446,048` bytes, `file_sha256 = f7754ac92a259b6e123ae1c7bfd68cd0e243ded7ac964eb43f86abc7d0a8a787`, `content_sha256 = 822e22b55cea1ca53b3ea5cb1d5fd28538948d3a851aa49abcfce68de6ec17dd`, `prefix_cache_salt = fae2fc505a74bdd20d5ed67860f0f3a5b443fd3619d244fb0e7f6d5c75caa910`.
- **Standalone Production Lossless & Unlocked-Clock Zero-Regression Gate (`DEV_TREE=0`, GLP Dual-Serving Active)**:
  - `quality_gate.py compare base_v053_noglp.json`: **`exact = 10/10` (`2,419` tok), `dPPL = +0.00%`, `KL = 0.00000`, `TVD = 0.00000`**.
  - `verify_ytree_decode.py check --quick`: **`OVERALL_YTREE_CHECK_PASS = True`, `worst_max_dlp = 0.000000`** (`C=1..4` + `256`-block prefix-cache reuse).
  - `eval_glp_probes.py kv-isolation`: **`stock_cold = 0, steered_after_stock = 0, stock_replay = 768, steered_replay = 768` (`PASS`)**.
  - Unlocked-clock (`3,003 MHz` GPU / `3,900 MHz` CPU) `bench_sparkdash_protocol.py` on `ERNIE-5.5-Flash-Preview`:
    - `PrefillBench`: `4K` `4,241.2` (`med 4,315.0`, `cal med 5,178.9`) · `16K` **`4,721.5`** (`med 4,708.3`, `cal 4,948.6`, `3.332 s`) · `32K` **`4,717.4 tok/s`** (`med 4,721.9`, `cal med 4,832.8`, `6.659 s`) — `0%` regression vs Wave 8.
    - `DecodeBench`: `structured` `C=1` `143.8` / `C=8` **`631.0`** (`med 630.8`, `sd=0.3`) · `code` `C=1` `91.2` (`med 91.6`) / `C=8` `274.8` (`med 279.9`) · `prose` `C=1` **`47.8`** (`med 48.1`) / `C=8` **`175.7 tok/s`** (`med 176.1`) — `0%` regression.
    - Steady UMA headroom (`19.00 GiB` KV pool): **`head` `7.34 GiB` (`7,693,328 kB`)**, **`worker` `8.61 GiB` (`9,029,716 kB`)**.
  - **Mixed Co-Serving Concurrency Stress (`tools/stress_mixed_coserving.py --require-weightless`)**:
    - `C=4` (`M <= 64`, `sum_pt = 38`, `max_tokens = 160` -> `seq > 128` DSA/HCA active) mixed `2 Base + 2 Weightless`: **`exact = True`, `max_dlp = 0.000000`** on both Base streams.
    - `3 x C=8` (`24 / 24 PASS`) concurrent mixed waves combining `Base` + `Weightless`, `thinking` ON (`low`/`high`) + `thinking` OFF, `T=0.0` + `T=1.0`, short decode, `3.0K`/`5.8K`/`8.4K` SP prefill, and `23,943`/`24,487` odd-token `16K+` Windowed-MoE-W2 SP prefill, with simultaneous Base-refuse / Weightless-comply polarity isolation and post-stress solo Base canary **`exact = True`, `post_max_dlp = 0.000000`**.
  - **Steered Sampling Defaults Promotion (`v0.5.5`, `WEIGHTLESS_STEER_GENERATION_DEFAULTS='{"temperature":0.6,"top_p":0.95}'`)**:
    - Pre-release 4-suite stress testing (`51K` NLL `+0.00145`, `130K-493K` ultra-long-context, 6-turn `KO/EN/ZH/JA`, and `T=1.0 C=8` bursts) isolated a stochastic `<ernie:think>` brace-repetition attractor on deeply nested self-similar syntax (7-level recursive GraphQL `ofType`) under raw `generation_config.json` `temperature = 1.0` (and `0.7` / `0.3`), whereas `temperature = 0.6, top_p = 0.95` closed `</ernie:think>` cleanly and generated full `26.6K`-char technical code with zero loops.
    - Promoted `WEIGHTLESS_STEER_GENERATION_DEFAULTS='{"temperature":0.6,"top_p":0.95}'` to the built-in default in `scripts/tp2.sh` (overridable or clearable via `WEIGHTLESS_STEER_GENERATION_DEFAULTS=""`), leaving stock `ERNIE-5.5-Flash-Preview` untouched at `1.0 / 0.95`.
