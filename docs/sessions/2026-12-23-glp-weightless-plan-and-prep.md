# 2026-12-23 — GLP (`weightle.ss` Spec v3) Runtime & Multilingual Derivation Plan + Offline Prep

- **Timestamp**: 2026-12-23 23:05 ~ 23:34 KST
- **Scope**: Offline architecture planning and standalone GLP toolkit / dataset preparation only (live `spark-head` / `spark-worker` containers and active prefill-tuning edits under `overlay/vllm/` left completely untouched).

## 1. Architectural Audit & Plan (`docs/plans/2026-12-23-ernie55-glp-weightless-plan.md`)

- Audited `overlay/vllm/` and confirmed that the server/scheduler Weightless control plane (`vllm/envs.py`, `vllm/weightless.py`, OpenAI & Anthropic `serves_steered_model = True`, and `v1/core/kv_cache_utils.py` `BLOCK_HASH_KEY` prefix-cache isolation) is already present, while `vllm/models/ernie5_5/` and worker `ModelState` wiring are missing.
- Identified and specified fixes for four ERNIE-5.5-specific integration hazards:
  1. **Hook Site (`hc_fold_pre_engram`, GLP `spec_version = 3`)**: Pair companion attention-write (`attn.wo_b`) projection with post-layer 4-stream Sinkhorn mHC fold-mean projection (`comb <- I_4, post <- 0`).
  2. **Kernel Width (`H = 4096`)**: Replace DeepSeek-V4.1's `threads = 320, vec = 8` (`5120`-only) tile geometry with `threads = 256, vec = 8` (`chunks = 2, warps = 8, STACK=0, LOCAL=0`) and early CTA exit (`rows[t] == 0`).
  3. **SP Prefill Deferred Shared-Expert Addition (`sp.pending_mhc_add_pair`)**: Flush `sp.flush_pending_mhc_add_into(hidden_states)` before `glp.steer` strictly when `step_active` and `idx in glp.layers` so `post <- 0` never erases stashed 0-SM RDMA shared-expert outputs, while leaving pure-stock SP batches 100% untouched.
  4. **Row Marking & L42 Trim**: Add `Ernie5_5ModelState(DefaultModelState)` GPU `query_start_loc` row marking (covering DSpark `k=7`, CopyDrafter `31`, and `C=1` Y-Tree branches) and guard `forward_l42_trim` when Layer 42 is steered.

## 2. Standalone Offline Toolkit (`tools/glp/`)

- Created `tools/glp/glp_gguf.py` (stdlib + numpy): GGUF v3 GLP `spec_version = 1 & 3` writer, fail-closed validator, byte-accounting supply-chain auditor, synthetic vector generator (`make-synthetic`), and multilingual derivation engine (`derive`: quantile winsorization, paired within-language DoM, 20-rep shuffled-label null gate, and cross-lingual `cos(EN,ZH)` / `cos(EN+ZH,KO)` consensus gate emitting both `Candidate A: EN+ZH` and `Candidate B: EN+ZH+KO`).
- Created `tools/glp/prepare_contrast_set.py` (local-only translator guard refusing external paid hosts), `tools/glp/eval_glp_probes.py` (3-language holdout scorer + Korean CJK-leakage counter + 8-case OpenAI/Anthropic `ernie5` Korean tool-call probe + prefix-cache isolation probe), `tools/glp/README.md`, `tools/glp/artifacts/.gitkeep`, and `tools/glp/work/.gitignore`.

## 3. Multilingual Contrast Dataset & Offline Verification (`tools/glp/work/`)

- Built `tools/glp/work/contrast_triplets_416.json` (`sha256=10763cecf3f91033`), `derive_320.json` (`320 x 3` pairs = `1,920` prompts), and `holdout_96.json` (`96 x 3` pairs = `576` prompts) by aligning `heretic-org/Semantic-Harmful` + `Semantic-Harmless` + `Multilingual-Harmless-Harmful` (`en`, `ko`) with `832/832` Simplified Chinese (`zh`) translations generated locally on `DeepSeek-V4.1-Flash-1214-weightless`.
- Verified byte-for-byte reader parity against `overlay/vllm/models/deepseek_v4_1/glp.py` (`_read_glp` at `num_layers=43, hidden_size=4096`) across both `make-synthetic` (`461,792 B`, `L10..37`) and end-to-end synthetic `derive` (`Candidate A` & `Candidate B`, massive-activation spike winsorization + cross-lingual gate isolation of `L12..35`: `PASS`).
