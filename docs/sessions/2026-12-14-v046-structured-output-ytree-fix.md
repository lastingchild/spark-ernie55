# 2026-12-14 - v0.4.6 Structured-Output & Cross-Row Control Linear Bypass Fix (`557722c2a`)

## Summary

Fixed a production `EngineCore` scheduler assertion (`AssertionError: ... accepted=4, valid_drafts=3, scheduled_drafts=7, grammar_invalid=4` at `vllm/v1/core/sched/scheduler.py:3852`) observed on `v0.4.6` (`758b74bac`) when serving a `C=1` structured-output (grammar-constrained) request under 1-Split Dynamic Y-Tree speculative verification (`SPARK_ERNIE_TREE_VERIFY=1`), advancing `vllm-ernie` to `557722c2a` and standalone image `spark-ernie55:557722c2a` (`sha256:c6425dd52a1c95375485dc47ffe82e3376574b2a61b5aa03aa729d640735f63e`).

## Root Cause Analysis

1. **Structured-Output Grammar FSM vs Branched Y-Tree Proposals**:
   - vLLM's CPU `StructuredOutputManager` (`trim_spec_tokens`, `grammar_bitmask`) advances request grammar FSMs assuming a single linear speculative draft chain `[d_0, ..., d_6]`, reporting `num_invalid_spec_tokens` for any suffix after the first grammar-invalid draft.
   - `DSparkSpeculator.propose` packed `[trunk(0..5), alt(0)]` into `draft_tokens` even for structured-output requests, and `YTreeManager.prepare_batch` captured `next_primary` / `next_alt` from `input_batch.input_ids` **before** the forward pass.
   - Post-forward, `StructuredOutputsWorker.apply_grammar_bitmask` invalidated the rejected suffix (`input_ids[...] = -1`), and `sample()` fell through the shard-local fast paths (`grammar_output is not None`) into `_verify_tree_full_logits`, which read the pre-captured `ytree_batch.next_primary` / `next_alt` arrays without the `-1` invalidations and accepted `4` tokens beyond `valid_drafts = 3` (and would also evaluate `alt` bonus rows under linear-chain FSM bitmasks).
2. **Cross-Row Adjacent-Token Controls (`penalties`, `bad_words`, `thinking_token_budget`)**:
   - `apply_penalties`, multi-token `apply_bad_words`, and `apply_thinking_budget` scan `input_ids[row - expanded_local_pos[row] : row]` across adjacent rows assuming linear ancestry, which would include discarded trunk tail tokens (`split_d + 1 .. 5`) when evaluating `alt` rows at `local_pos = 7`.
3. **Stale `req_has_tree` Across Linear-Bypass Transitions (`C=1 -> C >= 2 -> C=1`)**:
   - When a slot proposed a Y-Tree (`req_has_tree[slot] = 1`) at `C=1`, then ran a `C >= 2` or prefill-joined step (`tree_mask = None`, skipping `prepare_batch` and early-returning from `propose_from_dspark`), `req_has_tree[slot]` remained `1` and could leak onto linear drafts if concurrency dropped back to `C=1`.

## Accepted Fix (`758b74bac..557722c2a`)

- **Per-Slot & Batch Linear-Chain Bypass (`ytree.py`, `dspark/speculator.py`, `model_runner.py`)**:
  - Added `sampling_params_disallow_ytree(sampling_params)` and per-slot `req_disallow_tree` (CPU mirror + staged GPU buffer, plus rank-identical `set_forced_disallow_requests` for dynamic `force_thinking_end_req_ids`) covering `structured_outputs` (`not all_constraints_none()`), `presence_penalty` / `frequency_penalty` / `repetition_penalty`, `bad_words_token_ids`, and `thinking_token_budget`.
  - `DSparkSpeculator.propose` and `YTreeManager.propose_from_dspark` skip tree packing whenever `has_structured_output_reqs` or `any_disallowed(idx_mapping_np)` holds, preserving all 7 linear DSpark drafts `[d_0..d_6]` for CPU grammar validation.
  - Because `C=1..2` (`<= 16`-token) FULL CUDA decode graphs capture `input_buffers.tree_mask` at a fixed GPU pointer, `prepare_batch` still runs `_prepare_ytree_batch_kernel` with `force_linear = 1` on bypassed `C=1` steps—overwriting `input_buffers.tree_mask` with exact lower-triangular linear causal masks `((1 << (u + 1)) - 1)`, preserving `combine_sampled_and_draft_tokens` linear `is_padding` / `dead_row_cut` untouched, consuming `req_has_tree -> 0`, and returning `None` (`_ytree_batch = None`) so `sample()` routes through the standard linear `RejectionSampler` (honoring `apply_grammar_bitmask` `-1` invalidations).
- **Zero-Overhead Stale Tree Clearing (`YTreeManager.clear_batch_trees`)**:
  - Tracks `_pending_tree_slots` on CPU and issues a targeted `req_has_tree.index_fill_(0, idx_mapping, 0)` only when a slot holding an unconsumed tree enters a `tree_mask is None` (`C >= 2` / prefill) or zero-draft step (`0` extra kernel launches on steady `C >= 2` decode).
  - Pre-warms both `_prepare_ytree_batch_kernel` (`HAS_DEAD_CUT=True`) and `_propose_ytree_1split_kernel` on scratch buffers in `warmup_extra_kernels` (`0` post-startup Triton JIT compilations).

## Verification

- **GPU Unit & Selftest Suite**:
  - `pytest tests/v1/spec_decode/test_ytree_lossless.py`: **`11 / 11` passed** (including Triton kernel verification of `force_linear=1` `tree_mask` overwrite, linear `draft_tokens[:, 6]` preservation, dynamic forced-end toggles, and `C=1 -> C=2` stale `req_has_tree` clearing).
  - `tools/verify_ytree_decode.py selftest`: **`4 / 4` passed**.
- **Live TP2 Standalone Production Verification (`spark-ernie55:557722c2a`, `sha256:c6425dd52a1c95375485dc47ffe82e3376574b2a61b5aa03aa729d640735f63e`)**:
  - Clean reboot on both TP2 nodes (`SwapUsed = 0 B`, `DEV_TREE=0 DEV_UNFREEZE=0`, `1M` context, `GPU_MEM_UTIL=0.89`):
    - **KV Cache Pool**: **`3,172,220` tokens** (**`3.03x`** concurrency @ `1,048,576`)
    - **`head` steady**: `MemAvailable = 7.38 GiB` (`7,734,328 KiB`), `SwapUsed = 0 B`, `memguard=active` (`3 GiB`), `0` post-startup JIT warnings
    - **`worker` steady**: `MemAvailable = 8.69 GiB` (`9,107,528 KiB`), `SwapUsed = 0 B`, `memguard=active` (`3 GiB`), `0` post-startup JIT warnings
  - Interleaved `C=1` stochastic Y-Tree prose decode (`T=1.0, top_p=0.95`) and strict nested `json_schema` structured-output generation (`T=0.0` and `T=1.0, top_p=0.95`, 4 rounds), `json_object`, forced `tool_choice` grammar, and cross-row `penalties` (`presence=0.4, frequency=0.3, repetition=1.05`): **all `200 OK`**, valid schema-compliant JSON, `0` assertion/traceback lines.
  - `tools/verify_ytree_decode.py` Gates 1b (`C=2, 3, 4` vs `C=1` Y-Tree, 300 tok) & Gates 2a/2b (`180 -> 308` KV X-Ray & `540 -> 668` 256-block prefix-cache reuse): **`PASS=True`, `worst_max_dlp = 0.000000`**.
  - LiteLLM `:4000` `ERNIE-Flash` routing (`/v1/chat/completions` with `response_format=json_object` -> `ernie-local` and `/v1/messages` -> `ernie-local-anthropic`): **`200 OK`**.
