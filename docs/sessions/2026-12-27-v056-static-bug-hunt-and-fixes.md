# 2026-12-27 v0.5.6 Static Bug Hunt and CPU-Verified Fix Branch

- **Date**: 2026-12-27 (KST)
- **Base commit**: `bd3a29be21d05e2a105c28b73007c9b109cc183a` (`v0.5.6`, `main`)
- **Fix branch**: `fix/v056-static-bug-hunt` (`main` intentionally left untouched at `bd3a29b`)
- **Hardware constraint**: All 6 DGX Spark nodes were occupied during this session. No Spark node was contacted, restarted, or benchmarked. All audits and verification were strictly static and pure-CPU on `ops` (LXC 210).
- **Merge gate**: **Pending live DGX Spark GPU verification** (`0-ULP` / `0-spill` / TP=2 multi-node serving) before merging `fix/v056-static-bug-hunt` into `main`.

## Audit Scope

Combined main-session deep audits (AST/symtable scans across `overlay/`, full `@triton.jit` scalar-specialization taint scan across 184 Triton kernels, CUDA/C++ review of `csrc/ernie55_sm121_ops.cu` and `direct_io/`) with 4 domain-scoped `local-agents` subagent audits covering:

1. Core scheduling, `boundary_checkpoint.py`, `late_admission.py`, structured outputs, `offloading/scheduler.py`, `block_pool.py`, `kv_cache_coordinator.py`, and patches.
2. SP prefill, DirectMesh RoCE, HCA/DSA/VHA, MoE L2-Ticket, and `cuda_communicator.py`.
3. Speculative decoding, Y-Tree, DSpark, CopyDrafter, adaptive verification, and `tilelang_rejection.py`.
4. GLP/weightless steering & capture, ERNIE-5.5 parsers/tool parser, and OpenAI/Anthropic serving.

Note: The full-repo Triton AST taint scan found 0 remaining `v0.5.6` `equal_to_1` / raw-address `.to(...)` regressions across all 184 kernels.

## Findings and Actions

| # | Severity | Status | Component | Summary |
|---|---|---|---|---|
| 1 | Critical | Fixed | `overlay/vllm/v1/core/kv_cache_coordinator.py` | Removed stale `manager._req_last_chain_node.clear()` in `reset_prefix_cache()` (Wave 8 removed that attribute from `SlidingWindowManager`, causing deterministic `AttributeError`). |
| 2 | Critical | Fixed | `overlay/vllm/models/ernie5_5/glp.py`, `overlay/vllm/models/ernie5_5/nvidia/model.py` | Added `if not self.is_rank0: return -1` in `GLPActivationCapture.check_armed_slot()`. Broadcast `cap_slot` from TP rank 0 via `get_tp_group().broadcast_object(cap_slot, src=0)` (only when `self._glp_capture is not None` and not CUDA graph capturing; safe under `SPARKNET_ROCE_ONLY` because it uses `cpu_group` / `mq_broadcaster`). Used identical `cap_armed` across all TP ranks to bypass `ernie_sp_context` (`nullcontext()`) and Layer-42 trim (`not cap_armed`), preventing TP=2 Layer-42 trim collective deadlock and `> SP_MIN_TOKENS` capture wedge while keeping capture writes strictly on rank 0. |
| 3 | High | Fixed | `overlay/vllm/distributed/device_communicators/cuda_communicator.py` | Moved `@property def all_reduce_capacity_bytes` after `CudaCommunicator.__init__` and deleted the stray `def _init_collectives(self) -> None:` header that had amputated `fi_ar_comm`, `fi_pcie_ipc_ar_comm`, `aiter_ar_comm`, `ca_comm`, `qr_comm`, `_log_all_reduce_backend_selection()`, and `all2all_manager` initialization out of `__init__`. |
| 4 | High | Fixed | `overlay/vllm/models/ernie5_5/nvidia/nvme_offload.py` | Updated `NVMeOffloadingSpec.__init__` chunk alignment sizing to reserve `(num_tensors_upper - 1) * _PAGE_ALIGN` slack on non-block-outermost layouts (while keeping `num_tensors_upper = 1` for `"BLHNC"` / `"BLNHC"` packed tensors, preserving 100% of ERNIE-5.5 chunks). Added optional `nvme_bytes_to_use` check and warning in `NVMeOffloadingWorker.__init__` (passed from `get_worker`). |
| 5 | High | Fixed | `overlay/vllm/v1/core/block_pool.py` | Fixed `BlockHashToBlockMap.pop_any()` so a miss in `self._cache` falls through to `self._span_cache` instead of returning `None` early. Added `BlockHashToBlockMap.replace_block_in_spans()` and updated `BlockPool.move_block_hashes()` to re-point blocks inside multi-block spans in place without collapsing/destroying the span (while preserving single-block moves, dual-cache moves, `reset_hash()`, and eviction callbacks). |
| 6 | Medium | Fixed | `overlay/vllm/v1/worker/gpu/model_runner.py` | Called `_consume_no_empty_think_reqs(global_input_batch)` once before `batch_sharder.shard_sampler_inputs(...)` so all TP ranks clear `_no_empty_think_tok0` identically, then mapped the global slot set to local owner indices in the sharded branch. |
| 7 | Medium | Fixed | `overlay/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` | Fixed `_build_partial_tail_store_jobs()` to distinguish `max_offload_tokens is None` from `max_offload_tokens == 0`, releasing capture pins and skipping cleanly when `boundary > max_boundary` instead of falling back to `req.num_prompt_tokens` or crashing on `assert boundary <= max_boundary`. |
| 8 | Medium | Fixed | `overlay/vllm/entrypoints/anthropic/serving.py` | Emitted `{"role": "assistant", "content": ""}` for empty or `redacted_thinking`-only assistant turns to preserve turn alternation and schema validity. Passed `content_parts` into `_convert_user_tool_result()` so images from parallel `tool_result` blocks accumulate into a single trailing `role: "user"` message after all contiguous `role: "tool"` messages. |
| 9 | Medium/Low | Intentionally unchanged | `overlay/vllm/models/ernie5_5/tool_parser.py` | `Ernie5ToolParser._force_marker_tokens()` skips `TriggeredTagsFormat` (`tool_choice="auto"`). In `xgrammar.structural_tag`, `TriggeredTagsFormat` / `TagFormat.begin` and `end` accept `str` only (not `TokenFormat`), so the `SequenceFormat` guard is intentional and was left unchanged. |
| 10 | Low (defensive) | Fixed | `overlay/vllm/v1/worker/gpu/spec_decode/tilelang_rejection.py`, `Dockerfile` | Guarded `gathered_stats[row, 6]` load in `verify_tree_shard_kernel` with `T.min(6, 4 * blocks - 1)`. Added `"build_moe_w2_window_tiles"` to the `Dockerfile` SM121 native-op smoke-check tuple. |

### Eliminated False Positive

- A subagent flagged the Y-Tree `T > 0` prefix acceptance ratio in `verify_tree_shard_kernel` (`tilelang_rejection.py`). Manual algebraic verification confirmed the backward-telescoping joint probability is exact (`P(pre_acc = K) = prod p_i`), so no change was made.

## Pure-CPU Verification (`ops`, LXC 210)

Added `tools/verify_v056_bugfixes_cpu.py` and executed:

```bash
python3 /home/kt/repos/spark-ernie55/tools/verify_v056_bugfixes_cpu.py
```

Result: **exit code 0, all checks passed**:

- `py_compile` across all 10 modified Python files
- Bug #1: `KVCacheCoordinator.reset_prefix_cache()` executes cleanly with no `_req_last_chain_node` reference
- Bug #2: `GLPActivationCapture.check_armed_slot()` returns `-1` on rank 1 even when `ctrl` is armed; `model.py` uses `broadcast_object(..., src=0)`, `nullcontext()` SP bypass, and `not cap_armed` L42 trim guard
- Bug #3: `CudaCommunicator.__init__` restores all collective initializers, removes `_init_collectives`, keeps `all_reduce_capacity_bytes` as a property, and `symtable` confirms `use_custom_allreduce`, `unique_name`, and `tcp_store_group` are local/parameter with no unexpected free variables
- Bug #4: `NVMeOffloadingSpec` chunk sizing guarantees `num_chunks * worker_chunk_stride <= nvme_bytes_to_use` for `BLHNC` (zero chunk loss), 43-layer unaligned tensors, and adversarial 1-byte 64-layer tensors
- Bug #5: `BlockHashToBlockMap.pop_any()` pops from `_span_cache` after a `_cache` miss; `BlockPool.move_block_hashes()` keeps multi-block spans intact when re-pointing a block and preserves single-block moves and eviction callbacks
- Bug #6: `_consume_no_empty_think_reqs()` runs once before `batch_sharder.shard_sampler_inputs()` and keeps TP rank state identical while banning only on the owner rank
- Bug #7: `_build_partial_tail_store_jobs()` skips and releases capture pins when `max_offload_tokens=0` and falls back to `req.num_prompt_tokens` when `max_offload_tokens=None`
- Bug #8: `AnthropicServingMessages._convert_messages()` emits `{"role": "assistant", "content": ""}` for `redacted_thinking`-only and empty assistant turns, and orders parallel `tool_result` images as `[tool, tool, user(image)]`
- Bug #10: `tilelang_rejection.py` clamps `gathered_stats[row, T.min(6, 4 * blocks - 1)]` and `Dockerfile` asserts `build_moe_w2_window_tiles`

## Pending Live GPU Verification (Before Merging to `main`)

Once 2 DGX Spark nodes are free, build/deploy `fix/v056-static-bug-hunt` and run:

1. Multi-node TP=2 startup check confirming `CudaCommunicator.__init__` and `Dockerfile` `build_moe_w2_window_tiles` assertion pass cleanly.
2. `reset_prefix_cache` endpoint/test exercising `KVCacheCoordinator.reset_prefix_cache()`.
3. `tools/quality_gate.py` (`fidelity`, `verify_c4_m64`, `verify_ytree_decode check` -> `0.000000 max_dlp`, `0 B` spills).
4. GLP activation capture on TP=2 with a prompt longer than `SP_MIN_TOKENS` confirming no deadlock, valid layer vectors on rank 0, and `ctrl[0]` cleared to `-1`.
5. `batch_sharder` mixed-batch request test with `<ernie:think>` opening prompts across TP ranks.
6. Anthropic `/v1/messages` smoke test for `redacted_thinking`-only assistant turns and parallel `tool_result` blocks containing images.
