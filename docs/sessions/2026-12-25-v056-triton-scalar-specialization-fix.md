# 2026-12-25 - `v0.5.6`: Fix Triton 3.7.1 Scalar-Specialization (`equal_to_1` / Raw-Address) JIT Crashes Across VHA & SP Prefill Kernels

## Summary

Diagnosed, audited across all `431` JIT functions (`184` `@triton.jit`) in `overlay/vllm/`, fixed with `0` PTX / `0-ULP` impact, added a dedicated 4-stage regression suite (`tools/verify_triton_scalar_specialization.py`), and deployed standalone image **`spark-ernie55:v0.5.6`** (`sha256:dcef7bed866730f3c420120228af94573f220682484b013804b1fb96ca02de38`, `PROFILE=lossless`).

---

## 1. Production Failure Root Cause (`2026-12-25 01:21:55 KST`)

- **Observed Crash**: `Worker_TP0` exited (`Exited (1)`, non-OOM) during live dual-model serving (`PROFILE=lossless`, GLP v4 active) with:
  ```text
  File "/opt/spark-ernie55/vllm/vllm/models/ernie5_5/nvidia/attention.py", line 976, in _vha_local64_fp8_inv_rope_quant_kernel
    n_tok = num_tokens.to(tl.int64)
            ^
  AttributeError("'int' object has no attribute 'to'")
  ```
- **Exact Trigger Geometry**:
  - A 3-request concurrent `ERNIE-5.5-Flash-Preview-weightless` prefill step (`349 + 707 + 481 = 1,537` total tokens) entered `Ernie5_5HCAAttentionMixin._forward_sp_full_heads` under TP=2 Sequence Parallelism (`L = ceil(1537 / 2) = 769`).
  - Rank 0 owned `my_rows = 769` (`aligned_m = 772`), while Rank 1 owned `my_rows = 768` (`4 x 192` exact strips).
  - With `SPARK_ERNIE_HCA_O_STRIP_ROWS = 192`, Rank 0's 5th L2 strip `[768:769]` had `n_s = 1`, `n_al_s = 4` (`my_rows % 192 == 1`) and launched `_vha_local64_fp8_inv_rope_quant_kernel` with `num_tokens = 1` for the first time after startup.
  - In Triton 3.7.1 (`native_specialize_impl`), any unannotated integer argument equal to `1` (and not listed in `do_not_specialize`) is specialized to `('constexpr', 1)` — a raw Python `int` inside the JIT AST — whereas `0` specializes to `('i32', 'D')`, `2` to `('i32', '')`, `16` to `('i32', 'D')`, and `>= 2^31` to `('i64', ...)`. Calling `.to(...)` directly on a Python `int` raises `AttributeError` during `ast_to_ttir`.

---

## 2. Full Codebase Audit & Fixes (`tl.cast` + Startup Warmup)

### A. Static AST Scalar-Taint & Offline SM121 IR Audit
- Built an intra-procedural AST scalar-taint analyzer over all `431` `@jit` functions (`184` `@triton.jit` across `overlay/vllm/`, `74` `@triton.jit` in `vllm.models.ernie5_5` + `vllm.v1.attention.backends.mla.indexer`) and verified `make_ir() + mod.verify()` under SM121 (`GPUTarget("cuda", 121, 32)`) across `constexpr(1)`, `i32(0)`, `i32(2)`, `i32(16)`, and `i64(1 << 40)`.
- Verified that `tl.cast(x, tl.int64)` compiles cleanly for `constexpr(1)`, `i32`, and `i64` AND emits **100% bit-identical PTX** (after stripping `.loc` comments) to `x.to(tl.int64)` on runtime `i32`/`i64` inputs, preserving `@triton.jit` specialization with `0` instruction, register, or spill change.

### B. Fixed Kernels
1. **`overlay/vllm/models/ernie5_5/nvidia/attention.py` (5 VHA Triton kernels, 8 scalar parameters + 2 raw-address pointer casts)**:
   - `_vha_ut_only_send_slot_kernel`: `num_tokens.to(tl.int64)` -> `tl.cast(num_tokens, tl.int64)`; `send_addr.to(tl.pointer_type(...))` and `(send_addr + ...).to(tl.pointer_type(...))` -> `send_base = tl.cast(send_addr, tl.int64)` + `tl.cast(..., tl.pointer_type(...))` (fixes both `send_addr == 1` `AttributeError` and `send_addr == 0` `tt.int_to_ptr` `'i32'` MLIR verifier failure).
   - `_vha_tp2_fp8_inv_rope_quant_noz_kernel`: `num_tokens` & `aligned_tokens` -> `tl.cast(..., tl.int64)`.
   - `_vha_local64_fp8_inv_rope_quant_kernel`: `num_tokens` & `aligned_tokens` -> `tl.cast(..., tl.int64)`.
   - `_vha_tp2_fp8_gated_quant_noz_kernel`: `slice_rows` -> `tl.cast(slice_rows, tl.int64)`.
   - `_vha_tp2_fp8_gated_quant_hd256_noz_kernel`: `slice_rows` & `recv_tok_offset` -> `tl.cast(..., tl.int64)`.
2. **`overlay/vllm/models/ernie5_5/nvidia/sp_prefill.py` (6 raw-address RoCE/DBO kernels)**:
   - `_quant_pack_fp8_dbo_kernel` & `_quant_pack_fp8_slot_kernel`: `out_addr.to(tl.pointer_type(...))` -> `out_base = tl.cast(out_addr, tl.int64)` + `tl.cast(out_base, tl.pointer_type(...))`.
   - `_unpack_fp8_gather_slots_kernel` & `_unpack_mine_slot_kernel`: `send_addr.to(tl.pointer_type(tl.int32))` -> `tl.cast(tl.cast(send_addr, tl.int64), tl.pointer_type(tl.int32))`.
   - `_doorbell_kernel` & `_wait_bounded_kernel`: explicitly widen `ctrl_addr`, `slot_nbytes_addr`, `f0_addr`, and `f1_addr` via `tl.cast(..., tl.int64)` for 64-bit `"l"` inline-PTX constraints.
3. **`overlay/vllm/v1/attention/backends/mla/indexer.py`**:
   - `_popcount_u16_scalar(m)`: `m.to(tl.int32)` -> `tl.cast(m, tl.int32)`.
4. **Startup Triton JIT Warmup Completeness (`0` post-readiness prefill JIT)**:
   - Added `_warmup_vha_local64_fp8_inv_rope_quant_kernel(cos_sin)` in `setup_fused_topk` (discovering `Ernie5_5HCAAttentionMixin.rotary_emb.cos_sin_cache`), pre-compiling all `5` mathematically reachable `(n_s, n_al_s, aligned_m)` specialization tuples: `(1, 4, 4)`, `(3, 4, 4)`, `(13, 16, 16)`, `(16, 16, 16)`, and `(16, 16, 20)`.
   - Extended `warmup_l2_discard` (`overlay/vllm/models/ernie5_5/nvidia/l2_discard.py`) from `(16, 17)` to `(1, 16, 17)` and `warmup_flashindexer_kernels` (`overlay/vllm/models/ernie5_5/nvidia/flashindexer.py`) from `(_BLOCK_M, _BLOCK_M + 1)` to `(1, _BLOCK_M, _BLOCK_M + 1)`.

---

## 3. Regression Tests & `0-ULP` Lossless Verification (`spark-ernie55:v0.5.6`, `sha256:dcef7bed8667`)

- **Dedicated Regression Suite (`tools/verify_triton_scalar_specialization.py`, run inside built `spark-ernie55:v0.5.6` image on GB10 GPU)**:
  - `[1/4] Static AST audit`: `74` `@triton.jit` functions in `ernie5_5` + `mla/indexer` verified `0` unsafe scalar/raw-addr `.to(...)` calls.
  - `[2/4] Offline IR & PTX identity`: `101` SM121 specialization IR builds verified (`num_tokens / aligned_tokens / slice_rows / recv_tok_offset` in `{0, 1, 2, 16}`, raw addresses in `{0, 1, i64}`), `0` PTX diff vs `.to(tl.int64)` on runtime `i32`.
  - `[3/4] Live GPU VHA (5 kernels) + sp_prefill (4 kernels)`: `0-ULP` bit-exact across `num_tokens / slice_rows in (1, 2, 3, 16, 17, 64)`, `recv_tok_offset in (0, 1, 2, 64)`, and `strip=192` interleaving at `my_rows in (1, 2, 3, 13, 16, 17, 64, 192, 193, 385, 769)`, `0` spills on active ERNIE 5.5 VHA kernels, and `0` post-warmup Triton cache growth.
  - `[4/4] Startup 1-token warmups`: `setup_fused_topk` (`Ernie5_5HCAAttentionMixin`), `warmup_l2_discard`, and `warmup_flashindexer_kernels` (`3` kernels) hit warm cache at `tokens = 1`.
- **Wave 7 HCA Strip Parity (`tools/verify_wave7_prefill_parity.py`)**:
  - Extended `my_rows` to `(1, 193, 513, 769, 4096, 7866)` across both `strip=192` and `strip=288`: **`6 / 6` `0-ULP` bit-exact** on `o_in` & `o_sc` (including padded `aligned_m` scale tail).
- **Live Serving End-to-End Crash Reproducers (`PROFILE=lossless`, dual-serving stock + GLP v4 `weightless`)**:
  - `1`-token prompt (`prompt_token_ids=[1001]`), single-request `T = 385` (`my_rows = 193`), single-request `T = 1,537` (`my_rows = 769`), and concurrent 3-request `349 + 707 + 481 = 1,537` `ERNIE-5.5-Flash-Preview-weightless` batch: **all `200 OK`**, **`0` post-readiness prefill JIT warnings**.
- **Lossless Invariance & Fidelity Gates**:
  - `tools/verify_c4_m64.py` (`Checks 1-4`, `C=1..4`, `max_tokens=160`, `seq > 128`): **`OVERALL_M64_C4_PASS=True`, `worst_max_dlp=0.000000`**.
  - `tools/verify_ytree_decode.py selftest` & `check` (`Gates 1-3`, `len=300`, KV compaction `180->308`, `256`-block prefix-cache reuse `540->668`): **`OVERALL_YTREE_SELFTEST_PASS=True`**, **`OVERALL_YTREE_CHECK_PASS=True`, `worst_max_dlp=0.000000`, `det=True`, `loop_free=True`**.
  - `tools/quality_gate.py fidelity --cache-salt auto` (`51,278` tokens vs `vanilla_vllm_fp8_kv`): `short = 1.368933`, `long_32k = 0.618172` (`dNLL = -0.000168`), **`overall = 0.943466` (`dNLL = +0.000268 <= +0.000500`, `non_finite = 0`) -> `PASS`**.
  - Cluster steady state: `head` `MemAvailable = 7.30M kB`, `worker` `MemAvailable = 8.96M kB`, `memguard = active` on both nodes.
