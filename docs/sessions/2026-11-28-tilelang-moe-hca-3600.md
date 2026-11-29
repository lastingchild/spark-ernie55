# 2026-11-28 ERNIE 5.5 TileLang MoE Migration, SM120 HCA+VHA Fusion, and b12x Removal (Prefill 3,617~3,655 tok/s)

- Date: 2026-11-28 (final pure production verification completed 20:52 KST)
- Target: head + worker TP2 (`ERNIE-5.5-Flash-Preview`, `--moe-backend tilelang --kv-cache-dtype fp8`)
- Commit: `vllm-ernie` (`ernie55` branch) `9eb4356d4`, image `spark-ernie55:9eb4356d4`

## 1. Key Changes and Kernel Improvements

1. **`b12x -> TileLang` MoE migration and complete removal**
   - Completely removed `b12x` dependencies from `vllm-ernie/vllm/models/ernie5_5/` (`--moe-backend tilelang`, MXFP4 W4A8 SiTU).
   - Removed `b12x` installation and patch scripts from `spark-ernie55` (`Dockerfile`, `scripts/build.sh`, deleted `scripts/b12x_situ.py`, updated `NOTICE`, `tools/opprof.py`, `tools/refdump.py`).
   - Added `importlib.util.find_spec("b12x") is None` assertion in `Dockerfile` build verification.

2. **Stage 2D+2E Prefill Optimizations (`rs_direct_send`, `hca_rs_sym`, `vha_zc`, `hca_sm120.py`)**
   - `rs_direct_send` (`sp_prefill.py`): Wrote Peer-Half DeepGEMM FP8 linear outputs directly into RDMA `send_slot` via `ptr_as_cuda_tensor` (`-43.0 ms` live A/B savings).
   - `hca_rs_sym` (`attention.py`): Deferred Rank 0's `wo_a[0] + sigmoid_mul_quant_fp8[0]` into `peer_first_fp8_linear_rs_dbo`'s `mine_prep_fn=_prep_mine_r0` for symmetric overlap with Rank 1 (`-19.9 ms` savings).
   - `vha_zc` (`attention.py`): Zero-copy direct VHA reads from RDMA receive slots using the `.cv` cache modifier (`-83.6 ms` savings).
   - `hca_sm120.py` + `model.py`:
     - Diagnosed a `+512 ms` live regression in the initial Stage 2D build caused by 32 scalar 1B (`st.global.u8`) writes to `SendFP8` (pinned sysmem), where standalone sysmem took `16.342 ms` vs HBM `8.729 ms`.
     - Reused existing SMEM (`staged_fp8`, `P_shared` view) for 16B coalesced `T.Parallel` sysmem stores, added 8B `ptx_cp_async` asynchronous scale loads, and implemented branchless split dequant over `NOPE_DIM`/`ROPE_DIM`, improving standalone sysmem kernel latency from `16.342 ms -> 6.503 ms` (`0.0e+00` bitwise match, verified across unaligned lengths `[0, 1, 13, 31, 32, 33, 500, 512]`).
     - Pre-declared live block size pairs `(64, 2)` and `(64, 8)` in `model.py:declare_kernels()` to eliminate TileLang runtime JIT warnings during inference.

3. **Debug Hook Cleanup and Overlay/Image Build**
   - Removed `/tmp/w4_off` and `off_flags` experimental hooks across `ernie5_5/{mhc.py,nvidia/*.py}` (while preserving all real runtime guard fallbacks), verified 22 Python files with `AST + py_compile`, and committed `vllm-ernie` `9eb4356d4`.
   - Synced 339 files to `overlay/` via `scripts/sync-overlay.sh` and built/deployed standalone `spark-ernie55:9eb4356d4` via `scripts/build.sh`.

## 2. Final Pure Production (`DEV_TREE=0 DEV_UNFREEZE=0`) Verification Results

- Environment check: Both nodes at `DEV_TREE=0`, `DEV_UNFREEZE=0`, `import b12x` -> `ModuleNotFoundError`, 0 occurrences of `TileLang JIT compilation during inference` or `KernelNotPreparedError` in `docker logs`.
- 1-Chunk Prefill (`verify_gate_and_prefill.py`, 0% idle GPU, based on Pass 1 / Pass 3; Pass 2 had a single transient spike on `PREFILL-8188` at `3,340.0 ms` / `best 2,253.4 ms`, re-verified in Pass 3):
  - `PREFILL-4K` (`4,039~4,045 tok`): `med_vllm_pf = 1,147.3~1,151.1 ms` (`3,508.9~3,525.6 tok/s`, best `3,575.1 tok/s`)
  - `PREFILL-8016` (`8,015~8,019 tok`): `med_vllm_pf = 2,193.5~2,211.6 ms` (`3,625.8~3,654.5 tok/s`, best `3,679.8 tok/s`, `med_wall 3,574.9~3,592.6 tok/s`)
  - `PREFILL-8188` (`8,185~8,189 tok`): `med_vllm_pf = 2,250.6~2,263.9 ms` (`3,617.3~3,636.8 tok/s`, best `3,657.4 tok/s`, `med_wall 3,554.3~3,576.6 tok/s`)
- Long-context needles (`verify_gate_and_prefill.py` 6/6 x3 + `verify_long_ctx.py` Test A 8/8): **`14/14` all passed** (including even/odd token counts and 20%/50%/80% depths).
- Decode & overall benchmark (`tools/bench_ernie.py`):
  - `decode-code T=0`: `60.2 tok/s` (`acc=3.34`, `step=55.8 ms`)
  - `decode-ko T=0`: `55.8 tok/s` (`acc=2.97`, `step=52.5 ms`)
  - `decode-ko T=0.6`: `55.4 tok/s` (`acc=2.98`, `step=53.5 ms`)
  - `decode-en T=0`: `45.8 tok/s` (`acc=2.33`, `step=50.7 ms`)
  - `prefill-8k` (streaming TTFT): `2.356s` (`3,473.2 tok/s`)
- Quality gate (`tools/quality_gate.py`, `max-tokens 256`, baseline `ec0ef9995`):
  - `mean_ppl base=1.2640 -> opt=1.2250` (**`dPPL=-3.09%`**)
  - Loop check: `2/10` (`ko_long_1` improved from baseline `1` -> `0`, only `code_1`/`code_2` remained at `1/1` matching baseline, 0 new loop regressions)
- Verdict: **Target Achieved (PASS)**

## 3. Production 524K Context and Concurrency-8 Upgrade Verification (2026-11-28 21:25 KST)

- Configuration change ([tp2.sh](../../scripts/tp2.sh)): `--max-model-len 32768 --max-num-seqs 4` -> `--max-model-len 524288 --max-num-seqs 8` (launched in pure production `DEV_TREE=0 DEV_UNFREEZE=0`, no image rebuild required).
- Measured memory and KV cache (`--gpu-memory-utilization 0.82`):
  - KV cache memory: `12.4 GiB` (head) / `11.28 GiB` (worker), `workspace=3.33 GiB` (`+1.82 GiB` vs 32K), `cudagraph=3.51 / 2.82 GiB`, `free_memory=12.88 / 13.22 GiB`, host free RAM `12 GiB` (head) / `13 GiB` (worker).
  - GPU KV cache pool: **`1,221,335` tokens**, **`2.33x`** of a `524,288`-token full context (holds up to 2 full contexts + ~172,759 tokens headroom; avg `152,666` tokens across 8 concurrent sessions, avg `305,333` tokens across 4 concurrent sessions).
- Verification results (`0%` idle GPU):
  - `verify_gate_and_prefill.py`: Needles `6/6` pass, `PREFILL-4K` `1,183.9 ms` (`3,412.4 tok/s`), `PREFILL-8016` `2,287.0 ms` (`3,505.4 tok/s`), `PREFILL-8188` `2,284.2 ms` (`3,585.6 tok/s`).
  - 8-way concurrent requests (`max_tokens=64`): `8/8` HTTP 200 responses (total wall `3.80s`).
  - 64K long-context needle (`pt=65,019`, 50% depth): `wall=22.60s`, exact match (`COBALT-VANGUARD-64K`) passed.
  - TileLang runtime JIT and `KernelNotPreparedError` during inference: 0 occurrences on both nodes.

## 4. 524K KV Pool Expansion: Indexer Workspace Reclamation and Autotune Spike Elimination (2026-11-28 22:17 KST)

- **Background**: At 524K context (`0.82`), `1,221,335` tokens (`2.33x` of 524K) left tight headroom beyond 2 concurrent full sessions, so we applied indexer workspace reduction + CUDA graph capture cap + `--gpu-memory-utilization 0.85` (`vllm-ernie` `57a0534ba`, standalone image `spark-ernie55:57a0534ba`). Checked for Engram presence and confirmed `ERNIE-5.5-Flash-Preview` does not use Engram (`0 GiB`).
- **Changes applied**:
  1. `vllm/v1/attention/backends/mla/indexer.py` `get_max_prefill_buffer_size`: When `max_model_len > 65536`, applied `min(40, max(2, min(max_num_seqs, 4)))` multiplier instead of `max_model_len * 40` (`workspace 3.33 GiB -> 1.51 GiB`, reclaiming `+2.49 GiB` of 524K prefill buffer while preserving `<= 64K` behavior).
  2. [tp2.sh](../../scripts/tp2.sh): `--compilation-config '{"max_cudagraph_capture_size": 64}'` (12 graphs `1..72`, keeping `FULL_AND_PIECEWISE`) + `--gpu-memory-utilization 0.85`.
  3. Diagnosed worker `OOMKilled` during startup at `0.88`/`0.85` caused by an 8448-token `sparse_mla_sm120_decode_dsv4` autotune spike (~9~10 GiB) in `kernel_warmup.py` -> since `flashinfer_sparse_mla_warmup.py` already loads the 12 production decode caches, added `-e VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=sparse_mla_sm120_decode_dsv4`, eliminating the memory spike and ~3.5 minutes of startup delay.
- **Measured results (`spark-ernie55:57a0534ba`, `DEV_TREE=0 DEV_UNFREEZE=0`)**:
  - KV cache memory: **`18.62 GiB` (head) / `17.43 GiB` (worker)**, GPU KV pool **`2,216,300` tokens (`4.23x` of `524,288` tokens, `+81.5%` over `1,221,335`)**.
  - Avg ~`554,075` tokens across 4 concurrent sessions (capable of holding 4 concurrent full 524K sessions), avg ~`277,037` tokens across 8 concurrent sessions.
  - Steady OS free memory (`MemAvailable`): head `8.5 GiB`, worker `9.4~9.5 GiB`, both nodes `OOM=false Exit=0`.
  - Verification results: `bench_ernie.py` `decode-code T=0` `70.4 tok/s` (`acc=4.00`), `decode-ko T=0/T=0.6` `51.0 / 52.7 tok/s`, `decode-en T=0` `45.9 tok/s`; `/metrics` measured `PF-8016` (`pt=7,956`) `vllm_pf 2,236.9 ms` (`3,556.7 tok/s`), `8-way concurrency` `8/8` HTTP 200 (`1.23s`), `64K needle` (`pt=68,382`) `25.99s` exact match (`739184-BLUE-CEDAR-64K`), 0 TileLang JIT/errors during inference.
  - `sanity.py` (`--effort low`): `5/6` passed (only `vat_entry` differed in Korean phrasing for "input VAT" under `--effort low`; numerical calculations and debit/credit journal entries were consistent).
