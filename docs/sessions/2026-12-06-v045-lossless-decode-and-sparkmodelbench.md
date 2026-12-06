# 2026-12-06 - v0.4.5 Lossless Decode & UMA Suite and SparkModelBench Qualification

## Summary

Advanced `vllm-ernie` from `48e146bc1` (`v0.4.4`) to `2d5a07220` (`v0.4.5`, standalone image `spark-ernie55:2d5a07220`, `sha256:2495fc191cd8c72a0f2b27150eb4141e84490f5e8ed96b1599651c9c360a1695`) with strictly lossless decode kernel fusions, GB10 register/tile tuning, a critical UMA `prompt_logprobs` allocator fix, and wire/speculative bugfixes (`17/17` unit tests passing, `0 B` spills across all cubins, `0` post-startup JIT compilations). Qualified `v0.4.5` end-to-end on [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) (`protocol v2`, `TP=2 · 256 GB Class`, `ENABLE_FLASHINDEXER=0` lossless exact 64-head DSA indexing across all depths through `262,144`), achieving **`98.2 / 100.0` SparkIndex** with `0` harness errors.

## Accepted Changes (`48e146bc1..2d5a07220`)

1. **Wire & Speculative Decoding Correctness (`007a5cc22`)**:
   - Ported `0874` (`TileLangConfidenceHead` declares configured `num_speculative_tokens=7` calibration kernel at warmup), `0871` (`DSparkSpeculator._can_replay_truncated_graph` allows dynamic-depth `FULL` CUDA graph replay when `draft_logits is None`), `#1342` (Anthropic `/v1/messages` honors `thinking: {"type": "disabled"}`), and `#1356` (`get_prompt_logprobs_token_ids` slices padded `query_start_loc[:idx_mapping.shape[0] + 1]` under CUDA graph padding).
2. **Lossless ERNIE 5.5 DSpark & mHC Decode Kernel Suite (`f526d3d31`, `1065f615b`)**:
   - **`ernie_ctx_kv_3layer` (`vllm/models/ernie5_5/nvidia/dspark_kernels.py`)**: Fuses the 3-layer DSpark context SWA RMSNorm + RoPE + FP8 E4M3 quantization + KV cache page write into a single zero-spill TileLang kernel (`REG=47..48`, `0 B` spills) using `T.StridedTensor` with explicit 64-bit `kv_block_stride` for ERNIE's grouped byte-packed KV cache pool (`0` byte diffs vs 3-call reference, cutting 3-layer context front `0.214 -> 0.056 ms`).
   - **Fused DSpark Activation & Residual Helpers**: Added zero-spill TileLang `join_columns_and_cast_mxfp8` (`REG=28`), `expand_anchor_and_mask_bf16` (`REG=16`), `pack_pair_flat_bf16` (`REG=14`), `add_pair_bf16` (`REG=18`), and `gather_block_anchors` (`REG=8..10`), plus added `dspark_kernels.py` to TileLang provenance roots in `prepare.py`.
   - **`DSpark main_proj` `(2048, 12288)` & `(4096, 12288)` `DECODE_FP8_CONFIGS` (`gemm.py`)**: GB10 sweep promoted `block_N=32, block_K=256, num_stages=4` (`bm=16,32,48`) and `num_stages=3` (`bm=64`), cutting `main_proj` `171.7 -> 162.5 us` (`-9.2 us`).
   - **`mhc_fused_bm_decode` `block_m=2` (`dspark_kernels.py`)**: Lowered default `block_m` from `4` (`REG=118`) to `2` (`REG=79`, `0 B` spills, `torch.equal=True`), doubling CTA occupancy at small `M` (`96` CTAs at `M=8`) and cutting cold-DRAM latency `43.5 -> 23.9 us` (`M=8`), `64.0 -> 40.5 us` (`M=40`), and `73.5 -> 48.4 us` (`M=56`), while also winning under concurrent L2-prefetch contention.
3. **Fixed 128-Row Padded `prompt_logprobs` Chunking (`2d5a07220`)**:
   - Pre-flight 32K `fidelity` testing (`46` variable-length `710..850`-token chunks + `32K` continuous doc via `/v1/completions` `echo=true, logprobs=1`) exposed PyTorch CUDA caching allocator segment stranding: under `CHUNK_SIZE=1024`, ascending per-request row counts (`712 -> 735 -> 749 -> ... -> 1024`) each allocated non-reusable `[rows, vocab]` FP32 `local` + `all_gather` buffers (`~450-640 MiB` per shape), stranding `3.5-3.9 GiB` on GB10 UMA and tripping the `3.0 GiB` steady `memguard` (`2.43 GiB` on head).
   - Fixed `compute_prompt_logprobs_with_chunking` (`vllm/v1/worker/gpu/sample/prompt_logprob.py`) to project in fixed `CHUNK_SIZE = 128` (`ROW_TILES[-1]`) slices, padding any partial tail `< 128` into a reusable `128`-row buffer and slicing `logits[:n]` (`del logits` per iteration), plus cast `float16/bfloat16` inputs to `float32` before `_multimax_kernel` in `Ernie5_5ParallelLMHead.multimax`.
   - Every `logits_fn` call now reuses a single `[128, vocab]` FP32 block (`~96 MiB` total) while executing the exact same `ROW_TILES[-1]=128` kernel (`100%` bit-exact). During full short + 32K `fidelity`, `head` `MemAvailable` stayed `>= 4.20 GiB` and `worker` `>= 5.56 GiB` (`+1.20 GiB` above `memguard`, `0` non-finite).

## Rejected Candidates (Recorded in `docs/rejected.md`)

| Candidate | Measured Outcome | Reason |
| --- | --- | --- |
| HALOps fused DSA Indexer (`baidu/vLLM-ERNIE#23`) | Excluded before runtime | Requires SM100 `tcgen05` + TMEM (`SUPPORTED_ARCH_MAJOR = 10`); GB10 is SM121 (`major = 12`) |
| CopyDrafter geometric survival yield (`sum p^j`) | `copy-edit T=0` regressed `-14.1%` (`143.6 -> 123.4 tok/s`, `mean_draft=6.99`) | Geometric sum caps `8`-token prior (`6.40`) below confident 7-step DSpark (`6.4..7.0`), suppressing CopyDrafter |
| 4 KiB kernel Contiguous CUDA Pool (`spark-ds41f#1348`) | KV cache shrank `-2.49 GiB` (`24.51 -> 22.02 GiB`, `-10.2%`), boot `+14 s` | Permanent `79.5 GiB` anchor + `2.86 GiB` allocator slack cuts KV budget; `direct_loader` sponge + `DEFRAG_BEFORE_START=1` already preserves `24.51 GiB` KV |
| Opt-in Near-Tie acceptance (`spark-ds41f#1211`) | Reverted (`thinking=True` `+48..72%`, non-lossless) | Alters target sampling distribution toward greedy; excluded by lossless-only policy |
| `wo_a` `(1024, 4096, groups=4)` `block_K=256` sweep | Stock `bn=64, ns=2, th=128` (`52.6..57.5 us`) tied/beat all `ns=3/4, th=256` | `64` CTAs across `48` SMs already saturates occupancy |

## Qualification & SparkModelBench Results (`2d5a07220`, `v0.4.5`)

### 1. Lossless Integrity & Paired Decode Checks
- **Standalone Boot (`DEV_TREE=0 DEV_UNFREEZE=0`)**: `Available KV cache memory: 24.51-24.54 GiB` (`3,364,861-3,369,036` tokens, `3.21x` @ `1,048,576`), `35` compact FULL CUDA graphs, `head` idle `6.11 GiB`, `worker` idle `7.64 GiB`, `0` post-startup JIT warnings on both ranks, `0 B` spills across all cubins (`tools/check_spills.py`).
- **Batch Invariance & Quality Gate**: `verify_c4_m64.py` `OVERALL_M64_C4_PASS=True` (`worst_max_dlp=0.000000` across `C=1..4, seq>128`); `quality_gate.py` (`256` tok) `mean_ppl=1.2860` (`KL p50/p95/max = 0.00000/0.00000/0.00000`, `loops=0/10`); `pytest` `17/17` passed on `tests/v1/spec_decode/test_v045_lossless_bugfixes.py`.
- **Paired Decode Gains (`DecodeBench` & `bench_ernie`, unlocked `3,003 MHz` / `3.9 GHz`)**: `p50` ITL dropped `-0.3..-0.9 ms` across `C=1, 2` cells (`code C=2` `127.3 -> 135.4 tok/s` `+6.4%`, `structured C=4/8` `399.4 / 632.9 tok/s`, `bench_ernie decode-code T=0` step `52.7 -> 52.1 ms`, `decode-ko T=0.6` `56.9 -> 62.6 tok/s`, `prefill-8k` `3,973.2 tok/s`).

### 2. Full 7-Lane SparkModelBench v2 Run (`ENABLE_FLASHINDEXER=0` Lossless)
Executed uninterrupted from a dedicated non-ERNIE Docker client host against clean-rebooted unlocked TP2 (`API_PORT=8199`, `DEV_TREE=0 DEV_UNFREEZE=0 ENABLE_FLASHINDEXER=0`, `suite 3d80dc355413`, `SHA256SUMS` `28/28` verified, `errors={}`, `leaderboard/build.py --check` passed):

- **SparkIndex Composite**: **`98.2 / 100.0`**
  - `quality`: **`23.3 / 25.0`** (`11/12` RigMark Quality in `327.20 s` + `15/15` decode gates; passed `python-expiry`, `node-idempotency`, `go-worker-pool` incl. `-race` & `gofmt`, `go-transfer-ledger` incl. `-race` & `gofmt`, `stock-transfer`, `payment-recovery`, `ticket-routing`, `evidence-revisions`, `multilingual-evidence`, `long-context-retrieval`, `security-boundary`; exploratory `statement-redact` passed `public` and missed `hidden-1/2`)
  - `fidelity`: **`20.0 / 20.0`** (`24/24` 2-hop needles `16K-128K` in `112.87 s` + `1.36826` short NLL over `22,218` tok + `0.61846` 32K NLL over `29,060` tok, `0.94334` overall NLL / `PPL 2.57`, `0` non-finite in `29.31 s`)
  - `c4`: **`20.0 / 20.0`** (`32.81 s` median wall across `32.18 / 33.07 / 32.81 s`, `0.94 s` max visible gap, `True` full streams on all rounds)
  - `prefill`: **`14.9 / 15.0`** (`8K / 32K / 64K / 128K / 256K` cold `4,046.53 / 4,092.74 / 3,956.95 / 3,652.72 / 3,123.52 tok/s` with `0` cached tokens verified; replay `0.28 / 0.29 / 0.32 / 0.41 / 0.60 s`, `27.8x` speedup @ `32K`)
  - `decode`: **`12.0 / 12.0`** (`code 99.78` · `prose 47.27` · `structured 120.00 tok/s`, `15/15` gates)
  - `concurrency`: **`8.0 / 8.0`** (`C=1/2/4/8` code `66.29 / 93.77 / 142.02 / 224.01 tok/s` aggregate, `0.24-0.75 s` stream TTFT)
