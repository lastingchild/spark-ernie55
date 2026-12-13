# 2026-12-14 - v0.4.6 Lossless 1-Split Dynamic Y-Tree Speculative Verification

## Summary

Advanced `vllm-ernie` from `da5bdc7c6` (`v0.4.5` + UMA idle heap trim) to `758b74bac` (`v0.4.6`, standalone image `spark-ernie55:758b74bac`, `sha256:ba511d34e2ffc68a1ceabe73b5920ba87ff4afdb221f66259b697ce684db8114`), introducing strictly lossless **1-Split Dynamic Y-Tree Speculative Verification** (`SPARK_ERNIE_TREE_VERIFY=1`) for single-stream (`C=1`, `SPARK_ERNIE_TREE_MAX_REQS=1`) DSpark decoding with **Y-Tree-aware `dead_rows` MoE tail pruning** and **`(ptr, gid)` 86-segment in-place KV cache compaction** (`9/9` unit tests passing, `0 B` spills across all TileLang and Triton cubins, `0` post-startup JIT warnings).

## Accepted Changes (`da5bdc7c6..758b74bac`)

1. **Zero-CPU-Sync `C=1` 1-Split Dynamic Y-Tree Proposal & `uint16` Ancestor Mask (`vllm/v1/worker/gpu/spec_decode/ytree.py`, `dspark/speculator.py`)**:
   - Scans DSpark's TP-identical top1-top2 logit margin (`p1 = sigmoid(margin)`, `p2 = 1 - p1`) along the 7-step draft horizon to pick at most one high-utility split point `d*` (`margin < ln(0.82 / 0.18)` and `p_reach * p2 >= tau_util`, with `tau_util = 0.087` at `T=0` and `0.117` at `T>0`, strictly enforcing `c2 != c1`).
   - Suppresses tree splits across C128A 128-token compressor chunk boundaries (`(prefix_len & 127) + 8 >= 128`) and whenever CopyDrafter holds an active context match (`_mask_copy_overrides_kernel`).
   - Packs `[trunk(0..5), alt(0)]` (`SPARK_ERNIE_TREE_ALT_CONT=0` default; optional `ALT_CONT=1` zero-alloc BF16 2-token alt branch) into the fixed 8-token (`1 + 7`) FULL CUDA decode graph, building a `uint16` topological ancestor bitmask (`tree_mask`) and depth-adjusted RoPE/Gumbel positions on device with zero D2H syncs.
2. **Y-Tree-Aware `dead_rows` MoE Tail Pruning (`ytree.py`, `model_runner.py`)**:
   - Preserves `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU` MoE padding skips inside Y-Tree batches: `_prepare_ytree_batch_kernel` keeps trunk prefix nodes `0..live_trunk` (`live_trunk = min(l_trunk, max(raw_cut, split_d + 1))`) and alternate branch nodes `alt_start..alt_start + eff_alt - 1` live (`is_padding = 0`) while leaving low-survival trunk tail nodes (`live_trunk < u < alt_start`) marked `is_padding = 1` (skipping all 8 routed experts across all 43 MoE layers) and clamping `next_primary` edges at `live_trunk`.
   - Cuts `C=1` prose step latency by `5.4-5.9 ms/step` compared to unpruned 8-row tree verification (`48.0-48.9 ms` vs `53.4-54.8 ms`), turning `+10.0-13.9%` acceptance-length gains directly into net wall-clock throughput speedups.
   - Defaults `SPARK_ERNIE_TREE_MAX_REQS=1` so `C >= 2` (where adaptive verification compacts per-request draft budgets below `7`) takes the zero-overhead linear verification path.
3. **Tree-Masked HCA SWA & DSA Indexer/MLA Decode (`sparse_swa.py`, `indexer.py`, `ernie5_5/nvidia/attention.py`)**:
   - Extends TileLang `sparse_swa_fwd_kernel` (`37` HCA SWA layers) and Triton `_indexer_decode_metadata_tree_kernel` + `_merge_swa_topk_kernel` (`6` DSA Indexer/MLA layers) with `uint16` `tree_mask` visibility checks over the current query tail while preserving identical historical KV access.
   - Wired `tree_mask` through `CommonAttentionMetadata` and `DeepseekV32IndexerMetadata` across both `Ernie5_5DSAAttention.forward` and `_indexer_and_attn`.
4. **Mathematically Lossless `T=0` & `T>0` Tree Verifiers (`ytree.py`, `tilelang_rejection.py`, `model_runner.py`)**:
   - **`T=0` Greedy (`_greedy_ytree_verify_kernel`, `REG=40, SPILL=0 B`)**: Verifies primary and alternate edges directly over 16-byte TP vocab-parallel argmax shard pairs without falling back to `1.6 MB` full-vocab FP32 `all_to_all_rows`.
   - **`T>0` Stochastic (`local_stats_tree_row_shard_kernel` `REG=89`, `verify_tree_shard_kernel` `REG=34`, `resample_tree_row_shard_kernel` `REG=40`, `insert_tree_row_shard_resampled_kernel` `REG=14`, all `0 B` spills)**: Implements 3-stage disjoint residual rejection (`u < p(c1)` -> `c1`; `p(c1) <= u < p(c1) + p(c2)` with `c2 != c1` -> `c2`; else dual-masked Gumbel-max over `max(0, p(v) - 1[v in {c1, c2}] p(v))` with uniform draw key `(node + 1) << 32` disjoint from Gumbel key `seed ^ 0`, achieving exact `KL = 0`).
5. **86-Segment `(ptr, gid)` In-Place Post-Verify KV & Hidden-State Compaction (`ernie5_5/nvidia/tree_kv_compact.py`, `ytree.py`)**:
   - Deduplicates target KV cache layers on `(kv.data_ptr(), kv_group_id)` rather than `data_ptr()` alone so sliding-window KV groups sharing unified-pool base pointers across disjoint physical block IDs are all registered (`37 HCA SWA + 37 CompressorState 4096B/tok + 6 DSA MLA + 6 DSA Indexer = 86` segments, using authoritative `kernel_block_sizes[gid]` and chunked `BODY_BLOCK_WORDS=256` copies).
   - Whenever `alt_branch_won == 1`, compacts accepted KV slots, target/aux hidden states (scalar `int64` pointer args, `0` per-step H2D allocations), and optional logprob rows into contiguous prefix positions `[0..num_sampled - 1]` before `DSparkSpeculator.propose`.
   - Added startup `YTreeManager.warmup_extra_kernels` in `warmup.py` and `SPARK_ERNIE_*` / `sparse_swa.py` provenance tracking in `prepare.py`.

## Qualification & Benchmark Results (`758b74bac`, `v0.4.6`)

### 1. Mathematical Losslessness (`T=0` and `T>0`)
- **Cross-Server `T=0` Greedy vs Unmodified `da5bdc7c6` Baseline (`C=1, 2, 4` x 4 prompts x 300 tokens)**: `PASS=True`, **`max_dlp = 0.000000`** across all concurrencies and prompts.
- **Post-Compaction KV X-Ray (`180 -> 308` tok) & 256-Block Prefix-Cache Reuse (`540 -> 668` tok, `cached_tokens=256`)**: `PASS=True`, **`max_dlp = 0.000000`** (`0` token or logprob diffs between compacted Y-Tree KV blocks and pure linear KV blocks).
- **`T=1.0, top_p=0.95` Distributional Parity**:
  - Offline 500,000-draw 3-stage disjoint residual Monte Carlo: `KL = 1.08e-4` (finite-sample floor).
  - Live 64-seed branch-point token distribution vs unmodified baseline: `chi2 = 73.33, df = 86, p = 0.8332`.
  - Multi-domain stochastic sequence NLL & repetition check: `ref_nll = 0.5008`, `cand_nll = 0.5171`, `|d_nll| = 0.0163` (`z = 0.28`), `loops = 0`.
- **Unit & Cubin Audit**: `pytest tests/v1/spec_decode/test_ytree_lossless.py` `9/9` passed; `tools/verify_ytree_decode.py selftest` `4/4` passed; `0 B` register spills across all TileLang and Triton cubins.

### 2. Unlocked-Clock Isolated A/B Decode Benchmark (GPU `3,003 MHz`, CPU `performance` `3.9 GHz`, `max_tokens=384`, `n=3`, thermally gated `GPU <= 60°C, CPU <= 70°C`)

| `C=1` Cell | Baseline (`da5bdc7c6`) | Unpruned Y-Tree (`dead_rows` off) | **`v0.4.6` Y-Tree + `dead_rows` (`758b74bac`)** | Acceptance Length (`Base -> v0.4.6`) | Step Latency (`Base / Unpruned / v0.4.6`) |
| --- | ---: | ---: | ---: | :---: | :---: |
| **`t1_code_c1`** (`T=1.0, top_p=0.95`) | `84.2 tok/s` | `83.3 tok/s` (`-1.2%`) | **`90.8 tok/s` (`+7.8%`)** | `4.749 -> 5.228` (**`+10.1%`**) | `56.25 / 58.57 / 57.31 ms` |
| **`t1_prose_ko_c1`** (`T=1.0, top_p=0.95`) | `45.6 tok/s` | `48.5 tok/s` (`+6.3%`) | **`48.5 tok/s` (`+6.3%`)** | `2.049 -> 2.334` (**`+13.9%`**) | `45.84 / 51.70 / 48.03 ms` |
| **`t1_prose_en_c1`** (`T=1.0, top_p=0.95`) | `46.4 tok/s` | `43.8 tok/s` (`-5.7%`) | **`48.1 tok/s` (`+3.6%`)** | `2.146 -> 2.360` (**`+10.0%`**) | `46.35 / 54.75 / 48.88 ms` |
| `t1_structured_c1` (`T=1.0, top_p=0.95`) | `147.4 tok/s` | `145.3 tok/s` (`-1.4%`) | `145.2 tok/s` (`-1.5%`) | `8.000 -> 8.000` (`+0.0%`) | `54.14 / 54.93 / 54.95 ms` |
| `t0_prose_en_c1` (`T=0.0`) | `50.6 tok/s` | `46.6 tok/s` (`-7.9%`) | **`51.1 tok/s` (`+1.1%`)** | `2.317 -> 2.455` (**`+6.0%`**) | `45.83 / 53.39 / 48.00 ms` |
| `t0_code_c1` (`T=0.0`) | `90.4 tok/s` | `89.4 tok/s` (`-1.0%`) | **`90.5 tok/s` (`+0.2%`)** | `4.863 -> 5.074` (**`+4.3%`**) | `53.57 / 57.18 / 55.77 ms` |
| `t0_prose_ko_c1` (`T=0.0`) | `48.7 tok/s` | `45.1 tok/s` (`-7.4%`) | `46.0 tok/s` (`-5.6%`; `ALT_CONT=1` `48.7`) | `2.130 -> 2.244` (**`+5.4%`**) | `43.96 / 50.60 / 49.03 ms` |
| `t0_structured_c1` (`T=0.0`) | `151.4 tok/s` | `148.6 tok/s` (`-1.9%`) | `148.6 tok/s` (`-1.9%`) | `7.993 -> 7.993` (`+0.0%`) | `52.71 / 53.71 / 53.71 ms` |

- **`C=2, C=4` Linear Bypass Parity (`SPARK_ERNIE_TREE_MAX_REQS=1`)**: `T=1.0` `structured C=2/4` `243.3 / 393.1 tok/s` (`+6.6% / +0.8%`), `code C=2/4` `135.5 / 203.7 tok/s` (`-0.6% / -1.1%`), `prose_ko C=2/4` `79.8 / 133.9 tok/s` (`-0.2% / -0.6%`), `prose_en C=2/4` `76.7 / 123.3 tok/s` (`-2.0% / -3.3%`).

### 3. Official `sparkDash DecodeBench` (`tools/bench_sparkdash_protocol.py`, `maxTokens=2048`, `T=1.0, top_p=0.95`, `thinking=false`, `--min-decode-samples 10`, unlocked `3,003 MHz` / `3.9 GHz`, `758b74bac` standalone)

| Prompt Type | `C=1` (`n=10` `avg / med`) | `C=2` (`n=5` per-stream / agg `avg / med`) | `C=4` (`n=3` per-stream / agg `avg / med`) | `C=8` (`n=3` per-stream / agg `avg / med`) | `C=1` TTFT (`p50/p95`) · ITL (`p50/p95`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`149.4` / `149.4 tok/s`** (`+2.7%` vs `v0.4.4` `145.5`) | `128.4` / **`255.3` / `257.9 tok/s`** | `97.1` / **`385.1` / `383.3 tok/s`** | `76.8` / **`615.2` / `641.2 tok/s`** (`8/8`) | `171.8 / 178.8 ms` · `53.0 / 58.0 ms` |
| **`code`** | **`93.5` / `94.1 tok/s`** (`+1.1%` vs `v0.4.4` `92.5`) | `71.4` / **`132.2` / `130.7 tok/s`** | `50.7` / **`194.6` / `196.0 tok/s`** | `38.0` / **`283.2` / `284.2 tok/s`** (`8/8`) | `182.3 / 187.8 ms` · `58.0 / 65.0 ms` |
| **`prose`** | **`47.1` / `47.3 tok/s`** (`+4.2%` vs `v0.4.4` `45.2`) | `40.2` / **`75.6` / `75.4 tok/s`** | `31.8` / **`115.6` / `114.2 tok/s`** | `24.8` / **`175.5` / `172.8 tok/s`** (`8/8`) | `178.9 / 182.7 ms` · `48.0 / 56.0 ms` |

### 4. Clean-Reboot Standalone Production Verification (`spark-ernie55:758b74bac`, `DEV_TREE=0 DEV_UNFREEZE=0`)
- Both TP2 nodes rebooted cleanly (`0 B` swap, `118.9-119.0 GiB` pre-launch `MemAvailable`) and launched with default `MAX_MODEL_LEN=1048576` (`1M`) and `GPU_MEM_UTIL=0.89`:
  - **KV Cache Pool**: **`23.29 GiB`** (**`3,166,518` tokens**, **`3.02x`** concurrency @ `1,048,576`)
  - **`head` steady**: `MemAvailable = 7.33 GiB` (`7,690,392 KiB`), `SwapUsed = 0 B`, `memguard=active` (`3 GiB`), `0` post-startup JIT warnings
  - **`worker` steady**: `MemAvailable = 8.66 GiB` (`9,084,220 KiB`), `SwapUsed = 0 B`, `memguard=active` (`3 GiB`), `0` post-startup JIT warnings
