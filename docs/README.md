# docs — ERNIE 5.5 Engine Development Log

All development records for this engine (images, vLLM overlay, and kernels) live here. Records for operations nodes (Spark setup, wiring, LiteLLM, etc.) live outside this repo.

| File | Contents |
|---|---|
| [model.md](model.md) | Model facts — layer structure, ERNIE-specific components, weight formats, and why ds41f kernels do not fit |
| [kernel-map.md](kernel-map.md) | Kernels running per block, source files, 8K prefill timings, and measured GB10 specs |
| [rejected.md](rejected.md) | Tried-and-rejected attempts with reasons, and lossless verification criteria |
| [overlay.md](overlay.md) | vLLM Python overlay (`overlay/vllm/`) diff breakdown against upstream base and rebase/plugin migration path |
| [sessions/](sessions/) | Session logs `YYYY-MM-DD-<topic>.md` — one per session |
| [plans/](plans/) | Plans and handoff docs (moved from Antigravity session artifacts; node names normalized to head/worker) |

## Documentation Rules

- Leave one record per work session in `sessions/`. Use KST timestamps and absolute dates instead of relative dates.
- Record commits, measured numbers, and verdicts (accepted / rejected) together. Add a row to `rejected.md` for any rejected attempt.
- Update the corresponding row in `kernel-map.md` whenever a kernel changes.
- Write new plans in `plans/` as `YYYY-MM-DD-<topic>.md`.
- Do not write node addresses or tokens (those belong in `.env.local`).

## Milestones (TP2 · 2× GB10)

| Date | Base Commit (`vllm-ernie`) | 8K prefill | Decode Korean T=0 | Notes |
|---|---|---:|---:|---|
| 11-26 | Initial graph bring-up | 6.4K 1,230 tok/s | 22.8 tok/s | b12x autotune disabled |
| 11-26 | `bfe983f0d` Phase 0~2 | 1,806 | 38.6~40.3 | KV 91.7x · DSA TileLang |
| 11-27 | `a3e37c4ca` | 2,192 | 50.1 | Fixed 3 quality gate bugs |
| 11-27 | `7d939b5ee` | 2,454 | — | Prefill loop Iter 1~6 |
| 11-27 | `6c8b6e34d` | 2,596 | 54.4 | Zero-copy `reduce_scatter_pair` |
| 11-27 | `e57e0031e` Step D2 | 1-chunk 4K 2,669 | 56.0 ms/step | 0-SM DBO |
| 11-27 | `ec0ef9995` | 1-chunk 2,738 | 49.9 tok/s (prose) | CopyDrafter · adaptive verification · KV 1.2M |
| 11-28 | `42f5b8157` Wave 1 | 3,008 | — | SP prefill DBO · HCA A2+RS |
| 2026-11-28 | `9eb4356d4` | 1-chunk 8K 3,617~3,655 (4K 3,509~3,526) | 55.8 (code 60.2) | b12x fully removed (TileLang MoE), HCA+VHA single-pass (`hca_sm120.py`), `vha_zc`, `hca_rs_sym`, `rs_direct_send` |
| 2026-11-29 | `fdad4389c` | 8K 3,397 (16K 3,355 · async) | 52.3 (T=0.6 54.0 · code 67.9) | Direct Load (`21.4s`), 2-stage `memguard` (5G/3G), 1126 `--prefill-yield short`, KV `2.18M` (`4.15x`), IEEE `tanhf`/`expf` decode SiTU + D4-1/2/3 (`dPPL=+0.10%`) |
| 2026-11-29 | `5aa73fa55` | 8K 3,377.5 (capped GPU 2000 MHz / CPU 3.0 GHz) | 59.0 (T=0.6 55.8 · code 65.7 · C=4 prose 117.4, capped) | Batch-invariant verify (`M <= 64`, `T1`–`T6`: `0.000000` diff across `C=1..4` and `tau=0/0.15/0.25`, `10/10 exact` `quality_gate`) + `DEAD_ROWS_TAU=0.15` default |
| 2026-11-29 | `fe07a200c` | 8K 3,662.9 (unlocked GPU 3,003 MHz / CPU 3.9 GHz) | ko T=0 58.5 (`code` 66.9 · `ko T=0.6` 54.7 · `en` 51.7 · `C=4` 139.6, unlocked) | Promoted ERNIE-only 7-step IRLS warm prior (`slope=0.60`, `refit=50`) on `Ernie5_5DSparkForCausalLM` (`C=1 +2.6%`, `C=2 +2.7%`, `C=4 +3.4%` vs `5aa73fa55`; `M <= 64` `0.000000` diff, `10/10 exact` `quality_gate`) |
| 2026-11-30 | `e6ba54b7e` | 8K 3,662.0 (unlocked; 16K–128K needles 3/3 ok) | `code` 67.0 · `en` 52.1 · `C=4 code` 175.7 (`Sweep C` 6/6 `0.000000`) | `M > 64` batch-invariant prefill (`PREFILL_FP8_CONFIGS`, `prefill_gate_up_threads=256`, `mHC >= 65`, `T1/T2/T5 M > 64`, mixed-step decode isolation `SPARK_ERNIE_ISOLATE_MIXED_DECODE_64=1`, opt-in `STRICT=1` flat across `M=9..256`; [session log](sessions/2026-11-30-m-gt64-batch-invariant-prefill.md)) |
| 2026-11-30 | `2f5c96b0e` (`90cfef373` bench) | 1x8K 3,956.2 · 2x4K 3,901.8 · 4x2K 3,634.6 (`+6.5%`, unlocked) | `rag_quote_48k` 118.0 (`acc=9.31`, `+12.3%`) · `C=8` 210.1 · `C4+64K` ITL p95 724.9 ms (`-41.9%`) | `STRICT=1` full `M=9..2048` invariance (`24/24`, `0.000000 max_dlp`), multi-prefill HCA A2 DBO, CopyDrafter `64K` dense + `64`-stride sparse middle scan (`max_drafts=24`), concurrency/temp-tiered adaptive verification, mixed-step interleave (`2048` chunk, `stall=0.5s`, `steps=3`), NVMe offload (`wave_cap=64`, `256 MiB` staging reserved in UMA KV budget, `store_threshold=2`, `min_offload_tokens=8192`, `flock` stale cleanup) + UMA `24 MiB`/graph host `AnonPages` accounting (`DEV_TREE=0` `spark-ernie55:2f5c96b0e`, KV `2.12M` tok, head `MemAvailable 7.31 GiB`; [session log](sessions/2026-11-30-strict-invariance-copy-drafter-and-serving-tuning.md)) |
| 2026-11-30 | `7a5943f66` | `sparkDash` 4K `3,721.3` (`+10.5%`) · 8K `3,951.1` (`+8.7%`) · 16K `4,050.8` (`+10.7%`) · 32K `4,048.1` (`+11.6%`) · 64K `3,941.3` (`+13.5%`) · 128K `3,646.0 tok/s` (`34.462 s`, **`+16.1%` / `-5.54 s`**); multi-prefill `1x4K` `4,107` (`0.997 s`) · `1x8K` `4,260` · `2x8K` `4,330 tok/s` | `code` 67.9 · `ko T=0` 55.0 · `en T=0` 52.4 (full decode parity) | Lossless prefill suite: HCA flat BF16 expand + 2-stage `BI=32` 1-sync with SMEM-coalesced 16B RDMA stores (`1.33x–1.56x`, `0` byte diffs), Layer 42 intermediate-chunk skip & final-chunk 128-row tail trim (`SPARK_ERNIE_L42_TRIM=1`) + request-private DSpark SWA (`prefill_replay_window=128`), MoE prefill-only SFU SiTU (`BLOCK_M >= 64`), DSA `both_full` copy elision, router `bm128/th256`. Frozen `DEV_UNFREEZE=0`: `quality_gate` `10/10 exact` (`dPPL=+0.00%`, `KL=0.00000`, `2408 tok`), `verify_c4_m64` `0.000000`, `16K/64K/128K` needles `3/3 PASS` (`4.37/15.95/33.85 s`; [session log](sessions/2026-11-30-prefill-optimization.md)) |
| 2026-11-30 | `beb0eac70` (`v0.3.1`) | `292K` + mid-flight short preemption: 35-tok chat TTFT **`80.40 -> 4.31 s` (`18.7x`)**, 1.5K needle **`88.81 -> 4.95 s` (`17.9x`)** | `quality_gate` `10/10 exact` (`KL=0.00000`, `dPPL=+0.00%`) | Fixed `scheduler._prefill_finishes_in_chunk` when `long_prefill_token_threshold=0` (falls back to effective step token cap so `--prefill-yield short` preempts running long prefills for newly arriving short requests), plus startup Triton JIT warmup for `_flashindexer_*` (div16 + unaligned), `_c128_compress_blocks_kernel`, and `_refit_kernel` (KV `2,355,704` tok = `4.49x` @ 524K; [session log](sessions/2026-11-30-prefill-optimization.md)) |
| 2026-11-30 | `7d591647e` (`v0.4.0`) | `1M (0.90)` `sparkDash` 4K `3,675.6` · 8K `3,974.7` · 16K `4,020.6` · 32K `4,029.0` · 64K `3,905.2` · 128K `3,625.2` · `292K` `2,928.5 tok/s` (`0%` delta vs `524K`) | `1M (0.90)` `structured` `137.6/231.3/353.9/555.7` · `code` `87.4/123.7/183.5/256.0` · `prose` `43.9/69.8/104.5/164.4 tok/s` · `rag_quote_48k` `128.2` | UMA memory reclamation (`~7.5+ GiB`/node): compact FULL decode graphs (`86 -> 32`, `-2.65 GiB`), shared PyNCCL comms + SparkNet RoCE NCCL buffer sizing (`-2.74 GiB` `/dev/zero`), DSpark `lane 1` cap (`-0.63 GiB`), decode-sized DSA/SWA/C128A/indexer buffers (`-1.56 GiB` @ 1M), `40 MiB` RoCE slots (`-256 MiB`), transient SP scratch (`-369 MiB`), `64 MiB` FlashInfer workspace (`-330 MiB`). Promoted default to **`1M (1,048,576) + GPU_MEM_UTIL=0.90`**: KV **`24.92-25.01 GiB` (`3.43-3.45M` tok, `3.27-3.29x` @ 1M / `6.56x` @ 524K, `+46%`)**, `head` boot min `4.34` / stress min `4.01` / idle `6.04 GiB`, `verify_c4` `0.000000`, `quality_gate` `10/10 exact` (`KL=0.00000`), `0` runtime JIT warnings ([session log](sessions/2026-11-30-kv-pool-memory-reclamation.md)) |
| 2026-11-30 | `76fa03d16` (`v0.4.1`) | `1M` `sparkDash` 4K `3,651.2` · 8K `3,835.1` · 16K `3,921.6` · 32K `3,943.9` · 64K `3,840.4` · 128K `3,586.3` (cal `4,248`..`3,602 tok/s`) | `1M` `structured` **`142.0/243.2/372.8/597.7`** (`ITL 104.6ms`, `+7.6%`) · `code` **`89.5/127.8/180.0/271.1`** (`142.2ms`, `+5.9%`) · `prose` **`45.4/70.3/114.0/169.1 tok/s`** (`89.7ms`) · `rag_quote_96k` `132.9` | Patched FlashInfer SM120 sparse MLA (`patches/flashinfer/0001+0002`, rebuilt offline for `sm_121a`): launches `num_splits_eff` instead of full `num_splits` (eliminates `~568K` dead CTAs/step @ 1M `C=8`) and pins online-softmax `global_sum` FMA order for bit-exact parity with stock CUDA 13.0 cubins; scaled code-pinned `cpb` to `min(num_splits, max(13, ceil(num_splits/6)))` (`13` @ 524K, `22` @ 1M -> `num_splits_eff=6`: `524K C=1` `1.22x`, `1M C=1` `1.33x`) and skipped redundant cold-boot FlashInfer sparse MLA autotune (`DSv3.2` TileLang DSA + `DSv4` code-pinned). `verify_c4_m64` `0.000000`, `quality_gate` `10/10 exact` (`KL=0.00000`, `dPPL=+0.00%`, `2408 tok`), `0` post-startup JIT warnings ([session log](sessions/2026-11-30-sm120-sparse-mla-num-splits-eff.md)) |

Detailed numbers and conditions = `sessions/`. Next target = [plans/2026-11-28-5k-prefill-decode-update-plan.md](plans/2026-11-28-5k-prefill-decode-update-plan.md) (8K 4,700~5,150 · 16K 5,050~5,550 tok/s, decode +5~10 tok/s, KV 1.9~2.7M tok · M1~M7 memory reclamation, 1126 freeze prevention · memguard).
