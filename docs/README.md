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
| 2026-11-30 | `9234ac711` | `C2+64K` pre `3,187 tok/s` (`ITL p95 653.0 ms`), `C4+64K` `3,134 tok/s` (`ITL p95 663.1 ms`); `4x25K` `3,579` · `2x100K` `3,573` · `292K` + decode `2,819.7 tok/s` (`103.75 s`) | Active decode during `292K` prefill: `ITL p50/p95/max = 56.0/681.5/696.4 ms` | SM120 FlashIndexer (`8->16` zero-pad) gated to `>= 262,144` KV tokens (`SPARK_ERNIE_FLASHINDEXER_MIN_KV_LEN=262144`) + 1M indexer `2x` buffer cap; promoted default `524K + 262K FlashIndexer + GPU_MEM_UTIL=0.87` (`2,322,800` KV tok = `4.43x` @ 524K, head idle `MemAvailable 5.91 GiB`, min `4.39 GiB` during `292K` + decode, `quality_gate` `10/10 exact` `KL=0.00000`; [session log](sessions/2026-11-30-prefill-optimization.md)) |

Detailed numbers and conditions = `sessions/`. Next target = [plans/2026-11-28-5k-prefill-decode-update-plan.md](plans/2026-11-28-5k-prefill-decode-update-plan.md) (8K 4,700~5,150 · 16K 5,050~5,550 tok/s, decode +5~10 tok/s, KV 1.9~2.7M tok · M1~M7 memory reclamation, 1126 freeze prevention · memguard).
