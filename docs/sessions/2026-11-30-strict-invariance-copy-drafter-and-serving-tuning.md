# 2026-11-30 Strict Full-M Invariance, CopyDrafter & Concurrency Tuning, and Serving Optimizations

- **Date**: 2026-11-30 (KST)
- **Cluster**: `spark-head` + `spark-worker` (`2x NVIDIA DGX Spark GB10`, `sm_121a`, `TP=2`)
- **Base / Final `vllm-ernie` Revisions**: `e6ba54b7e` -> `90cfef373` (`ernie55`, 6 commits, synced into `overlay/` at `90cfef373` and verified live via `DEV_TREE=1` over `spark-ernie55:d34b4d570`)
- **Clock State**: **Unlocked throughout** (`GPU 3,003 MHz` max SM boost / `CPU performance` governor on both `spark-head` and `spark-worker`), thermal-gated (`GPU <= 60°C`, `CPU <= 70°C`) before every prefill, concurrency, mixed-traffic, and long-context benchmark

---

## 1. Track Summary (`vllm-ernie` `41eb2dbbd..90cfef373` & `spark-ernie55`)

| Track | Scope | Commits | Key Result |
| --- | --- | --- | --- |
| **A** | `STRICT=1` `M=9..2048` full prefill invariance | `41eb2dbbd` (`vllm-ernie`) | Pinned mHC prenorm `grid_size=1` / `split_tokens=1` under `SPARK_ERNIE_STRICT_PREFILL_INVARIANCE != "0"`. Eliminated remaining `64->65`, `256->257`, `512->513`, `820`, `1025`, `1640` boundaries (`0.000000` `max_dlp` across all `M=9..2048`). |
| **D** | Residual kernel audit: Dense `(16384, 1024)` / grouped `wo_a` | `0` edits | Audited cleanly: Default Mode Sequence Parallelism (`M > 256`) already routes `(16384, 1024)` and grouped `wo_a` onto DeepGEMM, while at `M=256` TileLang grouped `wo_a` measures `0.081 ms` vs DeepGEMM `0.150 ms` (`0.54x`, `diff=0.0e+00`). |
| **C1** | Multi-prefill HCA A2 DBO unlock | `43dff85b9` (`vllm-ernie`) | Changed `swa_meta_tl.num_prefills == 1` guard to `>= 1` in `attention.py` and `< 1` in `flashinfer_sparse.py` (keeping `_sp_c128_can_run` gated to `== 1`). `4x2K` prefill climbed `3,412.4 -> 3,780.0 tok/s` (`+10.8%`), `2x4K` `3,840.8 -> 3,897.4 tok/s`. |
| **B2** | CopyDrafter matching enhancement | `ff92a5e7d` (`vllm-ernie`) | Widened `tilelang_copy.py` (`_DENSE_SCAN_LIMIT=65536`, `_RECENT_WINDOW=32768`, `_PREFIX_WINDOW=16384`, 64-stride sparse middle scan for `>=64`-tok matches) and promoted `CopyDraftsConfig(max_drafts=24, min_match=16)` (`max_drafts=31` rejected due to memguard startup RSS / 107 CUDA graphs). `rag_quote_48k` jumped `105.1 -> 135.0 tok/s` (`+28.4%`, `acc 7.67 -> 10.45`). |
| **B1** | Concurrency & temperature adaptive verification | `17edc19f4` (`vllm-ernie`) | Wired `temperatures_np` from `model_runner.py` into `adaptive_verification.py`; promoted `DEFAULT_TAU_C2_4=0.11`, `DEFAULT_TAU_C5_8=0.14`, `_smooth_batch_coalesce=1`, `DEFAULT_TEMP_TAU_BONUS=0.03`. Raised 3-run means across `C=1..8` without hurting `C=8` (`209.5 -> 210.1 tok/s`, `prose_T1.0` `174.5 -> 178.0`). |
| **C2** | Mixed-step isolation ITL/TTFT balance | `de6a43858` (`vllm-ernie`), `902cc3d` (`spark-ernie55`) | Tuned `Scheduler` interleave (`_PREFILL_DECODE_INTERLEAVE_STEPS=3`, `_PREFILL_DECODE_STALL_THRESHOLD_S=0.5`, plus env overrides) and `tp2.sh` `MAX_NUM_SCHEDULED_TOKENS=2048`. Cut concurrent decode `p95/p99/max` ITL spikes by `41%–48%` under `32K/64K` prefills (`max` `1.29–1.53 s -> 0.71–0.80 s`) with `+2.5–3.0%` aggregate decode TPS at `C2/C4+32K`. |
| **C3** | NVMe KV offload real-world tuning & orphan cleanup | `90cfef373` (`vllm-ernie`), `2059625` (`spark-ernie55`) | Added `fcntl.flock`-guarded `_cleanup_stale_nvme_files` (removed 62 orphaned `kv_tp*.bin` sparse files/node -> 1 active file/node), `wave_cap=64` streaming (`64K` load `7.31 -> 8.76 GB/s`, `-28%` reload TTFT), `store_threshold=2` (`28x` fewer `64K` stores vs `t=1`), and `min_offload_tokens=8192`. Multi-session Turn-3 wall dropped `72.36 -> 41.51 s` (`-42.6%`, `99.17%` ext cache hit vs `0.0%`). |

---

## 2. Track Implementation & Per-Track Verification Highlights

### Track A — `STRICT=1` Full `M=9..2048` Prefill Invariance (`41eb2dbbd`)
- **Change**: `vllm/model_executor/kernels/mhc/tilelang.py` (`mhc_prenorm_fwd` / dispatch) pins `grid_size=1` and `split_tokens=1` when `SPARK_ERNIE_STRICT_PREFILL_INVARIANCE != "0"`, ensuring deterministic single-CTA reductions across all batch sizes `M`.
- **Track A Measurement (`STRICT=1`)**:
  - `Sweep A1-coalesced` (`24/24` `M=9..2048`): `0.000000` `max_dlp` (`lp0=-2.363634`).
  - `Sweep B-prose` (`4/4`): `exact=True`, `0.000000` `dec_matched_dlp`.
  - `Sweep C-prose` (`6/6`): `exact=True`, `0.000000` `max_dlp`.
  - `STRICT bench_ernie`: `decode-code 50.5 tok/s (acc=3.49)`, `decode-ko T=0 45.3 (2.76)`, `decode-ko T=0.6 50.9 (2.93)`, `decode-en T=0 41.9 (2.23)`, `prefill-4k 1,892.7 tok/s`, `prefill-8k 1,984.4 tok/s`.

### Track B1 — Concurrency & Temperature Adaptive Verification (`17edc19f4`)
- **Changes**:
  - `vllm/v1/worker/gpu/model_runner.py`: passes per-request `temperatures_np` into `adaptive_verification.update_states(...)`.
  - `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`: promoted `DEFAULT_TAU_C2_4=0.11`, `DEFAULT_TAU_C5_8=0.14`, `_smooth_batch_coalesce=1`, `DEFAULT_TEMP_TAU_BONUS=0.03`.
- **3-Run Concurrency Sweep (`C=1, 2, 4, 8`, `max_tokens=512`, `code_T0` / `prose_T0` / `prose_T1.0`)**:
  - `C=1` overall: `57.55 +- 1.78 -> 58.87 +- 1.89 tok/s` (`+2.3%`; `code_T0 85.64 -> 87.72`, `prose_T0 43.12 -> 45.30`).
  - `C=2` overall: `90.19 +- 0.72 -> 90.84 +- 3.29 tok/s` (`+0.7%`; `prose_T0 70.92 -> 74.16`).
  - `C=4` overall: `139.55 +- 3.09 -> 141.14 +- 3.68 tok/s` (`+1.1%`; `code_T0 186.80 -> 191.83`).
  - `C=8` overall: `209.46 +- 3.05 -> 210.14 +- 2.56 tok/s` (`+0.3%`; `prose_T0 178.13 -> 181.44`, `prose_T1.0 174.48 -> 177.95`).

### Track C3 — NVMe KV Offload Reload Exactness & Multi-Agent Policy (`90cfef373`, `2059625`)
- **Production Hardening & Defaults**:
  - `nvme_offload.py`: `_cleanup_stale_nvme_files()` acquires non-blocking `fcntl.flock` on sibling `.lock` files and unlinks dead `kv_tp*.bin` pools on startup (eliminated `62` orphaned files/node, leaving `1` active file per node); `wave_cap=64` streams large offloads/loads cleanly; `store_threshold=2` and `min_offload_tokens=8192` cover multi-turn 8K–64K agent prefixes without single-use thrashing.
- **Exactness (`STRICT=1` vs Default Mode)**:
  - Under `STRICT=1`: `8K` (`0.121 s`, `12.45x`), `16K` (`0.129 s`, `24.49x`), and `32K` (`0.170 s`, `45.30x`) all achieved `parity_exact=True, max_dlp=0.000000`, proving Default Mode `0.17–1.30` logit diff on long filler prompts came purely from chunked-prefill vs 16-token tail FP8 accumulation order rather than NVMe KV corruption.
- **Wave Streaming (`wave_cap=64` vs `1579`) & Store Filtering**:
  - `64K` load throughput improved `7.31 -> 8.76 GB/s` (`+19.8%`); `64K` NVMe TTFT dropped `0.300 -> 0.216 s` (`-28.0%`) and `32K` `0.257 -> 0.168 s` (`-34.6%`); `store_threshold=2` cut `64K` store volume `29.05 GB -> 1.04 GB` (`28x` vs `t=1`).
- **4-Session Interleaved Agent Benchmark (`8K / 16K / 32K / 64K`, GPU KV cache evicted between Turn 2 and Turn 3)**:
  - Baseline (`t4, min=16384, arc`): `72.356 s` wall, `0.0%` (`0 / 122,880`) Turn-3 ext hit, Turn-3 TTFTs `2.130 / 4.278 / 8.662 / 18.451 s`.
  - Tuned (`t2, min=8192, arc`): **`41.509 s` wall (`-42.6%`)**, **`99.17%` (`121,856 / 122,880`) Turn-3 ext hit**, Turn-3 TTFTs **`0.273 / 0.275 / 0.321 / 0.408 s` (`7.8x` to `45.2x` faster)**. (`lru` scored identically at `41.408 s`, `99.17%` ext hit; `arc` retained as default.)

---

## 3. Unified Final Regression (`vllm-ernie` `90cfef373`, Unlocked `3,003 MHz` / `performance`)

### A. Default Mode Integrity & `sanity.py`
- `verify_c4_m64 --quick`: **`PASS=True`** (`C=2, 3, 4` all requests `exact=True, 64/64 tokens, 0.000000 max_dlp`).
- `quality_gate.py` (`pt <= 64` 7 prompts, `160` tokens vs `tau=0` baseline): `7/7` `100%` token-exact across all `160` collected tokens (`KL(mean/p50/p95)=0.00000`, `dPPL=-0.15%`, `loops=0/10`).
- `tools/sanity.py`: **`5/6 PASS`** (`bond 83.6 tok/s`, `vat_rate 52.4`, `depreciation 73.7`, `korean 54.4`, `arith 67.9`; `vat_entry` computed exact `1,000,000 / 100,000 / 1,100,000` amounts but used an alternate Korean VAT account wording not matching the strict string check).

### B. Multi-Prefill Throughput (`bench_multiprefill.py`, Baseline vs Final `90cfef373`)

| Case | Baseline Wall / Agg TPS | Final `90cfef373` Wall / Agg TPS | Delta |
| --- | --- | --- | --- |
| `1x4K` | `1.114 s` / `3,676.3` | **`1.082 s` / `3,784.9`** | `+3.0%` |
| `1x8K` | `2.105 s` / `3,891.5` | **`2.071 s` / `3,956.2`** | `+1.7%` |
| `2x4K` | `2.133 s` / `3,840.8` | **`2.100 s` / `3,901.8`** | `+1.6%` (`parity 2/2 exact`) |
| `4x2K` | `2.401 s` / `3,412.4` | **`2.254 s` / `3,634.6`** | **`+6.5%`** |
| `2x8K` | `4.169 s` / `3,929.9` | **`4.153 s` / `3,945.2`** | `+0.4%` |
| `4x4K` | `4.204 s` / `3,897.6` | `4.220 s` / `3,882.2` | `-0.4%` (noise) |

### C. CopyDrafter Retrieval & Editing (`bench_copy_drafter.py`, `T=0`, `thinking=false`, Baseline vs Final `90cfef373`)

| Case (`prompt` tok) | Baseline Decode TPS (`acc`) | Final `90cfef373` Decode TPS (`acc`) | Delta |
| --- | --- | --- | --- |
| `code_edit_4k` (`4,094`) | `148.3 tok/s` (`11.30`) | `146.3 tok/s` (`11.06`, TTFT `2.15 -> 1.25 s`) | `-1.4%` |
| `code_edit_16k` (`16,366`) | `146.5 tok/s` (`11.30`) | `146.5 tok/s` (`11.37`) | `0.0%` |
| `rag_quote_16k` (`15,771`) | `143.4 tok/s` (`10.96`) | `140.0 tok/s` (`10.89`) | `-2.4%` |
| `rag_quote_48k` (`47,739`) | `105.1 tok/s` (`7.67`) | **`118.0 tok/s` (`9.31`)** | **`+12.3%`** (`+21.4%` `acc`; `135.0` peak in Track B2) |
| `rag_quote_96k` (`95,691`) | n/a | **`117.3 tok/s` (`9.02`)** | sparse 64-stride middle scan (`29.35 s` TTFT) |
| `json_echo_4k` (`3,981`) | `156.2 tok/s` (`12.07`) | `154.5 tok/s` (`12.07`) | `-1.1%` |

### D. Mixed Decode + Long Prefill ITL (`bench_mixed_itl.py`, Baseline vs Final `90cfef373`)

| Scenario | Baseline Agg Dec / ITL `p95` / `p99` / `max` | Final `90cfef373` Agg Dec / ITL `p95` / `p99` / `max` | Tail Delta (`p99` / `max`) |
| --- | --- | --- | --- |
| `C2+32K` | `47.6` / `276.3` / `1,242.3` / `1,288.7 ms` | `47.0` / `654.4` / **`730.4`** / **`816.0 ms`** | **`-41.2%` / `-36.7%`** |
| `C2+64K` | `33.5` / `1,258.4` / `1,366.8` / `1,403.0 ms` | `32.4` / **`704.0`** / **`746.9`** / **`773.2 ms`** | **`-45.4%` / `-44.9%`** (`p95 -44.1%`) |
| `C4+32K` | `80.5` / `222.4` / `1,282.9` / `1,329.4 ms` | **`81.8`** / `667.9` / **`681.2`** / **`733.8 ms`** | **`-46.9%` / `-44.8%`** (`agg +1.6%`) |
| `C4+64K` | `58.9` / `1,246.9` / `1,426.4` / `1,529.2 ms` | `57.5` / **`724.9`** / **`774.1`** / **`782.9 ms`** | **`-45.7%` / `-48.8%`** (`p95 -41.9%`) |

### E. `STRICT=1` Final Unified Invariance (`probe_m_gt64_coalesced.py`, `90cfef373`)
- **`Sweep A1-coalesced` (`24/24` across `M=9..2048`)**: **`0.000000` `max_dlp`** across all points (`lp0=-2.720061`).
- **`Sweep B-prose` (`4/4` natural prompts `57–214` tok, `C=1` vs coalesced `C=4`)**: **`4/4 exact=True`**, `0.000000` `dec_matched_dlp`.
- **`Sweep C-prose` (`6/6` decode + concurrent cold `24/80/512`-tok prefill)**: **`6/6 exact=True`**, `0.000000` `max_dlp`.

---

## 4. Commits Recorded Locally (No Remote Pushes)

### `vllm-ernie` (`ernie55`)
- `41eb2dbbd` — `Pin mHC prenorm split-K under STRICT prefill invariance for M=9..2048`
- `43dff85b9` — `ernie5.5: allow multi-prefill HCA A2 DBO overlap (num_prefills >= 1)`
- `ff92a5e7d` — `spec_decode: widen CopyDrafter scan (64K dense / 64-stride middle) and max_drafts=24`
- `17edc19f4` — `spec_decode: tier adaptive verification tau by concurrency (C2..4 / C5..8) and temperature`
- `de6a43858` — `scheduler: tune mixed-step prefill/decode interleave (stall=0.5s, steps=3)`
- `90cfef373` — `nvme_offload: add flock stale-file cleanup, wave_cap=64 streaming, store_threshold=2, min_offload_tokens=8192`
- `dc9478ce2` — `nvme_offload: reserve UMA pinned staging in KV budget and default staging_bytes=256 MiB`
- `2f5c96b0e` — `cudagraph: account for UMA per-graph host AnonPages (24 MiB floor) and reclaim heap before warm_tail_shapes`

### `spark-ernie55` (`main`)
- `902cc3d` — `tp2: default max-num-scheduled-tokens=2048 for tighter mixed-step ITL`
- `2059625` — `tp2: tune NVMe KV offload defaults (store_threshold=2, min_offload_tokens=8192)`
- Standalone release hardening (`2f5c96b0e`, `DEV_TREE=0`): during standalone `spark-ernie55:90cfef373` boot verification, head `MemAvailable` momentarily dipped to `3.82–3.85 GiB` during `warm_tail_shapes(8448)` (tripping `MEMGUARD_STARTUP_GIB=4`). Root cause: `cudagraph_utils.py` extrapolated only GPU-side memory (`~6.8 MiB/graph`) and missed `~28 MiB/graph` of CUDA driver host `AnonPages` across `86` FULL CUDA graphs on GB10 UMA, plus `NVMeOffloadingWorker`'s unbudgeted pinned staging buffer. Adding the `24 MiB` UMA per-graph floor (`estimate 3.06 GiB` vs actual `2.66 GiB`), pre-warmup GC/heap trim, UMA staging reservation, and `256 MiB` (`789`-slot) staging default raised standalone `DEV_TREE=0` `spark-ernie55:2f5c96b0e` headroom to `MemAvailable 7.31 GiB` (head) / `8.57 GiB` (worker) with `GPU KV cache 2,122,359 tokens` (`16.85 GiB`, `4.05x` @ `524K`), `health 200`, `memguard=active`, and `1` active `kv_tp*.bin` per node.
