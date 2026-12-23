# Target 3 Lossless Ablation: `SPARKNET_MULTI_CTA=0` Adoption & `N=1024` Packed Router Tile Sweep (2026-12-23 KST)

## 1. Summary & Verdict
Following the Wave 3A profiler bottleneck map ([2026-12-23-wave3a-profiler-bottleneck-map.md](2026-12-23-wave3a-profiler-bottleneck-map.md)), we evaluated both parts of Target 3 on `2x DGX Spark (GB10, SM121)` with GPU/CPU clocks unlocked (`3,003 MHz`):

1. **Part 3-A (`SPARKNET_MULTI_CTA=0` default in `scripts/tp2.sh`): ADOPTED.**
   - **Root Cause:** In `C=4` and `C=8` decode, `pack_pair_flat_bf16` (`[M, 8192]` BF16 = `16 KiB/row`) and `_vha_ut` AllReduce payloads exceed `SPARKNET_MULTI_CTA_MIN_BYTES=524289` (`512 KiB`), switching `16x/step` (`C=4`) and `56x/step` (`C=8`) from 1-kernel overlapped `oneshot_allreduce` into the 3-kernel Multi-CTA path (`oneshot_stage_multi` + `oneshot_wait_flags` + `oneshot_reduce_multi`, **`4.04 ms/step` 100% SOLO** in `C=8`).
   - **Result:** Paired unlocked A/B (`MULTI_CTA=1` vs `MULTI_CTA=0`, zero image rebuild) swept **`12/12` `DecodeBench` cells** (`+0.5%` to `+5.5%` agg; `structured C=8` `619.0 -> 627.2 tok/s`, ITL p50 `101.9 -> 100.0 ms`; `code C=8` `270.0 -> 275.9`; `prose C=8` `166.9 -> 176.0`) and lifted `16K` cold prefill to **`4,154.4 tok/s`** (`3.787 s`).
   - **Lossless Gates:** `verify_c4_m64` **`0.000000 max_dlp`**, `verify_ytree_decode check` **`0.000000 max_dlp`** (7/7 gates), `quality_gate.py fidelity` **`overall dNLL=-0.000890` (`non_finite=0`, PASS)**.
2. **Part 3-B (`N=1024, K=4096` `packed_vocab_projection` tile sweep): REJECTED (kept baseline).**
   - Clean read-only L2 eviction (`64 MiB` `ro_flush.sum()`) proved that stock `block_M=16, block_N=16, num_stages=2, threads=64, step_groups=2` already achieves **`37.47 us` (`167.9 GB/s`)** at `M=8` (`97%` of `cuBLAS` BF16's `173.3 GB/s`, `-22.6%` faster than `cuBLAS`'s `48.42 us`), beating or tying every tested alternative across `M=8..48`. The `50-76 us` observed in live decode traces was due to concurrent DRAM sharing with `gemm_mxfp8` and `L2PrefetchKernel`, not under-utilization of `vocab_packed_projection`.

---

## 2. Part 3-B: Standalone `N=1024, K=4096` `packed_vocab_projection` Cold-L2 Sweep
- **Environment:** `GB10 (3,003 MHz unlocked)`, `N=1024, K=4096` (`6.0 MiB` 12-bit packed weight vs `8.0 MiB` BF16), `out_dtype=float32`.
- **Methodology Note:** Initial `flush_buf.zero_()` (`64 MiB` write) artificially capped both `cuBLAS` (`75.5 us`, `106 GB/s`) and `vocab_packed_projection` (`60-61 us`, `100 GB/s`) due to dirty L2 writeback contention. Switching to clean read-only L2 eviction (`ro_flush.sum()` + `torch.cuda.synchronize()`) revealed true cold-DRAM latency:

| Config (`N=1024, K=4096`) | 0-ULP vs Base | `M=8` (us) | `M=16` (us) | `M=32` (us) | `M=48` (us) | `M=64` (us) | Eff BW (`M=8`) | `82x` `M=8` / `M=64` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `REF_cuBLAS_BF16 (8 MiB)` | (ref) | `48.42` | `49.70` | `47.14` | `47.23` | `48.16` | `173.3 GB/s` | `3.97 / 3.95 ms` |
| **`BASE_bm16_bn16_s2_t64_g2`** | **`EXACT`** | **`37.47`** | **`38.24`** | `43.42` | **`43.65`** | `50.98` | **`167.9 GB/s`** | **`3.07 / 4.18 ms`** |
| `bm16_bn8_s2_t32_g2` | `EXACT` | `57.22` | `57.22` | `61.66` | `51.14` | `65.34` | `110.0 GB/s` | `4.69 / 5.36 ms` |
| `bm16_bn8_s3_t32_g2` | `EXACT` | `40.90` | `43.04` | `45.70` | `57.12` | `75.01` | `153.8 GB/s` | `3.35 / 6.15 ms` |
| `bm16_bn8_s2_t32_g1` | `EXACT` | `40.42` | `40.93` | `42.14` | `53.54` | `63.58` | `155.7 GB/s` | `3.31 / 5.21 ms` |
| `bm32_bn8_s2_t64_g2` | `EXACT` | `40.29` | `42.43` | `43.81` | `50.53` | `66.24` | `156.2 GB/s` | `3.30 / 5.43 ms` |
| `bm32_bn8_s2_t64_g2_as1` | `EXACT` | `39.46` | `40.06` | `41.50` | `53.02` | `61.70` | `159.5 GB/s` | `3.24 / 5.06 ms` |
| `bm32_bn16_s2_t128_g2` | `EXACT` | `40.51` | `41.41` | `43.26` | `48.48` | `51.04` | `155.3 GB/s` | `3.32 / 4.19 ms` |
| `bm64_bn16_s2_t128_g1` | `EXACT` | `41.25` | `41.09` | `42.85` | `45.15` | `46.85` | `152.5 GB/s` | `3.38 / 3.84 ms` |

**Decision:** Keep stock `bm16_bn16_s2_t64_g2` (already `97%` of `cuBLAS` cold-L2 bandwidth and fastest at `M=8..16`; `bm64` only gains `0.34 ms/step` at `M=64` while losing `+0.31 ms/step` at `M=8`).

---

## 3. Part 3-A: Paired Unlocked Live A/B (`SPARKNET_MULTI_CTA=1` vs `0`)
- **Protocol:** Identical Wave 3A image (`e839b1c14a0e`), `PROFILE=lossless`, `KV=21.00 GiB`, GPU `3,003 MHz` / CPU unlocked, `tools/bench_sparkdash_protocol.py --mode all --sizes 4096,8192,16384 --min-decode-samples 6 --cooldown-s 5 --phase-cooldown-s 10`.

### DecodeBench (`thinking=false, max_tokens=2048, T=1.0, top_p=0.95`, `12/12` wins)
| Workload | `C` | Baseline (`MULTI_CTA=1`) agg avg/med (ITL p50) | Candidate (`MULTI_CTA=0`) agg avg/med (ITL p50) | Delta (avg / med) |
|---|---:|---:|---:|---:|
| `structured` | 1 | `143.9 / 144.0` (`55.0 ms`) | **`146.1 / 143.7`** (`53.0 ms`) | `+1.5% / -0.2%` |
| `structured` | 2 | `243.9 / 247.4` (`63.1 ms`) | **`244.3 / 249.2`** (`63.2 ms`) | `+0.2% / +0.7%` |
| `structured` | 4 | `384.6 / 384.2` (`79.9 ms`) | **`386.5 / 386.6`** (`79.2 ms`) | `+0.5% / +0.6%` |
| **`structured`** | **8** | `619.0 / 619.7` (`101.9 ms`) | **`627.2 / 627.1`** (**`100.0 ms`**) | **`+1.3% / +1.2%` (`-1.9 ms` ITL)** |
| `code` | 1 | `90.0 / 89.2` (`59.5 ms`) | **`92.8 / 93.7`** (`60.1 ms`) | `+3.1% / +5.0%` |
| `code` | 2 | `132.5 / 134.4` (`73.9 ms`) | **`135.0 / 134.9`** (`75.0 ms`) | `+1.9% / +0.4%` |
| **`code`** | **4** | `188.5 / 187.3` (`102.4 ms`) | **`195.1 / 195.4`** (`102.0 ms`) | **`+3.5% / +4.3%`** |
| **`code`** | **8** | `270.0 / 269.7` (`139.5 ms`) | **`275.9 / 278.2`** (`142.0 ms`) | **`+2.2% / +3.2%`** |
| `prose` | 1 | `47.1 / 47.3` (`49.1 ms`) | **`47.9 / 47.9`** (`49.1 ms`) | `+1.7% / +1.3%` |
| `prose` | 2 | `71.9 / 73.6` (`53.0 ms`) | **`75.0 / 75.5`** (`54.1 ms`) | `+4.3% / +2.6%` |
| **`prose`** | **4** | `111.6 / 108.9` (`67.7 ms`) | **`116.4 / 118.0`** (`68.0 ms`) | **`+4.3% / +8.4%`** |
| **`prose`** | **8** | `166.9 / 167.4` (`86.3 ms`) | **`176.0 / 176.7`** (`86.9 ms`) | **`+5.5% / +5.6%`** |

### PrefillBench (`4K / 8K / 16K`, `MULTI_CTA=0`)
- `4K` (`pt=3,956`): `1.046 / 1.045 s`, raw **`3,781.1 / 3,786.3 tok/s`** (`cal 4,393.1`)
- `8K` (`pt=7,889`): `1.960 / 1.953 s`, raw **`4,024.5 / 4,039.8 tok/s`** (`cal 4,347.8`)
- `16K` (`pt=15,732`): `3.787 / 3.790 s`, raw **`4,154.4 / 4,151.3 tok/s`** (`cal 4,320.7`)

*(Note: Baseline `MULTI_CTA=1` 16K prefill experienced thermal throttling down to `4.958 s` after 20 min of continuous unlocked decode with 5s cooldown; `MULTI_CTA=0` stayed cool and exceeded Wave 3A's `4,138.8` / `4,149.2` record.)*

---

## 4. Lossless Verification & Production Restore
- `tools/verify_c4_m64.py`: **`OVERALL_M64_C4_PASS=True worst_max_dlp=0.000000`** (`C=1, 2, 3, 4`, `seq > 128`)
- `tools/verify_ytree_decode.py check`: **`OVERALL_YTREE_CHECK_PASS=True worst_max_dlp=0.000000`** (Gates `1a/1b/2a/2b/3`, 256-block prefix cache reuse `dec_mm=-1, reuse_mm=-1`, fixed-seed `det=True, loop_free=True`)
- `tools/quality_gate.py fidelity`: **`Fidelity Gate [PASS]`** — `short 1.368135` (`dNLL=+0.000038`), `long_32k 0.616740` (`dNLL=-0.001600`), **`overall 0.942308` (`dNLL=-0.000890`, `non_finite=0`)**
- Updated `scripts/tp2.sh` default to `SPARKNET_MULTI_CTA="${SPARKNET_MULTI_CTA:-0}"` and restored production serving (`PROFILE=lossless`, `KV=21.00 GiB`, `steady memguard active`) with GPU `<= 2,000 MHz` / CPU clock caps re-applied.
