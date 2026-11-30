# 2026-11-30: FlashInfer SM120 Sparse MLA `num_splits_eff` Launch, FMA Parity, `cpb=22` Wave Alignment, and Cold-Boot Autotune Skip (`v0.4.1`)

- **Date:** 2026-11-30 KST
- **Base -> Target (`vllm-ernie`):** `7d591647e` (`v0.4.0`) -> `76fa03d16` (`v0.4.1`, `overlay/VLLM_REV=76fa03d16`, `348` files)
- **Container Image:** `spark-ernie55:76fa03d16` (`DEV_TREE=0`, default `MAX_MODEL_LEN=1048576` `1M`, `GPU_MEM_UTIL=0.90`, unlocked clocks GPU `3,003 MHz` / CPU `performance` `3.9 GHz`, thermally gated `GPU <= 60°C, CPU <= 70°C`)

## 1. Root Cause of the `1M` Decode `structured C=8` Slowdown (`572.7 -> 555.7 tok/s`)

In `v0.4.0` (`7d591647e`), promoting `MAX_MODEL_LEN` from `524K` (`524,288`) to `1M` (`1,048,576`) introduced a `+4.6 ms` decode step regression at `structured C=8` (`ITL p50 109.4 -> 114.0 ms`, `572.7 -> 555.7 tok/s`, `-3.0%`), while DSpark acceptance length stayed unchanged (`7.82 -> 7.90 tok/step`).

Profiling isolated the exact cause (ruling out `_indexer_decode_metadata_kernel` at `+0.0025 ms`, `gather_block_tables` at `0.000 ms`, and CopyDrafter):

- `sparse_mla.py` passes full `extra_topk = max_model_len // 128` (`4,096` at 524K -> `8,192` at 1M, so `num_splits = 2 + 128 = 130`).
- Inside FlashInfer `0.6.18.post1` `sparse_mla_sm120_decode_dsv4.cu:108`, the launcher discarded `num_splits_eff = ceil(num_splits / cpb)` via `(void)num_splits_eff;` and launched `dim3 grid1(num_tokens, H_BLOCKS, num_splits)`.
- At `C=8` (`M=64`, `H_BLOCKS=2`, `num_splits=130`), every HCA layer launched `64 * 2 * 130 = 16,640` CTAs (`89 KiB` dynamic SMEM = 1 block/SM on 48-SM GB10 = `347` waves per layer, `~568K` dead early-exit blocks per step across 37 HCA layers), plus `merge_kernel` scanned all `130` splits instead of `num_splits_eff`.

## 2. Fixes Shipped in `v0.4.1`

### A. FlashInfer SM120 Sparse MLA Patch Series (`patches/flashinfer/`, rebuilt offline in `Dockerfile`)

1. **`patches/flashinfer/0001-sm120-sparse-mla-launch-effective-splits.patch`**
   - Patches `sparse_mla_sm120_decode_dsv4.cu` and `sparse_mla_sm120_decode_dsv3_2.cu` to launch `dim3 grid1(num_tokens, H_BLOCKS, num_splits_eff)` and compact the internal `mid_out`/`mid_lse` split stride and `merge_kernel` shared memory/loop bound to `num_splits_eff` (`<=` Python-allocated `num_splits`).
   - Isolated 37-layer DSv4 microbenchmark (`extra=8192`, `cpb=13`): `M=64` dropped from `10.15 ms -> 3.45 ms` (`-6.71 ms`, `2.94x`), `M=32` `4.99 -> 2.17 ms`, `M=16` `2.43 -> 1.14 ms`.
2. **`patches/flashinfer/0002-sm120-sparse-mla-pin-online-softmax-fma.patch`**
   - Initial rebuild of `sparse_mla_sm120.so` under CUDA `13.5.37` caused `quality_gate (256)` to drift from `10/10 exact` to `0/10 exact` (`dPPL=-0.51%`, first divergence at exactly `seq = 66` on every short prompt), even though unpatched-13.5 vs patched-13.5 was `0.000000` bit-identical.
   - `cuobjdump -sass` pinpointed a 2-instruction compiler codegen difference in `decode_dsv4_kernel.cuh` and `decode_dsv3_2_kernel.cuh` on `global_sum[i] = global_sum[i] * alpha + block_local_sum * block_rescale` (when `chunk_idx > chunk_lo`, i.e., `seq >= 66`):
     - Stock CUDA 13.0 cubin: `FMUL(block_local_sum, block_rescale)` then `FFMA(global_sum, alpha, tmp)`
     - CUDA 13.5 rebuild: `FMUL(global_sum, alpha)` then `FFMA(block_local_sum, block_rescale, tmp)`
   - Explicitly pinning `fmaf(global_sum[i], alpha, __fmul_rn(block_local_sum, block_rescale))` restored `max_out = 0.000000, max_lse = 0.00e+00` across all 96 DSv4/DSv3.2 test shapes against the stock CUDA 13.0 `.so`, and restored `quality_gate` to **`10/10 exact` (`2,408/2,408` tok, `KL=0.00000`, `dPPL=+0.00%`)**.

### B. GB10 6-Split Wave Alignment (`cpb=22` at `1M`, `cpb=13` at `524K`)

`flashinfer_sparse.py` previously pinned `cpb = min(13, num_splits)` (chosen for `524K` `num_splits=66 -> num_splits_eff=6`). At `1M` (`num_splits=130`), `cpb=13` produced `num_splits_eff=10` (`C=8` `1,280` blocks = `26.67 -> 27` waves; `C=1` `160` blocks = `3.33 -> 4` waves).

Generalizing in `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py` (`76fa03d16`) to:

```python
cpb = min(num_splits, max(13, (num_splits + 5) // 6)) if extra_topk > 0 else 1
```

keeps `num_splits_eff = 6` at both `524K` (`cpb=13`) and `1M` (`cpb=22`: `C=1` `96` blocks = exact `2.00` waves, `C=8` `768` blocks = exact `16.00` waves, `524K C=1` `48` active blocks = exact `48/48` SMs `1.00` wave).

Measured 37-layer DSv4 kernel A/B on patched `sparse_mla_sm120.so` (`1M`, `num_splits=130`):

| Scenario (37 layers) | `cpb=13` (`10` splits) | **`cpb=22` (`6` splits, adopted)** | `cpb=44` (`3` splits, rejected) |
|---|---:|---:|---:|
| Short `C=1` (`M=8`, `ext=0`) | `0.71 ms` | **`0.70 ms`** | `0.70 ms` |
| Short `C=8` (`M=64`, `ext=0`) | `2.17 ms` | **`2.00 ms`** | `1.99 ms` |
| `80K C=1` (`M=8`, `ext=625`) | `2.12 ms` | **`2.11 ms`** | `2.32 ms` |
| **`524K C=1` (`M=8`, `ext=4096`)** | `4.41 ms` | **`3.60 ms` (`1.22x`)** | `6.61 ms` (32/48 SM bottleneck) |
| `524K C=8` (`M=64`, `ext=4096`) | `31.31 ms` | **`28.06 ms` (`-3.25 ms`)** | `27.42 ms` |
| `1M C=1` (`M=8`, `ext=8192`) | `9.66 ms` | **`7.27 ms` (`1.33x`)** | `6.86 ms` |
| `1M C=8` (`M=64`, `ext=8192`) | `65.07 ms` | **`56.98 ms` (`-8.09 ms`)** | `52.21 ms` |

Precision parity (shared `Q`, `cpb=13` vs `cpb=22`): `0.000000` bit-exact for all `ext_l <= 704` (`~88K` tokens, all within split 0). `cpb=44` was rejected due to the `1.84x` regression at `524K C=1` (`67%` SM occupancy).

### C. Cold-Boot FlashInfer Sparse MLA Autotune Skip (`a9fa1e998`)

- Exposed `sm120_dsv4_decode_cpb_is_pinned()` in `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py` and `Ernie5_5FlashInferSM120Impl.uses_flashinfer_dsv32_decode()` in `vllm/models/ernie5_5/nvidia/attention.py`.
- Updated `vllm/model_executor/warmup/flashinfer_sparse_mla_warmup.py` and `vllm/model_executor/warmup/kernel_warmup.py` so cold boots skip both `DSv3.2` (TileLang DSA active) and `DSv4` (code-pinned `cpb`) FlashInfer autotuning automatically while still executing `run_mixed_prefill_decode_warmup` and the 8448-token prefill Triton warmup (`0` post-startup JIT warnings).

## 3. Clean-Reboot Production Verification (`spark-ernie55:76fa03d16`, `DEV_TREE=0`, `1M + 0.90`)

- **Startup & UMA:** `Available KV cache 24.95 GiB` (`3,436,032` tok, `3.28x` @ 1M / `6.55x` @ 524K), `head MemAvailable 6.16 GiB`, `worker MemAvailable 7.61 GiB`, `memguard=active`, `0` post-startup JIT warnings (`50 -> 50` on both nodes).
- **Batch Invariance (`verify_c4_m64`):** `OVERALL_M64_C4_PASS=True` (`0.000000` `max_dlp` across Checks 1-4, `C=1..4`, `seq > 128`).
- **Quality Gate (`256` tok vs `v0.4.0 1M` and `v0.4.0 524K`):** `exact=10/10`, `mean_ppl=1.2860` (`dPPL=+0.00%`), `KL(p50/p95/max)=0.00000/0.00000/0.00000` (`n=2408 tok`, `loops=0/10`).

### DecodeBench (`sparkDash`, `1M`, `thinking=false`, `max_tokens=2048`, `T=1.0`, `top_p=0.95`, `n=3` median)

| Prompt Type | `v0.4.0 1M` (`C=1 / C=2 / C=4 / C=8`) | **`v0.4.1 1M` (`C=1 / C=2 / C=4 / C=8`)** | `C=8` Delta | `C=8` ITL `p50` (`v0.4.0 -> v0.4.1`) |
|---|---:|---:|---:|---:|
| **`structured`** | `137.6 / 231.3 / 353.9 / 555.7` | **`142.0 / 243.2 / 372.8 / 597.7 tok/s`** | **`+42.0 (+7.6%)`** | `114.0 -> 104.6 ms` (`-9.4 ms`) |
| **`code`** | `87.4 / 123.7 / 183.5 / 256.0` | **`89.5 / 127.8 / 180.0 / 271.1 tok/s`** | **`+15.1 (+5.9%)`** | `153.2 -> 142.2 ms` (`-11.0 ms`) |
| **`prose`** | `43.9 / 69.8 / 104.5 / 164.4` | **`45.4 / 70.3 / 114.0 / 169.1 tok/s`** | **`+4.7 (+2.9%)`** | `94.4 -> 89.7 ms` (`-4.7 ms`) |

`v0.4.1` at `1M` not only recovers the `524K -> 1M` penalty, it beats `v0.4.0 524K` (`572.7 tok/s`, `109.4 ms`) by `+25.0 tok/s` (`+4.4%`, `-4.8 ms` ITL).

### CopyDrafter (`T=0`, `thinking=false`, `1M`)

| Case | `pt` | `ttft` | Decode (`tok/s`) | `acc` (`dlen`) | Step (`ms`) |
|---|---:|---:|---:|---:|---:|
| `code_edit_4k` | `4,094` | `1.25 s` | **`155.5`** | `11.30` (`11.30`) | `71.4` |
| `code_edit_16k` | `16,366` | `4.24 s` | **`156.0`** | `11.56` (`11.40`) | `72.8` |
| `rag_quote_16k` | `15,771` | `4.06 s` | **`141.8`** | `10.31` (`10.41`) | `72.4` |
| `rag_quote_48k` | `47,739` | `12.48 s` | **`127.9`** | `9.33` (`9.69`) | `72.6` |
| `rag_quote_96k` | `95,691` | `26.53 s` | **`132.9`** | `10.20` (`10.06`) | `76.5` |
| `json_echo_4k` | `3,981` | `1.10 s` | **`160.4`** | `12.07` (`13.05`) | `74.1` |

### PrefillBench (`sparkDash`, `1M`) & MixedITL (`1M`)

- **PrefillBench (raw / calibrated):** `4K` `3,651.2 / 4,248.2`, `8K` `3,835.1 / 4,141.7`, `16K` `3,921.6 / 4,076.3`, `32K` `3,943.9 / 4,020.7`, `64K` `3,840.4 / 3,876.5`, `128K` `3,586.3 / 3,601.9 tok/s`.
- **MixedITL:** `C2+32K` `53.0 tok/s` (`p50/p95/max 63.4 / 592.7 / 624.5 ms`, prefill `3,328.8 tok/s`), `C2+64K` `35.2` (`62.8 / 626.6 / 701.2 ms`, `3,254.2 tok/s`), `C4+32K` `88.1` (`86.3 / 603.0 / 657.0 ms`, `3,251.9 tok/s`), `C4+64K` `63.5` (`87.4 / 654.0 / 716.5 ms`, `3,152.4 tok/s`).
