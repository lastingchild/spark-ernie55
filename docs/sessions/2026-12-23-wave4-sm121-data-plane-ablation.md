# 2026-12-23 - Wave 4 Ablation: `W8A16` Small-M GEMV, Decode MoE LPT, `G16` LM Head & Data-Plane Audit

- **Date (KST)**: 2026-12-23
- **Base commit**: `1208669` (Wave 3A on `main`)
- **Target**: `baidu/ERNIE-5.5-Flash-Preview` TP2 on 2x NVIDIA DGX Spark (`GB10`, `sm_121a`)
- **Scope**: Standalone GB10 cold-DRAM GPU parity/speed A/B (`3,003 MHz` unlocked, `64 MiB` L2 flush per iteration) and full `overlay/` code audit of the Wave 4 v2 data-plane bundle (`PROFILE=lossless`, `Track B` excluded by lossless policy).
- **Verdict**: **Rejected** (kept `main` at Wave 3A; production `:8100` restored cleanly).

## 1. Compile & Parity Bring-Up

- AOT build on `sm_121a` (`csrc/build_ops.py`) passed all `64` kernel symbols with **`STACK=0, LOCAL=0`** (`spilling=0`, `max_reg=128`, `max_static_smem=34,944 B`), including zero-call Cody-Waite inverse-RoPE (`sm121_mxfp8_grouped_woa_w8a16_bf16_kernel`: `REG=80, STACK=0`).
- Fixed two missing `Any` typing annotations in `dspark.py` and `tilelang_rejection.py` before running live GPU benchmarks.

## 2. Cold-DRAM Standalone GB10 Benchmarks (`3,003 MHz` Unlocked, `64 MiB` L2 Flush)

### A. `W8A16` Small-M GEMV (`mxfp8_w8a16_gemv_bf16`) vs `TileLang` (`mxfp8_gemm_decode` + `cast_mxfp8`)

| Shape `(N, K)` | Weight Bytes | `M` | `TileLang` (`cast+gemm`) | Wave 4 `W8A16` (`tile_packed`) | Speedup | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `(2048, 4096)` | `8.39 MB` | `1 / 8 / 15 / 16` | `77.3 / 82.5 / 81.8 / 78.0 us` | `159.2 / 151.0 / 206.7 / 176.1 us` | **`0.49x / 0.55x / 0.40x / 0.44x`** | Non-0-ULP (BF16 act) |
| `(4096, 4096)` | `16.78 MB` | `1 / 8 / 15 / 16` | `134.3 / 136.7 / 138.4 / 133.5 us` | `171.9 / 189.9 / 236.1 / 212.4 us` | **`0.78x / 0.72x / 0.59x / 0.63x`** | Non-0-ULP |
| `(4096, 2048)` | `8.39 MB` | `1 / 8 / 15 / 16` | `77.4 / 77.9 / 80.9 / 86.6 us` | `102.9 / 108.3 / 138.5 / 113.8 us` | **`0.75x / 0.72x / 0.58x / 0.76x`** | Non-0-ULP |
| `(10240, 1024)` | `10.49 MB` | `1 / 8 / 15 / 16` | `94.9 / 96.2 / 96.8 / 98.1 us` | `152.6 / 148.7 / 174.4 / 172.0 us` | **`0.62x / 0.65x / 0.56x / 0.57x`** | Non-0-ULP |
| `(1536, 4096)` | `6.29 MB` | `1 / 8 / 15 / 16` | `60.3 / 60.0 / 60.3 / 60.1 us` | `117.1 / 138.7 / 200.3 / 195.5 us` | **`0.52x / 0.43x / 0.30x / 0.31x`** | Non-0-ULP |

### B. Grouped `wo_a` `W8A16` (`G=4, N=1024, K=512, 2.1 MB`)

| `M` | `TileLang` (`cast+gemm`) | Wave 4 `W8A16` (`wo_a` + RoPE) | Speedup |
| ---: | ---: | ---: | ---: |
| `1` | `27.0 us` | `38.4 us` | **`0.70x`** |
| `8` | `26.5 us` | `39.6 us` | **`0.67x`** |
| `15` | `30.9 us` | `42.8 us` | **`0.72x`** |
| `16` | `26.7 us` | `50.5 us` | **`0.53x`** |

### C. Decode MoE LPT (`moe_decode_lpt_w13_w2_forward`, `E=512, topk=10, H=2048, I=1024`)

| `M` | `TileLang` Decode MoE | Wave 4 `LPT` (`slot10`) | Speedup | 42-Layer Delta | Bitwise Parity |
| ---: | ---: | ---: | ---: | ---: | :--- |
| `1` | `142.3 us` | `179.1 us` | **`0.79x`** | `+1.55 ms` | `0-ULP` (`diff_bits=0`) |
| `8` | `988.3 us` | `1,062.4 us` | **`0.93x`** | `+3.11 ms` | `0-ULP` (`diff_bits=0`) |
| `15` | `1,728.0 us` | `1,830.6 us` | **`0.94x`** | `+4.31 ms` | `0-ULP` (`diff_bits=0`) |
| `16` | `1,823.1 us` | `1,929.0 us` | **`0.95x`** | `+4.45 ms` | `0-ULP` (`diff_bits=0`) |
| `32` | `3,319.4 us` | `3,454.7 us` | **`0.96x`** | `+5.68 ms` | `0-ULP` (`diff_bits=0`) |
| `64` | `5,109.6 us` | `5,262.2 us` | **`0.97x`** | `+6.41 ms` | `0-ULP` (`diff_bits=0`) |

### D. Certified `G16` LM Head (`V=100,608, K=4096`) & `SafePrefixTopP` Tier-1 Screen

- **`lmhead_g16_certified_screen`** vs BF16 `matmul`: `0` argmax flips, but **`181.2 / 184.9 / 199.0 ms`** vs **`4.53 / 3.52 / 3.53 ms`** (`M=1/8/16`, **`0.02x` / `50x` slower** due to 1-CTA/row scalar rescoring; also unused under default `packed_bf16` `_tilelang_vocab_screen`).
- **`safe_prefix_topp_tier1_screen`**: Kernel itself runs in **`96.4 / 100.1 / 152.3 / 207.8 us`** (`M=8/16/32/64`, `any_tail=0`), but the Python wrapper (`safe_prefix_topp_try_elide_row_sharded`) has:
  1. A **TP=2 collective deadlock bug** (`free_mask >= 256` checked on per-rank `my_rows` slice -> one rank can return `None` and enter `all_to_all_rows` while the peer skips it).
  2. A **token-0 corruption bug** (`cand_ids == -1` padding clamped to `0` before `scatter_`).
  3. **5 blocking GPU->CPU `.item()` syncs** per verification step.

## 3. Code Audit Findings on Remaining Wave 4 Paths

- **`DirectRoceArena` (`roce_direct.py`)**: Calls `mesh._enqueue_and_trigger` + non-existent `mesh._wait_seq` with an incompatible signature (silently falls back to `None` while carving `-32 MiB` out of `DirectMesh`).
- **`contiguous_wob_3split_rs_dbo` (`sp_prefill.py`)**: Still invokes `apply_fp8_linear_into` twice (`q_peer` + `q_mine`) while moving own-half quantization before `ring_doorbell`, reducing RDMA overlap without reducing weight reads.
- **`DsaPageCertTracker` (`attention.py`)**: Launches `dsa_q8_cert_prescreen` on every DSA prefill and discards its return value (pure overhead).
- **`KvVmmWatermarkController` (`gpu_worker.py`)**: Polls `/proc/meminfo` on `execute_model` without being connected to vLLM's KV cache allocator.
- **`MTP Step-0` SWA compaction (`dflash/speculator.py`)**: Redundant on the active path where `SPARK_ERNIE_L42_TRIM=1` already skips intermediate chunks and keeps only the trailing 128 tokens on the final chunk.
- **`Track B` (`MXFP8_TRUNK`, `OEA`)**: Excluded under strict lossless policy.

## 4. Production Restoration

- Restored Wave 3A (`e839b1c14a0e`) on both nodes, re-enabled GPU `2,000 MHz` / X925 CPU `3,000 MHz` clock caps, and verified `:8100/health` `HTTP 200` (`PROFILE=lossless`, `KV=21.00 GiB`, `steady memguard active`).
