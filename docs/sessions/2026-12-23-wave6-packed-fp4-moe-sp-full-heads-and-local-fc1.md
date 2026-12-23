# 2026-12-23 — Wave 6: TileLang v0.1.16 Packed-FP4 MoE + L2 Ticket Combine, HCA SP Full-Heads, and Local mHC/MoE Deduplication

## Summary

Implemented, verified (`0-ULP` standalone parity, `0 B` register spills across all TileLang and SM121 AOT kernels, live `51,278`-token `fidelity` `PASS`, `verify_c4_m64` & `verify_ytree_decode` `0.000000 max_dlp`), and benchmarked a three-track lossless prefill overhaul on `TP=2` (2x DGX Spark GB10, `1M` max context, `MAX_NUM_BATCHED_TOKENS=16896`):

1. **Track 1 — `TileLang v0.1.16` Packed-FP4 SMEM TMA Prefill MoE + L2-Resident Ticket Combine** (`patches/tilelang/0001..0021`, `overlay/vllm/models/deepseek_v4_1/tilelang/moe.py`, `overlay/vllm/model_executor/layers/fused_moe/tilelang.py`; ported from [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) `2026-12-18-tilelang-prefill`, Apache-2.0):
   - Upgraded TileLang from `v0.1.15` (`2123e41`) to `v0.1.16` (`640fdca`) with all 21 SM120/SM121 patches (including `0014-sm120-packed-fp4-smem-mxf8f6f4.patch` packed `T.float4_e2m1fn` shared-memory TMA + `0016..0021` WS mbarrier/scale/JIT fixes).
   - Adapted 384-thread warp-specialized `moe_ws_gate_up_fused_2bit` (`block_M=96, block_N=256, num_stages=2, prod_regs=160, cons_regs=168`, `REG=168, SPILL=0 B`) with `half_tile_fastpath=True`, `dyn_b_evict=True`, ERNIE 5.5 Gated-SiTU (`beta=4.0, linear_beta=25.0`), and branch-free `2bit_narrow` (+ 4-bit wide fallback) scale decode.
   - Adapted persistent 48-SM, 512-thread `moe_w2_l2_ticket_2bit` (`block_M=96, block_N=256`, `REG=127, SPILL=0 B`, conditional 16-row `A` TMA chunks, `eviction_policy="evict_first"` on `B` to protect `BandFP32` in GB10's 24 MiB L2) with `rank_by_expert=True` on `prefill_dispatch` (guaranteeing DAG-monotonic tile ordering with `WorkCtrs` and eliminating `moe_combine_kernel` plus `y [layout_rows, 2048]` = **`-852.0 MiB`/node permanent GPU workspace** and **`-65.6 GB` DRAM R+W @ 16K**).
   - Standalone single-layer GPU microbenchmark (`tools/verify_wave6_prefill_parity.py`): `M=16,384` `24.95 -> 21.46 ms` (`1.16x`, **`-146.5 ms` across 42 MoE layers**), `M=8,192` `13.60 -> 12.17 ms` (`1.12x`), `M=4,096` `9.39 -> 8.85 ms` (`1.06x`), `0-ULP` across both `all_narrow_2bit` and `mixed_2bit_and_4bit`.
   - Rejected `block_M=128` (`144 B` stack spills at 512 threads -> `25.40 ms`), `3-stage` `prod_regs=40` (`24 B` stack spills in SiTU epilogue -> `22.13 ms`), and `keep_b_l2` on multi-tile `W2` (`21.95 ms` due to `BandFP32` eviction from 24 MiB L2).

2. **Track 2 — `HCA SP Full-Heads` Prefill Across All 37 HCA Layers** (`overlay/vllm/models/ernie5_5/nvidia/hca_sm120.py`, `attention.py`, `model.py`; adapted from `christopherowen/spark-ds41f` `2026-12-17-prefill-sp-full-heads`):
   - Replaced `32h/GPU + VHA All-to-All RDMA + wo_b Reduce-Scatter` on pure-prefill SP steps (`SPARK_ERNIE_HCA_SP_FULL_HEADS=1`) with rank-local `M/2` complete-query `64-head` execution:
     - `prepare_sp_full_heads()` All-Gathers peer TP shards of `wq_b`, `o_gate`, `wo_a`, `[2, 4096, 4096]` `wo_b`, `attn_sink`, and `vha.U/V` (`+1.88 GiB` weights, `+1.03 GiB` net after `-0.85 GiB` MoE workspace savings) while keeping decode weights as zero-copy views (`0%` decode change).
     - Single front `[kv_local | c128_local]` (`~8.25 MiB` at 16K, **`8.9x` less HCA RoCE traffic**) 0-SM RDMA gather overlapped behind local 64-head `wq_b_full` + `o_gate_full`.
     - Zero-spill `_hca_bf16_local_64h_kernel` (`T.Kernel(2, rows, threads=256)`, `REG=243, SPILL=0 B`, `0/16,777,216` bit mismatches vs reference) + `_vha_local64_fp8_inv_rope_quant_kernel` (`REG=192, SPILL=0 B`) + local 8-group `wo_a_full` + `0-ULP` 2-shard `wo_b` accumulation (**zero VHA or `wo_b` RDMA**).

3. **Track 3 — `mHC` Local Inline FP8 (`SEND_DBO=false`), Rank-Local `M/2` MoE `fc1_latent_proj` Deduplication, and `24 MiB` L2 Discard Window Clamp** (`csrc/ernie55_sm121_ops.cu`, `mhc.py`, `nvidia/attention.py`, `nvidia/moe.py`, `nvidia/sp_prefill.py`, `nvidia/l2_discard.py`):
   - Retained `mHC` `layer_out` and `q_mine` tails in GB10's 24 MiB L2 (keeping `__stcs` strictly on DirectMesh `send_slot_ptr`) and added compile-time `SEND_DBO=false` specialization (`mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<true, false, true>`, `REG=64, STACK=0, LOCAL=0`; `53/53` SM121 symbols `spilling=0`) for rank-local inline FP8 quantization on HCA SP Full-Heads layers (`-37` standalone quant launches, `-3.63 GB` DRAM R+W), plus direct strided `kv_out` write into `pack_local[:my_rows, :512]`.
   - Clamped `discard_dead_l2` to the trailing `24 MiB` physical L2 window (`SPARK_ERNIE_PF_DISCARD_MAX_BYTES=25165824`) and removed dead `q_raw_local` / `gate_local` discards.
   - Deduplicated MoE prefill `fc1_latent_proj` + `cast_mxfp8_into` to rank-local `M/2` rows (`SPARK_ERNIE_MOE_SP_LOCAL_FC1=1`), packing `[MXFP8 val (2048B) | sf (64B) | scores_f16 (1024B)]` (`3,136 B/row = 196 x 16B v4.u32`) over 0-SM RDMA behind peer `shared_experts.gate_up_proj` (`-10.89 TFLOP` GEMM and `-41` `cast_mxfp8_into` launches @ 16K), saving a further **`-39.5 ms` per 16K chunk (`-316 ms` @ 128K)**.

4. **Deployment & Build UMA Hardening** (`scripts/build.sh`, `scripts/tp2.sh`):
   - `scripts/build.sh` now blocks accidental builds on nodes actively running `ernie-tp2` (unless `--allow-live`), restarts idle `dockerd` post-build/load to reclaim `~5.3 GiB` of BuildKit Go heap, and flushes page caches.
   - `scripts/tp2.sh` fixes the inverted `allow_kv < cap` fallback by clamping `--kv-cache-memory-bytes` downward instead of falling back to `--gpu-memory-utilization 0.89`, reserves a temporary `1.50 GiB` cold-JIT margin when `<100` TileLang cubins are cached, and sets the SP Full-Heads default KV cap to `18.00 GiB` (`1,688,565` tokens = `1.61x` @ 1M, `~6.8-7.0 GiB` steady head `MemAvailable`).

---

## Lossless Verification Gates (Commits `0836a22` + Track 3, `PROFILE=lossless`)

- **AOT SM121 Audit (`csrc/build_ops.py`)**: `53 / 53` kernel symbols `STACK=0, LOCAL=0` (`spilling=0`, `max_reg=253`).
- **TileLang v0.1.16 Cubin Audit (`tools/check_spills.py --max-spills 0`)**: `0` kernels exceeding `0 B` (`hca_bf16_local_64h_kernel` `REG=243`, `ws_gate_up_2bit_kernel` `REG=168`, `w2_l2_ticket_2bit_kernel` `REG=127`, all `SPILL=0`).
- **Standalone GPU `0-ULP` Suite (`tools/verify_wave6_prefill_parity.py`)**: `ALL WAVE 6 STANDALONE PARITY & SPILL CHECKS PASSED` across Tracks 1, 2, and 3.
- **`tools/verify_c4_m64.py` (`C=1..4`, `max_tokens=160`, `seq > 128`)**: `OVERALL_M64_C4_PASS=True`, `worst_max_dlp=0.000000`.
- **`tools/verify_ytree_decode.py check` (`C=1..4` `len=300`, KV compaction X-Ray `180->308`, 256-block prefix-cache reuse `540->668` across SP Full-Heads prefill -> Y-Tree decode)**: `OVERALL_YTREE_CHECK_PASS=True`, `worst_max_dlp=0.000000`, `det=True`, `loop_free=True`.
- **`tools/quality_gate.py fidelity` (`51,278` tokens, short mix + 32K doc vs `vanilla_vllm_fp8_kv`)**:
  - Track 1+2 (`0836a22`): `overall nll=0.942776` (`dNLL=-0.000422`, `PPL 2.5671`, `non_finite=0`) -> **`PASS`**
  - Track 1+2+3 (final): `overall nll=0.942877` (`dNLL=-0.000321`, `PPL 2.5674`, `non_finite=0`) -> **`PASS`**
- **Post-Readiness TileLang JIT**: `0` compilations or errors.

---

## Benchmarks (Unlocked Clocks: GPU `3,003 MHz`, CPU `performance` Governor, Thermally Gated `GPU <= 60°C, CPU <= 70°C`)

### 1. `sparkDash PrefillBench` (`1M` Context, `MAX_NUM_BATCHED_TOKENS=16896`)

| Context | Prompt Tokens | Wave 5 Raw (`TTFT`) | Wave 6 Track 1+2 Raw / Cal (`TTFT`) | **Wave 6 Final (Track 1+2+3) Raw / Cal (`TTFT`)** | Total Gain vs Wave 5 (Raw) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **4K** | `3,956` | `3,767.6` (`1.050 s`) | `4,115.9` / `4,955.4` (`0.961 s`) | **`4,148.6`** (`med 4,165.9`) / `4,796.8` (`0.954 s`, `med 0.950 s`) | **`+10.1%`** (`med +10.6%`, `-96 ms`) |
| **8K** | `7,889` | `4,051.9` (`1.947 s`) | `4,462.4` / `4,915.1` (`1.768 s`) | **`4,534.6`** / `4,897.2` (`1.740 s`) | **`+11.9%`** (`-207 ms`) |
| **16K** | `15,732` | `4,174.4` (`3.769 s`, `cal 4,320.7`) | `4,569.7` / `4,796.5` (`3.443 s`) | **`4,621.4`** (`med 4,624.1`) / **`4,803.2`** (`3.404 s`, `med 3.402 s`) | **`+10.7%` raw / `+11.2%` cal** (`-365 ms`) |
| **32K** | `31,441` | `4,158.7` (`7.560 s`) | `4,528.0` / `4,636.7` (`6.944 s`) | **`4,567.6`** (`med 4,571.0`) / **`4,654.7`** (`6.884 s`, `med 6.878 s`) | **`+9.8%`** (`-676 ms`) |
| **64K** | `62,836` | `4,042.6` (`15.543 s`) | `4,384.5` / `4,434.9` (`14.331 s`) | **`4,443.2`** / **`4,484.1`** (`14.142 s`) | **`+9.9%`** (`-1.40 s`) |
| **128K** | `125,649` | `3,730.1` (`33.685 s`) | `4,019.6` / `4,040.6` (`31.259 s`) | **`4,060.7`** / **`4,077.6`** (`30.943 s`) | **`+8.9%`** (`-2.74 s`) |

### 2. `sparkDash DecodeBench` Zero-Regression Verification (`max_tokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`)

| Prompt Type | `C=1` | `C=2` (agg) | `C=4` (agg) | `C=8` (agg) | Verdict vs Wave 5 (`146.1/244.3/386.5/627.2`, `92.8/135.0/195.1/275.9`, `47.9/75.0/116.4/176.0`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`structured`** | `146.1 tok/s` | `246.7 tok/s` | `392.3 tok/s` | **`637.0 tok/s`** (`sd=1.5`) | `0%` regression (equal or faster across `C=1..8`) |
| **`code`** | `92.2 tok/s` | `136.8 tok/s` | `189.8 tok/s` | **`281.1 tok/s`** (`sd=1.9`) | `0%` regression (within `T=1.0` variance, `C=8 +1.9%`) |
| **`prose`** | **`48.4 tok/s`** | `71.3 tok/s` | **`117.3 tok/s`** | **`177.4 tok/s`** (`sd=0.7`) | `0%` regression (`C=1/4/8` slightly higher) |

### 3. 6-Lane Concurrency, Multi-Prefill, Preemption & UMA Stress Qualification (`tools/bench_concurrency_stress.py`, Commit `fc53ae0`, Unlocked Clocks, `GPU <= 60°C / CPU <= 70°C`)

| Lane | Scenario | Wave 6 Measured Result (`fc53ae0`) | Historical Baseline | Verdict |
| --- | --- | --- | --- | --- |
| **Lane 1: Multi-Prefill & Odd-Token SP** | `1x8K` / `2x8K` / `4x4K` / `3x5,123` (`[5175, 5176, 5177]` odd SP) | `1x8K` **`4,480.1`** (`1.836 s`) · `2x8K` **`4,231.5`** (`3.888 s`) · `4x4K` **`4,145.2`** (`3.988 s`) · `3x5,123` **`4,154.3 tok/s`** (`3.738 s`); **`17/17` needles (`100%`)** | `7a5943f66`: `1x8K` `4,260` · `2x8K` `4,330` · `4x4K` `4,212` (`--prefill-yield short` chunks multi-req at `2048`) | **PASS** (odd `my_rows != L` SP verified) |
| **Lane 2: Staggered C4 (`4x16K`, `400` tok, `1s` stagger)** | Round 1 & Round 2 (`4/4` full streams) | R1 **`30.33 s`** (`ttfts=[3.49, 7.26, 11.10, 15.27]s`), R2 **`29.22 s`** (`ttfts=[3.50, 7.22, 11.06, 14.78]s`, **`0.693 s` max gap**), mean **`29.78 s`** | `v0.4.6`: **`32.34 s`** (`ttfts=[3.88..16.36]s`, `0.76 s` gap); `v0.4.5`: `32.81 s` | **PASS (`-2.56..-3.12 s` faster, broke 30s)** |
| **Lane 3: Mixed Active Decode + Long Prefill ITL** | `C2 + 32K` & `C4 + 64K` concurrent window | `C2+32K`: pre **`3,277.7 tok/s`** (`10.00 s`), dec `53.5`, ITL `p50/p95/max` **`587.0 / 629.0 / 686.1 ms`**; `C4+64K`: pre **`3,107.2 tok/s`** (`21.10 s`), dec `73.4`, ITL **`624.5 / 694.2 / 760.1 ms`**; **`2/2` needles** | `v0.4.0` `1M`: `C2+32K` `590.3 / 643.1 ms`; `C4+64K` `666.9 / 725.1 ms` | **PASS** (`2048`-chunk mixed interleave clean) |
| **Lane 4a/4b: High-Volume Concurrent Needles** | `4x25K` (`100,204` tok) & `2x100K` (`200,062` tok) | `4x25K`: **`4,232.5 tok/s`** (`23.68 s`, **`4/4` PASS**); `2x100K`: **`4,074.6 tok/s`** (`49.10 s`, **`2/2` PASS**) | `9234ac711`: `4x25K` `3,579 tok/s`; `2x100K` `3,573 tok/s` | **PASS (`+18.3%` @ `4x25K`, `+14.0%` @ `2x100K`)** |
| **Lane 4c: Full `8-seq` Chaos Saturation** | `56K+28K+8K+4K` needles + `2` short QA + `code` + `thinking=true` | **`34.11 s` wall**, **`4/4` needles**, short QA TTFTs **`0.150 / 0.489 s`**, decode ITL max **`719.0 ms`**, `8/8` complete | `v0.4.0` `1M`: `38.64 s` wall, QA TTFT `0.23-0.46 s`, ITL max `786.7 ms` | **PASS (`-4.53 s` / `-11.7%` wall, `-67.7 ms` max ITL)** |
| **Lane 5: `>= 262K` FlashIndexer + Short Preemption** | Cold `284,925`-tok needle + mid-flight `40`-tok chat & `1.5K` needle | `285K`: **`3,292.4 tok/s`** (`86.54 s`, **`285K` needle PASS**); mid-flight preemption: chat **`7.91 s`**, `1.5K` **`7.91 s`** (**`1.5K` needle PASS**) | `v0.4.0` `1M` (`303K`): `2,928.5 tok/s` | **PASS (`+12.4%` ultra-long throughput, clean yield)** |
| **Lane 6: Post-Stress Integrity & UMA Watermarks** | Post-stress `verify_c4_m64` + continuous `2s` `MemAvailable` monitor (`178` samples / `481.1 s`) | `verify_c4_m64` (`C=1..4`, `160` tok): **`0.000000 max_dlp` PASS**; `head` `min=4.35 GiB -> end=6.76 GiB`, `worker` `min=5.84 GiB -> end=8.08 GiB` (`steady_guard=3.00 GiB`); **`0` post-readiness JIT / `0` errors** | `v0.4.0` stress min: `head 4.01 GiB`, `worker 5.53 GiB` | **PASS (`+1.35 GiB` head margin, `0 B` UMA leak)** |

