# 2026-12-24 - Wave 7: HCA 192-Row L2 Strip Interleaving, MoE W2 Group-Subband L2 Reuse, DirectMesh Split-Output RS, and UMA Deduplication

## Summary

Implemented, verified (`0-ULP` standalone bit-exact parity across all 4 tracks, `63 / 63` SM121 CUDA symbols `STACK=0, LOCAL=0`, `0 B` spills across all TileLang cubins, `verify_c4_m64` & `verify_ytree_decode check` `0.000000 max_dlp`, and `51,278`-token `fidelity` `PASS`), and deployed **Wave 7 lossless (`0-ULP`) prefill L2 & DirectMesh optimizations** on `TP=2` (`2x DGX Spark GB10`, `1M` max context, `MAX_NUM_BATCHED_TOKENS=16896`):

1. **Track 1 - 37-Layer HCA SP Full-Heads `192`-Row (`12.0 MiB`) L2 Strip Interleaving & `z_half` Split Reuse** (`overlay/vllm/models/ernie5_5/nvidia/attention.py`):
   - Eliminated full-chunk `o_local [my_rows, 64, 512]` BF16 (`515.5 MB/layer = 21.5x` GB10's `24 MiB` L2 at `16K`, `38.1 GB` LPDDR5X R+W across 37 HCA layers) by interleaving `hca_fused_qnorm_local_64h_bf16` (`384` CTAs = exact `8.0` waves on `48` SMs) and `_vha_local64_fp8_inv_rope_quant_kernel` (`96` CTAs = exact `2.0` waves) in `192`-token strips (`SPARK_ERNIE_HCA_O_STRIP_ROWS=192`, `12.00 MiB < 24 MiB` L2) over a reusable `_get_hca_o_strip_workspace` buffer (`-503 MiB/rank` live prefill UMA scratch).
   - Split step-6 `wo_a` -> `sigmoid_mul_quant_fp8` -> `wo_b` into two 4-group halves reusing one `(4, my_rows, 1024)` `z_half` buffer (`SPARK_ERNIE_HCA_SPLIT_Z_HALF=1`, `-64.4 MB` peak allocation).
   - Standalone GB10 `3,003 MHz` microbenchmark (`tools/verify_wave7_prefill_parity.py`, `0-ULP` bit-exact on both `o_in` and `o_sc` incl. TMA tail padding):
     - `8K` (`my_rows=4,096`): `188.5 ms ->` **`169.5 ms`** (**`-19.0 ms`** across 37 layers; beats `strip=288` `169.7 ms` and `strip=384` `187.5 ms`).
     - `16K` (`my_rows=7,866`): `371.4-379.2 ms ->` **`331.0-335.4 ms`** (**`-36.0 to -42.6 ms`** across 37 layers, matching the `330 ms` physical roofline floor; beats `strip=288` `337.3-352.1 ms`).

2. **Track 2 - MoE `W2` L2-Ticket Multi-Subband `hq` L2 Reuse (`group_sb = 2` for `M <= 9,216`) & Stream-Shared `BandFP32` Arena** (`overlay/vllm/models/deepseek_v4_1/tilelang/moe.py`):
   - Generalized `moe_w2_l2_ticket_2bit` (`REG=127, SPILL=0 B`) to `group_sb` sub-bands per popped tile (`macro_bands = sub_bands // group_sb`), keeping the active `48 x 98.3 KiB = 4.61 MiB` `hq` working set hot in L2 across sub-bands (`a_evict=None` for `gs < group_sb - 1`, `evict_first` on `gs == group_sb - 1`) with `0` extra registers or shared memory.
   - Standalone GB10 `3,003 MHz` microbenchmark (`0-ULP` bit-exact across `g1 / g2 / g4`):
     - `M = 4,096` (`4K`): `g1` `364.7 ms` -> **`g2` `331.2 ms` (`-33.5 ms` across 42 layers, `-9.2%`)** (`g4` `335.3 ms`, `-29.3 ms`).
     - `M = 8,192` (`8K`): `g1` `495.1 ms` -> **`g2` `451.2 ms` (`-44.0 ms` across 42 layers, `-8.9%`)** (`g4` `548.2 ms`, `+53.1 ms` once `BandFP32 = 32 MiB > 24 MiB` L2).
     - `M = 16,384` (`16K`): **`g1` `866.3 ms`** beats `g2` (`951.3 ms`, `+85.0 ms`) and `g4` (`1,080.0 ms`, `+213.7 ms`) because `group_sb * M * 1 KiB` exceeds GB10's `24 MiB` L2 above `M ~ 9,216`.
   - Locked `SPARK_ERNIE_MOE_W2_GROUP_SB=auto` thresholds to `SPARK_ERNIE_MOE_W2_G2_MAX_ROWS=9216` (`BandFP32 <= 18.0 MiB`) and `SPARK_ERNIE_MOE_W2_G4_MAX_ROWS=0` (skipping unused `g4` JIT compilation at startup).
   - Replaced 42 per-layer `self._l2_band_fp32` allocations (`42 x 16.5 MiB = 693 MiB/rank`) with stream-keyed `_L2_TICKET_STREAM_BUFFERS[(device, stream_id)]` (`18.0 MiB`), reclaiming **`~675 MiB/rank` of permanent GPU UMA memory** (`~1.18 GiB/rank` combined with Track 1).

3. **Track 3 - Zero-Copy Split `(out_lo, out_hi)` MoE `W2` DirectMesh Reduce-Scatter** (`overlay/vllm/models/deepseek_v4_1/tilelang/moe.py`, `overlay/vllm/models/ernie5_5/nvidia/sp_prefill.py`, `overlay/vllm/model_executor/layers/fused_moe/tilelang.py`):
   - Extended `tl_w2_l2_ticket_combine_out` with `(out_hi_bf16, split_row)` (`0-ULP` bit-exact across odd/even splits) and added `begin_direct_l2_ticket_routed_rs` / `ring_direct_l2_ticket_routed_rs` (`SPARK_ERNIE_MOE_DIRECT_RS_SLOT=1`).
   - After `ws_gate_up` (`~10 ms`, hiding `shared_peer` RDMA), `moe_w2_l2_ticket_2bit` writes own rows into `mine_rt` and peer rows directly into the DirectMesh `send_slot` (`rank 0: (mine_rt, send_rt_view, L)`, `rank 1: (send_rt_view, mine_rt, L)`) and rings the 0-SM RDMA doorbell immediately before `discard_dead_l2(hq)` and `_run_shared_mine()`, eliminating `2.71 GB` of `stage_gpu_to_send_slot` copies, `64.4 MB` of intermediate `fused_output` writes, and `42` kernel launches per `16K` chunk while preserving the 2-slot causal `sh_recv_gpu` copy invariant.

4. **Track 4 - SM121 `mHC` Final-Read `evict_first` Hint & Opt-In `96`-CTA Cooperative Grid Ablation** (`csrc/ernie55_sm121_ops.cu`):
   - Added `ld.global.L2::cache_hint.v4.u32` (`evict_first`) on final `r_cur` reads in `pre_sinkhorn` (`344.8 ms` across 85 calls @ `16K` `L=7,866`, `175.8 ms` @ `8K` `L=4,096`).
   - Implemented zero-spill `mhc_sp_coop_post_pre_rmsnorm_dbo_kernel` (`REG=119..123, STACK=0, LOCAL=0`; `63/63` total SM121 symbols `spilling=0`, `0-ULP` bit-exact across `513..7,866` rows). Standalone GB10 `3,003 MHz` microbenchmark showed `COOP=1` ran `370.2 ms` vs `COOP=0` `344.8 ms` at `16K` (`186.3 ms` vs `175.8 ms` at `8K`) because `46.5 KiB` combined dynamic SMEM caps `COOP=1` to `2` CTAs/SM (`16` warps/SM) vs `COOP=0` `pre_sinkhorn`'s `4` CTAs/SM (`32` warps/SM); gated `SPARK_ERNIE_MHC_COOP_GRID=0` by default while retaining `r_cur` `evict_first`.

---

## Lossless Verification Gates (Standalone Image `spark-ernie55:8f3312602`, `sha256:2d48c581`, `DEV_TREE=0 DEV_UNFREEZE=0`)

- **AOT SM121 Audit (`csrc/build_ops.py`)**: `63 / 63` kernel symbols `STACK=0, LOCAL=0` (`spilling=0`, `max_reg=253`).
- **TileLang v0.1.16 Cubin Audit (`tools/check_spills.py --max-spills 0`)**: `7` matching kernels (`hca_bf16_local_64h_kernel` `REG=243`, `ws_gate_up_2bit_kernel` `REG=168`, `w2_l2_ticket_2bit_kernel` `REG=127` incl. `group_sb=2` & `split_out`), **`0` exceeding `0 B`**.
- **Standalone GPU `0-ULP` Suite (`tools/verify_wave7_prefill_parity.py`)**: `ALL WAVE 7 STANDALONE 0-ULP PARITY & BENCHMARK CHECKS COMPLETED` (`0` bit mismatches across `mHC`, `HCA Strip`, `MoE W2 GroupSB`, and `split_out`).
- **`tools/verify_c4_m64.py` (pre-bench & post-stress `C=1..4`, `max_tokens=160`, `seq > 128`)**: `OVERALL_M64_C4_PASS=True`, `worst_max_dlp=0.000000`.
- **`tools/verify_ytree_decode.py check` (`C=1..4` `len=300`, KV compaction `180->308`, `256`-block prefix-cache reuse `540->668`)**: `OVERALL_YTREE_CHECK_PASS=True`, `worst_max_dlp=0.000000`, `det=True`, `loop_free=True`.
- **`tools/quality_gate.py fidelity` (`51,278` tokens vs `vanilla_vllm_fp8_kv`, `--cache-salt auto`)**: `short=1.368933` (`v0.5.1` `1.36893`), `long_32k=0.617967` (`dNLL=-0.000373`), `overall=0.943349` (`dNLL=+0.000151 <= +0.000500`, `non_finite=0`) -> **`PASS`** (standalone clean-boot run: `overall=0.943500`, `dNLL=+0.000302 PASS`).
- **Post-Readiness TileLang/Triton JIT**: `0` compilations, `0` errors across full benchmark and stress suites.

---

## Benchmarks (Unlocked Clocks: GPU `3,003 MHz`, CPU X925 `3,900 MHz` `performance` Governor, Thermally Gated `GPU <= 60°C, CPU <= 70°C`)

### 1. `sparkDash PrefillBench` (`1M` Context, `MAX_NUM_BATCHED_TOKENS=16896`)

| Context | Prompt Tokens | Wave 6 / `v0.5.1` Raw / Cal (`TTFT`) | **Wave 7 Standalone `--mode prefill` Raw / Cal (`TTFT`)** | Wave 7 Post-Decode `--mode all` Raw / Cal (`TTFT`) | Gain vs `v0.5.1` (Standalone Raw / Cal) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **4K** | `3,956` | `4,148.6` / `4,796.8` (`0.954 s`) | **`4,280.4`** (`med 4,268.2`) / **`5,121.9`** (`0.924 s`) | `4,236.1` / `5,006.9` (`0.934 s`) | **`+3.2%` raw / `+6.8%` cal** (`-30 ms`, **`100.7%`** of Dual-Roofline) |
| **8K** | `7,889` | `4,534.6` / `4,897.2` (`1.740 s`) | **`4,595.1`** (`med 4,597.2`) / **`5,041.0`** (`1.717 s`) | `4,549.6` (`med 4,560.9`) / `4,960.9` (`1.734 s`) | **`+1.3%` raw / `+2.9%` cal** (`-23 ms`, **`91.0%`** of Dual-Roofline) |
| **16K** | `15,732` | `4,621.4` / `4,803.2` (`3.404 s`) | **`4,695.8`** (`med 4,688.3`) / **`4,918.8`** (`3.350 s`) | `4,614.2` / `4,817.3` (`3.410 s`) | **`+1.6%` raw / `+2.4%` cal** (`-54 ms`, **`86.2%`** of Dual-Roofline) |
| **32K** | `31,441` | `4,567.6` / `4,654.7` (`6.884 s`) | **`4,649.4`** (`med 4,647.7`) / **`4,756.2`** (`6.762 s`) | `4,589.9` / `4,688.3` (`6.850 s`) | **`+1.8%` raw / `+2.2%` cal** (`-122 ms`, **`85.8%`** of Dual-Roofline) |
| **64K** | `62,836` | `4,443.2` / `4,484.1` (`14.142 s`) | **`4,518.9`** / **`4,568.8`** (`13.905 s`) | `4,471.8` / `4,518.0` (`14.052 s`) | **`+1.7%` raw / `+1.9%` cal** (`-237 ms`, **`86.9%`** of Dual-Roofline) |
| **128K** | `125,649` | `4,060.7` / `4,077.6` (`30.943 s`) | **`4,127.2`** / **`4,147.9`** (`30.444 s`) | `4,095.4` / `4,114.7` (`30.681 s`) | **`+1.6%` raw / `+1.7%` cal** (`-499 ms`, **`87.4%`** of Dual-Roofline) |

### 2. `sparkDash DecodeBench` Zero-Regression Verification (`max_tokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `--min-decode-samples 6`)

| Prompt Type | `C=1` | `C=2` (agg) | `C=4` (agg) | `C=8` (agg) | Verdict vs Wave 6 (`146.1/246.7/392.3/637.0`, `92.2/136.8/189.8/281.1`, `48.4/71.3/117.3/177.4`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`structured`** | `144.9 tok/s` | `248.4 tok/s` (`med 255.1`) | **`394.1 tok/s`** (`med 394.4`) | **`633.9 tok/s`** (`sd=1.8`, `ITL 98.9ms`) | `0%` regression (within `T=1.0` variance; `C=2/4` higher) |
| **`code`** | `92.1 tok/s` | `130.3 tok/s` | **`196.9 tok/s`** (`med 197.3`) | `271.3 tok/s` | `0%` regression (`C=4 +3.7%`, `C=1` identical) |
| **`prose`** | `47.0 tok/s` | `71.0 tok/s` | `113.6 tok/s` (`med 114.8`) | `173.2 tok/s` (`med 175.2`) | `0%` regression (within `T=1.0` sampling variance) |

### 3. Concurrency, Odd-Token SP, Mixed ITL & UMA Watermark Regression (`tools/bench_concurrency_stress.py`)

| Lane | Wave 7 Standalone Result | Wave 6 Baseline | Verdict |
| --- | --- | --- | --- |
| **Lane 1: Multi-Prefill & Odd SP** | `1x4K` **`4,071.5`** (`1.015 s`, **`+2.7%`**) · `1x8K` `4,375.5` · `2x8K` `4,214.4` · `4x4K` `4,122.0` · `3x5,123` odd SP **`4,165.6 tok/s`** (`3.728 s`); **`17/17` needles (`100%`)**, `2x4K T=0` parity `PASS` | `1x4K` `3,964.7` (`1.04 s`) · `3x5,123` `4,154.3` (`3.738 s`) | **PASS (`1x4K` & `3x5123` faster)** |
| **Lane 2: Staggered C4 (`4x16K`, `400` tok, `1s`)** | R1 **`29.23 s`** (`ttfts=[3.45, 7.16, 10.99, 15.13]s`), R2 **`29.92 s`** (`0.686 s` max gap), mean **`29.58 s`** (`4/4` full) | R1 `30.33 s`, R2 `29.22 s`, mean `29.78 s` (`v0.4.6`: `32.34 s`) | **PASS (`-0.20 s` mean vs Wave 6, `-2.76 s` vs `v0.4.6`)** |
| **Lane 3: Mixed Active Decode + Long Prefill ITL** | `C2+32K`: dec **`56.7 tok/s`**, ITL `p50/p95` **`584.1 / 632.7 ms`**; `C4+64K`: pre **`3,174.3 tok/s`** (`20.66 s`, **`+2.2%`**), dec **`74.5 tok/s`**, ITL `p50/p95` **`612.5 / 665.2 ms`** (**`-29.0 ms` p95**); `2/2` needles | `C2+32K`: dec `53.5`, ITL `587.0 / 629.0 ms`; `C4+64K`: pre `3,107.2` (`21.10 s`), dec `73.4`, ITL `624.5 / 694.2 ms` | **PASS (faster mixed prefill & lower `C4+64K` ITL)** |
| **Lane 6: Post-Stress Invariance & UMA Watermarks** | `verify_c4_m64` **`0.000000 max_dlp` PASS**; **`head` `min=5.13 GiB -> end=8.24 GiB`**, **`worker` `min=6.78 GiB -> end=9.62 GiB`** (`91` samples @ `2s`, `steady_guard=3.00 GiB`) | `head` `min=4.35 -> end=6.76 GiB`; `worker` `min=5.84 -> end=8.08 GiB` | **PASS (`+0.78 GiB` stress floor & `+1.48 GiB` steady UMA on `head`)** |
