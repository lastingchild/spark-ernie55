# 2026-12-23 - Wave 3B Ablation: Native SM121 2D-TMA MXFP4 MoE (`block_M=64`) & L2 `hq` Batching

- **Date (KST)**: 2026-12-23
- **Base commit**: `313396e` (Wave 3A on `main`)
- **Target**: `baidu/ERNIE-5.5-Flash-Preview` TP2 on 2x NVIDIA DGX Spark (`GB10`, `sm_121a`)
- **Scope**: Lossless evaluation (`PROFILE=lossless`, `SPARK_ERNIE_SM121_MOE_FAST_TICKET=0`) of the rebased Wave 3B 2D-TMA MXFP4 MoE patch (`sm121_moe_w13_2dtma_situ_mxfp8_kernel`, `sm121_moe_w2_2dtma_combine_kernel<false>`, `moe_combine_slot10_bf16_kernel`, and `moe_sort_*`), plus an ablation of L2 `hq` batching directly on top of the existing `TileLang` `prefill_block_M=96` MoE kernels.
- **Verdict**: **Rejected** (kept `main` at `313396e` Wave 3A; production `:8100` restored cleanly).

## 1. Build, Zero-Spill Audit, and GPU `0-ULP` Parity Bring-Up

1. **AOT Compile (`sm_121a`)**: Compiled all `52` symbols cleanly (`max_reg=128`, `max_static_smem=30,976 B`, `spilling=0`, `STACK=0, LOCAL=0`):
   - `sm121_moe_w13_2dtma_situ_mxfp8_kernel`: `REG=112, STACK=0, LOCAL=0`
   - `sm121_moe_w2_2dtma_combine_kernel<false>` (`slot10` lossless): `REG=120, STACK=0, LOCAL=0`
   - `moe_combine_slot10_bf16_kernel`: `REG=56, STACK=0, LOCAL=0`
   - `moe_sort_*` (4 kernels): `REG=15..48, STACK=0, LOCAL=0`
2. **Bugs Found & Fixed During Live GB10 Parity Bring-Up**:
   - **Test harness**: `tools/verify_wave3b_moe_parity.py` called non-existent `prepare.prepare_all()` (`plan.declare_kernels()` already compiles and binds standalone kernels).
   - **Cross-CTA `hq` L2 discard race (data corruption / `NaN`)**: Initial GPU parity failed at `M=128` (`202,576` differing elements with `NaN` on dirty workspace and `3200 -> 3168` on zeroed workspace). `sm121_moe_w2_2dtma_combine_kernel<false>` executed `discard.global.L2` on `hq` inside `bn == n_blocks - 1` (`bn=15`) while sibling `bn=0..14` CTAs were still reading `hq`, invalidating dirty L2 lines without writeback. Moving `hq` discard to a post-`W2` kernel (`w3_discard_l2_range_kernel`) eliminated the corruption.
   - **Warp L2 discard race + 3.3x combine slowdown**: `moe_combine_slot10_bf16_kernel` lacked `__syncwarp()` before `discard.global.L2` inside the `k = 0..topk-1` loop, and the inline `discard.global.L2` serialized memory loads across `k`, throttling combine bandwidth to `71.1..71.9 GB/s` (`5.35 ms` @ 8K, `10.63 ms` @ 16K). Disabling inline `discard` immediately restored **`234.2..238.8 GB/s`** (`1.594 ms` @ 8K, `3.217 ms` @ 16K).
3. **Post-Fix GPU Parity (`M = 128 .. 8,448`)**:
   - All 8 shapes (`128, 257, 513, 1638, 1639, 2048, 4096, 8448`) passed **`lossless_ulp_diff=0`, `deferred_sp_diff=0`, `ticket_rep_diff=0`** (`0-ULP` bitwise parity vs `TileLang`).

## 2. Standalone GB10 Benchmarks (`3,003 MHz` Unlocked, `E=512, topk=10, H=2048, I=1024`)

### A. Stage-by-Stage Breakdown: `TileLang` (`313396e`) vs Wave 3B (`slot10` Lossless)

| `M` | `TL total` | `TL disp` | `TL W13` | `TL W2` | `TL comb` | `W3B slot10` (inline `discard`) | `W3B def` (`sort+W13+W2`) | `W3B comb` (`discard=False`) | `W3B slot10` (combine fixed) | Delta vs `TileLang` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `128` | `6.224 ms` | `0.016` | `4.174` | `2.046` | `0.009` | `6.345 ms` | `6.315` | `~0.03` | `~6.34 ms` | `+1.9%` |
| `512` | `7.216 ms` | `0.015` | `4.809` | `2.374` | `0.026` | `7.509 ms` | `7.158` | `~0.10` | `~7.26 ms` | `+0.6%` |
| `2,048` | `8.419 ms` | `0.055` | `4.946` | `2.810` | `0.398` | `9.077 ms` | `7.773` | `0.394` | **`8.167 ms`** | **`-3.0%`** |
| `4,096` | **`9.642 ms`** | `0.028` | `5.305` | `3.391` | `0.803` | `12.316 ms` | `9.601` | `0.773` | `10.374 ms` | `+7.6%` |
| `8,448` | **`13.677 ms`** | `0.047` | `7.528` | `4.509` | `1.663` | `18.966 ms` | `13.520` | `1.594` | `15.114 ms` | `+10.5%` |
| `16,896` | **`24.888 ms`** | `0.086` | `14.091` | `7.088` | `3.317` | `34.701 ms` | `23.122` | `3.217` | `26.339 ms` | `+5.8%` |

Per-kernel `torch.profiler` breakdown of Wave 3B `slot10` (`kMoeL2BatchMaxTiles=165`):
- `M = 8,448` (`12` batches): `W13 = 9.090 ms` (vs `TL 7.528 ms`), `W2 = 5.162 ms` (vs `TL 4.509 ms`), `sort = 0.040 ms`, `w3_discard_l2_range = 0.009 ms`.
- `M = 16,896` (`20` batches): `W13 = 15.330 ms` (vs `TL 14.091 ms`), `W2 = 8.296 ms` (vs `TL 7.088 ms`), `sort = 0.067 ms`, `w3_discard_l2_range = 0.003 ms`.

### B. Direct Ablation: L2 `hq` Batching on `TileLang` (`prefill_block_M=96`, `0-ULP` Exact)

To isolate whether L2 `hq` residency (`W13` -> `W2` sliced over `bt` tiles reusing `hq[:bt * 96]`) helps once `prefill_block_M=96` + hardware TMA `16U4_ALIGN16B` + `LDSM.U4x16P64TO8` are preserved:

| `M` | `ntiles` (`bm=96`) | Unbatched `TL W13+W2` | `bt=64` | `bt=96` | `bt=128` | `bt=160` | `bt=224` | `bt=320` | Best Delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4,096` | `939` | `8.796 ms` | `8.923` | `8.767` | `8.575` | `8.622` | `8.603` | **`8.501`** | `-0.295 ms` (`-3.4%`) |
| `8,448` | `1,392` | `11.895 ms` | `12.187` | `12.023` | `11.921` | `11.941` | `11.841` | `12.961` | `-0.054 ms` (`-0.5%`, flat) |
| `16,896` | `2,272` | **`21.015 ms`** | `21.898` | `21.706` | `21.468` | `21.378` | `22.264` | `21.488` | **`+0.363 ms` (`+1.7%` slower)** |

All batched runs verified `0-ULP` (`diff=0` across all elements).

## 3. Root-Cause Findings

1. **Outdated baseline assumptions in the Wave 3B plan**: Current `main` (`313396e`) `overlay/vllm/models/deepseek_v4_1/tilelang/moe.py` already implements:
   - `fuse_swiglu=True` (`0 B` `gate_up` intermediate DRAM buffer).
   - **`prefill_block_M = 96`** vs Wave 3B's `block_M = 64`, reducing expert weight reads by `33%` (`2` vs `3` tiles/expert @ 8K, `4` vs `6` tiles/expert @ 16K = `-1,572 MiB/layer` less weight traffic at 16K).
   - **Hardware TMA `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B` + `LDSM.U4x16P64TO8`** (`sm_121a` hardware E2M1 unpack vs Wave 3B's scalar `LDS.U16` + software `w3_e2m1x8_expand`), `3`-stage async pipeline, `prefill_swizzle_panel = 8`, and PDL chaining.
2. **Why L2 `hq` batching is net-negative at `8K..16K`**: At `M = 16,896`, `hq` traffic (`178 MB` write in `14.1 ms` W13 + `178 MB` read in `7.1 ms` W2) is already hidden behind MMA compute and weight streaming (`12.7..25 GB/s` vs `238 GB/s` DRAM peak). Splitting into `14..20` sequential `W13`/`W2` batches breaks PDL overlap and adds wave-tail drain overhead (`+0.36 ms` @ 16K).

## 4. Production Restoration

- Restored `spark-ernie55:8f3312602` on both nodes from `spark-ernie55:8f3312602-wave3a` (`e839b1c14a0e`), kept `main` at `313396e`, re-enabled GPU `2,000 MHz` / X925 CPU `3,000 MHz` clock limits, and verified `:8100/health` `HTTP 200` (`PROFILE=lossless`, `KV=21.00 GiB`, idle `MemAvailable` head `7.63 GiB` / worker `9.00 GiB`, `steady memguard active`).
