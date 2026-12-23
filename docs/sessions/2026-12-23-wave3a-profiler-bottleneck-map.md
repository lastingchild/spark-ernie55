# Wave 3A Ground-Truth Profiler Bottleneck Map & Lossless Optimization Targets (2026-12-23 KST)

## 1. Purpose & Measurement Setup
After standalone GB10 cold-DRAM ablations rejected both Wave 3B (`block_M=64` 2D-TMA MoE) and Wave 4 (`W8A16` GEMV, grouped `wo_a`, `Decode MoE LPT`, `G16` LM Head) against existing `TileLang` kernels, we captured full PyTorch CUDA traces on the current production Wave 3A build to establish an up-to-date, hardware-measured bottleneck map before starting any further lossless (`0-ULP`) optimization work.

- **Engine / Commit:** `spark-ernie55` `main` (`3210b42`, Wave 3A image `e839b1c14a0e`, `PROFILE=lossless`, `KV=21.00 GiB`, `MAX_NUM_BATCHED_TOKENS=16896`, `SPARKNET_MULTI_CTA=1`, `SPARKNET_MULTI_CTA_MIN_BYTES=524289`, `SPARK_ERNIE_PACK_MOE_GATE=1`)
- **Hardware & Clocks:** `2x DGX Spark (GB10, SM121)` over 200GbE DirectMesh RoCE (`TP=2`), GPU clocks unlocked (`3,003 MHz`), CPU `performance` governor unlocked
- **Profiler:** vLLM built-in `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/prof"}'` via `/start_profile` and `/stop_profile` (rank 0 traces analyzed with interval-union GPU busy/idle detection and sweep-line multi-stream wall-time attribution)
- **Workloads Captured (4 traces):**
  1. `prefill_16k`: Fresh-salt `15,826`-token cold prompt (`cached_tokens=0`, single-chunk, `max_tokens=1`, `T=0`)
  2. `decode_c1`: Steady-state `C=1` (`T=1.0, top_p=0.95`, 18 profiled steps, `acc=2.52`)
  3. `decode_c4`: Steady-state `C=4` (`T=1.0, top_p=0.95`, 12 profiled steps, `acc=3.22`)
  4. `decode_c8`: Steady-state `C=8` (`T=1.0, top_p=0.95`, 12 profiled steps, `acc=2.86`)
- **Post-capture Cleanup:** Restored production clock caps (`<= 2,000 MHz` GPU / CPU cap) and production serving (`PROFILE=lossless`, `KV=21.00 GiB`, `steady memguard active`, rank 0/1 idle `MemAvailable` `7.58 / 9.00 GiB`).

---

## 2. 16K Cold Prefill Breakdown (`15,826 tok`, 1-Chunk)
- **Wall / GPU Span:** `3,794.9 ms` HTTP wall (`4,170 tok/s`) · `3,703.51 ms` GPU trace span (`7,475` GPU events)
- **GPU Busy (interval union):** `3,525.48 ms` (**`95.2%`**) · **GPU Kernel Sum:** `3,529.20 ms` (`1.00x` stream overlap, single compute stream `s=77`)
- **GPU Idle Bubble:** **`178.04 ms` (`4.8%`)** (`>= 50 us`: `171.34 ms`, `>= 1 ms`: `163.01 ms` across `64` gaps)

### Family Breakdown
| Family / Block | Total ms | % GPU Sum | % Wall | Calls | Notes |
|---|---:|---:|---:|---:|---|
| **Dense GEMM** (`deep_gemm` FP8xFP4 + `nvjet` + `bf16`) | `934.81` | `26.5%` | `25.2%` | 1,053 | DeepGEMM SM120 near hardware ceiling |
| **Routed MoE GEMM** (`moe_grouped_fp8_fp4_gemm`, 42L) | `883.48` | `25.0%` | `23.9%` | 84 | `69.7 GB` MXFP4 weights + `42.4 TFLOP` (`block_M=96`) |
| **HCA Attention + VHA** (`hca_bf16` + `_vha_inv_rope_quant`) | `537.23` | `15.2%` | `14.5%` | 389 | `hca_bf16_1tok_1sync` `324.8 ms` (74x) + `_vha_tp2_fp8_inv_rope_quant_noz` `161.7 ms` (74x) |
| **mHC SP Fused** (`mhc_sp_post_project` + `pre_sinkhorn`) | `390.22` | `11.1%` | `10.5%` | 3,674 | 384-row L2 tiled (`1,680` full + `84` tail pairs), ~`54.6 GB` DRAM (~70% ceiling) |
| **DSA Sparse MLA Prefill (`main_kernel`, 5L)** | **`255.71`** | **`7.3%`** | **`6.9%`** | **5** | **`51.14 ms/layer` (5.8x slower per layer than HCA `8.78 ms/layer`)** |
| **GPU Idle Bubble** (Rank 0 VHA DBO + misc sync) | **`178.04`** | - | **`4.8%`** | 64 (`>=1ms`) | **`72.08 ms`** (`37x x 1.95 ms`) pure idle in Rank 0 `seq1` wait + `16.18 ms` (5x DSA VHA) |
| **MoE Dispatch / Combine / Router** (`moe_combine` `139.9`) | `157.75` | `4.5%` | `4.3%` | 292 | `moe_combine_kernel` `139.88 ms` (`82x x 1.71 ms`) |
| **DSA Indexer + BMM** (`_bmm_small_m` + `mqa_logits`) | `89.30` | `2.5%` | `2.4%` | 53 | `_bmm_small_m_invariant` `40.4 ms` + `sm120_fp8_mqa_logits` `30.8 ms` |
| **Quant / Act / Cast** (`_sigmoid_mul_quant` `53.3`) | `84.80` | `2.4%` | `2.3%` | 183 | Includes `per_token_cast` `18.4 ms` |
| **Comm / RoCE** (`roce_add_sys` `36.2` + `roce_copy_sys` `25.8`) | `78.12` | `2.2%` | `2.1%` | 259 | 200GbE 0-SM DBO |
| **Mem / Eltwise / Misc** (`_unpack_peer_slot`, `discard_l2`, `zero_kv`) | `117.75` | `3.3%` | `3.2%` | 1,480 | `_unpack_peer_slot` `25.2 ms` + `_discard_l2` `15.0 ms` + `zero_kv_blocks` `14.8 ms` |

### Top Prefill GPU Idle Gaps (`>= 1 ms`)
| Total Gap (ms) | Count | Avg (ms) | Preceding Kernel -> Next Kernel | Root Cause |
|---:|---:|---:|---|---|
| **`72.08`** | **37** | **1.95** | `_vha_tp2_fp8_inv_rope_quant_noz` -> `_vha_tp2_fp8_inv_rope_quant_noz` | `attention.py:3262` (`if sp.rank != 0:`) skips `wo_a[0:s0]` on rank 0 before `_vha_wait_and_stage_recv(seq1)`, leaving rank 0 idle behind `seq1` RDMA |
| `25.50` | 1 | 25.50 | `Memcpy DtoD` -> `deep_gemm::sm120_fp8_fp4_gemm_1d1d_impl` | One-time chunk startup host/metadata sync |
| `18.11` | 10 | 1.81 | `Memcpy DtoH` -> `Memcpy HtoD` | Host-side sync points across chunk |
| **`16.18`** | **5** | **3.24** | `_vha_ut_only_send_slot_kernel` -> `elementwise_kernel` | 5 DSA layers VHA RDMA wait bubble |

---

## 3. Steady-State Decode Breakdown (`C=1 / C=4 / C=8`, `T=1.0, top_p=0.95`)

### Step Summary & GPU Utilization
| Concurrency | Profiled Steps | Wall / Step (ms) | GPU Busy / Step (ms) | GPU Busy % | GPU Idle / Step (ms) | Stream Overlap (`Sum/Busy`) |
|---|---:|---:|---:|---:|---:|---:|
| **`C=1`** | 18 | `57.02` | `56.18` | **`98.5%`** | `0.84` (`1.5%`) | `1.56x` |
| **`C=4`** | 12 | `105.65` | `104.80` | **`99.2%`** | `0.85` (`0.8%`) | `1.25x` |
| **`C=8`** | 12 | `130.59` | `129.97` | **`99.5%`** | `0.62` (`0.5%`) | `1.20x` |

### Sweep-Line Wall-Time Attribution (`Share ms/step` / `Solo ms/step` / `Raw ms/step`)
At every atomic interval with `k` concurrently executing kernels across CUDA Graph streams, `Share` attributes `dt / k` (summing to exact `GPU Busy / step`), `Solo` attributes time when `k == 1` (100% unoverlapped critical path), and `Raw` is raw kernel duration sum.

| Kernel / Component | `C=1` (`57.02 ms/stp`) Share / Solo / Raw | `C=4` (`105.65 ms/stp`) Share / Solo / Raw | `C=8` (`130.59 ms/stp`) Share / Solo / Raw | Hardware Roofline Diagnosis |
|---|---:|---:|---:|---|
| **`moe_grouped_fp8_fp4_gemm`** | `19.73` (`34.6%`) / `15.21` / `24.58` | `60.05` (`56.8%`) / `57.24` / `63.15` | `78.88` (`60.4%`) / `75.67` / `82.31` | ~85-90% of GB10 `245 GB/s` LPDDR5X ceiling |
| **`gemm_mxfp8_kernel`** | `14.48` (`25.4%`) / `6.90` / `24.62` | `16.31` (`15.4%`) / `9.17` / `25.05` | `17.76` (`13.6%`) / `9.32` / `27.60` | Weight-BW bound across 45 layers (flat `25-28 ms` raw) |
| **`vocab_packed_projection`** (LM Head + `N=1024` routers/wkv) | **`4.76` (`8.3%`)** / `3.27` / `7.31` | **`6.02` (`5.7%`)** / `4.43` / `7.99` | **`6.87` (`5.3%`)** / `5.28` / `8.61` | Target LM Head (`618 MB`, `2.56 ms`) is at **`99.6%`** DRAM ceiling; `70x/stp` `N=1024` routers/wkv (`6 MiB` each, `grid=(1,64,1)` = 1.33 waves on 48 SMs) run at only `35-48%` BW efficiency (`50-76 us` vs `24.5 us` floor) |
| **`comm/roce` total** | `3.43` (`6.0%`) / `2.50` / `4.65` | `6.31` (`6.0%`) / `4.73` / `8.49` | **`8.71` (`6.7%`)** / **`6.46`** / `11.35` | At **`C=8`**, 3-kernel Multi-CTA (`stage_multi` `0.50` + `wait_flags` `2.97` + `reduce_multi` `0.57`) fires **`56x/step`** and runs **`4.04 ms/stp` 100% SOLO** (zero stream overlap); `C=4` also triggers `16x/step` (`0.85 ms` SOLO) |
| **`L2PrefetchKernel`** | `4.95` / **`0.03`** / `12.00` | `4.10` / **`0.01`** / `9.32` | `1.66` / **`0.003`** / `3.76` | Side-stream prefetches; `99.8%` hidden (`solo <= 0.03 ms`) |
| **`mhc_fused_bm_kernel`** | `1.01` (`1.8%`) / `0.05` / `2.29` | `2.03` (`1.9%`) / `0.80` / `3.59` | `2.88` (`2.2%`) / `1.97` / `3.91` | 90 calls/step |
| **`vocab_mxfp8_mxfp4_projection`** | `1.39` (`2.4%`) / `1.39` / `1.39` | `1.41` (`1.3%`) / `1.41` / `1.41` | `1.50` (`1.1%`) / `1.50` / `1.50` | DSpark draft LM head + Markov |
| **`sparse_mla_decode_dsv4`** | `0.91` (`1.6%`) / `0.60` / `1.23` | `1.23` (`1.2%`) / `1.18` / `1.29` | `1.53` (`1.2%`) / `1.51` / `1.54` | FlashInfer SM120 sparse MLA |
| **`fused_split_sigmoid_topk10`** | `0.52` (`0.9%`) / `0.52` / `0.53` | `0.52` (`0.5%`) / `0.51` / `0.52` | `0.50` (`0.4%`) / `0.50` / `0.50` | Wave 1 SM121 AOT zero-spill |
| **`_bmm_small_m_invariant`** | `0.45` (`0.8%`) / `0.45` / `0.45` | `0.53` (`0.5%`) / `0.53` / `0.53` | `0.56` (`0.4%`) / `0.56` / `0.56` | DSA decode BMM |

### Key Decode Takeaway
`MoE + Dense GEMM + LM Head` already consume **`75-80%` of total decode wall time** at **`85-99.6%` of GB10's physical LPDDR5X bandwidth ceiling**, and GPU busy is already **`98.5-99.5%`**. Consequently, micro-kernel rewrites on decode GEMMs have almost no headroom left (explaining why Wave 4 `W8A16` / `Decode MoE LPT` / `G16` all regressed). Beyond the two concrete non-GEMM decode targets below, larger lossless decode gains (`+8-15%`) must come from **raising DSpark lossless acceptance (`acc`)** (cross-request recall / wider tree verification) to amortize the DRAM-bound step across more accepted tokens.

---

## 4. Ranked Top 3 Strictly Lossless (`0-ULP`) Optimization Targets

### Target 1 (Highest Impact · Prefill 16K-128K): DSA Sparse MLA Prefill Kernel (`_dsa_extend_kernel`)
- **Code:** `overlay/vllm/models/ernie5_5/nvidia/dsa_sm120.py` (`_dsa_extend_kernel`, profiled as `main_kernel`)
- **Measured Cost:** **`255.71 ms` (`6.9%` of 16K prefill)** across just **5 DSA layers** (`51.14 ms/layer`, **5.8x slower per layer** than 37 HCA layers at `8.78 ms/layer`). Scales linearly with sequence length (~`0.5 s` at 32K, ~`1.0 s` at 64K, ~`2.0 s` at 128K).
- **Hardware Bottleneck:** Trace launch metadata shows `grid=(1, 15826, 1)`, `block=(256, 1, 1)`, **`regs=255`** (register spill into local memory from `acc_o[32, 512]` FP32 + `Q_nope[32, 512]` BF16 fragments), **`smem=97,280 B`** (`95 KiB / 100 KiB` -> **1 CTA/SM**), and FP8-to-BF16 dequant into SMEM followed by BF16 MMA (`1x` Tensor Core throughput).
- **Lossless Plan:** Eliminate register spills and unlock `2 CTAs/SM` via `block_H=16` (`grid=(2, rows, 1)` halves `acc_o` and `Q_nope` register pressure) with vectorized FP8 unpack, or native SM120 FP8 sparse MLA MMA (`2x` FLOPs + halved `K_nope` SMEM).
- **Estimated Gain:** **`-100 to -160 ms`** at 16K (**`+2.8% to +4.5%`**), **`-400 to -800 ms`** at 64K-128K.

### Target 2 (Zero-Risk Pipeline + Prefill CUDA Kernel): Rank-0 VHA DBO Idle Gap + `_vha_tp2_fp8_inv_rope_quant_noz`
- **Code:**
  - Pipeline schedule: `overlay/vllm/models/ernie5_5/nvidia/attention.py:3262-3362`
  - Triton kernel: `overlay/vllm/models/ernie5_5/nvidia/attention.py:789` (`_vha_tp2_fp8_inv_rope_quant_noz_kernel`)
- **Measured Cost:**
  - **`72.08 ms`** pure GPU idle (`37` HCA layers x `1.95 ms`) on rank 0 because `if sp.rank != 0:` defers all 4 groups of `wo_a[0:s0]` until after `_vha_wait_and_stage_recv(seq1)`, leaving rank 0 completely idle behind `seq1` wire time (plus `16.18 ms` across 5 DSA layers).
  - **`161.66 ms` (`4.6%` of 16K prefill)** in Triton `_vha_tp2_fp8_inv_rope_quant_noz_kernel` (`74` calls x `2.18 ms`, half as expensive as HCA attention itself).
- **Lossless Plan:**
  1. Balance rank 0's `wo_a[0:s0]` overlap behind `seq1` (same GEMMs, identical accumulation order = **`0-ULP` bit-exact**) to eliminate the `72 ms` idle bubble while keeping sufficient work behind `peer_first_fp8_linear_rs_dbo`.
  2. Port `_vha_tp2_fp8_inv_rope_quant_noz_kernel` to an AOT zero-spill `ernie55_sm121` CUDA kernel (following Wave 2's `situ_mul_fp8_quant_deepgemm` pattern).
- **Estimated Gain:** **`-50 to -70 ms`** (DBO schedule fix alone) + **`-60 to -80 ms`** (CUDA port) = **`-110 to -150 ms`** at 16K (**`+3.0% to +4.2%`**).

### Target 3 (Immediate Decode A/B + Small-Grid Tile): `SPARKNET_MULTI_CTA=0` (`C=4/8`) + `N=1024` Packed Router/wkv Grid Tuning
- **Code:**
  - RoCE Multi-CTA threshold: `scripts/tp2.sh:74-76` (`SPARKNET_MULTI_CTA`, `SPARKNET_MULTI_CTA_MIN_BYTES=524289`)
  - `N=1024` packed BF16 projections: `overlay/vllm/models/ernie5_5/nvidia/moe.py:943-950` and `overlay/vllm/models/ernie5_5/nvidia/attention.py:1590-1598`
- **Measured Cost:**
  - At `C=8`, `56` AllReduces/step exceed `512 KiB` and switch to 3-kernel Multi-CTA (`stage_multi` + `wait_flags` + `reduce_multi`), consuming **`4.04 ms/step` 100% SOLO** (zero stream overlap, unlike 1-kernel `oneshot_allreduce`); `C=4` also triggers `16x/step` (`0.85 ms/step` SOLO).
  - `70.3 calls/step` of `N=1024, K=4096` 12-bit `vocab_packed_projection` (`4.02 ms/step` raw in `C=1`) launch `grid=(1, 64, 1)` (`block_N=16, threads=64`), creating a `1.33`-wave tail imbalance on 48 SMs (`35-48%` DRAM efficiency vs `99.6%` on target LM head).
- **Lossless Plan:**
  1. Run a zero-rebuild A/B with `SPARKNET_MULTI_CTA=0` (and/or `SPARKNET_MULTI_CTA_MIN_BYTES=1048577`) across `C=1/2/4/8`.
  2. Tune `block_N=8` (128 CTAs, `2.67` waves, identical K-reduction order = `0-ULP`) or SM-multiple tiling for `N=1024, K=4096` routers/wkv.
- **Estimated Gain:** **`-1.5 to -2.5 ms/step`** at `C=8` (`+1.2% to +2.0%`), **`-1.0 to -1.5 ms/step`** at `C=1` (`+1.8% to +2.7%`).
