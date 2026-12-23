# ERNIE-5.5-Flash TP=2 Hardware Roofline & Ideal `tok/s` Analysis (2× DGX Spark GB10)

This document derives the theoretical and empirical lossless (`0-ULP` / unmodified checkpoint weights) throughput ceilings for **`baidu/ERNIE-5.5-Flash-Preview` on `TP=2` (`2× NVIDIA DGX Spark GB10`)**, anchored against:

1. Measured GB10 (`sm_121a`) hardware ceilings (`245 GB/s` practical LPDDR5X DRAM copy/stream bandwidth out of `273 GB/s` peak, `145-165 TFLOP/s` FP8 DeepGEMM, `255-289 TFLOP/s` packed-FP4 Tensor Core MMA, `66.8 TFLOP/s` BF16 cuBLAS, `24 MiB` L2 cache per GPU = `48 MiB` aggregate at `TP=2`, dual-rail `200GbE` ConnectX-7 RoCEv2 at `~20-23 GB/s` practical unidirectional wire rate), and
2. [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) (`spark-ds41f-1221`, **`TP=4` · `4× DGX Spark GB10`**, lossless native `DeepSeek-V4.1-Flash-1214`) official `SparkModelBench` and `Sonar` measurements, used as an empirical reference for achievable GB10 Tensor-Core, TMA, and DirectMesh utilization.

It then compares **`spark-ernie55` `v0.5.1`** (post-Wave 6) against both the **Tensor-Core-Scaled `ds41f-1221` Projection** and the **True GB10 Dual-Roofline (Tensor-Core + LPDDR5X Bandwidth) Physical Ceiling**, under both **Unlocked Clocks (`3,003 MHz` GPU / `3,900 MHz` CPU)** and **Enntity House Protocol (`2,200 MHz` GPU / `3,000 MHz` CPU)**.

---

## 1. Executive Summary: Wave 8 (`v0.5.3`), Wave 7 (`v0.5.2`) & `v0.5.1` Achievement vs Ideal Ceilings

| Workload / Depth | `ds41f-1221` Measured (`TP=4`, `3,003 MHz`) | `ERNIE-5.5` TC-Scaled Ideal (`TP=2`, `3,003 MHz`) | `ERNIE-5.5` True GB10 Dual-Roofline (`3,003` / `2,200 MHz`) | **Wave 8 Measured (`3,003 MHz` Raw / Cal)** | `v0.5.1` Measured (`2,200 MHz` RigMark) | Achievement vs Dual-Roofline (`3,003` / `2,200 MHz`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prefill `4K`** | - | `4,200 tok/s` | `4,250` / `4,100 tok/s` | **`4,320.8`** (`med 4,348.8`) / **`5,646.8`** *(`W7`: `4,280.4`)* | - | **`101.7%`** (`med 102.3%`, `102.9%` vs TC-Ideal) |
| **Prefill `8K`** | `10,917 tok/s` | `5,518 tok/s` | `5,050` / `4,780 tok/s` | **`4,599.8`** (`med 4,603.2`) / **`5,259.0`** *(`W7`: `4,595.1`)* | **`4,438.3 tok/s`** | **`91.1%` / `92.9%+`** (`med 91.2%` of `3,003` Dual-Roofline) |
| **Prefill `16K`** | - | `6,353 tok/s` | `5,450` / `5,050 tok/s` | **`4,734.1`** (`med 4,744.5`) / **`5,061.6`** *(`W7`: `4,695.8`)* | - | **`86.9%`** (`med 87.1%`, `-81 ms` vs `v0.5.1`) |
| **Prefill `32K`** | `15,110 tok/s` | `6,381 tok/s` | `5,420` / `4,980 tok/s` | **`4,725.3`** (`med 4,721.2`) / **`4,883.1`** *(`W7`: `4,649.4`)* | **`4,463.8 tok/s`** | **`87.2%` / `89.6%+`** (`-108 ms` vs `W7` / `-230 ms` vs `v0.5.1`) |
| **Prefill `64K`** | `16,117 tok/s` | `6,099 tok/s` | `5,200` / `4,760 tok/s` | **`4,583.3`** / **`4,656.3`** *(`W7`: `4,518.9`)* | **`4,267.5 tok/s`** | **`88.1%` / `89.7%+`** (`-195 ms` vs `W7` / `-432 ms` vs `v0.5.1`) |
| **Prefill `128K`** | `16,800 tok/s` | `5,469 tok/s` | `4,720` / `4,310 tok/s` | **`4,188.9`** / **`4,219.1`** *(`29.996 s`, `W7`: `4,127.2`)* | **`3,871.4 tok/s`** | **`88.7%` / `89.8%+`** (`-448 ms` vs `W7` / `-947 ms` vs `v0.5.1`) |
| **Prefill `256K`** (`FI=0`) | `16,668 tok/s` | `4,488 tok/s` | `3,920` / `3,560 tok/s` | - *(285K FI=1: `3,292.4`)* | **`3,254.8 tok/s`** | **`-` / `91.4%`** (`72.5%` @ 2200 vs 3003 TC-Ideal) |
| **Decode Step `C=1`** (`code`) | `28.82 ms` | **`50.7 ms`** (`1.76x` B) | **`50.7` / `53.5 ms`** | **`~50.8 ms`** | **`~53.8 ms`** | **`99.8%` / `99.4%` (Hardware Floor)** |
| **Decode Step `C=4`** (`code`) | `50.43 ms` | **`84.0 ms`** (`1.67x` B) | **`84.0` / `87.5 ms`** | **`83.9 ms`** | **`~88.0 ms`** | **`100.1%` / `99.4%` (Hardware Floor)** |
| **Decode Step `C=8`** (`code`) | `70.85 ms` | **`111.7 ms`** (`1.58x` B) | **`111.7` / `115.0 ms`** | **`~107.0 ms`** | **`~112.5 ms`** | **`104.4%` / `102.2%` (Exceeds Anchor)** |
| **Single Decode `code`** (`T=0`) | `132.65 tok/s` | `96-103 tok/s` | `100` / `93 tok/s` | **`99.78 tok/s`** | **`91.48 tok/s`** | **`~100%` / `98.4%`** |
| **Single Decode `prose`** (`T=0`) | `84.33 tok/s` | `48-51 tok/s` | `50` / `47.5 tok/s` | **`49.62 tok/s`** | **`46.80 tok/s`** | **`99.2%` / `98.5%`** |
| **Single Decode `structured`** (`T=0`) | `174.01 tok/s` | `125-132 tok/s` | `126` / `118 tok/s` | **`120.15 tok/s`** | **`115.50 tok/s`** | **`95.4%` / `97.9%`** |
| **Concurrency `C=1/2/4/8`** (`code`) | `89.6/132.8/194.2/289.1` | `70/112/153/248` | `70/108/152/248` (`3003`) | `66.3/104.0/143.7/224+` | **`68.2/98.2/138.4/236.5`** | **`95% - 99%`** (`236.5` @ 2200 = `95.4%` of 3003 ideal) |
| **Staggered C4** (`4×16K + 400`) | `14.91 s` | `20.8 s` *(TC-only)* | `26.5` / `28.5 s` | **`28.61 - 29.81 s`** (`29.21 s` mean) | **`31.31 s`** (`31.09` best) | **`92.6%` best / `90.7%` mean** (`-3.1 to -4.2 s` vs `v0.4.5`) |

### Key Conclusions

1. **Decode & Multi-Stream Concurrency (`95% - 104%` of Hardware Ceiling)**:
   - Low-batch speculative decode (`C=1..8`) is strictly governed by per-rank LPDDR5X weight-read bytes divided by `~245-327 GB/s` effective DRAM+L2 bandwidth.
   - `spark-ernie55` matches or slightly exceeds `spark-ds41f-1221`'s per-rank DRAM efficiency (`99.8%` at `C=1`, `100.1%` at `C=4`, `104.4%` at `C=8` after `SPARKNET_MULTI_CTA=0` eliminated 3-kernel Multi-CTA solo stalls).
   - Because ERNIE's in-checkpoint `DSpark` (`gamma=7`) + `1-Split Dynamic Y-Tree` + `CopyDrafter 31` achieves `20-35%` higher accepted tokens per step (`acc = 3.42-3.72` vs `2.67-3.08` on `k=5`), **2× DGX Sparks (`TP=2`) deliver `81.8%` (`236.5 / 289.1 tok/s`) of 4× DGX Sparks (`TP=4`) `C=8` throughput even while capped at `2,200 MHz`**.
2. **Prefill (`87% - 102%` Raw of True GB10 Dual-Roofline)**:
   - Wave 6 (`TileLang v0.1.16` packed-FP4 SMEM TMA + 48-SM L2 ticket combine, 37-layer `HCA SP Full-Heads`, and rank-local `M/2` `mHC` + MoE `fc1`), Wave 7 (`192`-row `12.0 MiB` HCA `o_local` L2 strip interleaving reaching `331-335 ms` vs `330 ms` floor = `99.1%`, `group_sb=2` MoE `W2` `hq` L2 reuse for `M <= 9,216`, zero-copy `(out_lo, out_hi)` DirectMesh `send_slot` RS, `mHC` final-read `r_cur` `evict_first`, and `-1.18 GiB/rank` prefill workspace deduplication), and Wave 8 (`16K..128K` peer-first token-windowed `group_sb=2` MoE `W2` keeping `BandFP32 <= 16.5 MiB < 24 MiB` L2 + mid-`W2` 0-SM DirectMesh RDMA doorbell hiding `100%` of `~40 ms` MoE RS wire transfer behind Own-Window `W2` compute, plus `24.0 KiB` `4-CTA/SM` true double-buffered `smF[2]` + CUDA 13.5 `PDL` `mHC` pipeline cutting `16K` `mHC` from `344.8 -> 333.4 ms`) lifted unlocked `4K / 8K / 16K / 32K / 64K / 128K` prefill to **`4,320.8 / 4,599.8 / 4,734.1 / 4,725.3 / 4,583.3 / 4,188.9 tok/s` raw** (**`5,646.8 / 5,259.0 / 5,061.6 / 4,883.1 / 4,656.3 / 4,219.1 tok/s` calibrated**, breaking `< 30.0 s` at `128K` with **`29.996 s`** and `< 29.0 s` on Staggered `C4` with **`28.61 s`**).
   - **Empirical Clock-Sensitivity Proof of Bandwidth Saturation**: Lowering SM/Tensor-Core graphics clock by **`-26.7%` (`3,003 -> 2,200 MHz`)** reduced `8K..32K` prefill throughput by only **`-2.1% to -2.3%`** (`4,535 -> 4,438` and `4,568 -> 4,464 tok/s`) and `128K` by **`-4.7%`** (`4,061 -> 3,871 tok/s`). By Amdahl's roofline law, **over `80%` of post-Wave-6 prefill execution time is now bound by clock-invariant LPDDR5X DRAM/UMA memory bandwidth (`245 GB/s`), not SM Tensor-Core clock**, placing `v0.5.1` at **`85-98%` (`3,003 MHz`) and `90-93%` (`2,200 MHz`) of GB10's physical dual-roofline limit**.

---

## 2. Structural Workload Asymmetry: `DeepSeek-V4.1-Flash (TP=4)` vs `ERNIE-5.5-Flash (TP=2)`

Naively halving `ds41f-1221`'s `TP=4` prefill (`16,800 / 2 = 8,400 tok/s`) overstates `ERNIE-5.5` `TP=2` capacity because per-GPU compute, attention key footprint, and non-Tensor-Core DRAM traffic differ sharply across the two architectures:

| Architectural Dimension | `DeepSeek-V4.1-Flash-1214` @ `TP=4` (`4× GB10`) | `ERNIE-5.5-Flash-Preview` @ `TP=2` (`2× GB10`) | Per-GPU Cost Impact on `ERNIE-5.5 (TP=2)` |
| --- | --- | --- | --- |
| **Layers & Hidden Width** | `40` layers (`H=5120`, all MoE) | `43` layers (`H=4096`: `1` Dense + `42` Latent-MoE) | `+3` layers; narrower `H`, higher layer count |
| **Dense + Shared FP8 FLOPs / tok / GPU** | `3.27 GFLOP/tok/GPU` | **`6.70 GFLOP/tok/GPU`** *(pre-dedup `7.38`)* | **`2.05×`** per GPU (Latent `fc1/fc2` + `o_gate` + HCA) |
| **Routed MoE Structure** | `E=384, top-6`, `5120 -> 2304` (`576` cols/rank @ TP=4) | `E=512, top-10`, `2048 -> 2048` (`1024` cols/rank @ TP=2) | **`1.67×`** routed pairs/tok (`top-10`), **`1.78×`** wider `hq`/rank |
| **Aggregate Cluster L2 Cache** | `4 × 24 MiB = 96 MiB` (`M/4` SP rows/rank) | **`2 × 24 MiB = 48 MiB`** (`M/2` SP rows/rank) | **`2.0×` less L2** holding **`2.0×` more SP rows/rank** |
| **SWA / Compressed Attention** | `40` MLA layers, **`128 SWA + 512 compressed = 640` FP8 keys** (constant to `1M`), `4` compressor layers | `37` HCA layers, **`128 + L/128` BF16 keys** + **`37` BF16 compressor layers** + **`VHA` `64×16` postmix** | Linear `L/128` HCA growth + `9.25×` more compressor layers + VHA |
| **Sparse Long-Context Attention** | Folded into compressed `640`-key FP8 MLA | `6` `MQA-DSA` layers (`5` full + `L42` tail-128), **`2,176` uncompressed keys in lossless BF16 MMA** (`66.8 TF/s` pipe) | **`6.8×`** more sparse attention work/layer on `2.3×` slower BF16 pipe |
| **Sparse Indexer (`ENABLE_FLASHINDEXER=0`)** | `8` layers, `32` heads over compressed `L/2` + block-8 hierarchy | `5` active layers, **`64` heads over all `L` uncompressed tokens** (`eff_h=16` only at `>=262K` when `FI=1`) | Quadratic `64-head` uncompressed scoring dominates `128K-256K` |

---

## 3. Prefill Dual-Roofline Model (`4K - 256K`)

### 3.1 Per-Token GPU Time Decomposition

For a sequence of length $L$ processed in chunks of $M_{\text{chunk}} = \min(L, 16896)$ tokens on `TP=2` (`L/2` SP tokens per rank):

$$
T_{\text{TTFT}}(L) = T_{\text{fixed}} + L \cdot \left( t_{\text{FP8}} + t_{\text{MoE}}(M_{\text{chunk}}) + t_{\text{HCA+VHA}}(L) + t_{\text{DSA+Idx}}(L) + t_{\text{mHC+UMA}} \right)
$$

where $T_{\text{fixed}} \approx 0.18\text{--}0.27\text{ s}$ is the fixed HTTP, tokenization, scheduling, and first verification-step latency (directly observable as the warm prefix-replay TTFT of `0.27-0.28 s` at `8K-32K`, and removed in `sparkDash` calibrated prefill rates).

### 3.2 Why `Routed MoE` on `TP=2` Hits a Dual (Tensor-Core + LPDDR5X) Floor

In the initial Tensor-Core-only projection (`TC-Ideal` = `6,353 tok/s` at `16K`), `42` layers of `top-10` MXFP4 MoE (`51.5 TFLOP/GPU` including `+20%` `block_M=96` padding across `512` experts at `320` avg tokens/expert) at `255 TFLOP/s` would take only `~202 ms` TC + `~180 ms` overhead = `~380 ms`.

However, on GB10's shared `245 GB/s` LPDDR5X memory bus with `24 MiB` L2 per GPU, `42` layers of `M = 16,384, E = 512, top_k = 10` incur an unavoidable DRAM traffic floor even after Wave 6 eliminated `y [163840, 2048]` (`-65.6 GB`):

1. **Expert MXFP4 Weights + E8M0 Scales**: `42` layers × `512` experts × `3.34 MiB/expert/rank` = **`73.6 GB`** (`300.4 ms` @ `245 GB/s` even with zero activation reads).
2. **Dispatched Input Activations (`ws_gate_up` TMA reads)**: `42` layers × `196,608` padded tile rows × `2,112 B` (`MXFP8` data + scale) = **`17.4 GB`**.
3. **Gated-SiTU Intermediate `hq` (`ws_gate_up` write + `w2_l2_ticket` TMA read)**: `42` layers × `2 × 196,608 × 1,056 B` = **`17.4 GB`** (`hq` per layer is `207 MB >> 24 MiB` L2, so it must spill through LPDDR5X).
4. **L2 Ticket Combine `BandFP32` Capacity Evictions + Final BF16 Readout**: At `M = 16,384`, the FP32 accumulation surface `[16384, 4096]` is **`256 MiB` (`10.7×` GB10's `24 MiB` L2)**; even with `rank_by_expert=True` and `evict_first` on `W2` weights, random `top-10` scatter across `16,384` rows causes partial L2 write-allocate/evict traffic (`~45-50 GB` across 42 layers) plus `5.6 GB` final BF16 output.

Total unavoidable MoE LPDDR5X traffic across 42 layers at `16K` is **`~154-159 GB/rank`**, setting a hard **`630-690 ms` DRAM bandwidth floor** (versus `901 ms` measured in Wave 6 standalone `verify_wave6_prefill_parity.py`, down from `1,023 ms` in Wave 5).

### 3.3 `16K` (`15,732` tok) Component-by-Component Floor vs Wave 8 (`v0.5.3`) Measured

| Component (`16K` Single-Chunk SP Prefill) | Wave 5 Measured (`3,003 MHz`) | **Wave 8 (`v0.5.3`) Measured (`3,003 MHz`)** | GB10 Physical Floor (`3,003 MHz`) | Achievement / Remaining Structural Friction |
| --- | ---: | ---: | ---: | --- |
| **Dense + Shared FP8 GEMMs** (`wq/wkv/wo` + local `M/2` `fc1` + `fc2` + `shared`) | `934.8 ms` | **`~865 ms`** (`-70 ms` via local `M/2` `fc1`) | `~810 ms` (`158 TF/s` DeepGEMM) | **`93.6%`** (at DeepGEMM SM120 ceiling) |
| **Routed MoE + Combine** (`42L`, `E=512, top-10`, packed-FP4 TMA + 2-window `g2` L2 ticket) | `1,023.4 ms` (`883.5 + 139.9`) | **`~858 ms`** (`-165 ms` net; skewed `858.4 ms`) | `~680 ms` (`158 GB` @ `245 GB/s` DRAM floor) | **`79.3%`** (`16 MiB` `BandFP32` + `4.6 MiB` `hq` + FP4 weights set-associative L2 contention & `BM=96` padding) |
| **37-Layer HCA + VHA + Quant** (`64h` SP Full-Heads + `192`-row `12 MiB` L2 strip) | `662.6 ms` (`537.2 + 53.3 + 72.1` idle) | **`~333 ms`** (`331-335 ms` standalone, `-330 ms`) | `~330 ms` (`64h` BF16 MMA + inv-RoPE FP8) | **`99.1%` (Physical Roofline Reached)** |
| **5-Layer DSA Sparse MLA + 64h Indexer + BMM** | `345.0 ms` (`255.7 + 89.3`) | **`~345 ms`** | `~305 ms` (`46.9 / 55 TF/s` scattered BF16 MMA) | **`88.4%`** (already `70.2%` of dense BF16 cuBLAS peak) |
| **4-Stream `mHC` SP Pipeline** (`85` calls, `24 KiB` `4-CTA/SM` `smF[2]` double-buffer + `PDL=1`) | `390.2 ms` | **`333.4 ms`** (`-56.8 ms` vs Wave 5 / `-11.4 ms` vs Wave 7) | `~250 ms` (`~51 GB` DRAM @ `235 GB/s`) | **`75.0%`** (`12 MiB` `r_out` dirty L2 write-back contention & 20-iter Sinkhorn `fdiv` tail) |
| **HCA Compressor + KV FP8 Write + Remaining RoCE + Fixed First-Step TTFT (`215 ms`)** | `413.0 ms` | **`~589 ms` total** *(incl. `215 ms` fixed TTFT + `~374 ms` compressor/KV/UMA; `~40 ms` MoE RS RoCE hidden mid-`W2`)* | `~510 ms` (`215 ms` TTFT + `~295 ms` compressor/KV/RoCE) | **`86.6%`** (shared `245 GB/s` UMA bus across 48 SMs + 0-SM CX7 DMA + 20 ARM cores) |
| **End-to-End `16K` TTFT (`15,732` tok)** | **`3,769 ms` (`4,174 tok/s`)** | **`3,323 ms` (`med 3,316 ms`, `4,734.1` raw / `5,061.6 tok/s` cal)** | **`~2,885 ms` (`~5,450` raw / `~5,890` cal)** | **`86.9%` raw (`med 87.1%`; `88.7%` @ `128K`, `91.1%` @ `8K`, `101.7%` @ `4K`)** |

> **Why `2,200 MHz` reaches `90-95%` of its Dual-Roofline (`4,463.8 tok/s` @ `32K` already in `v0.5.1`)**: Capping GPU SM clock from `3,003 MHz` to `2,200 MHz` scales Tensor-Core ceilings down by `~18-24%` relative to sustained turbo while leaving LPDDR5X DRAM bandwidth (`245 GB/s`) intact. Because Wave 7-8's gains (`-38.1 GB` HCA `o_local` DRAM, `group_sb=2` MoE `W2` `hq` L2 reuse across `4K..128K`, and `-40 ms/chunk` mid-`W2` RoCE hiding) are clock-invariant DRAM and wire savings, `v0.5.3` operates right against GB10's physical UMA memory-bandwidth ceiling.

### 3.4 Structural Nature of the Remaining `~11-13%` (`438 ms` @ `16K`) Gap on `TP=2`

After Wave 8 closed `HCA` (`99.1%`), `Dense FP8` (`93.6%`), `DSA` (`88.4%`), and `MoE RS RoCE overlap` (`100%` hidden behind `4.35-4.51 ms/layer` of Own-Window `W2`), over half of the remaining `438 ms` gap at `16K` (`178 ms` in Routed MoE + `83 ms` in 4-stream `mHC` = `261 ms`) stems from **set-associative L2 cache contention and shared UMA bus arbitration** inherent to serving an unmodified `E=512, top-10`, `4-stream mHC` checkpoint on `2× GB10` (`48 MiB` total L2, `2× 245 GB/s` shared LPDDR5X):

1. **Set-Associative `24 MiB` L2 Working-Set Contention in `E=512, top-10` MoE (`~178 ms`)**: Even with 2-window `group_sb=2` keeping `BandFP32` at `16.0 MiB`, concurrent `hq` (`4.6 MiB`), streaming FP4 `W2` weights/scales (`~2.0 MiB`), and routing/output lines (`~1.5 MiB`) fill `~24.1 MiB`, causing set-associative dirty write-backs on randomly scattered `top-10` rows plus `~20%` `block_M=96` tile padding across `512` experts (versus `96 MiB` aggregate L2 and `E=384, top-6` on `TP=4`).
2. **4-Lane (`[4, 4096] = 32 KiB/tok`) `mHC` Dirty Write-Back Contention (`~83 ms`)**: While `384`-row (`12.0 MiB`) tiling + CUDA 13.5 `PDL` forwards `r_out` through L2 from `post_project` to `pre_sinkhorn`, `r_out` is the live 4-stream residual (`245.8 MiB` per `16K` SP rank) and must eventually drain back to LPDDR5X as subsequent tiles stream in, sharing the single `245 GB/s` memory controller alongside 0-SM ConnectX-7 RDMA DMA and KV cache page writes.

---

## 4. Decode & Concurrency Roofline Model (`C = 1 .. 8`)

### 4.1 Per-Rank DRAM Weight-Byte Equation

For speculative decode with concurrency $C$, draft depth $\gamma = 7$ (`M = 8C` verification rows before adaptive/Y-Tree pruning, $M_{\text{eff}}$ live rows after `dead_rows` pruning), step latency is determined by per-rank weight bytes streamed from LPDDR5X:

$$
T_{\text{step}}(C) = \frac{W_{\text{fixed, rank}} + L_{\text{MoE}} \cdot \mathbb{E}\!\left[U(M_{\text{eff}})\right] \cdot w_{\text{expert, rank}} + W_{\text{drafter, rank}}(C)}{B_{\text{eff, rank}}(C)} + T_{\text{RoCE, solo}}(C)
$$

where the expected unique experts touched per MoE layer under correlated routing skew ($\alpha \approx 0.75\text{--}0.82$, $m_{\text{ind}} = 1 + \alpha(M_{\text{eff}} - 1)$) is:

$$
\mathbb{E}\!\left[U(M_{\text{eff}})\right] = E \cdot \left(1 - \left(1 - \frac{k}{E}\right)^{m_{\text{ind}}}\right)
$$

### 4.2 Why the `TP=2 / TP=4` Decode Byte Ratio Shrinks from `1.76×` (`C=1`) to `1.58×` (`C=8`)

- **Fixed Dense + Shared + Router + LM Head Weights per Rank**:
  - `ds41f-1221 (TP=4)`: `2.44 GB/rank` (`40` layers × `50.35 MiB` + `236.7 MiB` 12-bit LM head shard).
  - `ERNIE-5.5 (TP=2)`: **`5.30 GB/rank`** (`2.17×`, including replicated `fc1/fc2` latent projections, `37` HCA + `6` DSA shards, `12-bit` routers, and `618 MB/rank` 12-bit `201,216`-vocab `multimax` LM head shard running at **`99.6%`** of GB10 DRAM ceiling).
- **Per-Expert Shard Size Inversion (`ERNIE TP=2` is Smaller per Rank than `DS41F TP=4`!)**:
  - `ds41f-1221 (TP=4)`: `3 × 5120 × (2304 / 4) × (0.5 + 1/32) B` = **`4.70 MB/expert/rank`**.
  - `ERNIE-5.5 (TP=2)`: `3 × 2048 × (2048 / 2) × (0.5 + 1/32) B` = **`3.34 MB/expert/rank`** (**`0.71×` smaller even at `TP=2`!**).
- As concurrency $C$ rises from `1 -> 8`, routed MoE weights grow from `50%` to `79%` of total DRAM bytes per step, causing the per-rank byte ratio (and exact step-time ratio!) between `ERNIE (TP=2)` and `DS41F (TP=4)` to converge toward `1.58×`:

| Concurrency `C` | `ds41f-1221 (TP=4)` Weight Bytes / Rank | `ds41f-1221` Measured Step (`GB/s/rank`) | `ERNIE-5.5 (TP=2)` Weight Bytes / Rank | Byte Ratio (`ERNIE / DS41`) | Ideal `ERNIE` Step @ `DS41` BW | `v0.5.1` Measured Step (`3,003 MHz`) | Step Efficiency vs `ds41f-1221` |
| :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| **`C = 1`** | `7.09 GB` (`U=22.6`) | `28.82 ms` (`246.1 GB/s`) | **`12.48 GB`** (`U=44.4`) | **`1.76×`** | **`50.73 ms`** | **`~50.8 ms`** (`v0.4.5`: `52.26 ms`) | **`99.8%`** |
| **`C = 2`** | `9.85 GB` (`U=36.8`) | `34.33 ms` (`287.1 GB/s`) | **`16.89 GB`** (`U=73.9`) | **`1.71×`** | **`58.87 ms`** | **`~61.5 ms`** (`v0.4.5`: `67.51 ms`) | **`95.7%`** |
| **`C = 4`** | `14.68 GB` (`U=61.7`) | `50.43 ms` (`291.2 GB/s`) | **`24.46 GB`** (`U=124.5`) | **`1.67×`** | **`84.03 ms`** | **`83.94 ms`** | **`100.1%`** |
| **`C = 8`** | `23.05 GB` (`U=105.0`) | `70.85 ms` (`325.4 GB/s`*) | **`36.34 GB`** (`U=203.9`) | **`1.58×`** | **`111.70 ms`** | **`~107.0 ms`** (`MULTI_CTA=0`) | **`104.4%`** |

*\*Apparent bandwidth above `273 GB/s` at `C=4..8` reflects cross-row L2 cache hits on hot shared/routed experts and `dead_rows` tail pruning inside the `24 MiB` L2 cache; both engines exhibit identical L2 amplification (`325-339 GB/s` effective).*

### 4.3 Speculative Acceptance Multiplier (`acc`)

Throughput equals `C × acc / T_step(C)`:

- `ds41f-1221 (TP=4)` uses `k = 5` (`<= 6` tokens/step), yielding `acc = 3.08 / 2.67 / 2.80 / 2.93` tokens/step/stream across RigMark `code` `C = 1 / 2 / 4 / 8` (`89.6 / 132.8 / 194.2 / 289.1 tok/s`).
- `spark-ernie55 v0.5.1 (TP=2)` uses in-checkpoint `DSpark` (`gamma = 7`, `<= 8` tokens/step) + `C=1` lossless `1-Split Dynamic Y-Tree` + `CopyDrafter (max_drafts=31)`, yielding **`acc = 3.71 / 3.63 / 3.42 / 3.72` tokens/step/stream (`+20% to +36%` higher acceptance)**.
- Consequently, despite having **half as many GPUs (`2×` vs `4×` DGX Sparks) and half the aggregate memory bandwidth (`546 GB/s` vs `1,092 GB/s`)**, `spark-ernie55 v0.5.1` achieves **`76-82%` of 4-node `TP=4` end-to-end decode throughput** (`236.5 tok/s` at `C=8` even under the `2,200 MHz` GPU cap vs `289.1 tok/s` on uncapped `TP=4`). Because kernel DRAM efficiency is already at `99.8-104.4%`, any future lossless decode gains can only come from increasing speculative `acc` (e.g., wider multi-branch tree verification at `C >= 2` or cross-turn N-gram/suffix recall), not from GEMM kernel micro-tuning.
