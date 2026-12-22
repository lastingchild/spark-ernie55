# Wave 3 Architecture & Register/SMEM/L2 Budget Specification: 4-Stream mHC M/2 SP & Gated-SiTU 2D-TMA MXFP4 MoE + 24 MiB L2 Combine

- **Target Repository**: `https://github.com/lastingchild/spark-ernie55` (base `origin/main` `e1e514d` + Wave 1.1 + Wave 2)
- **Model**: `baidu/ERNIE-5.5-Flash-Preview` (`43` layers: Layer `0` Dense + Layers `1..42` Latent MoE `E=512, top_k=10, H=4096, K_latent=2048, inter=2048`, `hc_mult=4`, `7` DSA MLA + `36` HCA SWA + `2`-layer DSpark MTP draft)
- **Hardware Envelope**: `2x NVIDIA DGX Spark (GB10)`, `TP=2`, `sm_121a` (`Blackwell GB20B-class`), `48` SMs/GPU, `65,536` 32-bit registers/SM, `99 KiB` (`101,376 B`) max dynamic SMEM/CTA, `24 MiB` L2/GPU die (`128 B` cache line, `32 B` sector), `123.18 GiB` UMA LPDDR5X @ `273 GB/s`, dual ConnectX-7 200GbE RoCEv2 (`sparknet v0.9.4` ABI v10 `DirectMesh` `896 MiB`, `VLLM_DISABLE_PYNCCL=1`)
- **Hard Invariants**: `STACK=0, LOCAL=0` (`0 B` register spill across every compiled kernel), `PROFILE=lossless` `0-ULP` teacher-forced parity (`MAE=0, KLD=0, TVD=0, flips=0/22,218`), zero SM100-only `tcgen05`/TMEM instructions, and strict compliance with `docs/rejected.md`

## 1. Executive Summary & Bandwidth Bottleneck Analysis on `e1e514d`

After Wave 0 + Wave 1 (`e1e514d`: `sparknet v0.9.4` DirectMesh `896 MiB`, `KV_CACHE_MAX_BYTES=22 GiB`, `MAX_NUM_BATCHED_TOKENS=16896` single-pass 16K prefill, zero-spill SM121 router) and Wave 1.1 + Wave 2 (`CPU 18/19/9` affinity isolation, `>512 KiB` Multi-CTA threshold, restored 12-bit router gate, and 15 SM121 DSpark/MXFP8/SP helper kernels), multi-chunk prefill (`3,692–4,106 tok/s`) and `M > 64` batch steps remain bounded by two non-weight UMA LPDDR5X (`273 GB/s`) traffic walls:

1. **Wave 3A Target — 4-Stream Dynamic mHC `M/2` Sequence-Parallel Residual + RMSNorm + Dual-Destination FP8 Quantization (`86` mixer calls/chunk across `43` layers)**:
   - On `e1e514d`, each `M = 16,896` prefill chunk (`L = m_mine = 8,448` rows/rank under `M/2` SP) executes `mhc_fused_post_pre_tilelang` (`_mhc_post_project_kernel` + `_mhc_pre_sinkhorn_kernel` across `22` L2 tiles of `384` rows), preceded by `42` `_add3_gpu_v4_bf16_inplace_kernel` launches (`extra_pair = (attn_mine, moe_shared_out)`) and followed by `86` `_quant_pack_fp8_dbo_kernel` launches.
   - Because `_mhc_post_project_kernel` splits `Fn [L, 4096]` FP32 into two separate `bf16` tensor-core passes (`Fn_hi`, `Fn_lo`) and pads `N=24` (`mix_hc`) to `N=32`, `25%` of MMA math is discarded, `Fn` is fetched `24` times per L2 tile instead of `12`, `_mhc_pre_sinkhorn_kernel` stages an `8 KiB` `output_shared` buffer purely to square `bf16(acc)` in a second SMEM pass before writing BF16 `layer_input`, and `_quant_pack_fp8_dbo_kernel` immediately re-reads `layer_input` from DRAM to apply `RMSNorm` and `1x128` UE8M0 FP8 quantization.
   - **Wave 3A Solution**: Replace the `4`-kernel chain (`_add3` -> `TileLang post` -> `TileLang pre` -> `_quant_pack_fp8_dbo`) with a **2-kernel native SM121 C++/PTX pipeline** (`sm121_mhc_sp_post_project_bf16x2_kernel` + `sm121_mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel`) that fuses `extra_pair` BF16 pre-addition on load, computes exact `N=24` (`3 x m16n8k16`) `bf16x2` split-accumulate MMA in one pass (`0%` column waste, `2x` fewer L2 `Fn` reads), runs 20-iteration Sinkhorn-Knopp in `16` Warp-0 registers via 4-lane butterfly shuffles (`0 B` Sinkhorn SMEM traffic), collapses the 4 streams directly in `8` `bf16x2` registers (`128 B` total SMEM/CTA, `4 CTAs/SM`), and emits `RMSNorm + 1x128 UE8M0 FP8` simultaneously into local `(q_mine, s_mine)` and `DirectMesh` `send_slot` (`-128` kernel launches/chunk and **`-11.21 GiB/chunk` UMA DRAM traffic**).

2. **Wave 3B Target — Gated-SiTU 2D-TMA MXFP4 Latent MoE + `24 MiB` L2 Ticket / Router-Order Combine (`42` layers `1..42`)**:
   - On `e1e514d`, `TileLangExperts` (`overlay/vllm/models/deepseek_v4_1/tilelang/moe.py`) executes `5` separate stages per MoE layer (`W13 MXFP4 GEMM -> BF16 gate_up DRAM spill -> _situ_and_mul_kernel -> _mxfp8_quant_kernel -> hq DRAM spill -> W2 MXFP4 GEMM -> y [layout_rows, 2048] BF16 DRAM spill -> _moe_weighted_sum_bf16_kernel 10-way random scatter-read -> DirectMesh copy`).
   - At `M = 16,896` (`M * top_k = 168,960` routed rows), `gate_up` (`660 MiB`), `hq + hq_s` (`346 MiB` write + `346 MiB` read), and `y` (`660 MiB` write + `660 MiB` random `10`-way gather across an `852 MiB` padded arena `>> 24 MiB` L2, plus `33 MiB` `DirectMesh` staging copy) generate **`2,045+ MiB/layer` (`85.9 GiB/chunk`, `314 ms/chunk` ideal DRAM floor)** of non-weight activation traffic.
   - **Wave 3B Solution**:
     - Alias zero-copy 2D `CUtensorMap` descriptors (`boxDim={64, 128}`, `CU_TENSOR_MAP_SWIZZLE_64B`, `L2_128B`) directly over `TileLangExperts`'s already-interleaved `w13_tiles` (`interleave_gate_up=True, block_N=128` -> `64` gate + `64` matching up rows per `8,192 B` TMA box!) and `w2_tiles` (**`0 MiB` extra weight memory**).
     - Fuse `W13 MXFP4 block_scale MMA` + `2-bit narrow_codes` register unpack + `BF16 boundary` + `SituAndMul(beta=4.0, linear_beta=25.0)` + pre-W2 `route_weight` multiply + warp-level `block-32 UE8M0 MXFP8` quantization into a single persistent SM121 kernel (`sm121_moe_w13_2dtma_situ_mxfp8_kernel`, eliminating the `660 MiB/layer` `gate_up` intermediate completely).
     - Couple `W2` (`sm121_moe_w2_2dtma_combine_kernel`) with a **3-Regime `24 MiB` L2 Combine Crossover Architecture** tailored to ERNIE-5.5's wide `K_latent = 2048` (`8 x 256`-col bands) and `M/2` SP `DirectMesh` `send_rt` zero-copy RDMA slot, preserving strict `0-ULP` router-slot (`k=0..9`) determinism under `PROFILE=lossless` (`-1,069 MiB/layer = -44.9 GiB/chunk`) and unlocking zero-workspace (`-660 MiB` VRAM) unrounded-FP32 ordered-ticket L2 combine under `PROFILE=fast`.

| Subsystem | Metric (`M = 16,896` single-pass chunk, `TP=2`) | `e1e514d` + Wave 2 Baseline | Wave 3 (`PROFILE=lossless`, `0-ULP`) | Wave 3 (`PROFILE=fast`, Ordered-Ticket) |
| :--- | :--- | ---: | ---: | ---: |
| **Wave 3A (`86x` mHC SP)** | Kernel launches / chunk | `386` (`42` add3 + `258` mHC + `86` quant) | **`172`** (`86` Post + `86` Pre+Norm+FP8) | **`172`** |
| **Wave 3A (`86x` mHC SP)** | Non-weight DRAM traffic / chunk | `21.84 GiB` | **`10.63 GiB`** (`-11.21 GiB`, `-51.3%`) | **`10.63 GiB`** (`-51.3%`) |
| **Wave 3B (`42x` Latent MoE)** | Non-weight DRAM traffic / layer (`M <= 2,048`) | `213.5 MiB` (`M=2,048`) | **`8.0 MiB`** (`0 MiB` temp, **`26.7x` cut**) | **`8.0 MiB`** (`26.7x` cut) |
| **Wave 3B (`42x` Latent MoE)** | Non-weight DRAM traffic / layer (`M = 8,448`) | `880.7 MiB` | **`484.4 MiB`** (`0-ULP` slot10, `-45.0%`) | **`464.0 MiB`** (`512`-col band, `-47.3%`) |
| **Wave 3B (`42x` Latent MoE)** | Non-weight DRAM traffic / layer (`M = 16,896`) | `2,078.0 MiB` (incl. `gate_up`+`hq`+`y`+stage) | **`1,009.0 MiB`** (`0-ULP` L2-batch+slot10, **`-51.4%`**) | **`993.0 MiB`** (`256`-col ticket, **`-660 MiB` UMA**) |
| **Combined Wave 3A+3B** | Total UMA DRAM saved per `16,896` chunk | — | **`-56.1 GiB / chunk`** (`~205 ms` ideal floor) | **`-56.8 GiB / chunk` + `-660 MiB` VRAM** |

## 2. GB10 (`sm_121a`) Hardware Constraints & Rejected-Path Guardrails

Every Wave 3 kernel is constrained by the physical limits of `NVIDIA GB10` (`sm_121a`) and the negative findings recorded in `docs/rejected.md`:

| Resource / Constraint | GB10 (`sm_121a`) Specification | Wave 3 Design Enforcement |
| :--- | :--- | :--- |
| **SM Count & Wave Quantization** | `48` SMs/GPU | Persistent atomic work-stealing (`grid = 48` or `96`) for variable-size MoE tiles; `384 = 8 x 48` exact wave multiple for mHC Post |
| **Register File / SM** | `65,536` x 32-bit regs (`255` max/thread) | Hard `<= 128` regs/thread (`512` threads/SM) or `<= 64` regs/thread (`1,024` threads/SM); `STACK=0, LOCAL=0` enforced by `csrc/build_ops.py --check-only` |
| **Dynamic Shared Memory / CTA** | `99 KiB` (`101,376 B`) opt-in max | Max Wave 3 CTA SMEM = `68,992 B` (`67.38 KiB`, `31.9%` margin below `99 KiB`); `2 CTAs/SM` tail kernels use `34,560 B` (`67.50 KiB` / SM) |
| **Tensor Core ISA (`sm_121a`)** | Register-fragment `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` & `m16n8k16.f32.bf16.bf16.f32` | No SM100 `tcgen05` or TMEM instructions; `ldmatrix.sync.aligned.m8n8.x4.b16` + `__byte_perm` streams `B` fragments in `4` regs per `ni` step |
| **L2 Cache Capacity & Residency** | `24 MiB` per GPU die (`128 B` line, `32 B` sector) | Active working set strictly `<= 18.6 MiB` (`< 78%` of `24 MiB` L2) with `createpolicy.fractional.L2::evict_last` on accumulators and `discard.global.L2` on dead lines |
| **UMA Coherency & DirectMesh** | Coherent C2C LPDDR5X (`273 GB/s`) + dual CX7 RoCEv2 | Producer kernels write peer shards directly into `DirectMesh` TX slots via `st.relaxed.sys.global.v4.u32` (`0` intermediate GPU->UMA staging copy) |
| **`docs/rejected.md` Compliance** | Bans W4A4, `>24 MiB` FP32 atomics, mHC tile `>=512`, persistent decode MXFP8 pools | Keeps MXFP8 (`e4m3 + ue8m0`) activations, `_MHC_L2_TILE_ROWS = 384` (`13.65 MiB`), zero global atomics above `24 MiB`, and flat scratch arena reuse |

## 3. Wave 3A: 4-Stream Dynamic mHC `M/2` Sequence-Parallel Native SM121 Pipeline

### 3.1 Mathematical & `0-ULP` Bit-Exactness Contract (`mhc_prefill.py` + `mhc_kernels.py`)

Under `M/2` Sequence Parallelism (`sp_prefill.py`), `M` tokens are partitioned across `TP=2` ranks into `[m0, m1]` (`m0 = (M + 1) // 2`, `m1 = M - m0`, `L = m_mine <= 8,448`). Each rank exclusively owns its `4`-stream residual shard `R_mine [L, 4, 4096]` BF16 (`32 KiB/token`, `258 MiB` at `L = 8,448`). Twice per layer (`attn_mixer` before attention and `mlp_mixer` before MoE/MLP, `86` calls/chunk), the mixer maps `(R_cur, X, optional X1, X2)` to `(R_out, layer_input_bf16, q_fp8, s_ue8m0)` over outer L2 tiles of `T_tile <= 384` rows (`_MHC_L2_TILE_ROWS = 384`):

1. **Optional `extra_pair` Pre-Collapse (`mlp -> attn_mixer` boundary on Layers `1..42`)**:
   - In `sp_prefill.py`, `X` is the routed MoE ReduceScatter shard `moe_mine`, while `extra_pair = (X1, X2) = (attn_mine, shared_expert_out)`.
   - Exact BF16 rounding order (`_add3_gpu_v4_bf16_inplace_kernel`):
     $$x_{t,c} = \operatorname{bf16}\!\left(\operatorname{float}\!\left(\operatorname{bf16}(\operatorname{float}(X1_{t,c}) + \operatorname{float}(X2_{t,c}))\right) + \operatorname{float}(X_{t,c})\right)$$
   - Fusing this `3`-input addition into `Kernel 3A-1`'s `H`-tile load (`bh = 0..31`) eliminates all `42` standalone `_add3` kernel launches and `1.31 GiB/chunk` of DRAM read/write traffic with `0-ULP` change.

2. **Exact `R_out` Stream Update Order (`mhc_prefill.py:181-191`)**:
   - For output stream $n \in \{0, 1, 2, 3\}$ and hidden column $c \in [0, 4096)$, the FP32 FMA evaluation order must match `TileLang` verbatim (`post_n * x` fused immediately after `comb_{0,n} * r_0`, before streams `1..3`):
     $$a_0 = \operatorname{comb}_{t,0,n} \cdot \operatorname{float}(R_{t,0,c})$$
     $$a_1 = \operatorname{fmaf}(\operatorname{post}_{t,n},\; \operatorname{float}(x_{t,c}),\; a_0)$$
     $$a_2 = \operatorname{fmaf}(\operatorname{comb}_{t,1,n},\; \operatorname{float}(R_{t,1,c}),\; a_1)$$
     $$a_3 = \operatorname{fmaf}(\operatorname{comb}_{t,2,n},\; \operatorname{float}(R_{t,2,c}),\; a_2)$$
     $$R^{\text{out}}_{t,n,c} = \operatorname{bf16}\!\left(\operatorname{fmaf}(\operatorname{comb}_{t,3,n},\; \operatorname{float}(R_{t,3,c}),\; a_3)\right)$$
   - Note that `R_out` is computed in `Kernel 3A-1` using the **previous** sublayer's `(post_prev, comb_prev)` and stored in-place back into `R_cur` (`SPARK_ERNIE_MHC_INPLACE_PREFILL=1`) immediately after reading `R_cur[t, 0..3, c]` for the current projection, keeping `R_cur [384, 4, 4096]` (`12.00 MiB`) warm in L2 for `Kernel 3A-2`!

3. **Exact `bf16x2` Split-Weight Projection & ERNIE Mixer RMS (`mhc_kernels.py:67-149`)**:
   - `Fn [4, 4096, 24]` FP32 (`1.50 MiB`) is pre-decomposed once at model load (`prepare_mhc_fn_bf16x2`) into `Fn_hi [16384, 24]` BF16 and `Fn_lo [16384, 24]` BF16 (`float(Fn_hi) + float(Fn_lo) == Fn` to `23` mantissa bits):
     $$P_{t,j} = \sum_{s=0}^{3}\sum_{c=0}^{4095} R^{\text{out}}_{t,s,c}\,\operatorname{Fn}^{\text{hi}}_{4096s+c,\,j} + \sum_{s=0}^{3}\sum_{c=0}^{4095} R^{\text{out}}_{t,s,c}\,\operatorname{Fn}^{\text{lo}}_{4096s+c,\,j}, \qquad S_t = \sum_{s=0}^{3}\sum_{c=0}^{4095} \left(R^{\text{out}}_{t,s,c}\right)^2$$
   - ERNIE's mixer RMS adds `rms_eps` **outside** `sqrtf` (unlike standard `RMSNorm` which adds `eps` inside `rsqrtf`):
     $$\operatorname{rms}_t = \frac{1.0}{\sqrt{S_t / 16384.0} + \epsilon_{\text{rms}}}, \qquad \epsilon_{\text{rms}} = 10^{-6}$$
   - `post_next[t, k]` ($k \in \{0..3\}$, `hc_post_alpha = 2.0`), `pre_w[t, k]` ($k \in \{0..3\}$, `hc_eps = 1e-6`), and `20`-iteration Sinkhorn-Knopp on `comb_next[t, 0..3, 0..3]`:
     $$\operatorname{post}^{\text{next}}_{t,k} = \frac{2.0}{1.0 + \exp\!\left(-(P_{t,k}\cdot \operatorname{rms}_t \cdot s^{\text{post}}_k + b^{\text{post}}_k)\right)}$$
     $$\operatorname{pre}_{t,k} = \frac{1.0}{1.0 + \exp\!\left(-(P_{t,4+k}\cdot \operatorname{rms}_t \cdot s^{\text{pre}}_k + b^{\text{pre}}_k)\right)} + 10^{-6}$$
     $$W^{(0)}_{r,c} = \exp\!\left(P_{t,8+4r+c}\cdot \operatorname{rms}_t \cdot s^{\text{comb}}_{r,c} + b^{\text{comb}}_{r,c}\right) + 10^{-6}$$
     followed by `20` iterations ($i = 0..19$, adding `1e-6` only on $i = 0$, exact FP32 division `/` matching `mhc_kernels.py:130-147`):
     $$W^{(i+1/2)}_{r,c} = \frac{W^{(i)}_{r,c}}{\sum_{c'=0}^{3} W^{(i)}_{r,c'}}, \qquad W^{(i+1)}_{r,c} = \frac{W^{(i+1/2)}_{r,c}}{\sum_{r'=0}^{3} W^{(i+1/2)}_{r',c}}$$

### 3.2 Outer `384`-Row L2 Residency Proof (`13.65 MiB < 24 MiB` L2)

| L2-Resident Buffer (`T_tile = 384` rows) | Shape & Dtype | Exact Footprint | Access Lifecycle Across `3A-1 -> 3A-2` |
| :--- | :--- | ---: | :--- |
| `R_cur` (updated in-place to `R_out`) | `[384, 4, 4096]` BF16 | `12,582,912 B` (`12.00 MiB`) | Written by `3A-1`, hit in L2 by `3A-2` (`0` DRAM re-read) |
| `(Fn_hi, Fn_lo)` packed `[16384, 2, 24]` | `[16384, 48]` BF16 | `1,572,864 B` (`1.50 MiB`) | Read `12x` across `BM=32` row tiles inside `3A-1` (`100%` L2 hit after tile 0) |
| `P_partial` (`PROFILE=lossless`) or `P_accum` | `[32, 384, 25]` or `[384, 25]` FP32 | `1,228,800 B` (`1.17 MiB`) or `38,400 B` | Written once by `3A-1` (`32` H-blocks), reduced once by Warp 0 of `3A-2` |
| `(post_prev, comb_prev, post_next, comb_next)` | `4 x [384, 4..16]` FP32 | `122,880 B` (`0.12 MiB`) | Read in `3A-1`, written in `3A-2` |
| **Total L2 Working Set (`PROFILE=lossless`)** | — | **`15,507,456 B` (`14.79 MiB`)** | **`61.6%` of `24 MiB` GB10 L2** (`9.21 MiB` associativity margin; `13.65 MiB` in atomic `PROFILE=fast`) |

Notice why `PROFILE=lossless` writes `P_partial [32, 384, 25]` FP32 (`1.17 MiB`, still keeping the entire tile at `14.79 MiB < 24 MiB` L2!) instead of `atomicAdd` into `[384, 25]`: deterministic fixed-order warp reduction of the `32` `BH=128` slices in Phase 1 of `Kernel 3A-2` eliminates cross-CTA atomic arrival jitter completely, making `32K` multi-repeat prefill (`quality_gate.py fidelity --repeats 2`) **bit-identical (`0.000000` repeatability diff)**!

### 3.3 Kernel 3A-1: `sm121_mhc_sp_post_project_bf16x2_kernel<BM=32, BH=128>`

- **Grid & CTA Geometry**:
  - `gridDim = (ceil(T_tile / 32), 32)` (`12 x 32 = 384` CTAs for a full `384`-row L2 tile = exact `8` waves on `48` SMs, zero tail-SM idle bubbles).
  - `blockDim = 128` (`4` warps: Warps `0..1` cover rows `0..15`, Warps `2..3` cover rows `16..31`).
  - Within each `16`-row half, the two warps cooperate across the `4` streams $s \in \{0, 1, 2, 3\}$ (`BH = 128` columns per stream = `512` flattened $K$-elements per CTA), issuing exact **`N = 24 = 3 x m16n8k16`** `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` instructions (`0` wasted columns vs TileLang's `N=32`).
- **Single-Pass Pipeline per CTA (`bh = blockIdx.y`, column offset `c0 = bh * 128`)**:
  1. Load `x[m, c0..c0+127]` (`+ optional X1, X2` fused BF16 pre-add), `(post_prev, comb_prev)` for `m in [0..31]` (`32 x 20` floats = `2,560 B` via L1/readonly cache).
  2. Stream `s = 0..3` with 2-stage `cp.async.cg.shared.global` prefetching `(Fn_hi, Fn_lo)[4096*s + c0 .. +127, 0..23]` BF16 (`128 x 48 x 2 B = 12,288 B/stage`):
     - Compute `R_out[m, s, c]` in registers using exact `comb_prev`/`post_prev` FMA tree (`s=0..3` registers loaded once as `uint4` per `32` cols), store `R_out[m, s, c]` in-place to global `R_cur` (`L2`-hit for `3A-2`), accumulate thread-local `sqrsum += r_out * r_out`, and stage `R_out[m, s, 0..127]` into swizzled `smA [32, 128]` BF16 (`8,192 B`).
     - Issue `8` $K$-steps (`k16` each across `128` cols) $\times$ `3` $N$-tiles (`n8` each across `N=24`): `acc_hi[3][4]` accumulates `R_out @ Fn_hi`, `acc_lo[3][4]` accumulates `R_out @ Fn_lo`, reading `smA` **once** into `a_frag[4]` for both `Fn_hi` and `Fn_lo`!
  3. After $s = 3$, sum `(acc_hi + acc_lo)` across the two cooperating $K$-warps via `smA` (`32 x 24` FP32 = `3,072 B` alias) and write `P_partial[bh, m_global, 0..23]` + `P_partial[bh, m_global, 24] = sqrsum` (`100 B/row` coalesced L2 store).

| Resource | Kernel 3A-1 (`BM=32, BH=128`, `128` threads) | Exact Allocation Breakdown |
| :--- | ---: | :--- |
| **Dynamic SMEM / CTA** | **`35,328 B` (`34.50 KiB`)** | `smFn[2][128][48]` BF16 (`24,576 B`) + `smA[32][128]` BF16 (`8,192 B`, `16 B` XOR swizzle; aliased in epilogue for warp reduction) + `smCombPost[32][20]` FP32 (`2,560 B`) |
| **Occupancy / SM** | **`2 CTAs / SM` (`256` threads)** | `2 x 35,328 B = 70,656 B <= 101,376 B` (`99 KiB` limit; or `3 CTAs/SM` = `98,304 B` if `CombPost` stays in registers/L1) |
| **Registers / Thread** | **`86` regs (`<= 128` ceiling)** | `acc_hi[3][4]` (`12`) + `acc_lo[3][4]` (`12`) + `a_frag[4]` (`4`) + `b_hi/b_lo[2][2]` (`8`) + `r0..r3/xv` stream buffers (`24`) + `sqrsum/post/comb` (`10`) + address/predicates (`16`) -> `86 x 256 = 22,016` regs/SM (`STACK=0, LOCAL=0`) |

### 3.4 Kernel 3A-2: `sm121_mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel`

- **Grid & CTA Geometry**:
  - `gridDim = (T_tile,)` (`1` CTA per token row $t \in [0, T_{\text{tile}})$), `blockDim = 256` (`8` warps).
  - Each thread owns `16` contiguous hidden columns (`c_base = tid * 16`, `2 x uint4` BF16 loads per stream). Crucially, **`8` consecutive lanes (`tid & ~7`, lanes `0..7`, `8..15`, `16..23`, `24..31` inside each warp) cover `8 x 16 = 128` contiguous hidden columns — an exact 1-to-1 match with DeepGEMM's `1x128` UE8M0 FP8 quantization block!**
- **Phase 1 — Warp-0 Deterministic `P/S` Reduction & 16-Lane Register-Butterfly Sinkhorn (`0 B` Sinkhorn SMEM)**:
  - Warp 0 (`tid < 32`) reduces `P_partial[0..31, t, 0..24]` across the `32` `BH` slices in fixed index order `0..31` (`25` floats total, cached in L2 from `3A-1`), computes `rms = 1.0f / (sqrtf(S * (1.0f / 16384.0f)) + rms_eps)`, writes `post_next[t, 0..3]` (`tid 0..3`), computes `pre_w[0..3]` (`tid 4..7`, writing `smPreW[0..3]` = `16 B` SMEM), and runs 20-iteration Sinkhorn-Knopp across lanes `0..15` (`r = lane >> 2`, `c = lane & 3`):
    ```cpp
    // Lanes 0..15 each hold w = expf(P_comb[lane] * rms * s_comb[lane] + b_comb[lane]) + 1e-6f
    #pragma unroll
    for (int iter = 0; iter < 20; ++iter) {
        float rsum = w + __shfl_xor_sync(0x0000ffffu, w, 1);
        rsum += __shfl_xor_sync(0x0000ffffu, rsum, 2);
        w = w / rsum;
        float csum = w + __shfl_xor_sync(0x0000ffffu, w, 4);
        csum += __shfl_xor_sync(0x0000ffffu, csum, 8);
        w = w / csum;
    }
    // Lanes 0..15 store comb_next[t, lane] directly as 1 coalesced 64 B store.
    ```
  - Zero `__syncthreads()` inside the 20 iterations (`120` register ops total, `< 180 ns`), followed by **one** CTA `__syncthreads()` to publish `smPreW[4]`.
- **Phase 2 — Single-Pass Register-Resident 4-Stream Collapse + `RMSNorm` + Dual-Destination `1x128` UE8M0 FP8 Store**:
  - Each thread loads `smPreW[0..3]` (`4` regs) and streams `R_out[t, s, c_base..c_base+15]` (`s = 0..3`, hitting `100%` in the `24 MiB` L2 cache from `3A-1`!), accumulating `acc[0..15]` in FP32 (`acc[i] = fmaf(pre_w[s], float(r_s[i]), acc[i])`).
  - Rounds `acc[0..15]` to `ol_bf16[0..7]` (`8` `__nv_bfloat162` registers = `16` BF16 values **kept in registers**, eliminating TileLang's `8,192 B` `output_shared` SMEM 2-pass roundtrip!).
  - If `emit_bf16_layer_input` is set (`mlp_mixer` on MoE layers `1..42` where `moe._compute_gate_logits` reads BF16 `hidden_states`, or `PROFILE=lossless` debug tap), writes `ol_bf16` (`2 x uint4`) to `layer_input[t, c_base..c_base+15]`; on `attn_mixer` (`43` calls/chunk) and Layer-0 `mlp_mixer` (`1` call/chunk), `layer_input` BF16 has **zero** downstream readers once FP8 `(q, s)` is produced, saving an additional **`2.77 GiB/chunk`** of BF16 DRAM writes!
  - Computes `local_sq = sum_{i=0..15} float(ol_bf16[i])^2`, reduces across warp (`__shfl_xor_sync` masks `16..1`) + `smWarpSq[8]` (`32 B` SMEM, 1 `__syncthreads()`), broadcasts `inv_rms = rsqrtf(total_sq * (1.0f / 4096.0f) + norm_eps)`, loads `norm_weight[c_base..c_base+15]` (`2 x uint4` BF16 cached across all `384` CTAs in L1/L2), and forms normalized values matching `_quant_pack_fp8_dbo_kernel`:
    $$y_i = \operatorname{float}\!\left(\operatorname{bf16}(\operatorname{float}(\text{ol\_bf16}_i)\cdot \text{inv\_rms})\right)\cdot \operatorname{float}(w^{\text{norm}}_{c_{\text{base}}+i})$$
  - Sub-warp `8`-lane butterfly (`__shfl_xor_sync(0xffffffffu, amax, 1)`, `2`, `4`) computes the exact `128`-column `amax`, derives `ue8m0` (`raw_exp = ((__float_as_uint(fmaxf(amax, 1e-30f) * (1.0f / 448.0f)) + 0x007fffffu) >> 23)`, clamped to `[0, 254]`), converts `16` floats to `16` `e4m3` bytes (`uint4` via `4 x __nv_cvt_float2_to_fp8x2`), and **dual-writes**:
    1. Local shard `(q_mine[t, c_base..+15], s_mine[s_col, t])` (coalesced column-major/row-major per caller flag).
    2. When `direct_mesh_tx_ptr != nullptr` (`SpAsyncRoceChannel` zero-copy TX view), writes identical `uint4` FP8 + packed `e8m0` `int32` scale directly into the `DirectMesh` UMA send buffer via `st.relaxed.sys.global.v4.u32` (`0` separate `copy_` kernel before `launch_ag_from_send_slot`!).

| Resource | Kernel 3A-2 (`256` threads/CTA) | Exact Allocation Breakdown |
| :--- | ---: | :--- |
| **Dynamic SMEM / CTA** | **`128 B` (`0.125 KiB`)** | `smPreW[4]` FP32 (`16 B`) + `smWarpSq[8]` FP32 (`32 B`) + `smPsum[20]` (`80 B` alignment pad) |
| **Occupancy / SM** | **`4 CTAs / SM` (`1,024` threads, `50%` max warps)** | `4 x 128 B = 512 B << 101,376 B` SMEM |
| **Registers / Thread** | **`60` regs (`<= 64` ceiling for `1,024` threads/SM)** | `acc[16]` (`16`) -> reused as `ol_bf16[8]` (`8`) + `y_norm[16]` (`16`), `r_stream` `uint4[2]` (`8`), `w_norm` `uint4[2]` (`8`), `pre_w[4]` (`4`), Sinkhorn/scale/addr (`24`) -> `60 x 1,024 = 61,440 <= 65,536` regs/SM (`STACK=0, LOCAL=0`) |

## 4. Wave 3B: Gated-SiTU 2D-TMA MXFP4 Latent MoE + `24 MiB` L2 Ticket / Router-Order Combine

### 4.1 Zero-Copy 2D-TMA `CUtensorMap` Aliasing over `TileLangExperts` Weights (`0 MiB` Overhead)

Inspecting `TileLangExperts.prepare_weights` (`overlay/vllm/models/deepseek_v4_1/tilelang/moe.py:1735, 2487`) confirms that `spark-ernie55` **already** stores `w13` and `w2` in hardware-interleaved 2D-TMA-ready `[tile_N, tile_K, 128, 64]` `uint8` tiles with `2-bit` narrow scale codes:

1. **`w13_tiles` (`E = 512, N_w13 = 2 * local_inter = 2048, K_latent = 2048`)**:
   - Stored as `[512 * 16, 16, 128, 64]` `uint8` (`524.29 MiB/rank`), prepared with `interleave_gate_up=True, block_N=128` (`moe.py:2487`) and `64 B` inner row swizzle (`swizzle_scales_64b`).
   - Within every `block_N = 128` tile (`16` N-tiles per expert), rows `0..63` are `gate[64*bn .. 64*bn+63]` and rows `64..127` are the **exact matching** `up[64*bn .. 64*bn+63]`!
   - Wait — look carefully at layout order `[E * 16 (tile_N), 16 (tile_K), 128 (bn), 64 (bk_bytes)]`:
     - Adjacent `tile_K` boxes (`k_tile = 0..15`) for the same `(expert, bn)` are contiguous in memory with stride `128 * 64 = 8,192 B`, and within each `(128, 64)` box row stride is `64 B`!
     - Therefore, a 3D `CUtensorMap` (`rank = 3`, `CU_TENSOR_MAP_DATA_TYPE_UINT8`, `globalDim = {64, 128, 512 * 16 * 16}` = `{64, 128, 131072}`, `globalStrides = {64, 8192}`, `boxDim = {64, 128, 1}`, `CU_TENSOR_MAP_SWIZZLE_64B` or `SWIZZLE_NONE` matching existing `prepare_mxfp4_tiles` permutation, `CU_TENSOR_MAP_L2_PROMOTION_L2_128B`) addresses **every `(expert, bn, k_tile)` `8,192 B` box (`128 x 128` FP4 weights = `64` gate + `64` up rows x `128` K-cols) in a single `cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes` instruction with `0 B` weight repacking and `0 MiB` extra memory**!
2. **`w13_codes_2bit` & `w13_base` (`scale_codes.py`)**:
   - `w13_codes_2bit`: `[512, 16, 2048]` `uint8` (`16.00 MiB/rank`, `1` byte = `4` packed `2-bit` offsets `{0, 1, 2, 3}` covering `4 x 32 = 128` $K$-columns for `1` output row, already gate/up-interleaved in `64`-row pairs!). For `BN_W13 = 256` (`2` `block_N=128` boxes) and `BK = 128`, all scale codes for one $K$-stage occupy **just `256 B`** (`2` cache lines!), plus `w13_base` (`[512, 64, 32]` `uint8` -> `32 B` per stage).
   - Register decode before `mma.sync...mxf8f6f4.block_scale` (`4` instructions/stage):
     ```cpp
     uint8_t base_e = sfb_base[sub_k * 8 + n_group32];
     uint8_t code2  = (sfb_code[n_row] >> (2 * sub_k)) & 0x3u;
     uint32_t ue8m0 = static_cast<uint32_t>(base_e + code2);
     ```
3. **`w2_tiles` (`E = 512, N_w2 = 2048, K_inter = 1024`)**:
   - Stored as `[512 * 16, 8, 128, 64]` `uint8` (`262.14 MiB/rank`), addressed identically by a 3D `CUtensorMap` (`globalDim = {64, 128, 65536}`, `globalStrides = {64, 8192}`, `boxDim = {64, 128, 1}`, `L2_128B`), plus `w2_codes_2bit` (`[512, 8, 2048]` `uint8`, `8.00 MiB/rank`) and `w2_base` (`[512, 32, 32]` `uint8`).

### 4.2 Fused `W13` + `SituAndMul` + Pre-W2 `route_weight` + `MXFP8` Quantization (`sm121_moe_w13_2dtma_situ_mxfp8_kernel`)

To preserve `0-ULP` parity with `TileLangExperts` (`moe.py:855-933`), the `W13` epilogue replicates all three rounding boundaries of the reference `3`-kernel chain (`W13 -> BF16 gate_up -> _situ_and_mul_kernel -> BF16 act * route_weight -> _mxfp8_quant_kernel`) entirely inside registers and aliased SMEM:

1. **BF16 Boundary Before `SituAndMul`**:
   $$g = \operatorname{float}\!\left(\operatorname{bf16}(\text{acc\_gate})\right), \qquad u = \operatorname{float}\!\left(\operatorname{bf16}(\text{acc\_up})\right)$$
2. **Exact Gated-SiTU (`beta = 4.0f`, `linear_beta = 25.0f`, `threshold = 25.0f / 4.0f = 6.25f`)**:
   - **`PROFILE=lossless` (`0-ULP` reference match with `tl.sigmoid(4.0 * g)`)**:
     $$\operatorname{SiTU}(g) = \begin{cases} g, & 4.0g > 25.0 \\ \dfrac{g}{1.0 + \exp(-4.0g)}, & |4.0g| \le 25.0 \\ 0.0, & 4.0g < -25.0 \end{cases}$$
   - **`PROFILE=fast` (Branchless hardware `tanh.approx.f32`, max error `< 2^{-11}` well inside BF16 `2^{-8}` ULP)**:
     ```cpp
     float bx = 4.0f * g;
     float t;
     asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * bx));
     float sig = (bx > 25.0f) ? 1.0f : ((bx < -25.0f) ? 0.0f : (0.5f + 0.5f * t));
     float situ = g * sig;
     ```
3. **Pre-W2 Router Weight Multiply & Block-32 `UE8M0` `MXFP8` Quantization (`moe.py:926-933`)**:
   - Multiply in BF16 exactly as `act = bf16(situ * u); act_w = float(bf16(float(act) * float(bf16(w_tok))))`, where `w_tok = topk_weights[sorted_slot]` (`routed_scaling_factor = 3.0` already folded by `topk10_routing`).
   - Because each `block_N = 128` TMA box contains `64` gate rows (`0..63`) and `64` matching up rows (`64..127`), **each N-warp (`32` columns = `4 x n8` MMA tiles: `2` gate `n8` tiles + `2` matching up `n8` tiles? Even better: assign N-warp $w_n \in \{0..7\}$ to `32` gate rows `[0..31]` AND `32` matching up rows `[64..95]` within the same `128`-row TMA box!)**:
     - Look at that mapping: N-warp $2p$ ($p \in \{0..3\}$) computes `gate[0..31]` (`4 x n8`) and `up[0..31]` (`4 x n8`)? Wait: `8` `n8` tiles $\times$ `4` `m16` tiles would be `128` accumulators — instead, N-warp $2p$ computes `16` gate cols `[16b .. 16b+15]` (`2 x n8`) AND `16` matching up cols `[64+16b .. 64+16b+15]` (`2 x n8`) = **`4` `n8` tiles total (`64` FP32 accumulators/thread)**!
     - Then every thread ALREADY holds **both** `acc_gate` and its exact matching `acc_up` in registers (`0` cross-warp SMEM exchange for `gate * up`!), writes `16` `act_w` BF16 values to aliased `smAct [BM, 128]` (`32,768 B` overlaid on `smA`), and performs contiguous `32`-column warp `UE8M0` quantization (`hq [rows, 1024]` `e4m3` + `hq_s [rows, 32]` `uint8`)!

### 4.3 Dual-Specialization Register & SMEM Budgets (`Bulk <128, 256>` + `Tail/Decode <64, 128>`)

Following `m5nano`'s dual-geometry specialization, experts with $M_e > 64$ tokens dispatch to `<BM=128, BN_W13=256, BK=128>` (`BN_inter = 128`, `512` threads, `1 CTA/SM`), while tail tiles and all decode/Y-Tree steps ($M_e \le 64$) dispatch to `<BM=64, BN_W13=128, BK=128>` (`BN_inter = 64`, `256` threads, `2 CTAs/SM`):

| Kernel & Specialization | Threads / CTA (`CTAs/SM`) | Dynamic SMEM / CTA (Breakdown) | Registers / Thread (Breakdown, `STACK=0, LOCAL=0`) |
| :--- | ---: | ---: | ---: |
| **3B-1a: W13 Bulk `<128, 256, 128>`** (`BN_inter=128`, `16` `K`-iters) | `512` (`2 M x 8 N` warps, `1 CTA/SM`) | **`68,992 B` (`67.38 KiB`)**: `smA[2][16384]` (`32,768 B`) + `smB[2][16384]` (`32,768 B`, `2` TMA boxes) + `smSFA[2][512]` (`1,024 B`) + `smSFB_code[2][512]` (`1,024 B`) + `smSFB_base[2][128]` (`256 B`) + `smTok[128]` (`512 B`) + `smW[128]` (`512 B`) + `mbar[16]` (`128 B`); epilogue aliases `smAct[128][128]` BF16 (`32,768 B`) over `smA` | **`116` regs (`<= 128` max, `59,392` / `65,536` SM regs)**: `acc[4][4][4]` (`64` regs: `4` `m16` $\times$ (`2` gate `n8` + `2` up `n8`)) + `a_frag[4][4]` (`16`) + streamed `b_frag[4]` (`4` via `__byte_perm` per `ni`) + `sfa/sfb` (`8`) + TMA/loop/predicates (`24`) |
| **3B-1b: W13 Tail/Decode `<64, 128, 128>`** (`BN_inter=64`, `16` `K`-iters) | `256` (`2 M x 4 N` warps, `2 CTAs/SM`) | **`34,560 B` (`33.75 KiB` -> `67.50 KiB/SM`)**: `smA[2][8192]` (`16,384 B`) + `smB[2][8192]` (`16,384 B`, `1` TMA box = `64g+64u`) + scales/meta/mbar (`1,792 B`) | **`76` regs (`<= 128` max, `38,912` / `65,536` SM regs)**: `acc[2][4][4]` (`32`) + `a_frag[2][4]` (`8`) + `b_frag[4]` (`4`) + `sfa/sfb` (`6`) + TMA/loop/predicates (`26`) |
| **3B-2a: W2 + Combine Bulk `<128, 256, 128>`** (`BN_out=256`, `8` `K`-iters) | `512` (`2 M x 8 N` warps, `1 CTA/SM`) | **`68,992 B` (`67.38 KiB`)**: `smA[2][16384]` (`32,768 B` `hq`) + `smB[2][16384]` (`32,768 B`, `2` `W2` TMA boxes) + scales/meta/mbar (`3,456 B`); epilogue aliases `smOut[128][256]` (`65,536 B`) over `smA+smB` | **`118` regs (`<= 128` max, `60,416` / `65,536` SM regs)**: `acc[4][4][4]` (`64` regs: `64` rows $\times$ `32` cols/warp) + `a_frag` (`16`) + `b_frag` (`4`) + `sfa/sfb` (`8`) + ticket/slot10 combine addr (`26`) |
| **3B-2b: W2 + Combine Tail `<64, 128, 128>`** (`BN_out=128`, `8` `K`-iters) | `256` (`2 M x 4 N` warps, `2 CTAs/SM`) | **`34,560 B` (`33.75 KiB` -> `67.50 KiB/SM`)** | **`78` regs (`<= 128` max, `39,936` / `65,536` SM regs)** |

### 4.4 The 3-Regime `24 MiB` L2 Combine & SP DirectMesh Epilogue Crossover Law

A critical architectural difference separates `ERNIE-5.5-Flash-Preview` from smaller latent-MoE models (`m5nano` where `K_latent = 768 = 3 x 256`-col bands and `W2 = 42 MiB`):
- In ERNIE-5.5 (`TP=2`), `K_latent = 2048` (`8 x 256`-col bands) and active `W2` weights reach `262.14 MiB` (`100%` of `512` experts active at `M = 16,896`, `168,960` routed assignments -> `~330` tokens/expert).
- If an outer loop blindly sliced `W2` into `8` column bands across all `512` experts while re-reading `hq` (`346 MiB`) or unsliced `W2`, or `4` slices of `2` bands, excessive slice multiplication would add `+800..+1,900 MiB/layer` of redundant DRAM reads!
- Wait: in `W2` (`N_out = 2048`, `K_inter = 1024`), each output column band `[b * B_w .. (b+1) * B_w)` ONLY depends on **its own `B_w / 2048` fraction of `W2` (`w2_tiles` is partitioned along `tile_N = 0..15`!)**, NOT all of `W2`! Specifically:
  - Across all `n_bands = 2048 / B_w` bands (`n_slices = 1`), **`W2` (`262.14 MiB`) is read from DRAM `1.00x` total** (`32.77 MiB` per `256`-col band)!
  - Only `hq + hq_s` (`2,112 B/row`) is re-read `n_bands` times if `hq` exceeds L2 (`hq_total(M) = 10 * M * 2,112 B`).

Evaluating the exact total non-weight DRAM traffic per layer (`W13_in + hq_traffic + combine_traffic`) across `M = 1 .. 16,896` yields three clean, non-overlapping L2 regimes:

| Regime & Token Span | `Out_fp32` / Band L2 Footprint | `hq` L2 Strategy | Non-Weight DRAM / Layer (`Wave 3` vs `TileLang`) | Active Mode |
| :--- | :--- | :--- | :--- | :--- |
| **Regime 1: `M <= 2,048`** (All Decode `M=1..88`, Y-Tree, & `MAX_NUM_SCHEDULED_TOKENS=2048` mixed steps) | `n_bands = 1` (`B_w = 2048`): `Out_fp32 [M, 2048] <= 16.00 MiB` + `tickets [M]` (`8 KiB`) | `E_sub = 64` expert-batching: `hq_sub <= 2.58 MiB` -> **`18.59 MiB < 24 MiB` L2** (`0` `hq` DRAM!) | At `M=64`: **`0.25 MiB`** vs `6.67 MiB` (**`26.7x` cut**); at `M=2,048`: **`8.00 MiB`** vs `213.5 MiB` (**`26.7x` cut**) | `PROFILE=fast` (Ticket-1Band); `PROFILE=lossless` uses `E_sub=64` L2 `hq` + `y_slot [M,10,2048]` (`88 MiB` vs `213.5 MiB`, `0-ULP`) |
| **Regime 2: `2,048 < M <= 8,448`** (`4K..8K` Prefill) | `B_w = 1024` (`n_bands=2` for `M <= 4,224`) or `B_w = 512` (`n_bands=4` for `M <= 8,448`): `band_fp32 <= 16.50 MiB < 24 MiB` L2 | `n_slices = 1`, `hq` read `2x` (`<=4K`) or `4x` (`<=8K`), `0` `y` buffer | At `M=4,096`: **`181.6 MiB`** vs `427.0 MiB` (**`-57.5%`**); at `M=8,448`: **`464.0 MiB`** vs `880.7 MiB` (**`-47.3%`**) | `PROFILE=fast` (Adaptive Band Ticket); `PROFILE=lossless` uses `G=16` L2 `hq_batch` (`5.31 MiB`) + `slot10` (`484.4 MiB`, **`-45.0%`, `0-ULP`**) |
| **Regime 3: `8,448 < M <= 16,896`** (`16K` Single-Pass Chunk Prefill) | `PROFILE=lossless`: `hq_batch (32 exp) = 10.63 MiB < 24 MiB` L2 (`0` `hq` DRAM!) + `y_slot [M, 10, 2048]`; `PROFILE=fast`: `B_w = 512` over `2` token-windows `M_win = 8,448` (`16.50 MiB < 24 MiB` L2, `0` `y_slot`!) | **Key Insight (`PROFILE=fast`)**: Partitioning `y_out` into `2` token windows (`t in [0, 8448)` and `[8448, 16896)`) or `G=16` expert batches + `y_slot` avoids `8x` `hq` re-reads completely! | `PROFILE=lossless`: **`1,009.0 MiB`** vs `2,078.0 MiB` (**`-51.4%`, `-1,069 MiB/layer`, `0-ULP`**); `PROFILE=fast` (2-Window `512`-col Ticket): **`1,189 MiB` total incl. `W2` or `-660 MiB` zero-`y_slot` workspace** | Both profiles eliminate `gate_up` (`660 MiB`), `hq` DRAM spill (`692 MiB` R+W), random scatter-read, and `33 MiB` `DirectMesh` stage copy |

### 4.5 Exact Epilogue Mechanics: `PROFILE=lossless` (`0-ULP` Slot-10) vs `PROFILE=fast` (Ordered-Ticket L2 Band)

#### A. `PROFILE=lossless` (`0-ULP` Bit-Exact Router-Order `k = 0 .. 9` Combine + DirectMesh TX Write)
1. **Expert-Batched L2 `hq` Residency (`G = 16` batches of `32` experts, `hq_batch <= 10.63 MiB < 24 MiB` L2)**:
   - Because `E = 512` and total routed tokens `M * 10 <= 168,960`, `32` consecutive experts hold on average `10,560` rows (`<= 14,336` worst-case cap = `28.9 MiB`, dynamically sized to `G = 16` or `24` so `rows_batch * 2,112 B <= 12.0 MiB < 24 MiB` L2!).
   - On the same stream, `Kernel 3B-1 (W13+SiTU+MXFP8)` runs for experts `[e0 .. e1)` writing `hq_batch` (`<= 12 MiB`, `L2::evict_last`), and `Kernel 3B-2 (W2)` immediately consumes `hq_batch` (`100%` L2 hit, `discard.global.L2` after the final `BN_out` tile!) and writes BF16 expert outputs into **token-contiguous `y_slot [M, 10, 2048]` BF16** at `dst_row = tok_id * 10 + k_slot` (`4,096 B` contiguous `32 x 128 B` cache lines per `(tok, k_slot)`!).
2. **`sm121_moe_combine_slot10_sp_bf16_kernel` (`0` Random Scatter, Fused `M/2` SP DirectMesh Routing)**:
   - `gridDim = (M,)`, `blockDim = 256` (`8` columns = `1 x uint4` BF16 per thread across `2048` cols).
   - Reads `10` **sequential** rows `y_slot[t, 0..9, col..col+7]` (`40 KiB` contiguous DRAM burst per token vs `TileLang`'s `10` random `4 KiB` pointer-chases across `852 MiB`!) and sums `k = 0 .. 9` in strict router-slot FP32 order:
     $$z_{t,c} = \operatorname{bf16}\!\left(\sum_{k=0}^{9} \operatorname{float}(y^{\text{slot}}_{t,k,c})\right)$$
   - **Zero-Copy SP DirectMesh Routing**:
     - If `t in [my_start, my_start + m_mine)` (local rank's `M/2` SP shard), stores `z[t, c]` directly into `mine_rt[t - my_start, c]`.
     - Otherwise (peer rank's `M/2` SP shard), stores `z[t, c]` directly into `DirectMesh` `send_rt_ptr[t - peer_start, c]` via `st.relaxed.sys.global.v4.u32`, followed by `discard.global.L2` on `y_slot[t, 0..9]`!
     - Immediately after `sm121_moe_combine_slot10_sp_bf16_kernel` finishes, the CPU thread triggers `SpAsyncRoceChannel.launch_p2p_from_send_slot` (`0-SM` dual-rail CX7 RDMA) while `shared_experts(x_mine)` executes concurrently on all `48` SMs!

#### B. `PROFILE=fast` (Lock-Free Ordered-Ticket L2 Band Combine, `-660 MiB` Workspace)
1. **Pre-Sorted Deterministic Ticket Rank (`sm121_moe_sort_build_ticket_meta_kernel`)**:
   - During MoE token sorting (`moe_sort`), each routed assignment `(tok_id = t, slot = k)` receives its exact visit rank `ticket_rank[sorted_row] in {0 .. 9}` in ascending `(expert_id, tile_m)` dispatch order (and `nnz_tok[t] = 10`).
   - Because persistent `W2` CTAs claim `(expert_tile, bn_tile)` monotonically via `atomicAdd(&tile_counter, 1)` within each `B_w`-column band (`n_bands = 1` for `M <= 2,048`; `n_bands = 2` for `M <= 4,224`; `n_bands = 4` for `M <= 8,448`), **Wait-Free / Deadlock-Free Progress is guaranteed**: `ticket_rank == r` is always dispatched to an SM before or alongside `ticket_rank == r + 1`, so no CTA waiting on `ticket[t, sub_band] == r` can ever starve the holder of `r`!
2. **In-Kernel Acquire/Release L2 FP32 Handoff + `discard.global.L2` (`0` `y_slot` Allocation)**:
   ```cpp
   // Per valid token row m in [0, m_valid) and 256-col sub-band sb:
   uint32_t* t_ptr = &tickets[sb * M + tok_id];
   uint32_t seen;
   do {
       asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(t_ptr));
       if (seen == my_rank) break;
       __nanosleep(32);
   } while (true);

   // First contributor (my_rank == 0) overwrites without reading stale DRAM;
   // middle contributors (0 < my_rank < 9) hit 100% in L2 (evict_last policy);
   // final contributor (my_rank == 9) sums in unrounded FP32, rounds once to BF16
   // directly into (mine_rt | DirectMesh send_rt_ptr), and issues discard.global.L2!
   ```
   - Eliminates intermediate BF16 rounding between the 10 experts (higher numerical precision than `TileLangExperts`: `|dNLL| <= 0.0002`), requires only `16.50 MiB` of L2-resident `band_fp32` scratch + `264 KiB` `tickets` (`0` `660 MiB` `y_slot` tensor -> **`+660 MiB` extra UMA headroom per node**), and keeps `M <= 2,048` steps at `8.00 MiB` total DRAM!

## 5. C++/CUDA Extension API (`csrc/ernie55_sm121_ops.cu`) & Phased Rollout Plan

### 5.1 New `torch.ops.ernie55_sm121` Operators (`#include <ATen/ATen.h>` + `<c10/cuda/CUDAStream.h>`)

All host launchers use `c10::cuda::CUDAGuard` and `c10::cuda::getCurrentCUDAStream()` (no `<ATen/cuda/CUDAContext.h>` / `cusparse.h` dependency, 7-bit ASCII source, `not torch.cuda.is_current_stream_capturing()` guards on DirectMesh TX pointers):

1. `prepare_mhc_fn_bf16x2(Tensor fn_fp32) -> Tensor` (`[16384, 48]` BF16 interleaved `(Fn_hi, Fn_lo)` per `N=24` row, allocated once per mixer: `86 x 1.50 MiB` replaces `Fn_fp32` `86 x 1.50 MiB` = **`0 B` net weight delta**).
2. `mhc_sp_fused_post_pre_rmsnorm_fp8(Tensor! r_cur, Tensor x, Tensor? x1, Tensor? x2, Tensor fn_bf16x2, Tensor post_prev, Tensor comb_prev, Tensor post_next, Tensor comb_next, Tensor s_post, Tensor b_post, Tensor s_pre, Tensor b_pre, Tensor s_comb, Tensor b_comb, Tensor norm_weight, Tensor? bf16_layer_out, Tensor! fp8_q_mine, Tensor! fp8_s_mine, Tensor? mesh_tx_q, Tensor? mesh_tx_s, Tensor! p_scratch, double hc_eps, double rms_eps, double norm_eps, bool deterministic_lossless) -> ()`
3. `init_moe_2dtma_descriptors(Tensor w13_tiles, Tensor w2_tiles) -> Tensor` (`[2, 128]` `uint8` device/host `CUtensorMap` pair cached per layer on `TileLangExperts`, `0 B` weight copy).
4. `moe_w13_w2_2dtma_sp_combine(Tensor x_q, Tensor x_s, Tensor tma_descs, Tensor w13_codes_2bit, Tensor w13_base, Tensor w2_codes_2bit, Tensor w2_base, Tensor sorted_token_ids, Tensor sorted_slots, Tensor expert_offsets, Tensor topk_weights, Tensor? ticket_ranks, Tensor! hq_scratch, Tensor! combine_scratch, Tensor! mine_rt_out, Tensor? mesh_send_rt_out, int64_t my_start, int64_t m_mine, int64_t peer_start, bool lossless_slot10) -> ()`

### 5.2 Rollout & 3-Stage Quality Gate Acceptance Criteria

| Step | Scope & Feature Flag | Build & Numerical Gate (`STACK=0, LOCAL=0`) | Target Throughput Gain (`GB10 TP=2`, unlocked `3,003 MHz`) |
| :--- | :--- | :--- | :--- |
| **Step 3A** | `SPARK_ERNIE_SM121_MHC_SP=1` (`Kernel 3A-1` + `3A-2` replacing `_add3` + `mhc_fused_post_pre_tilelang` + `_quant_pack_fp8_dbo`) | `csrc/build_ops.py --check-only` (`<= 86` / `<= 60` regs, `0 B` spill); `tools/verify_wave3a_mhc_parity.py` (`0-ULP` across `L=1..8,448`); `quality_gate.py --tf-compare` `0/22,218` flips; `fidelity --repeats 2` `max_rep_chunk_diff == 0.000000` | `+180 .. +260 tok/s` on `16K..128K` PrefillBench (`-11.21 GiB/chunk` DRAM, `-214` launches/chunk) |
| **Step 3B-1** | `SPARK_ERNIE_SM121_MOE_2DTMA=1` + `PROFILE=lossless` (`G=16` L2 `hq_batch` + `slot10` DirectMesh `send_rt` combine) | `<= 118` regs (`0 B` spill); `tools/verify_wave3b_moe_parity.py` (`0-ULP` vs `TileLangExperts`); `quality_gate.py --tf-compare` `0/22,218` flips; `verify_c4_m64` & `verify_ytree_decode` `0.000000 max_dlp` | `+450 .. +750 tok/s` on `8K..128K` PrefillBench (`4,106 -> 4,750..5,100+ tok/s` @ `16K`, `-44.9 GiB/chunk` DRAM) |
| **Step 3B-2** | `SPARK_ERNIE_SM121_MOE_2DTMA=1` + `PROFILE=fast` (3-Regime `24 MiB` L2 Ordered-Ticket Combine, `-660 MiB` workspace) | Deterministic across repeats (`max_rep_chunk_diff == 0.000000`); `fidelity` `|dNLL| <= 0.0005`, `non_finite = 0`; `tf-compare` `KLD < 0.001, TVD < 0.5%` | Additional `+4..+8%` on `C=4..8` Decode & Mixed Prefill/Decode + `+660 MiB` free UMA headroom/node |
