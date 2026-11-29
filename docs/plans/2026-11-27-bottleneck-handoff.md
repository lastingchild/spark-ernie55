# ERNIE 5.5 Flash Preview (2× DGX Spark, TP2) Further Optimization & Consistency Handoff

> Timestamp: 2026-11-27 01:08 KST  
> Baseline Measurement: `vllm-ernie` (`10fad2a59`, `--max-num-batched-tokens 8192`, `dspark k=5`)  
> Current Performance: **Prefill `2,011~2,048 tok/s` (4K~24K)** / **Decode `59.3~62.9 ms/step` (`42~47 tok/s` Prose KO)**  
> *(Parent session currently launching and verifying build with L2 prefetch + Screened DSpark applied)*

---

## Part 1. Prefill Bottleneck Analysis & Optimization Strategy

### 1.1 Why is it slower than DeepSeek-V4.1-Flash on 2 Sparks (`4,831 tok/s`)?
MoE specs and architectural differences from both models' actual `config.json`:

| Item | ERNIE 5.5 Flash Preview | DeepSeek-V4.1-Flash-1017 |
|---|---:|---:|
| **MoE Layers** | 42 layers (43 total) | ~39 layers (40 total) |
| **Hidden → MoE Input Dim** | `4096` → Latent `2048` (`fc1/fc2`) | `5120` (full hidden) |
| **Total / Active Routed Experts per Token** | 512 / **top-10** (+ 1 shared) | 384 / **top-6** (+ 1 shared) |
| **Size per Routed Expert** | `3×2048×2048` = **12.58M** (~6.3 MB) | `3×5120×2304` = **35.39M** (~17.7 MB, 2.8×) |
| **Total Active MoE Params (non-CED)** | **~7.05B** (routed 5.28B) | **~9.66B** (routed 8.28B, 1.37×) |
| **Routed MoE Footprint per TP2 Node** | **~68 GB** (100% VRAM resident) | **~133 GB** (disk offloading) |
| **CED (Contextual Early Exit / Layer Skip)** | **None (100% full 43-layer compute)** | **Present (skips upper layers heavily on long context)** |

- **Key insight**: Active MoE compute itself is smaller and faster on ERNIE (under `PREFILL-S2`, MoE is only **18.8%, 297 ms** of total time).
- The performance gap is primarily caused by **(1) DeepSeek's native CED** and **(2) the remaining unoptimized 81% of ERNIE Prefill** (communication, HCA/DSA, VHA, Dense, mHC).
- Without CED, the realistic ceiling for ERNIE 5.5 on 2× GB10 is **`2,400~2,700 tok/s`** (theoretical lower bound 3,825 tok/s).

### 1.2 Profiler (`prof-s2` / `prof-sp`, 2,926 tok) Top 5 Hidden Bottlenecks

| Priority | Bottleneck Item | Current Cost | Root Cause | Expected Savings |
|---:|---|---:|---|---:|
| **1** | **5 Unfused VHA + `o_gate` Kernels** | **106.3 ms** | When `linear_backend=tilelang`, `GatedDeepGemmLinear.wrap(self.wo_b)` is disabled → splits into `sigmoid` (10.4) + `z*gate` (14.6) + `quant`. 2-pass VHA (`_vha_ut` 25.9 + `_vha_add_v` 42.3) round-trips 192 MB `o` 2–3 times + `CatArrayBatchedCopy` (13.1) | **-60 ~ -70 ms** |
| **2** | **6 DSA Layers `main_kernel`** | **96.5 ms** (`16.1 ms/layer`) | 6 DSA layers are 6.5× slower than 37 HCA layers (`2.47 ms/layer`) (`dsa_sm120.py` `block_I=16` tile) | **-50 ~ -60 ms** |
| **3** | **`b12x` MoE (`W4A8` Phase 1/2)** | **312.7 ms** | `enable_b12x_autotune=false` hardcoded; `ds41f` replaced this with custom TileLang MXFP4 MoE | **-70 ~ -100 ms** |
| **4** | **`per_token_group_quant_8bit` (350 calls)** | **37.4 ms** | Duplicate quantization of the same input (`hidden_states`) across `fc1`/`shared`/`qkv` | **-15 ~ -20 ms** |
| **5** | **TP2 RoCE Communication (`comm`)** | **363~374 ms** | #1 overall bottleneck. 43 Attn layers + 42 MoE layers (`[T, 6144]`, 130 chunked transfers) | **-80 ~ -250 ms** |

### 1.3 TP2 RoCE Communication (`comm`) Reduction Strategies
1. **[Highest Priority / Best ROI] SP Prefill `all_gather` FP8 Transfer** (`-80 ~ -90 ms`, **0 accuracy loss · 0 decode loss**):
   - SP `sp.gather(x)` (86 calls) transmits BF16 (2B) and is immediately quantized into FP8 GEMM inputs anyway.
   - Quantizing only the local `T/2` rows to FP8 (+ scale) before `all_gather` **cuts communication bytes by 50% and cuts redundant quantization by 50%**.
2. **Single-Layer Partial Overlap (Prefill Only)** (`-50 ~ -70 ms`):
   - Instead of concatenating MoE `[T, 6144]`, launch asynchronous `reduce_scatter` on `routed([T, 2048])` first and execute the `shared_experts` GEMM on the GPU in parallel during the RoCE transfer (simultaneously eliminates `CatArrayBatchedCopy` 13.1 ms).
3. **Prefill Microbatching (`DBO`, Dual-Batch Overlap)** (`-180 ~ -250 ms`, high implementation complexity):
   - Split an 8K chunk into `4K(A) + 4K(B)` and run compute on B while waiting for A's communication (zero decode impact).
4. **Note — `PP2` (TP1 + PP2)**:
   - Reduces communication round-trips from `86 → 1` (-358 ms, Prefill 2,600+ tok/s), but **slows single-request (c1) Decode by 1.6× from 60 ms → 95~100 ms**, so not recommended for single-user personal serving.

### 1.4 Recommended Prefill Execution Order
1. Restore `GatedDeepGemmLinear` (supporting `Ernie5_5TileLangFP8LinearMethod.prefill_fp8`) + 1-pass VHA fusion (`-60~70 ms`)
2. Tune `dsa_sm120.py` Prefill tile (`block_I=32`, `num_stages`, or dense path for `T ≤ 2176`) (`-50~60 ms`)
3. SP Prefill `all_gather` FP8 transfer (`-80~90 ms`)  
→ Combining just these three can push **Prefill from `2,048 → ~2,400~2,550 tok/s`**.

---

## Part 2. Decode Bottleneck Analysis & Optimization Strategy

### 2.1 `DECODE-S2` Per-Step Measured Breakdown (`61.91 ms/step`, GPU util 99.5%, TP2, `k=5` = 6 tokens verified)
- Theoretical hardware DRAM lower bound: `13.61 GB / 273 GB/s = 49.9 ms/step` (Dense ~5.5 GB + 6 tokens × top-10 MoE ~7.1 GB + other).
- Already 40–50% faster than DeepSeek on 2 Sparks (`75.8 ms/step`, `28~31 tok/s`).

| Rank | Kernel | Time / Step | Share | Calls / Step | Status / Diagnosis |
|---:|---|---:|---:|---:|---|
| 1 | `b12x` MoE (`MoEDynamicKernelSitu`) | **24.96 ms** | 40.3% | 45.8 | 42 layers + DSpark. Already at ~92% of GB10 DRAM bandwidth (little room left) |
| 2 | TileLang MXFP8 Dense (`gemm_mxfp8`) | **24.33 ms** | 39.3% | 421.3 | **In progress**: side-stream L2 prefetch (target `-2~3 ms`) |
| **3** | **BF16 GEMM (`cutlass_80_wmma`)** | **6.29 ms** | **10.2%** | **82.1** | **🔴 Untapped Big Target #1**: unquantized BF16 Router + Compressor (2B/elem, unsharded across TP) |
| **4** | **`oneshot_allreduce_kernel`** | **4.08 ms** | **6.6%** | **142.5** | **🔴 Untapped Big Target #2**: **+50 excess calls** vs theoretical 92 calls (Target 86 + DSpark 6) |
| 5 | `vocab_packed_projection` (DSpark) | **2.66 ms** | 4.3% | 1.0 | **In progress**: Screened DSpark Draft Vocab (target `-1.5 ms`) |
| 6 | `mhc_fused_tilelang` | 2.22 ms | 3.6% | 90.1 | Healthy |
| 7 | `vocab_screen_greedy` (Target) | 1.62 ms | 2.6% | 1.0 | 8-bit screening applied |
| **8** | **`per_token_cast_kernel`** | **1.17 ms** | **1.9%** | **421.3** | **🔴 Untapped Big Target #3**: separate MXFP8 cast before every GEMM |
| 9 | `situ_and_mul` + MLA + RoPE + other | ~4.6 ms | 7.4% | — | Remainder |

### 2.2 Additional Decode Actions After Parent Session (L2 Prefetch + Screened DSpark)
1. **Reduce BF16 `cutlass_80_wmma` (`6.29 ms/step`) → `-2.5 ~ -3.5 ms/step`**:
   - Port `ds41f` commits `86a14f88a` / `444f83097`: **Compressor TP sharding + 12-bit packed BF16** (2.67× DRAM read reduction).
2. **Trace & eliminate the 50 excess `oneshot_allreduce` calls/step (`4.08 ms/step`) → `-1.0 ~ -1.5 ms/step`**:
   - Inspect `prof-s2` trace to identify which module (`VHAPostMix` / `indexer` / `DSpark` confidence, etc.) triggers the +50 `all_reduce` calls beyond Target 86 + DSpark 6 = 92, and eliminate them.
3. **Fuse mHC → `provide_mxfp8` (`1.17 ms/step`) → `-0.5 ~ -0.8 ms/step`**:
   - Write out the MXFP8 cast directly from `mhc_fused_tilelang` output to eliminate most of the 421 `per_token_cast_kernel` launches.

→ Target range: **`61.9 ms → ~52~54 ms/step`** (just above the 49.9 ms hardware floor, **Prose KO `50+ tok/s` / Code `65~75+ tok/s`**).

---

## Part 3. Reference Execution Order, Floating-Point Consistency & Quantitative Quality Gates

### 3.1 Numerical Consistency Classification of Applied Patches

#### ✅ Matches Reference Execution Order & Numerics (Safe)
- **Side-stream L2 prefetch**: Cache hint only → **100% bit-exact**.
- **SP Prefill (`sp_prefill.py`)**: Preserves rank-ordered `reduce_scatter` → identical reduction order to reference `all_reduce`.
- **mHC Prefill Fusion (`mhc_post_project_prefill`)**: 3-part TF32 split (`high+mid+low`, exact FP32) → `residual_cur` **`r_max = 0.00e+00` (bit-exact)**, `p_rel = 2e-4`.
- **Target `PackedBf16LmHead` + Screened Verification**: Certified Cauchy-Schwarz bound → exact greedy argmax match with reference BF16 `lm_head`.
- **BF16 Router**: `top10_match = 1.0`.
- **DSpark Draft (`topk=512`, Screened Markov)**: Final tokens are always verified by the Target model using reference `multimax` (rejection sampling) → output distribution invariant (only affects `acc`).

#### ⚠️ Altered Floating-Point Format / Accumulation Order vs Reference (Needs Verification)
1. **Hybrid TileLang (`M ≤ 64`, 1×32 UE8M0 MXFP8) vs DeepGEMM (`M > 64`, 1×128 FP32 scale)**:
   - Different activation quantization formats between Prefill and Decode **break batch invariance**.
   - In particular, **`Ernie5_5TileLangWoAMethod` (HCA `wo_a` decode)** shows the largest deviation vs BF16 reference at **`rel_L2 = 2.65e-2` (~2.65%)**.
2. **DSA 2176 Sparse MLA (`dsa_sm120.py`)**:
   - `rel_L2 = 2.70e-3` vs FP32 reference (difference in online softmax tile reduction order).
3. **`b12x` MoE**:
   - Contains internal non-deterministic reductions (however, the reference ERNIE recipe also uses `b12x`).

### 3.2 Mandatory Quality Gates Before Production Finalization (Pending — Must Add)
Following the `ds41f` methodology, perform a quantitative comparison of **unpatched reference ERNIE recipe (`linear_backend=auto`, `DEV_TREE=0`)** vs **optimized recipe**:
1. **Logit KL Divergence & Perplexity Δ**: Collect `logprobs` across 20–50 mixed Korean/English/Code prompts → verify `KL ≈ 0`, `ΔPPL < 0.1%`.
2. **Greedy Match Rate (`T=0`, 256 tok × 20–30 prompts)**: Check first divergence position and final answer equivalence against reference.
3. **A/B Root-Cause Isolation (if needed)**: If `ΔPPL` or quality degradation is detected, toggle `Ernie5_5TileLangWoAMethod` (`rel_L2=2.65%`) and `dsa_sm120.py` individually first to isolate the culprit.
4. **Strict Reference Execution Order Option**: To match `ds41f`-level batch invariance, unify Prefill onto 1×32 MXFP8 TileLang (swizzled) in the future or re-verify `wo_a` error with FP32 accumulation / scale alignment.
