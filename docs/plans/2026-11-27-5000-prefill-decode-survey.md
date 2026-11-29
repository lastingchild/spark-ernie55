# ERNIE-5.5-Flash 5,000 tok/s Prefill Alternatives Exhaustive Survey & Decode Optimization Report

> Date: 2026-11-27 KST · Target Model: `baidu/ERNIE-5.5-Flash-Preview` (280B MoE / 14B active, 43 layers = 37 HCA + 6 DSA, FP8 dense + MXFP4 routed experts, DSpark `k=5`) · Test Environment: 2× DGX Spark (`head` + `worker`, GB10 `sm_121a`, 128 GB LPDDR5X UMA, direct CX7 200G)

---

## 1. Key Conclusions

1. **Achieving 5,000 tok/s prefill on 2× DGX Spark (GB10, TP2) while maintaining quality equivalence is physically impossible.**
   - Measured sustained performance of 1× GB10: **BF16 `66.8 TFLOP/s`** · **FP8 `145.1 TFLOP/s`** · **NVFP4 `289.1 TFLOP/s`** · **DRAM copy `216.6 GB/s`** (theoretical 273 GB/s).
   - The physical lower bound per rank for a single 8K chunk (`T=8,192`) is **non-DBO `2,137 ms` (`3,833 tok/s`)**, and even a theoretical Full DBO is **`1,878 ms` (`4,362 tok/s`)**. On actual GB10 hardware, DBO overlap was measured to be counterproductive (`3.317s → 3.376s`) due to contention across the 48 SMs and single 273 GB/s LPDDR5X bus.
2. **Current lossless final verified measurements on 2× GB10 (`vllm-ernie` `7d939b5ee` + `spark-ds41f-ernie` `723e6d0e`, profiler OFF)**:
   - **Prefill**: **4K `2,356–2,421 tok/s` (`1.67–1.72s`)** · **8K `2,522.5 tok/s` (`3.227s`, new record!)** · **16K `2,346.4 tok/s` (`6.932s`)** — practical single-stream saturation point on GB10.
   - **Decode (`linear_backend=tilelang` restoration complete)**: **Prose KO T=0 `56.3 tok/s` (`9.10s`, +37% restored · new record!)** · **Prose KO T=0.6 `44.3 tok/s`** · **Code RBT 512 `59.5 tok/s`** (including chat reasoning; `74.3 tok/s` based on raw completion).
   - **Memory stability (`--gpu-memory-utilization 0.82` + `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`)**: **`14.0 GiB`** headroom on `head`, **`15.0 GiB`** headroom on `worker`.
   - **Quality equivalence**: 10-prompt greedy gate **`0/10` loops · `dPPL = +0.11%`** (pure DeepGEMM `1.2568` vs `1.2581`), 4K needle passed.
3. **The only paths that actually achieve 5,000+ tok/s prefill while preserving quality equivalence**:
   - **Path A (Using existing hardware — most practical)**: **4× DGX Spark (`TP4`, ring topology, `--max-num-batched-tokens 16384`)** → 2× weight/compute split per rank + 16K amortization → projected **Prefill `4,600–5,200 tok/s`**, **Decode Code `105–120 tok/s` · Prose `75–85 tok/s`** (validated by `spark-ds41f-1122` TP4 measured `5,117–7,733 tok/s`).
   - **Path B (Workstation upgrade)**: **2× RTX PRO 6000 Blackwell (96 GB × 2, SM120, 188 SMs, 1.8 TB/s GDDR7)** → 4× SMs · 6.6× bandwidth vs GB10 → projected **Prefill `12,000–15,000 tok/s`**, **Decode `200+ tok/s`**.
   - **Path C (Datacenter GPU)**: 1× B200 / 2× H200 (SGLang/vLLM FP8+MXFP4, `15,000+ tok/s` prefill).

---

## 2. Measured GB10 Hardware Specs & Precision Roofline

| Operation / Memory | 1× GB10 Measured | 2× GB10 (TP2) | 4× GB10 (TP4) | Measurement Method |
|---|---:|---:|---:|---|
| **BF16 GEMM (`4096³`)** | `66.8 TFLOP/s` (`2.06 ms`) | `133.6 TFLOP/s` | `267.2 TFLOP/s` | cuBLAS measured |
| **FP8 GEMM (`4096³`)** | `145.1 TFLOP/s` (`0.95 ms`) | `290.2 TFLOP/s` | `580.4 TFLOP/s` | DeepGEMM SM120 measured |
| **NVFP4 GEMM (`4096³`)** | **`289.1 TFLOP/s` (`0.475 ms`)** | **`578.2 TFLOP/s`** | **`1,156.4 TFLOP/s`** | FlashInfer `mm_fp4` measured |
| **DRAM Copy (`256 MB`)** | `216.6 GB/s` (peak 273) | `433.2 GB/s` (546) | `866.4 GB/s` (1,092) | `torch.Tensor.copy_` measured |
| **CX7 200G RoCE** | ~20 GB/s (practical) | Bidirectional 200G direct | 4-node ring | `sparknet` + NCCL 2.30.7 |

### 8K Prefill (`T = 8,192`) Per-Rank Time Breakdown (TP2 Current Measured vs Physical Lower Bound)

| Block | Current Measured (`7d939b5ee`) | GB10 Physical Lower Bound | Notes |
|---|---:|---:|---|
| `b12x W4A8 MoE` (42 layers) | `613 ms` | `~500 ms` | Weight reads alone `71.87 GB / 216.6 = 332 ms` |
| `DeepGEMM FP8` (43 layers) | `569 ms` | `~440 ms` | `wo_a` 4× `fp8_gemm_nt` reduced 196→67 ms |
| `HCA Attn + VHA + QNormRope` (37 layers) | `547 ms` | `~420 ms` | VHA+invRoPE+FP8 fusion complete |
| `DSA Attn` (6 layers, `2176` keys) | `243 ms` | `~239 ms` | `b12x` CuTeDSL `run_unified_prefill` also measured `239.2 ms` |
| `comm` (RoCE AG + BF16 RS + VHA FP8) | `~600 ms` | `~324 ms` | DBO overlap counterproductive on GB10 due to SM & bus contention |
| `mHC` (TileLang TF32 fused) | `189 ms` | `~150 ms` | `mhc_post_project_prefill` + `mhc_pre_big_fuse` |
| Other (`elementwise`/norm/quant) | `~400 ms` | `~160 ms` | Reduced from 335→96 launches |
| **Total** | **`~3,317 ms` (`2,454 tok/s`)** | **`~2,137 ms` (`3,833 tok/s`)** | **64% of non-DBO ceiling (single-stream saturated)** |

---

## 3. Ten Prefill Optimization Alternatives Verified on 2× GB10

| # | Alternative | Outcome | 8K Measured Delta | Quality Impact | Verdict |
|---|---|---|---:|---|---|
| 1 | HCA `wo_a` `4× fp8_gemm_nt` + group-aware `_sigmoid_mul_quant` | Success | **`-129.4 ms`** (`2.94×`) | Bit-exact (`0.000000`) | **Adopted** (`e13ff2cd2`) |
| 2 | TP2 VHA-add + invRoPE + FP8 quant single Triton fusion (PR #17 port) | Success | **`-103.1 ms`** (`2.13×`) | Lossless | **Adopted** (`e13ff2cd2`) |
| 3 | Single-packet vectorized Triton SP FP8 All-Gather + shared single `qr` quantization | Success | **`-174 ms`** (quant+elem) | Bit-exact | **Adopted** (`3cdbad192`, `7d939b5ee`) |
| 4 | TP2 VHA FP8 peer exchange (37 HCA + 6 DSA layers, `BD=256`) | Success | **`-207.5 ms`** (eliminated `AllGather_RING_LL`) | `dPPL +0.11%`, 4K needle passed | **Adopted** (`3cdbad192`, `7d939b5ee`) |
| 5 | `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=256M` | Regression | `+154 ms` slower | None | **Rejected** (keep 64M) |
| 6 | DSA 6-layer 4-slice FP8-MMA TileLang prototype | Regression | `39.7 → 51.6 ms/layer` | `rel_L2=0.026` | **Rejected** |
| 7 | DSA 6-layer `b12x` CuTeDSL `run_unified_prefill` (FP8-QK, `GLM_NSA`) | Parity | `41.5 → 39.9 ms/layer` (`1.04×`) | Requires 2nd pass for SWA 128 | **Rejected** (slower with 2nd pass included) |
| 8 | SP `reduce_scatter` TP2 FP8 peer exchange | Quality degradation | `-120 ms` (`2,558 tok/s`) | **Dropped digits in 4K needle** (residual cancellation error) | **Rejected** (keep exact BF16 recovery) |
| 9 | Prefill DBO (MoE Async Shared RS + HCA 2-Chunk 3-stage pipeline) | Regression | `+59 ms` (`3.317 → 3.376s`) | Lossless | **Rejected** (48 SM · 273 GB/s LPDDR5X contention) |
| 10 | `NVFP4/MXFP4 W4A4` MoE prefill (GB10 FP4 `289.1 TFLOP/s`) | Not applied | Theoretical max `-200 ms` | **Risk of 4-bit activation quantization degradation** + 332 ms weight read floor | **Deferred** (violates quality equivalence) |

---

## 4. Survey of Web, Other Engines, Similar Architectures & Parallelism Alternatives

### A. Serving Engine Comparison (on GB10 SM121)
- **vLLM (`vllm-ernie` + `sparknet` + `TileLang` + `b12x`, current stack)**: The only production stack on GB10 featuring direct RoCE one-shot communication (`sparknet`), SM121-specific TileLang MXFP8 decode, `b12x` W4A8 MoE, and full ERNIE-5.5 HCA/DSA/mHC/DSpark support.
- **SGLang**: Recorded `1,074 tok/s` decode on 4× SM100 datacenter GPUs with official ERNIE-5.5 support (DSpark + PDL + MegaMoE), but lacks `sparknet` direct RoCE, TileLang MXFP8 decode, and `b12x` W4A8 paths for GB10, making it slower than the current stack on 2× GB10.
- **TensorRT-LLM**: GB10 (`sm_121a`) support is experimental, and lacks official support for ERNIE-5.5's HCA + DSA + mHC + VHA + DSpark.
- **Baidu Upstream (`baidu/vLLM-ERNIE` `ba322a5`)**: Already fully vendored into `vllm-ernie`. Among unapplied features, PR #17 (VHA+invRoPE+FP8 fusion) has already been ported for TP2, while PR #16 (**FlashIndexer**, weights present in model folder `flashindexer/flashindexer.safetensors`) and PR #23 (**HALOps**) are strictly for **32K–1M ultra-long contexts** with negligible impact at 4K–8K.

### B. Parallelism Strategy Comparison (2× GB10 vs 4× GB10)
| Configuration | Projected Prefill (8K–16K) | Projected Decode (Code / Prose) | Pros & Cons |
|---|---:|---:|---|
| **2× GB10 `TP2` (Current)** | **`2,454 tok/s`** | **`~70–74 / 50 tok/s`** | Best balance for 2 nodes; 4K needle & quality verified |
| **2× GB10 `PP2`** | `~2,200–2,500 tok/s` (2–4× weight re-reads under microbatching) | **`~35 / 25 tok/s` (2× slower!)** | Single-stream decode bandwidth halved to 1 node (273 GB/s) |
| **2× GB10 `TP2 + EP2`** | `~2,500–2,600 tok/s` (2× width `N=1536`) | `~70–74 / 50 tok/s` | `b12x` MXFP4 `EP2` offers minor gains, still far from 5,000 tok/s |
| **4× GB10 `TP4` (Ring, 16K chunks)** | **`4,600–5,200 tok/s`** | **`105–120 / 75–85 tok/s`** | **Only Spark config able to hit 5,000 tok/s at 100% identical quality** (`spark-ds41f` TP4 measured `5,117–7,733 tok/s`) |

---

## 5. Decode Speed Investigation & Remediation

1. **Immediate restoration complete (`tp2.sh`)**:
   - Identified that a recent test restart omitted `"linear_backend": "tilelang"` from `--kernel-config`, falling back to DeepGEMM and causing an 18% decode drop (`74.3 → 60.0 tok/s` Code, `50.4 → 41.0 tok/s` Prose).
   - Permanently added `"linear_backend": "tilelang"`, `--max-num-batched-tokens 8192`, `--gpu-memory-utilization 0.82`, and `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6` to `tp2.sh` defaults.
2. **Current Decode Physical Limit Analysis (`TP2`, `dspark k=5`)**:
   - Weight reads per step = `13.61 GB` → physical lower bound **`49.9 ms/step`** at GB10 peak `273 GB/s`, or **`62.8 ms/step`** at measured DRAM copy speed (`216.6 GB/s`).
   - Current measured **`57.5–59.1 ms/step`** already reaches **85–87%** of peak theoretical bandwidth (driven by side-stream L2 prefetch + Screened DSpark + TileLang MXFP8 `wo_a`/dense).
   - The +50 extra `oneshot_allreduce` calls/step are mathematically required for `VHAPostMix` (46 layers) head-axis summation (6 KiB/call).
3. **Additional Decode Headroom (Optional)**:
   - `DSpark k=6` (can add `+5–8%` on acceptance-saturated workloads like code where acceptance is `4.68/5`; neutral on prose).
   - Scaling to `TP4` doubles bandwidth (`1,092 GB/s`) → step time `~35 ms/step` → **Code `105–120 tok/s` · Prose `75–85 tok/s`**.
