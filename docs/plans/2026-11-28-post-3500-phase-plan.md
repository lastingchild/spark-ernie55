# ERNIE-5.5-Flash Post-3,500 tok/s Hardware Ceiling Audit & Next-Phase Execution Plan

- **Timestamp**: 2026-11-28 08:38 KST
- **Target Environment**: `head` (Head) + `worker` (Worker), `2x DGX Spark` (`GB10 sm_121a`, 48 SMs, unified LPDDR5X theoretical `273 GB/s` · measured copy `216.6 GB/s`, dual CX7 200G RoCE effective `~23-24 GB/s`)
- **Target Codebases**: [vllm-ernie](vllm-ernie) (`ernie55` branch) · [spark-ernie55](spark-ernie55) (`main` branch)
- **Preconditions**: 100% lossless correctness (`quality_gate.py` `0/10` loops, zero PPL degradation, `100% ok=True` across 20 4K/8K/boundary Needles, zero throughput regression on decode, DSpark, and CopyDrafter)

---

## 1. Executive Summary: How Much Higher Can We Go After `3,500 tok/s`?

> [!IMPORTANT]
> **Remaining Headroom on `2x DGX Spark (TP=2)` 8K 1-Chunk Prefill**
> - **Ongoing Wave 4 target**: `3,500+ tok/s` (`<= 2,285 ms` @ `8,015` tok)
> - **W4A8 strictly lossless engineering ceiling (`2x GB10 TP=2`)**: **`3,980 ~ 4,150 tok/s` (`1,930 ~ 2,010 ms`)** -> even after `3,500 tok/s`, there remains **`-275 ~ -355 ms` (`+480 ~ +650 tok/s`, approx. `+14~19%`)** of additional lossless latency reduction.
> - **Pure theoretical physical lower bound (100% roofline, assuming 0 overhead)**: approx. `1,580 ms` (`~5,070 tok/s`, W4A8 baseline).
> - **Requirement to enter the `4,500 ~ 5,500+ tok/s` regime**: Since `W4A4 MXFP4` activation quantization was rejected due to needle digit corruption (`8429157 -> 8421157`) and repetition loops (`1/10`), exceeding `4,500+ tok/s` losslessly requires scaling to a separate `4x DGX Spark` (`TP=4` or `TP=2 x EP=2`) cluster (`~1,420 ~ 1,550 ms`, `5,150 ~ 5,650 tok/s`).

---

## 2. Full Breakdown of Measured GPU Trace (`2,431.07 ms`) vs Roofline

Comparison of the Wave 4b Rank-0 8K Torch Profiler trace (`pt=7,996`, `wall=2,431.07 ms`, `kernel_sum=2,430.76 ms`, GPU utilization `99.99%`, `5,475` launches, `ncclDevKernel_SendRecv = 0.00 ms`) against per-component silicon physical lower bounds:

| Category | Kernel Group (Trace Measured, `7,996` tok) | Wave 4b Measured (ms) | Post-Wave 4c Projected (ms) | `2x GB10` Lossless Lower Bound (ms) | Remaining Headroom After `3,500 tok/s` (ms) | Roofline Diagnosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Fixed Core 1** | MoE `b12x W4A8` Phase 1+2 (`591.65`) + `Situ` (`27.73`) | `619.4` | `619` | `~555` (`EP=2`)<br>`~605` (`TP=2`) | **`-45 ~ -65`** *(if `EP=2`)* | Under `TP=2`, already at **97%** of lower bound (`~605 ms`) (includes `103.8 ms` fixed `22.3 GB` weight read) |
| **Fixed Core 2** | HCA Sparse MLA (`sparse_mla_prefill_mg_dual`, 72 calls) | `242.9` | `243` | `~232` | `-5 ~ -10` | **Already running `b12x` CuTeDSL `ComputeMode.FP8` (`mma_m16n8k32_e4m3`)** (`6.75 ms/layer`) |
| **Fixed Core 3** | Dense FP8 `DeepGEMM` (43 layers, 838 calls total) | `457.6` | `458` | `~425` | **`-20 ~ -30`** | Achieving `120~165 TFLOP/s`; only horizontal `K=1024/1536` fusion headroom remains |
| **Fixed Core 4** | DSA Lightning Indexer (`mqa_logits` `23.7` + `hadacore` `7.3` + topk) | `~46.0` | `46` | `~42` | `-0 ~ -4` | Already on HALOps FP8/MXFP4 fused path |
| **Target 1 (Largest)** | **DSA Sparse MLA (`dsa_sm120.py` `main_kernel`, 6 calls)** | **`222.6`** | `223` | **`~115`** | **`-90 ~ -110`** | Stuck on **BF16 MMA (`28.2 TFLOP/s`, 42% of peak) + half-chunk synchronous `cp.async` stalls** |
| **Target 2** | **HCA·DSA VHA (`ut_send` `66.5` + `inv_rope_noz` `83.3` + `dsa_noz` `10.1`) + `_copy_sys_to_gpu` (`35.5`)** | **`195.4`** | `195` | **`~125`** | **`-55 ~ -70`** | `inv_rope_noz` (`83.3 ms`) takes `1.9x` DRAM floor (`44 ms`) + `72` duplicate staging passes |
| **Target 3** | **mHC (`post_project` `133.4` + `pre_big_fuse` `23.4`) + `_quant_pack_fp8_dbo` (`34.9`)** | **`191.7`** | `192` | **`~135`** | **`-45 ~ -60`** | `BLOCK_M=16` forces 24× redundant `Fn` (`1.57 MB`) loads (`35.3 GB`) + BF16 re-read packing right after `mhc_pre` |
| **Target 4** | **HCA QNorm+RoPE+KV Write (`94.7` C++ + `8.8` slice)** | `103.5` | **`~48`** *(W4c)* | `~42` | `-0 ~ -6` | Already targeted for `-55 ms` recovery in Wave 4c via strided `block_size=256` Triton kernel |
| **Target 5** | **RDMA Spin Wait (`_wait_bounded_kernel`, 289 calls)** | `86.3` | **`~48`** *(W4c)* | `~15` | **`-25 ~ -33`** | HCA `start_gather_fp8_dbo` wait (`~15 ms`), etc., remain even after Wave 4c MoE reordering |
| **Target 6** | **BF16 cuBLAS (`nvjet_sm121`: `gate/wkv` `36.4` + DSA `qkv_a/W_UV` `27.7`)** | `64.0` | `64` | `~48` | **`-10 ~ -16`** | DSA `_v_up_proj` (`W_UV` BMM `~19.5 ms`) can be converted to `1x128` FP8 BMM |
| **Target 7** | **Other Pack/Reduce/Elementwise (`_stage_v4` `35.9` + `_add_v4` `28.6` + `_sigmoid_mul_quant` `27.6` + `_add3` `24.6` + `_unpack_peer` `17.8`, etc.)** | `~201.7` | `~144` *(incl. profiler removal)* | `~115` | **`-20 ~ -28`** | Parts of `sigmoid_mul_quant` and `_stage_v4` can be absorbed into linear layer epilogues |
| **Total** | **Rank-0 8K 1-Chunk Full Step** | **`2,431 ms`** *(profiler wall)*<br>**`2,463 ms`** *(engine)* | **`~2,280 ms`**<br>(**`~3,515 tok/s`**) | **`~1,849 ms`** *(theoretical)*<br>**`~1,930-2,010 ms`** *(practical)* | **`-275 ~ -355 ms`** | **Next Phase target range: `3,980 ~ 4,150 tok/s` (lossless)** |

---

## 3. Next Phase (Wave 5: `3,500 -> 4,000+ tok/s`) 5 Execution Tracks

Execution plan ordered by ROI (ms saved vs implementation complexity) and numerical safety:

```mermaid
flowchart LR
    W4["Wave 4 Completion\n~2,280 ms (3,515 tok/s)"] --> N1["Track N1: DSA SM121 FP8 MMA\n+ 64-row Full-Chunk 2-Stage SMEM\n(-90 ~ -110 ms)"]
    N1 --> N2["Track N2: HCA VHA TileLang/CuTe Rewrite\n+ 1D Contiguous SMEM recv Unpack\n(-55 ~ -70 ms)"]
    N2 --> N3["Track N3: mHC BLOCK_M=64\n+ mhc_pre Epilogue Direct FP8 Slot\n(-45 ~ -60 ms)"]
    N3 --> N4["Track N4: FP8 Horizontal Weight Merge\n+ HCA kv_score Early Overlap + DSA W_UV FP8\n(-45 ~ -60 ms)"]
    N4 --> N5["Track N5 (Optional): MoE EP=2 Conversion\n(-45 ~ -65 ms)"]
    N5 --> GOAL["2x GB10 Practical Lossless Ceiling\n1,930 ~ 2,010 ms (3,985 ~ 4,150 tok/s)"]
```

### Track N1 (Priority 1 · Expected `-90 ~ -110 ms`): DSA Sparse MLA Native FP8 MMA + Stall-Free 2-Stage Pipeline
- **Target files**: [dsa_sm120.py](vllm-ernie/vllm/models/ernie5_5/nvidia/dsa_sm120.py#L30-L258), [attention.py](vllm-ernie/vllm/models/ernie5_5/nvidia/attention.py#L4393-L4416)
- **Root Cause (Empirically Identified)**:
  1. The full 8K KV cache for 1 DSA layer is only `8,000 x 656 B = 5.25 MB`, meaning it fits **100% inside GB10's `24 MB` L2 cache**.
  2. Even so, `main_kernel` takes `37.105 ms` per layer (`6 layers = 222.63 ms`, effective arithmetic throughput `28.2 TFLOP/s` = 42% of BF16 peak, 17% of FP8 peak) for two reasons:
     - `K_nope` is unpacked to BF16 in shared memory (`64 x 512 x 2 B = 65,536 B`), consuming 65% of SM121's `99 KB` SMEM limit.
     - Consequently, only `32` rows (`HALF_BI=32`) fit in the staging buffer; on every chunk (`272,000` iterations/layer), **the second 32 rows (`slots_cur[32:64]`) execute synchronously via `stage_half_rec -> ptx_wait_group(0) -> sync_threads -> SIMT FP8 dequant` while Tensor Cores sit completely idle**, and `Q_nope @ K_nope^T` runs on BF16 MMA (`66.8 TFLOP/s`).
- **Implementation Design**:
  1. Quantize `Q_nope` (`[T, 32, 512]`) once before entering the loop to `1x128 UE8M0 FP8` (`~0.25 ms/layer`, matching HCA `ComputeMode.FP8` precision).
  2. Keep `K_nope` in SMEM in **raw `e4m3` bytes (`64 x 512 x 1 B = 32,768 B`)**, immediately freeing `32 KB` of SMEM.
  3. Use the freed SMEM to build an asynchronous buffer for all `64` rows per record, **hiding `cp.async` of all 64 rows in `chunk+1` 100% behind the `QK + Softmax + PV` compute of `chunk` (completely eliminating the mid-chunk `ptx_wait_group(0)` stall)**.
  4. Execute `Q_nope @ K_nope^T` using SM121 native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (`145~163 TFLOP/s`) and apply the `4` `1x128` scales in registers during `k`-block accumulation (keep register BF16 unpack for `P @ V` to safeguard accuracy; gate FP8 PV separately if explored).
- **Expected Impact**: `37.1 ms/layer -> ~19-21 ms/layer` (**`-95 ~ -110 ms`**).

---

### Track N2 (Priority 2 · Expected `-55 ~ -70 ms`): HCA VHA TileLang/CuTe Kernelization + 1D Contiguous SMEM `recv_slot` Unpacking
- **Target files**: [attention.py](vllm-ernie/vllm/models/ernie5_5/nvidia/attention.py#L758-L905), [sp_prefill.py](vllm-ernie/vllm/models/ernie5_5/nvidia/sp_prefill.py#L108-L170)
- **Root Cause**:
  1. `_vha_tp2_fp8_inv_rope_quant_noz_kernel` (`72` calls, `83.25 ms`) transfers `9.5 GB` (`o` `4.7 GB` + `recv_q` `2.4 GB` + `o_in` `2.4 GB`), which has a **`44 ms` physical lower bound** at `217 GB/s`, yet the current Triton kernel spends **`83.25 ms` (`1.9x` overhead)** due to register pressure from `2x` `tl.dot(16x16, 16x256)` + `tl.split/join` RoPE + `log2/exp2` scale calculations.
  2. Preceding it, `72` calls to `_copy_sys_to_gpu_v4_kernel` (`~22 ms`, `4.8 GB` redundant DRAM round-trip) run as a separate launch.
- **Implementation Design (incorporating lessons from the Wave 4c `vha_sys` failure)**:
  1. *(Critical Caution)* Issuing `ld.relaxed.sys.global.v4.u32` directly over 2D strides (`tok * R + r[:, None]`) (`vha_sys`) causes C2C home-node serialization and regresses by `+400 ms`. Instead, have all threads in the CTA (`128` or `256` threads) first load into `16 KB` SMEM via **`@%pm ld.relaxed.sys.global.v4.u32` using contiguous 1D linear addresses `recv_addr + base_tok * 8192 + tid * 16`**, then read `(r, cols)` from SMEM. This preserves the exact memory access pattern of `_copy_sys_to_gpu_v4_kernel` while cleanly eliminating the `4.8 GB` DRAM round-trip (`~20 ms`).
  2. Rewrite `_vha_ut_only_send_slot` (`66.5 ms`) and `_vha_tp2_fp8_inv_rope_quant_noz` (`83.3 ms`) as TileLang/CuTe SM121 MMA kernels and replace `log2/exp2` with IEEE FP32 exponent bit extraction (`(bits >> 23) & 0xFF`, matching `_quant_pack_fp8_dbo_kernel`) to remove compute and register bottlenecks (`-35 ~ -50 ms`).

---

### Track N3 (Priority 3 · Expected `-45 ~ -60 ms`): Expand `mhc_post_project` to `BLOCK_M=64` + Fuse `mhc_pre` Epilogue Directly into FP8 Slot
- **Target files**: [mhc_prefill.py](vllm-ernie/vllm/models/ernie5_5/nvidia/mhc_prefill.py#L23-L126), [mhc.py](vllm-ernie/vllm/models/ernie5_5/mhc.py#L468-L550), [mhc_kernels.py](vllm-ernie/vllm/models/ernie5_5/mhc_kernels.py#L198-L350)
- **Root Cause**:
  1. [mhc_prefill.py](vllm-ernie/vllm/models/ernie5_5/nvidia/mhc_prefill.py#L23) hardcodes `BLOCK_M = 16`, so `24` `by` blocks per `384`-row tile each re-read `Fn[24, 16384]` FP32 (`1.57 MB`) (**`35.3 GB` of redundant `Fn` weight traffic** across `85` calls -> `133.4 ms` vs `98 ms` pure residual R/W floor).
  2. Right after `mhc_pre_big_fuse_with_norm_tilelang` (`23.4 ms`) writes normalized BF16 `layer_input` to DRAM, `_quant_pack_fp8_dbo_kernel` (`34.9 ms`) at the entry of 42 MoE layers (and HCA layers) immediately re-reads that BF16 tensor to quantize it to FP8.
- **Implementation Design**:
  1. Increase `BLOCK_M` in `mhc_post_project_prefill` from `16 -> 64` (4 warps), cutting `Fn` re-reads by **4× (`35.3 GB -> 8.8 GB`)** and CTA launch count by 4× (`-25 ~ -31 ms`, 100% mathematically identical).
  2. Because Wave 4c decoupled `start_gather_fp8_dbo` with `extra=None` across the 42 MoE layers, fuse the final tile of `mhc_pre` right before `ffn` entry to quantize `layer_input` directly in registers to `1x128 UE8M0 FP8`, write directly to `(q_mine, s_mine)` and the RDMA `send_slot`, and ring the doorbell (`-20 ~ -28 ms`).

---

### Track N4 (Priority 4 · Expected `-45 ~ -60 ms`): FP8 Horizontal Weight Merging + HCA `kv_score` Early Overlap + DSA `W_UV` FP8 BMM
- **Target files**: [attention.py](vllm-ernie/vllm/models/ernie5_5/nvidia/attention.py#L2285-L2395), [mla_attention.py](vllm-ernie/vllm/model_executor/layers/attention/mla_attention.py#L1829-L1862), [moe.py](vllm-ernie/vllm/models/ernie5_5/nvidia/moe.py#L619-L630)
- **Sub-items**:
  1. **Horizontal Merging of Same-Input FP8 Linear Layers (`-20 ~ -26 ms`)**:
     - HCA `wq_b` (`[8192, 1024]`) + `o_gate` (`[2048, 1024]`) -> single `[10240, 1024]` FP8 GEMM (saves `74` launches and improves 48-SM wave efficiency at `K=1024`; preserve slice compatibility for decode `<=64`-row TileLang views).
     - DSA `q_b_proj` (`[18432, 1536]`) + `o_gate` (`[8192, 1536]`) -> single `[26624, 1536]` FP8 GEMM.
     - MoE Peer-Half `fc1` (`[2048, 4096]`) + `shared gate_up` (`[4096, 4096]`) -> single `[6144, 4096]` FP8 GEMM (saves `42` launches).
  2. **HCA `kv_score_local` Early RoCE Overlap (`-14 ~ -18 ms`)**:
     - Currently across 35 compressed HCA layers ([attention.py](vllm-ernie/vllm/models/ernie5_5/nvidia/attention.py#L2285)), `torch.mm(hidden_states, fused_wkv_wgate.T)` (`17.5 ms`) runs **before** `start_gather_fp8_dbo`, leaving the NIC idle and causing a `~15 ms` spin-wait inside `start_gather_fp8_dbo` afterward.
     - Launch `start_gather_fp8_dbo(hidden_states)` (`extra=None`) first, then execute `kv_score_local` + `_sp_c128_pack_local` + Own `wqa_wkv` behind the wire, and immediately exchange only the `18.7 KB` compressed block via a lightweight 0-SM slot to drive HCA gather wait to `0.0 ms`.
  3. **Convert DSA Absorption Weight `W_UV` (`_v_up_proj`) to FP8 BMM (`-10 ~ -14 ms`)**:
     - Convert the 6-layer DSA BF16 `torch.bmm([32, 8000, 512], W_UV[32, 512, 256])` (the main contributor to `nvjet_sm121_tst_mma` at `27.66 ms`) into the same `1x128 UE8M0 FP8` batched GEMM used by HCA `wo_a`, cutting arithmetic time in half (must pass `lp0_diff` consistency gate).

---

### Track N5 (Priority 5 Optional · `-45 ~ -65 ms` on `2x GB10` / `-550+ ms` on `4x GB10`): MoE Parallelism Transition
- **Option N5-A (Inside `2x DGX Spark`: Attention `TP=2` + Routed MoE `EP=2`)**:
  - Under current `TP=2`, both nodes hold half (`N=1024`) of all 512 experts, reading `22.3 GB` of weights and executing an `[8000, 2048]` BF16 RS on every prefill.
  - Sharding only routed experts as `EP=2` (Rank 0: `0..255`, Rank 1: `256..511`, full width `N=2048`) raises `b12x W4A8` tile efficiency from `~120 -> ~138 TFLOP/s` and, combined with SP-local `fc1`/`fc2`, yields an extra `~-45 ~ -65 ms` (large scope, so tackle after N1–N4 if needed).
- **Option N5-B (Hardware Scale-Out: Separate `4x DGX Spark` `TP=4` / `TP=2 x EP=2`)**:
  - On a separate 4-node setup independent of the `4-node production ring` cluster, Dense/Attention FLOPs and MoE weight bytes per node both drop in half, reaching **`5,150 ~ 5,650 tok/s` (`1,420 ~ 1,550 ms`) with 100% lossless W4A8**.

---

### Track N6 (`8K -> 16K` Chunk Amortization: `--max-num-batched-tokens 8448 -> 16640`): Per-Scenario Gains & 4 Prerequisites

When expanding the chunk limit from `8,448 -> 16,640` (`16K + 256` token margin), the three terms of the cost function `T(M, S) = C_0 + C_1 * M + C_2 * S^2` behave differently across scenarios.

#### 1. Measured Breakdown of Fixed (`C_0`), Linear (`C_1 * M`), and Sequence-Length (`C_2 * S^2`) Costs
- **Fixed cost per chunk `C_0 ≈ 185 ~ 205 ms` (proportional to chunk count -> merging 2 chunks into 1 completely eliminates one full term!)**:
  1. `b12x MoE` 42-layer MXFP4 weight streaming constant term: **`103.8 ms`** (`head` 2-point regression `T_MoE(M) = 103.8 ms + 0.06241*M`, `22.3 GB / 215 GB/s`).
  2. Dense FP8 + BF16 linear layer weight loads (`~8.2 GB/rank`): **`~38.0 ms`**.
  3. Fixed overhead across `5,475` kernel launches, scheduler, RDMA doorbells (`289` calls), and DSpark post-processing: **`~45 ~ 60 ms`**.
- **Tile density bonus (`M: 8K -> 16K`)**: Average routed tokens per expert doubles from `156 -> 312`, slightly improving `b12x W4A8` and `DeepGEMM` wave efficiency (**`-10 ~ -15 ms` normalized to 8K**).
- **Single-sequence length growth terms (incurred only when `S: 8K -> 16K`; `0 ms` when batching multiple requests)**:
  1. **DSA Sparse MLA effective key density increase (`1,880 -> 2,038` keys/tok, `+8.4%`)**: Halving the fraction of tokens below `2,176` increases actual attention compute per token by `+8.4%` (`+18 ms` normalized to 8K, or `+9 ms` after Track N1). *(Note: this same cost is paid in `2x8K` split prefill as well.)*
  2. **DSA Lightning Indexer (`O(S^2)`)**: Causal pairs increase `4x` (`32M -> 128M`), growing `23.7 ms -> ~95 ms` (`+23.8 ms` normalized to 8K). *(Also identical under `2x8K` split prefill since `32M + 96M = 128M`, and 1-chunk additionally avoids re-reading the first chunk's indexer K cache.)*
  3. **HCA C128 compressed key growth (`0..64 -> 0..128` blocks + `512` SWA)**: approx. `+5.5%` per token.

#### 2. `8K` Chunk vs `16K` Chunk Across 3 Major Workload Scenarios

| Scenario | `8,448` Chunk Baseline | `16,640` Chunk (Post-Wave 4c) | `16,640` Chunk + Wave 5 (N1~N4) | Key Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **A. Single `8K` Request (`pt=8,015`)** | `~2,280 ms` (`3,515 tok/s`) | `~2,280 ms` (`3,515 tok/s`) | `~2,005 ms` (`3,998 tok/s`) | Already 1-chunk, so **no change (`0 ms`)** |
| **B. Single `16K` Request (`pt=16,030`)** | `2 x 8K` split: `~4,690 ms` (`3,418 tok/s`, `-3%` vs 8K) | `1 x 16K` unified: **`~4,465 ms` (`3,590 tok/s`, `-225 ms`)** | **`~3,785 ms` (`4,235 tok/s`)** | **Immediately beneficial (`+170 tok/s`)**: removing `C_0` (`~200 ms`) + 2nd-chunk context staging lets 16K **beat** single 8K speed |
| **C. Concurrent Batched Requests (`2 x 8K` / `4 x 4K = 16,030` tok)** | 2 serialized steps: `~4,560 ms` (`3,515 tok/s`) | 1 batched step: **`~4,345 ms` (`3,689 tok/s`, `-215 ms`)** | **`~3,655 ms` (`4,385 tok/s`)** | **Maximum efficiency (`+175 ~ +240 tok/s`)**: amortizes `C_0` by half without `O(S^2)` growth, hitting peak `2x GB10` throughput |

#### 3. 4 Code & Memory Prerequisites Required When Raising Limit to `16,640` (Code Audit Findings)
Simply raising `--max-num-batched-tokens` in [tp2.sh](scripts/tp2.sh#L58) will disable fast paths or hit slot limits in the following 2 areas:

1. **Increase `SpAsyncRoceChannel` slot size from `72 MiB -> 80 MiB`** ([sp_prefill.py](vllm-ernie/vllm/models/ernie5_5/nvidia/sp_prefill.py#L41)):
   - At `T = 16,640` (`L = 8,320`), HCA A2 VHA (`8320 * 16 * 528 = 67.03 MiB`), DSA 1-shot VHA (`16640 * 16 * 264 = 67.03 MiB`), and BF16 RS (`8320 * 4096 * 2 = 65.00 MiB`) push right up against the `72 MiB` limit. Expanding `SP_ASYNC_ROCE_SLOT_BYTES = 80 * 1024 * 1024` (only `+16 MiB` pinned memory per node) provides headroom up to `T <= 19,200`.
2. **Lift the `num_prefills > 1` guard blocking HCA A2 DBO under multi-request batching** ([flashinfer_sparse.py](vllm-ernie/vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py#L948), [attention.py](vllm-ernie/vllm/models/ernie5_5/nvidia/attention.py#L1783)):
   - Currently `prepare_prefill_mqa_slices` enforces `swa_metadata.num_prefills != 1`, so batching `2 x 8K` or `4 x 4K` requests in one step **completely disables HCA A2 0-SM VHA DBO, losing `+120 ms`**. Because the underlying `flashinfer_trtllm_batch_decode_sparse_mla_dsv4` indexes row-by-row (`swa_indices[start:end]`), slice splitting works unchanged for multi-prefill steps whenever `num_decodes == 0`; open this guard and generalize `_sp_c128_pack_local` to per-request boundaries.
3. **Audit unified LPDDR5X peak activation memory budget** ([tp2.sh](scripts/tp2.sh#L58), [attention.py](vllm-ernie/vllm/models/ernie5_5/nvidia/attention.py#L1977)):
   - Expanding `8,448 -> 16,640` increases peak workspace (`b12x` MoE scatter buffer `+1.5 GiB`, `_HCA_Q_PAD_SCRATCH` + `o_padded` `+0.54 GiB`, `DSA q_flat` `+0.30 GiB`, `mHC` residuals `+0.27 GiB`, `topk_buffers` `+0.14 GiB`) by approx. **`+2.8 GiB`** per node.
   - At current `gpu_memory_utilization=0.82`, KV cache holds **`1,974,099` tokens (`32K x 60.2x`)** and host `MemAvailable` is **`14.2 ~ 15.3 GiB`**, so even after `profile_run` reserves `+2.8 GiB` for workspace inside `0.82`, KV cache still retains **`~1.72M` tokens (`32K x 52.5x`)** while preserving host free memory (lower to `0.80` if extra safety margin is desired).
4. **Acknowledge Decode ITL (Inter-Token Latency) trade-off**:
   - During concurrent serving, if a `16K` prefill arrives while another request is decoding, single-step occupancy grows from `~2.2s -> ~4.0s`. For single-user / low-concurrency (`max-num-seqs 4`) workloads, the `16K TTFT -225 ms` and batch throughput gains are advantageous, so expose `MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-16640}"` in `tp2.sh` to toggle instantly per workload.

---

## 4. Do-Not-Retry Guardrails (Confirmed Rejections via Silicon Benchmarks)

The 5 paths below have already been proven via silicon experiments to cause regressions or break numerical correctness and **must not be retried** in future phases:

| Rejected Item | Empirical Failure Reason |
| :--- | :--- |
| **1. MoE `W4A4 MXFP4` Activation Quantization** (`kind::mxf4`) | Confirmed `ko_long_1` repetition loop (`1/10`) and digit corruption on 4K needle (`8429157 -> 8421157`) & 8K needle (`3917462 -> 3462`) |
| **2. 2D-Strided Inline `ld.relaxed.sys` (`vha_sys`)** | System-scope uncached loads on non-contiguous intra-warp addresses trigger C2C home-node serialization, regressing `2,478 -> 2,875 ms` (`+400 ms`) (always gather into SMEM or scratch using contiguous 1D addresses) |
| **3. `b12x MoE` `2 x 4096` Microbatch Split (Classic TBO)** | Per `T_MoE(M) = 103.8 ms + 0.06241*M`, re-streaming `22.3 GB` of weights twice immediately loses `+103.8 ms` |
| **4. `CUDA Green Contexts (44+4 SM)` / Multi-CTA NCCL Concurrency** | Collides with 48-SM cooperative `b12x MoE` launches (`err 720`) and causes `-8.3%` SM reduction loss on `DeepGEMM`, regressing `+113~172 ms` in practice |
| **5. `NIC_HANDLER_GPU_SM_DB` & Direct TMA `fp8_gemm_nt_op` Writes to `send_slot`** | Direct GPU writes to NIC UAR doorbell trigger DGX Spark hard reboots; TMA Async Proxy stores lack ordering guarantees with Generic Proxy `fence.sc.sys`, causing race conditions |

---

## 5. Next-Phase Verification Gate Checklist

Criteria that must be passed identically before committing each track (`N1 -> N2 -> N3 -> N4`):
1. **Unit kernel equivalence**: Standalone verification against reference kernel showing byte-exact match (`q_neq=0, s_neq=0`) or BF16 1-ULP (`max_diff <= 0.03125`, `mean_diff < 1e-4`) prior to server restart.
2. **2-slot `SpAsyncRoceChannel` causal invariant**: Enter `begin_op` on the same slot (`seq + 2`) only after `wait_op(seq)` and reads from `recv_slot(seq & 1)` have completely finished on the default stream.
3. **Full live 20-Needle integrity**: `4K-ORIG1/2`, `4K-A/B`, `8K-A/B` + 14 even/odd multi-length boundary sweep `20/20 ok=True`.
4. **Quality & decode non-regression**: [quality_gate.py](tools/quality_gate.py) (`0/10` loops, zero PPL degradation) + [bench_ernie.py](tools/bench_ernie.py) (preserve DSpark + CopyDrafter decode throughput) + `DEV_TREE=0` standalone image verification.
