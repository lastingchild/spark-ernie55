# 2026-11-28 ERNIE-5.5-Flash Post-3,500 tok/s Hardware Ceiling Audit and Next-Phase Roadmap

- **Time**: 2026-11-28 08:38 KST
- **Target**: `spark-head` + `spark-worker` (`2x DGX Spark`, `TP=2`), `~/repos/vllm-ernie` (`ernie55`) · `~/repos/spark-ernie55` (`main`)
- **Purpose**: Summarize the practical lossless ceiling on `2x GB10` and the per-track execution plan based on Wave 4b measured GPU profiler traces (`2,431.07 ms`) and Wave 4c live switch measurements, so Wave 5 can begin immediately once the current `3,500 tok/s` (`<= 2,285 ms`) target is reached.

---

## 1. Ceiling Summary

- **Current Wave 4 target**: `3,500+ tok/s` (`<= 2,285 ms` @ `8,015` tok)
- **`2x DGX Spark (TP=2)` W4A8 strictly lossless practical ceiling**: **`3,980 ~ 4,150 tok/s` (`1,930 ~ 2,010 ms`)**
  - Even after reaching `3,500 tok/s`, **`-275 ~ -355 ms` (`+480 ~ +650 tok/s`, approx. `+14~19%`)** of additional reduction remains achievable under lossless constraints.
  - Pure theoretical physical lower bound (100% roofline assuming zero overhead) is approx. `1,580 ms` (`~5,070 tok/s`) for W4A8.
- **Condition to reach `4,500 ~ 5,500+ tok/s`**: Since `W4A4 MXFP4` activation quantization was definitively rejected due to needle digit corruption (`8429157 -> 8421157`) and looping (`1/10`), exceeding `4,500+ tok/s` losslessly requires a separate `4x DGX Spark` cluster (`TP=4` or `TP=2 x EP=2`, separate from `spark-prod-head`) (`~1,420 ~ 1,550 ms`).

---

## 2. Wave 4b Rank-0 8K GPU Trace (`2,431.07 ms`) Comparison Table

- Measurement conditions: `pt=7,996`, `wall=2,431.07 ms`, `kernel_sum=2,430.76 ms` (GPU utilization `99.99%`, `5,475` launches, `ncclDevKernel_SendRecv = 0.00 ms`).

| Category | Kernel Group | Wave 4b Measured (ms) | Projected at Wave 4c Completion (ms) | `2x GB10` Lossless Floor (ms) | Remaining Headroom Post-`3,500` (ms) | Key Diagnosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Fixed Core | MoE `b12x W4A8` + `Situ` (42 layers) | `619.4` | `619` | `~605` (`TP=2`) / `~555` (`EP=2`) | `-45 ~ -65` *(EP=2)* | Already at 97% of floor on `TP=2` (includes `103.8 ms` for `22.3 GB` weight reads) |
| Fixed Core | HCA Sparse MLA (`sparse_mla_prefill_mg_dual`, 72 calls) | `242.9` | `243` | `~232` | `-5 ~ -10` | Already running `b12x` CuTeDSL `ComputeMode.FP8` (`mma_m16n8k32_e4m3`) |
| Fixed Core | Dense FP8 `DeepGEMM` (43 layers, 838 calls) | `457.6` | `458` | `~425` | `-20 ~ -30` | `120~165 TFLOP/s`; only horizontal fusion of small `K=1024/1536` remains |
| Fixed Core | DSA Indexer (`mqa_logits` + `hadacore` + topk) | `~46.0` | `46` | `~42` | `-0 ~ -4` | HALOps FP8/MXFP4 fusion completed |
| **Track N1** | **DSA Sparse MLA (`dsa_sm120.py` `main_kernel`, 6 calls)** | **`222.6`** | `223` | **`~115`** | **`-90 ~ -110`** | Full 8K KV is `5.25 MB` (L2-resident), yet using BF16 MMA (42% peak) + half-chunk sync `cp.async` stalls |
| **Track N2** | **VHA (`ut_send` `66.5` + `inv_rope_noz` `83.3` + `dsa_noz` `10.1`) + `_copy_sys_to_gpu` (`35.5`)** | **`195.4`** | `195` | **`~125`** | **`-55 ~ -70`** | `inv_rope_noz` takes `1.9x` DRAM floor (`44 ms`) + `72` staging copies |
| **Track N3** | **mHC (`post_project` `133.4` + `pre_big_fuse` `23.4`) + `_quant_pack_fp8_dbo` (`34.9`)** | **`191.7`** | `192` | **`~135`** | **`-45 ~ -60`** | `BLOCK_M=16` reloads `Fn` 24x redundantly (`35.3 GB`) + BF16 re-read packing right after `mhc_pre` |
| Wave 4c | HCA QNorm+RoPE+KV (`94.7` C++ + `8.8` slice) | `103.5` | `~48` | `~42` | `-0 ~ -6` | Reclaims `-55 ms` via Wave 4c `block_size=256` strided Triton kernel |
| **Track N4** | **RDMA Wait (`_wait_bounded_kernel` `86.3`) + BF16 cuBLAS (`64.0`) + Other Packing/Elementwise (`~201.7`)** | `352.0` | `~256` | `~178` | **`-55 ~ -75`** | HCA `kv_score` lead overlap (`-15 ms`), DSA `W_UV` FP8 BMM (`-12 ms`), epilogue fusion |
| **Total** | **Full 8K 1-Chunk** | **`2,431 ms`** *(trace)* | **`~2,280 ms`** (`~3,515 tok/s`) | **`~1,930-2,010 ms`** *(practical)* | **`-275 ~ -355 ms`** | **Next-Phase Target: `3,980 ~ 4,150 tok/s`** |

---

## 3. Next-Phase (Wave 5) Execution Order and Core Design

1. **Track N1 (`-90 ~ -110 ms`) - `vllm/models/ernie5_5/nvidia/dsa_sm120.py`**:
   - Quantize `Q_nope` once to `1x128 UE8M0 FP8` before the loop, and keep SMEM `K_nope` in native `e4m3` (`32 KB`) instead of BF16 (`64 KB`) to free `32 KB` of SMEM.
   - Use the freed SMEM to overlap the full 64-row `cp.async` of `chunk+1` completely behind `chunk`'s `QK + Softmax + PV`, eliminating mid-chunk `ptx_wait_group(0)` sync stalls, and execute `Q_nope @ K_nope^T` with SM121 native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (`37.1 -> ~19-21 ms/layer`).
2. **Track N2 (`-55 ~ -70 ms`) - `vllm/models/ernie5_5/nvidia/attention.py`**:
   - Rewrite `_vha_ut_only_send_slot` and `_vha_tp2_fp8_inv_rope_quant_noz` using TileLang/CuTe SM121 MMA + bitwise UE8M0 scale extraction to eliminate register spills (`83.3 ms` vs `44 ms` floor).
   - For `recv_slot` reads, instead of 2D strided direct `sys` loads, have all CTA threads load contiguous 1D addresses (`base_tok * 8192 + tid * 16`) into `16 KB` SMEM via `@%pm ld.relaxed.sys.global.v4.u32` and read from SMEM, eliminating `72` calls to `_copy_sys_to_gpu_v4_kernel` (`4.8 GB` round-trip).
3. **Track N3 (`-45 ~ -60 ms`) - `vllm/models/ernie5_5/nvidia/{mhc_prefill.py,sp_prefill.py}` · `mhc.py`**:
   - Widen `BLOCK_M` in `mhc_post_project_prefill` from `16 -> 64` to cut redundant `Fn[24, 16384]` loads per tile to 1/4 (`35.3 -> 8.8 GB`, saving `-25 ~ -31 ms`).
   - Fuse `(q_mine, s_mine)` and RDMA `send_slot` FP8 packing directly into the epilogue of the final `mhc_pre` pass before entering the 42 MoE layers, eliminating 42 `_quant_pack_fp8_dbo_kernel` launches and BF16 DRAM round-trips (`-20 ~ -28 ms`).
4. **Track N4 (`-45 ~ -60 ms`) - `attention.py` · `mla_attention.py` · `moe.py`**:
   - Horizontally merge linear layers sharing the same input (HCA `wq_b + o_gate`, DSA `q_b_proj + o_gate`, MoE Peer `fc1 + shared gate_up`).
   - Hoist HCA `start_gather_fp8_dbo(hidden_states)` ahead of the `kv_score_local` GEMM to eliminate NIC idle gaps and residual gather spin-wait (`~15 ms`).
   - Convert DSA `_v_up_proj` (`W_UV` `[32, 512, 256]`) to `1x128 UE8M0 FP8` batched GEMM (`-10 ~ -14 ms`).
5. **Track N5 (Optional, `-45 ~ -65 ms`)**:
   - If needed, split `2x GB10` so Attention stays `TP=2` while Routed MoE runs `EP=2` (full width `N=2048`) to improve `b12x W4A8` tile efficiency.
6. **Track N6 (`8K -> 16K` Chunk Amortization: `--max-num-batched-tokens 8448 -> 16640`)**:
   - **Fixed-cost amortization structure**: Per-chunk fixed cost `C_0 ≈ 185 ~ 205 ms` (`b12x MoE` weight read `103.8 ms` + Dense weights `38 ms` + `5,475` launches / RDMA / DSpark fixed overhead `45~60 ms`) is eliminated once in full when consolidating 2 chunks into 1 chunk.
   - **Per-scenario impact**:
     - **Single `8K` request**: Already 1-chunk, so no change (`0 ms`).
     - **Single `16K` request**: `2x8K` split (`~4,690 ms`, `3,418 tok/s`) -> `1x16K` consolidated (`~4,465 ms`, **`3,590 tok/s`, `-225 ms`**; **`~3,785 ms`, `4,235 tok/s`** when combined with Wave 5 `N1~N4`), surpassing single-8K throughput.
     - **Multi-request batching (`2x8K` / `4x4K = 16K`)**: Without causal `O(S^2)` growth (`0 ms`), only fixed-cost `C_0` and expert token-density gains apply, reaching **`~3,690 tok/s`** (`-215 ms`) on Wave 4c baseline and **`~4,385 tok/s`** when combined with Wave 5.
   - **4 Code and Memory Prerequisites**:
     1. Raise `SP_ASYNC_ROCE_SLOT_BYTES` in `sp_prefill.py` from `72 MiB -> 80 MiB` (securing VHA `67.03 MiB` headroom at `T=16,640`) and align `_HCA_Q_PAD_SCRATCH` default capacity to `16,640`.
     2. Open the `num_prefills != 1` guards in `flashinfer_sparse.py:948` `prepare_prefill_mqa_slices` and `attention.py:1783` `_sp_c128_can_run` (currently, HCA A2 DBO is disabled during `2x8K` multi-request batching, costing `+120 ms`).
     3. The `+2.8 GiB` peak activation workspace increase fits within the existing `gpu_memory_utilization=0.82` budget (KV cache `1.97M -> ~1.72M` tokens = `32K x 52.5x`, preserving `MemAvailable ~14 GiB`).
     4. Since single-step prefill occupancy increases from `~2.2s -> ~4.0s` when concurrent decode requests are present (an ITL trade-off), expose `MAX_BATCHED_TOKENS` as a separate environment variable in `tp2.sh`.

---

## 4. Do-Not-Retry Guardrails Summary

- **MoE `W4A4 MXFP4` activations**: Definitively rejected due to `ko_long_1` looping (`1/10`) and 4K/8K needle digit corruption.
- **2D strided inline `ld.relaxed.sys` (`vha_sys`)**: Non-contiguous uncached loads serialized on the C2C home node, causing a confirmed `+400 ms` regression (must only perform `sys` loads on contiguous 1D addresses).
- **`b12x MoE` `2 x 4096` split**: Measured `+103.8 ms` penalty from re-streaming `22.3 GB` of weights twice.
- **`CUDA Green Contexts (44+4 SM)`**: Regressed due to 48-SM cooperative `b12x` conflict and `-8.3%` `DeepGEMM` throughput loss.
- **`NIC_HANDLER_GPU_SM_DB` / direct TMA writes to `send_slot`**: Risk of host hard reboot and Async/Generic Proxy memory ordering mismatch.
