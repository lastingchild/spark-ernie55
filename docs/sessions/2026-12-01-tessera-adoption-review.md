# 2026-12-01 kindlingai/tessera Adoption Review for spark-ernie55

- **Date:** 2026-12-01 14:02~14:10 KST
- **Baseline:** `spark-ernie55:76fa03d16` (`v0.4.1`, TP2 2x GB10, 1M default, lossless quality gate `KL=0.00000`, `10/10 exact`)
- **Reviewed Repo:** `kindlingai/tessera` (`main@3d0e788`, `v0.4.18`, 2026-12-01, Rust + CUDA/ROCm/Metal/CPU multi-platform inference engine targeting 1x/2x/4x GB10)
- **Code Changes:** None (review only)

## 1. Lossless Adoption Candidates (`KL=0.00000`, `10/10 exact` compatible)

1. **RoCE Small-Message Inline Tail-Tag (`MODE_FULL_SINGLE`) + Active Proxy CPU Core Isolation (`arx.rs`, `arx.cu`, `verbs.rs`, `pin_cpu.rs` -> `sparknet` patch candidate):**
   - **Inline tail-tag (`<= 128 KiB`):** Appends an 8-byte sentinel (`flag ^ 0x7FF5D1A900000000`, non-canonical NaN prefix) to the end of the payload and issues a single-lane, single-WQE `IBV_WR_RDMA_WRITE` (`post_lane_raw`), eliminating the separate flag RDMA write WQE. ERNIE 5.5 decode AllReduces (`M=8..16`, `hidden=4096` BF16 = `64..128 KiB`, 86+ collectives/step) sit directly in this regime, while `sparknet` oneshot currently polls a separate flag region.
   - **Active proxy core isolation (`pin_cpu.rs`):** While `patches/sparknet/0001-perf-oneshot-pin-RoCE-proxy-thread-to-dedicated-fast.patch` pins the proxy thread to the fastest performance core (CPU 19 on GB10), Tessera also scans `/proc/self/task` and clears that core bit from every other thread's CPU affinity mask in the process, preventing PyTorch/OpenMP/vLLM worker threads from preempting the RoCE proxy core.
   - **Optional decode AllReduce + mHC fusion (`arx.cu` `one_add_norm_body`):** Tessera fuses one-shot RoCE AllReduce with Residual Add + RMSNorm to eliminate one DRAM round-trip. In `spark-ernie55`, decode AllReduce is always immediately followed by `mhc_fused_post_pre_tilelang` (currently PDL-chained). Worth profiling whether fusing `M <= 64` reduce + mHC post/prenorm saves measurable BF16 traffic vs complexity.

2. **SM121 `L2::evict_first` via Register Loads + CUDA 13 `ptxas` `cp.async` Guardrail (`matmul.h`, `device-linear/src/common.cuh`, `mx8.cu`, `linear.cu`):**
   - Tessera `#1438` (`matmul.h:21`) documents that **CUDA 13 `ptxas` miscompiles `cp.async.cg.shared.global.L2::cache_hint` (LDGSTS) on `sm_90+`**, forcing fallback to plain `cp16`.
   - Instead, Tessera `#1410` streams single-use MXFP8 weights using `createpolicy.fractional.L2::evict_first.b64` with `ld.global.L1::no_allocate.L2::cache_hint.v4.u32` (`fg_evict_pol` / `fg_ld_evict4`) so streamed weights do not evict hot activations/KV from GB10's 24 MiB L2.
   - In `spark-ernie55`, `evict_first` is currently wired in `deepseek_v4_1/tilelang/moe.py` (while `l2_prefetch` uses `evict_last`). Audit Dense FP8 and `packed_bf16` decode kernels for single-use weight streaming with `L1::no_allocate + L2::evict_first` alongside the `C=4..8` L2PF audit from `2026-12-01-pico-spark-max-adoption-review.md`.

3. **Single-Kernel Decode MoE Routing + Bitmask Slot Packing (`examples/recipes/glm53-moe/model/src/moe.cu`):**
   - For `M <= 64`, Tessera fuses router GEMV/TC, sigmoid/top-k selection, and `__popc`/`__ffs` bitmask deduplicated slot planning into one CUDA kernel. Even with `32` FULL CUDA decode graphs in `spark-ernie55`, this pattern is a useful reference for trimming intermediate buffer round-trips across 42 MoE layers (`router -> topk -> align_block_size`).

4. **Offline Kernel Register-Spill Gate (`check-kernels --arch sm_120 --max-spills 0`):**
   - Multiple SM121 kernel experiments in `docs/rejected.md` (`#30`, `#48`) failed due to register spills. Adding an offline `ptxas` spill check (`--max-spills 0`) to `tools/` catches regressions before live TP2 runs.

## 2. Long-Term / Separate-Track References (Outside Current Lossless vLLM Track)

- **Native Rust + CUDA Driver API Runtime (`gpukit`, `kv_pool.rs`):** Eliminates Python/PyTorch/vLLM/CUDA-graph UMA overhead (`~14 GiB` `non_torch_cuda` + host processes on GB10) and supports live KV pool resizing. However, ERNIE 5.5 has a highly specialized architecture (HCA + DSA + VHA + mHC + SiTU + DSpark + CopyDrafter) not implemented in Tessera, so porting `spark-ernie55` onto Tessera is not justified.
- **EXLR8 / Trellis Sub-4-Bit Quantization (`exlr8`, `cuda-rocm-trellis`, `tools/hessians`):** Layer-streaming BF16 Hessian calibration + Trellis codebooks (`bit280`, `bit350-v3`, `k4`, `K1.5`/`K2.5`). Incompatible with `spark-ernie55`'s strict lossless criterion (`KL=0.00000`), but the primary reference if a separate lossy track is later opened to fit ERNIE 5.5 (`155 GiB`) onto 1x GB10 (`128 GiB`) or halve decode weight bandwidth.
- **Persistent Whole-Step Megakernel (`examples/recipes/glm53-whole`, `engine/rules/device-grid/src/whole.rs`):** Runs embedding through logits + in-kernel RoCE collectives in one persistent grid. In `spark-ernie55`, decode already uses FULL CUDA graphs + PDL chaining and is dominated by streaming `77.6 GiB`/rank weights over 217 GB/s LPDDR5X, so engineering cost outweighs expected gain.

## 3. Already Implemented or Rejected in `spark-ernie55` (No Action Needed)

- **`spark-attic` Display Carveout Reuse (`engine/gpu/gpukit/src/attic.rs`):** Already probed and rejected in `docs/rejected.md` (`#67`: only `114 MiB` free after setting UEFI Display Reserved Memory to `0.5 GB`).
- **FP8 Wire AllReduce (`--sum-wire fp8` in `arx_wire.cuh`):** Already rejected in `docs/rejected.md` (`#11`: 4K long-context needle residual cancellation error).
- **SM120 MXFP8 / INT4 MLA (`engine/rules/cuda-rocm-attention/src/attend/mla.cu`, `#1441`):** SM121 FP8 MMA attention was rejected in `docs/rejected.md` (`#47`: `dPPL=+1.64~2.42%` and loops), and KV cache remains lossless FP8.
- **Online Adaptive Speculative Length (`SpecLen` / `CostModel` in `engine/speculate/src/spec_len.rs`):** `spark-ernie55` already runs DSpark (`k=7`) + `TileLangConfidenceHead` + 7-step IRLS adaptive verification + CopyDrafter (`max_drafts=24`). Tessera does not implement Gumbel-coupled verification for `T > 0` (the shortlisted Pico v2 `DSGB10_GSAMPLE` item remains more directly relevant).
- **Stream Hold Gate (`engine/gpu/gpukit/src/gate.cu`, `tessera_hold`):** Hides host launch gaps without CUDA graphs; unneeded because `spark-ernie55` uses `32` FULL CUDA graphs for decode and already sustains `99.99%` GPU utilization during prefill.
