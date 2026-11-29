# Kernel Map — Which Kernel Runs Each Block

Baseline = image `spark-ernie55:d34b4d570` + `vllm-ernie` `fe07a200c` (`overlay/VLLM_REV=fe07a200c`, 2026-11-29 20:30 KST, batch-invariant `M <= 64` verify + `DEAD_ROWS_TAU=0.15` + ERNIE 7-step IRLS warm prior / `refit=50`). Paths are relative to the `vllm-ernie` tree.
Legacy 8K 1-chunk prefill per-block timings = Wave 4b rank0 trace (`2,431 ms` baseline, 2026-11-28 · [plans/2026-11-28-post-3500-phase-plan.md](plans/2026-11-28-post-3500-phase-plan.md)).

2026-11-28: **Full b12x removal & HCA+VHA TileLang single-pass integration** — Completely stripped `b12x` from the image (`Dockerfile`, `scripts/build.sh`, deleted `scripts/b12x_situ.py`) and `ernie5_5/` paths; `tp2.sh` launches with `--moe-backend tilelang`. Pure production (`DEV_TREE=0 DEV_UNFREEZE=0`) 1-chunk 8K prefill reaches `3,617~3,655 tok/s` (4K `3,509~3,526 tok/s`).

| Block | Prefill | Decode | Files | 8K prefill ms |
|---|---|---|---|---:|
| Dense FP8 linear (43 layers) | DeepGEMM (`M > 64`, Peer-Half direct `send_slot` write `rs_direct_send`) · HCA `wo_a` = zero-copy `4× fp8_gemm_nt` + Rank 0 `hca_rs_sym` | TileLang MXFP8 (`M ≤ 64` · tiles within 99 KiB smem) · `wo_a` = TileLang grouped decode | `nvidia/attention.py` · `nvidia/sp_prefill.py` · `quant_config.py` · `linear.py` | 457.6 (legacy baseline) |
| MoE experts (42 layers · routed + shared) | **TileLang** (MXFP4 weights · SiTU · full `b12x` replacement) | Same (`M <= 64` batch-invariant) | `nvidia/moe.py` · `fused_moe/tilelang.py` · `deepseek_v4_1/tilelang/moe.py` · `fused_moe/runner/moe_runner.py` | 619.4 (legacy b12x baseline) |
| MoE router gate | cuBLAS BF16 (`M > 64`) | TileLang 12-bit `packed_bf16` (batch-invariant `M <= 64`) | `nvidia/moe.py` | — |
| HCA sparse MLA + QNorm/RoPE + VHA U^T (37 layers) | **Custom TileLang single-pass** `_hca_fused_vha_ut_kernel` + `_hca_kv_only_insert_kernel` + zero-copy VHA receive (`vha_zc`), FlashInfer SM120 fallback for non-standard shapes | FlashInfer SM120 (SM120 decode `cpb` pinned to `13` C128 / `1` SWA across buckets `1..64`) | `nvidia/hca_sm120.py` · `nvidia/attention.py` · `deepseek_v4/nvidia/flashinfer_sparse.py` | Fused & shortened in Stage 2D/2E |
| HCA compressor `fused_wkv_wgate` | BF16 (`M > 64`) | TileLang 12-bit `packed_bf16` (batch-invariant `M <= 64`) | `nvidia/attention.py` · `deepseek_v4/compressor.py` | — |
| DSA sparse MLA + BMM (`W_UK_T` / `W_UV`) (6 layers) | **Custom TileLang** single-pass (`fp8_ds_mla` 656B direct load · sink in online softmax) + cuBLAS BMM (`M > 64`) | TileLang split-KV (`M <= 64`) + `_bmm_small_m_invariant_kernel` (`BM=16,BN=64,BK=64` for `M <= 64`) | `nvidia/dsa_sm120.py` · `mla_attention.py` | 222.6 |
| DSA indexer | `mqa_logits` + hadacore + topk (`M > 64` `F.linear` + unsorted topk) | `_wk_proj_batch_invariant` (`SPLIT_K=8,BN=32,BK=64`) + sorted `merge_swa_topk` (`M <= 64`) | `nvidia/attention.py` · `nvidia/flashindexer.py` · `indexer_fused_topk.py` | ~46 |
| VHA | HCA prefill fused into `hca_sm120.py` + zero-copy receive (`ptr_as_cuda_tensor` + `.cv`), Triton in-place for DSA and fallback | Same | `nvidia/hca_sm120.py` · `nvidia/attention.py` | Shortened in Stage 2D/2E |
| mHC | TileLang `mhc_post_project_prefill` (`>= 256`, L2-tiled 384 at `> 512`) · TF32 `hc_prenorm` + `pre_big_fuse` (`> 64`) | TileLang fused post+prenorm (`_FUSED_POST_PRE_MAX_TOKENS=64`, FP32 `n_splits=8`) | `mhc.py` · `kernels/mhc/tilelang_kernels.py` · `nvidia/mhc_prefill.py` | 191.7 |
| LM head | — | 12-bit `packed_bf16` vocab-parallel (with multimax guard) | `nvidia/model.py` | — |
| DSpark speculative decoding | — | TileLang FP8 · screening Markov head · `TileLangConfidenceHead(steps=7)` · CopyDrafter(`max_drafts=16`) · adaptive verification (`DEAD_ROWS_TAU=0.15` + ERNIE 7-step IRLS prior `slope=0.60`, `refit=50`) | `nvidia/dspark.py` · `speculative.py` · `spec_decode/adaptive_verification.py` · `acceptance_estimator.py` | — |
| TP2 communication | sparknet oneshot (≤ 64 MiB) · PyNCCL `reduce_scatter_pair` · 0-SM `SpAsyncRoceChannel` (72 MiB 2-slot pinned memory) | sparknet oneshot | `nvidia/sp_prefill.py` | RDMA wait 86.3 |
| KV cache | fp8 · grouped byte packing | | `kv_cache_utils.py` | — |

## Measured Hardware Specs (GB10 · per rank)

- SM 48 · L2 24 MiB · shared memory 100 KiB per SM (99 KiB per block) · 64K registers per SM · ~123 GiB GPU-visible memory · max clock 3,003 MHz.
- LPDDR5X rated 273 GB/s · measured copy 216.6 GB/s · FP8 DeepGEMM 145~165 TFLOP/s · BF16 cuBLAS 66.8 TFLOP/s · NVFP4 289.1 TFLOP/s · CX7 200G RoCE practical ~20 GB/s.
- GPU, CX7 RDMA, and CPU share the same memory bus — overlapping compute and communication slows both down ([rejected.md](rejected.md)).
