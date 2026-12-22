# Wave 2 — SM121 Zero-Spill DSpark MXFP4 Markov Fusion, Decode MXFP8 Cast Suite & Eager SP-Prefill Acceleration

- **Base Commit**: Wave 0 + Wave 1 (`35f0c36` on `3f71d55`)
- **Target**: `baidu/ERNIE-5.5-Flash-Preview` (`TP=2`) on 2x NVIDIA DGX Spark (`GB10`, `SM121a`, `CUDA 13.5`)
- **Lossless Contract (`PROFILE=lossless`)**: `0-ULP` bit-exact arithmetic across every new SM121 kernel, `10/10 exact` `v0.4.6` greedy rollout parity, `verify_c4_m64` `0.000000 max_dlp`, `KL(p50/p95/max) = 0.00000`, `STACK = 0, LOCAL = 0` (`0 B` register spills).

## Summary of Wave 2 Changes

1. **Wave 2.0 — Restore `SPARK_ERNIE_PACK_MOE_GATE=1` Default (`overlay/vllm/models/ernie5_5/nvidia/moe.py`, `scripts/tp2.sh`)**:
   - Restores lossless 12-bit `packed_bf16` serving across all `45` MoE router gates (`42` target + `3` DSpark) for `M <= 64`, investing `285 MiB/node` (`2.7%` of Wave 1's `~10.4 GiB/node` freed UMA headroom) to save `-90 MiB/step` (`-0.42 ms/step` at `216.6 GB/s` GB10 copy bandwidth) AND preserve `10/10 exact` `v0.4.6` greedy trajectory parity (per `docs/rejected.md` `2026-11-30`).
   - Retains `SPARK_ERNIE_PACK_MOE_GATE=0` as an explicit opt-out.

2. **Wave 2A — Zero-Spill SM121 Native `mxfp4_markov_greedy_pairs` for DSpark Sequential Markov Sampling (`csrc/ernie55_sm121_ops.cu`, `dspark.py`, `dspark/speculator.py`, `ytree.py`)**:
   - Previously, default `SPARK_ERNIE_MARKOV_HEAD_QUANT=mxfp4` (`markov_w2` `[100608, 256]` MXFP4 = `13.05 MiB/shard`) forced `fuses_markov_greedy = False`, executing 4 kernel launches per sequential Markov step (`7` steps = `28` launches/decode step across both `T=0` and `T=1.0` `C=1..8`), padding `B=1..8` rows to `block_M=64` TMA MMA tiles and materializing `[B, 100608]` BF16 `bias` (`2.8-22.5 MiB/step` write + read) that polluted GB10's `48 MiB` L2 cache.
   - `torch.ops.ernie55_sm121.mxfp4_markov_greedy_pairs` fuses `markov_embed` block-32 MXFP8 quantization (`1,056 B` shared memory), coalesced 8-lane/row (`128 B` cache-line) `MXFP8 x MXFP4` dot product with branchless integer E2M1 nibble decoding, and inline BF16 `base_logits + bias` top-1/top-2 reduction (`first_argmax_keep` NaN/tie-break total order) in 2 zero-alloc CUDA-Graph-captured launches per step (`0` intermediate `bias` writes/reads), keeping `13.05 MiB` `markov_w2` L2-resident across steps `1..6` and accelerating `C=1` `_compute_c1_alt_continuations` (`ALT_CONT=1`).

3. **Wave 2B — Zero-Spill SM121 Decode & Prefill Fused MXFP8 Cast Suite (`177` Launches/Decode Step Upgraded in `attention.py` & `moe.py`)**:
   - `inv_rope_mxfp8_cast` (`40` HCA layers/step): 1-pass `128`-thread (`4` elems/thread, `0 B` shared memory) `head_dim=512 (nope=448, rope=64)` inverse RoPE + block-32 UE8M0 MXFP8 cast, plus explicit zeroing of padded tail `xsf` rows (`num_tokens .. block_M - 1`) for `mxfp8_gemm_decode(..., padded_rows=True)`.
   - `gated_mxfp8_cast` (`46` layers/step): full-warp converged `128`-col/warp (`512` cols/CTA) `(z * bf16(sigmoid(gate))) -> MXFP8` cast.
   - `situ_mxfp8_cast` (`46` layers/step): full-warp converged `SituAndMul(gate_up) -> MXFP8` cast + zero-allocation `gu_2d.view(-1)[: m * inter].view(m, inter)` alias replacing the per-layer `[M, INTER]` throwaway `torch.empty` stub in `moe.py`.
   - `rmsnorm_mxfp8_cast` (`45` MoE layers/step): single-read register-resident `16B`-vectorized `RMSNorm -> MXFP8` cast (`H in {1024, 2048, 4096}`).

4. **Wave 2C — Zero-Spill SM121 Eager SP-Prefill & Zero-SM RoCE Staging Suite (`sp_prefill.py`, `model.py`, `Dockerfile`)**:
   - `vocab_embed_masked_bf16`: collapses 8 eager PyTorch kernels + `415 MiB` DRAM traffic in `ErnieSPRows.embed_local` into 1 `16B`-vectorized launch (`138 MiB` write-only at `16,896` tokens).
   - `rmsnorm_fp8_quant_deepgemm`: single-read register-resident `RMSNorm -> 1x128 UE8M0 FP8` TMA col-major quantizer (`H in {512, 1024, 2048, 4096}`, cutting DRAM reads of `x` in half vs 2-pass Triton).
   - `situ_mul_fp8_quant_deepgemm`: 4-warp/`512`-col parallel `SituAndMul -> 1x128 UE8M0 FP8` TMA col-major quantizer (`86` launches per `16,896`-token SP prefill chunk).
   - `mhc_post_mean_bf16`: `16B`-vectorized 4-stream mHC post-mix + stream mean (`3` DSpark aux layers/chunk).
   - `roce_stage_v4`, `roce_copy_sys_to_gpu_v4`, `roce_add_sys_bf16_v4`: native PTX `v4.u32` / `ld.relaxed.sys.global.v4.u32` / `add.rn.bf16x2` C++ ops eliminating Python `@triton.jit` dispatch overhead across `~150+` async RoCE transfers per prefill chunk.
