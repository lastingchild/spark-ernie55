# 2026-11-29 Deferred Plan: `M > 64` Large-Tile Block-32 MXFP8 Invariance & Mixed-Step Isolation

- **Date**: 2026-11-29 (KST)
- **Status**: **Deferred** (stored as future tuning candidate; queued behind decode acceptance tuning)
- **Cluster Target**: `spark-head` + `spark-worker` (`2x NVIDIA DGX Spark GB10`, `sm_121a`, `TP=2`)
- **Baseline Reference**: `vllm-ernie` `5aa73fa55` (`T1`-`T6` batch-invariant verification for `M <= 64` + `DEAD_ROWS_TAU=0.15` default)

## 1. Empirical Problem Statement (From 2026-11-29 Probes)

While `M <= 64` is 100% bit-invariant (`0.000000` logprob diff across `C=1..4` and `DEAD_ROWS_TAU in {0, 0.15, 0.25}`), live HTTP sweeps across `total_M = 9..2048` (`probe_m_gt64_coalesced.py`, `0` prefix cache hits) established two remaining divergence classes when `M > 64`:

1. **Discrete Kernel & Tiling Staircase (`total_M = 65..2048`)**:
   - `9..64`: `-2.624687` (`0.000000` invariant plateau)
   - `64 -> 65` (`65..80`: `-2.688153`, `dlp=0.086118`): Dense FP8 (`quant_config.py:180` TileLang MXFP8 block-32 -> DeepGEMM block-128), `wo_a`, VHA (`BF16 -> FP8 RoCE`), HCA/DSA prefill kernels, `T1`/`T2`/`T3`/`T5` (`cuBLAS`/unsorted topk), `T6` mHC (`> 64` TF32 GEMM).
   - `80 -> 96` (`96..128`: `-2.582405`, `dlp=0.141452`) & `128 -> 129` (`129..160`: `-2.747956`, `dlp=0.327291`): cuBLAS / DeepGEMM `fp8_gemm_nt` M-tile switching (`hc_prenorm_gemm` `128` threshold at `tilelang_kernels.py:1134`).
   - `255 -> 256` (`-2.686125`): `mhc.py:604` BF16x2 `mhc_post_project_prefill`.
   - `256 -> 257` (`257..384`: `-2.581962`): `sp_prefill.py:850` `SP_MIN_TOKENS=256` enables Sequence-Parallel prefill (splitting linear `M` to `ceil(M/2)` and switching HCA to `hca_sm120`).
   - `384 -> 511..512` (`-2.716167`) -> `513..640` (`-2.575201`): SP `local_rows >= 256`, `a2_eligible` (`s0, s1 >= 256`), and `mhc.py:470` (`> 512` L2-tiled `384` mHC).
   - `820..1025` (`-2.650094`): `MoeExpertsV41Plan` `M*10 >= 8192` (`decode_block_M=16 -> block_M=32`) + SP DeepGEMM tiles.
   - `1536` (`-2.771899`) -> `1640..2048` (`-2.788844`): `local_rows=768` tiling and `M*10 >= 16384` (`block_M=32 -> prefill_block_M=96`).
2. **Mixed Prefill + Decode Interference (`Sweep C-prose`)**:
   - Ongoing `C=1` decode (`ko_short_1`, `pt=42`, `max_tokens=160`) stayed `exact=True (160/160), max_dlp=0.000000` when co-scheduled with `prefill_pt=24` (`M_mix <= 64`).
   - Concurrent `prefill_pt=80` or `512` (`M_mix > 64`) pushed the active decode request into the `> 64` prefill kernels for that step, causing `first_lp=14/160`, **`first_tok=24/160`**, and `max_dlp=23.247386` / `12.370769`.

## 2. Candidate Track 1 — Large-Tile Block-32 MXFP8 GEMM for `M > 64`

- **Goal**: Eliminate the quantization-scale and K-reduction-order boundary between `M <= 64` (block-32 MXFP8) and `M > 64` (block-128 UE8M0 DeepGEMM) without regressing prefill throughput.
- **Approach**:
  1. Author dedicated large-tile TileLang block-32 MXFP8 GEMM kernels (`BM in {64, 128}`, `BN in {128, 256}`, `BK in {128, 256}` matching the K-reduction order of `M <= 64` decode kernels) covering ERNIE dense shapes `(1536, 4096)`, `(2048, 4096)`, `(4096, 4096)`, `(8192, 1024)`, `(16384, 1024)`, `(4096, 7168)`, `(4096, 8192)`, `(14336, 4096)`, and grouped `wo_a`.
  2. Benchmark standalone TFLOP/s against DeepGEMM (~`145–165 TFLOP/s` at `M=4096`, `167.9–182.1 TFLOP/s` at `M=4199` for `K >= 2048`) to verify minimal prefill speed loss.
  3. Extend fixed-reduction kernels or unified paths across remaining `M > 64` transitions if full cross-`M` determinism is needed: `W_UK_T`/`W_UV` BMM, `wk_weights_proj`, `Compressor`/`MoE router` (`packed_bf16` large-M tiles or fixed split-K Triton), sorted `merge_swa_topk`, VHA precision matching, and mHC/SP threshold reconciliation.

## 3. Candidate Track 2 — Scheduler Mixed-Step Decode Isolation

- **Goal**: Preserve `M <= 64` `0.000000` decode determinism under concurrent prefill traffic with zero kernel changes.
- **Approach**: In the vLLM scheduler, optionally avoid packing `> 64`-token prefill chunks into batches containing active decode requests (or cap mixed-step total tokens to `<= 64`), keeping pure prefill (`M > 64`) and pure decode (`M <= 64`) on their optimal kernels.

## 4. Verification Criteria (When Re-Activated)

- Standalone GEMM parity: `max_abs_diff = 0.00e+00` between `M=1..64` and `M=65..4096`, plus `< 5%` end-to-end 8K/16K prefill delta vs DeepGEMM baseline.
- Live cluster: `probe_m_gt64_coalesced.py` (`total_M = 9..2048`) `0.000000` cross-`M`, `Sweep B-prose` `4/4 exact`, `Sweep C-prose` `max_dlp = 0.000000`.
