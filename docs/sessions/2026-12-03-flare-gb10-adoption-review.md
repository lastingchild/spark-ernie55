# 2026-12-03 FLARE `gb10` Adoption Review & Overnight Plan (`spark-ernie55`)

- **Date:** 2026-12-03 12:40 ~ 13:22 KST
- **Reviewed Sources:**
  - `local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE@gb10` (`ecc7fdb4`, core `881849d5`)
  - `NVIDIA/hyperflare-inference@main` (`helios/src/scheduler/rounds.rs`, `ignition/preparation/csf_checkpoint.py`)
  - `local-inference-lab/hyperflare-recipes@main` & open PR `#24` (`pr/ernie55-flash-preview@35977a7`)
  - `local-inference-lab/flashinfer` PR `#175` (`08bbee81`, SM120/121 MLA prefill async fence & register recycling) and PR `#191` (`ec6e08c9`, W4A8 inline 1-bit CSF staging & compact decode)
- **Runtime / Code Changes in This Session:** None (read-only audit + overnight execution plan authored).
- **Overnight Execution Plan:** [2026-12-03-overnight-flare-synthesis-plan.md](../plans/2026-12-03-overnight-flare-synthesis-plan.md)

## Summary of Findings vs `spark-ernie55` (`v0.4.2` `d84ef2898` / `150bd89cc`)

1. **Confirmed Lossless Decoding in FLARE `gb10`:**
   - `--vocabulary-parallel-sampling` uses Sun et al. Exact Block Verification (`vocabulary_sampling.py`).
   - `--mtp-adaptive-verification-alpha 1.0` scales scheduler prefix-budget allocation (`p.powf(alpha)` in `rounds.rs`), not rejection thresholds.
   - `--expert-scale-compression csf` (`row-base-offset1-u24-exceptions/1`) is bit-exact lossless; `--draft-head-quantization nvfp4` and `--markov-head-quantization fp8` touch only draft proposals while target verification preserves exact `p`.

2. **Already Adopted or Superseded in `spark-ernie55` (`v0.4.2`):**
   - Exact Block Verification + TP2 row-sharded control verification (`rejection_sample_method="block"` + `SPARK_ERNIE_SHARD_CTRL_VERIFY=1`), supporting `top_p=0.95` and `multimax` without FLARE's `top_p=1.0` restriction.
   - SP Peer-Half row-sharded prefill (`sp_prefill.py`), `0009-consumer-fences.patch`, MoE `evict_first`, row-banded `L2PF`, and 2-bank IRLS confidence gating.

3. **Shortlisted Tracks for Tonight's Run ([plan](../plans/2026-12-03-overnight-flare-synthesis-plan.md)):**
   - **Track 1 (Lossless 1-Bit CSF Expert Scales + Inline TileLang MoE Decode):** Fixes whole-expert `narrow` coarsening in `scale_codes.py:157` (`4,032 MiB/rank` raw UE8M0 -> `~618 MiB/rank` 1-bit CSF + sparse tile exceptions), reclaiming `~0.47-1.45 GiB/rank` for the `1M` KV pool (`+65K..+205K` tokens) and cutting scale `cp.async` traffic `2x-4x`.
   - **Track 2 (Lossless-Output DSpark Head Quantization):** Fits `markov_w2` (`36.84 MiB` 12-bit -> `13.82 MiB` NVFP4) inside GB10's `24 MiB` L2 at `C=2..8` (where Cauchy-Schwarz screening is off) and evaluates a dedicated `221.1 MiB` NVFP4 / `399.1 MiB` MXFP8 `draft_head` funded by Track 1's memory surplus while keeping `target.lm_head` untouched.
   - **Track 3 (Decode `fc1_latent_proj` & `mHC` Epilogue MXFP8 Fusion):** Eliminates `45` standalone `cast_mxfp8` launches/step after `fc1_latent_proj` (`moe.py:1192`) and `92` after `mhc_fused_post_pre` (`0` ULP diff).
   - **Track 4 (Time-Boxed HCA Prefill Double-Buffered `K_bf16` / Register-Budget Audit):** Evaluates 2-stage / warp-specialized KV staging on `_hca_bf16_1tok_1sync_kernel` within GB10's `99 KiB` SMEM ceiling.
