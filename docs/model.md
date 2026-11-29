# ERNIE-5.5-Flash-Preview Model Facts

Based on checkpoint measurements (2026-11-26). Upstream weights = `baidu/ERNIE-5.5-Flash-Preview` · upstream model code = `baidu/vLLM-ERNIE` `ba322a5` (`vllm-ernie` tree `vllm/models/ernie5_5/UPSTREAM_REV`).

## Layer Structure

- 43 layers = 1 dense (L0) + 42 MoE (L1~L42). hidden 4096 · vocab 201,216.
- Two attention types:
  - **HCA 37 layers** — same shape as DSV4 (compress 128 · q down 1024 → up 64×512 · single kv 512 · grouped O 8×1024 · attn_sink · compressor).
  - **MQA-DSA 6 layers** (7 · 14 · 21 · 28 · 35 · 42 · `compress_ratios` value -2) — DeepSeek V3.2 shape (kv_a 576 = 512 + rope 64 · kv_b 64×(192+256) · indexer 64 heads × 128 · top 2048) + per-head sink `softmax_offset` + flashindexer (head routing gate).
  - No DSV4 CSA (compress 4 + indexer) layers.
- mHC = same shape as DSV4 (different names only · `mapping_proj [4×4096, 24]` · bias 24 · three alphas).

## ERNIE-Specific Components

- Output gate `gate_proj` (O proj input width · sigmoid).
- **VHA** `vha_postmix_U/V` (64×16). Requires one extra all-reduce per layer under TP (DeepSeek 2 → ERNIE 3).
- **Latent MoE**: 4096 → 2048 (latent) → top 10 of 512 experts + 1 shared expert → `latent_norm` → 4096.
- Dual routers (`gate.weight` · `gate.weight_1` = Multi-Router) · sigmoid · 512 per-expert learned scales.
- Activation **SiTU** (beta 4 · linear 25). Not DeepSeek's clamped SwiGLU.
- **multimax** LM head (`multimax_ranges` · 4 `ts`). Non-monotonic at `x > 21.6` — bypassing the vocab greedy path produces wrong answers (history 11-27 quality gate bug 2).
- MTP and confidence head are present in the checkpoint (used by DSpark speculative decoding).

## Weight Format

- Experts = MXFP4 (I8 packed · E8M0 scale / 32) — same as DeepSeek V4.1 1017.
- Remaining weights = FP8 128×128 blocks · F32 `scale_inv`. All 50,464 scales across 60 sampled tensors are powers of 2 → **losslessly repacked** to 32×32 E8M0 (weight bytes unchanged). TileLang MXFP8 kernels consume this format.
- Resident weights per node: ~78 GiB (TP2).

## Parser & Template

Checkpoint files `encoding_ernie.py` · `decoding_ernie.py` · `tokenization_ernie.py` (remote code · `--trust-remote-code` required).
`reasoning_effort: none` is rejected by the model spec (same behavior as Baidu upstream).

## Why ds41f (DeepSeek V4.1) TileLang Kernels Do Not Fit As-Is

ds41f kernels are hardcoded for V4.1 — sqrtsoftplus-only router · MoE activation fused with SwiGLU (clamp) · sparse MLA HEAD_DIM 512 · 528-byte records · GEMM tile tables for hidden 5120.
ERNIE uses dual sigmoid routers · SiTU · latent MoE · 576-wide DSA + sink · hidden 4096, so the kernels are rewritten (see [kernel-map.md](kernel-map.md) for which kernel runs each block).
