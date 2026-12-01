# 2026-12-01 Pico v2 spark-max Adoption Review for spark-ernie55

- **Date:** 2026-12-01 07:57~08:14 KST
- **Baseline:** `spark-ernie55:76fa03d16` (`v0.4.1`, TP2 2x GB10, 1M default, lossless quality gate `KL=0.00000`, `10/10 exact`)
- **Reviewed Repo:** `bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark` (Waves 1-7C, 24 commits on `Picom-code/pico-dgx-ds4@922dddb1`)
- **Code Changes:** None (review only)

## 1. Lossless Adoption Candidates (`KL=0.00000`, `10/10 exact` compatible)

**Follow-up Decision (2026-12-01 08:14 KST):** Item 1 is deprioritized for TP2 (`max_num_seqs=8`); items **2, 3, and 4** are shortlisted to test later.

1. **DSpark Drafter MXFP4 Weight Quantization (`DSGB10_DRAFT_FP4=1`, commits #17/#21) [Deprioritized for TP2]:**
   - Quantizes only draft-side shared expert and dense linear layers (`wo_a`/`wo_b`) at startup while keeping target model weights untouched (`KL=0.00000` output-lossless).
   - `spark-max` itself only enables `DSGB10_DRAFT_FP4=1` (shared expert + 60-user compute-bound `draft_batch_wide`), leaving 1-user `wq_b`/`wo_a`/`wo_b`/`main_proj` unquantized to avoid acceptance-length risk.
   - For ERNIE 5.5 on TP2 (`max_num_seqs=8`), draft routed MoE experts are already MXFP4, and the remaining FP8 dense weights across the 3 draft layers total only ~200-270 MB/rank. Halving them saves ~115 MB/step (`~0.5 ms/step` at 217 GB/s, `< 1%` of a 55-60 ms step), while even a `~1%` acceptance-length drop would erase the gain.

2. **`T > 0` Gumbel-Coupled Speculative Verification (`DSGB10_GSAMPLE=1`, `GCOUPLE=0.8`) [Shortlisted]:**
   - Couples draft and target sampling distributions via Gumbel-max at nonzero temperatures, preserving exact target marginal sampling probabilities while lifting sampled acceptance (`+5-8%` reported in Pico v2).
   - Useful for narrowing ERNIE's decode throughput gap between `T=0` and `T=1.0` (`prose` `45.4 tok/s` in `v0.4.1`) without breaking output equivalence.

3. **Multi-Batch (`C=4..8`) Conditional `L2PF` Skip + Markov / LM Head Single-Read Audit (Waves 7A/7B) [Shortlisted]:**
   - `spark-max` Wave 7B gained `-4.1 ms/step` (bit-exact) by skipping decode-only L2 prefetch (`l2pf`) on wide batches (`R > 16`) and `-1.9 ms/step` via single-read `markov_wide_kernel` (plus single-read coded LM head).
   - Audit whether `spark-ernie55`'s `L2PF 15/12/12` evicts useful L2 lines at `C=4..8` and whether `markov_w2` / LM head (`packed_bf16`) performs redundant weight reads across batch rows.

4. **Lightweight Confidence Head / Gate Recalibration (`training/train_cfmlp.py`) [Shortlisted]:**
   - Recalibrates the confidence gate using observed production acceptance logs (Korean, accounting, code, long context), improving BCE (`0.592 -> 0.371` in `spark-max`) without altering target verification (`100%` lossless).
   - Can refine dead-row pruning beyond the current 7-step IRLS warm prior (`slope=0.60`, `refit=50`).

- **Future TP4 Note:** ConnectX-7 hardware ASIC hairpin (`networking/cx7_tx_tag.c` + `tc flower skip_sw`) is not applicable to the current TP2 direct-cabled 1-hop setup, but is directly reusable if scaling ERNIE to a 4-node switchless ring.

## 2. Already Implemented in `spark-ernie55` (No Action Needed)

- **Adaptive sparse attention splits (`WIDE_ATTN_SPLITS=1`):** Already solved in `v0.4.1` (`2026-11-30-sm120-sparse-mla-num-splits-eff.md`) via FlashInfer SM120 `num_splits_eff=6` + FMA parity patches (`KL=0.00000`).
- **CopyDrafter & NVMe KV offload:** Already implemented (`max_drafts=24`, `O_DIRECT` + `ARC`, `128 GiB`/node).
- **Compact CUDA graphs & UMA memory reclamation:** Already completed in `v0.4.0` (`86 -> 32` FULL graphs, `~7.5+ GiB`/node reclaimed, `3.45M` KV tokens at `1M + GPU_MEM_UTIL=0.90`).
- **Startup cache/defrag & fast load:** Already using `DEFRAG_BEFORE_START=1` and `--load-format direct`.

## 3. Already Tested and Rejected in `docs/rejected.md` (Do Not Repeat)

- **W4A4 MXFP4 MoE prefill (`PF_MOE_FP4`):** Rejected 2026-11-27 (`#16`: `ko_long_1` loop, 4K/8K needle digit corruption).
- **FP8/NVFP4 attention QK (`PF_ATTN32=3`):** Rejected 2026-11-29 (`#47`: SM121 FP8 MMA caused `dPPL=+1.64~2.42%` and loops).
- **MoE atomic scatter-add (`PF_MOE_AT`):** Rejected 2026-11-29 (`#49`: `86 MB > 24 MiB L2` DRAM write amplification, `+104.5 ms` regression).
- **2-stream compute + RDMA overlap (`PF_SH` overlap):** Rejected 2026-11-27 (`#12`: GB10 shared LPDDR5X bus contention caused net slowdown).
- **Lossy decode/speculative shortcuts (`MOE_PRUNE`, `OEA`, `RELAX_P`, `DEC_FP4`):** Incompatible with `spark-ernie55`'s lossless verification criteria (`KL=0.00000`, `10/10 exact`).
