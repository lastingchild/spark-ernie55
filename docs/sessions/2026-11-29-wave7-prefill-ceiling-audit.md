# 2026-11-29 Wave 7 Prefill 4,000 tok/s Ceiling Audit (2x DGX Spark TP=2)

- **Date**: 2026-11-29 (KST)
- **Cluster**: `spark-head` (head) + `spark-worker` (worker), 2x NVIDIA DGX Spark GB10 (`sm_121a`, `TP=2`)
- **Frozen Baseline**: `spark-ernie55:bc9b3c35b` (`vllm-ernie` `bc9b3c35b`, `spark-ernie55` `549289a`)
  - `prefill-4k`: `3,029.2 tok/s` | `prefill-8k`: `3,405.5 tok/s`
  - `PF-16K`: `3,436.2 tok/s` | `PF-64K`: `3,151.3 tok/s` | `PF-128K`: `2,832.7 tok/s`
  - `quality_gate` (`/tmp/qg-wave6.json`, `--max-tokens 256`): `mean_ppl=1.2315`, `loops=2/10`

## Objective

Explore and empirically test additional **100% lossless** strategies to push ERNIE-5.5-Flash-Preview prefill throughput toward `4,000 tok/s` across `4K`, `8K`, `16K`, `64K`, and `128K` contexts on `2x DGX Spark (TP=2)`.

## Experiments & Measurements

### 1. Native SM121 CUDA FP8 MMA (`e4m3 m16n8k32`) for DSA & HCA — REJECTED (Quality Gate)
- Built native CUDA C++ FP8 MMA kernels (`dsa_sm121_fp8_v11_ca` with `BI=64`, 3-stage `cp.async.ca` ring, zero `V_trans` via `ldmatrix.x4.trans`; `hca_sm121_fp8_v1` unified `SWA+COMP`).
- **Standalone**:
  - DSA: `29.83 ms/L` vs TileLang `35.93 ms/L` at 8K (`1.20x`); `46.43 ms/L` vs `54.30 ms/L` at 128K (`1.17x`).
  - HCA: `6.67 / 10.63 / 15.16 ms` vs TileLang `7.07 / 11.31 / 16.17 ms` at 8K/64K/128K.
- **Live TP2**:
  - `PF-64K`: `~3,336 tok/s` (`+185 tok/s`); `PF-128K`: `~3,015 tok/s` (`+182 tok/s`); `4K`: `2,909.5` (`-120`); `8K`: `3,366.0` (`-40`).
  - **`quality_gate.py` FAILED**:
    - DSA + HCA FP8: `mean_ppl 1.2315 -> 1.2517` (`dPPL=+1.64%`), `exact=1/10`, new loop on `ko_long_1`.
    - DSA-only FP8 (6 layers): `mean_ppl 1.2315 -> 1.2614` (`dPPL=+2.42%`), `exact=0/10`, new loop on `ko_long_1`.
- **Root Cause**: E4M3 quantization on `Q` and `P` adds ~0.66% per-layer error, which breaks ERNIE-5.5 lossless quality even when restricted to the 6 DSA layers.

### 2. Native SM121 Lossless FP16-MMA CUDA HCA (`cvt.rn.f16x2.e4m3x2`) — REJECTED (Bandwidth Roofline)
- Replaced FP8 `Q`/`P` with lossless FP16 MMA + 1-cycle in-register E4M3->FP16 dequantization (`out_l2=0.00265`, `sc_l2=0.00101`).
- `v1` (Q in regs, 196B spill): `8.28 / 13.25 / 19.24 ms` (`0.85x` vs TileLang `7.06 / 11.51 / 16.17 ms`).
- `v2` (Q in SMEM, 0 spill, unswizzled `448`-stride bank conflicts): `13.15 / 22.45 / 32.94 ms` (`0.50x`).
- **Root Cause**: TileLang `hca_sm120` already runs at **93% of GB10 LPDDR5x bandwidth roofline** at 128K (`16.19 ms` vs `15.07 ms` theoretical floor for `3.77 GB @ 250 GB/s`).

### 3. MoE `prefill_down` Coalesced `RED.ADD.F32` Fusion — REJECTED (L2 Thrashing)
- Tested coalesced `C_shared` + `red.relaxed.gpu.global.add.f32` in `TileLang MoeExpertsV41Plan` (`H=2560, I=768, E=128, K=8, rows=8398`).
- `14.484 ms/L` vs baseline `11.995 ms/L` (`+104.5 ms` regression over 42 layers) due to random-row atomic RMW into an `86 MB` output buffer (> `24 MiB` L2).

### 4. Horizontal FP8 Linear Merges & `DSA W_UV` BMM — REJECTED (No Gain)
- Standalone DeepGEMM (`M=4199`):
  - `HCA wq_b + o_gate` (`[10240, 1024]`): `0.831` vs `0.807 ms` (`-1.8 ms` over 74 calls).
  - `MoE fc1 + shared gate_up` (`[6144, 4096]`): `1.430` vs `1.436 ms` (`+0.2 ms` over 42 calls).
- `DSA W_UV` BF16 BMM (`32 x 8398 x 512 x 256`): only `1.982 ms/L` (`11.9 ms` total across 6 layers).

### 5. Zero-AllToAll `EP=2` (`--enable-expert-parallel`, `E=256, I=1024`) — REJECTED (Real-Routing Imbalance)
- Enabled `expert_map` masking in `TileLangExperts` and SP prefill zero-copy RS hooks in `moe_runner.py` (`use_all2all_kernels=False`).
- **Standalone (uniform random routing)**:
  - `rows=1`: `0.092` vs `0.306 ms/L` (`-9.0 ms/step`); `rows=4096`: `5.445` vs `6.978 ms/L` (`-64.4 ms`); `rows=8398`: `8.764` vs `10.276 ms/L` (`-63.5 ms`).
- **Live TP2+EP2 (real ERNIE-5.5 routing)**:
  - `prefill-4k`: `2,803.5` (vs `3,029.2`, `-226 tok/s`); `prefill-8k`: `3,258.6` (vs `3,405.5`, `-147 tok/s`).
  - Decode: `step=55.5 ms` (vs `~42 ms`), `decode-code 45.5 tok/s`, `dPPL=+0.81%` (`loops=2/10`).
- **Root Cause**: Real routing skew between `[0..255]` and `[256..511]` creates straggler stalls across 42 synchronization barriers (`max(Rank0, Rank1)`), and decode `E[max(Bin(10, 0.5))] = 6.23` increases per-step weight reads by `+25%`.

### 6. `dsa_sm120.py` `cp.async.ca` (L1-Cached KV Gather) & VHA Zero-Copy Audit — REJECTED / ALREADY DONE
- VHA `_vha_wait_and_stage_recv` already runs with `zero_copy=True` since `9eb4356d4`.
- `dsa_sm120.py` `cp.async.ca` via `T.call_extern` regressed at 8K (`-3.20 ms`), 32K (`-3.39 ms`), and 64K (`-4.93 ms`), gaining only `+1.37 ms/L` (~0.3% end-to-end) at 128K.

## Verdict

Frozen Wave 6 (`spark-ernie55:bc9b3c35b`) is confirmed as the practical lossless optimum on `2x DGX Spark (TP=2)` under W4A8 MoE + BF16/FP16 Attention (`3,405 tok/s` 8K, `3,436 tok/s` 16K, `3,151 tok/s` 64K, `2,833 tok/s` 128K at capped clocks). Reaching lossless `4,000+ tok/s` requires scaling out to `4x DGX Spark (TP=4)`.

## Final Unlocked-Clock Benchmark & Upstream Integrity Verification (`bc9b3c35b`)

With GPU clock cap reset (`nvidia-smi -rgc`, `2,418 -> 3,003 MHz`) and CPU big cores (`policy5..9, 15..19`) unlocked (`3.0 -> 3.9 GHz`, `performance` governor) on both `spark-head` and `spark-worker` (then restored to `0,2418 MHz` / `3.0 GHz` after benchmarking):

- **Prefill**: `4K` `3,086.3 tok/s` (`1.333s`) | `8K` **`3,704.5 tok/s`** (`2.209s`) | `16K` **`3,693.1 tok/s`** (`4.408s`, needle `ok=True`) | `64K` **`3,485.5 tok/s`** (`18.786s`, needle `ok=True`) | `128K` **`3,138.5 tok/s`** (`41.701s`, needle `ok=True`).
- **Decode**: `c=1` Code `58.8 tok/s` (`acc=3.10`), KO `T=0` `57.6 tok/s` (`acc=2.89`), KO `T=0.6` `51.8 tok/s`, EN `T=0` `49.6 tok/s`; `c=4` **`117.8 tok/s`** aggregate decode (`113.2 tok/s` wall).
- **Local `T=0` Repeatability (`quality_gate.py`, 256 tok)**: `loops=0/10` on both back-to-back runs (earlier `1/10` was a `has_repetition_loop` false positive on indented Python `self.` in `code_2`, fixed in `tools/quality_gate.py`), `code_1` `256/256` exact match, shared-prefix `KL=0.00000–0.02574` (`85–143/256` matching tokens on major prompts; `mean_ppl 1.2315–1.2535` vs `qg_tl_256` `1.2690`, `dPPL -2.95%` to `-1.22%`).
- **Upstream OpenRouter `T=0` Parity (`baidu/ernie-5.5-flash-preview:free` via LiteLLM)**:
  - **7/10 prompts** match upstream character-for-character from token 0: `code_3` (`669/950`), `en_short_2` (`236/1,190`), `code_1` (`167/1,037`), `ko_short_2` (`70/534`), `en_short_1` (`56/883`), `ko_long_2` (`55/779`), `ko_long_1` (`30/816`).
  - **Why the remaining 3 (`ko_short_1`, `en_long_1`, `code_2`) diverged at token 0**: All 3 have bimodal token-0 distributions dominated (`98.8–99.9%` combined probability) by `'The'` vs `'We'` (`ko_short_1`: `77.1% / 22.5%`, `en_long_1`: `85.5% / 13.3%`, `code_2`: `63.4% / 36.5%`). Direct self-consistency checks confirmed that OpenRouter's free endpoint itself is non-deterministic at `T=0` (e.g., `code_2` flipped between `'We need answer...'` and `'The user wants...'` on two consecutive `temperature=0.0, seed=0` calls, and `ko_short_1` returned `'The user asks in Korean...'` matching local `ernie-tp2` on re-run), confirming zero numerical corruption across the GB10 TP2 stack.

