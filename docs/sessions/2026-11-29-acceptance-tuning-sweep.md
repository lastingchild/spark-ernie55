# 2026-11-29 DSpark Acceptance & Dead-Rows Tuning Sweep (Lossless on `5aa73fa55`)

- **Date**: 2026-11-29 (KST)
- **Cluster**: `spark-head` + `spark-worker` (`2x NVIDIA DGX Spark GB10`, `sm_121a`, `TP=2`)
- **Base Commit (`vllm-ernie`)**: `5aa73fa55` (`T1`-`T6` batch-invariant verify for `M <= 64` + `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.15` default, deployed via `DEV_TREE=1` on `spark-ernie55:d34b4d570`)
- **Clock Regimes**:
  - **Phase 1 initial (`K7/K6/K5-NOADAPT`, `TAU-001`, `TAU-004`, `RC-004-TAU-015`)**: measured before clock unlock under capped `GPU 0,2000 MHz / CPU 3.0 GHz`.
  - **All main tuning comparisons (`*-UNL`)**: measured after unlocking clocks (`nvidia-smi -rgc` -> `3,003 MHz` GPU, full `cpuinfo_max_freq` -> `3.9 GHz` big cores / `2.808 GHz` little cores, `performance` governor) on both `spark-head` and `spark-worker`.
- **Saved Empirical Archive**: `/home/kt/repos/silver-brick/.claude/work/20261129-ernie-audit/acceptance_tuning_results.json`

## 1. Key Code Findings

1. **`effective_dead_rows_tau` clamping (`adaptive_verification.py:488-490`)**:
   - At default `adaptive_verification_row_cost=0.02` (`single_req_scale=2.5`), `effective_dead_rows_tau` clamps `DEAD_ROWS_TAU` to `min(tau, 2 * eff_rc / (1 + 3 * eff_rc))`, which caps `C=1` at **`0.08696`** and `C=4` at **`0.04444`**.
   - At `C=1` with `tau > 0` (`adaptive_verification.py:565-576`), the host admits all `k=7` drafts (`draft_budget=7`) and relies on device `DeadRows` pruning against `effective_tau`.
2. **Online IRLS Convergence on ERNIE 5.5 (`acceptance_estimator.py`)**:
   - The repository default warm prior in `acceptance_estimator.py:50-57` comes from DeepSeek 5-step DSpark (`slope=0.67`, `intercepts=[-1.41, -1.79, -2.25, -2.25, -2.23]`, with `-2.23` broadcast to steps 5 and 6).
   - Logging ERNIE 5.5 live IRLS refits (`REFIT_INTERVAL=50`) showed significantly higher conditional survival at steps 1..6:
     - During `C=1` (`Refits #1-#7`): `slope = 0.7156-0.8096`, `intercepts (#7) = [-1.4035, -1.1777, -1.5268, -1.5838, -1.9495, -1.8832, -1.9275]`.
     - Across mixed `C=1` + `C=4` (`Refits #12-#16`): `slope = 0.5780-0.6189`, `intercepts (#16) = [-1.6934, -1.3923, -1.4962, -1.2430, -1.5460, -1.6745, -1.3456]`.

## 2. Phase 1 Preliminary Sweep (Capped `GPU 0,2000 MHz / CPU 3.0 GHz`)

| Candidate | `C=1 code` | `C=1 ko T=0` | `C=1 ko T=0.6` | `C=1 en T=0` | `C=1` Avg | `C=4 code` | `C=4 prose T=0` | `C=4 prose T=1.0` | `C=4` Avg | `prefill-4k / 8k` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `5aa73fa55` default (`tau=0.15` clamped) | 65.7 | **59.0** | **55.8** | **51.2** | **57.93** | 160.8 | **117.4** | 110.6 | **129.60** | 2863.6 / 3377.5 |
| `K7-NOADAPT` (`k=7, adaptive=false`) | 62.0 | 54.3 | 54.3 | 47.2 | 54.45 | 145.3 | 90.8 | 89.8 | 108.63 | 2807.8 / 3203.4 |
| `K6-NOADAPT` (`k=6, adaptive=false`) | 65.1 | 55.6 | 50.8 | 48.2 | 54.93 | 149.7 | 99.0 | 95.2 | 114.63 | 2802.9 / 3211.1 |
| `K5-NOADAPT` (`k=5, adaptive=false`) | **67.2** | 56.4 | 54.5 | 48.0 | 56.53 | 160.8 | 102.0 | 98.1 | 120.30 | 2866.6 / 3228.2 |
| `TAU-001` (`tau=0.001`) | 62.9 | 54.4 | 55.9 | 49.3 | 55.63 | 156.4 | 112.3 | 112.0 | 126.90 | 2862.2 / 3330.5 |
| `TAU-004` (`tau=0.04`) | 65.8 | 57.8 | 55.7 | 50.9 | 57.55 | 154.2 | 115.3 | **113.6** | 127.70 | 2869.3 / 3356.5 |
| `RC-004-TAU-015` (`row_cost=0.04, tau=0.15`) | 64.4 | 58.8 | 54.7 | 49.9 | 56.95 | **161.3** | 111.4 | 110.0 | 127.57 | 2891.9 / 3370.3 |

Non-adaptive (`K5`/`K6`/`K7`) loses heavily on `C=4` (`108.6-120.3` vs `129.60 tok/s`) and trails adaptive `tau=0.15` on `C=1` because unpruned dead drafts trigger extra routed MoE reads. `TAU-001` similarly suffers `+4..7 ms/step` overhead (`C=1` avg `55.63`).

## 3. Main Sweep Under Unlocked Clocks (`GPU 3,003 MHz / CPU 3.9 GHz`)

| Candidate | `C=1 code` (`acc / ms`) | `C=1 ko T=0` (`acc / ms`) | `C=1 ko T=0.6` (`acc / ms`) | `C=1 en T=0` (`acc / ms`) | `C=1` Avg | `C=4 code` (`acc / ms`) | `C=4 prose T=0` (`acc / ms`) | `C=4 prose T=1.0` (`acc / ms`) | `C=4` Avg | `prefill-4k / 8k` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `BASE-5aa73fa55-UNL` Run 1 | 67.1 (`3.64 / 54.3`) | 58.1 (`2.94 / 50.4`) | 50.2 (`2.55 / 50.8`) | 51.8 (`2.59 / 49.7`) | 56.80 | 179.4 (`4.64 / 25.8`) | 117.2 (`2.16 / 18.6`) | 115.0 (`2.20 / 19.4`) | **137.20** | 2837.5 / 3538.1 |
| `BASE-5aa73fa55-UNL` Run 2 | 67.3 (`3.64 / 54.1`) | 58.0 (`2.94 / 50.5`) | 50.6 (`2.55 / 50.4`) | 46.5 (`2.59 / 55.4`) | 55.60 | 160.3 (`4.25 / 26.5`) | **118.1** (`2.25 / 19.4`) | **116.0** (`2.24 / 19.6`) | 131.47 | 2973.0 / **3713.0** |
| `K5-NOADAPT-UNL` | **68.5** (`3.82 / 55.6`) | 57.2 (`3.06 / 53.1`) | 55.3 (`3.05 / 54.9`) | 48.8 (`2.62 / 53.3`) | 57.45 | 173.7 (`4.54 / 26.0`) | 102.7 (`2.28 / 22.1`) | 103.5 (`2.35 / 22.7`) | 126.63 | 3023.6 / 3527.2 |
| `UNCLAMP-TAU015-UNL` (`raw tau=0.15`) | 65.6 (`3.45 / 52.5`) | **60.0** (`2.99 / 50.0`) | 56.2 (`2.89 / 51.6`) | 51.0 (`2.56 / 51.0`) | 58.20 | 165.8 (`4.58 / 27.6`) | 113.0 (`2.07 / 19.0`) | **118.1** (`2.23 / 19.4`) | 132.30 | 3065.7 / 3679.6 |
| `UNCLAMP-TAU025-UNL` (`raw tau=0.25`) | 63.8 (`3.33 / 52.6`) | 57.7 (`2.90 / 51.4`) | 55.8 (`2.88 / 51.9`) | 51.4 (`2.56 / 51.1`) | 57.18 | 153.9 (`4.05 / 26.6`) | 112.8 (`2.18 / 21.4`) | 107.6 (`2.19 / 22.6`) | 124.77 | 3075.2 / 3659.1 |
| `D1A-TAU015-UNL` (`s=0.75, -1.2..-2.0, r=50`) | 66.8 (`3.70 / 55.4`) | 59.3 (`3.06 / 51.2`) | 57.2 (`3.08 / 53.7`) | **52.5** (`2.66 / 50.6`) | 58.95 | 159.9 (`4.43 / 27.8`) | 113.8 (`2.13 / 19.0`) | 114.5 (`2.28 / 20.3`) | 129.40 | 3139.2 / 3709.4 |
| `D1-ERNIE-FIT-UNL` Run 1 (`s=0.60, fit, r=50`) | 67.0 (`3.70 / 55.1`) | 59.3 (`3.05 / 51.2`) | 57.0 (`3.08 / 53.9`) | 51.8 (`2.63 / 50.7`) | 58.78 | 166.2 (`4.36 / 26.2`) | 115.4 (`2.18 / 19.0`) | 113.9 (`2.23 / 19.9`) | 131.83 | 3081.2 / 3639.4 |
| `D1-ERNIE-FIT-UNL` Run 2 (`s=0.60, fit, r=50`) | 66.7 (`3.71 / 55.4`) | **59.7** (`3.08 / 51.5`) | **59.0** (`3.30 / 56.1`) | 51.6 (`2.63 / 51.0`) | **59.25** | **182.9** (`4.84 / 26.4`) | 112.9 (`2.12 / 19.0`) | 111.9 (`2.18 / 19.8`) | 135.90 | **3316.8** / 3696.1 |

## 4. Lossless Quality & Determinism Verification (`D1-ERNIE-FIT-UNL` & `5aa73fa55`)

- **`quality_gate.py compare` (`D1-ERNIE-FIT-UNL` vs `qg_t1t6_tau0.json`, 256 tok, 10 prompts / `2,408` tokens)**:
  - **`exact=10/10`**, `mean_ppl=1.2913 -> 1.2913` (**`dPPL=+0.00%`**), **`KL(p50/p95/max)=0.00000/0.00000/0.00000`**, **`loops=0/10`**.
- **`verify_c4_m64.py --quick`**: Both `D1-ERNIE-FIT-UNL` and restored `BASE-5aa73fa55-UNL` passed with **`OVERALL_M64_C4_PASS=True`** (`0.000000` across `C=1..4`).

## 5. Summary & Tradeoff Decision Pending User Selection

- **`D1-ERNIE-FIT-UNL` (`slope=0.60, intercepts=[-1.65, -1.35, -1.60, -1.40, -1.55, -1.70, -1.45], REFIT_INTERVAL=50, tau=0.15`)**:
  - 2-run `C=1` mean = **`59.01 tok/s`** vs `BASE-5aa73fa55-UNL` 2-run mean = `56.20 tok/s` (**`+2.81 tok/s` / `+5.0%`**; Korean `T=0` `+1.45 tok/s` (`59.50 vs 58.05`), Korean `T=0.6` `+7.60 tok/s` (`58.00 vs 50.40`), `C=4 code` `174.55 vs 169.85`).
  - Tradeoff: `C=4 prose` averaged `114.15 / 112.90 tok/s` vs `BASE-5aa73fa55-UNL`'s `117.65 / 115.50 tok/s` (`-2.5%` / `~0.6–0.9 tok/s` per stream).
- Temporary Phase 2 instrumentation in `vllm-ernie` was reverted so `vllm-ernie` remains clean at `5aa73fa55` and live `ernie-tp2` is running `5aa73fa55` cleanly with unlocked clocks pending user preference on whether to promote ERNIE 7-step IRLS priors (`D1-ERNIE-FIT`) as default.

## 6. 3-Repeat Concurrency Scaling (`C = 1, 2, 4, 8`, `max_tokens=512`, Unlocked `GPU 3,003 MHz / CPU 3.9 GHz`)

Using `bench_concurrency_sweep.py` (`3` full runs per config across `C=1, 2, 4, 8`, `code_T0` / `prose_T0` / `prose_T1.0`, `enable_thinking=false`):

| Concurrency | Workload | `BASE-5aa73fa55` (`agg mean ± std`) | `D1-ERNIE-FIT` (`agg mean ± std`) | Delta | `BASE` per-stream / `acc` / `step` | `D1-ERNIE-FIT` per-stream / `acc` / `step` |
|---|---|---:|---:|---:|---|---|
| `C=1` | `code_T0` | `83.2 ± 4.8` | **`87.1 ± 3.8`** | `+3.9` (`+4.7%`) | `83.2` / `5.00` / `59.8 ms` | `87.1` / `5.14` / `58.8 ms` |
| `C=1` | `prose_T0` | `45.9 ± 3.0` | `44.9 ± 2.3` | `-1.0` (`-2.2%`) | `45.9` / `2.26` / `49.3 ms` | `45.0` / `2.22` / `49.5 ms` |
| `C=1` | `prose_T1.0` | `42.0 ± 1.9` | **`43.4 ± 2.7`** | `+1.4` (`+3.3%`) | `42.0` / `2.13` / `50.8 ms` | `43.4` / `2.25` / `51.8 ms` |
| **`C=1`** | **3-case avg** | `57.0 ± 3.0` | **`58.5 ± 0.8`** | **`+1.5` (`+2.6%`)** | `57.0 ± 3.0 / stream` | **`58.5 ± 0.8 / stream`** |
| `C=2` | `code_T0` | `125.4 ± 10.8` | **`127.9 ± 1.4`** | `+2.5` (`+2.0%`) | `64.4` / `4.86` / `38.6 ms` | `65.4` / `4.93` / `38.4 ms` |
| `C=2` | `prose_T0` | `71.2 ± 4.3` | **`76.8 ± 2.9`** | **`+5.6` (`+7.9%`)** | `36.2` / `2.19` / `31.0 ms` | `38.9` / `2.26` / `29.5 ms` |
| `C=2` | `prose_T1.0` | `72.4 ± 1.7` | `71.6 ± 1.3` | `-0.8` (`-1.1%`) | `36.4` / `2.20` / `30.6 ms` | `36.8` / `2.21` / `31.0 ms` |
| **`C=2`** | **3-case avg** | `89.7 ± 2.9` | **`92.1 ± 1.2`** | **`+2.4` (`+2.7%`)** | `45.7 ± 0.9 / stream` | **`47.0 ± 0.9 / stream`** |
| `C=4` | `code_T0` | `173.9 ± 7.5` | **`191.3 ± 13.6`** | **`+17.4` (`+10.0%`)** | `48.0` / `4.77` / `27.4 ms` | `49.5` / `4.99` / `26.1 ms` |
| `C=4` | `prose_T0` | **`117.0 ± 0.5`** | `114.1 ± 2.9` | `-2.9` (`-2.5%`) | `29.9` / `2.20` / `19.1 ms` | `29.5` / `2.18` / `19.4 ms` |
| `C=4` | `prose_T1.0` | `114.2 ± 0.9` | `113.6 ± 1.5` | `-0.6` (`-0.5%`) | `29.2` / `2.21` / `19.6 ms` | `29.1` / `2.21` / `19.7 ms` |
| **`C=4`** | **3-case avg** | `135.0 ± 2.4` | **`139.6 ± 5.2`** | **`+4.6` (`+3.4%`)** | `35.7 ± 0.8 / stream` | **`36.1 ± 0.9 / stream`** |
| `C=8` | `code_T0` | **`292.4 ± 2.0`** | `282.4 ± 12.9` | `-10.0` (`-3.4%`) | `38.3` / `5.04` / `17.2 ms` | `38.1` / `4.92` / `17.4 ms` |
| `C=8` | `prose_T0` | `180.0 ± 2.4` | **`181.3 ± 0.7`** | `+1.3` (`+0.7%`) | `23.2` / `2.21` / `12.5 ms` | `23.4` / `2.24` / `12.5 ms` |
| `C=8` | `prose_T1.0` | **`174.6 ± 3.1`** | `171.7 ± 3.5` | `-2.9` (`-1.7%`) | `22.8` / `2.26` / `13.1 ms` | `22.3` / `2.21` / `13.1 ms` |
| **`C=8`** | **3-case avg** | **`215.6 ± 2.4`** | `211.8 ± 4.9` | `-3.8` (`-1.8%`) | **`28.1 ± 0.3 / stream`** | `27.9 ± 0.5 / stream` |

- `D1-ERNIE-FIT` outperformed `BASE-5aa73fa55` across `C=1 (+2.6%)`, `C=2 (+2.7%)`, and `C=4 (+3.4%)`, while `BASE-5aa73fa55` edged `C=8` (`215.6` vs `211.8 tok/s`, `-1.8%`, driven by `D1-ERNIE-FIT` Run 1 `C=8 code_T0` at `267.9` vs Runs 2/3 at `286.6/292.6`). Temporary env instrumentation was reverted back to `5aa73fa55` and `ernie-tp2` restored on `5aa73fa55` with unlocked clocks (`3,003 MHz / 3.9 GHz`).

## 7. Final Adoption (`vllm-ernie` `fe07a200c`)

- Promoted `D1-ERNIE-FIT` as ERNIE-only defaults on `Ernie5_5DSparkForCausalLM` in `vllm-ernie` commit `fe07a200c` (`vllm/models/ernie5_5/nvidia/dspark.py`, `vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py`, `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`): `confidence_margin_warm_slope = 0.60`, `confidence_margin_warm_intercepts = (-1.65, -1.35, -1.60, -1.40, -1.55, -1.70, -1.45)`, and `acceptance_refit_interval = 50` (leaving DeepSeek defaults untouched).
- Synced `spark-ernie55/overlay/` (`344` files, `overlay/VLLM_REV = fe07a200c`) and deployed `ernie-tp2` via `DEV_TREE=1` over `spark-ernie55:d34b4d570` with unlocked clocks (`GPU 3,003 MHz`, `CPU 3.9 GHz / 2.808 GHz`).
- Post-commit live verification on `ernie-tp2`:
  - `ERNIE_DEFAULTS: 0.6 (-1.65, -1.35, -1.6, -1.4, -1.55, -1.7, -1.45) 50`
  - `verify_c4_m64.py --quick`: `Check 2 (quick) PASS=True`, `OVERALL_M64_C4_PASS=True` (`max_dlp=0.000000` across `C=2..4`)
  - `quality_gate.py`: `exact=10/10`, `mean_ppl base=1.2913 opt=1.2913 (dPPL=+0.00%)`, `KL(p50/p95/max)=0.00000/0.00000/0.00000` (`n=2408 tok`, `loops=0/10`)
  - `bench_ernie.py` (`C=1`, unlocked): `decode-code T=0 66.9` (`acc=3.76`), `decode-ko T=0 58.5` (`acc=3.05`), `decode-ko T=0.6 54.7` (`acc=2.95`), `decode-en T=0 51.7` (`acc=2.63`), `prefill-4k 3068.1`, `prefill-8k 3662.9` tok/s.

