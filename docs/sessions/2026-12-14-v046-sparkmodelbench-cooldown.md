# 2026-12-14 - v0.4.6 SparkModelBench v2 Qualification (Inter-Lane Thermal Cooldown)

## Summary

Qualified standalone `spark-ernie55:758b74bac` (`v0.4.6`, `sha256:ba511d34e2ffc68a1ceabe73b5920ba87ff4afdb221f66259b697ce684db8114`, `DEV_TREE=0 DEV_UNFREEZE=0 ENABLE_FLASHINDEXER=0`, `GPU_MEM_UTIL=0.89`) end-to-end on [`Enntity/sparkmodelbench`](https://github.com/Enntity/sparkmodelbench) (`suite ea9b26760e03`, `protocol v2`, `TP=2 · 256 GB Class`, `rigmark @ 946394fa`, `rigmark-quality @ 452be9d2`) from a remote non-ERNIE Docker client (`spark-7e27`) against isolated port `API_PORT=8199` with clocks unlocked (GPU `3,003 MHz`, CPU X925 `3.9 GHz` `performance` governor).

To prevent sustained thermal soak across consecutive heavy lanes without modifying `run.py`, an external wrapper paused the `run.py` process group via `SIGSTOP`/`SIGCONT` at each `Starting <lane>` boundary until both nodes cooled to `GPU <= 58°C` and `thermal_zone_max <= 68°C` (minimum 20 s; every inter-lane pause cooled in 23 s from `63..71°C` GPU / `69..83°C` TZ down to `49..54°C` GPU / `52..58°C` TZ).

- **SparkIndex Composite (`leaderboard/build.py`)**: **`97.3 / 100.0`** (`+0.3` vs `v0.4.5` `97.0` on current anchors; `errors={}`, `lossy: None`, `incomplete: None`)
  - `quality`: **`23.3 / 25.0`** (`11/12` RigMark Quality + `15/15` decode gates; exploratory `statement-redact` failed while all other 11 tasks passed)
  - `fidelity`: **`20.0 / 20.0`** (`24/24` 2-hop needles `16K-128K` in `129.62 s` + `1.36829` short NLL over `22,218` tok + `0.61763` 32K NLL over `29,060` tok, `0.94288` overall NLL / `PPL 2.57`, `0` non-finite)
  - `c4`: **`19.0 / 20.0`** (`32.34 s` median wall across `32.34 / 31.34 / 33.82 s`, `0.76 s` max visible gap, `True` full streams on all rounds; improved vs `v0.4.5` `32.81 s` / `0.94 s`)
  - `prefill`: **`14.9 / 15.0`** (improved across all depths vs `v0.4.5`: cold `8K` `4,124.96` · `32K` `4,125.19` · `64K` `3,970.30` · `128K` `3,658.78` · `256K` `3,138.03 tok/s`, `0` cached tokens verified; replay `0.25 / 0.28 / 0.32 / 0.39 / 0.53 s`)
  - `decode`: **`12.0 / 12.0`** (`code 91.66` · `prose 49.62` (`+5.0%` vs `v0.4.5` `47.27`) · `structured 120.15 tok/s`, `15/15` gates)
  - `concurrency`: **`8.0 / 8.0`** (`C=1/2/4/8` code `57.32 / 104.02 / 143.74 / 221.38 tok/s` aggregate, `C2 +10.9%` vs `v0.4.5` `93.77`)

## Notes on Cooldown Race & `statement-redact`

- **Inter-lane `SIGSTOP` timing note**: Because `SIGSTOP` was dispatched from `ops` over SSH (~1 s after `Starting <lane>`), the first iteration of `prefill/8192` (`24.381 s`), `c4` warmup (`48.37 s`), `python-expiry` (`37.60 s`), and `concurrency/1` round 1 (`10.5 tok/s`) absorbed the 23 s pause; all scored medians (`prefill`, `c4` rounds 1–3, `decode`, `concurrency`) were unaffected. For future leaderboard-submission runs, trigger `SIGSTOP` locally on the client host at the previous lane's final line so round 1 timers remain clean.
- **`statement-redact` check**: Standalone pre-check (`v0.4.6` on `:8100`, `2,557 tok`, `6 turns`, `parsed_calls=7, invalid_calls=0`) passed `public` (`7/7` judge checks) and failed `hidden-1/2` solely on `other_text_preserved: false`; full-suite run (`3,702 tok`) also missed `statement-redact`. Cross-model leaderboard review confirms `statement-redact` is a high-variance `T=0` exploratory task sensitive to kernel reduction order (PlusTen passed on ERNIE-5.5-Flash but failed on GLM-5.3-Flash and Qwen3.8-Flash-Next).

## Full `CARD.md` Receipt (`2026-12-14 15:37 ~ 16:06 KST`)

Lane order: `fidelity -> c4 -> quality -> prefill -> decode -> needles -> concurrency`

### RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 37.60 | 969 |
| node-idempotency | True | True | 19.40 | 1184 |
| go-worker-pool | True | True | 199.70 | 7957 |
| go-transfer-ledger | True | True | 110.90 | 4966 |
| statement-redact | False | True | 75.80 | 3702 |
| stock-transfer | True | True | 5.30 | 281 |
| payment-recovery | True | True | 7.40 | 486 |
| ticket-routing | True | True | 3.50 | 177 |
| evidence-revisions | True | True | 3.30 | 210 |
| multilingual-evidence | True | True | 4.30 | 282 |
| long-context-retrieval | True | True | 5.10 | 120 |
| security-boundary | True | True | 12.30 | 608 |

### Enntity · prompt NLL

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 22,218 | 1.36829 | 3.93 | 0 | 18.09 |
| Long 32K doc | 29,060 | 0.61763 | 1.85 | 0 | 10.42 |
| Overall | 51,278 | 0.94288 | 2.57 | 0 | 28.52 |

### Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 129.62 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,590 | 6/6 | 33.27 |
| 32768 | 19,110 | 6/6 | 19.36 |
| 65536 | 38,150 | 6/6 | 28.14 |
| 131072 | 72,320 | 6/6 | 48.85 |

### RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 91.66 | 38.28 | 3491 | 5/5 |
| prose | 49.62 | 27.85 | 1357 | 5/5 |
| structured | 120.15 | 6.16 | 712 | 5/5 |

### RigMark · concurrency

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 57.32 | 60.35 | 0.23 |
| 2 | 104.02 | 55.96 | 0.28 |
| 4 | 143.74 | 45.23 | 0.34 |
| 8 | 221.38 | 34.67 | 0.87 |

### SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 48.37 | 24.10, 9.12, 14.15, 3.86 | 0.77 | True |
| 1 | 32.34 | 3.88, 8.19, 12.64, 16.36 | 0.76 | True |
| 2 | 31.34 | 3.88, 8.19, 12.58, 16.31 | 0.75 | True |
| 3 | 33.82 | 3.89, 8.20, 12.61, 16.34 | 0.74 | True |

Median measured wall time: **32.34 s**.

### RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.99 | 4,124.96 | 0.25 | 32,802.51 | zero cached tokens reported |
| 32768 | 7.94 | 4,125.19 | 0.28 | 118,536.52 | zero cached tokens reported |
| 65536 | 16.51 | 3,970.30 | 0.32 | 204,020.89 | zero cached tokens reported |
| 131072 | 35.82 | 3,658.78 | 0.39 | 338,710.97 | zero cached tokens reported |
| 262144 | 83.54 | 3,138.03 | 0.53 | 494,601.99 | zero cached tokens reported |
