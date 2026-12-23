# 2026-12-23 - v0.5.1 SparkModelBench Protocol 3 Qualification (2,200 MHz GPU / 3,000 MHz CPU House Protocol)

## Summary

Qualified standalone `spark-ernie55:v0.5.1` (`2e4b98f`, `sha256:ccc36df5a97e0beb9ab8acd077dd996376a425051dcc6d34c49aa405f5283dff`, `DEV_TREE=0 DEV_UNFREEZE=0 ENABLE_FLASHINDEXER=0`, unified single served model ID `ERNIE-5.5-Flash-Preview`, `KV_CACHE_MAX_BYTES=18.00 GiB`) end-to-end on [`Enntity/sparkmodelbench`](https://github.com/Enntity/sparkmodelbench) (`suite b1bb59a4f9a0`, **Protocol 3**, `TP=2 · 256 GB Class`, `rigmark @ 946394fa`, `rigmark-quality @ 0b54ec63`) under Enntity's DGX Spark house protocol (**`2,200 MHz` GPU ceiling** via `nvidia-smi -lgc 0,2200` and **`3,000 MHz` Cortex-X925 CPU cap**, `performance` governor) on an isolated port with zero competing traffic and zero artificial inter-lane pauses.

Even with the `-26.7%` GPU clock cap (`2,200` vs `3,003 MHz`) and `-23.1%` big-core CPU cap (`3,000` vs `3,900 MHz`), `v0.5.1` (Wave 6 `TileLang v0.1.16` packed-FP4 SMEM TMA MoE + persistent 48-SM L2 ticket combine, 37-layer `HCA SP Full-Heads`, rank-local `mHC` inline FP8 & MoE `fc1` deduplication, `53` zero-spill SM121 CUDA symbols, and `SparkNet v0.9.4` Zero-SM DirectMesh) outperformed our previous **uncapped (`3,003 MHz` / `3,900 MHz`)** `v0.4.5` and `v0.4.6` leaderboard runs across every cold-prefill depth (`+4.1%` to `+9.4%`), Staggered `C4` (`32.04 s` vs `32.81 s` / `32.34 s`), 2-hop long-context retrieval wall time (`103.32 s` vs `112.87 s` / `129.62 s`), and `C=1..4` RigMark concurrency (`67.90 / 98.58 / 148.04` vs `66.29 / 93.77 / 142.02 tok/s`), while holding rock-solid `2,171-2,184 MHz` GPU clocks with `0` thermal throttling (`<= 73°C` peak across 3 consecutive `262K` prefills) and `MemAvailable >= 4.47 GiB` on `head` (`>= 5.87 GiB` on `worker`).

- **SparkIndex 2.3 Composite (`leaderboard/build.py --check`, `28/28` protocol unit tests PASS)**: **`94.6 / 100.0`** (`94.6031` exact; `badges: {native: false, lossy: null, incomplete: null}`, `errors: {}`)
  - `prefill`: **`14.7 / 15.0`** (**`9.0 / 9.0` max cold-prefill score** + `5.7 / 6.0` prefix replay; cold `8K` **`4,426.85`** · `32K` **`4,450.02`** · `64K` **`4,261.38`** · `128K` **`3,868.26`** · `256K` **`3,252.82 tok/s`**, all `15/15` cold samples verified `0` cached tokens; replay `0.27 / 0.29 / 0.29 / 0.35 / 0.51 s` up to `516,069 tok/s`)
  - `fidelity`: **`20.0 / 20.0`** (**`12.0 / 12.0` needles** `24/24` across `16K-128K` in **`103.32 s`** + **`4.0 / 4.0` short NLL** `1.36922` over `22,218` tok, `dNLL=+0.0009` + **`4.0 / 4.0` 32K NLL** `0.61728` over `29,060` tok, `dNLL=-0.0012`, `0.94308` overall NLL, `0` non-finite)
  - `c4`: **`19.1 / 20.0`** (**`32.04 s` median wall** across `31.38 / 32.13 / 32.04 s`, **`0.72 s` max visible gap** -> `3.0/3.0` gap + `3.0/3.0` completion; faster than uncapped `v0.4.5` `32.81 s` / `18.8` and `v0.4.6` `32.34 s` / `19.0`)
  - `concurrency`: **`8.0 / 8.0`** (`C=1/2/4/8` `code`: **`67.90 / 98.58 / 148.04 / 221.47 tok/s`** aggregate)
  - `decode`: **`11.4 / 12.0`** (`5.0 / 5.0` gates, `15/15` passed: `code` **`91.47`** · `prose` **`46.44`** · `structured` **`115.69 tok/s`** at `2,200 MHz`)
  - `quality`: **`21.3 / 25.0`** (`10 / 12` passed cleanly with `model_match=True`, incl. `go-transfer-ledger` in **`88.0 s`** vs `110.9 s` on `v0.4.6`; `go-worker-pool` passed `acceptance`, `regression_test_added`, and `gofmt` but hit a 60 s `go test` hang in its added cancellation test and reached the 300 s agent timeout — note that in the preceding `2,200 MHz` verification pass 30 minutes earlier, `go-worker-pool` passed all 4 checks in `178.3 s` for `11/12` work checks; exploratory `statement-redact` passed `public` and missed `hidden-1/2`)

## Full `CARD.md` Receipt (`2026-12-23 20:56 ~ 21:24 KST`, `suite b1bb59a4f9a0`)

Lane order: `decode -> prefill -> c4 -> quality -> needles -> fidelity -> concurrency`

### RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 12.00 | 734 |
| node-idempotency | True | True | 35.40 | 2149 |
| go-worker-pool | False | False | 320.20 | 9717 |
| go-transfer-ledger | True | True | 88.00 | 3362 |
| statement-redact | False | True | 41.80 | 1743 |
| stock-transfer | True | True | 5.50 | 279 |
| payment-recovery | True | True | 6.60 | 413 |
| ticket-routing | True | True | 3.40 | 169 |
| evidence-revisions | True | True | 4.00 | 239 |
| multilingual-evidence | True | True | 4.70 | 285 |
| long-context-retrieval | True | True | 4.80 | 120 |
| security-boundary | True | True | 10.60 | 545 |

### Enntity · prompt NLL

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 22,218 | 1.36922 | 3.93 | 0 | 20.27 |
| Long 32K doc | 29,060 | 0.61728 | 1.85 | 0 | 11.78 |
| Overall | 51,278 | 0.94308 | 2.57 | 0 | 32.05 |

### Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in **103.32 s**.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,590 | 6/6 | 11.22 |
| 32768 | 19,110 | 6/6 | 17.46 |
| 65536 | 38,150 | 6/6 | 27.36 |
| 131072 | 72,320 | 6/6 | 47.28 |

### RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 91.47 | 41.92 | 3712 | 5/5 |
| prose | 46.44 | 28.35 | 1328 | 5/5 |
| structured | 115.69 | 6.46 | 721 | 5/5 |

### RigMark · concurrency

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 67.90 | 73.00 | 0.27 |
| 2 | 98.58 | 52.55 | 0.30 |
| 4 | 148.04 | 47.84 | 0.50 |
| 8 | 221.47 | 34.36 | 0.73 |

### SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 31.57 | 3.51, 7.56, 11.66, 15.10 | 0.72 | True |
| 1 | 31.38 | 3.51, 7.53, 11.62, 15.09 | 0.71 | True |
| 2 | 32.13 | 3.50, 7.48, 11.59, 15.04 | 0.72 | True |
| 3 | 32.04 | 3.51, 7.48, 11.56, 15.03 | 0.71 | True |

Median measured wall time: **32.04 s**.

### RigMark · prefill (`ENABLE_FLASHINDEXER=0` exact 64-head DSA)

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.85 | 4,426.85 | 0.27 | 30,155.23 | zero cached tokens reported |
| 32768 | 7.36 | 4,450.02 | 0.29 | 113,629.43 | zero cached tokens reported |
| 65536 | 15.38 | 4,261.38 | 0.29 | 225,350.56 | zero cached tokens reported |
| 131072 | 33.88 | 3,868.26 | 0.35 | 370,467.10 | zero cached tokens reported |
| 262144 | 80.59 | 3,252.82 | 0.51 | 516,069.08 | zero cached tokens reported |
