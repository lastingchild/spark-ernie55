# 2026-12-23 - v0.5.1 SparkModelBench Protocol 3 Qualification (2,200 MHz GPU / 3,000 MHz CPU House Protocol)

## Summary

Qualified standalone `spark-ernie55:v0.5.1` (`2e4b98f`, `sha256:ccc36df5a97e0beb9ab8acd077dd996376a425051dcc6d34c49aa405f5283dff`, `DEV_TREE=0 DEV_UNFREEZE=0 ENABLE_FLASHINDEXER=0`, unified single served model ID `ERNIE-5.5-Flash-Preview`, `KV_CACHE_MAX_BYTES=18.00 GiB`) end-to-end on [`Enntity/sparkmodelbench`](https://github.com/Enntity/sparkmodelbench) (`suite b1bb59a4f9a0`, **Protocol 3 / SparkIndex 2.3**, `TP=2 · 256 GB Class`, `rigmark @ 946394fa`, `rigmark-quality @ 0b54ec63`) under Enntity's DGX Spark house protocol (**`2,200 MHz` GPU ceiling** via `nvidia-smi -lgc 0,2200` and **`3,000 MHz` Cortex-X925 CPU cap**, `performance` governor) on an isolated port with zero competing traffic and zero artificial inter-lane pauses.

Even with the `-26.7%` GPU clock cap (`2,200` vs `3,003 MHz`) and `-23.1%` big-core CPU cap (`3,000` vs `3,900 MHz`), `v0.5.1` (Wave 6 `TileLang v0.1.16` packed-FP4 SMEM TMA MoE + persistent 48-SM L2 ticket combine, 37-layer `HCA SP Full-Heads`, rank-local `mHC` inline FP8 & MoE `fc1` deduplication, `53` zero-spill SM121 CUDA symbols, and `SparkNet v0.9.4` Zero-SM DirectMesh) **superseded our previous uncapped (`3,003 MHz` / `3,900 MHz`) `v0.4.5` leaderboard entry as `is_current_best: True` (`97.14` vs `95.86` exact SparkIndex 2.3, `+1.28` pts)**, winning across every cold-prefill depth (`+4.2%` to `+9.7%`), Staggered `C4` (`31.31 s` vs `32.81 s`), 2-hop long-context retrieval wall time (`103.87 s` vs `112.87 s`), and `C=8` concurrency (`236.53` vs `224.01 tok/s`), while holding rock-solid `2,171-2,190 MHz` GPU clocks with `0` thermal throttling (`<= 73°C` peak across 3 consecutive `262K` prefills) and `MemAvailable >= 4.42 GiB` on `head` (`>= 5.89 GiB` on `worker`).

- **SparkIndex 2.3 Composite (`leaderboard/build.py --check`, `28/28` protocol unit tests PASS, `SHA256SUMS` verified)**: **`97.1 / 100.0`** (`97.1415` exact, `is_current_best: True`, superseding uncapped `v0.4.5` `95.8580`; `badges: {native: false, lossy: null, incomplete: null}`, `errors: {}`)
  - `quality`: **`22.9 / 25.0`** (**`11 / 12` passed**, `12 / 12` finished cleanly in `466.4 s` with `model_match=True`: `4/4` coding incl. `go-worker-pool` `209.0 s` & `go-transfer-ledger` `125.4 s`, `3/3` tools, `3/3` evidence, and `security-boundary`; exploratory `statement-redact` passed `public` and missed `hidden-1/2`)
  - `fidelity`: **`20.0 / 20.0`** (**`12.0 / 12.0` needles** `24/24` across `16K-128K` in **`103.87 s`** + **`4.0 / 4.0` short NLL** `1.36893` over `22,218` tok, `dNLL=+0.0006` + **`4.0 / 4.0` 32K NLL** `0.61890` over `29,060` tok, `dNLL=+0.0004`, `0.94388` overall NLL, `0` non-finite)
  - `c4`: **`19.4 / 20.0`** (**`31.31 s` median wall** across `31.09 / 31.31 / 31.89 s`, **`0.72 s` max visible gap** -> `3.0/3.0` gap + `3.0/3.0` completion; `-1.50 s` faster than uncapped `v0.4.5` `32.81 s` / `18.8`)
  - `prefill`: **`14.8 / 15.0`** (**`9.0 / 9.0` max cold-prefill score** + `5.8 / 6.0` prefix replay; cold `8K` **`4,438.29`** · `32K` **`4,463.83`** · `64K` **`4,267.51`** · `128K` **`3,871.36`** · `256K` **`3,254.75 tok/s`**, all `15/15` cold samples verified `0` cached tokens; replay `0.28 / 0.28 / 0.29 / 0.36 / 0.50 s` up to **`526,476 tok/s`**)
  - `decode`: **`12.0 / 12.0`** (`5.0 / 5.0` gates, `15/15` passed: `code` **`91.48`** · `prose` **`46.80`** · `structured` **`115.50 tok/s`** at `2,200 MHz`)
  - `concurrency`: **`8.0 / 8.0`** (`C=1/2/4/8` `code`: **`68.22 / 98.15 / 138.43 / 236.53 tok/s`** aggregate)

## Full `CARD.md` Receipt (`2026-12-23 21:42 ~ 22:08 KST`, `suite b1bb59a4f9a0`)

Lane order: `quality -> decode -> prefill -> c4 -> needles -> fidelity -> concurrency`

### RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 12.10 | 752 |
| node-idempotency | True | True | 34.60 | 2136 |
| go-worker-pool | True | True | 209.00 | 5400 |
| go-transfer-ledger | True | True | 125.40 | 4681 |
| statement-redact | False | True | 45.80 | 1896 |
| stock-transfer | True | True | 5.50 | 279 |
| payment-recovery | True | True | 6.60 | 413 |
| ticket-routing | True | True | 3.30 | 169 |
| evidence-revisions | True | True | 4.00 | 239 |
| multilingual-evidence | True | True | 4.70 | 285 |
| long-context-retrieval | True | True | 4.80 | 115 |
| security-boundary | True | True | 10.60 | 545 |

### Enntity · prompt NLL

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 22,218 | 1.36893 | 3.93 | 0 | 20.28 |
| Long 32K doc | 29,060 | 0.61890 | 1.86 | 0 | 11.72 |
| Overall | 51,278 | 0.94388 | 2.57 | 0 | 32.00 |

### Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in **103.87 s**.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,590 | 6/6 | 11.72 |
| 32768 | 19,110 | 6/6 | 17.84 |
| 65536 | 38,150 | 6/6 | 27.14 |
| 131072 | 72,320 | 6/6 | 47.17 |

### RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 91.48 | 41.84 | 3712 | 5/5 |
| prose | 46.80 | 28.34 | 1328 | 5/5 |
| structured | 115.50 | 6.42 | 721 | 5/5 |

### RigMark · concurrency

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 68.22 | 73.76 | 0.27 |
| 2 | 98.15 | 52.24 | 0.30 |
| 4 | 138.43 | 44.26 | 0.51 |
| 8 | 236.53 | 35.32 | 0.44 |

### SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 31.80 | 3.55, 7.60, 11.71, 15.24 | 0.72 | True |
| 1 | 31.09 | 3.54, 7.57, 11.64, 15.11 | 0.71 | True |
| 2 | 31.31 | 3.56, 7.56, 11.68, 15.11 | 0.72 | True |
| 3 | 31.89 | 3.54, 7.57, 11.66, 15.14 | 0.71 | True |

Median measured wall time: **31.31 s**.

### RigMark · prefill (`ENABLE_FLASHINDEXER=0` exact 64-head DSA)

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.85 | 4,438.29 | 0.28 | 29,400.37 | zero cached tokens reported |
| 32768 | 7.34 | 4,463.83 | 0.28 | 117,466.98 | zero cached tokens reported |
| 65536 | 15.36 | 4,267.51 | 0.29 | 223,162.05 | zero cached tokens reported |
| 131072 | 33.86 | 3,871.36 | 0.36 | 367,611.84 | zero cached tokens reported |
| 262144 | 80.54 | 3,254.75 | 0.50 | 526,476.03 | zero cached tokens reported |
