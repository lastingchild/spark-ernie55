# 2026-12-24 - v0.5.4 SparkModelBench Protocol 4 & Full-Features Qualification (2,200 MHz GPU / 3,000 MHz CPU House Protocol)

## Summary

Qualified standalone public release [`spark-ernie55:v0.5.4`](https://github.com/lastingchild/spark-ernie55/releases/tag/v0.5.4) (`219b862a64848eac2a61bfde8b41903ab3402015`, `sha256:fe74ad05031bebcc13daaecbeaa26fc5a1ed31a022f354e079064c1afbaf9010`, `DEV_TREE=0 DEV_UNFREEZE=0 ENABLE_FLASHINDEXER=0`, dual-serving `ERNIE-5.5-Flash-Preview` + `ERNIE-5.5-Flash-Preview-weightless` with `glp.ernie55-flash-en-zh-ko-GLP-v4-relu-fold-27-L11-37-a0.75.gguf`, `KV_CACHE_MAX_BYTES=19.00 GiB`) end-to-end on [`Enntity/sparkmodelbench`](https://github.com/Enntity/sparkmodelbench) (`suite 736e3fdae0b8`, **Protocol 4**, `TP=2 · 256 GB Class`, `rigmark @ 946394fa`, `rigmark-quality @ 818ce278`) under Enntity's DGX Spark house protocol (**`2,200 MHz` GPU ceiling** via `nvidia-smi -lgc 0,2200` and **`3,000 MHz` Cortex-X925 CPU cap**, `performance` governor) on an isolated loopback port (`127.0.0.1:8199`) with zero competing traffic, including all **5 `ERNIE-5.5-Flash` Full-Features capability verification probes** (`text`, `chat`, `tools`, `reasoning`, and native `1,048,575 + 1 = 1,048,576`-token `context`) on the same running server process without restart.

`v0.5.4` achieved **`99.1 / 100.0` (`99.0653` exact) SparkIndex** (`is_current_best: True`), ranking **#1 on `ERNIE-5.5-Flash`** (ahead of `v0.5.1` Protocol-4-regraded `98.5` / `98.5482` by **`+0.52` pts**, uncapped ZGX `PlusTen Plus v1.4.19` `97.7` / `97.6797` by **`+1.39` pts**, and uncapped `v0.4.5` `95.9` / `95.9169` by **`+3.15` pts**) and **#1 among all GPU-clock-capped (`2,200 MHz`) entries across the entire 248-run leaderboard**:

- **SparkIndex Composite (`leaderboard/build.py --check`, `33/33` Python protocol unit tests PASS, `59/59` Node site tests PASS, `29/29` `SHA256SUMS` verified)**: **`99.1 / 100.0`** (`99.0653` exact, `is_current_best: True`, `build_access: "public"`, `base_engine: "local-inference-lab/vllm 8f3312602"`, `build_revision: "219b862a64848eac2a61bfde8b41903ab3402015"`, `badges: {native: false, lossy: null, incomplete: null, unchanged: false}`, `errors: {}`)
  - `quality`: **`24.6 / 25.0`** (**`12 / 12` passed live under Protocol 4** in **`397.3 s`**, `-69.1 s` faster than `v0.5.1`'s `466.4 s`, `has_footnote: False`: `task_checks = 16.0/16.0`, `decode_gates = 5.0/5.0`, `task_speed = 3.6017/4.0`; `go-worker-pool` `106.9 s`, `go-transfer-ledger` `128.5 s`, `statement-redact` `public + hidden-1 + hidden-2` `True` in `74.3 s`)
  - `fidelity`: **`20.0 / 20.0`** (**`12.0 / 12.0` needles** `24/24` across `16K-128K` in **`101.22 s`**, `-2.65 s` vs `v0.5.1` + **`4.0 / 4.0` short NLL** `1.36893` over `22,218` tok + **`4.0 / 4.0` 32K NLL** `0.61749` over `29,060` tok, **`0.94308` overall NLL**, `0` non-finite)
  - `c4`: **`19.7 / 20.0`** (**`30.65 s` median wall** across `31.22 / 30.54 / 30.65 s`, `-0.66 s` faster than `v0.5.1` `31.31 s` -> `13.7/14.0` wall + `3.0/3.0` gap [`0.69-0.73 s`] + `3.0/3.0` completion)
  - `prefill`: **`14.8 / 15.0`** (**`9.0 / 9.0` max cold-prefill score** + `5.8 / 6.0` prefix replay; cold `8K` **`4,447.78`** · `32K` **`4,572.67`** [`+2.4%`] · `64K` **`4,379.83`** [`+2.6%`] · `128K` **`3,975.43`** [`+2.7%`] · `256K` **`3,331.96 tok/s`** [`+2.4%` vs `v0.5.1`], all `15/15` cold samples verified `0` cached tokens; replay `0.27 / 0.28 / 0.29 / 0.36 / 0.48 s` up to **`542,000.58 tok/s`**)
  - `decode`: **`11.9 / 12.0`** (`5.0 / 5.0` gates, `15/15` passed: `code` **`90.87`** · `prose` **`46.43`** · `structured` **`114.98 tok/s`** at `2,200 MHz` with active GLP v4 `hc_fold_pre_engram` dual-serving; the `-0.45%..-0.79%` delta vs single-model `v0.5.1` reflects the static FULL CUDA graph hardware dispatch + `pdl.chain()` barrier cost of `27 x 2 = 54` early-exit `rows[t] == 0` GLP nodes per verify step)
  - `concurrency`: **`8.0 / 8.0`** (`C=1/2/4/8` `code`: **`67.61 / 98.54 / 147.23 / 219.64 tok/s`** aggregate, peak `C=8` round **`250.0 tok/s`**)
- **Full-Features Capability Verification (`python3 -m leaderboard.capabilities`, `capabilities.json` sealed in `SHA256SUMS`)**:
  - Profile: `ERNIE-5.5-Flash` (`requires: ["text", "chat", "tools", "reasoning", "context"]`, `context: 1048576`)
  - Result: **`5 / 5` probes PASSED** (`text: passed probe`, `chat: passed probe`, `tools: passed probe`, `reasoning: passed probe`, `context: passed probe` — `1,048,575` prompt tokens + `1` output token = `1,048,576` tokens completed cleanly under exact 64-head `ENABLE_FLASHINDEXER=0` DSA in `~650 s` at `72°C / 68°C`, `2,177 MHz`, `head MemAvailable >= 3.40 GiB > 3.00 GiB` steady `memguard`, `worker >= 4.88 GiB`, `0 B` swap)
  - Capability review digest: `{"ernie55-spark-ernie55-v054-dgx-spark-tp2-2200": "07c26cebcd4697fbeb8ce396248cad4bc232f46cf886d97885b28db3913c02c2"}`

## Full `CARD.md` Receipt (`2026-12-24 15:23:38 ~ 15:59:51 KST`, `suite 736e3fdae0b8`)

Lane order: `quality -> decode -> prefill -> c4 -> needles -> fidelity -> concurrency -> capabilities (ERNIE-5.5-Flash)`

### RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 12.10 | 798 |
| node-idempotency | True | True | 31.30 | 1851 |
| go-worker-pool | True | True | 106.90 | 4832 |
| go-transfer-ledger | True | True | 128.50 | 4472 |
| statement-redact | True | True | 74.30 | 3295 |
| stock-transfer | True | True | 5.60 | 277 |
| payment-recovery | True | True | 7.70 | 478 |
| ticket-routing | True | True | 3.50 | 175 |
| evidence-revisions | True | True | 4.00 | 239 |
| multilingual-evidence | True | True | 4.80 | 285 |
| long-context-retrieval | True | True | 7.90 | 302 |
| security-boundary | True | True | 10.70 | 545 |

### Enntity · prompt NLL

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 22,218 | 1.36893 | 3.93 | 0 | 19.83 |
| Long 32K doc | 29,060 | 0.61749 | 1.85 | 0 | 11.97 |
| Overall | 51,278 | 0.94308 | 2.57 | 0 | 31.80 |

### Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in **101.22 s**.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,590 | 6/6 | 11.31 |
| 32768 | 19,110 | 6/6 | 17.54 |
| 65536 | 38,150 | 6/6 | 26.42 |
| 131072 | 72,320 | 6/6 | 45.95 |

### RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 90.87 | 42.14 | 3715 | 5/5 |
| prose | 46.43 | 28.49 | 1328 | 5/5 |
| structured | 114.98 | 6.46 | 721 | 5/5 |

### RigMark · concurrency

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 67.61 | 72.73 | 0.27 |
| 2 | 98.54 | 52.36 | 0.30 |
| 4 | 147.23 | 47.22 | 0.51 |
| 8 | 219.64 | 33.91 | 0.47 |

### SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 30.79 | 3.46, 7.45, 11.56, 15.02 | 0.73 | True |
| 1 | 31.22 | 3.47, 7.42, 11.50, 14.93 | 0.70 | True |
| 2 | 30.54 | 3.45, 7.42, 11.48, 14.91 | 0.73 | True |
| 3 | 30.65 | 3.45, 7.41, 11.47, 14.90 | 0.69 | True |

Median measured wall time: **30.65 s**.

### RigMark · prefill (`ENABLE_FLASHINDEXER=0` exact 64-head DSA)

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.84 | 4,447.78 | 0.27 | 30,786.58 | zero cached tokens reported |
| 32768 | 7.17 | 4,572.67 | 0.28 | 119,165.46 | zero cached tokens reported |
| 65536 | 14.96 | 4,379.83 | 0.29 | 224,089.94 | zero cached tokens reported |
| 128K (131072) | 32.97 | 3,975.43 | 0.36 | 358,795.66 | zero cached tokens reported |
| 256K (262144) | 78.68 | 3,331.96 | 0.48 | 542,000.58 | zero cached tokens reported |
