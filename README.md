# spark-ernie55

Standalone vLLM + TileLang runtime for serving **`baidu/ERNIE-5.5-Flash-Preview`** at TP2 on two **NVIDIA DGX Spark (GB10, SM121 / ARM64)** nodes connected over direct ConnectX-7 RoCE.

## Highlights

Builds from scratch on top of the public `vllm/vllm-openai` ARM64 image with no external private base images required (`CUDA 13.5.37` SBSA, `cuBLAS 13.10.0.20`, `sm_121a`-rebuilt vLLM & FlashInfer extensions, patched `NCCL 2.30.7`, `TileLang 0.1.16`, `SparkNet 0.9.4`, and `overlay/vllm/` rev `8f3312602`).

| Subsystem | Implementation | Key Result |
| --- | --- | --- |
| **Zero-SM RoCE DirectMesh** | `SparkNet v0.9.4` (`896 MiB` UMA slab, `ROCE_MESH_OP_P2P_TP2`, 1-kernel decode `oneshot_allreduce`, `CPU 19/18/9` proxy isolation, CX7-pinned ZMQ RPC) | Zero GPU-SM collective overhead; hides `~40 ms` MoE RS wire transfer behind Own-Window `W2` |
| **Packed-FP4 MoE & L2 Combine** | `TileLang 0.1.16` SMEM TMA `moe_ws_gate_up_fused_2bit` (`BM=96, BN=256`) + persistent 48-SM `moe_w2_l2_ticket_2bit` (`group_sb=2` + `16K+` 2-window RS) + rank-local `fc1` | Eliminates `moe_combine`, `-1.53 GiB`/rank workspace, `4,734 tok/s` unlocked (`4,573 tok/s` @ `2.2 GHz`) prefill |
| **HCA SP Full-Heads & DSA** | Rank-local `M/2` `64-head` HCA with `192`-row (`12 MiB`) L2 `o_proj` strip interleaving + cyclic SP DSA indexer + threshold FlashIndexer (`>= 262K`, `0-ULP` below) | `8.9x` less HCA RoCE, zero VHA/`wo_b` RDMA, exact 64-head DSA verified through `1,048,576` tokens |
| **Native `sm_121a` CUDA Suite** | `76` zero-spill (`STACK=0, LOCAL=0`) AOT kernels in `csrc/ernie55_sm121_ops.cu`: `24 KiB` `4-CTA/SM` double-buffered 4-stream `mHC` + CUDA 13.5 `PDL`, router, MXFP8/FP8 casts | `101.7%` dual-roofline `4K` prefill, `0-ULP` batch-invariant `M <= 64` verify (`0.000000 max_dlp`) |
| **Speculative Decoding** | In-checkpoint `DSpark` (`gamma=7`, SM120 TMA `MXFP8xMXFP4` draft/Markov heads, block verify) + `C=1` lossless 1-Split Dynamic Y-Tree + `CopyDrafter` (`max_drafts=31`) | `structured C=8` `631-637 tok/s`, `copy-edit C=1` `242.9 tok/s`; target `lm_head` untouched (`KL = 0`) |
| **1M KV Pool & NVMe Offload** | `19.00 GiB`/rank SM120 `fp8_ds_mla` KV (`1.85M` concurrent-prefill / `3.08M` steady tokens @ `1M`), `256`-token superblock prefix-cache hashing, optional `128 GiB` `O_DIRECT` NVMe ARC tier | `542K tok/s` warm GPU replay @ `256K` (`0.48 s`), `48.5x` NVMe reload @ `64K`, `~7.3 GiB` steady head UMA |
| **Lossless GLP v1-v4 Steering** | Zero-spill `H=4096` TileLang projection ([`msuiche/weightless`](https://github.com/msuiche/weightless) spec v1-v4, adapted from [`spark-ds41f`](https://github.com/christopherowen/spark-ds41f): `hc_fold_pre_engram`, ReLU clamp, cryptographic KV prefix-cache salt) + bundled `EN+ZH+KO` & `EN+ZH` v4 `.gguf` vectors | Co-serves `0-ULP` stock `ERNIE-5.5-Flash-Preview` and `ERNIE-5.5-Flash-Preview-weightless` on one engine |

Wave-by-wave engineering history, kernel timings, and rejected experiments are documented in [docs/README.md](docs/README.md), [docs/kernel-map.md](docs/kernel-map.md), and [docs/rejected.md](docs/rejected.md).

## Verified TP2 Benchmarks (2× DGX Spark GB10)

### SparkModelBench Protocol 4 + Full-Features Suite (`v0.5.4`, `2,200 MHz` GPU / `3,000 MHz` CPU House Protocol, `ENABLE_FLASHINDEXER=0`, `1M` Context)

Measured on standalone public release [`spark-ernie55:v0.5.4`](https://github.com/lastingchild/spark-ernie55/releases/tag/v0.5.4) (`219b862a`, `sha256:fe74ad05031bebcc13daaecbeaa26fc5a1ed31a022f354e079064c1afbaf9010`, `DEV_TREE=0 ENABLE_FLASHINDEXER=0`, GLP v4 dual-serving active, `KV_CACHE_MAX_BYTES=19.00 GiB`) under Enntity's DGX Spark house protocol (**`2,200 MHz` GPU ceiling** `nvidia-smi -lgc 0,2200` + **`3,000 MHz` Cortex-X925 CPU cap**, `performance` governor) using [`Enntity/sparkmodelbench`](https://github.com/Enntity/sparkmodelbench) (**Protocol 4**, `suite 736e3fdae0b8`, `TP=2 · 256 GB Class`, [PR #193](https://github.com/Enntity/sparkmodelbench/pull/193), [session log](docs/sessions/2026-12-24-v054-sparkmodelbench-protocol4-2200mhz.md)):

| Pillar / Check | Score / Status | `v0.5.4` Measured Result (`2,200 MHz` GPU / `3,000 MHz` CPU, `ENABLE_FLASHINDEXER=0`) | `v0.5.1` (`2,200 MHz`, Protocol 4) |
| --- | ---: | --- | --- |
| **SparkIndex Composite** | **`99.1 / 100.0`** | **`99.0653` exact** (#1 on `ERNIE-5.5-Flash`, #1 `2,200 MHz`-capped run across 249 entries) | `98.5` (`98.5482`, `+0.52` pts) |
| **RigMark Quality (Protocol 4)** | **`24.6 / 25.0`** | **`12 / 12` (`100%`) passed live** in **`397.3 s`** (`go-worker-pool` `106.9 s`, `statement-redact` `74.3 s`) | `24.5` (`12/12` regraded, `466.4 s`) |
| **Fidelity (Needles + NLL)** | **`20.0 / 20.0`** | **`24 / 24` needles** (`16K-128K`) in **`101.22 s`** · NLL `1.36893` short / `0.61749` 32K / **`0.94308` overall** (`0` non-finite) | `20.0` (`24/24` in `103.87 s`, `0.94388`) |
| **Staggered C4 (`4×16K`, `400` tok)** | **`19.7 / 20.0`** | **`30.65 s` median wall** (`31.22 / 30.54 / 30.65 s`), **`0.69-0.73 s`** max visible gap, `4/4` complete | `19.4` (`31.31 s` wall, `0.72 s` gap) |
| **Prefill (`8K-256K` Cold + Replay)** | **`14.8 / 15.0`** | Cold (`9.0/9.0`, `0` cached): **`4,448 / 4,573 / 4,380 / 3,975 / 3,332 tok/s`** · Replay: `0.27-0.48 s` (up to **`542.0K tok/s`**) | `14.6` (`4,438 / 4,464 / 4,268 / 3,871 / 3,255`) |
| **Decode (`T=0, effort=low`)** | **`11.9 / 12.0`** | **`90.87` `code`** · **`46.43` `prose`** · **`114.98 tok/s` `structured`** (`15 / 15` gates passed, GLP dual-serving active) | `12.0` (`91.48 / 46.80 / 115.50`, single-model) |
| **Concurrency (`C=1/2/4/8` `code`)** | **`8.0 / 8.0`** | **`67.61 / 98.54 / 147.23 / 219.64 tok/s`** aggregate (peak `C=8` round **`250.0 tok/s`**, `0.27-0.51 s` TTFT) | `8.0` (`68.22 / 98.15 / 138.43 / 236.53`) |
| **Full-Features Capabilities** | **`5 / 5` PASS** | `text` · `chat` · `tools` · `reasoning` (`default`/`low`/`medium`/`high`/`off`) · **`context` (`1,048,575 + 1 = 1M` exact DSA)** | `text` & `tools` only (historical) |

---

The **sparkDash** full-suite numbers below were measured with `tools/bench_sparkdash_protocol.py` (clean state, clocks unlocked: GPU `3,003 MHz`, CPU big cores `3.9 GHz`, `performance` governor, thermally gated `GPU <= 60°C, CPU <= 70°C`, default `1M` context) using `scripts/tp2.sh` defaults (`--load-format direct --moe-backend tilelang --kv-cache-dtype fp8 --max-model-len 1048576 --max-num-batched-tokens 16896 --max-num-seqs 8 --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enable_adaptive_verification":true,"rejection_sample_method":"block"}'`). `PrefillBench` (`n=3/3/3/3/2/2`) was refreshed on **`v0.5.3` (`8f3312602` / `2026-12-24` Wave 8, `KV_CACHE_MAX_BYTES=19.00 GiB`)**; `DecodeBench` (`maxTokens=2048`, `--min-decode-samples 10` reporting both `avg/med`: `C=1` `n=10`, `C=2` `n=5` / `10` streams, `C=4, 8` `n=3`) was measured on **`758b74bac` (`v0.4.6`, `2026-12-14`; verified `0%` decode regression on `v0.5.3`: `structured` `144.8/247.3/389.3/635.1`, `code` `93.4/127.9/190.9/282.7`, `prose` `47.2/73.1/117.7/169.5 tok/s`)**.

### Prefill Throughput (`sparkDash PrefillBench`, uncalibrated `prompt_tokens / TTFT`, `v0.5.3` Wave 8 / `8f3312602`, `1M` context)

| Context | Prompt Tokens | Avg / Median TTFT | Prefill Throughput (Raw / Calibrated) | Wave 7 (`v0.5.2`) / Wave 6 (`v0.5.1`) Base | Repeats |
| --- | ---: | ---: | ---: | ---: | :---: |
| **4K** | `3,956` | `0.916 / 0.910 s` | **`4,320.8`** (`med 4,348.8`) / **`5,646.8 tok/s`** | `4,280.4` (**`+0.9%`**, `med +1.9%`) / `4,148.6` (**`+4.2%`**) | 3 |
| **8K** | `7,889` | `1.715 / 1.714 s` | **`4,599.8`** (`med 4,603.2`) / **`5,259.0 tok/s`** | `4,595.1` (`+0.1%`, `med >4,600`) / `4,534.6` (**`+1.4%`**) | 3 |
| **16K** | `15,732` | `3.323 / 3.316 s` | **`4,734.1`** (`med 4,744.5`) / **`5,061.6 tok/s`** | `4,695.8` (**`+0.8%`**, `-27 ms`) / `4,621.4` (**`+2.4%`**, `-81 ms`) | 3 |
| **32K** | `31,441` | `6.654 / 6.660 s` | **`4,725.3`** (`med 4,721.2`) / **`4,883.1 tok/s`** | `4,649.4` (**`+1.6%`**, `-108 ms`) / `4,567.6` (**`+3.5%`**, `-230 ms`) | 3 |
| **64K** | `62,836` | `13.710 / 13.710 s` | **`4,583.3`** / **`4,656.3 tok/s`** | `4,518.9` (**`+1.4%`**, `-195 ms`) / `4,443.2` (**`+3.2%`**, `-432 ms`) | 2 |
| **128K** | `125,649` | `29.996 / 29.996 s` | **`4,188.9`** / **`4,219.1 tok/s`** | `4,127.2` (**`+1.5%`**, `-448 ms`) / `4,060.7` (**`+3.2%`**, `-947 ms`) | 2 |

### Decode Throughput (`sparkDash DecodeBench`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `C=1/2 n=10/5 avg · C=4/8 n=3`, DSpark `k=7` + `C=1` Y-Tree, `758b74bac` / `v0.4.6`, `1M` context)

| Prompt Type | `C=1` | `C=2` (per-stream / agg) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) · ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`149.4 tok/s`** | `128.4` / **`255.3 tok/s`** | `97.1` / **`385.1 tok/s`** | `76.8` / **`615.2 tok/s`** (`med 641.2`, `8/8`) | `171.8 / 178.8 ms` · `53.0 / 58.0 ms` |
| **`code`** | **`93.5 tok/s`** | `71.4` / **`132.2 tok/s`** | `50.7` / **`194.6 tok/s`** | `38.0` / **`283.2 tok/s`** (`med 284.2`, `8/8`) | `182.3 / 187.8 ms` · `58.0 / 65.0 ms` |
| **`prose`** | **`47.1 tok/s`** | `40.2` / **`75.6 tok/s`** | `31.8` / **`115.6 tok/s`** | `24.8` / **`175.5 tok/s`** (`med 172.8`, `8/8`) | `178.9 / 182.7 ms` · `48.0 / 56.0 ms` |

> *ITL = inter-chunk SSE verify-step latency under DSpark speculative decoding (`k=7`, `SPARK_ERNIE_TREE_VERIFY=1` at `C=1`). Under `T=1.0, top_p=0.95` with `--min-decode-samples 10` on `758b74bac` (`v0.4.6`), `C=1` (`n=10` `avg/med`: `structured` `149.4 / 149.4` `sd=0.5`, `code` `93.5 / 94.1` `sd=4.5`, `prose` `47.1 / 47.3 tok/s` `sd=1.9`, lifting all three `C=1` cells over `v0.4.4` `145.5 / 92.5 / 45.2`) and `C=2` (`n=5`, `10` streams `agg avg/med`: `structured` `255.3 / 257.9`, `code` `132.2 / 130.7`, `prose` `75.6 / 75.4 tok/s`) are reported alongside `C=4/8` (`n=3`, `12/24` streams: `code C=8` `283.2` / `med 284.2`, `structured C=8` `615.2` / `med 641.2`, `prose C=8` `175.5 tok/s`). Full `v0.4.6` qualification is recorded in [docs/sessions/2026-12-14-v046-lossless-ytree-verify.md](docs/sessions/2026-12-14-v046-lossless-ytree-verify.md).*

### Memory & Integrity Verification

| Metric | Result |
| --- | --- |
| KV Cache Pool (`1M` default, `v0.5.3` Wave 8, `KV_CACHE_MAX_BYTES=19.00 GiB`) | **`1,851,068` guaranteed concurrent-prefill tokens (`~3.08M` steady decode/cache tokens)** (`19.00 GiB`, `1.77x` @ `1,048,576` / `3.53x` @ `524,288` with `896 MiB` DirectMesh + `MAX_NUM_BATCHED_TOKENS=16896` + `HCA_SP_FULL_HEADS=1`, downward coexistence clamp `ERNIE_NON_KV_RSS_GIB=87.0` + `MIN_STEADY_HEADROOM_GIB=7.2` + `1.50 GiB` cold-JIT margin + `256`-token alignment-boundary superblock prefix-cache hashing (`-60.3%..90.0%` hash entries); **`head` steady `7.27 GiB` (`free_memory=7.58 GiB`)**, **`worker` steady `8.59 GiB`**, `0 B` swap growth, `memguard=active`; `21.00 GiB` when `HCA_SP_FULL_HEADS=0`) |
| Y-Tree & Batch Invariance (`M <= 64`, `v0.5.3` post-stress) | `verify_ytree_decode` (`Gates 1-3` + `256`-block superblock prefix-cache reuse) & post-stress `verify_c4_m64` (`T1`-`T6` after `800K+` concurrent/odd-SP/preempted tokens): **`0.000000` `max_dlp`** across `C=1..4` and `seq > 512`; `T=1.0, top_p=0.95` 64-seed homogeneity `p=0.8332`, sequence NLL `z=0.28` (`loops=0`, `0 B` cubin spills, `0` post-readiness JIT warnings) |
| 3-Stage `quality_gate` (`v0.5.3` @ `1M`) | `tf-compare`: **`0.000000` MAE** (`0 / 22,218` argmax flips); `fidelity` (`51,278` tok): **`overall=0.943013`** (`dNLL=-0.000185 PASS`, `0` non-finite); `collect` (`256` tok): `exact=10/10`, `KL(p50/p95/max)=0.00000` (`76/76` SM121 symbols `STACK=0, LOCAL=0`, `0 B` spills across all cubins) |
| CopyDrafter `max_drafts=31` + Wire Bugfixes (`48e146bc1`) | `copy-edit C=1`: **`242.9 tok/s`** (`+9.4%` vs `Copy24` `222.0`); `/v1/chat/completions` & `/v1/messages` chunk-0 `prompt_tokens_details` + `/v1/completions echo=True` (`#1362`) `PASS`; `prompt_token_ids` boundary offsets (`#1338`) `1.00x PASS` |
| Threshold-Gated FlashIndexer & Mid-Flight Short Yield (`v0.5.0`, `1M`) | `< 262,144` (`<= 260,052` tok): `0` activations, 100% lossless (`10/10 exact`); `>= 262,144` (`284,925` tok): both TP ranks activate cleanly (**`3,292.4 tok/s`**, `+12.4%`, `285K` needle `PASS`). Mid-flight short requests injected during a running `285K` prefill preempt cleanly (40-tok chat `7.91 s`, 1.5K needle `7.91 s`, `PASS`) |
| NVMe KV Offload (`O_DIRECT`, `128 GiB`/node, `ARC`, `16K` min, `bc9b3c35b` baseline) | 4K (`<16K`): `0 B` written; 64K (`65,462` tok) after GPU cache reset: **`0.497 s` TTFT (`131,671 tok/s`, `48.5×` vs cold)**, 7-digit needle **`ok=True`** |
| Upstream OpenRouter `T=0` Parity (`baidu/ernie-5.5-flash-preview`, `bc9b3c35b` baseline) | **7/10 prompts** match upstream character-for-character from token 0 (`30–669` consecutive chars: `code_3` `669`, `en_short_2` `236`, `code_1` `167`, `ko_short_2` `70`, `en_short_1` `56`, `ko_long_2` `55`, `ko_long_1` `30`); the other 3 (`ko_short_1`, `en_long_1`, `code_2`) are bimodal token-0 splits between `'The'`/`'We'` (`98.8–99.9%` combined mass) where OpenRouter itself flips between `'The'` and `'We'` across identical `T=0` calls |
| Long-Context Needles & `sanity.py` (`bc9b3c35b` baseline) | `16K / 64K / 128K` needles `3/3 PASS`; `bond` (`77.3 tok/s`), `vat_rate`, `depreciation`, `korean`, `arith` PASS (all outputs accurate) |

### Serving, CopyDrafter & NVMe Offload Upgrades (`90cfef373`)

Measured on `90cfef373` (`overlay/VLLM_REV=90cfef373`, `2026-11-30`, clocks unlocked `3,003 MHz` / `performance` governor, thermal-gated):

| Workload | Result (`90cfef373`) | Notes |
| --- | --- | --- |
| Multi-Prefill (`bench_concurrency_stress.py`, `v0.5.3`) | `1x8K` **`4,458.5`** · `2x8K` **`4,374.3`** · `4x4K` **`4,160.3`** · `3x5,123` odd SP **`4,141.6 tok/s`** (`17/17` needles) | Windowed `group_sb=2` MoE `W2` + mid-`W2` RDMA doorbell + HCA L2 strips + `24 KiB` `mHC` `PDL`, `2x4K T=0` parity `PASS` |
| CopyDrafter (`bench_copy_drafter.py`, `T=0`, `150bd89cc`, `1M`) | `code_edit_4k` **`154.9`** (`71.7 ms`), `code_edit_16k` **`149.3`** (`72.8 ms`), `rag_quote_48k` **`133.1`**, `rag_quote_96k` **`125.3`**, `json_echo_4k` **`161.2 tok/s`** | `max_drafts=24`, `min_match=16`, `64K` dense + `64`-stride sparse middle scan + `num_splits_eff` (`cpb=22`) |
| Mixed Decode + Long Prefill (`bench_concurrency_stress.py`, `v0.5.3`, `1M`) | `C2+32K` ITL `p50`/`p95` **`587.9 / 637.9 ms`** (`56.0 dec`); `C4+64K` **`618.0 / 665.0 ms`** (`74.9 dec`, `2/2` needles `PASS`); Staggered `C4` (`4x16K`, `400` tok, `1s`) **`28.61–29.81 s`** (`mean 29.21 s`, `0.69 s` gap) | `MAX_NUM_SCHEDULED_TOKENS=2048`, `--prefill-yield short` + Wave 8 Windowed MoE `W2` RS & `24 KiB` `mHC` `PDL` |
| Heterogeneous Concurrency Stress (`bench_concurrency_stress.py`, `fc53ae0`) | `4×25K` needles **`4,232.5 tok/s`** (`+18.3%`, `4/4 PASS`), `2×100K` needles **`4,074.6 tok/s`** (`+14.0%`, `2/2 PASS`), 8-seq mixed chaos (`56K+28K+8K+4K` + 2 short QA + code + `thinking=true`: **`34.11 s` wall**, QA TTFT `0.15–0.49 s`, ITL max **`719.0 ms`**), `285K` (`>=262K` FI) + mid-flight preemption (**`3,292.4 tok/s`**, chat/1.5K yield `7.91 s`, `PASS`) | Verified `0` OOM / `0` errors / `0.000000 max_dlp` post-stress `verify_c4_m64`; `head` stress min `4.35 GiB -> 6.76 GiB` (`worker` `5.84 -> 8.08 GiB`) |
| NVMe Offload Reload & 4-Session Interleave | `STRICT=1` reload `8K / 16K / 32K`: **`0.121 / 0.129 / 0.170 s` (`12.5x–45.3x` speedup, `0.000000 max_dlp`)**; 4-session wall **`41.51 s` (`-42.6%`)**, **`99.17%` Turn-3 ext hit** | `store_threshold=2`, `min_offload_tokens=8192`, `wave_cap=64` (`8.76 GB/s` @ `64K`), `flock` orphan cleanup |
| Concurrency Sweep (`C=1..8`, 3-run mean) & `STRICT=1` Invariance | `C=1 / 2 / 4 / 8`: **`58.9 / 90.8 / 141.1 / 210.1 tok/s`**; `STRICT=1` `Sweep A1 (24/24 M=9..2048)` / `B-prose (4/4)` / `C-prose (6/6)`: **`0.000000 max_dlp`** | `C=1..4` verify exactness (`verify_c4_m64`: `0.000000 max_dlp`), `quality_gate pt<=64` `7/7` exact (`dPPL=-0.15%`) |

## Quickstart

### Prerequisites (both DGX Spark nodes)

- **UEFI Display Reserved Memory = `0.5 GB` (required for default `--gpu-memory-utilization 0.89`)**:
  - ERNIE 5.5 Flash TP2 loads `77.6 GiB` of weights per node alongside FP8 KV cache, `32` compact FULL CUDA graphs, and optional NVMe offload staging on GB10's shared UMA pool. The stock `4 GB` display carveout reduces OS-visible RAM by `3.5 GiB` and leaves insufficient headroom for `MEMGUARD_STARTUP_GIB=4`.
  - Enter UEFI setup (`sudo systemctl reboot --firmware-setup` with HDMI/KVM attached) and set **Advanced -> Advanced Menu -> Platform Configuration -> Display Reserved Memory** to **`0.5 GB`** on both nodes.
  - Verify after reboot:
    ```bash
    grep '^MemTotal:' /proc/meminfo
    # Expected with 0.5 GB carveout: ~129,168,xxx kB (~123.2 GiB)
    ```
  - If you cannot change the UEFI carveout (stock `~119.5 GiB` `MemTotal`), lower `GPU_MEM_UTIL` to `0.85`-`0.86` when launching `scripts/tp2.sh`.
- **Headless UMA host tuning (recommended via [`scripts/host-prep.sh`](scripts/host-prep.sh))**:
  - Disables OS GUI (`multi-user.target` / stops `display-manager`, reclaiming `~0.6 GiB`), disables desktop background daemons (`dgx-dashboard`, `snapd`, `cups`, `fwupd-refresh.timer`; avoids `~850 MiB` `dgx-dashboard` update spikes), and sets `vm.watermark_boost_factor=0` (prevents up to `0.87 GiB` `MemAvailable` under-reporting that causes false-positive `memguard` kills).
  - Audit or apply on both nodes (reversible via `revert`):
    ```bash
    ssh spark-head 'bash -s check' < scripts/host-prep.sh
    ssh spark-head 'sudo bash -s apply' < scripts/host-prep.sh
    ssh spark-worker 'sudo bash -s apply' < scripts/host-prep.sh
    ```
- **Direct ConnectX-7 RoCE link** configured between the two nodes (and `kho=off` kernel boot parameter on DGX OS kernel `7.0+` via `nvidia-spark-grub-kho`).

#### Verified Host Environment (Both Nodes Identical)

| Component | Verified Version / Setting |
| --- | --- |
| **OS / DGX OS** | Ubuntu `24.04.5 LTS` / DGX OS `7.6.0` |
| **Linux Kernel** | `7.0.0-1025-nvidia` (`kho=off`, `CmaTotal=0 kB`, `vm.watermark_boost_factor=0`) |
| **Host Services** | `multi-user.target` (GUI disabled), `dgx-dashboard` / `snapd` / `cups` disabled (`scripts/host-prep.sh`) |
| **UEFI / BIOS** | AMI `5.36_0ACUM028` (`2026-09-04`), Display Reserved Memory = `0.5 GB` (`MemTotal 123.18 GiB`) |
| **System Firmware (`fwupdmgr`)** | UEFI `0x02009e0f` / `0x00000519`, Embedded Controller `0x03000d07` |
| **NVIDIA Host Driver** | `580.178.04` (Driver CUDA `13.0`; container toolchain CUDA `13.5.37` SBSA) |
| **ConnectX-7 NIC Firmware** | `28.45.4028` (`mlx5_core`, composite `28.50.1002`) |
| **Container Runtime** | Docker `29.6.2` + NVIDIA Container Toolkit `1.20.2` |

### 1. Download the model checkpoint (both nodes)

Download `baidu/ERNIE-5.5-Flash-Preview` (~155 GiB) to the same path on both DGX Spark nodes (e.g. `$HOME/models/ERNIE-5.5-Flash-Preview`):

```bash
huggingface-cli download baidu/ERNIE-5.5-Flash-Preview \
  --local-dir "$HOME/models/ERNIE-5.5-Flash-Preview"
```

### 2. Build the standalone image

Directly on a DGX Spark node:

```bash
DOCKER_BUILDKIT=1 docker build -t spark-ernie55:8f3312602 --build-arg VLLM_REV=8f3312602 .
```

Or from an orchestrator host (builds on `HEAD` and streams to `WORKER`):

```bash
cp .env.local.example .env.local   # fill in your SSH hosts, CX7 IP, and model path
./scripts/build.sh spark-head --sync-to spark-worker
```

> **Tip**: Because `COPY overlay/vllm/` is placed near the end of the `runtime` stage, rebuilding after Python-only changes reuses all C++/CUDA builder layers and completes in seconds.

### 3. Reboot both nodes (recommended before serving)

Building and streaming a ~27 GiB Docker image leaves fragmented UMA pages, BuildKit/Docker daemon RSS, and swap usage behind. Reboot both nodes once after `host-prep.sh apply` and `build.sh` so both nodes boot cleanly into `multi-user.target` with `0 B` swap and unfragmented physical memory before launching with the default `MAX_MODEL_LEN=1048576` and `GPU_MEM_UTIL=0.89`:

```bash
ssh spark-head 'sudo systemctl reboot' && ssh spark-worker 'sudo systemctl reboot'
```

### 4. Serve ERNIE 5.5 at TP2

```bash
./scripts/tp2.sh up spark-ernie55:8f3312602
./scripts/tp2.sh status
./scripts/tp2.sh logs head
```

**With NVMe KV Cache Offloading (recommended for long-context reuse):**

```bash
# Create local NVMe directory on both nodes first: mkdir -p /var/tmp/ernie-kv-offload
KV_OFFLOAD_DIR=/var/tmp/ernie-kv-offload ./scripts/tp2.sh up spark-ernie55:8f3312602
```

Default serving knobs in `scripts/tp2.sh`: `SERVED_MODEL_NAME=ERNIE-5.5-Flash-Preview` (set `LEGACY_ERNIE_ALIAS=1` to optionally also accept the legacy `"ernie"` model ID), `MAX_MODEL_LEN=1048576` (`1M`), `GPU_MEM_UTIL=0.89` (`KV_CACHE_MAX_BYTES=19.00 GiB`), `ENABLE_FLASHINDEXER=1` with `FLASHINDEXER_MIN_KV_LEN=262144` (lossless exact 64-head indexing below `262,144` KV tokens; SM120 8->16 zero-padded FlashIndexer at `>= 262,144` tokens). Set `ENABLE_FLASHINDEXER=0` to disable FlashIndexer entirely, or `MAX_MODEL_LEN=524288` for a `524K` cap.

Defaults when `KV_OFFLOAD_DIR` is set: `128 GiB` NVMe pool per node (`KV_OFFLOAD_NVME_BYTES`), `256 MiB` CUDA-pinned 4 KiB-aligned staging buffer (`KV_OFFLOAD_STAGING_BYTES`, `789` slots, auto-reserved from the UMA KV budget), `wave_cap=64` async streaming, `O_DIRECT` I/O (zero page-cache bloat), `flock`-guarded stale pool cleanup on startup, `ARC` eviction (`KV_OFFLOAD_POLICY=arc`), `store_threshold=2` (`KV_OFFLOAD_STORE_THRESHOLD`), and `min_offload_tokens=8192` (`KV_OFFLOAD_MIN_TOKENS`). Startup memguard defaults to `4 GiB` (`MEMGUARD_STARTUP_GIB=4`) and steady memguard to `3 GiB`.

To disable speculative decoding, run `NO_SPEC=1 ./scripts/tp2.sh up`.

**With Weightless GLP (`spec_version = 1..4`) Dual-Model Steering:**

```bash
# Copy glp/*.gguf to the same host path on both nodes first (e.g. $HOME/models/)
WEIGHTLESS_STEER_PATH=$HOME/models/glp.ernie55-flash-en-zh-ko-GLP-v4-relu-fold-27-L11-37-a0.75.gguf \
WEIGHTLESS_STEER_MODEL=ERNIE-5.5-Flash-Preview-weightless \
./scripts/tp2.sh up spark-ernie55:8f3312602
```

When `WEIGHTLESS_STEER_PATH` is set (on the CLI or in `.env.local`), `scripts/tp2.sh` mounts the GGUF read-only into both TP2 containers and exposes `ERNIE-5.5-Flash-Preview-weightless` alongside `0-ULP` bit-identical stock `ERNIE-5.5-Flash-Preview` with isolated KV prefix-cache salts. By default, `WEIGHTLESS_STEER_GENERATION_DEFAULTS='{"temperature":0.6,"top_p":0.95}'` applies calibrated `T=0.6, top_p=0.95` sampling defaults only to requests targeting `WEIGHTLESS_STEER_MODEL` when the caller omits them, leaving stock `ERNIE-5.5-Flash-Preview` at its upstream `generation_config.json` defaults (`T=1.0, top_p=0.95`; pass `WEIGHTLESS_STEER_GENERATION_DEFAULTS=""` to disable, or `WEIGHTLESS_STEER_ALPHA` to override `glp.alpha_default`).

> **Container privileges**: `scripts/tp2.sh` runs containers with `--network=host`, `--ipc=host`, `--cap-add=IPC_LOCK`, `--ulimit=memlock=-1:-1`, and `/dev/infiniband` passthrough — required for direct ConnectX-7 RoCE/RDMA (`ibverbs` pinned memory registration), NCCL/sparknet collectives, and shared-memory IPC on GB10.

### 5. Verify & Benchmark

```bash
python3 tools/bench_sparkdash_protocol.py --url http://<api-host>:8100 --mode all --cool-nodes spark-head,spark-worker
python3 tools/bench_ernie.py --url http://<api-host>:8100 --cool-nodes spark-head,spark-worker
python3 tools/quality_gate.py collect --url http://<api-host>:8100 --max-tokens 256 --cool-nodes spark-head,spark-worker --out run.json
```

## Repository Layout

```text
spark-ernie55/
├── Dockerfile              # Multi-stage standalone build from public vllm/vllm-openai
├── LICENSE                 # MIT + NO CLAUDE License (MITNC-1.0)
├── LICENSE-MITNC-1.0       # MIT + NO CLAUDE License (MITNC-1.0)
├── LICENSE-APACHE-2.0      # Apache-2.0 (upstream / third-party code)
├── NOTICE                  # Upstream attributions & licensing scope
├── csrc/                   # Native SM121 (sm_121a) C++/CUDA custom ops (ernie55_sm121_ops.cu, 0 spills)
├── glp/                    # Validated GLP v4 projective steering GGUF vectors (~446 KB each)
├── requirements/           # Hash-locked CUDA 13.5 SBSA debs & CuTe DSL 4.7.1 wheels
├── patches/                # Minimal patch series for nccl, tilelang, tile_kernels, sparknet, flashinfer
├── overlay/                # vLLM Python overlay (371 files; see docs/overlay.md for upstream diff breakdown)
├── scripts/                # host-prep.sh, build.sh, tp2.sh, dev-sync.sh, sync-overlay.sh, sync-plugin.sh
└── tools/                  # Benchmarks, quality gate, refdump, op/trace profilers, kernel checks
```

## Development Workflow

Keep a local `vllm-ernie` git checkout for editing Python code:

1. Iterate live without rebuilding the image:
   ```bash
   ./scripts/dev-sync.sh
   DEV_TREE=1 ./scripts/tp2.sh up
   ```
2. Export clean commits back into `overlay/` and rebuild:
   ```bash
   ./scripts/sync-overlay.sh ~/repos/vllm-ernie
   ./scripts/build.sh --sync-to <worker>
   ```

## License & Attribution

This repository uses a mixed licensing structure to respect upstream licenses:

- **First-party code, SM121 kernels, scripts, tools, and documentation** (marked with `SPDX-License-Identifier: LicenseRef-MITNC-1.0`) are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-MITNC-1.0), a source-available license that grants MIT-style permissions to everyone except Anthropic, PBC and its affiliates/models. Using the Claude Code CLI solely as a local harness with non-Anthropic third-party or self-hosted models (without sending the code to Anthropic APIs/servers) is explicitly permitted.
- **Third-party / upstream code, packaging recipes, and patches** (`spark-ds41f`-derived `Dockerfile`/`requirements/` and GLP runtime adaptations `overlay/vllm/models/ernie5_5/{glp.py,tilelang_glp.py}` implementing [`msuiche/weightless`](https://github.com/msuiche/weightless) GLP spec v1-v4, `ds41-fast` prefill L2 discard / cyclic SP indexer adaptations, `overlay/vllm/` upstream base, `patches/nccl/`, `patches/sparknet*`, `patches/tilelang/`, `patches/tile_kernels/`, and upstream diff context) remain under their original licenses ([Apache License 2.0](LICENSE-APACHE-2.0), MIT, BSD-3-Clause).

See [NOTICE](NOTICE) for full upstream attributions (`christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `msuiche/weightless` / `weightle.ss`, `Mike7jaz` & `msuiche` GLP reference model cards, `knapcio/ds41-fast`, `local-inference-lab/vllm`, `vllm-project/vllm`, `baidu/ERNIE-5.5-Flash-Preview`, `tile-ai/tilelang`, `deepseek-ai/TileKernels`, `NVIDIA/nccl`, `NVIDIA/cutlass`, `flashinfer-ai/flashinfer`) and licensing scope details.
