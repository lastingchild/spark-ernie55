# spark-ernie55

Standalone vLLM + TileLang runtime for serving **`baidu/ERNIE-5.5-Flash-Preview`** at TP2 on two **NVIDIA DGX Spark (GB10, SM121 / ARM64)** nodes connected over direct ConnectX-7 RoCE.

## Highlights

- **Fully standalone Docker build**: builds from scratch on top of the public `vllm/vllm-openai` ARM64 nightly image — no external fork images required.
  - CUDA 13.5.37 SBSA toolchain + cuBLAS 13.10.0.20 (hash-verified `.deb`s)
  - vLLM native extensions (`_C_stable_libtorch`, `_moe_C_stable_libtorch`) rebuilt for `sm_121`
  - Patched NCCL 2.30.7 for `sm_121` (IB send-path fence + switchless ring)
  - Patched TileLang 0.1.15 (SM120/SM121 MXFP8/MXFP4) + DeepSeek TileKernels 2.0.0
  - `dgx-spark-networking` (sparknet) 0.5.0 one-shot RoCE collectives
  - ERNIE 5.5 Flash Preview vLLM Python overlay (`overlay/vllm/`, rev `d34b4d570`)
- **ERNIE 5.5 GB10 optimizations**:
  - TileLang MXFP4 W4A8 MoE (`prefill_block_M=96`, `num_stages=3`, `swizzle_panel=6`, cold-DRAM decode tiles) + HCA 37-layer 12-bit `packed_bf16` + L2 prefetch schedule
  - Fused SM120 TileLang HCA+QNorm/RoPE+VHA prefill (`hca_sm120.py`), zero-copy VHA recv, symmetric HCA RS overlap, direct `send_slot` DeepGEMM writes, and DSA indexer SP half-split
  - 72 MiB 0-SM async RoCE channel + single-batch overlap & SP Own-Half/Peer-Half 0-SM DBO
  - Prefill 1-CTA VHA + MoE 3-way inplace + DSA SP DBO + Decode MXFP8 cast fusion + certified unimodal multimax greedy verify
  - CopyDrafter (`max_drafts=16`) + SM120 adaptive verification + `TileLangConfidenceHead` + hybrid KV byte packing
  - Per-worker `O_DIRECT` NVMe KV cache offloading (`nvme_offload.py`, `128 GiB`/node, `1 GiB` pinned staging, `ARC`, `store_threshold=4`, `min_offload_tokens=16K`) for multi-node TP without page-cache bloat

## Verified TP2 Benchmarks (2× DGX Spark GB10)

Measured on `ERNIE-5.5-Flash-Preview` (`spark-ernie55:bc9b3c35b`, `2026-11-29`, clocks unlocked: GPU `3,003 MHz`, CPU big cores `3.9 GHz`, `performance` governor) using the **sparkDash** `PrefillBench` & `DecodeBench` suites with `--load-format direct --moe-backend tilelang --kv-cache-dtype fp8 --max-model-len 524288 --max-num-batched-tokens 8448 --max-num-seqs 8 --gpu-memory-utilization 0.85 --compilation-config '{"max_cudagraph_capture_size": 64}' -e VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=sparse_mla_sm120_decode_dsv4 -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85 --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enable_adaptive_verification":true}'`:

### Prefill Throughput (`sparkDash PrefillBench`, calibrated `overheadMs=219.56 ms`)

| Context | Prompt Tokens | Median TTFT | Prefill Throughput | Repeats |
| --- | ---: | ---: | ---: | :---: |
| **4K** | `4,130` | `1.206 s` | **`4,185.2 tok/s`** | 3 |
| **8K** | `8,226` | `2.236 s` | **`4,079.1 tok/s`** | 3 |
| **16K** | `16,414` | `4.373 s` | **`3,951.7 tok/s`** | 3 |
| **32K** | `32,801` | `8.913 s` | **`3,772.9 tok/s`** | 3 |
| **64K** | `65,571` | `18.618 s` | **`3,564.0 tok/s`** | 2 |
| **128K** | `131,104` | `41.319 s` | **`3,190.0 tok/s`** | 2 |

### Decode Throughput (`sparkDash DecodeBench`, `maxTokens=400`, `T=1.0`, DSpark `k=7`)

**`thinking=false` (direct output, `enable_thinking=false`):**

| Prompt Type | `C=1` | `C=2` (per-stream / agg) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1→200`) | **`135.2 tok/s`** | `116.4` / **`232.8 tok/s`** | `96.5` / **`385.9 tok/s`** | `75.4` / **`603.3 tok/s`** (`8/8`) | `178.2 ms` / `57.9 / 63.1 ms` |
| **`code`** | **`78.1 tok/s`** | `54.6` / **`103.3 tok/s`** | `44.5` / **`172.8 tok/s`** | `32.5` / **`242.5 tok/s`** (`8/8`) | `220.6 ms` / `60.0 / 66.7 ms` |
| **`prose`** | **`42.0 tok/s`** | `35.5` / **`69.9 tok/s`** | `31.5` / **`122.8 tok/s`** | `23.7` / **`177.0 tok/s`** (`8/8`) | `220.0 ms` / `49.0 / 58.0 ms` |

**`thinking=true` (reasoning enabled, `T=1.0`):**

| Prompt Type | `C=1` | `C=2` (per-stream / agg) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1→200`) | **`60.4 tok/s`** | `67.7` / **`127.2 tok/s`** | `63.4` / **`182.9 tok/s`** | `49.8` / **`312.9 tok/s`** (`8/8`) | `181.5 ms` / `55.0 / 63.9 ms` |
| **`code`** | **`34.1 tok/s`** | `28.3` / **`55.7 tok/s`** | `25.0` / **`95.5 tok/s`** | `19.0` / **`129.2 tok/s`** (`8/8`) | `249.9 ms` / `51.1 / 61.9 ms` |
| **`prose`** | **`35.2 tok/s`** | `33.9` / **`67.6 tok/s`** | `27.3` / **`106.7 tok/s`** | `21.7` / **`167.7 tok/s`** (`8/8`) | `185.0 ms` / `49.2 / 129.0 ms` |

> *ITL = inter-chunk SSE verify-step latency under DSpark speculative decoding (`k=7`). At `C=8`, ITL `p50`/`p95` is `93.8–134.4 ms` / `108.5–152.0 ms` (`thinking=false`) and `98.2–121.2 ms` / `116.1–139.6 ms` (`thinking=true`).*

### Memory & Integrity Verification

| Metric | Result |
| --- | --- |
| KV Cache Pool (`--gpu-memory-utilization 0.85`) | `2,187,434` tokens (`17.62 GiB`, `4.17×` @ `524,288` tok; `free_memory=8.07 GiB`, `memguard=active`) |
| NVMe KV Offload (`O_DIRECT`, `128 GiB`/node, `ARC`, `16K` min) | 4K (`<16K`): `0 B` written; 64K (`65,462` tok) after GPU cache reset: **`0.497 s` TTFT (`131,671 tok/s`, `48.5×` vs cold)**, 7-digit needle **`ok=True`** |
| `quality_gate` (`256` tok, vs `qg_tl_256`) | `mean_ppl 1.2315–1.2535` vs `1.2690` (**`dPPL -2.95%` to `-1.22%`**), back-to-back local `T=0` **`loops=0/10`**, shared-prefix `KL p50=0.00000 / p95=0.00916` (per-prompt mean `0.00000–0.02574`, `code_1` `256/256` exact) |
| Upstream OpenRouter `T=0` Parity (`baidu/ernie-5.5-flash-preview`) | **7/10 prompts** match upstream character-for-character from token 0 (`30–669` consecutive chars: `code_3` `669`, `en_short_2` `236`, `code_1` `167`, `ko_short_2` `70`, `en_short_1` `56`, `ko_long_2` `55`, `ko_long_1` `30`); the other 3 (`ko_short_1`, `en_long_1`, `code_2`) are bimodal token-0 splits between `'The'`/`'We'` (`98.8–99.9%` combined mass) where OpenRouter itself flips between `'The'` and `'We'` across identical `T=0` calls |
| Long-Context Needles & `sanity.py` | `16K / 64K / 128K` needles `3/3 PASS`; `bond` (`77.3 tok/s`), `vat_rate`, `depreciation`, `korean`, `arith` PASS (all outputs accurate) |

## Quickstart

### 1. Download the model checkpoint (both nodes)

Download `baidu/ERNIE-5.5-Flash-Preview` (~155 GiB) to the same path on both DGX Spark nodes (e.g. `$HOME/models/ERNIE-5.5-Flash-Preview`):

```bash
huggingface-cli download baidu/ERNIE-5.5-Flash-Preview \
  --local-dir "$HOME/models/ERNIE-5.5-Flash-Preview"
```

### 2. Build the standalone image

Directly on a DGX Spark node:

```bash
DOCKER_BUILDKIT=1 docker build -t spark-ernie55:d34b4d570 --build-arg VLLM_REV=d34b4d570 .
```

Or from an orchestrator host (builds on `HEAD` and streams to `WORKER`):

```bash
cp .env.local.example .env.local   # fill in your SSH hosts, CX7 IP, and model path
./scripts/build.sh spark-head --sync-to spark-worker
```

> **Tip**: Because `COPY overlay/vllm/` is placed near the end of the `runtime` stage, rebuilding after Python-only changes reuses all C++/CUDA builder layers and completes in seconds.

### 3. Serve ERNIE 5.5 at TP2

```bash
./scripts/tp2.sh up spark-ernie55:d34b4d570
./scripts/tp2.sh status
./scripts/tp2.sh logs head
```

**With NVMe KV Cache Offloading (recommended for long-context reuse):**

```bash
# Create local NVMe directory on both nodes first: mkdir -p /var/tmp/ernie-kv-offload
KV_OFFLOAD_DIR=/var/tmp/ernie-kv-offload ./scripts/tp2.sh up spark-ernie55:d34b4d570
```

Defaults when `KV_OFFLOAD_DIR` is set: `128 GiB` NVMe pool per node (`KV_OFFLOAD_NVME_BYTES`), `1 GiB` CUDA-pinned 4 KiB-aligned staging buffer (`KV_OFFLOAD_STAGING_BYTES`), `O_DIRECT` I/O (zero page-cache bloat), `ARC` eviction (`KV_OFFLOAD_POLICY=arc`), `store_threshold=4` (`KV_OFFLOAD_STORE_THRESHOLD`), and `min_offload_tokens=16384` (`KV_OFFLOAD_MIN_TOKENS`). Startup memguard defaults to `4 GiB` (`MEMGUARD_STARTUP_GIB=4`) and steady memguard to `3 GiB`.

To disable speculative decoding, run `NO_SPEC=1 ./scripts/tp2.sh up`.

### 4. Verify & Benchmark

```bash
python3 tools/bench_sparkdash_protocol.py --url http://<api-host>:8100 --mode all --thinking both
python3 tools/bench_ernie.py --url http://<api-host>:8100
python3 tools/quality_gate.py collect --url http://<api-host>:8100 --max-tokens 256 --out run.json
```

## Repository Layout

```text
spark-ernie55/
├── Dockerfile              # Multi-stage standalone build from public vllm/vllm-openai
├── LICENSE                 # Apache-2.0
├── NOTICE                  # Upstream attributions
├── requirements/           # Hash-locked CUDA 13.5 SBSA debs & CuTe DSL 4.7.1 wheels
├── patches/                # Minimal patch series for nccl, tilelang, tile_kernels, sparknet
├── overlay/                # vLLM Python overlay (vllm/, requirements/cuda.txt, deleted.txt, VLLM_REV)
├── scripts/                # build.sh, tp2.sh, dev-sync.sh, sync-overlay.sh, sync-plugin.sh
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

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for full upstream attributions (`christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `local-inference-lab/vllm`, `baidu/ERNIE-5.5-Flash-Preview`, `tile-ai/tilelang`, `deepseek-ai/TileKernels`, `NVIDIA/nccl`, `NVIDIA/cutlass`).
