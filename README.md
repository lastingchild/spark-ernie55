# spark-ernie55

Standalone vLLM + TileLang runtime for serving **`baidu/ERNIE-5.5-Flash-Preview`** at TP2 on two **NVIDIA DGX Spark (GB10, SM121 / ARM64)** nodes connected over direct ConnectX-7 RoCE.

## Highlights

- **Fully standalone Docker build**: builds from scratch on top of the public `vllm/vllm-openai` ARM64 nightly image — no external fork images required.
  - CUDA 13.5.37 SBSA toolchain + cuBLAS 13.10.0.20 (hash-verified `.deb`s)
  - vLLM native extensions (`_C_stable_libtorch`, `_moe_C_stable_libtorch`) rebuilt for `sm_121`
  - Patched NCCL 2.30.7 for `sm_121` (IB send-path fence + switchless ring)
  - Patched TileLang 0.1.15 (SM120/SM121 MXFP8/MXFP4) + DeepSeek TileKernels 2.0.0
  - `dgx-spark-networking` (sparknet) 0.5.0 one-shot RoCE collectives
  - ERNIE 5.5 Flash Preview vLLM Python overlay (`overlay/vllm/`, rev `fe07a200c`)
- **ERNIE 5.5 GB10 optimizations**:
  - TileLang MXFP4 W4A8 MoE (`prefill_block_M=96`, `num_stages=3`, `swizzle_panel=6`, cold-DRAM decode tiles) + HCA 37-layer 12-bit `packed_bf16` + L2 prefetch schedule
  - Fused SM120 TileLang HCA+QNorm/RoPE+VHA prefill (`hca_sm120.py`), zero-copy VHA recv, symmetric HCA RS overlap, direct `send_slot` DeepGEMM writes, and DSA indexer SP half-split
  - 72 MiB 0-SM async RoCE channel + single-batch overlap & SP Own-Half/Peer-Half 0-SM DBO
  - Prefill 1-CTA VHA + MoE 3-way inplace + DSA SP DBO + Decode MXFP8 cast fusion + certified unimodal multimax greedy verify + batch-invariant `M <= 64` verify (`T1`–`T6`)
  - CopyDrafter (`max_drafts=16`) + SM120 adaptive verification (`DEAD_ROWS_TAU=0.15` default, ERNIE 7-step IRLS warm prior `slope=0.60`, `refit=50`) + `TileLangConfidenceHead` + hybrid KV byte packing
  - Per-worker `O_DIRECT` NVMe KV cache offloading (`nvme_offload.py`, `128 GiB`/node, `1 GiB` pinned staging, `ARC`, `store_threshold=4`, `min_offload_tokens=16K`) for multi-node TP without page-cache bloat

## Verified TP2 Benchmarks (2× DGX Spark GB10)

Measured on `ERNIE-5.5-Flash-Preview` (`vllm-ernie` `fe07a200c`, `overlay/VLLM_REV=fe07a200c` over `spark-ernie55:d34b4d570` runtime, `2026-11-29`, clocks unlocked: GPU `3,003 MHz`, CPU big cores `3.9 GHz`, `performance` governor) using `tools/bench_sparkdash_protocol.py --mode all` (**sparkDash** `PrefillBench` & `DecodeBench` protocols) with `--load-format direct --moe-backend tilelang --kv-cache-dtype fp8 --max-model-len 524288 --max-num-batched-tokens 8448 --max-num-seqs 8 --gpu-memory-utilization 0.85 --compilation-config '{"max_cudagraph_capture_size": 64}' -e VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=sparse_mla_sm120_decode_dsv4 -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85 --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enable_adaptive_verification":true}'` and `--kv-transfer-config` (`NVMeOffloadingSpec`, `128 GiB`/node):

### Prefill Throughput (`sparkDash PrefillBench`, uncalibrated `prompt_tokens / TTFT`)

| Context | Prompt Tokens | Median TTFT | Prefill Throughput | Repeats |
| --- | ---: | ---: | ---: | :---: |
| **4K** | `3,956` | `1.174 s` | **`3,368.9 tok/s`** | 3 |
| **8K** | `7,889` | `2.170 s` | **`3,635.7 tok/s`** | 3 |
| **16K** | `15,732` | `4.301 s` | **`3,658.1 tok/s`** | 3 |
| **32K** | `31,441` | `8.671 s` | **`3,626.2 tok/s`** | 3 |
| **64K** | `62,836` | `18.094 s` | **`3,472.7 tok/s`** | 2 |
| **128K** | `125,649` | `40.005 s` | **`3,140.8 tok/s`** | 2 |

### Decode Throughput (`sparkDash DecodeBench`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `n=3` median, DSpark `k=7`)

| Prompt Type | `C=1` | `C=2` (per-stream / agg) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) · ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1→200`) | **`137.7 tok/s`** | `117.3` / **`234.6 tok/s`** | `94.5` / **`378.1 tok/s`** | `73.8` / **`590.1 tok/s`** (`8/8`) | `185.4 / 186.2 ms` · `57.8 / 64.9 ms` |
| **`code`** | **`86.7 tok/s`** | `63.9` / **`118.2 tok/s`** | `47.6` / **`176.1 tok/s`** | `34.6` / **`264.3 tok/s`** (`8/8`) | `225.4 / 258.5 ms` · `62.6 / 70.0 ms` |
| **`prose`** | **`43.3 tok/s`** | `35.8` / **`71.0 tok/s`** | `29.1` / **`107.3 tok/s`** | `22.1` / **`163.1 tok/s`** (`8/8`) | `216.8 / 220.4 ms` · `50.5 / 64.1 ms` |

> *ITL = inter-chunk SSE verify-step latency under DSpark speculative decoding (`k=7`). At `C=8`, ITL `p50`/`p95` is `97.8–154.1 ms` / `115.5–175.8 ms`.*

### Memory & Integrity Verification

| Metric | Result |
| --- | --- |
| KV Cache Pool (`--gpu-memory-utilization 0.85`) | `2,154,820` tokens (`17.33 GiB`, `4.11×` @ `524,288` tok with `1 GiB` pinned NVMe offload staging; `free_memory=7.15 GiB`, `memguard=active`) |
| Batch Invariance (`M <= 64`) | `verify_c4_m64` (`T1`–`T6`): `0.000000` `max_dlp` across `C=1..4` and `tau=0/0.15/0.25` (`100% exact`) |
| `quality_gate` (`256` tok, `fe07a200c` vs `tau=0` baseline) | `exact=10/10`, `mean_ppl=1.2913` (`dPPL=+0.00%`), `KL(p50/p95/max)=0.00000/0.00000/0.00000` (`n=2408 tok`, `loops=0/10`) |
| NVMe KV Offload (`O_DIRECT`, `128 GiB`/node, `ARC`, `16K` min, `bc9b3c35b` baseline) | 4K (`<16K`): `0 B` written; 64K (`65,462` tok) after GPU cache reset: **`0.497 s` TTFT (`131,671 tok/s`, `48.5×` vs cold)**, 7-digit needle **`ok=True`** |
| Upstream OpenRouter `T=0` Parity (`baidu/ernie-5.5-flash-preview`, `bc9b3c35b` baseline) | **7/10 prompts** match upstream character-for-character from token 0 (`30–669` consecutive chars: `code_3` `669`, `en_short_2` `236`, `code_1` `167`, `ko_short_2` `70`, `en_short_1` `56`, `ko_long_2` `55`, `ko_long_1` `30`); the other 3 (`ko_short_1`, `en_long_1`, `code_2`) are bimodal token-0 splits between `'The'`/`'We'` (`98.8–99.9%` combined mass) where OpenRouter itself flips between `'The'` and `'We'` across identical `T=0` calls |
| Long-Context Needles & `sanity.py` (`bc9b3c35b` baseline) | `16K / 64K / 128K` needles `3/3 PASS`; `bond` (`77.3 tok/s`), `vat_rate`, `depreciation`, `korean`, `arith` PASS (all outputs accurate) |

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
DOCKER_BUILDKIT=1 docker build -t spark-ernie55:fe07a200c --build-arg VLLM_REV=fe07a200c .
```

Or from an orchestrator host (builds on `HEAD` and streams to `WORKER`):

```bash
cp .env.local.example .env.local   # fill in your SSH hosts, CX7 IP, and model path
./scripts/build.sh spark-head --sync-to spark-worker
```

> **Tip**: Because `COPY overlay/vllm/` is placed near the end of the `runtime` stage, rebuilding after Python-only changes reuses all C++/CUDA builder layers and completes in seconds.

### 3. Serve ERNIE 5.5 at TP2

```bash
./scripts/tp2.sh up spark-ernie55:fe07a200c
./scripts/tp2.sh status
./scripts/tp2.sh logs head
```

**With NVMe KV Cache Offloading (recommended for long-context reuse):**

```bash
# Create local NVMe directory on both nodes first: mkdir -p /var/tmp/ernie-kv-offload
KV_OFFLOAD_DIR=/var/tmp/ernie-kv-offload ./scripts/tp2.sh up spark-ernie55:fe07a200c
```

Defaults when `KV_OFFLOAD_DIR` is set: `128 GiB` NVMe pool per node (`KV_OFFLOAD_NVME_BYTES`), `1 GiB` CUDA-pinned 4 KiB-aligned staging buffer (`KV_OFFLOAD_STAGING_BYTES`), `O_DIRECT` I/O (zero page-cache bloat), `ARC` eviction (`KV_OFFLOAD_POLICY=arc`), `store_threshold=4` (`KV_OFFLOAD_STORE_THRESHOLD`), and `min_offload_tokens=16384` (`KV_OFFLOAD_MIN_TOKENS`). Startup memguard defaults to `4 GiB` (`MEMGUARD_STARTUP_GIB=4`) and steady memguard to `3 GiB`.

To disable speculative decoding, run `NO_SPEC=1 ./scripts/tp2.sh up`.

> **Container privileges**: `scripts/tp2.sh` runs containers with `--network=host`, `--ipc=host`, `--cap-add=IPC_LOCK`, `--ulimit=memlock=-1:-1`, and `/dev/infiniband` passthrough — required for direct ConnectX-7 RoCE/RDMA (`ibverbs` pinned memory registration), NCCL/sparknet collectives, and shared-memory IPC on GB10.

### 4. Verify & Benchmark

```bash
python3 tools/bench_sparkdash_protocol.py --url http://<api-host>:8100 --mode all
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
├── overlay/                # vLLM Python overlay (344 files; see docs/overlay.md for upstream diff breakdown)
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
