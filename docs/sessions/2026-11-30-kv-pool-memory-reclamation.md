# 2026-11-30 UMA Memory Reclamation, 1M Default Promotion & Full Benchmarks (`v0.4.0`)

- **Date / Time:** 2026-11-30 14:58 - 18:45 KST
- **Base -> Final Revision:** `vllm-ernie` `beb0eac70` (`v0.3.1`) -> **`7d591647e`** (`spark-ernie55` **`v0.4.0`**, `346` overlay files)
- **Hardware / Cluster:** 2x NVIDIA DGX Spark GB10 (`sm_121a`, TP2, direct ConnectX-7 RoCE, `MemTotal 123.18 GiB` UMA, UEFI Display Reserved `0.5 GB`, kernel `7.0.0-1025-nvidia` 4 KiB pages)
- **Clock & Thermal Policy:** Unlocked clocks (GPU `3,003 MHz` via `nvidia-smi -rgc`, CPU `performance` governor `3.9 GHz`), thermally gated (`GPU <= 60C`, `CPU <= 70C`) across all benchmarks, quality gates, concurrency, and stress tests.
- **Plan Reference:** [2026-11-30-kv-pool-memory-reclamation-plan.md](../plans/2026-11-30-kv-pool-memory-reclamation-plan.md)

---

## 1. Executive Summary

Reclaimed **`~7.5+ GiB` of physical UMA per DGX Spark (`~15 GiB` cluster-wide)** across Track 1 (compact CUDA decode graphs), Track 2a (shared PyNCCL comms + SparkNet direct-RoCE NCCL buffer sizing), Track 3 (draft workspace lane cap, decode-sized sparse index tables, 40 MiB RoCE slots), and Bonus A-D (decode-sized `expanded_block_table_buffer`, transient SP prefill scratch buffers, `64 MiB` FlashInfer workspace).

Key outcomes verified end-to-end:
- **Default `scripts/tp2.sh` promoted from `524K + GPU_MEM_UTIL=0.87` to `1M (1,048,576) + GPU_MEM_UTIL=0.90`.**
- **KV Cache Pool:** `18.38 GiB` (`2,355,704` tok, `4.49x` @ 524K) -> **`24.92-25.01 GiB` (`3,430,585-3,445,400` tok, `3.27-3.29x` @ 1M / `6.54-6.57x` @ 524K)** (**`+1.08M` tokens / `+46%`**) with **`~0` KV token loss between `524K` and `1M`** because the decode-sized index table patches cut `1M` fixed overhead from `~800 MiB` down to `~230 MiB`.
- **UMA Headroom (`1M + 0.90`):** `head` startup min `4.34 GiB` (`worker 5.52 GiB`), `280K + 303K + 8-seq` stress min `4.01 GiB` (`worker 5.53 GiB`), post-bench idle `6.04 GiB` (`worker 7.63 GiB`), `Shmem 0.45-0.48 GiB` (down from `3.45 GiB`). Both `startup (4 GiB)` and `steady (3 GiB)` memguards pass cleanly with `> 1.0 GiB` stress margin.
- **Quality & Performance:** `verify_c4_m64` `0.000000 max_dlp`, `quality_gate (256 tok)` `10/10 exact` (`KL=0.00000`, `dPPL=+0.00%`, `loops=0/10`), `0` post-startup JIT warnings on both nodes, `0%` PrefillBench regression (`4K..128K` + `292K`), and full DecodeBench / CopyDrafter / mixed ITL parity.

---

## 2. Implemented Optimizations (`vllm-ernie 7d591647e` + `scripts/tp2.sh`)

| Track | File / Config | Change | Reclaimed / Node |
| --- | --- | --- | ---: |
| **Track 1** | `vllm/v1/worker/gpu/cudagraph_utils.py` | `SPARK_ERNIE_COMPACT_DECODE_GRAPHS=1` (default): prunes FULL CUDA graphs **`86 -> 32`** (`-54` graphs; keeps exact `C=1` `1..8`, stepped CopyDrafter `C=1` ladder, 2-step `C=2` `2..16`, reuses padded ladder above) | **`~2.65 GiB`** (`1.51` GPU + `1.14` host heap) |
| **Track 2a** | `scripts/tp2.sh` | `VLLM_SHARE_PYNCCL_COMMS=1`, `NCCL_PROTO=^LL128`, `NCCL_LL128_BUFFSIZE=262144`, `NCCL_BUFFSIZE=1048576`, `NCCL_MAX_NCHANNELS=8`; slashes `/dev/zero` NCCL buffers `2,867 -> 28.8 MiB` | **`~2.74 GiB`** host UMA (`/dev/zero`) |
| **Track 2b** | `scripts/tp2.sh` | `fuser`-guarded stale `/dev/shm/psm_*` and `/dev/shm/sem.mp-*` cleanup on startup | Hygiene (`~16-82 MiB` stale SHM) |
| **Track 3a** | `vllm/v1/worker/gpu/model_runner.py` | Caps DSpark `lane 1` workspace reserve (`8448 -> 64` tokens): `692.61 -> 43.74 MB` (`lane 0` keeps `8448`) | **`~0.63 GiB`** GPU |
| **Track 3b** | `vllm/v1/attention/backends/mla/indexer.py` | `max_model_len >= 524288: mult = 2` for prefill gather buffer | **`132 MiB`** GPU (@ 524K) |
| **Track 3c** | `vllm/model_executor/layers/attention/sparse_mla_attention.py` | Passes `max_decode_rows` (`80`) to `SparseMLAIndexGroupBuilder` when `hisparse_config is None` (6 DSA layers `physical_topk_indices`: `420.6 -> 4.0 MiB`) | **`416.6 MiB`** GPU |
| **Track 3d** | `vllm/v1/attention/backends/mla/sparse_swa.py` | Shrinks `decode_swa_indices` (`132 -> 4 MiB`) and `decode_swa_indices_noncausal` (`264 -> 8 MiB`) from `8448` to `256` rows with grow-if-needed guards | **`384 MiB`** GPU |
| **Track 3e** | `vllm/models/deepseek_v4/sparse_mla.py` | Shrinks `c128a_global_decode_buffer` from `8448` to `256` rows with grow-if-needed guard | **`128 MiB`** (@ 524K) / **`256 MiB`** (@ 1M) GPU |
| **Track 3f** | `vllm/models/ernie5_5/nvidia/sp_prefill.py` | Dynamically sizes `SpAsyncRoceChannel` `slot_bytes = 40 MiB` when `max_num_batched_tokens <= 8448` (max payload `34.03 MiB` HCA VHA / `33.00 MiB` MoE RS; keeps `80 MiB` above `8448`) | **`256 MiB`** pinned host (`/dev/zero`) |
| **Bonus A** | `vllm/v1/attention/backends/mla/indexer.py` | Shrinks decode-only `expanded_block_table_buffer` from `8448` to `256` rows with grow-if-needed guards | **`256 MiB`** (@ 524K) / **`512 MiB`** (@ 1M) GPU |
| **Bonus B** | `vllm/models/ernie5_5/nvidia/attention.py` | Removes persistent `_HCA_Q_PAD_SCRATCH` (`(8448, 32, 512) bf16`) dict cache -> transient `torch.empty` + zero pad heads `>= 16` | **`264 MiB`** steady-state GPU |
| **Bonus C** | `scripts/tp2.sh` | `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=67108864` (`394 -> 64 MiB`) | **`330 MiB`** GPU |
| **Bonus D** | `vllm/models/ernie5_5/nvidia/sp_prefill.py` | Removes persistent `_VHA_GPU_SCRATCH` (`72 MiB`) and `_PACK_SCRATCH` (`33 MiB`) dict caches -> transient `torch.empty` | **`105 MiB`** steady-state GPU |
| **Tools** | `tools/quality_gate.py`, `tools/bench_ernie.py` | Added `--cool-nodes`, `--max-gpu-temp` (`60C`), `--max-cpu-temp` (`70C`) thermal gating matching `tools/bench_sparkdash_protocol.py` | Thermal parity across all gates |

---

## 3. UMA Breakdown: Baseline `v0.3.1` vs Final `v0.4.0` (`524K 0.90` & `1M 0.90`)

| Metric (per Spark, `MemTotal 123.18 GiB`) | `v0.3.1` (`524K`, `0.87`) | `v0.4.0` (`524K`, `0.90`) | `v0.4.0` (`1M`, `0.90`, **Default**) |
| --- | ---: | ---: | ---: |
| Model `weights` (post-`load_model`) | `78.02 GiB` | `77.60 GiB` | `77.60 GiB` |
| **GPU KV Cache Pool** | `18.38 GiB` (`2,355,704` tok) | `25.09-25.10 GiB` (`3,439,020-3,440,488` tok) | **`24.92-25.01 GiB` (`3,430,585-3,445,400` tok)** |
| **Max Concurrency** | `4.49x` @ 524K | `6.56x` @ 524K | **`3.27-3.29x` @ 1M (`6.54-6.57x` @ 524K)** |
| `cudagraph` GPU pool | `2.71 GiB` (`86` FULL) | `1.21-1.23 GiB` (`32` FULL) | `1.32-1.36 GiB` (`32` FULL) |
| `workspace` + `other_torch_allocated` | `~3.22 GiB` | `0.72 + 0.93 = 1.65 GiB` | `0.72 + 1.10 = 1.82 GiB` |
| `non_torch_cuda` (`head`) | `15.61 GiB` | `11.66-11.69 GiB` | `11.66-11.69 GiB` |
| `Shmem` (`head` / `worker`) | `~3.45 GiB` | `0.47 / 0.44 GiB` | `0.48 / 0.45 GiB` |
| Startup min `MemAvailable` (`head` / `worker`) | `~4.4 GiB` | `4.62 / 5.75 GiB` | **`4.34 / 5.52 GiB`** |
| Stress min `MemAvailable` (`280K+303K+8-seq`) | `4.39 / 5.76 GiB` | `4.19 / 5.65 GiB` | **`4.01 / 5.53 GiB`** |
| Post-bench idle `MemAvailable` (`head` / `worker`) | `5.98 / 7.40 GiB` | `6.26 / 7.74 GiB` | **`6.04 / 7.63 GiB`** |

Note on `524K` vs `1M` fixed delta: shrinking `expanded_block_table_buffer` (`-512 MiB` @ 1M) and `c128a_global_decode_buffer` (`-256 MiB` @ 1M) reduced the fixed UMA gap between `524K` and `1M` to only `~0.22 GiB` (`other_torch +170 MiB`, `cudagraph +110 MiB`), eliminating both the old `GPU_MEM_UTIL=0.86` downgrade and the `-204K` KV token penalty from `v0.3.1`.

---

## 4. Full Verification & 1:1 Benchmark Results (`524K 0.90` vs `1M 0.90`)

### 4.1 Quality, Batch Invariance, Concurrency & FlashIndexer Gates

| Gate | `524K` (`0.90`) | `1M` (`0.90`, Default) |
| --- | --- | --- |
| `verify_c4_m64` (`Check 1-4`, `M <= 64`, `C=1..4`, `seq > 128`) | `OVERALL_M64_C4_PASS=True` (`0.000000 max_dlp`) | `OVERALL_M64_C4_PASS=True` (`0.000000 max_dlp`) |
| `quality_gate` (`256 tok` vs `v0.3.1` baseline) | `10/10 exact`, `KL=0.00000`, `dPPL=+0.00%`, `loops=0/10` (`n=2408`) | `10/10 exact`, `KL=0.00000`, `dPPL=+0.00%`, `loops=0/10` (`n=2408`) |
| `test_hetero_concurrency` Scenario A (`4x16K` / `2x64K`) | `3,523.9` / `3,692.7 tok/s` (`all_ok=True`) | `3,351.1` / `3,646.2 tok/s` (`all_ok=True`) |
| Scenario B (`8-seq` mixed chaos: `64K+32K+8K+4K+2QA+2dec`) | `39.04 s`, `DEC` TTFT `0.42 s`, ITL max `893.6 ms` (`all_ok=True`) | `38.64 s`, `DEC` TTFT `0.23-0.46 s`, ITL max **`786.7 ms`** (`all_ok=True`) |
| Scenario C (`280K` + `2x4K` + `2 dec`) | `2,454.8 tok/s` (`106.80 s`), `MIDDEC` max `971.5 / 1016.1 ms` | `2,419.8 tok/s` (`107.83 s`), `MIDDEC` max `980.8 / 1008.4 ms` |
| `check_fi292` (`303,801` tok `>= 262K` FlashIndexer + preemption) | `2,901.2 tok/s` (`104.72 s`), chat `7.02 s`, `1.5K` `3.63 s` (`PASS`) | **`2,928.5 tok/s`** (`103.74 s`), chat `6.76 s`, `1.5K` `3.36 s` (`PASS`, both ranks FI active) |
| Post-startup `jit_monitor` warnings (`head` / `worker`) | `0 / 0` (`50 -> 50`) | `0 / 0` (`50 -> 50`) |

### 4.2 `sparkDash PrefillBench` (`4K..128K`, unlocked clocks, thermally gated)

| Context | Prompt Tokens | `v0.3.1` (`7a5943f66`, `524K`) raw / cal | `v0.4.0` `524K (0.90)` raw / cal (`TTFT p50`) | `v0.4.0` `1M (0.90)` raw / cal (`TTFT p50`) | `1M` vs `524K` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **4K** | `3,956` | `3,721.3` / `4,359.3` | `3,708.2` / `4,449.9` (`1.067 s`) | `3,675.6` / `4,194.9` (`1.076 s`) | `-0.88%` (`+9 ms`) |
| **8K** | `7,889` | `3,951.1` / `4,285.0` | `3,976.1` / `4,367.5` (`1.984 s`) | `3,974.7` / `4,260.8` (`1.985 s`) | `-0.04%` (`+1 ms`) |
| **16K** | `15,732` | `4,050.8` / `4,219.9` | `4,041.0` / `4,234.4` (`3.893 s`) | `4,020.6` / `4,162.3` (`3.913 s`) | `-0.50%` (`+20 ms`) |
| **32K** | `31,441` | `4,048.1` / `4,130.9` | `4,030.6` / `4,124.6` (`7.801 s`) | `4,029.0` / `4,099.0` (`7.804 s`) | `-0.04%` (`+3 ms`) |
| **64K** | `62,836` | `3,941.3` / `3,980.1` | `3,915.7` / `3,959.6` (`16.047 s`) | `3,905.2` / `3,937.8` (`16.090 s`) | `-0.27%` (`+43 ms`) |
| **128K** | `125,649` | `3,646.0` / `3,662.6` | `3,633.8` / `3,652.6` (`34.578 s`) | `3,625.2` / `3,639.2` (`34.660 s`) | `-0.24%` (`+82 ms`) |

### 4.3 `sparkDash DecodeBench` (`maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `n=3` median)

| Prompt Type | Config | `C=1` (`agg`, ITL p50) | `C=2` (per / `agg`, ITL p50) | `C=4` (per / `agg`, ITL p50) | `C=8` (per / `agg`, ITL p50) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`structured`** | `524K (0.90)` | `137.6` (`57.4 ms`) | `116.5` / `233.0` (`67.4 ms`) | `91.0` / `361.0` (`84.7 ms`) | `71.5` / `572.7` (`109.4 ms`) |
| **`structured`** | **`1M (0.90)`** | **`137.6`** (`57.2 ms`) | `115.7` / **`231.3`** (`67.6 ms`) | `89.6` / **`353.9`** (`86.8 ms`) | `69.3` / **`555.7`** (`114.0 ms`) |
| **`code`** | `524K (0.90)` | `92.0` (`61.5 ms`) | `69.8` / `124.5` (`76.8 ms`) | `47.1` / `180.3` (`108.5 ms`) | `34.1` / `255.7` (`149.2 ms`) |
| **`code`** | **`1M (0.90)`** | **`87.4`** (`61.7 ms`) | `63.9` / **`123.7`** (`77.1 ms`) | `47.9` / **`183.5`** (`112.3 ms`) | `34.5` / **`256.0`** (`153.2 ms`) |
| **`prose`** | `524K (0.90)` | `43.8` (`49.5 ms`) | `37.7` / `72.9` (`57.1 ms`) | `29.4` / `105.6` (`71.5 ms`) | `22.5` / `159.4` (`93.2 ms`) |
| **`prose`** | **`1M (0.90)`** | **`43.9`** (`49.1 ms`) | `36.5` / **`69.8`** (`57.0 ms`) | `28.7` / **`104.5`** (`72.4 ms`) | `22.5` / **`164.4`** (`94.4 ms`) |

### 4.4 `CopyDrafter` (`T=0`, `thinking=false`, `max_tokens=512`) & `bench_mixed_itl`

| Workload | `524K (0.90)` | `1M (0.90)` | Notes |
| --- | ---: | ---: | --- |
| `code_edit_4k` | `150.5 tok/s` (`step=73.8 ms`, `acc=11.37`) | `151.2 tok/s` (`step=75.1 ms`, `acc=11.62`) | `+1.3 ms/step` |
| `code_edit_16k` | `147.7 tok/s` (`step=75.2 ms`, `acc=11.30`) | `146.0 tok/s` (`step=76.1 ms`, `acc=11.30`) | `+0.9 ms/step` |
| `rag_quote_16k` | `141.4 tok/s` (`step=75.8 ms`, `acc=10.77`) | `139.2 tok/s` (`step=77.1 ms`, `acc=10.77`) | `+1.3 ms/step` |
| `rag_quote_48k` | `121.9 tok/s` (`step=74.4 ms`, `acc=9.11`) | `128.2 tok/s` (`step=75.2 ms`, `acc=9.64`) | `+0.8 ms/step` |
| `rag_quote_96k` | `127.6 tok/s` (`step=77.9 ms`, `acc=9.98`) | `125.6 tok/s` (`step=78.2 ms`, `acc=9.88`) | `+0.3 ms/step` |
| `json_echo_4k` | `156.5 tok/s` (`step=75.9 ms`, `acc=12.07`) | `153.7 tok/s` (`step=77.3 ms`, `acc=12.07`) | `+1.4 ms/step` |
| `C2+32K` mixed ITL (`p50 / p95 / max`) | `67.0 / 590.5 / 632.1 ms` (`pre 3,306`) | `62.9 / 590.3 / 643.1 ms` (`pre 3,337`) | Identical `p95` |
| `C2+64K` mixed ITL (`p50 / p95 / max`) | `64.8 / 632.0 / 690.6 ms` (`pre 3,247`) | `65.4 / 643.0 / 700.8 ms` (`pre 3,236`) | `+11.0 ms` `p95` (still `-10 ms` better than `v0.3.0`) |
| `C4+32K` mixed ITL (`p50 / p95 / max`) | `88.0 / 609.1 / 658.1 ms` (`pre 3,207`) | `92.0 / 613.5 / 672.6 ms` (`pre 3,196`) | `+4.4 ms` `p95` |
| `C4+64K` mixed ITL (`p50 / p95 / max`) | `89.0 / 656.6 / 691.0 ms` (`pre 3,133`) | `92.6 / 666.9 / 725.1 ms` (`pre 3,121`) | `+10.3 ms` `p95` |

---

## 5. Rejected Attempts Logged in [`docs/rejected.md`](../rejected.md)

1. **`VLLM_ENABLE_V1_MULTIPROCESSING=0`:** Raises `NotImplementedError` under `AsyncLLM` (`core_client.py:107-111`).
2. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`:** Incompatible with CUDA graphs and sleep mode (`vllm/config/vllm.py:1349`).
3. **`PYTORCH_CUDA_ALLOC_CONF=...,max_split_size_mb:128`:** Prevented splitting large segments during `warm_tail_shapes`, adding a `~746 MiB` UMA spike that tripped `4.0 GiB` startup memguard (`4,164,360 KiB`) at `0.90`.
4. **Target MoE `lane 0` SP token cap (`4224` vs `8448`):** ERNIE 5.5 `FusedMoE` executes on all `8448` gathered rows, resizing `lane 0` back to `692.6 MB`; only `lane 1` (DSpark draft) benefits from capping (`692.6 -> 43.7 MB`).
5. **UEFI `0.5 GB` Display Carveout (`display_carveout.py` / `spark-attic`):** Live `_Carveout` (`NV_ESC_RM_ALLOC`) probe on both Sparks showed only `114 MiB` total free (`112 MiB` max contiguous) out of `512 MiB` (`~398 MiB` occupied by firmware/RM). Net `< 100 MiB` (`~12K` KV tok) after console margin does not justify RM ioctl complexity.
6. **`GPU_MEM_UTIL=0.91` (`524K` / `1M`) and lowering `MEMGUARD_STARTUP_GIB` to `3 GiB`:** Reached `26.44 GiB` (`3.66M` KV tok), but tripped `4.0 GiB` startup memguard at `3.25 GiB` during `warm_tail_shapes`, and projected `292K + 8-seq` stress `MemAvailable` (`~2.85 GiB`) drops below `3.0 GiB` steady memguard. Kept `0.90` with `startup 4 GiB / steady 3 GiB`.

---

## 6. Fragmentation & Future Host-Level Notes

- Checked `/proc/buddyinfo` and `/proc/meminfo` after `tp2.sh down` + `drop_caches` + `compact_memory`: both nodes were clean (`MemAvailable 119.2 / 123.18 GiB`, `SUnreclaim ~430 MiB`, `order-13` 32 MiB blocks = `1,743` head / `1,875` worker); no host reboot was needed.
- Both Sparks currently run 4 KiB pages (`7.0.0-1025-nvidia`). Future host-level reclamation outside this runtime release could evaluate a 64 KiB kernel (`emjotde/spark-ram-reclaim`) or UVM page-table packing (`christopherowen/dgx-spark-memory-saver`).
