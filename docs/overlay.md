# vLLM Python Overlay (`overlay/vllm/`)

`overlay/vllm/` holds full Python file copies exported from `vllm-ernie` (`scripts/sync-overlay.sh`) rather than a patch series. Keeping full files near the end of the `runtime` stage in `Dockerfile` allows standalone Docker builds from the public `vllm/vllm-openai` image with fast Python-only rebuilds, at the cost of making upstream vLLM rebases harder to track.

This document records the measured diff size against the base commit so the actual ERNIE 5.5 footprint stays visible and actionable for future rebasing.

## Diff Breakdown (`19f2c20ed` → `d34b4d570`)

`Dockerfile` rebuilds vLLM native extensions at `VLLM_BASE_REV=19f2c20ed` (`local-inference-lab/vllm`, ABI-matched to the `vllm/vllm-openai` base image), while the Python overlay advances to `d34b4d570`. The 343 files in `overlay/vllm/` (plus 6 removals in `overlay/deleted.txt`) consist of **two distinct layers**:

| Layer | Commit Range | Commits | Files Changed | Added / Modified / Deleted | Lines (`+` / `-`) | Notes |
| --- | --- | ---: | ---: | :---: | ---: | --- |
| **Total overlay** | `19f2c20ed..d34b4d570` | `765` | `349` (`343` copied + `6` deleted) | `125` / `218` / `6` | `+116,741` / `-10,393` | Full contents of `overlay/vllm/` + `overlay/deleted.txt` |
| **1. `local-inference-lab/vllm` fork delta** | `19f2c20ed..eccd5c106` | `730` | `305` | — | `+97,271` / `-10,335` | Upstream fork progress (DeepSeek-V4.1, TileLang, DSpark, b12x cleanup); ~83% of the overlay |
| **2. ERNIE 5.5 + GB10 delta** | `eccd5c106..d34b4d570` | `35` | `72` | `25` / `47` / `0` | `+19,740` / `-328` | Actual ERNIE 5.5 serving, TileLang/SM121 kernels, and GB10 optimizations |

> Note: 28 files were touched by both Layer 1 and Layer 2, so the per-layer file counts (`305 + 72`) overlap on shared files.

## ERNIE 5.5 Delta Breakdown (`eccd5c106..d34b4d570`)

Within Layer 2 (`72` files, `+19,740 / -328` lines), over 90% of the added code is isolated in the new `vllm/models/ernie5_5/` package. Modifications to shared/core vLLM files are **`47` files (`+1,831 / -328` lines)**:

| Area | Files | Lines (`+` / `-`) | Largest Files |
| --- | ---: | ---: | --- |
| **New model tree** (`vllm/models/ernie5_5/`) | `25` | `+17,909` / `-0` | Self-contained ERNIE 5.5 model, HCA/DSA/VHA/mHC/MoE kernels, SP prefill, DSpark, NVMe KV offload |
| **Shared TileLang kernels** (`vllm/models/deepseek_v4_1/tilelang/`) | `6` | `+1,022` / `-211` | `vocab.py` (`+642/-150`), `moe.py` (`+234/-44`), `gemm.py` (`+69/-1`), `linear.py` (`+53/-11`) |
| **MoE, MLA & sparse attention** (`fused_moe`, `attention`, `deepseek_v4`, `sparse_attn_indexer`) | `11` | `+495` / `-70` | `moe_runner.py` (`+167/-30`), `flashinfer_sparse.py` (`+115/-1`), `sparse_attn_indexer.py` (`+71/-0`), `tilelang.py` (`+49/-10`), `mla_attention.py` (`+38/-10`) |
| **Worker, scheduler, spec decode & KV offload** (`v1/worker`, `v1/core`, `kv_connector`, `v1/kv_offload`) | `16` | `+219` / `-40` | `v1/worker/utils.py` (`+69/-0`), `tilelang_inputs.py` (`+48/-26`), `model_runner.py` (`+34/-7`), `scheduler.py` (`+21/-1`) |
| **Registries, configs, parsers & utils** (`config`, `registry`, `renderers`, `parsers`, `transformers_utils`, `utils`, `_custom_ops`) | `14` | `+95` / `-7` | `model_arch_config_convertor.py` (`+18/-0`), `cpu_affinity.py` (`+17/-3`), `speculative.py` (`+17/-0`), `online_renderer.py` (`+11/-1`) |
| **Subtotal (core edits outside `ernie5_5/`)** | **`47`** | **`+1,831` / `-328`** | |

## Migration / Rebase Path

To reduce maintenance overhead when tracking newer upstream vLLM releases:

1. **Bump `VLLM_BASE_REV` past `eccd5c106`**: Updating the base image and `VLLM_BASE_REV` to a newer `local-inference-lab/vllm` (or upstream vLLM) snapshot drops Layer 1 (`305` files, ~97K lines) immediately.
2. **Extract `vllm/models/ernie5_5/` as a vLLM plugin**: The `25` new files (`+17,909` lines) are already self-contained and can be packaged as an out-of-tree vLLM model plugin registered via entry points.
3. **Convert the remaining core edits to a patch series**: Once isolated from Layer 1 and `ernie5_5/`, the core vLLM delta is only `47` files (`+1,831 / -328` lines) — small enough to maintain under `patches/vllm/` alongside `nccl`, `tilelang`, `tile_kernels`, and `sparknet`.

## Re-measuring Against `vllm-ernie`

```bash
cd ~/repos/vllm-ernie
git diff --no-renames --shortstat 19f2c20ed HEAD -- vllm/
git diff --no-renames --shortstat eccd5c106 HEAD -- vllm/models/ernie5_5/
git diff --no-renames --shortstat eccd5c106 HEAD -- vllm/ ':!vllm/models/ernie5_5/'
```
