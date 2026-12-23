# vLLM Python Overlay (`overlay/vllm/`)

`overlay/vllm/` holds full Python file copies exported from `vllm-ernie` (`scripts/sync-overlay.sh`) rather than a patch series. Keeping full files near the end of the `runtime` stage in `Dockerfile` allows standalone Docker builds from the public `vllm/vllm-openai` image with fast Python-only rebuilds, at the cost of making upstream vLLM rebases harder to track.

This document records the measured diff size against the base commit so the actual ERNIE 5.5 footprint stays visible and actionable for future rebasing.

## Diff Breakdown (`19f2c20ed` -> `v0.5.0` / `8f3312602` + Waves 0-6)

`Dockerfile` rebuilds vLLM native extensions at `VLLM_BASE_REV=19f2c20ed` (`local-inference-lab/vllm`, ABI-matched to the `vllm/vllm-openai` base image), while the Python overlay advances through `557722c2a` (`v0.4.6`), `8f3312602` (`v0.4.7`), and the `v0.5.0` Wave 0-6 additions (`371` files in `overlay/vllm/` plus `6` removals in `overlay/deleted.txt`; `+5,144 / -435` lines across `19` overlay files since `v0.4.6`). The baseline `19f2c20ed..557722c2a` snapshot consists of **two distinct layers**:

| Layer | Commit Range | Commits | Files Changed | Added / Modified / Deleted | Lines (`+` / `-`) | Notes |
| --- | --- | ---: | ---: | :---: | ---: | --- |
| **Total overlay** | `19f2c20ed..557722c2a` | `795` | `360` (`354` copied + `6` deleted) | `130` / `224` / `6` | `+126,270` / `-10,522` | Full contents of `overlay/vllm/` + `overlay/deleted.txt` |
| **1. `local-inference-lab/vllm` fork delta** | `19f2c20ed..eccd5c106` | `730` | `305` | - | `+97,271` / `-10,335` | Upstream fork progress (DeepSeek-V4.1, TileLang, DSpark, b12x cleanup); ~77% of the overlay |
| **2. ERNIE 5.5 + GB10 delta** | `eccd5c106..557722c2a` | `65` | `103` | `28` / `75` / `0` | `+29,448` / `-636` | Actual ERNIE 5.5 serving, TileLang/SM121 kernels, Y-Tree verification, and GB10 optimizations |

> Note: 48 files were touched by both Layer 1 and Layer 2, so the per-layer file counts (`305 + 103`) overlap on shared files.

## ERNIE 5.5 Delta Breakdown (`eccd5c106..557722c2a`)

Within Layer 2 (`103` files, `+29,448 / -636` lines), ~74% of the added code is isolated in the new `vllm/models/ernie5_5/` package (`27` files including `dspark_kernels.py` and `tree_kv_compact.py`, `+21,927` lines). Modifications to shared/core vLLM files (including `spec_decode/ytree.py`, `tilelang_rejection.py`, `sparse_swa.py`, `indexer.py`, and `server_utils.py`) are **`76` files (`+7,521 / -636` lines)**.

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
