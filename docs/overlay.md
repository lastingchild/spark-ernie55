# vLLM Python Overlay (`overlay/vllm/`)

`overlay/vllm/` holds full Python file copies exported from `vllm-ernie` (`scripts/sync-overlay.sh`) rather than a patch series. Keeping full files near the end of the `runtime` stage in `Dockerfile` allows standalone Docker builds from the public `vllm/vllm-openai` image with fast Python-only rebuilds, at the cost of making upstream vLLM rebases harder to track.

This document records the measured diff size against the base commit so the actual ERNIE 5.5 footprint stays visible and actionable for future rebasing.

## Diff Breakdown (`19f2c20ed` -> `2d5a07220`)

`Dockerfile` rebuilds vLLM native extensions at `VLLM_BASE_REV=19f2c20ed` (`local-inference-lab/vllm`, ABI-matched to the `vllm/vllm-openai` base image), while the Python overlay advances to `2d5a07220` (`v0.4.5`). The 350 files in `overlay/vllm/` (plus 6 removals in `overlay/deleted.txt`) consist of **two distinct layers**:

| Layer | Commit Range | Commits | Files Changed | Added / Modified / Deleted | Lines (`+` / `-`) | Notes |
| --- | --- | ---: | ---: | :---: | ---: | --- |
| **Total overlay** | `19f2c20ed..2d5a07220` | `792` | `356` (`350` copied + `6` deleted) | `126` / `224` / `6` | `+122,740` / `-10,450` | Full contents of `overlay/vllm/` + `overlay/deleted.txt` |
| **1. `local-inference-lab/vllm` fork delta** | `19f2c20ed..eccd5c106` | `730` | `305` | - | `+97,271` / `-10,335` | Upstream fork progress (DeepSeek-V4.1, TileLang, DSpark, b12x cleanup); ~79% of the overlay |
| **2. ERNIE 5.5 + GB10 delta** | `eccd5c106..2d5a07220` | `62` | `93` | `26` / `67` / `0` | `+25,899` / `-545` | Actual ERNIE 5.5 serving, TileLang/SM121 kernels, and GB10 optimizations |

> Note: 42 files were touched by both Layer 1 and Layer 2, so the per-layer file counts (`305 + 93`) overlap on shared files.

## ERNIE 5.5 Delta Breakdown (`eccd5c106..2d5a07220`)

Within Layer 2 (`93` files, `+25,899 / -545` lines), over 83% of the added code is isolated in the new `vllm/models/ernie5_5/` package (`26` files including `dspark_kernels.py`, `+21,479` lines). Modifications to shared/core vLLM files are **`67` files (`+4,420 / -545` lines)**.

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
