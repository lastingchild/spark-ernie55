# 2026-11-29 ERNIE 5.5 Prefill 4,000 tok/s Strategy Exploration & 8K-128K Benchmarks (Wave 6)

- **Date**: 2026-11-29 09:21-10:14 KST
- **Target**: `spark-head` + `spark-worker` (`2x DGX Spark GB10`, `TP=2`), baseline frozen image `spark-ernie55:0af4fd9ba` (`DEV_TREE=1` live verification)

## 1. Baseline `0af4fd9ba` 8K Prefill GPU Trace Breakdown (`pt=8,398`)

`Wall 2,522.6 ms` (`Busy 2,387.6 ms`, `KernelSum 2,391.8 ms`, `6,269` launches):

| Kernel Family | Time (ms) | Share | Diagnosis |
|---|---:|---:|---|
| TileLang MoE (`moe_grouped_fp8_fp4_gemm` 84x + `combine` 84x) | `702.6` | 29.4% | `gate_up 413 ms` + `down 222 ms` (`bm=128, st=2, sw=16`, `smem=69.9 KiB`, 1 CTA/SM) + `combine 76.1 ms` |
| Dense FP8 DeepGEMM + BF16 cuBLAS/CUTLASS | `598.6` | 25.0% | `4096x4096 160 ms`, `16384x1024 118 ms`, `1024x4096 81 ms`, `nvjet 55 ms`, `cutlass 12 ms` |
| HCA (`hca_fused_vha_ut_kernel` 74x) | `235.2` | 9.8% | `BI=32, th=256` BF16 MMA; `comp_chunks` scales linearly at 64K/128K |
| DSA (`main_kernel` 6x) + Indexer (`mqa_logits` + `topK`) | `221.1` | 9.2% | 8K `main_kernel 190.8 ms` + `idx 30.2 ms`; **Indexer scales `O(S^2)` to ~8s at 128K** |
| mHC (`post_project` 935x + `pre_big_fuse` 935x) | `183.3` | 7.7% | `tile=384` is the L2 optimum (77% of `121.5 ms` DRAM floor) |
| RDMA Spin Wait (`_wait_bounded_kernel` 376x) | `106.3` | 4.4% | HCA VHA `36.6 ms`, DSA VHA `17.0 ms` (`_compute_dsa_gate` NO-OP), L0 skew `27.0 ms` |
| VHA / Quant / Copy (`inv_rope`, `smq`, `quant_pack`, `direct_copy`) | `244.7` | 10.2% | `inv_rope 85.7 ms`, `quant_pack 36.3 ms`, `smq 28.4 ms`, `direct_copy 22.2 ms` (6 DSA layers) |

## 2. Standalone GPU Benchmarks & Decisions

- **Adopted 1 (`S3`): TileLang MoE `prefill_block_M=96, prefill_swizzle_panel=6, num_stages=3, down_num_stages=3`** (`vllm/model_executor/layers/fused_moe/tilelang.py`):
  - Standalone uniform 8K: `806.4 -> 692.0 ms` (`-114.4 ms`, `max_diff=0.00e+00`).
  - Live TP2 natural-language routing (Zipfian skew): `prefill-4k +129.9 tok/s`, `prefill-8k +67.9 tok/s`, plus workspace memory reduction (`MemAvailable +1.1 GiB`).
- **Adopted 2 (`I1`): DSA Indexer SP Half-Split** (`vllm/model_executor/layers/sparse_attn_indexer.py`):
  - Under `chunk_rows >= 128 and kv_len >= 12288` on TP2, each rank computes `fp8_fp4_mqa_logits` + `top_k_per_row_prefill` only for its SP half and exchanges `topk_indices` (`int32`) via `all_gather`.
  - Saves **`-666 ms` (`+108.5 tok/s`)** at 64K and **`-3.37 s` (`+194.9 tok/s`)** at 128K, halves peak `logits` memory, bit-exact, all 64K/128K needles pass.
- **Rejected** (logged in `docs/rejected.md`):
  - `dsa_sm120` 4x128 FP8 `QK+PV` (`0.81x`), `dsa_sm120` BF16 `th=128/bH=16/Square`, `hca_sm120` `BI=64/th=128/Square`, `mhc_post_project_prefill` `tile != 384`, HCA Rank 0 `wo_a[0]` 3-group pre-run (`S1a`).

## 3. Live TP2 (`DEV_TREE=1`) 8K-128K & Quality Gate Results

| Metric | Baseline (`0af4fd9ba` / pre-split) | **Wave 6 (`S3 + I1`)** | Delta / Verdict |
|---|---:|---:|---|
| `bench_ernie` `prefill-4k` (`4,113`) | `2,899.3 tok/s` | **`3,029.2 tok/s`** | **`+129.9 tok/s`** |
| `bench_ernie` `prefill-8k` (`8,184`) | `3,337.6 tok/s` | **`3,405.5 tok/s`** | **`+67.9 tok/s`** |
| `PF-16K` (`16,000`) | `3,406.0 tok/s` | **`3,436.2 tok/s`** | **`+30.2 tok/s`**, `ok=True` |
| `PF-64K` (`65,237`) | `3,042.8 tok/s` (`21.37 s`) | **`3,151.3 tok/s` (`20.70 s`)** | **`-666 ms` (`+108.5 tok/s`)**, `ok=True` |
| `PF-128K` (`129,101`) | `2,637.8 tok/s` (`48.95 s`) | **`2,832.7 tok/s` (`45.58 s`)** | **`-3.37 s` (`+194.9 tok/s`)**, `ok=True` |
| `decode-code T=0` / `ko T=0.6` | `66.7` / `48.2 tok/s` | **`67.0` / `57.6 tok/s`** | No regression |
| `MemAvailable` (head / worker) | `7.72` / `9.03 GiB` | **`8.81` / `10.18 GiB`** | **`+1.1 GiB` headroom** |
| `quality_gate` (`256 tok`, vs `qg_tl_256`) | `mean_ppl 1.2690` | **`1.2315` (`dPPL=-2.95%`, `loops=2/10`)** | **PASS** |

## 4. Remaining Paths to 4,000+ tok/s

On 2x GB10 (`TP=2`) lossless W4A8, reaching `4,000 tok/s` (`<= 2,004 ms/8K`) still requires `-250 ~ -350 ms/8K` beyond TileLang BF16 tuning:

1. **DSA 6-layer overhead cleanup** (2-half VHA overlap `-15 ms` + `direct_copy` elimination `22 ms` + `W_UK`/`W_UV` FP8 BMM `-12 ms`): 8K `-45 ms`, 64K `-360 ms`, 128K `-720 ms`.
2. **Native SM120 FP8 FlashMLA (CuTeDSL/CUTLASS) for DSA & HCA** (replacing TileLang BF16 `66.8 TF` with SM120 FP8 `165 TF`): 8K `-120 ~ -160 ms`, 64K `-1.2 s`, 128K `-3.5 ~ -5.0 s`.
3. **4x DGX Spark (`TP=4`) scaling**: halves per-node MoE weight reads (`69.7 -> 34.8 GB`) and Dense/Attention FLOPs, pushing 8K-128K into `5,000-6,500+ tok/s`.
