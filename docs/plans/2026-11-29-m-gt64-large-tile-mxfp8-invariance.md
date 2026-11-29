# 2026-11-29 Overnight Execution Plan: `M > 64` High-Performance Batch-Invariant Prefill Rewrite & Mixed-Step Isolation

- **Date**: 2026-11-29 (KST)
- **Status**: **Active (Ready for Overnight `/goal` Execution)**
- **Cluster Target**: `spark-head` + `spark-worker` (`2x NVIDIA DGX Spark GB10`, `sm_121a`, `TP=2`, 48 SMs, 99 KiB SMEM/block, 24 MiB L2, `216.6 GB/s` copy, `165-182 TFLOP/s` FP8, `~23-24 GB/s` CX7 RoCE)
- **Baseline Reference**:
  - `vllm-ernie` (`ernie55`): `5aa73fa55` (`T1`-`T6` batch-invariant verify for `M <= 64` + `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0.15` default)
  - `spark-ernie55` (`main`): `df27ada` (`overlay/VLLM_REV = 5aa73fa55`, image base `spark-ernie55:d34b4d570` + `DEV_TREE=1`)
- **Primary Reference Logs**:
  - [2026-11-29-verify-batch-invariance-and-dead-rows.md](../sessions/2026-11-29-verify-batch-invariance-and-dead-rows.md)
  - [2026-11-29-prefill-4k-strategy-and-128k-indexer-split.md](../sessions/2026-11-29-prefill-4k-strategy-and-128k-indexer-split.md)
  - [2026-11-29-wave7-prefill-ceiling-audit.md](../sessions/2026-11-29-wave7-prefill-ceiling-audit.md)
  - [rejected.md](../rejected.md)

---

## 1. Objective & Empirical Baseline

### Dual Goal
1. **Batch-invariance beyond `M = 64`**: Eliminate the discrete numerical cliffs across `M = 65..2048` (`Sweep B-prose` and `Sweep C-prose`) by unifying `M > 64` compute paths onto fixed-K-reduction kernels matching `M <= 64` where lossless and fast, plus scheduler mixed-step isolation so concurrent prefill never corrupts ongoing decode.
2. **Zero prefill regression (hard gate) with `+6% to +14%` (`-150 to -300 ms / 8K`) performance upside**: Rather than forcing slow `M <= 64` tiles onto prefill, build/tune SM121-native large-tile kernels (`block-32 MXFP8` GEMM + activation quantization fusion, MoE Zipf latency hiding, `mHC` TF32 removal, `nvjet BF16` replacement) that match or outperform the current hybrid DeepGEMM + cuBLAS stack while keeping `K`-reduction order invariant across `M`.

### Verified Baseline Numbers (`5aa73fa55` + `DEAD_ROWS_TAU=0.15`)

- **Capped Clocks (`GPU 0,2000 MHz / CPU 3.0 GHz`)**:
  - `decode-code T=0`: `65.7 tok/s` (`acc=3.70`, `56.2 ms`)
  - `decode-ko T=0`: `59.0 tok/s` (`acc=3.08`, `52.1 ms`) | `decode-ko T=0.6`: `55.8 tok/s` (`acc=3.07`, `54.4 ms`)
  - `decode-en T=0`: `51.2 tok/s` (`acc=2.63`, `51.4 ms`)
  - `C=4 code T=0`: `160.8 tok/s` agg (`43.0/s`, `acc=4.32`, `26.8 ms`)
  - `C=4 prose T=0`: `117.4 tok/s` agg (`30.1/s`, `acc=2.24`, `19.3 ms`)
  - `prefill-4k`: `2,863.6 tok/s` | `prefill-8k`: `3,377.5 tok/s`
- **Wave 6 / Wave 7 Prefill Reference (`bc9b3c35b`)**:
  - Capped clocks: `PF-16K` `3,436.2 tok/s` | `PF-64K` `3,151.3 tok/s` (`20.70 s`) | `PF-128K` `2,832.7 tok/s` (`45.58 s`)
  - Unlocked clocks (`GPU 3,003 MHz / CPU 3.9 GHz`): `4K` `3,086.3` | `8K` `3,704.5` | `16K` `3,693.1` | `64K` `3,485.5` | `128K` `3,138.5 tok/s`
- **2026-11-29 Standalone Micro-Audit Facts (Unlocked `3,003 MHz`)**:
  - **DeepGEMM `M=4199`**: `K >= 2048` shapes hit `167.9-182.1 TFLOP/s`; `K = 1024` shapes (`16384x1024`, `8192x1024`, `4096x1024`) have **0** wave quantization loss (`88/44/22` exact waves) and hit `117.4 / 122.1 / 130.1 TFLOP/s` (short-K pipeline/epilogue bound).
  - **TileLang MoE (`bm=96, st=3, sw=6, rows=8192`)**:
    - Uniform routing: `gate_up=8.025 ms`, `down=4.415 ms`, `combine=1.637 ms`, `full=13.916 ms` (`long_scoreboard` stall `74.9%`, DRAM miss reads `1.258 GB = 1.14x` of `1.106 GB` weight floor).
    - Zipf routing (`max_expert_tokens=5720`): `gate_up=9.201 ms`, `down=4.852 ms`, `combine=1.653 ms`, `full=15.730 ms` (`+1.814 ms/L = +76 ms` over 42L; DRAM miss reads `1.244 GB = 1.12x` floor; **`long_scoreboard` stall `99.2%`**, `sm__warps_active 15.2-16.7%`, `Memory Throughput 27.0-30.4%`, `SM Compute 40.8-43.8%`).
  - **Existing TileLang `mxfp8_gemm` (`deepseek_v4_1/tilelang/gemm.py:120-210, 3157-3185`)**: Already mathematically bit-invariant across `M` (including `shards > 1` matching `mxfp8_gemm_partials`), and `Ernie5_5TileLangFP8LinearMethod` (`quant_config.py:104-112`) already keeps the packed `block-32 UE8M0` weight scales resident at zero extra weight memory. Its current `default_config` uses only `num_stages=2, threads=128`, explaining why it lagged DeepGEMM by up to `1.8x` at `M=4096`.

### Empirical `M > 64` Divergence Staircase (`probe_m_gt64_coalesced.py`, `5aa73fa55`, `0` prefix hits)

| `total_M` Band | `tok0` `lp0` | `dlp_vs_base` | `dlp_prev` | Code Transitions & Target Phase |
|---|---:|---:|---:|---|
| `9..64` | `-2.624687` | `0.000000` | `0.000000` | Already invariant (`T1`-`T6`) |
| `65..80` | `-2.688153` | `0.086118` | `0.086118` | Dense FP8 `quant_config.py:180` (**P1**), `wo_a` `attention.py:3455` (**P1**), `T1/T2/T3/T5` (**P3**), `T6` mHC TF32 (**P3**), HCA/DSA MLA (**P4**), VHA `BF16->FP8` (**P4**) |
| `96..128` | `-2.582405` | `0.108626` | `0.141452` | DeepGEMM / cuBLAS M-tiling (**P1, P3**) |
| `129..160` | `-2.747956` | `0.285009` | `0.327291` | DeepGEMM / cuBLAS >128 + `hc_prenorm_gemm` `128` switch `tilelang_kernels.py:1134` (**P1, P3**) |
| `255 -> 256` | `-2.686125` | `0.214417` | `0.329989` | `mhc.py:604` `>=256` BF16x2 `mhc_post_project_prefill` (**P3**) |
| `257..384` | `-2.581962` | `0.162773` | `0.181635` | `sp_prefill.py:850` `SP_MIN_TOKENS=256` (linear `M -> ceil(M/2)`, `hca_sm120`, FP8 SP comms) (**P1, P4**) |
| `511..640` | `-2.575201` | `0.201606` | `0.140966` | `mhc.py:470` `>512` L2-tiled `384` mHC + SP `s0,s1 >= 256` (**P3, P4**) |
| `820..1025` | `-2.650094` | `0.247828` | `0.291115` | `tilelang/moe.py:2198` `M*10 >= 8192` (`decode_block_M=16 -> block_M=32`) + SP DeepGEMM (**P2, P1**) |
| `1536..2048` | `-2.788844` | `0.222266` | `0.322482` | `tilelang/moe.py:2199` `M*10 >= 16384` (`block_M=32 -> prefill_block_M=96`) (**P2**) |

- **Mixed Prefill + Decode (`Sweep C-prose`, `ko_short_1 pt=42, max_tokens=160`)**:
  - `prefill_pt=24` (`M_mix <= 64`): `exact=True (160/160), max_dlp=0.000000`.
  - `prefill_pt=80 / 512` (`M_mix > 64`): `exact=False, first_lp=14, first_tok=24/160, max_dlp=23.247386 / 12.370769`.

---

## 2. Overnight Safety & Operating Rules (Mandatory for `/goal`)

1. **Cluster Exclusivity**: NEVER launch a standalone GPU benchmark container (`docker run --gpus=all`) while `ernie-tp2` is running. Always run `scripts/tp2.sh down` before standalone GPU benchmarks, and restore `ernie-tp2` afterward.
2. **Mandatory Startup Flags**: Always launch live TP2 with `DEV_TREE=1 KV_OFFLOAD_DIR=/var/tmp/ernie-kv-offload scripts/tp2.sh up spark-ernie55:d34b4d570` after running `scripts/dev-sync.sh`. Verify `tp2.sh status` shows `health 200` and `memguard=active` on both `spark-head` and `spark-worker`.
3. **Clock Discipline**: Record the exact GPU/CPU clock state (`nvidia-smi` + `cpufreq`) before every benchmark session. Never compare `2000 MHz / 3.0 GHz` numbers directly against `3003 MHz / 3.9 GHz` numbers. Keep clocks capped at `0,2000 MHz / 3.0 GHz` throughout the overnight run unless running a clearly labeled final unlocked comparison (and restore the prior cap afterward).
4. **Kill-Switch Environment Variables**: Gate every new `M > 64` feature behind an env toggle (e.g., `SPARK_ERNIE_INVARIANT_PREFILL_DENSE`, `SPARK_ERNIE_INVARIANT_PREFILL_MOE`, `SPARK_ERNIE_INVARIANT_PREFILL_MISC`, `SPARK_ERNIE_STRICT_PREFILL_INVARIANCE`, `SPARK_ERNIE_ISOLATE_MIXED_DECODE_64`) so any component can be A/B tested or disabled without reverting code.
5. **Do Not Re-Try Rejected Ideas** (see [rejected.md](../rejected.md)):
   - Do NOT use FP8 MMA (`e4m3`) on HCA or DSA attention (failed `quality_gate.py`, `dPPL=+1.64-2.42%`, loops).
   - Do NOT change `mhc_post_project_prefill` tile away from `384` (optimal for 24 MiB L2).
   - Do NOT use `EP=2`, `red.relaxed.gpu.global.add.f32` MoE combine, `dsa_sm120` `cp.async.ca`, or horizontal DeepGEMM merges (`wq_b+o_gate`, `fc1+shared`).
   - Do NOT use **dynamic stream-K** for MoE or Dense if preserving batch-invariance (dynamic K-splits alter FP32 accumulation order across `M`). Use **fixed split-K** and/or **persistent tile scheduling** (LPT / swizzle only changes tile execution order, never per-row K-reduction order).
6. **Repository Discipline**:
   - **100% English** in `vllm-ernie` and `spark-ernie55` (code, comments, docs, commit messages). Never write real hostnames or IPs into `spark-ernie55`.
   - Do **NOT** commit until Phase 6 live verification passes ALL gates; stage explicit file paths (`git add <paths>`, never `git add -A`); do **NOT** `git push`.
   - Store all scratch scripts and raw JSON/text outputs under `/home/kt/repos/silver-brick/.claude/work/20261129-m-gt64-rewrite/`.
   - Always leave `ernie-tp2` UP and healthy (`health 200`, `memguard=active`) at the end of the run, even if a phase hits a No-Go gate.

---

## 3. Phased Execution Plan & Decision Gates

```mermaid
flowchart TD
    P0["Phase 0 (30m): Standalone Baseline & Gap Audit\nTileLang mxfp8_gemm vs DeepGEMM + MoE bm16/32/96 diff"] --> G0{"Gate 0:\nClear tuning headroom?"}
    G0 -->|Yes| P1["Phase 1 (2.5-3.5h): SM121 Large-Tile Block-32 MXFP8\nDense GEMM + Grouped wo_a + MXFP8 Quant Fusion"]
    G0 -->|No| P2
    P1 --> G1{"Gate 1:\nDense+Quant <= 1.03x DeepGEMM\n& max_abs_diff = 0.00?"}
    G1 -->|Pass| P2["Phase 2 (1.5-2h): MoE Grouped GEMM\nbm16/32/96 Bit-Exact + Zipf LPT/2-CTA/SM"]
    G1 -->|Fail: Log in rejected.md| P2
    P2 --> P3["Phase 3 (45m): mHC TF32 Island Elimination\n+ T1/T2/T3/T5 M>64 Extension (Replace nvjet BF16)"]
    P3 --> P4["Phase 4 (1h): Attention & VHA/SP Audit\nMode A (Fast Default) vs Mode B (Strict Full M)"]
    P4 --> P5["Phase 5 (45m): Scheduler Mixed-Step Isolation\nGuarantee Sweep C = 0.000000 Zero-Loss Fallback"]
    P5 --> P6["Phase 6 (1h): Live TP2 Verification Suite\nverify_c4 + probe_m_gt64 + quality_gate + bench + 128K needle"]
```

---

### Phase 0: Standalone Micro-Audit & Feasibility Baseline (~30 min)

Stop `ernie-tp2` (`scripts/tp2.sh down`) and run a standalone read-only PyTorch/TileLang benchmark script on `spark-head` (`docker run --rm --gpus=all --entrypoint python3 ...`) covering two questions:

1. **Dense FP8 `mxfp8_gemm` vs DeepGEMM (`fp8_gemm_nt`)**:
   - Benchmark all 9 ERNIE 5.5 dense shapes at `M in {1, 16, 64, 128, 256, 512, 1024, 4199, 8192}`:
     - `(1536, 4096)`, `(2048, 4096)`, `(4096, 4096)`, `(8192, 1024)`, `(16384, 1024)`, `(4096, 7168)`, `(4096, 8192)`, `(14336, 4096)`, plus grouped `wo_a` (`groups=4`, `(2048, 2048)` / per-group `(512, 2048)` or exact ERNIE `wo_a` shape from `attention.py`).
   - Measure:
     - Current DeepGEMM `fp8_gemm_nt` latency & TFLOP/s (including its `block-128` activation quantization time!).
     - Current TileLang `mxfp8_gemm` (`default_config`: `BM=128, BN=128, BK=128, ns=2, th=128`) latency & TFLOP/s (including `block-32 MXFP8` activation cast time!).
     - Bit-exactness: `max_abs_diff` of `mxfp8_gemm(M=4199)` vs `mxfp8_gemm_decode(M=1, 8, 64)` on identical rows (expected `0.00e+00`).
2. **MoE `MoeExpertsV41Plan` Cliff Audit (`M=820`, `M=1640`)**:
   - Instantiate `MoeExpertsV41Plan(E=512, topk=8, hidden=2048, intermediate=1024, act="situ")` (check exact TP2 ERNIE dimensions from `vllm/models/ernie5_5/nvidia/moe.py`).
   - Compare row 0 output across `M in {1, 8, 64, 820, 1640, 4199, 8192}` to confirm whether `decode_block_M=16`, `block_M=32`, and `prefill_block_M=96` diverge in `gate_up`, `down`, or `combine`, and isolate the exact op causing the `0.29-0.32` cliff at `M=820` and `M=1640`.

- **Artifact**: `/home/kt/repos/silver-brick/.claude/work/20261129-m-gt64-rewrite/phase0_audit.json` + `.txt`.
- **Gate 0**: Proceed to Phase 1 with exact shape-by-shape baseline numbers in hand.

---

### Phase 1: High-Performance SM121 Large-Tile `block-32 MXFP8` Prefill Dense GEMM + Quant Fusion (~2.5–3.5 hr)

- **Target Files**:
  - `vllm/models/deepseek_v4_1/tilelang/gemm.py` (`_mxfp8_gemm`, `fp8_prefill_config`, `PREFILL_FP8_CONFIGS`)
  - `vllm/models/deepseek_v4_1/tilelang/linear.py` (`_bind_block32`, `provide_mxfp8` for `M > 64`)
  - `vllm/models/ernie5_5/nvidia/quant_config.py` (`Ernie5_5TileLangFP8LinearMethod` dispatch at `M > 64`)
  - `vllm/models/ernie5_5/nvidia/attention.py` (`wo_a` grouped `M > 64` + fused `MXFP8` cast entrypoints)

- **Step 1.1: Sweep & Tune `_mxfp8_gemm` on SM121 (`spark-head` standalone)**:
  - Keep `block_K` fixed (`128`, or matching `mxfp8_gemm_decode`'s exact `block_K` and `shards` per `(N, K)` shape!) so every row computes the **exact same K-reduction tree** from `M=1` to `M=8192`.
  - Sweep per-shape tile parameters within SM121's `99 KiB` SMEM limit:
    - `block_M in {64, 128}`
    - `block_N in {64, 128, 256}`
    - `num_stages in {2, 3, 4}`
    - `threads in {128, 256}`
    - `swizzle_panel in {0, 4, 6, 8, 12}`
    - `tile_contiguous in {False, True}` (verify weight repacking memory & decode compatibility — note `Ernie5_5TileLangFP8LinearMethod` shares `layer.weight` with decode, so if `tile_contiguous=True` is used, both decode and prefill must use the same layout or keep `tile_contiguous=False` to preserve zero extra weight memory!)
  - Specifically optimize the 3 short-K shapes (`16384x1024`, `8192x1024`, `4096x1024`) where DeepGEMM achieves `117.4 / 122.1 / 130.1 TFLOP/s`, testing `BM=64, BN=128, ns=3/4` and persistent CTA scheduling (tile launch order only, no dynamic K-splitting).
  - Test grouped `wo_a` (`groups=4`) in a single `mxfp8_gemm` launch vs current `4x deep_gemm.fp8_gemm_nt` launches (`attention.py:3455`).
  - If TileLang `_mxfp8_gemm` stalls below `95%` of DeepGEMM on `K >= 2048` shapes (`< 160 TFLOP/s`), inspect generated CUDA/PTX from TileLang for SMEM bank conflicts, register spills, or missing TMA warp-specialization, and test a targeted CuTeDSL/TileLang SM121 `mma.sync.aligned.block_scale` optimization.

- **Step 1.2: Extend Fused `MXFP8` Activation Casts (`provide_mxfp8`) to `M > 64`**:
  - In `M <= 64`, ERNIE 5.5 already fuses `rms_norm + mxfp8_cast`, `sigmoid * o + mxfp8_cast`, `inv_rope + mxfp8_cast`, and `SiTU + mxfp8_cast` directly into `MXFP8Rows` (`provide_mxfp8`).
  - Measure end-to-end `(Norm/Gate/Quant + GEMM)` time of `Fused MXFP8 Cast + Tuned mxfp8_gemm` vs `(Block-128 Quant + DeepGEMM)`. Even if raw `mxfp8_gemm` is `~2-3%` below DeepGEMM on a shape, eliminating the separate `block-128` quant kernel (`_quant_pack_fp8_dbo`, `smq`, etc., part of the `245 ms` glue budget) can yield a **net wall-clock win**.
  - Verify `max_abs_diff == 0.00e+00` between `M=1..64` and `M=65..8192` across every shape!

- **Decision Gate 1 (Hard Go/No-Go)**:
  - **PASS**: Aggregate 8K weighted `(Quant + Dense GEMM)` latency across all 43 layers is **`<= 1.02x` DeepGEMM baseline** (target `<= 0.95x`, saving `-30 to -120 ms`) AND standalone `max_abs_diff == 0.00e+00` across `M = 1..8192`. Wire into `Ernie5_5TileLangFP8LinearMethod` behind `SPARK_ERNIE_INVARIANT_PREFILL_DENSE=1`.
  - **PARTIAL PASS**: If `mxfp8_gemm` beats DeepGEMM on specific shapes (e.g. `K=1024` or grouped `wo_a`) but lags `> 5%` on `K >= 2048` large shapes, document the exact per-shape TF/s table in `docs/rejected.md`, do NOT force a regression on `K >= 2048`, and keep `SPARK_ERNIE_INVARIANT_PREFILL_DENSE` opt-in for strict full-M determinism while relying on **Phase 5 (Scheduler Isolation)** to protect live decode!

---

### Phase 2: MoE Grouped GEMM Bit-Exact Unification (`M=1..8192`) + Zipf Tail-Latency Hiding (~1.5–2 hr)

- **Target Files**:
  - `vllm/models/deepseek_v4_1/tilelang/moe.py` (`MoeExpertsV41Plan`, `moe_grouped_fp8_fp4_gemm`, `moe_combine`)
  - `vllm/model_executor/layers/fused_moe/tilelang.py`

- **Step 2.1: Eliminate `M=820` (`bm=16 -> 32`) & `M=1640` (`bm=32 -> 96`) Cliffs**:
  - Using Phase 0's diagnosis, align `block_K`, FP32 accumulation order, `SiTU` rounding, and `combine` slot-reduction order across `decode_block_M=16`, `block_M=32`, and `prefill_block_M=96`.
  - Verify `max_abs_diff == 0.00e+00` across `M in {1, 8, 64, 820, 1640, 4199, 8192}` on identical routed tokens!

- **Step 2.2: Attack Zipf `long_scoreboard 99.2%` & `sm__warps_active 15.2%` Stall (Pure Lossless Speedup)**:
  - Remember today's NCU proof: Zipf routing adds **`+1.814 ms/L` (`+76 ms / 42L`)** over uniform routing NOT because of extra DRAM weight reads (`1.12x` floor), but because of `1 CTA/SM` (`smem=69.9 KiB`) + hot-expert tail serialization (`long_scoreboard=99.2%`).
  - Test three **strictly batch-invariant** optimizations on standalone Zipf (`max_expert_tokens=5720`) + Uniform (`rows=8192`):
    1. **Largest-Expert-First (LPT) Tile Scheduling**: Sort active expert tiles in descending token-count order inside the existing dispatch/tile-table builder so hot experts launch in Wave 0 instead of straggling at the tail. Pure CTA scheduling order change -> **`0.00e+00` bit-exact**, zero reduction-order change!
    2. **2-CTA/SM Occupancy Sweep (`smem <= 49 KiB`)**: Test `prefill_block_M in {64, 80, 96}` × `num_stages in {2, 3}` × `threads in {128, 256}` × `swizzle_panel in {4, 6, 8}` specifically under **Zipf routing** (not just uniform!). If `<= 49 KiB` SMEM unlocks 2 CTAs/SM (`sm__warps_active 16% -> 32%`) and hides `long_scoreboard` stalls faster than `bm=96, st=3` (`9.201 ms`), adopt it.
    3. **Fixed-Order Split-K for `down` / `gate_up` (Optional, Only If `M`-Invariant)**: Test whether a fixed `SPLIT_K=2` across ALL `M` helps Zipf tail without slowing decode `M <= 64` (skip if it slows decode or changes `M <= 64` bits). Never use dynamic stream-K.

- **Gate 2**: Standalone `max_abs_diff == 0.00e+00` across `M=1..8192` AND Zipf `full <= 15.730 ms` (target `<= 14.2-14.8 ms`, saving `-40 to -65 ms / 42L`) AND Uniform `full <= 13.916 ms` AND zero decode `M <= 64` regression.

---

### Phase 3: Eliminate `mHC` (`65..255` TF32) & Non-Dense BF16 Cliffs (`T1`, `T2`, `T3`, `T5`) (~45 min)

- **Target Files**:
  - `vllm/models/ernie5_5/mhc.py` & `vllm/model_executor/kernels/mhc/tilelang_kernels.py`
  - `vllm/model_executor/layers/attention/mla_attention.py` (`T1`)
  - `vllm/models/ernie5_5/nvidia/attention.py` (`T2`, `T3`, `T5` Compressor)
  - `vllm/models/ernie5_5/nvidia/moe.py` (`T5` Router)

- **Step 3.1: `mHC` (`65..255` TF32 Island + `1..8192` Precision Reconciliation)**:
  - Measure standalone `max_abs_diff` and latency across `M in {1, 32, 64, 65, 128, 255, 256, 512, 513, 4199, 8192}` for:
    - `mhc_fused_tilelang` (FP32 FMA, currently `M <= 64`)
    - `mhc_post_project_prefill` (BF16x2 `hi+lo`, currently `256..512` and L2-tiled `384` for `> 512`)
    - Current `65..255` TF32 `hc_prenorm_gemm` (the low-precision 10-bit mantissa island!)
  - Eliminate the `65..255` TF32 island completely:
    - If `mhc_fused_tilelang` (`M <= 255`) is fast at `M=128..255` and matches `mhc_post_project_prefill` (`>= 256`), OR if lowering `mhc_post_project_prefill` to `>= 65` (with exact `n_splits` alignment) matches `mhc_fused_tilelang` to `<= 1e-6` / `0.00e+00`, unify on the fastest bit-exact choice!
    - Also verify `M = 512 -> 513` (L2-tiled `384`-token path vs untiled `mhc_post_project_prefill`) produces **`0.00e+00`** diff (`tile=384` must keep exact same `K`-reduction order per token).

- **Step 3.2: Extend `T1`, `T2`, `T3`, `T5` to `M > 64` (Replaces `55 ms` `nvjet BF16` cuBLAS)**:
  - **`T1` (`W_UK_T` + `W_UV` BMM, `mla_attention.py`)**: Add `BM=64, BN=64, BK=64` launch config for `M > 64` (exact same `BK=64` reduction loop as `M <= 64` `BM=16`!). Verify `0.00e+00` vs `M=1..64` AND latency `<= torch.bmm` (`11.9 ms / 6L` for `W_UV` at 8K).
  - **`T2` (`wk_weights_proj`, `attention.py`)**: Support `M > 64` in `_wk_proj_batch_invariant` with `BM=64, BN=32, BK=64, SPLIT_K=8` (exact same `SPLIT_K=8` FP32 reduce order; allocate `(8, M, N)` when `M > 64` or chunk in 256-row tiles using a static `(8, 256, 192)` buffer!). Verify `0.00e+00` vs `M=1..64` and `<= F.linear`.
  - **`T5` (`Compressor` 37L + `MoE Router` 42L `packed_vocab_projection`)**: Benchmark `packed_vocab_projection` with `block_M=64` (or `block_M=16` grid) at `M=128, 512, 4199, 8192` against cuBLAS `torch.mm(..., out_dtype=torch.float32)` (`36.4 ms` at 8K!). Verify `0.00e+00` vs `M <= 64` AND latency `<= cuBLAS`.
  - **`T3` (`merge_swa_topk` sort)**: Measure cost of canonical `torch.sort` at `M=4199, 8192` (`topk=2048`) — expected `< 1.5 ms` across 6 DSA layers! If `< 2 ms`, extend `T3` to all `M`.

- **Gate 3**: Each extended operator (`mHC`, `T1`, `T2`, `T3`, `T5`) must achieve `0.00e+00` cross-`M` invariance AND aggregate 8K latency `<= baseline` (`nvjet BF16` + `mHC`).

---

### Phase 4: Attention (`DSA`, `HCA`) & TP2 Communication (`VHA`, `SP >= 256`) Reconciliation (~1 hr)

Explicitly separate **zero-cost unification** from **real hardware tradeoffs** (never silently regress 8K/128K prefill):

1. **DSA MLA (`dsa_sm120.py:804`)**:
   - Standalone check: `M=64` (`split-KV` decode) vs `M=65` (`extend` prefill) `max_abs_diff` at `seq=256, 4096, 65536`.
   - Also check intra-prefill invariance (`M=65` vs `M=512` vs `M=4199` vs `M=8192`): confirm `dsa_sm120` `extend` is already `0.00e+00` invariant across all `M > 64`!
   - If `split-KV` vs `extend` differs only because of split-KV reduction boundaries, test whether single-pass `BI=64` online softmax can serve both or measure the exact latency tradeoff.
2. **HCA MLA (`hca_sm120` `BI=32` vs FlashInfer SM120 `BI=64, cpb=13`)**:
   - Confirm intra-prefill invariance of `hca_sm120` across `M = 65..8192` (since each query row is independent in `hca_sm120`).
   - Do **NOT** replace `hca_sm120` on long prefill with slower FlashInfer split-K (Wave 7 proved `hca_sm120` is at **93% of GB10 LPDDR5x roofline** at 128K).
   - Measure `hca_sm120` vs FlashInfer at `M = 65..256` (currently `SP` only activates `hca_sm120` for `M > 256`, while `65..256` uses FlashInfer prefill — unifying `65..256` onto `hca_sm120` eliminates the `M=256 -> 257` HCA cliff AND may speed up `65..256` prefill!).
3. **VHA (`BF16` vs `FP8 RoCE`) & `SP_MIN_TOKENS=256`**:
   - Measure exact 8K/64K/128K latency cost of `BF16 VHA` vs `FP8 VHA` (`+20-40 ms` expected at 8K).
   - Verify whether `SP` (`M > 256`) causes ANY residual `M`-drift once Phases 1–3 make Dense, MoE, mHC, and BF16 ops invariant across `M` (remaining SP sources: `FP8 VHA` quantization + `FP8 AllGather` vs `BF16` + rank-order `reduce_scatter` vs `all_reduce`).
   - **Clean Two-Mode Architecture**:
     - **Default Mode (`SPARK_ERNIE_STRICT_PREFILL_INVARIANCE=0`)**: Keeps full speed of `hca_sm120` + `FP8 VHA` + `SP`, while eliminating ALL Dense/MoE/mHC/BF16 `M`-cliffs (maximum throughput + intra-prefill consistency + paired with Phase 5 scheduler isolation for `0.000000` live decode protection).
     - **Strict Full-M Mode (`SPARK_ERNIE_STRICT_PREFILL_INVARIANCE=1`, opt-in)**: Forces `BF16 VHA` + unified HCA/DSA attention + deterministic TP2 reduction order so `probe_m_gt64_coalesced.py` (`total_M = 9..2048`) and `Sweep B-prose` hit **`0.000000`** end-to-end when strict bit-exactness across all `M` is explicitly required.

---

### Phase 5: Scheduler Mixed-Step Decode Isolation (~45 min — Zero-Regression Guarantee for `Sweep C`)

- **Target File**: `vllm/v1/core/sched/scheduler.py` (around `max_num_scheduled_tokens` / `prefill_yield` lines `529-533, 1229, 1368-1375`)
- **Env Toggle**: `SPARK_ERNIE_ISOLATE_MIXED_DECODE_64` (test with `=1` vs `=0`; decide default based on live ITL/throughput measurement)
- **Logic**:
  - When a step already schedules active decode requests (`num_decode_tokens > 0`), cap total scheduled tokens in that mixed step to `<= 64` (allowing short prefills like `pt <= 24..56` to piggyback inside the `M <= 64` invariant CUDA-graph region, which `Sweep C` proved is `0.000000` bit-exact!), while deferring `> 64`-token prefill chunks to a dedicated prefill-only step on the very next iteration (subject to existing `prefill_yield_limit_s` anti-starvation guard so prefill never starves!).
- **Why Phase 5 Is Mandatory Regardless of Phase 1/4 Outcome**:
  - Even in Default Mode (with fast `hca_sm120` + `FP8 VHA` + `SP` enabled, or if Phase 1's Gate 1 keeps DeepGEMM for `K >= 2048`), Phase 5 guarantees **`Sweep C-prose` = `exact=True, max_dlp=0.000000`** with **zero kernel slowdown** on both pure prefill and pure decode!
- **Verify**:
  - Live `Sweep C-prose` (`prefill_pt = 24, 80, 512, 4096` arriving mid-decode): `exact=True`, `max_dlp=0.000000`!
  - Anti-starvation check: concurrent `C=4` decode + continuous `4K` prefill stream — both decode and prefill complete cleanly with zero deadlock/starvation and acceptable p95 ITL.

---

### Phase 6: End-to-End Live TP2 Validation, Archiving & Clean Handoff (~1 hr)

1. **Sync & Launch**:
   ```bash
   /home/kt/repos/spark-ernie55/scripts/dev-sync.sh
   DEV_TREE=1 KV_OFFLOAD_DIR=/var/tmp/ernie-kv-offload \
     /home/kt/repos/spark-ernie55/scripts/tp2.sh up spark-ernie55:d34b4d570
   /home/kt/repos/spark-ernie55/scripts/tp2.sh status
   ```
   Confirm `health 200`, `memguard=active`, zero tracebacks or unexpected inference-time JIT in `docker logs ernie-tp2`.

2. **Full Validation Matrix** (save all JSON/logs under `/home/kt/repos/silver-brick/.claude/work/20261129-m-gt64-rewrite/`):
   - **Check A (`M <= 64` non-regression)**: `verify_c4_m64.py` -> require `OVERALL_M64_C4_PASS=True` (`max_dlp = 0.000000`).
   - **Check B (`M > 64` staircase & mixed-step)**: `probe_m_gt64_coalesced.py` (`total_M = 9..2048`), `Sweep B-prose`, `Sweep C-prose`:
     - Under Default Mode + Phase 5: `Sweep C-prose` (`pt=24, 80, 512`) -> **`exact=True, max_dlp=0.000000`**; log exact remaining staircase bands.
     - Under `SPARK_ERNIE_STRICT_PREFILL_INVARIANCE=1` (if implemented in Phase 4): verify `total_M = 9..2048` `max_dlp = 0.000000` and `Sweep B-prose` `4/4 exact`.
   - **Check C (`quality_gate.py`, 256 tok, 10 prompts)**:
     - Compare `DEAD_ROWS_TAU=0` vs `DEAD_ROWS_TAU=0.15` -> require **`exact=10/10`, `KL=0.00000`, `dPPL=+0.00%`, `loops=0/10`**.
     - Compare against `5aa73fa55` reference -> `loops=0/10`, no quality degradation.
   - **Check D (Throughput & Long-Context Needles, explicit clock label `GPU 2000 MHz / CPU 3.0 GHz`)**:
     - `tools/bench_ernie.py` (`decode-code`, `decode-ko T=0/0.6`, `decode-en`, `prefill-4k`, `prefill-8k`): require **`>= 99%` of `5aa73fa55`** on every workload (target: faster `4K/8K` prefill!).
     - `live_probe.py --c4-only` (`C=4 code/prose`): zero regression.
     - `16K`, `64K`, `128K` needle pass (`ok=True` on all three, throughput `>= 99%` of baseline; target faster!).

3. **Commit & Documentation (Only If All Gates Pass)**:
   - Commit passing changes in `/home/kt/repos/vllm-ernie` (`ernie55` branch, explicit `git add <paths>`, 100% English commit message, NO `git push`).
   - Run `/home/kt/repos/spark-ernie55/scripts/sync-overlay.sh`, write English session report under `docs/sessions/2026-11-30-m-gt64-batch-invariant-prefill.md`, update `docs/kernel-map.md`, `docs/README.md`, and log every rejected sub-experiment in `docs/rejected.md`.
   - Commit `/home/kt/repos/spark-ernie55` (explicit `git add <paths>`, NO `git push`).
   - Leave `ernie-tp2` UP and healthy (`tp2.sh status`: `health 200`, `memguard=active`) on the validated configuration (or cleanly restored to `5aa73fa55` if all kernel phases failed gates).

---

## 4. Summary of Acceptance Criteria & Expected Outcomes

| Track / Phase | Target Metric | Hard Pass Gate | Expected Upside |
|---|---|---|---|
| **Phase 1 (SM121 MXFP8 Dense + Quant Fusion)** | 8K Dense + Quant latency & `M=1..8192` diff | `0.00e+00` diff, `<= 1.02x` DeepGEMM (else pivot) | `-30 to -120 ms / 8K` (if `K=1024` + `wo_a` + quant fusion win) |
| **Phase 2 (MoE `bm16/32/96` + Zipf LPT/2-CTA)** | `M=1..8192` diff & Zipf `rows=8192` latency | `0.00e+00` diff, Zipf `<= 15.730 ms` | `-40 to -65 ms / 8K` across 42L |
| **Phase 3 (`mHC` TF32 + `T1/T2/T3/T5` `M>64`)** | `65..255` TF32 gone + `nvjet BF16` replaced | `0.00e+00` diff, `<= baseline` ms | `-15 to -40 ms / 8K` + cleaner precision |
| **Phase 4 (Attention / VHA / SP)** | Mode A speed + Mode B strict invariance | Zero regression in Mode A; clean opt-in Mode B | Eliminates `M=256` HCA jump |
| **Phase 5 (Scheduler Mixed-Step Isolation)** | `Sweep C-prose` (`pt=24/80/512/4096`) | `exact=True, max_dlp=0.000000`, zero starvation | Protects live decode with 0 kernel loss |
| **Phase 6 (Live TP2 E2E)** | `quality_gate`, `bench_ernie`, `16K/64K/128K` needles | `10/10 exact`, `0/10 loops`, `100%` needles, `>=99%` tok/s | Net `+5% to +12%` 8K prefill + full decode safety |
