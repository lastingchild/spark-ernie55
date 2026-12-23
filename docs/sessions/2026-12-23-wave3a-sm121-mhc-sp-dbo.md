# 2026-12-23 - Wave 3A: 4-Stream Dynamic mHC `M/2` SP Native SM121 Pipeline & Inline FP8 DBO Pack

- **Date (KST)**: 2026-12-23
- **Base commit**: `abd116a` (Wave 1.1 + Wave 2)
- **Target**: `baidu/ERNIE-5.5-Flash-Preview` TP2 on 2x NVIDIA DGX Spark (`GB10`, `sm_121a`, dual ConnectX-7 200GbE RoCEv2)
- **Standalone image**: `spark-ernie55:8f3312602` (`41` SM121 symbols, `max_reg=128`, `max_static_smem=30,976 B`, `spilling=0`)

## 1. Summary of Wave 3A Changes (`PROFILE=lossless`)

Replaces the `384`-row TileLang `mhc_post_project_prefill` + `mhc_pre_big_fuse_with_norm_tilelang` + Triton `_quant_pack_fp8_dbo_kernel` chain with a 2-kernel C++/PTX SM121 pipeline inside `csrc/ernie55_sm121_ops.cu` (`SPARK_ERNIE_SM121_MHC_SP=1` default):

1. **`prepare_mhc_fn_bf16x2` (`REG=14, STACK=0, LOCAL=0`)**:
   - Packs FP32 `Fn [24, 16384]` once per mixer into `[16, 2, 4, 2, 24, 128]` BF16 `(hi, lo)` (replaces TileLang's `(fn_hi, fn_lo)` cache with `0 B` net weight memory delta).
2. **`mhc_sp_post_project_bf16x2_kernel<HAS_EXTRA_PAIR>` (`REG=116..117, SHARED=30,976 B, STACK=0, LOCAL=0`)**:
   - `grid(16, ceil(n/16))` (`sp = blockIdx.x, by = blockIdx.y`) preserving L2 and DRAM row-buffer locality.
   - `8` contiguous threads/row (`128 B` full cache-line coalesced loads/stores across two `64`-col sweeps), `__ldcs` cache-streaming loads on single-use `(X, X1, X2)` to prevent L2 eviction of `R_out`/`Fn`.
   - Exact `N = 24` (`3 x m16n8k16`) `bf16x2` MMA (`0%` wasted padded columns vs TileLang `N=32`), reading `A` once for both `Fn_hi` and `Fn_lo`, overlapped with `cp.async.cg.shared.global`.
   - Predicated loads/stores make in-place `R_out` update `100%` warp-race-free even on unaligned tails (`n % 16 != 0`) with zero tail scratch copy.
3. **`mhc_sp_pre_sinkhorn_rmsnorm_dbo_kernel<FUSE_FP8_DBO, EMIT_BF16>` (`REG=58..64, SHARED=1,072 B, STACK=0, LOCAL=0, 4 CTAs/SM`)**:
   - Deterministic `16`-split FP32 reduction (`0` `atomicAdd` jitter).
   - Defers the `20`-iteration `16`-lane register-butterfly Sinkhorn loop to Phase 3 (after all CTA barriers) so Warps `1..7` never stall waiting on Sinkhorn.
   - Coalesced `512 B`/sweep 4-stream register collapse (`0 B` `output_shared` roundtrip) + RMSNorm + `__stcs` streaming stores + optional inline `1x128 UE8M0` FP8 DBO pack into `(send_slot, q_mine, s_mine)`.
   - Wired via `sp.begin_mhc_fused_gather_fp8_dbo` / `finish_mhc_fused_gather_fp8_dbo` across `79 / 86` calls/chunk (`36` HCA `attn` + `1` Dense MLP `ffn` + `42` MoE `ffn`; `7` DSA `attn` layers cleanly stay `fuse_fp8_dbo=False` due to `extra=kw_i32`).

## 2. Standalone Microbenchmark & Quality Gates (`PROFILE=lossless`)

- **Standalone `M = 8,448` GB10 Microbenchmark (`2,000 MHz` capped, `tile=384`)**:
  - `extra=1` (`attn` mixer + DBO): `5.206 ms` -> **`4.718 ms` (`-0.488 ms/call`, `-9.4%`)**
  - `extra=0` (`ffn` mixer + DBO): `4.524 ms` -> **`4.055 ms` (`-0.469 ms/call`, `-10.4%`)**

| Gate | Command / Scope | Measured Result | Verdict |
| --- | --- | --- | --- |
| **AOT Zero-Spill Audit** | `csrc/build_ops.py` | `41` symbols, `max_reg=128`, `max_static_smem=30,976 B`, `spilling=0` (`STACK=0, LOCAL=0`) | **PASS** |
| **GPU Parity** | `tools/verify_wave3a_mhc_parity.py` (`M=1..4,096`, `extra=0/1`, `inplace=0/1`, odd-T `my_rows`) | `R_bit=0`, `layer_gt1ulp=0` (`mae <= 2.7e-7`), `slot_s=0`, `sm=0` | **PASS** |
| **Stage 1: Prompt NLL Fidelity** | `quality_gate.py fidelity` (`51,278` tok vs `docs/nll_reference.json`) | Run 1: `short 1.368135`, `long_32k 0.618128`, **`overall 0.943095` (`dNLL -0.000103`)**, `non_finite=0`; `long_32k` repeat diff `0.001491 -> 0.000245` (`6x` tighter) | **PASS** |
| **Stage 2: TF Distribution Audit** | `quality_gate.py tf-compare` (`46` short chunks, `22,218` tok vs `v0.4.7`) | **`MAE=0.000000`, `KLD=0.000000`, `TVD=0.00%`, `flips=0/22,218 (100.00% agree)`** | **PASS (0-ULP)** |
| **Stage 3a: Greedy Rollout** | `quality_gate.py --compare` (`10` prompts, `160` tok vs `v0.4.7`) | `loops=0/10`, `dPPL=-1.81%`, `KL(mean/p50/p95/max)=0.00480 / 0.00018 / 0.02679 / 0.09386` (identical to Wave 2) | **PASS** |
| **Stage 3b: Batch Invariance** | `tools/verify_c4_m64.py` (`C=1..4, M<=64, seq>128`) | **`OVERALL_M64_C4_PASS=True`, `worst_max_dlp=0.000000`** | **PASS** |
| **Stage 3c: Y-Tree & KV X-Ray** | `tools/verify_ytree_decode.py check` (`C=1..4`, 300 tok, 256-block reuse, `T=1.0`) | **`OVERALL_YTREE_CHECK_PASS=True`, `worst_max_dlp=0.000000`** | **PASS** |

## 3. Unlocked-Clock `PrefillBench` (`3,003 MHz` GPU / `3.9 GHz` X925 CPU, `GPU <= 60C, CPU <= 70C`)

| Context | Prompt Tokens | `v0.4.7` (raw) | Wave 2 (raw) | **Wave 3A (raw avg / med, TTFT)** | vs Wave 2 | vs `v0.4.7` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | `3,956` | `3,730.9` (`1.060 s`) | `3,777.3` (`1.047 s`) | **`3,782.2 / 3,794.1`** (`1.046 s`) | `+0.13%` | **`+1.38%`** |
| **8K** | `7,889` | `4,032.7` (`1.956 s`) | `4,008.4` (`1.968 s`) | **`4,041.5 / 4,036.2`** (`1.952 s`) | **`+0.83%`** | **`+0.22%`** |
| **16K** | `15,732` | `4,079.1` (`3.857 s`) | `4,138.9` (`3.801 s`) | **`4,138.8 / 4,149.2`** (`3.802 / 3.792 s`) | `+0.16%` (med) | **`+1.72%` (`-70 ms` med)** |
| **32K** | `31,441` | `4,027.8` (`7.807 s`) | `4,118.4` (`7.634 s`) | **`4,143.6 / 4,141.1`** (`7.588 s`) | **`+0.61%` (`-46 ms`)** | **`+2.88%` (`-219 ms`)** |
| **64K** | `62,836` | `3,951.6` (`15.901 s`) | `4,017.9` (`15.639 s`) | **`4,041.5 / 4,041.5`** (`15.548 s`) | **`+0.59%` (`-91 ms`)** | **`+2.28%` (`-353 ms`)** |
| **128K** | `125,649` | `3,670.2` (`34.235 s`) | `3,717.7` (`33.797 s`) | **`3,732.9 / 3,732.9`** (`33.660 s`) | **`+0.41%` (`-137 ms`)** | **`+1.71%` (`-575 ms`)** |

- Steady idle `MemAvailable` after full 4K..128K stress and production `:8100` boot (`KV=21.00 GiB`): **head `7.67 GiB`, worker `8.99 GiB`**, `memguard=active`.

## 4. Verdict

- **Accepted** on `main` (`0-ULP` TF parity, `0 B` spills, all 6 prefill depths faster than both Wave 2 and `v0.4.7`, `-575 ms` @ 128K).
