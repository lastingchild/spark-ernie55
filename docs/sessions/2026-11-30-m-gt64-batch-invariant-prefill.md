# 2026-11-30 `M > 64` Batch-Invariant Prefill, Mixed-Step Decode Isolation, and Opt-In Strict Mode

- **Date**: 2026-11-30 (KST)
- **Cluster**: `spark-head` + `spark-worker` (`2x NVIDIA DGX Spark GB10`, `sm_121a`, `TP=2`)
- **Commit (`vllm-ernie`)**: [`e6ba54b7e`](https://github.com/seoulinfomaster/vllm-ernie) (`ernie55` branch above `fe07a200c`, synced into `overlay/` at `e6ba54b7e`, tested live via `DEV_TREE=1` on `spark-ernie55:d34b4d570`)
- **Clock State**: **Unlocked throughout** — **`GPU 3,003 MHz` (max SM boost) / `CPU 3.9 GHz performance` (`2.808 GHz` little cores)** on both `spark-head` and `spark-worker`
- **Artifacts**: `/home/kt/repos/silver-brick/.claude/work/20261129-m-gt64-rewrite/`

## 1. Objective & Architecture

Extending batch-invariance beyond the `M <= 64` verify boundary (`5aa73fa55`) without regressing unlocked 4K–128K prefill or `M <= 64` speculative decode:

- **Default Mode (`SPARK_ERNIE_INVARIANT_PREFILL_DENSE=1`, `SPARK_ERNIE_INVARIANT_PREFILL_MISC=1`, `SPARK_ERNIE_ISOLATE_MIXED_DECODE_64=1`, `SPARK_ERNIE_STRICT_PREFILL_INVARIANCE=0`)**:
  - Preserves exact `fe07a200c` `M <= 64` decode/verify kernels (`packed_vocab_projection` for Router/Compressor, `mxfp8_gemm_decode`, `BM=16, nw=4, ns=3` Triton BMM, split-K `wk_weights_proj`, `T4` `cpb=13`/`1`, `T6` fused mHC).
  - Unifies Dense FP8 and grouped `wo_a` onto TileLang MXFP8 (`block_K=128`, `PREFILL_FP8_CONFIGS`), removes the `65..255` TF32 mHC island (`mhc_post_project_prefill >= 65`), extends `T1`/`T2`/`T5` (`bf16_gemm` at `M > 64`), tunes MoE prefill occupancy (`prefill_gate_up_threads=256`), and isolates active `M <= 64` decode steps from `M > 64` prefill chunks in `Scheduler` (`_isolate_mixed_decode_64`), while keeping `hca_sm120` + FP8 VHA + `SP > 256` enabled for full prefill speed.
- **Opt-In Strict Full-M Mode (`SPARK_ERNIE_STRICT_PREFILL_INVARIANCE=1`)**:
  - Disables SP (`should_use_sp -> False`), FP8 VHA (`tp2_vha_fast -> False`), `mhc` `> 512` L2-tiled divergence, `dsa_sm120` `rows <= 64` split-KV branch, and chunks FlashInfer sparse MLA prefill by `64` rows; switches `M <= 64` Router/Compressor/mHC to `bf16_gemm_decode` (`TL_DISABLE_WARP_SPECIALIZED=True`) and `mhc_post_project_prefill`.

## 2. Standalone Audit & Tuning (`spark-head`, Unlocked `3,003 MHz`)

- **Dense FP8 (`phase0_audit`, `phase123_sweep`)**:
  - All 13 ERNIE TP2 dense shapes and grouped `wo_a` (`groups=4, N=1024, K=4096`) hit `0.00e+00` max diff across `dec16` / `dec64` / `pref128` / `pref4199`.
  - Setting `l2_bytes // 2` + `PREFILL_FP8_CONFIGS` (`swizzle_panel=6` on `(6144,4096)` raised TileLang `66.0 -> 171.5 TFLOP/s`, `1.02x` DeepGEMM at `M=4199`) beat or matched DeepGEMM on `(4096,8192)` (`0.95x`), `(4096,7168)` (`0.82–0.97x`), `(8192,1024)` (`0.91–0.95x`), `(2048,4096)` (`1.00x`), and `(4096,2048)` (`0.96x` at 4K), with `(16384,1024)` at `1.14–1.17x` and grouped `wo_a` (`sw6`) at `1.04–1.09x`.
- **MoE (`MoeExpertsV41Plan`, `E=512, topk=10, situ`)**:
  - Confirmed `0.000e+00` max diff across `M=1..8192` (`bm=16/32/96`) under both Uniform and Zipf routing (`hq/sf/y/out = 0.0e+00`).
  - `prefill_gate_up_threads=256` (`bm=96, ns=3, dns=3, sw=6`) cut Zipf `8192` latency from `16.748 ms` to `15.834 ms` (`-0.914 ms/L`) and Uniform `8192` from `16.048 ms` to `14.015 ms` (`-2.033 ms/L`, `diff=0.0e+00`), saving `-38 to -45 ms` over 42 MoE layers (`-85 ms` uniform).
- **Non-Dense & `mHC` (`Phase 3`)**:
  - **mHC (`65..255` TF32 island removed)**: Lowering `mhc_post_project_prefill` threshold from `256` to `65` eliminates the `1.562e-02` TF32 drift (`direct BF16x2` measures `0.054 ms` at `M=65` vs `0.077 ms` old path).
  - **`T5` (`bf16_gemm` at `M > 64`)**: `0.0e+00` vs `16x64_ns3` across `M=1..8192` and matches/beats cuBLAS at 4K/8K (`router` `0.461` vs `0.463 ms`, `comp_128` `0.340` vs `0.342 ms`, `comp_256` `0.371` vs `0.387 ms`); `M <= 64` retains 12-bit `packed_vocab_projection` in Default Mode (`100%` `fe07a200c` parity).
  - **`T1` (`mla_attention.py`)**: Extended `_bmm_small_m_invariant_kernel` with `BM=64` (`0.0e+00` vs `BM=16`), beating `torch.bmm` on `W_UK_T` (`1.746` vs `1.852 ms` at 8K) and tracking closely on `W_UV` (`1.838` vs `1.786 ms`).
  - **`T2` (`wk_weights_proj`)**: Extended `_wk_proj_batch_invariant` to `M > 64` via `1024`-row chunked `BM=64` (`0.0e+00` across `1..8192`).
  - **`T3` (`merge_swa_topk`)**: Kept gated to `_STRICT_PREFILL_INVARIANCE` (saves `22.05 ms` / 6 layers at 8K in Default Mode).

## 3. Code Changes Implemented (`vllm-ernie` `e6ba54b7e`)

- `vllm/models/deepseek_v4_1/tilelang/gemm.py`: `PREFILL_FP8_CONFIGS` + `l2_bytes // 2` fallback `swizzle_panel=6` in `fp8_prefill_config`.
- `vllm/models/ernie5_5/nvidia/quant_config.py`: `Ernie5_5TileLangFP8LinearMethod` (`max_rows=None`) and `Ernie5_5TileLangWoAMethod` prefill kernel declare gated by `SPARK_ERNIE_INVARIANT_PREFILL_DENSE` (default `"1"`).
- `vllm/model_executor/layers/fused_moe/tilelang.py`: `prefill_gate_up_threads=256` (`SPARK_ERNIE_MOE_PREFILL_THREADS`).
- `vllm/models/ernie5_5/mhc.py`: `mhc_post_project_prefill` threshold `65` (Default Mode) / `1` (`STRICT=1`); bypasses `> 512` L2-tiled branch under `STRICT=1`.
- `vllm/model_executor/layers/attention/mla_attention.py`: `BM=16, nw=4, ns=3` preserved for `M <= 64`; `BM=64` added for `M > 64`.
- `vllm/models/ernie5_5/nvidia/attention.py`: Extended `Ernie5_5Compressor`, `_tilelang_wo_a_prefill`, `_gated_wo_b` (with 3D `z` handling), non-SP `qr` / `q_c` MXFP8 casts, `T2` `wk_weights_proj`, and gated `tp2_vha_fast` / `T3` sort under `STRICT=1`.
- `vllm/models/ernie5_5/nvidia/moe.py`: Added `bf16_gemm` prefill router for `M > 64` (preserving `packed_vocab_projection` for `M <= 64` in Default Mode) and non-SP MXFP8 routing on `Ernie5_5MLP`, `Ernie5_5RoutedOutputTransform`, and `Ernie5_5MoE.forward`.
- `vllm/models/ernie5_5/nvidia/sp_prefill.py`, `vllm/models/ernie5_5/nvidia/dsa_sm120.py`, `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py`: Added `STRICT=1` guards (disable SP, unify `dsa_sm120` onto `extend_k`, 64-row chunking in `_forward_prefill`).
- `vllm/v1/core/sched/scheduler.py`: Added `_isolate_mixed_decode_64` (`SPARK_ERNIE_ISOLATE_MIXED_DECODE_64`, default `"1"`), alternating pure `M <= 64` decode/short-piggyback steps and isolated prefill steps so incoming `M > 64` prefills never perturb running decode streams.

## 4. Live TP2 Verification (`GPU 3,003 MHz / CPU 3.9 GHz`)

1. **Check A (`verify_c4_m64.py --quick`)**: `OVERALL_M64_C4_PASS=True` (`0.000000` across `C=2..4`, `64/64` exact).
2. **Check B (`probe_m_gt64_coalesced.py`, Default Mode + Scheduler Isolation)**:
   - **`Sweep C-prose` (`ko_short_1 pt=42`, `code_1 pt=30` + concurrent cold prefill `pt=24, 80, 512`)**: **`6/6 exact (160/160 tokens, max_dlp=0.000000)`**.
   - **Anti-starvation (`C=4` 256-tok decode + two concurrent `4K` prefills)**: All 6 requests completed cleanly (`pf4k_1 2.866s`, `pf4k_2 2.585s`, `dec_0..3 8.193–8.994s`).
3. **Check C (`quality_gate.py`, 256 tok, 10 prompts)**:
   - **Default `TAU=0.15` vs `TAU=0`**: **`exact=10/10` (`2,408/2,408` tokens), `KL=0.00000/0.00000/0.00000`, `dPPL=+0.00%`, `loops=0/10`**.
   - **Default `TAU=0.15` vs `fe07a200c` baseline (`qg_t1t6_tau0.json`)**: `7/10 exact` — all 7 `pt <= 64` prompts are `100%` bit-exact (`0.00000` KL, `+0.00%` dPPL); overall `mean_ppl 1.2913 -> 1.2860` (`dPPL=-0.41%`, `loops=0/10`).
4. **Check D & Check F (Frozen-Cache Default Mode Restore, `DEV_UNFREEZE=0` + `DEV_TREE=1`)**:
   - Startup clean (`health 200`, `memguard=active`, zero post-startup TileLang JIT or frozen-cache errors on either rank).
   - **`bench_ernie.py` vs `fe07a200c`**:
     - `decode-code T=0` (`pt=57 <= 64`): **`67.0 tok/s`** (`acc=3.70, step=55.2 ms`, `100.0%` of `fe07a200c`)
     - `decode-en T=0` (`pt=42 <= 64`): **`52.1 tok/s`** (`acc=2.63, step=50.5 ms`, `100.6%` of `fe07a200c`)
     - `prefill-4k`: **`3,106.5 tok/s`** (`1.324s`, `100.8%` of `fe07a200c`)
     - `prefill-8k`: **`3,662.0 tok/s`** (`2.235s`, `100.6%` of `fe07a200c`)
     - `decode-ko T=0` / `T=0.6` (`pt=78 > 64`): `53.6` (`acc=2.74, step=51.2 ms`) / `53.4 tok/s` (`acc=2.90, step=54.3 ms`). Same `51.2 ms` step time as `fe07a200c` (`51.2 ms`); `acc` delta reflects `pt=78` using TileLang MXFP8 + direct BF16x2 mHC instead of DeepGEMM/TF32.
   - **`live_probe.py --c4-only`**: `code_T0 175.7 tok/s` (`acc=4.69, step=26.6 ms`, `+5.7%` vs `fe07a200c`), `prose_T0 114.7 tok/s` (`acc=2.15, step=19.0 ms`), `prose_T1.0 115.0 tok/s` (`acc=2.29, step=20.2 ms`).
   - **Needles (thermal-gated `GPU<=60C / CPU<=70C`)**: `16K` (`pt=15,297`, `4.981s`, `3,070.9 tok/s`), `64K` (`pt=60,931`, `17.992s`, `3,386.5 tok/s`), `128K` (`pt=121,796`, `38.966s`, `3,125.7 tok/s`) — **`3/3 ok=True`**.
   - **sparkDash `PrefillBench` (thermal-gated `GPU<=60C / CPU<=70C`)**: `4K 3,317.6 raw (1.192s)`, `8K 3,618.7 raw (2.180s)`, `16K 3,610.7 raw (4.357s)`, `32K 3,597.7 raw (8.739s)`, `64K 3,466.5 raw (18.127s)`, `128K 3,151.7 raw (39.868s)` — within run-to-run variance of baseline.
5. **Check E (`SPARK_ERNIE_STRICT_PREFILL_INVARIANCE=1`, Opt-In)**:
   - **`Sweep A1` (`M = 9..2048`)**: **`M = 9..256` (`9, 64, 65, 80, 96, 127, 128, 129, 160, 255, 256`) ALL measured `max_dlp = 0.000000`** (`4x` larger invariant band than `M <= 64`), and `257..513` was flat (`prev=0.000000`). Residual non-zero jumps remain above `256`: `256->257 (0.169956)`, `513->640 (0.193926)`, `640->820 (0.285819)`, `1024->1025 (0.202685)`, and `1536->1640 (0.267928)`.
   - **`Sweep B-prose` (`sum_pt=525 > 256`)**: `0/4 exact` (`tok0_dlp=0.375..1.690`). **`Sweep C-prose`**: `6/6 exact (0.000000)`.
   - **`bench_ernie.py` under `STRICT=1`**: `decode-code T=0 60.5`, `decode-ko T=0 51.6`, `decode-ko T=0.6 50.8`, `decode-en T=0 42.1`, `prefill-4k 1,899.6` (`2.165s`), `prefill-8k 2,004.7 tok/s` (`4.082s`) — quantifies the throughput cost of disabling SP/FP8-VHA, confirming opt-in-only placement.
