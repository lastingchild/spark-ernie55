# 2026-12-02 Overnight Lossless Decode Tuning (`v0.4.2`, `150bd89cc`)

- **Date:** 2026-12-01 21:40 KST ~ 2026-12-02 09:27 KST (overnight tuning completed `02:55 KST`; serving-proxy-isolated full `sparkDash` re-run `08:00-08:19 KST`; serving polish `d84ef2898` `08:35-09:27 KST`)
- **Baseline:** `spark-ernie55:76fa03d16` (`v0.4.1`, `1M` context, `GPU_MEM_UTIL=0.90`, unlocked clocks: GPU `3,003 MHz`, CPU big cores `3.9 GHz` `performance` governor)
- **Final Image / Rev:** `spark-ernie55:d84ef2898` (`vllm-ernie` `5d9fd0375` + `150bd89cc` + `d84ef2898`, `sparknet` patches `0004` + `0005`, `DEV_TREE=0 DEV_UNFREEZE=0` after clean reboot of both nodes)
- **Plan:** [2026-12-01-overnight-decode-tuning-plan.md](../plans/2026-12-01-overnight-decode-tuning-plan.md)

## Executive Summary

Executed all tracks of the overnight lossless decode tuning plan under strict bit-exactness, `0 B` register-spill, and thermal-gated (`GPU <= 60°C, CPU <= 70°C`) verification on 2x NVIDIA DGX Spark (GB10, `sm_121a`, TP2 direct dual-port ConnectX-7 RoCE):

- **Adopted (6 wins shipped in `spark-ernie55:150bd89cc`)**:
  1. **Track 1A (`L2` row-banded L2 prefetch)**: Added `FFN_BANDS` / `NEXT_BANDS` and budget `<= 0` skip to `l2_prefetch.py` + `ernie5_5/nvidia/model.py`; set `tp2.sh` defaults `WO_BANDS=17-32=10,33-64=0`, `FFN_BANDS=33-64=0`, `NEXT_BANDS=33-64=0` (`-2.2 ms/step` at `T=0 C=8`, `-4.7 ms/step` on `code C=8`).
  2. **Track 2B (DSpark L0 `mhc_pre_broadcast`)**: Hoisted the DSpark Layer-0 mHC broadcast out of the stream loop into `finalize_mhc_broadcast_weights()` (`dspark.py`), feeding 2D `inputs_embeds` into `layers[0]` (`+0.8%..+1.2%` across `C=1..8`, `10/10 exact`).
  3. **Track 3.5 (`"block"` rejection sampling + `inplace_logits` + TP row-sharded control verification)**:
     - Added `"rejection_sample_method":"block"` to `scripts/tp2.sh` `_DEFAULT_SPEC_CONFIG` (activating Sun et al. Block Verification, TileLang verification, and vocabulary-shard sampled verification).
     - **3.5A (`inplace_logits`)**: Elides `tilelang_sampling.copy_logits` on contiguous FP32 verification logits when `logprobs_dims is None and sink is None` (`-136.5 us/step` at `M=64`).
     - **3.5B (`SPARK_ERNIE_SHARD_CTRL_VERIFY=1`, default ON)**: Added 3 zero-spill TileLang kernels (`concat_shards_{plain,multimax}_kernel` `REG=14..32`, `resample_row_shard_kernel` `REG=40`, `insert_row_shard_resampled_kernel` `REG=20`) in `tilelang_rejection.py` + `model_runner.py`. Halves RoCE transfer bytes via `all_to_all_rows` (`ceil(M/2)` rows of ERNIE's 201,216-vocab FP32 head = `804 KB/row`), fuses shard concat + bit-exact no-FMA `multimax`, elides `copy_logits`, and halves `top_p` / `local_stats` / `resample` work across any `M >= tp_size` (including compacted adaptive-verification batches). Isolated A/B: `-0.7` to `-1.6 ms/step` across `C=2..8`.
  4. **Track 4A (2-bank regime-separated IRLS confidence estimator)**: Maintained independent IRLS banks (`bank 0: T == 0` greedy, `bank 1: T > 0` stochastic) in `acceptance_estimator.py` / `speculator.py` / `model_runner.py` while keeping fixed-address `self.slope` / `self.intercepts` buffers for captured DSpark CUDA graphs (zero new Triton kernels, zero graph changes). Eliminated post-`T=1.0` contamination of greedy decoding (`-3.9%` `C=8` wall time immediately after `DecodeBench`).
  5. **Track 6A (`patches/sparknet/0004`)**: Dual-stage single-core CPU isolation for `sparknet-proxy` (`SPARKNET_ROCE_PROXY_ISOLATE=1` default) clearing the dedicated proxy CPU from caller and pre-existing sibling threads in standalone processes while remaining 100% compatible with vLLM's `cpu_affinity.py`.
  6. **Track 6B (`patches/sparknet/0005`)**: Single-lane inline 8-byte NaN-tagged tail completion for small 2-rank direct all-reduces (`DEFAULT_SINGLE_LANE_MAX_BYTES=12288`, `SPARKNET_ROCE_INLINE_TAIL=1`, launch-time scalar `inline_tail: T.int32` with zero GPU DRAM reads of `ctrl` and `REG=40, SPILL=0 B`). Cuts standalone RoCE latency by `-0.90` to `-1.25 us` (`-8.6%` to `-13.3%`) across `768 B..12 KiB` while collapsing p10-p90 jitter ~10x, delivering `-0.4` to `-0.5 ms/step` on `C=1/2/8` and `+1.0%..+1.5%` on `C=4/8` `T=0`.
- **Rejected / Skipped (logged in [rejected.md](../rejected.md))**: Track 1C (`evict_first` guardrail skip: `LDGSTS.E.BYPASS.128`), Track 1B `L3`/`L4` L2PF over-skip, Track 2A all-step `markov_w2` fusion, Track 3 Gumbel-Max coupling (`alpha=0.65..1.0`: bit-exact, regressed `prose C=8` because ERNIE's `multimax` quadratic stretch collapses ~70%+ of `T=1.0, top_p=0.95` steps to a 1-token nucleus), Track 4B `tau` tightening (`0.15/0.18/+0.04`), Track 5 (VHA/DSA/MoE all below Phase 0B ms/step gates), Track 6B `ctrl+36` DRAM read and `MAX=32768` cutoff.
- **New Verification Tooling**: `tools/check_spills.py` (offline `cuobjdump`/`nvdisasm` register & spill gate) and `tools/verify_gumbel_couple.py` (fixed-seed parity verifier for stochastic spec-decode changes).

## Final Production Benchmarks (`150bd89cc` vs `v0.4.1` `76fa03d16`)

Measured on clean-rebooted `head` + `worker`, pure production (`DEV_TREE=0 DEV_UNFREEZE=0`, `1M` context, `GPU_MEM_UTIL=0.90`, unlocked clocks GPU `3,003 MHz` / CPU `3.9 GHz` `performance`, thermal-gated `GPU <= 60°C, CPU <= 70°C`) with external serving-proxy traffic isolated during the `08:00-08:19 KST` `tools/bench_sparkdash_protocol.py --mode all` run.

### `sparkDash DecodeBench` (`maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `n=3` median)

| Prompt Type | Concurrency | `v0.4.1` agg | `150bd89cc` agg (per-stream) | Delta agg | `v0.4.1` ITL p50 | `150bd89cc` ITL p50 / p95 | Delta ITL p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `structured` | `C=1` | `142.0` | **`142.2 tok/s`** (`142.2`) | `+0.1%` | `55.5 ms` | **`55.1 / 62.0 ms`** | **`-0.4 ms`** |
| `structured` | `C=2` | `243.2` | `232.1 tok/s` (`118.8`) | `-4.6%` | `65.1 ms` | **`64.4 / 73.5 ms`** | **`-0.7 ms`** |
| `structured` | `C=4` | `372.8` | **`378.5 tok/s`** (`96.2`) | **`+1.5%`** | `82.2 ms` | **`80.7 / 91.6 ms`** | **`-1.5 ms`** |
| `structured` | `C=8` | `597.7` | **`609.5 tok/s`** (`76.1`) | **`+2.0%`** | `104.6 ms` | **`102.7 / 115.9 ms`** | **`-1.9 ms`** |
| `code` | `C=1` | `89.5` | **`91.5 tok/s`** (`91.5`) | **`+2.2%`** | `60.4 ms` | **`59.5 / 71.4 ms`** | **`-0.9 ms`** |
| `code` | `C=2` | `127.8` | **`131.5 tok/s`** (`68.5`) | **`+2.9%`** | `73.8 ms` | `74.7 / 87.9 ms` | `+0.9 ms` |
| `code` | `C=4` | `180.0` | **`184.7 tok/s`** (`51.5`) | **`+2.6%`** | `104.5 ms` | **`100.8 / 117.2 ms`** | **`-3.7 ms`** |
| `code` | `C=8` | `271.1` | `267.9 tok/s` (`36.8`) | `-1.2%` | `142.2 ms` | `142.6 / 165.8 ms` | `+0.4 ms` |
| `prose` | `C=1` | `45.4` | **`45.5 tok/s`** (`45.6`) | `+0.2%` | `48.3 ms` | **`48.0 / 54.8 ms`** | **`-0.3 ms`** |
| `prose` | `C=2` | `70.3` | `70.1 tok/s` (`37.7`) | `-0.3%` | `55.5 ms` | **`54.9 / 62.3 ms`** | **`-0.6 ms`** |
| `prose` | `C=4` | `114.0` | `112.1 tok/s` (`30.3`) | `-1.7%` | `69.7 ms` | **`69.0 / 83.6 ms`** | **`-0.7 ms`** |
| `prose` | `C=8` | `169.1` | **`169.2 tok/s`** (`24.0`) | `+0.1%` | `89.7 ms` | **`88.7 / 100.8 ms`** | **`-1.0 ms`** |

- `ITL p50` improved in **10 of 12** cells (`structured` faster at every concurrency `-0.4..-1.9 ms`, `prose` faster at every concurrency `-0.3..-1.0 ms`, `code C=4 -3.7 ms`). On the short `structured C=2` workload (`400` tokens/stream, `~3.5 s` e2e), a `135 ms` `TTFT p50->p95` arrival stagger (`184.5 -> 319.6 ms`) accounted for the `-4.6%` aggregate variance despite `ITL p50` improving (`65.1 -> 64.4 ms`).
- Earlier post-reboot run (`02:27-02:46 KST`, cold Bank-1 IRLS): `structured` `143.1 / 243.9 / 380.8 / 618.8 tok/s` (`C=8 ITL 102.4 ms`), `code` `94.9 / 132.0 / 185.4 / 268.5 tok/s`, `prose` `44.4 / 71.3 / 110.7 / 172.3 tok/s`.
- Immediate post-`DecodeBench` deterministic `T=0` (`max_tokens=256`, verifying 2-bank IRLS non-contamination): `C=1 49.3 tok/s (50.6 ms)`, `C=2 76.0 tok/s (7.41 s)`, `C=4 126.6 tok/s (9.08 s, 85.1 ms)`, **`C=8 177.1 tok/s (12.69 s, 119.4 ms)`**.

### `sparkDash PrefillBench` (`4K..128K`, raw / calibrated `tok/s`)

| Context | Prompt Tokens | `v0.4.1` raw | `150bd89cc` raw | `150bd89cc` cal | `150bd89cc` TTFT p50 (p95) | Delta raw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4K` | `3,956` | `3,651.2` | **`3,663.7`** | `4,165.8` | **`1.080 s`** (`1.084 s`) | **`+0.34%`** |
| `8K` | `7,889` | `3,835.1` | **`3,861.7`** | `4,124.4` | **`2.043 s`** (`2.073 s`) | **`+0.69%`** |
| `16K` | `15,732` | `3,921.6` | **`3,931.8`** | `4,064.0` | **`4.001 s`** (`4.005 s`) | **`+0.26%`** |
| `32K` | `31,441` | `3,943.9` | **`3,972.5`** | `4,038.9` | **`7.915 s`** (`7.935 s`) | **`+0.73%`** |
| `64K` | `62,836` | `3,840.4` | **`3,861.5`** | `3,892.7` | **`16.272 s`** (`16.277 s`) | **`+0.55%`** |
| `128K` | `125,649` | `3,586.3` | **`3,591.0`** | `3,604.4` | **`34.990 s`** (`35.007 s`) | **`+0.13%`** |

### CopyDrafter & Mixed Prefill+Decode ITL Regression Checks (`150bd89cc`, `1M`)

- **CopyDrafter (`bench_copy_drafter.py`, `T=0`, `thinking=false`)**: `code_edit_4k` `154.9 tok/s` (`step 71.7 ms`), `code_edit_16k` `149.3` (`72.8 ms`), `rag_quote_16k` `147.3` (`72.5 ms`), `rag_quote_48k` **`133.1 tok/s`** (`+5.2 tok/s` vs `v0.4.1` `127.9`), `rag_quote_96k` `125.3`, `json_echo_4k` **`161.2 tok/s`** (vs `160.4`).
- **Mixed Prefill+Decode ITL (`bench_mixed_itl.py`)**:
  - `C2+32K`: `agg_dec=50.8 tok/s`, ITL `p50/p95/max = 61.4 / 585.7 / 643.4 ms`, `pre=3,367.9 tok/s` (vs `v0.4.1` `p95 592.7`, `pre 3,329`)
  - `C2+64K`: `agg_dec=34.7 tok/s`, ITL `p50/p95/max = 63.1 / 626.3 / 714.0 ms`, `pre=3,265.4 tok/s` (vs `v0.4.1` `p95 626.6`, `pre 3,254`)
  - `C4+32K`: `agg_dec=89.0 tok/s`, ITL `p50/p95/max = 85.1 / 607.5 / 645.2 ms`, `pre=3,228.9 tok/s` (vs `v0.4.1` `dec 88.1`, `max 657.0`)
  - `C4+64K`: `agg_dec=62.6 tok/s`, ITL `p50/p95/max = 85.8 / 650.2 / 705.7 ms`, `pre=3,160.8 tok/s` (vs `v0.4.1` `p95/max 654.0 / 716.5`, `pre 3,152`)

## Per-Track Investigation & Ablation Details

### Track 1 — Row-Banded L2 Prefetch (`L2` Adopted, `L3`/`L4`/`1C` Rejected)
- Added `FFN_BANDS` and `NEXT_BANDS` (`make_ffn_plan`, `make_next_plan`, `budget <= 0 -> None`) to `vllm/models/deepseek_v4_1/l2_prefetch.py` and wired into `vllm/models/ernie5_5/nvidia/model.py`.
- Sweep (`T=0` + `DecodeBench`):
  - **`L2` (`WO=17-32=10,33-64=0`, `FFN=33-64=0`, `NEXT=33-64=0`)**: `-2.2 ms/step` at `T=0 C=8`, `-4.7 ms/step` on `code C=8`, zero regression at `C=1..4`. **Adopted as `tp2.sh` default.**
  - `L3` (`>=17=0`) and `L4` (`>=25=0`): Regressed `C=4` (`-1.5%`, `-1.9%`) and `C=8` (`-2.1%`, `-0.2%`). **Rejected.**
  - Track 1C (`evict_first` on `vocab_packed_projection_kernel`): Skipped under Phase 0 guardrail because the kernel uses `LDGSTS.E.BYPASS.128` (`cp.async`).

### Track 2 — DSpark L0 `mhc_pre_broadcast` (2B Adopted, 2A Rejected)
- **2B**: Hoisted DSpark Layer-0 mHC broadcast weights into `finalize_mhc_broadcast_weights()` (`dspark.py`) and passed 2D `inputs_embeds` directly to `layers[0]`, yielding `+0.8%..+1.2%` across `C=1..8` (`10/10 exact`). **Adopted.**
- **2A**: All-step fused `markov_w2` regressed `C=4 -1.6%` and `C=8 -2.4%`. **Rejected.**

### Track 3 — Gumbel-Max Coupling (Proven Bit-Exact, Rejected & Reverted)
- Implemented and verified 100% bit-exactness against `ref_nospec_seed42.json` via `tools/verify_gumbel_couple.py`, plus `10/10 exact` on `quality_gate`.
- Across `alpha in {0.65, 0.80, 0.90, 1.00}`, `prose C=8` regressed monotonically (`169.1 -> 155.4..167.5 tok/s`).
- **Root cause**: ERNIE-5.5's `multimax` quadratic stretch (`x < 8.75`) concentrates probability mass so sharply that ~70%+ of `T=1.0, top_p=0.95` verification steps collapse to a 1-token nucleus (`p(top1) > 0.95`), where Gumbel coupling provides negligible acceptance gain while adding kernel overhead. Cleanly reverted.

### Track 3.5 — Block Verification + `inplace_logits` + TP Row-Sharded Control Verification (Adopted)
- Audit found `scripts/tp2.sh` omitted `"rejection_sample_method":"block"`, leaving `v0.4.1` on token-by-token Triton `"standard"` rejection sampling (disabling Sun et al. Block Verification, TileLang verification, and vocabulary-shard sampled verification).
- **3.5A (`inplace_logits`)**: Skips `tilelang_sampling.copy_logits` in `sampler.py` / `rejection_sampler.py` when `logprobs_dims is None and sink is None` (`-136.5 us/step` at `M=64`).
- **3.5B (`SPARK_ERNIE_SHARD_CTRL_VERIFY=1`, default ON)**:
  - For ERNIE's `201,216`-vocab FP32 head (`804 KB/row`), `all_to_all_rows` halves RoCE transfer volume from `M` rows to `ceil(M/2)` rows per rank across any `M >= tp_size` (including `C=1 M=8` and adaptive-verification compacted batches where `_cu_num_logits_np_exact == False`).
  - Added 3 zero-spill TileLang kernels in `tilelang_rejection.py`: `concat_shards_{plain,multimax}_kernel` (fuses shard concat + bit-exact no-FMA `vllm_eval_multimax_rt`, `REG=14..32, SPILL=0 B`), `resample_row_shard_kernel` (`REG=40, SPILL=0 B`), `insert_row_shard_resampled_kernel` (`REG=20, SPILL=0 B`).
  - Isolated A/B under `"block"` (`Track 3.5B ON` vs `OFF`): `-0.7` to `-1.6 ms/step` across `C=2..8` (`structured C=2 -1.6 ms`, `C=4 -0.8 ms`, `C=8 -1.1 ms`; `code C=4 -1.2 ms`, `C=8 -0.7 ms`; `prose C=8 -1.5 ms`; fixed-seed `C=1 -0.40 ms`, `C=8 -0.72 ms`), 100% bit-exact parity (`c1_p95 2/2`, `c1_tk 2/2`, `c1_t1_p1 1/1`).

### Track 4 — Confidence Gate 2-Bank IRLS (4A Adopted, 4B Rejected)
- **4A**: Added independent `T == 0` (bank 0) and `T > 0` (bank 1) IRLS accumulators in `acceptance_estimator.py`, copying the active bank's coefficients into the fixed-address `self.slope` / `self.intercepts` buffers read by captured DSpark CUDA graphs. Passed GPU isolation test and eliminated post-`DecodeBench` `T=0` wall-time degradation (`13.49 -> 12.96 s`, `-3.9%`).
- **4B (`tau` tightening `0.15/0.15/0.18/+0.04`)**: Over-pruned drafts across `structured C=8` (`607.3 -> 603.8`), `code C=8` (`274.7 -> 259.0`), `prose C=8` (`167.8 -> 163.0`). **Rejected; kept `0.15 / 0.11 / 0.14 / +0.03`.**

### Track 6 — `sparknet` RoCE Proxy Isolation (6A) & Single-Lane Inline 8B Tail-Tag (6B)
- **6A (`0004`)**: Dual-stage single-core CPU isolation (`roce_start` clears `proxy_cpu` from caller thread; `place_proxy_thread` scans `/proc/self/task/*` clearing `proxy_cpu` from sibling threads when `CPU_COUNT > 1`). Verified `isolated=41` in standalone process and 100% compatible with vLLM's `cpu_affinity.py`.
- **6B (`0005`)**: Single-lane 1-WQE `nbytes + 8` RDMA write alternating HCA lane `seq % width` with 64-bit IEEE-754 NaN-tagged tail `seq ^ 0x7FF5D1A900000000ULL` (`ROCE_MODE_INLINE_TAIL = 0x40000000u`), keeping `all_gather` / `reduce_scatter` / `exchange` untouched.
  - **Key GB10 lesson**: Initial prototype reading `ctrl + 36` (`ld.relaxed.sys.global.u32`) on the GPU serialized behind L2 prefetch DRAM traffic (`+1.4..1.8 ms/step` penalty at `C=2..8`). Moving `inline_tail: T.int32` to a launch-time scalar kernel parameter (constant memory, 0 DRAM reads) eliminated the penalty completely while maintaining `REG=40, SPILL=0 B`.
  - **Standalone 2-node ConnectX-7 micro-benchmark** (CUDA graph 100 ops, 9 trials, `bf16`):
    - `768 B`: `8.12 -> 7.08 us` (`-12.8%`, `p90 8.30 -> 7.17 us`)
    - `6,144 B` (VHA `M=8`, 46x/step): `9.42 -> 8.17 us` (`-13.3%`, `p10-p90` spread `0.76 -> 0.07 us`)
    - `8,192 B`: `9.05 -> 8.53 us` (`-5.7%`)
    - `12,288 B` (VHA `M=16`, 46x/step): `10.42 -> 9.52 us` (`-8.6%`, `p10-p90` spread `0.80 -> 0.05 us`)
    - `16,384..32,768 B`: median lower (`-0.54..-0.74 us`) but `p90` tail spikes (`13.69..17.87 us`); `49,152 B` exact crossover (`12.97` vs `12.95 us`); `65,536 B` 2-lane faster (`14.69` vs `16.41 us`).
  - **Live 3-repeat `T=0` cutoff A/B/C (`stock` vs `MAX=32768` vs `MAX=12288`)**:
    - `MAX=32768` regressed `C=4` (`85.4 -> 87.4 ms`, `p95=206.4 ms`) -> rejected.
    - **`MAX=12288` (adopted default)**: beat or matched `stock` at every concurrency (`C=1 50.5 -> 50.0 ms`, `C=2 61.8 -> 61.4 ms` / `p95 75.4 -> 73.3 ms`, `C=4 122.9 -> 124.8 tok/s`, `C=8 172.5 -> 174.2 tok/s` / `120.9 -> 120.4 ms`).
  - Passed all 100 `sparknet` CPU unit tests (including ASan/UBSan C simulator with `world=2` mixed-size boundary crossings and `uint32` wraparound), 32-case x 3-dtype + 500-replay mixed CUDA-graph 2-node GPU stress test, and `0 B` spills.

## Integrity, Spills & UMA Headroom Summary (`150bd89cc`, Clean Reboot, `DEV_TREE=0 DEV_UNFREEZE=0`)

- **KV Cache Pool**: `3,445,094 tokens` (`3.29x` @ `1M`, `6.57x` @ `524K`).
- **Register Spills (`tools/check_spills.py --max-spills 0`)**:
  - `oneshot_allreduce_kernel`: `REG=40, SPILL=0 B (STK=0, LOC=0)`
  - `resample_row_shard_kernel`: `REG=40, SPILL=0 B`
  - `concat_shards_multimax_kernel`: `REG=32, SPILL=0 B`
  - `insert_row_shard_resampled_kernel`: `REG=20, SPILL=0 B`
  - `concat_shards_plain_kernel`: `REG=14, SPILL=0 B`
- **`quality_gate` (`256` tok vs `v0.4.1`)**: `exact=10/10`, `mean_ppl=1.2860` (`dPPL=+0.00%`), `KL(p50/p95/max)=0.00000/0.00000/0.00000` (`n=2408 tok`, `loops=0/10`).
- **`verify_c4_m64`**: `0.000000 max_dlp` across Check 1 (`M<=64`), Check 2 (`C=1..4`), Check 3 (concurrent `C=4`), Check 4 (`seq>128`), `OVERALL_M64_C4_PASS=True`.
- **Post-startup `jit_monitor` warnings**: `0` on both `head` and `worker`.
- **UMA `MemAvailable`**: clean-boot `head` `5.83 GiB` / `worker` `7.33 GiB`; 20-min full `DecodeBench + 128K PrefillBench` stress min `head` **`4.00-4.15 GiB`** / `worker` **`5.52-5.56 GiB`**; post-suite idle `head` **`6.01-6.12 GiB`** / `worker` **`7.48-7.54 GiB`** (`memguard=active`).

## Serving Polish Addendum (`d84ef2898`, `08:35-09:27 KST`)

- **Cache usage reporting (`scripts/tp2.sh`)**: Enabled `--enable-prompt-tokens-details` by default so OpenAI (`prompt_tokens_details.cached_tokens`) and Anthropic (`/v1/messages` `cache_read_input_tokens` / `cache_creation_input_tokens`) expose live GPU prefix-cache hits.
- **Anthropic `/v1/messages` system-block separation (`vllm/entrypoints/anthropic/serving.py`)**: Changed `_convert_system_message` and `_extract_system_text` from `"".join(...)` to `"\n\n".join(...)` so multiple Anthropic `system` text blocks and merged inline `system` blocks are separated by blank lines instead of colliding without whitespace. On an isolated tool-free Korean tax prompt, fixing the missing separator alone dropped ERNIE's Token-0 empty-`</ernie:think>` probability from `26.9%` to `0.3%`.
- **ERNIE Token-0 empty-think guard (`vllm/v1/worker/gpu/model_runner.py`, `SPARK_ERNIE_NO_EMPTY_THINK=1` default ON)**:
  - **Root cause**: On `T=1.0, top_p=0.95` tool-calling turns, ERNIE 5.5 places up to `18-57%` Token-0 probability on `</ernie:think>` immediately after `<ernie:think>`, causing Turn 1 to emit an empty `<ernie:think></ernie:think>`. Once an empty think block enters history, Turn 2 jumps to `86.3%` `</ernie:think>`, locking multi-turn tool sessions into zero reasoning through the final answer.
  - **Fix**: When `prefill_token_ids[-1] == <ernie:think>` (`19`) on an ERNIE 5.5 request, masks `</ernie:think>` (`20`) to `-inf` on the single prefill-completion step (Token 0 only, post-`multimax`), then clears the per-slot flag immediately. Requests with thinking disabled end with `</ernie:think>` (`20`) and are untouched; steady-state decode steps (`step >= 1`) incur `0` extra kernels and stay on all fast shard paths.
- **Verification on clean-rebooted `spark-ernie55:d84ef2898` (`DEV_TREE=0 DEV_UNFREEZE=0`)**:
  - Thinking guard: `20/20` (`100%`) thinking across Q1, Q2, Q2+tools, and adversarial Turn 2 after an empty Turn 1 (previously `86.3%` empty-think); `enable_thinking=False` remains `reasoning=None`; warm `/v1/messages` reports exact `cache_read_input_tokens`.
  - `quality_gate (256)` vs `150bd89cc`: **`exact=10/10`** (`2,408/2,408` tok), `mean_ppl=1.2860` (`dPPL=-0.00%`), `KL(p50/p95)=0.00000/0.00000`, `loops=0/10`.
  - `verify_c4_m64`: **`OVERALL_M64_C4_PASS=True`** (`0.000000 max_dlp` across Checks 1-4).
  - Anthropic conversion sync tests (`test_anthropic_messages_conversion.py`): `61/61` passed.
  - Post-startup `jit_monitor` warnings: `0` on both `head` (`52 -> 52`) and `worker` (`51 -> 51`); `head` `5.95 GiB` / `worker` `7.35 GiB` `MemAvailable`, `memguard=active`.
