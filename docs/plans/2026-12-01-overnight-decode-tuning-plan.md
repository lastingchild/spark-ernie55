# 2026-12-01 Overnight Lossless Decode Tuning Plan (Pico v2 + Tessera + Code-Audit Synthesis)

- **Created:** 2026-12-01 14:32 KST (Updated 2026-12-01 21:33 KST after deep code & checkpoint audit)
- **Scheduled Window:** 2026-12-02 early morning KST (overnight autonomous run)
- **Status:** Ready for execution (6 code-audit pitfalls resolved + 5 codebase-specific lossless levers added)
- **Target Environment:** 2x NVIDIA DGX Spark (GB10, `sm_121a`, TP2, direct dual-port ConnectX-7 RoCE twin-x4 `rocep1s0f0,roceP2p1s0f0`, `MemTotal 123.18 GiB` UMA, default `MAX_MODEL_LEN=1048576` `1M`, `GPU_MEM_UTIL=0.90`, `--cpuset-cpus=5-19`)
- **Baseline:** `spark-ernie55:76fa03d16` (`v0.4.1`, `vllm-ernie` `76fa03d16`, `DEV_TREE=0 DEV_UNFREEZE=0`)
  - `sparkDash DecodeBench` (`1M`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `n=3` median, unlocked clocks):
    - `structured`: `142.0 / 243.2 / 372.8 / 597.7 tok/s` (`C=1 / C=2 / C=4 / C=8`; `C=1 ITL 55.5 ms`, `C=8 ITL 104.6 ms`)
    - `code`: `89.5 / 127.8 / 180.0 / 271.1 tok/s` (`C=1 ITL 60.4 ms`, `C=8 ITL 142.2 ms`)
    - `prose`: `45.4 / 70.3 / 114.0 / 169.1 tok/s` (`C=1 ITL 48.3 ms`, `C=8 ITL 89.7 ms`)
  - `sparkDash PrefillBench` (`1M`, raw): `4K 3,651.2` / `8K 3,835.1` / `16K 3,921.6` / `32K 3,943.9` / `64K 3,840.4` / `128K 3,586.3 tok/s`
  - Integrity: `quality_gate (256)` `10/10 exact`, `KL=0.00000`, `dPPL=+0.00%`, `loops=0/10`; `verify_c4_m64` `0.000000 max_dlp`; KV `3.44M` tok; `head MemAvailable 6.16 GiB` idle / `4.01 GiB` stress min.
- **Pre-Verified Checkpoint Facts (`head` `config.json` & `model-00128-of-00128.safetensors`):**
  - `vocab_size = 201,216` (TP2 shard = `100,608` rows), `hidden_size = 4,096`
  - `dspark_block_size = 7`, `dspark_markov_rank = 256`, `dspark_target_layer_ids = [40, 41, 42]`
  - TP2 12-bit packed `markov_w2` shard size = `100,608 * 256 * 1.5 B = 38,633,472 B` (**`36.84 MiB` / `38.63 MB`**, strictly larger than GB10's `24 MiB` L2 cache)
  - `lm_head.multimax_ranges` (`r`): `[15.625, 15.9375, 8.75, 0.3671875]`
  - `lm_head.multimax_ts` (`t`): `[-0.1337890625, 0.279296875, -0.09765625, -0.0301513671875]` (unimodal peak at `x ≈ 21.58`, slope `0.12..0.48` on `x in [12, 20]`, quadratic tail penalty `-0.09765625 * (8.75 - x)^2` on `x < 8.75`)
- **Source Reviews & Guardrails:**
  - [2026-12-01-pico-spark-max-adoption-review.md](../sessions/2026-12-01-pico-spark-max-adoption-review.md) (`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark@3dc75a0`)
  - [2026-12-01-tessera-adoption-review.md](../sessions/2026-12-01-tessera-adoption-review.md) (`kindlingai/tessera@3d0e788`, `v0.4.18`)
  - [rejected.md](../rejected.md) · [kernel-map.md](../kernel-map.md) · [model.md](../model.md)

---

## 1. Executive Summary & Target Gains

This plan synthesizes the code-verified lossless opportunities from `pico-spark-max`, `tessera`, and a direct line-by-line audit of `vllm-ernie` + `sparknet` into an ordered overnight execution pipeline. All **Python / TileLang tracks (Phase 0, Tracks 1 to 5)** iterate rapidly via `DEV_TREE=1 DEV_UNFREEZE=1` (`./scripts/dev-sync.sh`), **Track 6 (`sparknet` RoCE)** validates via live `EXTRA_MOUNTS` bind-mount before patching, and **Phase 7** consolidates all accepted wins into a single standalone Docker build + clean-reboot verification.

| Order | Track | Source | Iteration Mode | Expected Impact | Risk |
|---:|---|---|---|---|---|
| 0 | Baseline `v0.4.1` decode trace + `tools/check_spills.py` | Tessera T-4 + audit | Read-only + tool | Exact `v0.4.1` per-block ms/step (incl. VHA/DSA/sampling) + `sm_121a` spill gate | None |
| 1 | Row-banded `L2PF` wide-batch skip (`WO`/`FFN`/`NEXT`, Target + DSpark) + `vocab.py` register-load `L2::evict_first` | Pico W7B + Tessera `#1410`/`#1438` | `DEV_TREE=1` | **`-1.5 to -4.0 ms/step` at `C=4..8`** (`+3%..+8%` `C=8`), bit-exact | Very low |
| 2 | ERNIE TP2 `36.84 MiB` `markov_w2` all-step fusion + DSpark L0 `mhc_pre_broadcast` (`repeat` removal) + `T=0` `C=2` screen audit | Pico W7B + code audit | `DEV_TREE=1` | **`-1.0 to -2.3 ms/step` at `C=1..8`**, bit-exact | Very low |
| 3 | Multimax-aware shared-seed Philox Gumbel-Max coupled spec decode (`T > 0`, dual verify paths) | Pico `GSAMPLE` + ERNIE `multimax` audit | `DEV_TREE=1` | **`+15%..+30%` `prose T=1.0`**, **`+6%..+12%` `code T=1.0`**, exact target marginal | Medium |
| 3.5 | `T > 0, top_p < 1.0` control-verify acceleration: 1-pass `multimax + copy_logits + /T` + `C >= 2` TP2 request-sharded verify | Code audit (`model_runner.py:2928`) | `DEV_TREE=1` | **`-1.2 to -3.0 ms/step` at `C=2..8`** (`25.8 MB` AG + `250 MB` FP32 scan halved), bit-exact | Low–Medium |
| 4 | Confidence gate recalibration (`coupled_margin` vs `raw_margin` + 2-bank `T=0`/`T>0` IRLS + `tau` sweep) | Pico `train_cfmlp.py` + audit | `DEV_TREE=1` | **`+2%..+6%` `C=1..8`** via sharper dead-row pruning & zero `T=0`/`T>0` IRLS drift, lossless | Low |
| 5 | Conditional decode PDL-chain & routing audit: VHA (`92` Triton launches/step), DSA split-KV, MoE router | Code audit + Tessera `glm53-moe` | `DEV_TREE=1` | Conditional (`-0.8 to -2.0 ms/step` on items exceeding Phase 0B threshold) | Low |
| 6 | `sparknet` RoCE: dual-stage CPU 19 isolation + `16..64 KiB` single-lane inline tail-tag (`4 WRs / 2 doorbells -> 1 WR / 1 doorbell`) | Tessera `pin_cpu.rs` + `arx.rs` + CX7 audit | `EXTRA_MOUNTS` -> patch | **`-0.7 to -1.6 ms/step` across `C=1..8`** + tighter `ITL p95` while keeping `20 GB/s` above cutoff, bit-exact | Medium |
| 7 | Single Docker rebuild, clean node reboot, full `DEV_TREE=0` verification & release docs | Standard workflow | Docker build | Locked reproducible image (`v0.4.2` candidate) | Low |

**Combined Realistic Target (`1M`, `T=1.0, top_p=0.95`, unlocked clocks):**
- `prose`: `C=1` `45.4 -> 54~60 tok/s` (`+19%..+32%`), `C=8` `169.1 -> 205~235 tok/s` (`+21%..+39%`)
- `code`: `C=1` `89.5 -> 96~104 tok/s` (`+7%..+16%`), `C=8` `271.1 -> 310~340 tok/s` (`+14%..+25%`)
- `structured`: `C=1` `142.0 -> 147~154 tok/s`, `C=8` `597.7 -> 640~680 tok/s` (`+7%..+14%`)
- `PrefillBench (4K..128K)`: `0%` regression (must stay within `+/-1.0%` of `v0.4.1`).

---

## 2. Mandatory Global Rules, Clocks & Quality Gates

Every track must satisfy all of the following before merging into the working `vllm-ernie` branch (`ernie55`) or `patches/sparknet/`:

1. **Unlocked Clocks & Thermal Gating (Zero Exceptions):**
   - Before every benchmark run on both nodes (`HEAD` and `WORKER`): unlock GPU clocks (`sudo nvidia-smi -rgc`, verify `3,003 MHz` ceiling) and CPU `performance` governor (`3.9 GHz` big cores).
   - Always run benchmarks with `--cool-nodes` (`GPU <= 60°C, CPU <= 70°C`).
2. **Strict Lossless Quality Gates:**
   - `T=0` Exactness: `tools/quality_gate.py collect --max-tokens 256` vs `v0.4.1` baseline must pass **`10/10 exact`, `KL(p50/p95/max)=0.00000`, `dPPL=+0.00%`, `loops=0/10`**.
   - Batch Invariance: `verify_c4_m64` (`T1`–`T6`, `C=1..4`, `seq > 128`) must pass **`OVERALL_M64_C4_PASS=True` (`0.000000 max_dlp`)**.
   - `T > 0` Distribution Exactness (Tracks 3 & 3.5): Fixed-seed (`seed=42`) speculative `dspark k=7` output must match non-speculative `NO_SPEC=1` Gumbel-Max target output **100% token-for-token** across 10 prompts (`prose`, `code`, Korean) under **both** `(T=1.0, top_p=0.95)` (`RejectionSampler` control path) **and** `(T=0.6, top_p=1.0)` (`_verify_from_shards` shard-local path).
3. **Adoption / Revert Gate:**
   - Adopt a change only if it passes all quality gates AND yields `>= 1.0%` target-cell throughput gain (or `>= 0.5 ms/step` / `>= 2%` p95 ITL reduction) with no `> 1.0%` regression on any other `C=1..8` or `PrefillBench` cell.
   - Immediately revert failed experiments and log measured numbers + root cause in [docs/rejected.md](../rejected.md).
4. **UMA & Frozen-JIT Gate (Phase 7):**
   - `head` steady idle `MemAvailable >= 5.5 GiB`, stress min `>= 4.0 GiB`, `0` post-startup JIT warnings under `DEV_TREE=0 DEV_UNFREEZE=0`.
5. **Do-Not-Repeat Guardrails (from [rejected.md](../rejected.md), Tessera `#1438` & Code Audit):**
   - **Never** use `cp.async.cg.shared.global.L2::cache_hint` on `sm_90+` (CUDA 13 `ptxas` miscompilation bug) -> **do NOT add `evict_first` to `mxfp8_gemm_decode` in `gemm.py`**, which compiles with `TL_DISABLE_WARP_SPECIALIZED=True` (`cp.async`).
   - **Never** lower `L2PF` budgets for `M <= 16` (`C=1` regressed `+7.3 ms` in `#32`).
   - **Never** route Gumbel-perturbed (`alpha > 0`) drafts into legacy one-hot ratio `verify_shard` / `verify_kernel` (non-one-hot proposals under one-hot rejection sharpen the output distribution).
   - **Never** touch `W4A4` activations (`#16`), FP8 attention MMA (`#47`), FP8 wire AllReduce (`#11`), `spark-attic` (`#67`), or `DECODE_FP8_CONFIGS` `block_K=128` (`#31`).

---

## 3. Detailed Phase-by-Phase Execution Plan

### Phase 0: Baseline `v0.4.1` Live Decode Profile & Spill Gate Tool (~15 min)

**Goal:** Establish live `v0.4.1` (`76fa03d16`, `1M`) per-block decode timings at `C=1, 4, 8` (Phase 0A checkpoint inspection is already complete above) and install an offline `sm_121a` register-spill gate.

1. **0A: Live `v0.4.1` Decode Kernel Breakdown (`C=1`, `C=4`, `C=8` under `T=1.0, top_p=0.95` and `T=0`):**
   - Launch `v0.4.1` with `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/tmp/ernie-prof"}'` (or `tools/profile_run.py decode` + `C=4`/`C=8` concurrent decode bursts) and summarize with `tools/trace_top.py`.
   - Record per-step GPU time, launch gaps, and call counts for:
     - `TileLang` MXFP4 MoE (`grouped_fp8_fp4_gemm`)
     - `TileLang` MXFP8 Dense (`gemm_mxfp8` + `wo_a`)
     - `oneshot_allreduce_kernel` & `oneshot_allgather` (confirm calls/step + payload size histogram)
     - **Target `T=1.0, top_p=0.95` sampling/verify chain (`model_runner.py:2928`):** `compute_logits` (`packed_vocab_projection` + `25.8 MB` BF16 All-Gather + `_multimax_kernel`) + `copy_logits` + `apply_top_k_top_p` + `RejectionSampler`
     - **DSpark sequential head:** `compute_draft_logits_local` / `screen_draft_logits_local` + `markov_bias_local` / `greedy_markov_shard_pair` / `markov_greedy_pairs_local` + DSpark L0 `.repeat` + `mhc_pre_tilelang`
     - **Decode VHA (`attention.py:386-412`):** `_vha_ut_kernel` + `_vha_add_v_inplace_kernel` (`46 x 2 = 92` non-PDL Triton launches/step) and surrounding PDL-break gaps
     - **Decode DSA (`dsa_sm120.py:526-820`):** `_dsa_decode_split_kernel` + `_dsa_decode_merge_kernel` (6 layers)
     - `l2_prefetch` side-stream overlap (`VLLM_DS41_L2_PREFETCH=1` vs `0` quick A/B at `C=1, 4, 8`)
     - `mhc_fused_post_pre_tilelang`
     - MoE dual router (`packed_bf16` + `_split_sigmoid_sum_kernel` + `_ernie5_5_routing_kernel`)
2. **0B: Offline Kernel Register-Spill Gate (`tools/check_spills.py`, from Tessera T-4):**
   - Implement `tools/check_spills.py` inspecting cached `.cubin`/`.ptx` files under `CACHE_DIR/tilelang` via `cuobjdump --dump-resource-usage` (or `ptxas --gpu-name=sm_121a --verbose`), exiting non-zero if any modified kernel exceeds `--max-spills 0` local-memory spill bytes.
   - Run once on the `v0.4.1` cache to record baseline register/spill counts.

---

### Track 1: Row-Banded `L2PF` Wide-Batch Skip + `vocab.py` Register-Load `L2::evict_first` (~35 min, `DEV_TREE=1`)

**Why:**
- In `vllm/models/deepseek_v4_1/l2_prefetch.py`, `RowBandPlans` is only wired for `WO`, while `FFN` (`12 MB`) and `NEXT` (`12 MB`) use flat `make_plan(...)` in `vllm/models/ernie5_5/nvidia/model.py:345-406` (which is called by **both** the 43 target layers and the 3 DSpark draft layers in `ernie5_5/nvidia/dspark.py:906-914`).
- At `C=4..8` (`M=32..64` target rows, `28..56` DSpark rows), `15/12/12 MB` side-stream prefetching contends with wide GEMMs and KV/activations in GB10's `24 MiB` L2 (`pico-spark-max` Wave 7B gained `-4.1 ms/step` bit-exact by skipping L2PF at `R > 16`).
- Meanwhile, Target + DSpark `packed_vocab_projection` streams `2 x 618 MB = 1.23 GB/step` of single-use LM head weights through L2, flushing cached activations/weights completely.

**Implementation Steps:**
1. **1A: Extend `RowBandPlans` to `FFN` and `NEXT`:**
   - In `vllm/models/deepseek_v4_1/l2_prefetch.py`, add `FFN_BANDS = parse_row_bands(os.getenv("VLLM_DS41_L2_PREFETCH_FFN_BANDS"))` and `NEXT_BANDS = parse_row_bands(os.getenv("VLLM_DS41_L2_PREFETCH_NEXT_BANDS"))`, plus `make_ffn_plan` / `make_next_plan` mirroring `make_wo_plan`.
   - Wire `make_ffn_plan` and `make_next_plan` in `vllm/models/ernie5_5/nvidia/model.py:378, 401` (covers all 43 target + 3 DSpark layers; default empty env = 100% identical to `v0.4.1`; `0` budget returns `None` = zero-launch no-op inside captured graphs).
2. **1B: Row-Band Sweep (`M <= 16` locked at `15/12/12`):**
   - Sweep on `bench_sparkdash_protocol.py --mode decode` (`C=1, 2, 4, 8`):
     - `L1`: `WO="17-32=10,33-64=0"` (`FFN`/`NEXT` flat `12/12`)
     - `L2`: `WO="17-32=10,33-64=0"`, `FFN="33-64=0"`, `NEXT="33-64=0"`
     - `L3`: `WO="17-64=0"`, `FFN="17-64=0"`, `NEXT="17-64=0"` (`R > 16` full skip)
     - `L4`: `WO="25-64=0"`, `FFN="25-64=0"`, `NEXT="25-64=0"`
3. **1C: `L2::evict_first` on `packed_vocab_projection` Global Register Loads ONLY:**
   - **Guardrail:** Do **NOT** touch `mxfp8_gemm_decode` in `gemm.py` (`TL_DISABLE_WARP_SPECIALIZED=True` -> `cp.async`, unsafe with `L2::cache_hint` on CUDA 13 `ptxas`).
   - Inspect generated CUDA/PTX of `packed_vocab_projection` and `packed_vocab_markov_greedy_partials` in `vllm/models/deepseek_v4_1/tilelang/vocab.py`. Where single-use packed weight bytes/codes are loaded via global register loads (not `cp.async`), stream them with `createpolicy.fractional.L2::evict_first.b64` + `ld.global.L1::no_allocate.L2::cache_hint` (Tessera `#1410` pattern), gated by `check_spills.py --max-spills 0` + `quality_gate (256)` + `DecodeBench C=1/C=8`.

**Gate:** `100%` bit-exact (`0.000000` diff on `quality_gate` & `verify_c4_m64`), `>= 1.0%` `C=4`/`C=8` gain with `0%` `C=1` regression.

---

### Track 2: ERNIE TP2 `36.84 MiB` `markov_w2` All-Step Fusion + DSpark Layer 0 `repeat` Removal (~25 min, `DEV_TREE=1`)

**Why:**
1. **Confirmed `markov_w2` L2 Overflow (`36.84 MiB > 24 MiB`):**
   - `dspark/speculator.py:56` `_use_fused_markov_greedy_step` assumes `markov_w2` fits in L2 (`12.4–16.5 MB` on DeepSeek TP4/TP3) and runs unfused `markov_bias_local` + `greedy_markov_shard_pair` on `step >= 1` and `C <= 2 step=0`.
   - On ERNIE TP2 (`100,608 x 256 x 1.5 B = 36.84 MiB`), `markov_w2` overflows GB10's `24 MiB` L2 on every step, causing L2 thrashing PLUS redundant DRAM materialization/reads of `[num_reqs, 100608]` BF16 `bias` tensors across steps `1..6`.
2. **Confirmed DSpark Layer 0 Physical 4x `repeat` Waste (`ernie5_5/nvidia/dspark.py:475`):**
   - Target Layer 0 (`ernie5_5/nvidia/model.py:299-307, 1048`) passes 2D `[M, 4096]` directly into `mhc_pre_broadcast_tilelang` using pre-summed `hc_attn_fn_broadcast`.
   - DSpark `Ernie5_5DSparkModel.forward` instead executes `inputs_embeds.unsqueeze(-2).repeat(1, 4, 1)` (materializing a 4x larger `[M, 4, 4096]` tensor in DRAM) followed by full 4-stream `mhc_pre_tilelang` (`[24, 16384]` dot product) because `finalize_mhc_broadcast_weights` was never called on `self.model.layers[0]`!
3. **`T=0` `C=2` Screened Markov Check (Time-Boxed to 15 min):**
   - Note: once Track 3 enables Gumbel coupling for `T > 0`, `use_screened_markov` applies **only to `T=0` greedy decoding**. Verify `compute_draft_logits_local` (`ROW_TILES = (16, 32, 64, 128)`) already dispatches single-read tiles (`16` @ `C=1..2`, `32` @ `C=4`, `64` @ `C=8`) and Target `lm_head` dispatches `block_M=64` at `C=8`. Only extend `use_screened_markov` to `C=2` (`T=0`) if `[r, i]` reshape is clean and `bench_ernie (T=0)` improves.

**Implementation Steps:**
1. **2A: Principled L2-Size Gate in `_use_fused_markov_greedy_step` (`dspark/speculator.py`):**
   - Pass `markov_w2_bytes` (or check `model.markov_w2_exceeds_l2`: `> 20 * 1024 * 1024` bytes, plus env override `SPARK_ERNIE_FUSE_MARKOV_ALL_STEPS`) so ERNIE TP2 (`38.63 MB`) uses fused `markov_greedy_pairs_local` across **all steps `0..6` and all `num_reqs >= 1`** (when not using `T=0` `C=1` screened Markov).
2. **2B: DSpark Layer 0 `mhc_pre_broadcast_tilelang` Fast-Path (`ernie5_5/nvidia/dspark.py`):**
   - In `Ernie5_5DSparkForCausalLM.process_weights_after_loading` (line 891), precompute `layer0.hc_attn_fn_broadcast = layer0.hc_attn_fn.detach().view(-1, layer0.hc_mult, layer0.hidden_size).sum(dim=1)` and register broadcast warmup on DSpark `layers[0]`.
   - In `Ernie5_5DSparkModel.forward` (line 475), pass 2D `inputs_embeds` directly to `self.layers[0]` instead of `inputs_embeds.unsqueeze(-2).repeat(1, self.hc_mult, 1)`.
3. **2C: Single-Read Tile Verification & Optional `T=0` `C=2` Screen Audit:**
   - Confirm single-read tile selection on both Target `lm_head` (`M=8..64`) and DSpark `compute_draft_logits_local` (`M=7..56`) in Phase 0A trace; benchmark `2A + 2B` on `DecodeBench` (`C=1..8`) and `bench_ernie` (`T=0`).

**Gate:** `quality_gate (256)` `10/10 exact` (`KL=0.00000`), `verify_c4_m64` `0.000000`, measurable step reduction across `C=1..8`.

---

### Track 3: Multimax-Aware Shared-Seed Philox Gumbel-Max Coupled Speculative Decoding (`T > 0`) (~90 min, `DEV_TREE=1`)

**Why (Biggest Single Lever for `T=1.0` Acceptance Rate):**
- Currently, `spark-ernie55` drafts deterministic one-hot greedy tokens (`argmax`) and runs block rejection against `T > 0` target probabilities, capping even an oracle drafter (`q == p`) at acceptance `p(argmax q)` (`prose` `45.4 tok/s` `C=1`, `169.1 tok/s` `C=8`).
- **Gumbel-Max Coupling (`KL = 0.00000` Exact Target Marginal):**
  - Target (`T > 0`) draws $y^*_t = \arg\max_{v \in S_{\text{kept}}} (\text{logit}_{\text{target}}(v) / T + g(\text{seed}, \text{pos}_t, v))$, where $\text{logit}_{\text{target}}(v) = \operatorname{multimax}(z_{\text{target}}(v))$. By the Gumbel-Max theorem, $y^*_t$ has the **exact** target marginal distribution independent of the draft token $x_{d,t}$, and prefix verification accepts $x_{d,0..k-1}$ while $x_{d,i} == y^*_i$ (emitting $y^*_m$ on the first mismatch $m$, or bonus $y^*_k$).
  - **CRITICAL ERNIE `multimax` Requirement (Audit Fix #1):**
    - Target applies `multimax` (`r=[15.625, 15.9375, 8.75, 0.3671875]`, `t=[-0.1338, +0.2793, -0.0977, -0.0302]`) before `/ T + g`, compressing top gaps `3x` (`f'(x) ≈ 0.12..0.48` on `x in [12, 20]`), bending downward past `x ≈ 21.58`, and crushing tail tokens quadratically (`x < 8.75`, e.g., `x = -5 -> -26.22`).
    - Adding `alpha * T * g` to **raw pre-multimax** `base_logit + markov_bias` would shrink effective `alpha` by ~3x on top candidates while allowing extreme Gumbel draws (`g ~ 10..12`) on unpenalized negative tail logits to hallucinate `top_p`-excluded garbage tokens!
    - Therefore, the draft shard kernel **MUST** evaluate `vllm_eval_multimax` (`vocab.py:1590`) in registers first:
      $$\text{score}_d(v) = \operatorname{multimax}\!\big(\text{base\_logit}(v) + \text{markov\_bias}(v)\big) + \alpha \cdot T \cdot g(\text{seed}, \text{pos}_t, v)$$
      (Applying `vllm_eval_multimax` at `T=0` as well also eliminates `x > 21.58` non-monotonicity in DSpark greedy drafting at zero memory cost!)

**Implementation Steps (Strict Pitfall-Free Spec):**
1. **3A: Exact Shared 2-Stage Philox + Inline PTX Gumbel Helper (`tilelang_sampling.py`):**
   - **Audit Fix #2 (RNG Bit-Identity):** Do **NOT** use CUDA 13.5's `libdevice` `logf`/`log1pf` (which differs from Triton 3.5's bundled polynomial/FTZ) and do **NOT** use `int32` position offsets or single-call Philox.
   - Share `tilelang_sampling._HEADER`'s exact inline PTX functions:
     1. Once per `(req, step)` row (in `int64`): `word_seed = vllm_randint64(seed, pos_int64)`
     2. Per global vocabulary column `global_v = vocab_start + local_col`: `word = vllm_randint32(word_seed, global_v)` and `g = vllm_gumbel_noise(word)`.
   - **Position Keying (`P - 1`, Zero New Graph Buffers):** Reuse `DSparkSpeculator`'s existing graph-captured tensors `self.seeds` (`[max_num_reqs]`, `int64`), `self.temperature` (`[max_num_reqs]`, `fp32`), `self.sample_idx_mapping`, and **`self.sample_pos - 1`** (`int64`! `prepare_dflash_inputs` writes predicted position `P` into `sample_pos`, whereas Target `Sampler`/`RejectionSampler` keys on `logits_rows` input position `P - 1`, matching `dspark/speculator.py:450`).
2. **3B: Dual-Path Target Gumbel-Max Coupled Verification (`rejection_sampler.py`, `tilelang_rejection.py`, `model_runner.py`):**
   - Gate behind `SPARK_ERNIE_GUMBEL_COUPLE` (`> 0`, default `0.8` when enabled).
   - **Audit Fix #3 (Cover BOTH `T > 0` Target Verification Paths!):**
     1. **Control Path (`top_p < 1.0`, `top_k`, penalties, etc. -> `RejectionSampler._verify`):** After `apply_sampling_params` (`temperature`, `top_k`, `top_p`, `min_p`, penalties, `dead_row_cut` live-row masking), draw `target_sampled` via `tilelang_sampling.gumbel_sample` (`is_drafting=False`, keyed on `(seeds[state], pos[row])`), then run a tiny prefix-match kernel comparing `draft_sampled` vs `target_sampled` up to `min(num_drafts, dead_row_cut)` (`T == 0` rows in mixed batches use the exact same `draft == target` prefix match since `gumbel_sample` reduces to exact `argmax` at `temp == 0`!).
     2. **Shard-Local Temperature-Only Path (`T > 0, top_p == 1.0` -> `model_runner._verify_from_shards` & `_sample_split_from_shards` fast subset):** Never let a Gumbel-coupled (`alpha > 0`) draft enter legacy one-hot ratio `verify_shard`! Instead, run shard-local Gumbel-Max (`resample_shard`-style per-row `(max_score, global_id)` across all live rows `[num_logits]`, All-Gather `[num_logits, 4]` pairs = `<= 2 KiB`, reduce across TP2, and prefix-match against `draft_sampled` respecting `dead_row_cut`). This is **both** mathematically exact AND faster than `local_stats_shard` + `verify_shard` + `resample_shard`!
     3. **Unsupported Request Guard (`watermark_key`, `sink_rejection`, `use_fp64_gumbel`):** Maintain a per-request flag `allow_gumbel_couple[req_slot]` (`0` when watermark/sink/fp64 is active). When `0`, draft sets `effective_alpha = 0.0` (pure one-hot draft) and target uses legacy rejection sampling, preserving 100% losslessness across all API features.
3. **3C: Multimax-Aware Draft Coupled Shard Argmax (`dspark/speculator.py` + `ernie5_5/nvidia/dspark.py` + `tilelang/vocab.py`):**
   - Pass `self.lm_head._tilelang_multimax_params` (`mm_params`), `self.seeds`, `self.temperature`, `self.sample_idx_mapping`, `self.sample_pos`, and `couple_alpha` into `markov_greedy_pairs_local` (`vocab.py`).
   - Inside `packed_vocab_markov_greedy_partials` / `finish_top2`:
     - Compute `val = vllm_eval_multimax(base_logit + markov_bias, mm_params)`.
     - If `temp > 0` and `couple_alpha > 0`: add `couple_alpha * temp * vllm_gumbel_noise(vllm_randint32(word_seed, global_v))`.
     - Record **both** `coupled_margin` (perturbed top1 - top2) and, during Track 4 telemetry, `raw_margin` (unperturbed post-multimax top1 - top2).
   - **Critical `C=1` Screening Guard:** In `dspark/speculator.py:631`, disable `use_screened_markov` whenever `couple_alpha > 0` and any active request has `temperature > 0` (unbounded Gumbel noise invalidates the Cauchy-Schwarz screening bound). Keep `use_screened_markov` 100% active when all active requests have `T == 0`!
   - Declare all new kernel keys in `register_warmups` so `DEV_TREE=0` produces `0` post-startup JIT compilations.
4. **3D: Mandatory Mathematical Exactness Verification (Hard Blocker Before Speed Sweep):**
   - Build `tools/verify_gumbel_couple.py` and verify **100% token-for-token identity (`10/10` prompts, `256` tokens)** between `NO_SPEC=1` (`seed=42`) and `dspark k=7` (`SPARK_ERNIE_GUMBEL_COUPLE=0.8`, `seed=42`, CopyDrafter ON) across:
     1. `T=1.0, top_p=0.95` (`RejectionSampler` control path, `C=1` and `C=4`)
     2. `T=0.6, top_p=1.0` (`_verify_from_shards` shard-local path, `C=1` and `C=4`)
     3. Mixed batch (`2 x T=0` + `1 x (T=0.6, top_p=1.0)` + `1 x (T=1.0, top_p=0.95)`)
   - Also run `quality_gate.py --max-tokens 256` (`T=0`: `10/10 exact`, `KL=0.00000`) and `verify_c4_m64` (`0.000000`). Do NOT proceed if even 1 token diverges.
5. **3E: Coupling Factor (`alpha`) Sweep:**
   - Sweep `SPARK_ERNIE_GUMBEL_COUPLE` in `{0.6, 0.75, 0.85, 1.0}` on `sparkDash DecodeBench` (`prose`, `code`, `structured` at `C=1, 2, 4, 8`, `T=1.0, top_p=0.95`) + `bench_ernie.py` (`ko T=0.6`, `T=0`).

**Gate:** `10/10` fixed-seed exact identity vs `NO_SPEC=1` on both `(T=1.0, top_p=0.95)` and `(T=0.6, top_p=1.0)`; `10/10 exact` `quality_gate` at `T=0`; `verify_c4_m64` `0.000000`; `>= +10%` `prose T=1.0` gain with `0%` `T=0` regression.

---

### Track 3.5 (New): `T > 0, top_p < 1.0` Control-Path Verification Acceleration (~45 min, `DEV_TREE=1`)

**Why (Code-Verified Hidden Bottleneck on Every `DecodeBench` Run):**
- Every `sparkDash DecodeBench` request uses `T=1.0, top_p=0.95`, which sets `needs_non_temperature_logits_processing = True` (`sampler.py:114`) and bypasses `_verifies_greedily` and `_verifies_from_shards`, hitting `model_runner.py:2928` (outside model CUDA graphs):
  1. `Ernie5_5ForCausalLM.compute_logits` All-Gathers `[M, 100608]` BF16 across RoCE (`25.8 MB` at `C=8, M=64`), upcasts to FP32, and runs `_multimax_kernel` (`103 MB` FP32 R/W).
  2. `Sampler.apply_sampling_params` (`sampler.py:377`) allocates and copies **another** `[64, 201216]` FP32 buffer (`copy_logits`, `103 MB` R/W), divides by `T`, and runs multi-pass `apply_top_k_top_p` (`150+ MB` FP32 R/W) + `gumbel_sample` (`51.5 MB` read) **redundantly on BOTH TP2 GPUs**!
  - Note: raw `--enable-batch-sharded-sampling` cannot be flipped on as-is because `model_runner.py:2866` places `BatchSharder` *ahead* of `_verifies_greedily` and drops `dead_row_cut` at line `2960`.

**Implementation Steps:**
1. **3.5A: Single-Pass `BF16 -> FP32 multimax + /T` & `copy_logits` Elision (`C=1..8`):**
   - When `logprobs_dims is None` (or `logprobs_mode` does not require preserving unmodified post-multimax FP32 logits), fuse/elide the redundant `copy_logits` allocation (`sampler.py:377`) and skip rows past `dead_row_cut` during `_multimax_kernel` + temperature scaling so dead rows never touch DRAM (`-103..150+ MB` DRAM traffic/step at `C=8`).
2. **3.5B: TP2 Request-Sharded Control Verification at `C >= 2` (`model_runner.py:2928`):**
   - Gate behind `SPARK_ERNIE_SHARD_CTRL_VERIFY=1` (placed strictly at `model_runner.py:2928`, **after** `_verifies_greedily`, `_verifies_from_shards`, and `_samples_split_from_shards` so greedy/temperature-only fast paths stay 100% untouched!).
   - When `tp_size == 2`, `input_batch.num_reqs >= 2`, `grammar_output is None`, `logprobs_dims is None`, and `sink_flags is None`:
     1. Partition requests across the 2 TP ranks (`Rank 0` owns `0 .. num_reqs//2 - 1`, `Rank 1` owns `num_reqs//2 .. num_reqs - 1`, slicing only live rows up to `dead_row_cut + 1` if deterministic across ranks, or full request row blocks `cu_num_logits_np`).
     2. Project local BF16 shard `logits_processor(lm_head, sample_hidden_states, skip_gather=True)` (`[M, 100608]` BF16, **before** FP32 `multimax` -> 2x smaller wire payload!) and exchange owned request rows via `sparknet` one-shot `exchange` / `all_to_all_logits` (`6.45 MB` per peer at `C=8` instead of `25.8 MB` All-Gather!).
     3. Each rank runs `lm_head.multimax` + `apply_sampling_params` + coupled `RejectionSampler` (with its sliced `dead_row_cut[local_reqs]`) on **half the rows** (`32` rows instead of `64`), then All-Gathers only `(sampled_token_ids, num_sampled)` (`< 512 B`!).
   - Because Philox keys on `(seeds[req_state], pos[row])`, outputs are **100% bit-identical** to unsharded verification (`verify_gumbel_couple.py` `10/10 exact`).

**Gate:** `10/10` exact token match vs unsharded `Track 3` at `C=2, 4, 8` (`T=1.0, top_p=0.95`), `>= 1.5%` `C=4`/`C=8` `DecodeBench` speedup.

---

### Track 4: Confidence Gate Recalibration (`coupled_margin` + 2-Bank `T=0`/`T>0` IRLS) (~40 min, `DEV_TREE=1`)

**Why:**
- Under Gumbel-Max coupling (Track 3), draft and target share the **exact same noise draw $g(v)$**. When a token wins in the draft assisted by a large positive $g(v)$, it receives the *same* $g(v)$ boost in the target, meaning **`coupled_margin` (perturbed top1 - top2 gap) carries direct shared-randomness survival information** that unperturbed `raw_margin` misses!
- Furthermore, `OnlineAcceptanceEstimator` (`acceptance_estimator.py:511`) currently maintains a **single** `(slope, intercepts[7])` vector; mixed `T=0` and `T > 0` serving requests overwrite and contaminate each other's online IRLS fit.

**Implementation Steps:**
1. **4A: Dual-Margin Acceptance Telemetry Collection:**
   - Add opt-in logger `SPARK_ERNIE_CONF_LOG=/tmp/ernie_conf.jsonl` recording `(req_id, step_pos 0..6, raw_conf_logit, raw_margin, coupled_margin, temp, concurrency, accepted_bool)` across Korean tax/accounting prompts, `quality_gate`, `sparkDash` `prose`/`code`/`structured`, and 16K–64K contexts at `T=0`, `T=0.6`, and `T=1.0` (with Track 3 active).
2. **4B: Offline Fit, Margin Feature Selection & 2-Bank (`T=0` / `T>0`) IRLS Separation:**
   - Compare validation BCE/AUC (85/15 request split) of `raw_margin` vs `coupled_margin` (and `a * raw_margin + b * coupled_margin`) for `T > 0`.
   - Separate `OnlineAcceptanceEstimator` into **2 independent regime banks** (`bank 0`: `temp == 0.0` greedy; `bank 1`: `temp > 0.0` Gumbel-coupled), each with its own ERNIE-fitted 7-step `(slope, intercepts[0..6], info, grad, counts)` warm prior in `ernie5_5/nvidia/dspark.py` and `confidence.py` (zero cross-regime drift!).
   - Only test a tiny residual MLP (`7.5 KiB`) if 2-bank logistic + optimal margin leaves `> 0.03` validation BCE gap.
3. **4C: `tau` Tier Sweep (`C=1, 2, 4, 8`):**
   - Sweep `DEFAULT_TEMP_TAU_BONUS` (`-0.02`, `0.00`, `+0.015`, `+0.03`: note higher coupled acceptance may prefer `<= 0.015`!) and `DEFAULT_TAU_C2_4` / `DEFAULT_TAU_C5_8` on `DecodeBench` (`T=1.0`) and `bench_ernie.py` (`T=0`).

**Gate:** Lower validation BCE + net `>= 1.5%` `DecodeBench` improvement across `C=1..8`; `10/10 exact` `quality_gate`, `0.000000` `verify_c4_m64`.

---

### Track 5: Conditional Decode PDL-Chain & Routing Fusion Audit (~30 min, `DEV_TREE=1`)

**Why (Gated Strictly by Phase 0A Live Trace Numbers):**
1. **5A: Decode VHA PDL-Chain Conversion (`attention.py:386-412`, 43 target + 3 DSpark = 46 layers/step):**
   - Decode VHA launches **92 Triton kernels/step** (`_vha_ut_kernel` before `oneshot_allreduce`, `_vha_add_v_inplace_kernel` after `oneshot_allreduce`). Because Triton lacks PDL (`griddepcontrol`), these 92 launches break Patch #3's `oneshot_allreduce` PDL chain twice per layer!
   - **Gate:** If Phase 0A shows `_vha_ut` + `_vha_add_v` + adjacent launch gaps `>= 0.8 ms/step`, port both to TileLang with `pdl.chain()` (and optionally fuse `_vha_add_v_inplace` + HCA `o_gate` sigmoid + `wo_a` MXFP8 cast for `M <= 64`). Verify `0.000000` bitwise identity.
2. **5B: Decode DSA Split-KV `pdl.chain()` (`dsa_sm120.py:526-820`, 6 layers):**
   - **Gate:** If Phase 0A shows non-trivial launch gaps around `_dsa_decode_split_kernel` / `_dsa_decode_merge_kernel` (`>= 0.4 ms/step`), add `pdl.chain()` (zero arithmetic change, bit-exact).
3. **5C: Decode MoE Dual-Router Fusion (`ernie5_5/nvidia/moe.py:338-428`, 42 layers):**
   - **Gate:** Only attempt if Phase 0A shows `packed_bf16` gate + `_split_sigmoid_sum_kernel` + `_ernie5_5_routing_kernel` + `align_block_size` totals `>= 1.0 ms/step` (fuse `_split_sigmoid_sum` into `_ernie5_5_routing_kernel` first — 15 lines of Triton, saving 42 launches + `[M, 512]` FP32 round-trip with exact `div_rn` parity).

---

### Track 6: `sparknet` RoCE Upgrades: Dual-Stage CPU 19 Isolation + Bandwidth-Preserving Single-Lane Inline Tail-Tag (~55 min, Bind-Mount -> Patch)

**Why (Code & Hardware Verified in `_roce_proxy.c`, `_device.py`, `tp2.sh` & GB10 CX7 Topology):**
1. **CPU 19 Contention:** Patch `0001` pins `sparknet-proxy` to CPU 19, but `--cpuset-cpus=5-19` leaves PyTorch/OpenMP/Gloo/vLLM worker threads eligible to run on CPU 19 and preempt the polling proxy.
2. **Dual-x4 Twin-Netdev Bandwidth vs Doorbell/WQE Overhead (Audit Fix #6):**
   - On GB10, 1 ConnectX-7 QSFP port exposes **two PCIe x4 twin netdevs** (`rocep1s0f0`, `roceP2p1s0f0`): **1 lane = `~10 GB/s`, 2 lanes = `~20 GB/s`**, and `_roce_proxy.c:929-941` already chains `data_wr -> flag_wr` in 1 doorbell per lane.
   - Sending `128 KiB` on a single lane doubles wire serialization (`6.5 us -> 13.1 us`, `+6.6 us`), outweighing the `2 -> 1` doorbell savings and hurting `C=4..8`.
   - Sweeping the single-lane inline cutoff across **`16..64 KiB`** (`128 B` DSpark/shard pairs, small VHA/hidden AllReduces) collapses `2 doorbells / 4 WQEs / 2 polled flags -> 1 doorbell / 1 WQE / 1 polled tail word` where latency dominates, while keeping full `~20 GB/s` dual-lane striping above the cutoff.

**Fast Iteration Method (Audit Fix #6A — Exact `tp2.sh` Syntax):**
- Note: `scripts/tp2.sh:74` automatically prepends `-v` to each entry in `EXTRA_MOUNTS`, and `Dockerfile:298` sets `SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce`. Launch prototyping runs on both nodes via:
  ```bash
  EXTRA_ENV="SPARKNET_ROCE_CACHE_DIR=/root/.cache/sparknet-roce" \
  EXTRA_MOUNTS="$HOME/sparknet-dev/sparknet:/usr/local/lib/python3.12/dist-packages/sparknet:ro" \
  DEV_TREE=1 DEV_UNFREEZE=1 ./scripts/tp2.sh up
  ```

**Implementation Steps:**
1. **6A: Dual-Stage Active Proxy Core Isolation (`_roce_proxy.c`):**
   - When `c->proxy_cpu_count == 1` (e.g., CPU 19 under `SPARKNET_ROCE_PROXY_CPU=fast`):
     1. **Before `pthread_create` (in `roce_start`):** Narrow the calling thread's affinity mask (`sched_getaffinity` minus `proxy_cpu`, provided `>= 1` other CPU remains) so all *subsequently* spawned threads automatically inherit `5-18`, while passing explicit `pthread_attr_setaffinity_np` (`{19}`) or setting `{19}` inside `place_proxy_thread`.
     2. **Inside `place_proxy_thread`:** Scan `/proc/self/task/*` (`tid != gettid()`), read each existing thread's `sched_getaffinity`, clear `proxy_cpu` if at least one other CPU remains set, and apply via `sched_setaffinity` (evicts all *previously* spawned PyTorch/OpenMP/Gloo threads).
   - Benchmark standalone & live `ITL p50/p95` across `C=1..8`.
2. **6B: Single-Lane Inline 8-Byte Tail-Tag (`<= 16..64 KiB`, `1 WQE + 1 Doorbell`):**
   - Guard behind `SPARKNET_ROCE_INLINE_TAIL=1` (default `1`, `0` kill-switch) and strictly `world == 2 && !ring4 && !exchange && nbytes > 0 && nbytes <= max_inline_bytes && (nbytes % 16 == 0) && (nbytes + 16 <= slot_bytes)`.
   - **Single-lane inline regime (`nbytes <= SPARKNET_ROCE_SINGLE_LANE_MAX_BYTES`, sweep `16384`, `32768`, `65536`):**
     - Notice `_roce_proxy.c:929-941` (`data_wr.next = &flag_wr; ibv_post_send(...)`) already chains `data_wr` and `flag_wr` into a single `ibv_post_send` doorbell per HCA lane. Therefore, inline tail-tag wins specifically in the small-collective regime where collapsing **2 lanes -> 1 lane** cuts doorbells (`2 -> 1`), HCAs polled (`2 -> 1`), AND WQEs (`4 -> 1`) without losing bandwidth.
     - Proxy writes `uint64_t tail = ((uint64_t)seq) ^ 0x7FF5D1A900000000ULL` at `send + nbytes`, then posts **1 single `IBV_WR_RDMA_WRITE`** of `nbytes + 8` bytes on lane `seq & (n_stripes - 1)` (`ibv_post_send` issues `dmb oshst` before ringing the NIC doorbell, ordering the CPU tail store ahead of NIC DMA read; PCIe/IB in-order RDMA write guarantees payload bytes `[0..nbytes)` land in peer pinned memory before the trailing 8-byte tail word).
     - GPU block 0 thread 0 polls `recv[peer][slot] + nbytes` with `ld.acquire.sys.global.u64` until `seen == (seq ^ TAIL_TAG)`.
     - Above `SPARKNET_ROCE_SINGLE_LANE_MAX_BYTES` (`> 32..64 KiB`), retain the full `~20 GB/s` 2-lane striped path (`1 doorbell/lane`), or optionally test per-stripe `[0, stripe_bytes)` + 8B tail in disjoint 16B-aligned stripe sub-slots if CQ/WQE processing overhead remains measurable at `64..256 KiB`.
   - **Zero-False-Positive Slot Hygiene:** Before `roce_tail` in Phase 5, block 0 thread 0 writes `0ULL` (`st.relaxed.sys.global.u64`) to the consumed `recv[peer][slot] + nbytes` tail word so leftover payload bytes from a prior larger collective in `seq - 2` can never alias `seq ^ TAIL_TAG` (`0` false positives guaranteed).
   - Preserve exact Patch #3 `T.pdl_sync()` / `T.pdl_trigger()` placement (`test_tilelang_kernels_emit_pdl_sync_and_trigger` must pass!).

**Gate:** `sparknet` unit + ASan/UBSan simulator + 20-replay poisoned-buffer PDL graph test 100% pass; `10/10 exact` `quality_gate`; `0.000000` `verify_c4_m64`; measurable `ms/step` or `ITL p95` gain across `C=1..8` with `0%` `PrefillBench` regression.

---

### Phase 7: Consolidation, Single Docker Build, Clean Reboot & Final Verification (~45 min)

1. Commit accepted Python/TileLang changes cleanly in `~/repos/vllm-ernie` (`ernie55` branch) and sync via `./scripts/sync-overlay.sh ~/repos/vllm-ernie`.
2. Export accepted `sparknet` patches into `~/repos/spark-ernie55/patches/sparknet/` and verify `Dockerfile` `git apply` order + prebuilt RoCE ABI check (`Dockerfile:449`).
3. Run `tools/check_spills.py --max-spills 0` on all newly added/modified kernels.
4. Build standalone image once and stream to worker:
   ```bash
   ./scripts/build.sh spark-head --sync-to spark-worker
   ```
5. Clean reboot both nodes (`sudo systemctl reboot`) to restore `0 B` swap and unfragmented UMA pages.
6. Launch production server (`DEV_TREE=0 DEV_UNFREEZE=0`, default `1M + GPU_MEM_UTIL=0.90`) and run the complete verification suite (unlocked clocks + thermal gating):
   - Startup UMA check (`head MemAvailable >= 5.5 GiB`, `KV >= 3.40M tok`, `0` post-startup JIT warnings)
   - `tools/quality_gate.py collect --max-tokens 256` (`10/10 exact`, `KL=0.00000`, `dPPL=+0.00%`, `loops=0/10`)
   - `verify_c4_m64` (`OVERALL_M64_C4_PASS=True`, `0.000000 max_dlp`)
   - `tools/verify_gumbel_couple.py` (`10/10` exact vs `NO_SPEC=1` on `(T=1.0, top_p=0.95)`, `(T=0.6, top_p=1.0)`, and mixed batch at `C=1, 4`)
   - `tools/bench_sparkdash_protocol.py --mode all` (`DecodeBench C=1..8` + `PrefillBench 4K..128K`)
   - `bench_copy_drafter.py` (`code_edit_4k/16k`, `rag_quote_48k/96k`, `json_echo_4k`) + `bench_mixed_itl.py` (`C2/C4 + 32K/64K`)
7. Record final numbers, commits, and verdicts in `docs/sessions/2026-12-02-overnight-decode-tuning.md`, update `docs/kernel-map.md`, `docs/rejected.md`, `docs/README.md`, and `README.md` (and leave a 1-line infra pointer in `~/repos/silver-brick/sessions/` if serving deployment is updated).

---

## 4. Risk Matrix & Abort / Fallback Conditions

| Risk | Likelihood | Mitigation / Abort Rule |
|---|---|---|
| Track 3 Gumbel perturbation distorted by missing `multimax` or breaks `C=1` `use_screened_markov` | Resolved by design | Apply `vllm_eval_multimax` in registers before adding `alpha * T * g`; bypass `use_screened_markov` whenever `temp > 0` while keeping it 100% active at `T=0`. |
| Track 3 Philox RNG / `libdevice` / `P-1` mismatch or unguarded `_verify_from_shards` path | Low (guarded) | Share `tilelang_sampling._HEADER` inline PTX (`vllm_randint64` + `vllm_randint32` + `vllm_gumbel_noise`) on `sample_pos - 1`; cover both `RejectionSampler` and `_verify_from_shards`; enforce mandatory `10/10` fixed-seed token-identity gate before benchmarking. |
| Track 1 `L2::evict_first` triggers CUDA 13 `ptxas` bug or register spill | Very low | Strictly exclude `cp.async` kernels (`gemm.py`); apply only to global register loads in `vocab.py` gated by `check_spills.py --max-spills 0` + `quality_gate`. |
| Track 6B single-lane cutoff too high (`128 KiB` halving dual-x4 bandwidth) or stale payload tail collision | Low | Sweep `SPARKNET_ROCE_SINGLE_LANE_MAX_BYTES` in `{16, 32, 64 KiB}`; zero consumed 8B tail word before `roce_tail`; keep `SPARKNET_ROCE_INLINE_TAIL=0` kill-switch. |
| Extra buffers or new JIT specializations eat into `1M + 0.90` UMA headroom or trigger runtime JIT | Low | Reuse existing `DSparkSpeculator` graph buffers (`0 B` new graph allocations) and register all new kernel keys in `register_warmups`. Abort if `head` idle `MemAvailable < 5.5 GiB` or stress min `< 4.0 GiB`. |
