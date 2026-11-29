# ERNIE 5.5 Engine Porting & Kernel Development Log (2026-11-26 ~ 2026-11-28)

Source = `silver-brick` `sessions/2026-11-26-ernie-ds41f-porting-investigation.md` (moved to this repo on 2026-11-28; node and infrastructure items remain in `silver-brick`).
Measured nodes = `spark-head` (head) · `spark-worker` (worker) · production 4-node ring head = `spark-prod-head` (read-only inspection). Legacy fork `spark-ds41f-ernie` (`ernie/` tools · `ERNIE.md`) was deleted on 2026-11-28 — tooling now lives in this repo under `tools/` and `scripts/`.

## Checkpoint Measurements (`f124`)

- 43 layers = 1 dense + 42 MoE. Attention = **37 HCA layers** (compress 128 · same shape as DSV4: `q` down 1024 → up 64×512 · single `kv` 512 · group O 8×1024 · `attn_sink` · `compressor`) + **6 MQA-DSA layers** (layers 7, 14, …, 42 · `compress_ratios` value `-2`).
  No DSV4 CSA (compress 4 + indexer) layers. DSA layers = DeepSeek V3.2 shape (`kv_a` 576 = 512 + rope 64 · `kv_b` 64×(192+256) · indexer 64 heads × 128 · top 2048) + `softmax_offset` (per-head sink) + flashindexer (head routing gate · `flashindexer/` 3 MB).
- ERNIE-specific: output gate `gate_proj` (O proj input width · sigmoid) · VHA `vha_postmix_U/V` (64×16) · latent MoE (4096 → 2048 → 512 experts top 10 → `latent_norm` → 4096) · dual routers (`gate.weight` · `gate.weight_1` = Multi-Router · sigmoid · 512 per-expert learned scales) · SiTU (beta 4 · linear 25) · multimax `lm_head` (`multimax_ranges` · 4 `ts`) · vocab 201,216.
- mHC = same shape as DSV4 (different names only · `mapping_proj` `[4×4096, 24]` · bias 24 · 3 alphas · `mhc_contract` = DSV4 `hc_head_*`).
- Format: expert MXFP4 = same as DeepSeek 1017 (I8 packed · E8M0 / 32). Remaining FP8 = 128×128 block · F32 `scale_inv` (1017 = 32×32 · E8M0).
  **In a sample of 60 tensors (50,464 scales), every scale is a power of 2** → lossless repacking to 1017 format (32×32 E8M0) is possible (preserving weight bytes verbatim).
- Parser and templates = checkpoint `encoding_ernie.py` · `decoding_ernie.py` · `tokenization_ernie.py` (Python · ~1,000 lines).

## What Already Exists in the `ds41f` Image (1122 · `/opt/spark-ds41f/candidate/vllm`)

- Serving backends = `--attention-backend TILELANG` · `--linear-backend tilelang` · `--moe-backend tilelang` → `vllm/models/deepseek_v4_1/` (~52,000 lines dedicated to `ds41f`).
  These kernels are coupled to V4.1: `sqrtsoftplus` router only · fused SwiGLU MoE activation (DeepSeek clamp) · sparse MLA `HEAD_DIM` 512 · fixed 528-byte record · GEMM tile table tuned for hidden size 5120.
- Generic path (capable of running ERNIE directly):
  - HCA = `DeepseekV4FlashInferSM120Attention` under `models/deepseek_v4/nvidia` (SM12 default selection).
  - DSA = `FLASHINFER_MLA_SPARSE_SM120` (capability 12 · requires top 2048 → matches ERNIE · `has_flashinfer_sparse_mla_sm120() = True` in the image). No sink argument → post-hoc correction via LSE (`tedngai` approach: `out *= sigmoid(lse - sink)`).
  - MoE = `fused_moe/b12x.py` accepts SiTU (4 · 25) MXFP4 W4A8 (for Kimi K3) · also includes a latent MoE runner. **However, the `b12x` package is missing from the image** (retired in `ds41f` `0802`).
- `vLLM-ERNIE` (`src/` 115 vLLM modules · 194 symbols) cross-check: all model-side imports exist in the `ds41f` tree. Missing = two serving-layer modules (`vllm.renderers.chat_utils` · `vllm.tool_parsers.tool_strict_level`).
  Did not verify function signatures down to parameter level (`1890peachypeachy` needed 7 rename patches from 0.32 → 0.34).
- `ds41f` has a `tp2-direct` profile (designed for reading DeepSeek experts from NVMe in 64 KiB chunks). ERNIE stays memory-resident at ~78 GiB per node, so that mechanism is unnecessary → build a 2-node arm similar to our 4 KiB arm.

## Upstream Status (2026-11-26)

- `baidu/vLLM-ERNIE` `ba322a5` (11-24) = out-of-tree plugin (`vllm.general_plugins`) · pinned to `vllm==0.32.0` · ~6,400 lines of model code · inherits DSV4 classes · DSA uses `FLASHMLA_SPARSE` (capability 9 · 10), which is blocked on GB10.
- SGLang = #48547 merged (11-06) · FP4 MegaMoE (#51236 · SM100-only) etc. unmerged · no `sm_12x` support declared · forum reports = TP2 OOM.
- `hyperflare-recipes` #24 = not vLLM (Flare runtime) · RTX PRO 6000 ×2 · SM121 unverified · open.
- `ds41f` upstream = no ERNIE issues, PRs, or commits. TensorFold #4926 = host package · tokenizer merged only · no layers.
- Other: `milesangelo/vllm-ernie55-sm120` (RTX PRO 6000 ×2 · 164-line patch · 1 issue 93).

## Paths (Options)

1. **Baseline = reproduce `tedngai` path** (2 nodes · half a day · minimal code): image `nvcr pytorch 26.07` + `vllm[b12x]==0.32.0` + `vLLM-ERNIE` `ba322a5` + 2 patches (route sink to SM120 backend · `b12x` SiTU W4A8 kwargs).
   RoCE mandatory (decode halves without `/dev/infiniband`) · `VLLM_USE_DEEP_GEMM=1` · worker `--headless --node-rank 1`. Evaluate quality (Korean · accounting exam benchmarks) and throughput here first.
   Since the patches lack a license header, do not copy them verbatim—write equivalent fixes ourselves (a few dozen lines each).
2. **Port onto the `ds41f` image** (several days): layer `vLLM-ERNIE` model code onto the `ds41f` vLLM tree (patching only the serving layer per the import cross-check) · generic-path backends (HCA FlashInfer SM120 · DSA sparse SM120 + sink correction) · reinstall `b12x 1.5.1` in a derived image for MoE.
   Gains = `ds41f` CUDA 13.5 · NCCL fixes · `sparknet` RoCE all-reduce · ops tooling (`bin/spark` · doctor · startup failure rollback). Expected speed is similar to option 1 (same kernels).
3. **Accelerate with TileLang** (several weeks · effectively kernel development): sigmoid router · dual routers · per-expert scales / fuse SiTU + latent projection into MoE / sparse MLA 576-width (DSA) + sink / fuse gate + VHA into `WO` input / hidden 4096 tile table / multimax.
   FP8 weights adapt to 1017 format via the lossless repacking above. If `ds41f` upstream does not adopt ERNIE, this becomes a fork we maintain alone.
- Recommendation = option 1 → evaluate results, then option 2. Option 3 only after confirming ERNIE is valuable enough to replace 4-node DeepSeek.

## Continued: `ds41f` TileLang Fork & GB10 Baseline Path (Same Day)

- Decision: skip option 1 (reproducing external vLLM 0.32) and build directly on `ds41f` → "fork `ds41f` tilelang and bring it over so we can develop it ourselves".
- Fork = `lastingchild/spark-ds41f-ernie` (private clone · `upstream` push blocked), branch `ernie55` (1122 `945d95d0`) · plan = `ERNIE.md` in that repo.
  vLLM tree = ops `~/repos/vllm-ernie` (`local-inference-lab/vllm` `19f2c20` + 730 `candidate-69` series patches via `git am` → head `eccd5c10` · tree `8e0683a9` = matches `upstreams.lock.json`).
- Architectural fact: VHA incurs one extra all-reduce per layer under TP (16×512 fp32/token) — 2× in DeepSeek → 3× in ERNIE. `ds41f` TileLang is V4.1-specific (`sqrtsoftplus` router · SwiGLU · head 512).
- Base image `spark-ds41f-ernie:dev` (`llmstack` `scripts/ernie/build.sh`) · copying the 1122 image `head` → `node-a` took 47 min (via ops · uncompressed · avg 10 MB/s — use `zstd` and a direct path next time).
  Cleaned up work performed on `head` (build · CPU import test) — deleted dev image and `~/ernie-port`. Going forward, `head` is read-only inspection; work happens on `node-a`.
- Inkling taken down (not brought back up); LiteLLM cleanup deferred.
- `f124` TP1 3-layer test = passed after five fixes (`recipe.md` ERNIE section · patch rationale = `ernie_patch.py` comments). DeepGEMM · `b12x` SiTU W4A8 · FlashInfer SM120 sparse (+ sink) · DSV4 HCA all run on GB10.
- Next = once 2 nodes are available, measure TP2 full-model baseline (quality · throughput) → move plugin into the vLLM tree → port TileLang kernels one by one (per-layer output parity checks).

## Continued: Moving the Model into the vLLM Tree (Same Day · Phase 2 of Plan)

- Imported the Baidu plugin model package verbatim in its original layout into `vllm/models/ernie5_5` (`UPSTREAM_REV` · future releases sync via fork `ernie/sync-plugin.sh` copy + diff).
  11 `patches.py` hooks mapped to 8 in-tree edits (registry · HF config · breakable CUDA graph · architecture converter · speculative decoding config · tokenizer mode → renderer · parser · `OnlineRenderer.preprocess_chat` · DSpark sampling). Mooncake hooks omitted since PD is not used.
- Commits = 3 commits on `~/repos/vllm-ernie` `ernie55` → fork patches 0858–0860 (`experiments/2026-11-26-ernie55`) · pushed fork `b8bf8624`.
- Dev image = overlaid 33 changed vLLM files onto the 1122 image + installed `b12x` (`ernie/build-dev.sh` · no plugin) → `f124` `spark-ds41f-ernie:19b422e57`. Removed plugin-based `:dev`.
- `f124` TP1 3-layer test passed again: architecture and `tokenizer_mode=ernie5_5` resolved in-tree · completions · chat · thinking off · tools · `parallel_tool_calls: false` (prompt 92 → 87 tokens) · 0 tracebacks.
  Omitting `--trust-remote-code` fails startup because the checkpoint tokenizer uses `auto_map` remote code (model config is in-tree). `reasoning_effort: none` is rejected by the model spec (`encoding_ernie.py`) — matches Baidu upstream behavior.
- Removed `llmstack` `scripts/ernie/` (tooling consolidated in fork `ernie/`). After testing, only KURE remains running on `f124`.
- Next = TP2 full-model baseline once the 6th Spark arrives · until then, Phase 3 (TileLang) can begin as planned — first target is a per-layer output comparison harness.

## Continued: Comparison Harness, DSA Prefill Bugs, and Time Breakdown (Same Day · Phase 3 Prep)

- Comparison tools in fork: `ernie/refdump.py` (per-layer output/input dump + compare) · `opprof.py` (kernel timings) · `fi_dsa_check.py` (DSA reference path vs float32 ground truth). Dumps = `f124` `~/ernie-ref/`.
- **Bugs discovered**: DSA layer prefill outputs were all zeros (at 3,000 tokens, one row reached `1e31`). Two root causes —
  FlashInfer 0.6.18 SM120 sparse MLA prefill orchestrator (>64 queries) ignores `kv_cache.stride(0)` and assumes packed pages (ERNIE block-first cache expands DSA page stride to `lcm(512,584,656)` → reads out-of-bounds memory) ·
  kernel LSE is base-2 while the 2048 + 128 merge read it as natural log (15% error). Fix = for prefill, copy only accessed pages into a dense packed buffer · convert `ln2` in the merge → patch 0861 · `5e-3` vs ground truth.
  The earlier "TP1 pass" only meant running without runtime exceptions, not numerical correctness.
- Baseline variance: layer 0 and HCA attn are bit-identical. `b12x` MoE shows 2% variance on identical inputs (0.4% with autotune off) · in a multi-layer stitched harness, downstream layers diverge to 10–20% (expert selection flips).
  → Kernel verification = feed saved per-op inputs back into the single op and compare · end-to-end quality = live 2-node TP2 generation.
- Decode timing (3 layers · TP1 · batch 1 · context 3,000 · kernel sum): `14.1 ms/step` — LM head bf16 GEMV `8.7 ms` (layer-independent) · dense FP8 projections ~`1.1 ms/layer` (40% of bandwidth) · MoE `0.33 ms/layer`.
  Extrapolated to 43 layers: ~`86 ms/token` · dense 55% · MoE 16% · LM head 10% → first TileLang target = dense FP8 projections. Prefill spends `36 ms` per chunk across two DSA split calls.
- `f124` image = single `spark-ds41f-ernie:7fccf85cf` · only KURE container active.

## Continued: TileLang Dense FP8, Direct 6th Spark Bringup, and Inkling Removal (Same Day)

- TileLang dense FP8: lossless conversion from ERNIE 128×128 fp32 (power-of-2) scales → 32×32 E8M0 + V4.1 `TileLangFP8LinearMethod` (MXFP8 activations) — `vllm` `ernie55` commit `f39901e74` (when `--linear-backend tilelang` · excluding `wo_a` · `kv_b_proj`).
  Standalone test (fork `ernie/linear_check.py`): accuracy matches DeepGEMM (2.7% vs fp32 ground truth) · decode 5–15% faster · prefill 4096 slower (up to 1.8× on TP2 shards). Tile sweep (`fp8_sweep.py` · 10 of 11 shapes) = 5–10% over default · 55–66% of rated 273 GB/s. End-to-end model test and true bandwidth ceiling measurement still pending.
- TP2 bringup: first attempt hit `unspecified launch failure` during CUDA graph warmup → launched in eager mode (5.5 tok/s · both GPUs at 9–11 W = kernel launch bottleneck · 93% utilization on worker is all-reduce spin-wait). This was the observed "one GPU sitting idle" symptom.
  Root cause isolation: TP1 test build passed CUDA graph · TP2 + `CUDA_LAUNCH_BLOCKING=1` + `b12x` autotune off → passed · disabling autotune alone → passed ⇒ `b12x` autotune on TP2 was the culprit. Disabled by default in `tp2.sh`.
  CUDA-graphed TP2 = decode `22.8 tok/s` (1K · 8K) · prefill 6.4K `1,230 tok/s` · both GPUs 92% · 15–16 W. Output quality normal (VAT rates and bookkeeping workflow explanations).

## Continued: Phase 0–2 Optimization Benchmarks (Same Day · Targets: Prefill 5K / Code 70 / Prose 50)

- **Phase 0 (fast dev loop)**: `ernie/dev-sync.sh` (preserves image `.so` files + 1s rsync for `*.py` only) · `tp2.sh` `DEV_TREE=1`/`DEV_UNFREEZE=1`/`MAX_JOBS=8` · `ernie/bench_ernie.py` standard benchmark.
- **Phase 1**:
  - **91.7× KV cache expansion**: removed unnecessary `656` for SM12 FP8 in `packed_block_stride_alignment` (`lcm(512,584)=37,376 B`) + fixed stride check in `mla_attention.py` → KV pool including DSpark **16,109 → 1,476,592 tokens** (45.1× concurrency at 32K).
  - **BF16 router**: `Ernie5_5MoE.gate` on SM12 uses `params_dtype=bfloat16, out_dtype=float32` → eliminated FP32 SIMT SGEMM (`top10_match=1.0`, saved 156 ms prefill · 9.15 ms/step decode).
  - **12-bit Packed BF16 LM Head**: `lm_head_quantization="packed_bf16"` on `Ernie5_5ForCausalLM` (`Greedy verification from vocabulary shards: on`).
  - **Hybrid TileLang (≤64) / DeepGEMM (>64) FP8 Linear**: zero weight duplication; decode uses TileLang MXFP8 (tiles tuned within GB10's 99 KiB smem limit), prefill uses DeepGEMM.
- **Phase 1.5**:
  - **In-place Triton VHA**: `_vha_ut_kernel` + `_vha_add_v_inplace_kernel` eliminated NCCL `RING_LL` (205 ms) · SM75 `bmm` (44 ms) · 37×95.7 MB DtoD copies (32.6 ms).
  - **Fused MoE Dual All-Reduce**: merged back-to-back routed `[T, 2048]` + shared `[T, 4096]` all-reduces in `moe_runner.py` into 1 call (saves 42 RoCE collectives/step).
  - **DSpark optimization**: added `use_ernie5_5_tilelang_fp8` in `dspark.py` (eliminating DSpark DeepGEMM) + `apply_markov_bias_topk` + `dspark_draft_topk=512` (`markov_head` `3.20 → ~0.08 ms/step`; `topk=64` dropped `acc` by 0.5, so tuned to 512).
- **Phase 2 (DSA 2176 single-pass TileLang kernel)**: `vllm/models/ernie5_5/nvidia/dsa_sm120.py` — direct strided 656B `fp8_ds_mla` loads (`cp.async` pipelining, dropped `sm120_pack_pages`, sink folded into online softmax). Standalone benchmark: Decode M=8 **2.70× (`252 → 93.5 us`)**, Prefill causal **2.11× (`35.3 → 16.7 ms`)**, `rel_L2=2.7e-3` vs FP32 ground truth.
- **TP2 measurement summary (baseline → Phase 2, `num_speculative_tokens=5`, `dspark_draft_topk=512`)**:
  - Decode step: `~95–100 ms` → **`59.3–63.9 ms` (-38%)**
  - Decode Code (T=0): `55.4–56.1 tok/s` (`acc=3.41–3.51`) / Prose KO (T=0): `25.1` → **`38.6–40.3 tok/s` (+61%)** / `profile_run` decode (128 tok): `4.18 s → 3.44 s`
  - Prefill: 4K `1,211` → **`1,691 tok/s`**, 8K **`1,806 tok/s`**
- **Step 2 (HCA `wo_a` TileLang + Block Verification, `vllm-ernie` `a325ec6e9`)**:
  - `Ernie5_5TileLangWoAMethod` + `_inv_rope_inplace_kernel` + `mxfp8_gemm_decode(groups=4)` eliminated **97%** of decode DeepGEMM (`286 → 8.85 ms`).
  - `rejection_sample_method="block"` enabled **`Sampled verification from vocabulary shards: on`** → `T=0.6` Korean prose `acc` `1.65 → 2.59–2.65`, speed `23.9 → 36.4–41.7 tok/s`, step `90.4 → 63.0 ms` (within 1 ms of `T=0` `61.0–62.0 ms`). (`enable_adaptive_verification` excluded as unsupported by `Ernie5_5IndexerBackend`.)
  - Current decode `61 ms/step` reaches **~82–85%** of GB10's 273 GB/s effective bandwidth (near physical lower bound).
- **Phase 3 (SP Prefill) assessment**: `sp_prefill.py` splits only row-wise ops (mHC · norm · router · compressor, etc.) by `T/2`, capping savings on 2× GB10 at ~150–180 ms (`1,806 → ~2,150 tok/s`). Gap vs `ds41f` 8.8K stems from 4 vs 2 nodes (2×) + CED token compression (~2×) + VHA extra all-reduce (180 ms). 5,000 tok/s on 2 nodes is physically impossible.

## Continued: Target Recalibration, 5-Min Warm-Cache Startup, SP Prefill, mHC Fusion, Decode L2 / Screened DSpark (2026-11-26 23:20 ~ 2026-11-27 01:22 KST)

- **Target recalibration from theoretical bounds**:
  - Decode (TP2, `k=5`): hardware DRAM floor `49.9 ms/step` (`13.61 GB / 273 GB/s`), realistic roofline **`~55 ms/step`** → Code `65–82 tok/s` (`acc=3.6–4.5`), Prose KO `45–51 tok/s` (`acc=2.5–2.8`).
  - Prefill (TP2, non-CED): hardware floor `~764 ms` (`3,825 tok/s`), realistic roofline **`2,150–2,500 tok/s`**. (`spark-ds41f-1126` `tp2-direct` `4,831 tok/s` comes from `--max-num-batched-tokens 8192` + 64K prompt amortization + DeepSeek's native CED skipping; at 2K it achieves `1,983 tok/s`, and Decode `prose-c1` is `28.3–31.4 tok/s` / `75.8 ms/step`, meaning ERNIE is already 35–50% faster.)
- **Restart cut from 16m 40s → 5m 32s (`vllm-ernie` `4c00e6af0` · `spark-ds41f-ernie` `b90fd9ef`)**:
  - Cause: TileLang (`/root/.tilelang/cache`) · Triton (`/root/.triton`) · CUDA (`/root/.nv`) caches lived on container ephemeral FS and were wiped on every `docker rm -f`.
  - Fix: added `TILELANG_CACHE_DIR=/root/.cache/tilelang` · `TRITON_CACHE_DIR=/root/.cache/triton` · `CUDA_CACHE_PATH=/root/.cache/nv/ComputeCache` in `tp2.sh` (reusing persistent mount `$HOME/.cache/ernie-dev-jit`), narrowed `prepare.py` `_prepare_index_provenance` hash scope from `deepseek_v4_1/` → `deepseek_v4_1/tilelang/`, and pruned unused ERNIE hybrid prefill `mxfp8_gemm` (`max_rows=64`) in `linear.py`/`quant_config.py`.
  - Measured: `TileLang warm index` **194/194 fast-loaded, 0 compiled/missed in 0.65 s** (down from 253 s → 395×), `init engine` **`43.76 s`** (down from 600+ s), total startup **5m 32s** (including ~2m 50s safetensors disk read).
- **SP Prefill (`vllm-ernie` `6b1b76bf8`)**:
  - Added `sp_prefill.py` + wired into `model.py`/`attention.py`/`moe.py`/`moe_runner.py` (for `T > 256`, executes mHC · norm · `hc_head` · MoE `latent_norm`/`fc2`/shared add on `ceil(T/2)` local rows with `reduce_scatter`/`all_gather`).
  - Measured (4096 batched): `prefill-4k` `1,676 → 1,799.4 tok/s` (+7%), `prefill-8k` `1,806 → 1,968.1 tok/s` (+10%), `mhc_post_tilelang` `91.2 → 47.3 ms`, `memcpy` `43 → 3.7 ms`, zero Decode regression.
- **mHC Prefill Fusion + `--max-num-batched-tokens 8192` (`vllm-ernie` `10fad2a59`)**:
  - `vllm/models/ernie5_5/nvidia/mhc_prefill.py`: fused the 2-pass prefill fallback (`_MHC_POST_TILELANG_KERNEL` + `_hc_prenorm_gemm_outputs`) into a single-pass TF32 3-part (`high+mid+low`) Tensor Core kernel (`n_splits=16`) → directly chained into existing `_MHC_PRE_BIG_FUSE_TILELANG_KERNEL`. GB10 standalone `M=1463` 1.27× (`58.1 → 45.6 ms`), `M=2048` 1.31× (`83.1 → 63.6 ms`), `residual_cur` bit-exact (`r_max=0.00e+00`).
  - `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=4194304` (forcing PyNCCL) was ~15 ms slower than default `64M` (Sparknet oneshot), so kept default.
  - Measured with `--max-num-batched-tokens 8192`: **4K `2,011.0 tok/s` (`1.998 s`) · 8K `2,048.3 tok/s` (`3.955 s`) · 16K `2,044.8 tok/s` (`7.891 s`) · 24K `2,025.9 tok/s` (`11.935 s`, +21.1% vs prior 17.68 s)**, `decode-ko T=0` **`47.1 tok/s`** (`acc=2.83`, `60.1 ms/step`).
- **Screened DSpark Draft Vocab + GB10 Side-Stream L2 Prefetch (`vllm-ernie` `dc48667f4`)**:
  - `dspark.py`: applied `vocab_parallel=True` + `lm_head_quantization="packed_bf16"` to `DSparkMarkovHead`, wired `vocab_parallel_greedy`/`fuses_screened_markov_greedy` (eliminated 201K-vocab `all_gather` + added 8-bit Cauchy-Schwarz screening; removed legacy `dspark_draft_topk=512`).
  - `model.py`/`attention.py`/`moe.py`/`moe_runner.py`: wired `ds41f` 64 KiB `%globaltimer` side-stream L2 prefetch (`WO=15MB · FFN=12MB · NEXT=12MB`) into 43-layer Decode (`M ≤ 64`).
  - Measured: cut **`-1.8 ~ -2.3 ms/step`** across all Decode workloads — `decode-ko T=0` **`57.8 ms/step`**, `decode-en T=0` **`57.5 ms/step`** (~87% effective bandwidth vs 49.9 ms physical floor), `decode-ko T=0.6` `60.2 ms/step`, `decode-code T=0` `60.7 ms/step`, `code-rbt` (512 tok) `56.4 tok/s` wall (`acc=3.52`).
- **3 Major Quality-Gate Bug Fixes + Prefill `GatedDeepGemmLinear` · DSA `bi=32` (`vllm-ernie` `a3e37c4ca` · `spark-ds41f-ernie` `5d986cd3`, 2026-11-27 07:00~08:20 KST)**:
  - Using `ernie/quality_gate.py` (10-prompt greedy KL/ΔPPL/loop gate), traced early TileLang quality degradation (ΔPPL +8.75%, 5/10 loops, broken Korean text) via per-layer `[TL-AUDIT]` and fixed all 3 actual bugs:
    1. `quant_config.py`: `requant_weight_ue8m0_inplace` ran after `to_block32_e8m0`, skewing weight scales by 2–4× (`rel_L2` `0.21–0.55 → 0.0000–0.0005`).
    2. `model_runner.py`: ERNIE `multimax` decreases non-monotonically for `x > 21.6`, causing wrong outputs when routed through `tilelang_vocab_greedy` → guarded with `not hasattr(head, "multimax")`.
    3. `linear.py`: global `_scratch()` workspace raced with ERNIE `aux_stream` → allocate stream-ordered workspaces on non-default streams.
  - Audited +50 extra `oneshot_allreduce` calls/step in Decode: confirmed mathematically required by TP2 head-axis `all_reduce(U^T @ o)` (6 KiB/call) in `VHAPostMix` (43 Target + 3 DSpark = 46 layers).
  - Restored `GatedDeepGemmLinear` TP2 Prefill (`attention.py`: `M > 64` · SP `apply_partial` + `reduce_scatter`) + `dsa_sm120.py` `block_I=32, threads=256` (1.47×).
  - **Verification (`a3e37c4ca`, TP2, `dspark k=5`, `--max-num-batched-tokens 8192`)**:
    - **Quality gate**: **0/10 loops** (improved over pure DeepGEMM baseline 1/10), KL reduced 20–42×, per-layer `rel_L2 = 0.0000–0.0005`.
    - **Decode**: Code (`code-rbt` 512 tok, T=0) **`74.3 tok/s`** (`acc=4.68`, broke 70 target) · Prose KO **`50.1 tok/s`** (T=0, `59.1 ms/step`) / **`50.4 tok/s`** (T=0.6, broke 50 target).
    - **Prefill (warm)**: **4K `2,048 tok/s` (`1.963 s`) · 8K `2,192 tok/s` (`3.694 s`)**.

## Continued: Measured GB10 Prefill Roofline, Bottleneck Re-tracking, and Prefill Optimization Loop (2026-11-27 08:20 KST ~)

- **Measured GB10 hardware specs and prefill ceiling (TP2 · per rank)**:
  - Measured: FP8 DeepGEMM (`4096³`) **`145.1 TFLOP/s`** · BF16 cuBLAS (`4096³`) **`66.8 TFLOP/s`** · DRAM copy (`256 MB`) **`216.6 GB/s`** (theoretical peak 273 GB/s) · CX7 200G RoCE practical `~20 GB/s`.
  - Weight reads per rank: `76.41 GB` (`353 ms` @ 216.6 GB/s).
  - **4K (`T=4,096`)**: Linear+MoE `387 ms` + Attn `356 ms` + Act DRAM `160 ms` + RoCE BF16 `162 ms` = **non-DBO ceiling `1,065 ms` (`3,846 tok/s`)** · +FP8 AG `4,055 tok/s` · +Full DBO `4,380 tok/s`.
  - **8K (`T=8,192`)**: Linear+MoE `773 ms` + Attn `720 ms` + Act DRAM `320 ms` + RoCE BF16 `324 ms` = **non-DBO ceiling `2,137 ms` (`3,833 tok/s`)** · +FP8 AG `4,037 tok/s` · +Full DBO `4,362 tok/s`.
  - Current `a3e37c4ca` (`1,926 / 3,670 ms`, GPU busy 99.9%) sits at **55–58%** of the non-DBO ceiling.
- **4 new primary bottlenecks caught in `prof-a3e` kernel breakdown**:
  1. **`comm` (`500.6 / 844.2 ms`, 25.8% / 22.9%)**: at 8K, VHA `all_reduce` (132.7 MiB, 37×) and MoE `reduce_scatter` (99.5 MiB, 42×) exceeded `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES` default 64 MiB and fell back to PyNCCL `SendRecv` (79×, `229.9 ms`) + `AllGather_RING_LL` (38×, `135.4 ms`) + `rank_order_sum` (~`65 ms`).
  2. **`dense-gemm` (`268.7 / 644.1 ms`)**: HCA `wo_a` `fp8_einsum` (`<1024, 4096>`, 4 groups, 37 layers) exploded **`4.09×` from 4K→8K (`48.0 → 196.1 ms`)**. Standalone benchmark confirmed zero-copy `4× fp8_gemm_nt` runs **`5.276 → 1.704 ms` (`3.10×`, error `0.000000`)** (`-132 ms` across 37 layers).
  3. **6 DSA layers `main_kernel` (`103.0 / 242.6 ms` = `40.4 ms/layer`, 6× HCA `6.7 ms`)**: inefficient `block_H=32, BI=32, threads=256, FullRow` tiling + in-loop BF16 dequantization.
  4. **Separate TP2 VHA-add + invRoPE + FP8 quant (`_vha_add_v_inplace` `114.2 ms` + `fused_inv_rope_fp8_quant` ~`80 ms` @ 8K)**: upstream PR #17 `_fuse_vha_quant` was disabled by TP1/non-SM12 guards → fusing into a single TP2 Triton kernel eliminates ~9.8 GB intermediate `o` DRAM round-trips (projected `-70~100 ms`).
- **Prefill optimization loop completed (Iterations 1–6, 2026-11-27 08:20~10:12 KST)**:
  - `e13ff2cd2` (Iter 1–3): `attention.py` HCA `wo_a` zero-copy `4× fp8_gemm_nt` (`196.1 → 66.7 ms`, 2.94×, bit-exact) + group-aware `_sigmoid_mul_quant_kernel` + fused TP2 `_vha_tp2_inv_rope_quant_kernel` (~`194 → 90.9 ms`, 2.13×) + single-packet SP FP8 All-Gather in `sp_prefill.py`/`BlockScaledMMLinearKernel.py`/`moe.py`/`attention.py` + `tilelang_sampling.py` `_FINISH_LANES = (1, 2, 4)`. (`SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=256M` was +154 ms slower than PyNCCL at 100–132 MiB, so kept default 64M.) → 4K `2,298 tok/s` · 8K `2,365 tok/s`, quality gate `0/10` loops.
  - `3cdbad192` (Iter 4): `sp_prefill.py` vectorized int32 Triton `_pack_fp8_gather_kernel` / `_unpack_fp8_gather_kernel` (fused TMA transpose, `elementwise_kernel` `101.1 → 46.7 ms`) + `attention.py` TP2 VHA FP8 peer exchange (`comm` `847.3 → 639.8 ms`, completely eliminated `AllGather_RING_LL`) → 4K `2,404 tok/s` · 8K `2,501 tok/s`, quality gate **`0/10` loops · `dPPL = +0.11%`**.
  - `cc9916a90` + follow-up commits (Iter 5–6): MoE `gather_fp8` router `fp16` + `_vha_ut_fp8_kernel` `BD=256` + DSA 6-layer `VHAPostMix` TP2 FP8 exchange + shared single pre-quantization of HCA `qr`. (FP8 `reduce_scatter` pushed 4K `2,540` / 8K `2,558 tok/s` but introduced residual-stream cancellation errors on 4K long needles, so immediately reverted to exact BF16 `reduce_scatter`.)
  - **Final lossless verification benchmarks (profiler OFF, 100% pass on 4K needles)**:
    - **4K Prefill**: `1.963 s (2,048 tok/s)` → **`1.671 s (2,421.4 tok/s)` (+18.2%, `-292 ms`)**
    - **8K Prefill**: `3.694 s (2,192 tok/s)` → **`3.317 s (2,454.3 tok/s)` (+12.0%, `-377 ms`)**
  - **Prefill DBO (dual-stream overlap) empirical test and rejection (`prof-dbo`, 10:12~10:35 KST)**:
    - Implemented and measured MoE Async Shared RS (`comm_stream` async BF16 RS overlapped with `b12x W4A8`) + HCA 2-Chunk DBO (`VHA_exchange` + `partial` transfer 3-stage pipeline).
    - `prof-dbo` successfully overlapped **`425.7 ms` (68% of comm)**, but SM and memory-bus contention on GB10 (48 SMs · single 273 GB/s LPDDR5X bus shared by GPU and CX7 RDMA) slowed compute (`b12x W4A8` +186 ms · `DeepGEMM` +144 ms · `VHA` +43 ms, totaling **`+373 ms`**) and increased `SendRecv` by `+290 ms`, worsening end-to-end wall time from `3.317 s → 3.376 s` → immediately reverted and restored the verified lossless peak **`7d939b5ee` (`4K 2,421 / 8K 2,454 tok/s`)**.
  - **5,000 tok/s exhaustive audit & decode restoration final verification (`spark-ds41f-ernie` `723e6d0e`, 10:37~10:52 KST)**:
    - Measured GB10 NVFP4 **`289.1 TFLOP/s`** (`0.475 ms`); `b12x` CuTeDSL `run_unified_prefill` (FP8-QK, `GLM_NSA`) standalone `39.86 ms/layer` vs `dsa_sm120` `41.52 ms/layer` (1.04×, existing single-pass still wins when factoring SWA 2nd pass).
    - Restored missing `"linear_backend": "tilelang"` in `tp2.sh` + committed `--max-num-batched-tokens 8192` + `--gpu-memory-utilization 0.82` + `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`.
    - **Final production measurements (`7d939b5ee` + `723e6d0e`)**: **8K Prefill `2,522.5 tok/s` (`3.227s`)** · 4K `2,356–2,421 tok/s` · 16K `2,346.4 tok/s` · **Decode Prose KO T=0 `56.3 tok/s`** (restored `41.0 → 56.3 tok/s`) · T=0.6 `44.3 tok/s` · Code 512 `59.5 tok/s` (with chat reasoning) · both nodes stable at `MemAvailable` **`14.0 / 15.0 GiB`**.
    - Reaching 5,000 tok/s lies outside the physical envelope of 2× GB10; at equal quality it requires **4× DGX Spark (`TP4`, 16K chunks → projected `4,600–5,200 tok/s`, Decode `105–120 / 75–85 tok/s`)** or ≥2× RTX PRO 6000 Blackwell (SM120).
  - **Full DBO deep evaluation · physical lower-bound silicon audit · Phase 3 commit (`vllm-ernie` `263b68cd4`, 10:53~15:15 KST)**:
    - **Silicon measurement audit**: `DeepGEMM FP8` already **`150–165 TFLOP/s`** (95–100% of peak) · `mHC` already **`~220 GB/s`** (100% of LPDDR5X copy peak) · 37 HCA layers already `b12x` CuTeDSL FP8 `mma_m16n8k32` · 6 DSA layers `b12x` FP8 (`39.86 ms/layer`) ≈ `dsa_sm120` (`40.5 ms/layer`). The 5 major blocks already at peak sum to `~1,405 ms` on 2× GB10 TP2 alone; equal-quality 4,500+ tok/s requires **TP4**.
    - **Empirical evaluation and rejection of 3 DBO architectures**:
      1. `CUDA 13.0 Green Contexts (44+4 SM)` + `deep_gemm.set_num_sms(44)` + `NCCL_MAX_CTAS=2`: standalone 2-node microbench achieved `19.10 → 13.78 ms` (`71.9%` overlap), but live 8K regressed by `+113~172 ms` due to `M/2` split + `44/48 SM` penalty + 2-CTA PyNCCL being slower than existing `sparknet.oneshot` → reverted.
      2. `0-SM Grace CPU-Proxy Async RDMA` (`sparknet/_roce_proxy.c` + `cuStreamWriteValue32`/`cuStreamWaitValue32`, keeping 48/48 SMs): standalone 2-node microbench achieved `GEMM||CM 11.85 ms` (`hide 77.7%`, `24.0 GB/s`), `MEM||CM 22.05 ms` (`hide 60.1%`). Applied to live MoE Shared RS (`33.4 MB`), it passed 4K needle (`8429157`) bit-exact, but the remaining `33.4 MB` routed RS fell back to 9 slices of `sparknet.oneshot` 4 MiB ping-pong, and `pin_memory` D2H/H2D (`+57 ms`) + `b12x` LPDDR5X contention regressed `3.285 → 3.723 s` → reverted.
    - **Phase 3 lossless commit (`263b68cd4`)**: single fused `_quant_pack_fp8_gather_kernel` in `sp_prefill.py` (100.0000% bit-exact, `29.7 → 21.9 ms`) + static scratch reuse + shared single pre-quantization of `q_c` across 6 DSA layers in `attention.py` → 8K pure prefill **`3.285 s` (`2,476.3 tok/s`)**, Decode `code 63.7 / ko T=0.6 55.1 / ko T=0 50.1 tok/s`, `quality_gate` `0/10` loops, 4K needle pass. (`NCCL_MAX_CTAS=4` cut standalone RS by `-26.6 ms` but caused DSpark CUDA Graph replay segfaults, so excluded.)
    - **`W4A4 MXFP4` (`kind::mxf4.scale_vec::2X.m16n8k64`, `289.1 TFLOP/s`) rejected by quality gate**: confirmed native `sm_121a` PTX 8.8 compilation, then pre-screened via exact IEEE E2M1 + UE8M0 block-32 simulated quantization on `quality_gate.py` + 4K/8K needles → `ko_long_1` looped (`1/10`), 4K needle digit corruption (`8429157 → 8421157`), 8K needle digit drop (`3917462 → 3462`), confirming **quality-parity failure** → reverted `moe.py` and restored `263b68cd4` to production.
  - **2nd-pass exhaustive bottleneck profiling · lossless Zero-Copy TP2 `reduce_scatter_pair` commit (`vllm-ernie` `6c8b6e34d`, 15:16~16:28 KST)**:
    - **Torch Profiler re-measurement (`263b68cd4`, Prefill 7.1K `2,928.8 ms` · Decode DSpark k=5 `56.95 ms/step`, GPU occupancy 99.5%/99.4%)**:
      - Captured **`204.8 ms` (`7.0%`, ~`234 ms` at 8K)** of pure copy/pad/concat overhead outside compute and comm in Prefill: `Memcpy DtoD 70.8 ms` (113×) + `FillFunctor<BF16> 35.3 ms` (96× `F.pad`) + `CatArrayBatchedCopy 34.3 ms` (43× MoE `torch.cat`) + `16.8 ms` (6× DSA `torch.cat`) + `direct_copy 23.0 ms` + `zero_kv_blocks 25.4 ms` (1×).
      - Decode (`56.95 ms/step`) hit `87.6%` of the DRAM physical floor (`49.9 ms/step`) — only 1 practical target remained: `BF16 cutlass_80_wmma` `5.54 ms/step` (75×/step).
    - **Implementation (`sp_prefill.py` + `moe_runner.py`, commit `6c8b6e34d`)**:
      - `sp_prefill.py`: added `ErnieSPRows._tp2_pynccl_rs_many` (batching TP2 `ncclGroupStart/End` `send`/`recv` + BF16 add to completely eliminate `torch.cat((fused, shared))` · `packed[..., :r_dim].contiguous()` · odd-`T` `F.pad` copies); `pad()` also switched to `torch.empty` + zeroing only the 1 trailing row.
      - `moe_runner.py`: directly calls `sp.reduce_scatter_pair(fused_output, shared_output)` during SP prefill.
    - **Verification & new records (`6c8b6e34d`, DSpark k=5 live)**:
      - **8K Prefill `2,596.0 tok/s` (`3.134s`, `-151 ms` · lossless record)** · 8K even `2,578.4 tok/s` (`3.155s`, `-130 ms`) · **4K Prefill `2,456.9 tok/s` (`1.650s`, `-80 ms` · record)** · Decode `ko T=0 54.4 tok/s` · both nodes `MemAvailable` `14.6 / 15.7 GiB`.
      - **Quality-parity verification**: 2-node unit tests `[4017, 4018, 8097, 8098]` all `max_diff = 0.000000`, live 4K even/odd needles (`pt=4044/4045`) vs baseline `263b68cd4` gave `ans_eq=True`, `tok0_eq=True`, `lp0_diff=0.00000` (5-decimal exact match), `quality_gate.py` `0/10` loops passed.
  - **Decode BF16 `cutlass_80_wmma` improvement · lossless 12-bit `packed_bf16` MoE router gate commit (`vllm-ernie` `2752590ee`, 16:31~16:59 KST)**:
    - **Root-cause identification**: primary bytes in decode BF16 linear (`cutlass_80_wmma`) were `42×` target MoE `gate` + `3×` DSpark `gate` (`[1024, 4096]` BF16→FP32, `8.39 MB × 45 = 377.5 MB/step`; all 45 layers cluster in just 2 exponent bases `{110: 36, 109: 9}`, median exceptions `756/4.19M` = `0.018%`).
    - **Silicon benchmark (`42× gate` L2-cold)**:
      - `M=6`: `cuBLAS 1.826 ms` → **TileLang 12-bit exact `packed_bf16` (`bN=32, th=128, sg=2`) `1.347 ms`** (`-0.479 ms`, **`max_diff = 0.000000`**).
      - `M=1`: `cuBLAS 2.269 ms` → **`1.267 ms`** (`-1.002 ms`, `1.79×`).
      - `M=4096` prefill must retain `cuBLAS 0.400 ms/layer (85.9 TFLOP/s)` → kept `self.gate.weight` intact and paired it with a decode-only (`M <= 16`) 12-bit packed copy (`283 MB`).
    - **Implementation (`moe.py` + `model.py` + `dspark.py`)**: added `Ernie5_5MoE.pack_gate_bf16()` + `declare_kernels()` (wired to `prepare.declare`, compiling only 2 kernels), calling lossless 12-bit `packed_vocab_projection` on the `M <= 16` decode path.
    - **Live verification (DSpark k=5)**:
      - End-to-end decode step wall: `58.6 ms/step` → **`57.36 ms/step` (`-1.24 ms/step`)**, `code T=0` **`74.3 tok/s`**, `ko T=0 47.8 / T=0.6 48.2 tok/s`, both nodes `MemAvailable` **`14.7 / 15.6 GiB`**.
      - Quality parity: 4K even/odd needles `ans_eq=True`, `lp0_diff=0.00000` (5-decimal exact match), `quality_gate.py` **`0/10` loops** (`mean_ppl 1.3157 → 1.2532`, `dPPL -4.75%`).
  - **6-layer DSA `q` `torch.cat` removal (`mla_attention.py`, 17:12~17:27 KST)**:
    - `mla_attention.py`: on the BF16 MQA path (`not supports_quant_query_input`), wrote `q_nope @ W_UK_T` directly into the leading `L` columns (`512`) of the `(B, N, L + P)` buffer and copied only `q_pe` (`64`), eliminating 6× `torch.cat((ql_nope, q_pe))` (`604 MB × 6`) + intermediate `537 MB` allocations in `flashinfer_mla_sparse_sm120.py`.
    - **Measured**: 6 layers standalone `B=8184` **`66.09 → 30.84 ms` (`-35.25 ms`, `max_diff = 0.000000`)**, `B=4113` **`33.22 → 15.77 ms` (`-17.45 ms`)**. Live 4K even/odd needles `ans_eq=True`, `lp0_diff=0.00000`, 8K (`pt=8172`) non-streaming wall `3.280s` (`2,491 tok/s`, pure prefill ~`2,600 tok/s`).
  - **`f40f52766` fine-grained re-profiling · 4 remaining bottlenecks & Zero-Copy 0-SM DBO plan (17:40~18:48 KST)**:
    - **Re-profiling confirmation**: `FillFunctor<BF16>` (`0 ms`), `CatArrayBatchedCopy` (`0 ms`), `rank_order_sum` (`0 ms`) completely gone; `Memcpy DtoD` dropped `70.8 → 14.7 ms`.
    - **4 remaining non-DBO bottlenecks identified**: (1) Decode `model.py:355` `build_l2_prefetch` still prefetched unused original BF16 `MoE.gate` (`352 MB/step`), causing bandwidth contention (`-1.0~1.8 ms/step` headroom) (2) Decode remaining `cutlass_80_wmma` `2.89 ms/step` (34×) identified as 37 HCA layers `compressor.fused_wkv_wgate` `[1024, 4096]` BF16 (switching to 12-bit `packed_bf16` gives `-0.8~1.2 ms/step`) (3) Prefill 6 DSA layers `VHAPostMix` missing `head_dim == 128` condition fell back to BF16 `oneshot RS+AG` (~`66 ms` @ 8K, `-50 ms` headroom) (4) `sparknet.oneshot` `allgather` internal double-staging copy (`79× × 91.5 MB = 7.23 GB`, `-33.5 ms` headroom).
    - **Precision DBO silicon validation and design**: confirmed `cudaHostGetDevicePointer` `host_ptr == dev_ptr` on GB10 `pin_memory` (zero-copy integration with 0-SM `_roce_proxy.c`). Splitting all layers into `2×4096` adds only `+19.6 ms` to Dense FP8, whereas `b12x MoE` re-streaming weights twice incurs `+103.8 ms` → formulated a **3-step plan** keeping `MoE(8192)` and `Attn Core(8192)` as single executions while overlapping SP local-half (`L=4096`) linears with 0-SM RDMA wire windows (**Step D0 non-DBO → Step D1 single-batch 0-SM overlap → Step D2 SP Own-Half/Peer-Half 0-SM DBO; targets: 8K `~2,770 ms` / `~2,950 tok/s`, Decode `~54.8 ms/step`**).
  - **Step D0 → Step D1 → Step D2 sequential implementation · lossless verification · committed (18:55~20:22 KST)**:
    - **Step D0 (`vllm-ernie` `ac1165f6a`)**: removed unused BF16 `MoE.gate.weight` (`352 MB/step`) from `model.py` `build_l2_prefetch()` (replaced with `_packed_gate.values`) + applied decode 12-bit `packed_bf16` to 37 HCA layers `Ernie5_5Compressor` (0 extra compilations) + enabled `head_dim=256` FP8 single-hop `SendRecv` for 6 DSA `VHAPostMix` layers → 4K needle `lp0_diff=0.00000`, `quality_gate` `0/10` loops (`dPPL -3.70%`), Decode `ko T=0 57.4 / T=0.6 57.2 ms/step`, 1-chunk 4K `1.625s` (`2,482.6 tok/s`) · 8K `3.137s` (`2,561.0 tok/s`).
    - **Step D1 (`vllm-ernie` `e2a9af958`)**: built 72 MiB 2-slot unified pinned-memory 0-SM async RDMA channel (`SpAsyncRoceChannel`) in `sp_prefill.py` (`_quant_pack_fp8_slot_kernel` direct slot write + `@%pm`-predicated `ld.relaxed.sys.global.v4.u32` unpacking resolving unpredicated home-node serialization `+516 ms` trap, `0.419 ms/call`) + unified zero-copy PyNCCL on even-`T` `ErnieSPRows.reduce_scatter` + hid shared-expert 0-SM RS in `moe_runner.py` under `b12x` + hid `o_gate` in `attention.py` under HCA VHA (`69.2 MB`) 0-SM exchange + separated `sparknet-proxy` decode/prefill core pinning in `cpu_affinity.py` (`CPU 19` / `CPU 9`) → 4K needle `lp0_diff=0.00000`, `quality_gate` `0/10` loops (`dPPL -2.02%`), **1-chunk 8K `2.992s` (`2,683.5 tok/s`, med `3.016s`)**, Decode **`ko T=0 56.3 / T=0.6 56.5 ms/step`**.
    - **Step D2 (`vllm-ernie` `e57e0031e`)**: implemented SP Own-Half / Peer-Half 0-SM DBO (`_unpack_mine_slot_kernel` / `_unpack_peer_slot_kernel` + `apply_fp8_linear_into` writing `fp8_gemm_nt_op` in-place to output slices for 0 `torch.cat` calls; hid 42 MoE Own-Half `fc1+shared`, 37 HCA Own-Half `wqa_wkv+norm+quant+wq_b`, and Dense MLP `gate_up` under 0-SM `gather_fp8` wire windows while keeping `b12x(8192)` and `Attn Core(8192)` as single launches) → unit tests `T=259/8192` both ranks `max_diff=0.000000`, live 4K even/odd needles `lp0_diff=0.00000`, `quality_gate` **`0/10` loops (`mean_ppl 1.2409`, `dPPL -5.68%`)**, **1-chunk 4K `1.509s` (`2,669.3 tok/s`)**, **streaming 8K `3.217s` (`2,516.0 tok/s`)**, **`bench_ernie.py` 4K `1.733s` (`2,373.3 tok/s`) · 8K (2-chunk) `3.955s` (`2,069.1 tok/s`, `-671 ms` vs baseline)**, **Decode `ko T=0 56.0 ms/step`**, both nodes healthy at `MemAvailable` `13.8 / 14.8 GiB`.
  - **Additional Prefill/Decode kernel optimizations + CopyDrafter · adaptive verification · KV byte-packing integration (22:18~23:30 KST)**:
    - **Prefill + Decode kernel optimizations and TileLang frozen-cache declarations completed (`vllm-ernie` `c074a7cbf`)**:
      - **Prefill**: (1) converted 37 HCA layers `_vha_ut_fp8_slot_kernel` and `_vha_tp2_fp8_inv_rope_quant_slot_kernel` to 1-CTA-per-token structure (eliminated duplicate `v` loads and 4-CTA byte RMW false sharing, packed `int32` scale stores, bit-exact) (2) deferred addition in `moe_runner.py` + `sp_prefill.py` `_add3_v4_bf16_inplace_kernel` to process `round_bf16(mine + recv) + fc2` in-place (`-4.23 GB` DRAM @ 8K, bit-exact) (3) 6 DSA layers SP 0-SM DBO (ran `wk_weights_proj` + `flashindexer_precompute_gates` on local half, then overlapped Own-Half `fused_qkv_a_proj + q_a_layernorm + quant + o_gate + q_b_proj` with 0-SM RDMA).
      - **Decode**: (1) eliminated duplicate `per_token_cast` via `provide_mxfp8` + `cast_mxfp8` across MoE (`fc1`+`shared.gate_up` 45×), HCA (`wq_b`+`o_gate` 40×), and DSA (`o_gate`+`q_b_proj` 6×) (2) fused `(z * sigmoid(gate)) + block32 UE8M0 MXFP8 cast` upstream of 46-layer `wo_b` into single `_gated_mxfp8_cast_kernel` (`amax >= 1e-4` clamp gives bit-exact `q_neq=0, sf_neq=0`, removing 92 kernel launches/step) (3) registered `mhc_post_project_prefill`, `dsa_sm120`, and `wo_a` grouped decode kernels in `declare_kernels` for `DEV_UNFREEZE=0` production frozen cache.
    - **CopyDrafter (`max_drafts=16`) · SM120 adaptive verification · `TileLangConfidenceHead` · KV byte-packing integration (`vllm-ernie` `ec0ef9995`)**:
      - `indexer.py`: added SM120 to `_supports_flattened_device_query_lens()` reflecting `_batch_size == batch_size` constraint of SM120 `fp8_fp4_paged_mqa_logits` + generated GPU-trimmed multi-request (`concurrency=4`) flattened metadata without host sync via device `_indexer_decode_metadata_kernel` (`decode_indices=None`), expanded thresholds/buffers for `num_verification_tokens` (`16`).
      - `flashinfer_mla_sparse.py` · `sparse_swa.py` · `deepseek_v4/sparse_mla.py`: enabled `supports_varlen_decode_cudagraph=True`, GPU `token_to_req_indices`, expanded DSpark verification threshold to `1 + num_verification_tokens` (`17`).
      - `dspark.py` · `confidence.py`: loaded bundled `model.mtp.confidence_head.projection.weight` (`131 params`) and wired `TileLangConfidenceHead(steps=7)` + online IRLS/top-2 margin calibration (`compute_and_calibrate_confidence`).
      - `kv_cache_utils.py`: fixed over-splitting of small single-page buckets (37 HCA compressed `k_cache` layers · 37 `CompressorState` layers) by `repeats_per_group` in `_get_packed_kv_cache_groups()` via dense `anchor_bytes // page_size_bytes` packing (`16 → 9` groups, `-43.75%` per block) → secured **`1,205,622` total KV tokens (`36.79x` max concurrency at `32K`)**.
    - **Final live TP2 server verification (`num_speculative_tokens=7`, `enable_adaptive_verification=true`, `DEV_UNFREEZE=0`)**:
      - **Lossless gate**: 4K even/odd needles (`pt=4044/4045`) `PASS=True, ans_eq=True, lp0_diff=0.00000`, `quality_gate.py` **`0/10` loops (`mean_ppl 1.2359`, `dPPL -6.07%`)**, 4-request concurrent adaptive verification (`concurrency=4`) `PASS=True` (**aggregate `98.6 tok/s`**).
      - **Prefill**: **1-chunk Cold `2,738.1 tok/s`** (`pt=7103` `2.594s`), `bench_ernie.py` 4K TTFT `1.679s` (`2,450.4 tok/s`) · **8K (2-chunk) TTFT `3.498s` (`2,339.5 tok/s`), tot `3.883s`** (**`-743 ms`** vs `f40f52766` `4.626s`).
      - **Decode & CopyDrafter**: `bench_ernie.py` step latencies **`ko T=0 54.5 ms/step` · `ko T=0.6 55.5 ms/step` · `en T=0 52.9 ms/step` · `code T=0 56.9 ms/step`**, non-thinking (`enable_thinking=False`) pure Korean prose **`49.9 tok/s`**, pure code generation **`75.7 tok/s` (`acc=4.69`)**, **CopyDrafter code refactoring `128.7 tok/s` (`wall 122.2 tok/s`, `offered=11.16`, `acc=10.43`)**, both nodes healthy at `MemAvailable` `14.2 / 15.3 GiB`.
  - **`ec0ef9995 → 3,050+ tok/s` 8K Prefill remaining-bottleneck silicon audit & 4-step plan (2026-11-27 23:40 ~ 2026-11-28 01:02 KST)**:
    - After coordinating sequencing with a separate session (`e79bb94a`) that completed standalone runtime repo `~/repos/spark-ernie55` (`spark-ernie55:ec0ef9995`, container `/opt/spark-ernie55/vllm`, KV `1,974,099` tokens `60.24x` @ 32K), ran 2-node TP2 silicon microbenchmarks (`pt=8,016` `2,874 ms`/`2,789 tok/s`, `pt=8,191` `2,992.6 ms`/`2,737 tok/s`).
    - **Key findings and measured reductions (`T=8192, L=4096`)**:
      1. **Step P1 (`-80 ~ -86 ms`, `max_diff=0.000000`)**: caught bug where global `IrOpPriorityConfig(rms_norm=['native'])` under `using_inductor=True` forced `Ernie5_5RoutedOutputTransform.norm` (42 layers) inside opaque custom op `vllm::moe_forward_shared` onto 7 PyTorch eager ATen kernels (`1.350 ms/layer = 56.7 ms`) → `_rmsnorm_fp8_quant_kernel` (`0.120 ms`) + 2-subhalf 0-SM Routed RS overlap reduced `121.5 → 59.3 ms` (`-62.2 ~ -67.5 ms`), plus shared-expert `_silu_mul_fp8_quant_kernel` (84×) cut `41.4 → 23.5 ms` (`-17.9 ~ -18.8 ms`).
      2. **Step P2 (`-115 ~ -145 ms`, `max_diff=0.000000`)**: measured bidirectional `69.2 MB` VHA exchange across 37 HCA layers taking `7.03 ms/layer` (`260 ms`, `239 ms` idle wait) under unified LPDDR5X contention → **A2+RS** using row-wise indexing of `flashinfer_trtllm_batch_decode_sparse_mla_dsv4` (2-way `MQA[:L]`/`[L:]` + 2-way VHA + 2-subhalf `wo_b` 0-SM RS, `-65.5 ~ -82.0 ms`) + Pre-Attn `_fused_q_kv_rmsnorm_fp8` & Own `o_gate` absorption (`-5.2 ~ -9.3 ms`) + `compress_ratio=128` full-block SP local pre-compression (`kv_score` wire reduced `900×` from `16.8 MB → 18.7 KB`, `~ -45 ms`).
      3. **Step P3 (`-23.5 ~ -24.1 ms`)**: kept 3-layer DSpark auxiliary hidden states SP-local (`_mhc_post_mean_col_kernel`) + local `L`-row context projection + single `[L, 1536]` (`12.6 MB`) gather, measured `31.84 → 8.37 ms`.
      4. **Step P4 (`-26 ~ -30 ms` + defending 8K boundary against 2-chunk split)**: slot packing during `_MHC_PRE_BIG_FUSE` dual FP8 output measured `27.5 → 13.1 ms` (`-14.4 ms`) + replaced DSA eager `RMSNorm` (`-12 ~ -16 ms`) + raised `tp2.sh` `--max-num-batched-tokens 8448`.
    - Projected net reduction **`-245 ~ -285 ms`** (`8,016`t `~2,605 ms` / **`3,070+ tok/s`**, `8,191`t `~2,725 ms` / **`3,005+ tok/s`**). Detailed roadmap recorded in artifact `ernie55-4500-dbo-roadmap.md` Section 10; `ernie-tp2` restarted and restored.

## Continued: Stripping `spark-ds41f` Fork Structure and Migrating to Standalone Repo `spark-ernie55` (2026-11-27 23:30 ~ 2026-11-28 00:35 KST)

- **New standalone repo**: `~/repos/spark-ernie55` → private GitHub `lastingchild/spark-ernie55` (`main` branch, complete with Apache-2.0 + `NOTICE` upstream attribution). Legacy local `~/repos/spark-ds41f-ernie`, GitHub remote, and legacy Docker images completely removed.
- **vLLM code management**: `~/repos/vllm-ernie` (`ec0ef9995`) stays as the local ops development tree, while the 336-file delta (`5.0 MB`, `--no-renames`) from `local-inference-lab/vllm@19f2c20..ec0ef9995` is embedded in `overlay/vllm/` so `spark-ernie55` builds standalone (`scripts/sync-overlay.sh`).
- **Fully standalone `Dockerfile`**: dropped dependency on `spark-ds41f:1122`; builds from scratch on public `vllm/vllm-openai` ARM64 nightly with CUDA 13.5.37 (hash-verified `.deb`) · SM121 vLLM native extensions (`_C_stable_libtorch`, `_moe_C_stable_libtorch`) · SM121 NCCL 2.30.7 (4 patches) · TileLang 0.1.15 (14 patches) + TileKernels 2.0.0 (1 patch) · `sparknet 0.5.0` (3 patches) · CuTe DSL 4.7.1 · `b12x 1.5.1` (`b12x_situ.py`) · `overlay/vllm/`. In-container vLLM path = `/opt/spark-ernie55/vllm`, image tag = `spark-ernie55:ec0ef9995`.
- **Deployment & ops scripts**:
  - `scripts/build.sh`: BuildKit cache gives ~10s rebuilds for Python overlay edits; `--sync-to` streams the 27 GB image to `spark-worker` in **~2 min** via `WORKER_SYNC_IP` (`192.168.200.6:29599` direct CX7) + `zstd -T0 -1`.
  - `scripts/tp2.sh`: default serving flags include `--speculative-config '{"method":"dspark","num_speculative_tokens":7,"enable_adaptive_verification":true}'`; personal hostnames/IPs isolated into untracked `.env.local` (0 PII in public/repo files).
- **Live TP2 server verification on clean standalone image (`DEV_TREE=0`, `spark-head` + `spark-worker`)**:
  - Clean startup (`health 200`), GPU KV cache **`1,974,099` tokens (`60.24x` @ 32K)**.
  - 4K varied needle (`pt=4184`): exact match **`8429157`** PASS.
  - `tools/bench_ernie.py`: `decode-ko T=0 52.3 tok/s (step 54.2ms)`, `decode-ko T=0.6 50.4 tok/s (step 55.0ms)`, `decode-en T=0 43.6 tok/s (step 52.7ms)`, `decode-code T=0 48.7 tok/s (step 55.8ms)`, `prefill-4k 2,278.7 tok/s (1.805s)`, `prefill-8k 2,624.1 tok/s (3.119s)`.
