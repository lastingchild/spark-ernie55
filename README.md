# spark-ernie55

Standalone vLLM + TileLang runtime for serving **`baidu/ERNIE-5.5-Flash-Preview`** at TP2 on two **NVIDIA DGX Spark (GB10, SM121 / ARM64)** nodes connected over direct ConnectX-7 RoCE.

## Highlights

- **Fully standalone Docker build**: builds from scratch on top of the public `vllm/vllm-openai` ARM64 nightly image — no external fork images required.
  - CUDA 13.5.37 SBSA toolchain + cuBLAS 13.10.0.20 (hash-verified `.deb`s)
  - vLLM native extensions (`_C_stable_libtorch`, `_moe_C_stable_libtorch`) rebuilt for `sm_121`
  - Patched NCCL 2.30.7 for `sm_121` (IB send-path fence + switchless ring)
  - Patched TileLang 0.1.16 (SM120/SM121 MXFP8/MXFP4 + packed-FP4 SMEM TMA `0001..0021`) + DeepSeek TileKernels 2.0.0
  - `dgx-spark-networking` (sparknet) 0.9.4 Zero-SM DirectMesh (`896 MiB` UMA slab + `ROCE_MESH_OP_P2P_TP2`) and one-shot RoCE collectives (ABI v10, dual-stage proxy CPU isolation)
  - AOT zero-spill SM121 (`sm_121a`) native CUDA ops (`csrc/ernie55_sm121_ops.cu`, `STACK=0, LOCAL=0`)
  - Patched FlashInfer SM120 sparse MLA (`num_splits_eff` grid launch + online-softmax FMA parity) rebuilt for `sm_121a`
  - ERNIE 5.5 Flash Preview vLLM Python overlay (`overlay/vllm/`, rev `8f3312602`)
- **ERNIE 5.5 GB10 optimizations**:
  - Lossless `v0.5.3`+ GLP (`weightle.ss` `spec_version = 1..4`) dual-model activation steering (`overlay/vllm/models/ernie5_5/{glp.py,tilelang_glp.py,nvidia/model_state.py,nvidia/model.py}`, `glp/`): zero-spill `H=4096` SM121 TileLang projection kernels (`glp_steer_kernel` `REG=147, STACK=0, LOCAL=0`, `glp_steer_write_kernel` `REG=38, STACK=0, LOCAL=0`), full GLP v1-v4 fail-closed GGUF v3 reader (`hc_fold_pre_engram` + `residual_stream_post_layer`, `clamp="none"|"relu"`, `stream_convention="per_stream"|"mean"|"single"|"concat"`, `rank >= 1`, `layer_scales`, `layer_biases`, `layer_taus`, oblique `probe.<N>`, cryptographic `compute_prefix_cache_salt`), SP `pending_mhc_add_pair` flush isolation, and compact-CUDA-graph-preserving `Ernie5_5ModelState`, serving bit-identical `0-ULP` stock `ERNIE-5.5-Flash-Preview` and steered `ERNIE-5.5-Flash-Preview-weightless` (`glp/glp.ernie55-flash-en-zh-ko-GLP-v4-relu-fold-27-L11-37-a0.75.gguf`, `446 KB`, `dNLL=+0.00555`, `0` cross-model KV block hits) simultaneously from a single TP2 engine
  - Lossless `v0.5.3` Wave 8 `16K+` Peer-First Token-Windowed MoE `W2` (`group_sb=2`) + Mid-`W2` DirectMesh RDMA Doorbell, `24 KiB` `4-CTA/SM` Double-Buffered `mHC` + CUDA 13.5 `PDL`, `256`-Token Superblock Prefix-Cache Hashing & `19.00 GiB` KV Pool (`8f3312602`): unlocks `group_sb=2` MoE `W2` `hq` L2 reuse across `16K..128K` via peer-first 2-window `prefill_down_l2_ticket_win_g2` (`SPARK_ERNIE_MOE_W2_WINDOW_RS=1`, `REG=127, SPILL=0 B`, keeping `BandFP32 <= 16.5 MiB < 24 MiB` L2) + SM121 `build_moe_w2_window_tiles` (`< 6 us`) and rings the 0-SM DirectMesh RDMA doorbell halfway through `W2` (hiding `100%` of `~40 ms` MoE RS RoCE wire transfer behind `4.35-4.51 ms/layer` Own-Window `W2`), shrinks SM121 `mhc_sp_post_project_bf16x2_kernel` static SMEM to `24.00 KiB` (`4 CTA/SM = 16 warps/SM`, `REG=127, STACK=0, LOCAL=0`) with true `cp.async.wait_group 1` `smF[2]` double-buffering + CUDA 13.5 Programmatic Dependent Launch (`SPARK_ERNIE_MHC_PDL=1`, preserving `32 warps/SM` on `pre_sinkhorn`, `344.8 -> 333.4 ms` @ 16K; `76/76` SM121 symbols `spilling=0`), compresses `BlockPool` prefix-cache hash tables by `60.3%-90.0%` via `256`-token alignment-boundary superblock span indexing while fixing `SlidingWindowManager._block_prefix_chain` eviction retention (`70/70` exact block-table parity), and raises the default KV pool cap to **`19.00 GiB` (`1,851,068` guaranteed concurrent-prefill tokens / `1.77x` @ 1M, `~3.08M` steady decode/cache tokens, `head` steady `7.27 GiB` / `worker` `8.59 GiB` UMA)**, lifting unlocked `1M` `sparkDash PrefillBench` to **`4K` `4,320.8` (`med 4,348.8`, `cal 5,646.8`, `0.916 s`, `101.7%` Dual-Roofline) · `8K` `4,599.8` (`med 4,603.2`, `cal 5,259.0`) · `16K` `4,734.1` (`med 4,744.5`, `cal 5,061.6`, `3.323 s`) · `32K` `4,725.3` (`cal 4,883.1`, `6.654 s`, `+75.9 tok/s` / `-108 ms` vs Wave 7) · `64K` `4,583.3` (`cal 4,656.3`, `13.710 s`, `-195 ms`) · `128K` `4,188.9 tok/s` (`cal 4,219.1`, `29.996 s` first sub-30s, `-448 ms` vs Wave 7 / `-3.69 s` vs Wave 5)** and Staggered `C4` (`4x16K`, `400` tok) to **`28.61-29.81 s` (`mean 29.21 s`, first sub-29s)** (`0-ULP` standalone parity, `fidelity` `dNLL=-0.000185 PASS`, pre/post-stress `verify_c4_m64` & `verify_ytree_decode` `0.000000 max_dlp`)
  - Lossless `v0.5.2` Wave 7 HCA `192`-Row L2 Strip Interleaving, MoE `W2` Multi-Subband `hq` L2 Reuse, DirectMesh Split-Output RS & `1.18 GiB/rank` UMA Deduplication (`8f3312602`): interleaves 37-layer HCA SP Full-Heads `_hca_bf16_local_64h_kernel` + `_vha_local64_fp8_inv_rope_quant_kernel` in `192`-token (`12.0 MiB`) L2-resident strips (`SPARK_ERNIE_HCA_O_STRIP_ROWS=192`, `331-335 ms` / 37L @ 16K = physical roofline floor, `-38.1 GB` LPDDR5X R+W, `-503 MiB/rank` scratch) with `z_half` split `wo_a` reuse, generalizes `moe_w2_l2_ticket_2bit` (`REG=127, SPILL=0 B`) to `group_sb=2` sub-bands per popped tile for `M <= 9,216` (`SPARK_ERNIE_MOE_W2_G2_MAX_ROWS=9216`, `-33.5 ms` @ 4K & `-44.0 ms` @ 8K) over stream-shared `_L2_TICKET_STREAM_BUFFERS` (`-675 MiB/rank` duplicate `BandFP32` reclaimed -> **`8.06-8.40 GiB` `head` idle UMA / `5.13 GiB` stress floor**), writes MoE `W2` peer rows straight into DirectMesh `send_slot` (`SPARK_ERNIE_MOE_DIRECT_RS_SLOT=1`, `-2.71 GB` staging @ 16K), and adds `ld.global.L2::cache_hint` `evict_first` on final `mHC` `r_cur` reads (`63/63` SM121 symbols `STACK=0, LOCAL=0`), lifting unlocked `1M` `sparkDash PrefillBench` to **`4K` `4,280.4` (`cal 5,121.9`, `0.924 s`) · `8K` `4,595.1` (`med 4,597.2`, `cal 5,041.0`) · `16K` `4,695.8` (`cal 4,918.8`, `3.350 s`) · `32K` `4,649.4` (`cal 4,756.2`, `6.762 s`) · `64K` `4,518.9` (`cal 4,568.8`, `13.905 s`) · `128K` `4,127.2 tok/s` (`cal 4,147.9`, `30.444 s`, `-3.24 s` vs Wave 5)** and Staggered `C4` (`4x16K`, `400` tok) to **`29.23-29.92 s` (`mean 29.58 s`)** (`0-ULP` standalone parity, `fidelity` `dNLL=+0.000151 PASS`, pre/post-stress `verify_c4_m64` & `verify_ytree_decode` `0.000000 max_dlp`)
  - Lossless `v0.5.1` (`v0.5.0` Wave 6 + unified `ERNIE-5.5-Flash-Preview` served model ID) `TileLang v0.1.16` Packed-FP4 SMEM TMA MoE + L2 Ticket Combine, 37-Layer `HCA SP Full-Heads` & Rank-Local `mHC`/`fc1` Deduplication (`8f3312602`): ports [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) `TileLang v0.1.16` packed-FP4 SMEM TMA `moe_ws_gate_up_fused_2bit` (`384` threads, `BM=96, BN=256, ns=2`, `REG=168, SPILL=0 B`, ERNIE Gated-SiTU + `2bit_narrow` scale decode) and persistent `48`-SM `moe_w2_l2_ticket_2bit` (`REG=127, SPILL=0 B`, `rank_by_expert=True`, eliminating `moe_combine` and `y` = `-852 MiB`/node workspace & `-65.6 GB` DRAM R+W @ 16K), replaces 37-layer HCA `32h + VHA All-to-All` with rank-local `M/2` `64-head` SP Full-Heads (`_hca_bf16_local_64h_kernel` `REG=243, SPILL=0 B` + `_vha_local64_fp8_inv_rope_quant_kernel` `REG=192, SPILL=0 B`, single `~8.25 MiB` `[kv | c128]` front gather = `8.9x` less HCA RoCE, zero VHA/`wo_b` RDMA), fuses `SEND_DBO=false` rank-local inline FP8 into SM121 `mHC` (`53/53` symbols `STACK=0, LOCAL=0`), deduplicates MoE `fc1_latent_proj` + `MXFP8` cast to local `M/2` rows (`196x16B` `v4.u32` 0-SM RDMA behind peer `shared_experts.gate_up_proj`, `-10.89 TFLOP` @ 16K), clamps `discard_dead_l2` to the trailing `24 MiB` L2 window, and unifies the default served model ID to `ERNIE-5.5-Flash-Preview` (opt-in `LEGACY_ERNIE_ALIAS=1` for legacy `"ernie"` callers), lifting unlocked `1M` `sparkDash PrefillBench` to **`4K` `4,148.6` (`med 4,165.9`, `cal 4,796.8`) · `8K` `4,534.6` (`cal 4,897.2`) · `16K` `4,621.4` (`med 4,624.1`, `cal 4,803.2`, `3.404 s`) · `32K` `4,567.6` (`cal 4,654.7`) · `64K` `4,443.2` (`cal 4,484.1`, `14.142 s`) · `128K` `4,060.7 tok/s` (`cal 4,077.6`, `30.943 s`, `-2.74 s` vs Wave 5 / `-3.29 s` vs `v0.4.7`)** and Staggered `C4` (`4x16K`, `400` tok) to **`29.22-30.33 s`** with `0%` decode regression (`structured C=8` `637.0`, `code C=8` `281.1`, `prose C=8` `177.4 tok/s`; `fidelity` `dNLL=-0.000321 PASS`, `verify_c4_m64` & `verify_ytree_decode` `0.000000 max_dlp`)
  - Lossless `v0.5.0` Waves 0-5 Zero-SM DirectMesh, native SM121 (`sm_121a`) zero-spill CUDA suite & HCA Rank-0 VHA DBO (`8f3312602`): fail-closed `VLLM_DISABLE_PYNCCL=1` `sparknet v0.9.4` DirectMesh (`896 MiB` L2-cached UMA slab + `2x80 MiB` `SpAsyncRoceChannel` + single-pass `MAX_NUM_BATCHED_TOKENS=16896` + `SPARKNET_MULTI_CTA=0` 1-kernel decode `oneshot_allreduce` + GB10 `CPU 19/18/9` core isolation), AOT-compiled `csrc/ernie55_sm121_ops.cu` (`53` kernel symbols verified `STACK=0, LOCAL=0` via `csrc/build_ops.py`: MoE router `split_sigmoid_sum` + `topk10_routing`, DSpark MXFP4 Markov greedy pairs, decode/prefill MXFP8 & `1x128 UE8M0` DeepGEMM FP8 casts, RoCE `v4` staging, and 2-kernel `M/2` SP 4-stream `mHC` with inline FP8 DBO / local pack), and adaptive Rank-0 HCA `wo_a[0:s0]` + `smq` overlap behind `seq1` (`_resolve_r0_pre_woa_schedule`, reclaiming Rank-0's `72.08 ms` `seq1` bubble; `tf-compare` `0.000000` across `22,218` tok; see [docs/README.md](docs/README.md))
  - Lossless `v0.4.7` prefill L2 & SP optimization suite ([`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) ports) + CX7 control-plane isolation (`8f3312602`): TP2 SP 2-strided cyclic DSA indexer split (`SPARK_ERNIE_INDEXER_STRIDE_SP=1`, `rank::2` 50%/50% causal balance), SM121 `discard.global.L2` dead MoE prefill buffer eviction to prevent 24 MiB L2 cache pollution and dirty LPDDR5X write-backs (`SPARK_ERNIE_PF_DISCARD_L2=1`, `_MAX_GRID_CTAS=96`, `REG=14`, `0 B` spills), in-place `mhc_fused_post_pre_tilelang` residual update for `num_tokens > 512` (`SPARK_ERNIE_MHC_INPLACE_PREFILL=1`), and automatic `VLLM_HOST_IP` pinning in `scripts/tp2.sh` so inter-node ZMQ RPC queues (`rpc_broadcast_mq`, `worker_response_mq`) stay strictly on the direct 200GbE ConnectX-7 link (`MASTER` / `WORKER_SYNC_IP`) immune to management LAN/Wi-Fi stalls, jointly improving cold prefill across all depths `4K..128K` (`+0.70%..+1.89%`: `4K` `3,730.9`, `8K` `4,032.7`, `16K` `4,079.1`, `64K` `3,951.6`, `128K` `3,670.2 tok/s`, `-241 ms` @ 128K; `quality_gate 10/10 exact`, `KL=0.00000`, 16K teacher-forced NLL `non_finite=0`)
  - Lossless `v0.4.6` 1-Split Dynamic Y-Tree speculative verification & UMA steady-state hardening (`557722c2a`): zero-CPU-sync `C=1` dynamic 1-split Y-Tree (`SPARK_ERNIE_TREE_VERIFY=1`, `SPARK_ERNIE_TREE_MAX_REQS=1`, `SPARK_ERNIE_TREE_ALT_CONT=0`, with automatic linear-chain bypass on structured-output grammar requests and cross-row controls plus stale tree-flag clearing across `C >= 2` / prefill transitions) with `uint16` ancestor `tree_mask` across 37 HCA SWA (`sparse_swa_fwd_kernel`) and 6 DSA Indexer/MLA (`_indexer_decode_metadata_tree_kernel` + `_merge_swa_topk_kernel`) layers, 16B shard-pair `T=0` greedy tree verifier (`_greedy_ytree_verify_kernel`), 3-stage disjoint residual `T>0` TileLang tree verifier (`local_stats_tree_row_shard_kernel` `REG=89` + `verify_tree_shard_kernel` `REG=34` + `resample_tree_row_shard_kernel` `REG=40` + `insert_tree_row_shard_resampled_kernel` `REG=14`, `0 B` spills, `KL=0`), Y-Tree-aware `dead_rows` MoE tail pruning (`is_padding` keeps trunk prefix + alt branch live while skipping dead trunk tail rows across all 43 MoE layers), `(ptr, gid)` 86-segment `ErnieTreeKVCompactor` (`0.000000 max_dlp` across `C=1..4` and 256-block prefix-cache reuse; `T=1.0, top_p=0.95` `C=1` decode `+7.8%` `code` `84.2 -> 90.8 tok/s`, `+6.3%` `prose_ko` `45.6 -> 48.5 tok/s`, `+3.6%` `prose_en` `46.4 -> 48.1 tok/s` with `+10.0..13.9%` acceptance length), plus periodic idle host-heap trimming (`trim_host_heap()` across `APIServer` / `EngineCore` / `WorkerProc`), `128 KiB` `MALLOC_MMAP_THRESHOLD_`, and `GPU_MEM_UTIL=0.89` (`7.4+ GiB` `head` idle UMA headroom)
  - Lossless `v0.4.5` decode & UMA suite (`2d5a07220`): fused 3-layer DSpark context KV front (`ernie_ctx_kv_3layer` over strided grouped KV pools, `REG=47..48`, `0 B` spills, `0.214 -> 0.056 ms`), fused DSpark `join_columns_and_cast_mxfp8` + `expand_anchor_and_mask_bf16` + `pack_pair_flat_bf16` + `add_pair_bf16`, `(2048, 12288)` `block_K=256, ns=4/3` `main_proj` (`-9.2 us`), `mhc_fused_bm_decode` (`block_m=2`, `REG=79`, `0 B` spills, `40.5` vs `64.0 us` cold at `M=40`), fixed `128`-row (`ROW_TILES[-1]`) padded `prompt_logprobs` chunking (`~96 MiB` bounded UMA footprint vs `3.5+ GiB` multi-segment stranding), and `0871`/`0874`/`#1342`/`#1356` wire/spec fixes, achieving **`98.2 / 100.0` SparkIndex** on [SparkModelBench](https://github.com/Enntity/sparkmodelbench) (`TP=2 · 256 GB Class`, `ENABLE_FLASHINDEXER=0` lossless mode)
  - TileLang MXFP4 W4A8 MoE (`prefill_block_M=96`, `num_stages=3`, `swizzle_panel=6`, prefill-only SFU `tanh.approx.f32` SiTU gated to `BLOCK_M >= 64` while keeping decode IEEE exact, cold-DRAM decode tiles, router `block_M=128/th=256`) + HCA 37-layer 12-bit `packed_bf16` + row-banded L2 prefetch (`WO=17-32=10,33-64=0`, `FFN/NEXT=33-64=0`)
  - Fused SM120 TileLang HCA+QNorm/RoPE+VHA prefill (`hca_sm120.py`: contiguous BF16 expand + 2-stage `BI=32` 1-sync with SMEM-coalesced 16B RDMA stores), Layer 42 intermediate-chunk skip & final-chunk 128-row tail trim (`SPARK_ERNIE_L42_TRIM=1`) with request-private DSpark SWA (`prefill_replay_window=128`), DSA `both_full` copy elision, zero-copy VHA recv, symmetric HCA RS overlap, direct `send_slot` DeepGEMM writes, and DSA indexer SP half-split + multi-prefill HCA A2 DBO
  - SM120 threshold-gated FlashIndexer (`flashindexer.py`, `ENABLE_FLASHINDEXER=1`, `SPARK_ERNIE_FLASHINDEXER_MIN_KV_LEN=262144`): in-kernel `8 -> 16` head zero-padding satisfies SM120 DeepGEMM `sm120_fp8_mqa_logits` (`num_heads in {16,32,64}`) for ultra-long prefill (`>= 262,144` KV tokens, `3.32x` faster `mqa_logits`), while keeping `0..262,143` tokens 100% lossless 64-head exact with zero gate GEMM or RDMA overhead
  - `~7.5 GiB`/node GB10 UMA memory reclamation (`7d591647e`): compact FULL CUDA decode graphs (`86 -> 32`, `SPARK_ERNIE_COMPACT_DECODE_GRAPHS=1`), shared PyNCCL comms + direct-RoCE NCCL buffer sizing (`-2.74 GiB` `/dev/zero`), DSpark `lane 1` workspace cap (`692.6 -> 43.7 MB`), decode-sized DSA/SWA/C128A/indexer buffers (`-1.56 GiB` @ 1M), `40 MiB`/slot 0-SM async RoCE channel (`<= 8448` tokens, `80 MiB` above), transient SP prefill scratch buffers, and `64 MiB` FlashInfer workspace, enabling default **`1M (1,048,576)` context** with **`3.445M` KV tokens (`3.29x` @ 1M / `6.57x` @ 524K)**
  - FlashInfer SM120 sparse MLA `num_splits_eff` launch + GB10 6-split wave pinning (`76fa03d16`): patches `sparse_mla_sm120_decode_{dsv4,dsv3_2}` to launch only `num_splits_eff` active split CTAs (eliminating `~568K` dead 89 KiB-SMEM early-exit blocks/step at `1M` `C=8`), pins online-softmax `global_sum` FMA contraction order for bit-exact parity with stock CUDA 13.0 cubins, scales code-pinned `cpb` via `min(num_splits, max(13, ceil(num_splits/6)))` (`13` @ 524K, `22` @ 1M -> `num_splits_eff=6`), and skips redundant cold-boot FlashInfer sparse MLA autotuning
  - Lossless decode verification, proposal-head & RoCE suite (`150bd89cc` / `d84ef2898` / `fb5d12968`): SM120 hardware TMA `MXFP8 x MXFP4` DSpark proposal heads (`mxfp8_mxfp4_vocab_projection`, `0 B` spills) with streaming 8,192-row load-time quantization (`_Mxfp4VocabLinearMethod`: dedicated `draft.lm_head` `208.78 MiB` `1.10–1.14 ms` + L2-resident `markov_w2` `13.05 MiB` `0.41–0.45 ms`/7x, leaving `target.lm_head` untouched), Sun et al. Block Verification (`rejection_sample_method=block`), `inplace_logits`, TP row-sharded control verification (`SPARK_ERNIE_SHARD_CTRL_VERIFY=1`), DSpark L0 `mhc_pre_broadcast` hoisting, 2-bank regime-separated IRLS (`T==0` / `T>0`), `sparknet` 12 KiB single-lane inline 8B tail-tag (`REG=40, SPILL=0 B`), Anthropic `/v1/messages` `\n\n` system-block joining, ERNIE Token-0 empty-think guard (`SPARK_ERNIE_NO_EMPTY_THINK=1`), and `--enable-prompt-tokens-details` cache reporting, lifting `structured C=8` to **`628.4 tok/s`** (`ITL 99.8 ms`), `code C=1/4/8` to **`95.0 / 195.0 / 270.8 tok/s`**, and `prose C=4/8` to **`119.1 / 171.5 tok/s`** (`ITL 85.6 ms`; `+3.58%` mean aggregate across 12 cells, `11/12` wins vs `v0.4.2`)
  - Single-batch overlap & SP Own-Half/Peer-Half 0-SM DBO + mixed-step prefill/decode isolation & interleave (`2048` chunk, `stall=0.5 s`, `steps=3`) + `--prefill-yield short` mid-flight preemption (`18.7x` TTFT)
  - Prefill 1-CTA VHA + MoE 3-way inplace + DSA SP DBO + Decode MXFP8 cast fusion + certified unimodal multimax greedy verify + batch-invariant `M <= 64` verify (`T1`–`T6`) + opt-in `STRICT=1` `M=9..2048` full prefill invariance
  - CopyDrafter (`max_drafts=31`, `min_match=16`, `initial_drafts=8`, `64K` dense + `64`-stride sparse middle scan, `35` compact FULL CUDA graphs, **4-piece concave `C=1` copy verification cost curve**, lifting code-refactor copy edits `+9.4%` to **`242.9 tok/s`** vs `Copy24` `222.0`) + SM120 adaptive verification (concurrency-tiered `tau` + temperature bonus, 2-bank ERNIE 7-step IRLS warm prior) + `TileLangConfidenceHead` + hybrid KV byte packing + streaming chunk-0 `--enable-prompt-tokens-details` cache reporting (OpenAI + Anthropic), `prompt_token_ids` `query_starts` boundary slice fix, and ERNIE MoE router `-inf`/`NaN` gate-score clamp
  - Per-worker `O_DIRECT` NVMe KV cache offloading (`nvme_offload.py`, `128 GiB`/node, `256 MiB` pinned staging reserved in UMA KV budget, `wave_cap=64` streaming, `flock` orphan cleanup, `ARC`, `store_threshold=2`, `min_offload_tokens=8K`) for multi-node TP without page-cache bloat

## Verified TP2 Benchmarks (2× DGX Spark GB10)

### SparkModelBench Protocol 4 + Full-Features Suite (`v0.5.4` / `219b862a`, `2,200 MHz` GPU / `3,000 MHz` CPU House Protocol, `ENABLE_FLASHINDEXER=0` Lossless, `1M` Context)

Measured on standalone public release [`spark-ernie55:v0.5.4`](https://github.com/lastingchild/spark-ernie55/releases/tag/v0.5.4) (`sha256:fe74ad05031bebcc13daaecbeaa26fc5a1ed31a022f354e079064c1afbaf9010`, `DEV_TREE=0 DEV_UNFREEZE=0 ENABLE_FLASHINDEXER=0`, dual-serving `ERNIE-5.5-Flash-Preview` + `ERNIE-5.5-Flash-Preview-weightless`, `KV_CACHE_MAX_BYTES=19.00 GiB`) under Enntity's DGX Spark house protocol (**`2,200 MHz` GPU ceiling** `nvidia-smi -lgc 0,2200` + **`3,000 MHz` Cortex-X925 CPU cap**, `performance` governor) using [`Enntity/sparkmodelbench`](https://github.com/Enntity/sparkmodelbench) (`736e3fdae0b8`, **Protocol 4**, `TP=2 · 256 GB Class`, [session log](docs/sessions/2026-12-24-v054-sparkmodelbench-protocol4-2200mhz.md)):

- **SparkIndex Composite**: **`99.1 / 100.0`** (`99.0653` exact, #1 on `ERNIE-5.5-Flash` and #1 among all `2,200 MHz` GPU-clock-capped runs across 248 leaderboard entries, superseding `v0.5.1` `98.5` [`98.5482`] and uncapped `v0.4.5` `95.9` [`95.9169`]: `quality 24.6/25` · `fidelity 20.0/20` · `c4 19.7/20` · `prefill 14.8/15` [`9.0/9.0` cold] · `decode 11.9/12` · `concurrency 8.0/8`; `badges: {native: false, lossy: null, incomplete: null, unchanged: false}`)
- **Full-Features Capability Verification (`--capabilities ERNIE-5.5-Flash`, `capabilities.json` sealed in `SHA256SUMS`)**: **`5 / 5` probes passed** on the same running server (`text`, `chat`, `tools`, `reasoning`, and native **`1,048,575 + 1 = 1,048,576`-token `1M` context** under exact 64-head `ENABLE_FLASHINDEXER=0` DSA)
- **RigMark Quality (12 agentic tasks, Protocol 4)**: **`12 / 12` (`100%`) passed live** in **`397.3 s`** (`-69.1 s` faster than `v0.5.1`'s `466.4 s`: `4/4` coding incl. `go-worker-pool` `106.9 s` & `go-transfer-ledger` `128.5 s`, `statement-redact` `public + hidden-1 + hidden-2` `True` in `74.3 s`, `3/3` stateful tools, `3/3` evidence incl. Korean/Italian, and `security-boundary`)
- **2-Hop Long-Context Needles (`16K-128K`)**: **`24 / 24` (`100%`)** in **`101.22 s`** (`6/6` at `16K`, `32K`, `64K`, `128K`; `-2.65 s` vs `v0.5.1`, `-11.65 s` vs uncapped `v0.4.5`)
- **Prompt-Logprob Distribution Fidelity (`echo=true, logprobs=1`)**: **`0.94308` nats overall** (`PPL 2.57`, `51,278` tok: `1.36893` short mix, `0.61749` 32K doc, **`0` non-finite**)
- **RigMark Single-Stream Decode (`T=0, effort=low`, `2,200 MHz`, GLP v4 dual-serving active)**: **`90.87` `code`** · **`46.43` `prose`** · **`114.98 tok/s` `structured`** (**`15 / 15` output gates passed**, `11.9 / 12.0`)
- **RigMark Exact-Depth Prefill & Prefix Replay (`ENABLE_FLASHINDEXER=0` exact 64-head DSA, `0` cached tokens verified across all `15/15` cold samples)**:
  - Cold (`9.0 / 9.0` max): `8K` **`4,447.8`** · `32K` **`4,572.7`** (`+2.4%`) · `64K` **`4,379.8`** (`+2.6%`) · `128K` **`3,975.4`** (`+2.7%`) · `256K` **`3,332.0 tok/s`** (`+2.4%` vs `v0.5.1`)
  - Immediate replay: `8K` `30,786.6` (`0.27 s`) · `32K` `119,165.5` (`0.28 s`) · `64K` `224,089.9` (`0.29 s`) · `128K` `358,795.7` (`0.36 s`) · `256K` **`542,000.6 tok/s`** (`0.48 s`)
- **Staggered C4 (`4x16K`, `400` tok, `1 s` stagger)**: **`30.65 s` median wall** (`31.22 / 30.54 / 30.65 s`, `-0.66 s` vs `v0.5.1` / `-2.16 s` vs uncapped `v0.4.5`), **`0.69-0.73 s` max visible gap** (`3.0/3.0`), `100%` complete across all rounds
- **RigMark Concurrency (`C=1, 2, 4, 8` `code`, `256` tok/stream)**: **`67.61` / `98.54` / `147.23` / `219.64 tok/s`** aggregate (`8.0 / 8.0` max; peak `C=8` round **`250.0 tok/s`**, `0.27-0.51 s` stream TTFT)

---

The **sparkDash** full-suite numbers below were measured with `tools/bench_sparkdash_protocol.py` (clean state, clocks unlocked: GPU `3,003 MHz`, CPU big cores `3.9 GHz`, `performance` governor, thermally gated `GPU <= 60°C, CPU <= 70°C`, default `1M` context) using `scripts/tp2.sh` defaults (`--load-format direct --moe-backend tilelang --kv-cache-dtype fp8 --max-model-len 1048576 --max-num-batched-tokens 16896 --max-num-seqs 8 --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enable_adaptive_verification":true,"rejection_sample_method":"block"}'`). `PrefillBench` (`n=3/3/3/3/2/2`) was refreshed on **`v0.5.3` (`8f3312602` / `2026-12-24` Wave 8, `KV_CACHE_MAX_BYTES=19.00 GiB`)**; `DecodeBench` (`maxTokens=2048`, `--min-decode-samples 10` reporting both `avg/med`: `C=1` `n=10`, `C=2` `n=5` / `10` streams, `C=4, 8` `n=3`) was measured on **`758b74bac` (`v0.4.6`, `2026-12-14`; verified `0%` decode regression on `v0.5.3`: `structured` `144.8/247.3/389.3/635.1`, `code` `93.4/127.9/190.9/282.7`, `prose` `47.2/73.1/117.7/169.5 tok/s`)**.

### Prefill Throughput (`sparkDash PrefillBench`, uncalibrated `prompt_tokens / TTFT`, `v0.5.3` Wave 8 / `8f3312602`, `1M` context)

| Context | Prompt Tokens | Avg / Median TTFT | Prefill Throughput (Raw / Calibrated) | Wave 7 (`v0.5.2`) / Wave 6 (`v0.5.1`) Base | Repeats |
| --- | ---: | ---: | ---: | ---: | :---: |
| **4K** | `3,956` | `0.916 / 0.910 s` | **`4,320.8`** (`med 4,348.8`) / **`5,646.8 tok/s`** | `4,280.4` (**`+0.9%`**, `med +1.9%`) / `4,148.6` (**`+4.2%`**) | 3 |
| **8K** | `7,889` | `1.715 / 1.714 s` | **`4,599.8`** (`med 4,603.2`) / **`5,259.0 tok/s`** | `4,595.1` (`+0.1%`, `med >4,600`) / `4,534.6` (**`+1.4%`**) | 3 |
| **16K** | `15,732` | `3.323 / 3.316 s` | **`4,734.1`** (`med 4,744.5`) / **`5,061.6 tok/s`** | `4,695.8` (**`+0.8%`**, `-27 ms`) / `4,621.4` (**`+2.4%`**, `-81 ms`) | 3 |
| **32K** | `31,441` | `6.654 / 6.660 s` | **`4,725.3`** (`med 4,721.2`) / **`4,883.1 tok/s`** | `4,649.4` (**`+1.6%`**, `-108 ms`) / `4,567.6` (**`+3.5%`**, `-230 ms`) | 3 |
| **64K** | `62,836` | `13.710 / 13.710 s` | **`4,583.3`** / **`4,656.3 tok/s`** | `4,518.9` (**`+1.4%`**, `-195 ms`) / `4,443.2` (**`+3.2%`**, `-432 ms`) | 2 |
| **128K** | `125,649` | `29.996 / 29.996 s` | **`4,188.9`** / **`4,219.1 tok/s`** | `4,127.2` (**`+1.5%`**, `-448 ms`) / `4,060.7` (**`+3.2%`**, `-947 ms`) | 2 |

### Decode Throughput (`sparkDash DecodeBench`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `C=1/2 n=10/5 avg · C=4/8 n=3`, DSpark `k=7` + `C=1` Y-Tree, `758b74bac` / `v0.4.6`, `1M` context)

| Prompt Type | `C=1` | `C=2` (per-stream / agg) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) · ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`149.4 tok/s`** | `128.4` / **`255.3 tok/s`** | `97.1` / **`385.1 tok/s`** | `76.8` / **`615.2 tok/s`** (`med 641.2`, `8/8`) | `171.8 / 178.8 ms` · `53.0 / 58.0 ms` |
| **`code`** | **`93.5 tok/s`** | `71.4` / **`132.2 tok/s`** | `50.7` / **`194.6 tok/s`** | `38.0` / **`283.2 tok/s`** (`med 284.2`, `8/8`) | `182.3 / 187.8 ms` · `58.0 / 65.0 ms` |
| **`prose`** | **`47.1 tok/s`** | `40.2` / **`75.6 tok/s`** | `31.8` / **`115.6 tok/s`** | `24.8` / **`175.5 tok/s`** (`med 172.8`, `8/8`) | `178.9 / 182.7 ms` · `48.0 / 56.0 ms` |

> *ITL = inter-chunk SSE verify-step latency under DSpark speculative decoding (`k=7`, `SPARK_ERNIE_TREE_VERIFY=1` at `C=1`). Under `T=1.0, top_p=0.95` with `--min-decode-samples 10` on `758b74bac` (`v0.4.6`), `C=1` (`n=10` `avg/med`: `structured` `149.4 / 149.4` `sd=0.5`, `code` `93.5 / 94.1` `sd=4.5`, `prose` `47.1 / 47.3 tok/s` `sd=1.9`, lifting all three `C=1` cells over `v0.4.4` `145.5 / 92.5 / 45.2`) and `C=2` (`n=5`, `10` streams `agg avg/med`: `structured` `255.3 / 257.9`, `code` `132.2 / 130.7`, `prose` `75.6 / 75.4 tok/s`) are reported alongside `C=4/8` (`n=3`, `12/24` streams: `code C=8` `283.2` / `med 284.2`, `structured C=8` `615.2` / `med 641.2`, `prose C=8` `175.5 tok/s`). Full `v0.4.6` qualification is recorded in [docs/sessions/2026-12-14-v046-lossless-ytree-verify.md](docs/sessions/2026-12-14-v046-lossless-ytree-verify.md).*

### Memory & Integrity Verification

| Metric | Result |
| --- | --- |
| KV Cache Pool (`1M` default, `v0.5.3` Wave 8, `KV_CACHE_MAX_BYTES=19.00 GiB`) | **`1,851,068` guaranteed concurrent-prefill tokens (`~3.08M` steady decode/cache tokens)** (`19.00 GiB`, `1.77x` @ `1,048,576` / `3.53x` @ `524,288` with `896 MiB` DirectMesh + `MAX_NUM_BATCHED_TOKENS=16896` + `HCA_SP_FULL_HEADS=1`, downward coexistence clamp `ERNIE_NON_KV_RSS_GIB=87.0` + `MIN_STEADY_HEADROOM_GIB=7.2` + `1.50 GiB` cold-JIT margin + `256`-token alignment-boundary superblock prefix-cache hashing (`-60.3%..90.0%` hash entries); **`head` steady `7.27 GiB` (`free_memory=7.58 GiB`)**, **`worker` steady `8.59 GiB`**, `0 B` swap growth, `memguard=active`; `21.00 GiB` when `HCA_SP_FULL_HEADS=0`) |
| Y-Tree & Batch Invariance (`M <= 64`, `v0.5.3` post-stress) | `verify_ytree_decode` (`Gates 1-3` + `256`-block superblock prefix-cache reuse) & post-stress `verify_c4_m64` (`T1`-`T6` after `800K+` concurrent/odd-SP/preempted tokens): **`0.000000` `max_dlp`** across `C=1..4` and `seq > 512`; `T=1.0, top_p=0.95` 64-seed homogeneity `p=0.8332`, sequence NLL `z=0.28` (`loops=0`, `0 B` cubin spills, `0` post-readiness JIT warnings) |
| 3-Stage `quality_gate` (`v0.5.3` @ `1M`) | `tf-compare`: **`0.000000` MAE** (`0 / 22,218` argmax flips); `fidelity` (`51,278` tok): **`overall=0.943013`** (`dNLL=-0.000185 PASS`, `0` non-finite); `collect` (`256` tok): `exact=10/10`, `KL(p50/p95/max)=0.00000` (`76/76` SM121 symbols `STACK=0, LOCAL=0`, `0 B` spills across all cubins) |
| CopyDrafter `max_drafts=31` + Wire Bugfixes (`48e146bc1`) | `copy-edit C=1`: **`242.9 tok/s`** (`+9.4%` vs `Copy24` `222.0`); `/v1/chat/completions` & `/v1/messages` chunk-0 `prompt_tokens_details` + `/v1/completions echo=True` (`#1362`) `PASS`; `prompt_token_ids` boundary offsets (`#1338`) `1.00x PASS` |
| Threshold-Gated FlashIndexer & Mid-Flight Short Yield (`v0.5.0`, `1M`) | `< 262,144` (`<= 260,052` tok): `0` activations, 100% lossless (`10/10 exact`); `>= 262,144` (`284,925` tok): both TP ranks activate cleanly (**`3,292.4 tok/s`**, `+12.4%`, `285K` needle `PASS`). Mid-flight short requests injected during a running `285K` prefill preempt cleanly (40-tok chat `7.91 s`, 1.5K needle `7.91 s`, `PASS`) |
| NVMe KV Offload (`O_DIRECT`, `128 GiB`/node, `ARC`, `16K` min, `bc9b3c35b` baseline) | 4K (`<16K`): `0 B` written; 64K (`65,462` tok) after GPU cache reset: **`0.497 s` TTFT (`131,671 tok/s`, `48.5×` vs cold)**, 7-digit needle **`ok=True`** |
| Upstream OpenRouter `T=0` Parity (`baidu/ernie-5.5-flash-preview`, `bc9b3c35b` baseline) | **7/10 prompts** match upstream character-for-character from token 0 (`30–669` consecutive chars: `code_3` `669`, `en_short_2` `236`, `code_1` `167`, `ko_short_2` `70`, `en_short_1` `56`, `ko_long_2` `55`, `ko_long_1` `30`); the other 3 (`ko_short_1`, `en_long_1`, `code_2`) are bimodal token-0 splits between `'The'`/`'We'` (`98.8–99.9%` combined mass) where OpenRouter itself flips between `'The'` and `'We'` across identical `T=0` calls |
| Long-Context Needles & `sanity.py` (`bc9b3c35b` baseline) | `16K / 64K / 128K` needles `3/3 PASS`; `bond` (`77.3 tok/s`), `vat_rate`, `depreciation`, `korean`, `arith` PASS (all outputs accurate) |

### Serving, CopyDrafter & NVMe Offload Upgrades (`90cfef373`)

Measured on `90cfef373` (`overlay/VLLM_REV=90cfef373`, `2026-11-30`, clocks unlocked `3,003 MHz` / `performance` governor, thermal-gated):

| Workload | Result (`90cfef373`) | Notes |
| --- | --- | --- |
| Multi-Prefill (`bench_concurrency_stress.py`, `v0.5.3`) | `1x8K` **`4,458.5`** · `2x8K` **`4,374.3`** · `4x4K` **`4,160.3`** · `3x5,123` odd SP **`4,141.6 tok/s`** (`17/17` needles) | Windowed `group_sb=2` MoE `W2` + mid-`W2` RDMA doorbell + HCA L2 strips + `24 KiB` `mHC` `PDL`, `2x4K T=0` parity `PASS` |
| CopyDrafter (`bench_copy_drafter.py`, `T=0`, `150bd89cc`, `1M`) | `code_edit_4k` **`154.9`** (`71.7 ms`), `code_edit_16k` **`149.3`** (`72.8 ms`), `rag_quote_48k` **`133.1`**, `rag_quote_96k` **`125.3`**, `json_echo_4k` **`161.2 tok/s`** | `max_drafts=24`, `min_match=16`, `64K` dense + `64`-stride sparse middle scan + `num_splits_eff` (`cpb=22`) |
| Mixed Decode + Long Prefill (`bench_concurrency_stress.py`, `v0.5.3`, `1M`) | `C2+32K` ITL `p50`/`p95` **`587.9 / 637.9 ms`** (`56.0 dec`); `C4+64K` **`618.0 / 665.0 ms`** (`74.9 dec`, `2/2` needles `PASS`); Staggered `C4` (`4x16K`, `400` tok, `1s`) **`28.61–29.81 s`** (`mean 29.21 s`, `0.69 s` gap) | `MAX_NUM_SCHEDULED_TOKENS=2048`, `--prefill-yield short` + Wave 8 Windowed MoE `W2` RS & `24 KiB` `mHC` `PDL` |
| Heterogeneous Concurrency Stress (`bench_concurrency_stress.py`, `fc53ae0`) | `4×25K` needles **`4,232.5 tok/s`** (`+18.3%`, `4/4 PASS`), `2×100K` needles **`4,074.6 tok/s`** (`+14.0%`, `2/2 PASS`), 8-seq mixed chaos (`56K+28K+8K+4K` + 2 short QA + code + `thinking=true`: **`34.11 s` wall**, QA TTFT `0.15–0.49 s`, ITL max **`719.0 ms`**), `285K` (`>=262K` FI) + mid-flight preemption (**`3,292.4 tok/s`**, chat/1.5K yield `7.91 s`, `PASS`) | Verified `0` OOM / `0` errors / `0.000000 max_dlp` post-stress `verify_c4_m64`; `head` stress min `4.35 GiB -> 6.76 GiB` (`worker` `5.84 -> 8.08 GiB`) |
| NVMe Offload Reload & 4-Session Interleave | `STRICT=1` reload `8K / 16K / 32K`: **`0.121 / 0.129 / 0.170 s` (`12.5x–45.3x` speedup, `0.000000 max_dlp`)**; 4-session wall **`41.51 s` (`-42.6%`)**, **`99.17%` Turn-3 ext hit** | `store_threshold=2`, `min_offload_tokens=8192`, `wave_cap=64` (`8.76 GB/s` @ `64K`), `flock` orphan cleanup |
| Concurrency Sweep (`C=1..8`, 3-run mean) & `STRICT=1` Invariance | `C=1 / 2 / 4 / 8`: **`58.9 / 90.8 / 141.1 / 210.1 tok/s`**; `STRICT=1` `Sweep A1 (24/24 M=9..2048)` / `B-prose (4/4)` / `C-prose (6/6)`: **`0.000000 max_dlp`** | `C=1..4` verify exactness (`verify_c4_m64`: `0.000000 max_dlp`), `quality_gate pt<=64` `7/7` exact (`dPPL=-0.15%`) |

## Quickstart

### Prerequisites (both DGX Spark nodes)

- **UEFI Display Reserved Memory = `0.5 GB` (required for default `--gpu-memory-utilization 0.89`)**:
  - ERNIE 5.5 Flash TP2 loads `77.6 GiB` of weights per node alongside FP8 KV cache, `32` compact FULL CUDA graphs, and optional NVMe offload staging on GB10's shared UMA pool. The stock `4 GB` display carveout reduces OS-visible RAM by `3.5 GiB` and leaves insufficient headroom for `MEMGUARD_STARTUP_GIB=4`.
  - Enter UEFI setup (`sudo systemctl reboot --firmware-setup` with HDMI/KVM attached) and set **Advanced -> Advanced Menu -> Platform Configuration -> Display Reserved Memory** to **`0.5 GB`** on both nodes.
  - Verify after reboot:
    ```bash
    grep '^MemTotal:' /proc/meminfo
    # Expected with 0.5 GB carveout: ~129,168,xxx kB (~123.2 GiB)
    ```
  - If you cannot change the UEFI carveout (stock `~119.5 GiB` `MemTotal`), lower `GPU_MEM_UTIL` to `0.85`-`0.86` when launching `scripts/tp2.sh`.
- **Headless UMA host tuning (recommended via [`scripts/host-prep.sh`](scripts/host-prep.sh))**:
  - Disables OS GUI (`multi-user.target` / stops `display-manager`, reclaiming `~0.6 GiB`), disables desktop background daemons (`dgx-dashboard`, `snapd`, `cups`, `fwupd-refresh.timer`; avoids `~850 MiB` `dgx-dashboard` update spikes), and sets `vm.watermark_boost_factor=0` (prevents up to `0.87 GiB` `MemAvailable` under-reporting that causes false-positive `memguard` kills).
  - Audit or apply on both nodes (reversible via `revert`):
    ```bash
    ssh spark-head 'bash -s check' < scripts/host-prep.sh
    ssh spark-head 'sudo bash -s apply' < scripts/host-prep.sh
    ssh spark-worker 'sudo bash -s apply' < scripts/host-prep.sh
    ```
- **Direct ConnectX-7 RoCE link** configured between the two nodes (and `kho=off` kernel boot parameter on DGX OS kernel `7.0+` via `nvidia-spark-grub-kho`).

#### Verified Host Environment (Both Nodes Identical)

| Component | Verified Version / Setting |
| --- | --- |
| **OS / DGX OS** | Ubuntu `24.04.5 LTS` / DGX OS `7.6.0` |
| **Linux Kernel** | `7.0.0-1025-nvidia` (`kho=off`, `CmaTotal=0 kB`, `vm.watermark_boost_factor=0`) |
| **Host Services** | `multi-user.target` (GUI disabled), `dgx-dashboard` / `snapd` / `cups` disabled (`scripts/host-prep.sh`) |
| **UEFI / BIOS** | AMI `5.36_0ACUM028` (`2026-09-04`), Display Reserved Memory = `0.5 GB` (`MemTotal 123.18 GiB`) |
| **System Firmware (`fwupdmgr`)** | UEFI `0x02009e0f` / `0x00000519`, Embedded Controller `0x03000d07` |
| **NVIDIA Host Driver** | `580.178.04` (Driver CUDA `13.0`; container toolchain CUDA `13.5.37` SBSA) |
| **ConnectX-7 NIC Firmware** | `28.45.4028` (`mlx5_core`, composite `28.50.1002`) |
| **Container Runtime** | Docker `29.6.2` + NVIDIA Container Toolkit `1.20.2` |

### 1. Download the model checkpoint (both nodes)

Download `baidu/ERNIE-5.5-Flash-Preview` (~155 GiB) to the same path on both DGX Spark nodes (e.g. `$HOME/models/ERNIE-5.5-Flash-Preview`):

```bash
huggingface-cli download baidu/ERNIE-5.5-Flash-Preview \
  --local-dir "$HOME/models/ERNIE-5.5-Flash-Preview"
```

### 2. Build the standalone image

Directly on a DGX Spark node:

```bash
DOCKER_BUILDKIT=1 docker build -t spark-ernie55:8f3312602 --build-arg VLLM_REV=8f3312602 .
```

Or from an orchestrator host (builds on `HEAD` and streams to `WORKER`):

```bash
cp .env.local.example .env.local   # fill in your SSH hosts, CX7 IP, and model path
./scripts/build.sh spark-head --sync-to spark-worker
```

> **Tip**: Because `COPY overlay/vllm/` is placed near the end of the `runtime` stage, rebuilding after Python-only changes reuses all C++/CUDA builder layers and completes in seconds.

### 3. Reboot both nodes (recommended before serving)

Building and streaming a ~27 GiB Docker image leaves fragmented UMA pages, BuildKit/Docker daemon RSS, and swap usage behind. Reboot both nodes once after `host-prep.sh apply` and `build.sh` so both nodes boot cleanly into `multi-user.target` with `0 B` swap and unfragmented physical memory before launching with the default `MAX_MODEL_LEN=1048576` and `GPU_MEM_UTIL=0.89`:

```bash
ssh spark-head 'sudo systemctl reboot' && ssh spark-worker 'sudo systemctl reboot'
```

### 4. Serve ERNIE 5.5 at TP2

```bash
./scripts/tp2.sh up spark-ernie55:8f3312602
./scripts/tp2.sh status
./scripts/tp2.sh logs head
```

**With NVMe KV Cache Offloading (recommended for long-context reuse):**

```bash
# Create local NVMe directory on both nodes first: mkdir -p /var/tmp/ernie-kv-offload
KV_OFFLOAD_DIR=/var/tmp/ernie-kv-offload ./scripts/tp2.sh up spark-ernie55:8f3312602
```

Default serving knobs in `scripts/tp2.sh`: `SERVED_MODEL_NAME=ERNIE-5.5-Flash-Preview` (set `LEGACY_ERNIE_ALIAS=1` to optionally also accept the legacy `"ernie"` model ID), `MAX_MODEL_LEN=1048576` (`1M`), `GPU_MEM_UTIL=0.89` (`KV_CACHE_MAX_BYTES=18.00 GiB`), `ENABLE_FLASHINDEXER=1` with `FLASHINDEXER_MIN_KV_LEN=262144` (lossless exact 64-head indexing below `262,144` KV tokens; SM120 8->16 zero-padded FlashIndexer at `>= 262,144` tokens). Set `ENABLE_FLASHINDEXER=0` to disable FlashIndexer entirely, or `MAX_MODEL_LEN=524288` for a `524K` cap.

Defaults when `KV_OFFLOAD_DIR` is set: `128 GiB` NVMe pool per node (`KV_OFFLOAD_NVME_BYTES`), `256 MiB` CUDA-pinned 4 KiB-aligned staging buffer (`KV_OFFLOAD_STAGING_BYTES`, `789` slots, auto-reserved from the UMA KV budget), `wave_cap=64` async streaming, `O_DIRECT` I/O (zero page-cache bloat), `flock`-guarded stale pool cleanup on startup, `ARC` eviction (`KV_OFFLOAD_POLICY=arc`), `store_threshold=2` (`KV_OFFLOAD_STORE_THRESHOLD`), and `min_offload_tokens=8192` (`KV_OFFLOAD_MIN_TOKENS`). Startup memguard defaults to `4 GiB` (`MEMGUARD_STARTUP_GIB=4`) and steady memguard to `3 GiB`.

To disable speculative decoding, run `NO_SPEC=1 ./scripts/tp2.sh up`.

**With Weightless GLP (`spec_version = 1..4`) Dual-Model Steering:**

```bash
# Copy glp/*.gguf to the same host path on both nodes first (e.g. $HOME/models/)
WEIGHTLESS_STEER_PATH=$HOME/models/glp.ernie55-flash-en-zh-ko-GLP-v4-relu-fold-27-L11-37-a0.75.gguf \
WEIGHTLESS_STEER_MODEL=ERNIE-5.5-Flash-Preview-weightless \
./scripts/tp2.sh up spark-ernie55:8f3312602
```

When `WEIGHTLESS_STEER_PATH` is set (on the CLI or in `.env.local`), `scripts/tp2.sh` mounts the GGUF read-only into both TP2 containers and exposes `ERNIE-5.5-Flash-Preview-weightless` alongside `0-ULP` bit-identical stock `ERNIE-5.5-Flash-Preview` with isolated KV prefix-cache salts (`WEIGHTLESS_STEER_ALPHA` optionally overrides `glp.alpha_default`).

> **Container privileges**: `scripts/tp2.sh` runs containers with `--network=host`, `--ipc=host`, `--cap-add=IPC_LOCK`, `--ulimit=memlock=-1:-1`, and `/dev/infiniband` passthrough — required for direct ConnectX-7 RoCE/RDMA (`ibverbs` pinned memory registration), NCCL/sparknet collectives, and shared-memory IPC on GB10.

### 5. Verify & Benchmark

```bash
python3 tools/bench_sparkdash_protocol.py --url http://<api-host>:8100 --mode all --cool-nodes spark-head,spark-worker
python3 tools/bench_ernie.py --url http://<api-host>:8100 --cool-nodes spark-head,spark-worker
python3 tools/quality_gate.py collect --url http://<api-host>:8100 --max-tokens 256 --cool-nodes spark-head,spark-worker --out run.json
```

## Repository Layout

```text
spark-ernie55/
├── Dockerfile              # Multi-stage standalone build from public vllm/vllm-openai
├── LICENSE                 # MIT + NO CLAUDE License (MITNC-1.0)
├── LICENSE-MITNC-1.0       # MIT + NO CLAUDE License (MITNC-1.0)
├── LICENSE-APACHE-2.0      # Apache-2.0 (upstream / third-party code)
├── NOTICE                  # Upstream attributions & licensing scope
├── csrc/                   # Native SM121 (sm_121a) C++/CUDA custom ops (ernie55_sm121_ops.cu, 0 spills)
├── glp/                    # Validated GLP v4 projective steering GGUF vectors (~446 KB each)
├── requirements/           # Hash-locked CUDA 13.5 SBSA debs & CuTe DSL 4.7.1 wheels
├── patches/                # Minimal patch series for nccl, tilelang, tile_kernels, sparknet, flashinfer
├── overlay/                # vLLM Python overlay (371 files; see docs/overlay.md for upstream diff breakdown)
├── scripts/                # host-prep.sh, build.sh, tp2.sh, dev-sync.sh, sync-overlay.sh, sync-plugin.sh
└── tools/                  # Benchmarks, quality gate, refdump, op/trace profilers, kernel checks
```

## Development Workflow

Keep a local `vllm-ernie` git checkout for editing Python code:

1. Iterate live without rebuilding the image:
   ```bash
   ./scripts/dev-sync.sh
   DEV_TREE=1 ./scripts/tp2.sh up
   ```
2. Export clean commits back into `overlay/` and rebuild:
   ```bash
   ./scripts/sync-overlay.sh ~/repos/vllm-ernie
   ./scripts/build.sh --sync-to <worker>
   ```

## License & Attribution

This repository uses a mixed licensing structure to respect upstream licenses:

- **First-party code, SM121 kernels, scripts, tools, and documentation** (marked with `SPDX-License-Identifier: LicenseRef-MITNC-1.0`) are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-MITNC-1.0), a source-available license that grants MIT-style permissions to everyone except Anthropic, PBC and its affiliates/models. Using the Claude Code CLI solely as a local harness with non-Anthropic third-party or self-hosted models (without sending the code to Anthropic APIs/servers) is explicitly permitted.
- **Third-party / upstream code, packaging recipes, and patches** (`spark-ds41f`-derived `Dockerfile`/`requirements/`, `ds41-fast` prefill L2 discard / cyclic SP indexer adaptations, `overlay/vllm/` upstream base, `patches/nccl/`, `patches/sparknet*`, `patches/tilelang/`, `patches/tile_kernels/`, and upstream diff context) remain under their original licenses ([Apache License 2.0](LICENSE-APACHE-2.0), MIT, BSD-3-Clause).

See [NOTICE](NOTICE) for full upstream attributions (`christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `knapcio/ds41-fast`, `local-inference-lab/vllm`, `vllm-project/vllm`, `baidu/ERNIE-5.5-Flash-Preview`, `tile-ai/tilelang`, `deepseek-ai/TileKernels`, `NVIDIA/nccl`, `NVIDIA/cutlass`, `flashinfer-ai/flashinfer`) and licensing scope details.
