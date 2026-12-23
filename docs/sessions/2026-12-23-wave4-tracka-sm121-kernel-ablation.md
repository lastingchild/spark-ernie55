# Wave 4 Track A: Native SM121 Zero-Spill Kernel Implementation & Hardware Ablation (2026-12-23 KST)

## 1. Scope & Summary Verdict

Implemented the full Wave 4 Track A native `sm_121a` (`2x DGX Spark GB10`, `TP=2`) zero-spill specification (`Ops 18..21` in `csrc/ernie55_sm121_ops.cu`, `51` total kernel symbols audited by `csrc/build_ops.py` with `max_reg=253, STACK=0, LOCAL=0`) plus the race-free 2-slice `hd256` DSA VHA RDMA overlap (`SPARK_ERNIE_DSA_VHA_2SLICE` in `attention.py`), and measured every candidate standalone with unlocked clocks (`3,003 MHz`, clean read-only `64 MiB` L2 eviction) and end-to-end on live TP=2 (`4K..64K` thermally gated `<= 62C GPU / <= 72C CPU`, `quality_gate.py fidelity`, `verify_c4_m64.py`, `verify_ytree_decode.py check`).

| Component | SM121 Resource Audit | Numerical Parity | Standalone Cold-L2 (`3,003 MHz`) | Live TP=2 Impact & Verdict |
|---|---|---|---|---|
| **Op 18 (`vha_tp2_fp8_inv_rope_quant_noz`)** | `REG=136, SHARED=27,520 B, STACK=0, LOCAL=0` | **`0-ULP` exact** (`0 / 129,646,592` FP8 diffs, `0 / 253,312` scale diffs, `tail_zero=True`) | Triton `2.045 ms` (`223.4 GB/s`) vs CUDA `2.087 ms` (`218.9 GB/s`, `0.980x`) | **Opt-in (`DEFAULT=0`)**: Stock Triton `bd=0,1` (`256`-col register `U, V`) already saturates GB10 mixed DRAM + sysmem ceiling |
| **Op 19 (`sigmoid_mul_fp8_quant_deepgemm`)** | `REG=46, SHARED=1,056 B, STACK=0, LOCAL=0` | **`0-ULP` exact** (`0 / 32,411,648` FP8 diffs, `0 / 63,304` scale diffs on 2D & 3D) | 2D: Triton `701.2 us` vs CUDA `698.1 us` (`232.5 GB/s`, `1.004x`); 3D: `701.1` vs `704.2 us` (`0.996x`) | **Opt-in (`DEFAULT=0`)**: Both hit ~`232 GB/s` practical read+write LPDDR5X ceiling (`< 0.03 ms` delta across 10 2D calls); removed `__stcs` so output stays L2-resident for consumer GEMMs |
| **Op 20 (`sp_unpack_peer_fp8_dbo`)** | `REG=56, SHARED=5,376 B, STACK=0, LOCAL=0` | **`0-ULP` exact** (`q_diffs=0, s_diffs=0, e_diffs=0` for `has_extra=False/True`) | `extra=False`: Triton `274.5 us` vs CUDA `274.0 us` (`238.5 GB/s`, `1.002x`); `extra=True`: `579.2` vs `576.6 us` (`1.004x`) | **Opt-in (`DEFAULT=0`)**: In live TP=2, `__stcs` streaming stores evicted `q_peer` (`15.8..31.6 MiB`) from `24 MiB` L2 immediately before DeepGEMM consumed it (`16K` `4,174.4 -> 4,143.0 tok/s`, `+28 ms`); fixed stores to retain L2 |
| **Op 21 (`dsa_sparse_mla_extend_bf16`)** | `Mode 3`: `REG=253, DYN_SMEM=100,232 B, STACK=0, LOCAL=0` | Lossless BF16 Tensor Core MMA (`max_abs=0.000000` on 16-row edge test; `16K` `mean_abs=0.000000, cos=1.00000000`) | Stock TileLang **`50.72 ms`** (`16K`) / **`18.15 ms`** (`64K`) vs CUDA `Mode 3` `57.18..57.49 ms` (`0.883x`) / `18.40 ms` (`0.986x`); Zero-Spill TileLang (`Q_rope` in SMEM) `57.30 ms` / `18.87 ms` | **Opt-in (`DEFAULT=0`)**: `ptxas -v` proved Stock TileLang uses `95,232 B <= 96 KiB` SMEM with 100% of `Q_nope + Q_rope + acc_o` in `255` regs and only `24 B` (`6` scalar regs) of L1-cached stack frame |
| **Race-Free 2-Slice `hd256` DSA VHA (`SPARK_ERNIE_DSA_VHA_2SLICE`)** | Python + existing `hd256` VHA kernels (eager `q_s0` & `q_s1` materialization before `wo_b` RS) | **`fidelity` PASS**: `short dNLL=+0.000312`, `32K +0.000204`, **`overall +0.000252 <= +0.000500` (`non_finite=0`)** (eliminates `_DSA_SPLIT_VHA` `+0.0752` 2-slot RDMA race) | N/A (2-node DirectMesh RoCE overlap path) | **Opt-in (`DEFAULT=0`)**: Live `8K` tied (`4,054.6` vs `4,051.9 tok/s`), `16K` `4,156.0` vs `4,174.4` (`+16 ms`), `32K` `4,136.3` vs `4,158.7` (`+41 ms`), `64K` `3,999.2` vs `4,042.6` (`+170 ms`) |

---

## 2. Key Architectural & Hardware Findings on SM121 (`GB10`)

### 2.1 Why Stock TileLang `_dsa_extend_kernel` (`50.72 ms` @ 16K, `18.15 ms` @ 64K) Beats All `STACK=0` Reallocations
- **Direct `ptxas -v` Audit (`sm_121a`, CUDA 13.5 `--use_fast_math`)**:
  - Contrary to the Track A hypothesis that Stock TileLang suffered massive `Q_nope`/`acc_o` register spilling, `nvcc -Xptxas=-v` on Stock TileLang's generated `main_kernel` reports:
    `Used 255 registers, 24 bytes stack frame, 32 bytes spill stores, 52 bytes spill loads` (`95,232 B` dynamic SMEM).
  - Under `T.GemmWarpPolicy.FullRow` (`8` warps = `2` head-warps x `4` col/key-warps), each thread holds `128` regs (`Q_nope`), `16` regs (`Q_rope`), and `64` regs (`acc_o`) (`208` persistent regs total), spilling only `6` scalar loop temporaries (`24 B/thread` = `6 KiB/SM`), which remain 100% resident in GB10's remaining `32 KiB` L1 cache.
- **4-Architecture Native SM121 Zero-Spill Progression (`STACK=0, LOCAL=0` on all 4)**:
  1. **2-CTA/SM Streaming `Q` (`48.6 KiB` SMEM, `__ldg` `Q`, `REG=128`)**: `118.78 ms` (`0.43x`). Two CTAs occupy `97.3 KiB` of SM121's `128 KiB` unified L1/SMEM SRAM, leaving `30.7 KiB` L1 for `2 x 36 KiB = 72 KiB` of `Q` (`100%` cyclic L1 eviction + L2 thrashing).
  2. **2-CTA/SM 4-Way K-Split (`Mode 2`, `49,040 B` SMEM, `5/9 Q` in regs + `4/9 Q` in L1, `REG=128`)**: `94.21 ms` (`0.54x`). Cross-warp `smAux` reduction barriers every 8 keys outweigh 2-CTA occupancy.
  3. **1-CTA/SM `smQ` Full-32 (`Mode 1`, `98,056 B` SMEM, `REG=190`)**: `71.81 ms` (`0.71x`). Streaming `Q` from SMEM adds `36` `ldmatrix.x4` loads per 32 keys.
  4. **1-CTA/SM `BI=64` Hybrid Register-`Q` (`Mode 3`, `28/36 Q` in `112` regs + `8/36 Q` in `8 KiB` `smQ_tail`, `@p cp.async` `(e * 1599) >> 16`, `ldmatrix.x4.trans` `PV`, `.ftz.f32` dequant/rescale, `REG=253, STACK=0, LOCAL=0`)**: **`57.18..57.49 ms` @ 16K (`0.883x`), `18.40 ms` @ 64K (`0.986x`)**.
  5. **Zero-Spill TileLang Control (`Q_rope` moved to `4 KiB` `alloc_shared` + `(e * 1599) >> 16`, `99,328 B` SMEM)**: **`57.30 ms` @ 16K (`0.887x`), `18.87 ms` @ 64K (`0.962x`)**.
- **Conclusion**: Crossing the `96 KiB` (`98,304 B`) SM121 SMEM carveout boundary and adding `ldmatrix.x4` SMEM traffic for `Q` costs `+6.5 ms` at 16K in both TileLang and native CUDA, exceeding the cost of `6` L1-cached scalar spill registers in Stock TileLang.

### 2.2 `__stcs` L2 Streaming Store Hazard on Intermediate Consumer Buffers (`Ops 19 & 20`)
- Standalone cold-L2 microbenchmarks (`64 MiB` read-only flush, no consumer kernel) favored `__stcs` (`st.global.cs`) by `+0.5..2.6 us` (`238.5..240.4 GB/s`) because avoiding L2 write-allocate saved cache tag pressure when outputs were never read back.
- In live TP=2 prefill, `sp_unpack_peer_fp8_dbo` (`q_peer`, `15.8 MiB` @ 8K / `31.6 MiB` @ 16K) and `sigmoid_mul_fp8_quant_deepgemm` (`out`) are **immediately consumed by the next DeepGEMM launch** on the same stream. Marking those writes `__stcs` forced `q_peer` out of GB10's `24 MiB` L2 cache and cost `+10 ms` @ 8K and `+28 ms` @ 16K (`4,174.4 -> 4,143.0 tok/s`). Replaced `__stcs` on `Op 19` and `Op 20` outputs with standard L2-retaining stores and defaulted both flags to `"0"`.

### 2.3 Race-Free `_DSA_VHA_2SLICE` vs 1-Shot DSA VHA
- DirectMesh `SpAsyncRoceChannel` uses a **2-slot** ring buffer. When `seq_v0` uses slot A and `seq_v1` uses slot B, `peer_first_fp8_linear_rs_dbo`'s `begin_op` wraps back to slot A; deferring slice-0 VHA quantization into `mine_prep_fn` (as `_DSA_SPLIT_VHA` did) caused peer `wo_b` RDMA to overwrite slot A mid-kernel (`short dNLL=+0.0752`).
- Materializing both `(q_s0, s_s0)` (behind `seq_v1` wire) and `(q_s1, s_s1)` eagerly before `peer_first_fp8_linear_rs_dbo` completely eliminated the race (`fidelity` `overall dNLL=+0.000252`, `PASS`).
- However, on ERNIE 5.5's `5` active prefill DSA layers (`v_head_dim=256`), 1-shot VHA (`31.9 MiB` @ 16K = `0.78 ms` wire time) is already 100% hidden behind `_compute_dsa_gate()` (`1.18 ms`) while preserving `_prep_dsa_mine()` overlap behind `wo_b` Peer-First RS. Splitting into 2 slices forfeits `_prep_dsa_mine()` overlap and adds `2x` launches/doorbells (`+16 ms` @ 16K, `+41 ms` @ 32K, `+170 ms` @ 64K), so `SPARK_ERNIE_DSA_VHA_2SLICE` remains `"0"` by default.

---

## 3. Live Unlocked Verification Summary (`:8199`, `3,003 MHz`, `PROFILE=lossless`)

- **`verify_c4_m64.py`**: `Checks 1..4 (C=1..4, seq > 128)` `OVERALL_M64_C4_PASS=True`, **`worst_max_dlp=0.000000`**.
- **`verify_ytree_decode.py check`**: `Gates 1a/1b/2a/2b/3 (len=300, 256-block prefix reuse)` `OVERALL_YTREE_CHECK_PASS=True`, **`worst_max_dlp=0.000000`**.
- **`quality_gate.py fidelity`**:
  - Run 1 (`UNPACK_SLOT=1, SIGMOID_QUANT=2d`): `short dNLL=+0.000025`, `long_32k +0.000514`, **`overall +0.000303 <= +0.000500` (`non_finite=0`, `PASS`)**.
  - Run 2 (`DSA_VHA_2SLICE=1, UNPACK_SLOT=0, SIGMOID_QUANT=0`): `short dNLL=+0.000312`, `long_32k +0.000204`, **`overall +0.000252 <= +0.000500` (`non_finite=0`, `PASS`)**.
- **Upstream Attribution Update (`NOTICE`, `README.md`)**: Added explicit attribution for [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) (MIT: `discard.global.L2` dead MoE prefill buffer L2 pollution/write-back elimination, `rank::2` cyclic SP DSA indexer split, in-place mHC residual update adaptation, and `SPARKNET_ROCE_HOST_WAKE=0` switchless wakeup hardening) and updated `sparknet v0.9.4` + `csrc/` layout entries.
