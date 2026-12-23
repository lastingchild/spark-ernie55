# Wave 5 Hardware Ablation & HCA Rank-0 VHA DBO Adoption (2026-12-23 KST)

## 1. Summary & Verdict
Evaluated all five components of the Wave 5 draft patch on `2x DGX Spark (GB10, SM121)` with GPU/CPU clocks unlocked (`3,003 MHz`, clean read-only `64 MiB` L2 eviction for standalone kernels, thermally controlled `--max-gpu-temp 62 --max-cpu-temp 72` for live `4K-128K` prefill, plus `quality_gate.py fidelity` and `verify_c4_m64`):

| Component | GB10 Measured Result (`3,003 MHz`) | Verdict | Root Cause / Notes |
|---|---|---|---|
| **HCA Rank-0 VHA DBO (`_resolve_r0_pre_woa_schedule`)** | **`8K` `4,051.9` (`med 4,076.2`) · `16K` `4,174.4` (`med 4,183.6`, `-33 ms`) · `32K` `4,158.7` (`-28 ms`)**; `fidelity` **PASS (`dNLL=-0.000742`, `short +0.000025`, `non_finite=0`)** | **ADOPTED (`0-ULP`)** | Eliminates Rank-0's `72.08 ms` (`37 x 1.95 ms`) idle bubble behind `seq1` using already-materialized local `o_in0 / o_sc0 / gate_out[:s0]` tensors with zero kernel or RDMA-slot changes |
| `dsa_sparse_mla_extend` (`BH=16, BN=16`, `grid=(2, rows)`) | Compiled `REG=211, SHARED=49,488 B, STACK=0/LOCAL=0`, but regressed standalone **`16K (15,826 rows)` `50.50 -> 88.77 ms` (`0.57x`, 5L `+191.3 ms`)** and `64K KV` `18.08 -> 26.19 ms` (`0.69x`) | **REJECTED** | `grid=(2, rows)` doubles scattered `2,176 x 656 B` KV DRAM reads & FP8 dequant per token and `BN=16` quadruples softmax syncs (`136` vs `34` chunks). Any future DSA extend kernel must use single-gather `grid=(1, rows)` |
| `vha_tp2_fp8_inv_rope_quant_noz` (`16h, R=4`) | Compiled `REG=108, SHARED=24,640 B, STACK=0/LOCAL=0`, but hardcoded `NUM_HEADS=16, RANK=4, HEADS_PER_GROUP=4, width=2048` | **REJECTED (Dead Code)** | ERNIE-5.5 TP=2 HCA uses **`NUM_HEADS=32, RANK=16, HEADS_PER_GROUP=8, width=4096`**; runtime guard never matches (`0%` hit rate) |
| `packed_bf16_gemm_f32` (`block_N=8`) | `0-ULP` exact (`REG=141, STACK=0`); `M=8..32`: `37.28..43.23 -> 36.38..40.67 us` (`-0.07..-0.21 ms/stp`), **`M=48/64`: `42.75/50.88 -> 49.66/62.72 us` (`+0.57..+0.97 ms/stp`, `0.81x`)** | **REJECTED** | Single-MMA-warp `grid=(3..4, 128)` rereads weights across M-tiles and regresses `C=4/8` |
| `_DSA_SPLIT_VHA=1` (2-half DSA VHA RDMA ping-pong) | Shaved `-13 ms` @ `16K` (`3.756 s`) and `-110 ms` @ `128K` (`33.576 s`), but **FAILED `fidelity` `short` (`dNLL=+0.0700` / `+0.0752`)** even after removing `send_slot_addr(seq_v0+1)` pre-write | **REJECTED (RDMA Slot Race)** | Rank 1's `_prep_dsa_mine()` reads zero-copy `recv_slot[1]` (`rqv1_arg`) inside `peer_first_fp8_linear_rs_dbo`, while Rank 0 finishes short `wo_b` RS (`slot 0`) early and overwrites Rank 1's `recv_slot[1]` with the next layer's MoE RDMA |

---

## 2. Adopted Change: HCA Rank-0 Adaptive VHA DBO (`attention.py`, `scripts/tp2.sh`)
- Added `_resolve_r0_pre_woa_schedule(num_tokens, n_groups)` (`SPARK_ERNIE_R0_PRE_WOA_GROUPS=auto`, `SPARK_ERNIE_R0_PRE_SMQ=auto`):
  - `num_tokens > 8448` (`16K+` chunk): Rank 0 executes all `4` `wo_a[0:s0]` FP8 GEMMs + `sigmoid_mul_quant_fp8(z_g0, gate_out[:s0])` behind `seq1` wire (symmetrical with Rank 1), and `_prep_mine_r0()` returns the cached `(q_wob0_pre, s_wob0_pre)` inside `peer_first_fp8_linear_rs_dbo`.
  - `4096 < num_tokens <= 8448` (`8K` chunk): Rank 0 executes `2` `wo_a[0:s0]` groups behind `seq1` and completes the remaining `2` groups + `smq` inside `_prep_mine_r0()`.
  - `num_tokens <= 4096`: keeps `0` pre-groups (`seq1` wire is already hidden by `vha_inv_rope(s0)`).

### Unlocked `PrefillBench` (`3,003 MHz`, `--max-gpu-temp 62 --max-cpu-temp 72`)
| Prompt Size | `pt` | Wave 3A (`8f3312602`) | Wave 5 HCA R0 DBO (avg / med) | `cal` avg / med | TTFT avg / med |
|---|---:|---:|---:|---:|---:|
| `4K` | `3,956` | `3,782.2` | `3,767.6 / 3,764.9 tok/s` | `4,439.6 / 4,435.4` | `1.050 / 1.051 s` |
| **`8K`** | `7,889` | `4,041.5` | **`4,051.9 / 4,076.2 tok/s`** | `4,411.9 / 4,440.6` | `1.947 / 1.935 s` |
| **`16K`** | `15,732` | `4,138.8` (`med 4,149.2`) | **`4,174.4 / 4,183.6 tok/s`** | `4,358.1 / 4,368.1` | **`3.769 / 3.760 s`** |
| **`32K`** | `31,441` | `4,143.6` | **`4,158.7 / 4,156.5 tok/s`** | `4,247.9 / 4,245.7` | **`7.560 / 7.564 s`** |
| `64K` | `62,836` | `4,041.5` | `4,042.6 / 4,042.6 tok/s` | `4,084.3 / 4,084.3` | `15.543 / 15.543 s` |
| `128K` | `125,649` | `3,732.9` | `3,730.1 / 3,730.1 tok/s` | `3,747.7 / 3,747.7` | `33.686 / 33.686 s` |

---

## 3. Architectural Constraints Recorded for Future Target 1 / Target 2-B Work
1. **DSA Sparse MLA Prefill (`dsa_sm120.py`):** Must keep **`grid=(1, rows)`** (single scattered `2,176 x 656 B` KV gather per query token, `32` heads per CTA) and **`BI >= 32`** (`Q_shared` streaming to remove `regs=255` spills without doubling DRAM traffic or quadrupling softmax barriers).
2. **HCA TP=2 VHA Inv-RoPE FP8 Quant (`attention.py`):** Must match ERNIE-5.5 TP=2's actual dimensions: **`NUM_HEADS=32, RANK=16, HEADS_PER_GROUP=8, HEAD_DIM=512, NOPE_DIM=448, HALF_ROPE=32, out=[4, T, 4096], scale_i32=[4, 8, aligned]`**.
