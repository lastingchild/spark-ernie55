# 2026-11-30 KV 캐시 풀 확장을 위한 UMA 메모리 절감 작업계획 (Track 1 · 2 · 3)

- **작성 시각:** 2026-11-30 14:58 KST
- **상태:** 완료 (2026-11-30 18:45 KST, `vllm-ernie` `7d591647e` · `spark-ernie55` `v0.4.0`, 목표 초과 달성: 물리 UMA `~7.5+ GiB`/노드 회수 → `1M` 컨텍스트 `GPU_MEM_UTIL=0.90` 기본값 승격, KV `3.43~3.45M` tok = `1M 3.27~3.29×` / `524K 6.56×`, 상세 기록 = [2026-11-30-kv-pool-memory-reclamation.md](../sessions/2026-11-30-kv-pool-memory-reclamation.md))
- **대상 환경:** 2× NVIDIA DGX Spark (GB10, `sm_121a`, TP2, Direct ConnectX-7 RoCE, `MemTotal 123.18 GiB` UMA)
- **기준 리비전:** `vllm-ernie` `9234ac711` · `spark-ernie55` `v0.3.0` (`b89c1a4`, 기본 설정 `MAX_MODEL_LEN=524288`, `GPU_MEM_UTIL=0.87`, `ENABLE_FLASHINDEXER=1`, `FLASHINDEXER_MIN_KV_LEN=262144`)
- **참고 문서:**
  - [2026-11-30-prefill-optimization.md](../sessions/2026-11-30-prefill-optimization.md)
  - [2026-11-28-5k-prefill-decode-update-plan.md](2026-11-28-5k-prefill-decode-update-plan.md) (기존 M1~M7 감사)
  - [rejected.md](../rejected.md)

---

## 1. 목표 및 현재 실측 기준선 (`9234ac711`)

GB10 통합 메모리(UMA, `123.18 GiB`)에서 ERNIE 5.5 Flash KV 캐시는 **토큰당 `8.21 KiB`**를 사용한다. 즉 **물리 메모리 `1 GiB` 절감 = KV 캐시 약 `+128K` 토큰**에 직결된다.

### 현재 123.18 GiB UMA 실측 분해 (`head` 기준, `524K` · `GPU_MEM_UTIL=0.87`)

| 구분 | 실측 크기 | 비중 · 비고 |
| --- | ---: | --- |
| 모델 가중치 (`Model loading`) | `78.02 GiB` | Target MXFP4 MoE `66.94 GiB` + DSpark 3L `5.14 GiB` + Attn/Shared/Embed/LM head `~5.9 GiB` |
| **GPU KV 캐시 풀** | **`18.18 GiB`** | **`2,322,800` 토큰** (`524,288` 기준 `4.43×`) |
| CUDA 그래프 (`107`개) GPU 풀 | `2.71 GiB` | `86` FULL + `13` PIECEWISE + `8` DSpark FULL |
| 글로벌 워크스페이스 + allocator 슬랙 | `~3.22 GiB` | `nvidia-smi` 총 `102.13 GiB`(`104,578 MiB`) 잔여분 |
| `Worker` 호스트 `/dev/zero (deleted)` | `3.40 GiB` | NVIDIA 드라이버 CUDA 그래프·UVA 공유 매핑 (`546`개, 그래프당 `~24–28 MiB`) |
| `Worker` 호스트 `[heap]` + `[anon]` | `4.66 GiB` | `[heap] 2.58 GiB` + `[anon] 2.08 GiB` (Python + TVM/TileLang/LLVM/CuTeDSL JIT 힙) |
| `APIServer` + `EngineCore` (`head` 전용) | `2.11 GiB` | `APIServer` PSS `1.28 GiB` + `EngineCore` PSS `0.83 GiB` (`worker` 대비 `1.4 GiB` 차이) |
| OS / Slab / PageTables / Page Cache | `~4.3 GiB` | `SUnreclaim 0.91 GiB`, `SecPageTables+PageTables 0.27 GiB` 등 |
| 유휴 `MemAvailable` | `6.10 GiB` | `head` 유휴 `5.91–6.10 GiB` (`292K` 피크 최저 `4.39 GiB`), `worker` 유휴 `7.48 GiB` (최저 `5.76 GiB`) |

### 전체 목표 (Track 1 + 2 + 3 합산)
- **보수 목표:** 물리 메모리 **`+4.0 GiB`** 회수 → KV 풀 **`2.32M → 2.80M+` 토큰** (`524K` 기준 `5.3×+`), `head` 피크 `MemAvailable >= 4.2 GiB` 유지
- **공격 목표:** 물리 메모리 **`+5.5~6.5 GiB`** 회수 → KV 풀 **`3.0M+` 토큰** (`524K` 기준 `5.7×+`, 또는 `1M` 컨텍스트에서도 `GPU_MEM_UTIL=0.88`로 여유 기동)
- **필수 품질 · 성능 게이트 (전 Track 공통, 회귀 불가):**
  - `quality_gate.py --max-tokens 256`: `10/10 exact`, `KL = 0.00000`, `dPPL = +0.00%`, `loops = 0/10`
  - `verify_c4_m64.py`: `OVERALL_M64_C4_PASS=True` (`0.000000 max_dlp`)
  - `sparkDash DecodeBench` (`structured` / `code` / `prose` `C=1..8`) 및 `CopyDrafter` (`rag_quote_48k`): 회귀 `< 1.5%`
  - `sparkDash PrefillBench` (`4K..128K`) 및 `bench_mixed_itl.py` (`C2/C4 + 64K`): 회귀 `0%`
  - `8-seq` 혼합 + `292K` 스트레스 시 `head MemAvailable >= 4.0 GiB` (`steady memguard 3.0 GiB` 대비 `+1.0 GiB` 이상 여유)

---

## 2. Track 1: FULL CUDA 그래프 `86`개 버킷 솎아내기 (1순위 · 최대 효과)

### 현황 및 문제점
- 코드: `vllm/v1/worker/gpu/cudagraph_utils.py` (`_DENSE_VARLEN_DECODE_MAX_REQS = 2`, `dense_varlen_decode_shapes`, `_init_candidates` L156-214, L640-715)
- CopyDrafter(`max_drafts=24`) 활성화로 `decode_query_len`이 `8` → `25`(`1+24`)로 확대되면서, `dense_varlen_decode_shapes`가 `num_reqs = 1..2` 구간의 **모든 정수 토큰 수**(`C=1`: `1..25`, `C=2`: `2..50`)를 각각 별도 FULL CUDA 그래프로 캡처한다.
- 결과: FULL `86`개 + PIECEWISE `13`개 + DSpark `8`개 = 총 `107`개 그래프 생성.
  - GPU 풀 `2.71 GiB` + 호스트 `/dev/zero` 드라이버 매핑 `~2.2–2.4 GiB` = **약 `5.0 GiB` UMA 고정 점유**.
- 반면 ERNIE 5.5의 `M <= 64` verify 경로는 **배치 불변**(`verify_c4_m64 = 0.000000`)이므로 `1~3`토큰 패딩으로 상위 버킷 그래프를 재사용해도 **출력은 100% 비트 동일**하며, 추가 연산 시간은 스텝당 `< 0.3–0.5 ms` 수준이다.

### 실행 계획
1. **계측 선행 (`VLLM_DEBUG_GRAPH_MEMORY_ACCOUNTING=1`):**
   - 현재 `86`개 FULL 그래프의 `(num_reqs, num_tokens)` 전체 목록과 그래프당 GPU/호스트 증가량(`[CG MEM]`)을 1회 로깅한다.
   - 실제 `DecodeBench (C=1..8)` + `CopyDrafter (rag_quote_48k)` 실행 중 어떤 `(num_reqs, num_tokens)` 버킷이 실제로 히트되는지 빈도를 수집한다.
2. **단계별 버킷 축소 설계 (`dense_varlen_decode_shapes`에 환경변수 게이트 추가):**
   - **원칙:** 일반 DSpark 저동시성 구간(`C=1`, `num_tokens = 1..8`)은 1단위 정확 캡처를 유지해 `C=1` prose/code 지연을 0으로 지킨다.
   - **CopyDrafter 확장 구간 (`C=1`, `9..25`):** 2~4단위 계단으로 축소 (예: `10, 12, 16, 20, 25`).
   - **`C=2` 구간 (`num_reqs = 2`, `2..50`):** 기존 49개 전수 캡처 대신 핵심 점(`2, 4, 6, 8, 10, 12, 14, 16`) + 상위 4~8단위 계단(`20, 24, 32, 40, 48, 50`)으로 축소.
   - **`uniform` / `native_rows` 중복 제거:** 기존 `capture_sizes` `[1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80]` 및 `native_rows`와의 중복·미도달 버킷(`max_num_seqs=8` 기준 `> 64`이면서 `max_cudagraph_capture_size=64`에 걸리는 케이스) 정리.
   - 목표 그래프 수: **FULL `86`개 → `28~36`개** (`~50~58`개 제거).
3. **`_UMA_MIN_PER_GRAPH_BYTES` 재보정 확인:**
   - `cudagraph_utils.py:1415`의 `24 MiB`/그래프 추정이 축소된 그래프 수에 맞춰 자동으로 KV 예산을 되돌려주는지 확인한다.
4. **검증:**
   - GPU 그래프 풀(`2.71 GiB → ~1.1–1.4 GiB`), 호스트 `/dev/zero`(`3.40 GiB → ~1.8–2.1 GiB`), 부팅 캡처 시간(`12 s → ~4–5 s`) 비교.
   - `DecodeBench (C=1/2/4/8)`, `CopyDrafter (rag_quote_48k, code_edit_16k)`, `quality_gate`, `verify_c4_m64` 회귀 확인.

### 예상 효과
- **메모리 절감:** GPU `~1.3–1.6 GiB` + 호스트 `~1.2–1.5 GiB` = **총 `2.5 ~ 3.1 GiB`**
- **KV 환산:** **`+320K ~ +400K` 토큰** (동시에 부팅 시간 `-7 s` 단축)

---

## 3. Track 2: 호스트 컴파일러 힙(`4.66 GiB`) 및 Head 프로세스(`2.11 GiB`) 회수 (2순위)

### 현황 및 문제점
- `Worker_TP0`가 frozen(`DEV_UNFREEZE=0`)으로 기동을 마친 유휴 상태에서도 호스트 메모리가 **`[heap] 2.58 GiB` + `[anon] 2.08 GiB` = `4.66 GiB`** 상주한다(`trim_host_heap()`이 `vllm/utils/mem_utils.py:148`에 이미 있으나 회수되지 않음).
- `smaps`에서 확인된 주요 공유 라이브러리: `_cutlass_ir.cu13` (`122.7 MiB`), `libtvm_compiler.so` (`45.7 MiB`), `libllvmlite.so` (`44.0 MiB`), `libnvidia-gpucomp.so` (`25.7 MiB`), `libcublasLt.so` (`23.0 MiB`).
- `head`에는 `APIServer` (`1.28 GiB` PSS) + `EngineCore` (`0.83 GiB` PSS)가 별도 프로세스로 `2.11 GiB`를 점유해 `head`의 `MemAvailable`가 `worker`보다 항상 `~1.4–1.5 GiB` 낮다. `GPU_MEM_UTIL` 상한은 전적으로 `head`의 최저 `MemAvailable`에 의해 막혀 있다.

### 실행 계획
1. **원인 프로파일링 (기동 단계별 `smaps_rollup` 스냅샷):**
   - 아래 5개 시점 직후 `Worker_TP0`의 `[heap]` / `[anon]` / `Shmem`을 찍어 어느 단계에서 `4.66 GiB`가 생겨 안 빠지는지 특정한다:
     1. 모델 로드 직후 (`model_runner.py:576`)
     2. TileLang `prepare` / `JIT kernel warmup` 직후 (`kernel_warmup.py:187`)
     3. DeepGEMM / FlashInfer warmup 직후
     4. CUDA 그래프 캡처 + `warm_tail_shapes` 직후 (`model_runner.py:2194`)
     5. `Application startup complete` 직후
   - Python 측 객체 크기 확인: `sys.modules`, `tilelang` 메모리 캐시(`kernel_cache`), `triton` compile cache, `cutlass`/CuTeDSL MLIR context, `deep_gemm` JIT cache가 참조를 쥐고 있는지 점검.
2. **컴파일러·워밍업 캐시 해제 패치:**
   - `capture_model()` 및 `warm_tail_shapes()` 완료 직후, 런타임 실행에 불필요한 컴파일러 측 IR/AST/LLVM/TVM 메모리 캐시 및 임시 `prepare` 메타데이터를 명시적으로 `clear()` + `gc.collect()` + `trim_host_heap()` 호출한다.
   - 단, 실행 중인 커널 핸들(`CUfunction` / compiled launcher)은 절대 해제하지 않아 런타임 JIT 재컴파일(`jit_monitor` 경고)이 0건임을 보장한다.
3. **`APIServer` + `EngineCore` 통합(`VLLM_ENABLE_V1_MULTIPROCESSING=0`) 평가:**
   - `VLLM_ENABLE_V1_MULTIPROCESSING=0`이 TP2(`nnodes=2`, `multiproc_executor`) 환경에서 정상 기동되는지 먼저 확인한다(`uniproc_executor`가 아닌 분산 TP2에서 `APIServer`+`EngineCore`만 인프로세스 통합 가능한지 검증).
   - 가능할 경우: `head` RSS 절감량(`0.5–0.8 GiB` 예상)과 고부하 동시성(`C=8` 스트리밍 + `bench_mixed_itl`) 시 asyncio 이벤트 루프 / GIL 지연 영향을 실측해 채택 여부를 결정한다(ITL `p95` 악화 시 즉시 기각하고 `rejected.md` 기록).
4. **잔여 `/dev/shm` 고아 파일 청소 점검:**
   - `head` `/dev/shm/`에 이전 비정상 종료 컨테이너의 `psm_*` 파일(`16–82 MiB`)이 누적되는 현상을 `tp2.sh` 기동 전 정리 항목으로 검토한다.

### 예상 효과
- **메모리 절감:** `Worker` 컴파일러 힙 `~0.8–1.5 GiB` + (`MULTIPROCESSING=0` 통과 시) `head` `~0.5–0.8 GiB` = **총 `1.0 ~ 2.0 GiB`**
- **KV 환산:** `head` `MemAvailable` 여유 확대 → `GPU_MEM_UTIL` `0.87 → 0.88~0.89` 승격 가능 (**`+130K ~ +250K` 토큰**)

---

## 4. Track 3: 글로벌 `workspace_manager` (`~3.22 GiB`) 슬림화 (3순위)

### 현황 및 문제점
- 현재 `nvidia-smi` 점유 `102.13 GiB` 중 모델(`78.02`) + KV(`18.18`) + CUDA 그래프(`2.71`)를 뺀 **`~3.22 GiB`**가 글로벌 워크스페이스(`lock_workspace()`로 영구 고정) + RoCE 버퍼 + PyTorch caching allocator 슬랙으로 묶여 있다.
- 코드 감사로 확인된 구체적 과할당 지점 3곳:
  1. **TileLang MoE 워크스페이스 (`vllm/models/deepseek_v4_1/tilelang/moe.py:2524-2545`, `vllm/model_executor/layers/fused_moe/tilelang.py:440`):**
     - `workspace_specs(rows)`가 `max_num_batched_tokens = 8,448` 전체 기준으로 계산된다(`layout_rows = dispatch.tiles(8448) * 96 ≈ 133,632`).
     - 그러나 TP2 ERNIE 5.5는 `M > 256`에서 항상 SP(Sequence Parallel)로 랭크당 `rows <= 4,224`만 실행한다(`profile_run` 비-SP 더미 패스가 `8,448` 크기로 워크스페이스를 부풀려 영구 고정할 가능성 높음).
     - 또한 `workspace_bytes(specs)`가 `dispatch` 입력(`permuted_x`)과 `down` 출력(`layout_rows × hidden × BF16 ≈ 547 MiB`)을 **동시 생존으로 가정해 직렬 합산**한다. 실제로 `gate_up` 완료 후 `permuted_x`는 dead이므로 수명(liveness) 기반 오프셋 알리아싱이 가능하다.
  2. **Indexer prefill gather 버퍼 (`vllm/v1/attention/backends/mla/indexer.py:722-738`):**
     - `524,288` 컨텍스트에서 `mult = 4` → `2,097,152 × 132 B = 264 MiB`를 고정 할당한다.
     - `mult = 2` (`1,048,576 × 132 B = 132 MiB`)로 줄여도 `524K` 2개 동시 프리필(`1M` 토큰)까지는 1청크로 처리되고, 초과 시 `_split_indexer_prefill_chunks`가 자동 분할한다.
  3. **기타 `workspace_manager` 상위 요청자:**
     - `profile_run` 및 `warm_tail_shapes`에서 어떤 op가 `workspace_manager` 최대 크기(`_workspaces` 바이트)를 경신했는지 아직 단일 표로 계측되지 않았다.

### 실행 계획
1. **`workspace_manager` 고수위(High-Water Mark) 프로파일링:**
   - `vllm/v1/worker/workspace.py`의 할당 요청 로그(호출 스택 + 요청 바이트 + 누적 최대치)를 임시 계측해 `3.22 GiB`의 정확한 구성(TileLang MoE / Indexer / FlashInfer / MLA / PyTorch allocator reserved-allocated 차이)을 100% 분해한다.
2. **Indexer 버퍼 `524K` `mult=2` 적용 (`indexer.py:733`):**
   - `max_model_len >= 524288`일 때 `mult = 2`로 조정 (`-132 MiB` 즉시 회수).
   - `4×25K` · `2×100K` · `292K` 동시 프리필에서 속도·정확도 무영향 검증.
3. **TileLang MoE `workspace_specs` 수명 기반 알리아싱 + TP2 SP 행 수 상한 반영:**
   - (a) **수명 알리아싱 (`moe.py:2524-2590`):** `permuted_x` + `permuted_scales` (Stage 1: `dispatch` → `gate_up` 입력)와 `down_output` (Stage 3: `down` 출력 → `combine` 입력)의 수명이 겹치지 않음을 검증한 뒤 동일 오프셋으로 중첩한다(`-250 ~ -400 MiB`, 완전 비트 동일).
   - (b) **TP2 SP 행 수 상한:** `profile_run`과 `warm_tail_shapes`에서 ERNIE 5.5 SP 경로가 실제 최대 `rows = cdiv(max_num_batched_tokens, tp_size) = 4,224`로 워크스페이스를 산정할 수 있는지(비-SP 폴백 `STRICT=1`·소형 `M <= 256` 안전성 포함) 검증 후 적용한다(`-350 ~ -500 MiB` 추가 절감).
4. **PyTorch caching allocator 슬랙 점검:**
   - `capture_model()` 직후 `torch.cuda.memory_reserved() - torch.cuda.memory_allocated()` 차이를 실측해, `PYTORCH_CUDA_ALLOC_CONF` (`expandable_segments` 또는 `max_split_size_mb` 조합)로 조각화 슬랙을 줄일 수 있는지 확인한다(`garbage_collection_threshold:0.90`은 이미 `rejected.md` 기각이므로 `0.85` 유지).

### 예상 효과
- **메모리 절감:** Indexer `-132 MiB` + TileLang MoE 알리아싱/SP 상한 `-0.5 ~ -0.9 GiB` + 슬랙 정리 = **총 `0.6 ~ 1.2 GiB`**
- **KV 환산:** **`+80K ~ +150K` 토큰**

---

## 5. 권장 실행 순서 및 체크포인트

1. **Phase A · Track 1 (CUDA 그래프 버킷 축소):** 코드 수정 폭이 가장 작고(`cudagraph_utils.py` 1파일) 단일 효과가 가장 크다(`+2.5~3.1 GiB`). 먼저 적용해 KV 풀과 `head MemAvailable` 점프를 확보한다.
2. **Phase B · Track 3 (워크스페이스 고수위 분해 → Indexer `mult=2` + MoE 알리아싱/SP 상한):** GPU 풀에서 직접 회수되므로 `GPU_MEM_UTIL` 변경 없이도 KV 캐시가 즉시 늘어난다(`+0.6~1.2 GiB`).
3. **Phase C · Track 2 (호스트 컴파일러 힙 프로파일링 및 해제 + `MULTIPROCESSING=0` 검증):** `head` 호스트 RSS를 줄인 뒤, 확보된 UMA 여유를 바탕으로 `GPU_MEM_UTIL` 상향(`0.87 → 0.88~0.89`) 및 `524K` vs `1M` 최종 프로파일을 재평가한다.

### 각 Phase 종료 시 공통 검증 명령
```bash
# 1. 품질 · 배치 불변성 게이트
python3 tools/quality_gate.py collect --url http://<api-host>:8100 --max-tokens 256 --out cand.json
python3 tools/quality_gate.py compare baseline.json cand.json
python3 verify_c4_m64.py --url http://<api-host>:8100

# 2. 성능 회귀 확인 (디코드 + CopyDrafter + 프리필 + 혼합 ITL)
python3 tools/bench_sparkdash_protocol.py --url http://<api-host>:8100 --mode all
python3 bench_mixed_itl.py --url http://<api-host>:8100 --out mixed.json

# 3. 동시성 · 262K 경계 · UMA 피크 여유 확인 (head/worker MemAvailable >= 4.0 GiB)
python3 test_hetero_concurrency.py --url http://<api-host>:8100
```
