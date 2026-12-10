# 2026-12-10 - UMA Idle Host-Heap Trimming and Default `GPU_MEM_UTIL=0.89`

## Incident & Root Cause

After 80 hours (3.7 days) of uninterrupted `1M` TP2 serving on `2d5a07220` (`GPU_MEM_UTIL=0.90`, `MEMGUARD_STEADY_GIB=3`), `head` tripped steady `memguard` at 07:16:55 KST during an uncapped `kv_len=37,111` (`chunk_rows=3,616 + 951`) prefill step:

- `MemAvailable` fell from `5,697,112 KiB` (`5.43 GiB`) to `3,139,620 KiB` (`2.994 GiB`, `-2.44 GiB` in one 2 s interval), missing the `3.000 GiB` (`3,145,728 KiB`) threshold by `6,108 KiB` (`5.96 MiB`).
- Forensics on `meminfo.txt` + live `/proc/<pid>/smaps` established three compounding factors on GB10's shared `123.18 GiB` UMA pool:
  1. **Head vs Worker host-process asymmetry (`-1.37 GiB` baseline on `head`)**: both ranks reserved identical `24.55 GiB` KV caches (`108,796 MiB` persistent GPU footprint), but `head` also hosts `APIServer` (`~1.43 GiB` RSS) and `EngineCore` (`~1.14 GiB` RSS), starting at `5.14 GiB` `AnonPages` / `6.26 GiB` idle `MemAvailable` vs `3.79 GiB` / `7.63 GiB` on `worker`.
  2. **Transient uncapped-prefill CUDA spikes (`2.0-2.44 GiB`)**: startup `profile_run` skips attention (`1.47 GiB` estimated peak) and `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85` (`104.71 GiB < 106.25 GiB`) returns transient CUDA segments to Linux `MemFree` between requests. As a result, `6.26 GiB` idle `MemAvailable` hid a `-2.44 GiB` in-prefill dip (`3.82 GiB` true minimum on fresh boot, only `+0.82 GiB` above `3.00 GiB` `memguard`).
  3. **Untrimmed steady-state host `AnonPages` growth (`5.14 -> 5.99 GiB`, `+0.85 GiB`)**: `trim_host_heap()` (`libc10` mimalloc `mi_collect(True)` + glibc `malloc_trim(0)`) ran only during startup (`freeze_gc_heap()`) and teardown, never during steady serving, while `MALLOC_MMAP_THRESHOLD_=1048576` routed `128 KiB..1 MiB` JSON/metrics buffers into glibc `[heap]` arenas alongside growing `BlockPool` prefix-cache hash tables (`hash_block_size=8` across 13 KV groups).

## Accepted Changes (`2d5a07220..da5bdc7c6`)

1. **Idle / Periodic Host-Heap Trimming (`vllm-ernie` `da5bdc7c6`, `SPARK_ERNIE_HOST_HEAP_TRIM_INTERVAL=60`)**:
   - `APIServer` (`vllm/entrypoints/launchers/utils/server_utils.py`): periodic background lifespan task (`60 s` default) running `gc.collect()` + `trim_host_heap()` ( startup objects remain frozen in CPython's permanent generation).
   - `EngineCore` (`vllm/v1/engine/core.py`): marks `_host_heap_dirty = True` on engine steps and trims once when `not self.has_work()` and `input_queue.empty()` (debounced to `60 s`, using bounded `input_queue.get(timeout=...)` only while dirty so idle steady-state blocks indefinitely with `0` wakeups).
   - `WorkerProc` (`vllm/v1/executor/multiproc_executor.py`): marks `heap_dirty = True` after RPC execution and uses non-consuming `rpc_broadcast_mq.wait_for_message()` + `ready()` once idle (with `async_output_queue.empty()` guard) to run `_trim_host_heap()` before parking in `dequeue(indefinite=True)` on both `head` and headless `worker`.
2. **Allocator Thresholds & `GPU_MEM_UTIL=0.89` (`scripts/tp2.sh`)**:
   - Lowered `MALLOC_MMAP_THRESHOLD_` from `1048576` (`1 MiB`) to `131072` (`128 KiB`) and pinned `MALLOC_TRIM_THRESHOLD_=131072` (keeping `MALLOC_ARENA_MAX=2`) so `>= 128 KiB` request/metrics payloads use `mmap`/`munmap` and return immediately on `free()`.
   - Lowered default `GPU_MEM_UTIL` from `0.90` to `0.89`, trading `1.22 GiB` of KV pool (`24.55 -> 23.33 GiB`, keeping `> 3.0x` @ `1M`) for `+1.15-1.25 GiB` of permanent UMA headroom.

## Clean-Reboot Verification (`spark-ernie55:da5bdc7c6`)

- Standalone image `spark-ernie55:da5bdc7c6` (`sha256:f6aa265ae1d0982c984ce2262719c81202f0eb719e04fcd4172ca7d089621f27`) built and synced across both nodes, followed by a clean reboot of `head` and `worker` (`0 B` swap, `119.0 GiB` pre-launch `MemAvailable`).
- Clean `scripts/tp2.sh up` results:
  - **KV Cache Pool**: **`23.33 GiB`** (**`3,173,187` tokens**, **`3.03x`** concurrency @ `1,048,576`)
  - **`head` idle**: `MemAvailable = 7,769,892 KiB` (**`7.41 GiB`**, `+1.15 GiB` vs `0.90` fresh boot and `+1.98 GiB` vs pre-incident baseline), `AnonPages = 5,310,056 KiB` (`5.06 GiB`), `SwapUsed = 0 B`, `memguard=active` (`3 GiB`)
  - **`worker` idle**: `MemAvailable = 9,309,616 KiB` (**`8.88 GiB`**), `AnonPages = 3,955,576 KiB` (`3.77 GiB`), `SwapUsed = 0 B`, `memguard=active` (`3 GiB`)
  - Both `/health` (`200`) and OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` live requests verified `200 OK`.
