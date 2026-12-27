# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-worker O_DIRECT NVMe KV cache offloading for multi-node TP deployments.

Unlike vLLM's built-in ``TieringOffloadingSpec`` (which runs filesystem I/O from
the head ``EngineCore`` process over a single-node ``/dev/shm`` mmap), this spec
keeps only lightweight LRU/ARC metadata in ``EngineCore`` while every worker
rank performs asynchronous ``O_DIRECT`` NVMe I/O to its own local SSD through a
small 4 KiB-aligned CUDA-pinned staging ring buffer.

Works natively on multi-node TP (e.g. 2x/4x DGX Spark GB10 UMA) and supports
hybrid KV cache layouts (ERNIE 5.5 HCA + SWA + C128 + DSA + DSpark).
"""

from __future__ import annotations

import concurrent.futures
import fcntl
import glob
import mmap
import os
import queue
import threading
import time
from collections import deque
from typing import Any

import numpy as np
import torch
from typing_extensions import override

from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingManager,
    OffloadingMetricMetadata,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    TransferResult,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

logger = init_logger(__name__)

_O_DIRECT = getattr(os, "O_DIRECT", 0)
_PAGE_ALIGN = 4096


def _open_nvme_file(path: str, total_bytes: int) -> tuple[int, bool]:
    """Open backing NVMe file with O_DIRECT (falling back to buffered I/O)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT
    use_o_direct = False
    if _O_DIRECT:
        try:
            fd = os.open(path, flags | _O_DIRECT, 0o644)
            # Probe aligned write to verify filesystem supports O_DIRECT
            probe_buf = mmap.mmap(-1, _PAGE_ALIGN)
            try:
                os.pwrite(fd, probe_buf, 0)
                use_o_direct = True
            except OSError:
                os.close(fd)
                fd = os.open(path, flags, 0o644)
            finally:
                probe_buf.close()
        except OSError:
            fd = os.open(path, flags, 0o644)
    else:
        fd = os.open(path, flags, 0o644)

    os.ftruncate(fd, total_bytes)
    return fd, use_o_direct


def _cleanup_stale_nvme_files(nvme_dir: str, tp_rank: int, keep_path: str) -> int:
    """Remove orphaned backing files from earlier crashed workers on this rank."""
    removed = 0
    pattern = os.path.join(nvme_dir, f"kv_tp{tp_rank}_*.bin")
    keep_abs = os.path.abspath(keep_path)
    for path in glob.glob(pattern):
        if os.path.abspath(path) == keep_abs:
            continue
        fd = -1
        try:
            fd = os.open(path, os.O_RDWR)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.unlink(path)
            removed += 1
        except OSError:
            pass
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return removed


class _StagingSlotPool:
    """Thread-safe pool of staging chunk indices."""

    def __init__(self, num_slots: int) -> None:
        self._cond = threading.Condition()
        self._free: deque[int] = deque(range(num_slots))
        self.capacity = num_slots

    def acquire(self, count: int) -> list[int]:
        if count > self.capacity:
            raise RuntimeError(
                f"Requested {count} staging slots > pool capacity {self.capacity}; "
                "increase staging_bytes in kv_connector_extra_config."
            )
        with self._cond:
            while len(self._free) < count:
                self._cond.wait(timeout=0.05)
            return [self._free.popleft() for _ in range(count)]

    def release(self, slots: list[int]) -> None:
        with self._cond:
            self._free.extend(slots)
            self._cond.notify_all()


def _slice_gpu_spec_1to1(
    spec: GPULoadStoreSpec, start: int, end: int
) -> GPULoadStoreSpec:
    """Slice a 1:1 (blocks_per_chunk == 1) GPULoadStoreSpec to [start:end]."""
    sub_ids = spec.block_ids[start:end].tolist()
    new_gs: list[int] = []
    new_bi: list[int] = []
    pos = 0
    for gs, bi in zip(spec.group_sizes, spec.block_indices):
        g_start = max(start, pos)
        g_end = min(end, pos + gs)
        if g_end > g_start:
            new_gs.append(g_end - g_start)
            new_bi.append(bi + (g_start - pos))
        else:
            new_gs.append(0)
            new_bi.append(bi)
        pos += gs
    return GPULoadStoreSpec(sub_ids, new_gs, new_bi)


class NVMeOffloadingWorker(OffloadingWorker):
    """Per-worker async GPU <-> Pinned Staging <-> O_DIRECT NVMe worker."""

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_nvme_chunks: int,
        nvme_dir: str,
        engine_id: str,
        staging_bytes: int,
        n_io_threads: int,
        wave_cap: int | None = None,
        nvme_bytes_to_use: int | None = None,
    ) -> None:
        self._blocks_per_chunk = blocks_per_chunk
        self._num_nvme_chunks = num_nvme_chunks
        self._n_io_threads = max(1, n_io_threads)
        self._tp_rank = get_tensor_model_parallel_rank()

        gpu_tensors: list[torch.Tensor] = []
        chunk_sizes: list[int] = []
        for kv_cache_tensor in kv_caches.tensors:
            gpu_page_size = kv_cache_tensor.page_size_bytes
            gpu_tensor = kv_cache_tensor.tensor.view(torch.int8).view(
                (-1, gpu_page_size)
            )
            gpu_tensors.append(gpu_tensor)
            chunk_sizes.append(gpu_page_size * blocks_per_chunk)

        # Place every unique tensor on its own 4 KiB boundary so each group's
        # O_DIRECT pwrite/preadv touches ONLY the tensors belonging to that
        # group (even when multiple hybrid KV groups share a physical tensor!).
        tensor_io: list[tuple[int, int]] = []
        cur_off = 0
        for sz in chunk_sizes:
            t_start = cur_off
            t_len = round_up(sz, _PAGE_ALIGN)
            tensor_io.append((t_start, t_len))
            cur_off += t_len

        group_io_slices: list[list[tuple[int, int]]] = []
        for g_refs in kv_caches.group_data_refs:
            seen: set[int] = set()
            slices: list[tuple[int, int]] = []
            for ref in g_refs:
                if ref.tensor_idx not in seen:
                    seen.add(ref.tensor_idx)
                    slices.append(tensor_io[ref.tensor_idx])
            group_io_slices.append(slices)

        self._group_io_slices = group_io_slices
        self._chunk_stride = round_up(cur_off, _PAGE_ALIGN)
        self._num_staging = max(16, int(staging_bytes) // self._chunk_stride)
        staging_total = self._num_staging * self._chunk_stride

        # 4 KiB page-aligned anonymous mmap for O_DIRECT + CUDA host pinning
        self._staging_mm = mmap.mmap(-1, staging_total)
        self._staging_mv = memoryview(self._staging_mm)
        staging_1d = torch.frombuffer(self._staging_mm, dtype=torch.int8)
        self._staging_2d = staging_1d.view(self._num_staging, self._chunk_stride)
        self._pinned = False
        if current_platform.is_cuda_alike():
            res = torch.cuda.cudart().cudaHostRegister(
                self._staging_2d.data_ptr(), staging_total, 0
            )
            self._pinned = res.value == 0
            if not self._pinned:
                logger.warning(
                    "NVMeOffloadingWorker: cudaHostRegister failed (code=%d), "
                    "continuing with unpinned staging buffer",
                    res.value,
                )

        # Per-tensor strided views into the contiguous staging buffer
        cpu_tensors: list[torch.Tensor] = [
            self._staging_2d[:, tensor_io[i][0] : tensor_io[i][0] + chunk_sizes[i]]
            for i in range(len(gpu_tensors))
        ]

        self._store_handler = SingleDirectionOffloadingHandler(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            blocks_per_chunk=blocks_per_chunk,
            layer_refs_per_group=kv_caches.group_data_refs,
            gpu_to_cpu=True,
            canonical_layout=False,
        )
        self._load_handler = SingleDirectionOffloadingHandler(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            blocks_per_chunk=blocks_per_chunk,
            layer_refs_per_group=kv_caches.group_data_refs,
            gpu_to_cpu=False,
            canonical_layout=False,
        )

        safe_eid = engine_id.replace("/", "_")
        self._file_path = os.path.join(
            nvme_dir, f"kv_tp{self._tp_rank}_{safe_eid}.bin"
        )
        stale_removed = _cleanup_stale_nvme_files(
            nvme_dir, self._tp_rank, self._file_path
        )
        if stale_removed:
            logger.info(
                "NVMeOffloadingWorker (rank=%d) removed %d orphaned backing file(s)",
                self._tp_rank,
                stale_removed,
            )
        nvme_total_bytes = self._num_nvme_chunks * self._chunk_stride
        if nvme_bytes_to_use is not None and nvme_total_bytes > nvme_bytes_to_use:
            logger.warning(
                "NVMeOffloadingWorker (rank=%d): backing file size (%d bytes) "
                "exceeds configured budget (%d bytes); check per-tensor page alignment",
                self._tp_rank,
                nvme_total_bytes,
                nvme_bytes_to_use,
            )
        self._fd, self._o_direct = _open_nvme_file(self._file_path, nvme_total_bytes)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            logger.warning(
                "NVMeOffloadingWorker (rank=%d): flock failed on %s: %s",
                self._tp_rank,
                self._file_path,
                exc,
            )

        self._slots = _StagingSlotPool(self._num_staging)
        self._io_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._n_io_threads,
            thread_name_prefix=f"nvme-kv-tp{self._tp_rank}",
        )
        self._coord_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix=f"nvme-coord-tp{self._tp_rank}",
        )

        # In-flight tracking (main-thread dicts + thread-safe queues)
        # Wave-based streaming: each logical job_id splits into waves <= wave_cap
        # so NVMe O_DIRECT reads/writes overlap with GPU DMA across waves.
        max_wave_cap = max(8, self._num_staging // 2)
        wave_env = os.environ.get("SPARK_NVME_WAVE_CAP")
        req_wave_cap = (
            int(wave_env)
            if wave_env not in (None, "")
            else (int(wave_cap) if wave_cap is not None else 64)
        )
        if req_wave_cap > 0:
            self._wave_cap = max(8, min(req_wave_cap, max_wave_cap))
        else:
            self._wave_cap = max_wave_cap
        self._next_sub_id = 1
        self._job_rem: dict[int, int] = {}
        self._job_ok: dict[int, bool] = {}
        self._job_bytes: dict[int, int] = {}
        self._job_t0: dict[int, float] = {}
        self._pending_gpu_stores: dict[int, tuple[int, list[int], np.ndarray]] = {}
        self._pending_gpu_loads: dict[int, tuple[int, list[int]]] = {}
        self._ready_gpu_loads: queue.SimpleQueue[
            tuple[int, int, list[int], GPULoadStoreSpec, bool]
        ] = queue.SimpleQueue()
        self._wave_done: queue.SimpleQueue[tuple[int, bool]] = queue.SimpleQueue()
        self._finished: queue.SimpleQueue[TransferResult] = queue.SimpleQueue()
        self._active_jobs: set[int] = set()
        self._active_lock = threading.Lock()

        logger.info(
            "NVMeOffloadingWorker ready (rank=%d, file=%s, O_DIRECT=%s, "
            "nvme=%.2f GiB [%d chunks], staging=%.2f MiB [%d slots], "
            "chunk_stride=%d B, pinned=%s, threads=%d)",
            self._tp_rank,
            self._file_path,
            self._o_direct,
            nvme_total_bytes / (1 << 30),
            self._num_nvme_chunks,
            staging_total / (1 << 20),
            self._num_staging,
            self._chunk_stride,
            self._pinned,
            self._n_io_threads,
        )

    def _pwrite_chunk(
        self, slot: int, nvme_id: int, slices: list[tuple[int, int]]
    ) -> None:
        stride = self._chunk_stride
        for g_off, g_len in slices:
            buf_base = slot * stride + g_off
            buf = self._staging_mv[buf_base : buf_base + g_len]
            file_off = int(nvme_id) * stride + g_off
            written = 0
            while written < g_len:
                n = os.pwrite(self._fd, buf[written:], file_off + written)
                if n <= 0:
                    raise OSError(f"Short pwrite at offset {file_off + written}")
                written += n

    def _pread_chunk(
        self, slot: int, nvme_id: int, slices: list[tuple[int, int]]
    ) -> None:
        stride = self._chunk_stride
        for g_off, g_len in slices:
            buf_base = slot * stride + g_off
            buf = self._staging_mv[buf_base : buf_base + g_len]
            file_off = int(nvme_id) * stride + g_off
            read_total = 0
            while read_total < g_len:
                n = os.preadv(self._fd, [buf[read_total:]], file_off + read_total)
                if n <= 0:
                    raise OSError(f"Short preadv at offset {file_off + read_total}")
                read_total += n

    def _expand_group_ranges(
        self, gpu_spec: GPULoadStoreSpec, count: int
    ) -> list[list[tuple[int, int]]]:
        """Map each chunk index in [0, count) to its group's list of (off, len)."""
        full = [(0, self._chunk_stride)]
        if self._blocks_per_chunk != 1 or not gpu_spec.group_sizes:
            return [full] * count
        out: list[list[tuple[int, int]]] = []
        for g_idx, gs in enumerate(gpu_spec.group_sizes):
            if gs > 0:
                sl = self._group_io_slices[g_idx]
                out.extend([sl] * gs)
        if len(out) != count:
            return [full] * count
        return out

    def _run_nvme_writes(
        self,
        job_id: int,
        slots: list[int],
        nvme_ids: np.ndarray,
        ranges: list[list[tuple[int, int]]],
    ) -> None:
        ok = True
        try:
            if len(slots) <= 2:
                for s, nid, sl in zip(slots, nvme_ids, ranges):
                    if sl:
                        self._pwrite_chunk(s, int(nid), sl)
            else:
                futs = [
                    self._io_pool.submit(self._pwrite_chunk, s, int(nid), sl)
                    for s, nid, sl in zip(slots, nvme_ids, ranges)
                    if sl
                ]
                for f in futs:
                    f.result()
        except Exception:
            logger.exception("NVMe store failed for job_id=%d", job_id)
            ok = False
        finally:
            self._slots.release(slots)
            self._wave_done.put((job_id, ok))

    def _run_nvme_reads(
        self,
        job_id: int,
        sub_id: int,
        slots: list[int],
        nvme_ids: np.ndarray,
        ranges: list[list[tuple[int, int]]],
        dst_spec: GPULoadStoreSpec,
    ) -> None:
        ok = True
        try:
            if len(slots) <= 2:
                for s, nid, sl in zip(slots, nvme_ids, ranges):
                    if sl:
                        self._pread_chunk(s, int(nid), sl)
            else:
                futs = [
                    self._io_pool.submit(self._pread_chunk, s, int(nid), sl)
                    for s, nid, sl in zip(slots, nvme_ids, ranges)
                    if sl
                ]
                for f in futs:
                    f.result()
        except Exception:
            logger.exception("NVMe load failed for job_id=%d", job_id)
            ok = False
        self._ready_gpu_loads.put((job_id, sub_id, slots, dst_spec, ok))

    def _complete_wave(self, job_id: int, ok: bool) -> None:
        if job_id not in self._job_rem:
            return
        if not ok:
            self._job_ok[job_id] = False
        self._job_rem[job_id] -= 1
        if self._job_rem[job_id] == 0:
            self._job_rem.pop(job_id)
            job_ok = self._job_ok.pop(job_id, True)
            nbytes = self._job_bytes.pop(job_id, 0)
            elapsed = time.perf_counter() - self._job_t0.pop(job_id, time.perf_counter())
            self._finished.put(
                TransferResult(
                    job_id=job_id,
                    success=job_ok,
                    transfer_size=nbytes,
                    transfer_time=elapsed,
                )
            )
            with self._active_lock:
                self._active_jobs.discard(job_id)

    def _pump(self) -> None:
        """Advance completed GPU->staging stores and NVMe->staging loads."""
        # 1. Completed GPU -> staging stores -> submit to NVMe write pool
        for res in self._store_handler.get_finished():
            info = self._pending_gpu_stores.pop(res.job_id, None)
            if info is None:
                continue
            job_id, slots, nvme_ids, ranges = info
            if not res.success:
                self._slots.release(slots)
                self._complete_wave(job_id, False)
                continue
            self._coord_pool.submit(
                self._run_nvme_writes, job_id, slots, nvme_ids, ranges
            )

        # 2. Completed NVMe writes -> decrement job wave counter
        while True:
            try:
                job_id, ok = self._wave_done.get_nowait()
            except queue.Empty:
                break
            self._complete_wave(job_id, ok)

        # 3. Completed NVMe -> staging reads -> enqueue staging -> GPU on main thread
        while True:
            try:
                job_id, sub_id, slots, dst_spec, ok = self._ready_gpu_loads.get_nowait()
            except queue.Empty:
                break
            if not ok:
                self._slots.release(slots)
                self._complete_wave(job_id, False)
                continue
            self._pending_gpu_loads[sub_id] = (job_id, slots)
            submitted = self._load_handler.transfer_async(
                sub_id, CPULoadStoreSpec(slots), dst_spec
            )
            if not submitted:
                self._pending_gpu_loads.pop(sub_id, None)
                self._slots.release(slots)
                self._complete_wave(job_id, False)

        # 4. Completed staging -> GPU loads -> release slots & decrement counter
        for res in self._load_handler.get_finished():
            info = self._pending_gpu_loads.pop(res.job_id, None)
            if info is None:
                continue
            job_id, slots = info
            self._slots.release(slots)
            self._complete_wave(job_id, res.success)

    def _alloc_sub_id(self) -> int:
        sid = self._next_sub_id
        self._next_sub_id += 1
        return sid

    @override
    def submit_store(
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)
        nvme_ids = dst_spec.block_ids.copy()
        count = len(nvme_ids)
        if count == 0:
            self._finished.put(TransferResult(job_id=job_id, success=True))
            return True
        if count > self._wave_cap and self._blocks_per_chunk != 1:
            logger.warning(
                "NVMe store job %d needs %d slots > wave_cap %d (bpc=%d); dropping",
                job_id,
                count,
                self._wave_cap,
                self._blocks_per_chunk,
            )
            return False

        all_ranges = self._expand_group_ranges(src_spec, count)
        n_waves = cdiv(count, self._wave_cap)
        self._job_rem[job_id] = n_waves
        self._job_ok[job_id] = True
        self._job_bytes[job_id] = sum(gl for sl in all_ranges for _, gl in sl)
        self._job_t0[job_id] = time.perf_counter()
        with self._active_lock:
            self._active_jobs.add(job_id)

        for w in range(n_waves):
            s = w * self._wave_cap
            e = min(count, s + self._wave_cap)
            sub_nvme = nvme_ids[s:e]
            sub_ranges = all_ranges[s:e]
            sub_gpu = (
                src_spec if n_waves == 1 else _slice_gpu_spec_1to1(src_spec, s, e)
            )
            # Pump until enough staging slots are available
            while True:
                self._pump()
                with self._slots._cond:
                    if len(self._slots._free) >= (e - s):
                        slots = [self._slots._free.popleft() for _ in range(e - s)]
                        break
                time.sleep(0.0005)
            sub_id = self._alloc_sub_id()
            self._pending_gpu_stores[sub_id] = (job_id, slots, sub_nvme, sub_ranges)
            ok = self._store_handler.transfer_async(
                sub_id, sub_gpu, CPULoadStoreSpec(slots)
            )
            if not ok:
                self._pending_gpu_stores.pop(sub_id, None)
                self._slots.release(slots)
                self._complete_wave(job_id, False)
        return True

    @override
    def submit_load(
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec
    ) -> bool:
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        nvme_ids = src_spec.block_ids.copy()
        count = len(nvme_ids)
        if count == 0:
            self._finished.put(TransferResult(job_id=job_id, success=True))
            return True
        if count > self._wave_cap and self._blocks_per_chunk != 1:
            logger.warning(
                "NVMe load job %d needs %d slots > wave_cap %d (bpc=%d); failing",
                job_id,
                count,
                self._wave_cap,
                self._blocks_per_chunk,
            )
            return False

        all_ranges = self._expand_group_ranges(dst_spec, count)
        n_waves = cdiv(count, self._wave_cap)
        self._job_rem[job_id] = n_waves
        self._job_ok[job_id] = True
        self._job_bytes[job_id] = sum(gl for sl in all_ranges for _, gl in sl)
        self._job_t0[job_id] = time.perf_counter()
        with self._active_lock:
            self._active_jobs.add(job_id)

        for w in range(n_waves):
            s = w * self._wave_cap
            e = min(count, s + self._wave_cap)
            sub_nvme = nvme_ids[s:e]
            sub_ranges = all_ranges[s:e]
            sub_gpu = (
                dst_spec if n_waves == 1 else _slice_gpu_spec_1to1(dst_spec, s, e)
            )
            while True:
                self._pump()
                with self._slots._cond:
                    if len(self._slots._free) >= (e - s):
                        slots = [self._slots._free.popleft() for _ in range(e - s)]
                        break
                time.sleep(0.0005)
            sub_id = self._alloc_sub_id()
            self._coord_pool.submit(
                self._run_nvme_reads,
                job_id,
                sub_id,
                slots,
                sub_nvme,
                sub_ranges,
                sub_gpu,
            )
        return True

    @override
    def get_finished(self) -> list[TransferResult]:
        self._pump()
        out: list[TransferResult] = []
        while True:
            try:
                out.append(self._finished.get_nowait())
            except queue.Empty:
                break
        return out

    @override
    def wait(self, job_ids: set[int]) -> None:
        while True:
            self._pump()
            with self._active_lock:
                remaining = job_ids & self._active_jobs
            if not remaining:
                break
            time.sleep(0.0005)

    @override
    def shutdown(self) -> None:
        try:
            self._coord_pool.shutdown(wait=True)
            self._io_pool.shutdown(wait=True)
        except Exception:
            logger.exception("Error shutting down NVMe thread pools")
        try:
            self._store_handler.shutdown()
            self._load_handler.shutdown()
        except Exception:
            logger.exception("Error shutting down GPU copy handlers")
        try:
            if self._pinned and current_platform.is_cuda_alike():
                torch.cuda.cudart().cudaHostUnregister(self._staging_2d.data_ptr())
        except Exception:
            pass
        try:
            self._staging_mv.release()
            self._staging_mm.close()
        except Exception:
            pass
        try:
            os.close(self._fd)
        except Exception:
            pass
        try:
            if os.path.exists(self._file_path):
                os.unlink(self._file_path)
        except Exception:
            pass


class NVMeOffloadingManager(CPUOffloadingManager):
    """CPUOffloadingManager with a minimum prompt-token gate for NVMe stores."""

    def __init__(self, *args: Any, min_offload_tokens: int = 0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.min_offload_tokens = int(min_offload_tokens)

    @override
    def prepare_store(
        self,
        keys: Any,
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        if (
            self.min_offload_tokens > 0
            and req_context.num_prompt_tokens > 0
            and req_context.num_prompt_tokens < self.min_offload_tokens
        ):
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=self._get_load_store_spec([], []),
                evicted_keys=[],
            )
        return super().prepare_store(keys, req_context)


class NVMeOffloadingSpec(OffloadingSpec):
    """Per-worker O_DIRECT NVMe offloading spec for multi-node TP deployments."""

    @classmethod
    @override
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        return CPUOffloadingSpec.build_metric_definitions(extra_config)

    def __init__(self, config: OffloadingConfig) -> None:
        super().__init__(config)
        self.nvme_dir: str = str(self.extra_config.get("nvme_dir", "/kv-offload"))
        self.nvme_bytes_to_use: int = int(
            self.extra_config.get("nvme_bytes_to_use", 128 * (1 << 30))
        )
        self.staging_bytes: int = int(
            self.extra_config.get("staging_bytes", 256 * (1 << 20))
        )
        self.n_io_threads: int = int(self.extra_config.get("n_io_threads", 16))
        self.eviction_policy: str = str(
            self.extra_config.get("eviction_policy", "arc")
        )
        self.min_offload_tokens: int = int(
            self.extra_config.get("min_offload_tokens", 8192)
        )
        raw_wave_cap = self.extra_config.get("wave_cap")
        self.wave_cap: int = (
            int(raw_wave_cap) if raw_wave_cap is not None else 64
        )
        self.cache_policy_module_path: str | None = self.extra_config.get(
            "cache_policy_module_path"
        )
        self._engine_id = config.engine_id

        raw_chunk_bytes = config.worker_kv_bytes_per_block * self.blocks_per_chunk
        if getattr(config, "kv_cache_layout", None) in ("BLHNC", "BLNHC"):
            # Block-outermost packed layout collapses to a single physical tensor.
            num_tensors_upper = 1
        else:
            num_tensors_upper = max(
                1, sum(len(g.layer_names) for g in getattr(config, "groups", ()))
            )
        aligned_chunk_bytes = (
            round_up(raw_chunk_bytes, _PAGE_ALIGN)
            + (num_tensors_upper - 1) * _PAGE_ALIGN
            if raw_chunk_bytes > 0
            else 0
        )
        self.num_chunks = (
            self.nvme_bytes_to_use // aligned_chunk_bytes
            if aligned_chunk_bytes > 0
            else 0
        )
        self._manager: OffloadingManager | None = None
        self._worker: NVMeOffloadingWorker | None = None

    @override
    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            store_threshold = int(self.extra_config.get("store_threshold", 2))
            max_tracker_size = int(self.extra_config.get("max_tracker_size", 256_000))
            self._manager = NVMeOffloadingManager(
                num_chunks=self.num_chunks,
                cache_policy=self.eviction_policy,
                cache_policy_module_path=self.cache_policy_module_path,
                enable_events=self.kv_events_config.enable_kv_cache_events,
                store_threshold=store_threshold,
                max_tracker_size=max_tracker_size,
                min_offload_tokens=self.min_offload_tokens,
            )
            logger.info(
                "NVMeOffloadingSpec manager initialized: %d NVMe chunks "
                "(%.1f GiB/rank, policy=%s, store_threshold=%d, min_offload_tokens=%d)",
                self.num_chunks,
                self.nvme_bytes_to_use / (1 << 30),
                self.eviction_policy,
                store_threshold,
                self.min_offload_tokens,
            )
        return self._manager

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            self._worker = NVMeOffloadingWorker(
                kv_caches=kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_nvme_chunks=self.num_chunks,
                nvme_dir=self.nvme_dir,
                engine_id=self._engine_id,
                staging_bytes=self.staging_bytes,
                n_io_threads=self.n_io_threads,
                wave_cap=self.wave_cap,
                nvme_bytes_to_use=self.nvme_bytes_to_use,
            )
        return self._worker
