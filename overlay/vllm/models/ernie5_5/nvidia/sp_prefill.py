# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel (SP) prefill context for ERNIE 5.5 TP > 1.

During long eager prefills (``num_tokens > SP_MIN_TOKENS``), row-wise ops
(mHC pre/post/head, norms, MoE latent_norm + fc2_latent_proj + shared add) run
on ``L = ceil(T / tp_size)`` local rows per rank. Attention and MoE experts
all-gather ``x`` to ``T`` rows and reduce-scatter their TP partials back to
``L`` rows, eliminating redundant row-wise work and halving MoE collective
bytes (``reduce_scatter([Tp, 6144])`` instead of ``all_reduce([T, 6144])``).
Decode steps (``<= 256`` tokens, CUDA-graphed) never enter SP.
"""

from __future__ import annotations

import atexit
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import functools
import os
from typing import Any, Iterator

import torch
import torch.nn.functional as F

from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.logger import init_logger
from vllm.triton_utils import tl, tldevice, triton

logger = init_logger(__name__)

# 80 MiB per slot covers 16K HCA VHA SendRecv (67+ MiB) and SP FP8 gather.
SP_ASYNC_ROCE_SLOT_BYTES = 80 * 1024 * 1024
SP_ASYNC_ROCE_TIMEOUT_NS = 5_000_000_000
_USE_SM121_UNPACK_SLOT = (
    os.environ.get("SPARK_ERNIE_SM121_UNPACK_SLOT", "0").strip() != "0"
)


def _alloc_tma_scale(m: int, cols: int, device: torch.device) -> torch.Tensor:
    """Allocate col-major ``(m, cols)`` int32 UE8M0 scale with 16B-aligned zeroed tail."""
    tma_m = ((m + 3) // 4) * 4
    buf = torch.empty((cols, tma_m), dtype=torch.int32, device=device)
    if m < tma_m:
        buf[:, m:].zero_()
    return buf.transpose(0, 1)[:m]


@triton.jit
def _doorbell_kernel(out_ptr, ctrl_addr, slot_nbytes_addr, seq, nbytes):
    """System-scope L2 flush + 3-word host proxy doorbell (1 thread, ~2 us)."""
    v = tl.inline_asm_elementwise(
        "fence.sc.sys;\n\t"
        "st.relaxed.sys.global.u32 [$1 + 4], $3;\n\t"
        "st.relaxed.sys.global.u32 [$2], $3;\n\t"
        "fence.sc.sys;\n\t"
        "st.relaxed.sys.global.u32 [$1], $4;\n\t"
        "mov.u32 $0, 0;",
        "=r,l,l,r,r",
        [
            tl.cast(ctrl_addr, tl.int64),
            tl.cast(slot_nbytes_addr, tl.int64),
            nbytes,
            seq,
        ],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.store(out_ptr, v)


@triton.jit
def _wait_bounded_kernel(err_ptr, f0_addr, f1_addr, seq, TIMEOUT_NS: tl.constexpr):
    """Bounded system-scope wait on up to 2 HCA stripe completion flags."""
    rc = tl.inline_asm_elementwise(
        f"{{\n\t"
        f".reg .pred %pw, %pt;\n\t"
        f".reg .u64 %t0, %tn, %dt;\n\t"
        f".reg .u32 %v;\n\t"
        f"mov.u64 %t0, %globaltimer;\n\t"
        f"mov.u32 $0, 0;\n\t"
        f"L_w0:\n\t"
        f"ld.relaxed.sys.global.u32 %v, [$1];\n\t"
        f"setp.eq.u32 %pw, %v, $3;\n\t"
        f"@%pw bra L_w1;\n\t"
        f"mov.u64 %tn, %globaltimer;\n\t"
        f"sub.u64 %dt, %tn, %t0;\n\t"
        f"setp.gt.u64 %pt, %dt, {TIMEOUT_NS};\n\t"
        f"@%pt mov.u32 $0, 1;\n\t"
        f"@%pt bra L_exit;\n\t"
        f"bra L_w0;\n\t"
        f"L_w1:\n\t"
        f"ld.relaxed.sys.global.u32 %v, [$2];\n\t"
        f"setp.eq.u32 %pw, %v, $3;\n\t"
        f"@%pw bra L_ok;\n\t"
        f"mov.u64 %tn, %globaltimer;\n\t"
        f"sub.u64 %dt, %tn, %t0;\n\t"
        f"setp.gt.u64 %pt, %dt, {TIMEOUT_NS};\n\t"
        f"@%pt mov.u32 $0, 2;\n\t"
        f"@%pt bra L_exit;\n\t"
        f"bra L_w1;\n\t"
        f"L_ok:\n\t"
        f"fence.sc.sys;\n\t"
        f"L_exit:\n\t"
        f"}}",
        "=r,l,l,r",
        [tl.cast(f0_addr, tl.int64), tl.cast(f1_addr, tl.int64), seq],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.store(err_ptr, rc)


@triton.jit
def _copy_sys_to_gpu_v4_kernel(recv_addr, dst_ptr, n_packs, BLOCK: tl.constexpr):
    """16-byte system-scope staging from NIC recv_slot into cached GPU scratch."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_packs
    s_safe = tl.where(m, recv_addr + offs * 16, recv_addr)
    d_safe = tl.where(m, dst_ptr.to(tl.int64) + offs * 16, dst_ptr.to(tl.int64))
    _ = tl.inline_asm_elementwise(
        "{\n\t"
        ".reg .pred %pm;\n\t"
        ".reg .u32 %w0, %w1, %w2, %w3;\n\t"
        "setp.ne.u32 %pm, $3, 0;\n\t"
        "@%pm ld.relaxed.sys.global.v4.u32 {%w0, %w1, %w2, %w3}, [$1];\n\t"
        "@%pm st.global.v4.u32 [$2], {%w0, %w1, %w2, %w3};\n\t"
        "mov.u32 $0, 0;\n\t"
        "}",
        "=r,l,l,r",
        [s_safe, d_safe, m.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


_VHA_GPU_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}


class _PtrView:
    def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str) -> None:
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": typestr,
            "data": (ptr, False),
            "version": 3,
        }


def ptr_as_cuda_tensor(
    ptr: int, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Wrap a unified-memory / CUDA pointer as a zero-copy ``torch.Tensor``."""
    if dtype == torch.bfloat16:
        return torch.as_tensor(_PtrView(ptr, shape, "<u2"), device=device).view(
            torch.bfloat16
        )
    if dtype == torch.float16:
        return torch.as_tensor(_PtrView(ptr, shape, "<f2"), device=device)
    if dtype == torch.float32:
        return torch.as_tensor(_PtrView(ptr, shape, "<f4"), device=device)
    if dtype == torch.uint8:
        return torch.as_tensor(_PtrView(ptr, shape, "|u1"), device=device)
    if dtype == torch.float8_e4m3fn:
        return torch.as_tensor(_PtrView(ptr, shape, "|u1"), device=device).view(
            torch.float8_e4m3fn
        )
    raise TypeError(f"Unsupported ptr_as_cuda_tensor dtype: {dtype}")


def get_vha_gpu_scratch(
    scratch_idx: int, min_bytes: int, device: torch.device
) -> torch.Tensor:
    """Return a 16B-aligned transient GPU uint8 scratch buffer for eager SP prefill."""
    del scratch_idx
    alloc_bytes = ((min_bytes + 15) // 16) * 16
    return torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)


def stage_gpu_to_send_slot(src: torch.Tensor, send_addr: int, nbytes: int) -> None:
    """Coalesced 16-byte v4.u32 copy from GPU buffer into pinned RDMA send_slot."""
    n_packs = nbytes // 16
    if n_packs > 0:
        from .sm121_ops import has_sm121_op

        if (
            src.is_contiguous()
            and (src.data_ptr() & 15) == 0
            and (send_addr & 15) == 0
            and has_sm121_op("roce_stage_v4")
        ):
            torch.ops.ernie55_sm121.roce_stage_v4(src, int(send_addr), int(n_packs))
            return
        _stage_v4_ptx_kernel[(triton.cdiv(n_packs, 512),)](
            src, send_addr, n_packs, BLOCK=512, num_warps=8
        )


def copy_recv_slot_into_gpu(recv_addr: int, dst: torch.Tensor, n_packs: int) -> None:
    """Coalesced 16-byte system-scope v4.u32 copy from NIC recv_slot into preallocated GPU dst."""
    if n_packs > 0:
        from .sm121_ops import has_sm121_op

        if (
            dst.is_contiguous()
            and (dst.data_ptr() & 15) == 0
            and (recv_addr & 15) == 0
            and has_sm121_op("roce_copy_sys_to_gpu_v4")
        ):
            torch.ops.ernie55_sm121.roce_copy_sys_to_gpu_v4(
                int(recv_addr), dst, int(n_packs)
            )
            return
        _copy_sys_to_gpu_v4_kernel[(triton.cdiv(n_packs, 512),)](
            recv_addr, dst, n_packs, BLOCK=512, num_warps=8
        )


def add_recv_slot_bf16_into_gpu(
    mine: torch.Tensor, recv_addr: int, out: torch.Tensor, n_packs: int
) -> None:
    """Coalesced 16-byte system-scope BF16x2 vector sum of `mine` + NIC `recv_slot` into `out`."""
    if n_packs > 0:
        from .sm121_ops import has_sm121_op

        if (
            mine.is_contiguous()
            and out.is_contiguous()
            and mine.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and (mine.data_ptr() & 15) == 0
            and (out.data_ptr() & 15) == 0
            and (recv_addr & 15) == 0
            and has_sm121_op("roce_add_sys_bf16_v4")
        ):
            torch.ops.ernie55_sm121.roce_add_sys_bf16_v4(
                mine, int(recv_addr), out, int(n_packs)
            )
            return
        _add_v4_bf16_kernel[(triton.cdiv(n_packs, 512),)](
            mine, recv_addr, out, n_packs, BLOCK=512, num_warps=8
        )


def copy_recv_slot_to_gpu(
    recv_addr: int, nbytes: int, device: torch.device, scratch_idx: int = 0
) -> torch.Tensor:
    """Coalesced 16-byte system-scope v4.u32 copy from NIC recv_slot to GPU scratch."""
    dst = get_vha_gpu_scratch(scratch_idx, nbytes, device)
    n_packs = nbytes // 16
    copy_recv_slot_into_gpu(recv_addr, dst, n_packs)
    return dst


@triton.jit
def _stage_v4_ptx_kernel(src_ptr, send_addr, n_packs, BLOCK: tl.constexpr):
    """16-byte vectorized cached stage into pinned unified send_slot."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_packs
    s_safe = tl.where(m, src_ptr.to(tl.int64) + offs * 16, src_ptr.to(tl.int64))
    d_safe = tl.where(m, send_addr + offs * 16, send_addr)
    _ = tl.inline_asm_elementwise(
        "{\n\t"
        ".reg .pred %pm;\n\t"
        ".reg .u32 %w0, %w1, %w2, %w3;\n\t"
        "setp.ne.u32 %pm, $3, 0;\n\t"
        "@%pm ld.global.v4.u32 {%w0, %w1, %w2, %w3}, [$1];\n\t"
        "@%pm st.global.v4.u32 [$2], {%w0, %w1, %w2, %w3};\n\t"
        "mov.u32 $0, 0;\n\t"
        "}",
        "=r,l,l,r",
        [s_safe, d_safe, m.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _pack_mxfp8_scores_slot_kernel(
    val_mine_ptr,
    sf_mine_ptr,
    sc_local_ptr,
    sc_mine_dst_ptr,
    send_addr,
):
    """Pack [MXFP8 val (2048B) | sf (64B) | scores_f16 (1024B)] via 16B v4.u32 + copy own scores."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 256).to(tl.int64)
    m = offs < 196
    is_val = offs < 128
    is_sf = (offs >= 128) & (offs < 132)
    is_sc = (offs >= 132) & (offs < 196)

    val_base = val_mine_ptr.to(tl.int64) + row * 2048
    sf_base = sf_mine_ptr.to(tl.int64) + row * 64
    sc_src_base = sc_local_ptr.to(tl.int64) + row * 1024
    sc_dst_base = sc_mine_dst_ptr.to(tl.int64) + row * 1024
    slot_base = send_addr + row * 3136

    src_addr = tl.where(
        is_val,
        val_base + offs * 16,
        tl.where(
            is_sf,
            sf_base + (offs - 128) * 16,
            tl.where(is_sc, sc_src_base + (offs - 132) * 16, val_base),
        ),
    )
    slot_dst = tl.where(m, slot_base + offs * 16, slot_base)
    sc_dst = tl.where(is_sc, sc_dst_base + (offs - 132) * 16, sc_dst_base)

    _ = tl.inline_asm_elementwise(
        "{\n\t"
        ".reg .pred %pm, %psc;\n\t"
        ".reg .u32 %w0, %w1, %w2, %w3;\n\t"
        "setp.ne.u32 %pm, $4, 0;\n\t"
        "setp.ne.u32 %psc, $5, 0;\n\t"
        "@%pm ld.global.v4.u32 {%w0, %w1, %w2, %w3}, [$1];\n\t"
        "@%pm st.global.v4.u32 [$2], {%w0, %w1, %w2, %w3};\n\t"
        "@%psc st.global.v4.u32 [$3], {%w0, %w1, %w2, %w3};\n\t"
        "mov.u32 $0, 0;\n\t"
        "}",
        "=r,l,l,l,r,r",
        [src_addr, slot_dst, sc_dst, m.to(tl.int32), is_sc.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _unpack_mxfp8_scores_slot_kernel(
    recv_addr,
    val_peer_ptr,
    sf_peer_ptr,
    sc_peer_ptr,
):
    """Unpack peer [MXFP8 val (2048B) | sf (64B) | scores_f16 (1024B)] via 1D contiguous ld.relaxed.sys.v4.u32."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 256).to(tl.int64)
    m = offs < 196
    is_val = offs < 128
    is_sf = (offs >= 128) & (offs < 132)
    is_sc = (offs >= 132) & (offs < 196)

    slot_base = recv_addr + row * 3136
    val_base = val_peer_ptr.to(tl.int64) + row * 2048
    sf_base = sf_peer_ptr.to(tl.int64) + row * 64
    sc_base = sc_peer_ptr.to(tl.int64) + row * 1024

    slot_src = tl.where(m, slot_base + offs * 16, slot_base)
    dst_addr = tl.where(
        is_val,
        val_base + offs * 16,
        tl.where(
            is_sf,
            sf_base + (offs - 128) * 16,
            tl.where(is_sc, sc_base + (offs - 132) * 16, val_base),
        ),
    )

    _ = tl.inline_asm_elementwise(
        "{\n\t"
        ".reg .pred %pm;\n\t"
        ".reg .u32 %w0, %w1, %w2, %w3;\n\t"
        "setp.ne.u32 %pm, $3, 0;\n\t"
        "@%pm ld.relaxed.sys.global.v4.u32 {%w0, %w1, %w2, %w3}, [$1];\n\t"
        "@%pm st.global.v4.u32 [$2], {%w0, %w1, %w2, %w3};\n\t"
        "mov.u32 $0, 0;\n\t"
        "}",
        "=r,l,l,r",
        [slot_src, dst_addr, m.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _add_v4_bf16_kernel(mine_ptr, recv_addr, out_ptr, n_packs, BLOCK: tl.constexpr):
    """16-byte system-scope load of NIC-written recv_slot + BF16x2 vector sum."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_packs
    m_safe = tl.where(m, mine_ptr.to(tl.int64) + offs * 16, mine_ptr.to(tl.int64))
    r_safe = tl.where(m, recv_addr + offs * 16, recv_addr)
    o_safe = tl.where(m, out_ptr.to(tl.int64) + offs * 16, out_ptr.to(tl.int64))
    _ = tl.inline_asm_elementwise(
        "{\n\t"
        ".reg .pred %pm;\n\t"
        ".reg .b32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3, %c0, %c1, %c2, %c3;\n\t"
        "setp.ne.u32 %pm, $4, 0;\n\t"
        "@%pm ld.global.v4.u32 {%a0, %a1, %a2, %a3}, [$1];\n\t"
        "@%pm ld.relaxed.sys.global.v4.u32 {%b0, %b1, %b2, %b3}, [$2];\n\t"
        "@%pm add.rn.bf16x2 %c0, %a0, %b0;\n\t"
        "@%pm add.rn.bf16x2 %c1, %a1, %b1;\n\t"
        "@%pm add.rn.bf16x2 %c2, %a2, %b2;\n\t"
        "@%pm add.rn.bf16x2 %c3, %a3, %b3;\n\t"
        "@%pm st.global.v4.u32 [$3], {%c0, %c1, %c2, %c3};\n\t"
        "mov.u32 $0, 0;\n\t"
        "}",
        "=r,l,l,l,r",
        [m_safe, r_safe, o_safe, m.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _quant_pack_fp8_dbo_kernel(
    x_ptr,
    e_ptr,
    out_addr,
    q_mine_ptr,
    s_mine_ptr,
    e_out_ptr,
    x_stride_row,
    s_mine_stride_col,
    my_rows,
    my_e_offset,
    H: tl.constexpr,
    S_COLS: tl.constexpr,
    E_W: tl.constexpr,
    OUT_W: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    EPS: tl.constexpr,
):
    """Single-pass FP8 quant+pack writing BOTH RDMA send_slot and own (q_mine, s_mine)."""
    row = tl.program_id(0).to(tl.int64)
    x_base = x_ptr + row * x_stride_row
    out_base = tl.cast(out_addr, tl.int64)
    out_q_u8 = tl.cast(out_base, tl.pointer_type(tl.float8e4nv)) + row * (OUT_W * 4)
    out_i32 = tl.cast(out_base, tl.pointer_type(tl.int32)) + row * OUT_W
    is_valid_mine = row < my_rows
    qm_base = q_mine_ptr + row * H
    q_w: tl.constexpr = H // 4
    offs = tl.arange(0, 128)
    for sg in tl.static_range(0, S_COLS):
        packed_s = tl.full((), 0, dtype=tl.int32)
        for sub in tl.static_range(0, 4):
            g = sg * 4 + sub
            c = g * 128 + offs
            xv = tl.load(x_base + c).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(xv), axis=0), EPS)
            scale_raw = amax / FP8_MAX
            bits = scale_raw.to(tl.int32, bitcast=True)
            mant = bits & 0x7FFFFF
            exp = (bits >> 23) & 0xFF
            exp = tl.minimum(tl.where(mant != 0, exp + 1, exp), 254)
            scale_pow2 = (exp << 23).to(tl.float32, bitcast=True)
            q = tl.clamp(xv / scale_pow2, FP8_MIN, FP8_MAX).to(tl.float8e4nv)
            tl.store(out_q_u8 + c, q)
            if is_valid_mine:
                tl.store(qm_base + c, q)
            packed_s = packed_s | ((exp & 0xFF) << (sub * 8))
        tl.store(out_i32 + q_w + sg, packed_s)
        if is_valid_mine:
            tl.store(s_mine_ptr + sg * s_mine_stride_col + row, packed_s)
    if HAS_EXTRA:
        e_base = e_ptr + row * E_W
        e_dst = e_out_ptr + (row + my_e_offset) * E_W
        for off in tl.static_range(0, E_W, 256):
            idx = off + tl.arange(0, 256)
            m = idx < E_W
            ev = tl.load(e_base + idx, mask=m)
            tl.store(out_i32 + q_w + S_COLS + idx, ev, mask=m)
            if is_valid_mine:
                tl.store(e_dst + idx, ev, mask=m)


@triton.jit
def _quant_pack_fp8_slot_kernel(
    x_ptr,
    e_ptr,
    out_addr,
    x_stride_row,
    H: tl.constexpr,
    S_COLS: tl.constexpr,
    E_W: tl.constexpr,
    OUT_W: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    EPS: tl.constexpr,
):
    """Fused 1x128 UE8M0 FP8 quant + pack directly into pinned RDMA send_slot."""
    row = tl.program_id(0).to(tl.int64)
    x_base = x_ptr + row * x_stride_row
    out_base = tl.cast(out_addr, tl.int64)
    out_q_u8 = tl.cast(out_base, tl.pointer_type(tl.float8e4nv)) + row * (OUT_W * 4)
    out_i32 = tl.cast(out_base, tl.pointer_type(tl.int32)) + row * OUT_W
    q_w: tl.constexpr = H // 4
    offs = tl.arange(0, 128)
    for sg in tl.static_range(0, S_COLS):
        packed_s = tl.full((), 0, dtype=tl.int32)
        for sub in tl.static_range(0, 4):
            g = sg * 4 + sub
            c = g * 128 + offs
            xv = tl.load(x_base + c).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(xv), axis=0), EPS)
            scale_raw = amax / FP8_MAX
            bits = scale_raw.to(tl.int32, bitcast=True)
            mant = bits & 0x7FFFFF
            exp = (bits >> 23) & 0xFF
            exp = tl.minimum(tl.where(mant != 0, exp + 1, exp), 254)
            scale_pow2 = (exp << 23).to(tl.float32, bitcast=True)
            q = tl.clamp(xv / scale_pow2, FP8_MIN, FP8_MAX).to(tl.float8e4nv)
            tl.store(out_q_u8 + c, q)
            packed_s = packed_s | ((exp & 0xFF) << (sub * 8))
        tl.store(out_i32 + q_w + sg, packed_s)
    if HAS_EXTRA:
        e_base = e_ptr + row * E_W
        for off in tl.static_range(0, E_W, 256):
            idx = off + tl.arange(0, 256)
            m = idx < E_W
            tl.store(
                out_i32 + q_w + S_COLS + idx,
                tl.load(e_base + idx, mask=m),
                mask=m,
            )


@triton.jit
def _unpack_fp8_gather_slots_kernel(
    send_addr,
    recv_addr,
    q_ptr,
    s_ptr,
    e_ptr,
    local_rows,
    s_stride_col,
    row_offset,
    IS_RANK0: tl.constexpr,
    Q_W: tl.constexpr,
    S_W: tl.constexpr,
    E_W: tl.constexpr,
    IN_W: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    PACK_BLOCK: tl.constexpr,
):
    """Unpack own rows from L2-hot send_slot and peer rows via system-scope recv_slot."""
    row = tl.program_id(0).to(tl.int64) + row_offset
    q_byte_base = q_ptr.to(tl.int64) + row * (Q_W * 4)
    is_mine = (row < local_rows) if IS_RANK0 else (row >= local_rows)
    slot_row = tl.where(
        is_mine,
        row if IS_RANK0 else (row - local_rows),
        (row - local_rows) if IS_RANK0 else row,
    )
    if is_mine:
        in_base = (
            tl.cast(tl.cast(send_addr, tl.int64), tl.pointer_type(tl.int32))
            + slot_row * IN_W
        )
        q_i32_base = q_ptr + row * Q_W
        for off in tl.static_range(0, Q_W, PACK_BLOCK * 4):
            idx = off + tl.arange(0, PACK_BLOCK * 4)
            m = idx < Q_W
            tl.store(q_i32_base + idx, tl.load(in_base + idx, mask=m), mask=m)
        s_idx = tl.arange(0, 16)
        s_m = s_idx < S_W
        s_vals = tl.load(in_base + Q_W + s_idx, mask=s_m)
        tl.store(s_ptr + s_idx * s_stride_col + row, s_vals, mask=s_m)
        if HAS_EXTRA:
            e_base = e_ptr + row * E_W
            for off in tl.static_range(0, E_W, PACK_BLOCK * 4):
                idx = off + tl.arange(0, PACK_BLOCK * 4)
                m = idx < E_W
                tl.store(
                    e_base + idx,
                    tl.load(in_base + Q_W + S_W + idx, mask=m),
                    mask=m,
                )
    else:
        row_byte_base = recv_addr + slot_row * (IN_W * 4)
        q_packs: tl.constexpr = Q_W // 4
        for p_off in tl.static_range(0, q_packs, PACK_BLOCK):
            p_idx = p_off + tl.arange(0, PACK_BLOCK)
            pm = p_idx < q_packs
            s_a = row_byte_base + p_idx.to(tl.int64) * 16
            d_a = q_byte_base + p_idx.to(tl.int64) * 16
            _ = tl.inline_asm_elementwise(
                "{\n\t"
                ".reg .pred %pm;\n\t"
                ".reg .u32 %w0, %w1, %w2, %w3;\n\t"
                "setp.ne.u32 %pm, $3, 0;\n\t"
                "@%pm ld.relaxed.sys.global.v4.u32 {%w0, %w1, %w2, %w3}, [$1];\n\t"
                "@%pm st.global.v4.u32 [$2], {%w0, %w1, %w2, %w3};\n\t"
                "mov.u32 $0, 0;\n\t"
                "}",
                "=r,l,l,r",
                [s_a, d_a, pm.to(tl.int32)],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        t_idx = tl.arange(0, PACK_BLOCK)
        sm2 = t_idx < S_W
        s_a2 = row_byte_base + (Q_W + t_idx).to(tl.int64) * 4
        s_d2 = s_ptr.to(tl.int64) + (t_idx.to(tl.int64) * s_stride_col + row) * 4
        _ = tl.inline_asm_elementwise(
            "{\n\t"
            ".reg .pred %pm;\n\t"
            ".reg .u32 %sv;\n\t"
            "setp.ne.u32 %pm, $3, 0;\n\t"
            "@%pm ld.relaxed.sys.global.u32 %sv, [$1];\n\t"
            "@%pm st.global.u32 [$2], %sv;\n\t"
            "mov.u32 $0, 0;\n\t"
            "}",
            "=r,l,l,r",
            [s_a2, s_d2, sm2.to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
        if HAS_EXTRA:
            e_byte_src = row_byte_base + (Q_W + S_W) * 4
            e_byte_dst = e_ptr.to(tl.int64) + row * (E_W * 4)
            e_packs: tl.constexpr = E_W // 4
            for p_off in tl.static_range(0, e_packs, PACK_BLOCK):
                p_idx = p_off + tl.arange(0, PACK_BLOCK)
                pm = p_idx < e_packs
                s_a3 = e_byte_src + p_idx.to(tl.int64) * 16
                d_a3 = e_byte_dst + p_idx.to(tl.int64) * 16
                _ = tl.inline_asm_elementwise(
                    "{\n\t"
                    ".reg .pred %pm;\n\t"
                    ".reg .u32 %w0, %w1, %w2, %w3;\n\t"
                    "setp.ne.u32 %pm, $3, 0;\n\t"
                    "@%pm ld.relaxed.sys.global.v4.u32 {%w0, %w1, %w2, %w3}, [$1];\n\t"
                    "@%pm st.global.v4.u32 [$2], {%w0, %w1, %w2, %w3};\n\t"
                    "mov.u32 $0, 0;\n\t"
                    "}",
                    "=r,l,l,r",
                    [s_a3, d_a3, pm.to(tl.int32)],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
            e_rem: tl.constexpr = E_W - e_packs * 4
            if e_rem > 0:
                rm = t_idx < e_rem
                r_s = e_byte_src + (e_packs * 4 + t_idx).to(tl.int64) * 4
                r_d = e_byte_dst + (e_packs * 4 + t_idx).to(tl.int64) * 4
                _ = tl.inline_asm_elementwise(
                    "{\n\t"
                    ".reg .pred %pm;\n\t"
                    ".reg .u32 %rv;\n\t"
                    "setp.ne.u32 %pm, $3, 0;\n\t"
                    "@%pm ld.relaxed.sys.global.u32 %rv, [$1];\n\t"
                    "@%pm st.global.u32 [$2], %rv;\n\t"
                    "mov.u32 $0, 0;\n\t"
                    "}",
                    "=r,l,l,r",
                    [r_s, r_d, rm.to(tl.int32)],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )


@triton.jit
def _unpack_mine_slot_kernel(
    send_addr,
    q_ptr,
    s_ptr,
    e_ptr,
    s_stride_col,
    e_row_offset,
    Q_W: tl.constexpr,
    S_W: tl.constexpr,
    E_W: tl.constexpr,
    IN_W: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Unpack own valid rows from L2-hot send_slot while RDMA runs in background."""
    row = tl.program_id(0).to(tl.int64)
    in_base = (
        tl.cast(tl.cast(send_addr, tl.int64), tl.pointer_type(tl.int32)) + row * IN_W
    )
    q_base = q_ptr + row * Q_W
    for off in tl.static_range(0, Q_W, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < Q_W
        tl.store(q_base + idx, tl.load(in_base + idx, mask=m), mask=m)
    s_idx = tl.arange(0, 16)
    s_m = s_idx < S_W
    s_vals = tl.load(in_base + Q_W + s_idx, mask=s_m)
    tl.store(s_ptr + s_idx * s_stride_col + row, s_vals, mask=s_m)
    if HAS_EXTRA:
        e_base = e_ptr + (row + e_row_offset) * E_W
        for off in tl.static_range(0, E_W, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < E_W
            tl.store(
                e_base + idx,
                tl.load(in_base + Q_W + S_W + idx, mask=m),
                mask=m,
            )


@triton.jit
def _unpack_peer_slot_kernel(
    recv_addr,
    q_ptr,
    s_ptr,
    e_ptr,
    s_stride_col,
    e_row_offset,
    Q_W: tl.constexpr,
    S_W: tl.constexpr,
    E_W: tl.constexpr,
    IN_W: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    PACK_BLOCK: tl.constexpr,
):
    """Unpack peer valid rows from NIC recv_slot via predicated system-scope v4.u32."""
    row = tl.program_id(0).to(tl.int64)
    row_byte_base = recv_addr + row * (IN_W * 4)
    q_byte_base = q_ptr.to(tl.int64) + row * (Q_W * 4)
    q_packs: tl.constexpr = Q_W // 4
    for p_off in tl.static_range(0, q_packs, PACK_BLOCK):
        p_idx = p_off + tl.arange(0, PACK_BLOCK)
        pm = p_idx < q_packs
        s_a = row_byte_base + p_idx.to(tl.int64) * 16
        d_a = q_byte_base + p_idx.to(tl.int64) * 16
        _ = tl.inline_asm_elementwise(
            "{\n\t"
            ".reg .pred %pm;\n\t"
            ".reg .u32 %w0, %w1, %w2, %w3;\n\t"
            "setp.ne.u32 %pm, $3, 0;\n\t"
            "@%pm ld.relaxed.sys.global.v4.u32 {%w0, %w1, %w2, %w3}, [$1];\n\t"
            "@%pm st.global.v4.u32 [$2], {%w0, %w1, %w2, %w3};\n\t"
            "mov.u32 $0, 0;\n\t"
            "}",
            "=r,l,l,r",
            [s_a, d_a, pm.to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    t_idx = tl.arange(0, PACK_BLOCK)
    sm = t_idx < S_W
    s_a2 = row_byte_base + (Q_W + t_idx).to(tl.int64) * 4
    s_d2 = s_ptr.to(tl.int64) + (t_idx.to(tl.int64) * s_stride_col + row) * 4
    _ = tl.inline_asm_elementwise(
        "{\n\t"
        ".reg .pred %pm;\n\t"
        ".reg .u32 %sv;\n\t"
        "setp.ne.u32 %pm, $3, 0;\n\t"
        "@%pm ld.relaxed.sys.global.u32 %sv, [$1];\n\t"
        "@%pm st.global.u32 [$2], %sv;\n\t"
        "mov.u32 $0, 0;\n\t"
        "}",
        "=r,l,l,r",
        [s_a2, s_d2, sm.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    if HAS_EXTRA:
        e_byte_src = row_byte_base + (Q_W + S_W) * 4
        e_byte_dst = e_ptr.to(tl.int64) + (row + e_row_offset) * (E_W * 4)
        e_packs: tl.constexpr = E_W // 4
        for p_off in tl.static_range(0, e_packs, PACK_BLOCK):
            p_idx = p_off + tl.arange(0, PACK_BLOCK)
            pm = p_idx < e_packs
            s_a3 = e_byte_src + p_idx.to(tl.int64) * 16
            d_a3 = e_byte_dst + p_idx.to(tl.int64) * 16
            _ = tl.inline_asm_elementwise(
                "{\n\t"
                ".reg .pred %pm;\n\t"
                ".reg .u32 %w0, %w1, %w2, %w3;\n\t"
                "setp.ne.u32 %pm, $3, 0;\n\t"
                "@%pm ld.relaxed.sys.global.v4.u32 {%w0, %w1, %w2, %w3}, [$1];\n\t"
                "@%pm st.global.v4.u32 [$2], {%w0, %w1, %w2, %w3};\n\t"
                "mov.u32 $0, 0;\n\t"
                "}",
                "=r,l,l,r",
                [s_a3, d_a3, pm.to(tl.int32)],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        e_rem: tl.constexpr = E_W - e_packs * 4
        if e_rem > 0:
            rm = t_idx < e_rem
            r_s = e_byte_src + (e_packs * 4 + t_idx).to(tl.int64) * 4
            r_d = e_byte_dst + (e_packs * 4 + t_idx).to(tl.int64) * 4
            _ = tl.inline_asm_elementwise(
                "{\n\t"
                ".reg .pred %pm;\n\t"
                ".reg .u32 %rv;\n\t"
                "setp.ne.u32 %pm, $3, 0;\n\t"
                "@%pm ld.relaxed.sys.global.u32 %rv, [$1];\n\t"
                "@%pm st.global.u32 [$2], %rv;\n\t"
                "mov.u32 $0, 0;\n\t"
                "}",
                "=r,l,l,r",
                [r_s, r_d, rm.to(tl.int32)],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )


@triton.jit
def _quant_pack_fp8_gather_kernel(
    x_ptr,
    e_ptr,
    out_ptr,
    x_stride_row,
    H: tl.constexpr,
    S_COLS: tl.constexpr,
    E_W: tl.constexpr,
    OUT_W: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    EPS: tl.constexpr,
):
    """Fused 1x128 UE8M0 FP8 quant + int32 pack into SP all_gather buffer.

    100% bit-exact with ``per_token_group_quant_fp8_packed_for_deepgemm`` +
    ``_pack_fp8_gather_kernel`` while eliminating the intermediate ``q_local``
    and ``s_local`` DRAM round-trips (79 calls/prefill).
    """
    row = tl.program_id(0).to(tl.int64)
    x_base = x_ptr + row * x_stride_row
    out_q_u8 = out_ptr.to(tl.pointer_type(tl.float8e4nv)) + row * (OUT_W * 4)
    out_i32 = out_ptr + row * OUT_W
    q_w: tl.constexpr = H // 4
    offs = tl.arange(0, 128)
    for sg in tl.static_range(0, S_COLS):
        packed_s = tl.full((), 0, dtype=tl.int32)
        for sub in tl.static_range(0, 4):
            g = sg * 4 + sub
            c = g * 128 + offs
            xv = tl.load(x_base + c).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(xv), axis=0), EPS)
            scale_raw = amax / FP8_MAX
            bits = scale_raw.to(tl.int32, bitcast=True)
            mant = bits & 0x7FFFFF
            exp = (bits >> 23) & 0xFF
            exp = tl.minimum(tl.where(mant != 0, exp + 1, exp), 254)
            scale_pow2 = (exp << 23).to(tl.float32, bitcast=True)
            q = tl.clamp(xv / scale_pow2, FP8_MIN, FP8_MAX).to(tl.float8e4nv)
            tl.store(out_q_u8 + c, q)
            packed_s = packed_s | ((exp & 0xFF) << (sub * 8))
        tl.store(out_i32 + q_w + sg, packed_s)
    if HAS_EXTRA:
        e_base = e_ptr + row * E_W
        for off in tl.static_range(0, E_W, 256):
            idx = off + tl.arange(0, 256)
            m = idx < E_W
            tl.store(
                out_i32 + q_w + S_COLS + idx,
                tl.load(e_base + idx, mask=m),
                mask=m,
            )


@triton.jit
def _pack_fp8_gather_kernel(
    q_ptr,
    s_ptr,
    e_ptr,
    out_ptr,
    s_stride_col,
    q_w: tl.constexpr,
    s_w: tl.constexpr,
    e_w: tl.constexpr,
    out_w: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    q_base = q_ptr + row * q_w
    out_base = out_ptr + row * out_w
    # Copy q (int32 words) in coalesced BLOCK-wide chunks.
    for off in tl.static_range(0, q_w, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < q_w
        tl.store(out_base + idx, tl.load(q_base + idx, mask=m), mask=m)
    # Copy col-major s directly into row-major slot (q_w .. q_w + s_w).
    s_idx = tl.arange(0, 16)
    s_m = s_idx < s_w
    s_vals = tl.load(s_ptr + s_idx * s_stride_col + row, mask=s_m)
    tl.store(out_base + q_w + s_idx, s_vals, mask=s_m)
    if HAS_EXTRA:
        e_base = e_ptr + row * e_w
        for off in tl.static_range(0, e_w, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < e_w
            tl.store(
                out_base + q_w + s_w + idx,
                tl.load(e_base + idx, mask=m),
                mask=m,
            )


@triton.jit
def _unpack_fp8_gather_kernel(
    in_ptr,
    q_ptr,
    s_ptr,
    e_ptr,
    s_stride_col,
    q_w: tl.constexpr,
    s_w: tl.constexpr,
    e_w: tl.constexpr,
    in_w: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    in_base = in_ptr + row * in_w
    q_base = q_ptr + row * q_w
    for off in tl.static_range(0, q_w, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < q_w
        tl.store(q_base + idx, tl.load(in_base + idx, mask=m), mask=m)
    # Transpose packed scales directly into TMA-aligned col-major s_full.
    s_idx = tl.arange(0, 16)
    s_m = s_idx < s_w
    s_vals = tl.load(in_base + q_w + s_idx, mask=s_m)
    tl.store(s_ptr + s_idx * s_stride_col + row, s_vals, mask=s_m)
    if HAS_EXTRA:
        e_base = e_ptr + row * e_w
        for off in tl.static_range(0, e_w, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < e_w
            tl.store(
                e_base + idx,
                tl.load(in_base + q_w + s_w + idx, mask=m),
                mask=m,
            )

@triton.jit
def _rs_quant_peer_kernel(
    x_ptr,
    q_ptr,
    sc_ptr,
    x_stride_row,
    H: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # Quantize peer's slice [L, H] BF16 -> packed [L, H + 4*NUM_BLOCKS] uint8
    # in GROUP=4 x 128 = 512-element coalesced tiles (4x fewer CTAs).
    row = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1)
    cols = grp * (GROUP * BLOCK) + tl.arange(0, GROUP * BLOCK)
    x = tl.load(x_ptr + row * x_stride_row + cols).to(tl.float32)
    x2 = tl.reshape(x, (GROUP, BLOCK))
    amax = tl.maximum(tl.max(tl.abs(x2), axis=1), 1e-10)
    sc = amax * (1.0 / FP8_MAX)
    q2 = tl.clamp(x2 / sc[:, None], -FP8_MAX, FP8_MAX)
    q = tl.reshape(q2, (GROUP * BLOCK,)).to(tl.float8e4nv)
    rec_bytes = H + NUM_BLOCKS * 4
    tl.store(q_ptr + row * rec_bytes + cols, q)
    sc_idx = grp * GROUP + tl.arange(0, GROUP)
    tl.store(sc_ptr + row * (rec_bytes // 4) + (H // 4) + sc_idx, sc)


@triton.jit
def _rs_add_dequant_kernel(
    x_loc_ptr,
    recv_q_ptr,
    recv_sc_ptr,
    out_ptr,
    x_stride_row,
    out_stride_row,
    H: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1)
    cols = grp * (GROUP * BLOCK) + tl.arange(0, GROUP * BLOCK)
    rec_bytes = H + NUM_BLOCKS * 4
    x_loc = tl.load(x_loc_ptr + row * x_stride_row + cols).to(tl.float32)
    q_peer = tl.load(recv_q_ptr + row * rec_bytes + cols).to(tl.float32)
    sc_idx = grp * GROUP + tl.arange(0, GROUP)
    sc_peer = tl.load(recv_sc_ptr + row * (rec_bytes // 4) + (H // 4) + sc_idx)
    q_deq = tl.reshape(tl.reshape(q_peer, (GROUP, BLOCK)) * sc_peer[:, None], (GROUP * BLOCK,))
    y = x_loc + q_deq
    tl.store(out_ptr + row * out_stride_row + cols, y.to(out_ptr.dtype.element_ty))


# Safely above max_cudagraph_capture_size (64) so decode graphs never enter SP.
SP_MIN_TOKENS = 256


@dataclass
class AsyncGatherHandle:
    seq: int
    send_addr: int
    recv_addr: int
    num_tokens: int
    local_rows: int
    hidden: int
    q_w: int
    s_cols: int
    e_w: int
    total_w: int
    extra_shape_tail: tuple[int, ...] | None
    extra_dtype: torch.dtype | None
    device: torch.device


@dataclass
class AsyncRSHandle:
    seq: int
    recv_addr: int
    mine: torch.Tensor
    local_rows: int
    my_rows: int


@dataclass
class AsyncDboGatherHandle:
    gh: AsyncGatherHandle
    e_full: torch.Tensor | None
    my_rows: int
    peer_rows: int
    peer_e_offset: int


@dataclass
class AsyncBf16DboGatherHandle:
    seq: int
    recv_addr: int
    peer_rows: int
    cols: int
    device: torch.device


@dataclass
class AsyncIntoGatherHandle:
    seq: int
    recv_addr: int
    peer_dst: torch.Tensor
    peer_nbytes: int


@dataclass
class AsyncMxfp8ScoresGatherHandle:
    seq: int
    recv_addr: int
    peer_rows: int
    val_peer_dst: torch.Tensor
    sf_peer_dst: torch.Tensor
    scores_peer_dst: torch.Tensor


@dataclass
class StashedSharedDbo:
    seq: int
    recv_addr: int
    mine_fn: Any
    my_rows: int
    local_rows: int
    out_dim: int


class SpAsyncRoceChannel:
    """Zero-SM zero-copy RoCE channel for TP2 SP prefill overlap on SparkNet DirectMesh.

    Carves a disjoint 2-slot ping-pong region (`2 x (send + 2048 B L2-offset + recv)`)
    from the top of ``DirectMesh``'s registered GB10 UMA slab so GPU kernels can:
    1. Stage or quantize+pack directly into ``send_slot_addr(seq)`` and trigger
       ``ROCE_MESH_OP_P2P_TP2`` via ``cuStreamWriteValue64_v2`` (**0 GPU SMs**),
    2. Execute full-48-SM DeepGEMM / TileLang MoE / HCA kernels on the **same CUDA
       stream** while dual ConnectX-7 200G NICs RDMA-write the payload in the
       background using **0 GPU SMs** and **0 duplicate pinned buffers**, and
    3. Await RDMA completion via ``cuStreamWaitValue64_v2`` (**0 GPU SMs**) and
       consume ``recv_slot_addr(seq)`` zero-copy with zero L2 set aliasing.
    """

    def __init__(self, mesh: Any, slot_bytes: int, carve_base_off: int) -> None:
        from sparknet.oneshot.mesh import ROCE_MESH_OP_P2P_TP2

        self.mesh = mesh
        self._op_p2p_tp2: int = int(ROCE_MESH_OP_P2P_TP2)
        self.rank: int = int(mesh.rank)
        self.world_size: int = int(mesh.world_size)
        self.peer: int = 1 - self.rank
        self.slot_bytes: int = int(slot_bytes)
        self.stripe_count: int = int(getattr(mesh, "n_stripes", 2))
        dev_base = int(mesh._dev_ptr.value)
        # +2,048 B (16 GB10 L2 cache lines) shift between send and recv slots
        # avoids L2 cache-set collisions during concurrent NIC RDMA and GPU reads.
        l2_shift = 2048
        pair_stride = ((2 * self.slot_bytes + l2_shift + 4095) // 4096) * 4096
        s0_off = int(carve_base_off)
        r0_off = s0_off + self.slot_bytes + l2_shift
        s1_off = s0_off + pair_stride
        r1_off = s1_off + self.slot_bytes + l2_shift
        if r1_off + self.slot_bytes > int(mesh.usable_bytes):
            raise ValueError(
                f"SpAsyncRoceChannel carve [{s0_off}, {r1_off + self.slot_bytes}) "
                f"exceeds DirectMesh usable_bytes={mesh.usable_bytes}"
            )
        self._send_offs: tuple[int, int] = (s0_off, s1_off)
        self._recv_offs: tuple[int, int] = (r0_off, r1_off)
        self._send_addrs: tuple[int, int] = (dev_base + s0_off, dev_base + s1_off)
        self._recv_addrs: tuple[int, int] = (dev_base + r0_off, dev_base + r1_off)
        self._wait_fn: Any = None
        self.seq: int = 0
        self.inflight_seq: int | None = None
        self.stashed_shared_rs: AsyncRSHandle | None = None
        self.stashed_shared_dbo: StashedSharedDbo | None = None
        self.pending_direct_routed_rs: tuple[
            int, int, int, torch.Tensor, int, int, StashedSharedDbo, torch.Tensor
        ] | None = None
        self.stashed_direct_routed_rs: tuple[
            int, int, torch.Tensor, int, int, StashedSharedDbo, torch.Tensor
        ] | None = None
        self.ready_shared_reduced: tuple[torch.Tensor, int, int] | None = None
        self.ready_shared_pair: tuple[torch.Tensor, torch.Tensor, int, int] | None = None
        self.pending_mhc_add_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        self.ready_routed_sys_add: tuple[torch.Tensor, int, int, int] | None = None
        self.ready_fp8_dbo_gather: tuple[
            int, AsyncDboGatherHandle, torch.Tensor, torch.Tensor, slice, slice
        ] | None = None
        self.ready_local_fp8: tuple[int, torch.Tensor, torch.Tensor] | None = None
        self.skip_shared_experts_once: bool = False

    def send_slot_addr(self, seq: int) -> int:
        return self._send_addrs[seq & 1]

    def recv_slot_addr(self, seq: int) -> int:
        return self._recv_addrs[seq & 1]

    def begin_op(self, nbytes: int) -> tuple[int, int, int]:
        if self.inflight_seq is not None:
            raise RuntimeError(
                f"SpAsyncRoceChannel already has seq={self.inflight_seq} in flight"
            )
        if nbytes <= 0 or nbytes % 16 != 0 or nbytes > self.slot_bytes:
            raise ValueError(
                f"Invalid SpAsyncRoceChannel payload {nbytes} (slot_bytes={self.slot_bytes})"
            )
        self.seq += 1
        seq = self.seq
        self.inflight_seq = seq
        return seq, self._send_addrs[seq & 1], self._recv_addrs[seq & 1]

    def ring_doorbell(self, seq: int, nbytes: int) -> None:
        if self.inflight_seq != seq or self._wait_fn is not None:
            raise RuntimeError(
                f"SpAsyncRoceChannel doorbell mismatch: inflight={self.inflight_seq}, seq={seq}"
            )
        slot = seq & 1
        st = torch.cuda.current_stream(self.mesh.device)
        self._wait_fn = self.mesh._enqueue_and_trigger(
            self._op_p2p_tp2,
            ((self._send_offs[slot], self._recv_offs[slot], int(nbytes), self.slot_bytes),),
            st,
        )

    def wait_op(self, seq: int) -> None:
        if self.inflight_seq != seq or self._wait_fn is None:
            raise RuntimeError(
                f"SpAsyncRoceChannel wait mismatch: expected {self.inflight_seq}, got {seq}"
            )
        wait_fn = self._wait_fn
        self._wait_fn = None
        self.inflight_seq = None
        wait_fn(torch.cuda.current_stream(self.mesh.device))

    def abort_if_inflight(self) -> None:
        self.skip_shared_experts_once = False
        self.ready_shared_reduced = None
        self.ready_shared_pair = None
        self.pending_mhc_add_pair = None
        self.ready_routed_sys_add = None
        self.ready_fp8_dbo_gather = None
        self.ready_local_fp8 = None
        self.pending_direct_routed_rs = None
        if self.stashed_direct_routed_rs is not None:
            seq_d, *_ = self.stashed_direct_routed_rs
            self.stashed_direct_routed_rs = None
            if self.inflight_seq == seq_d:
                self.wait_op(seq_d)
        if self.stashed_shared_dbo is not None:
            hd = self.stashed_shared_dbo
            self.stashed_shared_dbo = None
            if self.inflight_seq == hd.seq:
                self.wait_op(hd.seq)
        elif self.stashed_shared_rs is not None:
            h = self.stashed_shared_rs
            self.stashed_shared_rs = None
            if self.inflight_seq == h.seq:
                self.wait_op(h.seq)
        elif self.inflight_seq is not None:
            self.wait_op(self.inflight_seq)

    def close(self) -> None:
        # DirectMesh lifecycle is owned by CudaCommunicator (_SHARED_ROCE).
        self._wait_fn = None


_ASYNC_ROCE: SpAsyncRoceChannel | None = None


def get_sp_async_roce() -> SpAsyncRoceChannel | None:
    if _ASYNC_ROCE is not None and torch.cuda.is_current_stream_capturing():
        return None
    return _ASYNC_ROCE


def pop_sp_skip_shared_experts() -> bool:
    ch = _ASYNC_ROCE
    if ch is not None and ch.skip_shared_experts_once:
        ch.skip_shared_experts_once = False
        return True
    return False


@triton.jit
def _rmsnorm_fp8_quant_kernel(
    x_ptr,
    w_ptr,
    q_ptr,
    s_ptr,
    x_stride_row,
    s_stride_col,
    H: tl.constexpr,
    S_COLS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    Q_EPS: tl.constexpr,
):
    """Fused RMSNorm([M, H]) + 1x128 UE8M0 packed FP8 quant for DeepGEMM."""
    row = tl.program_id(0).to(tl.int64)
    x_base = x_ptr + row * x_stride_row
    q_base = q_ptr + row * H
    acc = tl.zeros((256,), dtype=tl.float32)
    for off in tl.static_range(0, H, 256):
        c = off + tl.arange(0, 256)
        xv = tl.load(x_base + c).to(tl.float32)
        acc += xv * xv
    rstd = tl.math.rsqrt(tl.sum(acc, axis=0) * (1.0 / H) + NORM_EPS)
    offs = tl.arange(0, 128)
    for sg in tl.static_range(0, S_COLS):
        packed_s = tl.full((), 0, dtype=tl.int32)
        for sub in tl.static_range(0, 4):
            g = sg * 4 + sub
            c = g * 128 + offs
            xv = tl.load(x_base + c).to(tl.float32)
            wv = tl.load(w_ptr + c).to(tl.float32)
            yv = (xv * rstd * wv).to(tl.bfloat16).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(yv), axis=0), Q_EPS)
            exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
            q = tl.clamp(yv * tl.math.exp2(-exponent), FP8_MIN, FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(q_base + c, q)
            exp_u8 = (exponent.to(tl.int32) + 127) & 0xFF
            packed_s = packed_s | (exp_u8 << (sub * 8))
        tl.store(s_ptr + sg * s_stride_col + row, packed_s)


def rmsnorm_fp8_quant_deepgemm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + 1x128 UE8M0 packed FP8 quant (bit-exact with C++ + DeepGEMM quant)."""
    m, h = x.shape
    assert h % 512 == 0 and x.stride(-1) == 1
    s_cols = h // 512
    q_out = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=x.device)
    s_out = _alloc_tma_scale(m, s_cols, x.device)
    if m > 0:
        from .sm121_ops import has_sm121_op

        if (
            h in (512, 1024, 2048, 4096)
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and has_sm121_op("rmsnorm_fp8_quant_deepgemm")
        ):
            torch.ops.ernie55_sm121.rmsnorm_fp8_quant_deepgemm(
                x, weight, q_out, s_out, float(eps)
            )
            return q_out, s_out
        _rmsnorm_fp8_quant_kernel[(m,)](
            x,
            weight,
            q_out,
            s_out,
            x.stride(0),
            s_out.stride(1),
            H=h,
            S_COLS=s_cols,
            NORM_EPS=eps,
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            Q_EPS=1e-10,
            num_warps=4 if h <= 2048 else 8,
        )
    return q_out, s_out


@triton.jit
def _add_sys_rmsnorm_fp8_quant_kernel(
    mine_ptr,
    recv_addr,
    w_ptr,
    q_ptr,
    s_ptr,
    mine_stride_row,
    s_stride_col,
    H: tl.constexpr,
    N_PACKS: tl.constexpr,
    S_COLS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    Q_EPS: tl.constexpr,
):
    """Fused system-scope BF16 add(mine, recv_slot) + RMSNorm + UE8M0 FP8 quant."""
    row = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, N_PACKS).to(tl.int64)
    m_addrs = mine_ptr.to(tl.int64) + row * mine_stride_row * 2 + p * 16
    r_addrs = recv_addr + row * H * 2 + p * 16
    c0, c1, c2, c3 = tl.inline_asm_elementwise(
        "{\n\t"
        ".reg .b32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;\n\t"
        "ld.global.v4.u32 {%a0, %a1, %a2, %a3}, [$4];\n\t"
        "ld.relaxed.sys.global.v4.u32 {%b0, %b1, %b2, %b3}, [$5];\n\t"
        "add.rn.bf16x2 $0, %a0, %b0;\n\t"
        "add.rn.bf16x2 $1, %a1, %b1;\n\t"
        "add.rn.bf16x2 $2, %a2, %b2;\n\t"
        "add.rn.bf16x2 $3, %a3, %b3;\n\t"
        "}",
        "=r,=r,=r,=r,l,l",
        [m_addrs, r_addrs],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=False,
        pack=1,
    )
    c02 = tl.join(c0, c2)
    c13 = tl.join(c1, c3)
    c0123 = tl.reshape(tl.join(c02, c13), (N_PACKS, 4))
    lo_u16 = (c0123 & 0xFFFF).to(tl.uint16)
    hi_u16 = (c0123 >> 16).to(tl.uint16)
    x_bf16 = tl.reshape(tl.join(lo_u16, hi_u16), (H,)).to(tl.bfloat16, bitcast=True)
    x_f32 = x_bf16.to(tl.float32)

    cols = tl.arange(0, H)
    w_f32 = tl.load(w_ptr + cols).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x_f32 * x_f32, axis=0) * (1.0 / H) + NORM_EPS)
    y_f32 = (x_f32 * rstd * w_f32).to(tl.bfloat16).to(tl.float32)

    y_grp = tl.reshape(y_f32, (S_COLS * 4, 128))
    amax = tl.maximum(tl.max(tl.abs(y_grp), axis=1), Q_EPS)
    exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
    q = tl.clamp(y_grp * tl.math.exp2(-exponent)[:, None], FP8_MIN, FP8_MAX).to(
        tl.float8e4nv
    )
    tl.store(q_ptr + row * H + cols, tl.reshape(q, (H,)))
    exp_u8 = (exponent.to(tl.int32) + 127) & 0xFF
    exp_4 = tl.reshape(exp_u8, (S_COLS, 4))
    shifts = tl.arange(0, 4)[None, :] * 8
    packed = tl.sum(exp_4 << shifts, axis=1)
    sg = tl.arange(0, S_COLS)
    tl.store(s_ptr + sg * s_stride_col + row, packed)


def add_sys_rmsnorm_fp8_quant_deepgemm(
    mine: torch.Tensor,
    recv_addr: int,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused system-scope add(mine, recv_slot) + RMSNorm + UE8M0 FP8 quant."""
    m, h = mine.shape
    assert h == 2048 and mine.stride(-1) == 1
    s_cols = h // 512
    q_out = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=mine.device)
    s_out = _alloc_tma_scale(m, s_cols, mine.device)
    if m > 0:
        _add_sys_rmsnorm_fp8_quant_kernel[(m,)](
            mine,
            recv_addr,
            weight,
            q_out,
            s_out,
            mine.stride(0),
            s_out.stride(1),
            H=h,
            N_PACKS=h // 8,
            S_COLS=s_cols,
            NORM_EPS=eps,
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            Q_EPS=1e-10,
            num_warps=4,
        )
    return q_out, s_out


@triton.jit
def _rmsnorm_bf16_fp8_quant_kernel(
    x_ptr,
    w_ptr,
    bf16_out_ptr,
    q_ptr,
    s_ptr,
    x_stride_row,
    bf16_stride_row,
    s_stride_col,
    H: tl.constexpr,
    S_COLS: tl.constexpr,
    NORM_EPS: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    Q_EPS: tl.constexpr,
):
    """Fused RMSNorm -> writes both BF16 norm output and 1x128 UE8M0 FP8 quant."""
    row = tl.program_id(0).to(tl.int64)
    x_base = x_ptr + row * x_stride_row
    bf16_base = bf16_out_ptr + row * bf16_stride_row
    q_base = q_ptr + row * H
    acc = tl.zeros((256,), dtype=tl.float32)
    for off in tl.static_range(0, H, 256):
        c = off + tl.arange(0, 256)
        xv = tl.load(x_base + c).to(tl.float32)
        acc += xv * xv
    rstd = tl.math.rsqrt(tl.sum(acc, axis=0) * (1.0 / H) + NORM_EPS)
    offs = tl.arange(0, 128)
    for sg in tl.static_range(0, S_COLS):
        packed_s = tl.full((), 0, dtype=tl.int32)
        for sub in tl.static_range(0, 4):
            g = sg * 4 + sub
            c = g * 128 + offs
            xv = tl.load(x_base + c).to(tl.float32)
            wv = tl.load(w_ptr + c).to(tl.float32)
            yb = (xv * rstd * wv).to(tl.bfloat16)
            tl.store(bf16_base + c, yb)
            yv = yb.to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(yv), axis=0), Q_EPS)
            exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
            q = tl.clamp(yv * tl.math.exp2(-exponent), FP8_MIN, FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(q_base + c, q)
            exp_u8 = (exponent.to(tl.int32) + 127) & 0xFF
            packed_s = packed_s | (exp_u8 << (sub * 8))
        tl.store(s_ptr + sg * s_stride_col + row, packed_s)


def rmsnorm_bf16_and_fp8_quant_deepgemm(
    x: torch.Tensor, bf16_out: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm writing into ``bf16_out`` + returning (q_fp8, s_ue8m0)."""
    m, h = x.shape
    assert h % 512 == 0 and x.stride(-1) == 1 and bf16_out.stride(-1) == 1
    s_cols = h // 512
    q_out = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=x.device)
    s_out = _alloc_tma_scale(m, s_cols, x.device)
    if m > 0:
        _rmsnorm_bf16_fp8_quant_kernel[(m,)](
            x,
            weight,
            bf16_out,
            q_out,
            s_out,
            x.stride(0),
            bf16_out.stride(0),
            s_out.stride(1),
            H=h,
            S_COLS=s_cols,
            NORM_EPS=eps,
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            Q_EPS=1e-10,
            num_warps=4 if h <= 2048 else 8,
        )
    return q_out, s_out


@triton.jit
def _fused_q_fp8_kv_rmsnorm_kernel(
    q_in_ptr,
    kv_in_ptr,
    q_out_ptr,
    s_out_ptr,
    kv_out_ptr,
    qw_ptr,
    kvw_ptr,
    in_stride,
    kv_out_stride,
    s_stride_col,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    S_COLS: tl.constexpr,
    EPS: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    Q_EPS: tl.constexpr,
):
    """1-CTA-per-row fused Q RMSNorm+FP8 quant + KV RMSNorm for HCA prefill."""
    tok = tl.program_id(0).to(tl.int64)
    cols_q = tl.arange(0, Q_SIZE)
    wq = tl.load(qw_ptr + cols_q).to(tl.float32)
    xq = tl.load(q_in_ptr + tok * in_stride + cols_q).to(tl.float32)
    rrms_q = tl.rsqrt(tl.sum(xq * xq, axis=0) * (1.0 / Q_SIZE) + EPS)
    yq = (xq * rrms_q * wq).to(tl.bfloat16).to(tl.float32)
    y_grp = tl.reshape(yq, (S_COLS * 4, 128))
    amax = tl.maximum(tl.max(tl.abs(y_grp), axis=1), Q_EPS)
    exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
    yq_fp8 = tl.clamp(y_grp * tl.math.exp2(-exponent)[:, None], FP8_MIN, FP8_MAX)
    tl.store(
        q_out_ptr + tok * Q_SIZE + cols_q,
        tl.reshape(yq_fp8, (Q_SIZE,)).to(tl.float8e4nv),
    )
    exp_u8 = (exponent.to(tl.int32) + 127) & 0xFF
    exp_4 = tl.reshape(exp_u8, (S_COLS, 4))
    shifts = tl.arange(0, 4)[None, :] * 8
    packed = tl.sum(exp_4 << shifts, axis=1)
    sg = tl.arange(0, S_COLS)
    tl.store(s_out_ptr + sg * s_stride_col + tok, packed)

    cols_kv = tl.arange(0, KV_SIZE)
    wkv = tl.load(kvw_ptr + cols_kv).to(tl.float32)
    xkv = tl.load(kv_in_ptr + tok * in_stride + cols_kv).to(tl.float32)
    rrms_kv = tl.rsqrt(tl.sum(xkv * xkv, axis=0) * (1.0 / KV_SIZE) + EPS)
    ykv = (xkv * rrms_kv * wkv).to(tl.bfloat16)
    tl.store(kv_out_ptr + tok * kv_out_stride + cols_kv, ykv)


def fused_q_fp8_kv_rmsnorm_deepgemm(
    qr_in: torch.Tensor,
    kv_in: torch.Tensor,
    kv_out: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q RMSNorm+FP8 quant + KV RMSNorm writing ``kv_out`` in one launch."""
    m, q_size = qr_in.shape
    kv_size = kv_in.shape[1]
    assert q_size == 1024 and kv_size == 512
    assert qr_in.stride(0) == kv_in.stride(0)
    s_cols = q_size // 512
    q_out = torch.empty((m, q_size), dtype=torch.float8_e4m3fn, device=qr_in.device)
    s_out = _alloc_tma_scale(m, s_cols, qr_in.device)
    if m > 0:
        _fused_q_fp8_kv_rmsnorm_kernel[(m,)](
            qr_in,
            kv_in,
            q_out,
            s_out,
            kv_out,
            q_weight,
            kv_weight,
            qr_in.stride(0),
            kv_out.stride(0),
            s_out.stride(1),
            Q_SIZE=1024,
            KV_SIZE=512,
            S_COLS=2,
            EPS=eps,
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            Q_EPS=1e-10,
            num_warps=4,
        )
    return q_out, s_out


@triton.jit
def _join3_fp8_quant_kernel(
    a0_ptr,
    a1_ptr,
    a2_ptr,
    q_ptr,
    s_ptr,
    s0,
    s1,
    s2,
    s_stride_col,
    H: tl.constexpr,
    S_COLS_PER: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    Q_EPS: tl.constexpr,
):
    """Join 3x [M, H] BF16 tensors and 1x128 UE8M0 FP8-quantize without torch.cat."""
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    src_base = tl.where(
        part == 0,
        a0_ptr + row * s0,
        tl.where(part == 1, a1_ptr + row * s1, a2_ptr + row * s2),
    )
    q_base = q_ptr + row * (3 * H) + part * H
    sg_base = part * S_COLS_PER
    offs = tl.arange(0, 128)
    for sg in tl.static_range(0, S_COLS_PER):
        packed_s = tl.full((), 0, dtype=tl.int32)
        for sub in tl.static_range(0, 4):
            c = (sg * 4 + sub) * 128 + offs
            xv = tl.load(src_base + c).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(xv), axis=0), Q_EPS)
            exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
            q = tl.clamp(xv * tl.math.exp2(-exponent), FP8_MIN, FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(q_base + c, q)
            exp_u8 = (exponent.to(tl.int32) + 127) & 0xFF
            packed_s = packed_s | (exp_u8 << (sub * 8))
        tl.store(s_ptr + (sg_base + sg) * s_stride_col + row, packed_s)


def join3_fp8_quant_deepgemm(
    a0: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused join + 1x128 UE8M0 FP8 quant of 3 [M, H] BF16 aux hidden tensors."""
    m, h = a0.shape
    assert h % 512 == 0 and a1.shape == (m, h) and a2.shape == (m, h)
    s_cols_per = h // 512
    total_h = 3 * h
    total_s = 3 * s_cols_per
    q_out = torch.empty((m, total_h), dtype=torch.float8_e4m3fn, device=a0.device)
    s_out = _alloc_tma_scale(m, total_s, a0.device)
    if m > 0:
        _join3_fp8_quant_kernel[(m, 3)](
            a0,
            a1,
            a2,
            q_out,
            s_out,
            a0.stride(0),
            a1.stride(0),
            a2.stride(0),
            s_out.stride(1),
            H=h,
            S_COLS_PER=s_cols_per,
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            Q_EPS=1e-10,
            num_warps=4,
        )
    return q_out, s_out


@triton.jit
def _situ_mul_fp8_quant_kernel(
    gu_ptr,
    q_ptr,
    s_ptr,
    gu_stride_row,
    s_stride_col,
    BETA: tl.constexpr,
    LINEAR_BETA: tl.constexpr,
    CLAMP_UP: tl.constexpr,
    INTER: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    S_COLS: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    Q_EPS: tl.constexpr,
):
    """Fused SituAndMul([M, 2*INTER]) + 1x128 UE8M0 packed FP8 quant for DeepGEMM."""
    row = tl.program_id(0).to(tl.int64)
    g_base = gu_ptr + row * gu_stride_row
    u_base = g_base + INTER
    q_base = q_ptr + row * INTER
    offs = tl.arange(0, 128)
    for sg in tl.static_range(0, S_COLS):
        packed_s = tl.full((), 0, dtype=tl.int32)
        for sub in tl.static_range(0, 4):
            g = sg * 4 + sub
            if g < NUM_GROUPS:
                c = g * 128 + offs
                gv = tl.load(g_base + c).to(tl.float32)
                uv = tl.load(u_base + c).to(tl.float32)
                gate_out = (
                    (0.5 * BETA)
                    * tldevice.tanh(gv / BETA)
                    * (1.0 + tldevice.tanh(gv * 0.5))
                )
                up_out = (
                    LINEAR_BETA * tldevice.tanh(uv / LINEAR_BETA)
                    if CLAMP_UP
                    else uv
                )
                yv = (gate_out * up_out).to(tl.bfloat16).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(yv), axis=0), Q_EPS)
                exponent = tl.ceil(tl.log2(amax * (1.0 / FP8_MAX)))
                q = tl.clamp(yv * tl.math.exp2(-exponent), FP8_MIN, FP8_MAX).to(
                    tl.float8e4nv
                )
                tl.store(q_base + c, q)
                exp_u8 = (exponent.to(tl.int32) + 127) & 0xFF
                packed_s = packed_s | (exp_u8 << (sub * 8))
        tl.store(s_ptr + sg * s_stride_col + row, packed_s)


def situ_mul_fp8_quant_deepgemm(
    gu: torch.Tensor, beta: float, linear_beta: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SituAndMul + 1x128 UE8M0 packed FP8 quant (bit-exact with situ_and_mul_kernel)."""
    m, two_inter = gu.shape
    inter = two_inter // 2
    assert inter % 128 == 0 and gu.stride(-1) == 1
    num_groups = inter // 128
    s_cols = (num_groups + 3) // 4
    q_out = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=gu.device)
    s_out = _alloc_tma_scale(m, s_cols, gu.device)
    clamp_up = linear_beta is not None and linear_beta > 0.0
    lb = float(linear_beta) if clamp_up else 1.0
    if m > 0:
        from .sm121_ops import has_sm121_op

        if gu.dtype == torch.bfloat16 and has_sm121_op("situ_mul_fp8_quant_deepgemm"):
            torch.ops.ernie55_sm121.situ_mul_fp8_quant_deepgemm(
                gu, q_out, s_out, float(beta), lb, bool(clamp_up)
            )
            return q_out, s_out
        _situ_mul_fp8_quant_kernel[(m,)](
            gu,
            q_out,
            s_out,
            gu.stride(0),
            s_out.stride(1),
            BETA=float(beta),
            LINEAR_BETA=lb,
            CLAMP_UP=clamp_up,
            INTER=inter,
            NUM_GROUPS=num_groups,
            S_COLS=s_cols,
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            Q_EPS=1e-10,
            num_warps=4 if inter <= 3072 else 8,
        )
    return q_out, s_out


def apply_fp8_linear_into(
    linear: torch.nn.Module,
    x: torch.Tensor,
    out: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> None:
    """Execute DeepGEMM FP8 linear directly into pre-allocated ``out`` slice."""
    qm = getattr(linear.quant_method, "prefill_fp8", linear.quant_method)
    kernel = qm.fp8_linear
    params = kernel._get_layer_params(linear)
    x_2d = x.view(-1, x.shape[-1])
    if scale is not None:
        q_in, s_in = x_2d, scale
    else:
        q_in, s_in = kernel.quant_fp8(
            x_2d,
            params.input_scale,
            params.input_scale_ub,
            use_triton=kernel.use_triton,
        )
    torch.ops.vllm.fp8_gemm_nt_op(
        q_in,
        s_in,
        params.weight,
        params.block_scale,
        out,
        kernel.use_deep_gemm_e8m0,
    )


def ensure_owned_tensor(x: torch.Tensor) -> torch.Tensor:
    """Clone ``x`` if its backing storage aliases the DirectMesh cyclic UMA slab."""
    if not x.is_cuda:
        return x
    tp_group = get_tp_group()
    roce_comm = getattr(tp_group.device_communicator, "roce_ar_comm", None)
    mesh = getattr(roce_comm, "direct_mesh", None) if roce_comm is not None else None
    if mesh is None or getattr(mesh, "_closed", True):
        return x
    slab_base = int(mesh._dev_ptr.value)
    slab_end = slab_base + int(mesh.usable_bytes)
    ptr = int(x.data_ptr())
    if slab_base <= ptr < slab_end:
        return x.clone()
    return x


def tp2_p2p_send_recv(send_buf: torch.Tensor, recv_buf: torch.Tensor, peer: int) -> bool:
    """TP=2 1-hop bidirectional SendRecv via PyNCCL (if enabled) or Zero-SM DirectMesh."""
    dev_comm = get_tp_group().device_communicator
    tp_comm = getattr(dev_comm, "pynccl_comm", None)
    if tp_comm is not None and not tp_comm.disabled:
        from vllm.utils.torch_utils import current_stream

        st = current_stream()
        tp_comm.nccl.ncclGroupStart()
        tp_comm.send(send_buf, peer, st)
        tp_comm.recv(recv_buf, peer, st)
        tp_comm.nccl.ncclGroupEnd()
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    roce_comm = getattr(dev_comm, "roce_ar_comm", None)
    mesh = getattr(roce_comm, "direct_mesh", None) if roce_comm is not None else None
    if mesh is None or getattr(mesh, "failed", True) or getattr(mesh, "world_size", 0) != 2:
        return False
    send_u8 = send_buf.contiguous().view(torch.uint8).reshape(-1)
    recv_is_contig = recv_buf.is_contiguous()
    recv_target = recv_buf if recv_is_contig else torch.empty_like(recv_buf, memory_format=torch.contiguous_format)
    recv_u8 = recv_target.view(torch.uint8).reshape(-1)
    nbytes = int(send_u8.numel())
    if nbytes != int(recv_u8.numel()):
        return False
    if nbytes == 0:
        return True
    st = torch.cuda.current_stream(send_buf.device)
    # Chunk within half of DirectMesh's general P2P exchange arena (leaving room for L2 offsets).
    half_cap = int(mesh._p2p_arena_half_cap())
    max_chunk = max(4096, ((half_cap - 32768) // 2) & ~4095)
    off = 0
    while off < nbytes:
        cbytes = min(max_chunk, nbytes - off)
        rx_views, wait_fn = mesh.p2p_exchange_many_async(
            (send_u8[off : off + cbytes],),
            recv_rows=(cbytes,),
            stride_rows=(cbytes,),
            stream=st,
        )
        wait_fn(st)
        with torch.cuda.stream(st):
            recv_u8[off : off + cbytes].copy_(rx_views[0], non_blocking=True)
        off += cbytes
    if not recv_is_contig:
        with torch.cuda.stream(st):
            recv_buf.copy_(recv_target, non_blocking=True)
    return True


def init_sp_async_roce() -> SpAsyncRoceChannel | None:
    """Initialize the TP2 0-SM async RoCE channel on SparkNet v0.9.4 DirectMesh."""
    global _ASYNC_ROCE
    if _ASYNC_ROCE is not None:
        return _ASYNC_ROCE
    if get_tensor_model_parallel_world_size() != 2 or get_pp_group().world_size > 1:
        return None
    tp_group = get_tp_group()
    roce_comm = getattr(tp_group.device_communicator, "roce_ar_comm", None)
    if roce_comm is None or getattr(roce_comm, "disabled", True):
        return None
    mesh = getattr(roce_comm, "direct_mesh", None)
    if mesh is None or getattr(mesh, "failed", True):
        return None
    from vllm.config import get_current_vllm_config

    want_slot = SP_ASYNC_ROCE_SLOT_BYTES  # 80 MiB covers T <= 16896 (68.06 MiB VHA, 66.00 MiB MoE RS)
    try:
        max_batched = int(
            get_current_vllm_config().scheduler_config.max_num_batched_tokens
        )
        if max_batched <= 8448:
            want_slot = 40 * 1024 * 1024
    except Exception:
        pass

    # Carve 2 ping-pong (send + 2048 B L2-shift + recv) slots from the top of
    # DirectMesh's exchange arena while keeping >= 64 MiB disjoint for general
    # exchange/reduce_scatter collectives (128 MiB remain on an 896 MiB DirectMesh).
    min_general_ex = 64 * 1024 * 1024
    avail_for_ch = int(mesh._ex_bytes) - min_general_ex
    max_slot = ((avail_for_ch // 2 - 8192) // 2) & ~4095 if avail_for_ch > 32768 else 0
    slot_bytes = min(int(want_slot), int(max_slot))
    if slot_bytes < 16 * 1024 * 1024:
        logger.warning(
            "DirectMesh exchange arena (%d MiB) too small for isolated SpAsyncRoceChannel; skipping",
            int(mesh._ex_bytes) // (1024 * 1024),
        )
        return None

    pair_stride = ((2 * slot_bytes + 2048 + 4095) // 4096) * 4096
    total_carve = 2 * pair_stride
    new_ex_bytes = (int(mesh._ex_bytes) - total_carve) & ~4095
    carve_base_off = int(mesh._ex_base) + new_ex_bytes
    mesh._ex_bytes = new_ex_bytes
    mesh._ex_parity = 0
    if hasattr(mesh, "_ex_p2p_cursor"):
        mesh._ex_p2p_cursor = 0

    _ASYNC_ROCE = SpAsyncRoceChannel(mesh, slot_bytes=slot_bytes, carve_base_off=carve_base_off)
    atexit.register(_ASYNC_ROCE.close)
    logger.info_once(
        "ERNIE 5.5 SP 0-SM DirectMesh async RoCE channel ready "
        "(slot=%d MiB, carved=%d MiB, general_ex=%d MiB, stripes=%d)",
        _ASYNC_ROCE.slot_bytes // (1024 * 1024),
        total_carve // (1024 * 1024),
        new_ex_bytes // (1024 * 1024),
        _ASYNC_ROCE.stripe_count,
    )
    return _ASYNC_ROCE


@dataclass(frozen=True)
class ErnieSPRows:
    num_tokens: int
    world_size: int
    rank: int

    @property
    def padded_rows(self) -> int:
        return -(-self.num_tokens // self.world_size) * self.world_size

    @property
    def local_rows(self) -> int:
        return self.padded_rows // self.world_size

    @property
    def start(self) -> int:
        return self.rank * self.local_rows

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        pad_n = self.padded_rows - x.shape[0]
        if pad_n == 0:
            return x.contiguous()
        # Avoid F.pad's full-buffer FillFunctor<BF16> zero-init (35+ ms on odd T):
        # allocate uninitialized, copy x, and zero only the 1 tail padding row.
        out = torch.empty(
            (self.padded_rows, *x.shape[1:]), dtype=x.dtype, device=x.device
        )
        out[: x.shape[0]].copy_(x)
        out[x.shape[0] :].zero_()
        return out

    def slice_local(self, x: torch.Tensor) -> torch.Tensor:
        xp = self.pad(x)
        return xp[self.start : self.start + self.local_rows].contiguous()

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        ch = _ASYNC_ROCE
        if (
            ch is not None
            and ch.inflight_seq is None
            and self.world_size == 2
            and x.dtype == torch.bfloat16
            and x.shape[0] == self.local_rows
        ):
            xc = x.contiguous()
            row_elems = xc[0].numel()
            nbytes = self.local_rows * row_elems * 2
            if 0 < nbytes <= ch.slot_bytes and (row_elems * 2) % 16 == 0:
                L = self.local_rows
                T = self.num_tokens
                seq, send_addr, recv_addr = ch.begin_op(nbytes)
                stage_gpu_to_send_slot(xc, send_addr, nbytes)
                ch.ring_doorbell(seq, nbytes)
                out = torch.empty(
                    (T, *xc.shape[1:]), dtype=xc.dtype, device=xc.device
                )
                if self.rank == 0:
                    out[:L].copy_(xc)
                    peer_dst = out[L:T]
                    peer_rows = T - L
                else:
                    my_rows = T - L
                    if my_rows > 0:
                        out[L:T].copy_(xc[:my_rows])
                    peer_dst = out[:L]
                    peer_rows = L
                ch.wait_op(seq)
                peer_packs = (peer_rows * row_elems * 2) // 16
                copy_recv_slot_into_gpu(recv_addr, peer_dst, peer_packs)
                return out
        return tensor_model_parallel_all_gather(x.contiguous(), dim=0)[: self.num_tokens]

    def embed_local(
        self, embed: Any, input_ids: torch.Tensor
    ) -> torch.Tensor:
        """Embed ``input_ids`` and reduce-scatter directly to ``[L, H]`` via 0-SM RDMA."""
        if (
            self.world_size != 2
            or getattr(embed, "tp_size", 1) != 2
            or getattr(embed, "parallel_group", None) is not None
            or input_ids.ndim != 1
        ):
            return self.slice_local(embed(input_ids))
        from .sm121_ops import has_sm121_op

        si = getattr(embed, "shard_indices", None)
        if getattr(embed, "use_fused_embedding", False):
            local = torch.empty(
                (self.num_tokens, embed.embedding_dim),
                dtype=embed.params_dtype,
                device=embed.weight.device,
            )
            embed._fused_embedding(input_ids, out=local)
        elif (
            si is not None
            and si.num_added_elements == 0
            and getattr(embed, "weight", None) is not None
            and embed.weight.dtype == torch.bfloat16
            and embed.weight.is_contiguous()
            and (embed.embedding_dim & 7) == 0
            and input_ids.is_contiguous()
            and input_ids.dtype in (torch.int32, torch.int64)
            and has_sm121_op("vocab_embed_masked_bf16")
        ):
            local = torch.empty(
                (self.num_tokens, embed.embedding_dim),
                dtype=torch.bfloat16,
                device=embed.weight.device,
            )
            torch.ops.ernie55_sm121.vocab_embed_masked_bf16(
                input_ids,
                embed.weight,
                local,
                int(si.org_vocab_start_index),
                int(si.org_vocab_end_index),
                int(min(input_ids.numel(), self.num_tokens)),
            )
        else:
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                get_masked_input_and_mask,
            )

            assert si is not None
            masked_input, input_mask = get_masked_input_and_mask(
                input_ids,
                si.org_vocab_start_index,
                si.org_vocab_end_index,
                si.num_org_vocab_padding,
                si.added_vocab_start_index,
                si.added_vocab_end_index,
            )
            local = embed.quant_method.embedding(embed, masked_input.long())
            if local.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                return self.slice_local(embed(input_ids))
            local.masked_fill_(input_mask.unsqueeze(-1), 0)
        ch = _ASYNC_ROCE
        if (
            ch is not None
            and ch.inflight_seq is None
            and local.dtype == torch.bfloat16
        ):
            h = self.start_async_rs_bf16(local)
            if h is not None:
                return self.finish_async_rs_bf16(h)
        return self.reduce_scatter(local)

    def start_gather_fp8(
        self, x: torch.Tensor, extra: torch.Tensor | None = None
    ) -> AsyncGatherHandle | None:
        """Quantize+pack local rows directly into RDMA send_slot and ring doorbell."""
        ch = _ASYNC_ROCE
        if ch is None or self.world_size != 2:
            return None
        x_cont = x.contiguous()
        local_rows, hidden = x_cont.shape
        if hidden % 512 != 0 or x_cont.dtype not in (torch.bfloat16, torch.float16):
            return None
        q_w = hidden // 4
        s_cols = (hidden // 128 + 3) // 4
        if extra is not None:
            e_cont = extra.contiguous()
            e_i32 = e_cont.view(torch.int32).reshape(local_rows, -1)
            e_w = e_i32.shape[1]
            extra_tail = tuple(e_cont.shape[1:])
            extra_dtype = e_cont.dtype
        else:
            e_i32 = x_cont.view(torch.int32)
            e_w = 0
            extra_tail = None
            extra_dtype = None
        total_w = ((q_w + s_cols + e_w + 3) // 4) * 4
        nbytes = local_rows * total_w * 4
        if nbytes <= 0 or nbytes > ch.slot_bytes:
            return None
        seq, send_addr, recv_addr = ch.begin_op(nbytes)
        _quant_pack_fp8_slot_kernel[(local_rows,)](
            x_cont,
            e_i32,
            send_addr,
            x_cont.stride(0),
            H=hidden,
            S_COLS=s_cols,
            E_W=e_w,
            OUT_W=total_w,
            HAS_EXTRA=extra is not None,
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            EPS=1e-10,
            num_warps=4,
        )
        ch.ring_doorbell(seq, nbytes)
        return AsyncGatherHandle(
            seq=seq,
            send_addr=send_addr,
            recv_addr=recv_addr,
            num_tokens=self.num_tokens,
            local_rows=local_rows,
            hidden=hidden,
            q_w=q_w,
            s_cols=s_cols,
            e_w=e_w,
            total_w=total_w,
            extra_shape_tail=extra_tail,
            extra_dtype=extra_dtype,
            device=x.device,
        )

    def finish_gather_fp8(
        self, h: AsyncGatherHandle
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ch = _ASYNC_ROCE
        assert ch is not None
        ch.wait_op(h.seq)
        q_full = torch.empty(
            (h.num_tokens, h.hidden), dtype=torch.float8_e4m3fn, device=h.device
        )
        s_full = _alloc_tma_scale(h.num_tokens, h.s_cols, h.device)
        has_extra = h.extra_shape_tail is not None
        if has_extra:
            assert h.extra_dtype is not None
            e_full = torch.empty(
                (h.num_tokens, *h.extra_shape_tail),
                dtype=h.extra_dtype,
                device=h.device,
            )
            e_out_i32 = e_full.view(torch.int32).reshape(h.num_tokens, h.e_w)
        else:
            e_full = None
            e_out_i32 = q_full.view(torch.int32)
        _unpack_fp8_gather_slots_kernel[(h.num_tokens,)](
            h.send_addr,
            h.recv_addr,
            q_full.view(torch.int32),
            s_full,
            e_out_i32,
            h.local_rows,
            s_full.stride(1),
            0,
            IS_RANK0=self.rank == 0,
            Q_W=h.q_w,
            S_W=h.s_cols,
            E_W=h.e_w,
            IN_W=h.total_w,
            HAS_EXTRA=has_extra,
            PACK_BLOCK=128,
            num_warps=4,
        )
        if e_full is not None:
            return q_full, s_full, e_full
        return q_full, s_full

    def begin_mhc_fused_gather_fp8_dbo(
        self, hidden: int, device: torch.device
    ) -> tuple[
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        torch.Tensor,
        torch.Tensor,
        slice,
        slice,
    ] | None:
        """Reserve RDMA slot + output tensors so mHC pre-norm packs FP8 inline."""
        ch = _ASYNC_ROCE
        if (
            ch is None
            or ch.inflight_seq is not None
            or self.world_size != 2
            or hidden % 1024 != 0
        ):
            return None
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        if my_rows <= 64 or peer_rows <= 64:
            return None
        q_w = hidden // 4
        s_cols = hidden // 512
        out_w = ((q_w + s_cols + 3) // 4) * 4
        nbytes = L * out_w * 4
        if nbytes <= 0 or nbytes > ch.slot_bytes:
            return None
        my_sl = slice(0, L) if self.rank == 0 else slice(L, T)
        peer_sl = slice(L, T) if self.rank == 0 else slice(0, L)
        q_mine = torch.empty((my_rows, hidden), dtype=torch.float8_e4m3fn, device=device)
        s_mine = _alloc_tma_scale(my_rows, s_cols, device)
        seq, send_addr, recv_addr = ch.begin_op(nbytes)
        return (
            seq,
            send_addr,
            recv_addr,
            nbytes,
            out_w,
            my_rows,
            peer_rows,
            q_mine,
            s_mine,
            my_sl,
            peer_sl,
        )

    def finish_mhc_fused_gather_fp8_dbo(self, x_ptr: int, ctx: tuple) -> None:
        """Ring RDMA doorbell and stash pre-packed FP8 DBO handle for next consumer."""
        (
            seq,
            send_addr,
            recv_addr,
            nbytes,
            out_w,
            my_rows,
            peer_rows,
            q_mine,
            s_mine,
            my_sl,
            peer_sl,
        ) = ctx
        ch = _ASYNC_ROCE
        assert ch is not None
        hidden = q_mine.shape[1]
        q_w = hidden // 4
        s_cols = hidden // 512
        ch.ring_doorbell(seq, nbytes)
        gh = AsyncGatherHandle(
            seq=seq,
            send_addr=send_addr,
            recv_addr=recv_addr,
            num_tokens=self.num_tokens,
            local_rows=self.local_rows,
            hidden=hidden,
            q_w=q_w,
            s_cols=s_cols,
            e_w=0,
            total_w=out_w,
            extra_shape_tail=None,
            extra_dtype=None,
            device=q_mine.device,
        )
        dbo_h = AsyncDboGatherHandle(
            gh=gh,
            e_full=None,
            my_rows=my_rows,
            peer_rows=peer_rows,
            peer_e_offset=self.local_rows if self.rank == 0 else 0,
        )
        ch.ready_fp8_dbo_gather = (x_ptr, dbo_h, q_mine, s_mine, my_sl, peer_sl)

    def begin_mhc_fused_local_fp8(
        self, hidden: int, device: torch.device
    ) -> tuple[int, torch.Tensor, torch.Tensor] | None:
        """Allocate rank-local (q_mine, s_mine) so mHC pre-norm packs FP8 inline without RDMA."""
        ch = _ASYNC_ROCE
        if ch is None or self.world_size != 2 or hidden % 1024 != 0:
            return None
        ch.ready_local_fp8 = None
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        if my_rows <= 64 or peer_rows <= 64:
            return None
        s_cols = hidden // 512
        q_mine = torch.empty((my_rows, hidden), dtype=torch.float8_e4m3fn, device=device)
        s_mine = _alloc_tma_scale(my_rows, s_cols, device)
        return my_rows, q_mine, s_mine

    def finish_mhc_fused_local_fp8(
        self, x_ptr: int, ctx: tuple[int, torch.Tensor, torch.Tensor]
    ) -> None:
        """Stash rank-local (q_mine, s_mine) keyed by layer_input data_ptr."""
        _my_rows, q_mine, s_mine = ctx
        ch = _ASYNC_ROCE
        assert ch is not None
        ch.ready_local_fp8 = (x_ptr, q_mine, s_mine)

    def pop_ready_local_fp8(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Consume stashed rank-local (q_mine, s_mine) if it matches ``x.data_ptr()``."""
        ch = _ASYNC_ROCE
        if ch is None or ch.ready_local_fp8 is None:
            return None
        ptr, q_mine, s_mine = ch.ready_local_fp8
        ch.ready_local_fp8 = None
        if ptr == x.data_ptr() and q_mine.shape[1] == x.shape[-1]:
            return q_mine, s_mine
        return None

    def discard_ready_fp8_dbo_gather(self) -> None:
        """Wait and clear any unconsumed mHC-fused FP8 DBO gather."""
        ch = _ASYNC_ROCE
        if ch is None:
            return
        ch.ready_local_fp8 = None
        if ch.ready_fp8_dbo_gather is None:
            return
        _, dbo_h, _, _, _, _ = ch.ready_fp8_dbo_gather
        ch.ready_fp8_dbo_gather = None
        if ch.inflight_seq == dbo_h.gh.seq:
            ch.wait_op(dbo_h.gh.seq)

    def start_gather_fp8_dbo(
        self, x: torch.Tensor, extra: torch.Tensor | None = None
    ) -> tuple[AsyncDboGatherHandle, torch.Tensor, torch.Tensor, slice, slice] | None:
        """Start 0-SM RDMA gather and write own valid FP8 rows in the same single pass.

        Returns ``(dbo_handle, q_mine, s_mine, my_slice, peer_slice)`` so the
        caller can execute Own-Half DeepGEMM linears on 48/48 SMs while dual CX7
        NICs transfer the peer shard in the background.
        """
        ch = _ASYNC_ROCE
        if ch is not None:
            ch.ready_local_fp8 = None
        if ch is not None and ch.ready_fp8_dbo_gather is not None:
            ptr, dbo_h, q_mine, s_mine, my_sl, peer_sl = ch.ready_fp8_dbo_gather
            ch.ready_fp8_dbo_gather = None
            if extra is None and ptr == x.data_ptr():
                return dbo_h, q_mine, s_mine, my_sl, peer_sl
            if ch.inflight_seq == dbo_h.gh.seq:
                ch.wait_op(dbo_h.gh.seq)
        if ch is None or self.world_size != 2:
            return None
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        if my_rows <= 64 or peer_rows <= 64:
            return None
        x_cont = x.contiguous()
        local_rows, hidden = x_cont.shape
        if (
            local_rows != L
            or hidden % 512 != 0
            or x_cont.dtype not in (torch.bfloat16, torch.float16)
        ):
            return None
        q_w = hidden // 4
        s_cols = (hidden // 128 + 3) // 4
        if extra is not None:
            e_cont = extra.contiguous()
            e_i32 = e_cont.view(torch.int32).reshape(local_rows, -1)
            e_w = e_i32.shape[1]
            extra_tail = tuple(e_cont.shape[1:])
            extra_dtype = e_cont.dtype
        else:
            e_i32 = x_cont.view(torch.int32)
            e_w = 0
            extra_tail = None
            extra_dtype = None
        total_w = ((q_w + s_cols + e_w + 3) // 4) * 4
        nbytes = local_rows * total_w * 4
        if nbytes <= 0 or nbytes > ch.slot_bytes:
            return None

        my_slice = slice(0, L) if self.rank == 0 else slice(L, T)
        peer_slice = slice(L, T) if self.rank == 0 else slice(0, L)
        my_e_offset = 0 if self.rank == 0 else L
        peer_e_offset = L if self.rank == 0 else 0

        q_mine = torch.empty(
            (my_rows, hidden), dtype=torch.float8_e4m3fn, device=x.device
        )
        s_mine = _alloc_tma_scale(my_rows, s_cols, x.device)
        has_extra = extra_tail is not None
        if has_extra:
            assert extra_dtype is not None
            e_full = torch.empty(
                (T, *extra_tail),
                dtype=extra_dtype,
                device=x.device,
            )
            e_out_i32 = e_full.view(torch.int32).reshape(T, e_w)
        else:
            e_full = None
            e_out_i32 = q_mine.view(torch.int32)

        seq, send_addr, recv_addr = ch.begin_op(nbytes)
        _quant_pack_fp8_dbo_kernel[(local_rows,)](
            x_cont,
            e_i32,
            send_addr,
            q_mine,
            s_mine,
            e_out_i32,
            x_cont.stride(0),
            s_mine.stride(1),
            my_rows,
            my_e_offset,
            H=hidden,
            S_COLS=s_cols,
            E_W=e_w,
            OUT_W=total_w,
            HAS_EXTRA=has_extra,
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            EPS=1e-10,
            num_warps=4,
        )
        ch.ring_doorbell(seq, nbytes)
        gh = AsyncGatherHandle(
            seq=seq,
            send_addr=send_addr,
            recv_addr=recv_addr,
            num_tokens=T,
            local_rows=local_rows,
            hidden=hidden,
            q_w=q_w,
            s_cols=s_cols,
            e_w=e_w,
            total_w=total_w,
            extra_shape_tail=extra_tail,
            extra_dtype=extra_dtype,
            device=x.device,
        )
        dbo_h = AsyncDboGatherHandle(
            gh=gh,
            e_full=e_full,
            my_rows=my_rows,
            peer_rows=peer_rows,
            peer_e_offset=peer_e_offset,
        )
        return dbo_h, q_mine, s_mine, my_slice, peer_slice

    def finish_gather_fp8_dbo(
        self, h: AsyncDboGatherHandle
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Wait for 0-SM RDMA completion and unpack peer valid rows."""
        ch = _ASYNC_ROCE
        assert ch is not None
        gh = h.gh
        ch.wait_op(gh.seq)
        q_peer = torch.empty(
            (h.peer_rows, gh.hidden), dtype=torch.float8_e4m3fn, device=gh.device
        )
        s_peer = _alloc_tma_scale(h.peer_rows, gh.s_cols, gh.device)
        has_extra = h.e_full is not None
        if _USE_SM121_UNPACK_SLOT:
            from .sm121_ops import has_sm121_op

            if (
                has_sm121_op("sp_unpack_peer_fp8_dbo")
                and (gh.recv_addr & 15) == 0
                and (gh.total_w & 3) == 0
                and (gh.q_w & 3) == 0
                and (not has_extra or (h.e_full is not None and h.e_full.is_contiguous()))
            ):
                torch.ops.ernie55_sm121.sp_unpack_peer_fp8_dbo(
                    gh.recv_addr,
                    q_peer,
                    s_peer,
                    h.e_full if has_extra else None,
                    h.peer_e_offset if has_extra else 0,
                    gh.q_w,
                    gh.s_cols,
                    gh.e_w if has_extra else 0,
                    gh.total_w,
                )
                if h.e_full is not None:
                    return q_peer, s_peer, h.e_full
                return q_peer, s_peer
        if has_extra:
            assert h.e_full is not None
            e_out_i32 = h.e_full.view(torch.int32).reshape(gh.num_tokens, gh.e_w)
        else:
            e_out_i32 = q_peer.view(torch.int32)
        _unpack_peer_slot_kernel[(h.peer_rows,)](
            gh.recv_addr,
            q_peer.view(torch.int32),
            s_peer,
            e_out_i32,
            s_peer.stride(1),
            h.peer_e_offset,
            Q_W=gh.q_w,
            S_W=gh.s_cols,
            E_W=gh.e_w,
            IN_W=gh.total_w,
            HAS_EXTRA=has_extra,
            PACK_BLOCK=128,
            num_warps=4,
        )
        if h.e_full is not None:
            return q_peer, s_peer, h.e_full
        return q_peer, s_peer

    def start_gather_bf16_dbo(
        self, x_local: torch.Tensor
    ) -> tuple[AsyncBf16DboGatherHandle, torch.Tensor, slice, slice] | None:
        """Start 0-SM RDMA gather of local [L, C] BF16 rows and return own valid slice."""
        ch = _ASYNC_ROCE
        if (
            ch is None
            or ch.inflight_seq is not None
            or self.world_size != 2
            or x_local.dtype != torch.bfloat16
        ):
            return None
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        if my_rows <= 64 or peer_rows <= 64:
            return None
        xc = x_local.contiguous()
        if xc.ndim != 2 or xc.shape[0] != L:
            return None
        cols = xc.shape[1]
        if (cols * 2) % 16 != 0:
            return None
        nbytes = L * cols * 2
        if nbytes <= 0 or nbytes > ch.slot_bytes:
            return None
        my_sl = slice(0, L) if self.rank == 0 else slice(L, T)
        peer_sl = slice(L, T) if self.rank == 0 else slice(0, L)
        seq, send_addr, recv_addr = ch.begin_op(nbytes)
        stage_gpu_to_send_slot(xc, send_addr, nbytes)
        ch.ring_doorbell(seq, nbytes)
        return (
            AsyncBf16DboGatherHandle(
                seq=seq,
                recv_addr=recv_addr,
                peer_rows=peer_rows,
                cols=cols,
                device=xc.device,
            ),
            xc[:my_rows],
            my_sl,
            peer_sl,
        )

    def finish_gather_bf16_dbo(self, h: AsyncBf16DboGatherHandle) -> torch.Tensor:
        """Wait for 0-SM BF16 RDMA gather and stage peer rows into cached GPU memory."""
        ch = _ASYNC_ROCE
        assert ch is not None
        ch.wait_op(h.seq)
        peer_nbytes = h.peer_rows * h.cols * 2
        raw = copy_recv_slot_to_gpu(h.recv_addr, peer_nbytes, h.device, scratch_idx=0)
        return raw.view(torch.bfloat16).view(h.peer_rows, h.cols)

    def start_gather_f16_into(
        self, x_local: torch.Tensor, out_full: torch.Tensor
    ) -> AsyncIntoGatherHandle | None:
        """Start 0-SM RDMA gather of local [L, C] FP16/BF16 rows into ``out_full``."""
        ch = _ASYNC_ROCE
        if (
            ch is None
            or ch.inflight_seq is not None
            or self.world_size != 2
            or x_local.dtype not in (torch.float16, torch.bfloat16)
            or out_full.dtype != x_local.dtype
            or not out_full.is_contiguous()
        ):
            return None
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        if my_rows <= 0 or peer_rows <= 0 or out_full.shape[0] != T:
            return None
        xc = x_local.contiguous()
        if xc.ndim != 2 or xc.shape[0] != L:
            return None
        cols = xc.shape[1]
        if (cols * 2) % 16 != 0:
            return None
        nbytes = L * cols * 2
        if nbytes <= 0 or nbytes > ch.slot_bytes:
            return None
        my_sl = slice(0, L) if self.rank == 0 else slice(L, T)
        peer_sl = slice(L, T) if self.rank == 0 else slice(0, L)
        out_full[my_sl].copy_(xc[:my_rows])
        seq, send_addr, recv_addr = ch.begin_op(nbytes)
        stage_gpu_to_send_slot(xc, send_addr, nbytes)
        ch.ring_doorbell(seq, nbytes)
        return AsyncIntoGatherHandle(
            seq=seq,
            recv_addr=recv_addr,
            peer_dst=out_full[peer_sl],
            peer_nbytes=peer_rows * cols * 2,
        )

    def finish_gather_f16_into(self, h: AsyncIntoGatherHandle) -> None:
        """Wait for 0-SM RDMA gather and copy peer rows directly into ``out_full``."""
        ch = _ASYNC_ROCE
        assert ch is not None
        ch.wait_op(h.seq)
        peer_packs = h.peer_nbytes // 16
        copy_recv_slot_into_gpu(h.recv_addr, h.peer_dst, peer_packs)

    def start_gather_mxfp8_and_scores_into(
        self,
        val_mine: torch.Tensor,
        sf_mine: torch.Tensor,
        scores_local: torch.Tensor,
        val_peer_dst: torch.Tensor,
        sf_peer_dst: torch.Tensor,
        scores_full: torch.Tensor,
    ) -> AsyncMxfp8ScoresGatherHandle | None:
        """Start 0-SM RDMA gather of local [MXFP8 val (2048B) | sf (64B) | scores_f16 (1024B)]."""
        ch = _ASYNC_ROCE
        if ch is None or ch.inflight_seq is not None or self.world_size != 2:
            return None
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        if my_rows <= 64 or peer_rows <= 64:
            return None
        if (
            val_mine.shape != (my_rows, 2048)
            or val_peer_dst.shape != (peer_rows, 2048)
            or sf_mine.shape != (my_rows, 64)
            or sf_peer_dst.shape != (peer_rows, 64)
            or scores_local.shape != (L, 512)
            or scores_full.shape != (T, 512)
            or val_mine.element_size() != 1
            or val_peer_dst.element_size() != 1
            or sf_mine.element_size() != 1
            or sf_peer_dst.element_size() != 1
            or scores_local.dtype != torch.float16
            or scores_full.dtype != torch.float16
            or not val_mine.is_contiguous()
            or not val_peer_dst.is_contiguous()
            or not sf_mine.is_contiguous()
            or not sf_peer_dst.is_contiguous()
            or not scores_local.is_contiguous()
            or not scores_full.is_contiguous()
        ):
            return None
        my_sl = slice(0, L) if self.rank == 0 else slice(L, T)
        peer_sl = slice(L, T) if self.rank == 0 else slice(0, L)
        scores_mine_dst = scores_full[my_sl]
        scores_peer_dst = scores_full[peer_sl]
        for t in (
            val_mine,
            sf_mine,
            scores_local,
            scores_mine_dst,
            val_peer_dst,
            sf_peer_dst,
            scores_peer_dst,
        ):
            if (t.data_ptr() & 15) != 0:
                return None
        row_bytes = 3136  # 2048 + 64 + 1024 = 196 x 16B v4.u32 packs
        send_nbytes = my_rows * row_bytes
        recv_nbytes = peer_rows * row_bytes
        if (
            send_nbytes <= 0
            or send_nbytes > ch.slot_bytes
            or recv_nbytes > ch.slot_bytes
        ):
            return None
        seq, send_addr, recv_addr = ch.begin_op(send_nbytes)
        _pack_mxfp8_scores_slot_kernel[(my_rows,)](
            val_mine,
            sf_mine,
            scores_local,
            scores_mine_dst,
            send_addr,
            num_warps=8,
        )
        ch.ring_doorbell(seq, send_nbytes)
        return AsyncMxfp8ScoresGatherHandle(
            seq=seq,
            recv_addr=recv_addr,
            peer_rows=peer_rows,
            val_peer_dst=val_peer_dst,
            sf_peer_dst=sf_peer_dst,
            scores_peer_dst=scores_peer_dst,
        )

    def finish_gather_mxfp8_and_scores_into(
        self, h: AsyncMxfp8ScoresGatherHandle
    ) -> None:
        """Wait for 0-SM RDMA gather and unpack peer MXFP8 + scores directly into target slices."""
        ch = _ASYNC_ROCE
        assert ch is not None
        ch.wait_op(h.seq)
        _unpack_mxfp8_scores_slot_kernel[(h.peer_rows,)](
            h.recv_addr,
            h.val_peer_dst,
            h.sf_peer_dst,
            h.scores_peer_dst,
            num_warps=8,
        )

    def stash_shared_dbo(
        self,
        down_proj: torch.nn.Module,
        q_peer: torch.Tensor,
        s_peer: torch.Tensor,
        mine_fn: Any,
        out_dim: int,
    ) -> bool:
        """Stage shared_peer down_proj into send_slot and defer mine_fn to routed RS."""
        ch = _ASYNC_ROCE
        if (
            ch is None
            or ch.inflight_seq is not None
            or self.world_size != 2
            or not can_use_prequant_fp8(down_proj)
        ):
            return False
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = q_peer.shape[0]
        if (
            my_rows <= 64
            or peer_rows <= 64
            or down_proj.weight.shape[0] != out_dim
            or (out_dim * 2) % 16 != 0
        ):
            return False
        send_nbytes = peer_rows * out_dim * 2
        my_nbytes = my_rows * out_dim * 2
        if send_nbytes <= 0 or send_nbytes > ch.slot_bytes or my_nbytes > ch.slot_bytes:
            return False
        seq, send_addr, recv_addr = ch.begin_op(send_nbytes)
        send_view = ptr_as_cuda_tensor(
            send_addr, (peer_rows, out_dim), torch.bfloat16, q_peer.device
        )
        apply_fp8_linear_into(down_proj, q_peer, send_view, scale=s_peer)
        ch.ring_doorbell(seq, send_nbytes)
        ch.stashed_shared_dbo = StashedSharedDbo(
            seq=seq,
            recv_addr=recv_addr,
            mine_fn=mine_fn,
            my_rows=my_rows,
            local_rows=L,
            out_dim=out_dim,
        )
        ch.skip_shared_experts_once = True
        return True

    def can_defer_routed_combine(self, row_elems: int, dtype: torch.dtype) -> bool:
        """Whether 0-SM RDMA routed RS can invoke split peer/own combine behind the wire."""
        ch = _ASYNC_ROCE
        if (
            ch is None
            or ch.stashed_shared_dbo is None
            or self.world_size != 2
            or dtype != torch.bfloat16
            or (row_elems * 2) % 16 != 0
        ):
            return False
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        if my_rows <= 0 or peer_rows <= 0:
            return False
        rt_send_nbytes = peer_rows * row_elems * 2
        rt_my_nbytes = my_rows * row_elems * 2
        return rt_send_nbytes <= ch.slot_bytes and rt_my_nbytes <= ch.slot_bytes

    def can_direct_l2_ticket_routed_rs(
        self, rows: int, row_elems: int, dtype: torch.dtype
    ) -> bool:
        """Whether ``moe_w2_l2_ticket_2bit`` can write peer rows straight into ``send_slot``."""
        if os.environ.get("SPARK_ERNIE_MOE_DIRECT_RS_SLOT", "1") == "0":
            return False
        ch = _ASYNC_ROCE
        if (
            ch is None
            or ch.stashed_shared_dbo is None
            or ch.pending_direct_routed_rs is not None
            or ch.stashed_direct_routed_rs is not None
            or rows != self.num_tokens
        ):
            return False
        return self.can_defer_routed_combine(row_elems, dtype)

    def begin_direct_l2_ticket_routed_rs(
        self,
        rows: int,
        row_elems: int,
        dtype: torch.dtype,
        dev: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        """Complete ``shared_peer`` RDMA after ``ws_gate_up`` and expose ``(out_lo, out_hi, L)``."""
        if not self.can_direct_l2_ticket_routed_rs(rows, row_elems, dtype):
            return None
        ch = _ASYNC_ROCE
        assert ch is not None and ch.stashed_shared_dbo is not None
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        rt_send_nbytes = peer_rows * row_elems * 2
        rt_my_nbytes = my_rows * row_elems * 2

        hd = ch.stashed_shared_dbo
        ch.stashed_shared_dbo = None
        ch.wait_op(hd.seq)
        sh_my_nbytes = hd.my_rows * hd.out_dim * 2
        sh_recv_gpu = copy_recv_slot_to_gpu(
            hd.recv_addr, sh_my_nbytes, dev, scratch_idx=0
        )

        seq_rt, send_rt_addr, recv_rt_addr = ch.begin_op(rt_send_nbytes)
        send_rt_view = ptr_as_cuda_tensor(
            send_rt_addr, (peer_rows, row_elems), dtype, dev
        )
        mine_rt = (
            get_vha_gpu_scratch(1, rt_my_nbytes, dev)
            .view(dtype)
            .view(my_rows, row_elems)
        )
        ch.pending_direct_routed_rs = (
            seq_rt,
            rt_send_nbytes,
            recv_rt_addr,
            mine_rt,
            L,
            my_rows,
            hd,
            sh_recv_gpu,
        )
        if self.rank == 0:
            return mine_rt, send_rt_view, L, True
        return send_rt_view, mine_rt, L, False

    def ring_direct_l2_ticket_routed_rs(self) -> None:
        """Ring 0-SM RDMA doorbell immediately after ``moe_w2_l2_ticket_2bit`` finishes."""
        ch = _ASYNC_ROCE
        if ch is None or ch.pending_direct_routed_rs is None:
            return
        (
            seq_rt,
            rt_send_nbytes,
            recv_rt_addr,
            mine_rt,
            L,
            my_rows,
            hd,
            sh_recv_gpu,
        ) = ch.pending_direct_routed_rs
        ch.pending_direct_routed_rs = None
        ch.ring_doorbell(seq_rt, rt_send_nbytes)
        ch.stashed_direct_routed_rs = (
            seq_rt,
            recv_rt_addr,
            mine_rt,
            L,
            my_rows,
            hd,
            sh_recv_gpu,
        )

    def reduce_scatter_routed_with_stashed_shared_dbo(
        self,
        fused_output: torch.Tensor,
        routed_combine=None,
    ) -> torch.Tensor | None:
        """Causally stage shared recv_slot BEFORE starting 0-SM routed RS, then overlap mine_fn."""
        ch = _ASYNC_ROCE
        if ch is not None and ch.stashed_direct_routed_rs is not None:
            (
                seq_rt,
                recv_rt_addr,
                mine_rt,
                L,
                my_rows,
                hd,
                sh_recv_gpu,
            ) = ch.stashed_direct_routed_rs
            ch.stashed_direct_routed_rs = None
            dev = mine_rt.device
            dtype = mine_rt.dtype
            row_elems = mine_rt.shape[1]
            sh_mine = hd.mine_fn().contiguous()
            if hd.my_rows > 0:
                ch.ready_shared_pair = (
                    sh_mine,
                    sh_recv_gpu,
                    hd.local_rows,
                    hd.my_rows,
                )
            else:
                ch.ready_shared_reduced = (sh_mine, hd.local_rows, hd.my_rows)
            ch.wait_op(seq_rt)
            if row_elems == 2048 and my_rows > 64:
                ch.ready_routed_sys_add = (mine_rt, recv_rt_addr, L, my_rows)
                if my_rows == L:
                    return mine_rt
                return (
                    get_vha_gpu_scratch(2, L * row_elems * 2, dev)
                    .view(dtype)
                    .view(L, row_elems)
                )
            out_rt = torch.empty(
                (L, *mine_rt.shape[1:]), dtype=dtype, device=dev
            )
            rt_my_packs = (my_rows * row_elems * 2) // 16
            add_recv_slot_bf16_into_gpu(mine_rt, recv_rt_addr, out_rt, rt_my_packs)
            if my_rows < L:
                out_rt[my_rows:].zero_()
            return out_rt
        if (
            ch is None
            or ch.stashed_shared_dbo is None
            or self.world_size != 2
            or fused_output.dtype != torch.bfloat16
        ):
            return None
        L = self.local_rows
        T = self.num_tokens
        if fused_output.shape[0] != T:
            return None
        row_elems = fused_output[0].numel()
        if (row_elems * 2) % 16 != 0:
            return None
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        rt_send_nbytes = peer_rows * row_elems * 2
        rt_my_nbytes = my_rows * row_elems * 2
        if (
            my_rows <= 0
            or peer_rows <= 0
            or rt_send_nbytes > ch.slot_bytes
            or rt_my_nbytes > ch.slot_bytes
        ):
            return None

        hd = ch.stashed_shared_dbo
        ch.stashed_shared_dbo = None
        dev = fused_output.device
        dtype = fused_output.dtype
        use_deferred = routed_combine is not None
        # 1) Complete shared_peer RDMA and copy hd.recv_addr to cached GPU scratch
        # BEFORE calling ch.begin_op(rt_send_nbytes) (100% preserves 2-slot causal invariant!).
        ch.wait_op(hd.seq)
        sh_my_nbytes = hd.my_rows * hd.out_dim * 2
        sh_recv_gpu = copy_recv_slot_to_gpu(
            hd.recv_addr, sh_my_nbytes, dev, scratch_idx=0
        )

        # 2) Start 0-SM RDMA RS of peer routed half and overlap own combine + shared mine_fn() behind wire!
        if use_deferred:
            peer_start, peer_stop = (L, T) if self.rank == 0 else (0, L)
            my_start, my_stop = (0, L) if self.rank == 0 else (L, T)
            seq_rt, send_rt_addr, recv_rt_addr = ch.begin_op(rt_send_nbytes)
            send_rt_view = ptr_as_cuda_tensor(
                send_rt_addr, (peer_rows, row_elems), dtype, dev
            )
            routed_combine(peer_start, peer_stop, send_rt_view)
            ch.ring_doorbell(seq_rt, rt_send_nbytes)
        else:
            xc = fused_output.contiguous()
            mine_rt = xc[:L] if self.rank == 0 else xc[L:T]
            send_rt = xc[L:T] if self.rank == 0 else xc[:L]
            seq_rt, send_rt_addr, recv_rt_addr = ch.begin_op(rt_send_nbytes)
            stage_gpu_to_send_slot(send_rt, send_rt_addr, rt_send_nbytes)
            ch.ring_doorbell(seq_rt, rt_send_nbytes)

        if use_deferred:
            mine_rt = (
                get_vha_gpu_scratch(1, rt_my_nbytes, dev)
                .view(dtype)
                .view(my_rows, row_elems)
            )
            routed_combine(my_start, my_stop, mine_rt)

        sh_mine = hd.mine_fn().contiguous()
        if hd.my_rows > 0:
            ch.ready_shared_pair = (sh_mine, sh_recv_gpu, hd.local_rows, hd.my_rows)
        else:
            ch.ready_shared_reduced = (sh_mine, hd.local_rows, hd.my_rows)

        ch.wait_op(seq_rt)
        if row_elems == 2048 and my_rows > 64:
            ch.ready_routed_sys_add = (mine_rt, recv_rt_addr, L, my_rows)
            if my_rows == L:
                return mine_rt
            return (
                get_vha_gpu_scratch(2, L * row_elems * 2, dev)
                .view(dtype)
                .view(L, row_elems)
            )
        out_rt = torch.empty(
            (L, *mine_rt.shape[1:]), dtype=mine_rt.dtype, device=dev
        )
        rt_my_packs = rt_my_nbytes // 16
        add_recv_slot_bf16_into_gpu(mine_rt, recv_rt_addr, out_rt, rt_my_packs)
        if my_rows < L:
            out_rt[my_rows:].zero_()
        return out_rt

    def pop_ready_routed_sys_add(self) -> tuple[torch.Tensor, int, int, int] | None:
        ch = _ASYNC_ROCE
        if ch is None or ch.ready_routed_sys_add is None:
            return None
        res = ch.ready_routed_sys_add
        ch.ready_routed_sys_add = None
        return res

    def pop_pending_mhc_add_pair(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        ch = _ASYNC_ROCE
        if ch is None or ch.pending_mhc_add_pair is None:
            return None
        pair = ch.pending_mhc_add_pair
        ch.pending_mhc_add_pair = None
        return pair

    def flush_pending_mhc_add_into(self, inout: torch.Tensor) -> bool:
        ch = _ASYNC_ROCE
        if ch is None or ch.pending_mhc_add_pair is None:
            return False
        sh_mine, sh_recv = ch.pending_mhc_add_pair
        ch.pending_mhc_add_pair = None
        assert inout.is_contiguous() and inout.dtype == torch.bfloat16
        assert inout.shape[0] == sh_mine.shape[0]
        my_packs = (sh_mine.numel() * 2) // 16
        if my_packs > 0:
            _add3_gpu_v4_bf16_inplace_kernel[(triton.cdiv(my_packs, 512),)](
                sh_mine,
                sh_recv,
                inout,
                my_packs,
                BLOCK_PACKS=512,
                num_warps=8,
            )
        return True

    def stash_precomputed_shared_halves(
        self, shared_mine: torch.Tensor, shared_peer: torch.Tensor
    ) -> bool:
        """Stage precomputed ``shared_peer`` for 0-SM RS and skip runner shared_experts."""
        ch = _ASYNC_ROCE
        if (
            ch is None
            or ch.inflight_seq is not None
            or self.world_size != 2
            or shared_mine.dtype != torch.bfloat16
            or shared_peer.dtype != torch.bfloat16
        ):
            return False
        mine_c = shared_mine.contiguous()
        send_c = shared_peer.contiguous()
        row_elems = mine_c[0].numel()
        if (row_elems * 2) % 16 != 0:
            return False
        send_nbytes = send_c.shape[0] * row_elems * 2
        my_nbytes = mine_c.shape[0] * row_elems * 2
        if send_nbytes <= 0 or send_nbytes > ch.slot_bytes or my_nbytes > ch.slot_bytes:
            return False
        seq, send_addr, recv_addr = ch.begin_op(send_nbytes)
        stage_gpu_to_send_slot(send_c, send_addr, send_nbytes)
        ch.ring_doorbell(seq, send_nbytes)
        ch.stashed_shared_rs = AsyncRSHandle(
            seq=seq,
            recv_addr=recv_addr,
            mine=mine_c,
            local_rows=self.local_rows,
            my_rows=mine_c.shape[0],
        )
        ch.skip_shared_experts_once = True
        return True

    def gather_fp8(
        self, x: torch.Tensor, extra: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize local BF16 rows to 1x128 UE8M0 FP8 and all-gather in ONE packet.

        Uses zero-copy 0-SM RDMA directly between ``send_slot`` and ``recv_slot``
        when ``SpAsyncRoceChannel`` is active (eliminating 7.23 GB of intermediate
        all-gather buffers per 8K prefill).
        """
        gh = self.start_gather_fp8(x, extra=extra)
        if gh is not None:
            return self.finish_gather_fp8(gh)
        x_cont = x.contiguous()
        local_rows, hidden = x_cont.shape
        q_w = hidden // 4
        s_cols = (hidden // 128 + 3) // 4
        if extra is not None:
            e_cont = extra.contiguous()
            e_i32 = e_cont.view(torch.int32).reshape(local_rows, -1)
            e_w = e_i32.shape[1]
        else:
            e_cont = None
            e_i32 = x_cont.view(torch.int32)  # unused dummy ptr
            e_w = 0
        # 16-byte (4 int32) alignment for Sparknet direct oneshot gather.
        total_w = ((q_w + s_cols + e_w + 3) // 4) * 4
        packed = _get_pack_scratch(local_rows, total_w, x.device)
        if hidden % 512 == 0 and x_cont.dtype in (torch.bfloat16, torch.float16):
            _quant_pack_fp8_gather_kernel[(local_rows,)](
                x_cont,
                e_i32,
                packed,
                x_cont.stride(0),
                H=hidden,
                S_COLS=s_cols,
                E_W=e_w,
                OUT_W=total_w,
                HAS_EXTRA=extra is not None,
                FP8_MIN=-448.0,
                FP8_MAX=448.0,
                EPS=1e-10,
                num_warps=4,
            )
        else:
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                per_token_group_quant_fp8_packed_for_deepgemm,
            )

            q_local, s_local = per_token_group_quant_fp8_packed_for_deepgemm(
                x_cont, 128, use_ue8m0=True
            )
            _pack_fp8_gather_kernel[(local_rows,)](
                q_local.view(torch.int32),
                s_local,
                e_i32 if extra is not None else q_local.view(torch.int32),
                packed,
                s_local.stride(1),
                q_w=q_w,
                s_w=s_cols,
                e_w=e_w,
                out_w=total_w,
                HAS_EXTRA=extra is not None,
                BLOCK=512,
                num_warps=8,
            )

        gathered = self.gather(packed)
        q_full = torch.empty(
            (self.num_tokens, hidden), dtype=torch.float8_e4m3fn, device=x.device
        )
        s_full = _alloc_tma_scale(self.num_tokens, s_cols, x.device)
        if e_cont is not None:
            e_full = torch.empty(
                (self.num_tokens, *e_cont.shape[1:]),
                dtype=e_cont.dtype,
                device=x.device,
            )
            e_out_i32 = e_full.view(torch.int32).reshape(self.num_tokens, e_w)
        else:
            e_full = None
            e_out_i32 = q_full.view(torch.int32)
        _unpack_fp8_gather_kernel[(self.num_tokens,)](
            gathered,
            q_full.view(torch.int32),
            s_full,
            e_out_i32,
            s_full.stride(1),
            q_w=q_w,
            s_w=s_cols,
            e_w=e_w,
            in_w=total_w,
            HAS_EXTRA=e_cont is not None,
            BLOCK=512,
            num_warps=8,
        )
        if e_full is not None:
            return q_full, s_full, e_full
        return q_full, s_full

    def start_async_rs_bf16(self, x: torch.Tensor) -> AsyncRSHandle | None:
        """Stage peer half of ``x`` ([T, H] BF16) and start 0-SM RDMA RS."""
        ch = _ASYNC_ROCE
        if ch is None or self.world_size != 2 or x.dtype != torch.bfloat16:
            return None
        xc = x.contiguous()
        L = self.local_rows
        T = self.num_tokens
        if xc.shape[0] != T:
            return None
        row_elems = xc[0].numel()
        if (row_elems * 2) % 16 != 0:
            return None
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        if my_rows <= 0 or peer_rows <= 0:
            return None
        send_nbytes = peer_rows * row_elems * 2
        if send_nbytes > ch.slot_bytes or (my_rows * row_elems * 2) > ch.slot_bytes:
            return None
        mine = xc[:L] if self.rank == 0 else xc[L:T]
        send = xc[L:T] if self.rank == 0 else xc[:L]
        seq, send_addr, recv_addr = ch.begin_op(send_nbytes)
        stage_gpu_to_send_slot(send, send_addr, send_nbytes)
        ch.ring_doorbell(seq, send_nbytes)
        return AsyncRSHandle(
            seq=seq,
            recv_addr=recv_addr,
            mine=mine,
            local_rows=L,
            my_rows=my_rows,
        )

    def finish_async_rs_bf16(self, h: AsyncRSHandle) -> torch.Tensor:
        """Wait for 0-SM RDMA completion and reduce into contiguous [L, ...] BF16."""
        ch = _ASYNC_ROCE
        assert ch is not None
        ch.wait_op(h.seq)
        out = torch.empty(
            (h.local_rows, *h.mine.shape[1:]),
            dtype=h.mine.dtype,
            device=h.mine.device,
        )
        my_packs = (h.my_rows * h.mine[0].numel() * 2) // 16
        add_recv_slot_bf16_into_gpu(h.mine, h.recv_addr, out, my_packs)
        if h.my_rows < h.local_rows:
            out[h.my_rows :].zero_()
        return out

    def stash_async_shared_rs(self, shared_out: torch.Tensor) -> bool:
        """Start 0-SM async RS of MoE shared_output prior to TileLang routed experts."""
        ch = _ASYNC_ROCE
        if ch is None or ch.inflight_seq is not None:
            return False
        h = self.start_async_rs_bf16(shared_out)
        if h is None:
            return False
        ch.stashed_shared_rs = h
        return True

    def has_stashed_shared_rs(self) -> bool:
        ch = _ASYNC_ROCE
        return ch is not None and (
            ch.stashed_shared_rs is not None
            or ch.stashed_shared_dbo is not None
            or ch.stashed_direct_routed_rs is not None
            or ch.ready_shared_reduced is not None
            or ch.ready_shared_pair is not None
        )

    def pop_stashed_shared_rs(self) -> torch.Tensor | None:
        ch = _ASYNC_ROCE
        if ch is None:
            return None
        if ch.ready_shared_pair is not None:
            sh_mine, sh_recv_gpu, l_rows, m_rows = ch.ready_shared_pair
            ch.ready_shared_pair = None
            out = torch.empty(
                (l_rows, *sh_mine.shape[1:]),
                dtype=sh_mine.dtype,
                device=sh_mine.device,
            )
            if m_rows > 0:
                torch.add(
                    sh_mine,
                    sh_recv_gpu.view(torch.bfloat16).view_as(sh_mine),
                    out=out[:m_rows],
                )
            if m_rows < l_rows:
                out[m_rows:].zero_()
            return out
        if ch.ready_shared_reduced is not None:
            sh_reduced, l_rows, m_rows = ch.ready_shared_reduced
            ch.ready_shared_reduced = None
            if m_rows == l_rows:
                return sh_reduced
            out = torch.empty(
                (l_rows, *sh_reduced.shape[1:]),
                dtype=sh_reduced.dtype,
                device=sh_reduced.device,
            )
            if m_rows > 0:
                out[:m_rows].copy_(sh_reduced)
            out[m_rows:].zero_()
            return out
        if ch.stashed_shared_dbo is not None:
            hd = ch.stashed_shared_dbo
            ch.stashed_shared_dbo = None
            sh_mine = hd.mine_fn().contiguous()
            h_tmp = AsyncRSHandle(
                seq=hd.seq,
                recv_addr=hd.recv_addr,
                mine=sh_mine,
                local_rows=hd.local_rows,
                my_rows=hd.my_rows,
            )
            return self.finish_async_rs_bf16(h_tmp)
        if ch.stashed_shared_rs is None:
            return None
        h = ch.stashed_shared_rs
        ch.stashed_shared_rs = None
        return self.finish_async_rs_bf16(h)

    def finish_stashed_shared_rs_into(self, inout: torch.Tensor) -> bool:
        """Wait for stashed shared_output 0-SM RDMA RS and add in-place into ``inout``."""
        ch = _ASYNC_ROCE
        if ch is None:
            return False
        if ch.ready_shared_pair is not None:
            sh_mine, sh_recv_gpu, l_rows, m_rows = ch.ready_shared_pair
            ch.ready_shared_pair = None
            assert inout.is_contiguous() and inout.dtype == torch.bfloat16
            assert inout.shape[0] == l_rows
            if m_rows == l_rows:
                ch.pending_mhc_add_pair = (
                    sh_mine,
                    sh_recv_gpu.view(torch.bfloat16).view_as(sh_mine),
                )
                return True
            my_packs = (m_rows * sh_mine[0].numel() * 2) // 16
            if my_packs > 0:
                _add3_gpu_v4_bf16_inplace_kernel[(triton.cdiv(my_packs, 512),)](
                    sh_mine,
                    sh_recv_gpu,
                    inout,
                    my_packs,
                    BLOCK_PACKS=512,
                    num_warps=8,
                )
            return True
        if ch.ready_shared_reduced is not None:
            sh_reduced, l_rows, m_rows = ch.ready_shared_reduced
            ch.ready_shared_reduced = None
            assert inout.shape[0] == l_rows
            if m_rows > 0:
                inout[:m_rows].add_(sh_reduced)
            return True
        if ch.stashed_shared_dbo is not None:
            hd = ch.stashed_shared_dbo
            ch.stashed_shared_dbo = None
            sh_mine = hd.mine_fn().contiguous()
            ch.wait_op(hd.seq)
            assert inout.is_contiguous() and inout.dtype == torch.bfloat16
            assert inout.shape[0] == hd.local_rows
            my_packs = (hd.my_rows * sh_mine[0].numel() * 2) // 16
            if my_packs > 0:
                _add3_v4_bf16_inplace_kernel[(triton.cdiv(my_packs, 512),)](
                    sh_mine,
                    hd.recv_addr,
                    inout,
                    my_packs,
                    BLOCK_PACKS=512,
                    num_warps=8,
                )
            return True
        if ch.stashed_shared_rs is None:
            return False
        h = ch.stashed_shared_rs
        ch.stashed_shared_rs = None
        ch.wait_op(h.seq)
        assert inout.is_contiguous() and inout.dtype == torch.bfloat16
        assert inout.shape[0] == h.local_rows
        my_packs = (h.my_rows * h.mine[0].numel() * 2) // 16
        if my_packs > 0:
            _add3_v4_bf16_inplace_kernel[(triton.cdiv(my_packs, 512),)](
                h.mine,
                h.recv_addr,
                inout,
                my_packs,
                BLOCK_PACKS=512,
                num_warps=8,
            )
        return True

    def peer_first_fp8_linear_rs_dbo(
        self,
        linear: torch.nn.Module,
        q_mine: torch.Tensor,
        s_mine: torch.Tensor,
        q_peer: torch.Tensor,
        s_peer: torch.Tensor,
        mine_prep_fn: Any = None,
    ) -> torch.Tensor | None:
        """Compute Peer-Half linear directly into send_slot, start 0-SM RS, overlap Own-Half."""
        ch = _ASYNC_ROCE
        if (
            ch is None
            or ch.inflight_seq is not None
            or self.world_size != 2
            or not can_use_prequant_fp8(linear)
        ):
            return None
        L = self.local_rows
        my_rows = L if self.rank == 0 else self.num_tokens - L
        peer_rows = q_peer.shape[0]
        if my_rows <= 64 or peer_rows <= 64:
            return None
        out_dim = linear.weight.shape[0]
        if (out_dim * 2) % 16 != 0:
            return None
        send_nbytes = peer_rows * out_dim * 2
        my_nbytes = my_rows * out_dim * 2
        if send_nbytes > ch.slot_bytes or my_nbytes > ch.slot_bytes:
            return None

        seq, send_addr, recv_addr = ch.begin_op(send_nbytes)
        send_view = ptr_as_cuda_tensor(
            send_addr, (peer_rows, out_dim), torch.bfloat16, q_peer.device
        )
        apply_fp8_linear_into(linear, q_peer, send_view, scale=s_peer)
        ch.ring_doorbell(seq, send_nbytes)

        if mine_prep_fn is not None:
            q_mine, s_mine = mine_prep_fn()
        mine_out = torch.empty(
            (my_rows, out_dim), dtype=torch.bfloat16, device=q_peer.device
        )
        apply_fp8_linear_into(linear, q_mine, mine_out, scale=s_mine)

        ch.wait_op(seq)
        out = torch.empty((L, out_dim), dtype=torch.bfloat16, device=q_peer.device)
        my_packs = my_nbytes // 16
        add_recv_slot_bf16_into_gpu(mine_out, recv_addr, out, my_packs)
        if my_rows < L:
            out[my_rows:].zero_()
        return out

    def _tp2_direct_mesh_rs_many(
        self, tensors: tuple[torch.Tensor, ...], mesh: Any
    ) -> tuple[torch.Tensor, ...] | None:
        """Zero-SM batched TP2 reduce_scatter via chunked DirectMesh P2P exchange."""
        if not tensors or len(tensors) > 4:
            return None
        L = self.local_rows
        T = self.num_tokens
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        max_rows = max(my_rows, peer_rows)
        st = torch.cuda.current_stream(tensors[0].device)

        mines: list[torch.Tensor] = []
        sends: list[torch.Tensor] = []
        outs: list[torch.Tensor] = []
        bytes_per_row = 0
        for x in tensors:
            xc = x.contiguous()
            if self.rank == 0:
                mine = xc[:L]
                send = xc[L:T]
            else:
                mine = xc[L:T]
                send = xc[:L]
            out = torch.empty((L, *xc.shape[1:]), dtype=xc.dtype, device=xc.device)
            if my_rows < L:
                out[my_rows:].zero_()
            row_elems = 1
            for d in xc.shape[1:]:
                row_elems *= int(d)
            bytes_per_row += row_elems * xc.element_size()
            mines.append(mine)
            sends.append(send)
            outs.append(out)

        if max_rows == 0:
            return tuple(outs)

        half_cap = int(mesh._p2p_arena_half_cap())
        usable_budget = max(65536, (half_cap - 65536) // 2)
        chunk_rows = max(1, min(max_rows, usable_budget // max(bytes_per_row, 1)))
        row_off = 0
        while row_off < max_rows:
            s_stride = min(chunk_rows, max_rows - row_off)
            tx_cnt = max(0, min(s_stride, peer_rows - row_off))
            rx_cnt = max(0, min(s_stride, my_rows - row_off))
            tx_slices = [s[row_off : row_off + tx_cnt] for s in sends]
            rx_views, wait_fn = mesh.p2p_exchange_many_async(
                tx_slices,
                recv_rows=[rx_cnt] * len(tensors),
                stride_rows=[s_stride] * len(tensors),
                stream=st,
            )
            wait_fn(st)
            if rx_cnt > 0:
                with torch.cuda.stream(st):
                    for mine, rx_v, out in zip(mines, rx_views, outs):
                        m_sl = mine[row_off : row_off + rx_cnt]
                        o_sl = out[row_off : row_off + rx_cnt]
                        if m_sl.is_floating_point() and m_sl.dtype != torch.float64:
                            o_sl.copy_(
                                (m_sl.to(torch.float32) + rx_v.to(torch.float32)).to(out.dtype)
                            )
                        else:
                            torch.add(m_sl, rx_v, out=o_sl)
            row_off += s_stride
        return tuple(outs)

    def _tp2_pynccl_rs_many(
        self, tensors: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...] | None:
        """Zero-copy batched TP2 reduce_scatter via PyNCCL or Zero-SM DirectMesh.

        Eliminates ``torch.cat((fused, shared), dim=-1)`` (38 ms @ 8K),
        ``packed[..., :r_dim].contiguous()`` (14 ms @ 8K), and ``F.pad``
        full-tensor copies on odd ``num_tokens`` (85 ms @ 8K), returning
        contiguous ``[local_rows, ...]`` BF16 outputs directly.
        """
        if self.world_size != 2:
            return None
        dev_comm = get_tp_group().device_communicator
        tp_comm = getattr(dev_comm, "pynccl_comm", None)
        if tp_comm is None or tp_comm.disabled:
            if torch.cuda.is_current_stream_capturing():
                return None
            roce_comm = getattr(dev_comm, "roce_ar_comm", None)
            mesh = getattr(roce_comm, "direct_mesh", None) if roce_comm is not None else None
            if mesh is not None and not getattr(mesh, "failed", True):
                return self._tp2_direct_mesh_rs_many(tensors, mesh)
            return None
        L = self.local_rows
        T = self.num_tokens
        peer = 1 - self.rank
        my_rows = L if self.rank == 0 else T - L
        peer_rows = T - L if self.rank == 0 else L
        stream = torch.cuda.current_stream()

        sends: list[torch.Tensor] = []
        recvs: list[torch.Tensor] = []
        mines: list[torch.Tensor] = []
        for x in tensors:
            xc = x.contiguous()
            if self.rank == 0:
                mine = xc[:L]
                send = xc[L:T]
            else:
                mine = xc[L:T]
                send = xc[:L]
            recv = torch.empty(
                (my_rows, *xc.shape[1:]), dtype=xc.dtype, device=xc.device
            )
            mines.append(mine)
            sends.append(send)
            recvs.append(recv)

        tp_comm.nccl.ncclGroupStart()
        for send, recv in zip(sends, recvs):
            if peer_rows > 0:
                tp_comm.send(send, peer, stream)
            if my_rows > 0:
                tp_comm.recv(recv, peer, stream)
        tp_comm.nccl.ncclGroupEnd()

        outs: list[torch.Tensor] = []
        for mine, recv in zip(mines, recvs):
            if my_rows == L:
                outs.append(mine + recv)
            else:
                out = torch.empty(
                    (L, *mine.shape[1:]), dtype=mine.dtype, device=mine.device
                )
                if my_rows > 0:
                    torch.add(mine, recv, out=out[:my_rows])
                out[my_rows:].zero_()
                outs.append(out)
        return tuple(outs)

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        if self.world_size == 2:
            res = self._tp2_pynccl_rs_many((x,))
            if res is not None:
                return res[0]
        return tensor_model_parallel_reduce_scatter(self.pad(x), dim=0)

    def reduce_scatter_pair(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched reduce_scatter of two same-row tensors without torch.cat."""
        res = self._tp2_pynccl_rs_many((a, b))
        if res is not None:
            return res[0], res[1]
        r_dim = a.shape[-1]
        packed = self.reduce_scatter(torch.cat((a, b), dim=-1))
        return packed[..., :r_dim].contiguous(), packed[..., r_dim:]


@triton.jit
def _add3_v4_bf16_inplace_kernel(
    mine_ptr,
    recv_addr,
    inout_ptr,
    n_packs,
    BLOCK_PACKS: tl.constexpr,
):
    """16B PTX ``inout = round_bf16(mine + sys_load(recv_addr)) + inout``."""
    p_idx = tl.program_id(0).to(tl.int64) * BLOCK_PACKS + tl.arange(0, BLOCK_PACKS)
    pm = p_idx < n_packs
    m_safe = tl.where(pm, mine_ptr.to(tl.int64) + p_idx * 16, mine_ptr.to(tl.int64))
    r_safe = tl.where(pm, recv_addr + p_idx * 16, recv_addr)
    o_safe = tl.where(pm, inout_ptr.to(tl.int64) + p_idx * 16, inout_ptr.to(tl.int64))
    _ = tl.inline_asm_elementwise(
        "{\n\t"
        ".reg .pred %pm;\n\t"
        ".reg .b32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;\n\t"
        ".reg .b32 %f0, %f1, %f2, %f3, %s0, %s1, %s2, %s3;\n\t"
        "setp.ne.u32 %pm, $4, 0;\n\t"
        "@%pm ld.global.v4.u32 {%a0, %a1, %a2, %a3}, [$1];\n\t"
        "@%pm ld.relaxed.sys.global.v4.u32 {%b0, %b1, %b2, %b3}, [$2];\n\t"
        "@%pm ld.global.v4.u32 {%f0, %f1, %f2, %f3}, [$3];\n\t"
        "@%pm add.rn.bf16x2 %s0, %a0, %b0;\n\t"
        "@%pm add.rn.bf16x2 %s1, %a1, %b1;\n\t"
        "@%pm add.rn.bf16x2 %s2, %a2, %b2;\n\t"
        "@%pm add.rn.bf16x2 %s3, %a3, %b3;\n\t"
        "@%pm add.rn.bf16x2 %s0, %s0, %f0;\n\t"
        "@%pm add.rn.bf16x2 %s1, %s1, %f1;\n\t"
        "@%pm add.rn.bf16x2 %s2, %s2, %f2;\n\t"
        "@%pm add.rn.bf16x2 %s3, %s3, %f3;\n\t"
        "@%pm st.global.v4.u32 [$3], {%s0, %s1, %s2, %s3};\n\t"
        "mov.u32 $0, 0;\n\t"
        "}",
        "=r,l,l,l,r",
        [m_safe, r_safe, o_safe, pm.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _add3_gpu_v4_bf16_inplace_kernel(
    mine_ptr,
    peer_gpu_ptr,
    inout_ptr,
    n_packs,
    BLOCK_PACKS: tl.constexpr,
):
    """16B cached GPU ``inout = round_bf16(mine + peer_gpu) + inout``."""
    p_idx = tl.program_id(0).to(tl.int64) * BLOCK_PACKS + tl.arange(0, BLOCK_PACKS)
    pm = p_idx < n_packs
    m_safe = tl.where(pm, mine_ptr.to(tl.int64) + p_idx * 16, mine_ptr.to(tl.int64))
    p_safe = tl.where(
        pm, peer_gpu_ptr.to(tl.int64) + p_idx * 16, peer_gpu_ptr.to(tl.int64)
    )
    o_safe = tl.where(pm, inout_ptr.to(tl.int64) + p_idx * 16, inout_ptr.to(tl.int64))
    _ = tl.inline_asm_elementwise(
        "{\n\t"
        ".reg .pred %pm;\n\t"
        ".reg .b32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;\n\t"
        ".reg .b32 %f0, %f1, %f2, %f3, %s0, %s1, %s2, %s3;\n\t"
        "setp.ne.u32 %pm, $4, 0;\n\t"
        "@%pm ld.global.v4.u32 {%a0, %a1, %a2, %a3}, [$1];\n\t"
        "@%pm ld.global.v4.u32 {%b0, %b1, %b2, %b3}, [$2];\n\t"
        "@%pm ld.global.v4.u32 {%f0, %f1, %f2, %f3}, [$3];\n\t"
        "@%pm add.rn.bf16x2 %s0, %a0, %b0;\n\t"
        "@%pm add.rn.bf16x2 %s1, %a1, %b1;\n\t"
        "@%pm add.rn.bf16x2 %s2, %a2, %b2;\n\t"
        "@%pm add.rn.bf16x2 %s3, %a3, %b3;\n\t"
        "@%pm add.rn.bf16x2 %s0, %s0, %f0;\n\t"
        "@%pm add.rn.bf16x2 %s1, %s1, %f1;\n\t"
        "@%pm add.rn.bf16x2 %s2, %s2, %f2;\n\t"
        "@%pm add.rn.bf16x2 %s3, %s3, %f3;\n\t"
        "@%pm st.global.v4.u32 [$3], {%s0, %s1, %s2, %s3};\n\t"
        "mov.u32 $0, 0;\n\t"
        "}",
        "=r,l,l,l,r",
        [m_safe, p_safe, o_safe, pm.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


def _get_pack_scratch(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    """Allocate a transient scratch buffer for eager SP gather_fp8 packing."""
    return torch.empty((rows, cols), dtype=torch.int32, device=device)


_CURRENT_SP: ContextVar[ErnieSPRows | None] = ContextVar("ernie55_sp_rows", default=None)
_PREQUANT_FP8: ContextVar[dict[int, torch.Tensor] | None] = ContextVar(
    "ernie55_prequant_fp8", default=None
)


def lookup_prequant_fp8(x: torch.Tensor) -> torch.Tensor | None:
    cache = _PREQUANT_FP8.get()
    if cache is None:
        return None
    return cache.get(x.data_ptr())


@contextmanager
def prequant_fp8_context(q: torch.Tensor, scale: torch.Tensor) -> Iterator[None]:
    prev = _PREQUANT_FP8.get()
    merged = {q.data_ptr(): scale} if prev is None else {**prev, q.data_ptr(): scale}
    tok = _PREQUANT_FP8.set(merged)
    try:
        yield
    finally:
        _PREQUANT_FP8.reset(tok)


def can_use_prequant_fp8(linear: object) -> bool:
    from vllm.model_executor.kernels.linear.scaled_mm.deep_gemm import (
        DeepGemmFp8BlockScaledMMKernel,
    )

    qm = getattr(linear, "quant_method", None)
    prefill_fp8 = getattr(qm, "prefill_fp8", qm)
    kernel = getattr(prefill_fp8, "fp8_linear", None)
    return (
        isinstance(kernel, DeepGemmFp8BlockScaledMMKernel)
        and getattr(kernel, "use_deep_gemm_e8m0", False)
    )


def current_sp() -> ErnieSPRows | None:
    return _CURRENT_SP.get()


_L42_TRIM_ENABLED = os.environ.get("SPARK_ERNIE_L42_TRIM", "1") != "0"


@dataclass(frozen=True)
class ErnieL42TrimPlan:
    """Last-layer (Layer 42) prefill trim plan for a single eager step."""

    kept_idx: torch.Tensor  # 1D int64 on GPU; empty => pure intermediate chunk
    kept_tuple: tuple[int, ...]  # CPU tuple matching kept_idx (avoids GPU sync)
    num_tokens: int
    is_intermediate: bool


_CURRENT_L42_TRIM: ContextVar[ErnieL42TrimPlan | None] = ContextVar(
    "ernie_l42_trim", default=None
)


def current_l42_trim() -> ErnieL42TrimPlan | None:
    return _CURRENT_L42_TRIM.get()


@contextmanager
def ernie_l42_trim_context(
    plan: ErnieL42TrimPlan | None,
) -> Iterator[ErnieL42TrimPlan | None]:
    if plan is None:
        yield None
        return
    tok = _CURRENT_L42_TRIM.set(plan)
    try:
        yield plan
    finally:
        _CURRENT_L42_TRIM.reset(tok)


@contextmanager
def suspend_sp_context() -> Iterator[None]:
    """Temporarily disable SP so tail-only Layer 42 runs replicated across TP ranks."""
    tok = _CURRENT_SP.set(None)
    try:
        yield
    finally:
        _CURRENT_SP.reset(tok)


def sp_gather_selected_rows(
    sp: ErnieSPRows,
    kept_idx: torch.Tensor,
    *tensors: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Gather global rows ``kept_idx`` from SP-local ``[L, ...]`` tensors (bit-exact)."""
    k = int(kept_idx.numel())
    if k == 0:
        return tuple(t[:0] for t in tensors)
    if sp.world_size == 1:
        return tuple(t[kept_idx] for t in tensors)
    assert sp.world_size == 2
    L = sp.local_rows
    if sp.rank == 0:
        local_idx = kept_idx.clamp(0, L - 1)
    else:
        local_idx = (kept_idx - L).clamp(0, L - 1)
    is_r0 = kept_idx < L
    tp_group = get_tp_group()
    out: list[torch.Tensor] = []
    for t in tensors:
        sel = t[local_idx].contiguous()
        gathered = tp_group.all_gather(sel, dim=0)
        mask = is_r0.view((k,) + (1,) * (t.ndim - 1))
        out.append(torch.where(mask, gathered[:k], gathered[k : 2 * k]))
    return tuple(out)


_STRICT_PREFILL_INVARIANCE = (
    os.environ.get("SPARK_ERNIE_STRICT_PREFILL_INVARIANCE", "0") != "0"
)


def should_use_sp(num_tokens: int) -> bool:
    if _STRICT_PREFILL_INVARIANCE:
        return False
    if num_tokens <= SP_MIN_TOKENS:
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if get_pp_group().world_size > 1:
        return False
    return get_tensor_model_parallel_world_size() > 1


@contextmanager
def ernie_sp_context(num_tokens: int) -> Iterator[ErnieSPRows | None]:
    if not should_use_sp(num_tokens):
        yield None
        return
    sp = ErnieSPRows(
        num_tokens=num_tokens,
        world_size=get_tensor_model_parallel_world_size(),
        rank=get_tensor_model_parallel_rank(),
    )
    tok = _CURRENT_SP.set(sp)
    try:
        yield sp
    finally:
        if _ASYNC_ROCE is not None:
            _ASYNC_ROCE.abort_if_inflight()
        _CURRENT_SP.reset(tok)
