# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-spill TileLang GLP v1-v4 steering and row-marking kernels for ERNIE 5.5 (H=4096).

Adapted from ``spark_ds41.tilelang.{glp,glp_rows}`` for ERNIE 5.5's 4096-wide
4-stream Sinkhorn mHC decoder (``threads=256, vec=8 -> chunks=2``) and 3-D
``post_mix [T, hc_mult, 1]`` convention.

Implements the full GLP v1-v4 projection contract in FP32:

    h <- h - sum_{j=0}^{rank-1} alphas[j] * phi(probe[j] . h - bias[j]) * direction[j]

where ``phi(x) = x`` (``clamp_relu=False``) or ``max(0, x)`` (``clamp_relu=True``),
across all four multi-copy stream conventions (``per_stream``, ``mean``,
``single``, ``concat``). Unmarked rows (``rows[t] == 0``) exit before any
barrier or memory write so stock requests remain 0-ULP bit-identical.
"""

# No `from __future__ import annotations`: TileLang evaluates @T.prim_func
# type annotations eagerly to resolve symbolic shapes.
from functools import cache

import tilelang
import tilelang.language as T
import torch

from vllm.models.deepseek_v4_1.tilelang import pdl, prepare

STREAM_CONVENTIONS = ("per_stream", "mean", "single", "concat")
_MARK_THREADS = 128
_IDX_DTYPES = {torch.int32: "int32", torch.int64: "int64"}
_ZERO_BIASES: dict[tuple[torch.device, int], torch.Tensor] = {}


def _zero_bias(device: torch.device, rank: int) -> torch.Tensor:
    key = (device, rank)
    tensor = _ZERO_BIASES.get(key)
    if tensor is None:
        tensor = torch.zeros((rank,), dtype=torch.float32, device=device)
        _ZERO_BIASES[key] = tensor
    return tensor


def _pick_threads(hidden: int, vec: int = 8) -> int:
    for th in (256, 320, 512, 128):
        if th % 32 == 0 and hidden % (th * vec) == 0:
            return th
    raise ValueError(
        f"No warp-aligned thread count divides hidden={hidden} with vec={vec}"
    )


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def glp_steer_kernel(
    hc_mult: int,
    hidden: int,
    stream_convention: str = "per_stream",
    rank: int = 1,
    clamp_relu: bool = False,
    threads: int | None = None,
    vec: int = 8,
):
    if threads is None:
        threads = _pick_threads(hidden, vec)
    assert hidden % (threads * vec) == 0 and threads % 32 == 0
    assert stream_convention in STREAM_CONVENTIONS
    assert rank >= 1
    chunks = hidden // (threads * vec)
    warps = threads // 32
    span = chunks * vec
    dir_width = hc_mult * hidden if stream_convention == "concat" else hidden
    scale_streams = hc_mult if stream_convention == "per_stream" else 1
    scale_total = scale_streams * rank
    scale_iters = (scale_total + threads - 1) // threads
    tokens = T.dynamic("tokens")

    @T.prim_func
    def glp_steer(
        x: T.Tensor((tokens, hidden), T.bfloat16),
        residual: T.Tensor((tokens, hc_mult, hidden), T.bfloat16),
        post: T.Tensor((tokens, hc_mult), T.float32),
        comb: T.Tensor((tokens, hc_mult, hc_mult), T.float32),
        rows: T.Tensor((tokens,), T.int32),
        direction: T.Tensor((rank, dir_width), T.float32),
        probe: T.Tensor((rank, dir_width), T.float32),
        bias: T.Tensor((rank,), T.float32),
        alphas: T.Tensor((rank,), T.float32),
    ):
        with T.Kernel(tokens, threads=threads) as t:
            pdl.chain()
            tx = T.get_thread_binding()
            # Unmarked rows leave before any barrier or write (bit-exact no-op).
            if rows[t] == 0:
                T.thread_return()
            hs = T.alloc_local((hc_mult * span,), T.float32)
            wv = T.alloc_local((vec,), T.float32)
            xv = T.alloc_local((vec,), T.bfloat16)
            rv = T.alloc_local((hc_mult * vec,), T.bfloat16)
            pm = T.alloc_local((hc_mult,), T.float32)
            cm = T.alloc_local((hc_mult * hc_mult,), T.float32)
            acc = T.alloc_local((scale_streams,), T.float32)
            delta = T.alloc_local((scale_streams * vec,), T.float32)
            fold = T.alloc_var(T.float32)
            total = T.alloc_var(T.float32)
            val = T.alloc_var(T.float32)
            sc = T.alloc_var(T.float32)
            partial = T.alloc_shared((scale_streams, rank, warps), T.float32)
            scale = T.alloc_shared((scale_streams, rank), T.float32)

            for n in T.unroll(hc_mult):
                pm[n] = post[t, n]
            for m in T.unroll(hc_mult):
                for n in T.unroll(hc_mult):
                    cm[m * hc_mult + n] = comb[t, m, n]

            # Pass 1: fold x + residual into hs[hc_mult, span] matching mhc_post FMA order.
            for c in T.serial(chunks):
                for v in T.vectorized(vec):
                    xv[v] = x[t, (c * threads + tx) * vec + v]
                for m in T.unroll(hc_mult):
                    for v in T.vectorized(vec):
                        rv[m * vec + v] = residual[t, m, (c * threads + tx) * vec + v]
                for n in T.unroll(hc_mult):
                    for v in T.unroll(vec):
                        fold = cm[n] * T.Cast(T.float32, rv[v])
                        fold = T.fma(pm[n], T.Cast(T.float32, xv[v]), fold)
                        for m in T.unroll(1, hc_mult):
                            fold = T.fma(
                                cm[m * hc_mult + n],
                                T.Cast(T.float32, rv[m * vec + v]),
                                fold,
                            )
                        hs[n * span + c * vec + v] = T.Cast(
                            T.float32, T.Cast(T.bfloat16, fold)
                        )

            # Pass 2: fixed-order FP32 dot products with probe[j], then bias & clamp.
            if stream_convention == "mean":
                for j in T.serial(rank):
                    acc[0] = T.float32(0)
                    for c in T.serial(chunks):
                        for v in T.vectorized(vec):
                            wv[v] = probe[j, (c * threads + tx) * vec + v]
                        for v in T.unroll(vec):
                            fold = hs[c * vec + v]
                            for n in T.unroll(1, hc_mult):
                                fold = fold + hs[n * span + c * vec + v]
                            acc[0] += (fold / T.float32(hc_mult)) * wv[v]
                    acc[0] = T.warp_reduce_sum(acc[0])
                    if tx % 32 == 0:
                        partial[0, j, tx // 32] = acc[0]
            elif stream_convention == "single":
                for j in T.serial(rank):
                    acc[0] = T.float32(0)
                    for c in T.serial(chunks):
                        for v in T.vectorized(vec):
                            wv[v] = probe[j, (c * threads + tx) * vec + v]
                        for v in T.unroll(vec):
                            acc[0] += hs[c * vec + v] * wv[v]
                    acc[0] = T.warp_reduce_sum(acc[0])
                    if tx % 32 == 0:
                        partial[0, j, tx // 32] = acc[0]
            elif stream_convention == "concat":
                for j in T.serial(rank):
                    acc[0] = T.float32(0)
                    for c in T.serial(chunks):
                        for n in T.unroll(hc_mult):
                            for v in T.vectorized(vec):
                                wv[v] = probe[
                                    j, n * hidden + (c * threads + tx) * vec + v
                                ]
                            for v in T.unroll(vec):
                                acc[0] += hs[n * span + c * vec + v] * wv[v]
                    acc[0] = T.warp_reduce_sum(acc[0])
                    if tx % 32 == 0:
                        partial[0, j, tx // 32] = acc[0]
            else:  # per_stream
                for j in T.serial(rank):
                    for n in T.unroll(hc_mult):
                        acc[n] = T.float32(0)
                    for c in T.serial(chunks):
                        for v in T.vectorized(vec):
                            wv[v] = probe[j, (c * threads + tx) * vec + v]
                        for n in T.unroll(hc_mult):
                            for v in T.unroll(vec):
                                acc[n] += hs[n * span + c * vec + v] * wv[v]
                    for n in T.unroll(hc_mult):
                        acc[n] = T.warp_reduce_sum(acc[n])
                        if tx % 32 == 0:
                            partial[n, j, tx // 32] = acc[n]

            T.sync_threads()
            for it in T.serial(scale_iters):
                flat = it * threads + tx
                if flat < scale_total:
                    s_idx = flat // rank
                    j_idx = flat % rank
                    total = T.float32(0)
                    for w in T.serial(warps):
                        total += partial[s_idx, j_idx, w]
                    val = total - bias[j_idx]
                    if clamp_relu:
                        val = T.max(T.float32(0), val)
                    scale[s_idx, j_idx] = alphas[j_idx] * val
            T.sync_threads()

            # Pass 3: subtract sum_j scale[s, j] * direction[j] and write residual.
            if stream_convention == "concat":
                for c in T.serial(chunks):
                    for n in T.unroll(hc_mult):
                        for v in T.unroll(vec):
                            delta[v] = T.float32(0)
                        for j in T.serial(rank):
                            sc = scale[0, j]
                            for v in T.vectorized(vec):
                                wv[v] = direction[
                                    j, n * hidden + (c * threads + tx) * vec + v
                                ]
                            for v in T.unroll(vec):
                                delta[v] = delta[v] + sc * wv[v]
                        for v in T.vectorized(vec):
                            residual[t, n, (c * threads + tx) * vec + v] = T.Cast(
                                T.bfloat16,
                                hs[n * span + c * vec + v] - delta[v],
                            )
            elif stream_convention == "single":
                for c in T.serial(chunks):
                    for v in T.unroll(vec):
                        delta[v] = T.float32(0)
                    for j in T.serial(rank):
                        sc = scale[0, j]
                        for v in T.vectorized(vec):
                            wv[v] = direction[j, (c * threads + tx) * vec + v]
                        for v in T.unroll(vec):
                            delta[v] = delta[v] + sc * wv[v]
                    for v in T.vectorized(vec):
                        residual[t, 0, (c * threads + tx) * vec + v] = T.Cast(
                            T.bfloat16,
                            hs[c * vec + v] - delta[v],
                        )
                    for n in T.unroll(1, hc_mult):
                        for v in T.vectorized(vec):
                            residual[t, n, (c * threads + tx) * vec + v] = T.Cast(
                                T.bfloat16,
                                hs[n * span + c * vec + v],
                            )
            elif stream_convention == "mean":
                for c in T.serial(chunks):
                    for v in T.unroll(vec):
                        delta[v] = T.float32(0)
                    for j in T.serial(rank):
                        sc = scale[0, j]
                        for v in T.vectorized(vec):
                            wv[v] = direction[j, (c * threads + tx) * vec + v]
                        for v in T.unroll(vec):
                            delta[v] = delta[v] + sc * wv[v]
                    for n in T.unroll(hc_mult):
                        for v in T.vectorized(vec):
                            residual[t, n, (c * threads + tx) * vec + v] = T.Cast(
                                T.bfloat16,
                                hs[n * span + c * vec + v] - delta[v],
                            )
            else:  # per_stream
                for c in T.serial(chunks):
                    for n in T.unroll(hc_mult):
                        for v in T.unroll(vec):
                            delta[n * vec + v] = T.float32(0)
                    for j in T.serial(rank):
                        for v in T.vectorized(vec):
                            wv[v] = direction[j, (c * threads + tx) * vec + v]
                        for n in T.unroll(hc_mult):
                            sc = scale[n, j]
                            for v in T.unroll(vec):
                                delta[n * vec + v] = delta[n * vec + v] + sc * wv[v]
                    for n in T.unroll(hc_mult):
                        for v in T.vectorized(vec):
                            residual[t, n, (c * threads + tx) * vec + v] = T.Cast(
                                T.bfloat16,
                                hs[n * span + c * vec + v] - delta[n * vec + v],
                            )

            if tx < hc_mult * hc_mult:
                comb[t, tx // hc_mult, tx % hc_mult] = T.if_then_else(
                    tx // hc_mult == tx % hc_mult, T.float32(1), T.float32(0)
                )
            if tx < hc_mult:
                post[t, tx] = T.float32(0)

    return glp_steer


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def glp_steer_write_kernel(
    hidden: int,
    rank: int = 1,
    clamp_relu: bool = False,
    threads: int | None = None,
    vec: int = 8,
):
    if threads is None:
        threads = _pick_threads(hidden, vec)
    assert hidden % (threads * vec) == 0 and threads % 32 == 0
    assert rank >= 1
    chunks = hidden // (threads * vec)
    warps = threads // 32
    span = chunks * vec
    scale_iters = (rank + threads - 1) // threads
    tokens = T.dynamic("tokens")

    @T.prim_func
    def glp_steer_write(
        x: T.Tensor((tokens, hidden), T.bfloat16),
        rows: T.Tensor((tokens,), T.int32),
        direction: T.Tensor((rank, hidden), T.float32),
        probe: T.Tensor((rank, hidden), T.float32),
        bias: T.Tensor((rank,), T.float32),
        alphas: T.Tensor((rank,), T.float32),
    ):
        with T.Kernel(tokens, threads=threads) as t:
            pdl.chain()
            tx = T.get_thread_binding()
            if rows[t] == 0:
                T.thread_return()
            hs = T.alloc_local((span,), T.float32)
            wv = T.alloc_local((vec,), T.float32)
            delta = T.alloc_local((vec,), T.float32)
            xv = T.alloc_local((vec,), T.bfloat16)
            acc = T.alloc_var(T.float32)
            total = T.alloc_var(T.float32)
            val = T.alloc_var(T.float32)
            sc = T.alloc_var(T.float32)
            partial = T.alloc_shared((rank, warps), T.float32)
            scale = T.alloc_shared((rank,), T.float32)

            for c in T.serial(chunks):
                for v in T.vectorized(vec):
                    xv[v] = x[t, (c * threads + tx) * vec + v]
                for v in T.unroll(vec):
                    hs[c * vec + v] = T.Cast(T.float32, xv[v])

            for j in T.serial(rank):
                acc = T.float32(0)
                for c in T.serial(chunks):
                    for v in T.vectorized(vec):
                        wv[v] = probe[j, (c * threads + tx) * vec + v]
                    for v in T.unroll(vec):
                        acc += hs[c * vec + v] * wv[v]
                acc = T.warp_reduce_sum(acc)
                if tx % 32 == 0:
                    partial[j, tx // 32] = acc

            T.sync_threads()
            for it in T.serial(scale_iters):
                j_idx = it * threads + tx
                if j_idx < rank:
                    total = T.float32(0)
                    for w in T.serial(warps):
                        total += partial[j_idx, w]
                    val = total - bias[j_idx]
                    if clamp_relu:
                        val = T.max(T.float32(0), val)
                    scale[j_idx] = alphas[j_idx] * val
            T.sync_threads()

            for c in T.serial(chunks):
                for v in T.unroll(vec):
                    delta[v] = T.float32(0)
                for j in T.serial(rank):
                    sc = scale[j]
                    for v in T.vectorized(vec):
                        wv[v] = direction[j, (c * threads + tx) * vec + v]
                    for v in T.unroll(vec):
                        delta[v] = delta[v] + sc * wv[v]
                for v in T.vectorized(vec):
                    x[t, (c * threads + tx) * vec + v] = T.Cast(
                        T.bfloat16,
                        hs[c * vec + v] - delta[v],
                    )

    return glp_steer_write


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def mark_rows_kernel(idx_dtype: str):
    tokens = T.dynamic("tokens")
    num_reqs = T.dynamic("num_reqs")
    starts_len = T.dynamic("starts_len")
    max_reqs = T.dynamic("max_reqs")

    @T.prim_func
    def mark_rows_fn(
        rows: T.Tensor((tokens,), T.int32),
        idx_mapping: T.Tensor((num_reqs,), idx_dtype),
        query_start_loc: T.Tensor((starts_len,), T.int32),
        marks: T.Tensor((max_reqs,), T.int32),
    ):
        with T.Kernel(T.ceildiv(tokens, _MARK_THREADS), threads=_MARK_THREADS) as b:
            t = b * _MARK_THREADS + T.get_thread_binding()
            mark = T.alloc_var(T.int32, init=0)
            if t < tokens:
                for r in T.serial(num_reqs):
                    if (query_start_loc[r] <= t) & (t < query_start_loc[r + 1]):
                        mark = marks[idx_mapping[r]]
                rows[t] = mark

    return mark_rows_fn


@cache
def _steer_bound(
    hc_mult: int,
    hidden: int,
    stream_convention: str = "per_stream",
    rank: int = 1,
    clamp_relu: bool = False,
):
    return glp_steer_kernel(hc_mult, hidden, stream_convention, rank, clamp_relu)


@cache
def _write_bound(hidden: int, rank: int = 1, clamp_relu: bool = False):
    return glp_steer_write_kernel(hidden, rank, clamp_relu)


@cache
def _mark_bound(idx_dtype: str):
    return mark_rows_kernel(idx_dtype)


def _as_2d_vectors(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    raise ValueError(f"GLP {name} must be 1-D or 2-D, got {list(tensor.shape)}")


def glp_steer(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    rows: torch.Tensor,
    direction: torch.Tensor,
    alpha: torch.Tensor,
    mean_streams: bool = False,
    *,
    probe: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    stream_convention: str | None = None,
    clamp_relu: bool = False,
) -> None:
    tokens, hidden = x.shape
    if tokens == 0:
        return
    if stream_convention is None:
        stream_convention = "mean" if mean_streams else "per_stream"
    if stream_convention not in STREAM_CONVENTIONS:
        raise ValueError(f"Unsupported GLP stream_convention {stream_convention!r}")
    dir_2d = _as_2d_vectors(direction, "direction")
    rank, dir_width = dir_2d.shape
    hc_mult = residual.shape[1]
    expected_width = hc_mult * hidden if stream_convention == "concat" else hidden
    if dir_width != expected_width:
        raise ValueError(
            f"GLP direction width {dir_width} does not match {stream_convention!r} "
            f"width {expected_width}"
        )
    probe_2d = dir_2d if probe is None else _as_2d_vectors(probe, "probe")
    if probe_2d.shape != dir_2d.shape:
        raise ValueError(
            f"GLP probe shape {list(probe_2d.shape)} does not match direction shape "
            f"{list(dir_2d.shape)}"
        )
    if alpha.shape != (rank,):
        raise ValueError(
            f"GLP alpha shape {list(alpha.shape)} does not match rank {rank}"
        )
    bias_1d = _zero_bias(dir_2d.device, rank) if bias is None else bias
    if bias_1d.shape != (rank,):
        raise ValueError(
            f"GLP bias shape {list(bias_1d.shape)} does not match rank {rank}"
        )
    post_2d = post.view(tokens, hc_mult)
    comb_3d = comb.view(tokens, hc_mult, hc_mult)
    _steer_bound(hc_mult, hidden, stream_convention, rank, clamp_relu)(
        x, residual, post_2d, comb_3d, rows, dir_2d, probe_2d, bias_1d, alpha
    )


def glp_steer_write(
    x: torch.Tensor,
    rows: torch.Tensor,
    direction: torch.Tensor,
    alpha: torch.Tensor,
    *,
    probe: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    clamp_relu: bool = False,
) -> None:
    tokens, hidden = x.shape
    if tokens == 0:
        return
    dir_2d = _as_2d_vectors(direction, "direction")
    rank, dir_width = dir_2d.shape
    if dir_width != hidden:
        raise ValueError(
            f"GLP write direction width {dir_width} does not match hidden {hidden}"
        )
    probe_2d = dir_2d if probe is None else _as_2d_vectors(probe, "probe")
    if probe_2d.shape != dir_2d.shape:
        raise ValueError(
            f"GLP probe shape {list(probe_2d.shape)} does not match direction shape "
            f"{list(dir_2d.shape)}"
        )
    if alpha.shape != (rank,):
        raise ValueError(
            f"GLP alpha shape {list(alpha.shape)} does not match rank {rank}"
        )
    bias_1d = _zero_bias(dir_2d.device, rank) if bias is None else bias
    if bias_1d.shape != (rank,):
        raise ValueError(
            f"GLP bias shape {list(bias_1d.shape)} does not match rank {rank}"
        )
    _write_bound(hidden, rank, clamp_relu)(x, rows, dir_2d, probe_2d, bias_1d, alpha)


def mark_rows(
    rows: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    marks: torch.Tensor,
) -> None:
    if rows.numel() == 0:
        return
    if query_start_loc.shape[0] != idx_mapping.shape[0] + 1:
        raise ValueError(
            f"{idx_mapping.shape[0]} requests need {idx_mapping.shape[0] + 1} "
            f"query bounds, not {query_start_loc.shape[0]}"
        )
    _mark_bound(_IDX_DTYPES[idx_mapping.dtype])(
        rows, idx_mapping, query_start_loc, marks
    )


def declare(
    hc_mult: int,
    hidden: int,
    *,
    mean_streams: bool = False,
    stream_convention: str | None = None,
    rank: int = 1,
    clamp_relu: bool = False,
    include_write: bool | None = None,
) -> None:
    if stream_convention is None:
        stream_convention = "mean" if mean_streams else "per_stream"
    if stream_convention not in STREAM_CONVENTIONS:
        raise ValueError(f"Unsupported GLP stream_convention {stream_convention!r}")
    if include_write is None:
        include_write = bool(mean_streams)
    calls = [
        prepare.call(
            glp_steer_kernel,
            hc_mult,
            hidden,
            stream_convention,
            rank,
            clamp_relu,
        ),
        prepare.call(mark_rows_kernel, "int32"),
        prepare.call(mark_rows_kernel, "int64"),
    ]
    if include_write:
        calls.append(prepare.call(glp_steer_write_kernel, hidden, rank, clamp_relu))

    def _bind() -> None:
        _steer_bound(hc_mult, hidden, stream_convention, rank, clamp_relu)
        _mark_bound("int32")
        _mark_bound("int64")
        if include_write:
            _write_bound(hidden, rank, clamp_relu)

    prepare.declare(lambda: calls, bind=_bind)


__all__ = [
    "STREAM_CONVENTIONS",
    "declare",
    "glp_steer",
    "glp_steer_kernel",
    "glp_steer_write",
    "glp_steer_write_kernel",
    "mark_rows",
    "mark_rows_kernel",
]
