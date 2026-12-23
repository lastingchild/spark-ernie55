# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash MoE dispatch and combine for SM120 / SM121.

V4.1 Flash routes every token to 6 of 384 experts (the drafter: 3 of 128).
A router, such as TileKernels' ``moe_topk_gate_forward`` or vLLM's
``dsv4_topk``, writes the experts as ``topk_idx[rows, topk]`` (``-1`` for
padding tokens) and their weights as ``topk_weights[rows, topk]``. Each
(row, slot) pair is a route, numbered ``row * topk + slot``.

``moe_dispatch_v41`` groups the routes by expert in the contiguous layout of
grouped GEMMs (as in DeepGEMM's ``m_grouped_*_contiguous``): each expert's
routes are consecutive, in route order, and padded to a multiple of
``block_M``. It writes:

- ``order[tiles * block_M]``: the route at each row of the layout, ``-1`` for
  padding;
- ``route_pos[rows, topk]``: the layout row of each route, ``-1`` for
  padding tokens;
- ``layout_weights[tiles * block_M]``: the route weight at each row, ``0``
  for padding;
- ``tile_expert[tiles]``: the expert of each ``block_M`` tile, ``-1`` past
  the last used tile, so a grouped GEMM with a fixed grid can stop early;
- ``expert_count[E]``, ``expert_offset[E]``, ``num_tiles[1]``, and
  ``psum[E] = expert_offset + expert_count``, the end of each expert's routes
  as TileKernels' ``psum_num_tokens_per_expert`` expects (with
  ``tile_kernels.config.set_token_alignment(block_M)``).

A route's rank within its expert is its position among that expert's routes
in route order, computed with warp match masks and per-warp counts. The
layout is therefore a pure function of ``topk_idx``.

DeepSeek applies each route's weight before the down projection:
``moe_swiglu_cast`` reads ``layout_weights`` and fuses the weight, the SwiGLU
clamp and the MXFP8 cast of the down projection's input, with the arithmetic of
TileKernels' ``swiglu_forward_and_per_token_cast``, over the live tiles only.
``moe_combine_v41`` then sums each token's expert outputs, read from the
layout through ``route_pos``, in slot order in FP32, and optionally adds the
shared expert's output. With ``weighted=True`` it applies the weights itself
with explicit ``T.fma``. Neither kernel uses atomics on
results, so a token's output does not depend on the rest of the batch.
"""

import math
import os

import tilelang
import tilelang.language as T
import torch
from tilelang.language.builtin import cp_async_barrier_noinc

from vllm.models.deepseek_v4_1.tilelang import pdl, prepare

from .gemm import (
    SF_BLOCK,
    scale_words,
)
from .linear import MXFP8Rows, _calls, _launch
from .scale_codes import (
    encode_expert_scale_codes,
    narrow_code_offsets,
    overlay_byte_codes,
    pack_expert_scale_codes,
    tile_byte_codes,
)

# Routes handled by one CTA of the dispatch kernels.
_CHUNK = 512
# From this many rows a call's grouped GEMMs trigger their dependent's launch after
# their K loop, not at their start (see pdl).
LATE_TRIGGER_ROWS = 16


def _dispatch_macros(num_experts, threads):
    warps = threads // 32
    warp_steps = (warps - 1).bit_length()
    assert threads >= num_experts and threads & (threads - 1) == 0

    @T.macro
    def clear_warp_count(tx, warp_count):
        for i in T.serial(T.ceildiv((warps + 1) * num_experts, threads)):
            if i * threads + tx < (warps + 1) * num_experts:
                warp_count[
                    (i * threads + tx) // num_experts, (i * threads + tx) % num_experts
                ] = 0

    @T.macro
    def rank_routes(TopkIdx, routes, base, topk, tx, warp_count):
        """For route base + tx: its expert, and its rank among the chunk's routes to it.

        Leaves the chunk's per-expert counts in warp_count[warps, :].
        """
        expert = T.alloc_var(T.int32)
        rank = T.alloc_var(T.int32)
        peers = T.alloc_var(T.uint32)
        run = T.alloc_var(T.int32)
        held = T.alloc_var(T.int32)
        lane = tx % 32
        warp = tx // 32
        T.sync_threads()
        r = T.min(base + tx, routes - 1)
        expert = T.if_then_else(
            base + tx < routes, T.cast(TopkIdx[r // topk, r % topk], T.int32), -1
        )
        peers = T.match_any_sync(expert)
        rank = T.cast(
            T.popcount(
                peers
                & (T.shift_left(T.uint32(1), T.cast(lane, T.uint32)) - T.uint32(1))
            ),
            T.int32,
        )
        if (expert >= 0) & (rank == 0):
            warp_count[warp, expert] = T.cast(T.popcount(peers), T.int32)
        T.sync_threads()
        # Exclusive per-warp bases of each expert, in warp order.
        if tx < num_experts:
            run = 0
            for w in T.serial(warps):
                held = warp_count[w, tx]
                warp_count[w, tx] = run
                run += held
            warp_count[warps, tx] = run
        T.sync_threads()
        if expert >= 0:
            rank += warp_count[warp, expert]
        return expert, rank

    @T.macro
    def layout(
        count,
        block_M,
        tx,
        scan,
        ExpertCount,
        ExpertOffset,
        Psum,
        Order,
        LayoutWeights,
        TileExpert,
        NumTiles,
        tiles,
        ExpertToSlot=None,
    ):
        """From per-expert route counts: padded offsets, tile map and padding rows."""
        padded = T.alloc_var(T.int32)
        val = T.alloc_var(T.int32)
        prior = T.alloc_var(T.int32)
        w_val = T.alloc_var(T.int32)
        warp_base = T.alloc_var(T.int32)
        offset = T.alloc_var(T.int32)
        used_tiles = T.alloc_var(T.int32)
        slot = T.alloc_var(T.int32)
        lane = tx % 32
        warp = tx // 32
        padded = T.if_then_else(
            tx < num_experts, T.ceildiv(count, block_M) * block_M, 0
        )
        # scan may share storage with buffers the caller read last.
        T.sync_threads()
        val = padded
        for s in T.unroll(5):
            prior = T.shfl_up(val, 1 << s)
            if lane >= (1 << s):
                val += prior
        if lane == 31:
            scan[warp] = val
        T.sync_threads()
        w_val = T.if_then_else(lane < warps, scan[T.min(lane, warps - 1)], 0)
        for s in T.unroll(warp_steps):
            prior = T.shfl_up(w_val, 1 << s)
            if lane >= (1 << s):
                w_val += prior
        warp_base = T.if_then_else(
            warp > 0, T.shfl_sync(w_val, T.max(warp - 1, 0)), 0
        )
        offset = warp_base + val - padded
        used_tiles = T.shfl_sync(w_val, warps - 1) // block_M
        if tx < num_experts:
            ExpertCount[tx] = count
            ExpertOffset[tx] = offset
            Psum[tx] = offset + count
            for i in T.serial(padded - count):
                Order[offset + count + i] = -1
                LayoutWeights[offset + count + i] = 0
            slot = ExpertToSlot[tx] if ExpertToSlot is not None else tx
            for t in T.serial(padded // block_M):
                TileExpert[offset // block_M + t] = slot
        if tx == 0:
            NumTiles[0] = used_tiles
        for i in T.serial(T.ceildiv(tiles, threads)):
            if (i * threads + tx < tiles) & (i * threads + tx >= used_tiles):
                TileExpert[i * threads + tx] = -1
        return offset

    return clear_warp_count, rank_routes, layout


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
)
def moe_dispatch_v41(
    num_experts: int,
    topk: int,
    block_M: int,
    part: str = "fused",
    idx_dtype=T.int64,
    threads: int = _CHUNK,
    slot_map: bool = False,
    rank_by_expert: bool = False,
):
    """Build one dispatch kernel.

    ``part="fused"`` handles up to ``threads`` routes in one CTA. Larger batches
    run ``"count"`` (per-chunk ranks and counts), ``"layout"`` (offsets and the
    tile map) and ``"scatter"`` (positions). With ``slot_map=True``, ``TileExpert``
    stores ``ExpertToSlot[expert]`` so grouped GEMMs index physical expert slots.
    """
    rows, tiles, chunks = T.dynamic("rows, tiles, chunks")
    warps = threads // 32
    clear_warp_count, rank_routes, layout = _dispatch_macros(num_experts, threads)

    if part == "fused":

        @T.macro
        def fused_body(
            TopkIdx,
            TopkWeights,
            Order,
            LayoutWeights,
            RoutePos,
            TileExpert,
            ExpertCount,
            ExpertOffset,
            Psum,
            NumTiles,
            ExpertToSlot=None,
        ):
            with T.Kernel(1, threads=threads):
                warp_count = T.alloc_shared([warps + 1, num_experts], T.int32)
                scan = T.alloc_shared([threads], T.int32)
                count = T.alloc_var(T.int32)
                tx = T.get_thread_binding()
                clear_warp_count(tx, warp_count)
                pdl.chain()
                routes = rows * topk
                expert, rank = rank_routes(TopkIdx, routes, 0, topk, tx, warp_count)
                count = T.if_then_else(
                    tx < num_experts, warp_count[warps, T.min(tx, num_experts - 1)], 0
                )
                offset = layout(
                    count,
                    block_M,
                    tx,
                    scan,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    Order,
                    LayoutWeights,
                    TileExpert,
                    NumTiles,
                    tiles,
                    ExpertToSlot,
                )
                T.sync_threads()
                if tx < num_experts:
                    scan[tx] = offset
                T.sync_threads()
                if tx < routes:
                    tok = tx // topk
                    slot = tx % topk
                    if rank_by_expert:
                        asc_rank = T.alloc_var(T.int32)
                        asc_rank = 0
                        if expert >= 0:
                            for k_i in T.unroll(topk):
                                other = T.cast(TopkIdx[tok, k_i], T.int32)
                                asc_rank += T.if_then_else(
                                    (other >= 0)
                                    & (
                                        (other < expert)
                                        | ((other == expert) & (k_i < slot))
                                    ),
                                    1,
                                    0,
                                )
                        else:
                            for k_i in T.unroll(topk):
                                other = T.cast(TopkIdx[tok, k_i], T.int32)
                                asc_rank += T.if_then_else(
                                    (other >= 0) | (k_i < slot), 1, 0
                                )
                    else:
                        asc_rank = slot
                    if expert >= 0:
                        Order[scan[expert] + rank] = (
                            tok * topk + asc_rank if rank_by_expert else tx
                        )
                        LayoutWeights[scan[expert] + rank] = TopkWeights[tok, slot]
                        RoutePos[tok, asc_rank] = scan[expert] + rank
                    else:
                        RoutePos[tok, asc_rank] = -1

        if slot_map:

            @T.prim_func
            def moe_dispatch(
                TopkIdx: T.Tensor([rows, topk], idx_dtype),
                TopkWeights: T.Tensor([rows, topk], T.float32),
                Order: T.Tensor([tiles * block_M], T.int32),
                LayoutWeights: T.Tensor([tiles * block_M], T.float32),
                RoutePos: T.Tensor([rows, topk], T.int32),
                TileExpert: T.Tensor([tiles], T.int32),
                ExpertCount: T.Tensor([num_experts], T.int32),
                ExpertOffset: T.Tensor([num_experts], T.int32),
                Psum: T.Tensor([num_experts], T.int32),
                NumTiles: T.Tensor([1], T.int32),
                ExpertToSlot: T.Tensor([num_experts], T.int32),
            ):
                fused_body(
                    TopkIdx,
                    TopkWeights,
                    Order,
                    LayoutWeights,
                    RoutePos,
                    TileExpert,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    NumTiles,
                    ExpertToSlot,
                )

        else:

            @T.prim_func
            def moe_dispatch(
                TopkIdx: T.Tensor([rows, topk], idx_dtype),
                TopkWeights: T.Tensor([rows, topk], T.float32),
                Order: T.Tensor([tiles * block_M], T.int32),
                LayoutWeights: T.Tensor([tiles * block_M], T.float32),
                RoutePos: T.Tensor([rows, topk], T.int32),
                TileExpert: T.Tensor([tiles], T.int32),
                ExpertCount: T.Tensor([num_experts], T.int32),
                ExpertOffset: T.Tensor([num_experts], T.int32),
                Psum: T.Tensor([num_experts], T.int32),
                NumTiles: T.Tensor([1], T.int32),
            ):
                fused_body(
                    TopkIdx,
                    TopkWeights,
                    Order,
                    LayoutWeights,
                    RoutePos,
                    TileExpert,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    NumTiles,
                )

        return moe_dispatch

    if part == "count":

        @T.prim_func
        def moe_dispatch(
            TopkIdx: T.Tensor([rows, topk], idx_dtype),
            ChunkCount: T.Tensor([chunks, num_experts], T.int32),
            Rank: T.Tensor([rows * topk], T.int32),
        ):
            with T.Kernel(chunks, threads=threads) as c:
                warp_count = T.alloc_shared([warps + 1, num_experts], T.int32)
                tx = T.get_thread_binding()
                clear_warp_count(tx, warp_count)
                pdl.chain()
                expert, rank = rank_routes(
                    TopkIdx, rows * topk, c * threads, topk, tx, warp_count
                )
                if tx < num_experts:
                    ChunkCount[c, tx] = warp_count[warps, tx]
                if c * threads + tx < rows * topk:
                    Rank[c * threads + tx] = rank

        return moe_dispatch

    if part == "layout":

        @T.macro
        def layout_body(
            ChunkCount,
            Order,
            LayoutWeights,
            TileExpert,
            ExpertCount,
            ExpertOffset,
            Psum,
            NumTiles,
            ExpertToSlot=None,
        ):
            with T.Kernel(1, threads=threads):
                pdl.chain()
                scan = T.alloc_shared([threads], T.int32)
                count = T.alloc_var(T.int32)
                tx = T.get_thread_binding()
                # Exclusive per-expert bases of each chunk, in chunk order.
                held = T.alloc_var(T.int32)
                count = 0
                if tx < num_experts:
                    for c in T.serial(chunks):
                        held = ChunkCount[c, tx]
                        ChunkCount[c, tx] = count
                        count += held
                layout(
                    count,
                    block_M,
                    tx,
                    scan,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    Order,
                    LayoutWeights,
                    TileExpert,
                    NumTiles,
                    tiles,
                    ExpertToSlot,
                )

        if slot_map:

            @T.prim_func
            def moe_dispatch(
                ChunkCount: T.Tensor([chunks, num_experts], T.int32),
                Order: T.Tensor([tiles * block_M], T.int32),
                LayoutWeights: T.Tensor([tiles * block_M], T.float32),
                TileExpert: T.Tensor([tiles], T.int32),
                ExpertCount: T.Tensor([num_experts], T.int32),
                ExpertOffset: T.Tensor([num_experts], T.int32),
                Psum: T.Tensor([num_experts], T.int32),
                NumTiles: T.Tensor([1], T.int32),
                ExpertToSlot: T.Tensor([num_experts], T.int32),
            ):
                layout_body(
                    ChunkCount,
                    Order,
                    LayoutWeights,
                    TileExpert,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    NumTiles,
                    ExpertToSlot,
                )

        else:

            @T.prim_func
            def moe_dispatch(
                ChunkCount: T.Tensor([chunks, num_experts], T.int32),
                Order: T.Tensor([tiles * block_M], T.int32),
                LayoutWeights: T.Tensor([tiles * block_M], T.float32),
                TileExpert: T.Tensor([tiles], T.int32),
                ExpertCount: T.Tensor([num_experts], T.int32),
                ExpertOffset: T.Tensor([num_experts], T.int32),
                Psum: T.Tensor([num_experts], T.int32),
                NumTiles: T.Tensor([1], T.int32),
            ):
                layout_body(
                    ChunkCount,
                    Order,
                    LayoutWeights,
                    TileExpert,
                    ExpertCount,
                    ExpertOffset,
                    Psum,
                    NumTiles,
                )

        return moe_dispatch

    assert part == "scatter", part

    @T.prim_func
    def moe_dispatch(
        TopkIdx: T.Tensor([rows, topk], idx_dtype),
        TopkWeights: T.Tensor([rows, topk], T.float32),
        ChunkCount: T.Tensor([chunks, num_experts], T.int32),
        Rank: T.Tensor([rows * topk], T.int32),
        ExpertOffset: T.Tensor([num_experts], T.int32),
        Order: T.Tensor([tiles * block_M], T.int32),
        LayoutWeights: T.Tensor([tiles * block_M], T.float32),
        RoutePos: T.Tensor([rows, topk], T.int32),
    ):
        with T.Kernel(chunks, threads=threads) as c:
            pdl.chain()
            tx = T.get_thread_binding()
            expert = T.alloc_var(T.int32)
            r = c * threads + tx
            if r < rows * topk:
                tok = r // topk
                slot = r % topk
                expert = T.cast(TopkIdx[tok, slot], T.int32)
                if rank_by_expert:
                    asc_rank = T.alloc_var(T.int32)
                    asc_rank = 0
                    if expert >= 0:
                        for k_i in T.unroll(topk):
                            other = T.cast(TopkIdx[tok, k_i], T.int32)
                            asc_rank += T.if_then_else(
                                (other >= 0)
                                & (
                                    (other < expert)
                                    | ((other == expert) & (k_i < slot))
                                ),
                                1,
                                0,
                            )
                    else:
                        for k_i in T.unroll(topk):
                            other = T.cast(TopkIdx[tok, k_i], T.int32)
                            asc_rank += T.if_then_else(
                                (other >= 0) | (k_i < slot), 1, 0
                            )
                else:
                    asc_rank = slot
                if expert >= 0:
                    pos = ExpertOffset[expert] + ChunkCount[c, expert] + Rank[r]
                    Order[pos] = tok * topk + asc_rank if rank_by_expert else r
                    LayoutWeights[pos] = TopkWeights[tok, slot]
                    RoutePos[tok, asc_rank] = pos
                else:
                    RoutePos[tok, asc_rank] = -1

    return moe_dispatch


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def moe_combine_v41(
    hidden: int,
    topk: int,
    shared: bool = False,
    weighted: bool = False,
    block_D: int = 1024,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
):
    """``Out[t] = sum_k [Weights[t, k] *] Y[RoutePos[t, k]] (+ Shared[t])``.

    FP32 in slot order; ``out_dtype`` out (FP32 keeps the routes' sum unrounded
    until the rank's partial, shared expert included, rounds once).
    """
    rows, layout_rows = T.dynamic("rows, layout_rows")
    shared_rows = T.dynamic("shared_rows")  # rows with a shared input; any otherwise
    while hidden % block_D:
        block_D //= 2
    assert block_D >= 8, f"hidden={hidden} must be a multiple of 8"

    @T.prim_func
    def moe_combine(
        Y: T.Tensor([layout_rows, hidden], T.bfloat16),
        RoutePos: T.Tensor([rows, topk], T.int32),
        Weights: T.Tensor([rows, topk], T.float32),
        Shared: T.Tensor([shared_rows, hidden], T.bfloat16),
        Out: T.Tensor([rows, hidden], out_dtype),
    ):
        with T.Kernel(hidden // block_D, rows, threads=threads) as (bd, row):
            acc = T.alloc_fragment([block_D], T.float32)
            pos = T.alloc_local([topk], T.int32)
            w = T.alloc_local([topk], T.float32) if weighted else None
            sv = T.alloc_fragment([block_D], T.bfloat16) if shared else None
            T.clear(acc)
            for k in T.unroll(topk):
                pos[k] = RoutePos[row, k]
                if weighted:
                    w[k] = Weights[row, k]
            pdl.chain()
            if shared:
                # Requested after the wait, which orders it after the shared
                # expert's stores on the aux stream, and before the routes' loads;
                # added after their sum: the shared row's latency stays hidden.
                for d in T.Parallel(block_D):
                    sv[d] = Shared[row, bd * block_D + d]
            for k in T.unroll(topk):
                if pos[k] >= 0:
                    for d in T.Parallel(block_D):
                        if weighted:
                            acc[d] = T.fma(
                                w[k],
                                T.cast(Y[pos[k], bd * block_D + d], T.float32),
                                acc[d],
                            )
                        else:
                            acc[d] = acc[d] + T.cast(
                                Y[pos[k], bd * block_D + d], T.float32
                            )
            for d in T.Parallel(block_D):
                if shared:
                    Out[row, bd * block_D + d] = T.cast(
                        acc[d] + T.cast(sv[d], T.float32), out_dtype
                    )
                else:
                    Out[row, bd * block_D + d] = T.cast(acc[d], out_dtype)

    return moe_combine


def layout_tiles(rows: int, topk: int, block_M: int, num_experts: int) -> int:
    """Tiles of the contiguous layout.

    Each used tile holds a route, plus at most one partial tile per expert.
    """
    routes = rows * topk
    return min(routes, tilelang.cdiv(routes, block_M) + num_experts)


class MoeDispatchV41Plan:
    """Dispatch and combine kernels for one routing shape.

    The plan holds no buffers: ``workspace_specs(rows)`` lists the layout a
    call needs, which a caller can borrow from a shared workspace.
    ``dispatch`` and ``combine`` only launch kernels, so they can be captured
    in a CUDA graph. ``kernels()`` lists the plan's kernels as calls; ``bind()``
    stores them once they are prepared (its owner declares them).
    """

    _LAYOUT = (
        "order",
        "layout_weights",
        "route_pos",
        "tile_expert",
        "expert_count",
        "expert_offset",
        "psum",
        "num_tiles",
    )

    def __init__(
        self,
        num_experts,
        topk,
        block_M,
        hidden,
        idx_dtype=torch.int64,
        out_dtype=torch.bfloat16,
        *,
        min_routes: int = 1,
        max_routes: int | None = None,
        weighted: bool = False,
        slot_map: bool = False,
        rank_by_expert: bool = False,
    ):
        self.num_experts, self.topk, self.block_M, self.hidden = (
            num_experts,
            topk,
            block_M,
            hidden,
        )
        self.idx_dtype = idx_dtype
        self.out_dtype = out_dtype
        self.min_routes = min_routes
        self.max_routes = max_routes
        self.weighted = weighted
        self.slot_map = slot_map
        self.rank_by_expert = bool(rank_by_expert)

    def kernels(self) -> dict:
        """Every kernel of the plan, as the calls ``bind`` makes."""
        num_experts, topk, block_M, hidden = (
            self.num_experts,
            self.topk,
            self.block_M,
            self.hidden,
        )
        tl_idx = {torch.int64: T.int64, torch.int32: T.int32}[self.idx_dtype]
        tl_out = {torch.bfloat16: T.bfloat16, torch.float32: T.float32}[self.out_dtype]
        parts = (
            *(("fused",) if self.min_routes <= _CHUNK else ()),
            *(
                ("count", "layout", "scatter")
                if self.max_routes is None or self.max_routes > _CHUNK
                else ()
            ),
        )
        kernels = {}
        for part in parts:
            part_kw: dict = {}
            if self.slot_map and part in ("fused", "layout"):
                part_kw["slot_map"] = True
            if self.rank_by_expert and part in ("fused", "scatter"):
                part_kw["rank_by_expert"] = True
            kernels[part] = prepare.call(
                moe_dispatch_v41,
                num_experts,
                topk,
                block_M,
                part,
                tl_idx,
                **part_kw,
            )
        weights = (False, True) if self.weighted else (False,)
        kernels["combine_kernels"] = {
            (s, w): prepare.call(moe_combine_v41, hidden, topk, s, w, out_dtype=tl_out)
            for s in (False, True)
            for w in weights
        }
        # A wider output (the FP32 partial) can instead take the shared expert's
        # output, add it in FP32 and round once to BF16 (``combine(shared=...)``).
        kernels["fold_kernels"] = (
            {}
            if self.out_dtype == torch.bfloat16
            else {
                w: prepare.call(
                    moe_combine_v41, hidden, topk, True, w, out_dtype=T.bfloat16
                )
                for w in weights
            }
        )
        return kernels

    def bind(self) -> None:
        """Store the plan's kernels (``fused``, ``count``, ``layout``, ``scatter``,
        ``combine_kernels``, ``fold_kernels``), once they are prepared."""
        for name, kernel in _launch(self.kernels()).items():
            setattr(self, name, kernel)

    def tiles(self, rows):
        return layout_tiles(rows, self.topk, self.block_M, self.num_experts)

    def workspace_specs(self, rows):
        routes, tiles, experts = rows * self.topk, self.tiles(rows), self.num_experts
        specs = [
            ((tiles * self.block_M,), torch.int32),  # order
            ((tiles * self.block_M,), torch.float32),  # layout_weights
            ((rows, self.topk), torch.int32),  # route_pos
            ((tiles,), torch.int32),  # tile_expert
            ((experts,), torch.int32),  # expert_count
            ((experts,), torch.int32),  # expert_offset
            ((experts,), torch.int32),  # psum
            ((1,), torch.int32),  # num_tiles
        ]
        if routes > _CHUNK:
            specs += [
                ((tilelang.cdiv(routes, _CHUNK), experts), torch.int32),
                ((routes,), torch.int32),
            ]
        return tuple(specs)

    def dispatch(self, topk_idx, topk_weights, workspace, expert_to_slot=None):
        """Lay the routes out by expert in ``workspace`` (from ``workspace_specs``).

        Returns the named layout.
        """
        rows = topk_idx.shape[0]
        layout = dict(zip(self._LAYOUT, workspace))
        slot_args = (expert_to_slot,) if self.slot_map else ()
        if self.slot_map and expert_to_slot is None:
            raise ValueError("slot_map dispatch requires expert_to_slot")
        if rows * self.topk <= _CHUNK:
            self.fused(
                topk_idx,
                topk_weights,
                *(layout[name] for name in self._LAYOUT),
                *slot_args,
            )
        else:
            chunk_count, rank = workspace[len(self._LAYOUT) :]
            self.count(topk_idx, chunk_count, rank)
            self.layout(
                chunk_count,
                layout["order"],
                layout["layout_weights"],
                layout["tile_expert"],
                layout["expert_count"],
                layout["expert_offset"],
                layout["psum"],
                layout["num_tiles"],
                *slot_args,
            )
            self.scatter(
                topk_idx,
                topk_weights,
                chunk_count,
                rank,
                layout["expert_offset"],
                layout["order"],
                layout["layout_weights"],
                layout["route_pos"],
            )
        return layout

    def combine(
        self, y, layout, out, topk_weights=None, shared=None, start=0, stop=None
    ):
        """Sum each token's expert outputs into ``out``: tokens ``start:stop`` (every
        token by default) into ``out``'s rows.

        Pass ``topk_weights`` only if the experts did not apply them. A BF16 ``out``
        of a plan with a wider output dtype takes ``shared``: the routes' FP32 sum
        plus the shared output, rounded once. A token's sum reads only its own
        routes, so its row has the same bits however the tokens are split.
        """
        route_pos = layout["route_pos"]
        rows = route_pos.shape[0]
        stop = rows if stop is None else stop
        weights = (
            layout["layout_weights"][: rows * self.topk].view(rows, self.topk)
            if topk_weights is None
            else topk_weights
        )
        if out.dtype != self.out_dtype:
            assert out.dtype == torch.bfloat16 and shared is not None, (
                "only a shared input folds a wider combine into BF16"
            )
            kernel = self.fold_kernels[topk_weights is not None]
        else:
            kernel = self.combine_kernels[
                (shared is not None, topk_weights is not None)
            ]
        # Without a shared input the kernel never reads it: any BF16 rows do.
        kernel(
            y,
            route_pos[start:stop],
            weights[start:stop],
            y if shared is None else shared[start:stop],
            out,
        )
        return out


# TMA unpacks E2M1 for the MMA (CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B) only in
# boxes of exactly 128 K elements, from tensors whose K is a multiple of 128.
FP4_TMA_K = 128

_FUSED_SWIGLU_EPILOGUE_HEADER = r"""
template <int BLOCK_M, int ROW_STEP, bool HAS_LIMIT>
__device__ __forceinline__ void __tl_fused_swiglu_epilogue(
    const bfloat16_t* __restrict__ C_shared,
    const int* __restrict__ rows_shared,
    const float* __restrict__ Weights,
    fp8_e4_t* __restrict__ C,
    unsigned char* __restrict__ C_sf,
    int t,
    int bx,
    int inter,
    int hsf_width,
    float limit_f) {
  const int tx = (int)threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int w_off = warp >> 1;
  const int g = warp & 1;
  const int col64 = (g << 5) | lane;
  const int64_t row_base = (int64_t)t * (int64_t)BLOCK_M;
  const int64_t c_col = (int64_t)bx * 64 + col64;
  const int64_t sf_col = (int64_t)bx * 2 + g;
  #pragma unroll
  for (int row_iter = 0; row_iter < BLOCK_M / ROW_STEP; ++row_iter) {
    const int ep_i = row_iter * ROW_STEP + w_off;
    if (rows_shared[ep_i] < 0) {
      break;
    }
    const int64_t out_row = row_base + ep_i;
    float val_l = (float)C_shared[ep_i * 128 + col64];
    float val_r = (float)C_shared[ep_i * 128 + 64 + col64];
    if constexpr (HAS_LIMIT) {
      if (val_l > limit_f) {
        val_l = limit_f;
      }
      if (val_r > limit_f) {
        val_r = limit_f;
      }
      if (val_r < -limit_f) {
        val_r = -limit_f;
      }
    }
    const float act = (val_l / (1.0f + expf(-val_l))) * val_r * Weights[out_row];
    const bfloat16_t x_bf16 = (bfloat16_t)act;
    const float val = (float)x_bf16;
    float amax = fabsf(val);
    #pragma unroll
    for (int shfl_s = 0; shfl_s < 5; ++shfl_s) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1 << shfl_s, 32));
    }
    const float sf = fmaxf(amax, 0x1.a36e2eb1c432dp-14f) * 0x1.24924ap-9f;
    const unsigned int bits = __float_as_uint(sf);
    const unsigned int biased_exp = ((bits - 1u) >> 23) + 1u;
    if (lane == 0) {
      C_sf[out_row * (int64_t)hsf_width + sf_col] = (unsigned char)biased_exp;
    }
    const float sf_inv = __uint_as_float((254u - biased_exp) << 23);
    C[out_row * (int64_t)inter + c_col] = (fp8_e4_t)(val * sf_inv);
  }
}

__device__ __forceinline__ float __tl_fast_tanh(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float __tl_fast_sigmoid(float x) {
  float ex, y;
  const float neg_log2e_x = x * -1.4426950408889634f;
  asm("ex2.approx.f32 %0, %1;" : "=f"(ex) : "f"(neg_log2e_x));
  const float denom = 1.0f + ex;
  asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(denom));
  return y;
}

template <int BLOCK_M, int ROW_STEP, bool HAS_LINEAR_BETA>
__device__ __forceinline__ void __tl_fused_situ_epilogue(
    const bfloat16_t* __restrict__ C_shared,
    const int* __restrict__ rows_shared,
    const float* __restrict__ Weights,
    fp8_e4_t* __restrict__ C,
    unsigned char* __restrict__ C_sf,
    int t,
    int bx,
    int inter,
    int hsf_width,
    float beta_f,
    float linear_beta_f) {
  const int tx = (int)threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int w_off = warp >> 1;
  const int g = warp & 1;
  const int col64 = (g << 5) | lane;
  const int64_t row_base = (int64_t)t * (int64_t)BLOCK_M;
  const int64_t c_col = (int64_t)bx * 64 + col64;
  const int64_t sf_col = (int64_t)bx * 2 + g;
  const float inv_beta_f = 1.0f / beta_f;
  const float inv_linear_beta_f = HAS_LINEAR_BETA ? (1.0f / linear_beta_f) : 1.0f;
  #pragma unroll
  for (int row_iter = 0; row_iter < BLOCK_M / ROW_STEP; ++row_iter) {
    const int ep_i = row_iter * ROW_STEP + w_off;
    if (rows_shared[ep_i] < 0) {
      break;
    }
    const int64_t out_row = row_base + ep_i;
    const float val_l = (float)C_shared[ep_i * 128 + col64];
    const float val_r = (float)C_shared[ep_i * 128 + 64 + col64];
    float gate;
    float up = val_r;
    if constexpr (BLOCK_M >= 64) {
      const float tl_l = __tl_fast_tanh(val_l * inv_beta_f);
      const float sig_l = __fmaf_rn(0.5f, __tl_fast_tanh(0.5f * val_l), 0.5f);
      gate = beta_f * tl_l * sig_l;
      if constexpr (HAS_LINEAR_BETA) {
        up = linear_beta_f * __tl_fast_tanh(val_r * inv_linear_beta_f);
      }
    } else {
      gate = beta_f * tanhf(val_l * inv_beta_f) / (1.0f + expf(-val_l));
      if constexpr (HAS_LINEAR_BETA) {
        up = linear_beta_f * tanhf(val_r * inv_linear_beta_f);
      }
    }
    const float act = gate * up * Weights[out_row];
    const bfloat16_t x_bf16 = (bfloat16_t)act;
    const float val = (float)x_bf16;
    float amax = fabsf(val);
    #pragma unroll
    for (int shfl_s = 0; shfl_s < 5; ++shfl_s) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1 << shfl_s, 32));
    }
    const float sf = fmaxf(amax, 0x1.a36e2eb1c432dp-14f) * 0x1.24924ap-9f;
    const unsigned int bits = __float_as_uint(sf);
    const unsigned int biased_exp = ((bits - 1u) >> 23) + 1u;
    if (lane == 0) {
      C_sf[out_row * (int64_t)hsf_width + sf_col] = (unsigned char)biased_exp;
    }
    const float sf_inv = __uint_as_float((254u - biased_exp) << 23);
    C[out_row * (int64_t)inter + c_col] = (fp8_e4_t)(val * sf_inv);
  }
}

template <int BLOCK_M, int ROW_STEP, bool HAS_LIMIT, int C_STRIDE = 128>
__device__ __forceinline__ void __tl_fused_swiglu_epilogue_smem_w(
    const bfloat16_t* __restrict__ C_shared,
    const int* __restrict__ rows_shared,
    const float* __restrict__ w_shared,
    fp8_e4_t* __restrict__ C,
    unsigned char* __restrict__ C_sf,
    int t,
    int bx,
    int inter,
    int hsf_width,
    float limit_f) {
  constexpr int ITERS = (BLOCK_M + ROW_STEP - 1) / ROW_STEP;
  #pragma unroll
  for (int row_iter = 0; row_iter < ITERS; ++row_iter) {
    const int ep_i = row_iter * ROW_STEP + ((int)threadIdx.x >> 6);
    if (ep_i >= BLOCK_M || rows_shared[ep_i] < 0) {
      break;
    }
    const int col64 = (int)threadIdx.x & 63;
    const int lane = (int)threadIdx.x & 31;
    const int64_t out_row = (int64_t)t * (int64_t)BLOCK_M + ep_i;
    const int64_t c_col = (int64_t)bx * 64 + col64;
    const int64_t sf_col = (int64_t)bx * 2 + (col64 >> 5);
    float val_l = (float)C_shared[ep_i * C_STRIDE + col64];
    float val_r = (float)C_shared[ep_i * C_STRIDE + 64 + col64];
    if constexpr (HAS_LIMIT) {
      if (val_l > limit_f) {
        val_l = limit_f;
      }
      if (val_r > limit_f) {
        val_r = limit_f;
      }
      if (val_r < -limit_f) {
        val_r = -limit_f;
      }
    }
    const float act = (val_l / (1.0f + expf(-val_l))) * val_r * w_shared[ep_i];
    const bfloat16_t x_bf16 = (bfloat16_t)act;
    const float val = (float)x_bf16;
    float amax = fabsf(val);
    #pragma unroll
    for (int shfl_s = 0; shfl_s < 5; ++shfl_s) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1 << shfl_s, 32));
    }
    const float sf = fmaxf(amax, 0x1.a36e2eb1c432dp-14f) * 0x1.24924ap-9f;
    const unsigned int bits = __float_as_uint(sf);
    const unsigned int biased_exp = ((bits - 1u) >> 23) + 1u;
    if (lane == 0) {
      C_sf[out_row * (int64_t)hsf_width + sf_col] = (unsigned char)biased_exp;
      if (c_col + 32 == inter) {
        for (int pad_s = (int)sf_col + 1; pad_s < hsf_width; ++pad_s) {
          C_sf[out_row * (int64_t)hsf_width + pad_s] = 0;
        }
      }
    }
    const float sf_inv = __uint_as_float((254u - biased_exp) << 23);
    const fp8_e4_t q = (fp8_e4_t)(val * sf_inv);
    unsigned int b0 = (unsigned int)(*reinterpret_cast<const unsigned char*>(&q));
    unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
      unsigned int packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      asm volatile("st.global.cs.u32 [%0], %1;"
                   :: "l"(C + out_row * (int64_t)inter + c_col), "r"(packed) : "memory");
    }
  }
}

template <int BLOCK_M, int ROW_STEP, bool HAS_LINEAR_BETA, bool FAST_TANH, int C_STRIDE = 128>
__device__ __forceinline__ void __tl_fused_situ_epilogue_smem_w(
    const bfloat16_t* __restrict__ C_shared,
    const int* __restrict__ rows_shared,
    const float* __restrict__ w_shared,
    fp8_e4_t* __restrict__ C,
    unsigned char* __restrict__ C_sf,
    int t,
    int bx,
    int inter,
    int hsf_width,
    float beta_f,
    float linear_beta_f) {
  constexpr int ITERS = (BLOCK_M + ROW_STEP - 1) / ROW_STEP;
  const float inv_beta_f = 1.0f / beta_f;
  const float inv_linear_beta_f = HAS_LINEAR_BETA ? (1.0f / linear_beta_f) : 1.0f;
  #pragma unroll
  for (int row_iter = 0; row_iter < ITERS; ++row_iter) {
    const int ep_i = row_iter * ROW_STEP + ((int)threadIdx.x >> 6);
    if (ep_i >= BLOCK_M || rows_shared[ep_i] < 0) {
      break;
    }
    const int col64 = (int)threadIdx.x & 63;
    const int lane = (int)threadIdx.x & 31;
    const int64_t out_row = (int64_t)t * (int64_t)BLOCK_M + ep_i;
    const int64_t c_col = (int64_t)bx * 64 + col64;
    const int64_t sf_col = (int64_t)bx * 2 + (col64 >> 5);
    const float val_l = (float)C_shared[ep_i * C_STRIDE + col64];
    const float val_r = (float)C_shared[ep_i * C_STRIDE + 64 + col64];
    float gate;
    float up = val_r;
    if constexpr (FAST_TANH) {
      const float tl_l = __tl_fast_tanh(val_l * inv_beta_f);
      const float sig_l = __fmaf_rn(0.5f, __tl_fast_tanh(0.5f * val_l), 0.5f);
      gate = beta_f * tl_l * sig_l;
      if constexpr (HAS_LINEAR_BETA) {
        up = linear_beta_f * __tl_fast_tanh(val_r * inv_linear_beta_f);
      }
    } else {
      gate = beta_f * tanhf(val_l * inv_beta_f) / (1.0f + expf(-val_l));
      if constexpr (HAS_LINEAR_BETA) {
        up = linear_beta_f * tanhf(val_r * inv_linear_beta_f);
      }
    }
    const float act = gate * up * w_shared[ep_i];
    const bfloat16_t x_bf16 = (bfloat16_t)act;
    const float val = (float)x_bf16;
    float amax = fabsf(val);
    #pragma unroll
    for (int shfl_s = 0; shfl_s < 5; ++shfl_s) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1 << shfl_s, 32));
    }
    const float sf = fmaxf(amax, 0x1.a36e2eb1c432dp-14f) * 0x1.24924ap-9f;
    const unsigned int bits = __float_as_uint(sf);
    const unsigned int biased_exp = ((bits - 1u) >> 23) + 1u;
    if (lane == 0) {
      C_sf[out_row * (int64_t)hsf_width + sf_col] = (unsigned char)biased_exp;
      if (c_col + 32 == inter) {
        for (int pad_s = (int)sf_col + 1; pad_s < hsf_width; ++pad_s) {
          C_sf[out_row * (int64_t)hsf_width + pad_s] = 0;
        }
      }
    }
    const float sf_inv = __uint_as_float((254u - biased_exp) << 23);
    const fp8_e4_t q = (fp8_e4_t)(val * sf_inv);
    unsigned int b0 = (unsigned int)(*reinterpret_cast<const unsigned char*>(&q));
    unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
      unsigned int packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      asm volatile("st.global.cs.u32 [%0], %1;"
                   :: "l"(C + out_row * (int64_t)inter + c_col), "r"(packed) : "memory");
    }
  }
}
"""

_TWO_BIT_NARROW_WS_HEADER = r"""
#include <stdint.h>

__device__ __forceinline__ uint32_t tl_load_base4_u32(
    const uint8_t* __restrict__ base_ptr, int lane) {
  return *reinterpret_cast<const uint32_t*>(base_ptr + 4 * lane);
}

__device__ __forceinline__ uint32_t tl_expand_2bit_word(uint32_t c8, uint32_t base8) {
  return ((c8 & 3u)
          | (((c8 >> 2) & 3u) << 8)
          | (((c8 >> 4) & 3u) << 16)
          | (((c8 >> 6) & 3u) << 24)) + base8 * 0x01010101u;
}

__device__ __forceinline__ uint32_t tl_expand_4bit_word(uint32_t c16, uint32_t base8) {
  return ((c16 & 0xFu)
          | (((c16 >> 4) & 0xFu) << 8)
          | (((c16 >> 8) & 0xFu) << 16)
          | (((c16 >> 12) & 0xFu) << 24)) + base8 * 0x01010101u;
}

__device__ __forceinline__ void tl_decode_2bit_narrow_ws(
    const uint8_t* __restrict__ sfb8_slab_ptr,
    uint32_t* __restrict__ sfb_smem_ptr,
    uint32_t base4,
    int is_narrow,
    int lane) {
  uint4 out4;
  if (is_narrow != 0) {
    const uint32_t c4 = *reinterpret_cast<const uint32_t*>(sfb8_slab_ptr + 4 * lane);
    out4.x = tl_expand_2bit_word(c4 & 0xFFu, base4 & 0xFFu);
    out4.y = tl_expand_2bit_word((c4 >> 8) & 0xFFu, (base4 >> 8) & 0xFFu);
    out4.z = tl_expand_2bit_word((c4 >> 16) & 0xFFu, (base4 >> 16) & 0xFFu);
    out4.w = tl_expand_2bit_word(c4 >> 24, base4 >> 24);
  } else {
    const uint2 c4_16 = *reinterpret_cast<const uint2*>(sfb8_slab_ptr + 8 * lane);
    out4.x = tl_expand_4bit_word(c4_16.x & 0xFFFFu, base4 & 0xFFu);
    out4.y = tl_expand_4bit_word(c4_16.x >> 16, (base4 >> 8) & 0xFFu);
    out4.z = tl_expand_4bit_word(c4_16.y & 0xFFFFu, (base4 >> 16) & 0xFFu);
    out4.w = tl_expand_4bit_word(c4_16.y >> 16, base4 >> 24);
  }
  *reinterpret_cast<uint4*>(sfb_smem_ptr + 4 * lane) = out4;
}

__device__ __forceinline__ void tl_decode_2bit_narrow_w2_par(
    const uint8_t* __restrict__ sfb8_slab_ptr,
    const uint8_t* __restrict__ base_ptr,
    uint32_t* __restrict__ sfb_smem_ptr,
    int is_narrow,
    int lane) {
  const uint32_t base4 = *reinterpret_cast<const uint32_t*>(base_ptr + 4 * lane);
  tl_decode_2bit_narrow_ws(sfb8_slab_ptr, sfb_smem_ptr, base4, is_narrow, lane);
}
"""

_W2_L2_TICKET_HEADER = r"""
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t tl_w2_atomic_inc_u32(uint32_t* p) {
  return atomicAdd(p, 1u);
}

__device__ __forceinline__ uint32_t tl_w2_ld_acq_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void tl_w2_st_rel_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void tl_w2_cp_async_ef16(void* smem_ptr, const void* gmem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
               :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol));
}

__device__ __forceinline__ void tl_w2_cp_async_ef16_z(
    void* smem_ptr, const void* gmem_ptr, int src_size) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size), "l"(pol));
}

__device__ __forceinline__ float4 tl_w2_ldg_cg_f4_hint(const float4* p, uint64_t pol) {
  float4 v;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p), "l"(pol) : "memory");
  return v;
}

__device__ __forceinline__ void tl_w2_stg_cg_f4_hint(float4* p, float4 v, uint64_t pol) {
  asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}

__device__ __forceinline__ uint32_t tl_w2_pack_bf16x2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float tl_w2_bf16_lo(uint32_t u) {
  uint16_t h = static_cast<uint16_t>(u & 0xFFFFu);
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h));
}

__device__ __forceinline__ float tl_w2_bf16_hi(uint32_t u) {
  uint16_t h = static_cast<uint16_t>(u >> 16);
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h));
}

template <int ROWS_CHUNK, int STRIDE, int NUM_WARPS, int TOPK>
__device__ __forceinline__ void tl_w2_l2_ticket_combine_out(
    const void* __restrict__ c_smem_bf16,
    const int* __restrict__ sm_tok,
    const uint8_t* __restrict__ sm_slot,
    float* __restrict__ band_fp32,
    uint32_t* __restrict__ tickets,
    const void* __restrict__ shared_bf16,
    void* __restrict__ out_bf16,
    void* __restrict__ out_hi_bf16,
    int split_row,
    int sm_row_base,
    int global_col,
    int hidden_dim,
    uint32_t tk_base,
    int is_last_sub,
    int has_shared,
    int tx) {
  constexpr int R_PER_WARP = ROWS_CHUNK / NUM_WARPS;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const uint16_t* sm = reinterpret_cast<const uint16_t*>(c_smem_bf16);
  const uint16_t* sh = reinterpret_cast<const uint16_t*>(shared_bf16);
  uint16_t* out_p = reinterpret_cast<uint16_t*>(out_bf16);
  uint16_t* out_hi_p = reinterpret_cast<uint16_t*>(out_hi_bf16);

  uint64_t pol_ef = 0, pol_el = 0;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_el));

  uint32_t rem_mask = 0u;
  int my_tok = -1;
  uint32_t my_slot = 0u;
  bool my_is_last = false;
  uint32_t* my_tptr = nullptr;

  #pragma unroll
  for (int rs = 0; rs < R_PER_WARP; ++rs) {
    const int lr = warp + rs * NUM_WARPS;
    if (sm_tok[sm_row_base + lr] >= 0) rem_mask |= (1u << rs);
  }
  if (lane < R_PER_WARP && ((rem_mask >> lane) & 1u)) {
    const int lr = warp + lane * NUM_WARPS;
    my_tok = sm_tok[sm_row_base + lr];
    my_slot = static_cast<uint32_t>(sm_slot[sm_row_base + lr]);
    my_is_last = (my_slot == static_cast<uint32_t>(TOPK - 1));
    my_tptr = tickets + my_tok;
  }

  int empty = 0;
  while (rem_mask != 0u) {
    bool lane_ready = false;
    if (lane < R_PER_WARP && ((rem_mask >> lane) & 1u)) {
      const uint32_t expected = tk_base + my_slot;
      lane_ready = (expected == 0u) ? true : (tl_w2_ld_acq_u32(my_tptr) == expected);
    }
    const uint32_t ready_mask = __ballot_sync(0xFFFFFFFFu, lane_ready) & ((1u << R_PER_WARP) - 1u);
    if (ready_mask == 0u) {
      ++empty;
      if (empty > 8) __nanosleep(64u);
      else if (empty > 2) __nanosleep(32u);
      continue;
    }
    empty = 0;
    const bool need_acq = __any_sync(
        0xFFFFFFFFu,
        lane < R_PER_WARP && ((ready_mask >> lane) & 1u) && (tk_base + my_slot != 0u));
    if (need_acq) {
      asm volatile("fence.acquire.gpu;" ::: "memory");
    }
    rem_mask &= ~ready_mask;
    uint32_t rel_mask = 0u;

    float4 acc0[R_PER_WARP], acc1[R_PER_WARP];
    uint2 shv0[R_PER_WARP], shv1[R_PER_WARP];
    int toks[R_PER_WARP];
    uint32_t slots[R_PER_WARP];

    #pragma unroll
    for (int rs = 0; rs < R_PER_WARP; ++rs) {
      if ((ready_mask & (1u << rs)) == 0u) continue;
      const int tok = __shfl_sync(0xFFFFFFFFu, my_tok, rs);
      const uint32_t slot = __shfl_sync(0xFFFFFFFFu, my_slot, rs);
      toks[rs] = tok;
      slots[rs] = slot;
      const bool is_last = (slot == static_cast<uint32_t>(TOPK - 1));
      if (slot != 0u) {
        float4* acc_f4 = reinterpret_cast<float4*>(band_fp32 + static_cast<size_t>(tok) * 256);
        const uint64_t rpol = is_last ? pol_ef : pol_el;
        acc0[rs] = tl_w2_ldg_cg_f4_hint(acc_f4 + lane, rpol);
        acc1[rs] = tl_w2_ldg_cg_f4_hint(acc_f4 + lane + 32, rpol);
      }
      if (is_last && has_shared) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(shv0[rs].x), "=r"(shv0[rs].y)
                     : "l"(sh + static_cast<size_t>(tok) * hidden_dim + global_col + 4 * lane), "l"(pol_ef));
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(shv1[rs].x), "=r"(shv1[rs].y)
                     : "l"(sh + static_cast<size_t>(tok) * hidden_dim + global_col + 128 + 4 * lane), "l"(pol_ef));
      }
    }

    #pragma unroll
    for (int rs = 0; rs < R_PER_WARP; ++rs) {
      if ((ready_mask & (1u << rs)) == 0u) continue;
      const int lr = warp + rs * NUM_WARPS;
      const int tok = toks[rs];
      const uint32_t slot = slots[rs];
      const bool is_last = (slot == static_cast<uint32_t>(TOPK - 1));
      float4* acc_f4 = reinterpret_cast<float4*>(band_fp32 + static_cast<size_t>(tok) * 256);

      const uint2 bv0 = *reinterpret_cast<const uint2*>(sm + lr * STRIDE + 4 * lane);
      const uint2 bv1 = *reinterpret_cast<const uint2*>(sm + lr * STRIDE + 128 + 4 * lane);
      float4 v0 = make_float4(tl_w2_bf16_lo(bv0.x), tl_w2_bf16_hi(bv0.x), tl_w2_bf16_lo(bv0.y), tl_w2_bf16_hi(bv0.y));
      float4 v1 = make_float4(tl_w2_bf16_lo(bv1.x), tl_w2_bf16_hi(bv1.x), tl_w2_bf16_lo(bv1.y), tl_w2_bf16_hi(bv1.y));

      float4 a0, a1;
      if (slot == 0u) {
        a0 = v0; a1 = v1;
      } else {
        a0.x = __fadd_rn(acc0[rs].x, v0.x); a0.y = __fadd_rn(acc0[rs].y, v0.y);
        a0.z = __fadd_rn(acc0[rs].z, v0.z); a0.w = __fadd_rn(acc0[rs].w, v0.w);
        a1.x = __fadd_rn(acc1[rs].x, v1.x); a1.y = __fadd_rn(acc1[rs].y, v1.y);
        a1.z = __fadd_rn(acc1[rs].z, v1.z); a1.w = __fadd_rn(acc1[rs].w, v1.w);
      }

      if (!is_last) {
        tl_w2_stg_cg_f4_hint(acc_f4 + lane, a0, pol_el);
        tl_w2_stg_cg_f4_hint(acc_f4 + lane + 32, a1, pol_el);
        rel_mask |= (1u << rs);
      } else {
        if (has_shared) {
          a0.x = __fadd_rn(a0.x, tl_w2_bf16_lo(shv0[rs].x)); a0.y = __fadd_rn(a0.y, tl_w2_bf16_hi(shv0[rs].x));
          a0.z = __fadd_rn(a0.z, tl_w2_bf16_lo(shv0[rs].y)); a0.w = __fadd_rn(a0.w, tl_w2_bf16_hi(shv0[rs].y));
          a1.x = __fadd_rn(a1.x, tl_w2_bf16_lo(shv1[rs].x)); a1.y = __fadd_rn(a1.y, tl_w2_bf16_hi(shv1[rs].x));
          a1.z = __fadd_rn(a1.z, tl_w2_bf16_lo(shv1[rs].y)); a1.w = __fadd_rn(a1.w, tl_w2_bf16_hi(shv1[rs].y));
        }
        const uint2 out0 = make_uint2(tl_w2_pack_bf16x2(a0.x, a0.y), tl_w2_pack_bf16x2(a0.z, a0.w));
        const uint2 out1 = make_uint2(tl_w2_pack_bf16x2(a1.x, a1.y), tl_w2_pack_bf16x2(a1.z, a1.w));
        uint16_t* dst_row = (tok < split_row)
            ? (out_p + static_cast<size_t>(tok) * hidden_dim + global_col)
            : (out_hi_p + static_cast<size_t>(tok - split_row) * hidden_dim + global_col);
        asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                     :: "l"(dst_row + 4 * lane), "r"(out0.x), "r"(out0.y), "l"(pol_ef) : "memory");
        asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                     :: "l"(dst_row + 128 + 4 * lane), "r"(out1.x), "r"(out1.y), "l"(pol_ef) : "memory");
        __syncwarp();
        if (lane < 8) asm volatile("discard.global.L2 [%0], 128;" :: "l"(acc_f4 + lane * 8) : "memory");
        if (is_last_sub) {
          if (lane == 0) tl_w2_st_rel_u32(tickets + tok, 0u);
        } else {
          rel_mask |= (1u << rs);
        }
      }
    }
    if (rel_mask != 0u) {
      asm volatile("fence.release.gpu;" ::: "memory");
      __syncwarp();
      if (lane < R_PER_WARP && ((rel_mask >> lane) & 1u)) {
        const uint32_t next_tk = my_is_last ? (tk_base + static_cast<uint32_t>(TOPK)) : (tk_base + my_slot + 1u);
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(my_tptr), "r"(next_tk) : "memory");
      }
    }
  }
}
"""


_WS_GATE_UP_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _build_moe_ws_gate_up_fused_2bit(
    num_experts: int,
    N: int,
    K: int,
    topk: int = 10,
    block_M: int = 96,
    block_N: int = 256,
    num_stages: int = 2,
    swizzle_panel: int = 8,
    swiglu_limit: float | None = None,
    activation: str = "situ",
    situ_beta: float = 4.0,
    situ_linear_beta: float | None = None,
    dyn_b_evict: bool = True,
    half_tile_fastpath: bool = True,
):
    """Warp-specialized 384-thread (256 consumer + 128 producer) packed-FP4
    SMEM TMA W1/W3 GEMM with lossless 2bit_narrow (+ 4-bit fallback) scale decode
    and all-384-thread fused SiTU / SwiGLU MXFP8 epilogue (0 register spills,
    0-ULP bit-exact with ``grouped_fp8_fp4_gemm``).
    """
    block_K, slab_N = FP4_TMA_K, 128
    assert (
        block_M in (32, 48, 64, 96, 128)
        and block_N in (128, 256, 384)
        and K % block_K == 0
        and N % block_N == 0
    )
    slabs = block_N // slab_N
    n_slabs = N // slab_N
    n_blocks = N // block_N
    k_blocks = K // block_K
    sf_words = scale_words(K)
    inter = N // 2
    hsf_width = 4 * scale_words(inter)
    stages = num_stages
    assert stages >= 2
    a_copies = (block_M * (block_K // 16)) // 128
    half_M = block_M // 2
    half_copies = (half_M * (block_K // 16)) // 128
    if (block_M * block_N) >= (128 * 256):
        prod_regs, cons_regs = 40, 232
    else:
        prod_regs, cons_regs = 160, 168
    c_rows = (
        64
        if block_M == 128
        else (48 if block_M == 96 else (32 if block_M == 64 else block_M))
    )
    c_chunks = block_M // c_rows
    half_chunks = half_M // c_rows
    assert not half_tile_fastpath or (
        half_M % 16 == 0 and half_M % c_rows == 0 and c_chunks == 2 * half_chunks
    )
    row_step = 6
    is_situ = activation == "situ"
    fast_tanh = "true" if block_M >= 64 else "false"
    has_lin = (
        "true"
        if (situ_linear_beta is not None and situ_linear_beta > 0.0)
        else "false"
    )
    has_limit = "true" if swiglu_limit is not None else "false"
    limit_val = float(swiglu_limit) if swiglu_limit is not None else 0.0
    beta_val = float(situ_beta)
    lin_val = (
        float(situ_linear_beta)
        if (situ_linear_beta is not None and situ_linear_beta > 0.0)
        else 1.0
    )

    a_rows, tiles, code_rows = T.dynamic("tokens, tiles, code_rows")
    b_shape = (num_experts * n_slabs * k_blocks, slab_N, block_K)

    @T.macro
    def run_epilogue(
        C_shared, rows_shared, w_shared, row_off, C, C_sf, tile_chunk, slab_idx
    ):
        if is_situ:
            T.call_extern(
                "handle",
                f"__tl_fused_situ_epilogue_smem_w<{c_rows}, {row_step}, {has_lin}, {fast_tanh}, {slab_N + 8}>",
                T.address_of(C_shared[0, 0]),
                T.address_of(rows_shared[row_off]),
                T.address_of(w_shared[row_off]),
                T.address_of(C[0, 0]),
                T.address_of(C_sf[0, 0]),
                tile_chunk,
                slab_idx,
                inter,
                hsf_width,
                T.float32(beta_val),
                T.float32(lin_val),
            )
        else:
            T.call_extern(
                "handle",
                f"__tl_fused_swiglu_epilogue_smem_w<{c_rows}, {row_step}, {has_limit}, {slab_N + 8}>",
                T.address_of(C_shared[0, 0]),
                T.address_of(rows_shared[row_off]),
                T.address_of(w_shared[row_off]),
                T.address_of(C[0, 0]),
                T.address_of(C_sf[0, 0]),
                tile_chunk,
                slab_idx,
                inter,
                hsf_width,
                T.float32(limit_val),
            )

    @T.prim_func
    def ws_gate_up_2bit(
        A: T.Tensor((a_rows, K), T.float8_e4m3fn),
        SFA: T.Tensor((a_rows, sf_words), T.uint32),
        B: T.Tensor(b_shape, T.float4_e2m1fn),
        SFB: T.Tensor((code_rows, slab_N // 2), T.uint16),
        SFB8: T.Tensor((code_rows, slab_N), T.uint8),
        Narrow: T.Tensor((num_experts,), T.uint16),
        SFBase: T.Tensor((num_experts, N), T.uint8),
        Order: T.Tensor((tiles * block_M,), T.int32),
        TileExpert: T.Tensor((tiles,), T.int32),
        Weights: T.Tensor((tiles * block_M,), T.float32),
        C: T.Tensor((tiles * block_M, inter), T.float8_e4m3fn),
        C_sf: T.Tensor((tiles * block_M, hsf_width), T.uint8),
    ):
        with T.Kernel(n_blocks, tiles, threads=384) as (bx, t):
            T.import_source(
                _FUSED_SWIGLU_EPILOGUE_HEADER + "\n" + _TWO_BIT_NARROW_WS_HEADER
            )
            if swizzle_panel > 0:
                T.use_swizzle(panel_size=swizzle_panel)
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared((stages, block_N, block_K), T.float4_e2m1fn)
            C_shared = T.alloc_shared((c_rows, slab_N + 8), T.bfloat16)
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            rows_shared = T.alloc_shared((block_M,), T.int32)
            w_shared = T.alloc_shared((block_M,), T.float32)
            tx = T.get_thread_binding()

            expert = TileExpert[t]
            if expert < 0:
                T.thread_return()

            has_next_same_exp = T.alloc_var(T.int32)
            has_next_same_exp = 0
            if dyn_b_evict:
                if (a_rows > (24 * 1024 * 1024) // K) & ((t + 1) < tiles):
                    if TileExpert[t + 1] == expert:
                        has_next_same_exp = 1

            if tx < block_M:
                route = Order[t * block_M + tx]
                rows_shared[tx] = T.if_then_else(route >= 0, route // topk, -1)
                w_shared[tx] = Weights[t * block_M + tx]
            T.sync_threads()

            if half_tile_fastpath:
                is_half = T.alloc_var(T.int32)
                is_half = 0
                if rows_shared[half_M] < 0:
                    is_half = 1

            with T.sblock("ws_gemm"):
                full = T.alloc_barrier([128] * stages)
                empty = T.alloc_barrier([256] * stages)
                epi_bar = T.alloc_barrier([256, 384])

                if tx >= 256:
                    T.set_max_nreg(prod_regs, 0)
                    ptx = tx - 256
                    pwid = ptx // 32
                    plane = ptx % 32
                    a_row = T.alloc_local((a_copies,), T.int32)
                    sfa_r = T.alloc_var(T.int32, init=0)
                    for c in T.unroll(a_copies):
                        seg = c * 128 + ptx
                        a_row[c] = rows_shared[seg // 8]
                    sfa_r = rows_shared[T.min(ptx, block_M - 1)]

                    nc = T.cast(Narrow[expert], T.int32)
                    is_narrow = nc & 1
                    unit_base = nc >> 1
                    width_mult = 2 - is_narrow
                    base4 = T.alloc_var(T.uint32)
                    slab_code_base = T.alloc_var(T.int32)
                    base4 = T.uint32(0)
                    slab_code_base = 0
                    if (pwid >= 1) & (pwid <= slabs):
                        q_own = pwid - 1
                        base4 = T.call_extern(
                            "uint32",
                            "tl_load_base4_u32",
                            T.address_of(
                                SFBase[expert, bx * block_N + q_own * slab_N]
                            ),
                            plane,
                        )
                        slab_code_base = (
                            unit_base * n_slabs
                            + width_mult * (bx * slabs + q_own)
                        ) * k_blocks

                    for ko in T.serial(k_blocks):
                        s = ko % stages
                        ep = ((ko // stages) & 1) ^ 1
                        if ko >= stages:
                            T.barrier_wait(empty[s], ep)
                        if ptx < 32:
                            if dyn_b_evict and (has_next_same_exp != 0):
                                for q in T.unroll(slabs):
                                    tile_b = (
                                        expert * n_slabs + bx * slabs + q
                                    ) * k_blocks + ko
                                    T.tma_copy(
                                        B[tile_b : tile_b + 1, 0:slab_N, 0:block_K],
                                        B_shared[
                                            s : s + 1,
                                            q * slab_N : (q + 1) * slab_N,
                                            0:block_K,
                                        ],
                                        barrier=full[s],
                                    )
                            else:
                                for q in T.unroll(slabs):
                                    tile_b = (
                                        expert * n_slabs + bx * slabs + q
                                    ) * k_blocks + ko
                                    T.tma_copy(
                                        B[tile_b : tile_b + 1, 0:slab_N, 0:block_K],
                                        B_shared[
                                            s : s + 1,
                                            q * slab_N : (q + 1) * slab_N,
                                            0:block_K,
                                        ],
                                        barrier=full[s],
                                        eviction_policy="evict_first",
                                    )
                        if half_tile_fastpath and (is_half != 0):
                            for c in T.unroll(half_copies):
                                seg = c * 128 + ptx
                                row_a = seg // 8
                                col_a = (seg % 8) * 16
                                src_r = a_row[c]
                                T.ptx_cp_async(
                                    T.access_ptr(A_shared[s, row_a, col_a], "w", 16),
                                    T.access_ptr(
                                        A[T.max(src_r, 0), ko * block_K + col_a],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    src_r >= 0,
                                )
                        else:
                            for c in T.unroll(a_copies):
                                seg = c * 128 + ptx
                                row_a = seg // 8
                                col_a = (seg % 8) * 16
                                src_r = a_row[c]
                                T.ptx_cp_async(
                                    T.access_ptr(A_shared[s, row_a, col_a], "w", 16),
                                    T.access_ptr(
                                        A[T.max(src_r, 0), ko * block_K + col_a],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    src_r >= 0,
                                )
                        T.ptx_commit_group()
                        if ptx < block_M:
                            SFA_shared[s, ptx, 0] = T.if_then_else(
                                sfa_r >= 0, SFA[T.max(sfa_r, 0), ko], T.uint32(0)
                            )
                        if (pwid >= 1) & (pwid <= slabs):
                            q_own = pwid - 1
                            T.call_extern(
                                "handle",
                                "tl_decode_2bit_narrow_ws",
                                T.address_of(
                                    SFB8[slab_code_base + width_mult * ko, 0]
                                ),
                                T.address_of(SFB_shared[s, q_own * slab_N, 0]),
                                base4,
                                is_narrow,
                                plane,
                            )
                        T.ptx_wait_group(0)
                        T.barrier_arrive(full[s])
                    if half_tile_fastpath and (is_half != 0):
                        epi_half_total = slabs * half_chunks
                        for q in T.unroll(slabs):
                            for ch in T.unroll(half_chunks):
                                ep_idx = q * half_chunks + ch
                                T.barrier_wait(epi_bar[0], ep_idx & 1)
                                run_epilogue(
                                    C_shared,
                                    rows_shared,
                                    w_shared,
                                    ch * c_rows,
                                    C,
                                    C_sf,
                                    t * c_chunks + ch,
                                    bx * slabs + q,
                                )
                                if ep_idx + 1 < epi_half_total:
                                    T.barrier_arrive(epi_bar[1])
                    else:
                        epi_total = slabs * c_chunks
                        for q in T.unroll(slabs):
                            for ch in T.unroll(c_chunks):
                                ep_idx = q * c_chunks + ch
                                T.barrier_wait(epi_bar[0], ep_idx & 1)
                                run_epilogue(
                                    C_shared,
                                    rows_shared,
                                    w_shared,
                                    ch * c_rows,
                                    C,
                                    C_sf,
                                    t * c_chunks + ch,
                                    bx * slabs + q,
                                )
                                if ep_idx + 1 < epi_total:
                                    T.barrier_arrive(epi_bar[1])
                else:
                    T.set_max_nreg(cons_regs, 1)
                    if half_tile_fastpath and (is_half != 0):
                        C_half = T.alloc_fragment((half_M, block_N), T.float32)
                        T.clear(C_half)
                        for ko in T.serial(k_blocks):
                            s = ko % stages
                            fp = (ko // stages) & 1
                            T.barrier_wait(full[s], fp)
                            T.mma_gemm_blockscaled(
                                A_shared[s, 0:half_M, :],
                                B_shared[s, :, :],
                                C_half,
                                SFA_shared[s, 0:half_M, :],
                                SFB_shared[s, :, :],
                                transpose_B=True,
                                k_start=0,
                                sf_a_granularity_k=SF_BLOCK,
                                sf_b_granularity_k=SF_BLOCK,
                            )
                            T.barrier_arrive(empty[s])
                        epi_half_total = slabs * half_chunks
                        for q in T.unroll(slabs):
                            for ch in T.unroll(half_chunks):
                                ep_idx = q * half_chunks + ch
                                if ep_idx > 0:
                                    T.barrier_wait(epi_bar[1], (ep_idx - 1) & 1)
                                for i, j in T.Parallel(half_M, block_N):
                                    if (
                                        (i >= ch * c_rows)
                                        & (i < (ch + 1) * c_rows)
                                        & (rows_shared[i] >= 0)
                                        & (j >= q * slab_N)
                                        & (j < (q + 1) * slab_N)
                                    ):
                                        C_shared[
                                            i - ch * c_rows, j - q * slab_N
                                        ] = T.cast(C_half[i, j], T.bfloat16)
                                T.barrier_arrive(epi_bar[0])
                                T.barrier_wait(epi_bar[0], ep_idx & 1)
                                run_epilogue(
                                    C_shared,
                                    rows_shared,
                                    w_shared,
                                    ch * c_rows,
                                    C,
                                    C_sf,
                                    t * c_chunks + ch,
                                    bx * slabs + q,
                                )
                                if ep_idx + 1 < epi_half_total:
                                    T.barrier_arrive(epi_bar[1])
                    else:
                        C_local = T.alloc_fragment((block_M, block_N), T.float32)
                        T.clear(C_local)
                        for ko in T.serial(k_blocks):
                            s = ko % stages
                            fp = (ko // stages) & 1
                            T.barrier_wait(full[s], fp)
                            T.mma_gemm_blockscaled(
                                A_shared[s, :, :],
                                B_shared[s, :, :],
                                C_local,
                                SFA_shared[s, :, :],
                                SFB_shared[s, :, :],
                                transpose_B=True,
                                k_start=0,
                                sf_a_granularity_k=SF_BLOCK,
                                sf_b_granularity_k=SF_BLOCK,
                            )
                            T.barrier_arrive(empty[s])
                        epi_total = slabs * c_chunks
                        for q in T.unroll(slabs):
                            for ch in T.unroll(c_chunks):
                                ep_idx = q * c_chunks + ch
                                if ep_idx > 0:
                                    T.barrier_wait(epi_bar[1], (ep_idx - 1) & 1)
                                for i, j in T.Parallel(block_M, block_N):
                                    if (
                                        (i >= ch * c_rows)
                                        & (i < (ch + 1) * c_rows)
                                        & (rows_shared[i] >= 0)
                                        & (j >= q * slab_N)
                                        & (j < (q + 1) * slab_N)
                                    ):
                                        C_shared[
                                            i - ch * c_rows, j - q * slab_N
                                        ] = T.cast(C_local[i, j], T.bfloat16)
                                T.barrier_arrive(epi_bar[0])
                                T.barrier_wait(epi_bar[0], ep_idx & 1)
                                run_epilogue(
                                    C_shared,
                                    rows_shared,
                                    w_shared,
                                    ch * c_rows,
                                    C,
                                    C_sf,
                                    t * c_chunks + ch,
                                    bx * slabs + q,
                                )
                                if ep_idx + 1 < epi_total:
                                    T.barrier_arrive(epi_bar[1])

    return ws_gate_up_2bit


_moe_ws_gate_up_fused_2bit_hi_reg = tilelang.jit(
    pass_configs={
        **_WS_GATE_UP_PASS_CONFIGS,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 3,
    },
)(_build_moe_ws_gate_up_fused_2bit)
_moe_ws_gate_up_fused_2bit_hi_reg.__name__ = "moe_ws_gate_up_fused_2bit"

_moe_ws_gate_up_fused_2bit_compact = tilelang.jit(
    pass_configs=_WS_GATE_UP_PASS_CONFIGS,
)(_build_moe_ws_gate_up_fused_2bit)
_moe_ws_gate_up_fused_2bit_compact.__name__ = "moe_ws_gate_up_fused_2bit"


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def moe_w2_l2_ticket_2bit(
    num_experts: int,
    N: int,
    K: int,
    topk: int = 10,
    num_sms: int = 48,
    block_M: int = 96,
    a_evict: str | None = "evict_first",
    group_sb: int = 1,
    windowed: bool = False,
):
    """Persistent 512-thread packed-FP4 SMEM TMA W2 GEMM fused with L2-resident
    FP32 ticket-ordered combine and 2bit_narrow (+ 4-bit fallback) scale decode
    (0-ULP bit-exact with ascending-expert-id combine, zero intermediate ``y`` write).

    When ``group_sb > 1``, each CTA processes ``group_sb`` consecutive 256-col
    sub-bands per popped ``hq`` tile ``t`` (retaining ``hq[t]`` in L2 for
    ``gs < group_sb - 1`` and marking ``evict_first`` on ``gs == group_sb - 1``),
    cutting ``hq`` LPDDR5X DRAM re-reads by ``group_sb``-fold with zero extra
    registers or shared memory. Supports optional direct split-row writes into
    ``(Out, OutHi)`` at ``split_row`` for zero-copy DirectMesh Reduce-Scatter.
    """
    block_N, block_K, slab_N, stages, threads = 256, FP4_TMA_K, 128, 2, 512
    chunk_a = 16
    use_cond_a = block_M > chunk_a and block_M % chunk_a == 0
    n_achunks = block_M // chunk_a
    a_tma_evict_kw = {"eviction_policy": a_evict} if a_evict is not None else {}
    slabs = block_N // slab_N  # 2
    tail = K % block_K
    k_full = K // block_K
    assert tail in (0, 64) and k_full >= 2 and N % block_N == 0
    sub_bands = N // block_N
    assert group_sb >= 1 and sub_bands % group_sb == 0
    macro_bands = sub_bands // group_sb
    k_blocks = k_full + (tail > 0)
    c_rows = (
        32
        if (block_M % 32 == 0 and k_blocks > 5)
        else (48 if block_M % 48 == 0 else (32 if block_M % 32 == 0 else 16))
    )
    assert block_M % c_rows == 0 and block_M <= 128
    c_chunks = block_M // c_rows
    sfa_total = block_M * k_blocks
    sfa_copies = tilelang.cdiv(sfa_total, threads)
    n_slabs = N // slab_N
    sf_words = scale_words(K)
    c_stride = 264
    num_warps = threads // 32  # 16
    sfb_tile_count = slabs * k_blocks
    sfb_warp_iters = tilelang.cdiv(sfb_tile_count, num_warps)

    M, sh_rows, out_lo_rows, out_hi_rows, tiles, win_tiles, code_rows = T.dynamic(
        "M, sh_rows, out_lo_rows, out_hi_rows, tiles, win_tiles, code_rows"
    )
    b_shape = (num_experts * n_slabs * k_full, slab_N, block_K)
    bt_shape = (num_experts * n_slabs, slab_N, tail // 2) if tail > 0 else None
    chunks_per_c = c_rows // chunk_a

    @T.macro
    def init_tile_routes(
        Order,
        SFA,
        SFA_all,
        sm_tok,
        sm_slot,
        sm_chunk_live,
        t,
        tok_lo,
        tok_hi,
        tx,
    ):
        if tx < n_achunks:
            sm_chunk_live[tx] = 0
        T.sync_threads()
        if tx < block_M:
            route = Order[t * block_M + tx]
            if windowed:
                raw_tok = route // topk
                if (route >= 0) & (raw_tok >= tok_lo) & (raw_tok < tok_hi):
                    sm_tok[tx] = raw_tok - tok_lo
                    sm_slot[tx] = T.cast(route % topk, T.uint8)
                    sm_chunk_live[tx // chunk_a] = 1
                else:
                    sm_tok[tx] = -1
                    sm_slot[tx] = T.uint8(0)
            else:
                if route >= 0:
                    sm_tok[tx] = route // topk
                    sm_slot[tx] = T.cast(route % topk, T.uint8)
                    sm_chunk_live[tx // chunk_a] = 1
                else:
                    sm_tok[tx] = -1
                    sm_slot[tx] = T.uint8(0)
        T.sync_threads()
        for sc in T.unroll(sfa_copies):
            sidx = sc * threads + tx
            if sidx < sfa_total:
                r_s = sidx // k_blocks
                k_s = sidx % k_blocks
                SFA_all[k_s, r_s, 0] = T.if_then_else(
                    sm_tok[r_s] >= 0,
                    SFA[t * block_M + r_s, k_s],
                    T.uint32(0),
                )

    @T.macro
    def load_a_tile(A, A_shared, sm_tok, sm_chunk_live, loaded, t, k_idx, stage_idx, gs):
        if group_sb > 1 and a_evict == "evict_first":
            if gs + 1 < group_sb:
                if use_cond_a:
                    for ac in T.unroll(n_achunks):
                        if (
                            sm_chunk_live[ac] != 0
                            if windowed
                            else ((ac == 0) | (sm_tok[ac * chunk_a] >= 0))
                        ):
                            T.tma_copy(
                                A[
                                    t * block_M + ac * chunk_a : t * block_M
                                    + (ac + 1) * chunk_a,
                                    k_idx * block_K : (k_idx + 1) * block_K,
                                ],
                                A_shared[
                                    stage_idx,
                                    ac * chunk_a : (ac + 1) * chunk_a,
                                    0:block_K,
                                ],
                                barrier=loaded[stage_idx],
                            )
                else:
                    T.tma_copy(
                        A[
                            t * block_M : (t + 1) * block_M,
                            k_idx * block_K : (k_idx + 1) * block_K,
                        ],
                        A_shared[stage_idx, 0:block_M, 0:block_K],
                        barrier=loaded[stage_idx],
                    )
            else:
                if use_cond_a:
                    for ac in T.unroll(n_achunks):
                        if (
                            sm_chunk_live[ac] != 0
                            if windowed
                            else ((ac == 0) | (sm_tok[ac * chunk_a] >= 0))
                        ):
                            T.tma_copy(
                                A[
                                    t * block_M + ac * chunk_a : t * block_M
                                    + (ac + 1) * chunk_a,
                                    k_idx * block_K : (k_idx + 1) * block_K,
                                ],
                                A_shared[
                                    stage_idx,
                                    ac * chunk_a : (ac + 1) * chunk_a,
                                    0:block_K,
                                ],
                                barrier=loaded[stage_idx],
                                eviction_policy="evict_first",
                            )
                else:
                    T.tma_copy(
                        A[
                            t * block_M : (t + 1) * block_M,
                            k_idx * block_K : (k_idx + 1) * block_K,
                        ],
                        A_shared[stage_idx, 0:block_M, 0:block_K],
                        barrier=loaded[stage_idx],
                        eviction_policy="evict_first",
                    )
        else:
            if use_cond_a:
                for ac in T.unroll(n_achunks):
                    if (
                        sm_chunk_live[ac] != 0
                        if windowed
                        else ((ac == 0) | (sm_tok[ac * chunk_a] >= 0))
                    ):
                        T.tma_copy(
                            A[
                                t * block_M + ac * chunk_a : t * block_M
                                + (ac + 1) * chunk_a,
                                k_idx * block_K : (k_idx + 1) * block_K,
                            ],
                            A_shared[
                                stage_idx,
                                ac * chunk_a : (ac + 1) * chunk_a,
                                0:block_K,
                            ],
                            barrier=loaded[stage_idx],
                            **a_tma_evict_kw,
                        )
            else:
                T.tma_copy(
                    A[
                        t * block_M : (t + 1) * block_M,
                        k_idx * block_K : (k_idx + 1) * block_K,
                    ],
                    A_shared[stage_idx, 0:block_M, 0:block_K],
                    barrier=loaded[stage_idx],
                    **a_tma_evict_kw,
                )

    @T.macro
    def load_tail_stage(
        A, A_shared, BT, B_shared_u8, sm_tok, t, expert, bx, nxt, nxt_s, tx, gs
    ):
        r = tx // 4
        col = (tx % 4) * 16
        if r < block_M:
            if a_evict == "evict_first":
                if gs == group_sb - 1:
                    T.call_extern(
                        "handle",
                        "tl_w2_cp_async_ef16_z",
                        T.address_of(A_shared[nxt_s, r, col]),
                        T.address_of(A[t * block_M + r, nxt * block_K + col]),
                        T.if_then_else(sm_tok[r] >= 0, 16, 0),
                    )
                else:
                    T.ptx_cp_async(
                        T.access_ptr(A_shared[nxt_s, r, col], "w", 16),
                        T.access_ptr(A[t * block_M + r, nxt * block_K + col], "r", 16),
                        16,
                        sm_tok[r] >= 0,
                    )
            else:
                T.ptx_cp_async(
                    T.access_ptr(A_shared[nxt_s, r, col], "w", 16),
                    T.access_ptr(A[t * block_M + r, nxt * block_K + col], "r", 16),
                    16,
                    sm_tok[r] >= 0,
                )
        j = tx // 2
        bcol = (tx % 2) * 16
        T.call_extern(
            "handle",
            "tl_w2_cp_async_ef16",
            T.address_of(B_shared_u8[nxt_s, j, bcol]),
            T.address_of(
                BT[
                    expert * n_slabs + bx * slabs + j // slab_N,
                    j % slab_N,
                    bcol,
                ]
            ),
        )
        T.ptx_commit_group()

    @T.macro
    def combine_epilogue(
        C_local,
        C_chunk,
        sm_tok,
        sm_slot,
        sm_chunk_live,
        BandFP32,
        Tickets,
        Shared,
        Out,
        OutHi,
        split_row,
        bx,
        gs,
        tk_base,
        is_last_sub,
        has_shared,
        tx,
    ):
        for ch in T.unroll(c_chunks):
            if (
                (
                    sum(
                        sm_chunk_live[ch * chunks_per_c + k_c]
                        for k_c in range(chunks_per_c)
                    )
                    > 0
                )
                if (windowed and use_cond_a)
                else ((ch == 0) | (sm_tok[ch * c_rows] >= 0))
            ):
                if ch > 0:
                    T.sync_threads()
                for i, j in T.Parallel(block_M, block_N):
                    if (i >= ch * c_rows) & (i < (ch + 1) * c_rows):
                        C_chunk[i - ch * c_rows, j] = T.cast(
                            C_local[i, j], T.bfloat16
                        )
                T.sync_threads()
                T.call_extern(
                    "handle",
                    f"tl_w2_l2_ticket_combine_out<{c_rows}, {c_stride}, 16, {topk}>",
                    T.address_of(C_chunk[0, 0]),
                    T.address_of(sm_tok[0]),
                    T.address_of(sm_slot[0]),
                    T.address_of(BandFP32[gs, 0, 0]),
                    T.address_of(Tickets[gs, 0]),
                    T.address_of(Shared[0, 0]),
                    T.address_of(Out[0, 0]),
                    T.address_of(OutHi[0, 0]),
                    split_row,
                    ch * c_rows,
                    bx * block_N,
                    N,
                    tk_base,
                    is_last_sub,
                    has_shared,
                    tx,
                )

    @T.macro
    def body_w2_ticket(
        A,
        SFA,
        B,
        BT,
        SFB,
        SFB8,
        Narrow,
        SFBase,
        Order,
        TileExpert,
        NumTiles,
        Shared,
        BandFP32,
        Tickets,
        WorkCtrs,
        Out,
        OutHi,
        split_row,
        has_shared,
        WinTiles,
        tok_lo,
        tok_hi,
    ):
        with T.Kernel(num_sms, threads=threads) as (sm_id,):
            T.import_source(_W2_L2_TICKET_HEADER + "\n" + _TWO_BIT_NARROW_WS_HEADER)
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared((stages, block_N, block_K), T.float4_e2m1fn)
            B_shared_u8 = (
                T.view(B_shared, (stages, block_N, block_K // 2), T.uint8)
                if tail > 0
                else None
            )
            SFA_all = T.alloc_shared((k_blocks, block_M, 1), T.uint32)
            SFB_all = T.alloc_shared((k_blocks, block_N, 1), T.uint32)
            C_chunk = T.alloc_shared((c_rows, c_stride), T.bfloat16)
            sm_tok = T.alloc_shared((block_M,), T.int32)
            sm_slot = T.alloc_shared((block_M,), T.uint8)
            sm_chunk_live = T.alloc_shared((n_achunks,), T.int32)
            tile_s = T.alloc_shared((1,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            loaded = T.alloc_barrier([32] * stages)
            flip_phase_0 = ((k_full + 1) // 2) % 2 == 1
            flip_phase_1 = (k_full // 2) % 2 == 1
            tile_phase_0 = T.alloc_var(T.int32)
            tile_phase_1 = T.alloc_var(T.int32)
            tile_phase_0 = 0
            tile_phase_1 = 0
            tx = T.get_thread_binding()
            wid = tx // 32
            lane = tx % 32
            num_tiles = NumTiles[0]

            for mb in T.serial(macro_bands):
                tk_base = T.cast(mb * topk, T.uint32)
                is_last_sub = T.if_then_else(mb == macro_bands - 1, 1, 0)
                done = T.alloc_var(T.int32)
                done = 0
                while done == 0:
                    if tx == 0:
                        tile_s[0] = T.cast(
                            T.call_extern(
                                "uint32",
                                "tl_w2_atomic_inc_u32",
                                T.address_of(WorkCtrs[mb]),
                            ),
                            T.int32,
                        )
                    T.sync_threads()
                    pop_idx = tile_s[0]
                    if pop_idx >= num_tiles:
                        done = 1
                    else:
                        t = WinTiles[pop_idx] if windowed else pop_idx
                        expert = TileExpert[t]
                        if expert >= 0:
                            init_tile_routes(
                                Order,
                                SFA,
                                SFA_all,
                                sm_tok,
                                sm_slot,
                                sm_chunk_live,
                                t,
                                tok_lo,
                                tok_hi,
                                tx,
                            )
                            nc = T.cast(Narrow[expert], T.int32)
                            is_narrow = nc & 1
                            unit_base = nc >> 1
                            width_mult = 2 - is_narrow

                            for gs in T.serial(group_sb):
                                bx = mb * group_sb + gs
                                load_a_tile(
                                    A,
                                    A_shared,
                                    sm_tok,
                                    sm_chunk_live,
                                    loaded,
                                    t,
                                    0,
                                    0,
                                    gs,
                                )
                                for q in T.unroll(slabs):
                                    tile0 = (
                                        expert * n_slabs + bx * slabs + q
                                    ) * k_full
                                    T.tma_copy(
                                        B[tile0 : tile0 + 1, 0:slab_N, 0:block_K],
                                        B_shared[
                                            0:1,
                                            q * slab_N : (q + 1) * slab_N,
                                            0:block_K,
                                        ],
                                        barrier=loaded[0],
                                        eviction_policy="evict_first",
                                    )
                                if tx < 32:
                                    T.barrier_arrive(loaded[0])

                                for it in T.unroll(sfb_warp_iters):
                                    tidx = it * num_warps + wid
                                    if tidx < sfb_tile_count:
                                        q_i = tidx // k_blocks
                                        kk_i = tidx % k_blocks
                                        code_row = (
                                            unit_base * n_slabs
                                            + width_mult * (bx * slabs + q_i)
                                        ) * k_blocks + width_mult * kk_i
                                        T.call_extern(
                                            "handle",
                                            "tl_decode_2bit_narrow_w2_par",
                                            T.address_of(SFB8[code_row, 0]),
                                            T.address_of(
                                                SFBase[
                                                    expert,
                                                    bx * block_N + q_i * slab_N,
                                                ]
                                            ),
                                            T.address_of(
                                                SFB_all[kk_i, q_i * slab_N, 0]
                                            ),
                                            is_narrow,
                                            lane,
                                        )
                                T.clear(C_local)

                                for ko in T.unroll(k_blocks):
                                    s = ko % 2
                                    nxt_s = (ko + 1) % 2
                                    flip = ((ko // 2) % 2) ^ (
                                        tile_phase_0 if s == 0 else tile_phase_1
                                    )
                                    if ko > 0 and ko < k_full:
                                        T.sync_threads()
                                    if ko + 1 < k_blocks:
                                        nxt = ko + 1
                                        if nxt < k_full:
                                            load_a_tile(
                                                A,
                                                A_shared,
                                                sm_tok,
                                                sm_chunk_live,
                                                loaded,
                                                t,
                                                nxt,
                                                nxt_s,
                                                gs,
                                            )
                                            for q in T.unroll(slabs):
                                                tilen = (
                                                    expert * n_slabs
                                                    + bx * slabs
                                                    + q
                                                ) * k_full + nxt
                                                T.tma_copy(
                                                    B[
                                                        tilen : tilen + 1,
                                                        0:slab_N,
                                                        0:block_K,
                                                    ],
                                                    B_shared[
                                                        nxt_s : nxt_s + 1,
                                                        q * slab_N : (q + 1)
                                                        * slab_N,
                                                        0:block_K,
                                                    ],
                                                    barrier=loaded[nxt_s],
                                                    eviction_policy="evict_first",
                                                )
                                            if tx < 32:
                                                T.barrier_arrive(loaded[nxt_s])
                                        elif tail > 0:
                                            load_tail_stage(
                                                A,
                                                A_shared,
                                                BT,
                                                B_shared_u8,
                                                sm_tok,
                                                t,
                                                expert,
                                                bx,
                                                nxt,
                                                nxt_s,
                                                tx,
                                                gs,
                                            )

                                    if ko < k_full:
                                        T.barrier_wait(loaded[s], flip)
                                    elif tail > 0:
                                        T.ptx_wait_group(0)
                                    if ko == 0 or ko == k_full:
                                        T.sync_threads()
                                    if ko < k_full:
                                        T.mma_gemm_blockscaled(
                                            A_shared[s, :, :],
                                            B_shared[s, :, :],
                                            C_local,
                                            SFA_all[ko, :, :],
                                            SFB_all[ko, :, :],
                                            transpose_B=True,
                                            k_start=0,
                                            sf_a_granularity_k=SF_BLOCK,
                                            sf_b_granularity_k=SF_BLOCK,
                                        )
                                    else:
                                        T.mma_gemm_blockscaled(
                                            A_shared[s, :, 0:tail],
                                            B_shared[s, :, 0:tail],
                                            C_local,
                                            SFA_all[ko, :, :],
                                            SFB_all[ko, :, :],
                                            transpose_B=True,
                                            k_start=0,
                                            sf_a_granularity_k=SF_BLOCK,
                                            sf_b_granularity_k=SF_BLOCK,
                                        )

                                combine_epilogue(
                                    C_local,
                                    C_chunk,
                                    sm_tok,
                                    sm_slot,
                                    sm_chunk_live,
                                    BandFP32,
                                    Tickets,
                                    Shared,
                                    Out,
                                    OutHi,
                                    split_row,
                                    bx,
                                    gs,
                                    tk_base,
                                    is_last_sub,
                                    has_shared,
                                    tx,
                                )
                                if flip_phase_0:
                                    tile_phase_0 = tile_phase_0 ^ 1
                                if flip_phase_1:
                                    tile_phase_1 = tile_phase_1 ^ 1
                                T.sync_threads()
                T.sync_threads()

    if windowed:
        assert tail == 0, "windowed moe_w2_l2_ticket_2bit requires K % block_K == 0"

        @T.prim_func
        def w2_l2_ticket_2bit(
            A: T.Tensor((tiles * block_M, K), T.float8_e4m3fn),
            SFA: T.Tensor((tiles * block_M, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: T.Tensor((code_rows, slab_N // 2), T.uint16),
            SFB8: T.Tensor((code_rows, slab_N), T.uint8),
            Narrow: T.Tensor((num_experts,), T.uint16),
            SFBase: T.Tensor((num_experts, N), T.uint8),
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            NumTiles: T.Tensor((1,), T.int32),
            Shared: T.Tensor((sh_rows, N), T.bfloat16),
            BandFP32: T.Tensor((group_sb, M, 256), T.float32),
            Tickets: T.Tensor((group_sb, M), T.uint32),
            WorkCtrs: T.Tensor((macro_bands,), T.uint32),
            Out: T.Tensor((out_lo_rows, N), T.bfloat16),
            OutHi: T.Tensor((out_hi_rows, N), T.bfloat16),
            split_row: T.int32,
            has_shared: T.int32,
            WinTiles: T.Tensor((win_tiles,), T.int32),
            tok_lo: T.int32,
            tok_hi: T.int32,
        ):
            body_w2_ticket(
                A,
                SFA,
                B,
                None,
                SFB,
                SFB8,
                Narrow,
                SFBase,
                Order,
                TileExpert,
                NumTiles,
                Shared,
                BandFP32,
                Tickets,
                WorkCtrs,
                Out,
                OutHi,
                split_row,
                has_shared,
                WinTiles,
                tok_lo,
                tok_hi,
            )

    elif tail > 0:

        @T.prim_func
        def w2_l2_ticket_2bit(
            A: T.Tensor((tiles * block_M, K), T.float8_e4m3fn),
            SFA: T.Tensor((tiles * block_M, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB: T.Tensor((code_rows, slab_N // 2), T.uint16),
            SFB8: T.Tensor((code_rows, slab_N), T.uint8),
            Narrow: T.Tensor((num_experts,), T.uint16),
            SFBase: T.Tensor((num_experts, N), T.uint8),
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            NumTiles: T.Tensor((1,), T.int32),
            Shared: T.Tensor((sh_rows, N), T.bfloat16),
            BandFP32: T.Tensor((group_sb, M, 256), T.float32),
            Tickets: T.Tensor((group_sb, M), T.uint32),
            WorkCtrs: T.Tensor((macro_bands,), T.uint32),
            Out: T.Tensor((out_lo_rows, N), T.bfloat16),
            OutHi: T.Tensor((out_hi_rows, N), T.bfloat16),
            split_row: T.int32,
            has_shared: T.int32,
        ):
            body_w2_ticket(
                A,
                SFA,
                B,
                BT,
                SFB,
                SFB8,
                Narrow,
                SFBase,
                Order,
                TileExpert,
                NumTiles,
                Shared,
                BandFP32,
                Tickets,
                WorkCtrs,
                Out,
                OutHi,
                split_row,
                has_shared,
                TileExpert,
                0,
                0,
            )

    else:

        @T.prim_func
        def w2_l2_ticket_2bit(
            A: T.Tensor((tiles * block_M, K), T.float8_e4m3fn),
            SFA: T.Tensor((tiles * block_M, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: T.Tensor((code_rows, slab_N // 2), T.uint16),
            SFB8: T.Tensor((code_rows, slab_N), T.uint8),
            Narrow: T.Tensor((num_experts,), T.uint16),
            SFBase: T.Tensor((num_experts, N), T.uint8),
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            NumTiles: T.Tensor((1,), T.int32),
            Shared: T.Tensor((sh_rows, N), T.bfloat16),
            BandFP32: T.Tensor((group_sb, M, 256), T.float32),
            Tickets: T.Tensor((group_sb, M), T.uint32),
            WorkCtrs: T.Tensor((macro_bands,), T.uint32),
            Out: T.Tensor((out_lo_rows, N), T.bfloat16),
            OutHi: T.Tensor((out_hi_rows, N), T.bfloat16),
            split_row: T.int32,
            has_shared: T.int32,
        ):
            body_w2_ticket(
                A,
                SFA,
                B,
                None,
                SFB,
                SFB8,
                Narrow,
                SFBase,
                Order,
                TileExpert,
                NumTiles,
                Shared,
                BandFP32,
                Tickets,
                WorkCtrs,
                Out,
                OutHi,
                split_row,
                has_shared,
                TileExpert,
                0,
                0,
            )

    return w2_l2_ticket_2bit


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def grouped_fp8_fp4_gemm(
    num_experts: int,
    N: int,
    K: int,
    topk: int = 6,
    gather: bool = True,
    block_M: int = 32,
    block_N: int = 128,
    num_stages: int = 3,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
    coded_scales: bool = False,
    narrow_codes: bool = False,
    trigger_after_loop: bool = False,
    swizzle_panel: int = 0,
    eviction_policy: str | None = None,
    fuse_swiglu: bool = False,
    swiglu_limit: float | None = None,
    activation: str = "silu",
    situ_beta: float = 4.0,
    situ_linear_beta: float | None = None,
):
    """``C[r] = (A[row(r)] * SFA) @ (B[e] * SFB[e])^T``, ``e`` the expert of row ``r``.

    ``A``: ``[rows, K]`` E4M3 with packed UE8M0 words ``SFA[rows, ceil(K / 128)]``.
    The weights are E2M1 with ``SFB[experts, N, ceil(K / 128)]``, in the
    tile-major layout of ``tile_expert_weights``: ``B`` holds the 128-wide K
    tiles, each a contiguous ``[block_N, 128]`` slab, and when ``K % 128 == 64``
    ``BT`` holds each row block's 64-wide K tail as packed bytes.

    A ``num_stages``-deep pipeline loads the next K blocks while the current one
    multiplies: the 128-wide weight tiles by TMA, which unpacks E2M1 for the MMA;
    the tail by ``cp.async``, eight packed bytes into the start of each
    sixteen-byte group of the same unpacked layout; the gathered activation rows
    and the scale words by ``cp.async``. The tail block multiplies only its 64
    columns, so no operand or scale is padded (TP4's 576-wide expert rows are
    four tiles and a tail).

    With ``coded_scales`` the weights' scales come from ``pack_scale_codes`` in
    ``tile_codes`` layout: ``SFB`` holds each tile's ``block_N`` 4-bit-delta codes
    per K block contiguously (one 16-byte ``cp.async`` per 8 rows) and ``SFBase``
    each row's base exponent. Every thread expands its row's code into the scale
    word the MMA reads, after the stage lands; the words, and so every output bit,
    are the uncoded ones, from half the scale bytes.

    With ``trigger_after_loop`` the kernel begins with ``pdl.wait()`` and triggers its
    dependent's launch after its K loop (``pdl.trigger()``) instead of at its start, so
    the dependent launches near its end (see ``pdl``).

    With ``swizzle_panel > 0``, ``T.use_swizzle(panel_size=swizzle_panel)``
    rasterizes the ``(N / block_N, tiles)`` grid in panels of ``swizzle_panel``
    consecutive M-tiles, stepping M-tiles first within each column block ``bx``
    and reversing ``bx`` on odd panels, so consecutive M-tiles of the same
    expert can access each ``bx`` weight slab closer together. Cache benefit
    depends on occupancy and panel boundaries. Empty logical tiles still return
    early but can interleave with live CTAs inside a partial panel. When
    ``swizzle_panel <= 0`` and ``eviction_policy`` is ``None``, TMA weight loads
    default to ``"evict_first"`` so single-use streamed expert weights do not
    displace prefetched weights, gathered activations, or intermediate buffers
    in L2.
    """
    if eviction_policy is None and swizzle_panel <= 0:
        eviction_policy = "evict_first"
    block_K = FP4_TMA_K
    tail = K % block_K
    k_full = K // block_K
    assert tail in (0, 64) and k_full >= 1, "K must be a multiple of 64, at least 128"
    assert N % block_N == 0, "N must be a multiple of block_N"
    if fuse_swiglu:
        assert gather and block_N == 128
        assert coded_scales and narrow_codes
        assert threads % 64 == 0 and block_M % (threads // 64) == 0
    inter = N // 2
    hsf_width = 4 * scale_words(inter)
    k_blocks = k_full + (tail > 0)
    tokens, tiles = T.dynamic("tokens, tiles")
    a_rows = tokens if gather else tiles * block_M
    accum_dtype = T.float32
    sf_words = scale_words(K)
    row_segments = block_K // 16  # 16-byte cp.async copies of one A row
    a_segments = block_M * row_segments
    a_copies = tilelang.cdiv(a_segments, threads)
    sfa_copies = tilelang.cdiv(block_M, threads)
    sfb_copies = tilelang.cdiv(block_N, threads)
    tail_groups = tail // 16  # sixteen-element groups of one tail row
    bt_copies = tilelang.cdiv(block_N * tail_groups, threads)
    stages = num_stages
    assert stages >= 2
    n_blocks = N // block_N
    code_rows = (
        T.dynamic("code_rows") if narrow_codes else num_experts * n_blocks * k_blocks
    )
    b_shape = (num_experts * n_blocks * k_full, block_N, block_K)
    bt_shape = (num_experts * n_blocks, block_N, tail // 2)
    code_chunks = block_N * 2 // 16  # 16-byte copies of one stage's 4-bit codes
    # A narrow expert's code is one uint8 a row (four 2-bit deltas), half the bytes.
    code_chunks8 = block_N // 16
    assert not coded_scales or (block_N % 8 == 0 and code_chunks <= threads)
    assert not narrow_codes or (
        coded_scales and block_N % 16 == 0 and code_chunks8 <= threads
    )

    @T.macro
    def tma_weight_tile(B, B_shared, loaded, expert, bx, ko, s):
        """Issue one full-K TMA weight tile load into stage s."""
        tile = (expert * n_blocks + bx) * k_full + ko
        T.tma_copy(
            B[tile : tile + 1, 0:block_N, 0:block_K],
            B_shared[s : s + 1, :, :],
            barrier=loaded[s],
            eviction_policy=eviction_policy,
        )

    @T.macro
    def load_weight_tile(B, BT, SFB, B_shared, SFB_shared, loaded, expert, bx,
                         tx, ko, s, SFB8, SFC8, Narrow_flag=None, code_base=None,
                         max_ko=-1):  # fmt: skip
        """Stage s <- K block ko weight tile and expert scale words/codes."""
        always_full = (max_ko >= 0) and (max_ko < k_full)
        if always_full:
            tma_weight_tile(B, B_shared, loaded, expert, bx, ko, s)
        else:
            if ko < k_full:
                tma_weight_tile(B, B_shared, loaded, expert, bx, ko, s)
            # The tail exists at trace time (BT); its block is chosen on device.
            if BT is not None:  # noqa: SIM102
                if ko == k_full:
                    for c in T.unroll(bt_copies):
                        e = c * threads + tx
                        if e < block_N * tail_groups:
                            n = e // tail_groups
                            g = e % tail_groups
                            T.ptx_cp_async(
                                T.access_ptr(B_shared[s, n, g * 16], "w", 8),
                                T.access_ptr(
                                    BT[expert * n_blocks + bx, n, g * 8], "r", 8
                                ),
                                8,
                            )
        if coded_scales:
            # SFB_shared is this stage's 4-bit codes; the words are expanded later.
            # A narrow expert loads half as many bytes: one uint8 a row. The
            # expert is one per CTA, so the branch is uniform across the block.
            if narrow_codes:
                if Narrow_flag != 0:
                    if tx < code_chunks8:
                        T.ptx_cp_async(
                            T.access_ptr(SFC8[s, tx * 16], "w", 16),
                            T.access_ptr(SFB8[code_base + ko, tx * 16], "r", 16),
                            16,  # elements: sixteen 1-byte codes
                        )
                else:
                    if tx < code_chunks:
                        T.ptx_cp_async(
                            T.access_ptr(SFB_shared[s, tx * 8], "w", 8),
                            T.access_ptr(
                                SFB[
                                    code_base + 2 * ko + tx // code_chunks8,
                                    (tx % code_chunks8) * 8,
                                ],
                                "r",
                                8,
                            ),
                            8,  # elements: eight 2-byte codes, one 16-byte copy
                        )
            else:
                row = (expert * n_blocks + bx) * k_blocks + ko
                if tx < code_chunks:
                    T.ptx_cp_async(
                        T.access_ptr(SFB_shared[s, tx * 8], "w", 8),
                        T.access_ptr(SFB[row, tx * 8], "r", 8),
                        8,  # elements: eight 2-byte codes, one 16-byte copy
                    )
        else:
            for c in T.unroll(sfb_copies):
                j = c * threads + tx
                if j < block_N:
                    T.ptx_cp_async(
                        T.access_ptr(SFB_shared[s, j, 0], "w", 1),
                        T.access_ptr(SFB[expert, bx * block_N + j, ko], "r", 1),
                        1,
                    )

    @T.macro
    def load_act_tile(A, SFA, A_shared, SFA_shared, a_row, sfa_row, loaded,
                      tx, ko, s, max_ko=-1):  # fmt: skip
        """Stage s <- K block ko gathered activation rows/scales and commit barrier."""
        always_full = (max_ko >= 0) and (max_ko < k_full)
        # Padding rows (row -1) are zero-filled without reading memory; the
        # tail block copies only its own columns.
        columns = (
            row_segments
            if always_full
            else T.if_then_else(ko < k_full, row_segments, tail_groups)
        )
        for c in T.unroll(a_copies):
            e = c * threads + tx
            if e < a_segments and e % row_segments < columns:
                T.ptx_cp_async(
                    T.access_ptr(
                        A_shared[s, e // row_segments, e % row_segments * 16],
                        "w",
                        16,
                    ),
                    T.access_ptr(
                        A[T.max(a_row[c], 0), ko * block_K + e % row_segments * 16],
                        "r",
                        16,
                    ),
                    16,
                    a_row[c] >= 0,
                )
        # One scale word per row covers the block's four K32 atoms.
        for c in T.unroll(sfa_copies):
            i = c * threads + tx
            if i < block_M:
                T.ptx_cp_async(
                    T.access_ptr(SFA_shared[s, i, 0], "w", 1),
                    T.access_ptr(SFA[T.max(sfa_row[c], 0), ko], "r", 1),
                    1,
                    sfa_row[c] >= 0,
                )
        # The arrival waits for this thread's copies to land, so the wait on
        # loaded[s] publishes every thread's copies and codes across the CTA.
        cp_async_barrier_noinc(loaded[s])

    @T.macro
    def load_k_tile(A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared,
                    SFA_shared, SFB_shared, sf_dest, a_row, sfa_row, loaded,
                    expert, bx, tx, ko, s, Narrow_flag, code_base, max_ko):  # fmt: skip
        """Dispatch weight/activation/scale staging for full or narrow-code tiles."""
        if narrow_codes:
            load_weight_tile(
                B, BT, SFB, B_shared, sf_dest, loaded, expert, bx, tx, ko, s,
                SFB8, SFC8, Narrow_flag, code_base, max_ko,
            )
        else:
            load_weight_tile(
                B, BT, SFB, B_shared, sf_dest, loaded, expert, bx, tx, ko, s,
                SFB, SFB_shared, max_ko=max_ko,
            )
        load_act_tile(
            A, SFA, A_shared, SFA_shared, a_row, sfa_row, loaded, tx, ko, s, max_ko
        )

    @T.macro
    def expand_wide_sfb(SFC_shared, SFB_shared, base_word, s, j):
        """Expand four packed 4-bit scale deltas into one uint32 scale word."""
        code = T.cast(SFC_shared[s, j], T.uint32)
        SFB_shared[s, j, 0] = (
            (code & T.uint32(0xF))
            | ((code >> 4) & T.uint32(0xF)) << 8
            | ((code >> 8) & T.uint32(0xF)) << 16
            | ((code >> 12) & T.uint32(0xF)) << 24
        ) + base_word

    @T.macro
    def mma_full_k_tile(A_shared, B_shared, C_local, SFA_shared, SFB_shared, s):
        """Accumulate one full block_K tile from stage s into C_local."""
        T.mma_gemm_blockscaled(
            A_shared[s, :, :],
            B_shared[s, :, :],
            C_local,
            SFA_shared[s, :, :],
            SFB_shared[s, :, :],
            transpose_B=True,
            k_start=0,
            sf_a_granularity_k=SF_BLOCK,
            sf_b_granularity_k=SF_BLOCK,
        )

    @T.macro
    def k_step(A, SFA, B, BT, SFB, SFB8, SFC8, SFC_shared, A_shared, B_shared,
               SFA_shared, SFB_shared, sf_dest, base_words, a_row, sfa_row,
               loaded, expert, bx, tx, C_local, Narrow_flag, code_base,
               ko, s, phase, nxt_s, do_load, max_ko):  # fmt: skip
        """Execute one K-loop pipeline step with compile-time stage and phase."""
        # The stage loaded next was last read by iteration ko - 1.
        T.sync_threads()
        nxt = ko + stages - 1
        max_nxt = max_ko + stages - 1
        if do_load:
            if max_nxt < k_blocks:
                load_k_tile(
                    A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared,
                    SFA_shared, SFB_shared, sf_dest, a_row, sfa_row, loaded,
                    expert, bx, tx, nxt, nxt_s, Narrow_flag, code_base, max_nxt,
                )
            else:
                if nxt < k_blocks:
                    load_k_tile(
                        A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared,
                        SFA_shared, SFB_shared, sf_dest, a_row, sfa_row,
                        loaded, expert, bx, tx, nxt, nxt_s, Narrow_flag,
                        code_base, max_nxt,
                    )
        T.barrier_wait(loaded[s], phase)
        if coded_scales:
            # Every thread expands its own rows: the stage's barrier waited for
            # every thread's copies. A narrow expert's row is one byte of four
            # 2-bit deltas; the expert is one per CTA, so the branch is uniform.
            for c in T.unroll(sfb_copies):
                j = c * threads + tx
                if j < block_N:
                    if narrow_codes:
                        if Narrow_flag != 0:
                            code8 = T.cast(SFC8[s, j], T.uint32)
                            SFB_shared[s, j, 0] = (
                                (code8 & T.uint32(0x3))
                                | ((code8 >> 2) & T.uint32(0x3)) << 8
                                | ((code8 >> 4) & T.uint32(0x3)) << 16
                                | ((code8 >> 6) & T.uint32(0x3)) << 24
                            ) + base_words[c]
                        else:
                            expand_wide_sfb(
                                SFC_shared, SFB_shared, base_words[c], s, j
                            )
                    else:
                        expand_wide_sfb(
                            SFC_shared, SFB_shared, base_words[c], s, j
                        )
            if block_M == 16 and sfb_copies == 1:
                T.sync_warp()
            else:
                T.sync_threads()
        if max_ko < k_full:
            mma_full_k_tile(
                A_shared, B_shared, C_local, SFA_shared, SFB_shared, s
            )
        else:
            if ko < k_full:
                mma_full_k_tile(
                    A_shared, B_shared, C_local, SFA_shared, SFB_shared, s
                )
            if BT is not None:  # noqa: SIM102
                if ko == k_full:
                    T.mma_gemm_blockscaled(
                        A_shared[s, :, 0:tail],
                        B_shared[s, :, 0:tail],
                        C_local,
                        SFA_shared[s, :, :],
                        SFB_shared[s, :, :],
                        transpose_B=True,
                        k_start=0,
                        sf_a_granularity_k=SF_BLOCK,
                        sf_b_granularity_k=SF_BLOCK,
                    )

    @T.macro
    def body(
        A,
        SFA,
        B,
        BT,
        SFB,
        SFBase,
        Order,
        TileExpert,
        C,
        SFB8=None,
        Narrow=None,
        C_sf=None,
        Weights=None,
    ):
        with T.Kernel(T.ceildiv(N, block_N), tiles, threads=threads) as (bx, t):
            if fuse_swiglu:
                T.import_source(_FUSED_SWIGLU_EPILOGUE_HEADER)
            if swizzle_panel > 0:
                T.use_swizzle(panel_size=swizzle_panel)
            if gather:
                if trigger_after_loop:
                    pdl.wait()
                else:
                    pdl.chain()
            A_shared = T.alloc_shared((stages, block_M, block_K), T.float8_e4m3fn)
            B_shared = T.alloc_shared(
                (stages, block_N, block_K), T.float4_e2m1_unpacked
            )
            C_shared = (
                T.alloc_shared((block_M, block_N), T.bfloat16) if fuse_swiglu else None
            )
            SFA_shared = T.alloc_shared((stages, block_M, 1), T.uint32)
            SFB_shared = T.alloc_shared((stages, block_N, 1), T.uint32)
            # The coded path's codes and per-row base words; the uncoded path
            # allocates neither.
            SFC_shared = (
                T.alloc_shared((stages, block_N), T.uint16) if coded_scales else None
            )
            # One uint8 a row for a narrow expert's 2-bit codes. Unused when
            # narrow_codes is off, so that kernel does not allocate it.
            SFC8 = (
                T.alloc_shared((stages, block_N), T.uint8) if narrow_codes else None
            )
            base_words = (
                T.alloc_local((sfb_copies,), T.uint32) if coded_scales else None
            )
            code_base = T.alloc_var(T.int32) if narrow_codes else None
            Narrow_flag = T.alloc_var(T.int32) if narrow_codes else None
            rows_shared = T.alloc_shared((block_M,), T.int32)
            a_row = T.alloc_local((a_copies,), T.int32)
            sfa_row = T.alloc_local((sfa_copies,), T.int32)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            tx = T.get_thread_binding()

            route_reg = T.alloc_var(T.int32)
            expert = TileExpert[t]
            if expert < 0:
                T.thread_return()
            if not gather:
                if tx < block_M:
                    route_reg = Order[t * block_M + tx]
                    rows_shared[tx] = T.if_then_else(
                        route_reg >= 0, t * block_M + tx, -1
                    )
                if coded_scales:
                    for c in T.unroll(sfb_copies):
                        j = c * threads + tx
                        if j < block_N:
                            base_words[c] = T.cast(
                                SFBase[expert, bx * block_N + j], T.uint32
                            ) * T.uint32(0x01010101)
                    if narrow_codes:
                        code_base = T.cast(Narrow[expert], T.int32)
                        Narrow_flag = code_base & 1
                        code_base = (
                            (code_base >> 1) * n_blocks
                            + bx * (2 - Narrow_flag)
                        ) * k_blocks
            else:
                for i in T.Parallel(block_M):
                    route = Order[t * block_M + i]
                    rows_shared[i] = T.if_then_else(
                        route >= 0, route // topk if gather else t * block_M + i, -1
                    )
                if coded_scales:
                    for c in T.unroll(sfb_copies):
                        j = c * threads + tx
                        if j < block_N:
                            base_words[c] = T.cast(
                                SFBase[expert, bx * block_N + j], T.uint32
                            ) * T.uint32(0x01010101)
                    if narrow_codes:
                        code_base = T.cast(Narrow[expert], T.int32)
                        Narrow_flag = code_base & 1
                        code_base = (
                            (code_base >> 1) * n_blocks
                            + bx * (2 - Narrow_flag)
                        ) * k_blocks
            # Allocating the stage barriers after the TileExpert early return
            # keeps empty CTAs free of barrier initialization and synchronization,
            # while the barrier-init sync publishes rows_shared in one barrier.
            with T.sblock("gemm"):
                loaded = T.alloc_barrier([threads] * stages)
                sf_dest = SFC_shared if coded_scales else SFB_shared

                T.clear(C_local)
                if not gather:
                    # Down weights and scale codes depend only on metadata loaded above,
                    # so stage their first K block before stalling on SwiGLU's PDL signal.
                    for p in T.unroll(stages - 1):
                        if p < k_blocks:
                            if narrow_codes:
                                load_weight_tile(
                                    B, BT, SFB, B_shared, sf_dest, loaded, expert,
                                    bx, tx, p, p, SFB8, SFC8, Narrow_flag,
                                    code_base, p,
                                )
                            else:
                                load_weight_tile(
                                    B, BT, SFB, B_shared, sf_dest, loaded, expert,
                                    bx, tx, p, p, SFB, SFB_shared, max_ko=p,
                                )
                    if trigger_after_loop:
                        pdl.wait()
                    else:
                        pdl.chain()
                    for c in T.unroll(a_copies):
                        a_row[c] = rows_shared[
                            T.min((c * threads + tx) // row_segments, block_M - 1)
                        ]
                    for c in T.unroll(sfa_copies):
                        sfa_row[c] = rows_shared[T.min(c * threads + tx, block_M - 1)]
                    for p in T.unroll(stages - 1):
                        if p < k_blocks:
                            load_act_tile(
                                A, SFA, A_shared, SFA_shared, a_row, sfa_row,
                                loaded, tx, p, p, p,
                            )
                else:
                    for c in T.unroll(a_copies):
                        a_row[c] = rows_shared[
                            T.min((c * threads + tx) // row_segments, block_M - 1)
                        ]
                    for c in T.unroll(sfa_copies):
                        sfa_row[c] = rows_shared[T.min(c * threads + tx, block_M - 1)]
                    for p in T.unroll(stages - 1):
                        if p < k_blocks:
                            load_k_tile(
                                A, SFA, B, BT, SFB, SFB8, SFC8, A_shared, B_shared,
                                SFA_shared, SFB_shared, sf_dest, a_row, sfa_row,
                                loaded, expert, bx, tx, p, p, Narrow_flag,
                                code_base, p,
                            )

                # Unroll by 2 * stages so stage indices and barrier parity phases
                # fold at compile time in both the serial body and tail.
                period = 2 * stages
                full_groups = k_blocks // period
                rem = k_blocks % period
                if full_groups > 0:
                    for ko_outer in T.serial(full_groups):
                        for ko_inner in T.unroll(period):
                            ko = ko_outer * period + ko_inner
                            max_ko = (full_groups - 1) * period + ko_inner
                            k_step(
                                A, SFA, B, BT, SFB, SFB8, SFC8, SFC_shared,
                                A_shared, B_shared, SFA_shared, SFB_shared,
                                sf_dest, base_words, a_row, sfa_row, loaded,
                                expert, bx, tx, C_local, Narrow_flag, code_base,
                                ko, ko_inner % stages, ko_inner // stages,
                                (ko_inner + stages - 1) % stages, True, max_ko,
                            )
                for ko_inner in T.unroll(rem):
                    ko = full_groups * period + ko_inner
                    k_step(
                        A, SFA, B, BT, SFB, SFB8, SFC8, SFC_shared, A_shared,
                        B_shared, SFA_shared, SFB_shared, sf_dest, base_words,
                        a_row, sfa_row, loaded, expert, bx, tx, C_local,
                        Narrow_flag, code_base, ko, ko % stages,
                        (ko // stages) % 2, (ko + stages - 1) % stages,
                        ko + stages - 1 < k_blocks, ko,
                    )
                if trigger_after_loop:
                    pdl.trigger()
                if fuse_swiglu:
                    T.sync_threads()
                    for i, j in T.Parallel(block_M, block_N):
                        if rows_shared[i] >= 0:
                            C_shared[i, j] = T.cast(C_local[i, j], T.bfloat16)
                    T.sync_threads()
                    row_step = threads // 64
                    if activation == "situ":
                        has_lin = (
                            "true"
                            if (situ_linear_beta is not None and situ_linear_beta > 0.0)
                            else "false"
                        )
                        beta_arg = T.float32(situ_beta)
                        lin_arg = T.float32(
                            situ_linear_beta
                            if (situ_linear_beta is not None and situ_linear_beta > 0.0)
                            else 1.0
                        )
                        T.call_extern(
                            "handle",
                            f"__tl_fused_situ_epilogue<{block_M}, {row_step}, {has_lin}>",
                            T.address_of(C_shared[0, 0]),
                            T.address_of(rows_shared[0]),
                            T.address_of(Weights[0]),
                            T.address_of(C[0, 0]),
                            T.address_of(C_sf[0, 0]),
                            t,
                            bx,
                            inter,
                            hsf_width,
                            beta_arg,
                            lin_arg,
                        )
                    else:
                        has_limit = "true" if swiglu_limit is not None else "false"
                        limit_arg = T.float32(
                            swiglu_limit if swiglu_limit is not None else 0.0
                        )
                        T.call_extern(
                            "handle",
                            f"__tl_fused_swiglu_epilogue<{block_M}, {row_step}, {has_limit}>",
                            T.address_of(C_shared[0, 0]),
                            T.address_of(rows_shared[0]),
                            T.address_of(Weights[0]),
                            T.address_of(C[0, 0]),
                            T.address_of(C_sf[0, 0]),
                            t,
                            bx,
                            inter,
                            hsf_width,
                            limit_arg,
                        )
                else:
                    # Only real rows are stored; padding rows of the layout stay untouched.
                    for i, j in T.Parallel(block_M, block_N):
                        if rows_shared[i] >= 0:
                            C[t * block_M + i, bx * block_N + j] = C_local[i, j]


    sfb_spec = (
        T.Tensor((code_rows, block_N // 2), T.uint16)
        if narrow_codes
        else T.Tensor((num_experts * n_blocks * k_blocks, block_N), T.uint16)
        if coded_scales
        else T.Tensor((num_experts, N, sf_words), T.uint32)
    )
    base_spec = T.Tensor((num_experts, N), T.uint8)
    # SFB's bytes (``overlay_byte_codes``): a narrow expert takes one [k_blocks,
    # block_N]-byte unit a tile; a wide expert takes two.
    sfb8_spec = T.Tensor((code_rows, block_N), T.uint8)
    narrow_spec = T.Tensor((num_experts,), T.uint16)

    if fuse_swiglu and tail:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB: sfb_spec,
            SFB8: sfb8_spec,
            Narrow: narrow_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            Weights: T.Tensor((tiles * block_M,), T.float32),
            C: T.Tensor((tiles * block_M, inter), T.float8_e4m3fn),
            C_sf: T.Tensor((tiles * block_M, hsf_width), T.uint8),
        ):
            body(
                A,
                SFA,
                B,
                BT,
                SFB,
                SFBase,
                Order,
                TileExpert,
                C,
                SFB8,
                Narrow,
                C_sf,
                Weights,
            )

    elif fuse_swiglu:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: sfb_spec,
            SFB8: sfb8_spec,
            Narrow: narrow_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            Weights: T.Tensor((tiles * block_M,), T.float32),
            C: T.Tensor((tiles * block_M, inter), T.float8_e4m3fn),
            C_sf: T.Tensor((tiles * block_M, hsf_width), T.uint8),
        ):
            body(
                A,
                SFA,
                B,
                None,
                SFB,
                SFBase,
                Order,
                TileExpert,
                C,
                SFB8,
                Narrow,
                C_sf,
                Weights,
            )

    elif tail and coded_scales and narrow_codes:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB: sfb_spec,
            SFB8: sfb8_spec,
            Narrow: narrow_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((tiles * block_M, N), out_dtype),
        ):
            body(A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C, SFB8, Narrow)

    elif tail and coded_scales:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB: sfb_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((tiles * block_M, N), out_dtype),
        ):
            body(A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C)

    elif coded_scales and narrow_codes:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: sfb_spec,
            SFB8: sfb8_spec,
            Narrow: narrow_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((tiles * block_M, N), out_dtype),
        ):
            body(A, SFA, B, None, SFB, SFBase, Order, TileExpert, C, SFB8, Narrow)

    elif coded_scales:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: sfb_spec,
            SFBase: base_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((tiles * block_M, N), out_dtype),
        ):
            body(A, SFA, B, None, SFB, SFBase, Order, TileExpert, C)

    elif tail:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            BT: T.Tensor(bt_shape, T.uint8),
            SFB: sfb_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((tiles * block_M, N), out_dtype),
        ):
            body(A, SFA, B, BT, SFB, None, Order, TileExpert, C)

    else:

        @T.prim_func
        def moe_grouped_fp8_fp4_gemm(
            A: T.Tensor((a_rows, K), T.float8_e4m3fn),
            SFA: T.Tensor((a_rows, sf_words), T.uint32),
            B: T.Tensor(b_shape, T.float4_e2m1fn),
            SFB: sfb_spec,
            Order: T.Tensor((tiles * block_M,), T.int32),
            TileExpert: T.Tensor((tiles,), T.int32),
            C: T.Tensor((tiles * block_M, N), out_dtype),
        ):
            body(A, SFA, B, None, SFB, None, Order, TileExpert, C)

    return moe_grouped_fp8_fp4_gemm


def _interleave_gate_up_slabs(tensor: torch.Tensor, slab: int = 64) -> torch.Tensor:
    """Interleave ``[E, 2 * I, ...]`` gate and up rows in ``slab``-row pairs.

    Every ``2 * slab`` (``block_N = 128``) row block holds ``slab`` gate rows
    followed by the matching ``slab`` up rows, so one prefill ``gate_up``
    column tile computes both halves needed by SwiGLU.
    """
    experts, two_inter = tensor.shape[:2]
    inter = two_inter // 2
    rest = tensor.shape[2:]
    return (
        tensor.view(experts, 2, inter // slab, slab, *rest)
        .transpose(1, 2)
        .contiguous()
        .view(experts, two_inter, *rest)
    )


def tile_expert_weights(b_packed, block_N, *, interleave_gate_up: bool = False):
    """Tile-major copy of ``[E, N, K / 2]`` packed E2M1 expert weights.

    Returns ``(tiles, tails)``. Tile ``(e, n, k)`` (``block_N`` rows by 128
    columns) becomes one contiguous ``[block_N, 64]``-byte slab of ``tiles``,
    at index ``(e * N / block_N + n) * (K // 128) + k``. When ``K % 128 == 64``,
    ``tails[e * N / block_N + n]`` holds that row block's last 64 columns as
    ``[block_N, 32]`` bytes; otherwise ``tails`` is None.

    When ``interleave_gate_up`` is True, fuses ``_interleave_gate_up_slabs``
    (each ``block_N`` row tile holds ``block_N // 2`` gate rows followed by the
    matching ``block_N // 2`` up rows) into the tile permutation with zero
    intermediate allocation.
    """
    E, N, half_k = b_packed.shape
    k_full, tail = divmod(2 * half_k, FP4_TMA_K)
    slab_bytes = FP4_TMA_K // 2
    if interleave_gate_up and block_N % 2 == 0 and N % block_N == 0:
        slab = block_N // 2
        n_blocks = N // block_N
        b = b_packed.view(E, 2, n_blocks, slab, half_k)
        full = b[..., : k_full * FP4_TMA_K // 2]
        if slab_bytes % 8 == 0 and full.is_contiguous():
            tiles = (
                full.view(torch.int64)
                .reshape(E, 2, n_blocks, slab, k_full, slab_bytes // 8)
                .permute(0, 2, 4, 1, 3, 5)
                .contiguous()
                .view(b_packed.dtype)
                .reshape(-1, block_N, slab_bytes)
            )
        else:
            tiles = (
                full.reshape(E, 2, n_blocks, slab, k_full, slab_bytes)
                .permute(0, 2, 4, 1, 3, 5)
                .contiguous()
                .reshape(-1, block_N, slab_bytes)
            )
        if not tail:
            return tiles, None
        tails = (
            b[..., k_full * FP4_TMA_K // 2 :]
            .permute(0, 2, 1, 3, 4)
            .contiguous()
            .reshape(-1, block_N, tail // 2)
        )
        return tiles, tails.view(torch.uint8)
    b = b_packed.view(E, N // block_N, block_N, half_k)
    full = b[..., : k_full * FP4_TMA_K // 2]
    if slab_bytes % 8 == 0 and full.is_contiguous():
        tiles = (
            full.view(torch.int64)
            .reshape(E, N // block_N, block_N, k_full, slab_bytes // 8)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(b_packed.dtype)
            .reshape(-1, block_N, slab_bytes)
        )
    else:
        tiles = (
            full.reshape(E, N // block_N, block_N, k_full, slab_bytes)
            .permute(0, 1, 3, 2, 4)
            .reshape(-1, block_N, slab_bytes)
            .contiguous()
        )
    if not tail:
        return tiles, None
    tails = b[..., k_full * FP4_TMA_K // 2 :].reshape(-1, block_N, tail // 2)
    return tiles, tails.contiguous().view(torch.uint8)


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
)
def moe_swiglu_cast(
    intermediate,
    block_M,
    limit,
    rows_per_cta=None,
    slab_interleaved: bool = False,
    activation: str = "silu",
    situ_beta: float = 4.0,
    situ_linear_beta: float | None = None,
):
    """The routed experts' SwiGLU, route weight and MXFP8 cast over the live tiles.

    ``H[L, 2I]`` (the gate/up GEMM's BF16 output, gate columns first) becomes
    ``Out[L, I]`` E4M3 with ``OutSF[L, *]`` UE8M0 bytes, one per 32 columns, for
    every layout row with ``Order[row] >= 0``; padding rows are not written, as the
    down GEMM's padding outputs are never read. A CTA takes ``rows_per_cta`` rows of
    one tile, loading all of them before computing any, and the CTAs of tiles past
    ``num_tiles`` (``TileExpert < 0``) stop there, so a decode step pays for its
    live rows only.

    The arithmetic follows DeepSeek's reference ``Expert.forward`` (as
    ``activation.swiglu_clamp_cast_kernel`` does for the shared expert): gate and up
    projections are widened to FP32, clamped at ``limit`` by compare and select (so a
    NaN passes as through ``torch.clamp``), multiplied as
    ``(gate / (1 + exp(-gate))) * up * weight`` in FP32, rounded to ``bfloat16``
    (``self.w2(x.to(dtype))``), and then cast to MXFP8 with ``get_sf_and_inv`` over
    each 32-column block.
    """
    from vllm.models.deepseek_v4_1.tilelang.quant_common import (
        get_best_vectorize_size,
        get_cast_output_config,
        get_sf_and_inv,
    )

    in_dtype = T.bfloat16
    out_config = get_cast_output_config("e4m3", (1, SF_BLOCK), False, True, True)
    warp = 32
    vec = max(
        math.gcd(intermediate, get_best_vectorize_size(in_dtype) * warp) // warp, 1
    )
    chunk = warp * vec
    assert intermediate % chunk == 0, "a warp's columns must tile the row"
    assert SF_BLOCK % vec == 0, "a scale block spans whole thread vectors"
    if slab_interleaved:
        assert intermediate % 64 == 0, "interleaved gate/up slabs require 64-col width"
    warps = intermediate // chunk  # one row's warps
    if rows_per_cta is None:
        # Fewer warps a row (TP3's 768 columns: 3) want fewer rows a CTA in flight
        # (GB10 bench, experiments/2026-10-18-r6w-swiglu).
        rows_per_cta = 4 if warps >= 4 else 2
    assert block_M % rows_per_cta == 0
    threads = warp * warps
    reduce_rounds = (SF_BLOCK // vec).bit_length() - 1
    sf_lanes = SF_BLOCK // vec
    sf_width = 4 * scale_words(intermediate)
    tiles = T.dynamic("tiles")
    rows = tiles * block_M
    inv_situ_beta = 1.0 / situ_beta
    inv_situ_linear_beta = (
        1.0 / situ_linear_beta
        if (situ_linear_beta is not None and situ_linear_beta > 0.0)
        else 1.0
    )

    @T.macro
    def compute_row(
        r,
        base,
        col,
        tid,
        weights,
        xl,
        xr,
        xl_f,
        xr_f,
        x_bf16,
        x,
        stored,
        amax,
        Out,
        OutSF,
    ):
        row = base + r
        weight = T.alloc_var(T.float32, init=weights[r])
        for j in T.vectorized(vec):
            xl_f[j] = T.float32(xl[r, j])
            xr_f[j] = T.float32(xr[r, j])
        for j in T.unroll(vec):
            val_l = T.alloc_var(T.float32, init=xl_f[j])
            val_r = T.alloc_var(T.float32, init=xr_f[j])
            if activation == "situ":
                gate = T.alloc_var(
                    T.float32,
                    init=situ_beta * T.tanh(val_l * inv_situ_beta) / (1.0 + T.exp(-val_l)),
                )
                up = (
                    T.alloc_var(
                        T.float32, init=situ_linear_beta * T.tanh(val_r * inv_situ_linear_beta)
                    )
                    if (situ_linear_beta is not None and situ_linear_beta > 0.0)
                    else val_r
                )
                val = T.alloc_var(T.float32, init=gate * up * weight)
            else:
                if limit is not None:
                    val_l = T.Select(val_l > limit, limit, val_l)
                    val_r = T.Select(val_r > limit, limit, val_r)
                    val_r = T.Select(val_r < -limit, -limit, val_r)
                val = T.alloc_var(
                    T.float32,
                    init=(val_l / (1.0 + T.exp(-val_l))) * val_r * weight,
                )
            x_bf16[j] = T.cast(val, in_dtype)
            x[j] = T.cast(x_bf16[j], T.float32)
        for j in T.vectorized(2):
            amax[j] = 0
        for j in T.unroll(vec):
            amax[j % 2] = T.max(amax[j % 2], T.abs(x[j]))
        amax[0] = T.max(amax[0], amax[1])
        for j in T.unroll(reduce_rounds):
            amax[0] = T.max(amax[0], T.shfl_xor(amax[0], 1 << j))
        sf, sf_inv = get_sf_and_inv(amax[0], out_config)
        if (tid % warp) % sf_lanes == 0:
            OutSF[row, col // SF_BLOCK] = sf
        for j in T.vectorized(vec):
            x[j] *= sf_inv
        for j in T.vectorized(vec):
            stored[j] = T.cast(x[j], T.float8_e4m3fn)
        for j in T.vectorized(vec):
            Out[row, col + j] = stored[j]

    @T.prim_func
    def moe_swiglu_cast_kernel(
        H: T.Tensor((rows, 2 * intermediate), in_dtype),
        Out: T.Tensor((rows, intermediate), T.float8_e4m3fn),
        OutSF: T.Tensor((rows, sf_width), T.uint8),
        Order: T.Tensor((rows,), T.int32),
        Weights: T.Tensor((rows,), T.float32),
        TileExpert: T.Tensor((tiles,), T.int32),
    ):
        with T.Kernel(block_M // rows_per_cta, tiles, threads=threads) as (slab, t):
            tid = T.get_thread_binding()
            col = (tid // warp) * chunk + (tid % warp) * vec
            slab_col = (col // 64) * 128 + (col % 64) if slab_interleaved else col
            up_col = slab_col + 64 if slab_interleaved else intermediate + col
            orders = T.alloc_local((rows_per_cta,), T.int32)
            weights = T.alloc_local((rows_per_cta,), T.float32)
            xl = T.alloc_local((rows_per_cta, vec), in_dtype)
            xr = T.alloc_local((rows_per_cta, vec), in_dtype)
            xl_f = T.alloc_local((vec,), T.float32)
            xr_f = T.alloc_local((vec,), T.float32)
            x_bf16 = T.alloc_local((vec,), in_dtype)
            x = T.alloc_local((vec,), T.float32)
            stored = T.alloc_local((vec,), T.float8_e4m3fn)
            amax = T.alloc_local((2,), T.float32)
            base = t * block_M + slab * rows_per_cta
            expert = TileExpert[t]
            # Routes within each tile are packed contiguously from row 0, so a negative
            # order at row 0 (or row 1) implies all remaining rows in the slab are padding.
            if expert >= 0:
                orders[0] = Order[base]
                if orders[0] >= 0:
                    weights[0] = Weights[base]
                    if rows_per_cta > 1:
                        orders[1] = Order[base + 1]
                        if orders[1] >= 0:
                            weights[1] = Weights[base + 1]
                            for r in T.unroll(rows_per_cta - 2):
                                orders[r + 2] = Order[base + r + 2]
                                if orders[r + 2] >= 0:
                                    weights[r + 2] = Weights[base + r + 2]
            pdl.chain()
            if expert >= 0 and orders[0] >= 0:
                for j in T.vectorized(vec):
                    xl[0, j] = H[base, slab_col + j]
                for j in T.vectorized(vec):
                    xr[0, j] = H[base, up_col + j]
                if rows_per_cta > 1 and orders[1] >= 0:
                    for j in T.vectorized(vec):
                        xl[1, j] = H[base + 1, slab_col + j]
                    for j in T.vectorized(vec):
                        xr[1, j] = H[base + 1, up_col + j]
                    for r in T.unroll(rows_per_cta - 2):
                        if orders[r + 2] >= 0:
                            for j in T.vectorized(vec):
                                xl[r + 2, j] = H[base + r + 2, slab_col + j]
                            for j in T.vectorized(vec):
                                xr[r + 2, j] = H[base + r + 2, up_col + j]
                compute_row(
                    0,
                    base,
                    col,
                    tid,
                    weights,
                    xl,
                    xr,
                    xl_f,
                    xr_f,
                    x_bf16,
                    x,
                    stored,
                    amax,
                    Out,
                    OutSF,
                )
                if rows_per_cta > 1 and orders[1] >= 0:
                    compute_row(
                        1,
                        base,
                        col,
                        tid,
                        weights,
                        xl,
                        xr,
                        xl_f,
                        xr_f,
                        x_bf16,
                        x,
                        stored,
                        amax,
                        Out,
                        OutSF,
                    )
                    for r in T.unroll(rows_per_cta - 2):
                        if orders[r + 2] >= 0:
                            compute_row(
                                r + 2,
                                base,
                                col,
                                tid,
                                weights,
                                xl,
                                xr,
                                xl_f,
                                xr_f,
                                x_bf16,
                                x,
                                stored,
                                amax,
                                Out,
                                OutSF,
                            )

    return moe_swiglu_cast_kernel


def tile_codes(codes: torch.Tensor, block_N: int) -> torch.Tensor:
    """``pack_scale_codes``' ``[E, N, words]`` codes in the coded GEMM's layout:
    ``[E * N / block_N * words, block_N]``, each tile's codes for one K block
    contiguous, so a stage loads them in 16-byte copies."""
    E, N, words = codes.shape
    return (
        codes.view(torch.int16)
        .view(E, N // block_N, block_N, words)
        .permute(0, 1, 3, 2)
        .reshape(-1, block_N)
        .contiguous()
        .view(torch.uint16)
    )


def _spans(specs):
    """Byte offset and size of each spec laid out back to back, 256-byte aligned."""
    spans, offset = [], 0
    for shape, dtype in specs:
        nbytes = dtype.itemsize
        for dim in shape:
            nbytes *= dim
        spans.append((offset, nbytes))
        offset += (nbytes + 255) // 256 * 256
    return spans, offset


def carve(scratch, specs):
    """Views of ``specs`` in ``scratch``, laid out as ``workspace_bytes``."""
    spans, _ = _spans(specs)
    return [
        scratch[offset : offset + nbytes].view(dtype).view(shape)
        for (offset, nbytes), (shape, dtype) in zip(spans, specs)
    ]


def workspace_bytes(specs) -> int:
    return _spans(specs)[1]


_L2_TICKET_STREAM_BUFFERS: dict[
    tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


class MoeExpertsV41Plan:
    """Routed MXFP4 experts, MXFP8 activations: dispatch, two grouped GEMMs, combine.

    Expert weights come from ``prepare_weights``: ``w13`` (``[E, 2I, H / 2]``
    packed E2M1, gate rows first) and ``w2`` (``[E, H, I / 2]``), each with
    its UE8M0 bytes, become tile-major. The tokens arrive cast to MXFP8 by the
    kernel that produced them (``linear.MXFP8Rows``: the mHC entry). The fused
    SwiGLU (``moe_swiglu_cast``: DeepSeek's clamp, route weight before the down
    projection, MXFP8 cast) runs between the GEMMs. The plan holds no buffers;
    ``workspace_specs(rows)`` lists one call's scratch. Its owner calls
    ``declare_kernels()`` when preparing kernels; ``run`` launches the kernels it
    binds.

    Each grouped-GEMM tile holds ``block_M`` routes of one expert and reads that
    expert's weight slab again, so a call's tile height is chosen by its rows
    (``tile_height``): decode steps and short prefills keep ``decode_block_M``
    (16 rows, one SM120 MMA atom tall), where nearly every active expert has at
    most 16 routes and wider tiles only pad empty rows; medium prefills, once the
    average expert fills a ``decode_block_M`` tile, step up to ``block_M`` (32);
    and long prefills, where the average expert has at least one full ``block_M``
    tile, use ``prefill_block_M`` (64) rows a tile and read the weights half as
    often a route (GB10, one layer's experts at TP3's 768 columns a rank: 11%
    faster at 8,192 tokens, 19% at 16,384; spark-ds41f
    experiments/2026-10-26-tp3-budget-memory). A row's sum over K runs in the same
    order at every height, so its output has the same bits.
    """

    def __init__(
        self,
        num_experts,
        topk,
        hidden,
        intermediate,
        *,
        swiglu_limit=None,
        decode_block_M=16,
        block_M=32,
        prefill_block_M=96,
        prefill_swizzle_panel=8,
        prefill_gate_up_threads=256,
        block_N=128,
        num_stages=3,
        down_num_stages=3,
        decode_num_stages: int | None = None,
        decode_down_num_stages: int | None = None,
        fuse_decode_swiglu: bool = False,
        out_dtype=torch.bfloat16,
        idx_dtypes=(torch.int32, torch.int64),
        max_rows: int | None = None,
        num_slots: int | None = None,
        narrow_codes: bool | None = None,
        slot_map: bool | None = None,
        activation: str = "silu",
        situ_beta: float = 4.0,
        situ_linear_beta: float | None = None,
        use_packed_fp4_prefill: bool | None = None,
        use_l2_ticket_w2: bool | None = None,
    ):
        if activation not in ("silu", "situ"):
            raise ValueError(f"Unsupported activation {activation!r}")
        self.activation = activation
        self.situ_beta = float(situ_beta)
        self.situ_linear_beta = (
            None if situ_linear_beta is None else float(situ_linear_beta)
        )
        self.num_experts, self.topk, self.hidden, self.intermediate = (
            num_experts,
            topk,
            hidden,
            intermediate,
        )
        self.num_slots = num_experts if num_slots is None else num_slots
        if self.num_slots <= 0 or self.num_slots > num_experts:
            raise ValueError(
                f"num_slots ({self.num_slots}) must be in 1..{num_experts}"
            )
        self.slot_map = (
            (self.num_slots < num_experts) if slot_map is None else bool(slot_map)
        )
        self.narrow_codes = (
            (not self.slot_map) if narrow_codes is None else bool(narrow_codes)
        )
        (
            self.decode_block_M,
            self.block_M,
            self.prefill_block_M,
            self.block_N,
        ) = (
            decode_block_M,
            block_M,
            prefill_block_M,
            block_N,
        )
        self.prefill_swizzle_panel = prefill_swizzle_panel
        self.prefill_gate_up_threads = prefill_gate_up_threads
        self.num_stages = num_stages
        self.down_num_stages = down_num_stages
        self.decode_num_stages = (
            num_stages if decode_num_stages is None else decode_num_stages
        )
        self.decode_down_num_stages = (
            down_num_stages
            if decode_down_num_stages is None
            else decode_down_num_stages
        )
        self.fuse_decode_swiglu = bool(fuse_decode_swiglu)
        self.swiglu_limit = swiglu_limit
        # Routers emit int32 or int64 expert ids. The combine writes ``out_dtype``.
        self.out_dtype = out_dtype
        self.idx_dtypes = tuple(idx_dtypes)
        self.max_rows = max_rows
        if use_packed_fp4_prefill is None:
            use_packed_fp4_prefill = (
                os.environ.get("SPARK_ERNIE_PACKED_FP4_MOE", "1") != "0"
            )
        if use_l2_ticket_w2 is None:
            use_l2_ticket_w2 = (
                os.environ.get("SPARK_ERNIE_MOE_L2_TICKET", "1") != "0"
            )
        two_inter = 2 * intermediate
        self._ws_gate_up_block_N = (
            256
            if two_inter % 256 == 0
            else (128 if two_inter % 128 == 0 else 0)
        )
        self._has_packed_fp4_prefill = bool(
            use_packed_fp4_prefill
            and self.narrow_codes
            and not self.slot_map
            and self.block_N == 128
            and self._ws_gate_up_block_N > 0
            and hidden % FP4_TMA_K == 0
            and prefill_block_M in (64, 96, 128)
        )
        self._has_l2_ticket_w2 = bool(
            use_l2_ticket_w2
            and self.narrow_codes
            and not self.slot_map
            and self.block_N == 128
            and hidden % 256 == 0
            and (intermediate % FP4_TMA_K in (0, 64))
            and intermediate >= 2 * FP4_TMA_K
            and out_dtype == torch.bfloat16
            and prefill_block_M in (64, 96, 128)
        )
        self._l2_band_fp32: torch.Tensor | None = None
        self._l2_tickets: torch.Tensor | None = None
        self._l2_work_ctrs: torch.Tensor | None = None
        mid_min_routes = decode_block_M * num_experts
        prefill_min_routes = block_M * num_experts
        self.prefill_min_routes = prefill_min_routes
        decode_max_routes = (
            mid_min_routes - 1
            if block_M != decode_block_M
            else (prefill_min_routes - 1 if prefill_block_M != decode_block_M else None)
        )
        mid_max_routes = (
            prefill_min_routes - 1 if prefill_block_M != block_M else None
        )
        if max_rows is not None:
            max_routes = max_rows * topk
            decode_max_routes = (
                max_routes
                if decode_max_routes is None
                else min(decode_max_routes, max_routes)
            )
            mid_max_routes = (
                max_routes
                if mid_max_routes is None
                else min(mid_max_routes, max_routes)
            )
        else:
            max_routes = None
        dispatch_kw = {"slot_map": True} if self.slot_map else {}
        prefill_dispatch_kw = {
            **dispatch_kw,
            **({"rank_by_expert": True} if self._has_l2_ticket_w2 else {}),
        }
        self.decode_dispatch = {
            dtype: MoeDispatchV41Plan(
                num_experts,
                topk,
                decode_block_M,
                hidden,
                dtype,
                out_dtype,
                max_routes=decode_max_routes,
                **dispatch_kw,
            )
            for dtype in self.idx_dtypes
        }
        self.dispatch = {
            dtype: MoeDispatchV41Plan(
                num_experts,
                topk,
                block_M,
                hidden,
                dtype,
                out_dtype,
                min_routes=mid_min_routes,
                max_routes=mid_max_routes,
                **dispatch_kw,
            )
            for dtype in self.idx_dtypes
        }
        self.prefill_dispatch = {
            dtype: MoeDispatchV41Plan(
                num_experts,
                topk,
                prefill_block_M,
                hidden,
                dtype,
                out_dtype,
                min_routes=prefill_min_routes,
                max_routes=max_routes,
                **prefill_dispatch_kw,
            )
            for dtype in self.idx_dtypes
        }

    def _has_mid_tiles(self) -> bool:
        return self.block_M != self.decode_block_M and (
            self.max_rows is None
            or self.max_rows * self.topk >= self.decode_block_M * self.num_experts
        )

    def _has_prefill_tiles(self) -> bool:
        return self.prefill_block_M != self.block_M and (
            self.max_rows is None
            or self.tile_height(self.max_rows) == self.prefill_block_M
        )

    def _has_prefill_swiglu_fusion(self) -> bool:
        return (
            self.narrow_codes
            and not self.slot_map
            and self._has_prefill_tiles()
            and self.block_N == 128
            and self.intermediate % 64 == 0
        )

    def _fuses_swiglu(self, prefix: str) -> bool:
        return self._has_prefill_swiglu_fusion() and (
            prefix == "prefill_" or self.fuse_decode_swiglu
        )

    def _dispatches(self) -> tuple[MoeDispatchV41Plan, ...]:
        out = list(self.decode_dispatch.values())
        if self._has_mid_tiles():
            out.extend(self.dispatch.values())
        if self._has_prefill_tiles():
            out.extend(self.prefill_dispatch.values())
        return tuple(out)

    def kernels(self) -> dict:
        """The grouped GEMMs and the fused SwiGLU at each reachable tile height, as
        the calls ``bind`` makes: ``gate_up``, ``down`` and ``swiglu`` at
        ``decode_block_M``; at the same height ``late_gate_up`` and ``late_down``,
        which trigger after their K loop (calls of ``LATE_TRIGGER_ROWS`` rows or
        more); with a ``mid_`` prefix at ``block_M`` and a ``prefill_`` prefix at
        ``prefill_block_M``, whose GEMMs trigger late and optionally swizzle across
        ``prefill_swizzle_panel`` consecutive M-tiles (default 2; decode/mid keep 0)."""
        config = dict(
            block_N=self.block_N,
            coded_scales=True,
            narrow_codes=self.narrow_codes,
        )
        num_experts, topk, hidden, inter = (
            self.num_slots,
            self.topk,
            self.hidden,
            self.intermediate,
        )
        tiers = [("", self.decode_block_M, False, 0)]
        if self.max_rows is None or self.max_rows >= LATE_TRIGGER_ROWS:
            tiers.append(("late_", self.decode_block_M, True, 0))
        if self._has_mid_tiles():
            tiers.append(("mid_", self.block_M, True, 0))
        if self._has_prefill_tiles():
            tiers.append(
                ("prefill_", self.prefill_block_M, True, self.prefill_swizzle_panel)
            )
        kernels = {}
        fuse_prefill = self._has_prefill_swiglu_fusion()
        for prefix, block_M, late, swizzle in tiers:
            gu_stages = (
                self.num_stages if prefix == "prefill_" else self.decode_num_stages
            )
            down_stages = (
                self.down_num_stages
                if prefix == "prefill_"
                else self.decode_down_num_stages
            )
            gemm_config = (
                {**config, "swizzle_panel": swizzle} if swizzle else config
            )
            fused = self._fuses_swiglu(prefix)
            gu_threads = (
                self.prefill_gate_up_threads
                if prefix == "prefill_"
                and self.prefill_gate_up_threads % 64 == 0
                and block_M % (self.prefill_gate_up_threads // 64) == 0
                else 128
            )
            act_kwargs = (
                {
                    "activation": self.activation,
                    "situ_beta": self.situ_beta,
                    "situ_linear_beta": self.situ_linear_beta,
                }
                if self.activation != "silu"
                else {}
            )
            gate_up_config = (
                {
                    **gemm_config,
                    "threads": gu_threads,
                    "fuse_swiglu": True,
                    "swiglu_limit": self.swiglu_limit,
                    **act_kwargs,
                }
                if fused
                else {**gemm_config, "threads": gu_threads}
            )
            if (
                prefix == "prefill_"
                and fused
                and self._has_packed_fp4_prefill
            ):
                ws_fn = (
                    _moe_ws_gate_up_fused_2bit_hi_reg
                    if (block_M * self._ws_gate_up_block_N) >= (128 * 256)
                    else _moe_ws_gate_up_fused_2bit_compact
                )
                kernels[f"{prefix}gate_up"] = prepare.call(
                    ws_fn,
                    num_experts,
                    2 * inter,
                    hidden,
                    topk,
                    block_M,
                    self._ws_gate_up_block_N,
                    num_stages=2,
                    swizzle_panel=swizzle,
                    swiglu_limit=self.swiglu_limit,
                    activation=self.activation,
                    situ_beta=self.situ_beta,
                    situ_linear_beta=self.situ_linear_beta,
                    dyn_b_evict=True,
                    half_tile_fastpath=True,
                )
            else:
                kernels[f"{prefix}gate_up"] = prepare.call(
                    grouped_fp8_fp4_gemm,
                    num_experts,
                    2 * inter,
                    hidden,
                    topk,
                    True,
                    block_M,
                    num_stages=gu_stages,
                    **gate_up_config,
                    trigger_after_loop=late,
                )
            if prefix == "prefill_" and self._has_l2_ticket_w2:
                kernels["prefill_down_l2_ticket"] = prepare.call(
                    moe_w2_l2_ticket_2bit,
                    num_experts,
                    hidden,
                    inter,
                    topk,
                    48,
                    block_M,
                    a_evict="evict_first",
                    group_sb=1,
                )
                kernels["prefill_down_l2_ticket_l2"] = prepare.call(
                    moe_w2_l2_ticket_2bit,
                    num_experts,
                    hidden,
                    inter,
                    topk,
                    48,
                    block_M,
                    a_evict=None,
                    group_sb=1,
                )
                sub_b = hidden // 256
                if sub_b % 2 == 0:
                    kernels["prefill_down_l2_ticket_g2"] = prepare.call(
                        moe_w2_l2_ticket_2bit,
                        num_experts,
                        hidden,
                        inter,
                        topk,
                        48,
                        block_M,
                        a_evict="evict_first",
                        group_sb=2,
                    )
                    if inter % FP4_TMA_K == 0:
                        kernels["prefill_down_l2_ticket_win_g2"] = prepare.call(
                            moe_w2_l2_ticket_2bit,
                            num_experts,
                            hidden,
                            inter,
                            topk,
                            48,
                            block_M,
                            a_evict="evict_first",
                            group_sb=2,
                            windowed=True,
                        )
                if sub_b % 4 == 0 and (
                    os.environ.get("SPARK_ERNIE_MOE_W2_GROUP_SB", "auto")
                    .strip()
                    .lower()
                    in ("4", "g4")
                    or int(os.environ.get("SPARK_ERNIE_MOE_W2_G4_MAX_ROWS", "0")) > 0
                ):
                    kernels["prefill_down_l2_ticket_g4"] = prepare.call(
                        moe_w2_l2_ticket_2bit,
                        num_experts,
                        hidden,
                        inter,
                        topk,
                        48,
                        block_M,
                        a_evict="evict_first",
                        group_sb=4,
                    )
            else:
                kernels[f"{prefix}down"] = prepare.call(
                    grouped_fp8_fp4_gemm,
                    num_experts,
                    hidden,
                    inter,
                    topk,
                    False,
                    block_M,
                    num_stages=down_stages,
                    **gemm_config,
                    threads=gu_threads,
                    trigger_after_loop=late,
                )
            if prefix != "late_" and not fused:  # the SwiGLU is the same at either trigger
                swiglu_kwargs = (
                    {"slab_interleaved": True, **act_kwargs}
                    if fuse_prefill
                    else dict(act_kwargs)
                )
                kernels[f"{prefix}swiglu"] = prepare.call(
                    moe_swiglu_cast, inter, block_M, self.swiglu_limit, **swiglu_kwargs
                )
        return kernels

    def tile_height(self, rows: int) -> int:
        """The tile height of a call of ``rows`` tokens: ``prefill_block_M`` once the
        average expert has a full ``block_M`` tile of routes (``rows * topk >=
        block_M * num_experts``: 2,048 tokens for V4.1's 384 experts at top-6),
        ``block_M`` once the average expert has a full ``decode_block_M`` tile
        (``rows * topk >= decode_block_M * num_experts``: 1,024 tokens), else
        ``decode_block_M``. Decode steps and their CUDA graphs stay at
        ``decode_block_M``."""
        routes = rows * self.topk
        if routes >= self.block_M * self.num_experts:
            return self.prefill_block_M
        if routes >= self.decode_block_M * self.num_experts:
            return self.block_M
        return self.decode_block_M

    def _dispatch_for(self, rows: int, idx_dtype):
        """The dispatch plan of a call at its tile height."""
        height = self.tile_height(rows)
        if height == self.decode_block_M:
            return self.decode_dispatch[idx_dtype]
        if height == self.block_M:
            return self.dispatch[idx_dtype]
        return self.prefill_dispatch[idx_dtype]

    def _kernels_for(self, rows: int):
        """The (gate/up, SwiGLU, down) kernels of a call at its tile height, its
        grouped GEMMs triggering late from ``LATE_TRIGGER_ROWS`` rows."""
        height = self.tile_height(rows)
        if height != self.decode_block_M:
            if height == self.block_M:
                swiglu = None if self._fuses_swiglu("mid_") else self.mid_swiglu
                return self.mid_gate_up, swiglu, self.mid_down
            swiglu = None if self._fuses_swiglu("prefill_") else self.prefill_swiglu
            down_k = getattr(self, "prefill_down", None)
            return self.prefill_gate_up, swiglu, down_k
        swiglu = None if self._fuses_swiglu("") else self.swiglu
        if rows >= LATE_TRIGGER_ROWS:
            return self.late_gate_up, swiglu, self.late_down
        return self.gate_up, swiglu, self.down

    def uses_l2_ticket(self, rows: int) -> bool:
        return (
            self._has_l2_ticket_w2
            and self._has_prefill_tiles()
            and self.tile_height(rows) == self.prefill_block_M
        )

    def _l2_ticket_kernel_for(self, rows: int):
        if not self.uses_l2_ticket(rows):
            return None, 1
        fits_l2 = (
            rows * (self.topk * self.intermediate + 1024) <= 23 * 1024 * 1024
        )
        mode = os.environ.get("SPARK_ERNIE_MOE_W2_GROUP_SB", "auto").strip().lower()
        sub_b = self.hidden // 256
        if mode in ("4", "g4") and sub_b % 4 == 0:
            k = getattr(self, "prefill_down_l2_ticket_g4", None)
            if k is not None:
                return k, 4
        if mode in ("2", "g2") and sub_b % 2 == 0:
            k = getattr(self, "prefill_down_l2_ticket_g2", None)
            if k is not None:
                return k, 2
        if mode in ("1", "g1"):
            kname = (
                "prefill_down_l2_ticket_l2" if fits_l2 else "prefill_down_l2_ticket"
            )
            return (
                getattr(
                    self, kname, getattr(self, "prefill_down_l2_ticket", None)
                ),
                1,
            )
        if fits_l2:
            k = getattr(self, "prefill_down_l2_ticket_l2", None)
            if k is not None:
                return k, 1
        g4_max = int(os.environ.get("SPARK_ERNIE_MOE_W2_G4_MAX_ROWS", "0"))
        g2_max = int(os.environ.get("SPARK_ERNIE_MOE_W2_G2_MAX_ROWS", "9216"))
        if rows <= g4_max and sub_b % 4 == 0:
            k4 = getattr(self, "prefill_down_l2_ticket_g4", None)
            if k4 is not None:
                return k4, 4
        if rows <= g2_max and sub_b % 2 == 0:
            k2 = getattr(self, "prefill_down_l2_ticket_g2", None)
            if k2 is not None:
                return k2, 2
        return getattr(self, "prefill_down_l2_ticket", None), 1

    def _ensure_l2_window_tile_buffers(self, max_tiles: int, device: torch.device):
        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
        key = ("win_tiles", device, stream_id)
        entry = _L2_TICKET_STREAM_BUFFERS.get(key)
        cap = max(max_tiles, 4096)
        if entry is None or entry[0].shape[0] < max_tiles:
            entry = (
                torch.empty((cap,), dtype=torch.int32, device=device),
                torch.empty((cap,), dtype=torch.int32, device=device),
                torch.empty((2,), dtype=torch.int32, device=device),
            )
            _L2_TICKET_STREAM_BUFFERS[key] = entry
        return entry[0][:max_tiles], entry[1][:max_tiles], entry[2]

    def _ensure_l2_ticket_buffers(
        self,
        rows: int,
        group_sb: int,
        macro_bands: int,
        device: torch.device,
    ):
        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
        key = (device, stream_id)
        entry = _L2_TICKET_STREAM_BUFFERS.get(key)
        need_flat = group_sb * rows
        if entry is None or entry[0].shape[0] < need_flat:
            cap_flat = max(need_flat, 18432)
            band_buf = torch.empty(
                (cap_flat, 256), dtype=torch.float32, device=device
            )
            tick_buf = torch.zeros(
                (cap_flat,), dtype=torch.uint32, device=device
            )
            ctr_buf = torch.zeros(
                (max(macro_bands, 16),), dtype=torch.uint32, device=device
            )
            entry = (band_buf, tick_buf, ctr_buf)
            _L2_TICKET_STREAM_BUFFERS[key] = entry
        elif entry[2].shape[0] < macro_bands:
            entry = (
                entry[0],
                entry[1],
                torch.zeros(
                    (max(macro_bands, 16),), dtype=torch.uint32, device=device
                ),
            )
            _L2_TICKET_STREAM_BUFFERS[key] = entry
        band_buf, tick_buf, ctr_buf = entry
        return (
            band_buf[:need_flat].view(group_sb, rows, 256),
            tick_buf[:need_flat].view(group_sb, rows),
            ctr_buf[:macro_bands],
        )

    def declare_kernels(self) -> None:
        """Declare the grouped GEMMs, the fused SwiGLU and each reachable dispatch
        plan's kernels, stored on the plans once prepared."""

        def calls() -> list[prepare.TileLangCall]:
            out = _calls(self.kernels())
            for dispatch in self._dispatches():
                out.extend(_calls(dispatch.kernels()))
            return out

        def bind() -> None:
            for name, kernel in _launch(self.kernels()).items():
                setattr(self, name, kernel)
            for dispatch in self._dispatches():
                dispatch.bind()

        prepare.declare(calls, bind=bind)

    def prepare_weight(
        self,
        w,
        scale,
        *,
        gate_up: bool | None = None,
    ):
        """One GEMM's ``(tiles, tails, codes, codes_2bit, narrow, base)``
        in ``overlay_byte_codes(tile_codes(...), tile_byte_codes(...), narrow)``
        and ``narrow_code_offsets(narrow)`` layout."""
        if gate_up is None:
            gate_up = (
                w.shape[1] == 2 * self.intermediate
                and w.shape[2] * 2 == self.hidden
            )
        fuse_interleave = bool(gate_up and self._has_prefill_swiglu_fusion())
        if fuse_interleave:
            scale = _interleave_gate_up_slabs(scale)
        if self.narrow_codes:
            codes, codes_2bit, narrow_offsets, base = encode_expert_scale_codes(
                scale, self.block_N
            )
        else:
            packed = pack_expert_scale_codes(scale)
            base = packed.base
            codes = tile_codes(packed.codes, self.block_N)
            codes_2bit = None
            narrow_offsets = None
            del packed
        tiles, tails = tile_expert_weights(
            w.view(torch.int8), self.block_N, interleave_gate_up=fuse_interleave
        )
        return tiles, tails, codes, codes_2bit, narrow_offsets, base

    def prepare_weights(self, w13, w13_scale, w2, w2_scale):
        """Per GEMM ``(tiles, tails, codes, codes_2bit, narrow, base)``.

        ``tails`` is None unless the GEMM's K is 64 past a multiple of 128 (the
        down projection of TP4's 576-wide expert rows). ``codes`` and
        ``codes_2bit`` are ``overlay_byte_codes``' uint16 and uint8 views of one
        compact buffer: an expert whose every row has delta <= 3 is narrow and
        takes one ``[n_blocks * k_blocks, block_N]``-byte unit (four 2-bit deltas
        a byte, low bits first); a wide expert takes two units (its ``tile_codes``
        4-bit codes). ``narrow`` is ``narrow_code_offsets``' uint16
        ``(unit_base << 1) | is_narrow`` per expert. A narrow expert's GEMM loads
        ``codes_2bit``; a wide expert loads ``codes``.
        """
        return (
            self.prepare_weight(w13, w13_scale, gate_up=True),
            self.prepare_weight(w2, w2_scale, gate_up=False),
        )

    def workspace_specs(self, rows, idx_dtype=torch.int64):
        """One call's scratch, laid out for the call's tile height (``tile_height``):
        ``prefill_block_M`` tiles pad each expert's routes to more rows."""
        dispatch = self._dispatch_for(rows, idx_dtype)
        layout_rows = dispatch.tiles(rows) * dispatch.block_M
        hidden, inter = self.hidden, self.intermediate
        height = self.tile_height(rows)
        prefix = (
            "prefill_"
            if height == self.prefill_block_M
            else ("mid_" if height == self.block_M else "")
        )
        fused = self._fuses_swiglu(prefix)
        l2_ticket = self.uses_l2_ticket(rows)
        specs = [*dispatch.workspace_specs(rows)]
        if not fused and not l2_ticket:
            # When SwiGLU runs as a separate kernel, gate/up BF16 output ``h`` is
            # consumed completely before ``down`` writes ``y``, so they alias one
            # contiguous BF16 slab of width ``max(hidden, 2 * inter)``.
            specs.extend((
                ((layout_rows, inter), torch.float8_e4m3fn),
                ((layout_rows, 4 * scale_words(inter)), torch.uint8),
                ((layout_rows, max(hidden, 2 * inter)), torch.bfloat16),
            ))
            return tuple(specs)
        if not fused:
            specs.append(((layout_rows, 2 * inter), torch.bfloat16))
        specs.extend((
            ((layout_rows, inter), torch.float8_e4m3fn),  # down input, MXFP8
            ((layout_rows, 4 * scale_words(inter)), torch.uint8),
        ))
        if not l2_ticket:
            specs.append(((layout_rows, hidden), torch.bfloat16))  # down output
        else:
            prev_rows = max(0, (self.prefill_min_routes - 1) // self.topk)
            if prev_rows > 0:
                need_bytes = workspace_bytes(
                    self.workspace_specs(prev_rows, idx_dtype)
                )
                cur_bytes = workspace_bytes(specs)
                if need_bytes > cur_bytes:
                    specs.append(((need_bytes - cur_bytes,), torch.uint8))
        return tuple(specs)

    def _run_l2_ticket_direct(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        out,
        workspace=None,
        shared=None,
        *,
        expert_to_slot=None,
        wait_w2=None,
        split_out_hook=None,
        post_w2_hook=None,
    ):
        rows = topk_ids.shape[0]
        if rows == 0:
            if callable(shared):
                shared()
            return out
        l2_ticket_kernel, group_sb = self._l2_ticket_kernel_for(rows)
        assert l2_ticket_kernel is not None
        dispatch = self._dispatch_for(rows, topk_ids.dtype)
        gate_up_kernel, swiglu_kernel, _ = self._kernels_for(rows)
        specs = self.workspace_specs(rows, topk_ids.dtype)
        dev = x.values.device
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=dev
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        sub_bands = self.hidden // 256
        macro_bands = sub_bands // group_sb
        band_fp32, tickets, work_ctrs = self._ensure_l2_ticket_buffers(
            rows, group_sb, macro_bands, dev
        )
        work_ctrs.zero_()
        layout = (
            dispatch.dispatch(
                topk_ids, topk_weights, buffers[:count], expert_to_slot=expert_to_slot
            )
            if self.slot_map
            else dispatch.dispatch(topk_ids, topk_weights, buffers[:count])
        )
        order, tile_expert = layout["order"], layout["tile_expert"]
        x_words = x.scales.view(torch.uint32)
        if swiglu_kernel is None:
            hq, h_sf = buffers[count : count + 2]
            h_words = h_sf.view(torch.uint32)
            gate_up_kernel(
                x.values,
                x_words,
                *_present(gate_up),
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
        else:
            h, hq, h_sf = buffers[count : count + 3]
            h_words = h_sf.view(torch.uint32)
            gate_up_kernel(
                x.values, x_words, *_present(gate_up), order, tile_expert, h
            )
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        if callable(shared):
            shared = shared()
        split_targets = split_out_hook() if split_out_hook is not None else None
        peer_first_hi = True
        if split_targets is not None:
            if len(split_targets) == 4:
                out_lo, out_hi, split_row, peer_first_hi = split_targets
            else:
                out_lo, out_hi, split_row = split_targets
        else:
            out_lo, out_hi, split_row = out, out, rows
        has_sh = 1 if shared is not None else 0
        sh_buf = shared if shared is not None else out_lo

        win_rs_mode = (
            os.environ.get("SPARK_ERNIE_MOE_W2_WINDOW_RS", "1").strip().lower()
        )
        g2_max = int(os.environ.get("SPARK_ERNIE_MOE_W2_G2_MAX_ROWS", "9216"))
        win_k = getattr(self, "prefill_down_l2_ticket_win_g2", None)
        lo_rows = int(split_row)
        hi_rows = rows - lo_rows
        use_win_rs = (
            win_rs_mode not in ("0", "off", "false")
            and win_k is not None
            and split_targets is not None
            and lo_rows > 0
            and hi_rows > 0
            and (
                win_rs_mode in ("force", "always", "2")
                or (rows > g2_max and max(lo_rows, hi_rows) <= g2_max)
            )
        )
        if use_win_rs:
            max_t = int(tile_expert.shape[0])
            tiles_lo, tiles_hi, win_counts = self._ensure_l2_window_tile_buffers(
                max_t, dev
            )
            if hasattr(torch.ops, "ernie55_sm121") and hasattr(
                torch.ops.ernie55_sm121, "build_moe_w2_window_tiles"
            ):
                torch.ops.ernie55_sm121.build_moe_w2_window_tiles(
                    order,
                    layout["num_tiles"],
                    int(self.prefill_block_M),
                    int(self.topk),
                    lo_rows,
                    tiles_lo,
                    tiles_hi,
                    win_counts,
                )
            else:
                ord_2d = order.view(max_t, self.prefill_block_M)
                valid_m = ord_2d >= 0
                tok_2d = torch.div(ord_2d, self.topk, rounding_mode="floor")
                nt_mask = (
                    torch.arange(max_t, dtype=torch.int32, device=dev)
                    < layout["num_tiles"][0]
                )
                has_lo_m = (valid_m & (tok_2d < lo_rows)).any(dim=1) & nt_mask
                has_hi_m = (valid_m & (tok_2d >= lo_rows)).any(dim=1) & nt_mask
                lo_idx = torch.nonzero(has_lo_m, as_tuple=False).flatten().to(torch.int32)
                hi_idx = torch.nonzero(has_hi_m, as_tuple=False).flatten().to(torch.int32)
                tiles_lo[: lo_idx.numel()].copy_(lo_idx)
                tiles_hi[: hi_idx.numel()].copy_(hi_idx)
                win_counts[0] = lo_idx.numel()
                win_counts[1] = hi_idx.numel()

            win_mb = (self.hidden // 256) // 2
            down_args = _present(down)

            def _run_win(
                w_rows: int,
                w_tiles: torch.Tensor,
                w_cnt: torch.Tensor,
                t_lo: int,
                t_hi: int,
                w_out: torch.Tensor,
            ) -> None:
                b_fp32, tks, w_ctrs = self._ensure_l2_ticket_buffers(
                    w_rows, 2, win_mb, dev
                )
                w_ctrs.zero_()
                w_sh = sh_buf[t_lo:t_hi] if shared is not None else w_out
                win_k(
                    hq,
                    h_words,
                    *down_args,
                    order,
                    tile_expert,
                    w_cnt,
                    w_sh,
                    b_fp32,
                    tks,
                    w_ctrs,
                    w_out,
                    w_out,
                    int(w_rows),
                    int(has_sh),
                    w_tiles,
                    int(t_lo),
                    int(t_hi),
                )

            if peer_first_hi:
                _run_win(hi_rows, tiles_hi, win_counts[1:2], lo_rows, rows, out_hi)
                if post_w2_hook is not None:
                    post_w2_hook()
                    post_w2_hook = None
                _run_win(lo_rows, tiles_lo, win_counts[0:1], 0, lo_rows, out_lo)
            else:
                _run_win(lo_rows, tiles_lo, win_counts[0:1], 0, lo_rows, out_lo)
                if post_w2_hook is not None:
                    post_w2_hook()
                    post_w2_hook = None
                _run_win(hi_rows, tiles_hi, win_counts[1:2], lo_rows, rows, out_hi)
        else:
            l2_ticket_kernel(
                hq,
                h_words,
                *_present(down),
                order,
                tile_expert,
                layout["num_tiles"],
                sh_buf,
                band_fp32,
                tickets,
                work_ctrs,
                out_lo,
                out_hi,
                int(split_row),
                int(has_sh),
            )
            if post_w2_hook is not None:
                post_w2_hook()
        if rows > 64:
            from vllm.models.ernie5_5.nvidia.l2_discard import discard_dead_l2

            discard_dead_l2(hq)
        return out

    def run(
        self,
        x: MXFP8Rows,
        topk_ids,
        topk_weights,
        weights,
        out,
        workspace=None,
        shared=None,
        *,
        expert_to_slot=None,
        wait_w2=None,
        split_out_hook=None,
        post_w2_hook=None,
    ):
        """``out[t] = sum_k w[t, k] * down_e(swiglu(gate_up_e(x[t]))) (+ shared[t])``.

        ``e`` is the token's k-th expert. ``x`` is the tokens' MXFP8 rows, as their
        producer wrote them. ``weights`` comes from ``prepare_weights``;
        ``workspace`` is a byte buffer of at least
        ``workspace_bytes(workspace_specs(rows))``. ``shared`` (BF16 rows) is added
        to the FP32 sum before the one rounding to ``out``'s dtype; a callable
        ``shared`` is called just before the combine launch (it may wait for
        another stream) and returns those rows.

        With ``out`` None the combine is not launched: the result is
        ``combine(start, stop, rows_out)``, which writes the output's rows
        ``start:stop`` into ``rows_out`` (in the dtype ``out`` would have) with one
        launch, the same bits however the rows are split. It reads ``workspace``
        and ``shared`` (a callable one is still called here), which must stay
        unchanged until its last call.
        """
        rows = topk_ids.shape[0]
        if self.uses_l2_ticket(rows):
            if out is not None or split_out_hook is not None:
                return self._run_l2_ticket_direct(
                    x,
                    topk_ids,
                    topk_weights,
                    weights,
                    out,
                    workspace=workspace,
                    shared=shared,
                    expert_to_slot=expert_to_slot,
                    wait_w2=wait_w2,
                    split_out_hook=split_out_hook,
                    post_w2_hook=post_w2_hook,
                )
            target = torch.empty(
                (rows, self.hidden), dtype=self.out_dtype, device=x.values.device
            )
            self._run_l2_ticket_direct(
                x,
                topk_ids,
                topk_weights,
                weights,
                target,
                workspace=workspace,
                shared=shared,
                expert_to_slot=expert_to_slot,
                wait_w2=wait_w2,
            )

            def combine_l2(start, stop, rows_out):
                rows_out.copy_(target[start:stop])

            return combine_l2
        dispatch = self._dispatch_for(rows, topk_ids.dtype)
        gate_up_kernel, swiglu_kernel, down_kernel = self._kernels_for(rows)
        specs = self.workspace_specs(rows, topk_ids.dtype)
        if workspace is None:
            workspace = torch.empty(
                workspace_bytes(specs), dtype=torch.uint8, device=x.values.device
            )
        buffers = carve(workspace, specs)
        count = len(dispatch.workspace_specs(rows))
        gate_up, down = weights
        layout = (
            dispatch.dispatch(
                topk_ids, topk_weights, buffers[:count], expert_to_slot=expert_to_slot
            )
            if self.slot_map
            else dispatch.dispatch(topk_ids, topk_weights, buffers[:count])
        )
        order, tile_expert = layout["order"], layout["tile_expert"]
        # The gather reads the live rows only; padding rows past them are not read.
        x_words = x.scales.view(torch.uint32)
        if swiglu_kernel is None:
            hq, h_sf, y = buffers[count:]
            h_words = h_sf.view(torch.uint32)
            gate_up_kernel(
                x.values,
                x_words,
                *_present(gate_up),
                order,
                tile_expert,
                layout["layout_weights"],
                hq,
                h_sf,
            )
        else:
            hq, h_sf, hy = buffers[count:]
            layout_rows = hq.shape[0]
            hy_flat = hy.view(-1)
            h = hy_flat[: layout_rows * (2 * self.intermediate)].view(
                layout_rows, 2 * self.intermediate
            )
            y = hy_flat[: layout_rows * self.hidden].view(layout_rows, self.hidden)
            h_words = h_sf.view(torch.uint32)
            gate_up_kernel(x.values, x_words, *_present(gate_up), order, tile_expert, h)
            swiglu_kernel(h, hq, h_sf, order, layout["layout_weights"], tile_expert)
        if wait_w2 is not None:
            wait_w2()
        down_kernel(hq, h_words, *_present(down), order, tile_expert, y)
        if rows > 64:
            from vllm.models.ernie5_5.nvidia.l2_discard import discard_dead_l2

            discard_dead_l2(hq)
        if callable(shared):
            shared = shared()
        if out is not None:
            res = dispatch.combine(y, layout, out, shared=shared)
            if rows > 64:
                discard_dead_l2(y)
            return res

        consumed_rows = 0

        def combine(start, stop, rows_out):
            nonlocal consumed_rows
            dispatch.combine(y, layout, rows_out, shared=shared, start=start, stop=stop)
            if rows > 64 and stop > start:
                consumed_rows += stop - start
                if consumed_rows >= rows:
                    discard_dead_l2(y)

        return combine


def _present(weights):
    """A GEMM's weight arguments: the tiles, the K tails when it has them, the scale
    codes and the row bases.

    ``prepare_weights`` returns ``(tiles, tails, codes, codes_2bit, narrow, base)``.
    The kernel loads ``codes_2bit`` for an expert whose ``narrow`` flag is 1 and
    ``codes`` otherwise.
    """
    return tuple(w for w in weights if w is not None)
