# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-CPU-sync 1-Split Dynamic Y-Tree state, proposal packing, batch metadata,
greedy shard-pair tree verification, and post-verify hidden-state compaction
for ERNIE 5.5 DSpark speculative decode."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import torch

from vllm.triton_utils import tl, triton

YTREE_MAX_TOKENS = 16


def spark_ytree_enabled() -> bool:
    return os.environ.get("SPARK_ERNIE_TREE_VERIFY", "1") == "1"


def spark_ytree_max_reqs() -> int:
    return max(1, min(2, int(os.environ.get("SPARK_ERNIE_TREE_MAX_REQS", "1"))))


def spark_ytree_alt_cont_enabled() -> bool:
    return os.environ.get("SPARK_ERNIE_TREE_ALT_CONT", "0") == "1"


def spark_ytree_tau_split() -> float:
    return float(os.environ.get("SPARK_ERNIE_TREE_TAU_SPLIT", "0.82"))


def spark_ytree_min_alt_utility_t0() -> float:
    return float(os.environ.get("SPARK_ERNIE_TREE_MIN_ALT_UTILITY_T0", "0.087"))


def spark_ytree_min_alt_utility_t1() -> float:
    return float(os.environ.get("SPARK_ERNIE_TREE_MIN_ALT_UTILITY_T1", "0.117"))


def sampling_params_disallow_ytree(sampling_params: object) -> bool:
    """Return True when a request's sampling parameters require a strictly
    linear speculative draft chain (CPU structured-output grammar FSMs or
    cross-row penalties / multi-token bad_words / thinking_budget scans)."""
    if sampling_params is None:
        return False
    so = getattr(sampling_params, "structured_outputs", None)
    if so is not None and not so.all_constraints_none():
        return True
    if (
        getattr(sampling_params, "presence_penalty", 0.0) != 0.0
        or getattr(sampling_params, "frequency_penalty", 0.0) != 0.0
        or getattr(sampling_params, "repetition_penalty", 1.0) != 1.0
    ):
        return True
    if getattr(sampling_params, "bad_words_token_ids", None):
        return True
    if getattr(sampling_params, "thinking_token_budget", None) is not None:
        return True
    return False


@dataclass
class YTreeBatch:
    """Device-only per-step Y-Tree verification metadata."""

    tree_mask: torch.Tensor          # uint16 [num_tokens_padded]
    next_primary: torch.Tensor       # int32 [total_logits]
    next_primary_row: torch.Tensor   # int32 [total_logits]
    next_alt: torch.Tensor           # int32 [total_logits]
    next_alt_row: torch.Tensor       # int32 [total_logits]
    prefix_lens: torch.Tensor        # int32 [num_reqs]
    max_tree_nodes: int              # <= 16
    max_tree_depth: int              # == num_draft_steps (7)


@triton.jit
def _propose_ytree_1split_kernel(
    draft_tokens_ptr,        # int64 [max_reqs, draft_stride] (in/out)
    draft_stride,
    runner_up_ptr,           # int64 [max_reqs, ru_stride]
    ru_stride,
    margins_ptr,             # float32 [max_reqs, margin_stride]
    margin_stride,
    conf_probs_ptr,          # float32 [max_reqs, conf_stride] (in/out)
    conf_stride,
    alt_cont_ptr,            # int64 [max_reqs, alt_cont_stride] (token after runner-up at d+1)
    alt_cont_stride,
    has_alt_cont,            # int32: 1 when alt_cont_ptr is valid (C=1), else 0
    idx_mapping_ptr,         # int32/int64 [num_reqs]
    total_len_ptr,           # int32 [max_reqs]: committed prefix length for next target step
    temperature_ptr,         # float32 [max_reqs]
    req_disallow_tree_ptr,   # int32 [max_reqs]: 1 when linear draft chain is required
    req_has_tree_ptr,        # int32 [max_reqs]
    req_split_depth_ptr,     # int32 [max_reqs]
    req_trunk_len_ptr,       # int32 [max_reqs]
    req_alt_len_ptr,         # int32 [max_reqs]
    num_reqs,
    logit_tau_split,         # float32: ln(tau_split / (1 - tau_split))
    tau_util_t0,             # float32: 0.087
    tau_util_t1,             # float32: 0.117
    NUM_DRAFT_STEPS: tl.constexpr,  # 7
):
    req = tl.program_id(0)
    state = tl.load(idx_mapping_ptr + req)
    if state < 0:
        return

    if tl.load(req_disallow_tree_ptr + state) != 0:
        tl.store(req_has_tree_ptr + state, 0)
        return

    next_prefix_len = tl.load(total_len_ptr + state)
    # C128A 128-token compressor boundary guard: keep entire 8-node tree strictly
    # inside one 128-token chunk so post-verify compaction never crosses % 128 == 127.
    if ((next_prefix_len & 127) + (1 + NUM_DRAFT_STEPS)) >= 128:
        tl.store(req_has_tree_ptr + state, 0)
        return

    temp = tl.load(temperature_ptr + state)
    tau_util = tl.where(temp == 0.0, tau_util_t0, tau_util_t1)
    # At C=1 (with 1-step Markov continuation) allow 2-token alt branch up to d* <= 4;
    # otherwise allow 1-token alt branch up to d* <= 5.
    max_split_d = tl.where((num_reqs == 1) & (has_alt_cont != 0), 4, 5)

    p_reach = 1.0
    chosen_d = -1
    chosen_p2 = 0.0
    for d in tl.static_range(0, NUM_DRAFT_STEPS - 1):
        c1_d = tl.load(draft_tokens_ptr + req * draft_stride + d)
        ru_d = tl.load(runner_up_ptr + req * ru_stride + d)
        margin = tl.load(margins_ptr + req * margin_stride + d)
        # 2-candidate normalized confidence from TP-identical top1-top2 logit gap.
        p1 = 1.0 / (1.0 + tl.math.exp(-tl.clamp(margin, -20.0, 20.0)))
        p2 = 1.0 - p1
        # Strictly enforce ru_d != c1_d so disjoint residual verification [0, p1] vs
        # (p1, p1 + p2] is mathematically exact (KL = 0).
        cand_ok = (
            (chosen_d < 0)
            & (d <= max_split_d)
            & (ru_d >= 0)
            & (ru_d != c1_d)
            & (margin < logit_tau_split)
            & ((p_reach * p2) >= tau_util)
        )
        chosen_d = tl.where(cand_ok, d, chosen_d)
        chosen_p2 = tl.where(cand_ok, p2, chosen_p2)
        p_reach = p_reach * p1

    if chosen_d < 0:
        tl.store(req_has_tree_ptr + state, 0)
        return

    # Pack topological order [trunk(0 .. L_trunk - 1), alt(0 .. L_alt - 1)] into
    # the fixed NUM_DRAFT_STEPS (= 7) proposal columns.
    use_two_alt = (num_reqs == 1) & (has_alt_cont != 0) & (chosen_d <= 3)
    l_alt = tl.where(use_two_alt, 2, 1)
    l_trunk = NUM_DRAFT_STEPS - l_alt

    c2 = tl.load(runner_up_ptr + req * ru_stride + chosen_d)
    tl.store(draft_tokens_ptr + req * draft_stride + l_trunk, c2)
    tl.store(conf_probs_ptr + req * conf_stride + l_trunk, chosen_p2)

    if use_two_alt:
        a1 = tl.load(alt_cont_ptr + req * alt_cont_stride + chosen_d)
        c_next = tl.load(conf_probs_ptr + req * conf_stride + (chosen_d + 1))
        tl.store(draft_tokens_ptr + req * draft_stride + l_trunk + 1, a1)
        tl.store(conf_probs_ptr + req * conf_stride + l_trunk + 1, c_next)

    tl.store(req_has_tree_ptr + state, 1)
    tl.store(req_split_depth_ptr + state, chosen_d)
    tl.store(req_trunk_len_ptr + state, l_trunk)
    tl.store(req_alt_len_ptr + state, l_alt)


@triton.jit
def _mask_copy_overrides_kernel(
    idx_mapping_ptr,
    copy_int_state_ptr,
    copy_stride,
    req_has_tree_ptr,
):
    req = tl.program_id(0)
    state = tl.load(idx_mapping_ptr + req)
    if state < 0:
        return
    pending_copy_drafts = tl.load(copy_int_state_ptr + state * copy_stride + 1)
    if pending_copy_drafts > 0:
        tl.store(req_has_tree_ptr + state, 0)


@triton.jit
def _popcount_u16_dev(x):
    v = x & 0xFFFF
    v = v - ((v >> 1) & 0x5555)
    v = (v & 0x3333) + ((v >> 2) & 0x3333)
    v = (v + (v >> 4)) & 0x0F0F
    return (v + (v >> 8)) & 0x001F


@triton.jit
def _prepare_ytree_batch_kernel(
    tree_mask_ptr,          # uint16 [num_tokens_padded] (out)
    positions_ptr,          # int64 [num_tokens_padded] (in/out)
    input_ids_ptr,          # int32 [num_tokens_padded]
    query_start_loc_ptr,    # int32 [num_reqs_padded + 1]
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    idx_mapping_ptr,        # int64/int32 [num_reqs]
    num_computed_ptr,       # int32 [max_reqs]
    prefill_len_ptr,        # int32 [max_reqs]
    req_disallow_tree_ptr,  # int32 [max_reqs]
    req_has_tree_ptr,       # int32 [max_reqs] (consumed -> 0)
    req_split_depth_ptr,    # int32 [max_reqs]
    req_trunk_len_ptr,      # int32 [max_reqs]
    req_alt_len_ptr,        # int32 [max_reqs]
    next_primary_ptr,       # int32 [total_logits] (out)
    next_primary_row_ptr,   # int32 [total_logits] (out)
    next_alt_ptr,           # int32 [total_logits] (out)
    next_alt_row_ptr,       # int32 [total_logits] (out)
    prefix_lens_ptr,        # int32 [num_reqs] (out)
    is_padding_ptr,         # uint8 [num_tokens_padded] (in/out when HAS_DEAD_CUT)
    dead_cut_ptr,           # int32 [num_reqs] (in/out when HAS_DEAD_CUT)
    force_linear,           # int32: 1 when batch forces linear causal decode
    num_reqs,
    num_tokens_padded,
    HAS_DEAD_CUT: tl.constexpr,
    MAX_Q: tl.constexpr,    # 16
):
    u_offs = tl.arange(0, MAX_Q)
    # Pad tail tokens beyond active requests with 1-bit self-mask (0x0001).
    active_end = tl.load(query_start_loc_ptr + num_reqs)
    pad_offs = active_end + u_offs
    tl.store(
        tree_mask_ptr + pad_offs,
        tl.full((MAX_Q,), 1, dtype=tl.uint16),
        mask=pad_offs < num_tokens_padded,
    )

    for req in range(num_reqs):
        q_start = tl.load(query_start_loc_ptr + req)
        q_end = tl.load(query_start_loc_ptr + req + 1)
        q_len = q_end - q_start
        l_start = tl.load(cu_num_logits_ptr + req)
        l_end = tl.load(cu_num_logits_ptr + req + 1)
        l_len = l_end - l_start

        state = tl.load(idx_mapping_ptr + req)
        computed = tl.load(num_computed_ptr + state)
        prefill = tl.load(prefill_len_ptr + state)
        tl.store(prefix_lens_ptr + req, computed)

        disallowed = (force_linear != 0) | (tl.load(req_disallow_tree_ptr + state) != 0)
        has_tree = tl.load(req_has_tree_ptr + state)
        split_d = tl.load(req_split_depth_ptr + state)
        l_trunk = tl.load(req_trunk_len_ptr + state)
        l_alt = tl.load(req_alt_len_ptr + state)
        # Consume the one-step tree flag so it can never leak into a later step.
        tl.store(req_has_tree_ptr + state, 0)

        num_drafts = l_len - 1
        raw_cut = tl.load(dead_cut_ptr + req) if HAS_DEAD_CUT else num_drafts
        is_pure_decode = (computed >= prefill) & (q_len == l_len) & (q_len <= MAX_Q)
        c128_ok = ((computed & 127) + q_len) < 128
        use_tree = (
            (~disallowed)
            & (has_tree != 0)
            & is_pure_decode
            & c128_ok
            & (l_trunk >= 1)
            & (l_alt >= 1)
            & (split_d >= 0)
            & (split_d < l_trunk)
            & (num_drafts > l_trunk)
            & (raw_cut >= split_d)
        )

        # Effective trunk and alt lengths (handles adaptive budget truncation cleanly).
        eff_trunk = tl.where(use_tree, l_trunk, q_len - 1)
        eff_alt = tl.where(use_tree, tl.minimum(l_alt, num_drafts - l_trunk), 0)
        alt_start = eff_trunk + 1  # node index of c_2 (since node 0 is root)
        live_trunk = tl.where(
            HAS_DEAD_CUT,
            tl.minimum(eff_trunk, tl.maximum(raw_cut, split_d + 1)),
            eff_trunk,
        )
        live_linear = tl.where(
            HAS_DEAD_CUT & is_pure_decode & (num_drafts > 0),
            tl.minimum(num_drafts, tl.maximum(raw_cut, 0)),
            q_len - 1,
        )

        in_q = u_offs < q_len
        # Build uint16 ancestor bitmask per query token u in [0, q_len):
        # - Trunk nodes u in [0 .. eff_trunk]: lower-triangular (1 << (u + 1)) - 1
        # - Alt nodes u in [alt_start .. alt_start + eff_alt - 1]:
        #   trunk ancestors [0 .. split_d] | alt ancestors [alt_start .. u]
        linear_mask = ((1 << (u_offs + 1)) - 1) & 0xFFFF
        trunk_prefix_mask = ((1 << (split_d + 1)) - 1) & 0xFFFF
        alt_rel = tl.maximum(u_offs - alt_start, 0)
        alt_branch_mask = (((1 << (alt_rel + 1)) - 1) << alt_start) & 0xFFFF
        is_alt_node = use_tree & (u_offs >= alt_start) & (u_offs < alt_start + eff_alt)
        node_mask = tl.where(
            is_alt_node, trunk_prefix_mask | alt_branch_mask, linear_mask
        )

        if HAS_DEAD_CUT:
            if use_tree:
                is_live_u = (u_offs <= live_trunk) | is_alt_node
                tl.store(
                    is_padding_ptr + q_start + u_offs,
                    tl.where(is_live_u, 0, 1).to(tl.uint8),
                    mask=in_q,
                )
                eff_cut = tl.maximum(live_trunk, split_d + eff_alt)
                tl.store(dead_cut_ptr + req, eff_cut)

        tl.store(
            tree_mask_ptr + q_start + u_offs,
            node_mask.to(tl.uint16),
            mask=in_q,
        )

        # Update RoPE & Gumbel positions to prefix_len + tree_depth(u) on pure decode.
        anc_count = _popcount_u16_dev(node_mask)
        depth_pos = (computed + anc_count - 1).to(tl.int64)
        tl.store(
            positions_ptr + q_start + u_offs,
            depth_pos,
            mask=in_q & is_pure_decode,
        )

        # Build flattened verification edge tables [l_start .. l_start + l_len - 1].
        in_l = u_offs < l_len
        # Default linear edges: u -> u + 1 up to live_trunk / live_linear, plus alt branch.
        next_u = u_offs + 1
        has_next_primary = is_pure_decode & (
            tl.where(
                use_tree,
                ((u_offs < live_trunk) | ((u_offs >= alt_start) & (next_u < alt_start + eff_alt))),
                next_u <= live_linear,
            )
        )
        safe_next_tok_idx = q_start + tl.minimum(next_u, tl.maximum(q_len - 1, 0))
        next_tok = tl.load(input_ids_ptr + safe_next_tok_idx, mask=in_l, other=-1)
        p_tok = tl.where(has_next_primary, next_tok, -1)
        p_row = tl.where(has_next_primary, next_u, -1)

        safe_alt_tok_idx = q_start + tl.minimum(alt_start, tl.maximum(q_len - 1, 0))
        alt_tok0 = tl.load(input_ids_ptr + safe_alt_tok_idx)
        # Hardware-enforce alt_tok0 != p_tok so c2 != c1 holds unconditionally.
        is_split_node = (
            use_tree
            & (u_offs == split_d)
            & (eff_alt > 0)
            & (alt_tok0 >= 0)
            & (alt_tok0 != p_tok)
        )
        a_tok = tl.where(is_split_node, alt_tok0, -1)
        a_row = tl.where(is_split_node, alt_start, -1)

        tl.store(next_primary_ptr + l_start + u_offs, p_tok, mask=in_l)
        tl.store(next_primary_row_ptr + l_start + u_offs, p_row, mask=in_l)
        tl.store(next_alt_ptr + l_start + u_offs, a_tok, mask=in_l)
        tl.store(next_alt_row_ptr + l_start + u_offs, a_row, mask=in_l)


@triton.jit
def _pair_row_first_argmax(
    pairs_ptr,
    row_idx,
    pairs_stride,
    valid,
    PAIR_WIDTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
):
    base = pairs_ptr + tl.cast(row_idx, tl.int64) * pairs_stride
    best_v = tl.load(base + 0, mask=valid, other=0.0)
    best_i = tl.load(base + 1, mask=valid, other=0.0).to(tl.int32)
    for r in tl.static_range(1, TP_SIZE):
        v_r = tl.load(base + r * PAIR_WIDTH + 0, mask=valid, other=0.0)
        i_r = tl.load(base + r * PAIR_WIDTH + 1, mask=valid, other=0.0).to(tl.int32)
        a_nan = best_v != best_v
        b_nan = v_r != v_r
        keep = (a_nan & ((~b_nan) | (best_i < i_r))) | (
            (~a_nan)
            & (~b_nan)
            & ((best_v > v_r) | ((best_v == v_r) & (best_i < i_r)))
        )
        best_v = tl.where(keep, best_v, v_r)
        best_i = tl.where(keep, best_i, i_r)
    return best_i.to(tl.int64)


@triton.jit
def _greedy_ytree_verify_kernel(
    sampled_ptr,            # int64 [num_reqs, sampled_stride]
    sampled_stride,
    num_sampled_ptr,        # int32 [num_reqs]
    accepted_nodes_ptr,     # int32 [num_reqs, nodes_stride]
    nodes_stride,
    alt_branch_won_ptr,     # int32 [num_reqs]
    pairs_ptr,              # float32 [total_logits, PAIR_WIDTH * TP_SIZE]
    pairs_stride,
    next_primary_ptr,       # int32 [total_logits]
    next_primary_row_ptr,   # int32 [total_logits]
    next_alt_ptr,           # int32 [total_logits]
    next_alt_row_ptr,       # int32 [total_logits]
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    MAX_DEPTH: tl.constexpr,
    PAIR_WIDTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
):
    """Shard-pair T=0 greedy verification over Y-Tree edges (16-byte/rank pairs,
    zero full-vocab all-to-all or stats launches)."""
    req = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + req)
    end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = end - start
    max_node = tl.maximum(n_nodes - 1, 0)

    cur = tl.zeros((), dtype=tl.int32)
    acc = tl.zeros((), dtype=tl.int32)
    took_alt = tl.zeros((), dtype=tl.int32)
    alive = n_nodes > 0
    tl.store(accepted_nodes_ptr + req * nodes_stride + 0, 0)

    for _ in tl.static_range(0, MAX_DEPTH):
        safe_cur = tl.minimum(cur, max_node)
        g_cur = start + safe_cur
        p_tok = tl.load(next_primary_ptr + g_cur, mask=alive, other=-1).to(tl.int64)
        p_row = tl.load(next_primary_row_ptr + g_cur, mask=alive, other=-1)
        a_tok = tl.load(next_alt_ptr + g_cur, mask=alive, other=-1).to(tl.int64)
        a_row = tl.load(next_alt_row_ptr + g_cur, mask=alive, other=-1)
        tgt = _pair_row_first_argmax(
            pairs_ptr, g_cur, pairs_stride, alive, PAIR_WIDTH, TP_SIZE
        )
        take_p = alive & (p_tok >= 0) & (p_row > cur) & (tgt == p_tok)
        take_a = (
            alive
            & (~take_p)
            & (a_tok >= 0)
            & (a_row > cur)
            & (a_tok != p_tok)
            & (tgt == a_tok)
        )
        emit_tok = tl.where(take_p, p_tok, tl.where(take_a, a_tok, tgt))
        tl.store(sampled_ptr + req * sampled_stride + acc, emit_tok, mask=alive)
        step_ok = take_p | take_a
        next_cur = tl.where(take_p, p_row, tl.where(take_a, a_row, cur))
        next_acc = tl.where(step_ok, acc + 1, acc)
        tl.store(
            accepted_nodes_ptr + req * nodes_stride + next_acc,
            next_cur,
            mask=step_ok,
        )
        cur = next_cur
        acc = next_acc
        took_alt = tl.where(take_a, 1, took_alt)
        alive = step_ok

    safe_leaf = tl.minimum(cur, max_node)
    tgt_leaf = _pair_row_first_argmax(
        pairs_ptr, start + safe_leaf, pairs_stride, alive, PAIR_WIDTH, TP_SIZE
    )
    tl.store(sampled_ptr + req * sampled_stride + acc, tgt_leaf, mask=alive)
    tl.store(num_sampled_ptr + req, acc + 1)
    tl.store(alt_branch_won_ptr + req, took_alt)


@triton.jit
def _alt_cont_shard_max_kernel(
    base_ptr,               # bf16/fp32 [rows, base_stride]
    base_stride,
    bias_ptr,               # bf16/fp32 [rows, bias_stride]
    bias_stride,
    part_val_ptr,           # fp32 [rows, part_stride]
    part_idx_ptr,           # int32 [rows, part_stride]
    part_stride,
    shard_vocab,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK_V + tl.arange(0, BLOCK_V)
    m = offs < shard_vocab
    b_val = tl.load(
        base_ptr + row.to(tl.int64) * base_stride + offs,
        mask=m,
        other=-float("inf"),
    ).to(tl.float32)
    m_val = tl.load(
        bias_ptr + row.to(tl.int64) * bias_stride + offs,
        mask=m,
        other=0.0,
    ).to(tl.float32)
    scores = tl.where(m, b_val + m_val, -float("inf"))
    max_val, local_arg = tl.max(scores, axis=0, return_indices=True)
    tl.store(part_val_ptr + row * part_stride + blk, max_val)
    tl.store(part_idx_ptr + row * part_stride + blk, blk * BLOCK_V + local_arg)


@triton.jit
def _alt_cont_shard_reduce_kernel(
    part_val_ptr,
    part_idx_ptr,
    part_stride,
    pairs_ptr,              # fp32 [rows, 4]
    pairs_stride,
    num_parts,
    vocab_start,
    PART_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, PART_BLOCK)
    m = offs < num_parts
    vals = tl.load(part_val_ptr + row * part_stride + offs, mask=m, other=-float("inf"))
    idxs = tl.load(part_idx_ptr + row * part_stride + offs, mask=m, other=0x3FFFFFFF)
    max_val, best_pos = tl.max(vals, axis=0, return_indices=True)
    best_idx = tl.sum(tl.where(offs == best_pos, idxs, 0), axis=0)
    out_base = pairs_ptr + row * pairs_stride
    tl.store(out_base + 0, max_val)
    tl.store(out_base + 1, (vocab_start + best_idx).to(tl.float32))
    tl.store(out_base + 2, 0.0)
    tl.store(out_base + 3, 0.0)


@triton.jit
def _alt_cont_select_kernel(
    gathered_pairs_ptr,     # fp32 [cols, PAIR_WIDTH * TP_SIZE]
    pairs_stride,
    out_cont_ptr,           # int64 [1, out_stride]
    cols,
    NUM_STEPS: tl.constexpr,
    PAIR_WIDTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
):
    for c in tl.static_range(0, NUM_STEPS):
        in_c = c < cols
        tok = _pair_row_first_argmax(
            gathered_pairs_ptr, c, pairs_stride, in_c, PAIR_WIDTH, TP_SIZE
        )
        tl.store(out_cont_ptr + c, tl.where(in_c, tok, 0))


@triton.jit
def _restore_positions_and_compact_rows_kernel(
    positions_ptr,          # int64 [num_tokens] (in/out: restored to linear prefix_len + j)
    query_start_loc_ptr,    # int32 [num_reqs + 1]
    prefix_lens_ptr,        # int32 [num_reqs]
    num_sampled_ptr,        # int32 [num_reqs]
    accepted_nodes_ptr,     # int32 [num_reqs, nodes_stride]
    nodes_stride,
    alt_branch_won_ptr,     # int32 [num_reqs]
    ptr0: tl.int64,
    ptr1: tl.int64,
    ptr2: tl.int64,
    ptr3: tl.int64,
    stride0: tl.int64,
    stride1: tl.int64,
    stride2: tl.int64,
    stride3: tl.int64,
    hidden_size,
    num_mats,
    MAX_Q: tl.constexpr,
    MAX_COMMIT_STEPS: tl.constexpr,
    HIDDEN_BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    mat_id = tl.program_id(1)

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    q_len = q_end - q_start
    prefix_len = tl.load(prefix_lens_ptr + req)

    if mat_id == 0:
        j_offs = tl.arange(0, MAX_Q)
        tl.store(
            positions_ptr + q_start + j_offs,
            (prefix_len + j_offs).to(tl.int64),
            mask=j_offs < q_len,
        )

    if (mat_id >= num_mats) | (tl.load(alt_branch_won_ptr + req) == 0):
        return

    raw_ptr = tl.where(
        mat_id == 0,
        ptr0,
        tl.where(mat_id == 1, ptr1, tl.where(mat_id == 2, ptr2, ptr3)),
    )
    row_stride = tl.where(
        mat_id == 0,
        stride0,
        tl.where(mat_id == 1, stride1, tl.where(mat_id == 2, stride2, stride3)),
    )
    base_ptr = tl.cast(raw_ptr, tl.pointer_type(tl.bfloat16))
    acc_drafts = tl.load(num_sampled_ptr + req) - 1

    for k in range(1, MAX_COMMIT_STEPS):
        if k <= acc_drafts:
            u_k = tl.load(accepted_nodes_ptr + req * nodes_stride + k)
            if u_k > k:
                src_row = base_ptr + (q_start + u_k).to(tl.int64) * row_stride
                dst_row = base_ptr + (q_start + k).to(tl.int64) * row_stride
                for col0 in range(0, hidden_size, HIDDEN_BLOCK):
                    cols = col0 + tl.arange(0, HIDDEN_BLOCK)
                    m = cols < hidden_size
                    vals = tl.load(src_row + cols, mask=m, other=0.0)
                    tl.store(dst_row + cols, vals, mask=m)


@triton.jit
def _compact_logprob_rows_kernel(
    logits_ptr,             # float32 [total_logits, logits_stride]
    logits_stride,
    vocab_size,
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    num_sampled_ptr,        # int32 [num_reqs]
    accepted_nodes_ptr,     # int32 [num_reqs, nodes_stride]
    nodes_stride,
    alt_branch_won_ptr,     # int32 [num_reqs]
    MAX_COMMIT_STEPS: tl.constexpr,
    VOCAB_BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    if tl.load(alt_branch_won_ptr + req) == 0:
        return
    blk = tl.program_id(1)
    cols = blk * VOCAB_BLOCK + tl.arange(0, VOCAB_BLOCK)
    m = cols < vocab_size

    l_start = tl.load(cu_num_logits_ptr + req).to(tl.int64)
    n_samp = tl.load(num_sampled_ptr + req)
    # Include k = n_samp - 1 (bonus/resampled token at terminal_row = l_start + accepted_nodes[req, acc]).
    for k in range(1, MAX_COMMIT_STEPS + 1):
        if k < n_samp:
            u_k = tl.load(accepted_nodes_ptr + req * nodes_stride + k).to(tl.int64)
            if u_k > k:
                vals = tl.load(
                    logits_ptr + (l_start + u_k) * logits_stride + cols,
                    mask=m,
                    other=0.0,
                )
                tl.store(
                    logits_ptr + (l_start + k) * logits_stride + cols,
                    vals,
                    mask=m,
                )


class YTreeManager:
    """Manages persistent GPU buffers for 1-Split Dynamic Y-Tree drafting & verify."""

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        num_draft_steps: int,
        device: torch.device,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.num_draft_steps = num_draft_steps
        self.device = device

        self.req_disallow_tree = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self.req_disallow_tree_np = np.zeros(max_num_reqs, dtype=np.bool_)
        self._base_disallow_tree_np = np.zeros(max_num_reqs, dtype=np.bool_)
        self._forced_disallow_slots: set[int] = set()
        self._pending_disallow_writes: dict[int, int] = {}
        self._pending_tree_slots: set[int] = set()

        self.req_has_tree = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.req_split_depth = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self.req_trunk_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.req_alt_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)

        self.next_primary = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )
        self.next_primary_row = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )
        self.next_alt = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )
        self.next_alt_row = torch.full(
            (max_num_tokens,), -1, dtype=torch.int32, device=device
        )
        self.prefix_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self._alt_cont_buf = torch.zeros(
            (1, max(1, num_draft_steps)), dtype=torch.int64, device=device
        )
        self._alt_part_val = torch.empty((4, 64), dtype=torch.float32, device=device)
        self._alt_part_idx = torch.empty((4, 64), dtype=torch.int32, device=device)
        self._alt_pairs = torch.empty((4, 4), dtype=torch.float32, device=device)
        self._obs_idx_buf = torch.empty(max_num_reqs, dtype=torch.int64, device=device)
        self._neg_one_buf = torch.full(
            (max_num_reqs,), -1, dtype=torch.int64, device=device
        )
        self._pending_clears: list[int] = []

    def add_request(self, req_idx: int, disallow_tree: bool = False) -> None:
        flag = bool(disallow_tree)
        self._base_disallow_tree_np[req_idx] = flag
        self._forced_disallow_slots.discard(req_idx)
        self.req_disallow_tree_np[req_idx] = flag
        self._pending_clears.append(req_idx)
        self._pending_disallow_writes[req_idx] = 1 if flag else 0
        self._pending_tree_slots.discard(req_idx)

    def set_forced_disallow_requests(self, req_indices: set[int]) -> bool:
        """Dynamically disable Y-Tree for slots entering forced thinking end
        (and restore base eligibility when unforced), identically on all ranks."""
        if not req_indices and not self._forced_disallow_slots:
            return False
        newly_forced = req_indices - self._forced_disallow_slots
        unforced = self._forced_disallow_slots - req_indices
        if not newly_forced and not unforced:
            return False
        self._forced_disallow_slots = set(req_indices)
        for req_idx in newly_forced:
            self.req_disallow_tree_np[req_idx] = True
            self._pending_clears.append(req_idx)
            self._pending_disallow_writes[req_idx] = 1
            self._pending_tree_slots.discard(req_idx)
        for req_idx in unforced:
            base_flag = bool(self._base_disallow_tree_np[req_idx])
            self.req_disallow_tree_np[req_idx] = base_flag
            self._pending_disallow_writes[req_idx] = 1 if base_flag else 0
        return True

    def apply_staged_writes(self) -> None:
        if self._pending_clears:
            idx = torch.tensor(
                self._pending_clears, dtype=torch.int64, device=self.device
            )
            self.req_has_tree.index_fill_(0, idx, 0)
            self._pending_clears.clear()
        if self._pending_disallow_writes:
            items = list(self._pending_disallow_writes.items())
            self._pending_disallow_writes.clear()
            d_idx = torch.tensor(
                [k for k, _ in items], dtype=torch.int64, device=self.device
            )
            d_val = torch.tensor(
                [v for _, v in items], dtype=torch.int32, device=self.device
            )
            self.req_disallow_tree.index_copy_(0, d_idx, d_val)

    def any_disallowed(self, idx_mapping_np: np.ndarray) -> bool:
        if idx_mapping_np.size == 0:
            return False
        valid = idx_mapping_np[idx_mapping_np >= 0]
        if valid.size == 0:
            return False
        return bool(np.any(self.req_disallow_tree_np[valid]))

    def all_disallowed(self, idx_mapping_np: np.ndarray) -> bool:
        if idx_mapping_np.size == 0:
            return True
        valid = idx_mapping_np[idx_mapping_np >= 0]
        if valid.size == 0:
            return True
        return bool(np.all(self.req_disallow_tree_np[valid]))

    def clear_batch_trees(
        self,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray | None = None,
    ) -> None:
        """Consume any pending req_has_tree flags on steps that bypass Y-Tree
        verification (e.g. C >= 2, prefill join, or structured output) so a
        prior step's tree flag can never leak onto later linear drafts."""
        if idx_mapping_np is not None:
            if not self._pending_tree_slots:
                return
            overlap = [
                int(s)
                for s in idx_mapping_np
                if int(s) >= 0 and int(s) in self._pending_tree_slots
            ]
            if not overlap:
                return
            if all(int(s) >= 0 for s in idx_mapping_np):
                self.req_has_tree.index_fill_(0, idx_mapping, 0)
            else:
                clear_idx = torch.tensor(
                    overlap, dtype=torch.int64, device=self.device
                )
                self.req_has_tree.index_fill_(0, clear_idx, 0)
            self._pending_tree_slots.difference_update(overlap)
        elif idx_mapping.numel() > 0:
            self.req_has_tree.index_fill_(0, idx_mapping, 0)
            self._pending_tree_slots.clear()

    def mask_obs_idx_mapping(
        self,
        idx_mapping: torch.Tensor,
        alt_branch_won: torch.Tensor,
    ) -> torch.Tensor:
        n = int(idx_mapping.shape[0])
        if self._obs_idx_buf.dtype != idx_mapping.dtype:
            self._obs_idx_buf = torch.empty(
                self.max_num_reqs, dtype=idx_mapping.dtype, device=self.device
            )
            self._neg_one_buf = torch.full(
                (self.max_num_reqs,), -1, dtype=idx_mapping.dtype, device=self.device
            )
        out = self._obs_idx_buf[:n]
        torch.where(alt_branch_won[:n] > 0, self._neg_one_buf[:n], idx_mapping, out=out)
        return out

    def compute_alt_cont_from_shards(
        self,
        base_slice: torch.Tensor,
        bias_slice: torch.Tensor,
        vocab_start: int,
        shard_vocab: int,
        tp_size: int,
        all_gather_last_fn,
    ) -> torch.Tensor:
        """Zero-alloc BF16 Triton reduction for C=1 1-step Markov continuation."""
        cols = int(base_slice.shape[0])
        block_v = 4096
        num_parts = (shard_vocab + block_v - 1) // block_v
        assert num_parts <= self._alt_part_val.shape[1]
        _alt_cont_shard_max_kernel[(cols, num_parts)](
            base_slice,
            base_slice.stride(0),
            bias_slice,
            bias_slice.stride(0),
            self._alt_part_val,
            self._alt_part_idx,
            self._alt_part_val.stride(0),
            shard_vocab,
            BLOCK_V=block_v,
        )
        pairs = self._alt_pairs[:cols]
        _alt_cont_shard_reduce_kernel[(cols,)](
            self._alt_part_val,
            self._alt_part_idx,
            self._alt_part_val.stride(0),
            pairs,
            pairs.stride(0),
            num_parts,
            int(vocab_start),
            PART_BLOCK=triton.next_power_of_2(num_parts),
        )
        return self.compute_alt_cont_from_pairs(cols, tp_size, all_gather_last_fn)

    def compute_alt_cont_from_pairs(
        self,
        cols: int,
        tp_size: int,
        all_gather_last_fn,
    ) -> torch.Tensor:
        """Select 1-step C=1 Markov continuation winners from pre-reduced `_alt_pairs[:cols]`."""
        pairs = self._alt_pairs[:cols]
        gathered = all_gather_last_fn(pairs) if tp_size > 1 else pairs
        _alt_cont_select_kernel[(1,)](
            gathered,
            gathered.stride(0),
            self._alt_cont_buf,
            cols,
            NUM_STEPS=self.num_draft_steps,
            PAIR_WIDTH=4,
            TP_SIZE=int(tp_size),
        )
        return self._alt_cont_buf

    def propose_from_dspark(
        self,
        draft_tokens: torch.Tensor,
        runner_up_tokens: torch.Tensor,
        top2_margins: torch.Tensor,
        confidence_probs: torch.Tensor,
        idx_mapping: torch.Tensor,
        total_len_gpu: torch.Tensor,
        temperature_gpu: torch.Tensor,
        alt_cont_tokens: torch.Tensor | None = None,
        idx_mapping_np: np.ndarray | None = None,
        has_structured_output_reqs: bool = False,
    ) -> None:
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs == 0:
            return
        if (
            has_structured_output_reqs
            or num_reqs > spark_ytree_max_reqs()
            or self.num_draft_steps < 3
            or (idx_mapping_np is not None and self.any_disallowed(idx_mapping_np))
        ):
            self.clear_batch_trees(idx_mapping, idx_mapping_np)
            return
        tau_s = min(max(spark_ytree_tau_split(), 1e-4), 1.0 - 1e-4)
        logit_tau = math.log(tau_s / (1.0 - tau_s))
        has_cont = 1 if alt_cont_tokens is not None else 0
        cont_buf = alt_cont_tokens if alt_cont_tokens is not None else self._alt_cont_buf
        _propose_ytree_1split_kernel[(num_reqs,)](
            draft_tokens,
            draft_tokens.stride(0),
            runner_up_tokens,
            runner_up_tokens.stride(0),
            top2_margins,
            top2_margins.stride(0),
            confidence_probs,
            confidence_probs.stride(0),
            cont_buf,
            cont_buf.stride(0),
            has_cont,
            idx_mapping,
            total_len_gpu,
            temperature_gpu,
            self.req_disallow_tree,
            self.req_has_tree,
            self.req_split_depth,
            self.req_trunk_len,
            self.req_alt_len,
            num_reqs,
            float(logit_tau),
            float(spark_ytree_min_alt_utility_t0()),
            float(spark_ytree_min_alt_utility_t1()),
            NUM_DRAFT_STEPS=self.num_draft_steps,
        )
        if idx_mapping_np is not None:
            for s in idx_mapping_np:
                si = int(s)
                if si >= 0 and not self.req_disallow_tree_np[si]:
                    self._pending_tree_slots.add(si)
        else:
            self._pending_tree_slots.update(range(self.max_num_reqs))

    def mask_copy_overrides(
        self,
        idx_mapping: torch.Tensor,
        copy_int_state: torch.Tensor,
    ) -> None:
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs == 0:
            return
        _mask_copy_overrides_kernel[(num_reqs,)](
            idx_mapping,
            copy_int_state,
            copy_int_state.stride(0),
            self.req_has_tree,
        )

    def prepare_batch(
        self,
        input_batch: object,
        num_computed_gpu: torch.Tensor,
        prefill_len_gpu: torch.Tensor,
        dead_row_cut: torch.Tensor | None = None,
    ) -> YTreeBatch | None:
        tree_mask = getattr(input_batch, "tree_mask", None)
        if tree_mask is None:
            return None
        num_reqs = int(input_batch.num_reqs)
        num_tokens_padded = int(input_batch.num_tokens_after_padding)
        total_logits = int(input_batch.logits_indices.shape[0])
        if num_reqs == 0 or num_tokens_padded > YTREE_MAX_TOKENS:
            return None

        idx_np = getattr(input_batch, "idx_mapping_np", None)
        force_linear = (
            1
            if (
                bool(getattr(input_batch, "has_structured_output_reqs", False))
                or (idx_np is not None and self.any_disallowed(idx_np))
            )
            else 0
        )

        is_pad = getattr(input_batch, "is_padding", None)
        has_dead_cut = dead_row_cut is not None and is_pad is not None
        is_pad_u8 = is_pad.view(torch.uint8) if has_dead_cut else tree_mask
        dead_cut_arg = dead_row_cut if has_dead_cut else self.prefix_lens

        _prepare_ytree_batch_kernel[(1,)](
            tree_mask,
            input_batch.positions,
            input_batch.input_ids,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            num_computed_gpu,
            prefill_len_gpu,
            self.req_disallow_tree,
            self.req_has_tree,
            self.req_split_depth,
            self.req_trunk_len,
            self.req_alt_len,
            self.next_primary,
            self.next_primary_row,
            self.next_alt,
            self.next_alt_row,
            self.prefix_lens,
            is_pad_u8,
            dead_cut_arg,
            force_linear,
            num_reqs,
            num_tokens_padded,
            HAS_DEAD_CUT=has_dead_cut,
            MAX_Q=YTREE_MAX_TOKENS,
        )
        if idx_np is not None and self._pending_tree_slots:
            self._pending_tree_slots.difference_update(
                int(s) for s in idx_np if int(s) >= 0
            )
        if force_linear or input_batch.has_prefill or input_batch.num_draft_tokens <= 0:
            return None
        return YTreeBatch(
            tree_mask=tree_mask,
            next_primary=self.next_primary[:total_logits],
            next_primary_row=self.next_primary_row[:total_logits],
            next_alt=self.next_alt[:total_logits],
            next_alt_row=self.next_alt_row[:total_logits],
            prefix_lens=self.prefix_lens[:num_reqs],
            max_tree_nodes=YTREE_MAX_TOKENS,
            max_tree_depth=self.num_draft_steps,
        )

    def greedy_verify(
        self,
        pairs: torch.Tensor,
        ytree_batch: YTreeBatch,
        cu_num_logits: torch.Tensor,
        tp_size: int,
        pair_width: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast T=0 greedy Y-Tree verification directly over 16-byte shard argmax pairs."""
        num_reqs = int(cu_num_logits.shape[0] - 1)
        max_depth = int(ytree_batch.max_tree_depth)
        sampled = cu_num_logits.new_empty((num_reqs, max_depth + 1), dtype=torch.int64)
        num_sampled = cu_num_logits.new_empty((num_reqs,), dtype=torch.int32)
        accepted_nodes = cu_num_logits.new_empty(
            (num_reqs, max_depth + 1), dtype=torch.int32
        )
        alt_branch_won = cu_num_logits.new_empty((num_reqs,), dtype=torch.int32)
        if num_reqs > 0:
            _greedy_ytree_verify_kernel[(num_reqs,)](
                sampled,
                sampled.stride(0),
                num_sampled,
                accepted_nodes,
                accepted_nodes.stride(0),
                alt_branch_won,
                pairs,
                pairs.stride(0),
                ytree_batch.next_primary,
                ytree_batch.next_primary_row,
                ytree_batch.next_alt,
                ytree_batch.next_alt_row,
                cu_num_logits,
                MAX_DEPTH=max_depth,
                PAIR_WIDTH=pair_width,
                TP_SIZE=int(tp_size),
            )
        return sampled, num_sampled, accepted_nodes, alt_branch_won

    def compact_post_verify(
        self,
        input_batch: object,
        prefix_lens: torch.Tensor,
        num_sampled: torch.Tensor,
        accepted_nodes: torch.Tensor,
        alt_branch_won: torch.Tensor,
        hidden_states: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> None:
        num_reqs = int(input_batch.num_reqs)
        if num_reqs == 0:
            return
        mats: list[torch.Tensor] = []
        if hidden_states is not None and hidden_states.dtype == torch.bfloat16:
            mats.append(hidden_states)
        if aux_hidden_states:
            for t in aux_hidden_states:
                if isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16:
                    mats.append(t)
        hidden_size = int(mats[0].shape[-1]) if mats else 0
        # Pass matrix pointers/strides as scalar int64 arguments (0 per-step H2D allocs).
        n_total = len(mats)
        if n_total == 0:
            _restore_positions_and_compact_rows_kernel[(num_reqs, 1)](
                input_batch.positions,
                input_batch.query_start_loc,
                prefix_lens,
                num_sampled,
                accepted_nodes,
                accepted_nodes.stride(0),
                alt_branch_won,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                MAX_Q=YTREE_MAX_TOKENS,
                MAX_COMMIT_STEPS=self.num_draft_steps + 1,
                HIDDEN_BLOCK=512,
            )
            return
        for offset in range(0, n_total, 4):
            chunk = mats[offset : offset + 4]
            c_len = len(chunk)
            p0 = chunk[0].data_ptr() if c_len > 0 else 0
            p1 = chunk[1].data_ptr() if c_len > 1 else 0
            p2 = chunk[2].data_ptr() if c_len > 2 else 0
            p3 = chunk[3].data_ptr() if c_len > 3 else 0
            s0 = chunk[0].stride(0) if c_len > 0 else 0
            s1 = chunk[1].stride(0) if c_len > 1 else 0
            s2 = chunk[2].stride(0) if c_len > 2 else 0
            s3 = chunk[3].stride(0) if c_len > 3 else 0
            # Restore positions only on the first chunk (offset == 0).
            _restore_positions_and_compact_rows_kernel[(num_reqs, c_len)](
                input_batch.positions,
                input_batch.query_start_loc,
                prefix_lens,
                num_sampled,
                accepted_nodes,
                accepted_nodes.stride(0),
                alt_branch_won,
                p0,
                p1,
                p2,
                p3,
                s0,
                s1,
                s2,
                s3,
                hidden_size,
                c_len,
                MAX_Q=YTREE_MAX_TOKENS,
                MAX_COMMIT_STEPS=self.num_draft_steps + 1,
                HIDDEN_BLOCK=512,
            )

    def compact_logprob_rows(
        self,
        logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_sampled: torch.Tensor,
        accepted_nodes: torch.Tensor,
        alt_branch_won: torch.Tensor,
    ) -> None:
        num_reqs = int(num_sampled.shape[0])
        if num_reqs == 0 or logits.numel() == 0:
            return
        vocab_size = int(logits.shape[1])
        v_blk = 1024
        grid_y = (vocab_size + v_blk - 1) // v_blk
        _compact_logprob_rows_kernel[(num_reqs, grid_y)](
            logits,
            logits.stride(0),
            vocab_size,
            cu_num_logits,
            num_sampled,
            accepted_nodes,
            accepted_nodes.stride(0),
            alt_branch_won,
            MAX_COMMIT_STEPS=self.num_draft_steps,
            VOCAB_BLOCK=v_blk,
        )

    def warmup_extra_kernels(self, vocab_size: int = 1024) -> None:
        """Pre-compile the HAS_DEAD_CUT=True prepare specialization and the
        on-demand logprobs row-compaction kernel on scratch tensors so cold
        caches never trigger post-startup Triton JIT compilation."""
        dev = self.device
        per_req = self.num_draft_steps + 1
        tree_mask = torch.ones(YTREE_MAX_TOKENS, dtype=torch.uint16, device=dev)
        positions = torch.zeros(YTREE_MAX_TOKENS, dtype=torch.int64, device=dev)
        input_ids = torch.zeros(YTREE_MAX_TOKENS, dtype=torch.int32, device=dev)
        is_pad = torch.zeros(YTREE_MAX_TOKENS, dtype=torch.uint8, device=dev)
        num_comp = torch.ones(self.max_num_reqs, dtype=torch.int32, device=dev)
        pref_len = torch.ones(self.max_num_reqs, dtype=torch.int32, device=dev)
        disallow_scratch = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=dev)
        has_tree = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=dev)
        split_scratch = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=dev)
        trunk_scratch = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=dev)
        alt_scratch = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=dev)
        for n_reqs in range(1, spark_ytree_max_reqs() + 1):
            q_loc = torch.arange(
                0, (n_reqs + 1) * per_req, per_req, dtype=torch.int32, device=dev
            )
            idx_map = torch.arange(n_reqs, dtype=torch.int64, device=dev)
            dead_cut = torch.full((n_reqs,), self.num_draft_steps, dtype=torch.int32, device=dev)
            _prepare_ytree_batch_kernel[(1,)](
                tree_mask,
                positions,
                input_ids,
                q_loc,
                q_loc,
                idx_map,
                num_comp,
                pref_len,
                disallow_scratch,
                has_tree,
                split_scratch,
                trunk_scratch,
                alt_scratch,
                self.next_primary,
                self.next_primary_row,
                self.next_alt,
                self.next_alt_row,
                self.prefix_lens,
                is_pad,
                dead_cut,
                0,
                n_reqs,
                n_reqs * per_req,
                HAS_DEAD_CUT=True,
                MAX_Q=YTREE_MAX_TOKENS,
            )
            if self.num_draft_steps >= 3:
                drafts_w = torch.zeros(
                    (n_reqs, self.num_draft_steps), dtype=torch.int64, device=dev
                )
                margins_w = torch.full(
                    (n_reqs, self.num_draft_steps), 10.0, dtype=torch.float32, device=dev
                )
                confs_w = torch.ones(
                    (n_reqs, self.num_draft_steps), dtype=torch.float32, device=dev
                )
                temps_w = torch.ones(self.max_num_reqs, dtype=torch.float32, device=dev)
                _propose_ytree_1split_kernel[(n_reqs,)](
                    drafts_w,
                    drafts_w.stride(0),
                    drafts_w,
                    drafts_w.stride(0),
                    margins_w,
                    margins_w.stride(0),
                    confs_w,
                    confs_w.stride(0),
                    self._alt_cont_buf,
                    self._alt_cont_buf.stride(0),
                    0,
                    idx_map,
                    num_comp,
                    temps_w,
                    disallow_scratch,
                    has_tree,
                    split_scratch,
                    trunk_scratch,
                    alt_scratch,
                    n_reqs,
                    0.0,
                    0.5,
                    0.5,
                    NUM_DRAFT_STEPS=self.num_draft_steps,
                )
        lp_logits = torch.zeros((per_req, min(vocab_size, 2048)), dtype=torch.float32, device=dev)
        cu_lp = torch.tensor([0, per_req], dtype=torch.int32, device=dev)
        n_samp = torch.ones(1, dtype=torch.int32, device=dev)
        acc_nodes = torch.zeros((1, per_req), dtype=torch.int32, device=dev)
        alt_won = torch.zeros(1, dtype=torch.int32, device=dev)
        self.compact_logprob_rows(lp_logits, cu_lp, n_samp, acc_nodes, alt_won)
