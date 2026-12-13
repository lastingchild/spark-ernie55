# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-place KV slot compaction for accepted non-trunk branches in ERNIE 5.5 Y-Tree verify."""

from __future__ import annotations

from typing import Any

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _compact_accepted_tree_kv_kernel(
    seg_addrs_ptr,          # int64 [num_segs]: base GPU byte address of each KV layer view
    seg_block_strides_ptr,  # int64 [num_segs]: physical kernel-block stride in int32 words
    seg_page_sizes_ptr,     # int32 [num_segs]: tokens per kernel block (256 for HCA/DSpark, 64 for DSA)
    seg_body_words_ptr,     # int32 [num_segs]: body int32 words/tok (144=576B, 128=512B, 164=656B, 32=128B, 16=64B)
    seg_footer_words_ptr,   # int32 [num_segs]: footer int32 words/tok (2=8B, 4=16B, 0=0B, 1=4B)
    seg_footer_base_ptr,    # int32 [num_segs]: page_size * body_words offset to footer region
    block_table_ptr,        # int32 [max_reqs, bt_stride]: manager-block table (256-tok logical blocks)
    bt_stride,
    prefix_lens_ptr,        # int32 [num_reqs]: committed prefix length L before this verify step
    num_sampled_ptr,        # int32 [num_reqs]: total emitted tokens (acc_drafts + 1)
    accepted_nodes_ptr,     # int32 [num_reqs, nodes_stride]: [0, u_1, ..., u_a]
    nodes_stride,
    alt_branch_won_ptr,     # int32 [num_reqs]: 1 if any u_k > k, else 0
    MANAGER_BLOCK_SIZE: tl.constexpr,  # 256
    MAX_COMMIT_STEPS: tl.constexpr,    # 8 (covers k = 1 .. 7)
    BODY_BLOCK_WORDS: tl.constexpr,    # 256 (>= 164 = 656B // 4)
):
    req = tl.program_id(0)
    if tl.load(alt_branch_won_ptr + req) == 0:
        return

    seg = tl.program_id(1)
    base_ptr = tl.cast(tl.load(seg_addrs_ptr + seg), tl.pointer_type(tl.int32))
    blk_stride_w = tl.load(seg_block_strides_ptr + seg)
    page_size = tl.load(seg_page_sizes_ptr + seg)
    body_w = tl.load(seg_body_words_ptr + seg)
    foot_w = tl.load(seg_footer_words_ptr + seg)
    foot_base_w = tl.load(seg_footer_base_ptr + seg)

    prefix_len = tl.load(prefix_lens_ptr + req)
    acc_drafts = tl.load(num_sampled_ptr + req) - 1

    w_offs = tl.arange(0, BODY_BLOCK_WORDS)
    f_offs = tl.arange(0, 4)

    # Sequential loop over k = 1..MAX_COMMIT_STEPS-1 inside one CTA guarantees u_k > k
    # reads complete before step k+1 can overwrite slot(prefix_len + u_k).
    for k in range(1, MAX_COMMIT_STEPS):
        if k <= acc_drafts:
            u_k = tl.load(accepted_nodes_ptr + req * nodes_stride + k)
            if u_k > k:
                src_seq = prefix_len + u_k
                dst_seq = prefix_len + k

                src_mgr_blk = tl.load(
                    block_table_ptr + req * bt_stride + (src_seq // MANAGER_BLOCK_SIZE)
                )
                dst_mgr_blk = tl.load(
                    block_table_ptr + req * bt_stride + (dst_seq // MANAGER_BLOCK_SIZE)
                )

                src_global_tok = src_mgr_blk * MANAGER_BLOCK_SIZE + (
                    src_seq % MANAGER_BLOCK_SIZE
                )
                dst_global_tok = dst_mgr_blk * MANAGER_BLOCK_SIZE + (
                    dst_seq % MANAGER_BLOCK_SIZE
                )

                src_kblk = (src_global_tok // page_size).to(tl.int64)
                src_off = (src_global_tok % page_size).to(tl.int64)
                dst_kblk = (dst_global_tok // page_size).to(tl.int64)
                dst_off = (dst_global_tok % page_size).to(tl.int64)

                src_page_ptr = base_ptr + src_kblk * blk_stride_w
                dst_page_ptr = base_ptr + dst_kblk * blk_stride_w

                for w0 in range(0, body_w, BODY_BLOCK_WORDS):
                    cols = w0 + w_offs
                    b_mask = cols < body_w
                    body_vals = tl.load(
                        src_page_ptr + src_off * body_w + cols, mask=b_mask, other=0
                    )
                    tl.store(
                        dst_page_ptr + dst_off * body_w + cols, body_vals, mask=b_mask
                    )

                if foot_w > 0:
                    f_mask = f_offs < foot_w
                    foot_vals = tl.load(
                        src_page_ptr + foot_base_w + src_off * foot_w + f_offs,
                        mask=f_mask,
                        other=0,
                    )
                    tl.store(
                        dst_page_ptr + foot_base_w + dst_off * foot_w + f_offs,
                        foot_vals,
                        mask=f_mask,
                    )


@triton.jit
def _compact_accepted_tree_kv_from_slots_kernel(
    seg_addrs_ptr,          # int64 [num_segs]: base GPU byte address of each KV layer view
    seg_block_strides_ptr,  # int64 [num_segs]: physical kernel-block stride in int32 words
    seg_page_sizes_ptr,     # int32 [num_segs]: tokens per kernel block (256 or 64)
    seg_body_words_ptr,     # int32 [num_segs]: body int32 words/tok
    seg_footer_words_ptr,   # int32 [num_segs]: footer int32 words/tok (0, 1, 2, or 4)
    seg_footer_base_ptr,    # int32 [num_segs]: page_size * body_words
    seg_group_ids_ptr,      # int32 [num_segs]: KV cache group index into slot_mappings
    slot_mappings_ptr,      # int64 [num_groups, slot_stride]: precomputed physical slots
    slot_stride,
    query_start_loc_ptr,    # int32 [num_reqs + 1]: per-request query start token offset
    num_sampled_ptr,        # int32 [num_reqs]: total emitted tokens (acc_drafts + 1)
    accepted_nodes_ptr,     # int32 [num_reqs, nodes_stride]: [0, u_1, ..., u_a]
    nodes_stride,
    alt_branch_won_ptr,     # int32 [num_reqs]: 1 if any u_k > k, else 0
    MAX_COMMIT_STEPS: tl.constexpr,
    BODY_BLOCK_WORDS: tl.constexpr,
):
    req = tl.program_id(0)
    if tl.load(alt_branch_won_ptr + req) == 0:
        return

    seg = tl.program_id(1)
    gid = tl.load(seg_group_ids_ptr + seg)
    if gid < 0:
        return

    base_ptr = tl.cast(tl.load(seg_addrs_ptr + seg), tl.pointer_type(tl.int32))
    blk_stride_w = tl.load(seg_block_strides_ptr + seg)
    page_size = tl.load(seg_page_sizes_ptr + seg).to(tl.int64)
    body_w = tl.load(seg_body_words_ptr + seg)
    foot_w = tl.load(seg_footer_words_ptr + seg)
    foot_base_w = tl.load(seg_footer_base_ptr + seg)

    q_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    acc_drafts = tl.load(num_sampled_ptr + req) - 1
    group_slots_ptr = slot_mappings_ptr + gid.to(tl.int64) * slot_stride

    w_offs = tl.arange(0, BODY_BLOCK_WORDS)
    f_offs = tl.arange(0, 4)

    for k in range(1, MAX_COMMIT_STEPS):
        if k <= acc_drafts:
            u_k = tl.load(accepted_nodes_ptr + req * nodes_stride + k)
            if u_k > k:
                src_slot = tl.load(group_slots_ptr + q_start + u_k.to(tl.int64))
                dst_slot = tl.load(group_slots_ptr + q_start + k)
                if (src_slot >= 0) & (dst_slot >= 0):
                    src_kblk = src_slot // page_size
                    src_off = src_slot % page_size
                    dst_kblk = dst_slot // page_size
                    dst_off = dst_slot % page_size

                    src_page_ptr = base_ptr + src_kblk * blk_stride_w
                    dst_page_ptr = base_ptr + dst_kblk * blk_stride_w

                    for w0 in range(0, body_w, BODY_BLOCK_WORDS):
                        cols = w0 + w_offs
                        b_mask = cols < body_w
                        body_vals = tl.load(
                            src_page_ptr + src_off * body_w + cols,
                            mask=b_mask,
                            other=0,
                        )
                        tl.store(
                            dst_page_ptr + dst_off * body_w + cols,
                            body_vals,
                            mask=b_mask,
                        )

                    if foot_w > 0:
                        f_mask = f_offs < foot_w
                        foot_vals = tl.load(
                            src_page_ptr + foot_base_w + src_off * foot_w + f_offs,
                            mask=f_mask,
                            other=0,
                        )
                        tl.store(
                            dst_page_ptr + foot_base_w + dst_off * foot_w + f_offs,
                            foot_vals,
                            mask=f_mask,
                        )


class ErnieTreeKVCompactor:
    """Precomputes per-segment descriptors across ERNIE 5.5 HCA SWA (584B/528B),
    DSA 656B MLA, and DSA Indexer K (132B/68B) pools (skipping 128x C128A pools
    and draft-owned pools whose context KV is written post-verify)."""

    def __init__(
        self,
        static_forward_context: dict[str, Any],
        manager_block_size: int,
        device: torch.device,
        kv_cache_config: Any | None = None,
        draft_layer_names: set[str] | None = None,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        self.manager_block_size = manager_block_size
        name_to_gid: dict[str, int] = {}
        if kv_cache_config is not None:
            for gid, group in enumerate(kv_cache_config.kv_cache_groups):
                for ln in group.layer_names:
                    name_to_gid[ln] = gid

        addrs: list[int] = []
        strides_w: list[int] = []
        page_sizes: list[int] = []
        body_words: list[int] = []
        footer_words: list[int] = []
        footer_bases: list[int] = []
        group_ids: list[int] = []
        seen_ptr_gids: set[tuple[int, int]] = set()

        for layer_name, layer in static_forward_context.items():
            if draft_layer_names is not None and layer_name in draft_layer_names:
                continue
            if getattr(layer, "compress_ratio", 1) > 1:
                continue
            kv = getattr(layer, "kv_cache", None)
            if not isinstance(kv, torch.Tensor) or kv.numel() == 0 or not kv.is_cuda:
                continue
            ptr = kv.data_ptr()
            gid = name_to_gid.get(
                layer_name,
                name_to_gid.get(getattr(layer, "prefix", ""), -1),
            )
            if kv_cache_config is not None:
                assert gid >= 0, (
                    f"Target KV cache layer {layer_name} not found in kv_cache_groups"
                )
            # Sliding-window KV cache groups share per-block byte offsets (same
            # data_ptr) while indexing disjoint physical block IDs in
            # slot_mappings[gid]; deduplicate on (ptr, gid) so every group's
            # blocks are compacted.
            ptr_gid = (ptr, gid)
            if ptr_gid in seen_ptr_gids:
                continue
            seen_ptr_gids.add(ptr_gid)

            el = kv.element_size()
            blk_stride_bytes = kv.stride(0) * el
            assert blk_stride_bytes % 4 == 0
            assert kv[0].is_contiguous(), (
                f"Expected contiguous per-block KV slice for {layer_name}, got shape={tuple(kv.shape)} stride={kv.stride()}"
            )

            if kernel_block_sizes is not None and 0 <= gid < len(kernel_block_sizes):
                ps = int(kernel_block_sizes[gid])
                if kv.ndim >= 3 and kv.shape[1] > 1:
                    assert ps == int(kv.shape[1]), (
                        f"Kernel block size mismatch on {layer_name}: {ps} vs kv.shape[1]={kv.shape[1]}"
                    )
            elif kv.ndim >= 3 and kv.shape[1] > 1:
                ps = int(kv.shape[1])
            else:
                ps = int(getattr(layer, "block_size", manager_block_size))

            total_page_bytes = int(kv[0].numel()) * el
            assert total_page_bytes % ps == 0, (
                f"Page bytes {total_page_bytes} not divisible by page_size {ps} on {layer_name}"
            )
            bpt = total_page_bytes // ps
            if bpt == 584:
                bw, fw = 576 // 4, 8 // 4
            elif bpt == 528:
                bw, fw = 512 // 4, 16 // 4
            elif bpt in (656, 1024, 4096):
                bw, fw = bpt // 4, 0
            elif bpt in (132, 68):
                bw, fw = (bpt - 4) // 4, 1
            else:
                raise AssertionError(
                    f"Unexpected KV bytes/token={bpt} (page_size={ps}, shape={tuple(kv.shape)}) on {layer_name}"
                )

            addrs.append(ptr)
            strides_w.append(blk_stride_bytes // 4)
            page_sizes.append(ps)
            body_words.append(bw)
            footer_words.append(fw)
            footer_bases.append(ps * bw)
            group_ids.append(gid)

        self.num_segs = len(addrs)
        self.seg_addrs = torch.tensor(addrs, dtype=torch.int64, device=device)
        self.seg_strides_w = torch.tensor(strides_w, dtype=torch.int64, device=device)
        self.seg_page_sizes = torch.tensor(page_sizes, dtype=torch.int32, device=device)
        self.seg_body_words = torch.tensor(body_words, dtype=torch.int32, device=device)
        self.seg_footer_words = torch.tensor(
            footer_words, dtype=torch.int32, device=device
        )
        self.seg_footer_bases = torch.tensor(
            footer_bases, dtype=torch.int32, device=device
        )
        self.seg_group_ids = torch.tensor(group_ids, dtype=torch.int32, device=device)

    def compact(
        self,
        block_table: torch.Tensor,
        prefix_lens: torch.Tensor,
        num_sampled: torch.Tensor,
        accepted_nodes: torch.Tensor,
        alt_branch_won: torch.Tensor,
        max_commit_steps: int = 8,
    ) -> None:
        num_reqs = prefix_lens.shape[0]
        if num_reqs == 0 or self.num_segs == 0:
            return
        _compact_accepted_tree_kv_kernel[(num_reqs, self.num_segs)](
            self.seg_addrs,
            self.seg_strides_w,
            self.seg_page_sizes,
            self.seg_body_words,
            self.seg_footer_words,
            self.seg_footer_bases,
            block_table,
            block_table.stride(0),
            prefix_lens,
            num_sampled,
            accepted_nodes,
            accepted_nodes.stride(0),
            alt_branch_won,
            MANAGER_BLOCK_SIZE=self.manager_block_size,
            MAX_COMMIT_STEPS=max_commit_steps,
            BODY_BLOCK_WORDS=256,
            num_warps=4,
        )

    def compact_from_slot_mappings(
        self,
        slot_mappings: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_sampled: torch.Tensor,
        accepted_nodes: torch.Tensor,
        alt_branch_won: torch.Tensor,
        max_commit_steps: int = 8,
    ) -> None:
        num_reqs = num_sampled.shape[0]
        if num_reqs == 0 or self.num_segs == 0:
            return
        _compact_accepted_tree_kv_from_slots_kernel[(num_reqs, self.num_segs)](
            self.seg_addrs,
            self.seg_strides_w,
            self.seg_page_sizes,
            self.seg_body_words,
            self.seg_footer_words,
            self.seg_footer_bases,
            self.seg_group_ids,
            slot_mappings,
            slot_mappings.stride(0),
            query_start_loc,
            num_sampled,
            accepted_nodes,
            accepted_nodes.stride(0),
            alt_branch_won,
            MAX_COMMIT_STEPS=max_commit_steps,
            BODY_BLOCK_WORDS=256,
            num_warps=4,
        )
