#!/usr/bin/env python3
"""Pure-CPU regression checks for v0.5.6 static bug-hunt fixes.

Runs offline on a host without GPUs, vLLM, or live DGX Spark nodes.
Tests all 9 fixed bugs (10 edits across 9 files) plus py_compile and
AST/symtable checks.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import py_compile
import symtable
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent

MODIFIED_PY_FILES = [
    REPO / "overlay/vllm/v1/core/kv_cache_coordinator.py",
    REPO / "overlay/vllm/models/ernie5_5/glp.py",
    REPO / "overlay/vllm/models/ernie5_5/nvidia/model.py",
    REPO / "overlay/vllm/distributed/device_communicators/cuda_communicator.py",
    REPO / "overlay/vllm/models/ernie5_5/nvidia/nvme_offload.py",
    REPO / "overlay/vllm/v1/core/block_pool.py",
    REPO / "overlay/vllm/v1/worker/gpu/model_runner.py",
    REPO / (
        "overlay/vllm/distributed/kv_transfer/kv_connector/v1/"
        "offloading/scheduler.py"
    ),
    REPO / "overlay/vllm/entrypoints/anthropic/serving.py",
    REPO / "overlay/vllm/v1/worker/gpu/spec_decode/tilelang_rejection.py",
]


def _extract_method_node(
    tree: ast.Module, class_name: str, method_name: str
) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"Method {class_name}.{method_name} not found")


def _exec_class_subset(
    path: Path,
    class_name: str,
    method_names: list[str],
    namespace: dict[str, Any],
) -> type:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    cls_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            cls_node = node
            break
    assert cls_node is not None, f"Class {class_name} not found in {path}"
    selected = [
        item
        for item in cls_node.body
        if isinstance(item, ast.FunctionDef) and item.name in method_names
    ]
    found = {m.name for m in selected}
    missing = set(method_names) - found
    assert not missing, f"Missing methods in {class_name}: {missing}"
    mod = ast.Module(
        body=[
            ast.ClassDef(
                name=class_name,
                bases=[],
                keywords=[],
                body=selected,
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), namespace)
    return namespace[class_name]


def check_py_compile() -> None:
    for path in MODIFIED_PY_FILES:
        py_compile.compile(str(path), doraise=True)
    print(f"[PASS] py_compile ({len(MODIFIED_PY_FILES)} files)")


def check_bug1_kv_cache_coordinator() -> None:
    path = REPO / "overlay/vllm/v1/core/kv_cache_coordinator.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    fn = _extract_method_node(tree, "KVCacheCoordinator", "reset_prefix_cache")
    seg = ast.get_source_segment(source, fn) or ""
    assert "_req_last_chain_node" not in seg, (
        "stale _req_last_chain_node reference remains in reset_prefix_cache"
    )
    assert "_block_prefix_chain.clear()" in seg

    class FakePool:
        def reset_prefix_cache(self) -> bool:
            return True

    class SlidingWindowManager:
        def __init__(self) -> None:
            self.block_pool = FakePool()
            self._req_retained_blocks = {"r": [1]}
            self._req_decode_frontier_blocks = {"r": 2}
            self._block_prefix_chain = {1: (2, 3)}

    cls = _exec_class_subset(
        path,
        "KVCacheCoordinator",
        ["reset_prefix_cache"],
        {"SlidingWindowManager": SlidingWindowManager},
    )
    coord = cls()
    mgr = SlidingWindowManager()
    coord.single_type_managers = [mgr]
    assert coord.reset_prefix_cache() is True
    assert not mgr._req_retained_blocks
    assert not mgr._req_decode_frontier_blocks
    assert not mgr._block_prefix_chain
    print("[PASS] Bug #1 KVCacheCoordinator.reset_prefix_cache")


def check_bug2_glp_capture_tp_symmetry() -> None:
    glp_path = REPO / "overlay/vllm/models/ernie5_5/glp.py"

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def is_current_stream_capturing() -> bool:
            return False

    fake_torch = types.SimpleNamespace(cuda=FakeCuda())
    glp_cls = _exec_class_subset(
        glp_path,
        "GLPActivationCapture",
        ["check_armed_slot"],
        {"torch": fake_torch},
    )

    cap_rank1 = glp_cls()
    cap_rank1.is_rank0 = False
    cap_rank1._open_if_ready = lambda: (_ for _ in ()).throw(
        AssertionError("rank1 must not open control memmap")
    )
    assert cap_rank1.check_armed_slot(16) == -1

    cap_rank0 = glp_cls()
    cap_rank0.is_rank0 = True
    cap_rank0._open_if_ready = lambda: True
    cap_rank0._ctrl = [2, 0, 4]
    assert cap_rank0.check_armed_slot(16) == 2
    assert cap_rank0.check_armed_slot(1) == -1

    model_path = REPO / "overlay/vllm/models/ernie5_5/nvidia/model.py"
    model_src = model_path.read_text(encoding="utf-8")
    assert "from contextlib import nullcontext" in model_src
    assert "get_tp_group().broadcast_object(cap_slot, src=0)" in model_src
    assert "nullcontext() if cap_armed else ernie_sp_context(num_in_tokens)" in model_src
    assert "and not cap_armed" in model_src
    assert "and cap_vecs is None" not in model_src
    print("[PASS] Bug #2 GLPActivationCapture rank0 guard + model.py TP/SP symmetry")


def check_bug3_cuda_communicator() -> None:
    path = REPO / "overlay/vllm/distributed/device_communicators/cuda_communicator.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    cls_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "CudaCommunicator":
            cls_node = node
            break
    assert cls_node is not None
    method_names = [
        item.name for item in cls_node.body if isinstance(item, ast.FunctionDef)
    ]
    assert "_init_collectives" not in method_names
    assert "all_reduce_capacity_bytes" in method_names

    init_node = _extract_method_node(tree, "CudaCommunicator", "__init__")
    init_src = ast.get_source_segment(source, init_node) or ""
    for required in (
        "self.fi_ar_comm =",
        "self.fi_pcie_ipc_ar_comm =",
        "self.aiter_ar_comm =",
        "self.ca_comm =",
        "self.qr_comm =",
        "self._log_all_reduce_backend_selection()",
        "self.all2all_manager =",
    ):
        assert required in init_src, f"Missing {required} in CudaCommunicator.__init__"

    # Verify via symtable that __init__ binds all previously-amputated local
    # parameters/locals directly (zero free or unresolved references).
    top = symtable.symtable(source, str(path), "exec")
    cls_st = next(
        c for c in top.get_children() if c.get_name() == "CudaCommunicator"
    )
    init_st = next(c for c in cls_st.get_children() if c.get_name() == "__init__")
    for name in ("use_custom_allreduce", "unique_name", "tcp_store_group"):
        sym = init_st.lookup(name)
        assert sym.is_local() or sym.is_parameter(), (
            f"{name} is not local/parameter in CudaCommunicator.__init__"
        )
    unexpected_frees = [v for v in init_st.get_frees() if v != "__class__"]
    assert not unexpected_frees, f"Unexpected free vars in __init__: {unexpected_frees}"
    print("[PASS] Bug #3 CudaCommunicator.__init__ restored + symtable clean")


def check_bug4_nvme_offload_sizing() -> None:
    path = REPO / "overlay/vllm/models/ernie5_5/nvidia/nvme_offload.py"
    source = path.read_text(encoding="utf-8")
    assert 'getattr(config, "kv_cache_layout", None) in ("BLHNC", "BLNHC")' in source
    assert "nvme_bytes_to_use: int | None = None" in source
    assert "nvme_bytes_to_use=self.nvme_bytes_to_use" in source

    page_align = 4096

    def round_up(x: int, align: int) -> int:
        return ((x + align - 1) // align) * align

    def spec_num_chunks(
        nvme_bytes_to_use: int,
        kv_bytes_per_block: int,
        blocks_per_chunk: int,
        kv_cache_layout: str | None,
        group_layer_counts: list[int],
    ) -> int:
        raw_chunk_bytes = kv_bytes_per_block * blocks_per_chunk
        if kv_cache_layout in ("BLHNC", "BLNHC"):
            num_tensors_upper = 1
        else:
            num_tensors_upper = max(1, sum(group_layer_counts))
        aligned_chunk_bytes = (
            round_up(raw_chunk_bytes, page_align)
            + (num_tensors_upper - 1) * page_align
            if raw_chunk_bytes > 0
            else 0
        )
        return nvme_bytes_to_use // aligned_chunk_bytes if aligned_chunk_bytes else 0

    def worker_chunk_stride(per_tensor_chunk_bytes: list[int]) -> int:
        cur = 0
        for sz in per_tensor_chunk_bytes:
            cur += round_up(sz, page_align)
        return round_up(cur, page_align)

    budget = 128 * (1 << 30)
    # 1) BLHNC packed layout: zero chunk loss vs single-tensor round_up
    blhnc_raw = 43 * 2560
    blhnc_chunks = spec_num_chunks(budget, 2560, 43, "BLHNC", [43])
    assert blhnc_chunks == budget // round_up(blhnc_raw, page_align)
    assert blhnc_chunks * worker_chunk_stride([blhnc_raw]) <= budget

    # 2) Multi-tensor unaligned 43-layer layout (previously overshot budget)
    layer_sizes = [4097] * 43
    chunks = spec_num_chunks(budget, sum(layer_sizes), 1, None, [43])
    total = chunks * worker_chunk_stride(layer_sizes)
    assert total <= budget, f"overshoot: {total} > {budget}"

    # 3) Adversarial 1-byte per-tensor sizes across 64 layers
    adv_sizes = [1] * 64
    chunks_adv = spec_num_chunks(budget, sum(adv_sizes), 1, "HND", [32, 32])
    total_adv = chunks_adv * worker_chunk_stride(adv_sizes)
    assert total_adv <= budget, f"overshoot: {total_adv} > {budget}"
    print("[PASS] Bug #4 NVMeOffloadingSpec chunk sizing <= budget across all layouts")


def check_bug5_block_pool() -> None:
    path = REPO / "overlay/vllm/v1/core/block_pool.py"

    class KVCacheBlock:
        def __init__(self, block_id: int) -> None:
            self.block_id = block_id
            self._block_hash: Any = None
            self.block_hash_num_tokens: int | None = None
            self.is_null = False

        @property
        def block_hash(self) -> Any:
            return self._block_hash

        def set_block_hash(self, h: Any, num_tokens: int | None = None) -> None:
            self._block_hash = h
            self.block_hash_num_tokens = num_tokens

        def reset_hash(self) -> None:
            self._block_hash = None
            self.block_hash_num_tokens = None

    def _unexpected(self: Any, blocks: Any) -> None:
        raise AssertionError(f"Unexpected type {type(blocks)}")

    map_cls = _exec_class_subset(
        path,
        "BlockHashToBlockMap",
        ["get_one_span", "insert", "insert_span", "pop", "pop_any", "replace_block_in_spans"],
        {"KVCacheBlock": KVCacheBlock, "Any": Any, "BlockHashWithGroupId": str},
    )
    map_cls._unexpected_blocks_type = _unexpected

    def map_init(self: Any) -> None:
        self._cache = {}
        self._span_cache = {}

    map_cls.__init__ = map_init

    # Test pop_any when key is in both _cache and _span_cache
    m = map_cls()
    b_single = KVCacheBlock(10)
    b_span0 = KVCacheBlock(20)
    b_span1 = KVCacheBlock(21)
    for b in (b_single, b_span0, b_span1):
        b.set_block_hash("H1", num_tokens=16)
    m._cache["H1"] = b_single
    m.insert_span("H1", (b_span0, b_span1))

    popped = m.pop_any("H1", 20)
    assert popped is b_span0, f"expected b_span0, got {popped}"
    assert "H1" in m._cache and m._cache["H1"] is b_single
    assert "H1" not in m._span_cache

    # Test list-of-spans eviction & replace_block_in_spans
    b_a0, b_a1 = KVCacheBlock(30), KVCacheBlock(31)
    b_b0, b_b1 = KVCacheBlock(40), KVCacheBlock(41)
    b_dst = KVCacheBlock(99)
    for b in (b_a0, b_a1, b_b0, b_b1):
        b.set_block_hash("H2", num_tokens=256)
    m.insert_span("H2", (b_a0, b_a1))
    m.insert_span("H2", (b_b0, b_b1))

    pool_cls = _exec_class_subset(
        path,
        "BlockPool",
        ["move_block_hashes"],
        {"KVCacheBlock": KVCacheBlock, "BlockHashWithGroupId": str},
    )
    pool = pool_cls()
    pool.cached_block_hash_to_block = m
    pool.cached_block_hashes_by_block = {}
    evicted: list[int] = []
    pool._eviction_callbacks = [evicted.append]

    pool.move_block_hashes(b_a0, b_dst)
    assert b_a0.block_hash is None
    assert b_dst.block_hash == "H2"
    assert b_dst.block_hash_num_tokens == 256
    assert evicted == [30]
    got_span = m.get_one_span("H2", 2)
    assert got_span == (b_dst, b_a1), f"span corrupted: {got_span}"

    # Verify single-block move still works
    b_s_src = KVCacheBlock(50)
    b_s_dst = KVCacheBlock(51)
    b_s_src.set_block_hash("HS", num_tokens=64)
    m._cache["HS"] = b_s_src
    pool.move_block_hashes(b_s_src, b_s_dst)
    assert b_s_src.block_hash is None
    assert b_s_dst.block_hash == "HS"
    assert m._cache["HS"] is b_s_dst
    assert evicted == [30, 50]
    print("[PASS] Bug #5 BlockHashToBlockMap.pop_any + BlockPool.move_block_hashes")


def check_bug6_no_empty_think_tp_symmetry() -> None:
    path = REPO / "overlay/vllm/v1/worker/gpu/model_runner.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    sample_fn = _extract_method_node(tree, "GPUModelRunner", "sample")
    sample_src = ast.get_source_segment(source, sample_fn) or ""

    global_call = sample_src.find(
        "global_no_empty_think_reqs = self._consume_no_empty_think_reqs("
    )
    shard_branch = sample_src.find("if self.batch_sharder is not None:")
    assert 0 <= global_call < shard_branch, (
        "_consume_no_empty_think_reqs must run before batch_sharder split"
    )
    assert sample_src.count("self._consume_no_empty_think_reqs(") == 1

    cls = _exec_class_subset(
        path,
        "GPUModelRunner",
        ["_consume_no_empty_think_reqs"],
        {"InputBatch": Any},
    )

    class FakeFlags:
        def __init__(self, vals: list[bool]) -> None:
            self.vals = vals

        def __getitem__(self, key: Any) -> Any:
            if isinstance(key, list):
                return FakeFlags([self.vals[i] for i in key])
            return self.vals[key]

        def __setitem__(self, key: int, val: bool) -> None:
            self.vals[key] = val

        def any(self) -> bool:
            return any(self.vals)

    @dataclass
    class FakeBatch:
        num_reqs: int
        has_prefill: bool
        idx_mapping_np: list[int]
        query_start_loc_np: list[int]
        num_computed_prefill_tokens_np: list[int]
        prefill_len_np: list[int]

    global_batch = FakeBatch(
        num_reqs=2,
        has_prefill=True,
        idx_mapping_np=[7, 3],
        query_start_loc_np=[0, 4, 8],
        num_computed_prefill_tokens_np=[0, 0],
        prefill_len_np=[4, 4],
    )
    rank_local = {0: FakeBatch(1, True, [7], [0, 4], [0], [4]),
                  1: FakeBatch(1, True, [3], [0, 4], [0], [4])}

    states: dict[int, list[bool]] = {}
    local_bans: dict[int, list[int] | None] = {}
    for rank in (0, 1):
        runner = cls()
        runner._think_end_id = 42
        runner._no_empty_think_tok0 = FakeFlags([False] * 10)
        runner._no_empty_think_tok0[7] = True
        global_ban = runner._consume_no_empty_think_reqs(global_batch)
        assert global_ban == [0]
        ban_slots = {int(global_batch.idx_mapping_np[r]) for r in global_ban}
        lb = rank_local[rank]
        local_bans[rank] = [
            r
            for r in range(lb.num_reqs)
            if int(lb.idx_mapping_np[r]) in ban_slots
        ] or None
        states[rank] = list(runner._no_empty_think_tok0.vals)

    assert states[0] == states[1]
    assert states[0][7] is False
    assert local_bans[0] == [0]
    assert local_bans[1] is None
    print("[PASS] Bug #6 _consume_no_empty_think_reqs TP rank symmetry")


def check_bug7_partial_tail_max_offload_zero() -> None:
    path = REPO / (
        "overlay/vllm/distributed/kv_transfer/kv_connector/v1/"
        "offloading/scheduler.py"
    )
    cls = _exec_class_subset(
        path,
        "OffloadingConnectorScheduler",
        ["_build_partial_tail_store_jobs"],
        {"SchedulerOutput": Any, "TransferJob": Any},
    )
    sched = cls()
    sched.config = types.SimpleNamespace(
        supports_partial_tail=True,
        tokens_per_hash=16,
        kv_group_configs=[],
    )
    sched._partial_tail_block_size = 64
    sched._build_aligned_boundary_store_jobs = lambda handoffs: {}
    released: list[int] = []
    sched._release_capture = released.append
    sched._cow_source_groups = set()
    req = types.SimpleNamespace(num_prompt_tokens=128)
    sched._req_status = {
        "r0": types.SimpleNamespace(
            req=req, max_offload_tokens=0, group_states=[]
        )
    }
    sched_out = types.SimpleNamespace(
        kv_connector_block_state=types.SimpleNamespace(
            boundary_state_offloads={"r0": [(0, 17, 32)]}
        )
    )
    jobs = sched._build_partial_tail_store_jobs(sched_out)
    assert jobs == {}
    assert released == [17]

    # Also verify None falls back to num_prompt_tokens (reaches manager/block check)
    sched_none = cls()
    sched_none.config = types.SimpleNamespace(
        supports_partial_tail=True,
        tokens_per_hash=16,
        kv_group_configs=[types.SimpleNamespace(group_idx=0)],
    )
    sched_none._partial_tail_block_size = 64
    sched_none._build_aligned_boundary_store_jobs = lambda handoffs: {}
    released_none: list[int] = []
    sched_none._release_capture = released_none.append
    sched_none._cow_source_groups = {0}
    sched_none._make_boundary_key = lambda r, g, b: (g, b)
    sched_none.manager = types.SimpleNamespace(
        prepare_store=lambda keys, ctx: types.SimpleNamespace(keys_to_store=[])
    )
    sched_none._req_status = {
        "r1": types.SimpleNamespace(
            req=req,
            max_offload_tokens=None,
            req_context=None,
            group_states=[types.SimpleNamespace(block_ids=[18])],
        )
    }
    sched_out_none = types.SimpleNamespace(
        kv_connector_block_state=types.SimpleNamespace(
            boundary_state_offloads={"r1": [(0, 18, 32)]}
        )
    )
    jobs_none = sched_none._build_partial_tail_store_jobs(sched_out_none)
    assert jobs_none == {}
    assert released_none == [18]
    print("[PASS] Bug #7 OffloadingConnectorScheduler max_offload_tokens=0 and None")


def check_bug8_anthropic_serving() -> None:
    path = REPO / "overlay/vllm/entrypoints/anthropic/serving.py"

    class InlineSystemMode:
        KEEP = "keep"
        MERGE = "merge"
        AS_USER = "as_user"

    cls = _exec_class_subset(
        path,
        "AnthropicServingMessages",
        [
            "_convert_messages",
            "_convert_message_content",
            "_convert_block",
            "_convert_tool_use_block",
            "_convert_tool_result_block",
            "_convert_user_tool_result",
        ],
        {"InlineSystemMode": InlineSystemMode, "Any": Any, "json": __import__("json"), "time": __import__("time")},
    )
    cls._convert_image_source_to_url = classmethod(
        lambda c, src: f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
    )

    msg = lambda role, content: types.SimpleNamespace(role=role, content=content)
    block = lambda **kw: types.SimpleNamespace(**kw)

    # (a) redacted_thinking-only assistant turn + (b) empty assistant turn
    out_msgs: list[dict[str, Any]] = []
    cls._convert_messages(
        [
            msg("user", "hi"),
            msg("assistant", [block(type="redacted_thinking", data="abc")]),
            msg("user", "next"),
            msg("assistant", []),
        ],
        out_msgs,
    )
    assert out_msgs[1] == {"role": "assistant", "content": ""}, out_msgs[1]
    assert out_msgs[3] == {"role": "assistant", "content": ""}, out_msgs[3]

    # (c) parallel tool_result blocks with image in the first one
    out_tool_msgs: list[dict[str, Any]] = []
    cls._convert_messages(
        [
            msg(
                "user",
                [
                    block(
                        type="tool_result",
                        tool_use_id="call_1",
                        content=[
                            {"type": "text", "text": "screenshot"},
                            {
                                "type": "image",
                                "source": {"media_type": "image/png", "data": "AAA"},
                            },
                        ],
                    ),
                    block(
                        type="tool_result",
                        tool_use_id="call_2",
                        content="ok",
                    ),
                ],
            )
        ],
        out_tool_msgs,
    )
    roles = [m["role"] for m in out_tool_msgs]
    assert roles == ["tool", "tool", "user"], f"bad ordering: {out_tool_msgs}"
    assert out_tool_msgs[2]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
    ]
    print("[PASS] Bug #8 Anthropic serving empty assistant + parallel tool_result images")


def check_bug10_tilelang_and_dockerfile() -> None:
    tl_path = REPO / "overlay/vllm/v1/worker/gpu/spec_decode/tilelang_rejection.py"
    tl_src = tl_path.read_text(encoding="utf-8")
    assert "gathered_stats[row, 6]" not in tl_src
    assert "gathered_stats[row, T.min(6, 4 * blocks - 1)]" in tl_src

    df_path = REPO / "Dockerfile"
    df_src = df_path.read_text(encoding="utf-8")
    assert '"build_moe_w2_window_tiles",' in df_src
    print("[PASS] Bug #10 tilelang_rejection.py clamp + Dockerfile op check")


def main() -> int:
    check_py_compile()
    check_bug1_kv_cache_coordinator()
    check_bug2_glp_capture_tp_symmetry()
    check_bug3_cuda_communicator()
    check_bug4_nvme_offload_sizing()
    check_bug5_block_pool()
    check_bug6_no_empty_think_tp_symmetry()
    check_bug7_partial_tail_max_offload_zero()
    check_bug8_anthropic_serving()
    check_bug10_tilelang_and_dockerfile()
    print("ALL v0.5.6 CPU REGRESSION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
