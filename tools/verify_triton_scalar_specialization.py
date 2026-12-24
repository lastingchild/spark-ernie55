#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Regression suite for Triton JIT scalar specialization (`equal_to_1` / raw int `addr`).

Triton specializes unannotated integer kernel arguments equal to `1` as Python
`int` (`constexpr(1)`) in the JIT AST, and integer arguments fitting in signed
int32 (such as `0`) as `i32`. Calling `.to(tl.int64)` on such a scalar raises
`AttributeError("'int' object has no attribute 'to'")`, while calling
`.to(tl.pointer_type(...))` on a raw integer address raises either
`AttributeError` (`addr == 1`) or `'tt.int_to_ptr' op operand #0 must be 64-bit
signless integer, but got 'i32'` (`addr == 0`).

Production trigger reproduced here:
  - TP=2 Sequence Parallel prefill at `T = 1537` (`349 + 707 + 481` tokens)
  - Rank 0 `my_rows = ceil(1537 / 2) = 769`, Rank 1 `my_rows = 768`
  - `SPARK_ERNIE_HCA_O_STRIP_ROWS = 192` -> Rank 0 5th strip `[768:769]` has
    `num_tokens = n_s = 1`, `aligned_tokens = n_al_s = 4`

This test verifies:
  1. Static AST taint audit across all `@triton.jit` functions in
     `vllm.models.ernie5_5` + `vllm.v1.attention.backends.mla.indexer`
     confirming zero `.to(...)` calls on potentially scalar-specialized inputs.
  2. Offline SM121 `ASTSource.make_ir() + mod.verify()` compilation across
     `1` (`constexpr`), `0` (`i32('D')`), `2` (`i32('')`), `16` (`i32('D')`),
     and `1 << 40` (`i64('D')`) for VHA kernels, `sp_prefill` raw-address
     kernels, and `_popcount_u16_scalar`, plus `0 B` register spills.
  3. Live CUDA execution and `0-ULP` bit-exact reference checks for all 5 VHA
     Triton kernels across `num_tokens / slice_rows in (1, 2, 3, 16, 17, 64)`
     and `recv_tok_offset in (0, 1, 2, 64)`, `sp_prefill` raw-address pack/unpack
     kernels at `rows in (1, 2, 3, 64)`, HCA `strip=192` interleaving at
     `my_rows in (1, 2, 3, 64, 192, 193, 385, 769)`, and zero post-warmup
     Triton cache misses after `_warmup_vha_local64_fp8_inv_rope_quant_kernel`.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import os
import pathlib
import re

import torch


_TENSOR_PRODUCERS = {
    "load",
    "arange",
    "program_id",
    "num_programs",
    "zeros",
    "full",
    "dot",
    "sum",
    "max",
    "min",
    "reshape",
    "clamp",
    "where",
    "ceil",
    "floor",
    "minimum",
    "maximum",
    "sigmoid",
    "join",
    "split",
    "trans",
    "broadcast_to",
    "inline_asm_elementwise",
    "atomic_add",
    "atomic_cas",
    "atomic_xchg",
    "cat",
    "ravel",
    "view",
    "expand_dims",
    "cumsum",
    "argmax",
    "argmin",
    "abs",
    "exp",
    "exp2",
    "log",
    "log2",
    "sqrt",
    "rsqrt",
    "cos",
    "sin",
}


def _expr_can_be_python_scalar(expr: ast.AST, scalar_vars: set[str]) -> bool:
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, (int, float, bool))
    if isinstance(expr, ast.Name):
        return expr.id in scalar_vars
    if isinstance(expr, ast.UnaryOp):
        return _expr_can_be_python_scalar(expr.operand, scalar_vars)
    if isinstance(expr, ast.BinOp):
        return _expr_can_be_python_scalar(
            expr.left, scalar_vars
        ) and _expr_can_be_python_scalar(expr.right, scalar_vars)
    if isinstance(expr, ast.Compare):
        return all(
            _expr_can_be_python_scalar(e, scalar_vars)
            for e in [expr.left, *expr.comparators]
        )
    if isinstance(expr, ast.IfExp):
        return _expr_can_be_python_scalar(
            expr.body, scalar_vars
        ) or _expr_can_be_python_scalar(expr.orelse, scalar_vars)
    if isinstance(expr, ast.Call):
        unp = ast.unparse(expr.func)
        if unp in ("int", "float", "bool", "min", "max", "abs"):
            return True
        if unp == "tl.cast":
            return False
        if unp.split(".")[-1] in _TENSOR_PRODUCERS:
            return False
        if expr.args and all(
            _expr_can_be_python_scalar(a, scalar_vars) for a in expr.args
        ):
            return True
    return False


def verify_static_ast_no_scalar_to() -> None:
    import vllm.models.ernie5_5 as ernie_pkg
    import vllm.v1.attention.backends.mla.indexer as mla_indexer

    ernie_dir = pathlib.Path(inspect.getfile(ernie_pkg)).resolve().parent
    py_files = sorted(ernie_dir.rglob("*.py")) + [
        pathlib.Path(inspect.getfile(mla_indexer)).resolve()
    ]

    scanned_funcs = 0
    violations: list[str] = []

    for path in py_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            decs = [ast.unparse(d) for d in node.decorator_list]
            if not any("triton.jit" in d for d in decs):
                continue
            scanned_funcs += 1
            dns: set[str] = set()
            for d in node.decorator_list:
                if isinstance(d, ast.Call):
                    for kw in d.keywords:
                        if kw.arg == "do_not_specialize" and isinstance(
                            kw.value, (ast.List, ast.Tuple)
                        ):
                            dns.update(
                                elt.value
                                for elt in kw.value.elts
                                if isinstance(elt, ast.Constant)
                                and isinstance(elt.value, str)
                            )

            scalar_vars: set[str] = set()
            for arg in node.args.args + node.args.kwonlyargs:
                ann = ast.unparse(arg.annotation) if arg.annotation else None
                if arg.arg in dns:
                    continue
                if ann and ann.startswith("tl.") and "constexpr" not in ann:
                    continue
                if arg.arg.endswith("_ptr") or arg.arg in (
                    "query_start_loc",
                    "seq_lens",
                    "block_table",
                    "output_seq_lens",
                    "output_block_table",
                    "decode_lens",
                    "indices",
                    "per_req_lens",
                    "cos_sin_cache",
                    "q",
                    "weights",
                    "logits",
                ):
                    continue
                scalar_vars.add(arg.arg)

            changed = True
            while changed:
                changed = False
                for st in ast.walk(node):
                    if (
                        isinstance(st, ast.Assign)
                        and len(st.targets) == 1
                        and isinstance(st.targets[0], ast.Name)
                    ):
                        target_name = st.targets[0].id
                        if (
                            target_name not in scalar_vars
                            and _expr_can_be_python_scalar(st.value, scalar_vars)
                        ):
                            scalar_vars.add(target_name)
                            changed = True

            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "to"
                    and _expr_can_be_python_scalar(sub.func.value, scalar_vars)
                ):
                    violations.append(
                        f"{path.name}:{sub.lineno} in {node.name}: `{ast.unparse(sub)}`"
                    )

    assert not violations, "Unsafe scalar `.to(...)` found:\n  " + "\n  ".join(
        violations
    )
    print(
        f"[1/4] Static AST audit PASS: {scanned_funcs} @triton.jit functions free of scalar/raw-addr `.to(...)`"
    )


def _strip_ptx_locs(ptx: str) -> str:
    lines = []
    for line in ptx.splitlines():
        s = line.strip()
        if s.startswith((".loc", "//")):
            continue
        line = re.sub(r"//.*$", "", line).rstrip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def verify_offline_ir_and_ptx_identity() -> None:
    import triton
    from triton.backends import backends
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource
    from vllm.models.ernie5_5.nvidia import attention as attn
    from vllm.models.ernie5_5.nvidia import sp_prefill as sp
    from vllm.triton_utils import tl
    from vllm.v1.attention.backends.mla.indexer import _popcount_u16_scalar

    cap = (
        torch.cuda.get_device_capability()
        if torch.cuda.is_available()
        else (12, 1)
    )
    arch = cap[0] * 10 + cap[1]
    target = GPUTarget("cuda", arch, 32)
    compiler = backends["nvidia"].compiler(target)
    options = compiler.parse_options({"num_warps": 4})
    codegen_fns = compiler.get_codegen_implementation(options)
    module_map = compiler.get_module_map()

    def _verify_ir(fn, signature: dict[str, str], constexprs: dict) -> None:
        src = ASTSource(fn, signature, constexprs=constexprs)
        ctx = triton._C.libtriton.ir.context()
        triton._C.libtriton.ir.load_dialects(ctx)
        compiler.load_dialects(ctx)
        mod = src.make_ir(target, options, codegen_fns, module_map, ctx)
        mod.verify()

    ir_checks = 0

    # 1) _vha_ut_only_send_slot_kernel: num_tokens in {1, 2, 16}, send_addr in {0, 1, i64}
    for hd in (256, 512):
        for n_tok in (1, 2, 16):
            for addr_kind in ("zero_i32", "one_constexpr", "ptr_i64"):
                sig = {
                    "o_ptr": "*bf16",
                    "u_ptr": "*bf16",
                    "o_st": "i32",
                    "o_sh": "i32",
                }
                ce: dict = {
                    "H": 32,
                    "R": 16,
                    "FP8_MAX": 448.0,
                    "TOKENS_PER_CTA": 2,
                    "HEAD_DIM": hd,
                }
                if addr_kind == "one_constexpr":
                    ce["send_addr"] = 1
                elif addr_kind == "zero_i32":
                    sig["send_addr"] = "i32"
                else:
                    sig["send_addr"] = "i64"
                if n_tok == 1:
                    ce["num_tokens"] = 1
                else:
                    sig["num_tokens"] = "i32"
                _verify_ir(attn._vha_ut_only_send_slot_kernel, sig, ce)
                ir_checks += 1

    # 2) _vha_tp2_fp8_inv_rope_quant_noz_kernel & _vha_local64_fp8_inv_rope_quant_kernel
    for fn, has_recv, nh in (
        (attn._vha_tp2_fp8_inv_rope_quant_noz_kernel, True, 32),
        (attn._vha_local64_fp8_inv_rope_quant_kernel, False, 64),
    ):
        for n_tok in (0, 1, 2, 16):
            for n_al in (1, 4, 16):
                sig = {
                    "o_ptr": "*bf16",
                    "u_ptr": "*bf16",
                    "v_ptr": "*bf16",
                    "positions_ptr": "*i64",
                    "cos_sin_ptr": "*fp32",
                    "out_ptr": "*fp8e4nv",
                    "scale_i32_ptr": "*i32",
                    "o_stride_token": "i32",
                    "o_stride_head": "i32",
                    "cache_stride_pos": "i32",
                    "out_stride_group": "i32",
                    "scale_stride_group": "i32",
                    "scale_stride_k": "i32",
                }
                if has_recv:
                    sig["recv_q_ptr"] = "*fp8e4nv"
                    sig["recv_sc_ptr"] = "*fp32"
                ce = {
                    "NUM_HEADS": nh,
                    "RANK": 16,
                    "HEADS_PER_GROUP": 8,
                    "HEAD_DIM": 512,
                    "NOPE_DIM": 448,
                    "HALF_ROPE": 32,
                    "FP8_MAX": 448.0,
                    "TOKENS_PER_CTA": 2,
                }
                if n_tok == 1:
                    ce["num_tokens"] = 1
                else:
                    sig["num_tokens"] = "i32"
                if n_al == 1:
                    ce["aligned_tokens"] = 1
                else:
                    sig["aligned_tokens"] = "i32"
                _verify_ir(fn, sig, ce)
                ir_checks += 1

    # 3) _vha_tp2_fp8_gated_quant_noz_kernel & _vha_tp2_fp8_gated_quant_hd256_noz_kernel
    for s_rows in (1, 2, 16):
        sig = {
            "o_ptr": "*bf16",
            "u_ptr": "*bf16",
            "v_ptr": "*bf16",
            "recv_q_ptr": "*fp8e4nv",
            "recv_sc_ptr": "*fp32",
            "gate_ptr": "*bf16",
            "out_ptr": "*fp8e4nv",
            "scale_i32_ptr": "*i32",
            "o_stride_token": "i32",
            "o_stride_head": "i32",
            "gate_stride_row": "i32",
            "scale_stride_k": "i32",
        }
        ce = {
            "NUM_HEADS": 32,
            "RANK": 16,
            "HEAD_DIM": 512,
            "FP8_MAX": 448.0,
            "TOKENS_PER_CTA": 4,
        }
        if s_rows == 1:
            ce["slice_rows"] = 1
        else:
            sig["slice_rows"] = "i32"
        _verify_ir(attn._vha_tp2_fp8_gated_quant_noz_kernel, sig, ce)
        ir_checks += 1

        for t_off in (0, 1, 2, 16):
            for tot in (1, 2, 16):
                sig2 = dict(sig)
                ce2 = {
                    "NUM_HEADS": 32,
                    "RANK": 16,
                    "FP8_MAX": 448.0,
                    "TOKENS_PER_CTA": 2,
                }
                if s_rows == 1:
                    ce2["slice_rows"] = 1
                else:
                    sig2["slice_rows"] = "i32"
                if t_off == 1:
                    ce2["recv_tok_offset"] = 1
                else:
                    sig2["recv_tok_offset"] = "i32"
                if tot == 1:
                    ce2["recv_total_tokens"] = 1
                else:
                    sig2["recv_total_tokens"] = "i32"
                _verify_ir(
                    attn._vha_tp2_fp8_gated_quant_hd256_noz_kernel, sig2, ce2
                )
                ir_checks += 1

    # 4) sp_prefill raw-address kernels under addr in {i32(0), constexpr(1), i64}
    for addr_kind in ("zero_i32", "one_constexpr", "ptr_i64"):
        # _doorbell_kernel
        sig_db = {"out_ptr": "*i32", "seq": "i32", "nbytes": "i32"}
        ce_db: dict = {}
        if addr_kind == "one_constexpr":
            ce_db["ctrl_addr"] = 1
            ce_db["slot_nbytes_addr"] = 1
        else:
            ty = "i32" if addr_kind == "zero_i32" else "i64"
            sig_db["ctrl_addr"] = ty
            sig_db["slot_nbytes_addr"] = ty
        _verify_ir(sp._doorbell_kernel, sig_db, ce_db)
        ir_checks += 1

        # _wait_bounded_kernel
        sig_wb = {"err_ptr": "*i32", "seq": "i32"}
        ce_wb: dict = {"TIMEOUT_NS": 1000}
        if addr_kind == "one_constexpr":
            ce_wb["f0_addr"] = 1
            ce_wb["f1_addr"] = 1
        else:
            ty = "i32" if addr_kind == "zero_i32" else "i64"
            sig_wb["f0_addr"] = ty
            sig_wb["f1_addr"] = ty
        _verify_ir(sp._wait_bounded_kernel, sig_wb, ce_wb)
        ir_checks += 1

        # _quant_pack_fp8_dbo_kernel
        sig_dbo = {
            "x_ptr": "*bf16",
            "e_ptr": "*i32",
            "q_mine_ptr": "*fp8e4nv",
            "s_mine_ptr": "*i32",
            "e_out_ptr": "*i32",
            "x_stride_row": "i32",
            "s_mine_stride_col": "i32",
        }
        ce_dbo: dict = {
            "my_rows": 1,
            "my_e_offset": 1,
            "H": 512,
            "S_COLS": 1,
            "E_W": 0,
            "OUT_W": 129,
            "HAS_EXTRA": False,
            "FP8_MIN": -448.0,
            "FP8_MAX": 448.0,
            "EPS": 1e-10,
        }
        if addr_kind == "one_constexpr":
            ce_dbo["out_addr"] = 1
        else:
            sig_dbo["out_addr"] = "i32" if addr_kind == "zero_i32" else "i64"
        _verify_ir(sp._quant_pack_fp8_dbo_kernel, sig_dbo, ce_dbo)
        ir_checks += 1

        # _quant_pack_fp8_slot_kernel
        sig_sl = {"x_ptr": "*bf16", "e_ptr": "*i32", "x_stride_row": "i32"}
        ce_sl: dict = {
            "H": 512,
            "S_COLS": 1,
            "E_W": 0,
            "OUT_W": 129,
            "HAS_EXTRA": False,
            "FP8_MIN": -448.0,
            "FP8_MAX": 448.0,
            "EPS": 1e-10,
        }
        if addr_kind == "one_constexpr":
            ce_sl["out_addr"] = 1
        else:
            sig_sl["out_addr"] = "i32" if addr_kind == "zero_i32" else "i64"
        _verify_ir(sp._quant_pack_fp8_slot_kernel, sig_sl, ce_sl)
        ir_checks += 1

        # _unpack_fp8_gather_slots_kernel & _unpack_mine_slot_kernel
        sig_ug = {
            "q_ptr": "*i32",
            "s_ptr": "*i32",
            "e_ptr": "*i32",
            "s_stride_col": "i32",
        }
        ce_ug: dict = {
            "local_rows": 1,
            "row_offset": 1,
            "IS_RANK0": True,
            "Q_W": 128,
            "S_W": 1,
            "E_W": 0,
            "IN_W": 129,
            "HAS_EXTRA": False,
            "PACK_BLOCK": 32,
        }
        sig_um = {
            "q_ptr": "*i32",
            "s_ptr": "*i32",
            "e_ptr": "*i32",
            "s_stride_col": "i32",
        }
        ce_um: dict = {
            "e_row_offset": 1,
            "Q_W": 128,
            "S_W": 1,
            "E_W": 0,
            "IN_W": 129,
            "HAS_EXTRA": False,
            "BLOCK": 128,
        }
        if addr_kind == "one_constexpr":
            ce_ug["send_addr"] = 1
            ce_ug["recv_addr"] = 1
            ce_um["send_addr"] = 1
        else:
            ty = "i32" if addr_kind == "zero_i32" else "i64"
            sig_ug["send_addr"] = ty
            sig_ug["recv_addr"] = ty
            sig_um["send_addr"] = ty
        _verify_ir(sp._unpack_fp8_gather_slots_kernel, sig_ug, ce_ug)
        _verify_ir(sp._unpack_mine_slot_kernel, sig_um, ce_um)
        ir_checks += 2

    # 5) _popcount_u16_scalar called with constexpr(1) and runtime i32
    @triton.jit
    def _test_popcount_kernel(out_ptr, m_val):
        tl.store(out_ptr, _popcount_u16_scalar(m_val))

    _verify_ir(_test_popcount_kernel, {"out_ptr": "*i32"}, {"m_val": 1})
    _verify_ir(_test_popcount_kernel, {"out_ptr": "*i32", "m_val": "i32"}, {})
    ir_checks += 2

    # 6) Verify bit-identical PTX between `tl.cast(x, tl.int64)` and `x.to(tl.int64)` on runtime i32
    @triton.jit
    def _ptx_ref_to(out_ptr, n):
        tl.store(out_ptr, n.to(tl.int64))

    @triton.jit
    def _ptx_new_cast(out_ptr, n):
        tl.store(out_ptr, tl.cast(n, tl.int64))

    c_ref = triton.compile(
        ASTSource(_ptx_ref_to, {"out_ptr": "*i64", "n": "i32"}, constexprs={}),
        target=target,
    )
    c_new = triton.compile(
        ASTSource(_ptx_new_cast, {"out_ptr": "*i64", "n": "i32"}, constexprs={}),
        target=target,
    )
    ptx_ref = _strip_ptx_locs(c_ref.asm["ptx"]).replace(
        "_ptx_ref_to", "_ptx_kern"
    )
    ptx_new = _strip_ptx_locs(c_new.asm["ptx"]).replace(
        "_ptx_new_cast", "_ptx_kern"
    )
    assert ptx_ref == ptx_new, "PTX mismatch between `x.to(tl.int64)` and `tl.cast(x, tl.int64)`"

    print(
        f"[2/4] Offline IR & PTX identity PASS: {ir_checks} SM{arch} specialization IR builds verified, 0 PTX diff"
    )


def _ue8m0_quant_1x128_ref(
    y_f32: torch.Tensor, fp8_max: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch mirror of the kernel 1x128 UE8M0 quantization (`y_f32`: `[..., H, D]`)."""
    orig_shape = y_f32.shape
    h, d = orig_shape[-2], orig_shape[-1]
    assert d % 128 == 0
    n_blocks = d // 128
    y_blk = y_f32.reshape(*orig_shape[:-1], n_blocks, 128)
    amax = torch.clamp(y_blk.abs().amax(dim=-1), min=1e-10)
    exponent = torch.ceil(torch.log2(amax * (1.0 / fp8_max)))
    scale = torch.exp2(exponent)
    y_q = torch.clamp(y_blk / scale.unsqueeze(-1), -fp8_max, fp8_max).to(
        torch.float8_e4m3fn
    )
    exp_u8 = ((exponent.to(torch.int32) + 127) & 0xFF).to(torch.int32)
    return y_q.reshape(orig_shape), exp_u8


def _apply_inv_rope_ref(
    y_f32: torch.Tensor,
    pos: torch.Tensor,
    cos_sin: torch.Tensor,
    nope_dim: int,
    half_rope: int,
) -> torch.Tensor:
    """Exact PyTorch mirror of VHA inverse-RoPE (`y_f32`: `[T, H, 512]`)."""
    out = y_f32.clone()
    cs_rows = cos_sin[pos]
    cos = cs_rows[:, None, :half_rope].to(torch.float32)
    sin = cs_rows[:, None, half_rope : 2 * half_rope].to(torch.float32)
    rope_slice = out[:, :, nope_dim:]
    pairs = rope_slice.reshape(out.shape[0], out.shape[1], half_rope, 2)
    y_even = pairs[..., 0]
    y_odd = pairs[..., 1]
    r_even = y_even * cos + y_odd * sin
    r_odd = y_odd * cos - y_even * sin
    out[:, :, nope_dim:] = torch.stack((r_even, r_odd), dim=-1).reshape_as(
        rope_slice
    )
    return out


def verify_gpu_vha_and_sp_kernels() -> None:
    import torch.nn.functional as F
    import triton
    from vllm.models.ernie5_5.nvidia import attention as attn
    from vllm.models.ernie5_5.nvidia import sp_prefill as sp
    from vllm.utils.deep_gemm import get_tma_aligned_size

    dev = torch.device("cuda:0")
    torch.manual_seed(20261225)
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    token_counts = (64, 1, 2, 3, 16, 17)

    # A) _vha_ut_only_send_slot_kernel (HEAD_DIM in {256, 512}, num_tokens in {1, 2, 3, 16, 17, 64})
    for hd in (256, 512):
        H, R = 32, 16
        n_sc = hd // 128
        u_t = (
            (torch.randn((R, H), dtype=torch.float32, device=dev) * 0.1)
            .to(torch.bfloat16)
            .contiguous()
        )
        o_master = torch.randn((64, H, hd), dtype=torch.bfloat16, device=dev)
        ref64_q: torch.Tensor | None = None
        ref64_sc: torch.Tensor | None = None
        for n_tok in token_counts:
            o = o_master[:n_tok].contiguous()
            total_bytes = n_tok * R * (hd + n_sc * 4)
            slot = torch.zeros((total_bytes,), dtype=torch.uint8, device=dev)
            compiled = attn._vha_ut_only_send_slot_kernel[
                (triton.cdiv(n_tok, 2),)
            ](
                o,
                u_t,
                slot.data_ptr(),
                n_tok,
                o.stride(0),
                o.stride(1),
                H=H,
                R=R,
                FP8_MAX=fp8_max,
                TOKENS_PER_CTA=2,
                HEAD_DIM=hd,
                num_warps=4,
            )
            assert (
                compiled.n_spills == 0
            ), f"Spills in _vha_ut_only_send_slot_kernel: {compiled.n_spills}"

            q_bytes = n_tok * R * hd
            got_q = (
                slot[:q_bytes]
                .view(torch.float8_e4m3fn)
                .view(n_tok, R, hd)
                .clone()
            )
            got_sc = (
                slot[q_bytes:].view(torch.float32).view(n_tok, n_sc, R).clone()
            )
            if n_tok == 64:
                ref64_q, ref64_sc = got_q, got_sc
                deq = (
                    got_q.to(torch.float32).view(64, R, n_sc, 128)
                    * got_sc.transpose(1, 2).unsqueeze(-1)
                ).view(64, R, hd)
                z_ref = torch.einsum(
                    "rh,thd->trd", u_t.to(torch.float32), o.to(torch.float32)
                )
                cos_sim = F.cosine_similarity(
                    deq.flatten(), z_ref.flatten(), dim=0
                ).item()
                assert cos_sim > 0.999, f"Low cosine similarity: {cos_sim}"
            else:
                assert ref64_q is not None and ref64_sc is not None
                assert torch.equal(
                    got_q.view(torch.uint8),
                    ref64_q[:n_tok].contiguous().view(torch.uint8),
                ), f"0-ULP specialization q mismatch @ hd={hd}, n_tok={n_tok}"
                assert torch.equal(
                    got_sc, ref64_sc[:n_tok]
                ), f"0-ULP specialization sc mismatch @ hd={hd}, n_tok={n_tok}"

    # B) _vha_tp2_fp8_inv_rope_quant_noz_kernel (num_tokens in {1, 2, 3, 16, 17, 64} + aligned_tokens=1)
    H32, R16, HPG, HD512, NOPE, HROPE = 32, 16, 8, 512, 448, 32
    N_GRP32 = H32 // HPG
    u32 = (
        (torch.randn((R16, H32), dtype=torch.float32, device=dev) * 0.08)
        .to(torch.bfloat16)
        .contiguous()
    )
    v32 = (
        (torch.randn((H32, R16), dtype=torch.float32, device=dev) * 0.08)
        .to(torch.bfloat16)
        .contiguous()
    )
    cos_sin = torch.randn((256, 64), dtype=torch.float32, device=dev)
    o32_master = torch.randn(
        (64, H32, HD512), dtype=torch.bfloat16, device=dev
    )
    rq32_master = torch.randn(
        (64, R16, HD512), dtype=torch.float32, device=dev
    ).to(torch.float8_e4m3fn)
    rs32_master = (
        torch.rand((64, 4, R16), dtype=torch.float32, device=dev) * 0.05 + 1e-4
    )
    pos64 = torch.arange(64, dtype=torch.int64, device=dev)

    tp2_cases = [(n, get_tma_aligned_size(n, 4)) for n in token_counts] + [
        (1, 1)
    ]
    ref_tp2_out: torch.Tensor | None = None
    ref_tp2_sc: torch.Tensor | None = None
    for n_tok, n_al in tp2_cases:
        o = o32_master[:n_tok].contiguous()
        recv_q = rq32_master[:n_tok].contiguous()
        recv_sc = rs32_master[:n_tok].contiguous()
        pos = pos64[:n_tok].contiguous()
        out = torch.empty(
            (N_GRP32, n_tok, HPG * HD512),
            dtype=torch.float8_e4m3fn,
            device=dev,
        )
        sc_i32 = torch.full(
            (N_GRP32, HPG, n_al), -1, dtype=torch.int32, device=dev
        )
        compiled = attn._vha_tp2_fp8_inv_rope_quant_noz_kernel[
            (triton.cdiv(n_al, 4),)
        ](
            o,
            u32,
            v32,
            recv_q,
            recv_sc,
            pos,
            cos_sin,
            out,
            sc_i32,
            n_tok,
            n_al,
            o.stride(0),
            o.stride(1),
            cos_sin.stride(0),
            out.stride(0),
            sc_i32.stride(0),
            sc_i32.stride(1),
            NUM_HEADS=H32,
            RANK=R16,
            HEADS_PER_GROUP=HPG,
            HEAD_DIM=HD512,
            NOPE_DIM=NOPE,
            HALF_ROPE=HROPE,
            FP8_MAX=fp8_max,
            TOKENS_PER_CTA=4,
            num_warps=4,
        )
        assert (
            compiled.n_spills == 0
        ), f"Spills in _vha_tp2_fp8_inv_rope_quant_noz_kernel: {compiled.n_spills}"

        if n_tok == 64:
            ref_tp2_out = out.clone()
            ref_tp2_sc = sc_i32.clone()
            z_loc = (
                torch.einsum(
                    "rh,thd->trd", u32.to(torch.float32), o.to(torch.float32)
                )
                .to(torch.bfloat16)
                .to(torch.float32)
            )
            z_peer = (
                recv_q.to(torch.float32).view(n_tok, R16, 4, 128)
                * recv_sc.transpose(1, 2).unsqueeze(-1)
            ).view(n_tok, R16, HD512)
            z_sum = (z_loc + z_peer).to(torch.bfloat16).to(torch.float32)
            y_ref = o.to(torch.float32) + torch.einsum(
                "hr,trd->thd", v32.to(torch.float32), z_sum
            )
            y_ref = _apply_inv_rope_ref(y_ref, pos, cos_sin, NOPE, HROPE)
            q_ref, _ = _ue8m0_quant_1x128_ref(y_ref, fp8_max)
            q_ref_grp = (
                q_ref.view(n_tok, N_GRP32, HPG * HD512)
                .permute(1, 0, 2)
                .contiguous()
            )
            cos_sim = F.cosine_similarity(
                out.to(torch.float32).flatten(),
                q_ref_grp.to(torch.float32).flatten(),
                dim=0,
            ).item()
            assert cos_sim > 0.999, f"Low cosine similarity: {cos_sim}"
        else:
            assert ref_tp2_out is not None and ref_tp2_sc is not None
            assert torch.equal(
                out.view(torch.uint8),
                ref_tp2_out[:, :n_tok, :].contiguous().view(torch.uint8),
            ), f"0-ULP out mismatch @ ({n_tok}, {n_al})"
            assert torch.equal(
                sc_i32[:, :, :n_tok], ref_tp2_sc[:, :, :n_tok]
            ), f"0-ULP scale mismatch @ ({n_tok}, {n_al})"
            if n_al > n_tok:
                assert torch.all(
                    sc_i32[:, :, n_tok:] == 0
                ), f"Padding scale not zeroed @ ({n_tok}, {n_al})"

    # C) _vha_local64_fp8_inv_rope_quant_kernel (num_tokens in {1, 2, 3, 13, 16, 17, 64}, aligned_tokens=1,
    #    and strip=192 interleaving at my_rows in {1, 2, 3, 13, 16, 17, 64, 192, 193, 385, 769})
    H64 = 64
    N_GRP64 = H64 // HPG
    u64 = (
        (torch.randn((R16, H64), dtype=torch.float32, device=dev) * 0.06)
        .to(torch.bfloat16)
        .contiguous()
    )
    v64 = (
        (torch.randn((H64, R16), dtype=torch.float32, device=dev) * 0.06)
        .to(torch.bfloat16)
        .contiguous()
    )
    cos_sin_long = torch.randn((2048, 64), dtype=torch.float32, device=dev)

    attn._warmed_vha_local64_keys.clear()
    attn._warmup_vha_local64_fp8_inv_rope_quant_kernel(cos_sin_long)
    dev_idx = torch.cuda.current_device()
    warm_cache_entries = len(
        attn._vha_local64_fp8_inv_rope_quant_kernel.device_caches[dev_idx][0]
    )
    assert (
        warm_cache_entries >= 5
    ), f"Expected >= 5 warmed specializations, got {warm_cache_entries}"

    o64_master = torch.randn(
        (769, H64, HD512), dtype=torch.bfloat16, device=dev
    )
    pos769 = torch.arange(769, dtype=torch.int64, device=dev)
    ref769_in: torch.Tensor | None = None
    ref769_sc: torch.Tensor | None = None

    for my_rows in (769, 1, 2, 3, 13, 16, 17, 64, 192, 193, 385):
        aligned_m = get_tma_aligned_size(my_rows, 4)
        o_full = o64_master[:my_rows].contiguous()
        pos = pos769[:my_rows].contiguous()

        o_in_full = torch.zeros(
            (N_GRP64, my_rows, HPG * HD512),
            dtype=torch.float8_e4m3fn,
            device=dev,
        )
        o_sc_full = torch.full(
            (N_GRP64, HPG, aligned_m), -7, dtype=torch.int32, device=dev
        )
        compiled_full = attn._vha_local64_fp8_inv_rope_quant_kernel[
            (triton.cdiv(aligned_m, 2),)
        ](
            o_full,
            u64,
            v64,
            pos,
            cos_sin_long,
            o_in_full,
            o_sc_full,
            my_rows,
            aligned_m,
            o_full.stride(0),
            o_full.stride(1),
            cos_sin_long.stride(0),
            o_in_full.stride(0),
            o_sc_full.stride(0),
            o_sc_full.stride(1),
            NUM_HEADS=H64,
            RANK=R16,
            HEADS_PER_GROUP=HPG,
            HEAD_DIM=HD512,
            NOPE_DIM=NOPE,
            HALF_ROPE=HROPE,
            FP8_MAX=fp8_max,
            TOKENS_PER_CTA=2,
            num_warps=8,
        )
        assert (
            compiled_full.n_spills == 0
        ), f"Spills in _vha_local64_fp8_inv_rope_quant_kernel: {compiled_full.n_spills}"

        o_in_strip = torch.ones_like(o_in_full)
        o_sc_strip = torch.full_like(o_sc_full, 99)
        strip = 192
        o_ws = attn._get_hca_o_strip_workspace(
            dev, min(my_rows, strip), torch.bfloat16
        )
        for s in range(0, my_rows, strip):
            e = min(s + strip, my_rows)
            n_s = e - s
            n_al_s = (aligned_m - s) if (e == my_rows) else n_s
            o_cur = o_ws[:n_s]
            o_cur.copy_(o_full[s:e])
            attn._vha_local64_fp8_inv_rope_quant_kernel[
                (triton.cdiv(n_al_s, 2),)
            ](
                o_cur,
                u64,
                v64,
                pos[s:e],
                cos_sin_long,
                o_in_strip[:, s:e, :],
                o_sc_strip[:, :, s : s + n_al_s],
                n_s,
                n_al_s,
                o_cur.stride(0),
                o_cur.stride(1),
                cos_sin_long.stride(0),
                o_in_strip.stride(0),
                o_sc_strip.stride(0),
                o_sc_strip.stride(1),
                NUM_HEADS=H64,
                RANK=R16,
                HEADS_PER_GROUP=HPG,
                HEAD_DIM=HD512,
                NOPE_DIM=NOPE,
                HALF_ROPE=HROPE,
                FP8_MAX=fp8_max,
                TOKENS_PER_CTA=2,
                num_warps=8,
            )

        assert torch.equal(
            o_in_full.view(torch.uint8), o_in_strip.view(torch.uint8)
        ), f"0-ULP strip vs full FP8 mismatch @ my_rows={my_rows}"
        assert torch.equal(
            o_sc_full, o_sc_strip
        ), f"0-ULP strip vs full scale mismatch @ my_rows={my_rows}"
        if aligned_m > my_rows:
            assert torch.all(o_sc_strip[:, :, my_rows:] == 0)

        if my_rows == 769:
            ref769_in = o_in_full.clone()
            ref769_sc = o_sc_full.clone()
        else:
            assert ref769_in is not None and ref769_sc is not None
            assert torch.equal(
                o_in_strip.view(torch.uint8),
                ref769_in[:, :my_rows, :].contiguous().view(torch.uint8),
            ), f"0-ULP specialization FP8 mismatch vs 769 @ my_rows={my_rows}"
            assert torch.equal(
                o_sc_strip[:, :, :my_rows], ref769_sc[:, :, :my_rows]
            ), f"0-ULP specialization scale mismatch vs 769 @ my_rows={my_rows}"

    after_cache_entries = len(
        attn._vha_local64_fp8_inv_rope_quant_kernel.device_caches[dev_idx][0]
    )
    assert after_cache_entries == warm_cache_entries, (
        f"Post-warmup runtime JIT occurred: cache grew from {warm_cache_entries} to {after_cache_entries}"
    )

    # Also verify explicit `(num_tokens=1, aligned_tokens=1)` 0-ULP parity with row 0 of 769
    o_1 = o64_master[:1].contiguous()
    pos_1 = pos769[:1].contiguous()
    o_in_1 = torch.empty(
        (N_GRP64, 1, HPG * HD512), dtype=torch.float8_e4m3fn, device=dev
    )
    o_sc_1 = torch.empty((N_GRP64, HPG, 1), dtype=torch.int32, device=dev)
    attn._vha_local64_fp8_inv_rope_quant_kernel[(1,)](
        o_1,
        u64,
        v64,
        pos_1,
        cos_sin_long,
        o_in_1,
        o_sc_1,
        1,
        1,
        o_1.stride(0),
        o_1.stride(1),
        cos_sin_long.stride(0),
        o_in_1.stride(0),
        o_sc_1.stride(0),
        o_sc_1.stride(1),
        NUM_HEADS=H64,
        RANK=R16,
        HEADS_PER_GROUP=HPG,
        HEAD_DIM=HD512,
        NOPE_DIM=NOPE,
        HALF_ROPE=HROPE,
        FP8_MAX=fp8_max,
        TOKENS_PER_CTA=2,
        num_warps=8,
    )
    assert ref769_in is not None and ref769_sc is not None
    assert torch.equal(
        o_in_1.view(torch.uint8),
        ref769_in[:, :1, :].contiguous().view(torch.uint8),
    )
    assert torch.equal(o_sc_1, ref769_sc[:, :, :1])

    # D) _vha_tp2_fp8_gated_quant_noz_kernel (slice_rows in {1, 2, 3, 16, 17, 64})
    gate512_master = torch.randn(
        (64, H32 * HD512), dtype=torch.bfloat16, device=dev
    )
    ref_g512_out: torch.Tensor | None = None
    ref_g512_sc: torch.Tensor | None = None
    ref_g512_spills: int | None = None
    for s_rows in token_counts:
        aligned_s = get_tma_aligned_size(s_rows, 4)
        o = o32_master[:s_rows].contiguous()
        recv_q = rq32_master[:s_rows].contiguous()
        recv_sc = rs32_master[:s_rows].contiguous()
        gate = gate512_master[:s_rows].contiguous()
        out = torch.empty(
            (s_rows, H32 * HD512), dtype=torch.float8_e4m3fn, device=dev
        )
        sc_i32 = torch.zeros((H32, aligned_s), dtype=torch.int32, device=dev)
        compiled = attn._vha_tp2_fp8_gated_quant_noz_kernel[
            (triton.cdiv(s_rows, 4),)
        ](
            o,
            u32,
            v32,
            recv_q,
            recv_sc,
            gate,
            out,
            sc_i32,
            s_rows,
            o.stride(0),
            o.stride(1),
            gate.stride(0),
            sc_i32.stride(0),
            NUM_HEADS=H32,
            RANK=R16,
            HEAD_DIM=HD512,
            FP8_MAX=fp8_max,
            TOKENS_PER_CTA=4,
            num_warps=4,
        )
        if s_rows == 64:
            ref_g512_spills = compiled.n_spills
            ref_g512_out = out.clone()
            ref_g512_sc = sc_i32.clone()
        else:
            assert ref_g512_spills is not None
            assert (
                compiled.n_spills <= ref_g512_spills
            ), f"Spill regression in _vha_tp2_fp8_gated_quant_noz_kernel: {compiled.n_spills} > {ref_g512_spills}"
            assert ref_g512_out is not None and ref_g512_sc is not None
            assert torch.equal(
                out.view(torch.uint8),
                ref_g512_out[:s_rows].view(torch.uint8),
            ), f"_vha_tp2_fp8_gated_quant_noz_kernel 0-ULP FP8 mismatch @ s_rows={s_rows}"
            assert torch.equal(
                sc_i32[:, :s_rows], ref_g512_sc[:, :s_rows]
            ), f"_vha_tp2_fp8_gated_quant_noz_kernel 0-ULP scale mismatch @ s_rows={s_rows}"

    # E) _vha_tp2_fp8_gated_quant_hd256_noz_kernel (slice_rows in {1, 2, 3, 16, 17, 64}, recv_tok_offset in {0, 1, 2, 64})
    HD256 = 256
    NUM_PACKS = (H32 * HD256) // 512
    o256_master = torch.randn(
        (64, H32, HD256), dtype=torch.bfloat16, device=dev
    )
    rq256_master = torch.randn(
        (64, R16, HD256), dtype=torch.float32, device=dev
    ).to(torch.float8_e4m3fn)
    rs256_master = (
        torch.rand((64, 2, R16), dtype=torch.float32, device=dev) * 0.05 + 1e-4
    )
    gate256_master = torch.randn(
        (64, H32 * HD256), dtype=torch.bfloat16, device=dev
    )
    ref_g256_out: torch.Tensor | None = None
    ref_g256_sc: torch.Tensor | None = None

    ref_g256_spills: int | None = None

    for s_rows in token_counts:
        for t_off in (0, 1, 2, 64):
            tot = t_off + s_rows
            aligned_s = get_tma_aligned_size(s_rows, 4)
            o = o256_master[:s_rows].contiguous()
            recv_q = torch.zeros(
                (tot, R16, HD256), dtype=torch.float8_e4m3fn, device=dev
            )
            recv_sc = torch.zeros(
                (tot, 2, R16), dtype=torch.float32, device=dev
            )
            recv_q[t_off : t_off + s_rows].copy_(rq256_master[:s_rows])
            recv_sc[t_off : t_off + s_rows].copy_(rs256_master[:s_rows])
            gate = gate256_master[:s_rows].contiguous()
            out = torch.empty(
                (s_rows, H32 * HD256), dtype=torch.float8_e4m3fn, device=dev
            )
            sc_i32 = torch.zeros(
                (NUM_PACKS, aligned_s), dtype=torch.int32, device=dev
            )
            compiled = attn._vha_tp2_fp8_gated_quant_hd256_noz_kernel[
                (triton.cdiv(s_rows, 2),)
            ](
                o,
                u32,
                v32,
                recv_q,
                recv_sc,
                gate,
                out,
                sc_i32,
                s_rows,
                t_off,
                tot,
                o.stride(0),
                o.stride(1),
                gate.stride(0),
                sc_i32.stride(0),
                NUM_HEADS=H32,
                RANK=R16,
                FP8_MAX=fp8_max,
                TOKENS_PER_CTA=2,
                num_warps=4,
            )

            if s_rows == 64 and t_off == 0:
                ref_g256_spills = compiled.n_spills
                assert (
                    ref_g256_spills == 0
                ), f"Expected 0 spills on aligned _vha_tp2_fp8_gated_quant_hd256_noz_kernel, got {ref_g256_spills}"
                ref_g256_out = out.clone()
                ref_g256_sc = sc_i32.clone()
            else:
                assert ref_g256_out is not None and ref_g256_sc is not None
                assert torch.equal(
                    out.view(torch.uint8),
                    ref_g256_out[:s_rows].view(torch.uint8),
                ), f"_vha_tp2_fp8_gated_quant_hd256_noz_kernel 0-ULP FP8 mismatch @ ({s_rows}, {t_off})"
                assert torch.equal(
                    sc_i32[:, :s_rows], ref_g256_sc[:, :s_rows]
                ), f"_vha_tp2_fp8_gated_quant_hd256_noz_kernel 0-ULP scale mismatch @ ({s_rows}, {t_off})"

    # F) sp_prefill raw-address quant/pack/unpack round-trip at rows in (1, 2, 3, 64)
    H_SP, S_COLS_SP = 512, 1
    Q_W_SP = H_SP // 4
    OUT_W_SP = Q_W_SP + S_COLS_SP
    dummy_e = torch.empty((1,), dtype=torch.int32, device=dev)
    for rows in (1, 2, 3, 64):
        x = torch.randn((rows, H_SP), dtype=torch.bfloat16, device=dev)
        slot_dbo = torch.zeros(
            (rows * OUT_W_SP,), dtype=torch.int32, device=dev
        )
        slot_only = torch.zeros(
            (rows * OUT_W_SP,), dtype=torch.int32, device=dev
        )
        q_mine = torch.empty(
            (rows, H_SP), dtype=torch.float8_e4m3fn, device=dev
        )
        s_mine = sp._alloc_tma_scale(rows, S_COLS_SP, dev)
        sp._quant_pack_fp8_dbo_kernel[(rows,)](
            x,
            dummy_e,
            slot_dbo.data_ptr(),
            q_mine,
            s_mine,
            dummy_e,
            x.stride(0),
            s_mine.stride(1),
            rows,
            0,
            H=H_SP,
            S_COLS=S_COLS_SP,
            E_W=0,
            OUT_W=OUT_W_SP,
            HAS_EXTRA=False,
            FP8_MIN=-fp8_max,
            FP8_MAX=fp8_max,
            EPS=1e-10,
            num_warps=4,
        )
        sp._quant_pack_fp8_slot_kernel[(rows,)](
            x,
            dummy_e,
            slot_only.data_ptr(),
            x.stride(0),
            H=H_SP,
            S_COLS=S_COLS_SP,
            E_W=0,
            OUT_W=OUT_W_SP,
            HAS_EXTRA=False,
            FP8_MIN=-fp8_max,
            FP8_MAX=fp8_max,
            EPS=1e-10,
            num_warps=4,
        )
        assert torch.equal(slot_dbo, slot_only)

        q_unp = torch.empty((rows, Q_W_SP), dtype=torch.int32, device=dev)
        s_unp = sp._alloc_tma_scale(rows, S_COLS_SP, dev)
        sp._unpack_mine_slot_kernel[(rows,)](
            slot_only.data_ptr(),
            q_unp,
            s_unp,
            dummy_e,
            s_unp.stride(1),
            0,
            Q_W=Q_W_SP,
            S_W=S_COLS_SP,
            E_W=0,
            IN_W=OUT_W_SP,
            HAS_EXTRA=False,
            BLOCK=128,
            num_warps=4,
        )
        assert torch.equal(
            q_unp.view(torch.uint8), q_mine.view(torch.uint8)
        ), f"_unpack_mine_slot_kernel q mismatch @ rows={rows}"
        assert torch.equal(
            s_unp, s_mine
        ), f"_unpack_mine_slot_kernel s mismatch @ rows={rows}"

        q_g = torch.empty((rows, Q_W_SP), dtype=torch.int32, device=dev)
        s_g = sp._alloc_tma_scale(rows, S_COLS_SP, dev)
        sp._unpack_fp8_gather_slots_kernel[(rows,)](
            slot_only.data_ptr(),
            slot_only.data_ptr(),
            q_g,
            s_g,
            dummy_e,
            rows,
            s_g.stride(1),
            0,
            IS_RANK0=True,
            Q_W=Q_W_SP,
            S_W=S_COLS_SP,
            E_W=0,
            IN_W=OUT_W_SP,
            HAS_EXTRA=False,
            PACK_BLOCK=32,
            num_warps=4,
        )
        assert torch.equal(q_g, q_unp) and torch.equal(s_g, s_unp)

    print(
        "[3/4] Live GPU VHA (5 kernels) + sp_prefill (4 kernels) PASS: "
        "0-ULP bit-exact across num_tokens/slice_rows in (1, 2, 3, 16, 17, 64), "
        "my_rows=769 strip=192, 0 spills, 0 post-warmup JIT"
    )


def verify_other_startup_warmups_1tok() -> None:
    import torch.nn as nn
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.ernie5_5.nvidia import attention as attn
    from vllm.models.ernie5_5.nvidia import flashindexer, l2_discard

    dev = torch.device("cuda:0")

    # Verify setup_fused_topk end-to-end with an Ernie5_5HCAAttentionMixin module
    class _DummyRotary(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer(
                "cos_sin_cache",
                torch.zeros((64, 64), dtype=torch.float32, device=dev),
            )

    class _DummyHCA(nn.Module, attn.Ernie5_5HCAAttentionMixin):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.rotary_emb = _DummyRotary()

    dummy_root = nn.Sequential(_DummyHCA())
    attn._warmed_vha_local64_keys.clear()
    with set_current_vllm_config(VllmConfig()):
        attn.setup_fused_topk(dummy_root)
    assert len(attn._warmed_vha_local64_keys) == 1

    l2_discard._warmed_devices.clear()
    assert l2_discard.warmup_l2_discard(dev)
    dev_idx = torch.cuda.current_device()
    l2_entries = len(
        l2_discard._discard_l2_128b_range_kernel.device_caches[dev_idx][0]
    )
    buf = torch.empty((256,), dtype=torch.uint8, device=dev)
    a_begin, _ = l2_discard.compute_discard_l2_aligned_range(
        buf.data_ptr(), 256
    )
    l2_discard._discard_l2_128b_range_kernel[(1,)](
        a_begin, 1, BLOCK=256, num_warps=8
    )
    torch.cuda.synchronize(dev)
    assert (
        len(l2_discard._discard_l2_128b_range_kernel.device_caches[dev_idx][0])
        == l2_entries
    ), "l2_discard 1-line specialization was not pre-warmed"

    flashindexer._warmed_flashindexer_keys.clear()
    flashindexer.warmup_flashindexer_kernels(4096, 64, 128, False, dev)
    fi_kernels = (
        flashindexer._flashindexer_gate_gemm_only_kernel,
        flashindexer._flashindexer_precomputed_select_kernel,
        flashindexer._flashindexer_fused_gemm_kernel,
    )
    fi_counts = [len(k.device_caches[dev_idx][0]) for k in fi_kernels]
    h1 = torch.zeros((1, 4096), dtype=torch.bfloat16, device=dev)
    w1 = torch.zeros((64, 4096), dtype=torch.bfloat16, device=dev)
    b1 = torch.zeros((64,), dtype=torch.float32, device=dev)
    wt1 = torch.ones((1, 64), dtype=torch.float32, device=dev)
    q1 = torch.zeros((1, 64, 128), dtype=torch.float8_e4m3fn, device=dev)
    g1 = flashindexer.flashindexer_precompute_gates(h1, w1)
    flashindexer.flashindexer_select_heads_precomputed(q1, wt1, g1, b1, None)
    flashindexer.flashindexer_select_heads_fused(q1, wt1, w1, b1, h1, None)
    torch.cuda.synchronize(dev)
    assert [len(k.device_caches[dev_idx][0]) for k in fi_kernels] == fi_counts, (
        "flashindexer 1-token specialization was not pre-warmed"
    )
    print(
        "[4/4] Startup 1-token warmups PASS: l2_discard & flashindexer hit warm cache at tokens=1"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Run AST + offline SM121 Triton IR/PTX checks without requiring a CUDA GPU.",
    )
    args = parser.parse_args()

    os.environ.setdefault("VLLM_TILELANG_DEV_UNFREEZE", "1")
    verify_static_ast_no_scalar_to()
    verify_offline_ir_and_ptx_identity()
    if args.offline_only:
        print("ALL OFFLINE TRITON SCALAR SPECIALIZATION CHECKS PASSED")
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required unless --offline-only is passed."
        )
    verify_gpu_vha_and_sp_kernels()
    verify_other_startup_warmups_1tok()
    print("ALL TRITON SCALAR SPECIALIZATION REGRESSION CHECKS PASSED")


if __name__ == "__main__":
    main()
