# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime loader for AOT-compiled SM121 zero-spill ERNIE 5.5 native CUDA ops."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

_LOADED: Optional[bool] = None
_ENABLED = os.environ.get("SPARK_ERNIE_SM121_OPS", "1").strip() != "0"


def ensure_sm121_ops_loaded() -> bool:
    """Load `/opt/spark-ernie55/native/ernie55_sm121_ops.so` once if present."""
    global _LOADED
    if _LOADED is not None:
        return _LOADED
    if not _ENABLED:
        _LOADED = False
        return False
    if hasattr(torch.ops, "ernie55_sm121") and hasattr(
        torch.ops.ernie55_sm121, "fused_split_sigmoid_topk10_routing"
    ):
        _LOADED = True
        return True

    candidates = []
    env_so = os.environ.get("SPARK_ERNIE_SM121_SO", "").strip()
    if env_so:
        candidates.append(Path(env_so))
    native_dir = os.environ.get("VLLM_NATIVE_CACHE_DIR", "/opt/spark-ernie55/native")
    candidates.append(Path(native_dir) / "ernie55_sm121_ops.so")
    candidates.append(Path("/opt/spark-ernie55/native/ernie55_sm121_ops.so"))

    for so_path in candidates:
        if so_path.is_file():
            try:
                torch.ops.load_library(str(so_path))
                _LOADED = hasattr(torch.ops, "ernie55_sm121")
                return _LOADED
            except OSError:
                continue
    _LOADED = False
    return False
