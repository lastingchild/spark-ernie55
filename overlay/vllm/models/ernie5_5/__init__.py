# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 (``Ernie5_5_MoeForCausalLM``), vendored from baidu/vLLM-ERNIE.

The files keep the plugin's layout (``UPSTREAM_REV`` names the commit); the
plugin's ``patches.py`` hooks are in-tree edits. Model code lives in
``nvidia/`` and is imported only when the registry resolves an architecture.
"""

MODEL_TYPE = "ernie5_5_moe"
MTP_MODEL_TYPE = "ernie5_5_moe_mtp"
MTP_ARCH = "Ernie5_5MoeMTPModel"
DSPARK_ARCH = "Ernie5_5_MoeDSparkDraftModel"
