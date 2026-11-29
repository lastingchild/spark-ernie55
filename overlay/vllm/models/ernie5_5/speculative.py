# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 hooks in SpeculativeConfig (MTP rewrite, bundled DSpark draft).

Was ``patches._patch_speculative_config`` in baidu/vLLM-ERNIE.
"""

from . import DSPARK_ARCH, MODEL_TYPE, MTP_ARCH, MTP_MODEL_TYPE


def mtp_hf_config_override(hf_config):
    if (
        hf_config.model_type == MODEL_TYPE
        and hf_config.architectures[0] != DSPARK_ARCH
    ):
        hf_config.model_type = MTP_MODEL_TYPE
        n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
        hf_config.update({"n_predict": n_predict, "architectures": [MTP_ARCH]})
    return hf_config


def undo_dspark_rewrite(spec_config) -> None:
    """Restore the ERNIE DSpark draft config rewritten by __post_init__."""
    from .config import Ernie5_5Config

    draft = spec_config.draft_model_config
    hf_config = draft.hf_config
    if spec_config.method != "dspark" or hf_config.architectures != [
        "DSparkDraftModel"
    ]:
        return
    if DSPARK_ARCH not in draft.architectures:
        # Without a draft path the draft config is the target's.
        if not (
            isinstance(hf_config, Ernie5_5Config) and hf_config.bundles_dspark_draft
        ):
            return
        hf_config.to_bundled_dspark_draft()
    hf_config.model_type = MODEL_TYPE
    hf_config.architectures = [DSPARK_ARCH]
    # The rewrite also copied the target quantization; re-derive the
    # draft's own from its checkpoint.
    draft.quantization = spec_config.quantization
    draft._verify_quantization()


def default_bundled_dspark_tokens(spec_config) -> None:
    """vLLM reads the block size only from a draft config; without a draft
    path it needs num_speculative_tokens first, so take it from the target."""
    target = spec_config.target_model_config
    if (
        spec_config.method == "dspark"
        and spec_config.model is None
        and spec_config.num_speculative_tokens is None
        and target is not None
        and getattr(target.hf_config, "bundles_dspark_draft", False)
    ):
        spec_config.num_speculative_tokens = target.hf_config.dspark_block_size
