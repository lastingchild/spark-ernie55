# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 chat-request adjustments, called from OnlineRenderer.preprocess_chat.

Was ``patches._patch_parallel_tool_calls`` / ``_patch_enable_thinking`` in
baidu/vLLM-ERNIE.
"""

import dataclasses


def with_parallel_tool_calls_option(request) -> None:
    """Pass ``parallel_tool_calls=false`` to the chat template as an option.

    The ERNIE template reads ``options.parallel_tool_calls`` and announces
    parallel calls unless it is false; ``ChatParams`` has no such field.
    """
    if not getattr(request, "tools", None):
        return
    if getattr(request, "parallel_tool_calls", True) is not False:
        return
    kwargs = dict(request.chat_template_kwargs or {})
    options = dict(kwargs.get("options") or {})
    options.setdefault("parallel_tool_calls", False)
    kwargs["options"] = options
    request.chat_template_kwargs = kwargs


def without_injected_enable_thinking(request, params):
    """Keep ``enable_thinking`` out of the kwargs unless the user set it.

    vLLM derives ``enable_thinking = reasoning_effort != "none"`` for templates
    that need an explicit opt-in. ERNIE 5.5 thinks by default and renders
    ``reasoning_effort`` itself, so the derived value would turn ``"none"``
    into thinking off and override ``--default-chat-template-kwargs``.
    The renderer and the reasoning parser read these same kwargs.
    """
    template_kwargs = params.chat_template_kwargs
    if (
        "enable_thinking" not in template_kwargs
        or "enable_thinking" in (request.chat_template_kwargs or {})
        or getattr(request, "thinking", None) is not None
    ):
        return params
    return dataclasses.replace(
        params,
        chat_template_kwargs={
            k: v for k, v in template_kwargs.items() if k != "enable_thinking"
        },
    )
