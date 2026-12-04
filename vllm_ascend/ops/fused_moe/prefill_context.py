# SPDX-License-Identifier: Apache-2.0
"""Identify main-model eager prefill without inspecting NPU tensors."""

from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext, get_forward_context, is_forward_context_available

PREFILL_ATTENTION_STATES = frozenset(("PrefillNoCache", "PrefillCacheHit", "ChunkedPrefill"))


def eager_prefill_context() -> ForwardContext | None:
    if not is_forward_context_available():
        return None
    context = get_forward_context()
    metadata = context.attn_metadata
    if (
        context.cudagraph_runtime_mode != CUDAGraphMode.NONE
        or getattr(context, "capturing", False)
        or getattr(context, "is_draft_model", False)
        or not isinstance(metadata, dict)
    ):
        return None
    # The Ascend runner shares the batch attention state across its layers.
    # Compare the enum names to keep attention backend imports out of MoE setup.
    layer = next(iter(metadata.values()), None)
    state = getattr(layer, "attn_state", None)
    if getattr(state, "name", None) in PREFILL_ATTENTION_STATES:
        return context
    return None
