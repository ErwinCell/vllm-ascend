# SPDX-License-Identifier: Apache-2.0
# Adapted from boostkit/vllm !48 for the Ascend V1 output projection.
"""Cold binding of standard and explicitly registered complete output heads."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from threading import Lock
from typing import Any, Protocol

import torch
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

from vllm_ascend.ops.vocab_parallel_embedding import (
    AscendLogitsProcessor,
    AscendParallelLMHead,
    AscendVocabParallelEmbedding,
    VocabParallelMode,
)
from vllm_ascend.worker.host_opt.output_head_discovery import discover_standard_head

# get_top_tokens packs candidate IDs into fp32 for the TP collective.
_MAX_EXACT_VOCAB = 2**24
_PROCESSOR_METHODS = tuple(
    (name, getattr(AscendLogitsProcessor, name), getattr(AscendLogitsProcessor, name).__code__)
    for name in ("forward", "_apply_head", "_get_logits", "_get_logits_normal", "_gather_logits", "get_top_tokens")
)
_QUANT_APPLY = UnquantizedEmbeddingMethod.apply
_QUANT_CODE = _QUANT_APPLY.__code__


class OutputHead(Protocol):
    """Complete hidden-to-final-score semantics and optional greedy capability.

    compute_logits returns exactly the model's final Tensor or None. Greedy
    must preserve the argmax of those final scores, including the final token
    ID tie order. Its state contract covers frozen head/TP state. Graph input
    preparation only describes the raw input: transforms belong in the captured
    greedy callable. Cross-phase replay requires the optional explicit
    compact_greedy_cudagraph_contract, never merely the presence of a method.
    Standard automatic bindings admit ordinary torch.Tensor sample hidden;
    tensor subclasses retain the original complete-head and sampler path.
    """

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None: ...

    def supports_compact_greedy(self) -> bool: ...

    def output_head_contract(self) -> tuple[Any, ...] | None: ...

    def compute_greedy_token_ids(self, hidden_states: torch.Tensor) -> torch.Tensor: ...

    def get_compact_greedy_cudagraph_input(self, hidden_states: torch.Tensor) -> torch.Tensor | None: ...


def _serialize_contract(contract: tuple[Any, ...]) -> str:
    def check(value, depth=0):
        if depth > 16:
            raise ValueError("provider contract nesting is too deep")
        if value is None or type(value) in (bool, int, str):
            return
        if type(value) is float and math.isfinite(value):
            return
        if type(value) in (tuple, list):
            for item in value:
                check(item, depth + 1)
            return
        if type(value) is dict and all(type(key) is str for key in value):
            for item in value.values():
                check(item, depth + 1)
            return
        raise ValueError("provider contract must contain finite JSON metadata")

    check(contract)
    return json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class BoundOutputHead:
    output_head: OutputHead | None = None
    logits_fn: Callable[[torch.Tensor], torch.Tensor | None] | None = None
    greedy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    graph_input_fn: Callable[[torch.Tensor], torch.Tensor | None] | None = None
    contract_json: str | None = None
    reason: str = "output_head_not_registered"
    graph_contract_json: str | None = None

    @property
    def binding_verified(self) -> bool:
        return self.output_head is not None and all(
            getattr(method, "__self__", None) is self.output_head
            for method in (self.logits_fn, self.greedy_fn, self.graph_input_fn)
        )

    @property
    def supported(self) -> bool:
        return not self.reason and self.contract_json is not None and self.binding_verified


@dataclass(frozen=True)
class _Registration:
    factory: Callable[[Any], OutputHead]
    compute_logits: Callable


# Workers register model adapters during initialization. Only the exact class
# and factory live for the process lifetime. Never store model tensors here.
_ADAPTERS: dict[type, _Registration] = {}
_REGISTRY_LOCK = Lock()


def register_output_head_adapter(model_type: type, factory: Callable[[Any], OutputHead]) -> None:
    """Register a complete adapter for one exact class; reject conflicting owners.

    Subclasses require separate reviewed registrations. Replacing compute_logits
    invalidates the registration rather than silently transferring its contract.
    Registration and mutation belong to the model's cold lifecycle.
    """
    compute = getattr(model_type, "compute_logits", None)
    if not isinstance(model_type, type) or not callable(factory) or not callable(compute):
        raise ValueError("output head registration requires a class, factory and logits")
    registration = _Registration(factory, compute)
    with _REGISTRY_LOCK:
        previous = _ADAPTERS.get(model_type)
        if previous is not None and previous != registration:
            raise ValueError("output head adapter already registered for this exact class")
        _ADAPTERS[model_type] = registration


def _graph_contract(provider: OutputHead) -> str | None:
    """Read optional cross-phase capability once without disabling compact."""
    try:
        method = getattr(provider, "compact_greedy_cudagraph_contract", None)
        if not callable(method) or getattr(method, "__self__", None) is not provider:
            return None
        contract = method()
        if type(contract) is not tuple or not contract or contract[0] != "phase_independent_sample_hidden_v1":
            return None
        return _serialize_contract(contract)
    except Exception:
        # Optional metadata cannot disable the existing compact/decode paths.
        return None


def resolve_output_head(model: Any) -> BoundOutputHead:
    """Prove and bind a full standard head, or a registered special adapter."""
    automatic = BoundOutputHead(reason="standard_output_head_unproven")
    call = discover_standard_head(model)
    if call is not None:
        try:
            automatic = _bind_output_head(StandardOutputHeadAdapter(call, get_tp_group()))
            if automatic.supported:
                return automatic
        except (AttributeError, TypeError, ValueError, NotImplementedError):
            automatic = BoundOutputHead(reason="invalid_output_head_contract")
    with _REGISTRY_LOCK:
        registration = _ADAPTERS.get(type(model))
    if registration is None:
        return automatic
    original = getattr(model, "compute_logits", None)
    if (
        "compute_logits" in vars(model)
        or getattr(original, "__self__", None) is not model
        or getattr(original, "__func__", None) is not registration.compute_logits
        or getattr(type(model), "compute_logits", None) is not registration.compute_logits
    ):
        return BoundOutputHead(reason="model_compute_logits_changed")
    try:
        return _bind_output_head(registration.factory(model))
    except (AttributeError, TypeError, ValueError, NotImplementedError):
        return BoundOutputHead(reason="invalid_output_head_contract")


def _bind_output_head(head: OutputHead) -> BoundOutputHead:
    try:
        logits = getattr(head, "compute_logits", None)
        greedy = getattr(head, "compute_greedy_token_ids", None)
        graph_input = getattr(head, "get_compact_greedy_cudagraph_input", None)
        supports = getattr(head, "supports_compact_greedy", None)
        contract_fn = getattr(head, "output_head_contract", None)
        if (
            not callable(logits)
            or not callable(greedy)
            or not callable(graph_input)
            or not callable(supports)
            or not callable(contract_fn)
        ):
            return BoundOutputHead(reason="invalid_output_head_interface")
        if supports() is not True:
            return BoundOutputHead(head, logits, greedy, graph_input, reason="output_head_declined")
        contract = contract_fn()
        if type(contract) is not tuple or not contract:
            return BoundOutputHead(reason="output_head_contract_missing")
        bound = BoundOutputHead(head, logits, greedy, graph_input, _serialize_contract(contract), "")
        if not bound.binding_verified:
            return BoundOutputHead(reason="output_head_methods_not_bound")
        return replace(bound, graph_contract_json=_graph_contract(head))
    except (AttributeError, TypeError, ValueError, NotImplementedError):
        return BoundOutputHead(reason="invalid_output_head_contract")


class StandardOutputHeadAdapter:
    """Bind an ordinary Ascend projection after proving the complete call."""

    def __init__(self, call, tp):
        self.logits_fn = call.logits_fn
        self.compute, self.contract = _standard_projection(call, tp)

    def compute_logits(self, hidden_states):
        return self.logits_fn(hidden_states)

    def supports_compact_greedy(self):
        return self.compute is not None

    def output_head_contract(self):
        return self.contract if self.compute is not None else None

    def compute_greedy_token_ids(self, hidden_states):
        if self.compute is None:
            raise RuntimeError("Unsupported compact output projection")
        return self.compute(hidden_states)

    def get_compact_greedy_cudagraph_input(self, hidden_states):
        return hidden_states[:1].contiguous() if type(hidden_states) is torch.Tensor else None

    def compact_greedy_cudagraph_contract(self):
        return ("phase_independent_sample_hidden_v1", self.output_head_contract())


def _standard_projection(call, tp):
    """Accept only an unmodified standard projection over contiguous TP shards."""
    head, processor = call.head, call.processor
    if type(processor) is not AscendLogitsProcessor or type(head) not in (
        AscendParallelLMHead,
        AscendVocabParallelEmbedding,
    ):
        return None, "unknown projection"
    if (
        processor.logits_as_input
        or type(head.quant_method) is not UnquantizedEmbeddingMethod
        or "apply" in vars(head.quant_method)
        or type(head.quant_method).apply is not _QUANT_APPLY
        or _QUANT_APPLY.__code__ is not _QUANT_CODE
        or any(
            name in vars(processor) or getattr(type(processor), name) is not fn or fn.__code__ is not code
            for name, fn, code in _PROCESSOR_METHODS
        )
        or head._forward_hooks
        or head._forward_pre_hooks
        or processor._forward_hooks
        or processor._forward_pre_hooks
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or head.parallel_mode is not VocabParallelMode.STANDARD
        or head.output_reduce_group is not tp
        or head.tp_size != tp.world_size
        or head.tp_rank != tp.rank_in_group
        or (tp.world_size > 1 and not processor.use_all_gather)
        or torch._C._is_torch_function_mode_enabled()
    ):
        return None, "unsupported projection implementation"
    weight, bias = head.weight, call.bias
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not weight.is_contiguous()
        or (
            bias is not None
            and (
                not isinstance(bias, torch.Tensor)
                or bias.shape != (weight.shape[0],)
                or bias.dtype != weight.dtype
                or bias.device != weight.device
                or not bias.is_contiguous()
            )
        )
    ):
        return None, "unsupported projection storage"
    shard, width = head.shard_indices, weight.shape[0]
    vocab, rank = processor.org_vocab_size, tp.rank_in_group
    start, end = rank * width, min((rank + 1) * width, vocab)
    if not (
        0 < vocab < _MAX_EXACT_VOCAB
        and start < end
        and width * tp.world_size >= vocab
        and head.org_vocab_size == head.num_embeddings == vocab
        and head.num_added_embeddings == 0
        and shard.padded_org_vocab_start_index == start
        and shard.padded_org_vocab_end_index == start + width
        and shard.org_vocab_start_index == start
        and shard.org_vocab_end_index == end
        and shard.num_org_vocab_padding == width - (end - start)
        and math.isfinite(processor.scale)
        and processor.scale > 0
        and (processor.soft_cap is None or math.isfinite(processor.soft_cap) and processor.soft_cap > 0)
    ):
        return None, "unsupported vocab partition or scale"
    contract = (
        call.contract,
        type(head).__name__,
        tuple(weight.shape),
        str(weight.dtype),
        bias is not None,
        vocab,
        processor.scale,
        processor.soft_cap,
        str(processor.head_dtype),
    )
    return partial(processor.get_top_tokens, head, embedding_bias=bias), contract
