# SPDX-License-Identifier: Apache-2.0
# Derived from boostkit/vllm !48, adapted to Ascend's V1 sampler and ACL graphs.
"""Cold TP agreement and strict request admission for compact greedy output."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm import envs
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.distributed import get_pp_group, get_tp_group
from vllm.logger import logger
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor,
    MinPLogitsProcessor,
    MinTokensLogitsProcessor,
)
from vllm.v1.sample.logits_processor.state import LogitsProcessors

from vllm_ascend.sample.sampler import AscendSampler
from vllm_ascend.utils import embedding_tp_enable, lmhead_tp_enable
from vllm_ascend.worker.host_opt.output_head import resolve_output_head
from vllm_ascend.worker.host_opt.sample_logits_graph import SampleLogitsGraph

_BUILTINS = (
    (MinTokensLogitsProcessor, "min_toks"),
    (LogitBiasLogitsProcessor, "biases"),
    (MinPLogitsProcessor, "min_p_count"),
)
_METADATA_FIELDS = (
    "all_greedy",
    "all_random",
    "max_num_logprobs",
    "logprob_token_ids",
    "no_penalties",
    "allowed_token_ids_mask",
    "bad_words_token_ids",
    "logitsprocs",
)


def compact_greedy_request_eligible(params: SamplingParams) -> bool:
    """Retain the original conservative request gate before bypassing sampling."""
    return (
        params.temperature == 0.0
        and params.logprobs is None
        and params.prompt_logprobs is None
        and getattr(params, "logprob_token_ids", None) is None
        and getattr(params, "prompt_logprob_token_ids", None) is None
        and params.presence_penalty == 0.0
        and params.frequency_penalty == 0.0
        and params.repetition_penalty == 1.0
        and params.min_tokens == 0
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and not params._bad_words_token_ids
        and params.structured_outputs is None
        and getattr(params, "thinking_token_budget", None) is None
        and getattr(params, "trace_decode_token_ids", None) is None
        and params.extra_args is None
        and getattr(params, "repetition_detection", None) is None
        and not getattr(params, "logits_processors", None)
        and params.top_k <= 0
        and params.top_p == 1.0
        and params.min_p == 0.0
    )


@dataclass(frozen=True)
class GreedyTokenOutput:
    sampled_token_ids: torch.Tensor

    def __post_init__(self) -> None:
        if self.sampled_token_ids.ndim != 1 or self.sampled_token_ids.dtype != torch.int64:
            raise ValueError("greedy tokens must be a 1D int64 tensor")


def metadata_reasons(metadata, builtins) -> list[str]:
    """Recheck actual sampler state, including custom and live built-in processors."""
    if any(not hasattr(metadata, name) for name in _METADATA_FIELDS):
        return ["unknown_metadata_schema"]
    reasons = []
    checks = (
        ("greedy", metadata.all_greedy is True and metadata.all_random is False),
        (
            "logprobs",
            metadata.max_num_logprobs is None and not metadata.logprob_token_ids,
        ),
        ("penalties", metadata.no_penalties is True),
        ("allowed_mask", metadata.allowed_token_ids_mask is None),
        ("bad_words", not metadata.bad_words_token_ids),
    )
    for name, okay in checks:
        if not okay:
            reasons.append(name)
    holder = getattr(metadata, "thinking_budget_state_holder", None)
    if holder is not None and (not hasattr(holder, "has_tracked_requests") or holder.has_tracked_requests()):
        reasons.append("thinking_budget")
    processors = metadata.logitsprocs
    if any(type(getattr(processors, name, None)) is not list for name in ("non_argmax_invariant", "argmax_invariant")):
        return reasons + ["unknown_processor_schema"]
    for processor in list(processors.non_argmax_invariant) + list(processors.argmax_invariant):
        active = True
        for kind, attribute in builtins:
            if type(processor) is kind:
                active = bool(getattr(processor, attribute, True))
                break
        if active:
            reasons.append("active_or_custom_processor")
    return reasons


def processor_contract(metadata):
    """Admit only built-ins whose activity follows shared request lifecycle data."""
    processors = getattr(metadata, "logitsprocs", None)
    if (
        any(not hasattr(metadata, name) for name in _METADATA_FIELDS)
        or type(processors) is not LogitsProcessors
        or getattr(metadata, "thinking_budget_state_holder", None) is not None
    ):
        return None
    builtins = {
        MinTokensLogitsProcessor: ("min_toks", dict),
        LogitBiasLogitsProcessor: ("biases", dict),
        MinPLogitsProcessor: ("min_p_count", int),
    }
    contract = []
    for name in ("non_argmax_invariant", "argmax_invariant"):
        members = getattr(processors, name, None)
        if type(members) is not list:
            return None
        for processor in members:
            schema = builtins.get(type(processor))
            if schema is None:
                return None
            attribute, expected = schema
            if type(getattr(processor, attribute, None)) is not expected:
                return None
            contract.append(
                (
                    name,
                    type(processor).__module__,
                    type(processor).__qualname__,
                    attribute,
                )
            )
    return tuple(contract)


class CompactGreedy:
    """Only broadcast lifecycle facts can change the collective shape at runtime."""

    def __init__(self, runner, config):
        self.config = config
        self.tp = get_tp_group()
        self.graph = None
        self.calls = self.hits = self.consumed = 0
        self.fallbacks = {}
        self.admission = {}
        self.prompt_logprobs = set()
        metadata = runner.input_batch.sampling_metadata
        self.processors = metadata.logitsprocs
        processors = processor_contract(metadata)
        supported = (
            get_pp_group().world_size == 1
            and runner.speculative_config is None
            and runner.lora_config is None
            and not runner.is_pooling_model
            and not runner.broadcast_pp_output
            and not runner.parallel_config.enable_elastic_ep
            and not runner.parallel_config.use_ubatching
            and runner.parallel_config.data_parallel_size == 1
            # In 0.30 SamplingParams.watermarking defaults to True even when
            # the engine has no watermark. Reject configured engines as a whole.
            and runner.vllm_config.watermark_config is None
            and not runner.use_dcp
            and runner.parallel_config.prefill_context_parallel_size == 1
            and not lmhead_tp_enable()
            and not embedding_tp_enable()
            and not getattr(runner.vllm_config, "weight_transfer_config", None)
            and type(runner.sampler) is AscendSampler
            and not envs.VLLM_COMPUTE_NANS_IN_LOGITS
            and processors is not None
            and not runner.requests
        )
        head = resolve_output_head(runner.get_model()) if supported else None
        contract = None
        if head is not None and head.supported:
            contract = (
                type(head.output_head).__module__,
                type(head.output_head).__qualname__,
                head.contract_json,
                head.graph_contract_json,
                processors,
                config.graph_scope,
                config.sample_logits_graph,
            )
        peers = self.agree(contract)
        ready = contract is not None and all(other == contract for other in peers)
        self.compute = head.greedy_fn if ready else None
        self.graph_input = head.graph_input_fn if ready else None
        self.phase_independent = ready and head.graph_contract_json is not None
        self.reason = "" if ready else ("execution or processors" if head is None else head.reason or "TP disagreement")
        logger.info("Compact greedy enabled=%s reason=%s", ready, self.reason)

    def agree(self, value):
        if self.tp.world_size == 1:
            return [value]
        with torch.inference_mode(False):
            peers = [None] * self.tp.world_size
            torch.distributed.all_gather_object(peers, value, group=self.tp.cpu_group)
        return peers

    def update(self, scheduled):
        if self.compute is None:
            return
        for rid in scheduled.finished_req_ids:
            self.admission.pop(rid, None)
            self.prompt_logprobs.discard(rid)
        for request in scheduled.scheduled_new_reqs:
            params = request.sampling_params
            if params is not None and params.prompt_logprobs is not None:
                self.prompt_logprobs.add(request.req_id)
            eligible = params is not None and request.lora_request is None and compact_greedy_request_eligible(params)
            self.admission[request.req_id] = (params, eligible)

    def select(self, runner, hidden, scheduled, mode, max_query_len):
        self.calls += 1
        reason = None
        if self.compute is None:
            reason = "unsupported"
        elif scheduled.has_structured_output_requests:
            reason = "grammar"
        elif self.prompt_logprobs:
            reason = "prompt_logprobs"
        else:
            scheduled_ids = scheduled.num_scheduled_tokens
            batch = runner.input_batch
            if len(scheduled_ids) != batch.num_reqs or set(batch.req_ids[: batch.num_reqs]) != set(scheduled_ids):
                raise RuntimeError("Compact scheduled request layout changed")
            for rid in scheduled_ids:
                cached = self.admission.get(rid)
                if cached is None or runner.requests[rid].sampling_params is not cached[0]:
                    raise RuntimeError("Compact request lifecycle changed")
                if not cached[1]:
                    reason = "request_features"
        if reason is not None:
            self.fallbacks[reason] = self.fallbacks.get(reason, 0) + 1
            return runner.model.compute_logits(hidden)

        # Never fall back on local evidence after peers have chosen compact TP.
        if (
            type(hidden) is not torch.Tensor
            or hidden.ndim != 2
            or hidden.shape[0] != batch.num_reqs
            or runner.num_prompt_logprobs
            or batch.sampling_metadata.logitsprocs is not self.processors
            or metadata_reasons(batch.sampling_metadata, _BUILTINS)
        ):
            raise RuntimeError("Compact greedy sampling contract changed")
        if self.graph is None:
            ids = self.compute(hidden)
        else:
            eligible = self.config.graph_scope == "all_admitted" or (
                mode != CUDAGraphMode.NONE and max_query_len == 1 and not runner.with_prefill
            )
            ids = self.graph.run(hidden, eligible=eligible)
        self.hits += 1
        return GreedyTokenOutput(ids)

    def consume(self, runner, output, spec):
        if (
            spec is not None
            or output.sampled_token_ids.shape != (runner.input_batch.num_reqs,)
            or metadata_reasons(runner.input_batch.sampling_metadata, _BUILTINS)
        ):
            raise RuntimeError("Greedy token result no longer matches the sampler")
        self.consumed += 1
        return SamplerOutput(sampled_token_ids=output.sampled_token_ids.int().unsqueeze(-1), logprobs_tensors=None)

    @torch.inference_mode()
    def capture(self, runner):
        config = self.config
        if self.compute is None or not config.sample_logits_graph or runner.model_config.enforce_eager:
            return 0
        if config.graph_scope == "all_admitted" and not self.phase_independent:
            logger.info("Compact token graph disabled because the output head depends on the forward phase")
            return 0
        if self.graph is not None:
            raise RuntimeError("Invalidate the previous compact graph before recapture")
        if runner.compilation_config.cudagraph_mode == CUDAGraphMode.NONE or runner.model_config.enable_sleep_mode:
            return 0
        sizes = config.graph_capture_sizes or runner.compilation_config.cudagraph_capture_sizes or ()
        sizes = [n for n in sizes if n <= runner.max_num_reqs]
        graph = SampleLogitsGraph(self.compute, max_memory_bytes=config.graph_max_bytes, output_kind="token_ids")
        stream = torch.npu.Stream(device=runner.device)
        pool = torch.npu.graph_pool_handle()

        def capture_head(call):
            torch.npu.synchronize()
            reserved = torch.npu.memory_reserved()
            free = torch.npu.mem_get_info()[0]
            captured = torch.npu.NPUGraph()
            with torch.npu.graph(captured, pool=pool, stream=stream):
                output = call()
            torch.npu.synchronize()
            cost = max(torch.npu.memory_reserved() - reserved, free - torch.npu.mem_get_info()[0], output.nbytes)
            return captured, output, cost

        with set_current_vllm_config(runner.vllm_config):
            _, example = runner._dummy_run(
                1,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                uniform_decode=True,
                allow_microbatching=False,
                skip_eplb=True,
            )
            template = self.graph_input(example)
            if not (
                type(template) is torch.Tensor
                and template.ndim == 2
                and template.shape[0] > 0
                and template.shape[1:] == example.shape[1:]
                and template.stride() == example.stride()
                and template.device == example.device
                and template.dtype == example.dtype
            ):
                template = None
            # prepare() checks the input on all TP ranks before calling the head.
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                graph.prepare(template, sizes, agree=self.agree, capture=capture_head)
            torch.npu.synchronize()
        self.graph = graph
        status = graph.snapshot()
        logger.info("Compact token graph status=%s", status)
        return status["retained_bytes"]

    def invalidate(self):
        if self.graph is not None:
            torch.npu.synchronize()
            self.graph.invalidate("weights changed")
        self.compute = None
        self.graph_input = None
        self.admission.clear()
        self.prompt_logprobs.clear()

    def status(self):
        return {
            "compact_greedy": dict(
                supported=self.compute is not None,
                reason=self.reason,
                calls=self.calls,
                hits=self.hits,
                consumed=self.consumed,
                fallbacks=sum(self.fallbacks.values()),
                fallback_reasons=dict(self.fallbacks),
            ),
            "graph": self.graph.snapshot() if self.graph is not None else {"status": "disabled"},
        }
