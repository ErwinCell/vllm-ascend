# SPDX-License-Identifier: Apache-2.0
"""Fixed-width MTP verification for Ascend V1. Keep authoritative lengths on device."""

from typing import TYPE_CHECKING

import torch
from vllm.logger import logger
from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_ascend.sample import rejection_sampler as rejection
from vllm_ascend.sample.sampler import AscendSampler
from vllm_ascend.utils import lmhead_tp_enable
from vllm_ascend.worker.host_opt.greedy import (
    _BUILTINS,
    compact_greedy_request_eligible,
    metadata_reasons,
    processor_contract,
)

if TYPE_CHECKING:
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

_GREEDY_DRAFTS = 3
_GREEDY_WIDTH = _GREEDY_DRAFTS + 1
_INDEX_FIELDS = (
    "cu_num_draft_tokens",
    "cu_num_sampled_tokens",
    "logits_indices",
    "target_logits_indices",
    "bonus_logits_indices",
    "draft_token_ids",
)


def _verify_tensor(name: str, actual: torch.Tensor, reference: torch.Tensor) -> None:
    # Only the explicit verification mode may copy back to the host. Do not
    # rely on the runtime under test to implement the comparison operators.
    if actual.device != reference.device or actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise RuntimeError(
            f"MTP {name} mismatch: {actual.shape}/{actual.dtype}/{actual.device} vs "
            f"{reference.shape}/{reference.dtype}/{reference.device}"
        )
    if not torch.equal(actual.cpu(), reference.cpu()):
        raise RuntimeError(f"MTP {name} values differ from the reference")


class MTPIndices:
    """One immutable index template for the configured draft count of a runner."""

    def __init__(self, capacity: int, device: torch.device, num_drafts: int):
        if num_drafts <= 0:
            raise ValueError("MTP requires a positive draft count")
        self.num_drafts = num_drafts
        self.width = num_drafts + 1
        ends = torch.arange(1, capacity + 1, dtype=torch.int32)
        flat = torch.arange(capacity * self.width, dtype=torch.int32)
        # K=1 leaves a strided one-column view even after flattening.
        target = flat.view(capacity, self.width)[:, :num_drafts].flatten().contiguous()
        self.cu_draft = (ends * num_drafts).to(device)
        self.cu_sample = (ends * self.width).to(device)
        self.logits = flat.long().to(device)
        self.logits_i32 = flat.to(device)
        self.target = target.to(device)
        self.bonus = (ends * self.width - 1).to(device)
        self.draft_positions = (target + 1).to(device)

    def build(self, input_ids: torch.Tensor, n: int, *, int32_offsets: bool = False) -> SpecDecodeMetadata:
        # Reuse indices only. Token IDs must come from the current input buffer.
        count = n * self.num_drafts
        return SpecDecodeMetadata(
            draft_token_ids=input_ids[self.draft_positions[:count]],
            num_draft_tokens=[self.num_drafts] * n,
            cu_num_draft_tokens=self.cu_draft[:n],
            cu_num_sampled_tokens=self.cu_sample[:n],
            logits_indices=(self.logits_i32 if int32_offsets else self.logits)[: n * self.width],
            target_logits_indices=self.target[:count],
            bonus_logits_indices=self.bonus[:n],
        )


def uniform_mtp(num_drafts, decode_drafts, cu_tokens, capacity: int, k: int) -> bool:
    """Check complete decode rows on CPU, including each cumulative boundary."""
    n = len(num_drafts)
    if k <= 0 or not 0 < n <= capacity or len(cu_tokens) != n or len(decode_drafts) != n:
        return False
    width = k + 1
    if n == 1:
        return int(num_drafts[0]) == k and int(decode_drafts[0]) == k and int(cu_tokens[0]) == width
    return all(
        draft == k and decode == k and end == i * width
        for i, (draft, decode, end) in enumerate(
            zip(num_drafts.tolist(), decode_drafts.tolist(), cu_tokens.tolist()), 1
        )
    )


def greedy_verify(logits: torch.Tensor, spec: SpecDecodeMetadata) -> SamplerOutput:
    """Reduce the full logits once, then reuse the ordinary prefix rejection rules."""
    n = len(spec.num_draft_tokens)
    # Only unmodified greedy scores reach this function. Reshape after argmax,
    # so the large target and bonus vocabulary tensors are never materialized.
    ids = logits.argmax(dim=-1).view(n, _GREEDY_WIDTH)
    target = ids[:, :_GREEDY_DRAFTS].contiguous().view(-1)
    bonus = ids[:, _GREEDY_DRAFTS:].to(torch.int32).contiguous()
    output = torch.full((n, _GREEDY_WIDTH), PLACEHOLDER_TOKEN_ID, device=logits.device, dtype=torch.int32)
    if rejection.HAS_TRITON and logits.device.type == "npu":
        grid, block = rejection.cal_grid_and_block_size(n)
        rejection.rejection_greedy_sample_with_triton(
            output,
            spec.num_draft_tokens,
            spec.cu_num_draft_tokens,
            spec.draft_token_ids,
            target,
            bonus,
            None,
            _GREEDY_DRAFTS,
            grid,
            block,
        )
    else:
        rejection.rejection_greedy_sample_pytorch(
            output,
            spec.cu_num_draft_tokens,
            spec.draft_token_ids,
            target,
            bonus,
            spec.num_draft_tokens,
            _GREEDY_DRAFTS,
        )
    return SamplerOutput(sampled_token_ids=output, logprobs_tensors=None)


def _eligible(runner, logits, spec, draft_probs):
    batch = runner.input_batch
    n = batch.num_reqs
    meta = batch.sampling_metadata
    cfg = runner.ascend_config.rejection_sampler_config
    if (
        draft_probs is not None
        or type(runner.rejection_sampler) is not rejection.AscendRejectionSampler
        or runner.rejection_sampler.synthetic_mode
        or cfg.enable_block_verify
        or cfg.enable_entropy_verify
        or type(runner.sampler) is not AscendSampler
        or runner.num_prompt_logprobs
        or logits.ndim != 2
        or logits.shape[0] != _GREEDY_WIDTH * n
        or logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or len(spec.num_draft_tokens) != n
        or any(k != _GREEDY_DRAFTS for k in spec.num_draft_tokens)
        or spec.max_spec_len != _GREEDY_DRAFTS
        or len(batch.req_ids) != n
        or metadata_reasons(meta, _BUILTINS)
    ):
        return False
    for rid in batch.req_ids:
        params = runner.requests[rid].sampling_params
        if params is None or not compact_greedy_request_eligible(params):
            return False
    return True


class MTPFastPath:
    """One owner per runner. Authorization for a batch is tied to its metadata object."""

    def __init__(self, runner: "NPUModelRunner", config):
        self.k = runner.num_spec_tokens
        # The V6 flag retains its K=3-only contract.
        self.index_key = "mtp_indices" if config.mtp_indices != "off" else "mtp3_indices"
        self.modes = {self.index_key: getattr(config, self.index_key), "mtp3_greedy": config.mtp3_greedy}
        self.track = config.diagnostics
        self.stats = {name: dict(fast=0, fallback=0, verified=0) for name in self.modes}
        parallel = runner.parallel_config
        supported = (
            runner.host_opt.async_mtp
            and self.k > 0
            and parallel.tensor_parallel_size == parallel.data_parallel_size == 1
            and not parallel.use_ubatching
            and not runner.uses_mrope
            and not getattr(runner, "uses_xdrope_dim", 0)
            and not runner.enable_prompt_embeds
            and not runner.is_pooling_model
            and not lmhead_tp_enable()
        )
        use_indices = config.mtp_indices != "off" or (self.k == _GREEDY_DRAFTS and config.mtp3_indices != "off")
        self.indices = MTPIndices(runner.max_num_reqs, runner.device, self.k) if supported and use_indices else None
        self.greedy = (
            supported
            and self.k == _GREEDY_DRAFTS
            and config.mtp3_greedy != "off"
            and runner.lora_config is None
            and runner.vllm_config.watermark_config is None
            and processor_contract(runner.input_batch.sampling_metadata) is not None
        )
        self._batch = None
        logger.info("MTP fast paths k=%s modes=%s active=%s", self.k, self.modes, self.active())

    def active(self):
        return {self.index_key: self.indices is not None, "mtp3_greedy": self.greedy}

    def record(self, name: str, fast: bool):
        if not self.track and self.modes[name] != "verify":
            return
        stats = self.stats[name]
        stats["fast" if fast else "fallback"] += 1
        if fast and self.modes[name] == "verify":
            stats["verified"] += 1
        if self.track and stats["fast" if fast else "fallback"] == 1:
            logger.info("MTP k=%s %s %s mode=%s", self.k, name, "hit" if fast else "fallback", self.modes[name])

    def prepare(self, runner, scheduled, drafts, decode_drafts, cu_tokens):
        self._batch = None
        uniform = (
            (self.indices is not None or self.greedy)
            and not scheduled.scheduled_new_reqs
            and not scheduled.has_structured_output_requests
            and not runner.num_discarded_requests
            and not runner.input_batch.req_prompt_embeds
            and uniform_mtp(drafts, decode_drafts, cu_tokens, runner.max_num_reqs, self.k)
        )
        fast = uniform and self.indices is not None
        if fast:
            spec = self.indices.build(runner.input_ids.gpu, len(drafts), int32_offsets=cu_tokens.dtype.itemsize == 4)
            if self.modes[self.index_key] == "verify":
                reference = runner._calc_spec_decode_metadata(drafts, cu_tokens)
                for field in _INDEX_FIELDS:
                    _verify_tensor(field, getattr(spec, field), getattr(reference, field))
                if spec.num_draft_tokens != reference.num_draft_tokens:
                    raise RuntimeError("MTP draft counts differ from the reference")
        else:
            spec = runner._calc_spec_decode_metadata(drafts, cu_tokens)
        if self.modes[self.index_key] != "off":
            self.record(self.index_key, fast)
        if self.greedy and uniform:
            self._batch = spec
        return spec

    def cancel(self):
        self._batch = None

    def sample(self, runner, logits, spec, draft_probs):
        authorized = spec is self._batch and spec is not None
        self._batch = None
        if not authorized or not _eligible(runner, logits, spec, draft_probs):
            self.record("mtp3_greedy", False)
            return None
        out = greedy_verify(logits, spec)
        if self.modes["mtp3_greedy"] == "verify":
            reference = runner.rejection_sampler(spec, draft_probs, logits, runner.input_batch.sampling_metadata)
            if reference.logprobs_tensors is not None:
                raise RuntimeError("MTP3 greedy skipped required logprobs")
            _verify_tensor("sampled_token_ids", out.sampled_token_ids, reference.sampled_token_ids)
        self.record("mtp3_greedy", True)
        return out
