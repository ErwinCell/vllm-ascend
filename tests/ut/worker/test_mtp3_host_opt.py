# SPDX-License-Identifier: Apache-2.0
"""CPU-side differential and fallback tests for fixed-K MTP indices and the MTP3-only greedy path."""

from itertools import product
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from pydantic import TypeAdapter
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor.state import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata

from vllm_ascend.ascend_config import HostOptConfig
from vllm_ascend.sample.rejection_sampler import AscendRejectionSampler
from vllm_ascend.sample.sampler import AscendSampler
from vllm_ascend.worker.host_opt import mtp3
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


def test_independent_opt_in():
    adapter = TypeAdapter(HostOptConfig)
    assert not adapter.validate_python({"mode": "on"}).mtp_enabled
    generic = adapter.validate_python({"mtp_indices": "VERIFY"})
    assert generic.enabled and generic.mtp_enabled and generic.mtp_indices == "verify"
    with pytest.raises(ValueError, match="only one"):
        adapter.validate_python({"mtp_indices": "on", "mtp3_indices": "on"})
    with pytest.raises(ValueError):
        adapter.validate_python({"mtp_indices": True})
    cfg = adapter.validate_python({"mtp3_indices": "VERIFY"})
    assert cfg.enabled and cfg.mtp3_indices == "verify" and cfg.mtp3_greedy == "off"
    assert adapter.validate_python({"mtp3_greedy": "on"}).enabled
    with pytest.raises(ValueError):
        adapter.validate_python({"mtp3_greedy": True})


@pytest.mark.parametrize("bad", [torch.tensor([1, 9]), torch.tensor([1.0, 2.0]), torch.tensor([[1, 2]])])
def test_verifier_rejects_changed_values_dtype_or_shape(bad):
    with pytest.raises(RuntimeError, match="draft_token_ids"):
        mtp3._verify_tensor("draft_token_ids", torch.tensor([1, 2]), bad)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("n", [1, 2, 16])
@pytest.mark.parametrize("offset_type", [None, np.int32])
def test_match_runner_cumsum_dtype_and_values(k, n, offset_type, monkeypatch):
    # Test the original runner's actual index arithmetic on a CPU-only build.
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    runner = object.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.arange_np = np.arange(128, dtype=np.int64)
    runner._arange_scratch = np.empty_like(runner.arange_np)
    runner.input_ids = NS(gpu=torch.arange(128, dtype=torch.int32))
    offsets = runner._get_cumsum_and_arange(
        np.full(n, k + 1, dtype=np.int32), np.empty(128, dtype=np.int64), cumsum_dtype=offset_type
    )
    expected = runner._calc_spec_decode_metadata(np.full(n, k, dtype=np.int32), offsets)
    actual = mtp3.MTPIndices(n, runner.device, k).build(
        runner.input_ids.gpu, n, int32_offsets=offsets.dtype == np.int32
    )
    for field in mtp3._INDEX_FIELDS:
        mtp3._verify_tensor(field, getattr(actual, field), getattr(expected, field))


def test_greedy_verify_rejects_wrong_prefix(monkeypatch):
    r, so = context(monkeypatch)
    fast = mtp3.MTPFastPath(r, HostOptConfig(mtp3_greedy="verify"))
    spec = fast.prepare(r, so, np.array([3]), np.array([3]), np.array([4]))
    wrong = NS(logprobs_tensors=None, sampled_token_ids=torch.zeros((1, 4), dtype=torch.int32))
    monkeypatch.setattr(AscendRejectionSampler, "__call__", lambda *args: wrong)
    with pytest.raises(RuntimeError, match="sampled_token_ids"):
        fast.sample(r, torch.eye(5)[1:], spec, None)
    assert fast.stats["mtp3_greedy"]["verified"] == 0


@pytest.mark.parametrize("n", range(1, 17))
@pytest.mark.parametrize("k", [1, 2, 3, 4, 7])
def test_indices_are_read_only_but_drafts_are_fresh(n, k):
    width = k + 1
    cache = mtp3.MTPIndices(16, torch.device("cpu"), k)
    x = torch.arange(width * n, dtype=torch.int32)
    spec = cache.build(x, n)
    assert spec.num_draft_tokens == [k] * n
    assert spec.cu_num_draft_tokens.tolist() == list(range(k, k * n + 1, k))
    assert spec.cu_num_sampled_tokens.tolist() == list(range(width, width * n + 1, width))
    assert spec.target_logits_indices.tolist() == [width * i + j for i in range(n) for j in range(k)]
    assert spec.bonus_logits_indices.tolist() == list(range(k, width * n, width))
    assert spec.logits_indices.tolist() == list(range(width * n))
    original = [width * i + 1 + j for i in range(n) for j in range(k)]
    x.add_(17)
    second = cache.build(x, n)
    assert spec.draft_token_ids.tolist() == original
    assert second.draft_token_ids.tolist() == [x + 17 for x in original]
    for field in mtp3._INDEX_FIELDS:
        value = getattr(spec, field)
        assert value.dtype == (torch.int64 if field == "logits_indices" else torch.int32)
        assert value.is_contiguous()
        if field != "draft_token_ids":
            assert value.data_ptr() == getattr(second, field).data_ptr()


@pytest.mark.parametrize(
    "drafts,decode,cu,ok",
    [
        ([3], [3], [4], True),
        ([3, 3], [3, 3], [4, 8], True),
        ([3, 0], [3, -1], [4, 260], False),
        ([2, 3], [2, 3], [3, 7], False),
        ([3], [3], [5], False),
        ([3], [-1], [4], False),
        ([3, 3], [3, 3], [5, 8], False),
        ([], [], [], False),
        ([3, 3, 3], [3, 3, 3], [4, 8, 12], False),
    ],
)
def test_uniform_only(drafts, decode, cu, ok):
    assert mtp3.uniform_mtp(np.array(drafts), np.array(decode), np.array(cu), 2, 3) == ok


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_first_rejection_bonus_and_ties(n, dtype):
    table = mtp3.MTPIndices(n, torch.device("cpu"), 3)
    for flags in product((False, True), repeat=n * 3):
        ids = torch.arange(4 * n).reshape(n, 4) + 1
        x = torch.zeros_like(ids, dtype=torch.int32)
        x[:, 1:] = ids[:, :3]
        x[:, 1:] += 10 * (~torch.tensor(flags).reshape(n, 3)).int()
        logits = torch.full((4 * n, 32), -2, dtype=dtype)
        logits.scatter_(1, ids.reshape(-1, 1), 1)
        logits[:, 29] = 1
        spec = table.build(x.flatten(), n)
        out = mtp3.greedy_verify(logits, spec)
        expected = torch.full((n, 4), -1, dtype=torch.int32)
        for i in range(n):
            for j in range(4):
                expected[i, j] = ids[i, j]
                if j < 3 and not flags[i * 3 + j]:
                    break
        torch.testing.assert_close(out.sampled_token_ids, expected)
        assert out.logprobs_tensors is None


def context(monkeypatch):
    monkeypatch.setattr(mtp3, "lmhead_tp_enable", lambda: False)
    md = NS(
        logitsprocs=LogitsProcessors(),
        all_greedy=True,
        all_random=False,
        max_num_logprobs=None,
        logprob_token_ids=None,
        no_penalties=True,
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
    )
    batch = NS(sampling_metadata=md, num_reqs=1, req_ids=["a"], req_prompt_embeds={})
    reject = object.__new__(AscendRejectionSampler)
    reject.synthetic_mode = False
    runner = NS(
        host_opt=NS(async_mtp=True),
        num_spec_tokens=3,
        uses_mrope=False,
        enable_prompt_embeds=False,
        is_pooling_model=False,
        device=torch.device("cpu"),
        max_num_reqs=16,
        parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1, use_ubatching=False),
        vllm_config=NS(watermark_config=None),
        lora_config=None,
        input_batch=batch,
        input_ids=NS(gpu=torch.arange(4, dtype=torch.int32)),
        num_discarded_requests=0,
        requests={"a": NS(sampling_params=SamplingParams(temperature=0))},
        num_prompt_logprobs={},
        sampler=object.__new__(AscendSampler),
        rejection_sampler=reject,
        ascend_config=NS(rejection_sampler_config=NS(enable_block_verify=False, enable_entropy_verify=False)),
    )
    runner._calc_spec_decode_metadata = lambda a, b: mtp3.MTPIndices(1, runner.device, 3).build(runner.input_ids.gpu, 1)
    schedule = NS(scheduled_new_reqs=[], has_structured_output_requests=False)
    return runner, schedule


@pytest.mark.parametrize(
    "reason",
    [
        "grammar",
        "new",
        "discard",
        "random",
        "logprobs",
        "filter",
        "block",
        "entropy",
        "synthetic",
        "cancel",
        "prob",
        "penalty",
        "other",
    ],
)
def test_guards(monkeypatch, reason):
    r, so = context(monkeypatch)
    fast = mtp3.MTPFastPath(r, HostOptConfig(mtp3_indices="verify", mtp3_greedy="on"))
    if reason == "grammar":
        so.has_structured_output_requests = True
    if reason == "new":
        so.scheduled_new_reqs = [object()]
    if reason == "discard":
        r.num_discarded_requests = 1
    spec = fast.prepare(r, so, np.array([3]), np.array([3]), np.array([4]))
    if reason in ("grammar", "new", "discard"):
        assert fast.stats["mtp3_indices"]["fallback"] == 1
    else:
        assert fast.stats["mtp3_indices"]["verified"] == 1
    if reason == "random":
        r.input_batch.sampling_metadata.all_greedy = False
    if reason == "logprobs":
        r.input_batch.sampling_metadata.max_num_logprobs = 1
    if reason == "filter":
        r.input_batch.sampling_metadata.allowed_token_ids_mask = torch.ones(1)
    if reason == "penalty":
        r.requests["a"].sampling_params.repetition_penalty = 1.1
    if reason == "block":
        r.ascend_config.rejection_sampler_config.enable_block_verify = True
    if reason == "entropy":
        r.ascend_config.rejection_sampler_config.enable_entropy_verify = True
    if reason == "synthetic":
        r.rejection_sampler.synthetic_mode = True
    if reason == "cancel":
        fast.cancel()
    if reason == "other":
        spec = r._calc_spec_decode_metadata(None, None)
    assert fast.sample(r, torch.ones(4, 8), spec, torch.ones(1) if reason == "prob" else None) is None


@pytest.mark.parametrize("idx,greedy", [("off", "on"), ("verify", "off"), ("on", "on")])
def test_inputs_independent_and_one_shot(monkeypatch, idx, greedy):
    r, so = context(monkeypatch)
    fast = mtp3.MTPFastPath(r, HostOptConfig(mtp3_indices=idx, mtp3_greedy=greedy))
    assert fast.active() == dict(mtp3_indices=idx != "off", mtp3_greedy=greedy != "off")
    spec = fast.prepare(r, so, np.array([3]), np.array([3]), np.array([4]))
    logits = torch.eye(5)[1:]
    if greedy != "off":
        assert fast.sample(r, logits, spec, None).sampled_token_ids.tolist() == [[1, 2, 3, 4]]
        assert fast.sample(r, logits, spec, None) is None
    r.num_spec_tokens = 2
    assert not any(mtp3.MTPFastPath(r, HostOptConfig(mtp3_indices=idx, mtp3_greedy=greedy)).active().values())


@pytest.mark.parametrize("n", [1, 2])
def test_integrated_cpu_reference_with_real_vocab(n, monkeypatch):
    """Compare both optimizations to the runner and real CPU rejection paths."""
    r, so = context(monkeypatch)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(mtp3.rejection, "HAS_TRITON", False)
    monkeypatch.setattr(mtp3.rejection, "get_ascend_config", lambda: r.ascend_config)
    r.ascend_config.rejection_sampler_config.posterior_threshold = 0.0
    r.ascend_config.rejection_sampler_config.posterior_alpha = 0.0
    r.sampler = AscendSampler()
    r.rejection_sampler = AscendRejectionSampler(r.sampler)
    r.input_batch.num_reqs = n
    r.input_batch.req_ids = list(r.requests) if n == 1 else ["a", "b"]
    r.requests["b"] = NS(sampling_params=SamplingParams(temperature=0))
    r.input_batch.sampling_metadata = SamplingMetadata(
        **vars(r.input_batch.sampling_metadata),
        temperature=None,
        top_p=None,
        top_k=None,
        generators={},
        prompt_token_ids=None,
        frequency_penalties=torch.zeros(n),
        presence_penalties=torch.zeros(n),
        repetition_penalties=torch.ones(n),
        output_token_ids=[[] for _ in range(n)],
    )
    r._arange_scratch = np.empty(32, dtype=np.int64)
    r.arange_np = np.arange(32, dtype=np.int64)
    for method in ["_get_cumsum_and_arange", "_copy_spec_decode_metadata_to_device", "_calc_spec_decode_metadata"]:
        setattr(r, method, getattr(NPUModelRunner, method).__get__(r))
    fast = mtp3.MTPFastPath(r, HostOptConfig(mtp3_indices="verify", mtp3_greedy="verify"))
    drafts = np.full(n, 3, dtype=np.int32)
    cu = np.cumsum(drafts + 1)
    rng = torch.Generator().manual_seed(815)
    for accepted in product(range(4), repeat=n):
        logits = torch.randn((4 * n, 154880), generator=rng).to(torch.bfloat16)
        next_ids = logits.float().argmax(-1).reshape(n, 4)
        ids = torch.zeros_like(next_ids, dtype=torch.int32)
        ids[:, 1:] = next_ids[:, :3]
        for i, k in enumerate(accepted):
            if k < 3:
                ids[i, k + 1] = (ids[i, k + 1] + 1) % 154880
        r.input_ids.gpu = ids.flatten()
        spec = fast.prepare(r, so, drafts, drafts, cu)
        out = fast.sample(r, logits, spec, None)
        assert out is not None
        assert (out.sampled_token_ids >= 0).sum(-1).tolist() == [k + 1 for k in accepted]
    for name in ("mtp3_indices", "mtp3_greedy"):
        assert fast.stats[name]["verified"] == 4**n


@pytest.mark.parametrize("k", [1, 2, 3, 4, 7])
def test_fixed_k_reuses_only_full_decode_rows(monkeypatch, k):
    runner, schedule = context(monkeypatch)
    runner.num_spec_tokens = k
    runner.input_ids.gpu = torch.arange(2 * (k + 1), dtype=torch.int32)
    fast = mtp3.MTPFastPath(runner, HostOptConfig(mtp_indices="on", mtp3_greedy="on", diagnostics=True))
    assert fast.active() == {"mtp_indices": True, "mtp3_greedy": k == 3}
    fallback = object()
    runner._calc_spec_decode_metadata = lambda a, b: fallback
    full = np.array([k], dtype=np.int32)
    cu = np.array([k + 1], dtype=np.int64)
    spec = fast.prepare(runner, schedule, full, full, cu)
    assert spec.num_draft_tokens == [k] and spec.max_spec_len == k
    assert spec.draft_token_ids.tolist() == list(range(1, k + 1))
    if k != 3:
        assert fast.sample(runner, torch.ones(k + 1, 8), spec, None) is None
    assert fast.prepare(runner, schedule, full - 1, full - 1, cu - 1) is fallback
    assert fast.prepare(runner, schedule, full, full, cu + 1) is fallback
    assert fast.prepare(runner, schedule, full, np.array([-1]), cu) is fallback
    assert fast.prepare(runner, schedule, np.array([k, 0]), np.array([k, -1]), np.array([k + 1, k + 2])) is fallback
    assert fast.stats["mtp_indices"] == {"fast": 1, "fallback": 4, "verified": 0}
    assert fast.prepare(runner, schedule, full, full, cu).logits_indices.data_ptr() == spec.logits_indices.data_ptr()


@pytest.mark.parametrize("k", [0, -1])
def test_nonpositive_draft_count_is_not_admitted(monkeypatch, k):
    runner, _ = context(monkeypatch)
    runner.num_spec_tokens = k
    assert not any(mtp3.MTPFastPath(runner, HostOptConfig(mtp_indices="on")).active().values())
    with pytest.raises(ValueError, match="positive"):
        mtp3.MTPIndices(1, runner.device, k)
