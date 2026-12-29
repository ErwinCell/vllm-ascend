# SPDX-License-Identifier: Apache-2.0
"""Differential coverage for the opt-in V1 Ascend host paths."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from pydantic import TypeAdapter
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor.state import LogitsProcessors
from vllm.v1.worker import gpu_model_runner

from vllm_ascend.ascend_config import HOST_PATHS, HostOptConfig
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, AscendParallelLMHead, VocabParallelMode
from vllm_ascend.sample.sampler import AscendSampler
from vllm_ascend.worker.host_opt import greedy as greedy_module
from vllm_ascend.worker.host_opt.greedy import CompactGreedy, GreedyTokenOutput, compact_greedy_request_eligible
from vllm_ascend.worker.host_opt.output_head import register_output_head_adapter, resolve_output_head
from vllm_ascend.worker.host_opt.output_head_discovery import discover_standard_head
from vllm_ascend.worker.host_opt.paths import HostPaths, can_skip_gather, stage_slots
from vllm_ascend.worker.host_opt.sample_logits_graph import SampleLogitsGraph
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


def test_default_and_override():
    cfg = TypeAdapter(HostOptConfig).validate_python({})
    assert not cfg.enabled and not cfg.compact_greedy and not cfg.sample_logits_graph
    assert all(cfg.path_mode(k) == "off" for k in HOST_PATHS)
    cfg = TypeAdapter(HostOptConfig).validate_python(dict(mode="VERIFY", inputs="off", graph_capture_sizes=[4, 1, 4]))
    assert cfg.path_mode("inputs") == "off"
    assert cfg.path_mode("metadata") == "verify"
    assert cfg.graph_capture_sizes == (1, 4)


@pytest.mark.parametrize(
    "options",
    [
        None,
        {"inputs": ""},
        {"other": True},
        {"positions": False},
        {"graph_scope": "prefill"},
        {"sample_logits_graph": True},
        {"graph_capture_sizes": [1, False]},
        {"graph_capture_sizes": []},
        {"graph_max_bytes": -1},
        {"arena_max_reqs": 0},
        {"diagnostics": 1},
    ],
)
def test_invalid_config(options):
    with pytest.raises(ValueError):
        TypeAdapter(HostOptConfig).validate_python(options)


def test_skip_requires_full_device_replacement():
    runner = NS(
        input_batch=NS(prev_sampled_token_ids=torch.ones(2, 1), req_prompt_embeds={}),
        enable_prompt_embeds=False,
        uses_mrope=False,
        uses_xdrope_dim=0,
        use_async_scheduling=True,
        prev_positions=NS(np=np.array([1, 0])),
    )
    scheduled = NS(scheduled_spec_decode_tokens={})
    assert can_skip_gather(runner, scheduled, 2, 2)
    assert not can_skip_gather(runner, scheduled, 2, 3)
    runner.prev_positions.np[1] = -1
    assert not can_skip_gather(runner, scheduled, 2, 2)
    runner.prev_positions.np[1] = 0
    runner.input_batch.req_prompt_embeds = {0: object()}
    assert not can_skip_gather(runner, scheduled, 2, 2)
    runner.input_batch.req_prompt_embeds.clear()
    scheduled.scheduled_spec_decode_tokens = {"a": [1]}
    assert not can_skip_gather(runner, scheduled, 2, 2)


def test_slots_at_logical_block_boundary_and_padding():
    table = NS(block_size=4, block_table=NS(np=np.array([[5, 9], [7, 4]], np.int32)))
    slots = np.zeros(6, np.int32)
    stage_slots(table, slots, np.array([0, 0, 1]), np.array([3, 4, 1]))
    assert slots.tolist() == [23, 36, 29, -1, -1, -1]
    for pos in (-1, 8):
        with pytest.raises(ValueError):
            stage_slots(table, slots, np.array([0]), np.array([pos]))


def buffer(n, dtype=torch.int32):
    cpu = torch.zeros(n, dtype=dtype)
    return NS(cpu=cpu, np=cpu.numpy(), gpu=cpu.clone())


def make_runner():
    batch = NS(
        num_computed_tokens_cpu_tensor=torch.tensor([2, 3], dtype=torch.int32),
        block_table=NS(block_tables=[]),
        num_reqs=2,
        req_ids=["a", "b"],
        token_ids_cpu=np.zeros((2, 6), np.int32),
        is_token_ids=np.zeros((2, 6), bool),
        num_tokens=np.array([2, 3], np.int32),
        num_tokens_no_spec=np.array([2, 3], np.int32),
    )
    runner = NS(
        speculative_config=None,
        parallel_config=NS(enable_elastic_ep=False, prefill_context_parallel_size=1),
        use_async_scheduling=True,
        use_dcp=False,
        use_compress=False,
        _has_gdn=False,
        need_accepted_tokens=False,
        sparse_kv_offload_enabled=False,
        max_num_reqs=2,
        max_model_len=6,
        query_start_loc=buffer(4),
        discard_request_mask=buffer(2, torch.bool),
        discard_request_indices=buffer(2, torch.long),
        num_discarded_requests=1,
        num_scheduled_tokens=buffer(2),
        num_computed_tokens=torch.zeros(2, dtype=torch.int32),
        device=torch.device("cpu"),
        pin_memory=False,
        input_batch=batch,
        requests={rid: NS(output_token_ids=[]) for rid in batch.req_ids},
    )
    runner.query_start_loc.np[:3] = [0, 2, 3]
    runner.discard_request_indices.np[0] = 1
    runner.discard_request_mask.np[1] = True
    return runner


def test_arena_coalesces_and_preserves_padding():
    runner = make_runner()
    host = HostPaths(runner, HostOptConfig(arena="verify"))
    before = runner.query_start_loc.gpu.data_ptr()
    host.upload(runner, np.array([2, 1]), None, None)
    assert runner.query_start_loc.gpu.tolist() == [0, 2, 3, -1]
    assert runner.discard_request_mask.gpu.tolist() == [False, True]
    assert runner.discard_request_indices.gpu[0] == 1
    assert runner.num_scheduled_tokens.gpu.tolist() == [2, 1]
    assert runner.num_computed_tokens.tolist() == [2, 3]
    runner.query_start_loc.np[1] = 1
    host.upload(runner, np.array([1]), None, None)
    assert runner.query_start_loc.gpu.tolist() == [0, 1, -1, -1]
    assert runner.query_start_loc.gpu.data_ptr() == before
    assert host.stats["arena"]["verified"] == 2


def test_arena_refusal_keeps_original_buffers():
    runner = make_runner()
    original = runner.query_start_loc.gpu
    host = HostPaths(runner, HostOptConfig(arena="on", positions="on", arena_max_reqs=1))
    assert host.arena is None and not host.positions
    assert runner.query_start_loc.gpu is original


@pytest.mark.parametrize(
    ("sampled", "invalid", "expected"),
    [
        ([[55], []], None, 55),
        (None, {1}, -1),
    ],
)
def test_commit_preserves_discarded_requests(sampled, invalid, expected):
    pytest.importorskip("vllm_ascend._host_opt_native")
    runner = make_runner()
    host = HostPaths(runner, HostOptConfig(bookkeeping="verify"))
    assert host.commit(runner, sampled, invalid, 2)
    assert runner.input_batch.num_tokens_no_spec.tolist() == [3, 3]
    assert runner.input_batch.num_tokens.tolist() == [3, 3]
    assert runner.requests["a"].output_token_ids == [expected]
    assert not runner.requests["b"].output_token_ids


def test_reject_before_any_commit():
    native = pytest.importorskip("vllm_ascend._host_opt_native")
    batch = make_runner().input_batch
    ids, flags, lengths = batch.token_ids_cpu, batch.is_token_ids, batch.num_tokens_no_spec
    for tokens in ([[123], [2, 3]], [[123], [2**40]], [[123], [True]]):
        assert native.commit_arrays(ids, flags, lengths, tokens, None, 2, 6) is None
        assert not ids.any() and not flags.any() and lengths.tolist() == [2, 3]


@pytest.mark.parametrize(
    ("q", "kv", "total", "maximum", "expected"),
    [
        ([0, 1], [17], 1, 1, (1, 0, 1, 0)),
        ([0, 2, 4], [2, 5], 4, 2, (0, 2, 0, 4)),
        ([0, 1, 2, 7], [3, 7, 9], 7, 5, (2, 1, 2, 5)),
        ([0, 1, 2, 3, 4], [4, 7, 8, 0], 3, 1, (4, 0, 3, 0)),
    ],
)
def test_fia_metadata(q, kv, total, maximum, expected):
    native = pytest.importorskip("vllm_ascend._host_opt_native")
    assert native.build_metadata(np.array(q, np.int32), np.array(kv, np.int32), total, maximum, 1) == (
        expected,
        q[1:],
        kv,
    )


def test_fia_refuses_unknown_layout():
    native = pytest.importorskip("vllm_ascend._host_opt_native")
    lengths = np.array([2, 3], np.int32)
    for q in (np.array([0, 2, 1], np.int32), np.array([0, 2, 4], np.int64), np.array([0, 2], np.int32)):
        assert native.build_metadata(q, lengths, 3, 2, 1) is None


def test_request_features_and_lifecycle():
    greedy = SamplingParams(temperature=0)
    # vLLM 0.30 sets this request flag by default, including on ordinary engines.
    assert greedy.watermarking
    assert compact_greedy_request_eligible(greedy)
    for opts in (
        dict(logprobs=1),
        dict(prompt_logprobs=1),
        dict(repetition_penalty=1.2),
        dict(temperature=1.0),
        dict(allowed_token_ids=[4]),
        dict(logit_bias={5: 1}),
    ):
        assert not compact_greedy_request_eligible(SamplingParams(**{"temperature": 0, **opts}))
    manager = CompactGreedy.__new__(CompactGreedy)
    manager.compute, manager.admission, manager.prompt_logprobs = object(), {}, set()
    request = NS(req_id="reused", sampling_params=SamplingParams(temperature=0, prompt_logprobs=1), lora_request=None)
    schedule = NS(scheduled_new_reqs=[request], finished_req_ids=set())
    manager.update(schedule)
    assert manager.prompt_logprobs and not manager.admission["reused"][1]
    request.sampling_params = greedy
    schedule.finished_req_ids.add("reused")
    manager.update(schedule)
    assert not manager.prompt_logprobs and manager.admission["reused"][1]
    schedule.scheduled_new_reqs.clear()
    manager.update(schedule)
    assert not manager.admission


def test_refuse_nonstandard_head():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(4, 2)
            self.logits_processor = torch.nn.Identity()

        def compute_logits(self, hidden):
            return self.logits_processor(self.lm_head, hidden)

    class Scaled(Model):
        def compute_logits(self, hidden):
            return self.logits_processor(self.lm_head, hidden) * 2

    assert discover_standard_head(Model()) is not None
    assert discover_standard_head(Scaled()) is None
    with pytest.raises(ValueError):
        GreedyTokenOutput(torch.ones(2, 1, dtype=torch.int32))


def test_graph_replay_ownership_miss_and_invalidation():
    def project(hidden):
        return hidden.argmax(dim=1)

    def capture(call):
        out = call()
        return NS(replay=lambda: out.copy_(call())), out, out.nbytes

    graph = SampleLogitsGraph(project, output_kind="token_ids", max_memory_bytes=1024)
    graph.prepare(torch.zeros(1, 2), [1], agree=lambda plan: [plan, plan], capture=capture)
    first = graph.run(torch.tensor([[0.0, 1.0]]), eligible=True)
    second = graph.run(torch.tensor([[1.0, 0.0]]), eligible=True)
    assert first.tolist() == [1] and second.tolist() == [0]
    assert graph.run(torch.ones(2, 2), eligible=True).tolist() == [0, 0]
    assert graph.snapshot()["replays"] == 2 and graph.snapshot()["fallback_count"] == 1
    graph.invalidate("weights")
    assert not graph.snapshot()["prepared"]
    graph.prepare(torch.zeros(1, 2), [1], agree=lambda plan: [plan, None], capture=capture)
    assert not graph.snapshot()["prepared"]


@pytest.mark.parametrize("unsupported", ["use_dcp", "use_compress", "_has_gdn", "sparse_kv_offload_enabled"])
def test_special_layout_uses_original_buffers(unsupported):
    runner = make_runner()
    setattr(runner, unsupported, True)
    original = runner.query_start_loc.gpu
    host = HostPaths(runner, HostOptConfig(mode="on"))
    assert not any(host.active().values())
    assert runner.query_start_loc.gpu is original


def test_native_extension_unavailable(monkeypatch):
    def unavailable(_):
        raise ImportError("no extension")

    monkeypatch.setattr("vllm_ascend.worker.host_opt.paths.import_module", unavailable)
    runner = make_runner()
    cfg = HostOptConfig(inputs="on", bookkeeping="on", metadata="on")
    host = HostPaths(runner, cfg)
    assert host.inputs and not host.bookkeeping and not host.metadata
    assert host.reasons["native"] == "no extension"


def test_budget_exceeded_does_not_publish_a_partial_graph():
    graph = SampleLogitsGraph(lambda x: x.argmax(dim=1), output_kind="token_ids", max_memory_bytes=512)
    graph.prepare(torch.ones(1, 4), [1, 2], agree=lambda p: [p], capture=lambda fn: (None, fn(), 512))
    status = graph.snapshot()
    assert status["reason"] == "memory_budget"
    assert not status["keys"] and not status["retained_bytes"]
    assert graph.run(torch.tensor([[0.0, 1.0, 0.0, 0.0]]), eligible=True).tolist() == [1]


def test_sample_contract_failure_does_not_enter_another_collective():
    manager = CompactGreedy.__new__(CompactGreedy)
    manager.calls = 0
    manager.compute = lambda _: pytest.fail("entered compact collective")
    manager.prompt_logprobs = set()
    manager.admission = {"r": (SamplingParams(temperature=0), True)}
    scheduled = NS(num_scheduled_tokens={"r": 1}, has_structured_output_requests=False)
    runner = NS(
        input_batch=NS(num_reqs=1, req_ids=["r"]),
        requests={"r": NS(sampling_params=SamplingParams(temperature=0))},
        model=NS(compute_logits=lambda _: pytest.fail("entered full logits collective")),
    )
    with pytest.raises(RuntimeError, match="lifecycle"):
        manager.select(runner, torch.zeros(1, 2), scheduled, None, 1)


def test_fia_random_cpu_mirrors():
    native = pytest.importorskip("vllm_ascend._host_opt_native")
    rng = np.random.default_rng(84)
    for n in (1, 2, 17, 257):
        for n_decode in (0, n // 2, n):
            query = np.ones(n, dtype=np.int32)
            query[n_decode:] = rng.integers(2, 128, size=n - n_decode)
            lengths = query + rng.integers(0, 1024, dtype=np.int32, size=n)
            offsets = np.zeros(n + 1, np.int32)
            np.cumsum(query, out=offsets[1:])
            total = int(offsets[-1])
            split, ends, seq = native.build_metadata(offsets, lengths, total, int(query.max()), 1)
            assert split == (n_decode, n - n_decode, n_decode, total - n_decode)
            assert ends == offsets[1:].tolist() and seq == lengths.tolist()


@pytest.mark.parametrize("fused", [False, True])
def test_preserve_rc2_slot_buffer_ownership(fused):
    runner = make_runner()
    slots = buffer(8)
    original = slots.gpu
    tables = runner.input_batch.block_table
    tables._can_fuse_slot_mapping = fused
    tables.block_tables = [NS(is_circular_group=not fused, is_mamba_group=False, dcp_world_size=1, slot_mapping=slots)]
    host = HostPaths(runner, HostOptConfig(arena="on", positions="on"))
    assert host.arena is not None and not host.positions
    assert slots.gpu is original


def test_pcp_keeps_original_host_path():
    runner = make_runner()
    runner.parallel_config.prefill_context_parallel_size = 2
    assert not any(HostPaths(runner, HostOptConfig(mode="verify")).active().values())


def test_custom_head_registration_is_exact_and_invalidates_on_override():
    class ShiftedModel:
        def compute_logits(self, x):
            return x.roll(1, dims=1)

    class Child(ShiftedModel):
        pass

    class Adapter:
        def __init__(self, model):
            self.model = model

        def supports_compact_greedy(self):
            return True

        def compute_logits(self, hidden):
            return self.model.compute_logits(hidden)

        def output_head_contract(self):
            return ("shifted", 1)

        def compute_greedy_token_ids(self, hidden):
            return self.compute_logits(hidden).argmax(dim=1)

        def get_compact_greedy_cudagraph_input(self, hidden):
            return hidden

    register_output_head_adapter(ShiftedModel, Adapter)
    register_output_head_adapter(ShiftedModel, Adapter)
    with pytest.raises(ValueError, match="already registered"):
        register_output_head_adapter(ShiftedModel, lambda x: Adapter(x))
    obj = ShiftedModel()
    bound = resolve_output_head(obj)
    assert bound.supported and bound.graph_contract_json is None
    assert bound.greedy_fn(torch.tensor([[2.0, 1.0]])).tolist() == [1]
    assert not resolve_output_head(Child()).supported
    obj.compute_logits = lambda x: x
    assert not resolve_output_head(obj).supported


def test_rc2_standard_head_matches_greedy_and_rejects_alternate_groups(monkeypatch):
    tp = NS(world_size=1, rank_in_group=0)
    monkeypatch.setattr("vllm_ascend.worker.host_opt.output_head.get_tp_group", lambda: tp)
    monkeypatch.setattr(
        "vllm.model_executor.layers.vocab_parallel_embedding.dispatch_unquantized_gemm",
        lambda: lambda layer, x, weight, bias: torch.nn.functional.linear(x, weight, bias),
    )

    class Standard(torch.nn.Module):
        def compute_logits(self, hidden):
            logits = self.logits_processor(self.lm_head, hidden)
            return logits

    model = Standard()
    head = object.__new__(AscendParallelLMHead)
    torch.nn.Module.__init__(head)
    head.parallel_mode = VocabParallelMode.STANDARD
    head.output_reduce_group = tp
    head.tp_size, head.tp_rank = 1, 0
    head.quant_method = UnquantizedEmbeddingMethod()
    head.weight = torch.nn.Parameter(torch.tensor([[2.0, 0.0], [2.0, 0.0], [0.0, 2.0], [99.0, 99.0]]))
    head.num_embeddings = head.org_vocab_size = 3
    head.num_added_embeddings = 0
    head.shard_indices = NS(
        padded_org_vocab_start_index=0,
        padded_org_vocab_end_index=4,
        org_vocab_start_index=0,
        org_vocab_end_index=3,
        num_org_vocab_padding=1,
    )
    processor = object.__new__(AscendLogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.logits_as_input, processor.use_all_gather = False, True
    processor.soft_cap, processor.scale, processor.head_dtype = 1.0, 2.0, None
    processor.org_vocab_size = processor.vocab_size = 3
    model.logits_processor, model.lm_head = processor, head
    bound = resolve_output_head(model)
    assert bound.supported and bound.graph_contract_json is not None
    hidden = torch.eye(2)
    expected = model.compute_logits(hidden).argmax(dim=1)
    assert expected.tolist() == [0, 2]
    assert torch.equal(expected, bound.greedy_fn(hidden))
    head.parallel_mode = VocabParallelMode.PCP_X_TP
    assert not resolve_output_head(model).supported


@pytest.mark.parametrize("watermarked", [False, True])
def test_runner_greedy_admission_and_async_consumption(monkeypatch, watermarked):
    tp = NS(world_size=1, rank_in_group=0)
    monkeypatch.setattr(greedy_module, "get_tp_group", lambda: tp)
    monkeypatch.setattr(greedy_module, "get_pp_group", lambda: tp)
    monkeypatch.setattr(greedy_module, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(greedy_module, "embedding_tp_enable", lambda: False)
    monkeypatch.setattr(greedy_module.envs, "VLLM_COMPUTE_NANS_IN_LOGITS", False)
    calls = []

    def score(x):
        calls.append("full")
        return x

    def compact(x):
        calls.append("compact")
        return x.argmax(dim=1)

    binding = NS(
        supported=True,
        output_head=object(),
        contract_json="test",
        graph_contract_json=None,
        greedy_fn=compact,
        graph_input_fn=lambda x: x,
    )
    monkeypatch.setattr(greedy_module, "resolve_output_head", lambda _: binding)
    metadata = NS(
        logitsprocs=LogitsProcessors(),
        all_greedy=True,
        all_random=False,
        max_num_logprobs=None,
        logprob_token_ids=None,
        no_penalties=True,
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
    )
    batch = NS(
        req_ids=["r"],
        num_reqs=1,
        sampling_metadata=metadata,
        update_async_output_token_ids=lambda: calls.append("update"),
    )
    runner = NS(
        input_batch=batch,
        speculative_config=None,
        lora_config=None,
        is_pooling_model=False,
        broadcast_pp_output=False,
        use_dcp=False,
        sampler=object.__new__(AscendSampler),
        parallel_config=NS(
            enable_elastic_ep=False, use_ubatching=False, data_parallel_size=1, prefill_context_parallel_size=1
        ),
        vllm_config=NS(watermark_config=object() if watermarked else None),
        requests={},
        model=NS(compute_logits=score),
        get_model=lambda: object(),
        num_prompt_logprobs={},
    )
    runner.compact_greedy = CompactGreedy(runner, HostOptConfig(compact_greedy=True))
    req = NS(req_id="r", sampling_params=SamplingParams(temperature=0), lora_request=None)
    schedule = NS(
        num_scheduled_tokens={"r": 1},
        scheduled_new_reqs=[req],
        finished_req_ids=set(),
        has_structured_output_requests=False,
    )
    runner.requests["r"] = req
    runner.compact_greedy.update(schedule)
    x = torch.tensor([[1.0, 5.0]])
    output = runner.compact_greedy.select(runner, x, schedule, None, 1)
    if watermarked:
        assert output is x and calls == ["full"]
    else:
        assert isinstance(output, GreedyTokenOutput)
        result = NPUModelRunner._sample(runner, output, None)
        assert result.sampled_token_ids.tolist() == [[1]]
        assert result.sampled_token_ids.dtype == torch.int32
        assert calls == ["compact", "update"]
        assert runner.compact_greedy.consumed == 1
        runner.execute_model_state = NS(logits=output)
        with pytest.raises(RuntimeError, match="Consume pending"):
            NPUModelRunner._invalidate_compact_greedy(runner)
        runner.execute_model_state = None
        NPUModelRunner._invalidate_compact_greedy(runner)
        assert runner.compact_greedy is None


def make_async_mtp_runner():
    runner = make_runner()
    runner.speculative_config = NS(method="mtp")
    runner.use_async_spec_decode = True
    runner.parallel_config.pipeline_parallel_size = 1
    runner.ascend_config = NS(kvaf_config=NS(enabled=False))
    runner.enable_prompt_embeds = runner.uses_mrope = False
    runner.input_batch.req_prompt_embeds = {}
    runner.prev_positions = buffer(2, torch.long)
    runner.prev_positions.np[:] = [1, 0]
    runner.input_batch.prev_sampled_token_ids = torch.tensor([[11], [21]], dtype=torch.int32)
    runner._draft_token_ids = torch.tensor([[12, 13, 14], [22, 23, 24]], dtype=torch.int32)
    runner.prev_num_spec_tokens = 3
    runner.input_ids = buffer(8)
    runner.input_ids.gpu[:] = torch.tensor([21, 22, 23, 24, 11, 12, 13, 14])
    return runner


def test_async_mtp_preserves_corrected_device_lengths():
    runner = make_async_mtp_runner()
    counts = runner.num_computed_tokens
    counts[:] = torch.tensor([1, 2])
    host = HostPaths(runner, HostOptConfig(mode="verify"))
    assert host.inputs and host.arena and host.arena.device_corrected
    assert not host.positions and not host.metadata
    runner.query_start_loc.np[:3] = [0, 4, 8]
    host.upload(runner, np.array([4, 4]), None, None)
    assert runner.num_computed_tokens is counts
    assert counts.tolist() == [1, 2]
    assert runner.query_start_loc.gpu.tolist() == [0, 4, 8, -1]
    assert runner.num_scheduled_tokens.gpu.tolist() == [4, 4]
    assert host.stats["arena"]["verified"] == 1


def test_mtp_gather_matches_device_scatter_and_detects_bad_row():
    runner = make_async_mtp_runner()
    host = HostPaths(runner, HostOptConfig(inputs="verify"))
    schedule = NS(scheduled_spec_decode_tokens={"a": [1, 2, 3], "b": [4, 5, 6]}, num_scheduled_tokens={"a": 4, "b": 4})
    assert can_skip_gather(runner, schedule, 2, 8)
    host.verify_input(runner, 2, 8)
    runner.input_ids.gpu[2] = -1
    with pytest.raises(AssertionError):
        host.verify_input(runner, 2, 8)
    schedule.scheduled_spec_decode_tokens["a"] = [1]
    assert not can_skip_gather(runner, schedule, 2, 6)
    assert not can_skip_gather(runner, schedule, 2, 8)
    schedule.scheduled_spec_decode_tokens["a"] = [1, 2, 3]
    runner._draft_token_ids = None
    assert not can_skip_gather(runner, schedule, 2, 8)


@pytest.mark.parametrize("row", [0, 1])
@pytest.mark.parametrize("width", [1, 2, 3, 5])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_mtp_row_matches_original_input_scatter(monkeypatch, row, width, dtype):
    monkeypatch.setattr(gpu_model_runner, "PIN_MEMORY", False)
    runner = make_async_mtp_runner()
    runner.input_batch.req_ids = ["b"]
    runner.input_batch.num_reqs = 1
    runner.prev_positions.np[0] = row
    runner.prev_num_spec_tokens = width
    runner._pp_recv_work = None
    runner.device = torch.device("cpu")
    runner._draft_token_ids = torch.arange(4 * width, dtype=dtype).reshape(2, -1)[:, ::2]
    total = width + 1
    schedule = NS(scheduled_spec_decode_tokens={"b": [0] * width}, num_scheduled_tokens={"b": total})
    host = HostPaths(runner, HostOptConfig(inputs="verify"))
    buf = runner.input_ids.gpu
    pointer = buf.data_ptr()
    for step in range(2):
        # A reused row must reflect the new sample and drafts, including
        # the case where a larger previous batch has compacted to one row.
        runner.input_batch.prev_sampled_token_ids.add_(step)
        runner._draft_token_ids.add_(step)
        buf.fill_(-11)
        gpu_model_runner.GPUModelRunner._prepare_input_ids(runner, schedule, 1, total, np.array([total]))
        expected = buf.clone()
        buf[:total].fill_(-7)
        assert can_skip_gather(runner, schedule, 1, total)
        assert host.copy_mtp_row(runner, 1, total)
        assert runner.input_ids.gpu.data_ptr() == pointer
        assert torch.equal(buf, expected)
        assert torch.all(buf[total:] == -11)
        host.verify_input(runner, 1, total)


@pytest.mark.parametrize("case", ["new", "sample_oob", "draft_oob", "partial", "extra", "width", "pp", "embed"])
def test_single_mtp_row_fallback(case):
    runner = make_async_mtp_runner()
    runner.input_batch.req_ids = ["a"]
    runner.input_batch.num_reqs = 1
    schedule = NS(scheduled_spec_decode_tokens={"a": [1, 2, 3]}, num_scheduled_tokens={"a": 4})
    if case == "new":
        runner.prev_positions.np[0] = -1
    elif case == "sample_oob":
        runner.input_batch.prev_sampled_token_ids = runner.input_batch.prev_sampled_token_ids[:1]
    elif case == "draft_oob":
        runner._draft_token_ids = runner._draft_token_ids[:1]
    elif case == "partial":
        schedule.scheduled_spec_decode_tokens["a"].pop()
    elif case == "extra":
        schedule.num_scheduled_tokens["a"] = 5
    elif case == "width":
        runner.prev_num_spec_tokens = 2
    elif case == "pp":
        runner._pp_recv_work = object()
    else:
        runner.input_batch.req_prompt_embeds = {0: object()}
    assert not can_skip_gather(runner, schedule, 1, 4)


def test_mtp_direct_copy_refuses_other_layouts():
    runner = make_async_mtp_runner()
    host = HostPaths(runner, HostOptConfig(inputs="on"))
    original = runner.input_ids.gpu.clone()
    assert not host.copy_mtp_row(runner, 2, 8)
    assert not host.copy_mtp_row(runner, 1, 1)
    runner.input_batch.prev_sampled_token_ids = torch.ones(2, 2, dtype=torch.int32)
    assert not host.copy_mtp_row(runner, 1, 4)
    assert torch.equal(runner.input_ids.gpu, original)


def test_mtp_arena_reuse_after_batch_shrink():
    r = make_async_mtp_runner()
    host = HostPaths(r, HostOptConfig(arena="verify"))
    r.query_start_loc.np[:] = [0, 4, 8, 9]
    r.num_discarded_requests = 1
    r.discard_request_indices.np[0] = 1
    r.discard_request_mask.np[:] = [False, True]
    old_view = r.query_start_loc.gpu.data_ptr()
    host.upload(r, np.array([4, 4]), None, None)
    assert r.discard_request_indices.gpu[0] == 1
    assert r.discard_request_mask.gpu.tolist() == [False, True]
    r.query_start_loc.np[:2] = [0, 1]
    r.num_discarded_requests = 0
    host.upload(r, np.array([1]), None, None)
    r.query_start_loc.np[1] = 99
    assert r.query_start_loc.gpu.tolist() == [0, 1, -1, -1]
    assert r.query_start_loc.gpu.data_ptr() == old_view
    assert r.num_scheduled_tokens.gpu[0] == 1
    assert host.arena._request_views[0][1] == 1


def test_mtp_native_commit_uses_one_placeholder_per_valid_row():
    pytest.importorskip("vllm_ascend._host_opt_native")
    runner = make_async_mtp_runner()
    host = HostPaths(runner, HostOptConfig(bookkeeping="verify"))
    assert host.bookkeeping and host.commit(runner, None, {1}, 2)
    assert runner.input_batch.num_tokens_no_spec.tolist() == [3, 3]
    assert runner.input_batch.num_tokens.tolist() == [3, 3]
    assert runner.requests["a"].output_token_ids == [-1]
    assert runner.requests["b"].output_token_ids == []
    assert host.stats["bookkeeping"]["verified"] == 1


@pytest.mark.parametrize("reason", ["other_method", "sync", "pipeline", "kvaf"])
def test_mtp_falls_back_for_unreviewed_layouts(reason):
    runner = make_async_mtp_runner()
    if reason == "other_method":
        runner.speculative_config.method = "eagle"
    elif reason == "sync":
        runner.use_async_spec_decode = False
    elif reason == "pipeline":
        runner.parallel_config.pipeline_parallel_size = 2
    else:
        runner.ascend_config.kvaf_config.enabled = True
    host = HostPaths(runner, HostOptConfig(mode="on"))
    assert not any(host.active().values())
