# SPDX-License-Identifier: Apache-2.0
"""P0-4 controls, completion events and shared-expert stream dependencies."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pydantic import TypeAdapter, ValidationError

from vllm_ascend.ascend_config import HostOptConfig
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


def test_p04_is_opt_in():
    adapter = TypeAdapter(HostOptConfig)
    default = adapter.validate_python({})
    assert default.moe_streams is False
    assert default.diagnostics is False
    for enabled in (False, True):
        config = adapter.validate_python({"moe_streams": enabled, "diagnostics": not enabled})
        assert config.moe_streams is enabled
        assert config.diagnostics is not enabled


@pytest.mark.parametrize("key", ["moe_streams", "diagnostics"])
@pytest.mark.parametrize("value", [0, 1, "true", "false", None])
def test_p04_requires_json_booleans(key, value):
    with pytest.raises(ValidationError):
        TypeAdapter(HostOptConfig).validate_python({key: value})


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("async_decode", [False, True])
def test_p04_copy_completion_preserves_dependencies(monkeypatch, enabled, async_decode):
    # Replay the stream context and the host buffer's active prefix without an NPU.
    producer = object()
    copy_stream = Mock()
    current = producer
    trace = []
    metadata = torch.tensor([1, 4], dtype=torch.int32)
    expected = torch.tensor([1, 4, -1], dtype=torch.int32)
    result = torch.full_like(expected, -1)
    token_ids = torch.tensor([76, 77], dtype=torch.int32)

    @contextmanager
    def select_stream(stream):
        nonlocal current
        assert stream is copy_stream and current is producer
        current = stream
        trace.append("enter")
        try:
            yield
        finally:
            trace.append("exit")
            current = producer

    def wait_for_producer(stream):
        assert current is copy_stream and stream is producer
        trace.append("wait")

    def record(*args):
        assert current is copy_stream
        assert args == ((copy_stream,) if enabled else ())
        torch.testing.assert_close(result, expected)
        trace.append("record")

    class HostBuffer:
        def __getitem__(self, indices):
            assert indices == slice(None, metadata.shape[0])
            return self

        def copy_(self, source, *, non_blocking):
            assert non_blocking is True and current is copy_stream and source is metadata
            result[: source.shape[0]].copy_(source)
            trace.append("copy")

    monkeypatch.setattr(torch.npu, "stream", select_stream)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: current)
    copy_stream.wait_stream.side_effect = wait_for_producer
    runner = SimpleNamespace(
        ascend_config=SimpleNamespace(host_opt_config=HostOptConfig(moe_streams=enabled)),
        input_batch=SimpleNamespace(),
        valid_sampled_token_count_copy_stream=copy_stream,
        valid_sampled_token_count_cpu=HostBuffer(),
        valid_sampled_token_count_event=SimpleNamespace(record=record),
        valid_sampled_token_count_gpu=None,
        use_async_spec_decode=async_decode,
    )
    NPUModelRunner._copy_valid_sampled_token_count(runner, token_ids, metadata)
    assert trace == ["enter", "wait", "copy", "record", "exit"]
    assert current is producer
    assert runner.valid_sampled_token_count_gpu is (metadata if async_decode else None)
    torch.testing.assert_close(runner.input_batch.prev_sampled_token_ids, token_ids[:, None])


def test_p04_no_completion_event(monkeypatch):
    monkeypatch.setattr(torch.npu, "current_stream", Mock(side_effect=AssertionError("unnecessary stream lookup")))
    runner = SimpleNamespace(valid_sampled_token_count_event=None)
    NPUModelRunner._copy_valid_sampled_token_count(runner, torch.tensor([3]), torch.tensor([1]))


@pytest.mark.parametrize("overlap", [False, True])
def test_p04_shared_expert_wait_policy(monkeypatch, overlap):
    stream = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    shared = AscendSharedExperts.__new__(AscendSharedExperts)
    shared.multistream_overlap = overlap
    event = object()
    milestones = RoutedMoEMilestones(routed_dispatch_start=event)
    # A fused backend can expose no fine-grained events. A partially supplied
    # set, however, must still enforce the remaining dependencies in multistream.
    shared._wait_for_routed_stage(RoutedMoEMilestones(), None, "combine")
    stream.wait_event.assert_not_called()
    shared._wait_for_routed_stage(milestones, event, "dispatch")
    if overlap:
        stream.wait_event.assert_called_once_with(event)
        with pytest.raises(RuntimeError, match="combine"):
            shared._wait_for_routed_stage(milestones, None, "combine")
    else:
        shared._wait_for_routed_stage(milestones, None, "combine")
        stream.wait_event.assert_not_called()
