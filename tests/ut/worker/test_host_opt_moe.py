# SPDX-License-Identifier: Apache-2.0
"""Exercise the serial MoE event policy with CPU tensors and fake streams."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.fused_moe import fused_moe as moe
from vllm_ascend.ops.fused_moe import moe_comm_method as comm
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones


@pytest.mark.parametrize("enabled,overlap", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("internal_router", [True, False])
def test_moe_serial_consumer_policy(monkeypatch, enabled, overlap, internal_router):
    class RoutedLayer(SimpleNamespace):
        pass

    def init_runner(self, name, config, router, experts, *args):
        torch.nn.Module.__init__(self)
        self.moe_config = config
        self.routed_experts = experts
        self.routed_input_transform = None
        self.routed_output_transform = None

    cfg = SimpleNamespace(moe_streams=enabled, diagnostics=True)
    shared = SimpleNamespace(
        multistream_overlap=overlap,
        prepare_input_before_routed=PreparedSharedExpertInput,
        prepare_for_router_overlap=Mock(return_value=object()),
        enqueue_gate_up_after_router=Mock(return_value=object()),
        forward=Mock(return_value="shared"),
    )
    layer = RoutedLayer(quant_type=None, quant_method=object())
    monkeypatch.setattr(moe, "get_ascend_config", lambda: SimpleNamespace(host_opt_config=cfg))
    monkeypatch.setattr(moe.MoERunner, "__init__", init_runner)
    monkeypatch.setattr(moe, "AscendRoutedExperts", RoutedLayer)
    monkeypatch.setattr(moe, "AscendSharedExperts", lambda *args: shared)
    monkeypatch.setattr(moe, "get_tp_group", object)
    monkeypatch.setattr(moe, "get_dp_group", object)
    monkeypatch.setattr(moe, "setup_moe_comm_method", lambda *args: None)
    monkeypatch.setattr(moe, "get_moe_comm_method", lambda *args: None)
    monkeypatch.setattr(moe.AscendMoERunner, "is_internal_router", property(lambda _: internal_router))
    monkeypatch.setattr(moe.AscendMoERunner, "_sequence_parallel_context", lambda _: nullcontext())
    record = Mock(side_effect=object)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: SimpleNamespace(record_event=record))
    log = Mock()
    monkeypatch.setattr(moe.logger, "info_once", log)
    runner = moe.AscendMoERunner(
        "layer", SimpleNamespace(hidden_dim=4, ep_size=1), object(), layer, shared_experts=object()
    )
    runner._prepare_router_input = lambda states, logits: states
    runner._apply_router_linear = lambda states: states + 1
    expected_skip = enabled and not overlap
    assert layer._skip_moe_milestones is expected_skip
    states = torch.arange(4)
    external_logits = states - 1
    for _ in range(2):
        milestones = RoutedMoEMilestones()
        layer.forward_impl = Mock(return_value=("routed", milestones))
        assert runner._forward_impl(states, external_logits, None) == ("shared", "routed")
        actual = layer.forward_impl.call_args.kwargs["router_logits"]
        torch.testing.assert_close(actual, states + 1 if internal_router else external_logits)
        assert (milestones.router_output_ready is None) is expected_skip
        assert (milestones.shared_input_ready is None) is expected_skip
        if overlap:
            assert shared.prepare_for_router_overlap.call_args.args[1] is milestones.shared_input_ready
            assert shared.enqueue_gate_up_after_router.call_args.args[1] is milestones.router_output_ready
    assert record.call_count == (0 if expected_skip else 2 * (1 + int(internal_router)))
    assert shared.prepare_for_router_overlap.call_count == (2 if overlap else 0)
    assert log.call_count == int(expected_skip)


@pytest.mark.parametrize("early_activation", [True, False])
def test_moe_stage_events_are_layer_local(monkeypatch, early_activation):
    events = []

    def record_event():
        events.append(object())
        return events[-1]

    stream = Mock(return_value=SimpleNamespace(record_event=record_event))
    monkeypatch.setattr(torch.npu, "current_stream", stream)
    monkeypatch.setattr(comm, "_EXTRA_CTX", SimpleNamespace(moe_comm_method=object()))
    monkeypatch.setattr(comm, "build_token_dispatch_input", lambda fused_experts_input: fused_experts_input)
    monkeypatch.setattr(comm, "build_mlp_compute_input", lambda fused_experts_input, **kw: fused_experts_input)
    backend = SimpleNamespace(
        token_dispatcher=SimpleNamespace(
            token_dispatch=lambda token_dispatch_input: SimpleNamespace(
                combine_metadata=None, group_list_type=1, group_list=None
            ),
            token_combine=lambda hidden_states, combine_metadata: hidden_states + 1,
        ),
        moe_config=object(),
        shared_activation_overlaps_routed_gmm1=early_activation,
    )
    quant = SimpleNamespace(
        supports_fused_activation=lambda activation: True,
        apply_gmm1_act_quant=lambda x: (x.hidden_states * 2, None),
        apply_gmm2=lambda x, hidden, scale: hidden - 1,
    )
    states = torch.randn(2, 4)
    for layer in (None, SimpleNamespace(_skip_moe_milestones=True), SimpleNamespace(_skip_moe_milestones=False)):
        events.clear()
        stream.reset_mock()
        inputs = SimpleNamespace(
            hidden_states=states, layer=layer, quant=SimpleNamespace(is_quant=False), activation=None
        )
        result = comm.MoECommMethod.fused_experts(backend, inputs, quant_method=quant)
        torch.testing.assert_close(result.routed_out, states * 2)
        if getattr(layer, "_skip_moe_milestones", False):
            stream.assert_not_called()
            assert result.before_dispatch_evt is result.before_gmm2_evt is result.before_combine_evt is None
            assert result.shared_activation_overlap_start_evt is None
        else:
            assert len(events) == 3 + int(early_activation)
            assert result.before_dispatch_evt is events[0]
            assert result.before_combine_evt is events[-1]
            assert result.before_gmm2_evt is events[-2]
            assert result.shared_activation_overlap_start_evt is events[1]
