# SPDX-License-Identifier: Apache-2.0
"""Validate the installed SFA helper on NPU, including dynamic graph replay."""

from statistics import median
from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

LOCAL_HEADS = 4
NOPE_DIM = 192
ROPE_DIM = 64
LATENT_DIM = 512
TIMING_ROUNDS = 5
REPLAYS_PER_ROUND = 64


@pytest.fixture
def allow_internal_format():
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    torch.npu.config.allow_internal_format = True
    try:
        yield
    finally:
        torch.npu.config.allow_internal_format = previous == b"enable"


def _original_projection(projected, weight):
    query, rope = projected.view(-1, LOCAL_HEADS, NOPE_DIM + ROPE_DIM).split((NOPE_DIM, ROPE_DIM), dim=-1)
    return torch.bmm(query.transpose(0, 1), weight).transpose(0, 1), rope


def _replay_microseconds(graph):
    samples = []
    for _ in range(TIMING_ROUNDS):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(REPLAYS_PER_ROUND):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / REPLAYS_PER_ROUND)
    return median(samples)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 2, 4, 16])
# The legacy NZ BatchMatMul uses aclop, so graph parity uses the ND serving path.
@pytest.mark.parametrize("nz_weight,capture", [(False, False), (True, False), (False, True)])
def test_sfa_qproj_npu(dtype, rows, nz_weight, capture, record_property, allow_internal_format):
    torch.npu.set_device(0)
    torch.manual_seed(17)
    projected = torch.randn(rows, LOCAL_HEADS * (NOPE_DIM + ROPE_DIM), device="npu", dtype=dtype)
    weight = torch.randn(LOCAL_HEADS, NOPE_DIM, LATENT_DIM, device="npu", dtype=dtype)
    if nz_weight:
        weight = torch_npu.npu_format_cast(weight, 29)
        assert torch_npu.get_npu_format(weight) == 29
    layer = SimpleNamespace(
        q_proj=lambda _: (projected, None),
        local_num_heads=LOCAL_HEADS,
        qk_head_dim=NOPE_DIM + ROPE_DIM,
        qk_nope_head_dim=NOPE_DIM,
        qk_rope_head_dim=ROPE_DIM,
        W_UK_T=weight,
    )
    for _ in range(3):
        _original_projection(projected, weight)
        AscendSFAImpl._q_proj_and_k_up_proj(layer, None)
    torch.npu.synchronize()

    if capture:
        original_graph = torch.npu.NPUGraph()
        fused_graph = torch.npu.NPUGraph()
        with torch.npu.graph(original_graph):
            expected, expected_rope = _original_projection(projected, weight)
        with torch.npu.graph(fused_graph):
            actual, actual_rope = AscendSFAImpl._q_proj_and_k_up_proj(layer, None)

    for _ in range(3):
        projected.copy_(torch.randn_like(projected))
        if capture:
            original_graph.replay()
            fused_graph.replay()
        else:
            expected, expected_rope = _original_projection(projected, weight)
            actual, actual_rope = AscendSFAImpl._q_proj_and_k_up_proj(layer, None)
        torch.npu.synchronize()
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.02)
        torch.testing.assert_close(actual_rope, expected_rope, atol=0, rtol=0)

    if capture:
        # Keep component timings with the test result for like-for-like NPU runs.
        record_property("original_graph_us", _replay_microseconds(original_graph))
        record_property("qproj_graph_us", _replay_microseconds(fused_graph))
