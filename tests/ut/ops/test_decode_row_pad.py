# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.fused_moe import shared_experts
from vllm_ascend.ops.triton.decode_row_pad import pad_rows_for_reduce_scatter


@pytest.mark.parametrize("pad", [0, 5, -1])
def test_no_triton_fallback_matches_pad(monkeypatch, pad):
    monkeypatch.setattr("vllm_ascend.ops.triton.decode_row_pad.HAS_TRITON", False)
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
    y = pad_rows_for_reduce_scatter(x, pad)
    gold = torch.nn.functional.pad(x, (0, 0, 0, pad))
    assert torch.equal(y, gold)
    assert y.data_ptr() != x.data_ptr()
    assert torch.equal(torch.autograd.grad(y.sum(), x)[0], torch.autograd.grad(gold.sum(), x)[0])


def test_higher_rank_tensor_preserves_native_padding_dimension():
    x = torch.arange(24).reshape(2, 3, 4)
    expected = torch.nn.functional.pad(x, (0, 0, 0, 2))
    assert torch.equal(pad_rows_for_reduce_scatter(x, 2), expected)
    assert pad_rows_for_reduce_scatter(x.to("meta"), 2).shape == expected.shape


@pytest.mark.parametrize("num_tokens", [4, 5])
def test_shared_expert_calls_padding_wrapper(monkeypatch, num_tokens):
    monkeypatch.setattr("vllm_ascend.ops.triton.decode_row_pad.HAS_TRITON", False)
    runner = SimpleNamespace(moe_config=SimpleNamespace(tp_group=SimpleNamespace(world_size=2)))
    x = torch.arange(num_tokens * 2, dtype=torch.float32).reshape(num_tokens, 2)
    shard = torch.empty((num_tokens + 1) // 2, 2)
    pad = Mock(wraps=pad_rows_for_reduce_scatter)
    reduce_scatter = Mock(return_value=shard)
    monkeypatch.setattr(shared_experts, "pad_rows_for_reduce_scatter", pad)
    monkeypatch.setattr(shared_experts, "tensor_model_parallel_reduce_scatter", reduce_scatter)

    result = shared_experts.AscendSharedExperts._pad_and_reduce_scatter(runner, x)

    assert result is shard
    if num_tokens % 2:
        pad.assert_called_once_with(x, 1)
    else:
        pad.assert_not_called()
    reduce_scatter.assert_called_once()
    assert reduce_scatter.call_args.kwargs == {"dim": 0}
    expected = torch.nn.functional.pad(x, (0, 0, 0, num_tokens % 2))
    torch.testing.assert_close(reduce_scatter.call_args.args[0], expected)
