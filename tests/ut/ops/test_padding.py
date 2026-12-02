# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.fused_moe import moe_utils
from vllm_ascend.ops.triton import pad_rows as padding


@pytest.fixture(autouse=True)
def isolated_zero_cache(monkeypatch):
    monkeypatch.setattr(moe_utils, "_PAD_ZERO_BLOCKS", {})
    monkeypatch.setattr(moe_utils, "get_current_vllm_config_or_none", lambda: None)


@pytest.mark.parametrize(
    "shape,padded_rows", [((3,), 7), ((2, 5), 8), ((2, 3, 4), 6), ((0, 5), 3), ((2, 0), 5), ((0, 5), 0)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_pad_rows_matches_dim_zero_reference(shape, padded_rows, dtype):
    x = torch.arange(torch.Size(shape).numel()).reshape(shape).to(dtype)
    actual = padding.pad_rows(x, padded_rows)
    expected = torch.cat((x, x.new_zeros((padded_rows - shape[0], *shape[1:]))))
    assert actual.shape == expected.shape
    assert actual.dtype == dtype and actual.device == x.device
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("target", [3, 7])
def test_noncontiguous_and_autograd(target):
    x = torch.arange(30, dtype=torch.float32).reshape(3, 10)[:, ::2].requires_grad_()
    output = padding.pad_rows(x, target)
    assert output.is_contiguous()
    assert output.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    torch.testing.assert_close(output[:3], x, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(output.sum(), x)[0], torch.ones_like(x))


@pytest.mark.parametrize("x,rows", [(torch.tensor(1), 2), (torch.ones(3, 2), 2)])
def test_invalid_row_request(x, rows):
    with pytest.raises(ValueError):
        padding.pad_rows(x, rows)


def test_cached_zeros_are_reused_without_aliasing_outputs(monkeypatch):
    config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=8))
    monkeypatch.setattr(moe_utils, "get_current_vllm_config_or_none", lambda: config)
    x = torch.ones(3, 2, 4)
    first = padding.pad_rows(x, 8)
    cached = next(iter(moe_utils._PAD_ZERO_BLOCKS.values()))
    first.fill_(9)
    second = padding.pad_rows(x, 5)
    assert next(iter(moe_utils._PAD_ZERO_BLOCKS.values())) is cached
    assert torch.count_nonzero(cached) == 0
    torch.testing.assert_close(second[:3], x)
    assert torch.count_nonzero(second[3:]) == 0


def test_cache_retains_buffers_across_capacity_changes(monkeypatch):
    config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=2))
    monkeypatch.setattr(moe_utils, "get_current_vllm_config_or_none", lambda: config)
    x = torch.ones(1, 3)
    padding.pad_rows(x, 2)
    first_block = next(iter(moe_utils._PAD_ZERO_BLOCKS.values()))
    config.parallel_config.tensor_parallel_size = 8
    y = padding.pad_rows(x, 8)
    assert y.shape == (8, 3) and torch.count_nonzero(y[1:]) == 0
    assert len(moe_utils._PAD_ZERO_BLOCKS) == 2
    assert any(block is first_block for block in moe_utils._PAD_ZERO_BLOCKS.values())


def test_padding_beyond_cache_capacity_uses_dimension_zero(monkeypatch):
    config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=2))
    monkeypatch.setattr(moe_utils, "get_current_vllm_config_or_none", lambda: config)
    x = torch.ones(1, 2, 3)
    y = padding.pad_rows(x, 7)
    assert y.shape == (7, 2, 3)
    assert torch.count_nonzero(y[1:]) == 0
    assert not moe_utils._PAD_ZERO_BLOCKS


def test_fallback_calls_existing_moe_helper(monkeypatch):
    calls = []
    reference = moe_utils._pad_tokens_with_cat

    def record(x, rows):
        calls.append(rows)
        return reference(x, rows)

    monkeypatch.setattr(moe_utils, "_pad_tokens_with_cat", record)
    actual = padding.pad_rows(torch.ones(2, 3), 4)
    assert calls == [4]
    assert actual.shape == (4, 3) and torch.count_nonzero(actual[2:]) == 0


def test_logical_views_keep_their_values():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    for view in (torch._neg_view(x), torch.complex(x, x).conj()):
        result = padding.pad_rows(view, 4)
        torch.testing.assert_close(result[:2], view, rtol=0, atol=0)
        assert torch.count_nonzero(result[2:]) == 0


@pytest.mark.parametrize("shape,rows", [((2, 13), 16), ((0, 5), 4), ((3,), 8), ((2, 3, 4), 7)])
def test_writes_into_requested_output(shape, rows):
    x = torch.arange(torch.Size(shape).numel()).reshape(shape).float()
    out = torch.full((rows, *shape[1:]), 123.0)
    assert padding.pad_rows(x, rows, out=out) is out
    expected = torch.cat((x, x.new_zeros((rows - shape[0], *shape[1:]))))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    x.add_(1)
    padding.pad_rows(x, rows, out=out)
    torch.testing.assert_close(out[: shape[0]], x, rtol=0, atol=0)
    assert torch.count_nonzero(out[shape[0] :]) == 0


def test_destination_cast_and_gradient_follow_native_copy():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_()
    out = torch.empty(4, 3, dtype=torch.bfloat16)
    padding.pad_rows(x, 4, out=out)
    torch.testing.assert_close(out[:2], x.to(torch.bfloat16))
    torch.testing.assert_close(torch.autograd.grad(out.sum(), x)[0], torch.ones_like(x))


def test_overlapping_output_is_rejected():
    out = torch.ones(4, 3)
    with pytest.raises(ValueError, match="overlap"):
        padding.pad_rows(out[:2], 4, out=out)
