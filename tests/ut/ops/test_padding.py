# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops import padding


@pytest.fixture(autouse=True)
def isolated_zero_cache(monkeypatch):
    monkeypatch.setattr(padding, "_PAD_ZERO_BLOCKS", {})
    monkeypatch.setattr(padding, "get_current_vllm_config_or_none", lambda: None)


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
    monkeypatch.setattr(padding, "get_current_vllm_config_or_none", lambda: config)
    x = torch.ones(3, 2, 4)
    first = padding.pad_rows(x, 8)
    cached = next(iter(padding._PAD_ZERO_BLOCKS.values()))
    first.fill_(9)
    second = padding.pad_rows(x, 5)
    assert next(iter(padding._PAD_ZERO_BLOCKS.values())) is cached
    assert torch.count_nonzero(cached) == 0
    torch.testing.assert_close(second[:3], x)
    assert torch.count_nonzero(second[3:]) == 0


def test_cache_retains_buffers_across_capacity_changes(monkeypatch):
    config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=2))
    monkeypatch.setattr(padding, "get_current_vllm_config_or_none", lambda: config)
    x = torch.ones(1, 3)
    padding.pad_rows(x, 2)
    first_block = next(iter(padding._PAD_ZERO_BLOCKS.values()))
    config.parallel_config.tensor_parallel_size = 8
    y = padding.pad_rows(x, 8)
    assert y.shape == (8, 3) and torch.count_nonzero(y[1:]) == 0
    assert len(padding._PAD_ZERO_BLOCKS) == 2
    assert any(block is first_block for block in padding._PAD_ZERO_BLOCKS.values())


def test_padding_beyond_cache_capacity_uses_dimension_zero(monkeypatch):
    config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=2))
    monkeypatch.setattr(padding, "get_current_vllm_config_or_none", lambda: config)
    x = torch.ones(1, 2, 3)
    y = padding.pad_rows(x, 7)
    assert y.shape == (7, 2, 3)
    assert torch.count_nonzero(y[1:]) == 0
    assert not padding._PAD_ZERO_BLOCKS


def test_legacy_moe_entry_uses_the_shared_primitive():
    from vllm_ascend.ops.fused_moe.moe_utils import _pad_tokens_with_cat

    assert _pad_tokens_with_cat is padding.pad_rows
