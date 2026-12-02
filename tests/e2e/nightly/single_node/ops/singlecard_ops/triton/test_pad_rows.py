# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.fused_moe import moe_utils
from vllm_ascend.ops.triton import pad_rows as padding

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="requires Triton")


@pytest.mark.parametrize(
    "shape,rows",
    [((2, 6144), 16), ((3, 1303), 7), ((33, 129), 64), ((5, 9217), 9), ((3,), 8), ((2, 3, 5), 7), ((0, 5), 4)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_raw_bits_and_replay(shape, rows, dtype):
    rng = torch.Generator().manual_seed(311)
    x = torch.randint(-32768, 32767, shape, dtype=torch.int16, generator=rng).to("npu").view(dtype)
    expected = torch.cat((x, x.new_zeros((rows - shape[0], *shape[1:]))), dim=0)
    with patch.object(moe_utils, "_pad_tokens_with_cat", side_effect=AssertionError("unexpected fallback")):
        actual = padding.pad_rows(x, rows)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = padding.pad_rows(x, rows)
    for _ in range(2):
        new_bits = torch.randint(-32768, 32767, shape, dtype=torch.int16, generator=rng).to("npu")
        x.view(torch.int16).copy_(new_bits)
        graph.replay()
        assert torch.equal(captured[: shape[0]].view(torch.int16), new_bits)
        assert torch.count_nonzero(captured[shape[0] :].view(torch.int16)) == 0


@torch.inference_mode()
def test_noncontiguous_input_uses_reference():
    x = torch.arange(30, dtype=torch.float32, device="npu").reshape(3, 10)[:, ::2]
    with patch.object(moe_utils, "_pad_tokens_with_cat", wraps=moe_utils._pad_tokens_with_cat) as fallback:
        actual = padding.pad_rows(x, 8)
        fallback.assert_called_once()
    torch.testing.assert_close(actual[:3], x, rtol=0, atol=0)
    assert torch.count_nonzero(actual[3:]) == 0


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool]
)
@torch.inference_mode()
def test_other_declared_dtypes(dtype):
    x = torch.arange(22, dtype=torch.int64).reshape(2, 11).to(dtype).to("npu")
    with patch.object(moe_utils, "_pad_tokens_with_cat", side_effect=AssertionError("unexpected fallback")):
        actual = padding.pad_rows(x, 7)
    expected = torch.cat((x, x.new_zeros((5, 11))), dim=0)
    assert actual.dtype == dtype and torch.equal(actual, expected)


@torch.inference_mode()
def test_negative_view_keeps_logical_sign():
    x = torch._neg_view(torch.ones(2, 3, device="npu"))
    with patch.object(moe_utils, "_pad_tokens_with_cat", wraps=moe_utils._pad_tokens_with_cat) as fallback:
        actual = padding.pad_rows(x, 4)
        fallback.assert_called_once()
    assert torch.equal(actual[:2], x)
    assert torch.count_nonzero(actual[2:]) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_preallocated_output_replay(dtype):
    x = torch.arange(2 * 6144, dtype=torch.int32).reshape(2, 6144).to(dtype).to("npu")
    out = torch.full((16, 6144), 5, dtype=dtype, device="npu")
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = padding.pad_rows(x, 16, out=out)
    assert result is out
    for value in (1, -2, 0):
        x.fill_(value)
        out.fill_(7)
        graph.replay()
        assert torch.equal(out[:2].view(torch.int16), x.view(torch.int16))
        assert torch.count_nonzero(out[2:].view(torch.int16)) == 0
