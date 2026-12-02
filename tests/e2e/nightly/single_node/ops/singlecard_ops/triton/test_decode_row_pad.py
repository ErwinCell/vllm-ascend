# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.decode_row_pad import pad_rows_for_reduce_scatter
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="requires Triton")


@pytest.mark.parametrize(
    "n,w,out_rows", [(1, 1024, 2), (2, 6144, 16), (7, 3584, 16), (17, 6144, 32), (3, 1303, 7), (2, 8192, 8)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_fresh_and_replayed_bit_patterns(n, w, out_rows, dtype):
    rng = torch.Generator().manual_seed(314)

    def bits():
        return torch.randint(-32768, 32767, (n, w), generator=rng, dtype=torch.int16).to("npu")

    base = torch.empty(n * w + 1, dtype=dtype, device="npu")
    x = base[1:].view(n, w)
    x.view(torch.int16).copy_(bits())
    reference = torch.nn.functional.pad(x, (0, 0, 0, out_rows - n))
    with patch("vllm_ascend.ops.triton.decode_row_pad.F.pad", side_effect=AssertionError("fallback")):
        eager = pad_rows_for_reduce_scatter(x, out_rows - n)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = pad_rows_for_reduce_scatter(x, out_rows - n)
    assert torch.equal(eager.view(torch.int16), reference.view(torch.int16))
    for _ in range(2):
        data = bits()
        x.view(torch.int16).copy_(data)
        graph.replay()
        assert captured.dtype == dtype and captured.is_contiguous() and captured.shape == (out_rows, w)
        assert captured.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        assert torch.equal(captured[:n].view(torch.int16), data)
        assert torch.count_nonzero(captured[n:].view(torch.int16)) == 0
        assert torch.equal(x.view(torch.int16), data)


@pytest.mark.parametrize("case", ["aligned", "empty", "float", "noncontiguous", "large", "crop", "narrow"])
@torch.inference_mode()
def test_additional_padding_shapes(case):
    rows = {"empty": 0, "large": 33}.get(case, 2)
    x = torch.ones(
        (rows, 512 if case == "narrow" else 2048),
        device="npu",
        dtype=torch.float32 if case == "float" else torch.bfloat16,
    )
    if case == "noncontiguous":
        x = x[:, ::2]
    pad = {"aligned": 0, "crop": -1}.get(case, 1)
    expected = torch.nn.functional.pad(x, (0, 0, 0, pad))
    with patch("vllm_ascend.ops.triton.decode_row_pad.F.pad", side_effect=AssertionError("fallback")):
        result = pad_rows_for_reduce_scatter(x, pad)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_python_wrapper_compiles_without_custom_op(dtype):
    compiled = torch.compile(pad_rows_for_reduce_scatter, backend="aot_eager", fullgraph=True)
    for offset in (0, 3):
        x = (torch.arange(2 * 6144, device="npu").reshape(2, 6144) % 31 + offset).to(dtype)
        expected = torch.nn.functional.pad(x, (0, 0, 0, 14))
        actual = compiled(x, 14)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_gradient_uses_padding_fallback():
    x = torch.arange(2 * 1024, device="npu", dtype=torch.float16).reshape(2, 1024)
    x.requires_grad_()
    expected = torch.nn.functional.pad(x, (0, 0, 0, 2))
    with patch("vllm_ascend.ops.triton.decode_row_pad.F.pad", wraps=torch.nn.functional.pad) as fallback:
        actual = pad_rows_for_reduce_scatter(x, 2)
    fallback.assert_called_once()
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual.sum(), x)[0], torch.ones_like(x))


@pytest.mark.parametrize("case", ["negative_view", "NZ", "autocast"])
@torch.inference_mode()
def test_tensor_semantics_preserved(case):
    x = torch.arange(2 * 1024, device="npu", dtype=torch.float16).reshape(2, 1024)
    if case == "negative_view":
        x = torch._neg_view(x)
    if case == "NZ":
        x = torch_npu.npu_format_cast(x, ACL_FORMAT_FRACTAL_NZ)
    expected = torch.nn.functional.pad(x, (0, 0, 0, 2))
    with torch.autocast("npu", enabled=case == "autocast"):
        actual = pad_rows_for_reduce_scatter(x, 2)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int8, torch.int32, torch.int64, torch.bool])
@torch.inference_mode()
def test_other_element_types(dtype):
    x = (torch.arange(15, device="npu").reshape(3, 5) % 7).to(dtype)
    expected = torch.nn.functional.pad(x, (0, 0, 0, 2))
    with patch("vllm_ascend.ops.triton.decode_row_pad.F.pad", side_effect=AssertionError("fallback")):
        actual = pad_rows_for_reduce_scatter(x, 2)
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(("shape", "pad"), [((0, 1024), 0), ((3, 0), 2), ((2, 1024), -2)])
@torch.inference_mode()
def test_empty_output(shape, pad):
    x = torch.empty(shape, dtype=torch.bfloat16, device="npu")
    actual = pad_rows_for_reduce_scatter(x, pad)
    expected = torch.nn.functional.pad(x.cpu(), (0, 0, 0, pad))
    assert actual.shape == expected.shape
    assert torch.equal(actual.cpu(), expected)
