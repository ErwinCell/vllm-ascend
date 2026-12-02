# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl


@pytest.mark.parametrize("rows,padded", [(0, 0), (1, 4), (2, 16), (4, 4), (33, 48)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_padded_projection_matches_copy_then_pad(rows, padded, dtype):
    x = torch.arange(rows * 3, dtype=dtype).reshape(rows, 3)
    projection = Mock(side_effect=lambda values: (values * 2, None))
    impl = SimpleNamespace(o_proj=projection)
    out = torch.full((padded, 3), 17, dtype=dtype)
    actual = AscendSFAImpl._finalize_o_proj(impl, x, out, pad_output=True)
    expected = torch.nn.functional.pad(x * 2, (0, 0, 0, padded - rows))
    assert actual is out
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    projection.assert_called_once_with(x)


def test_original_projection_keeps_parallel_dispatch():
    output = torch.empty(2, 3)
    parallel = Mock()
    impl = SimpleNamespace(_parallel_o_proj=parallel, o_proj=Mock(), _project_o_proj_full=Mock())
    x = torch.ones(2, 3)
    AscendSFAImpl._finalize_o_proj(impl, x, output)
    parallel.forward.assert_called_once_with(x, output)
    impl.o_proj.assert_not_called()


def test_fallback_writes_only_original_rows_and_clears_tail():
    original_rows = []

    def forward(layer, hidden, cache, metadata, output):
        original_rows.append(output.shape[0])
        output.fill_(7)

    impl = SimpleNamespace(supports_output_padding=lambda: False, forward=forward)
    output = torch.full((16, 3), 11.0)
    result = AscendSFAImpl.forward_padded(impl, "layer", torch.ones(2, 3), (), None, output, 2)
    assert result is output and original_rows == [2]
    assert torch.equal(output[:2], torch.full((2, 3), 7.0))
    assert torch.count_nonzero(output[2:]) == 0


def test_padded_entry_forwards_original_row_count():
    impl = SimpleNamespace(supports_output_padding=lambda: True, _forward_impl=Mock())
    output = torch.empty(16, 3)
    hidden = torch.empty(2, 3)
    AscendSFAImpl.forward_padded(impl, "layer", hidden, (), None, output, 2)
    impl._forward_impl.assert_called_once_with("layer", hidden, (), None, output, logical_rows=2)


@pytest.mark.parametrize("case", ["default", "parallel", "direct_out", "override"])
def test_capability_follows_the_forward_lifecycle(case):
    impl = object.__new__(AscendSFAImpl)
    impl._parallel_o_proj = None
    impl._decode_o_proj_out = False
    if case == "parallel":
        impl._parallel_o_proj = object()
    elif case == "direct_out":
        impl._decode_o_proj_out = True
    elif case == "override":
        impl.forward = Mock()
    assert impl.supports_output_padding() is (case == "default")
