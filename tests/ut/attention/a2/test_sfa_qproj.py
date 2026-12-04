# SPDX-License-Identifier: Apache-2.0
"""Check SFA Q layout fusion and the original fallback contracts."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention import sfa_v1


def _fused_reference(query, weight, *, perm_x1, perm_x2, perm_y):
    return torch.bmm(query.permute(perm_x1), weight.permute(perm_x2)).permute(perm_y)


@pytest.mark.parametrize("rows", [1, 2, 4, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("available", [False, True])
def test_qproj_layout_and_fallback(rows, dtype, available):
    projected = torch.arange(rows * 3 * 16, dtype=torch.float32).reshape(rows, 3 * 16).to(dtype) / 128
    weight = torch.arange(3 * 12 * 7, dtype=torch.float32).reshape(3, 12, 7).to(dtype) / 128
    layer = SimpleNamespace(
        q_proj=MagicMock(return_value=(projected, None)),
        local_num_heads=3,
        qk_head_dim=16,
        qk_nope_head_dim=12,
        qk_rope_head_dim=4,
        W_UK_T=weight,
    )
    query, rope = projected.view(rows, 3, 16).split((12, 4), dim=-1)
    expected = torch.bmm(query.transpose(0, 1), weight).transpose(0, 1)
    fused = MagicMock(side_effect=_fused_reference)
    api = SimpleNamespace(npu_transpose_batchmatmul=fused) if available else SimpleNamespace()
    inputs = torch.empty(0)
    with patch.object(sfa_v1, "torch_npu", api):
        actual, actual_rope = sfa_v1.AscendSFAImpl._q_proj_and_k_up_proj(layer, inputs)

    layer.q_proj.assert_called_once_with(inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_rope, rope, atol=0, rtol=0)
    assert actual_rope.data_ptr() == rope.data_ptr()
    assert fused.call_count == int(available and dtype != torch.float32)
    if fused.called:
        assert fused.call_args.kwargs == {"perm_x1": (1, 0, 2), "perm_x2": (0, 1, 2), "perm_y": (1, 0, 2)}


@pytest.mark.parametrize(
    "rows,heads,nope,latent,eligible",
    [
        (65535, 1, 1, 1, True),
        (65536, 1, 1, 1, False),
        (1, 65536, 1, 1, False),
        (1, 1, 65536, 1, False),
        (1, 1, 1, 65536, False),
        (0, 1, 1, 1, False),
    ],
)
def test_qproj_dimension_boundaries(rows, heads, nope, latent, eligible):
    # Meta tensors exercise the dispatch boundaries without large allocations.
    projected = torch.empty(rows, heads * (nope + 1), dtype=torch.bfloat16, device="meta")
    layer = SimpleNamespace(
        q_proj=lambda _: (projected, None),
        local_num_heads=heads,
        qk_head_dim=nope + 1,
        qk_nope_head_dim=nope,
        qk_rope_head_dim=1,
        W_UK_T=torch.empty(heads, nope, latent, dtype=torch.bfloat16, device="meta"),
    )
    fused = MagicMock(side_effect=_fused_reference)
    with patch.object(sfa_v1, "torch_npu", SimpleNamespace(npu_transpose_batchmatmul=fused)):
        actual, rope = sfa_v1.AscendSFAImpl._q_proj_and_k_up_proj(layer, None)
    assert actual.shape == (rows, heads, latent)
    assert rope.shape == (rows, heads, 1)
    assert fused.call_count == int(eligible)


def test_qproj_keeps_dtype_error_on_original_path():
    projected = torch.ones(2, 8, dtype=torch.float16)
    layer = SimpleNamespace(
        q_proj=lambda _: (projected, None),
        local_num_heads=1,
        qk_head_dim=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        W_UK_T=torch.ones(1, 4, 4, dtype=torch.bfloat16),
    )
    fused = MagicMock()
    with (
        patch.object(sfa_v1, "torch_npu", SimpleNamespace(npu_transpose_batchmatmul=fused)),
        pytest.raises(RuntimeError),
    ):
        sfa_v1.AscendSFAImpl._q_proj_and_k_up_proj(layer, None)
    fused.assert_not_called()


def test_qproj_propagates_device_failure():
    projected = torch.ones(2, 8, dtype=torch.float16)
    layer = SimpleNamespace(
        q_proj=lambda _: (projected, None),
        local_num_heads=1,
        qk_head_dim=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        W_UK_T=torch.ones(1, 4, 4, dtype=torch.float16),
    )
    fused = MagicMock(side_effect=RuntimeError("device execution failed"))
    with (
        patch.object(sfa_v1, "torch_npu", SimpleNamespace(npu_transpose_batchmatmul=fused)),
        pytest.raises(RuntimeError, match="device execution failed"),
    ):
        sfa_v1.AscendSFAImpl._q_proj_and_k_up_proj(layer, None)
