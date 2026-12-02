# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu
from vllm.config import get_current_vllm_config_or_none
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.pad_rows import pad_rows_triton
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

_TRITON_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
)

# The existing MoE zero-block cache lives here so every caller shares it.
# Entries are immutable and retained for the worker lifetime, including all
# graph replays. Capacity is part of the key so a later TP config cannot replace
# a block referenced by an earlier graph.
_PAD_ZERO_BLOCKS: dict[tuple, torch.Tensor] = {}


def pad_rows(x: torch.Tensor, padded_rows: int) -> torch.Tensor:
    """Return a fresh tensor with zeros appended on dimension zero."""
    if x.ndim == 0:
        raise ValueError("pad_rows requires a tensor with a row dimension")
    pad_count = padded_rows - x.shape[0]
    if pad_count < 0:
        raise ValueError("padded_rows must be at least the input row count")
    if pad_count == 0:
        return x.clone(memory_format=torch.contiguous_format)

    if (
        HAS_TRITON
        and x.device.type == "npu"
        and x.dtype in _TRITON_DTYPES
        and x.is_contiguous()
        and not x.is_neg()
        and not x.is_conj()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and torch_npu.get_npu_format(x) == ACL_FORMAT_FRACTAL_ND
    ):
        return pad_rows_triton(x, padded_rows)

    config = get_current_vllm_config_or_none()
    cache_rows = config.parallel_config.tensor_parallel_size if config is not None else 0
    if pad_count <= cache_rows:
        key = (tuple(x.shape[1:]), x.dtype, x.device, cache_rows)
        zeros = _PAD_ZERO_BLOCKS.get(key)
        if zeros is None:
            zeros = torch.zeros((cache_rows, *x.shape[1:]), dtype=x.dtype, device=x.device)
            _PAD_ZERO_BLOCKS[key] = zeros
        zeros = zeros[:pad_count]
    else:
        zeros = x.new_zeros((pad_count, *x.shape[1:]))
    return torch.cat((x, zeros), dim=0)
