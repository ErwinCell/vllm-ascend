# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.config import get_current_vllm_config_or_none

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
