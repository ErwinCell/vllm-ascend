# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_BLOCK_SIZE = 4096


if HAS_TRITON:

    @triton.jit(do_not_specialize=["input_elements", "output_elements"])
    def _pad_rows_kernel(input_ptr, output_ptr, input_elements, output_elements, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        values = tl.load(input_ptr + offsets, mask=offsets < input_elements, other=0)
        tl.store(output_ptr + offsets, values, mask=offsets < output_elements)


def pad_rows_triton(x: torch.Tensor, padded_rows: int) -> torch.Tensor:
    """Launch on the contiguous ND input validated by ops.padding.pad_rows."""
    output = x.new_empty((padded_rows, *x.shape[1:]))
    if output.numel():
        _pad_rows_kernel[(triton.cdiv(output.numel(), _BLOCK_SIZE),)](x, output, x.numel(), output.numel(), _BLOCK_SIZE)
    return output
