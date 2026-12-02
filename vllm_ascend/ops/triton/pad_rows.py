# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

_BLOCK_SIZE = 4096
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


if HAS_TRITON:

    @triton.jit(do_not_specialize=["input_elements", "output_elements"])
    def _pad_rows_kernel(input_ptr, output_ptr, input_elements, output_elements, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        values = tl.load(input_ptr + offsets, mask=offsets < input_elements, other=0)
        tl.store(output_ptr + offsets, values, mask=offsets < output_elements)


def pad_rows(x: torch.Tensor, padded_rows: int) -> torch.Tensor:
    """Copy rows and append zeros, preserving dtype, device and native gradients."""
    if x.ndim == 0 or padded_rows < x.shape[0]:
        raise ValueError("pad_rows requires a row dimension and enough output rows")
    if padded_rows == x.shape[0]:
        return x.clone(memory_format=torch.contiguous_format)

    if (
        HAS_TRITON
        and x.device.type == "npu"
        and x.dtype in _TRITON_DTYPES
        and x.is_contiguous()
        and not x.is_neg()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and torch_npu.get_npu_format(x) == ACL_FORMAT_FRACTAL_ND
    ):
        output = x.new_empty((padded_rows, *x.shape[1:]))
        if output.numel():
            _pad_rows_kernel[(triton.cdiv(output.numel(), _BLOCK_SIZE),)](
                x, output, x.numel(), output.numel(), _BLOCK_SIZE
            )
        return output

    # Load the MoE reference only when the native fallback is needed.
    from vllm_ascend.ops.fused_moe.moe_utils import _pad_tokens_with_cat

    return _pad_tokens_with_cat(x, padded_rows)
