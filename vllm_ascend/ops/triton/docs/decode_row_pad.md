# Token-row padding before reduce-scatter

## Description

`pad_rows_for_reduce_scatter(x, pad_rows)` returns a fresh contiguous
`[T + pad_rows, H]` matrix for the fast path. A Triton kernel copies the
`T × H` input elements bit for bit and writes positive zero to the tail.
Each program writes up to 4096 elements with bounds-checked loads and stores.

Import the Python wrapper from `vllm_ascend.ops.triton.decode_row_pad`.
`AscendSharedExperts._pad_and_reduce_scatter` calls it directly.
`torch.library.wrap_triton` captures its kernel launch during AOT tracing.

## Parameters

| Parameter | Meaning |
| --- | --- |
| `x` | Input token matrix with shape `[T, H]`. |
| `pad_rows` | Rows appended on dimension zero. A negative value crops trailing rows. |

## Constraints

The shared-expert caller provides NPU tensors from Ascend projection outputs.
The Triton path handles two-dimensional inputs without gradients.
The wrapper converts storage to contiguous ND and resolves negative views.
It preserves the input dtype by disabling autocast around the copy.
Empty outputs are returned directly. Other tensor ranks, tensors requiring
gradients and environments without Triton use PyTorch padding.

## Origin and differences

This specializes `F.pad(x, (0, 0, 0, pad_rows))` on sequence-parallel
shared-expert output before dimension-zero reduce-scatter. The collective
receives the same tensor shape and dtype.

## Test cases

The [NPU tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_decode_row_pad.py)
compare raw 16-bit values before and after graph replay, including the
`[2, 6144] → [16, 6144]` decode layout, and trace the Python wrapper through AOT.
The [unit tests](../../../../tests/ut/ops/test_decode_row_pad.py)
cover padding and cropping fallbacks, gradient propagation and tensor ranks.
