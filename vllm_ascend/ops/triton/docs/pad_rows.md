# Row padding and cropping

## Description

`pad_rows(x, num_pad_rows)` returns a fresh contiguous
`[T + num_pad_rows, H]` matrix for the fast path. A Triton kernel copies
existing rows bit for bit and writes positive zero to appended rows.
Negative padding crops trailing rows.
Each program writes up to 4096 elements with bounds-checked loads and stores.

Import the Python wrapper from `vllm_ascend.ops.triton.pad_rows`.
The FX rewrite uses this function directly. `torch.library.wrap_triton`
captures its kernel launch during AOT tracing.

## Parameters

| Parameter | Meaning |
| --- | --- |
| `x` | Input matrix with shape `[T, H]`. |
| `num_pad_rows` | Rows appended on dimension zero. A negative value crops trailing rows. |

## Constraints

Callers provide NPU tensors. The FX rewrite checks the output buffer's device,
and the shared-expert call uses Ascend projection outputs.
The Triton path handles two-dimensional inputs without gradients.
The wrapper converts storage to contiguous ND and resolves negative views.
It preserves the input dtype by disabling autocast around the copy.
Empty outputs are returned directly. Other tensor ranks, tensors requiring
gradients and environments without Triton use PyTorch padding.

## Origin and differences

This specializes `F.pad(x, (0, 0, 0, num_pad_rows))`.
The shared-expert path calls it before sequence-parallel reduce-scatter.
The FX pass replaces row padding on an output-buffer view feeding a
dimension-zero reduce-scatter and preserves all readers of the padded result.

## Test cases

The [NPU tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_pad_rows.py)
compare raw 16-bit values before and after graph replay, including the
`[2, 6144] → [16, 6144]` decode layout, and trace the Python wrapper through AOT.
The [FX tests](../../../../tests/ut/compilation/test_output_row_padding.py)
cover the rewrite and its fallback conditions.
