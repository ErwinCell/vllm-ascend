# Token-row padding before reduce-scatter

## Description

`pad_rows_for_reduce_scatter(x, pad_rows)` returns a fresh contiguous
`[T + pad_rows, H]` matrix for the fast path. A Triton kernel copies the
`T × H` input elements bit for bit and writes positive zero to the tail.
Each program writes up to 4096 elements with bounds-checked loads and stores.

## Parameters

| Parameter | Meaning |
| --- | --- |
| `x` | Input token matrix with shape `[T, H]`. |
| `pad_rows` | Number of rows appended on dimension zero. |

## Constraints

A3 inference supports contiguous ND FP16/BF16 input with positive
`T` and `pad_rows`, at most 32 output rows and a width of 1024–8192.
Autograd recording, NPU autocast, negative-view tensors and unsupported
inputs use ordinary PyTorch padding.

## Origin and differences

This specializes `F.pad(x, (0, 0, 0, pad_rows))` on sequence-parallel
shared-expert output and on an output-buffer view consumed by a single
dimension-zero reduce-scatter. The collective receives the same tensor
shape and dtype.

## Test cases

The [A3 tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_decode_row_pad.py)
compare raw 16-bit values before and after graph replay, including the
`[2, 6144] → [16, 6144]` decode layout.
The [FX tests](../../../../tests/ut/compilation/test_output_row_padding.py)
cover the rewrite and its fallback conditions.
