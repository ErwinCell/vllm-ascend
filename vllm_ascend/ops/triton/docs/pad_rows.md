# Row padding

## Description

The public wrapper is `vllm_ascend.ops.triton.pad_rows.pad_rows(x, padded_rows)`.
It returns a fresh tensor with shape `[padded_rows, *x.shape[1:]]`, copying
the original rows and filling the tail with positive zero. It preserves the
input dtype and device.

Contiguous ND NPU inputs use a masked Triton copy. Other inputs use the
existing cached-zero-block and concatenation implementation. The backend is
selected from tensor properties and Triton availability, independently of
model and NPU generation.

## Parameters

| Parameter | Meaning |
| --- | --- |
| `x` | Dense tensor with at least one dimension. |
| `padded_rows` | Total output rows, at least the input row count. |

## Constraints

The Triton path accepts FP16, BF16, FP32, bool, and 8/16/32/64-bit signed
integers and uint8 in contiguous ND storage. Negative or conjugate views and
gradient-recorded inputs use the reference implementation. There is no
decode-specific row or width bound. Empty outputs skip the launch.

One program handles 4096 elements, using 64-bit offsets and masked loads and
stores. Element counts are runtime arguments with `do_not_specialize`.
Dtype, pointer alignment, compiler and target changes can still generate
variants. Cross-device performance and serving-time compilation counts are
pending validation for this revision.

## Origin and Differences

The reference implementation generalizes `moe_utils._pad_tokens_with_cat`.
The Triton backend copies the prefix and produces zero values in one kernel,
without reading a separate zero buffer. Both implement the same public
contract. Shared-expert output and compiled SP reduction use this wrapper.
Existing MoE prepare paths continue calling the cached-cat helper directly.
Zero blocks remain in that helper and are retained for the worker lifetime,
with capacity included in their keys. Uncached padding also handles dimension
zero for one-dimensional and higher-rank tensors.

## Test Cases

Run CPU semantics and fallback tests with
`pytest -q tests/ut/ops/test_padding.py`.

On NPU, run
`pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_pad_rows.py`.
These tests compare raw FP16/BF16 bits, change inputs between graph replays,
and include widths below 1024, above 8192, output rows above 32 and
higher-rank inputs. Hardware execution and E2E performance are pending.

## Compiled integration

The existing pass manager folds padding followed by one native TP
reduce-scatter into `ascend_sp_reduce_scatter_impl(x, False)`. The false
argument selects the original native collective. The matcher checks the
active TP group, exact padding formula, stream and value semantics.

Both the local matcher and NPUGraphEx use the same registration callback.
Fresh-process cache loading and actual attention-site coverage remain
pending hardware validation.
