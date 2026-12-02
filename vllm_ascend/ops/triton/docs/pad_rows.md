# Row padding

## Description

The public wrapper is `vllm_ascend.ops.triton.pad_rows.pad_rows(x, padded_rows, out=None)`.
With `out=None`, it returns a fresh tensor with shape `[padded_rows, *x.shape[1:]]`, copying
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
contract. Shared-expert output uses this wrapper.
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

## Projection output fusion

This variant keeps shared-expert output padding from the generic Triton
implementation. For eligible SFA layers, the compiler expands an exclusively
owned MLA output buffer from `[R, H]` to `[R + (-R) % TP, H]`. The existing
`mla_forward` operation receives the original logical row count and writes
the padded buffer. Its ordinary three-argument form remains supported.

The pass proves the buffer/view/writer relationship, the zero-padding formula,
and the single collective consumer. Other readers, extra writers, transformed
values, negative-zero filling and incompatible stream scopes retain the
original graph. The rewrite runs before functionalization, when buffer
ownership is explicit, on initial compilation and cache-miss recompilation.
The compiler cache factor `mla_output_padding` distinguishes these graphs
from earlier graphs with an unpadded writer allocation.

On the normal SFA projection path, `pad_rows(projected, padded_rows, out=buffer)`
copies the projection result and fills the tail in one kernel. The optional
destination must have the requested shape, share the input device and have
non-overlapping storage. The fast path additionally requires a matching dtype
and contiguous ND storage. Native copy handles casts and gradient recording.

The fused write is selected when attention metadata covers the original
logical rows and the projection uses the ordinary output lifecycle. Other
projection paths run their original computation on the logical prefix and
clear the appended tail. The existing dummy path initializes the output.
Collective arguments and attention input/KV-cache lengths keep their original
roles.

The extra tests are
`tests/ut/compilation/test_mla_output_padding.py` and
`tests/ut/attention/test_sfa_padded_output.py`. They cover real Dynamo graph
construction, symbolic row counts, alias safety, compiler entry points and
projection/fallback semantics. Hardware compilation, real-model hit counts,
TP16 output equivalence and E2E performance remain pending for this revision.
