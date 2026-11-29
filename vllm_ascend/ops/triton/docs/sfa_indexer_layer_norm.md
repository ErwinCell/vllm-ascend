# Strided LayerNorm for small SFA indexer keys

## Description

`strided_indexer_layer_norm(x, norm)` produces the normalized key used by
`AscendSFAIndexerBackend._project_k`. For the GLM-5.1 joint projection, the
first 128 of 160 columns hold K. Adjacent rows of this view start 160 elements
apart. One Triton program reads two token rows at their original stride. It
computes mean and centered variance, applies the affine transform in FP32, and
writes a dense BF16 key. The caller applies its existing rotary embedding.
Indexer scoring weights continue to use the tail of the original projection.

The [illustrated design and A3 TP16 results (Chinese)](sfa_indexer_layer_norm_design.html)
compare the original module, the existing strided Triton kernel at the same
call site, and the two-row specialization.

## Parameters

| Parameter | Type and layout | Role |
| --- | --- | --- |
| `x` | BF16 ND `[tokens, 128]`, contiguous last dimension | Key view, including views with a nonzero column offset |
| `norm` | vLLM `LayerNorm`, epsilon `1e-6`, contiguous FP32 ND weight and bias of length 128 | Affine parameters and reference implementation |
| Return | BF16 `[tokens, 128]` | Newly allocated, contiguous key on the fast path |

## Constraints

The ordinary unquantized SFA indexer selects the operator on A3, with PCP and
DCP sizes of one and 1–32 rows. It runs during target decode graph capture with
`FULL_DECODE_ONLY` or `FULL_AND_PIECEWISE`. V2 sets the capture flag inside
the outer graph, where the inner forward context can report `NONE`. Graph
replay reuses the captured addresses and reads the current inputs and parameters.

Other devices, indexer cache quantization, draft execution, eager and piecewise
execution retain the original normalization. The wrapper also preserves custom
module dispatch and hooks, gradients, autocast, and unsupported tensor layouts.

## Origin and Differences

The reference promotes the key to FP32 for LayerNorm and converts it back to
the input dtype. The existing general-purpose `layer_norm_fwd_npu` also reads
strided rows and produces row statistics for its callers. The indexer consumes
only K. This specialization computes two rows per program and writes just K.
The two-dimensional reduction order matters at BF16 rounding boundaries.

The channel width, epsilon and two-row tile are compile-time constants. Row
count sets the grid and tail mask. Row stride selects input addresses. Both
integers are non-specializing runtime arguments. The kernel has no mutable
state and does not modify the input, parameters or caches.

## Test Cases

`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_sfa_indexer_layer_norm.py`
compares keys with the original vLLM module, including graph replay with
changed inputs and bias, odd row counts, padded strides, column offsets, and
a BF16 rounding regression. The test also checks fallback dispatch.
`tests/ut/attention/test_indexer.py` covers target graph selection and verifies
that the projection tail is preserved.

On an A3 (Ascend910_9362, CANN 9.3.0, vLLM 0.34.0), a single-device V2
capture of the joint BF16 projection, K normalization and partial RoPE at
two rows took 23.39 µs with the original module, 19.80 µs with
`layer_norm_fwd_npu`, and 17.52 µs with this specialization. At 16 rows the
same path took 25.22, 18.04, and 16.83 µs respectively. Each result averages
the per-seed medians across three seeds with balanced replay order. These
timings cover one indexer fragment. End-to-end TPOT additionally depends on
the number of active indexers and on speculative acceptance.
