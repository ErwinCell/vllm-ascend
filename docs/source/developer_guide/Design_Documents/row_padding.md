# Row padding

## Description

`pad_rows(x, padded_rows)` returns a fresh contiguous tensor with shape
`[padded_rows, *x.shape[1:]]`. It copies the input rows and fills the tail with
zeros, preserving dtype, device and gradients.

The reference implementation reuses the MoE cached-zero-block and `torch.cat` path.
The TP configuration determines the reusable zero-block capacity. Larger
padding and calls outside a worker use a fresh zero tensor with the same
dimension-zero semantics. No-padding calls return a clone.

## Parameters

| Parameter | Meaning |
| --- | --- |
| `x` | Dense input with at least one dimension. |
| `padded_rows` | Total output rows, at least `x.shape[0]`. |

## Constraints

Device and dtype support follow the native zero-allocation and concatenation
operators. Empty rows, empty trailing dimensions and noncontiguous input are
supported. The input remains unchanged. Each output owns its storage.

Cached zero blocks are immutable and shared for the worker lifetime. Their
keys include trailing shape, dtype, device and capacity. Changing capacity
creates a separate entry and retains blocks already used by captured graphs.
For a fixed worker configuration, cache size is independent of batch size.

## Origin and Differences

This generalizes `moe_utils._pad_tokens_with_cat`. The original name remains an
alias for its existing callers. All fallback paths pad dimension zero,
including one-dimensional and higher-rank inputs. Shared-expert output
padding also uses the common implementation before its existing collective.

Contiguous ND inference tensors on NPU also use a generic Triton backend.
The backend has no model, chip-generation, row-count or width-specific gate.
See [the kernel document](../../../../vllm_ascend/ops/triton/docs/pad_rows.md) for
its supported dtypes, specialization behavior and NPU test entry point.

## Test Cases

`pytest -q tests/ut/ops/test_padding.py` covers reference values, dtype,
empty inputs, noncontiguous tensors, gradients and cache capacity changes.
NPU graph and model performance validation are pending for this revision.
