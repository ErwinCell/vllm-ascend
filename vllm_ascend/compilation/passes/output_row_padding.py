# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
import torch.fx as fx
import torch.nn.functional as F

from vllm_ascend.ops.triton.decode_row_pad import pad_rows_for_reduce_scatter

_PAD = (F.pad, torch._C._nn.pad, torch.ops.aten.constant_pad_nd.default)
_VIEWS = ("view", "reshape", torch.reshape, torch.ops.aten.view.default, torch.ops.aten.reshape.default)
_ALLOCATIONS = (torch.empty, torch.ops.aten.empty.memory_format)


def _view_of_output_buffer(node: fx.Node) -> bool:
    """Keep GEMM -> pad -> reduce-scatter available for the larger fusion."""
    if not isinstance(node, fx.Node) or not node.args:
        return False
    if node.op not in ("call_method", "call_function") or node.target not in _VIEWS:
        return False
    buffer = node.args[0]
    if not (isinstance(buffer, fx.Node) and buffer.target in _ALLOCATIONS and len(buffer.users) > 1):
        return False
    device = buffer.kwargs.get("device")
    return isinstance(device, (torch.device, str)) and str(device).split(":")[0] == "npu"


def rewrite_output_row_padding(module: fx.GraphModule) -> int:
    """Rewrite row-tail padding with a single dim-0 reduce-scatter consumer."""
    count = 0
    for node in module.graph.nodes:
        if node.target not in _PAD or len(node.users) != 1:
            continue
        args = node.normalized_arguments(module, normalize_to_only_use_kwargs=True)
        if args is None or args.kwargs.get("mode", "constant") != "constant":
            continue
        x, padding = args.kwargs["input"], args.kwargs["pad"]
        if not _view_of_output_buffer(x):
            continue
        consumer = next(iter(node.users))
        if consumer.target not in (
            torch.ops.vllm.reduce_scatter,
            torch.ops.vllm.reduce_scatter.default,
        ):
            continue
        dim = consumer.args[1] if len(consumer.args) > 1 else consumer.kwargs.get("dim")
        if type(dim) is not int or dim != 0:
            continue
        if not isinstance(padding, (tuple, list)) or len(padding) != 4:
            continue
        if any(type(p) is not int or p != 0 for p in padding[:3]):
            continue
        value = args.kwargs["value"]
        if value is not None and (type(value) not in (float, int) or value != 0 or math.copysign(1.0, value) < 0):
            continue
        node.target = pad_rows_for_reduce_scatter
        node.args = (x, padding[3])
        node.kwargs = {}
        count += 1
    if count:
        module.recompile()
    return count
