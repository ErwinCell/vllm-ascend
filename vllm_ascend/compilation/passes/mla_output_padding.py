# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import operator
from contextlib import nullcontext

import torch
import torch.fx as fx
import torch.nn.functional as F
from torch.fx.experimental.symbolic_shapes import statically_known_true

_PAD = (F.pad, torch._C._nn.pad, torch.ops.aten.constant_pad_nd.default)
_VIEWS = (torch.reshape, torch.ops.aten.view.default, torch.ops.aten.reshape.default)
_ALIASES = (torch.ops.aten.alias.default, torch.ops.aten.detach.default)
_EMPTY = (torch.empty, torch.ops.aten.empty.memory_format)


def _value(value):
    return value.meta.get("val", value.meta.get("example_value")) if isinstance(value, fx.Node) else value


def _view_input(node: fx.Node):
    if node.op == "call_function" and node.target in _ALIASES:
        return node.args[0]
    if (node.op == "call_function" and node.target in _VIEWS) or (
        node.op == "call_method" and node.target in ("view", "reshape")
    ):
        shape = node.args[1:]
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        if len(shape) == 2 and type(shape[0]) is int and shape[0] == -1:
            return node.args[0]
    return None


def fuse_mla_output_padding(module: fx.GraphModule, layers: dict) -> int:
    """Let an eligible MLA writer initialize the complete TP-padded buffer."""
    mla = getattr(torch.ops.vllm, "mla_forward", None)
    if mla is None:
        return 0
    order = {node: index for index, node in enumerate(module.graph.nodes)}
    count = 0
    for pad in list(module.graph.nodes):
        if pad.op != "call_function" or pad.target not in _PAD or len(pad.users) != 1:
            continue
        x, widths = pad.args[:2]
        consumer = next(iter(pad.users))
        if consumer.op != "call_function" or consumer.target not in (
            torch.ops.vllm.reduce_scatter,
            torch.ops.vllm.reduce_scatter.default,
        ):
            continue
        dim = consumer.args[1] if len(consumer.args) > 1 else consumer.kwargs.get("dim")
        tp = consumer.args[2] if len(consumer.args) > 2 else consumer.kwargs.get("world_size")
        if dim != 0 or type(tp) is not int or tp <= 1:
            continue
        if not isinstance(widths, (tuple, list)) or len(widths) != 4 or tuple(widths[:3]) != (0, 0, 0):
            continue
        if pad.target == torch.ops.aten.constant_pad_nd.default:
            value = pad.args[2] if len(pad.args) > 2 else pad.kwargs.get("value", 0)
        else:
            mode = pad.args[2] if len(pad.args) > 2 else pad.kwargs.get("mode", "constant")
            if mode != "constant":
                continue
            value = pad.args[3] if len(pad.args) > 3 else pad.kwargs.get("value")
        if value is not None and (type(value) not in (int, float) or value != 0 or math.copysign(1.0, value) < 0):
            continue
        meta = _value(x)
        if not isinstance(meta, torch.Tensor) or meta.ndim != 2 or meta.requires_grad:
            continue
        buffer = x
        while isinstance(buffer, fx.Node) and (parent := _view_input(buffer)) is not None:
            buffer = parent
        if not isinstance(buffer, fx.Node) or buffer.op != "call_function" or buffer.target not in _EMPTY:
            continue
        buffer_meta = _value(buffer)
        if (
            not isinstance(buffer_meta, torch.Tensor)
            or buffer_meta.ndim != 2
            or not all(statically_known_true(a == b) for a, b in zip(buffer_meta.shape, meta.shape))
        ):
            continue
        shape = buffer.args[0] if buffer.args else buffer.kwargs.get("size")
        if not isinstance(shape, (tuple, list)) or len(shape) != 2:
            continue
        rows = shape[0]
        if not isinstance(rows, (int, fx.Node)) or not statically_known_true(meta.shape[0] == _value(rows)):
            continue
        pad_count = _value(widths[3])
        if not isinstance(pad_count, (int, torch.SymInt)) or not statically_known_true(
            pad_count == (-meta.shape[0]) % tp
        ):
            continue

        # Every read of this storage must be a full view, the writer or the pad.
        aliases, pending, writers, valid = {buffer}, [buffer], [], True
        while pending:
            source = pending.pop()
            for user in source.users:
                if user is pad:
                    continue
                if _view_input(user) is source:
                    view_meta = _value(user)
                    if (
                        not isinstance(view_meta, torch.Tensor)
                        or view_meta.ndim != 2
                        or not all(statically_known_true(a == b) for a, b in zip(view_meta.shape, meta.shape))
                    ):
                        valid = False
                        break
                    if user not in aliases:
                        aliases.add(user)
                        pending.append(user)
                elif (
                    user.op == "call_function"
                    and user.target in (mla, mla.default)
                    and len(user.args) >= 3
                    and user.args[1] is source
                ):
                    writers.append(user)
                else:
                    valid = False
                    break
        if not valid or len(writers) != 1:
            continue
        writer = writers[0]
        if len(writer.args) != 3 or writer.kwargs or order[writer] > order[pad]:
            continue
        if len({node.meta.get("stream_label") for node in (writer, pad, consumer)}) != 1:
            continue
        layer = layers.get(writer.args[2])
        impl = getattr(getattr(layer, "mla_attn", None), "impl", None)
        supports = getattr(impl, "supports_output_padding", None)
        if not callable(supports) or not supports() or getattr(layer, "output_token_shard_size", 1) != 1:
            continue
        hidden_meta = _value(writer.args[0])
        if (
            not isinstance(hidden_meta, torch.Tensor)
            or hidden_meta.ndim != 2
            or not statically_known_true(hidden_meta.shape[0] == meta.shape[0])
        ):
            continue

        with module.graph.inserting_before(buffer):
            negative = module.graph.call_function(operator.neg, (rows,))
            tail = module.graph.call_function(operator.mod, (negative, tp))
            padded_rows = module.graph.call_function(operator.add, (rows, tail))
        negative.meta["example_value"] = -meta.shape[0]
        tail.meta["example_value"] = (-meta.shape[0]) % tp
        padded_rows.meta["example_value"] = meta.shape[0] + (-meta.shape[0]) % tp
        new_shape = (padded_rows, shape[1])
        if buffer.args:
            buffer.args = (new_shape, *buffer.args[1:])
        else:
            buffer.kwargs = {**buffer.kwargs, "size": new_shape}
        writer.args = (*writer.args, rows)
        for alias in aliases:
            old_meta = _value(alias)
            key = "val" if "val" in alias.meta else "example_value"
            with getattr(old_meta, "fake_mode", nullcontext()):
                alias.meta[key] = old_meta.new_empty((_value(padded_rows), meta.shape[1]))
        pad.replace_all_uses_with(x)
        module.graph.erase_node(pad)
        count += 1
    if count:
        module.graph.lint()
        module.recompile()
    return count
