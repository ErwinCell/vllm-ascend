# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch import fx

from vllm_ascend.compilation.passes.output_row_padding import rewrite_output_row_padding
from vllm_ascend.ops.triton.pad_rows import pad_rows


def _graph(
    *,
    pad=(0, 0, 0, 14),
    value=None,
    mode="constant",
    dim=0,
    second_reader=False,
    output_buffer=True,
    device="npu:0",
    grad=False,
):
    graph = fx.Graph()
    buf = graph.call_function(torch.empty, ((2, 1024),), {"dtype": torch.bfloat16, "device": device})
    graph.call_method("zero_", (buf,))
    src = buf if output_buffer else graph.placeholder("input_tensor")
    key = graph.call_method("view", (src, 2, 1024))
    key.meta["example_value"] = torch.empty((2, 1024), dtype=torch.bfloat16, requires_grad=grad)
    padded = graph.call_function(torch._C._nn.pad, (key, pad, mode, value))
    reduced = graph.call_function(torch.ops.vllm.reduce_scatter.default, (padded, dim, 16, "tp:0"))
    graph.output((reduced, padded) if second_reader else reduced)
    return fx.GraphModule({}, graph)


def test_only_padding_changes_in_output_buffer_reduce_scatter():
    module = _graph()
    reduced = next(n for n in module.graph.nodes if n.target == torch.ops.vllm.reduce_scatter.default)
    assert rewrite_output_row_padding(module) == 1
    assert reduced.args[0].target is pad_rows
    assert reduced.args[0].args[1] == 14
    assert reduced.args[1:] == (0, 16, "tp:0")
    module.graph.lint()
    assert rewrite_output_row_padding(module) == 0


@pytest.mark.parametrize("second_collective", [False, True])
def test_padding_readers_are_preserved(second_collective):
    module = _graph(second_reader=True)
    output = next(n for n in module.graph.nodes if n.op == "output")
    reduced, padded = output.args[0]
    if second_collective:
        with module.graph.inserting_before(output):
            other = module.graph.call_function(torch.ops.vllm.reduce_scatter.default, (padded, 0, 16, "tp:0"))
        output.args = ((reduced, other, padded),)
    assert rewrite_output_row_padding(module) == 1
    assert padded.target is pad_rows
    assert reduced.args[0] is padded
    assert output.args[0][-1] is padded
    if second_collective:
        assert other.args[0] is padded
    module.graph.lint()
    assert rewrite_output_row_padding(module) == 0


@pytest.mark.parametrize("target", [torch.ops.vllm.reduce_scatter, torch.ops.vllm.reduce_scatter.default])
@pytest.mark.parametrize("use_kwargs", [False, True])
def test_reduce_scatter_argument_forms(target, use_kwargs):
    module = _graph()
    reduced = next(n for n in module.graph.nodes if n.target == torch.ops.vllm.reduce_scatter.default)
    padded = reduced.args[0]
    reduced.target = target
    if use_kwargs:
        reduced.args = ()
        reduced.kwargs = {"dim": 0, "world_size": 16, "group_name": "tp:0", "tensor": padded}
    assert rewrite_output_row_padding(module) == 1
    assert padded.target is pad_rows
    module.graph.lint()


def test_output_buffer_with_one_reader():
    module = _graph()
    writer = next(n for n in module.graph.nodes if n.target == "zero_")
    module.graph.erase_node(writer)
    assert rewrite_output_row_padding(module) == 1
    module.graph.lint()


def test_reshape_keyword_input():
    module = _graph()
    view = next(n for n in module.graph.nodes if n.target == "view")
    buffer = view.args[0]
    view.op = "call_function"
    view.target = torch.reshape
    view.args = ()
    view.kwargs = {"shape": (2, 1024), "input": buffer}
    assert rewrite_output_row_padding(module) == 1
    module.graph.lint()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 1},
        {"value": 1},
        {"value": -0.0},
        {"mode": "reflect"},
        {"pad": (0, 1, 0, 0)},
        {"pad": (0, 0, 1, 0)},
        {"pad": (0, 0)},
        {"output_buffer": False},
        {"device": "cpu"},
    ],
)
def test_other_pad_patterns_are_preserved(kwargs):
    module = _graph(**kwargs)
    assert rewrite_output_row_padding(module) == 0


@pytest.mark.parametrize("target", [torch.nn.functional.pad, torch._C._nn.pad, torch.ops.aten.constant_pad_nd.default])
@pytest.mark.parametrize("style", ["defaults", "keyword_options", "keyword_all"])
def test_pad_argument_forms(target, style):
    module = _graph()
    node = next(n for n in module.graph.nodes if n.target == torch._C._nn.pad)
    x, padding = node.args[:2]
    options = {"value": 0}
    if target != torch.ops.aten.constant_pad_nd.default:
        options["mode"] = "constant"
    node.target = target
    node.args = (x, padding)
    node.kwargs = {} if style == "defaults" else options
    if style == "keyword_all":
        node.args = ()
        node.kwargs = {"input": x, "pad": padding, **options}
    assert rewrite_output_row_padding(module) == 1
    assert node.target is pad_rows
    assert node.args == (x, 14) and not node.kwargs
    module.graph.lint()


@pytest.mark.parametrize(
    "view", ["reshape", torch.reshape, torch.ops.aten.view.default, torch.ops.aten.reshape.default]
)
def test_supported_output_buffer_views(view):
    module = _graph()
    node = next(n for n in module.graph.nodes if n.op == "call_method" and n.target == "view")
    node.target = view
    if not isinstance(view, str):
        node.op = "call_function"
        node.args = (node.args[0], (2, 1024))
    assert rewrite_output_row_padding(module) == 1
    module.graph.lint()


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_metadata_checks_are_delegated_to_wrapper(grad, dtype):
    module = _graph(grad=grad)
    node = next(n for n in module.graph.nodes if n.op == "call_method" and n.target == "view")
    node.meta["example_value"] = torch.empty((2, 1024), dtype=dtype, requires_grad=grad)
    assert rewrite_output_row_padding(module) == 1


def test_rewrite_without_tensor_metadata():
    module = _graph()
    for node in module.graph.nodes:
        node.meta.clear()
    assert rewrite_output_row_padding(module) == 1


@pytest.mark.parametrize("pad", [0, 5, -1])
def test_no_triton_fallback_matches_pad(monkeypatch, pad):
    monkeypatch.setattr("vllm_ascend.ops.triton.pad_rows.HAS_TRITON", False)
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
    y = pad_rows(x, pad)
    gold = torch.nn.functional.pad(x, (0, 0, 0, pad))
    assert torch.equal(y, gold)
    assert y.data_ptr() != x.data_ptr()
    assert torch.equal(torch.autograd.grad(y.sum(), x)[0], torch.autograd.grad(gold.sum(), x)[0])


def test_higher_rank_tensor_preserves_native_padding_dimension():
    x = torch.arange(24).reshape(2, 3, 4)
    expected = torch.nn.functional.pad(x, (0, 0, 0, 2))
    assert torch.equal(pad_rows(x, 2), expected)
    assert pad_rows(x.to("meta"), 2).shape == expected.shape
