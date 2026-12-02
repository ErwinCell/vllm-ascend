# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import operator
from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from vllm_ascend.compilation.passes.mla_output_padding import fuse_mla_output_padding
from vllm_ascend.ops import mla as mla_ops
from vllm_ascend.ops.triton.pad_rows import pad_rows

MLA = torch.ops.vllm.mla_forward.default
RS = torch.ops.vllm.reduce_scatter.default


def test_mla_fake_accepts_original_and_padded_calls():
    x, out = torch.empty(2, 13), torch.empty(4, 13)
    assert mla_ops.mla_forward_fake(x, out, "layer") is None
    assert mla_ops.mla_forward_fake(x, out, "layer", 2) is None


def make_graph(
    rows=2,
    width=13,
    *,
    dynamic=False,
    extra_reader=False,
    extra_writer=False,
    scaled=False,
    wrong_tail=False,
    negative_zero=False,
    aliases=False,
):
    graph = fx.Graph()
    mode = FakeTensorMode(shape_env=ShapeEnv())
    hidden = graph.placeholder("hidden")
    value = mode.from_tensor(torch.empty(rows, width), static_shapes=not dynamic)
    hidden.meta["example_value"] = value
    n = rows
    if dynamic:
        shape = graph.call_function(getattr, (hidden, "shape"))
        n = graph.call_function(operator.getitem, (shape, 0))
        n.meta["example_value"] = value.shape[0]
    buf = graph.call_function(torch.empty, ((n, width),), {"dtype": torch.float32, "device": "cpu"})
    buf.meta["example_value"] = value
    writer_buf = buf
    if aliases:
        writer_buf = graph.call_function(torch.ops.aten.alias.default, (buf,))
        writer_buf.meta["val"] = value
    writer = graph.call_function(MLA, (hidden, writer_buf, "layer"))
    if extra_writer:
        graph.call_function(MLA, (hidden, writer_buf, "layer"))
    src = buf
    if aliases:
        src = graph.call_function(torch.ops.aten.detach.default, (buf,))
        src.meta["val"] = value
    view = graph.call_method("view", (src, -1, width))
    view.meta["example_value"] = value
    if scaled:
        view = graph.call_function(torch.mul, (view, 2))
        view.meta["example_value"] = value
    tail = (-rows) % 4
    if dynamic:
        neg = graph.call_function(operator.neg, (n,))
        tail = graph.call_function(operator.mod, (neg, 4))
        tail.meta["example_value"] = (-value.shape[0]) % 4
    if wrong_tail:
        tail = 1
    pad = graph.call_function(F.pad, (view, (0, 0, 0, tail)), {"value": -0.0 if negative_zero else 0.0})
    out = graph.call_function(RS, (pad, 0, 4, "tp:0"))
    graph.output((out, buf) if extra_reader else out)
    layer = SimpleNamespace(
        output_token_shard_size=1,
        mla_attn=SimpleNamespace(impl=SimpleNamespace(supports_output_padding=lambda: True)),
    )
    return fx.GraphModule({}, graph), {"layer": layer}, writer


class RunBoundary(fx.Interpreter):
    """Record the buffer passed to the collective using an exact CPU projection."""

    def __init__(self, module):
        super().__init__(module)
        self.logical_rows = []

    def call_function(self, target, args, kwargs):
        if target in (MLA, torch.ops.vllm.mla_forward):
            x, out, _ = args[:3]
            rows = args[3] if len(args) == 4 else None
            self.logical_rows.append(rows)
            projected = x * 2
            if rows is None:
                out.copy_(projected)
            else:
                pad_rows(projected, out.shape[0], out=out)
            return None
        if target in (RS, torch.ops.vllm.reduce_scatter):
            return args[0].clone()
        return super().call_function(target, args, kwargs)


@pytest.mark.parametrize("rows", [0, 1, 2, 4, 7, 33])
@pytest.mark.parametrize("aliases", [False, True])
def test_writer_fills_the_original_collective_input(rows, aliases):
    graph, layers, writer = make_graph(rows, aliases=aliases)
    x = torch.arange(rows * 13, dtype=torch.float32).reshape(rows, 13)
    expected = RunBoundary(graph).run(x)
    assert fuse_mla_output_padding(graph, layers) == 1
    assert writer.args[-1] == rows
    assert all(node.target is not F.pad for node in graph.graph.nodes)
    run = RunBoundary(graph)
    torch.testing.assert_close(run.run(x), expected, rtol=0, atol=0)
    assert run.logical_rows == [rows]
    assert fuse_mla_output_padding(graph, layers) == 0


def test_symbolic_rows_are_taken_from_the_original_allocation():
    graph, layers, _ = make_graph(dynamic=True)
    assert fuse_mla_output_padding(graph, layers) == 1
    for rows in (1, 2, 4, 7, 33):
        x = torch.arange(rows * 13, dtype=torch.float32).reshape(rows, 13)
        run = RunBoundary(graph)
        expected = F.pad(x * 2, (0, 0, 0, (-rows) % 4))
        torch.testing.assert_close(run.run(x), expected, rtol=0, atol=0)
        assert run.logical_rows == [rows]


def test_metadata_keeps_its_own_fake_mode():
    graph, layers, _ = make_graph(dynamic=True)
    with FakeTensorMode():
        assert fuse_mla_output_padding(graph, layers) == 1


def test_real_dynamo_graph_reaches_the_rewrite():
    def model(hidden):
        out = torch.empty((hidden.shape[0], 13), dtype=hidden.dtype, device=hidden.device)
        torch.ops.vllm.mla_forward(hidden, out, "layer")
        view = out.view(-1, 13)
        padded = F.pad(view, (0, 0, 0, (-view.shape[0]) % 4))
        return torch.ops.vllm.reduce_scatter(padded, 0, 4, "tp:0")

    _, layers, _ = make_graph()
    graph, _ = torch._dynamo.export(model)(torch.ones(2, 13))
    assert fuse_mla_output_padding(graph, layers) == 1
    for rows in (1, 2, 7):
        x = torch.arange(rows * 13, dtype=torch.float32).reshape(rows, 13)
        actual = RunBoundary(graph).run(x)
        if isinstance(actual, (tuple, list)):
            actual = actual[0]
        torch.testing.assert_close(actual, F.pad(x * 2, (0, 0, 0, (-rows) % 4)), rtol=0, atol=0)


@pytest.mark.parametrize("case", ["extra_reader", "extra_writer", "scaled", "wrong_tail", "negative_zero"])
def test_unsupported_storage_or_padding_keeps_the_graph(case):
    graph, layers, _ = make_graph(**{case: True})
    before = str(graph.graph)
    assert fuse_mla_output_padding(graph, layers) == 0
    assert str(graph.graph) == before


@pytest.mark.parametrize("kind", ["unsupported", "sharded", "unknown"])
def test_only_layers_with_the_output_contract_are_selected(kind):
    graph, layers, _ = make_graph()
    if kind == "unsupported":
        layers["layer"].mla_attn.impl.supports_output_padding = lambda: False
    elif kind == "sharded":
        layers["layer"].output_token_shard_size = 4
    else:
        layers.clear()
    assert fuse_mla_output_padding(graph, layers) == 0


def test_distinct_stream_scopes_are_preserved():
    graph, layers, writer = make_graph()
    writer.meta["stream_label"] = "attention"
    assert fuse_mla_output_padding(graph, layers) == 0


def test_read_before_writer_is_not_reordered():
    graph, layers, writer = make_graph()
    pad = next(node for node in graph.graph.nodes if node.target is F.pad)
    pad.append(writer)
    graph.graph.lint()
    assert fuse_mla_output_padding(graph, layers) == 0


@pytest.mark.parametrize("entry", ["compile", "cache_miss", "fusion_pass"])
def test_compiler_prepares_both_compile_entries(monkeypatch, tmp_path, entry):
    from vllm_ascend.compilation import compiler_interface as ci

    options = SimpleNamespace(
        enable_npugraph_ex=entry != "fusion_pass", enable_static_kernel=False, enable_super_kernel=False
    )
    monkeypatch.setattr(ci, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=options))
    monkeypatch.setattr(ci.torch_npu, "__version__", "test", raising=False)
    calls = []
    monkeypatch.setattr(ci, "fuse_mla_output_padding", lambda graph, layers: calls.append((graph, layers)))
    backend = lambda *args, **kwargs: (torch.neg, None)
    monkeypatch.setattr(ci, "npugraph_ex_compile", backend)
    monkeypatch.setattr(ci, "fusion_pass_compile", backend)
    compiler = ci.AscendCompiler()
    layers = {}
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=layers))
    assert compiler.compile_factors(config)["mla_output_padding"] is True
    graph = torch.fx.symbolic_trace(torch.nn.Identity())
    inputs = [torch.zeros(2, 3)]
    if entry == "cache_miss":
        result = compiler.load(("key", str(tmp_path / "missing")), graph, inputs, 0, SimpleNamespace())
    else:
        result, _ = compiler.compile(graph, inputs, {}, SimpleNamespace())
    assert result is torch.neg
    assert len(calls) == 1 and calls[0][0] is not graph and calls[0][1] is layers
