# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import operator
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch._inductor.pattern_matcher as pm
import torch.fx as fx
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from vllm_ascend.models.common.ops import sequence_parallel as sp

_stubbed_nge = importlib.util.find_spec("npugraph_ex") is None and importlib.util.find_spec("torchair") is None
if _stubbed_nge:
    sys.modules["npugraph_ex"] = MagicMock()
try:
    from vllm_ascend.compilation.passes import base_pattern
    from vllm_ascend.compilation.passes.row_padding_reduce_scatter_pass import RowPaddingReduceScatterPass
finally:
    if _stubbed_nge:
        del sys.modules["npugraph_ex"]

TP_SIZE = 16
GROUP_NAME = "tp:0"
PAD = torch.ops.aten.constant_pad_nd.default
RS = torch.ops.vllm.reduce_scatter.default
SP_RS = torch.ops.vllm.ascend_sp_reduce_scatter_impl.default


@pytest.fixture
def pass_and_backend(monkeypatch):
    group = SimpleNamespace(world_size=TP_SIZE, unique_name=GROUP_NAME)
    monkeypatch.setattr(sp, "get_tensor_model_parallel_world_size", lambda: TP_SIZE)
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16), device_config=SimpleNamespace(device="cpu")
    )
    backend = pm.PatternMatcherPass()

    def register_backend(**kwargs):
        pm.register_replacement(**kwargs, trace_fn=pm.fwd_only, pass_dicts=backend)

    with (
        patch("vllm_ascend.compilation.passes.row_padding_reduce_scatter_pass.get_tp_group", return_value=group),
        patch.object(base_pattern, "_registered_patterns", set()),
        patch.object(base_pattern.nge, "register_replacement", side_effect=register_backend),
    ):
        yield RowPaddingReduceScatterPass(config), backend


def make_graph(
    rows=2,
    *,
    padding=None,
    dim=0,
    group=GROUP_NAME,
    world=TP_SIZE,
    extra_user=False,
    value=0.0,
    dynamic=False,
    split_stream=False,
):
    graph = fx.Graph()
    mode = FakeTensorMode(shape_env=ShapeEnv())
    x = graph.placeholder("x")
    x.meta["val"] = mode.from_tensor(torch.empty((rows, 1303), dtype=torch.bfloat16), static_shapes=not dynamic)
    pad_count = (-rows) % TP_SIZE if padding is None else padding
    width = pad_count
    if dynamic:
        n = graph.call_function(torch.ops.aten.sym_size.int, (x, 0))
        neg = graph.call_function(operator.neg, (n,))
        width = graph.call_function(operator.mod, (neg, TP_SIZE))
        width.meta["val"] = (-x.meta["val"].shape[0]) % TP_SIZE
    padded = graph.call_function(PAD, (x, [0, 0, 0, width], value))
    with mode:
        padded.meta["val"] = torch.empty(
            (x.meta["val"].shape[0] + (width.meta["val"] if dynamic else pad_count), 1303), dtype=torch.bfloat16
        )
    out = graph.call_function(RS, (padded, dim, world, group))
    if split_stream:
        padded.meta["stream_label"] = "shared"
        out.meta["stream_label"] = "main"
    with mode:
        out.meta["val"] = torch.empty((padded.meta["val"].shape[0] // world, 1303), dtype=torch.bfloat16)
    graph.output((out, padded) if extra_user else out)
    return fx.GraphModule({}, graph)


@pytest.mark.parametrize("backend", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 7, 17, 33])
def test_reuses_existing_sp_operator(pass_and_backend, backend, rows):
    pass_, backend_matcher = pass_and_backend
    graph = make_graph(rows)
    count = (backend_matcher if backend else pass_.matcher).apply(graph.graph)
    assert count == 1
    graph.graph.lint()
    calls = [node for node in graph.graph.nodes if node.op == "call_function"]
    assert all(node.target not in (PAD, RS) for node in calls)
    fused = next(node for node in calls if node.target is SP_RS)
    assert fused.args[1] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"padding": 1},
        {"padding": -1},
        {"padding": 30},
        {"dim": 1},
        {"group": "other:0"},
        {"world": 8},
        {"extra_user": True},
        {"value": 1.0},
        {"value": -0.0},
        {"split_stream": True},
        {"rows": 16},
    ],
)
def test_other_padding_or_collectives_are_preserved(pass_and_backend, kwargs):
    pass_, _ = pass_and_backend
    graph = make_graph(**kwargs)
    assert pass_.matcher.apply(graph.graph) == 0


@pytest.mark.parametrize("backend", [False, True])
@pytest.mark.parametrize("widths", [[1, 0, 0, 14], [0, 0, 14, 0]])
def test_pattern_checks_padding_structure(pass_and_backend, backend, widths):
    pass_, backend_matcher = pass_and_backend
    graph = make_graph()
    pad = next(node for node in graph.graph.nodes if node.target is PAD)
    x = pad.args[0]
    pad.args = (x, widths, 0.0)
    with x.meta["val"].fake_mode:
        pad.meta["val"] = PAD(x.meta["val"], widths, 0.0)
        output = next(node for node in graph.graph.nodes if node.target is RS)
        output.meta["val"] = pad.meta["val"].new_empty((pad.meta["val"].shape[0] // TP_SIZE, pad.meta["val"].shape[1]))
    assert (backend_matcher if backend else pass_.matcher).apply(graph.graph) == 0


def test_symbolic_row_count(pass_and_backend):
    pass_, _ = pass_and_backend
    graph = make_graph(dynamic=True)
    assert pass_.matcher.apply(graph.graph) == 1
    graph.graph.lint()


def test_pass_entry_records_match_count(pass_and_backend):
    pass_, _ = pass_and_backend
    graph = make_graph()
    pass_(graph)
    assert pass_.matched_count == 1
    graph.graph.lint()


def test_native_collective_is_selected_explicitly(monkeypatch):
    monkeypatch.setattr(sp, "get_tensor_model_parallel_world_size", lambda: 4)
    custom = MagicMock(return_value=torch.zeros(1, 2))
    native = MagicMock(side_effect=lambda x, dim: x)
    monkeypatch.setattr(sp, "_custom_collective", custom)
    monkeypatch.setattr(sp, "tensor_model_parallel_reduce_scatter", native)
    x = torch.ones(3, 2)
    native_output = sp._ascend_sp_reduce_scatter_impl(x, False)
    custom.assert_not_called()
    native.assert_called_once()
    assert native_output.shape == (4, 2) and torch.count_nonzero(native_output[3:]) == 0
    sp._ascend_sp_reduce_scatter_impl(x)
    custom.assert_called_once()


@pytest.mark.parametrize("keyword", [False, True])
def test_noncanonical_pad_arguments_are_preserved(pass_and_backend, keyword):
    pass_, _ = pass_and_backend
    graph = make_graph()
    pad = next(node for node in graph.graph.nodes if node.target is PAD)
    pad.args = pad.args[:2]
    pad.kwargs = {"value": 0.0} if keyword else {}
    assert pass_.matcher.apply(graph.graph) == 0
    assert all(node.target is not SP_RS for node in graph.graph.nodes)
    graph.graph.lint()
