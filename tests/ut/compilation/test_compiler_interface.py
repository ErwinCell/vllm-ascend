"""Tests for the Ascend compiler interface."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

_installed_stub_names: tuple[str, ...] = ()
try:
    from npugraph_ex._acl_concrete_graph.static_kernel import _set_static_kernel_blacklist  # noqa: F401
except ImportError:
    # CPU CI has no npugraph_ex (vendored in torch_npu). Temporarily stub
    # the single symbol compiler_interface imports at module level so the
    # sym_range logic stays testable on CPU runners.

    class _StaticKernelStub(ModuleType):
        _set_static_kernel_blacklist = MagicMock()

    _installed_stub_names = (
        "npugraph_ex",
        "npugraph_ex._acl_concrete_graph",
        "npugraph_ex._acl_concrete_graph.static_kernel",
    )
    sys.modules.setdefault("npugraph_ex", ModuleType("npugraph_ex"))
    sys.modules.setdefault("npugraph_ex._acl_concrete_graph", ModuleType("npugraph_ex._acl_concrete_graph"))
    sys.modules["npugraph_ex._acl_concrete_graph.static_kernel"] = _StaticKernelStub(
        "npugraph_ex._acl_concrete_graph.static_kernel"
    )

from vllm_ascend.compilation import compiler_interface  # noqa: E402

for _name in _installed_stub_names:
    # Drop the temporary stubs again so importlib.util.find_spec() keeps
    # reporting npugraph_ex as absent for later collectors (a spec-less
    # sys.modules entry makes find_spec raise ValueError).
    sys.modules.pop(_name, None)


def _run_configure_backend(mode, capture_sizes, enable_super_kernel=False):
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            cudagraph_capture_sizes=capture_sizes,
        ),
    )
    ascend_compilation_config = SimpleNamespace(
        enable_static_kernel=True,
        enable_super_kernel=enable_super_kernel,
    )
    options = {}

    def process_kwargs_options(config, payload):
        options.update(payload["options"])

    compiler_interface._configure_backend(
        SimpleNamespace(),
        ascend_compilation_config,
        vllm_config,
        process_kwargs_options,
    )
    return options


@pytest.mark.parametrize(
    "mode",
    [
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ],
)
def test_sym_range_uses_cudagraph_capture_sizes_under_piecewise(mode):
    """PIECEWISE pieces are captured and replayed exactly at the cudagraph
    capture sizes, so those sizes must form the static kernel sym_range."""
    capture_sizes = [16, 1024, 2048, 4096, 6400, 8192]
    options = _run_configure_backend(mode, capture_sizes)

    assert options["static_kernel_compile"] is True
    assert options["_vllm_aclnn_static_kernel_sym_range"] == capture_sizes


@pytest.mark.parametrize(
    "mode",
    [
        CUDAGraphMode.FULL,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.NONE,
    ],
)
def test_sym_range_uses_decode_batch_sizes_otherwise(mode):
    """Non-piecewise routes keep the original decode batch-size sym_range."""
    with patch(
        "vllm_ascend.compilation.compiler_interface._compute_decode_cudagraph_batch_sizes",
        return_value=[1, 2, 4],
    ) as mock_compute:
        options = _run_configure_backend(mode, [16, 1024])

    assert options["_vllm_aclnn_static_kernel_sym_range"] == [1, 2, 4]
    mock_compute.assert_called_once()


def test_sym_range_covers_split_prefill_and_decode_grids():
    """Newer vllm resolves prefill token sizes and decode request sizes
    separately; under PIECEWISE both grids must enter the sym_range."""
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            cudagraph_capture_sizes=[4096],
            prefill_cudagraph_capture_token_sizes=[1024, 2048],
            decode_cudagraph_capture_request_sizes=[16, 2048],
        ),
    )
    ascend_compilation_config = SimpleNamespace(enable_static_kernel=True, enable_super_kernel=False)
    captured = {}

    def process_kwargs_options(config, payload):
        captured.update(payload["options"])

    compiler_interface._configure_backend(
        SimpleNamespace(), ascend_compilation_config, vllm_config, process_kwargs_options
    )
    assert captured["_vllm_aclnn_static_kernel_sym_range"] == [1024, 2048, 16]


def test_super_kernel_options_enabled():
    options = _run_configure_backend(CUDAGraphMode.PIECEWISE, [16], enable_super_kernel=True)

    assert options["super_kernel_optimize"] is True
    assert options["super_kernel_optimize_options"] == {"dcci_after_kernel_end": [".*"]}


@pytest.mark.parametrize("entry", ["npugraph_ex", "fusion_pass", "missing_cache_file"])
@pytest.mark.parametrize(("has_triton", "supported"), [(True, True), (True, False), (False, True)])
def test_row_padding_rewrite_matches_cache_factor(monkeypatch, tmp_path, entry, has_triton, supported):
    opts = SimpleNamespace(
        enable_npugraph_ex=entry != "fusion_pass", enable_static_kernel=False, enable_super_kernel=False
    )
    monkeypatch.setattr(
        compiler_interface, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=opts)
    )
    monkeypatch.setattr(compiler_interface, "HAS_TRITON", has_triton)
    profile = MagicMock()
    profile.supports.return_value = supported
    monkeypatch.setattr(compiler_interface, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(compiler_interface.torch_npu, "__version__", "test", raising=False)
    rewrite = MagicMock()
    monkeypatch.setattr(compiler_interface, "rewrite_output_row_padding", rewrite)
    backend = MagicMock(return_value=(torch.neg, None))
    backend_name = "npugraph_ex_compile" if opts.enable_npugraph_ex else "fusion_pass_compile"
    monkeypatch.setattr(compiler_interface, backend_name, backend)
    compiler = compiler_interface.AscendCompiler()
    enabled = has_triton and supported
    assert compiler.compile_factors(MagicMock())["small_row_padding"] is enabled

    graph = torch.fx.symbolic_trace(torch.nn.Identity())
    inputs = [torch.zeros(1)]
    if entry == "missing_cache_file":
        compiled = compiler.load(("pad", str(tmp_path / "missing")), graph, inputs, 0, MagicMock())
    else:
        compiled, _ = compiler.compile(graph, inputs, {}, MagicMock(), key="pad")

    assert compiled is torch.neg
    copied_graph = backend.call_args.args[0]
    assert copied_graph is not graph
    if enabled:
        rewrite.assert_called_once_with(copied_graph)
    else:
        rewrite.assert_not_called()
    if has_triton:
        profile.supports.assert_called_with(compiler_interface.HardwareCapability.SMALL_ROW_PAD)
