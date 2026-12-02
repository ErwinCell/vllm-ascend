# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
import torch._inductor.pattern_matcher as pm
import torch.fx as fx
from torch.fx.experimental.symbolic_shapes import statically_known_true
from vllm.compilation.passes.inductor_pass import enable_fake_mode
from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass
from vllm.config import VllmConfig
from vllm.config.utils import Range
from vllm.distributed import get_tp_group

from vllm_ascend.compilation.passes import base_pattern
from vllm_ascend.compilation.passes.utils.npugraph_ex_utils_check import extra_stream_scope_check

_PAD = torch.ops.aten.constant_pad_nd.default
_GEMM = torch.ops.vllm.unquantized_gemm.default


class RowPaddingReduceScatterPass(VllmInductorPass):
    @enable_fake_mode
    def __init__(self, config: VllmConfig):
        super().__init__(config)
        self.matcher = pm.PatternMatcherPass(pass_name="row_padding_reduce_scatter")
        group = get_tp_group()
        self.tp_size = group.world_size
        if self.tp_size <= 1:
            return

        def pattern(x: torch.Tensor, pad_rows: int) -> torch.Tensor:
            padded = torch.ops.aten.constant_pad_nd.default(x, [0, 0, 0, pad_rows], 0.0)
            return torch.ops.vllm.reduce_scatter.default(padded, 0, group.world_size, group.unique_name)

        def replacement(x: torch.Tensor, pad_rows: int) -> torch.Tensor:
            return torch.ops.vllm.ascend_sp_reduce_scatter_impl.default(x, False)

        inputs = [torch.empty((3, 1024), dtype=config.model_config.dtype, device=config.device_config.device)]
        scalar_workaround = {"pad_rows": 13}
        pm.register_replacement(
            pattern,
            replacement,
            inputs,
            pm.fwd_only,
            self.matcher,
            extra_check=self._supported,
            scalar_workaround=scalar_workaround,
        )
        key = f"{type(self).__name__}_{group.world_size}_{group.unique_name}_{config.model_config.dtype}"
        if key not in base_pattern._registered_patterns:
            base_pattern.nge.register_replacement(
                search_fn=pattern,
                replace_fn=replacement,
                example_inputs=inputs,
                extra_check=self._supported,
                scalar_workaround=scalar_workaround,
            )
            base_pattern._registered_patterns.add(key)

    def _supported(self, match: pm.Match) -> bool:
        if not extra_stream_scope_check(match):
            return False
        # The matcher checks the pad structure, constants and single consumer.
        # Python equality treats negative zero as zero, so check its sign here.
        pad = next((node for node in match.nodes if node.target is _PAD), None)
        if pad is None:
            return False
        x, widths, value = pad.args
        if x.target is _GEMM or type(value) not in (int, float) or math.copysign(1.0, value) < 0:
            return False
        x_value = x.meta.get("val")
        if not isinstance(x_value, torch.Tensor) or x_value.ndim != 2 or x_value.requires_grad:
            return False
        pad_rows = widths[3]
        if isinstance(pad_rows, fx.Node):
            pad_rows = pad_rows.meta.get("val")
        return statically_known_true(pad_rows == (-x_value.shape[0]) % self.tp_size)

    def __call__(self, graph: fx.Graph) -> None:
        self.begin()
        self.matched_count = self.matcher.apply(graph)
        self.end_and_log()

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        return True
