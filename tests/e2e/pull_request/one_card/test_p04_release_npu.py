# SPDX-License-Identifier: Apache-2.0
"""Real one-card checks for the common P0-4 switch.

Run inside a patched vllm-ascend checkout with real NPU runtime libraries.
The MoE case uses the same model as test_multistream_overlap_shared_expert.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.config import CompilationConfig

from tests.e2e.conftest import VllmRunner
from vllm_ascend.ascend_config import HostOptConfig
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

SHARED_MOE_MODEL = "vllm-ascend/DeepSeek-V2-Lite-W8A8"
PROMPTS = ("The capital of France is", "Count from one to ten in English.")
OUTPUT_LENGTH = 32


@pytest.mark.parametrize("enabled", [False, True])
def test_valid_counts_copy_on_nondefault_stream(enabled):
    """Re-record an event only after its previous copy has been consumed."""
    producer = torch.npu.Stream()
    copier = torch.npu.Stream()
    ready = torch.npu.Event()
    host = torch.full((3,), -1, dtype=torch.int32, pin_memory=True)
    runner = SimpleNamespace(
        ascend_config=SimpleNamespace(host_opt_config=HostOptConfig(moe_streams=enabled)),
        valid_sampled_token_count_copy_stream=copier,
        valid_sampled_token_count_event=ready,
        valid_sampled_token_count_cpu=host,
        input_batch=SimpleNamespace(),
        use_async_spec_decode=True,
    )
    for iteration in range(8):
        expected = torch.tensor([1 + iteration % 4, 4 - iteration % 4], dtype=torch.int32)
        with torch.npu.stream(producer):
            counts = (expected - 1).to("npu")
            token_ids = torch.arange(2, device="npu", dtype=torch.int32)
            counts.add_(1)
            NPUModelRunner._copy_valid_sampled_token_count(runner, token_ids, counts)
            assert torch.npu.current_stream() == producer
        ready.synchronize()
        torch.testing.assert_close(host[:2], expected)
        assert host[2] == -1
        assert runner.valid_sampled_token_count_gpu is counts


def _shared_layer_flags(worker):
    runner = worker.model_runner
    flags = [
        layer._skip_moe_milestones
        for layer in runner.get_model().modules()
        if isinstance(layer, AscendRoutedExperts) and layer.return_with_event
    ]
    return runner.ascend_config.multistream_overlap_shared_expert, flags


def _generate(enabled, overlap, eager):
    options = {}
    if not eager:
        options["compilation_config"] = CompilationConfig(
            cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1]
        )
    with VllmRunner(
        SHARED_MOE_MODEL,
        tensor_parallel_size=1,
        max_num_seqs=1,
        max_model_len=1024,
        quantization="ascend",
        enforce_eager=eager,
        distributed_executor_backend="mp",
        async_scheduling=True,
        seed=0,
        additional_config={
            "multistream_overlap_shared_expert": overlap,
            "host_opt_config": {"moe_streams": enabled},
        },
        **options,
    ) as runner:
        results = []
        for prompt in PROMPTS:
            args = SamplingParams(temperature=0.0, max_tokens=OUTPUT_LENGTH, ignore_eos=True)
            [request] = runner.model.generate([prompt], sampling_params=args)
            ids = tuple(request.outputs[0].token_ids)
            assert len(ids) == OUTPUT_LENGTH
            results.append(ids)
        [(effective_overlap, flags)] = runner.model.collective_rpc(_shared_layer_flags)
        assert effective_overlap is overlap
        assert flags, "The model must exercise standalone shared experts."
        assert all(skip is (enabled and not overlap) for skip in flags)
        return results


@pytest.mark.parametrize("overlap", [False, True], ids=["serial", "multistream"])
@pytest.mark.parametrize("eager", [True, False], ids=["eager", "decode_graph"])
def test_p04_shared_expert_tokens(overlap, eager):
    """Change one switch across fresh model instances and compare every generated ID."""
    expected = _generate(False, overlap, eager)
    actual = _generate(True, overlap, eager)
    assert actual == expected
