# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.attention import sfa_v1
from vllm_ascend.ops.fused_moe import prefill_context


def _project(rows):
    # A deterministic row-wise projection with a narrower output than its input.
    return rows[:, :4] + rows[:, -1:]


@pytest.fixture
def sfa_layer(monkeypatch):
    layer = sfa_v1.AscendSFAImpl.__new__(sfa_v1.AscendSFAImpl)
    layer.enable_sp = True
    layer.tp_size = 2
    layer.enable_dsa_cp = False
    layer.enable_dsa_cp_with_o_proj_tp = False
    layer.enable_mlapo = False
    layer.enable_sfa_prolog_v3 = False
    layer.enable_sparse_li_c8 = False
    layer.enable_sparse_sfa_c8 = False
    layer.is_kv_producer = False
    layer.has_indexer = True
    layer.use_torch_npu_lightning_indexer = True
    layer.use_index_cache = True
    layer._prefill_static_index_layer = True
    layer.vllm_config = SimpleNamespace(lora_config=None)
    layer.q_lora_rank, layer.kv_lora_rank, layer.qk_rope_head_dim = 2, 1, 1

    layer.fused_qkv_a_proj = Mock(side_effect=lambda rows: (_project(rows), None))
    layer.fused_qkv_a_proj.quant_method = SimpleNamespace(quant_method=Mock(spec=sfa_v1.AscendW8A8DynamicLinearMethod))
    layer.q_a_layernorm = lambda x: x
    layer.exec_kv = Mock(return_value=(None, None))
    layer._q_proj_and_k_up_proj = lambda q: (q, q)
    layer.rope_single = lambda q, *_: q
    layer._execute_sparse_flash_attention_process = Mock(side_effect=lambda q, *_: q)
    layer._v_up_proj = lambda x: x
    layer.o_proj = Mock(side_effect=lambda x: (x, None))
    monkeypatch.setattr(sfa_v1, "get_weight_prefetch_method", Mock(return_value=Mock()))
    monkeypatch.setattr(sfa_v1, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr(sfa_v1, "maybe_save_kv_layer_to_connector", Mock())
    monkeypatch.setattr(sfa_v1, "_EXTRA_CTX", SimpleNamespace(flash_comm_v1_enabled=True))
    monkeypatch.setattr(sfa_v1, "get_ascend_config", lambda: SimpleNamespace(c8_enable_reshape_optim=False))
    return layer


@pytest.mark.parametrize(
    ("skip_topk", "replicated_weight", "expect_local_projection"),
    [(True, True, True), (True, False, False), (False, True, False)],
    ids=["static-S-local-QKV", "static-S-sharded-fallback", "F-layer"],
)
def test_glm_prefill_forward(sfa_layer, monkeypatch, skip_topk, replicated_weight, expect_local_projection):
    layer = sfa_layer
    layer.skip_topk = skip_topk
    layer.fused_qkv_a_proj.disable_tp = replicated_weight
    # Simulate two token shards with one padded tail row. The peer's hidden rows
    # differ from ours so an accidental duplicate shard cannot pass the value check.
    hidden = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6)
    local, peer = hidden.chunk(2)
    valid_tokens = len(hidden) - 1
    expected = _project(hidden[:valid_tokens])

    def gather_unpad(rows, enabled):
        assert enabled
        peer_rows = peer if rows.shape[1] == hidden.shape[1] else _project(peer)
        return torch.cat((rows, peer_rows))[:valid_tokens]

    gather = Mock(side_effect=gather_unpad)
    monkeypatch.setattr(torch.ops.vllm, "maybe_all_gather_and_maybe_unpad", gather, raising=False)
    slots = torch.arange(valid_tokens)
    metadata = SimpleNamespace(
        attn_state=sfa_v1.AscendAttentionState.ChunkedPrefill,
        cos=None,
        sin=None,
        slot_mapping=slots,
        dcp_context=None,
        cum_query_lens=None,
        seq_lens=None,
        num_input_tokens=valid_tokens,
    )
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, attn_metadata={"layer": metadata})
    monkeypatch.setattr(prefill_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(prefill_context, "get_forward_context", lambda: ctx)

    layer.topk_indices_buffer = torch.tensor([[2], [0], [1], [-1]], dtype=torch.int32)
    shared_topk = layer.topk_indices_buffer[:valid_tokens].clone().unsqueeze(1)
    selected_topk = slots.to(torch.int32).reshape(-1, 1, 1)
    indexer_keys = slots.to(hidden.dtype).reshape(-1, 1, 1)
    layer.indexer_select_pre_process = Mock(return_value=(indexer_keys, None))
    layer.indexer_select_post_process = Mock(return_value=selected_topk)
    scatter = Mock(side_effect=lambda dst, indices, values: dst.index_copy_(0, indices.flatten(), values))
    monkeypatch.setattr(sfa_v1.torch_npu, "npu_scatter_nd_update_", scatter, raising=False)
    cache = (torch.empty(0), torch.empty(0), torch.full_like(indexer_keys, -1))
    output = torch.empty_like(expected[:, : layer.q_lora_rank])
    result = layer.forward("model.layers.2", local, cache, metadata, need_gather_q_kv=True, output=output)

    layer.fused_qkv_a_proj.assert_called_once()
    gather.assert_called_once()
    torch.testing.assert_close(
        layer.fused_qkv_a_proj.call_args.args[0], local if expect_local_projection else hidden[:-1]
    )
    torch.testing.assert_close(gather.call_args.args[0], _project(local) if expect_local_projection else local)
    torch.testing.assert_close(result, expected[:, : layer.q_lora_rank])
    torch.testing.assert_close(layer.exec_kv.call_args.args[0], expected[:, layer.q_lora_rank :])
    topk_used = layer._execute_sparse_flash_attention_process.call_args.args[3]
    torch.testing.assert_close(topk_used, shared_topk if skip_topk else selected_topk)
    torch.testing.assert_close(cache[2], torch.full_like(indexer_keys, -1) if skip_topk else indexer_keys)
    assert layer.has_indexer
    assert (
        layer.indexer_select_pre_process.call_count
        == layer.indexer_select_post_process.call_count
        == int(not skip_topk)
    )
    assert scatter.call_count == int(not skip_topk)


@pytest.mark.parametrize(
    "override",
    [
        {"capturing": True},
        {"is_draft_model": True},
        {"cudagraph_runtime_mode": CUDAGraphMode.FULL},
        {"attn_metadata": {}},
        {"attn_metadata": {"layer": SimpleNamespace(attn_state=sfa_v1.AscendAttentionState.DecodeOnly)}},
    ],
)
def test_eager_prefill_context_rejects_ineligible_batches(monkeypatch, override):
    metadata = SimpleNamespace(attn_state=sfa_v1.AscendAttentionState.PrefillNoCache)
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, attn_metadata={"layer": metadata})
    vars(ctx).update(override)
    monkeypatch.setattr(prefill_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(prefill_context, "get_forward_context", lambda: ctx)
    assert prefill_context.eager_prefill_context() is None
