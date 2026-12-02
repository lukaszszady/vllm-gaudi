# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the HPU Ergo model (vllm_gaudi/models/ergo.py): torch ops vs naive per-row formulas, layer
pattern and the flattening wrapper. Needs a vLLM that ships Ergo (vllm.models.ergo)."""

import math
import types

import pytest
import torch

pytest.importorskip("vllm.models.ergo.nvidia.model")

from vllm.models.ergo.configs import ErgoConfig  # noqa: E402
from vllm_gaudi.models import ergo  # noqa: E402

EPS = 1e-12


def _rms_norm(row, weight):
    return row / math.sqrt(float(row.square().mean()) + EPS) * weight


def test_layer_pattern():
    config = ErgoConfig(num_hidden_layers=64, num_experts=256, num_dense_blocks=1)
    local = [config.is_local_layer(i) for i in range(64)]
    assert [i for i, is_local in enumerate(local) if not is_local] == list(range(3, 64, 4))
    assert [i for i in range(64) if not config.is_moe_layer(i)] == [0]


def test_qk_norm_rope_matches_a_per_head_loop():
    g = torch.Generator().manual_seed(0)
    heads_q, heads_kv, dim, tokens = 4, 2, 16, 5
    qkv = torch.randn(tokens, (heads_q + 2 * heads_kv) * dim, generator=g)
    positions = torch.tensor([3, 0, 7, 2, 9])
    q_weight, k_weight = torch.rand(dim, generator=g) + 0.5, torch.rand(dim, generator=g) + 0.5
    angles = torch.rand(16, dim // 2, generator=g) * 3
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)

    q, k = ergo.qk_norm_rope(qkv, positions, q_weight, k_weight, EPS, cache, heads_q, heads_kv)

    def reference(t, head, weight):
        row = qkv[t, head * dim:(head + 1) * dim]
        n = _rms_norm(row, weight)
        cos, sin = cache[positions[t], :dim // 2], cache[positions[t], dim // 2:]
        out = torch.empty(dim)
        out[0::2] = n[0::2] * cos - n[1::2] * sin
        out[1::2] = n[1::2] * cos + n[0::2] * sin
        return out

    assert q.shape == (tokens, heads_q * dim) and k.shape == (tokens, heads_kv * dim)
    for t in range(tokens):
        for h in range(heads_q):
            torch.testing.assert_close(q[t, h * dim:(h + 1) * dim], reference(t, h, q_weight), rtol=1e-5, atol=1e-5)
        for h in range(heads_kv):
            torch.testing.assert_close(k[t, h * dim:(h + 1) * dim],
                                       reference(t, heads_q + h, k_weight),
                                       rtol=1e-5,
                                       atol=1e-5)


def test_qk_norm_rope_keeps_the_input_dtype():
    qkv = torch.randn(3, 6 * 16).bfloat16()
    cache = torch.randn(8, 16)
    q, k = ergo.qk_norm_rope(qkv, torch.arange(3), torch.ones(16), torch.ones(16), EPS, cache, 4, 1)
    assert q.dtype == k.dtype == torch.bfloat16


@pytest.mark.parametrize("with_shared", [False, True])
def test_residual_norm_matches_a_per_row_loop(with_shared):
    g = torch.Generator().manual_seed(1)
    rows, hidden = 4, 32
    branch = torch.randn(rows, hidden, generator=g)
    residual = torch.randn(rows, hidden, generator=g)
    shared = torch.randn(rows, hidden, generator=g) if with_shared else None
    shared_scale = torch.rand(hidden, generator=g) + 0.5 if with_shared else None
    post_w, next_w = torch.rand(hidden, generator=g) + 0.5, torch.rand(hidden, generator=g) + 0.5
    branch_coef = torch.sigmoid(torch.randn(hidden, generator=g))
    residual_coef = torch.sqrt(1 - branch_coef.square())

    new_residual, next_input = ergo.residual_norm(branch, residual, post_w, branch_coef, residual_coef, next_w, EPS,
                                                  shared, shared_scale)

    for t in range(rows):
        b = branch[t]
        if with_shared:
            b = b + _rms_norm(shared[t], shared_scale)
        r = branch_coef * _rms_norm(b, post_w) + residual_coef * residual[t]
        torch.testing.assert_close(new_residual[t], r, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(next_input[t], _rms_norm(r, next_w), rtol=1e-5, atol=1e-5)


def test_residual_norm_dtypes():
    branch = torch.randn(2, 32).bfloat16()
    new_residual, next_input = ergo.residual_norm(branch, torch.randn(2, 32), torch.ones(32),
                                                  torch.ones(32) * 0.5,
                                                  torch.ones(32) * 0.5, torch.ones(32), EPS)
    assert new_residual.dtype == torch.float32 and next_input.dtype == torch.bfloat16


def test_upstream_names_are_replaced():
    from vllm.models.ergo.nvidia import attention, model
    assert attention.qk_norm_rope is ergo.qk_norm_rope
    assert model.residual_norm is ergo.residual_norm
    assert model.ErgoMoE is ergo.HpuErgoMoE


def test_forward_flattens_batch_and_sequence_dims():
    seen = {}

    class Fake(ergo.HpuErgoForCausalLM):

        def __init__(self):
            pass

    def record(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        seen.update(ids=input_ids.shape, pos=positions.shape)
        return torch.zeros(1)

    model_cls = ergo.ergo_model.ErgoForCausalLM
    original = model_cls.forward
    model_cls.forward = record
    try:
        Fake().forward(torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long))
    finally:
        model_cls.forward = original
    assert seen == {"ids": (8, ), "pos": (8, )}


def test_config_gets_the_sliding_window_fields():
    from vllm_gaudi.models.ergo_config import patch_ergo_config

    patch_ergo_config()
    patch_ergo_config()
    config = ErgoConfig(num_hidden_layers=8, local_attention_window=512, global_attention_every_n_layers=4)
    assert config.sliding_window == 512
    assert config.layer_types == ["sliding_attention"] * 3 + ["full_attention"
                                                              ] + ["sliding_attention"] * 3 + ["full_attention"]
    assert len(set(config.layer_types)) > 1


def test_model_config_maps_only_strict_thinking(monkeypatch):
    from vllm.model_executor.models.config import ERGO_STRICT_THINKING, MODELS_CONFIG_MAP

    from vllm_gaudi.models.ergo_config import patch_ergo_model_config
    from vllm_gaudi.v1._vendored.sample.logits_processor import HPU_ERGO_STRICT_THINKING

    patch_ergo_model_config()
    patch_ergo_model_config()
    hook = MODELS_CONFIG_MAP["ErgoForCausalLM"].verify_and_update_model_config

    def run(processors):
        model_config = types.SimpleNamespace(skip_tokenizer_init=False,
                                             tokenizer_mode="ergo",
                                             logits_processors=processors)
        hook(model_config)
        return model_config.logits_processors

    assert run(None) == [HPU_ERGO_STRICT_THINKING]
    assert run(["user.Proc"]) == ["user.Proc", HPU_ERGO_STRICT_THINKING]
    monkeypatch.setenv("VLLM_ERGO_STRICT_THINKING", "0")
    assert not run(None)
    assert run(["user.Proc"]) == ["user.Proc"]
    assert ERGO_STRICT_THINKING not in (run(None) or [])


def test_moe_local_expert_range_comes_from_the_map():

    def range_for(expert_map, local_num_experts=2):
        routed = types.SimpleNamespace(expert_map=None if expert_map is None else torch.tensor(expert_map),
                                       local_num_experts=local_num_experts)
        moe = types.SimpleNamespace(experts=types.SimpleNamespace(routed_experts=routed))
        return ergo.HpuErgoMoE._local_expert_range(moe)

    assert range_for(None, 4) == (0, 3)
    assert range_for([-1, -1, 0, 1, -1]) == (2, 3)
    with pytest.raises(AssertionError, match="contiguous"):
        range_for([0, -1, 1, -1])
    with pytest.raises(AssertionError, match="owns no experts"):
        range_for([-1, -1])


@pytest.mark.parametrize("impl", ["fused", "dense"])
def test_moe_forward_selects_the_implementation(monkeypatch, impl):
    calls = {}

    def fused(x, ids, weights, up, down, up_scale, down_scale, norm_scale, lo, hi, eps, **kwargs):
        calls["fused"] = dict(lo=lo, hi=hi, up=up, **kwargs)
        return torch.zeros_like(x)

    def dense(x, *args, **kwargs):
        calls["dense"] = True
        return torch.zeros_like(x)

    monkeypatch.setattr(ergo, "ergo_expert_views", lambda layer: views)
    monkeypatch.setattr(ergo, "ergo_mxfp4_moe", fused)
    monkeypatch.setattr(ergo, "ergo_routed_experts", dense)
    monkeypatch.setattr(ergo, "get_config",
                        lambda: types.SimpleNamespace(moe_chunk=[32, 512], moe_token_boundary=[64, 10**6]))
    views = (("u0", "u1"), ("d0", "d1"), ("us0", "us1"), ("ds0", "ds1"), torch.ones(2, 8))
    routed = types.SimpleNamespace(moe_config=types.SimpleNamespace(
        ep_rank=1, qat_activation_key=None, moe_parallel_config=types.SimpleNamespace(ep_size=1)),
                                   local_num_experts=2,
                                   global_num_experts=8,
                                   w13_weight=None,
                                   w13_weight_scale=None,
                                   w2_weight=None,
                                   w2_weight_scale=None,
                                   expert_output_norm_scale=None)
    moe = types.SimpleNamespace(moe_impl=impl,
                                top_k=2,
                                experts_min=2,
                                experts_max=3,
                                eps=1e-6,
                                routed_scaling_factor=1.0,
                                router_bias=torch.zeros(8),
                                gate_kernel=torch.randn(8, 8),
                                experts=types.SimpleNamespace(routed_experts=routed),
                                _shared_expert=lambda x: x)
    out, shared = ergo.HpuErgoMoE.forward(moe, torch.randn(40, 8))
    assert out.shape == shared.shape == (40, 8)
    if impl == "dense":
        assert calls == {"dense": True}
    else:
        assert calls["fused"] == dict(lo=2, hi=3, up=("u0", "u1"), chunk_size=512, total_experts=8, mxfp8_input=False)
