# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the Ergo reference routed experts (vllm_gaudi/ops/hpu_ergo_moe.py, pure torch)."""

import pytest
import torch

from vllm_gaudi.ops.hpu_ergo_moe import ergo_route, ergo_routed_experts, mxfp8_quant_dequant
from vllm_gaudi.ops.hpu_situ_moe import dequant_mxfp4_reference

HIDDEN, INTER, GLOBAL_EXPERTS, LOCAL_EXPERTS, EXPERTS_MIN, TOP_K, EPS = 64, 64, 16, 6, 4, 4, 1e-12


def _weights(seed):
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (LOCAL_EXPERTS, INTER, HIDDEN // 2), generator=g, dtype=torch.uint8)
    w13_scale = torch.randint(120, 127, (LOCAL_EXPERTS, INTER, HIDDEN // 32), generator=g, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (LOCAL_EXPERTS, HIDDEN, INTER // 2), generator=g, dtype=torch.uint8)
    w2_scale = torch.randint(120, 127, (LOCAL_EXPERTS, HIDDEN, INTER // 32), generator=g, dtype=torch.uint8)
    norm_scale = 1.0 + 0.1 * torch.randn(LOCAL_EXPERTS, HIDDEN, generator=g)
    return w13, w13_scale, w2, w2_scale, norm_scale


def _naive(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, norm_scale):
    """One token and one selected expert at a time, in fp32."""
    out = torch.zeros(x.shape, dtype=torch.float32)
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            local = int(topk_ids[t, k]) - EXPERTS_MIN
            if not 0 <= local < LOCAL_EXPERTS:
                continue
            up = dequant_mxfp4_reference(w13[local], w13_scale[local], torch.float32)
            down = dequant_mxfp4_reference(w2[local], w2_scale[local], torch.float32)
            y = down @ torch.relu(up @ x[t].float()).square()
            y = y * torch.rsqrt(y.square().mean() + EPS) * norm_scale[local]
            out[t] += topk_weights[t, k] * y
    return out


@pytest.mark.parametrize("expert_chunk,token_tile", [(4, 512), (1, 3), (6, 2)])
def test_routed_experts_match_the_naive_loop(expert_chunk, token_tile):
    g = torch.Generator().manual_seed(1)
    w13, w13_scale, w2, w2_scale, norm_scale = _weights(0)
    x = torch.randn(7, HIDDEN, generator=g)
    topk_ids = torch.stack([torch.randperm(GLOBAL_EXPERTS, generator=g)[:TOP_K] for _ in range(7)])
    topk_weights = torch.rand(7, TOP_K, generator=g)
    got = ergo_routed_experts(x,
                              topk_ids,
                              topk_weights,
                              w13,
                              w13_scale,
                              w2,
                              w2_scale,
                              norm_scale,
                              EXPERTS_MIN,
                              EPS,
                              expert_chunk=expert_chunk,
                              token_tile=token_tile)
    want = _naive(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, norm_scale)
    assert want.abs().sum() > 0
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_tokens_without_a_local_expert_get_zero():
    w13, w13_scale, w2, w2_scale, norm_scale = _weights(0)
    x = torch.randn(3, HIDDEN)
    topk_ids = torch.tensor([[0, 1, 2, 3]] * 3)  # all owned by other ranks
    got = ergo_routed_experts(x, topk_ids, torch.ones(3, TOP_K), w13, w13_scale, w2, w2_scale, norm_scale, EXPERTS_MIN,
                              EPS)
    assert torch.count_nonzero(got) == 0


def test_bf16_stays_close_to_fp32():
    g = torch.Generator().manual_seed(2)
    w13, w13_scale, w2, w2_scale, norm_scale = _weights(3)
    x = torch.randn(5, HIDDEN, generator=g)
    topk_ids = torch.randint(EXPERTS_MIN, EXPERTS_MIN + LOCAL_EXPERTS, (5, TOP_K), generator=g)
    topk_weights = torch.rand(5, TOP_K, generator=g)
    args = (topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, norm_scale, EXPERTS_MIN, EPS)
    full = ergo_routed_experts(x, *args)
    half = ergo_routed_experts(x.bfloat16(), *args)
    assert half.dtype == torch.bfloat16
    torch.testing.assert_close(half.float(), full, rtol=0.1, atol=0.1 * full.abs().max().item())


def test_route_matches_the_documented_recipe():
    g = torch.Generator().manual_seed(4)
    logits = torch.randn(6, GLOBAL_EXPERTS, generator=g)
    bias = torch.randn(GLOBAL_EXPERTS, generator=g)
    weights, ids = ergo_route(logits, bias, TOP_K, 2.5)
    scores = logits.sigmoid()
    for t in range(6):
        want_ids = torch.topk(scores[t] + bias, TOP_K)[1]
        assert set(ids[t].tolist()) == set(want_ids.tolist())
        picked = scores[t][ids[t]]
        torch.testing.assert_close(weights[t], picked / picked.sum() * 2.5)
    assert weights.dtype == torch.float32


def test_mxfp8_quant_dequant_properties():
    x = torch.randn(4, 64) * 3
    y = mxfp8_quant_dequant(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    torch.testing.assert_close(mxfp8_quant_dequant(y), y)  # idempotent
    assert ((y - x).abs() <= x.abs() * 0.07 + 1e-3).all()  # E4M3 keeps 3 mantissa bits
    assert torch.equal(mxfp8_quant_dequant(torch.zeros(2, 32)), torch.zeros(2, 32))
