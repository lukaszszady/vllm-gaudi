# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the Ergo routed-expert path (vllm_gaudi/ops/hpu_ergo_moe.py, pure torch).

The HPU MXFP4 MoE op is replaced by an emulator of its gated semantics:
``out[r] = sum_k w[r, k] * (act(x[r] @ w1ᵀ) * (x[r] @ w2ᵀ)) @ w3ᵀ`` over the routes to experts in
``experts_min .. experts_max``.
"""

import importlib.util
import pathlib
import sys

import pytest
import torch

_OPS = pathlib.Path(__file__).resolve().parents[3] / "vllm_gaudi" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", _OPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ergo = _load("hpu_ergo_moe")
situ = _load("hpu_situ_moe")

HIDDEN, INTER, EXPERTS, TOPK, EPS = 64, 96, 8, 3, 1e-12


def _random_mxfp4(experts, rows, cols, g):
    packed = torch.randint(0, 256, (experts, rows, cols // 2), dtype=torch.uint8, generator=g)
    scales = (torch.randint(-4, 1, (experts, rows, cols // 32), generator=g) + 127).to(torch.uint8)
    return packed, scales


def _problem(tokens, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, generator=g).to(torch.bfloat16)
    up, up_s = _random_mxfp4(EXPERTS, INTER, HIDDEN, g)
    down, down_s = _random_mxfp4(EXPERTS, HIDDEN, INTER, g)
    norm_scale = torch.rand(EXPERTS, HIDDEN, generator=g) + 0.5
    ids = torch.stack([torch.randperm(EXPERTS, generator=g)[:TOPK] for _ in range(tokens)])
    weights = torch.rand(tokens, TOPK, generator=g) * 2.8
    return x, ids, weights, up, up_s, down, down_s, norm_scale


class _OpEmulator:

    def __init__(self):
        self.calls = []

    def __call__(self, x, table, router_w, w1, w2, w3, s1, s2, s3, block_size, activation, experts_min, experts_max,
                 chunk_size, total_experts):
        self.calls.append(dict(w1=w1, w2=w2, w3=w3, s1=s1, s2=s2, activation=activation, table=table))
        assert activation == "relu" and block_size == situ.MXFP4_BLOCK and table.dtype == torch.int32
        act = torch.relu
        out = torch.zeros(x.shape, dtype=torch.float32)
        for r in range(x.shape[0]):
            for slot in range(table.shape[1]):
                e = int(table[r, slot])
                if not experts_min <= e <= experts_max:
                    continue
                le = e - experts_min
                a = x[r] @ situ.dequant_mxfp4(w1[le], s1[le]).t()
                b = x[r] @ situ.dequant_mxfp4(w2[le], s2[le]).t()
                h = (act(a.float()) * b.float()).to(x.dtype)
                y = h @ situ.dequant_mxfp4(w3[le], s3[le]).t()
                out[r] += y.float() * router_w[r, slot].float()
        return out.to(x.dtype)


def _upstream_mxfp8(x):
    """vLLM ``_mxfp8_e4m3_quantize_torch`` followed by dequantization."""
    blocks = x.float().view(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
    biased = (torch.ceil(torch.log2(amax / torch.finfo(torch.float8_e4m3fn).max)) + 127.0).clamp(0, 254)
    descale = torch.exp2(biased - 127.0).unsqueeze(-1)
    return ((blocks / descale).to(torch.float8_e4m3fn).float() * descale).view(x.shape).to(x.dtype)


def ergo_moe_reference(x, topk_ids, topk_weights, up, down, norm_scale, experts_min, eps):
    """Naive per-route reference on dequantized weights: up [E_local, I, H], down [E_local, H, I] in ``x.dtype``."""
    tokens, k = topk_ids.shape
    num_local = up.shape[0]
    out = torch.zeros(tokens, x.shape[-1], dtype=torch.float32, device=x.device)
    for t in range(tokens):
        for slot in range(k):
            e = int(topk_ids[t, slot]) - experts_min
            if not 0 <= e < num_local:
                continue
            h = (x[t] @ up[e].t()).float()
            h = torch.relu(h).square().to(x.dtype)
            y = (h @ down[e].t()).float()
            y = y * torch.rsqrt(y.square().mean() + eps) * norm_scale[e].float()
            out[t] += y.to(x.dtype).float() * topk_weights[t, slot].float()
    return out.to(x.dtype)


def _run(x, ids, weights, up, up_s, down, down_s, norm_scale, lo, hi, op, mxfp8_input=True):
    sl = slice(lo, hi + 1)
    return ergo.ergo_mxfp4_moe(x,
                               ids,
                               weights,
                               list(up[sl]),
                               list(down[sl]),
                               list(up_s[sl]),
                               list(down_s[sl]),
                               norm_scale[sl],
                               lo,
                               hi,
                               EPS,
                               mxfp8_input=mxfp8_input,
                               op=op)


def _reference(x, ids, weights, up, up_s, down, down_s, norm_scale, lo, hi, mxfp8_input=True):
    sl = slice(lo, hi + 1)
    x = _upstream_mxfp8(x) if mxfp8_input else x
    return ergo_moe_reference(x, ids, weights, situ.dequant_mxfp4(up[sl], up_s[sl]),
                              situ.dequant_mxfp4(down[sl], down_s[sl]), norm_scale[sl], lo, EPS)


def test_relu_times_input_is_relu_squared_in_bf16():
    a = (torch.randn(4096, generator=torch.Generator().manual_seed(3)) * 30).to(torch.bfloat16)
    assert torch.equal(torch.relu(a) * a, torch.relu(a).square())
    assert torch.equal((torch.relu(a.float()) * a.float()).to(a.dtype), torch.relu(a.float()).square().to(a.dtype))


@pytest.mark.parametrize("mxfp8_input", [True, False])
@pytest.mark.parametrize("tokens", [1, 5])
def test_matches_naive_reference(tokens, mxfp8_input):
    problem = _problem(tokens)
    op = _OpEmulator()
    out = _run(*problem, 0, EXPERTS - 1, op, mxfp8_input)
    ref = _reference(*problem, 0, EXPERTS - 1, mxfp8_input)
    assert out.shape == (tokens, HIDDEN) and out.dtype == torch.bfloat16
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    call = op.calls[0]
    assert call["w1"] is call["w2"] and call["s1"] is call["s2"]  # aliased up projection: no extra memory
    assert call["table"].shape == (tokens * TOPK, 1)


def test_expert_parallel_partials_sum_to_full_result():
    problem = _problem(6, seed=1)
    half = EXPERTS // 2
    parts = [_run(*problem, lo, hi, _OpEmulator()) for lo, hi in ((0, half - 1), (half, EXPERTS - 1))]
    for (lo, hi), part in zip(((0, half - 1), (half, EXPERTS - 1)), parts):
        torch.testing.assert_close(part, _reference(*problem, lo, hi), rtol=2e-2, atol=2e-2)
    full = _reference(*problem, 0, EXPERTS - 1)
    torch.testing.assert_close(parts[0].float() + parts[1].float(), full.float(), rtol=3e-2, atol=3e-2)


def test_norm_is_per_route_not_on_the_sum():
    tokens, k = 2, 2
    routes = torch.tensor([[[1.0, 0.0], [0.0, 100.0]], [[3.0, 4.0], [3.0, 4.0]]], dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 1]])
    weights = torch.ones(tokens, k)
    scale = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    out = ergo.ergo_expert_rmsnorm_weighted_sum(routes, ids, weights, scale, 0, 0.0)
    r2 = 2**0.5
    expected = torch.tensor([[r2, 2 * r2], [2 * 2 * 3 / 3.5355, 2 * 2 * 4 / 3.5355]])
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2)


def test_routes_to_remote_experts_are_skipped():
    routes = torch.randn(3, 2, 8).to(torch.bfloat16)
    ids = torch.tensor([[4, 5], [6, 7], [5, 2]])
    weights = torch.ones(3, 2)
    out = ergo.ergo_expert_rmsnorm_weighted_sum(routes, ids, weights, torch.ones(2, 8), 4, EPS)
    y = routes.float()
    normed = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS)).to(torch.bfloat16).float()
    torch.testing.assert_close(out[0].float(), normed[0, 0] + normed[0, 1], rtol=1e-2, atol=1e-2)
    assert torch.count_nonzero(out[1]) == 0
    torch.testing.assert_close(out[2].float(), normed[2, 0], rtol=1e-2, atol=1e-2)


def test_remote_rows_with_inf_or_nan_do_not_leak():
    routes = torch.randn(2, 2, 8).to(torch.bfloat16)
    routes[0, 1] = float("inf")
    routes[1, 0] = float("nan")
    ids = torch.tensor([[4, 9], [0, 5]])
    out = ergo.ergo_expert_rmsnorm_weighted_sum(routes, ids, torch.ones(2, 2), torch.ones(2, 8), 4, EPS)
    y = routes.float()
    normed = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS)).to(torch.bfloat16).float()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0].float(), normed[0, 0], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out[1].float(), normed[1, 1], rtol=1e-2, atol=1e-2)


def test_route_rounded_to_routes_dtype_and_fp32_weights():
    g = torch.Generator().manual_seed(7)
    routes = torch.randn(4, 2, 32, generator=g).to(torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]])
    weights = 1.0 + torch.rand(4, 2, generator=g) * 2**-9  # not representable in bf16
    scale = torch.rand(2, 32, generator=g) + 0.5
    out = ergo.ergo_expert_rmsnorm_weighted_sum(routes, ids, weights, scale, 0, EPS, torch.float32)
    expected = torch.zeros(4, 32)
    for slot in range(2):
        y = routes[:, slot].float()
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS) * scale[ids[:, slot]]).to(torch.bfloat16)
        expected = expected + y.float() * weights[:, slot:slot + 1]
    assert torch.equal(out, expected)


def test_mxfp8_matches_upstream_rounding():
    g = torch.Generator().manual_seed(11)
    x = torch.randn(6, 128, generator=g) * torch.logspace(-30, 30, 6).unsqueeze(-1)
    x[0, :32] = 0.0
    x[1, 32:64] = 1e-40
    x[2, :4] = torch.tensor([448.0, -448.0, 449.0, 1e-3])
    for dtype in (torch.float32, torch.bfloat16):
        xd = x.to(dtype)
        out = ergo.mxfp8_quant_dequant(xd)
        assert out.dtype == dtype
        assert torch.equal(out, _upstream_mxfp8(xd))
    # one E8M0 scale per 32: a block at the e4m3 max keeps its exact e4m3 values, a 1 next to 2**20 underflows
    block = torch.tensor([448.0, 1.0, -0.5] + [0.0] * 29)
    torch.testing.assert_close(ergo.mxfp8_quant_dequant(block.unsqueeze(0))[0], block, rtol=0, atol=0)
    big = torch.tensor([2.0**20, 1.0] + [0.0] * 30)
    assert ergo.mxfp8_quant_dequant(big.unsqueeze(0))[0, 1] == 0.0


@pytest.mark.parametrize("mxfp8_input", [True, False])
def test_mxfp8_input_is_applied_before_the_op(mxfp8_input):
    x, ids, weights, up, up_s, down, down_s, norm_scale = _problem(3, seed=2)
    seen = []

    def op(rows, *args):
        seen.append(rows)
        return torch.zeros_like(rows)

    _run(x, ids, weights, up, up_s, down, down_s, norm_scale, 0, EXPERTS - 1, op, mxfp8_input)
    expected = _upstream_mxfp8(x) if mxfp8_input else x
    assert torch.equal(seen[0], expected.repeat_interleave(TOPK, dim=0))
    assert mxfp8_input != torch.equal(seen[0], x.repeat_interleave(TOPK, dim=0))


def test_rejects_inconsistent_expert_range():
    x, ids, weights, up, up_s, down, down_s, norm_scale = _problem(2)
    with pytest.raises(AssertionError):
        ergo.ergo_mxfp4_moe(x,
                            ids,
                            weights,
                            list(up[:4]),
                            list(down[:4]),
                            list(up_s[:4]),
                            list(down_s[:4]),
                            norm_scale[:4],
                            0,
                            4,
                            EPS,
                            op=_OpEmulator())
    with pytest.raises(AssertionError):
        ergo.ergo_mxfp4_moe(x,
                            ids,
                            weights,
                            list(up[:4]),
                            list(down[:4]),
                            list(up_s[:4]),
                            list(down_s[:4]),
                            norm_scale[:3],
                            0,
                            3,
                            EPS,
                            op=_OpEmulator())


DENSE_HIDDEN, DENSE_INTER, GLOBAL_EXPERTS, LOCAL_EXPERTS, EXPERTS_MIN, TOP_K, DENSE_EPS = 64, 64, 16, 6, 4, 4, 1e-12


def _dense_weights(seed):
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (LOCAL_EXPERTS, DENSE_INTER, DENSE_HIDDEN // 2), generator=g, dtype=torch.uint8)
    w13_scale = torch.randint(120,
                              127, (LOCAL_EXPERTS, DENSE_INTER, DENSE_HIDDEN // 32),
                              generator=g,
                              dtype=torch.uint8)
    w2 = torch.randint(0, 256, (LOCAL_EXPERTS, DENSE_HIDDEN, DENSE_INTER // 2), generator=g, dtype=torch.uint8)
    w2_scale = torch.randint(120, 127, (LOCAL_EXPERTS, DENSE_HIDDEN, DENSE_INTER // 32), generator=g, dtype=torch.uint8)
    norm_scale = 1.0 + 0.1 * torch.randn(LOCAL_EXPERTS, DENSE_HIDDEN, generator=g)
    return w13, w13_scale, w2, w2_scale, norm_scale


def _dense_naive(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, norm_scale):
    """One token and one selected expert at a time, in fp32."""
    out = torch.zeros(x.shape, dtype=torch.float32)
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            local = int(topk_ids[t, k]) - EXPERTS_MIN
            if not 0 <= local < LOCAL_EXPERTS:
                continue
            up = situ.dequant_mxfp4_reference(w13[local], w13_scale[local], torch.float32)
            down = situ.dequant_mxfp4_reference(w2[local], w2_scale[local], torch.float32)
            y = down @ torch.relu(up @ x[t].float()).square()
            y = y * torch.rsqrt(y.square().mean() + DENSE_EPS) * norm_scale[local]
            out[t] += topk_weights[t, k] * y
    return out


@pytest.mark.parametrize("expert_chunk,token_tile", [(4, 512), (1, 3), (6, 2)])
def test_routed_experts_match_the_naive_loop(expert_chunk, token_tile):
    g = torch.Generator().manual_seed(1)
    w13, w13_scale, w2, w2_scale, norm_scale = _dense_weights(0)
    x = torch.randn(7, DENSE_HIDDEN, generator=g)
    topk_ids = torch.stack([torch.randperm(GLOBAL_EXPERTS, generator=g)[:TOP_K] for _ in range(7)])
    topk_weights = torch.rand(7, TOP_K, generator=g)
    got = ergo.ergo_routed_experts(x,
                                   topk_ids,
                                   topk_weights,
                                   w13,
                                   w13_scale,
                                   w2,
                                   w2_scale,
                                   norm_scale,
                                   EXPERTS_MIN,
                                   DENSE_EPS,
                                   expert_chunk=expert_chunk,
                                   token_tile=token_tile)
    want = _dense_naive(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, norm_scale)
    assert want.abs().sum() > 0
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_tokens_without_a_local_expert_get_zero():
    w13, w13_scale, w2, w2_scale, norm_scale = _dense_weights(0)
    x = torch.randn(3, DENSE_HIDDEN)
    topk_ids = torch.tensor([[0, 1, 2, 3]] * 3)  # all owned by other ranks
    got = ergo.ergo_routed_experts(x, topk_ids, torch.ones(3, TOP_K), w13, w13_scale, w2, w2_scale, norm_scale,
                                   EXPERTS_MIN, DENSE_EPS)
    assert torch.count_nonzero(got) == 0


def test_bf16_stays_close_to_fp32():
    g = torch.Generator().manual_seed(2)
    w13, w13_scale, w2, w2_scale, norm_scale = _dense_weights(3)
    x = torch.randn(5, DENSE_HIDDEN, generator=g)
    topk_ids = torch.randint(EXPERTS_MIN, EXPERTS_MIN + LOCAL_EXPERTS, (5, TOP_K), generator=g)
    topk_weights = torch.rand(5, TOP_K, generator=g)
    args = (topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, norm_scale, EXPERTS_MIN, DENSE_EPS)
    full = ergo.ergo_routed_experts(x, *args)
    half = ergo.ergo_routed_experts(x.bfloat16(), *args)
    assert half.dtype == torch.bfloat16
    torch.testing.assert_close(half.float(), full, rtol=0.1, atol=0.1 * full.abs().max().item())


def test_route_matches_the_documented_recipe():
    g = torch.Generator().manual_seed(4)
    logits = torch.randn(6, GLOBAL_EXPERTS, generator=g)
    bias = torch.randn(GLOBAL_EXPERTS, generator=g)
    weights, ids = ergo.ergo_route(logits, bias, TOP_K, 2.5)
    scores = logits.sigmoid()
    for t in range(6):
        want_ids = torch.topk(scores[t] + bias, TOP_K)[1]
        assert set(ids[t].tolist()) == set(want_ids.tolist())
        picked = scores[t][ids[t]]
        torch.testing.assert_close(weights[t], picked / picked.sum() * 2.5)
    assert weights.dtype == torch.float32


@pytest.mark.parametrize("lo,hi", [(0, EXPERTS - 1), (2, 5)])
@pytest.mark.parametrize("mxfp8_input", [True, False])
def test_fused_path_matches_dense_path(lo, hi, mxfp8_input):
    x, ids, weights, up, up_s, down, down_s, norm_scale = _problem(6, seed=5)
    fused = _run(x, ids, weights, up, up_s, down, down_s, norm_scale, lo, hi, _OpEmulator(), mxfp8_input)
    sl = slice(lo, hi + 1)
    dense = ergo.ergo_routed_experts(x,
                                     ids,
                                     weights,
                                     up[sl],
                                     up_s[sl],
                                     down[sl],
                                     down_s[sl],
                                     norm_scale[sl],
                                     lo,
                                     EPS,
                                     emulate_mxfp8=mxfp8_input)
    assert fused.dtype == dense.dtype == torch.bfloat16
    assert dense.abs().sum() > 0
    torch.testing.assert_close(fused.float(), dense.float(), rtol=5e-2, atol=5e-2 * dense.abs().max().item())


def test_chunk_size_follows_the_token_boundaries():
    assert ergo.ergo_moe_chunk_size(100, [], []) == 0
    chunks, bounds = [32, 512], [64, 1000000]
    assert [ergo.ergo_moe_chunk_size(r, chunks, bounds) for r in (1, 64, 65, 5000)] == [32, 32, 512, 512]
    assert ergo.ergo_moe_chunk_size(10**7, chunks, bounds) == 512


@pytest.mark.parametrize("short", ["down", "up_scale", "down_scale"])
def test_every_per_expert_list_must_match_the_expert_range(short):
    x, ids, weights, up, up_s, down, down_s, norm_scale = _problem(4, seed=7)
    lists = dict(up=list(up), down=list(down), up_scale=list(up_s), down_scale=list(down_s))
    lists[short] = lists[short][:-1]
    with pytest.raises(AssertionError):
        ergo.ergo_mxfp4_moe(x,
                            ids,
                            weights,
                            lists["up"],
                            lists["down"],
                            lists["up_scale"],
                            lists["down_scale"],
                            norm_scale,
                            0,
                            EXPERTS - 1,
                            EPS,
                            op=_OpEmulator())


def test_mxfp8_quant_dequant_needs_whole_blocks():
    with pytest.raises(AssertionError):
        ergo.mxfp8_quant_dequant(torch.zeros(2, ergo.MXFP8_BLOCK + 1))


def test_expert_views_follow_a_device_move_after_loading():
    _, _, _, up, up_s, down, down_s, norm_scale = _problem(1)
    layer = torch.nn.Module()
    for name, t in (("w13_weight", up), ("w13_weight_scale", up_s), ("w2_weight", down), ("w2_weight_scale", down_s)):
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
    layer.register_parameter("expert_output_norm_scale", torch.nn.Parameter(norm_scale, requires_grad=False))
    views = ergo.ergo_expert_views(layer)
    assert ergo.ergo_expert_views(layer) is views
    assert views[0][3].data_ptr() == layer.w13_weight.data[3].data_ptr()
    layer.to("meta")
    moved = ergo.ergo_expert_views(layer)
    assert moved is not views
    assert all(v.device.type == "meta" for v in moved[0] + moved[1] + moved[2] + moved[3])
    assert moved[4].device.type == "meta"
