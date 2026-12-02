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


def _run(x, ids, weights, up, up_s, down, down_s, norm_scale, lo, hi, op):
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
                               op=op)


def _reference(x, ids, weights, up, up_s, down, down_s, norm_scale, lo, hi):
    sl = slice(lo, hi + 1)
    return ergo.ergo_moe_reference(x, ids, weights, situ.dequant_mxfp4(up[sl], up_s[sl]),
                                   situ.dequant_mxfp4(down[sl], down_s[sl]), norm_scale[sl], lo, EPS)


def test_relu_times_input_is_relu_squared_in_bf16():
    a = (torch.randn(4096, generator=torch.Generator().manual_seed(3)) * 30).to(torch.bfloat16)
    assert torch.equal(torch.relu(a) * a, torch.relu(a).square())
    assert torch.equal((torch.relu(a.float()) * a.float()).to(a.dtype), torch.relu(a.float()).square().to(a.dtype))


@pytest.mark.parametrize("tokens", [1, 5])
def test_matches_naive_reference(tokens):
    problem = _problem(tokens)
    op = _OpEmulator()
    out = _run(*problem, 0, EXPERTS - 1, op)
    ref = _reference(*problem, 0, EXPERTS - 1)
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
