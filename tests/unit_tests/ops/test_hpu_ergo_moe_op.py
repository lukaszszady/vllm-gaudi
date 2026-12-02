# SPDX-License-Identifier: Apache-2.0
"""ergo_mxfp4_moe on the real torch.ops.hpu.mixture_of_experts.mxfp4 against a dequantized reference (HPU only)."""

import importlib.util
import pathlib
import sys

import pytest
import torch

pytest.importorskip("habana_frameworks.torch")

_OPS = pathlib.Path(__file__).resolve().parents[3] / "vllm_gaudi" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_hpu_under_test", _OPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ergo = _load("hpu_ergo_moe")
situ = _load("hpu_situ_moe")

HIDDEN, INTER, EXPERTS, TOPK, EPS = 256, 512, 8, 2, 1e-6


def _problem(tokens, seed=0, hidden=HIDDEN, inter=INTER):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=g).to(torch.bfloat16)
    up = torch.randint(0, 256, (EXPERTS, inter, hidden // 2), dtype=torch.uint8, generator=g)
    up_s = (torch.randint(-5, -2, (EXPERTS, inter, hidden // 32), generator=g) + 127).to(torch.uint8)
    down = torch.randint(0, 256, (EXPERTS, hidden, inter // 2), dtype=torch.uint8, generator=g)
    down_s = (torch.randint(-5, -2, (EXPERTS, hidden, inter // 32), generator=g) + 127).to(torch.uint8)
    norm_scale = torch.rand(EXPERTS, hidden, generator=g) + 0.5
    ids = torch.stack([torch.randperm(EXPERTS, generator=g)[:TOPK] for _ in range(tokens)])
    weights = torch.rand(tokens, TOPK, generator=g) * 2.5
    return x, ids, weights, up, up_s, down, down_s, norm_scale


def _reference(x, ids, weights, up, up_s, down, down_s, norm_scale, lo, hi, mxfp8_intermediate=False):
    x = ergo.mxfp8_quant_dequant(x)
    out = torch.zeros(x.shape, dtype=torch.float32)
    for t in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            e = int(ids[t, slot])
            if not lo <= e <= hi:
                continue
            h = (x[t] @ situ.dequant_mxfp4(up[e], up_s[e]).t()).float()
            h = torch.relu(h).square().to(x.dtype)
            h = ergo.mxfp8_quant_dequant(h) if mxfp8_intermediate else h
            y = (h @ situ.dequant_mxfp4(down[e], down_s[e]).t()).float()
            y = y * torch.rsqrt(y.square().mean() + EPS) * norm_scale[e].float()
            out[t] += y.to(x.dtype).float() * weights[t, slot].float()
    return out.to(x.dtype)


def _run_hpu(x, ids, weights, up, up_s, down, down_s, norm_scale, lo, hi, mxfp8_intermediate=False):
    sl = slice(lo, hi + 1)

    def per_expert(t):
        return list(t[sl].to("hpu").unbind(0))

    out = ergo.ergo_mxfp4_moe(x.to("hpu"),
                              ids.to("hpu"),
                              weights.to("hpu"),
                              per_expert(up),
                              per_expert(down),
                              per_expert(up_s),
                              per_expert(down_s),
                              norm_scale[sl].to("hpu"),
                              lo,
                              hi,
                              EPS,
                              mxfp8_intermediate=mxfp8_intermediate)
    return out.cpu()


@pytest.mark.parametrize("lo, hi", [(0, EXPERTS - 1), (2, 5)])
def test_matches_reference(lo, hi):
    problem = _problem(16)
    out = _run_hpu(*problem, lo, hi)
    ref = _reference(*problem, lo, hi)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), ref.float(), rtol=5e-2, atol=5e-2)


def test_tokens_without_local_routes_are_zero():
    x, ids, weights, up, up_s, down, down_s, norm_scale = _problem(8, seed=1)
    ids[::2] = torch.tensor([0, 1])
    ids[1::2] = torch.tensor([6, 7])
    out = _run_hpu(x, ids, weights, up, up_s, down, down_s, norm_scale, 4, 7)
    assert torch.count_nonzero(out[::2]) == 0
    assert torch.count_nonzero(out[1::2]) > 0


@pytest.mark.parametrize("lo, hi", [(0, EXPERTS - 1), (2, 5)])
def test_mxfp8_intermediate_matches_reference(lo, hi):
    problem = _problem(16, seed=2, hidden=INTER, inter=HIDDEN)
    out = _run_hpu(*problem, lo, hi, mxfp8_intermediate=True)
    ref = _reference(*problem, lo, hi, mxfp8_intermediate=True)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), ref.float(), rtol=5e-2, atol=5e-2)
