# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the VLLM_HPU_MOE_TOTAL_EXPERTS hint.

total_experts is sent to the fused-MoE op independently of VLLM_MOE_CHUNK. Only
the graph compiler's first-unused-chunk (null-tail) heuristic reads it, so op
outputs are bit-identical with and without it: each test here drives the real
op forward on CPU with a recording kernel stand-in and verifies the output does
not change when the hint is added.
"""

import importlib.util
import pathlib
import sys
import types
from unittest.mock import MagicMock

import torch

import vllm_gaudi.envs as envs

_OPS_PATH = pathlib.Path(__file__).resolve().parents[3] / "vllm_gaudi" / "extension" / "ops.py"
_STACKED_PATH = pathlib.Path(__file__).resolve().parents[3] / "vllm_gaudi" / "ops" / "fp8_stacked_moe.py"
_STUBBED_MODULES = (
    "habana_frameworks",
    "habana_frameworks.torch",
    "habana_frameworks.torch.core",
    "habana_frameworks.torch.utils",
    "habana_frameworks.torch.utils.experimental",
    "vllm",
    "vllm.model_executor",
    "vllm.model_executor.layers",
    "vllm.model_executor.layers.quantization",
    "vllm.model_executor.layers.quantization.utils",
    "vllm.model_executor.layers.quantization.base_config",
    "vllm.model_executor.layers.fused_moe",
    "vllm.model_executor.layers.fused_moe.activation",
    "vllm_gaudi.extension.runtime",
    "vllm_gaudi.extension.utils",
    "vllm_gaudi.extension.scales",
)
# Maverick-like: 16 local experts out of 128 globally, decode-sized batch.
GLOBAL_EXPERTS, LOCAL_EXPERTS, TOKENS, TOP_K = 128, 16, 8, 1
HIDDEN = 64


def _import_ops(module_name, monkeypatch):
    for name in _STUBBED_MODULES:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    sys.modules["vllm_gaudi.extension.runtime"].get_config = lambda: types.SimpleNamespace(moe_chunk=[],
                                                                                           moe_token_boundary=[])
    sys.modules["vllm.model_executor.layers.fused_moe.activation"].MoEActivation = type("MoEActivation", (), {})
    spec = importlib.util.spec_from_file_location(module_name, _OPS_PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _record_moe_calls(monkeypatch, calls):

    def fake_moe(*args, **kwargs):
        calls.append(kwargs)
        weights = tuple(kwargs["w12"]) + tuple(kwargs["w3"])
        acc = sum(w.float().abs().sum() for w in weights)
        # depends only on the data arguments: independent of the hint kwargs
        return kwargs["hidden_states"] * acc + kwargs["router_weights"]

    return fake_moe


def test_env_default_off_and_parses(monkeypatch):
    assert envs.environment_variables["VLLM_HPU_MOE_TOTAL_EXPERTS"]() is False
    monkeypatch.setenv("VLLM_HPU_MOE_TOTAL_EXPERTS", "1")
    assert envs.environment_variables["VLLM_HPU_MOE_TOTAL_EXPERTS"]() is True
    monkeypatch.setenv("VLLM_HPU_MOE_TOTAL_EXPERTS", "true")
    assert envs.environment_variables["VLLM_HPU_MOE_TOTAL_EXPERTS"]() is True


def _make_bf16_op(ops, monkeypatch):
    calls = []
    fake = types.ModuleType("hpu")
    fake.mixture_of_experts = _record_moe_calls(monkeypatch, calls)
    monkeypatch.setattr(torch.ops, "hpu", fake)

    op = ops.VllmMixtureOfExpertsOp(GLOBAL_EXPERTS, LOCAL_EXPERTS, 0, LOCAL_EXPERTS - 1)
    for w13, w2 in zip(op.w13_list, op.w2_list):
        w13.set_weight(torch.randn(2 * HIDDEN, HIDDEN))
        w2.set_weight(torch.randn(HIDDEN, HIDDEN))
    op._cache_weight_lists()
    return op, calls


def test_extra_kwargs_hint_independent_of_chunk(monkeypatch):
    ops = _import_ops("moe_hint_ops_extra", monkeypatch)
    op, _ = _make_bf16_op(ops, monkeypatch)
    # The base op snapshots the chunk lists at construction; set them directly.
    op.chunk_size_list = []
    op.token_boundary_list = []
    monkeypatch.setattr(envs, "VLLM_HPU_MOE_TOTAL_EXPERTS", False)
    assert op._get_extra_kwargs(TOKENS) == {}
    monkeypatch.setattr(envs, "VLLM_HPU_MOE_TOTAL_EXPERTS", True)
    assert op._get_extra_kwargs(TOKENS) == {"total_experts": GLOBAL_EXPERTS}

    # With chunk tuning the hint rides along exactly as before.
    op.chunk_size_list = [32]
    op.token_boundary_list = [1024]
    monkeypatch.setattr(envs, "VLLM_HPU_MOE_TOTAL_EXPERTS", False)
    assert op._get_extra_kwargs(TOKENS) == {"chunk_size": 32, "total_experts": GLOBAL_EXPERTS}


def test_bf16_op_output_independent_of_hint(monkeypatch):
    ops = _import_ops("moe_hint_ops_bf16", monkeypatch)
    op, calls = _make_bf16_op(ops, monkeypatch)
    x = torch.randn(TOKENS, HIDDEN)
    ids = torch.zeros(TOKENS, TOP_K, dtype=torch.int64)
    weights = torch.ones(TOKENS, TOP_K)

    monkeypatch.setattr(envs, "VLLM_HPU_MOE_TOTAL_EXPERTS", False)
    out_off = op(x, ids, weights)
    assert "total_experts" not in calls[0]

    monkeypatch.setattr(envs, "VLLM_HPU_MOE_TOTAL_EXPERTS", True)
    calls.clear()
    out_on = op(x, ids, weights)
    assert calls[0]["total_experts"] == GLOBAL_EXPERTS
    assert torch.equal(out_off, out_on)


def test_stacked_fp8_op_hint_and_output(monkeypatch):
    for name in _STUBBED_MODULES:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    spec = importlib.util.spec_from_file_location("moe_hint_stacked", _STACKED_PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    class _FakeOrigOp:
        __name__ = "PatchedVllmMixtureOfExpertsOp"
        experts_used = LOCAL_EXPERTS
        global_num_experts = GLOBAL_EXPERTS
        experts_min = 0
        experts_max = LOCAL_EXPERTS - 1

        def __init__(self):
            self.w13_list = [
                types.SimpleNamespace(weight=torch.nn.Parameter(torch.randn(HIDDEN, HIDDEN), requires_grad=False),
                                      scale_weight=torch.ones(HIDDEN)) for _ in range(LOCAL_EXPERTS)
            ]
            self.w2_list = [
                types.SimpleNamespace(weight=torch.nn.Parameter(torch.randn(HIDDEN, HIDDEN), requires_grad=False),
                                      scale_weight=torch.ones(HIDDEN)) for _ in range(LOCAL_EXPERTS)
            ]
            self.scale_input = torch.ones(1)
            self.scale_intermediate = [torch.ones(1)] * LOCAL_EXPERTS

    calls = []
    orig = _FakeOrigOp()
    orig.quant_input = lambda x: x * 2
    orig.dynamic_moe_op = _record_moe_calls(monkeypatch, calls)

    stacked = module.StackedFp8MoE(orig)
    x = torch.randn(TOKENS, HIDDEN)
    ids = torch.zeros(TOKENS, TOP_K, dtype=torch.int64)
    weights = torch.ones(TOKENS, TOP_K)

    monkeypatch.setattr(envs, "VLLM_HPU_MOE_TOTAL_EXPERTS", False)
    out_off = stacked(x, ids, weights)
    assert "total_experts" not in calls[0]

    monkeypatch.setattr(envs, "VLLM_HPU_MOE_TOTAL_EXPERTS", True)
    calls.clear()
    out_on = stacked(x, ids, weights)
    assert calls[0]["total_experts"] == GLOBAL_EXPERTS
    assert torch.equal(out_off, out_on)
