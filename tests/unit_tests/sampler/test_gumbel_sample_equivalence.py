# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# CPU-only equivalence test for gumbel_sample in the vendored
# topk_topp_sampler: with per-request generators of identical seeds,
# sampling the logits must pick the same token as sampling the fp32
# softmax.  The module is loaded from its file so this test does not
# import habana_frameworks.

import importlib.util
import sys
from pathlib import Path

import torch

_SEED = 1234


def _load_module():
    name = "vllm_gaudi.v1._vendored.sample.ops.topk_topp_sampler"
    if name in sys.modules:
        return sys.modules[name]
    repo = Path(__file__).resolve().parents[3]
    path = repo / "vllm_gaudi/v1/_vendored/sample/ops/topk_topp_sampler.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _per_request_gens(batch: int) -> dict[int, torch.Generator]:
    return {i: torch.Generator(device="cpu").manual_seed(1000 + i) for i in range(batch)}


def _make_logits(dtype: torch.dtype, batch: int = 8, vocab: int = 1024):
    logits = torch.randn(batch, vocab, generator=torch.Generator(device="cpu").manual_seed(_SEED), dtype=dtype)
    # -inf tokens as top-k masking produces
    logits[0, :37] = float("-inf")
    logits[2, 800:] = float("-inf")
    logits[5, :-200] = float("-inf")
    return logits


def test_gumbel_sample_matches_softmax_random_sample():
    m = _load_module()
    batch, vocab = 8, 1024
    assert batch >= 4 and vocab >= 1000
    for dtype in (torch.float32, torch.bfloat16):
        logits = _make_logits(dtype, batch, vocab)

        # per-request seeds; a fresh generator of the same seed per call
        # (generators are stateful, so the two calls must not share one)
        got = m.gumbel_sample(logits.clone(), _per_request_gens(batch))
        want = m.random_sample(logits.softmax(dim=-1, dtype=torch.float32), _per_request_gens(batch))
        assert torch.equal(got, want), f"dtype={dtype}"

        # global default seed; reset before each call
        torch.manual_seed(2000)
        got = m.gumbel_sample(logits.clone(), {})
        torch.manual_seed(2000)
        want = m.random_sample(logits.softmax(dim=-1, dtype=torch.float32), {})
        assert torch.equal(got, want), f"dtype={dtype}"
