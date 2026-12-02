# SPDX-License-Identifier: Apache-2.0
"""Ergo routed experts on HPU with the native MXFP4 MoE op (pure PyTorch at import time, no vLLM / Habana imports).

Ergo experts are non-gated ReLU^2 MLPs (``down(relu(up(x)) ** 2)``) whose outputs go through a per-expert RMSNorm
before the weighted top-k sum::

    out[t] = sum_k w[t, k] * rmsnorm(expert_{id[t, k]}(x[t])) * norm_scale[id[t, k]]

The MXFP4 op has no non-gated mode and returns only the reduced sum, so:

* the non-fused ``mixture_of_experts.mxfp4`` op is called with ``w1 = w2 = up`` (the same tensors, no extra memory)
  and ``activation="relu"``: ``relu(a) * a == relu(a) ** 2``;
* every (token, slot) route becomes its own top-1 row (``x`` repeated K times, routing weight 1), so the op output
  holds the unreduced expert output of each route; the norm and the weighted sum run afterwards.
"""

from __future__ import annotations

from typing import Callable
from collections.abc import Sequence

import torch

_COMPILED: dict[str, Callable] = {}


def _mxfp4_moe_fwd(hidden_states, expert_routing_table, router_weights, w1_list, w2_list, w3_list, d_scale_w1,
                   d_scale_w2, d_scale_w3, block_size, activation, experts_min, experts_max, chunk_size, total_experts):
    return torch.ops.hpu.mixture_of_experts.mxfp4(
        hidden_states,
        expert_routing_table,
        router_weights,
        w1_list,
        w2_list,
        w3_list,
        d_scale_w1,
        d_scale_w2,
        d_scale_w3,
        block_size=block_size,
        permuted_weights=True,
        activation=activation,
        experts_min=experts_min,
        experts_max=experts_max,
        is_fp4=True,
        chunk_size=chunk_size,
        total_experts=total_experts,
    )


def _default_op() -> Callable:
    # The MXFP4 ops run only in graph mode: traced directly inside a compiled region, wrapped otherwise.
    if torch.compiler.is_compiling():
        return _mxfp4_moe_fwd
    if "mxfp4" not in _COMPILED:
        _COMPILED["mxfp4"] = torch.compile(_mxfp4_moe_fwd, backend="hpu_backend")
    return _COMPILED["mxfp4"]


def ergo_expert_rmsnorm_weighted_sum(routes: torch.Tensor,
                                     topk_ids: torch.Tensor,
                                     topk_weights: torch.Tensor,
                                     norm_scale: torch.Tensor,
                                     experts_min: int,
                                     eps: float,
                                     out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """routes [T, K, H] (expert output of each route) -> [T, H] partial sum over the routes to local experts.

    ``norm_scale`` [E_local, H] belongs to experts ``experts_min .. experts_min + E_local - 1``; routes to other
    experts are skipped. The normalized route is rounded to ``routes.dtype`` before the fp32 weighted sum.
    """
    tokens, k, hidden = routes.shape
    num_local = norm_scale.shape[0]
    local = topk_ids.long() - experts_min
    in_range = (local >= 0) & (local < num_local)
    safe = torch.where(in_range, local, torch.zeros_like(local))
    weights = torch.where(in_range, topk_weights.float(), torch.zeros_like(topk_weights, dtype=torch.float32))
    scale = norm_scale.float()
    acc = torch.zeros(tokens, hidden, dtype=torch.float32, device=routes.device)
    for slot in range(k):
        y = routes[:, slot].float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
        y = (y * scale.index_select(0, safe[:, slot])).to(routes.dtype)
        acc = acc + y.float() * weights[:, slot:slot + 1]
    return acc.to(out_dtype or routes.dtype)


def ergo_mxfp4_moe(x: torch.Tensor,
                   topk_ids: torch.Tensor,
                   topk_weights: torch.Tensor,
                   up_list: Sequence[torch.Tensor],
                   down_list: Sequence[torch.Tensor],
                   up_scale_list: Sequence[torch.Tensor],
                   down_scale_list: Sequence[torch.Tensor],
                   norm_scale: torch.Tensor,
                   experts_min: int,
                   experts_max: int,
                   eps: float,
                   block_size: int = 32,
                   chunk_size: int = 0,
                   total_experts: int = 0,
                   op: Callable | None = None) -> torch.Tensor:
    """Per-rank partial Ergo routed-expert output [T, H] (before the cross-rank reduction).

    x [T, H]; topk_ids / topk_weights [T, K] with GLOBAL expert ids (weights already include the routed scaling
    factor); per local expert: ``up_list[e]`` packed uint8 [I, H / 2], ``down_list[e]`` [H, I / 2] and their E8M0
    scales [I, H / 32], [H, I / 32]; ``norm_scale`` [E_local, H]. ``experts_min`` / ``experts_max`` are the global
    ids of the first / last local expert. ``op`` defaults to ``torch.ops.hpu.mixture_of_experts.mxfp4``.
    """
    tokens, hidden = x.shape
    k = topk_ids.shape[-1]
    rows = x.unsqueeze(1).expand(tokens, k, hidden).reshape(tokens * k, hidden)
    routing = topk_ids.reshape(tokens * k, 1).to(torch.int32)
    ones = torch.ones(tokens * k, 1, dtype=x.dtype, device=x.device)
    up_list, down_list = tuple(up_list), tuple(down_list)
    up_scale_list, down_scale_list = tuple(up_scale_list), tuple(down_scale_list)
    fwd = op if op is not None else _default_op()
    routes = fwd(rows, routing, ones, up_list, up_list, down_list, up_scale_list, up_scale_list, down_scale_list,
                 block_size, "relu", experts_min, experts_max, chunk_size, total_experts)
    return ergo_expert_rmsnorm_weighted_sum(routes.view(tokens, k, hidden), topk_ids, topk_weights, norm_scale,
                                            experts_min, eps, x.dtype)


def ergo_moe_reference(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, up: torch.Tensor,
                       down: torch.Tensor, norm_scale: torch.Tensor, experts_min: int, eps: float) -> torch.Tensor:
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
