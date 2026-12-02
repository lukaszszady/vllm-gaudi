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

Experts are placed linearly: a rank owns the contiguous global ids ``experts_min .. experts_max`` (no expert map,
no EPLB).

``ergo_routed_experts`` is the dense reference: the packed weights of a chunk of local experts are dequantized to bf16
and every local expert runs on every token with static shapes.
"""

from __future__ import annotations

from typing import Callable
from collections.abc import Sequence

import torch

from vllm_gaudi.ops.hpu_situ_moe import dequant_mxfp4

_COMPILED: dict[str, Callable] = {}

MXFP8_BLOCK = 32
MXFP8_MAX = 448.0


def ergo_route(router_logits: torch.Tensor, bias: torch.Tensor, top_k: int,
               routed_scaling_factor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid scores, top-k on the biased scores, weights renormalized and scaled. Returns (weights fp32, ids)."""
    scores = router_logits.float().sigmoid()
    topk_ids = torch.topk(scores + bias, k=top_k, dim=-1)[1]
    topk_weights = scores.gather(1, topk_ids)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights * routed_scaling_factor, topk_ids


def ergo_moe_chunk_size(rows: int, chunk_sizes: Sequence[int], token_boundaries: Sequence[int]) -> int:
    """VLLM_MOE_CHUNK entry for ``rows`` routed rows (0: op default), selected like the other MXFP4 MoE paths."""
    if not chunk_sizes:
        return 0
    for chunk, boundary in zip(chunk_sizes, token_boundaries):
        if rows <= boundary:
            return chunk
    return chunk_sizes[-1]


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


def ergo_expert_views(layer) -> tuple:
    """Per-expert views of the routed-expert weights, rebuilt when ``model.to(device)`` moved them after loading."""
    device = layer.w13_weight.device
    cached = layer.__dict__.get("_ergo_views")
    if cached is None or cached[0] != device:
        views = (
            tuple(layer.w13_weight.data.unbind(0)),
            tuple(layer.w2_weight.data.unbind(0)),
            tuple(layer.w13_weight_scale.data.unbind(0)),
            tuple(layer.w2_weight_scale.data.unbind(0)),
            layer.expert_output_norm_scale.data,
        )
        cached = layer.__dict__["_ergo_views"] = (device, views)
    return cached[1]


def mxfp8_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to MXFP8 values (E4M3 elements, one E8M0 scale per 32 along the last dim), in ``x.dtype``.

    Same rounding as vLLM's ``kMxfp8Dynamic`` quantization: biased exponent ``ceil(log2(amax / 448)) + 127``
    clamped to [0, 254], elements scaled by the reciprocal power of two.
    """
    assert x.shape[-1] % MXFP8_BLOCK == 0
    shape = x.shape
    blocks = x.float().reshape(*shape[:-1], shape[-1] // MXFP8_BLOCK, MXFP8_BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    exponent = torch.ceil(torch.log2(amax / MXFP8_MAX)).clamp(-127.0, 127.0)
    values = (blocks * torch.exp2(-exponent)).to(torch.float8_e4m3fn).float() * torch.exp2(exponent)
    return values.reshape(shape).to(x.dtype)


def ergo_expert_rmsnorm_weighted_sum(routes: torch.Tensor,
                                     topk_ids: torch.Tensor,
                                     topk_weights: torch.Tensor,
                                     norm_scale: torch.Tensor,
                                     experts_min: int,
                                     eps: float,
                                     out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """routes [T, K, H] (expert output of each route) -> [T, H] partial sum over the routes to local experts.

    ``norm_scale`` [E_local, H] belongs to experts ``experts_min .. experts_min + E_local - 1``; routes to other
    experts are zeroed row-wise. The normalized route is rounded to ``routes.dtype`` before the fp32 weighted sum.
    """
    tokens, k, hidden = routes.shape
    num_local = norm_scale.shape[0]
    local = topk_ids.long() - experts_min
    in_range = (local >= 0) & (local < num_local)
    safe = torch.where(in_range, local, torch.zeros_like(local))
    weights = topk_weights.float()
    scale = norm_scale.float()
    acc = torch.zeros(tokens, hidden, dtype=torch.float32, device=routes.device)
    for slot in range(k):
        y = routes[:, slot].float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
        y = (y * scale.index_select(0, safe[:, slot])).to(routes.dtype)
        y = torch.where(in_range[:, slot:slot + 1], y, torch.zeros_like(y))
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
                   mxfp8_input: bool = True,
                   op: Callable | None = None) -> torch.Tensor:
    """Per-rank partial Ergo routed-expert output [T, H] (before the cross-rank reduction).

    x [T, H]; topk_ids [T, K] GLOBAL expert ids; topk_weights [T, K] fp32, already scaled by
    ``routed_scaling_factor``; per local expert: ``up_list[e]`` packed uint8 [I, H / 2], ``down_list[e]``
    [H, I / 2] and their E8M0 scales [I, H / 32], [H, I / 32]; ``norm_scale`` [E_local, H]. ``experts_min`` /
    ``experts_max`` are the global ids of the first / last local expert. ``mxfp8_input`` rounds ``x`` to MXFP8
    (``kMxfp8Dynamic`` QAT); the relu^2 output inside the op is not rounded. ``op`` defaults to
    ``torch.ops.hpu.mixture_of_experts.mxfp4``.
    """
    local_experts = experts_max - experts_min + 1
    assert local_experts == len(up_list) == len(down_list) == len(up_scale_list) == len(down_scale_list) \
        == norm_scale.shape[0]
    tokens, hidden = x.shape
    k = topk_ids.shape[-1]
    if mxfp8_input:
        x = mxfp8_quant_dequant(x)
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


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x.float()).square().to(x.dtype)


def ergo_routed_experts(x: torch.Tensor,
                        topk_ids: torch.Tensor,
                        topk_weights: torch.Tensor,
                        w13: torch.Tensor,
                        w13_scale: torch.Tensor,
                        w2: torch.Tensor,
                        w2_scale: torch.Tensor,
                        norm_scale: torch.Tensor,
                        experts_min: int,
                        eps: float,
                        emulate_mxfp8: bool = False,
                        expert_chunk: int = 4,
                        token_tile: int = 512) -> torch.Tensor:
    """Per-rank partial routed output ``sum_k w[t,k] * bf16(rms_norm(expert_k(x[t])) * norm_scale)`` over the
    experts owned by this rank (before the cross-rank reduction).

    x [T, H]; topk_ids / topk_weights [T, K] with GLOBAL expert ids; this rank owns the experts
    ``experts_min .. experts_min + E - 1`` whose packed MXFP4 weights are w13 [E, I, H/2], w2 [E, H, I/2] with
    E8M0 scales, and ``norm_scale`` [E, H] fp32. Every local expert is computed for every token (static shapes) and
    its contribution is masked by the routing weight, which is 0 for tokens that did not select it.
    """
    num_local = w13.shape[0]
    local_ids = topk_ids.long() - experts_min
    # dense routing weights of the local experts [T, E]
    onehot = local_ids.unsqueeze(-1) == torch.arange(num_local, device=x.device)
    route = (onehot * topk_weights.float().unsqueeze(-1)).sum(dim=1)

    if emulate_mxfp8:
        x = mxfp8_quant_dequant(x)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for first in range(0, num_local, expert_chunk):
        sel = slice(first, min(first + expert_chunk, num_local))
        w13_c = dequant_mxfp4(w13[sel], w13_scale[sel], x.dtype)
        w2_c = dequant_mxfp4(w2[sel], w2_scale[sel], x.dtype)
        scale_c = norm_scale[sel].unsqueeze(1)
        for start in range(0, x.shape[0], token_tile):
            tile = slice(start, start + token_tile)
            h = _relu2(torch.einsum("th,eih->eti", x[tile], w13_c))
            if emulate_mxfp8:
                h = mxfp8_quant_dequant(h)
            y = torch.einsum("eti,ehi->eth", h, w2_c).float()
            y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * scale_c).to(x.dtype)
            out[tile] += torch.einsum("te,eth->th", route[tile, sel], y.float())
    return out.to(x.dtype)
