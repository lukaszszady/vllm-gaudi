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
"""

from __future__ import annotations

from typing import Callable
from collections.abc import Sequence

import torch

_COMPILED: dict[str, Callable] = {}
_SELECTORS: dict[tuple, tuple[torch.Tensor, ...]] = {}

MXFP8_BLOCK = 32
MXFP8_MAX = 448.0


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


def mxfp8_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to MXFP8 values (E4M3 elements, one E8M0 scale per 32 along the last dim), in ``x.dtype``.

    Same rounding as vLLM's ``kMxfp8Dynamic`` quantization: biased exponent ``ceil(log2(amax / 448)) + 127``
    clamped to [0, 254], elements scaled by the reciprocal power of two.
    """
    shape = x.shape
    blocks = x.float().reshape(*shape[:-1], shape[-1] // MXFP8_BLOCK, MXFP8_BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    exponent = torch.ceil(torch.log2(amax / MXFP8_MAX)).clamp(-127.0, 127.0)
    values = (blocks * torch.exp2(-exponent)).to(torch.float8_e4m3fn).float() * torch.exp2(exponent)
    return values.reshape(shape).to(x.dtype)


def _mxfp4_selector(rows: int, cols: int, num_set: int, col: torch.Tensor,
                    device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed MXFP4 [rows, cols / 2] with 1.0 at (r, col[r]) for r < num_set and 0 elsewhere, unit E8M0 scales."""
    packed = torch.zeros(rows, cols // 2, dtype=torch.uint8)
    r = torch.arange(num_set)
    packed[r, col // 2] = (2 << (4 * (col % 2))).to(torch.uint8)  # E2M1 code of 1.0, low nibble = even column
    scales = torch.full((rows, cols // MXFP8_BLOCK), 127, dtype=torch.uint8)
    return packed.to(device), scales.to(device)


def _intermediate_selectors(hidden: int, inter: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    key = (hidden, inter, str(device))
    if key not in _SELECTORS:
        cols = torch.arange(inter)
        _SELECTORS[key] = (*_mxfp4_selector(hidden, inter, inter, cols, device),
                           *_mxfp4_selector(inter, hidden, inter, cols, device),
                           *_mxfp4_selector(inter, hidden, inter, torch.full_like(cols, inter), device))
    return _SELECTORS[key]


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
                   op: Callable | None = None,
                   mxfp8_intermediate: bool = False) -> torch.Tensor:
    """Per-rank partial Ergo routed-expert output [T, H] (before the cross-rank reduction).

    x [T, H]; topk_ids [T, K] GLOBAL expert ids; topk_weights [T, K] fp32, already scaled by
    ``routed_scaling_factor``; per local expert: ``up_list[e]`` packed uint8 [I, H / 2], ``down_list[e]``
    [H, I / 2] and their E8M0 scales [I, H / 32], [H, I / 32]; ``norm_scale`` [E_local, H]. ``experts_min`` /
    ``experts_max`` are the global ids of the first / last local expert. ``mxfp8_input`` rounds ``x`` to MXFP8
    (``kMxfp8Dynamic`` QAT); the relu^2 output inside the op is not rounded unless ``mxfp8_intermediate`` is set.
    ``op`` defaults to ``torch.ops.hpu.mixture_of_experts.mxfp4``.

    ``mxfp8_intermediate`` also rounds the relu^2 output to MXFP8 (both GEMM inputs, as upstream ``kMxfp8Dynamic``)
    with two op calls and constant 0/1 MXFP4 weights shared by all experts: the first call keeps the up projection and
    copies its relu^2 output into the first I columns (identity down weight), the second gets ``[mxfp8(h), 1, 0...]``
    and computes ``relu(h) * 1`` before the real down weight. Needs H > I.
    """
    assert experts_max - experts_min + 1 == len(up_list) == norm_scale.shape[0]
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
    if not mxfp8_intermediate:
        routes = fwd(rows, routing, ones, up_list, up_list, down_list, up_scale_list, up_scale_list, down_scale_list,
                     block_size, "relu", experts_min, experts_max, chunk_size, total_experts)
    else:
        inter = up_list[0].shape[0]
        assert hidden > inter and inter % MXFP8_BLOCK == 0
        eye, eye_s, take_h, take_h_s, take_one, take_one_s = _intermediate_selectors(hidden, inter, x.device)
        n = len(up_list)
        h = fwd(rows, routing, ones, up_list, up_list, (eye, ) * n, up_scale_list, up_scale_list, (eye_s, ) * n,
                block_size, "relu", experts_min, experts_max, chunk_size, total_experts)
        h = mxfp8_quant_dequant(h[:, :inter])
        pad = torch.zeros(tokens * k, hidden - inter, dtype=x.dtype, device=x.device)
        pad[:, 0] = 1
        rows = torch.cat((h, pad), dim=-1)
        routes = fwd(rows, routing, ones, (take_h, ) * n, (take_one, ) * n, down_list, (take_h_s, ) * n,
                     (take_one_s, ) * n, down_scale_list, block_size, "relu", experts_min, experts_max, chunk_size,
                     total_experts)
    return ergo_expert_rmsnorm_weighted_sum(routes.view(tokens, k, hidden), topk_ids, topk_weights, norm_scale,
                                            experts_min, eps, x.dtype)
