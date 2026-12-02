# SPDX-License-Identifier: Apache-2.0
"""Reference routed experts of Ergo on HPU (pure PyTorch, no Habana imports).

Ergo experts are non-gated ReLU^2 MLPs over MXFP4 weights. Each expert output is RMS-normalized with that expert's
own scale before the routing-weighted sum, so the fused MoE kernels (which sum before any norm) do not apply. The
packed weights of a chunk of local experts are dequantized to bf16 and run through batched matmuls with static
shapes. ``ergo_routed_experts`` is the function boundary a faster implementation replaces.
"""

import torch

from vllm_gaudi.ops.hpu_situ_moe import MXFP4_BLOCK, dequant_mxfp4

MXFP8_MAX = 448.0


def ergo_route(router_logits: torch.Tensor, bias: torch.Tensor, top_k: int,
               routed_scaling_factor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid scores, top-k on the biased scores, weights renormalized and scaled. Returns (weights fp32, ids)."""
    scores = router_logits.float().sigmoid()
    topk_ids = torch.topk(scores + bias, k=top_k, dim=-1)[1]
    topk_weights = scores.gather(1, topk_ids)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights * routed_scaling_factor, topk_ids


def mxfp8_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to MXFP8 values (E4M3 elements, one E8M0 scale per 32 along the last dim), in ``x.dtype``."""
    shape = x.shape
    blocks = x.float().reshape(*shape[:-1], shape[-1] // MXFP4_BLOCK, MXFP4_BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    scale = torch.exp2(torch.ceil(torch.log2(amax / MXFP8_MAX)).clamp(-127.0, 127.0))
    values = (blocks / scale).to(torch.float8_e4m3fn).float() * scale
    return values.reshape(shape).to(x.dtype)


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
