# SPDX-License-Identifier: Apache-2.0
"""Ergo on HPU: the upstream Ergo model with its CUDA/Triton ops and routed experts replaced by PyTorch versions.

Importing this module swaps three names in ``vllm.models.ergo.nvidia`` (``ErgoAttention.forward``, ``residual_norm``
and ``ErgoMoE``); the architecture is registered by ``vllm_gaudi.models.register_model``.
"""

import torch
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.models.ergo.nvidia import attention as ergo_attention
from vllm.models.ergo.nvidia import model as ergo_model
from vllm.models.ergo.nvidia import moe as ergo_moe
from vllm.models.ergo.nvidia import norm as ergo_norm

import vllm_gaudi.envs as gaudi_envs
from vllm_gaudi.extension.logger import logger
from vllm_gaudi.extension.runtime import get_config
from vllm_gaudi.ops.hpu_ergo_moe import (ergo_expert_views, ergo_moe_chunk_size, ergo_mxfp4_moe, ergo_route,
                                         ergo_routed_experts)


def _rms_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def qk_norm_rope(qkv, positions, q_weight, k_weight, eps, cos_sin_cache, num_q_heads, num_kv_heads):
    """Per-head q/k RMSNorm, then interleaved-pair RoPE (none without a cache): fp32, rounded to the qkv dtype once."""
    head_dim = q_weight.shape[0]
    dtype = qkv.dtype
    q_end = num_q_heads * head_dim
    q = qkv[:, :q_end].reshape(-1, num_q_heads, head_dim)
    k = qkv[:, q_end:q_end + num_kv_heads * head_dim].reshape(-1, num_kv_heads, head_dim)
    if cos_sin_cache is not None:
        cos_sin = cos_sin_cache[positions[:qkv.shape[0]]]
        cos = cos_sin[:, :head_dim // 2].float().unsqueeze(1)
        sin = cos_sin[:, head_dim // 2:].float().unsqueeze(1)

    def norm_rope(x, weight):
        a = x.float()
        n = a * _rms_scale(a, eps) * weight
        if cos_sin_cache is None:
            return n.to(dtype).reshape(qkv.shape[0], -1)
        n0, n1 = n[..., 0::2], n[..., 1::2]
        rotated = torch.stack((n0 * cos - n1 * sin, n1 * cos + n0 * sin), dim=-1)
        return rotated.flatten(-2).to(dtype).reshape(qkv.shape[0], -1)

    return norm_rope(q, q_weight), norm_rope(k, k_weight)


def residual_norm(branch,
                  residual,
                  post_weight,
                  branch_coef,
                  residual_coef,
                  next_weight,
                  eps,
                  shared=None,
                  shared_scale=None):
    """One Ergo sublayer boundary in fp32: optional shared-expert add, post-norm, gated residual mix and the next
    projection's input norm. Returns the new fp32 residual and the next input in ``branch``'s dtype."""
    dtype = branch.dtype
    b = branch.float()
    if shared is not None:
        s = shared.float()
        s = (s * _rms_scale(s, eps) * shared_scale).to(dtype).float()
        b = (b + s).to(dtype).float()
    b = b * _rms_scale(b, eps) * post_weight
    new_residual = branch_coef * b + residual_coef * residual
    next_input = (new_residual * _rms_scale(new_residual, eps) * next_weight).to(dtype)
    return new_residual, next_input


def ergo_attention_forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    qkv, _ = self.wqkv(x)
    rope = self.rotary_emb
    q, k = qk_norm_rope(qkv, positions, self.q_norm.weight, self.k_norm.weight, self.eps,
                        None if rope is None else rope.cos_sin_cache, self.wqkv.num_heads, self.wqkv.num_kv_heads)
    v = qkv[:, self.q_size + self.kv_size:]
    output, _ = self.wo(self.attn(q, k, v))
    return output


class HpuErgoMoE(ergo_moe.ErgoMoE):
    """Routing and routed experts in PyTorch; the shared expert and the weight layout are the upstream ones."""

    def process_weights_after_loading(self) -> None:
        # the upstream check requires CUDA expert kernels; the HPU method keeps the packed MXFP4 weights
        return None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        moe_parallel_config = self.experts.routed_experts.moe_config.moe_parallel_config
        # the all-reduce below runs in the TP group, which spans the whole EP group only without data parallelism
        assert moe_parallel_config.dp_size == 1, "Ergo on HPU does not support data parallelism"
        assert not self.is_sequence_parallel, "Ergo on HPU does not support sequence-parallel MoE"
        if self.tp_experts:
            raise NotImplementedError("Ergo on HPU needs expert parallelism when the tensor-parallel size is above 1")
        self.experts_min, self.experts_max = self._local_expert_range()
        self.moe_impl = gaudi_envs.VLLM_ERGO_MOE_IMPL
        assert self.moe_impl in ("fused", "dense"), f"VLLM_ERGO_MOE_IMPL must be fused or dense, got {self.moe_impl!r}"
        checkpoint_key = self.experts.routed_experts.moe_config.qat_activation_key is not None
        self.emulate_mxfp8 = checkpoint_key and gaudi_envs.VLLM_ERGO_MXFP8_EMULATION
        reason = ("checkpoint has no activation key" if not checkpoint_key else
                  "VLLM_ERGO_MXFP8_EMULATION=0" if not self.emulate_mxfp8 else "checkpoint activation key")
        logger().info_once("Ergo MXFP8 activation emulation is %s (%s).", "on" if self.emulate_mxfp8 else "off", reason)

    def _local_expert_range(self) -> tuple[int, int]:
        routed_experts = self.experts.routed_experts
        expert_map = routed_experts.expert_map
        if expert_map is None:
            return 0, routed_experts.local_num_experts - 1
        owned = (expert_map >= 0).nonzero().flatten()
        assert owned.numel() > 0, "Ergo on HPU: this rank owns no experts"
        first, last = int(owned[0]), int(owned[-1])
        assert last - first + 1 == owned.numel(), "Ergo on HPU needs a contiguous local expert range"
        return first, last

    def forward(self, x: torch.Tensor):
        shared = self._shared_expert(x)
        routed_experts = self.experts.routed_experts
        logits = x.float() @ self.gate.weight.float().t()
        topk_weights, topk_ids = ergo_route(logits, self.router_bias, self.top_k, self.routed_scaling_factor)
        if self.moe_impl == "fused":
            up, down, up_scale, down_scale, norm_scale = ergo_expert_views(routed_experts)
            config = get_config()
            routed = ergo_mxfp4_moe(x,
                                    topk_ids,
                                    topk_weights,
                                    up,
                                    down,
                                    up_scale,
                                    down_scale,
                                    norm_scale,
                                    self.experts_min,
                                    self.experts_max,
                                    self.eps,
                                    chunk_size=ergo_moe_chunk_size(x.shape[0] * self.top_k, config.moe_chunk,
                                                                   config.moe_token_boundary),
                                    total_experts=routed_experts.global_num_experts,
                                    mxfp8_input=self.emulate_mxfp8)
        else:
            routed = ergo_routed_experts(x,
                                         topk_ids,
                                         topk_weights,
                                         routed_experts.w13_weight,
                                         routed_experts.w13_weight_scale,
                                         routed_experts.w2_weight,
                                         routed_experts.w2_weight_scale,
                                         routed_experts.expert_output_norm_scale,
                                         self.experts_min,
                                         self.eps,
                                         emulate_mxfp8=self.emulate_mxfp8)
        if routed_experts.moe_config.moe_parallel_config.ep_size > 1:
            routed = tensor_model_parallel_all_reduce(routed)
        return routed, shared


ergo_attention.ErgoAttention.forward = ergo_attention_forward
ergo_model.residual_norm = residual_norm
ergo_model.ErgoMoE = HpuErgoMoE


class HpuErgoForCausalLM(ergo_model.ErgoForCausalLM):
    """The HPU runner passes [batch, seq] tokens; Ergo's layers work on flat token rows."""

    def forward(self, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None):
        if input_ids is not None and input_ids.dim() == 2:
            input_ids = input_ids.reshape(-1)
        if inputs_embeds is not None and inputs_embeds.dim() == 3:
            inputs_embeds = inputs_embeds.reshape(-1, inputs_embeds.size(-1))
        if positions is not None and positions.dim() == 2:
            positions = positions.reshape(-1)
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        # the HPU loader skips per-module hooks; ErgoResidual derives its coefficients in this one
        for module in self.modules():
            if isinstance(module, ergo_norm.ErgoResidual):
                module.process_weights_after_loading()
        return loaded
