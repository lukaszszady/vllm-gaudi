# SPDX-License-Identifier: Apache-2.0
"""Fewer graph inputs for the MoE op of an INC-converted FP8 model.

INC's PatchedVllmMixtureOfExpertsOp passes one fp8 weight tensor per expert to the fused-MoE op,
so the weights alone are 2 * num_experts graph inputs per MoE layer. Stacking the weights of each
kind into one buffer and unbinding inside the graph makes them 2 inputs that are the same memory,
so results are unchanged. The scale lists stay as INC made them.

Enabled with VLLM_HPU_MOE_STACKED_WEIGHTS=1 (default off).
"""
import habana_frameworks.torch as htorch

import torch

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()


class StackedFp8MoE(torch.nn.Module):
    """Drop-in replacement of INC's PatchedVllmMixtureOfExpertsOp (static scales, no bias, one slice)."""

    def __init__(self, op: torch.nn.Module):
        super().__init__()
        n = op.experts_used
        w12 = [op.w13_list[i].weight.data for i in range(n)]
        w3 = [op.w2_list[i].weight.data for i in range(n)]
        self.register_buffer("w12", torch.stack(w12), persistent=False)
        self.register_buffer("w3", torch.stack(w3), persistent=False)
        # The patched per-expert modules keep working (and INC's own forward with them), now as
        # views of the stacked tensors.
        for i in range(n):
            op.w13_list[i].weight = torch.nn.Parameter(self.w12[i], requires_grad=False)
            op.w2_list[i].weight = torch.nn.Parameter(self.w3[i], requires_grad=False)

        self.quant_input = op.quant_input
        self._moe = op.dynamic_moe_op
        self.experts_min = op.experts_min
        self.experts_max = op.experts_max
        self.scale_input = op.scale_input
        self._scales_intermediate = list(op.scale_intermediate)
        self._scales_w12 = [op.w13_list[i].scale_weight for i in range(n)]
        self._scales_w3 = [op.w2_list[i].scale_weight for i in range(n)]

    def forward(self, hidden_states, expert_routing_table, router_weights, permuted_weights=True, activation="silu"):
        qinput = self.quant_input(hidden_states)
        return self._moe(hidden_states=qinput,
                         expert_routing_table=expert_routing_table,
                         router_weights=router_weights,
                         w12=self.w12.unbind(0),
                         w3=self.w3.unbind(0),
                         d_scale_w12=self._scales_w12,
                         d_scale_w3=self._scales_w3,
                         d_scale_hidden_states=self.scale_input,
                         d_scale_intermediate_hidden_states=self._scales_intermediate,
                         permuted_weights=False,
                         activation=activation,
                         experts_min=self.experts_min,
                         experts_max=self.experts_max)


def _eligible(op) -> str | None:
    """None if the patched op can be replaced, otherwise the reason why not."""
    if type(op).__name__ != "PatchedVllmMixtureOfExpertsOp":
        return "not PatchedVllmMixtureOfExpertsOp"
    if getattr(op, "is_dynamic_quantization", False):
        return "dynamic quantization"
    if getattr(op, "bias", None) is not None:
        return "expert bias"
    if getattr(op.orig_mod, "moe_n_slice", 1) != 1:
        return "sliced experts"
    if not all(hasattr(op, a) for a in ("quant_input", "dynamic_moe_op", "scale_input", "scale_intermediate")):
        return "not in quantize mode"
    return None


def install(model: torch.nn.Module) -> int:
    """Replace the INC-patched MoE ops of the model. Returns the number of replaced ops."""
    done = 0
    for parent in list(model.modules()):
        op = getattr(parent, "moe_op", None)
        if op is None or isinstance(op, StackedFp8MoE):
            continue
        if _eligible(op) is None:
            parent.moe_op = StackedFp8MoE(op)
            # Releases the old per-expert storage in lazy mode.
            htorch.core.mark_step()
            done += 1
    logger.info("Stacked FP8 MoE: %d ops with stacked weights", done)
    return done
