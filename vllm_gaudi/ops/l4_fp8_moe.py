# SPDX-License-Identifier: Apache-2.0
"""Llama-4 POC, FP8: the MoE op of an INC-converted model with few graph inputs.

INC's PatchedVllmMixtureOfExpertsOp calls mixture_of_experts.fp8_fused_weights with one fp8 weight tensor and
one scale tensor per local expert: 2 * E weights and 3 * E + 1 scales, few graph inputs per MoE layer for the
local experts of a rank with expert parallelism. Every launch of a layer graph converts each input to
a backend tensor and evaluates the dynamo guards of the modules the inputs were read from.

VLLM_L4_FP8_MOE_STACKED selects what replaces the patched op after the conversion:
  1       handled by the base VLLM_HPU_MOE_STACKED_WEIGHTS implementation in fp8_stacked_moe.py

  shared  additionally every scale list is one tensor repeated E times, a single graph input. This needs the
          scales of a kind to be equal within a layer (a unified scale file) and a Synapse that patches every
          occurrence of a repeated scale tensor; a layer whose scales differ keeps its per-expert list.
  scales  as 1, and the scales of each kind (intermediate, w12, w3) are one stacked [E] tensor, unbound per
          expert inside the graph: few graph inputs per op with the same values (stage 2: the HPU graph replay pays
          per tensor of a launch, low overhead per const scale tensor). The stacked scales are marked const like the
          originals (hpu_initialize after the install).
"""
import os

import torch

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

MODE = os.environ.get("VLLM_L4_FP8_MOE_STACKED", "0").lower()
ENABLED = MODE in ("1", "true", "shared", "scales")
if MODE and MODE not in ("", "0", "false", "1", "true", "shared", "scales"):
    logger.warning("L4 FP8 MoE: unrecognized value for VLLM_L4_FP8_MOE_STACKED: %s", MODE)
SHARED_SCALES = MODE == "shared"
STACKED_SCALES = MODE == "scales"


def _stack(tensors: list[torch.Tensor]) -> torch.Tensor:
    try:
        return torch.stack(tensors)
    except Exception as e:  # noqa: BLE001 - a missing eager fp8 kernel: go through the host
        logger.info("L4 FP8 MoE: stacking on the device failed (%s), stacking on the host", type(e).__name__)
        return torch.stack([t.to("cpu") for t in tensors]).to(tensors[0].device)


def _scalar(t) -> float:
    return float(t.detach().float().reshape(-1)[0]) if isinstance(t, torch.Tensor) else float(t)


class StackedFp8MoE(torch.nn.Module):
    """Drop-in replacement of INC's PatchedVllmMixtureOfExpertsOp (static scales, no bias, one slice)."""

    def __init__(self, op: torch.nn.Module, shared_scales: bool):
        super().__init__()
        n = len(op.w13_list)
        w12 = [op.w13_list[i].weight.data for i in range(n)]
        w3 = [op.w2_list[i].weight.data for i in range(n)]
        self.register_buffer("w12", _stack(w12), persistent=False)
        self.register_buffer("w3", _stack(w3), persistent=False)
        # The patched per-expert modules keep working as views of the stacked tensors; the separate
        # per-expert allocations are released.
        for i in range(n):
            op.w13_list[i].weight = torch.nn.Parameter(self.w12[i], requires_grad=False)
            op.w2_list[i].weight = torch.nn.Parameter(self.w3[i], requires_grad=False)
        del w12, w3

        self.quant_input = op.quant_input
        self._moe = op.dynamic_moe_op
        self._extra_kwargs = op._get_extra_kwargs
        self._dispatch = op.dispatch_fn
        self.experts_min = op.experts_min
        self.experts_max = op.experts_max
        self.num_experts = n
        self.scale_input = op.scale_input
        lists = {
            "intermediate": list(op.scale_intermediate),
            "w12": [op.w13_list[i].scale_weight for i in range(n)],
            "w3": [op.w2_list[i].scale_weight for i in range(n)],
        }
        self._scale_lists = {}
        self._scale_shared = {}
        self._scale_stacked = {}
        self.non_uniform = []
        # With RUNTIME_SCALE_PATCHING=0 INC passes the scales as Python floats (constants of the recipe, no graph
        # inputs): nothing to stack then.
        if STACKED_SCALES and all(isinstance(s, torch.Tensor) for v in lists.values() for s in v):
            # persistent and named *scale*: in the state dict, so hpu_initialize marks them const
            for kind, scales in lists.items():
                self.register_buffer(f"scales_{kind}", _stack([s.reshape(()) for s in scales]), persistent=True)
                self._scale_stacked[kind] = f"scales_{kind}"
            lists = {}
        for kind, scales in lists.items():
            values = {_scalar(s) for s in scales}
            if shared_scales and len(values) == 1:
                self._scale_shared[kind] = scales[0]
            else:
                self._scale_lists[kind] = scales
                if shared_scales:
                    self.non_uniform.append(f"{kind}: {len(values)} values {min(values):g}..{max(values):g}")
        self.graph_inputs = 3 + len(self._scale_shared) + len(self._scale_stacked) + sum(
            1 for v in self._scale_lists.values() for s in v if isinstance(s, torch.Tensor))

    def _scales(self, kind: str):
        if kind in self._scale_stacked:
            return list(getattr(self, self._scale_stacked[kind]).unbind(0))
        shared = self._scale_shared.get(kind)
        return [shared] * self.num_experts if shared is not None else self._scale_lists[kind]

    def forward(self, hidden_states, expert_routing_table, router_weights, permuted_weights=True, activation="silu"):
        qinput = self._dispatch(self.quant_input(hidden_states))
        return self._moe(hidden_states=qinput,
                         expert_routing_table=expert_routing_table,
                         router_weights=router_weights,
                         w12=self.w12.unbind(0),
                         w3=self.w3.unbind(0),
                         d_scale_w12=self._scales("w12"),
                         d_scale_w3=self._scales("w3"),
                         d_scale_hidden_states=self.scale_input,
                         d_scale_intermediate_hidden_states=self._scales("intermediate"),
                         permuted_weights=False,
                         experts_min=self.experts_min,
                         experts_max=self.experts_max,
                         **self._extra_kwargs(qinput.shape[0], activation=activation))


def _eligible(op) -> str | None:
    """None if the patched op can be replaced, otherwise the reason why not."""
    if type(op).__name__ != "PatchedVllmMixtureOfExpertsOp":
        return "not PatchedVllmMixtureOfExpertsOp"
    if getattr(op, "is_dynamic_quantization", False):
        return "dynamic quantization"
    if getattr(op, "has_bias", False):
        return "expert bias"
    if getattr(op.orig_mod, "moe_n_slice", 1) != 1:
        return "sliced experts"
    if not all(hasattr(op, a) for a in ("quant_input", "dynamic_moe_op", "scale_input", "scale_intermediate")):
        return "not in quantize mode"
    return None


def install(model: torch.nn.Module) -> int:
    """Replace the INC-patched MoE ops of the model. Returns the number of replaced ops."""
    if not ENABLED:
        return 0
    done, skipped, non_uniform, inputs = 0, {}, [], set()
    for name, parent in list(model.named_modules()):
        op = getattr(parent, "moe_op", None)
        if op is None or isinstance(op, StackedFp8MoE):
            continue
        why = _eligible(op)
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        new = StackedFp8MoE(op, SHARED_SCALES)
        parent.moe_op = new
        done += 1
        inputs.add(new.graph_inputs)
        non_uniform += [f"{name}: {x}" for x in new.non_uniform]
    logger.info("L4 FP8 MoE: %d ops with stacked weights (mode %s), graph inputs per op %s instead of %s%s", done, MODE,
                sorted(inputs), "5 * E + 1", f", skipped {skipped}" if skipped else "")
    if non_uniform:
        logger.warning("L4 FP8 MoE: %d scale lists are not uniform and stay per expert, e.g. %s", len(non_uniform),
                       "; ".join(non_uniform[:3]))
    return done
