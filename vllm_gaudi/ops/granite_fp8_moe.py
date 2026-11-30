# SPDX-License-Identifier: Apache-2.0
"""Granite 4.0-H POC, FP8: the MoE op of an INC-converted model with few graph inputs.

INC's PatchedVllmMixtureOfExpertsOp calls mixture_of_experts.fp8_fused_weights with one fp8 weight tensor
and one scale tensor per expert: 2 * E weights and 3 * E + 1 scales, 361 graph inputs per decoder layer for
72 experts (the bf16 op has 2 * E). Every launch of a layer graph converts each input to a backend tensor
and evaluates the dynamo guards of the modules the inputs were read from. With the stage 2 kernels the
device needs 19.6 ms for a decode step of batch 32 but the host 23.7 ms, more than half of it in exactly
these two places, so the device waits about 4 ms per step for the host.

VLLM_GRANITE_FP8_MOE_STACKED selects what replaces the patched op after the conversion:
  1       the fp8 weights of a layer are two stacked tensors, unbound per expert inside the graph (the same
          bytes in the same order: numerically neutral). The scales stay as INC made them.
  shared  additionally every scale list is one tensor repeated E times, a single graph input. This needs
          the scales of a kind to be equal within a layer (quant/unify_scales.py makes such a scale file);
          a layer whose scales differ keeps its per-expert list and is reported.
The scale tensors themselves are not touched: with runtime scale patching (the vllm-gaudi default) they are
CPU tensors that the bridge patches into the recipe at launch, and all layers keep sharing their recipes.
"""
import os

import torch

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

MODE = os.environ.get("VLLM_GRANITE_FP8_MOE_STACKED", "0").lower()
ENABLED = MODE in ("1", "true", "shared")
SHARED_SCALES = MODE == "shared"
# Stage 5 diagnostic, never part of a candidate (VLLM_GRANITE_HOST_PROBE=nomoe): in decode-sized batches the
# op returns zeros instead of running the experts. The model output is then meaningless, but the host does
# the same work per decode step (the same graphs, minus six inputs per layer) while the device needs about
# 8 ms instead of 17: the ITL of such a server is the host limit of the step, measured directly.
HOST_PROBE = os.environ.get("VLLM_GRANITE_HOST_PROBE", "").lower()
_HOST_PROBE_MAX_ROWS = 64
# Stage 5 (VLLM_GRANITE_MOE_TAIL_TABLE=<json>, {"first_unused": [X per decoder layer], "tokens": 32}): the first
# chunk of the op that is expected to stay empty in a decode batch of that many tokens, per layer (0 = no hint).
# The graph compiler schedules the chunks from there on so that the empty ones are dropped instead of run as
# null GEMMs (about 1 us each); a chunk past X that does get tokens costs about 7 us more than before. The
# number of experts hit is a property of the layer (layers 0-8 hit 60-68 of 72 in the benchmark, the others
# 46-56), so one threshold for all layers is a compromise. The hint travels as the total_experts argument of the
# op: nothing but the heuristic of the graph compiler reads it (moe_metadata_db.cpp, chunks <= local experts:
# X = u + ceil(0.1 * u), u = ceil(tokens * top_k * local_experts / total_experts)), and being a node parameter
# it gives the layers with different hints recipes of their own. The output of the op does not depend on it.
_TAIL_TABLE_FILE = os.environ.get("VLLM_GRANITE_MOE_TAIL_TABLE", "")
_TAIL_TABLE = None
if _TAIL_TABLE_FILE:
    import json
    import math
    with open(_TAIL_TABLE_FILE) as _f:
        _TAIL_TABLE = json.load(_f)


def _total_experts_hint(first_unused: int, tokens: int, top_k: int, local_experts: int) -> tuple[int, int]:
    """(total_experts, X): the argument for which the heuristic answers the largest X <= first_unused."""
    best = (0, 0)
    slots = tokens * top_k * local_experts
    for total in range(local_experts, 8 * slots // max(first_unused, 1)):
        used = math.ceil(slots / total)
        x = used + math.ceil(used * 0.1)
        if x <= first_unused:
            best = (total, x)
            break
    return best


def _stack(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Stack per-expert weights into one contiguous device tensor (fp8 has few eager ops on the device)."""
    try:
        return torch.stack(tensors)
    except Exception as e:  # noqa: BLE001 - any missing eager kernel: go through the host
        logger.info("Granite FP8 MoE: stacking on the device failed (%s), stacking on the host", type(e).__name__)
        return torch.stack([t.to("cpu") for t in tensors]).to(tensors[0].device)


def _scalar(t) -> float:
    return float(t.detach().float().reshape(-1)[0]) if isinstance(t, torch.Tensor) else float(t)


class StackedFp8MoE(torch.nn.Module):
    """Drop-in replacement of INC's PatchedVllmMixtureOfExpertsOp (static scales, no bias, one slice)."""

    def __init__(self, op: torch.nn.Module, shared_scales: bool):
        super().__init__()
        n = op.experts_used
        w12 = [op.w13_list[i].weight.data for i in range(n)]
        w3 = [op.w2_list[i].weight.data for i in range(n)]
        self.register_buffer("w12", _stack(w12), persistent=False)
        self.register_buffer("w3", _stack(w3), persistent=False)
        # The patched per-expert modules keep working (and INC's own forward with them), now as views
        # of the stacked tensors: the separate per-expert allocations are released.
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
        # Per kind either the per-expert list, or (shared) one tensor that forward() repeats: the repeated
        # tensor is a single graph input, and the list of one tensor n times is built while tracing.
        self._scale_lists = {}
        self._scale_shared = {}
        self.non_uniform = []
        for kind, scales in lists.items():
            values = {_scalar(s) for s in scales}
            if shared_scales and len(values) == 1:
                self._scale_shared[kind] = scales[0]
            else:
                self._scale_lists[kind] = scales
                if shared_scales:
                    self.non_uniform.append(f"{kind}: {len(values)} values {min(values):g}..{max(values):g}")
        self.graph_inputs = 3 + len(self._scale_shared) + sum(len(v) for v in self._scale_lists.values())
        # Stage 5: hint of the first unused chunk for decode batches of tail_tokens rows (set by install()).
        self.tail_tokens = 0
        self.tail_total_experts = 0

    def _scales(self, kind: str):
        shared = self._scale_shared.get(kind)
        return [shared] * self.num_experts if shared is not None else self._scale_lists[kind]

    def forward(self, hidden_states, expert_routing_table, router_weights, permuted_weights=True, activation="silu"):
        if HOST_PROBE == "nomoe" and hidden_states.shape[0] <= _HOST_PROBE_MAX_ROWS:
            return torch.zeros_like(hidden_states)
        qinput = self._dispatch(self.quant_input(hidden_states))
        extra = self._extra_kwargs(qinput.shape[0], activation=activation)
        if self.tail_total_experts and qinput.shape[0] == self.tail_tokens:
            extra = dict(extra, total_experts=self.tail_total_experts)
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
                         **extra)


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
    done, skipped, non_uniform, inputs, tail_hints = 0, {}, [], set(), []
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
        if _TAIL_TABLE is not None:
            table, tokens = _TAIL_TABLE["first_unused"], int(_TAIL_TABLE.get("tokens", 32))
            x = int(table[done]) if done < len(table) else 0
            if 0 < x < new.num_experts:
                top_k = int(_TAIL_TABLE.get("top_k", 10))
                new.tail_total_experts, got = _total_experts_hint(x, tokens, top_k, new.num_experts)
                new.tail_tokens = tokens if new.tail_total_experts else 0
                tail_hints.append(f"{done}:{got}")
        done += 1
        inputs.add(new.graph_inputs)
        non_uniform += [f"{name}: {x}" for x in new.non_uniform]
    logger.info("Granite FP8 MoE: %d ops with stacked weights (mode %s), graph inputs per op %s instead of %s%s",
                done, MODE, sorted(inputs), "5 * E + 1", f", skipped {skipped}" if skipped else "")
    if non_uniform:
        logger.warning("Granite FP8 MoE: %d scale lists are not uniform and stay per expert, e.g. %s", len(non_uniform),
                       "; ".join(non_uniform[:3]))
    if _TAIL_TABLE is not None:
        logger.info("Granite FP8 MoE: first unused chunk per layer from %s (layer:X): %s", _TAIL_TABLE_FILE,
                    " ".join(tail_hints) or "none")
    if HOST_PROBE:
        logger.warning("Granite FP8 MoE: VLLM_GRANITE_HOST_PROBE=%s, the MoE ops return zeros for batches of up to %d "
                       "rows: a diagnostic of the host limit, the model output is meaningless", HOST_PROBE,
                       _HOST_PROBE_MAX_ROWS)
    return done
