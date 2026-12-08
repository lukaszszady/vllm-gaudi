# SPDX-License-Identifier: Apache-2.0
"""Granite 4.0-H, FP8: the MoE op of an INC-converted model with few graph inputs.

INC's PatchedVllmMixtureOfExpertsOp passes one fp8 weight tensor and one scale tensor per expert, so every
layer graph has 5 * E + 1 inputs that the host converts and guards at each launch.
VLLM_GRANITE_FP8_MOE_STACKED=1 replaces the patched op after the conversion: the fp8 weights of a layer are
two stacked tensors, unbound per expert inside the graph (the same bytes in the same order). The scales stay
as INC made them.
"""
import math
import os

import torch

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

ENABLED = os.environ.get("VLLM_GRANITE_FP8_MOE_STACKED", "0").lower() in ("1", "true")
# VLLM_GRANITE_MOE_TAIL_TABLE=<json>, {"first_unused": [X per decoder layer], "tokens": 32}: the first chunk of
# the op expected to stay empty in a decode batch of that many tokens, per layer (0 = no hint). It is passed as
# the total_experts argument, which only the graph compiler's chunk scheduling reads, so that the empty chunks
# are dropped; the output of the op does not depend on it.
_TAIL_TABLE_FILE = os.environ.get("VLLM_GRANITE_MOE_TAIL_TABLE", "")
_TAIL_TABLE = None
if _TAIL_TABLE_FILE:
    import json
    with open(_TAIL_TABLE_FILE) as _f:
        _TAIL_TABLE = json.load(_f)
# VLLM_G4C_MOE_DENSE=1: in decode-sized batches (VLLM_G4C_MOE_DENSE_MIN_T <= rows <= DENSE_MAX_T) the experts
# run as two batched fp8 GEMMs over all experts on the stacked weights, and custom_op::cop_moe_wsum sums the
# routed rows. Needs one scale per kind in a layer and a power-of-two intermediate scale; otherwise the op stays.
DENSE = os.environ.get("VLLM_G4C_MOE_DENSE", "0") == "1"
DENSE_MIN_T = int(os.environ.get("VLLM_G4C_MOE_DENSE_MIN_T", "16"))
DENSE_MAX_T = 64
# VLLM_G4C_MOE_DENSE_ORDER=gate_first: the expert GEMMs depend on the router logits (custom_op::cop_copy_dep_bf),
# so they wait for the router GEMM only and the top-k kernel runs beside them.
DENSE_GATE_FIRST = os.environ.get("VLLM_G4C_MOE_DENSE_ORDER", "") == "gate_first"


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

    def __init__(self, op: torch.nn.Module):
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
        self._scale_lists = lists
        self.graph_inputs = 3 + sum(len(v) for v in lists.values())
        # First-unused-chunk hint for decode batches of tail_tokens rows (set by install()).
        self.tail_tokens = 0
        self.tail_total_experts = 0
        # One scale tensor per kind for the dense path (the first of the list when all values are equal).
        self.dense = False
        self.dense_why = ""
        if DENSE:
            first = {k: lists[k][0] for k in lists}
            values = {k: {_scalar(s) for s in lists[k]} for k in lists}
            mid = _scalar(first["intermediate"])
            if any(len(v) != 1 for v in values.values()):
                self.dense_why = "scales differ between the experts"
            elif mid <= 0 or math.log2(mid) != int(math.log2(mid)):
                self.dense_why = f"intermediate scale {mid} is not a power of two"
            else:
                self.dense = True
                self.d_w12, self.d_w3, self.d_mid = first["w12"], first["w3"], first["intermediate"]
                # 1 / scale for the cast to fp8, exact for a power of two, same dtype and device as the scale
                self.d_mid_inv = torch.reciprocal(self.d_mid.float()).to(self.d_mid.dtype)
                top_k = 10
                self.register_buffer("d_rows",
                                     torch.arange(DENSE_MAX_T, dtype=torch.int32).view(-1, 1).expand(
                                         DENSE_MAX_T, top_k).contiguous().to(self.w12.device),
                                     persistent=False)
                need = ["cop_moe_wsum"] + (["cop_copy_dep_bf"] if DENSE_GATE_FIRST else [])
                from vllm_gaudi.ops import g4_custom_ops
                missing = [n for n in need if not g4_custom_ops.has(n)]
                if missing:
                    self.dense, self.dense_why = False, f"custom ops missing: {missing}"

    @property
    def dense_wants_logits(self) -> bool:
        return self.dense and DENSE_GATE_FIRST

    def _dense(self, hidden_states, expert_routing_table, router_weights, dense_dep=None):
        """The experts as two batched fp8 GEMMs over all experts (see DENSE)."""
        T = hidden_states.shape[0]
        x = self._dispatch(self.quant_input(hidden_states))
        ids32 = expert_routing_table.to(torch.int32)
        if DENSE_GATE_FIRST and dense_dep is not None:
            x = torch.ops.custom_op.cop_copy_dep_bf(x, dense_dep)
        dt = hidden_states.dtype
        y12 = torch.ops.hpu.fp8_gemm_v2(x, False, self.w12, False, None, dt, self.scale_input, self.d_w12, None, False)
        inter = y12.shape[-1] // 2
        act = torch.nn.functional.silu(y12[..., :inter]) * y12[..., inter:]
        a8 = torch.ops.hpu.cast_to_fp8_v2(act, self.d_mid_inv, False, False, torch.float8_e4m3fn)[0]
        y = torch.ops.hpu.fp8_gemm_v2(a8, False, self.w3, False, None, dt, self.d_mid, self.d_w3, None, False)
        k = expert_routing_table.shape[1]
        rows = self.d_rows[:T, :k]
        return torch.ops.custom_op.cop_moe_wsum(y, router_weights, ids32, rows)

    def forward(self,
                hidden_states,
                expert_routing_table,
                router_weights,
                permuted_weights=True,
                activation="silu",
                dense_dep=None):
        if self.dense and DENSE_MIN_T <= hidden_states.shape[0] <= DENSE_MAX_T:
            return self._dense(hidden_states, expert_routing_table, router_weights, dense_dep)
        qinput = self._dispatch(self.quant_input(hidden_states))
        extra = self._extra_kwargs(qinput.shape[0], activation=activation)
        if self.tail_total_experts and qinput.shape[0] == self.tail_tokens:
            extra = dict(extra, total_experts=self.tail_total_experts)
        return self._moe(hidden_states=qinput,
                         expert_routing_table=expert_routing_table,
                         router_weights=router_weights,
                         w12=self.w12.unbind(0),
                         w3=self.w3.unbind(0),
                         d_scale_w12=self._scale_lists["w12"],
                         d_scale_w3=self._scale_lists["w3"],
                         d_scale_hidden_states=self.scale_input,
                         d_scale_intermediate_hidden_states=self._scale_lists["intermediate"],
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
    done, skipped, inputs, tail_hints = 0, {}, set(), []
    dense_on, dense_off = 0, {}
    for _, parent in list(model.named_modules()):
        op = getattr(parent, "moe_op", None)
        if op is None or isinstance(op, StackedFp8MoE):
            continue
        why = _eligible(op)
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        new = StackedFp8MoE(op)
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
        if new.dense:
            dense_on += 1
        elif DENSE:
            dense_off[new.dense_why] = dense_off.get(new.dense_why, 0) + 1
        inputs.add(new.graph_inputs)
    logger.info("Granite FP8 MoE: %d ops with stacked weights, graph inputs per op %s instead of 5 * E + 1%s", done,
                sorted(inputs), f", skipped {skipped}" if skipped else "")
    if DENSE:
        logger.info(
            "Granite FP8 MoE: dense experts (VLLM_G4C_MOE_DENSE) for %d <= rows <= %d in %d of %d layers, "
            "gate_first %s%s", DENSE_MIN_T, DENSE_MAX_T, dense_on, done, DENSE_GATE_FIRST,
            f", op kept: {dense_off}" if dense_off else "")
    if _TAIL_TABLE is not None:
        logger.info("Granite FP8 MoE: first unused chunk per layer from %s (layer:X): %s", _TAIL_TABLE_FILE,
                    " ".join(tail_hints) or "none")
    return done
