"""Granite 4.0-H, FP8: the MoE op of an INC-converted model with few graph inputs.

VLLM_GRANITE_FP8_MOE_STACKED selects what replaces the patched op after the conversion:
  1       the fp8 weights of a layer are two stacked tensors, unbound per expert inside the graph.
The scale tensors themselves are not touched: with runtime scale patching they are
CPU tensors that the bridge patches into the recipe at launch, and all layers keep sharing their recipes.
"""

DENSE = os.environ.get("VLLM_G4C_MOE_DENSE", "0") == "1"
DENSE_MIN_T = int(os.environ.get("VLLM_G4C_MOE_DENSE_MIN_T", "16"))
DENSE_MAX_T = 64
DENSE_WSUM = os.environ.get("VLLM_G4C_MOE_DENSE_WSUM", "stock")
# VLLM_G4C_MOE_DENSE_ORDER=gate_first: the dependency is the router logits instead (custom_op::cop_copy_dep_bf).
DENSE_ORDER = os.environ.get("VLLM_G4C_MOE_DENSE_ORDER", "")
# PT_HPU_GRANITE_MOE_ROUTE_T (POC layer) makes the top-k kernel write the expert ids in transposed order for the
# op's router; the dense path reads them in order, so the two do not go together in the same batch sizes.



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
        # Per kind either the per-expert list, or (shared) one tensor that forward() repeats: the repeated
        # tensor is a single graph input, and the list of one tensor n times is built while tracing.
        self._scale_lists = {}
        
        
        for kind, scales in lists.items():
            self._scale_lists[kind] = scales
        self.graph_inputs = sum(len(v) for v in self._scale_lists.values())
        # Stage 5: hint of the first unused chunk for decode batches of tail_tokens rows (set by install()).
        self.tail_tokens = 0
        self.tail_total_experts = 0
        # H1: one scale tensor per kind for the dense path (the first of the list when all values are equal).
        self.dense = False
        self.dense_why = ""
        if DENSE:
            first = {k: lists[k][0] for k in lists}
            values = {k: {_scalar(s) for s in lists[k]} for k in lists}
            mid = _scalar(first["intermediate"])
            if _ROUTE_T >= DENSE_MIN_T:
                self.dense_why = f"PT_HPU_GRANITE_MOE_ROUTE_T={_ROUTE_T} (ids in transposed order)"
            elif any(len(v) != 1 for v in values.values()):
                self.dense_why = "scales differ between the experts"
            elif mid <= 0 or math.log2(mid) != int(math.log2(mid)):
                self.dense_why = f"intermediate scale {mid} is not a power of two"
            else:
                self.dense = True
                self.d_w12, self.d_w3, self.d_mid = first["w12"], first["w3"], first["intermediate"]
                # 1 / scale for the cast to fp8, exact for a power of two, same dtype and device as the scale
                self.d_mid_inv = torch.reciprocal(self.d_mid.float()).to(self.d_mid.dtype)
                top_k = 10
                self.register_buffer("d_rows", torch.arange(DENSE_MAX_T, dtype=torch.int32).view(-1, 1).expand(
                    DENSE_MAX_T, top_k).contiguous().to(self.w12.device), persistent=False)
                need = (["cop_moe_wsum"] if DENSE_WSUM == "stock" else []) + (
                    ["cop_copy_dep"] if DENSE_ORDER == "router_first" else []) + (
                    ["cop_copy_dep_bf"] if DENSE_ORDER == "gate_first" else [])
                if need:
                    from vllm_gaudi.ops import g4_custom_ops
                    g4_custom_ops.load()
                    missing = [n for n in need if not g4_custom_ops.has(n)]
                    if missing:
                        self.dense, self.dense_why = False, f"custom ops missing (cop_ops not loaded): {missing}"

    @property
    def dense_wants_logits(self) -> bool:
        return self.dense and DENSE_ORDER == "gate_first"

    def _dense(self, hidden_states, expert_routing_table, router_weights, dense_dep=None):
        """H1: the experts as two batched fp8 GEMMs over all experts (see DENSE)."""
        T = hidden_states.shape[0]
        x = self._dispatch(self.quant_input(hidden_states))
        ids32 = expert_routing_table.to(torch.int32)
        
        elif DENSE_ORDER == "gate_first" and dense_dep is not None:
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

    def _scales(self, kind: str):
        shared = self._scale_shared.get(kind)
        return [shared] * self.num_experts if shared is not None else self._scale_lists[kind]

    def forward(self, hidden_states, expert_routing_table, router_weights, permuted_weights=True, activation="silu",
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
    dense_on, dense_off = 0, {}
    for name, parent in list(model.named_modules()):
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
        non_uniform += [f"{name}: {x}" for x in new.non_uniform]
    logger.info("Granite FP8 MoE: %d ops with stacked weights (mode %s), graph inputs per op %s instead of %s%s",
                done, MODE, sorted(inputs), "5 * E + 1", f", skipped {skipped}" if skipped else "")
    if non_uniform:
        logger.warning("Granite FP8 MoE: %d scale lists are not uniform and stay per expert, e.g. %s", len(non_uniform),
                       "; ".join(non_uniform[:3]))
    if DENSE:
        logger.info("Granite FP8 MoE: dense experts (VLLM_G4C_MOE_DENSE) for %d <= rows <= %d in %d of %d layers, "
                    "weighted sum %s, order %s%s", DENSE_MIN_T, DENSE_MAX_T, dense_on, done, DENSE_WSUM, DENSE_ORDER or "-",
                    f", op kept: {dense_off}" if dense_off else "")
    if _TAIL_TABLE is not None:
        logger.info("Granite FP8 MoE: first unused chunk per layer from %s (layer:X): %s", _TAIL_TABLE_FILE,
                    " ".join(tail_hints) or "none")
    if HOST_PROBE:
        logger.warning("Granite FP8 MoE: VLLM_GRANITE_HOST_PROBE=%s, the MoE ops return zeros for batches of up to %d "
                       "rows: a diagnostic of the host limit, the model output is meaningless", HOST_PROBE,
                       _HOST_PROBE_MAX_ROWS)
    return done
