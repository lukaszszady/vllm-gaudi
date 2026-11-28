"""Granite 4.0-H POC (VLLM_GRANITE_DECODE_GROUP=k): in decode, runs of consecutive Mamba decoder layers
are executed as one compiled graph of up to k layers instead of one graph per layer.

With regional compilation every decoder layer is its own Synapse graph, about 50 graph launches per
decode step. Each boundary drains the device pipeline and adds host launch latency in a step that is
otherwise bound by the device. The Mamba layers of a decode step depend only on the batch size (not on
the context-block bucket), so grouping them adds few graph variants. Attention layers and the whole
prefill path keep their per-layer graphs.
"""
import torch

from vllm.forward_context import get_forward_context


class GraniteDecodeGroup(torch.nn.Module):
    """Consecutive decoder layers run as one compiled region."""

    def __init__(self, layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, positions, hidden_states, residual):
        for layer in self.layers:
            # layer.forward(), not layer(): the per-layer forward hooks (mark_step) would end the graph
            # after every layer.
            hidden_states, residual = layer.forward(positions=positions,
                                                    hidden_states=hidden_states,
                                                    residual=residual)
        return hidden_states, residual


def install_decode_groups(inner_model, group_size: int, compile_fn) -> list[int]:
    """Make inner_model (GraniteMoeHybridModel, layers already compiled one by one) run decode steps
    through groups of Mamba layers.

    group_size: maximum number of Mamba layers per graph; < 0 groups every run of consecutive Mamba
    layers. compile_fn compiles a module like the per-layer regions. Returns the sizes of the runs.
    """
    layers = list(inner_model.layers)
    originals = [getattr(layer, "_orig_mod", layer) for layer in layers]
    runs, sizes = [], []
    i = 0
    while i < len(layers):
        j = i + 1
        if hasattr(originals[i], "mamba"):
            while j < len(layers) and hasattr(originals[j], "mamba") and (group_size < 0 or j - i < group_size):
                j += 1
        runs.append(layers[i] if j - i == 1 else compile_fn(GraniteDecodeGroup(originals[i:j]).eval()))
        sizes.append(j - i)
        i = j
    per_layer_forward = inner_model.forward

    def forward(input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None or attn_metadata.is_prompt:
            return per_layer_forward(input_ids, positions, intermediate_tensors, inputs_embeds)
        hidden_states = inputs_embeds if inputs_embeds is not None else inner_model.embed_input_ids(input_ids)
        hidden_states *= inner_model.embedding_multiplier
        residual = None
        for run in runs:
            hidden_states, residual = run(positions=positions, hidden_states=hidden_states, residual=residual)
        return inner_model.norm(hidden_states)

    inner_model.forward = forward
    return sizes
