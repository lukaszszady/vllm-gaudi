# SPDX-License-Identifier: Apache-2.0
"""Sliding-window fields for ``ErgoConfig``.

The HPU runner reads ``sliding_window`` and ``layer_types`` from the config when it is created, before the model
class is imported, so the fields are added here and this module is imported at plugin registration.

``ErgoForCausalLMConfig`` also appends a Triton strict-thinking logits processor, which the HPU runner rejects, so
that hook is disabled.
"""


def patch_ergo_config() -> None:
    try:
        from vllm.models.ergo.configs import ErgoConfig
    except ImportError:
        return
    if getattr(ErgoConfig, "_hpu_window_fields", False):
        return
    original_init = ErgoConfig.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.sliding_window = self.local_attention_window
        self.layer_types = [
            "sliding_attention" if self.is_local_layer(i) else "full_attention" for i in range(self.num_hidden_layers)
        ]

    ErgoConfig.__init__ = __init__
    ErgoConfig._hpu_window_fields = True


def patch_ergo_model_config() -> None:
    try:
        from vllm.model_executor.models.config import ErgoForCausalLMConfig
    except ImportError:
        return
    if getattr(ErgoForCausalLMConfig, "_hpu_no_logits_processor", False):
        return
    ErgoForCausalLMConfig.verify_and_update_model_config = staticmethod(lambda model_config: None)
    ErgoForCausalLMConfig._hpu_no_logits_processor = True
