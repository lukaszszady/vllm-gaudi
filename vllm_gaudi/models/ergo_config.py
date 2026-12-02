# SPDX-License-Identifier: Apache-2.0
"""Sliding-window fields for ``ErgoConfig``.

The HPU runner reads ``sliding_window`` and ``layer_types`` from the config when it is created, before the model
class is imported, so the fields are added here and this module is imported at plugin registration.

``ErgoForCausalLMConfig`` also appends a Triton strict-thinking logits processor, which the HPU runner rejects, so
that processor is dropped.
"""
from vllm_gaudi.extension.logger import logger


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
        from vllm.model_executor.models import config as models_config
    except ImportError:
        return
    config_cls = getattr(models_config, "ErgoForCausalLMConfig", None)
    if config_cls is None or getattr(config_cls, "_hpu_no_strict_thinking", False):
        return
    original = config_cls.verify_and_update_model_config
    strict_thinking = models_config.ERGO_STRICT_THINKING

    def verify_and_update_model_config(model_config) -> None:
        had = strict_thinking in (model_config.logits_processors or [])
        original(model_config)
        processors = model_config.logits_processors or []
        if strict_thinking in processors and not had:
            model_config.logits_processors = [p for p in processors if p != strict_thinking] or None
            logger().warning_once("Ergo strict thinking is not supported on HPU and is disabled.")

    config_cls.verify_and_update_model_config = staticmethod(verify_and_update_model_config)
    config_cls._hpu_no_strict_thinking = True
