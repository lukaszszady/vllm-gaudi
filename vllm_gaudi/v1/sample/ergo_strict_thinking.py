# SPDX-License-Identifier: Apache-2.0
"""HPU port of vLLM's Ergo strict-thinking logits processor (vllm.models.ergo.strict_thinking).

A request reasons when its prompt ends with ``<ctrl1>`` and stops at the first ``<ctrl2>``. While it reasons, only
``<ctrl2>`` may be sampled among the special ids, and not before the block has a token. The reasoning state is
tracked on the host from the batch updates and the output tokens; only the row mask is sent to the device.
"""
from dataclasses import dataclass

import torch

from vllm_gaudi import envs as gaudi_envs
from vllm_gaudi.extension.logger import logger
from vllm_gaudi.utils import async_h2d_copy
from vllm_gaudi.v1._vendored.sample.logits_processor import BatchUpdate, LogitsProcessor, LogitsProcessors
from vllm_gaudi.v1._vendored.sample.logits_processor.builtin import process_dict_updates


@dataclass
class _Thinking:
    output_ids: list[int]
    scanned: int = 0


class HpuErgoStrictThinkingLogitsProcessor(LogitsProcessor):

    def __init__(self, vllm_config, device: torch.device, is_pin_memory: bool):
        from vllm.tokenizers import cached_tokenizer_from_config
        from vllm.tokenizers.ergo import REASONING_END, REASONING_START, ErgoTokenizer

        tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        if not isinstance(tokenizer, ErgoTokenizer):
            raise ValueError("Ergo strict thinking needs the Ergo chat tokenizer")
        self.start_id = tokenizer.control_ids[REASONING_START]
        self.end_id = tokenizer.control_ids[REASONING_END]
        self.device = device
        self.excluded_ids = [i for i in tokenizer.all_special_ids if i != self.end_id]
        self.token_masks: torch.Tensor | None = None
        self.thinking: dict[int, _Thinking] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    def _new_state(self, params, prompt_ids: list[int] | None, output_ids: list[int]) -> _Thinking | None:
        if not prompt_ids or prompt_ids[-1] != self.start_id:
            return None
        state = _Thinking(output_ids)
        return None if self._scan(state) else state

    def _scan(self, state: _Thinking) -> bool:
        """Whether the block is closed by the committed tokens. Stops at an async placeholder (-1)."""
        output_ids = state.output_ids
        end = len(output_ids)
        for i in range(state.scanned, end):
            token = output_ids[i]
            if token < 0:
                end = i
                break
            if token == self.end_id:
                return True
        state.scanned = end
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        process_dict_updates(self.thinking, batch_update, self._new_state)

    def has_thinking(self) -> bool:
        return bool(self.thinking)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        num_rows = logits.shape[0]
        thinking = [False] * num_rows
        empty = [False] * num_rows
        for row, state in list(self.thinking.items()):
            if self._scan(state):
                del self.thinking[row]
            elif row < num_rows:
                thinking[row] = True
                empty[row] = not state.output_ids
        if not any(thinking):
            return logits
        if self.token_masks is None or self.token_masks.shape[1] != logits.shape[1]:
            masks = torch.zeros(2, logits.shape[1], dtype=torch.bool)
            masks[0, self.excluded_ids] = True
            masks[1, self.end_id] = True
            self.token_masks = masks.to(self.device)
        rows = async_h2d_copy([thinking, empty], dtype=torch.bool, device=self.device)
        mask = (rows[0][:, None] & self.token_masks[0]) | (rows[1][:, None] & self.token_masks[1])
        return logits.masked_fill_(mask, float("-inf"))


def add_ergo_strict_thinking(logitsprocs: LogitsProcessors, vllm_config, device: torch.device, is_pin_memory: bool,
                             is_pooling_model: bool) -> LogitsProcessors:
    """Add the strict-thinking processor for Ergo models served with the Ergo tokenizer."""
    model_config = vllm_config.model_config
    if (is_pooling_model or "ErgoForCausalLM" not in model_config.architectures or model_config.skip_tokenizer_init
            or model_config.tokenizer_mode != "ergo"):
        return logitsprocs
    if not gaudi_envs.VLLM_ERGO_STRICT_THINKING:
        logger().info_once("Ergo strict thinking is disabled by VLLM_ERGO_STRICT_THINKING=0.")
        return logitsprocs
    if vllm_config.speculative_config:
        logger().warning_once("Ergo strict thinking is skipped with speculative decoding.")
        return logitsprocs
    processor = HpuErgoStrictThinkingLogitsProcessor(vllm_config, device, is_pin_memory)
    logger().info_once("Ergo strict thinking logits processor is enabled.")
    return LogitsProcessors([*logitsprocs.all, processor])
