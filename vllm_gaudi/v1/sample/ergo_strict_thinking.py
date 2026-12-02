# SPDX-License-Identifier: Apache-2.0
"""HPU port of vLLM's Ergo strict-thinking logits processor (vllm.models.ergo.strict_thinking).

A request reasons when its prompt ends with ``<ctrl1>`` and stops at the first ``<ctrl2>``. While it reasons, only
``<ctrl2>`` may be sampled among the special ids, and not before the block has a token. The reasoning state is
tracked on the host from the batch updates and the output tokens; only the row mask is sent to the device.
"""
from dataclasses import dataclass

import torch

from vllm_gaudi.v1._vendored.sample.logits_processor import BatchUpdate, LogitsProcessor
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
        self.excluded_ids = torch.tensor([i for i in tokenizer.all_special_ids if i != self.end_id],
                                         dtype=torch.long,
                                         device=device)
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
        rows = torch.tensor([thinking, empty], dtype=torch.bool).to(self.device, non_blocking=True)
        logits[:, self.excluded_ids] = logits[:, self.excluded_ids].masked_fill(rows[0][:, None], float("-inf"))
        logits[:, self.end_id] = logits[:, self.end_id].masked_fill(rows[1], float("-inf"))
        return logits
