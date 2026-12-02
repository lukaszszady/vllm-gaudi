# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the HPU Ergo strict-thinking logits processor (vllm_gaudi/v1/sample/ergo_strict_thinking.py):
row masks, batch bookkeeping and parity with the upstream mask. Needs a vLLM that ships Ergo."""

import random
import types

import pytest
import torch

pytest.importorskip("vllm.tokenizers.ergo")

from vllm.tokenizers.ergo import REASONING_END, REASONING_START, ErgoTokenizer  # noqa: E402
from vllm_gaudi.v1._vendored.sample.logits_processor import (
    HPU_ERGO_STRICT_THINKING,
    BatchUpdate,  # noqa: E402
    MoveDirectionality,
    build_logitsprocs)
from vllm_gaudi.v1.sample.ergo_strict_thinking import HpuErgoStrictThinkingLogitsProcessor  # noqa: E402

VOCAB = 12
START, END = 2, 3
SPECIAL = [0, 1, START, END, 4, 5]
TEXT = [6, 7, 8]


@pytest.fixture
def processor(monkeypatch):
    tokenizer = object.__new__(ErgoTokenizer)
    tokenizer._special_ids = SPECIAL
    tokenizer.control_ids = {REASONING_START: START, REASONING_END: END}
    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda model_config: tokenizer)
    return HpuErgoStrictThinkingLogitsProcessor(types.SimpleNamespace(model_config=None), torch.device("cpu"), False)


def _add(proc, rows):
    """rows: {batch row: (prompt, output list)}"""
    added = [(row, None, prompt, output) for row, (prompt, output) in rows.items()]
    proc.update_state(BatchUpdate(batch_size=len(rows), removed=[], added=added, moved=[]))


def _masked(proc, num_rows):
    out = proc.apply(torch.zeros(num_rows, VOCAB))
    return [[i for i in range(VOCAB) if out[row, i] == float("-inf")] for row in range(num_rows)]


def test_masks_follow_the_block(processor):
    out_think, out_plain = [], []
    _add(processor, {0: ([6, START], out_think), 1: ([6, 7], out_plain)})
    excluded = [i for i in SPECIAL if i != END]
    assert _masked(processor, 2) == [sorted(excluded + [END]), []]
    out_think.append(7)
    assert _masked(processor, 2) == [sorted(excluded), []]
    out_think.append(END)
    assert _masked(processor, 2) == [[], []]
    assert not processor.has_thinking()
    out_think.append(START)
    assert _masked(processor, 2) == [[], []]


def test_prompt_without_start_never_thinks(processor):
    _add(processor, {0: ([START, 6], []), 1: ([], [])})
    assert not processor.has_thinking()


def test_resumed_request_with_closed_block(processor):
    _add(processor, {0: ([START], [7, END, 8]), 1: ([START], [7, 8])})
    assert list(processor.thinking) == [1]
    assert _masked(processor, 2)[0] == []


def test_async_placeholder_is_not_scanned(processor):
    output = [7, -1]
    _add(processor, {0: ([START], output)})
    assert _masked(processor, 1)[0] == sorted(i for i in SPECIAL if i != END)
    output[1] = END
    output.append(-1)
    assert _masked(processor, 1) == [[]]


def test_batch_bookkeeping(processor):
    outputs = [[], [], [], []]
    _add(processor, {i: ([START], outputs[i]) for i in range(4)})
    processor.update_state(
        BatchUpdate(batch_size=3, removed=[1], added=[], moved=[(3, 1, MoveDirectionality.UNIDIRECTIONAL)]))
    assert sorted(processor.thinking) == [0, 1, 2]
    assert processor.thinking[1].output_ids is outputs[3]
    processor.update_state(BatchUpdate(batch_size=3, removed=[], added=[], moved=[(0, 2, MoveDirectionality.SWAP)]))
    assert processor.thinking[0].output_ids is outputs[2]
    assert processor.thinking[2].output_ids is outputs[0]
    # an added non-reasoning request replaces a reasoning row
    processor.update_state(BatchUpdate(batch_size=3, removed=[], added=[(1, None, [6], [])], moved=[]))
    assert sorted(processor.thinking) == [0, 2]
    processor.update_state(None)
    assert sorted(processor.thinking) == [0, 2]


def test_rows_outside_the_buffer_are_skipped(processor):
    _add(processor, {5: ([START], [])})
    assert _masked(processor, 2) == [[], []]


def test_parity_with_upstream_mask(processor):
    upstream = pytest.importorskip("vllm.models.ergo.strict_thinking")
    rng = random.Random(0)
    excluded = torch.tensor([i for i in SPECIAL if i != END])
    for _ in range(50):
        processor.thinking.clear()
        num = rng.randint(1, 5)
        prompts = [[6] * rng.randint(1, 4) + ([START] if rng.random() < 0.7 else [7]) for _ in range(num)]
        outputs = [[rng.choice(TEXT + [END, 4]) for _ in range(rng.randint(0, 4))] for _ in range(num)]
        _add(processor, dict(enumerate(zip(prompts, outputs))))
        closed = torch.tensor([p[-1] != START or END in o for p, o in zip(prompts, outputs)])
        pos = torch.tensor([len(p) - 1 + len(o) for p, o in zip(prompts, outputs)])
        prompt_len = torch.tensor([len(p) for p in prompts])
        zeros = torch.zeros(num, dtype=torch.long)
        expected = torch.zeros(num, VOCAB)
        upstream.mask_strict_thinking(expected, closed, zeros, zeros, pos, prompt_len, END, excluded)
        assert torch.equal(processor.apply(torch.zeros(num, VOCAB)), expected)


def test_only_the_hpu_port_is_accepted_as_a_custom_processor():
    config = types.SimpleNamespace(speculative_config=None)
    with pytest.raises(ValueError, match="not supported on HPU"):
        build_logitsprocs(config, torch.device("cpu"), False, False, ["user.mod:Proc"])
    with pytest.raises(ValueError, match="not supported on HPU"):
        build_logitsprocs(config, torch.device("cpu"), False, False, [HPU_ERGO_STRICT_THINKING, "user.mod:Proc"])
