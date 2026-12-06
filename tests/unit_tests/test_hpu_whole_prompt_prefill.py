# SPDX-License-Identifier: Apache-2.0
"""VLLM_WHOLE_PROMPT_PREFILL rule of HPUAsyncScheduler."""

import pytest
import torch

from vllm.config import (CacheConfig, DeviceConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (AttentionSpec, KVCacheConfig, KVCacheGroup)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

import vllm_gaudi.envs as gaudi_envs
from vllm_gaudi.v1.core.sched.hpu_async_scheduler import HPUAsyncScheduler

BLOCK_SIZE = 16
NSEQ = 8
MML = 2048


def _scheduler(cls, max_num_batched_tokens=1024, max_model_len=MML, long_prefill_token_threshold=0):
    model_config = ModelConfig(model="facebook/opt-125m",
                               dtype="float16",
                               seed=42,
                               skip_tokenizer_init=True,
                               max_model_len=max_model_len)
    scheduler_config = SchedulerConfig(max_num_seqs=NSEQ,
                                       max_num_batched_tokens=max_num_batched_tokens,
                                       max_model_len=max_model_len,
                                       long_prefill_token_threshold=long_prefill_token_threshold,
                                       enable_chunked_prefill=True,
                                       async_scheduling=True,
                                       is_encoder_decoder=False,
                                       watermark=0.0)
    cache_config = CacheConfig(block_size=BLOCK_SIZE, cache_dtype="auto", enable_prefix_caching=False)
    vllm_config = VllmConfig(scheduler_config=scheduler_config,
                             model_config=model_config,
                             cache_config=cache_config,
                             device_config=DeviceConfig("cpu"),
                             parallel_config=ParallelConfig())
    num_blocks = 1024
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({
                "layer":
                FullAttentionManager.layer_config(
                    AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32))
            })
        ],
    )
    cache_config.num_gpu_blocks = num_blocks
    return cls(vllm_config=vllm_config,
               kv_cache_config=kv_cache_config,
               block_size=BLOCK_SIZE,
               collect_stats=True,
               structured_output_manager=StructuredOutputManager(vllm_config))


def _requests(num_tokens, prefix, max_tokens=24):
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
    params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    params.update_from_generation_config({}, 50256)
    value = abs(hash((prefix, num_tokens))) % 97 + 1
    return Request(request_id=prefix,
                   prompt_token_ids=[value] * num_tokens,
                   sampling_params=params,
                   pooling_params=None,
                   block_hasher=hasher)


def _add(sched, *specs):
    for prefix, n in specs:
        sched.add_request(_requests(n, prefix))


def _run(sched, steps):
    return [dict(sched.schedule().num_scheduled_tokens) for _ in range(steps)]


@pytest.fixture
def whole_prompt(monkeypatch):

    def _set(value):
        if value is None:
            monkeypatch.delenv("VLLM_WHOLE_PROMPT_PREFILL", raising=False)
        else:
            monkeypatch.setenv("VLLM_WHOLE_PROMPT_PREFILL", value)

    return _set


@pytest.mark.parametrize("specs", [
    (("a", 500), ("b", 500), ("c", 990)),
    (("a", 30), ("b", 50), ("c", 470)),
    (("a", 500), ("b", 33), ("c", 390)),
    (("a", 200), ("b", 333), ("c", 444), ("d", 555)),
])
def test_gate_off_matches_base_scheduler(whole_prompt, specs):
    whole_prompt(None)
    hpu = _scheduler(HPUAsyncScheduler)
    base = _scheduler(AsyncScheduler)
    _add(hpu, *specs)
    _add(base, *specs)
    assert _run(hpu, 4) == _run(base, 4)


@pytest.mark.parametrize(("value", "expected"), [("0", False), ("2", False), ("abc", False), ("1.5", False),
                                                 ("", False), ("1", True), ("true", True), ("TRUE", True)])
def test_gate_parse(whole_prompt, value, expected):
    whole_prompt(value)
    assert gaudi_envs.VLLM_WHOLE_PROMPT_PREFILL is expected
    whole_prompt(None)


def test_fresh_step_full_prompts_never_deferred(whole_prompt):
    """A fresh step that fits the whole prompts takes them all, gate on or off."""
    for env in ("1", None):
        whole_prompt(env)
        sched = _scheduler(HPUAsyncScheduler)
        _add(sched, ("r0", 300), ("r1", 500))
        assert _run(sched, 1) == [{"r0": 300, "r1": 500}]


def test_third_prompt_tail_head_chunk_deferred(whole_prompt):
    """A step carrying two whole prefills leaves a head-chunk-sized remainder; off the third
    prompt takes it and needs a final pass, on it waits for a whole step."""
    whole_prompt(None)
    off = _scheduler(HPUAsyncScheduler)
    _add(off, ("r0", 300), ("r1", 500), ("r2", 500))
    assert _run(off, 2) == [{"r0": 300, "r1": 500, "r2": 224}, {"r0": 1, "r1": 1, "r2": 276}]
    whole_prompt("1")
    on = _scheduler(HPUAsyncScheduler)
    _add(on, ("r0", 300), ("r1", 500), ("r2", 500))
    assert _run(on, 2) == [{"r0": 300, "r1": 500}, {"r0": 1, "r1": 1, "r2": 500}]


def test_prompt_exceeding_leftover_budget_deferred(whole_prompt):
    """A 1014 prompt fits 1014 - 8 into the step the first one leaves; off it takes that 10-token
    head plus a 1004 tail pass, on it is deferred and prefilled whole next step."""
    whole_prompt(None)
    off = _scheduler(HPUAsyncScheduler)
    _add(off, ("r0", 1014), ("r1", 1014))
    assert _run(off, 2) == [{"r0": 1014, "r1": 10}, {"r0": 1, "r1": 1004}]
    whole_prompt("1")
    on = _scheduler(HPUAsyncScheduler)
    _add(on, ("r0", 1014), ("r1", 1014))
    assert _run(on, 2) == [{"r0": 1014}, {"r0": 1, "r1": 1014}]


def test_long_prompt_continuation_not_broken(whole_prompt):
    """The running continuation of a long prompt is never deferred; a waiting whole prompt starts
    once a step holds it whole."""
    whole_prompt("1")
    sched = _scheduler(HPUAsyncScheduler)
    _add(sched, ("r0", 1500), ("w", 900))
    steps = _run(sched, 3)
    assert [d.get("r0") for d in steps] == [1024, 476, 1]
    assert not any("w" in d for d in steps[:2])
    assert steps[2] == {"r0": 1, "w": 900}


def test_split_shape_prompt_fitting_fresh_step_scheduled(whole_prompt):
    """A new prompt that fits whole into the step (num_new_tokens == remaining)
    is scheduled in place even with the gate on; only a split is deferred."""
    for env in ("1", None):
        whole_prompt(env)
        sched = _scheduler(HPUAsyncScheduler)
        _add(sched, ("a", 500), ("s", 324))
        assert _run(sched, 1) == [{"a": 500, "s": 324}]


def test_threshold_split_prompt_matches_off_schedule(whole_prompt):
    """With long_prefill_token_threshold=300 a 600 prompt is split from the first step by the
    threshold, not the step budget; the whole-prompt rule must not defer such a split, so the
    schedule equals the gate-off one."""
    for env in ("1", None):
        whole_prompt(env)
        sched = _scheduler(HPUAsyncScheduler, long_prefill_token_threshold=300)
        _add(sched, ("a", 600), ("b", 600))
        assert _run(sched, 4) == [{"a": 300, "b": 300}, {"a": 300, "b": 300}, {"a": 1, "b": 1}, {"a": 1, "b": 1}]


def test_waiting_prompts_deferred_behind_long_prefill(whole_prompt):
    """A whole prompt and a shorter prompt waiting behind a long prefill: the gate-off step feeds
    both a head chunk, the gate defers both once so the next step runs the whole prompt full and
    the shorter one takes the remainder."""
    whole_prompt(None)
    off = _scheduler(HPUAsyncScheduler)
    _add(off, ("r0", 800), ("x1", 500), ("L", 758))
    assert _run(off, 3) == [{"r0": 800, "x1": 224}, {"r0": 1, "x1": 276, "L": 747}, {"r0": 1, "x1": 1, "L": 11}]
    whole_prompt("1")
    on = _scheduler(HPUAsyncScheduler)
    _add(on, ("r0", 800), ("x1", 500), ("L", 758))
    assert _run(on, 3) == [{"r0": 800}, {"r0": 1, "x1": 500, "L": 523}, {"r0": 1, "x1": 1, "L": 235}]


def test_deferral_mark_pruned_when_request_left(whole_prompt):
    """A once-deferred request that is aborted keeps a stale deferral mark until the next
    schedule, which drops it; the mark never survives the request."""
    whole_prompt("1")
    sched = _scheduler(HPUAsyncScheduler)
    _add(sched, ("a", 2500), ("s", 150))
    assert _run(sched, 2) == [{"a": 1024}, {"a": 1023}]
    assert sched._wpp_waiting_defs == {"s"}
    _add(sched, ("t2", 300))
    sched.finish_requests(["s"], RequestStatus.FINISHED_ABORTED)
    assert sched._wpp_waiting_defs == {"s"}
    assert _run(sched, 2) == [{"t2": 300}, {"t2": 1}]
    assert sched._wpp_waiting_defs == set()


def test_split_shape_prompt_longer_than_fresh_step(whole_prompt):
    """A split chunk whose remaining prompt (500) exceeds a fresh step (512 - 8) is chunked, not
    deferred, with the gate on or off."""
    for env in ("1", None):
        whole_prompt(env)
        sched = _scheduler(HPUAsyncScheduler, max_num_batched_tokens=512)
        _add(sched, ("r0", 600), ("m", 600))
        assert _run(sched, 5) == [{
            "r0": 512
        }, {
            "r0": 88,
            "m": 424
        }, {
            "r0": 1,
            "m": 176
        }, {
            "r0": 1,
            "m": 1
        }, {
            "r0": 1,
            "m": 1
        }]


def test_prompt_fitting_whole_next_to_continuation_not_deferred(whole_prompt):
    """A whole prompt that fits the leftover budget is scheduled in place even when running
    continuations are in flight."""
    whole_prompt("1")
    sched = _scheduler(HPUAsyncScheduler, max_num_batched_tokens=300)
    _add(sched, ("r0", 100), ("r1", 300), ("p", 33))
    assert _run(sched, 2) == [{"r0": 100, "r1": 200}, {"r0": 1, "r1": 100, "p": 33}]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--noconftest", "-p", "no:cacheprovider"])
