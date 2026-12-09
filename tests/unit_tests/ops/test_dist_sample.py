# SPDX-License-Identifier: Apache-2.0
import torch
import torch.distributed as dist
import pytest
from typing import Optional, List
from vllm_gaudi.v1.sample import l4_dist_sample
from dataclasses import dataclass


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    bad_words: Optional[List[List[int]]] = None

def setup_dist():
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    return dist.get_rank(), dist.get_world_size()

def test_distributed_greedy():
    rank, world_size = setup_dist()
    num_seqs = 2
    shard_size = 10
    logits = torch.randn(num_seqs, shard_size).to("cpu")
    
    # Force a global max and a tie
    # Rank 0: seq 0 max at idx 1, seq 1 max at idx 2
    # Rank 1: seq 0 max at idx 1 (tie), seq 1 max at idx 5
    if rank == 0:
        logits[0, 1] = 10.0
        logits[1, 2] = 10.0
    elif rank == 1:
        logits[0, 1] = 10.0 # Tie with rank 0
        logits[1, 5] = 10.0 # Global winner
    
    res = l4_dist_sample.distributed_greedy(logits)
    
    # seq 0: tie at global indices (0*10+1=1) and (1*10+1=11). Lowest ID = 1.
    # seq 1: global indices (0*10+2=2) and (1*10+5=15). Max is 10.0 for both. Lowest ID = 2.
    # Wait, in my setup both are 10.0. So seq 1 should be 2.
    
    expected = torch.tensor([1, 2], dtype=torch.long)
    torch.testing.assert_close(res, expected)

def test_distributed_sample_accuracy():
    rank, world_size = setup_dist()
    num_seqs = 1
    shard_size = 100
    logits = torch.randn(num_seqs, shard_size).to("cpu")
    params = SamplingParams(temperature=1.0, top_p=0.9)
    
    # Test that it returns tokens or fallback
    tokens, fallback = l4_dist_sample.distributed_sample(
        logits, params, k_candidates=10, check_nucleus=True
    )
    
    if not fallback:
        assert tokens.shape == (num_seqs,)
    else:
        assert tokens.numel() == 0

def test_distributed_sample_fallback():
    rank, world_size = setup_dist()
    num_seqs = 1
    shard_size = 10
    logits = torch.randn(num_seqs, shard_size).to("cpu")
    # Very low k_candidates and high top_p to force fallback
    params = SamplingParams(temperature=1.0, top_p=0.99)
    
    tokens, fallback = l4_dist_sample.distributed_sample(
        logits, params, k_candidates=1, check_nucleus=True
    )
    # With k=1 and top_p=0.99 on a flat distribution, it MUST fallback
    # unless it's a very peaked distribution.
    # To guarantee fallback, use a flat distribution.
    logits.fill_(1.0)
    tokens, fallback = l4_dist_sample.distributed_sample(
        logits, params, k_candidates=1, check_nucleus=True
    )
    assert fallback is True

def test_eligible():
    class Runner:
        def __init__(self):
            self.thinking_budget_state_holder = None
            
    runner = Runner()
    params = SamplingParams()
    
    # Basic eligible
    assert l4_dist_sample._eligible(runner, params) is True
    
    # Penalties ineligible
    params.presence_penalty = 0.1
    assert l4_dist_sample._eligible(runner, params) is False
    
    # Thinking budget ineligible
    params.presence_penalty = 0.0
    class Budget:
        tracked_requests = [1]
    runner.thinking_budget_state_holder = Budget()
    assert l4_dist_sample._eligible(runner, params) is False

if __name__ == "__main__":
    # This allows running with torchrun
    pytest.main([__file__])
