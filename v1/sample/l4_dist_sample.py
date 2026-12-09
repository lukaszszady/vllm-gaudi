# SPDX-License-Identifier: Apache-2.0
import torch
import torch.distributed as dist
from typing import Optional, Tuple, List
import vllm_gaudi.envs as envs

def _eligible(
    runner,
    sampling_params,
    thinking_budget_state_holder=None
) -> bool:
    # Fallback if thinking budget is active
    if thinking_budget_state_holder is not None and thinking_budget_state_holder.tracked_requests:
        return False

    # Distributed sampling is only eligible for basic sampling (no penalties/bad_words)
    if sampling_params.presence_penalty != 0.0 or \
       sampling_params.frequency_penalty != 0.0 or \
       sampling_params.bad_words is not None:
        return False

    return True

def distributed_sample(
    logits: torch.Tensor,
    sampling_params,
    k_candidates: int,
    check_nucleus: bool = False
) -> Tuple[torch.Tensor, bool]:
    """
    Distributed sampling implementation.
    Returns (sampled_tokens, fallback_required).
    """
    num_seqs = logits.shape[0]
    
    # 1. Local Top-K
    local_topk_vals, local_topk_idx = torch.topk(logits, k=k_candidates, dim=-1)

    # 2. Gather candidates from all ranks
    world_size = dist.get_world_size()
    
    all_vals_list = [torch.zeros_like(local_topk_vals) for _ in range(world_size)]
    dist.all_gather(all_vals_list, local_topk_vals)
    all_candidates_vals = torch.cat(all_vals_list, dim=-1)

    all_idx_list = [torch.zeros_like(local_topk_idx) for _ in range(world_size)]
    dist.all_gather(all_idx_list, local_topk_idx)
    all_candidates_idx = torch.cat(all_idx_list, dim=-1)

    # 3. Global Top-K from gathered candidates
    global_topk_vals, global_topk_pos = torch.topk(all_candidates_vals, k=k_candidates, dim=-1)
    global_topk_vocab_idx = torch.gather(all_candidates_idx, -1, global_topk_pos)

    # 4. Accuracy: Nucleus (Top-P) check
    if check_nucleus and sampling_params.top_p < 1.0:
        # To be exactly correct, we must check if the mass of the gathered top-K is >= top_p
        # relative to the full vocabulary distribution.
        local_sum = torch.sum(torch.exp(logits), dim=-1)
        global_sum = torch.zeros_like(local_sum)
        dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
        
        global_probs_reduced = torch.exp(global_topk_vals) / global_sum.unsqueeze(-1)
        total_mass_covered = torch.sum(global_probs_reduced, dim=-1)
        
        if torch.any(total_mass_covered < sampling_params.top_p):
            return torch.empty(0, device=logits.device, dtype=torch.long), True

    # 5. Perform Sampling
    # We sample from the reduced set. Relative probabilities are the same as full vocab.
    probs = torch.softmax(global_topk_vals, dim=-1)
    
    if sampling_params.top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        
        mask_sorted = torch.cat([
            torch.ones((probs.shape[0], 1), device=probs.device, dtype=torch.bool),
            cum_probs[:, :-1] < sampling_params.top_p
        ], dim=-1)
        
        mask = torch.zeros_like(probs, dtype=torch.bool)
        mask.scatter_(1, sorted_indices, mask_sorted)
        probs = torch.where(mask, probs, torch.tensor(0.0, device=probs.device))
        probs = probs / probs.sum(dim=-1, keepdim=True)

    sampled_pos = torch.multinomial(probs, num_samples=1).squeeze(-1)
    sampled_tokens = torch.gather(global_topk_vocab_idx, -1, sampled_pos.unsqueeze(-1)).squeeze(-1)

    return sampled_tokens, False

def distributed_greedy(logits: torch.Tensor) -> torch.Tensor:
    # Greedy: global max. If ties, lowest ID wins.
    num_seqs = logits.shape[0]
    local_max, local_idx = torch.max(logits, dim=-1)
    
    all_max_list = [torch.zeros_like(local_max) for _ in range(dist.get_world_size())]
    dist.all_gather(all_max_list, local_max)
    all_max = torch.stack(all_max_list, dim=-1)

    all_idx_list = [torch.zeros_like(local_idx) for _ in range(dist.get_world_size())]
    dist.all_gather(all_idx_list, local_idx)
    all_idx = torch.stack(all_idx_list, dim=-1)
    
    global_max, _ = torch.max(all_max, dim=-1)
    
    shard_size = logits.shape[-1]
    world_size = dist.get_world_size()
    ranks = torch.arange(world_size, device=logits.device) * shard_size
    global_indices = all_idx + ranks
    
    mask = (all_max == global_max.unsqueeze(-1))
    masked_indices = torch.where(mask, global_indices, torch.tensor(float('inf'), device=logits.device).to(global_indices.dtype))
    
    global_best_idx = torch.min(masked_indices, dim=-1)[0]
    
    return global_best_idx
