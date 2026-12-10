# SPDX-License-Identifier: Apache-2.0
"""Llama-4 POC: sampling on the vocabulary shards of the TP ranks (VLLM_L4_DIST_SAMPLE=K).

The reference decode step all-gathers the logits of the vocabulary-parallel lm_head ([8, 202048] bf16, ~0.5 ms of
device time) and then sorts the whole vocabulary of every row for top-p (~1.5 ms). Here every rank keeps its
logits shard, takes its K largest (temperature-scaled) logits together with the shard's max and sum of exponents,
and all-gathers only those ([B, 2K + 2] fp32). Every rank then has the same candidates and computes:
  greedy  the largest candidate, ties broken by the smallest vocabulary index: the reference argmax.
  top-p   probabilities over the full vocabulary (the global sum of exponents comes from the shard sums), the
          reference rule (a token is kept while the probability mass of the higher-ranked tokens is below top_p),
          and an exponential race over the kept tokens: the same distribution as the reference sampler, other
          random numbers. Exact as long as the nucleus is within the candidates: every token above the largest
          K-th shard value is a candidate; VLLM_L4_DIST_SAMPLE_CHECK=1 counts the rows where the nucleus reaches
          below that value (with a device sync, for checking runs only).
Batches that need the full logits (penalties, logprobs, top-k, rows without top-p, per-request generators,
active logits processors, structured output, prompt logprobs, speculative decoding) all-gather them as before
and take the reference sampler.
"""
import os

import torch

from vllm_gaudi.extension.logger import logger as init_logger

K = int(os.environ.get("VLLM_L4_DIST_SAMPLE", "0"))
CHECK = os.environ.get("VLLM_L4_DIST_SAMPLE_CHECK", "0") == "1"
GRAPH = os.environ.get("VLLM_L4_DIST_SAMPLE_GRAPH", "0") == "1"

logger = init_logger()

_EPS = 1e-5
# local_ok: compute_logits may skip the all-gather; shard: (vocab start, valid columns, vocab size, columns)
_state = {"local_ok": True, "shard": None}
_stats = {"calls": 0, "dist": 0, "fallback": 0, "rows": 0, "truncated": 0}


def _procs_inactive(md) -> bool:
    for p in md.logitsprocs.all:
        name = type(p).__name__
        if name == "MinPLogitsProcessor":
            if getattr(p, "min_p_count", 1):
                return False
        elif name == "LogitBiasLogitsProcessor":
            if getattr(p, "biases", True):
                return False
        elif name == "MinTokensLogitsProcessor":
            if getattr(p, "min_toks", True):
                return False
        else:
            return False
    return True


def _eligible(runner, md) -> bool:
    ib = runner.input_batch
    if md.top_k is not None or not md.no_penalties or md.max_num_logprobs is not None or md.logprob_token_ids:
        return False
    if md.allowed_token_ids_mask is not None or md.bad_words_token_ids or md.generators:
        return False
    if not md.all_greedy and (md.top_p is None or ib.top_k_reqs or (ib.random_reqs - ib.top_p_reqs)):
        return False
    return _procs_inactive(md)


def local_pack(local: torch.Tensor, md, shard, k: int) -> torch.Tensor:
    """[B, 2k (+2)]: the k largest scaled logits of this shard, their vocabulary ids, max and sum of exponents."""
    start, valid, _, cols = shard
    x = local.to(torch.float32)
    if valid < cols:
        x[:, valid:] = -float("inf")
    if not md.all_greedy:
        t = md.temperature
        if not md.all_random:
            t = torch.where(t < _EPS, 1.0, t)
        x = x / t.unsqueeze(1)
    vals, idx = x.topk(k, dim=-1)
    parts = [vals, (idx + start).to(torch.float32)]
    if not md.all_greedy:
        m = vals[:, :1]
        parts += [m, torch.exp(x - m).sum(dim=-1, keepdim=True)]
    return torch.cat(parts, dim=1)


def dist_sample(local: torch.Tensor, md, shard) -> torch.Tensor:
    from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
    k = 1 if md.all_greedy else K
    if GRAPH and not CHECK:
        return _dist_sample_graph(local, md, shard, k)
    tp = get_tensor_model_parallel_world_size()
    g = tensor_model_parallel_all_gather(local_pack(local, md, shard, k), dim=-1).view(local.shape[0], tp, -1)
    return sample_gathered(g, md, k)


class _DistSampleModule(torch.nn.Module):
    """The shard-wise sampling of one kind of batch (all greedy / all random / mixed) as a module, so that it runs as
    an HPU graph (VLLM_L4_DIST_SAMPLE_GRAPH=1): one replay instead of building ~30 lazy ops on the Python thread."""

    def __init__(self, shard, k, all_greedy, all_random):
        super().__init__()
        self.shard, self.k, self.all_greedy, self.all_random = shard, k, all_greedy, all_random

    def forward(self, local, temperature, top_p):
        from types import SimpleNamespace
        from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
        md = SimpleNamespace(all_greedy=self.all_greedy,
                             all_random=self.all_random,
                             temperature=temperature,
                             top_p=top_p)
        tp = get_tensor_model_parallel_world_size()
        g = tensor_model_parallel_all_gather(local_pack(local, md, self.shard, self.k),
                                             dim=-1).view(local.shape[0], tp, -1)
        return sample_gathered(g, md, self.k)


_graphs: dict = {}


def _dist_sample_graph(local, md, shard, k):
    import habana_frameworks.torch as htorch
    key = (bool(md.all_greedy), bool(md.all_random), tuple(local.shape), k)
    mod = _graphs.get(key)
    if mod is None:
        mod = htorch.hpu.wrap_in_hpu_graph(_DistSampleModule(shard, k, key[0], key[1]), disable_tensor_cache=True)
        _graphs[key] = mod
        logger.info("L4 dist sampling: HPU graph for %s", key)
    b = local.shape[0]
    temperature = md.temperature if md.temperature is not None else torch.ones(b, device=local.device)
    top_p = md.top_p if md.top_p is not None else torch.ones(b, device=local.device)
    return mod(local, temperature, top_p)


def sample_gathered(g: torch.Tensor, md, k: int) -> torch.Tensor:
    B, tp = g.shape[0], g.shape[1]
    cv = g[:, :, :k].reshape(B, tp * k)
    ci = g[:, :, k:2 * k].reshape(B, tp * k)
    best = cv.max(dim=1, keepdim=True).values
    # int32 tokens: the async-scheduling input buffer is int32, and an int64 made by a cast on the device fails the
    # non-blocking copy to the host under PT_ENABLE_INT64_SUPPORT=0 ("inplace update to inference tensor").
    greedy = torch.where(cv == best, ci, float(1 << 30)).min(dim=1).values.to(torch.int32)
    if md.all_greedy:
        return greedy.unsqueeze(-1)
    mr, sr = g[:, :, 2 * k], g[:, :, 2 * k + 1]
    M = mr.max(dim=1, keepdim=True).values
    Z = (sr * torch.exp(mr - M)).sum(dim=1, keepdim=True)
    sv, order = cv.sort(dim=1, descending=True)
    si = torch.gather(ci, 1, order)
    probs = torch.exp(sv - M) / Z
    above = torch.cumsum(probs, dim=1) - probs
    keep = above < md.top_p.to(torch.float32).unsqueeze(1)
    keep[:, 0] = True
    w = torch.where(keep, probs, 0.0)
    q = torch.empty_like(w).exponential_()
    tok = torch.gather(si, 1, (w / q).argmax(dim=1, keepdim=True)).squeeze(1).to(torch.int32)
    if CHECK:
        tau = g[:, :, k - 1].max(dim=1, keepdim=True).values
        covered = torch.where(sv > tau, probs, 0.0).sum(dim=1)
        rows = (md.temperature >= _EPS).to(torch.int32)
        _stats["rows"] += int(rows.sum().item())
        _stats["truncated"] += int(((covered < md.top_p.to(torch.float32)).to(torch.int32) * rows).sum().item())
    if not md.all_random:
        tok = torch.where(md.temperature < _EPS, greedy, tok)
    return tok.unsqueeze(-1)


def install() -> None:
    if K <= 0:
        return
    import habana_frameworks.torch as htorch
    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.model_executor.layers import logits_processor as lp
    from vllm.v1.outputs import SamplerOutput
    from vllm_gaudi.v1.worker import hpu_model_runner as hmr

    orig_get_logits = lp.LogitsProcessor._get_logits

    def _get_logits(self, hidden_states, lm_head, embedding_bias, skip_gather=False):
        if _state["local_ok"] and not skip_gather and getattr(lm_head, "tp_size", 1) > 1:
            si = lm_head.shard_indices
            _state["shard"] = (si.org_vocab_start_index, si.org_vocab_end_index - si.org_vocab_start_index,
                               self.org_vocab_size, lm_head.num_embeddings_per_partition)
            return orig_get_logits(self, hidden_states, lm_head, embedding_bias, skip_gather=True)
        return orig_get_logits(self, hidden_states, lm_head, embedding_bias, skip_gather)

    lp.LogitsProcessor._get_logits = _get_logits

    R = hmr.HPUModelRunner
    orig_run = R._run_sampling

    def _run_sampling(self, batch_changed, logits_device, request_ids=None, pad_to=None, logits_requests=None):
        shard = _state["shard"]
        if shard is None or logits_device.shape[-1] != shard[3] or shard[3] == shard[2]:
            return orig_run(self, batch_changed, logits_device, request_ids, pad_to, logits_requests)
        htorch.core.mark_step()
        self.input_batch.update_async_output_token_ids(self._async_spec_prev_num_slots())
        md = self._prepare_sampling(batch_changed, request_ids, pad_to, logits_requests)
        _stats["calls"] += 1
        if _eligible(self, md):
            _stats["dist"] += 1
            out = SamplerOutput(sampled_token_ids=dist_sample(logits_device, md, shard), logprobs_tensors=None)
        else:
            _stats["fallback"] += 1
            full = tensor_model_parallel_all_gather(logits_device)[..., :shard[2]]
            if md.logprob_token_ids is not None:
                out = self.eager_sampler(logits=full, sampling_metadata=md)
            else:
                out = self.sampler(logits=full, sampling_metadata=md)
            out = SamplerOutput(sampled_token_ids=out.sampled_token_ids.to(torch.int32),
                                logprobs_tensors=out.logprobs_tensors)
        htorch.core.mark_step()
        if _stats["calls"] % 2000 == 0:
            logger.info("L4 dist sampling (K=%d): %s", K, _stats)
        return out, md

    R._run_sampling = _run_sampling

    def _full_logits(fn):

        def wrapped(self, *args, **kwargs):
            prev = _state["local_ok"]
            _state["local_ok"] = False
            try:
                return fn(self, *args, **kwargs)
            finally:
                _state["local_ok"] = prev

        return wrapped

    orig_sample_tokens = R.sample_tokens
    full_sample_tokens = _full_logits(orig_sample_tokens)

    def sample_tokens(self, grammar_output):
        if grammar_output is not None or getattr(self, "speculative_config", None):
            return full_sample_tokens(self, grammar_output)
        return orig_sample_tokens(self, grammar_output)

    R.sample_tokens = sample_tokens
    if hasattr(R, "_get_prompt_logprobs_dict"):
        R._get_prompt_logprobs_dict = _full_logits(R._get_prompt_logprobs_dict)
    logger.info("L4 dist sampling: %d candidates per rank (check=%s)", K, CHECK)
