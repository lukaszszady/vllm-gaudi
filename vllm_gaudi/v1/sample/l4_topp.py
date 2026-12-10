# SPDX-License-Identifier: Apache-2.0
"""Llama-4 POC: top-p sampling without sorting the vocabulary (VLLM_L4_TOPP_TOPK=K).

vLLM's native top-p (the path the HPU takes) sorts the whole vocabulary of every row: for batch 8 and the
202048-token vocabulary of Llama 4 that is ~1.8 ms of device time per decode step (the sort alone ~0.56 ms),
against ~0.13 ms for greedy sampling. With VLLM_L4_TOPP_TOPK=K the nucleus is taken from the K largest logits
instead: probabilities are normalized over the full vocabulary, a token is kept while the probability mass of
the strictly higher-ranked tokens is below top_p (the same rule as the reference cumsum over the ascending sort),
and everything else is masked. The nucleus is identical to the reference whenever it has at most K tokens,
i.e. whenever the top-K mass reaches top_p; otherwise it is truncated to the K tokens.
VLLM_L4_TOPP_CHECK=1 counts such rows (with a device sync per call, for checking runs only).
Rows with top_p >= 1 and batches with top-k are left to the reference implementation.
"""
import os

import torch

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

TOPK = int(os.environ.get("VLLM_L4_TOPP_TOPK", "0"))
CHECK = os.environ.get("VLLM_L4_TOPP_CHECK", "0") == "1"
_stats = {"calls": 0, "rows": 0, "truncated": 0}


def _make(orig):

    def apply_top_k_top_p(logits, k, p, *args, **kwargs):
        if p is None or k is not None or logits.shape[-1] <= TOPK:
            return orig(logits, k, p, *args, **kwargs)
        vals, idx = logits.topk(TOPK, dim=-1)
        m = vals[:, :1]
        lse = torch.log(torch.exp(logits - m).sum(dim=-1, keepdim=True))
        probs = torch.exp(vals - m - lse)
        above = torch.cumsum(probs, dim=-1) - probs
        pc = p.to(probs.dtype).unsqueeze(1)
        kept = vals.masked_fill(above >= pc, -float("inf"))
        out = torch.full_like(logits, -float("inf")).scatter_(-1, idx, kept)
        if CHECK:
            # bool sums are unreliable on HPU: count in int32
            topp_rows = (p < 1).to(torch.int32)
            trunc = (probs.sum(dim=-1) < p.to(probs.dtype)).to(torch.int32) * topp_rows
            _stats["calls"] += 1
            _stats["rows"] += int(topp_rows.sum().item())
            _stats["truncated"] += int(trunc.sum().item())
            if _stats["calls"] % 500 == 0:
                logger.info("L4 top-p top-%d: %d calls, %d top-p rows, %d with the top-K mass below top_p", TOPK,
                            _stats["calls"], _stats["rows"], _stats["truncated"])
        return torch.where(pc >= 1, logits, out)

    return apply_top_k_top_p


def install() -> None:
    if TOPK <= 0:
        return
    import vllm_gaudi.v1._vendored.sample.ops.topk_topp_sampler as mod
    if getattr(mod.apply_top_k_top_p, "_l4_topp", False):
        return
    new = _make(mod.apply_top_k_top_p)
    new._l4_topp = True
    mod.apply_top_k_top_p = new
    logger.info("L4 top-p: nucleus from the top %d logits (check=%s)", TOPK, CHECK)
