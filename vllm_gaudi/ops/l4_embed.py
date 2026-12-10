# SPDX-License-Identifier: Apache-2.0
"""Llama4 POC: replicated input embedding (VLLM_L4_EMBED_REPLICATED=1).

The vocabulary-parallel embedding gives each rank 1/TP of the table, masks the tokens of the other shards and
all-reduces [tokens, hidden]: one of the collectives of a decode step. With the whole table on every rank
(disable_tp, +1.8 GB per rank for Llama-4-Maverick) the lookup needs no collective. The result is the same bits:
the all-reduce adds one non-zero shard to zeros.
"""
import os

_installed = False


def install():
    global _installed
    if _installed or os.environ.get("VLLM_L4_EMBED_REPLICATED", "0").lower() not in ("1", "true"):
        return
    _installed = True
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe

    orig_init = vpe.VocabParallelEmbedding.__init__

    # LlamaModel builds embed_tokens without a prefix; the lm_head is the only other vocabulary-parallel layer.
    def init(self, *args, **kwargs):
        if not isinstance(self, vpe.ParallelLMHead):
            kwargs["disable_tp"] = True
        orig_init(self, *args, **kwargs)

    vpe.VocabParallelEmbedding.__init__ = init
