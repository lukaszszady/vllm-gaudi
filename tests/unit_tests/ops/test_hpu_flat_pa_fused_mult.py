# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test the fused-mult and staged variants of the flat-PA attention.
The fused-mult path moves the rescale multiplication inside the adjustment kernel.
The staged path uses a two-stage sum-max reduction before the adjustment.
Both require the fused_block_softmax_adjustment kernel and a 5D attention tensor."""

from types import SimpleNamespace

import pytest
import torch
import habana_frameworks.torch as htorch  # noqa: F401

import vllm_gaudi.extension.ops as ops
import vllm_gaudi.extension.utils as ext_utils
from vllm_gaudi.extension.kernels import block_softmax_adjustment

Q_HEADS, KV_HEADS, HEAD_SIZE, BLOCK_SIZE = 8, 2, 64, 16
SEQ_BLOCKS = [1, 2, 6]
PAD_BLOCKS = 2


def reference(query, keys, values, scale):
    """query [H, D], keys/values [L, Hkv, D] -> [H, D], fp32 softmax."""
    keys = keys.repeat_interleave(Q_HEADS // KV_HEADS, 1).transpose(0, 1)
    values = values.repeat_interleave(Q_HEADS // KV_HEADS, 1).transpose(0, 1)
    scores = torch.einsum("hd,hld->hl", query, keys) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hl,hld->hd", probs, values)


@pytest.mark.parametrize("fp32_softmax", [False, True])
@pytest.mark.parametrize("staged", [False, True])
def test_flat_pa_fused_mult_staged(monkeypatch, fp32_softmax, staged):
    assert block_softmax_adjustment() is not None, "block_softmax_adjustment kernel is not available"

    torch.manual_seed(0)
    dtype, device = torch.bfloat16, "hpu"
    scale = HEAD_SIZE**-0.5
    batch_size = len(SEQ_BLOCKS)
    num_real = sum(SEQ_BLOCKS)
    num_cache_blocks = num_real + 1
    pad_block_id = num_real

    key_cache = torch.randn(num_cache_blocks * BLOCK_SIZE, KV_HEADS, HEAD_SIZE).to(dtype)
    value_cache = torch.randn(num_cache_blocks * BLOCK_SIZE, KV_HEADS, HEAD_SIZE).to(dtype)
    query = torch.randn(batch_size, Q_HEADS, HEAD_SIZE).to(dtype)

    block_ids = torch.randperm(num_real).tolist()
    block_list, block_groups, block_usage = [], [], []
    offset = 0
    for seq, num_blocks in enumerate(SEQ_BLOCKS):
        block_list += block_ids[offset:offset + num_blocks]
        offset += num_blocks
        block_groups += [seq] * num_blocks
        block_usage += [BLOCK_SIZE] * (num_blocks - 1) + [BLOCK_SIZE // 2 + seq]
    block_list += [pad_block_id] * PAD_BLOCKS
    block_groups += [-1] * PAD_BLOCKS
    block_usage += [1] * PAD_BLOCKS

    block_mapping = torch.zeros(len(block_groups), batch_size)
    for idx, seq in enumerate(block_groups):
        if seq >= 0:
            block_mapping[idx, seq] = 1.0
    unused_slots = torch.arange(BLOCK_SIZE).view(1, -1) >= torch.tensor(block_usage).view(-1, 1)
    block_bias = torch.zeros(len(block_usage), BLOCK_SIZE).masked_fill_(unused_slots, float("-inf"))

    def fetch(cache, blocks, **kwargs):
        return cache.index_select(0, blocks)

    def run_flat_pa(f_mult, stg):
        run_config = SimpleNamespace(fused_block_softmax=True,
                                     fused_block_softmax_adjustment=True,
                                     fp32_softmax=fp32_softmax,
                                     pa_fused_mult=f_mult,
                                     pa_staged=stg,
                                     per_token_kv_scaling_support=False)
        monkeypatch.setattr(ops, "get_config", lambda: run_config)
        monkeypatch.setattr(ext_utils, "get_config", lambda: run_config)

        return ops.flat_pa(query=query.view(batch_size, 1, -1).to(device),
                           key_cache=key_cache.to(device),
                           value_cache=value_cache.to(device),
                           block_list=torch.tensor(block_list, device=device),
                           block_mapping=block_mapping.to(dtype).to(device),
                           block_bias=block_bias.to(dtype).to(device),
                           block_groups=torch.tensor(block_groups, device=device),
                           block_size=BLOCK_SIZE,
                           scale=scale,
                           matmul_qk_op=torch.matmul,
                           position_bias=None,
                           matmul_av_op=torch.matmul,
                           batch2block_matmul_op=torch.matmul,
                           block2batch_matmul_op=torch.matmul,
                           keys_fetch_func=fetch,
                           values_fetch_func=fetch,
                           sinks=None,
                           k_scales=None,
                           v_scales=None)

    out_var = run_flat_pa(True, staged).cpu().float().view(batch_size, Q_HEADS, HEAD_SIZE)
    out_stock = run_flat_pa(False, False).cpu().float().view(batch_size, Q_HEADS, HEAD_SIZE)

    k_blocks = key_cache.float().view(-1, BLOCK_SIZE, KV_HEADS, HEAD_SIZE)
    v_blocks = value_cache.float().view(-1, BLOCK_SIZE, KV_HEADS, HEAD_SIZE)
    for seq in range(batch_size):
        idxs = [i for i, g in enumerate(block_groups) if g == seq]
        keys = torch.cat([k_blocks[block_list[i], :block_usage[i]] for i in idxs])
        values = torch.cat([v_blocks[block_list[i], :block_usage[i]] for i in idxs])
        expected = reference(query[seq].float(), keys, values, scale)

        rel_err_var = (out_var[seq] - expected).norm() / expected.norm()
        rel_err_stock = (out_stock[seq] - expected).norm() / expected.norm()

        assert rel_err_var < 2e-2, (f"variant staged={staged}: relative error {rel_err_var:.4f}")
        assert rel_err_stock < 2e-2, (f"stock path relative error {rel_err_stock:.4f}")

        rel_err_diff = (out_var[seq] - out_stock[seq]).norm() / expected.norm()
        assert rel_err_diff < 2e-2, f"variant and stock differ too much: {rel_err_diff:.4f}"
