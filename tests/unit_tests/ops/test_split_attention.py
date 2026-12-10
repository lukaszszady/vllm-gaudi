import torch
import pytest
from vllm_gaudi.extension import attn_utils

def sdpa_recomp_fwd_cpu(q, k, v, attn_bias, is_causal, scale):
    # q: [B, H, Q, D]
    # k: [B, H, S, D]
    # v: [B, H, S, D]
    attn_weights = torch.matmul(q, k.transpose(-1, -2)) * scale
    if attn_bias is not None:
        attn_weights += attn_bias
    if is_causal:
        q_len = attn_weights.size(-2)
        s_len = attn_weights.size(-1)
        # Mask: [Q, S]. For causal in prompt: q_idx >= s_idx
        # We create a mask and fill -inf where q_idx < s_idx
        mask = torch.tril(torch.ones(q_len, s_len, device=q.device, dtype=torch.bool))
        attn_weights.masked_fill_(~mask, float('-inf'))
    lse = torch.logsumexp(attn_weights, dim=-1, keepdim=True)
    probs = torch.exp(attn_weights - lse)
    out = torch.matmul(probs, v)
    return out, lse

def test_split_attention_merge():
    B = 2
    H_q = 16
    H_kv = 2
    Q = 128
    ctx_len = 256
    D = 64
    scale = 1.0 / (D**0.5)
    dtype = torch.float32

    q = torch.randn(B, H_q, Q, D, dtype=dtype)
    k_ctx = torch.randn(B, H_kv, ctx_len, D, dtype=dtype)
    v_ctx = torch.randn(B, H_kv, ctx_len, D, dtype=dtype)
    k_prompt = torch.randn(B, H_kv, Q, D, dtype=dtype)
    v_prompt = torch.randn(B, H_kv, Q, D, dtype=dtype)

    def expand_gqa(t):
        return t.repeat_interleave(H_q // H_kv, dim=1)

    q_expanded = q
    k_ctx_exp = expand_gqa(k_ctx)
    v_ctx_exp = expand_gqa(v_ctx)
    k_prompt_exp = expand_gqa(k_prompt)
    v_prompt_exp = expand_gqa(v_prompt)

    # a. Dense implementation
    k_full = torch.cat([k_ctx_exp, k_prompt_exp], dim=-2)
    v_full = torch.cat([v_ctx_exp, v_prompt_exp], dim=-2)
    
    # Dense bias: [B, 1, Q, ctx+Q]
    bias_dense = torch.zeros(B, 1, Q, ctx_len + Q, dtype=dtype)
    # Prefix part: 0. Prompt part: causal.
    # Prompt part is from index ctx_len to ctx_len + Q.
    # Mask for the prompt part [Q, Q]
    causal_mask = torch.tril(torch.ones(Q, Q, dtype=torch.bool))
    # Fill -inf where not causal. 
    # bias_dense[:, :, :, ctx_len:] is [B, 1, Q, Q]
    # we need to mask based on (row_idx, col_idx) of the QxQ block.
    for i in range(Q):
        for j in range(Q):
            if not causal_mask[i, j]:
                bias_dense[:, :, i, ctx_len + j] = float('-inf')
    
    out_dense, lse_dense = sdpa_recomp_fwd_cpu(q_expanded, k_full, v_full, bias_dense, False, scale)
    
    # b. Split implementation
    bias_ctx = torch.zeros(B, 1, 1, ctx_len, dtype=dtype)
    out_ctx, lse_ctx = sdpa_recomp_fwd_cpu(q_expanded, k_ctx_exp, v_ctx_exp, bias_ctx, False, scale)
    out_prompt, lse_prompt = sdpa_recomp_fwd_cpu(q_expanded, k_prompt_exp, v_prompt_exp, None, True, scale)
    
    out_ctx_m = out_ctx.permute(0, 2, 1, 3)
    lse_ctx_m = lse_ctx.permute(0, 2, 1, 3)
    out_prompt_m = out_prompt.permute(0, 2, 1, 3)
    lse_prompt_m = lse_prompt.permute(0, 2, 1, 3)
    
    out_merged = attn_utils.merge_split_attention(out_ctx_m, lse_ctx_m, out_prompt_m, lse_prompt_m, dtype)
    out_dense_m = out_dense.permute(0, 2, 1, 3)
    
    torch.testing.assert_close(out_merged, out_dense_m, atol=1e-5, rtol=1e-5)
    print("Split-merge vs Dense check passed!")

if __name__ == "__main__":
    test_split_attention_merge()
