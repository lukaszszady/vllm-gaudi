import torch
import pytest

def dense_attn(q, k, v, bias, scale):
    # q: [B, H, Q, D], k: [B, H, S, D], v: [B, H, S, D], bias: [B, 1, Q, S]
    attn = torch.matmul(q, k.transpose(-1, -2)) * scale
    attn += bias
    
    # Numerically stable softmax
    max_val = torch.max(attn, dim=-1, keepdim=True)[0]
    exp_attn = torch.exp(attn - max_val)
    sum_exp = torch.sum(exp_attn, dim=-1, keepdim=True)
    probs = exp_attn / sum_exp
    
    out = torch.matmul(probs, v)
    lse = max_val + torch.log(sum_exp)
    return out, lse

def split_attn_merge(out_ctx, lse_ctx, out_prompt, lse_prompt):
    # Use the sigmoid merge formula:
    # w = sigmoid(lse_ctx - lse_prompt)
    # out = out_ctx * w + out_prompt * (1 - w)
    
    # Cast to float32 for stability
    lse_ctx = lse_ctx.float()
    lse_prompt = lse_prompt.float()
    out_ctx = out_ctx.float()
    out_prompt = out_prompt.float()
    
    diff = lse_ctx - lse_prompt
    w = torch.sigmoid(diff)
    
    res = out_ctx * w + out_prompt * (1.0 - w)
    return res

def test_split_attn_equiv():
    B, H, Q, ctx_len, D = 2, 4, 128, 256, 64
    scale = 1.0 / (D**0.5)
    dtype = torch.float32
    
    q = torch.randn(B, H, Q, D, dtype=dtype)
    k_ctx = torch.randn(B, H, ctx_len, D, dtype=dtype)
    v_ctx = torch.randn(B, H, ctx_len, D, dtype=dtype)
    k_prompt = torch.randn(B, H, Q, D, dtype=dtype)
    v_prompt = torch.randn(B, H, Q, D, dtype=dtype)
    
    # Reference: Dense
    k_full = torch.cat([k_ctx, k_prompt], dim=-2)
    v_full = torch.cat([v_ctx, v_prompt], dim=-2)
    
    # Bias: 0 for context, causal for prompt
    bias_dense = torch.zeros(B, 1, Q, ctx_len + Q, dtype=dtype)
    for i in range(Q):
        for j in range(Q):
            if i < j:
                bias_dense[:, :, i, ctx_len + j] = float('-inf')
                
    out_dense, lse_dense = dense_attn(q, k_full, v_full, bias_dense, scale)
    
    # Split:
    # 1. Context part
    bias_ctx = torch.zeros(B, 1, Q, ctx_len, dtype=dtype)
    out_ctx, lse_ctx = dense_attn(q, k_ctx, v_ctx, bias_ctx, scale)
    
    # 2. Prompt part
    bias_prompt = torch.zeros(B, 1, Q, Q, dtype=dtype)
    for i in range(Q):
        for j in range(Q):
            if i < j:
                bias_prompt[:, :, i, j] = float('-inf')
    out_prompt, lse_prompt = dense_attn(q, k_prompt, v_prompt, bias_prompt, scale)
    
    # Merge
    out_merged = split_attn_merge(out_ctx, lse_ctx, out_prompt, lse_prompt)
    
    torch.testing.assert_close(out_merged, out_dense, atol=1e-5, rtol=1e-5)
    print("Split-merge equivalence passed!")

if __name__ == "__main__":
    test_split_attn_equiv()
