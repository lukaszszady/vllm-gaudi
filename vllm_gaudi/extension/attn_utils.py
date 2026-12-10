import torch

def merge_split_attention(out_ctx, lse_ctx, out_prompt, lse_prompt, dtype):
    """
    Merge two attention results from context and prompt parts.
    out_ctx: [B, Q, H, D]
    lse_ctx: [B, Q, H, 1]
    out_prompt: [B, Q, H, D]
    lse_prompt: [B, Q, H, 1]
    """
    lse_ctx_f32 = lse_ctx.float()
    lse_prompt_f32 = lse_prompt.float()
    w = torch.sigmoid(lse_ctx_f32 - lse_prompt_f32)
    out_ctx_f32 = out_ctx.float()
    out_prompt_f32 = out_prompt.float()
    res = out_ctx_f32 * w + out_prompt_f32 * (1.0 - w)
    return res.to(dtype)
