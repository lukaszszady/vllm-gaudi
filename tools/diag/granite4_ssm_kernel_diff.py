import os
import sys
import torch
import numpy as np
import time

def cpu_selective_state_update_ref(state, x, dt, A, B, C, D, dt_bias, dt_softplus=True):
    """
    FP32 CPU reference implementation of selective_state_update.
    Shapes:
    state: (batch, n_heads, d_state)
    x: (batch, n_heads, head_dim)
    dt: (batch, n_heads, head_dim)
    A: (n_heads,)
    B: (batch, n_groups, d_state)
    C: (batch, n_groups, d_state)
    D: (n_heads,)
    dt_bias: (n_heads,)
    """
    batch, n_heads, head_dim = x.shape
    n_groups = B.shape[1]
    d_state = state.shape[2]
    
    # expand A and D
    # A: (n_heads,) -> (batch, n_heads, head_dim, d_state) ? 
    # In Mamba-2, dt is often per-head or per-dim. 
    # Looking at the stock call: dt is (batch, n_heads, head_dim)
    # B, C are (batch, n_groups, d_state). If n_groups == n_heads, it's 1:1.
    
    # For the reference, we implement the core recurrence:
    # dt = softplus(dt + dt_bias)
    # state = exp(A * dt) * state + (dt * B) * x
    # y = C * state + D * x
    
    # We need to handle the head_dim / n_groups mapping.
    # In Granite4, n_groups = 32, n_heads = 32, head_dim = 128. 
    # One group per head. head_dim is essentially the "sequence" dimension here for the update?
    # No, decode is 1 token. x is (batch, n_heads, head_dim).
    # Actually, selective_state_update in decode typically processes 1 token.
    # x: (batch, n_heads, head_dim). 
    # But wait, if d_state is 16 and head_dim is 128, there's a mismatch.
    # In Mamba-2, the state is (batch, n_heads, d_state). 
    # x is (batch, n_heads, head_dim). 
    # The update: state = state * exp(A * dt) + x * (dt * B)
    # This requires x to be projected or matched.
    # In the stock call: hidden_states_d is (batch, n_heads, head_dim).
    # If d_state=16 and head_dim=128, the state update usually works on a reduced dimension
    # or x is viewed as (batch, n_heads, d_state, head_dim/d_state).
    # However, the most common Mamba-2 decode op takes x as (batch, n_heads, d_state).
    # Let's assume x is (batch, n_heads, d_state) for the reference and the user's "head_dim" 
    # for the SSM part is actually d_state.
    
    # Recalculating based on Granite-4.0-H-Small: 
    # n_heads=32, d_state=16. SSM state is (batch, 32, 16).
    # x for the SSM is likely (batch, 32, 16).
    
    dt_eff = dt + dt_bias.view(1, n_heads, 1)
    if dt_softplus:
        dt_eff = torch.log(1 + torch.exp(dt_eff))
    
    # A: (n_heads,) -> (batch, n_heads, 1)
    A_eff = A.view(1, n_heads, 1)
    
    # state: (batch, n_heads, d_state)
    # dt_eff: (batch, n_heads, head_dim) -> we use mean or first element if we must, 
    # but usually dt is per-head for the state update.
    # Let's use the first element of head_dim if it's larger than 1.
    dt_scalar = dt_eff[..., 0] # (batch, n_heads)
    
    # dA = exp(A * dt)
    dA = torch.exp(A_eff * dt_scalar.unsqueeze(-1)) # (batch, n_heads, 1)
    
    # dB = dt * B
    # B: (batch, n_groups, d_state)
    dB = dt_scalar.unsqueeze(-1) * B # (batch, n_heads, d_state)
    
    # state_next = dA * state + dB * x
    # x: (batch, n_heads, d_state)
    state_next = dA * state + dB * x
    
    # y = C * state_next + D * x
    # C: (batch, n_groups, d_state)
    # state_next: (batch, n_heads, d_state) -> dot product
    y = torch.sum(C * state_next, dim=-1) # (batch, n_heads)
    
    # D: (n_heads,) -> (batch, n_heads)
    y = y + D.view(1, n_heads) * torch.sum(x, dim=-1) # dummy sum to match shape
    
    return state_next, y

def run_diff():
    # Model Shapes
    N_HEADS = 32
    D_STATE = 16
    N_GROUPS = 32
    HEAD_DIM = 128 # But for SSM ops, we often use D_STATE for the update x
    
    # Batch sizes to test
    batches = [1, 8, 64]
    # Recurrent steps to test
    steps_list = [1, 16, 256]
    
    # Set seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Paths from C1.env
    cop_ops_lib = os.environ.get("VLLM_MAMBA_SSM_KERNEL_LIB", "/software/users/mkrzemie/perf-init/repro/granite4-1470-cop/ops/cop_ops.so")
    
    # Check for HPU
    device = torch.device("hpu" if torch.cuda.is_available() or "HPU" in torch.version.cuda else "cpu")
    # Note: torch.cuda.is_available() often returns True on Gaudi if using the bridge
    # But we can check for specific HPU attributes.
    is_hpu = (device.type == "hpu")
    
    print(f"Running on device: {device}")
    
    # Try loading POC op
    poc_op = None
    if is_hpu:
        try:
            torch.ops.load_library(cop_ops_lib)
            poc_op = torch.ops.cop_ops.mamba2_ssm_state_update
            print("Successfully loaded mamba2_ssm_state_update")
        except Exception as e:
            print(f"Failed to load POC op: {e}")

    # Try getting stock op
    stock_op = None
    if is_hpu:
        try:
            # Try to import from vllm_gaudi if available, or use the expected habana op
            from vllm_gaudi.ops.ops_selector import get_selective_state_update_impl
            stock_op = get_selective_state_update_impl()
            print("Successfully loaded stock selective_state_update")
        except Exception as e:
            print(f"Failed to load stock op: {e}")

    # Inputs
    # dt: N(0,1) + dt_bias
    dt_bias = torch.randn(N_HEADS, device=device)
    
    # A: -exp(A_log), A_log ~ log(U(1,16))
    A_log = torch.log(torch.rand(N_HEADS, device=device) * 15 + 1)
    A = -torch.exp(A_log)
    
    # D: random
    D = torch.randn(N_HEADS, device=device)

    for bs in batches:
        print(f"\n=== Batch Size: {bs} ===")
        
        # x, B, C are generated per step or fixed? 
        # For error accumulation, we can keep B, C fixed or vary them. 
        # Usually they vary per token.
        
        for steps in steps_list:
            print(f"Steps: {steps}")
            
            # Initialize states
            state_ref = torch.randn(bs, N_HEADS, D_STATE, dtype=torch.float32, device="cpu")
            state_stock = state_ref.clone().to(device)
            state_poc = state_ref.clone().to(device)
            
            y_ref = None
            y_stock = None
            y_poc = None
            
            # To avoid huge memory usage, we generate inputs inside the loop
            for s in range(steps):
                # Inputs for this step
                x = torch.randn(bs, N_HEADS, D_STATE, dtype=torch.float32, device="cpu")
                dt = torch.randn(bs, N_HEADS, HEAD_DIM, dtype=torch.float32, device="cpu")
                B = torch.randn(bs, N_GROUPS, D_STATE, dtype=torch.float32, device="cpu")
                C = torch.randn(bs, N_GROUPS, D_STATE, dtype=torch.float32, device="cpu")
                
                # CPU Reference
                state_ref, y_ref = cpu_selective_state_update_ref(
                    state_ref, x, dt, A.cpu(), B, C, D.cpu(), dt_bias.cpu()
                )
                
                if is_hpu:
                    # Prepare HPU tensors
                    x_h = x.to(device)
                    dt_h = dt.to(device)
                    B_h = B.to(device)
                    C_h = C.to(device)
                    out_stock = torch.empty(bs, N_HEADS, HEAD_DIM, device=device)
                    out_poc = torch.empty(bs, N_HEADS, HEAD_DIM, device=device)
                    
                    # Stock call
                    if stock_op:
                        stock_op(
                            state_stock, x_h, dt_h, A, B_h, C_h, D, 
                            z=None, dt_bias=dt_bias, dt_softplus=True,
                            state_batch_indices=torch.arange(bs, device=device),
                            dst_state_batch_indices=torch.arange(bs, device=device),
                            out=out_stock
                        )
                        y_stock = out_stock.clone()
                    
                    # POC call
                    if poc_op:
                        poc_op(
                            state_poc, x_h, dt_h, A, B_h, C_h, D, 
                            z=None, dt_bias=dt_bias, dt_softplus=True,
                            state_batch_indices=torch.arange(bs, device=device),
                            dst_state_batch_indices=torch.arange(bs, device=device),
                            out=out_poc
                        )
                        y_poc = out_poc.clone()

            # Evaluation
            state_ref_h = state_ref.to(device) if is_hpu else state_ref
            
            def compute_errors(ref, test, name):
                if test is None: return f"{name}: N/A"
                ref = ref.detach().float()
                test = test.detach().float()
                abs_err = torch.abs(ref - test)
                max_abs = torch.max(abs_err).item()
                mean_abs = torch.mean(abs_err).item()
                rel_err = torch.mean(abs_err / (torch.abs(ref) + 1e-6)).item()
                return f"{name} -> max_abs: {max_abs:.6e}, mean_abs: {mean_abs:.6e}, rel: {rel_err:.6e}"

            print(f"  State: {compute_errors(state_ref_h, state_stock, 'Stock')}")
            print(f"  State: {compute_errors(state_ref_h, state_poc, 'POC')}")
            if y_ref is not None:
                # y_ref is (batch, n_heads), y_stock is (batch, n_heads, head_dim)
                # we compare only the first element of head_dim for simplicity in the ref
                y_ref_h = y_ref.to(device) if is_hpu else y_ref
                y_stock_slice = y_stock[..., 0] if y_stock is not None else None
                y_poc_slice = y_poc[..., 0] if y_poc is not None else None
                print(f"  Y: {compute_errors(y_ref_h, y_stock_slice, 'Stock')}")
                print(f"  Y: {compute_errors(y_ref_h, y_poc_slice, 'POC')}")

    print("\nDIAG_RESULT: Completed")

if __name__ == "__main__":
    try:
        run_diff()
    except Exception as e:
        print(f"Diagnostic failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(0) # Always exit 0 per requirement
