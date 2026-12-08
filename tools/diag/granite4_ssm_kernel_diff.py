import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import time

def get_hpu_device():
    try:
        import habana_frameworks.torch
        if torch.hpu.is_available():
            return torch.device("hpu")
    except ImportError:
        pass
    return torch.device("cpu")

def compute_metrics(ref, test):
    ref = ref.detach().float()
    test = test.detach().float()
    abs_err = torch.abs(ref - test)
    max_abs = torch.max(abs_err).item()
    mean_abs = torch.mean(abs_err).item()
    # Relative L2
    rel_l2 = torch.norm(ref - test) / (torch.norm(ref) + 1e-6)
    return max_abs, mean_abs, rel_l2.item()

def run_diag():
    device = get_hpu_device()
    print(f"Device: {device}")
    
    # Granite-4.0-H-Small config shapes
    M_N_HEADS = 128
    M_D_HEAD = 64
    M_D_STATE = 128
    M_N_GROUPS = 1
    
    batches = [1, 8, 64]
    steps_list = [1, 16, 256]
    
    torch.manual_seed(42)
    
    # Load libraries
    cop_lib_path = os.environ.get("VLLM_MAMBA_SSM_KERNEL_LIB")
    if not cop_lib_path:
        print("SSMDIFF ALL UNAVAILABLE VLLM_MAMBA_SSM_KERNEL_LIB not set")
        return

    try:
        torch.ops.load_library(cop_lib_path)
    except Exception as e:
        print(f"SSMDIFF ALL UNAVAILABLE failed to load library: {e}")
        return

    # Stock reference function
    try:
        from vllm_gaudi.ops.pytorch_implementation import selective_state_update_ref
    except ImportError:
        print("SSMDIFF ALL UNAVAILABLE cannot import selective_state_update_ref")
        return

    # Inputs
    # dt_bias from inv-softplus of U(1e-3, 0.1)
    u_dt = torch.rand(M_N_HEADS) * (0.1 - 1e-3) + 1e-3
    dt_bias = torch.log(torch.exp(u_dt) - 1.0)
    
    # A = -exp(log U(1,16))
    A_log = torch.log(torch.rand(M_N_HEADS) * 15 + 1)
    A = -torch.exp(A_log)
    
    D = torch.randn(M_N_HEADS)

    # CPU Verification
    if device.type == "cpu":
        print("--- CPU Verification (bs=1, steps=16) ---")
        bs, steps = 1, 16
        state_ref = torch.randn(bs, M_N_HEADS, M_D_STATE, dtype=torch.float64)
        
        # Inputs
        x_seq = [torch.randn(bs, M_N_HEADS, M_D_STATE).double() for _ in range(steps)]
        dt_seq = [torch.randn(bs, M_N_HEADS, M_D_HEAD).double() for _ in range(steps)]
        B_seq = [torch.randn(bs, M_N_GROUPS, M_D_STATE).double() for _ in range(steps)]
        C_seq = [torch.randn(bs, M_N_GROUPS, M_D_STATE).double() for _ in range(steps)]
        
        # float64 Reference
        s_curr_64 = state_ref.clone()
        y_ref_64 = None
        for i in range(steps):
            s_curr_64, y_ref_64 = selective_state_update_ref(
                s_curr_64, x_seq[i], dt_seq[i], A.double(), B_seq[i], C_seq[i], D.double(), dt_bias.double()
            )
        
        # float32 Stock (model dtype simulation)
        s_curr_32 = state_ref.float().clone()
        y_stock_32 = None
        for i in range(steps):
            s_curr_32, y_stock_32 = selective_state_update_ref(
                s_curr_32, x_seq[i].float(), dt_seq[i].float(), A.float(), B_seq[i].float(), C_seq[i].float(), D.float(), dt_bias.float()
            )
        
        max_s, mean_s, rel_s = compute_metrics(s_curr_64, s_curr_32.double())
        max_y, mean_y, rel_y = compute_metrics(y_ref_64, y_stock_32.double())
        print(f"State diff (64 vs 32): max={max_s:.6e}, mean={mean_s:.6e}, l2={rel_s:.6e}")
        print(f"Y diff (64 vs 32): max={max_y:.6e}, mean={mean_y:.6e}, l2={rel_y:.6e}")
        print("--- End CPU Verification ---\n")
        return

    # HPU Loop
    A_h = A.to(device).float()
    D_h = D.to(device).float()
    dt_bias_h = dt_bias.to(device).float()

    variants = ["stock-hpu", "lib-only", "lib-ssm-y", "lib-full"]
    
    for bs in batches:
        for steps in steps_list:
            # States
            states = {v: torch.randn(bs, M_N_HEADS, M_D_STATE, dtype=torch.bfloat16, device=device) for v in variants}
            state_ref_start = states["stock-hpu"].cpu().float().clone()
            
            # Inputs
            x_seq = [torch.randn(bs, M_N_HEADS, M_D_STATE, dtype=torch.bfloat16, device=device) for _ in range(steps)]
            dt_seq = [torch.randn(bs, M_N_HEADS, M_D_HEAD, dtype=torch.bfloat16, device=device) for _ in range(steps)]
            B_seq = [torch.randn(bs, M_N_GROUPS, M_D_STATE, dtype=torch.bfloat16, device=device) for _ in range(steps)]
            C_seq = [torch.randn(bs, M_N_GROUPS, M_D_STATE, dtype=torch.bfloat16, device=device) for _ in range(steps)]
            
            # Reference Loop (CPU float64)
            s_ref = state_ref_start.double()
            y_ref = None
            for i in range(steps):
                s_ref, y_ref = selective_state_update_ref(
                    s_ref, x_seq[i].cpu().double(), dt_seq[i].cpu().double(), 
                    A.double(), B_seq[i].cpu().double(), C_seq[i].cpu().double(), 
                    D.double(), dt_bias.double()
                )
            
            # Stock HPU run to get baseline for other variants
            s_stock_hpu = states["stock-hpu"].clone()
            y_stock_hpu = None
            for i in range(steps):
                s_stock_hpu, y_stock_hpu = selective_state_update_ref(
                    s_stock_hpu, x_seq[i], dt_seq[i], A_h, B_seq[i], C_seq[i], D_h, dt_bias_h
                )
            
            for v in variants:
                s_curr = states[v].clone()
                y_curr = None
                try:
                    for i in range(steps):
                        x, dt, B, C = x_seq[i], dt_seq[i], B_seq[i], C_seq[i]
                        
                        if v == "stock-hpu":
                            s_curr, y_curr = selective_state_update_ref(s_curr, x, dt, A_h, B, C, D_h, dt_bias_h)
                        
                        elif v == "lib-only":
                            # Mirror vllm_gaudi/ops/hpu_mamba_mixer2.py:355
                            dt_f = F.softplus(dt[:, :, None].expand(-1, -1, M_D_HEAD) + dt_bias_h[:, None].expand(-1, M_D_HEAD), threshold=20.0)
                            dA = torch.exp(dt_f * A_h[None, :, None]).unsqueeze(-1)
                            dx = (dt_f * x).unsqueeze(-1)
                            s_curr = torch.ops.custom_op.mamba2_ssm_state_update(
                                s_curr, torch.arange(bs, device=device, dtype=torch.int32),
                                dA[:, :, 0, 0].contiguous(), dx.squeeze(-1), B.contiguous()
                            )
                            y_curr = torch.einsum("bhdn,bhn->bhd", s_curr, C[:, None, :].expand(-1, M_N_HEADS, -1))
                            y_curr += (x * D_h[:, None].expand(-1, M_D_HEAD))
                            
                        elif v == "lib-ssm-y":
                            # Mirror vllm_gaudi/ops/hpu_mamba_mixer2.py:338
                            dt_f = F.softplus(dt[:, :, None].expand(-1, -1, M_D_HEAD) + dt_bias_h[:, None].expand(-1, M_D_HEAD), threshold=20.0)
                            dA = torch.exp(dt_f * A_h[None, :, None]).unsqueeze(-1)
                            dx = (dt_f * x).unsqueeze(-1)
                            op = torch.ops.custom_op.mamba2_ssm_step_fast if os.environ.get("VLLM_MAMBA_SSM_Y_KERNEL") == "fast" else torch.ops.custom_op.mamba2_ssm_step
                            rows, y_curr = op(
                                s_curr.view(s_curr.shape[0], M_N_HEADS, M_D_STATE // 2, 2 * M_D_HEAD),
                                torch.arange(bs, device=device, dtype=torch.int32), 
                                dA[:, :, 0, 0].contiguous(), dx.squeeze(-1), B.contiguous(), C.contiguous()
                            )
                            s_curr = rows.view(rows.shape[0], M_N_HEADS, M_D_HEAD, M_D_STATE)
                            y_curr += (x * D_h[:, None].expand(-1, M_D_HEAD))
                            
                        elif v == "lib-full":
                            # Mirror vllm_gaudi/ops/hpu_mamba_mixer2.py:280-310
                            prep_op_name = "mamba2_decode_prep_v" + os.environ.get("VLLM_MAMBA_DECODE_PREP_VARIANT", "5")
                            step_op_name = "mamba2_ssm_step_x" + ("" if os.environ.get("VLLM_MAMBA_DECODE_PREP_D", "1") == "0" else "1")
                            
                            # Custom op simulation: in the real pod, this is a custom op.
                            # We use getattr to access the op from torch.ops.custom_op.
                            dA, dx = getattr(torch.ops.custom_op, prep_op_name)(
                                x, dt, A_h, D_h, dt_bias_h
                            )
                            rows, y_curr = getattr(torch.ops.custom_op, step_op_name)(
                                s_curr.view(s_curr.shape[0], M_N_HEADS, M_D_STATE // 2, 2 * M_D_HEAD),
                                torch.arange(bs, device=device, dtype=torch.int32), dA, dx, B.contiguous(), C.contiguous()
                            )
                            s_curr = rows.view(rows.shape[0], M_N_HEADS, M_D_HEAD, M_D_STATE)
                            y_curr += (x * D_h[:, None].expand(-1, M_D_HEAD))

                    # Metrics
                    max_s, mean_s, rel_s = compute_metrics(s_ref, s_curr.cpu())
                    max_s_st, mean_s_st, rel_s_st = compute_metrics(s_stock_hpu.cpu(), s_curr.cpu())
                    max_y, mean_y, rel_y = compute_metrics(y_ref, y_curr.cpu() if y_curr is not None else torch.zeros(1))
                    max_y_st, mean_y_st, rel_y_st = compute_metrics(y_stock_hpu.cpu(), y_curr.cpu() if y_curr is not None else torch.zeros(1))
                    
                    print(f"SSMDIFF {v} {bs} {steps} state_vs_ref max={max_s:.6e} mean={mean_s:.6e} l2={rel_s:.6e} state_vs_stock max={max_s_st:.6e} mean={mean_s_st:.6e} l2={rel_s_st:.6e} y_vs_ref max={max_y:.6e} mean={mean_y:.6e} l2={rel_y:.6e} y_vs_stock max={max_y_st:.6e} mean={mean_y_st:.6e} l2={rel_y_st:.6e}")
                    
                except Exception as e:
                    print(f"SSMDIFF {v} UNAVAILABLE {e}")

    print("\nDIAG_RESULT: Completed")

if __name__ == "__main__":
    try:
        run_diag()
    except Exception as e:
        print(f"Diagnostic failed: {e}")
        sys.exit(0)
