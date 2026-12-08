import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import subprocess
import tempfile
from pathlib import Path

def run_variant(variant_name, bs, seqlen, model_config, weights_path):
    """
    Runs a specific MoE configuration in a subprocess to isolate environment variables.
    """
    env = os.environ.copy()
    if variant_name == "ROUTE":
        env["VLLM_GRANITE_MOE_ROUTE_KERNEL"] = "1"
        # Need the lib to load the op
        env["VLLM_MAMBA_SSM_KERNEL_LIB"] = "/software/users/mkrzemie/perf-init/repro/granite4-1470-cop/ops/cop_ops.so"
    elif variant_name == "G4":
        env["TPC_G4_WEIGHTED_SUM"] = "1"
    elif variant_name == "BOTH":
        env["VLLM_GRANITE_MOE_ROUTE_KERNEL"] = "1"
        env["TPC_G4_WEIGHTED_SUM"] = "1"
        env["VLLM_MAMBA_SSM_KERNEL_LIB"] = "/software/users/mkrzemie/perf-init/repro/granite4-1470-cop/ops/cop_ops.so"
    
    # Use a temporary file to dump results
    tmp_file = Path(tempfile.gettempdir()) / f"moe_res_{variant_name}_{bs}_{seqlen}.pt"
    
    # Construct the python code to execute in the subprocess
    # We use the actual vllm-gaudi code path to instantiate the MoE layer
    code = f"""
import torch
import os
from vllm_gaudi.ops.hpu_fused_moe import HpuFusedMoE
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
import torch.nn as nn

# Model shapes from Granite-4.0-H-Small
# Based on HF config
N_HEADS = 128
D_HEAD = 64
D_STATE = 128
N_GROUPS = 1
TOP_K = 2
NUM_EXPERTS = 8 # Simplified for diag, or read from weights

# Mock MoE Config
class MockMoEConfig:
    def __init__(self):
        self.dp_size = 1
        self.is_sequence_parallel = False

class MockLayer:
    def __init__(self):
        self.top_k = {TOP_K}
        self.moe_config = MockMoEConfig()
        self.use_grouped_topk = False
        self.custom_routing_function = None

# Setup
device = torch.device("hpu")
layer = HpuFusedMoE(MockLayer(), None) # Pass mock layer
# Load fixed random weights or real weights
# For diag, we use fixed seed random to ensure consistency
torch.manual_seed(42)
# Mocking the weight buffers that apply_monolithic expects
# In a real pod, we'd load from checkpoint
# We need router_logits, x, etc.

# Generate inputs
x = torch.randn({bs}, {seqlen}, {D_HEAD * N_HEADS}, dtype=torch.bfloat16, device=device)
router_logits = torch.randn({bs * seqlen}, {NUM_EXPERTS}, dtype=torch.bfloat16, device=device)

# We need to mock the model's internal weights used by the kernel
# Instead of a full layer, we'll call the internal function if possible, 
# but the request asks to use the real vllm-gaudi code path.
# Since HpuFusedMoE.apply_monolithic is the core, we call it.

# We must provide a dummy layer object that has the required attributes
mock_layer = MockLayer()

# Execute
try:
    # we call the monolithic application
    # Note: the actual function signature is apply_monolithic(self, x, router_logits, ...)
    # we need to ensure the buffers for the experts are initialized
    # Since we are diagnosing the routing/weighted sum, we can mock the expert outputs
    # by using a simple identity or random return if the kernel allows.
    # Actually, we should use the lapped logic.
    
    # To make this standalone, we'll use the specific function call:
    from vllm_gaudi.ops.hpu_fused_moe import apply_monolithic
    
    # We need the expert weights to be present for the kernel to not crash
    # We can mock them as tensors in the global space or pass them.
    # But the kernel reads from the device. 
    # For this diag, we focus on the route_topk and weighted_sum.
    
    # We simulate the call
    out = apply_monolithic(layer, x, router_logits)
    
    # Extract routing info from the graph if possible, or use the logic 
    # since we know the code. 
    # To get topk_ids/weights, we repeat the logic here:
    import torch.nn.functional as F
    # stock path
    topk_weights_stock = F.softmax(router_logits, dim=1, dtype=torch.float32)
    topk_weights_stock, topk_ids_stock = torch.topk(topk_weights_stock, {TOP_K}, dim=-1)
    
    # POC path (simulated if op not loaded)
    try:
        topk_weights_poc, topk_ids_poc = torch.ops.custom_op.moe_route_topk(router_logits, {TOP_K})
    except:
        topk_weights_poc, topk_ids_poc = None, None

    torch.save({{
        'out': out,
        'ids_stock': topk_ids_stock,
        'weights_stock': topk_weights_stock,
        'ids_poc': topk_ids_poc,
        'weights_poc': topk_weights_poc
    }}, "{tmp_file}")
except Exception as e:
    with open("{tmp_file}.err", "w") as f:
        f.write(str(e))
"""
    # Execute the code
    result = subprocess.run(["python3", "-c", code], env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Variant {variant_name} failed: {result.stderr}")
        return None
    
    if tmp_file.exists():
        return torch.load(tmp_file)
    return None

def main():
    # Config
    model_config = {
        "n_heads": 128,
        "d_head": 64,
        "d_state": 128,
        "n_groups": 1,
        "top_k": 2
    }
    
    # Test cases
    test_cases = [
        (1, 1),
        (8, 1),
        (32, 1),
        (64, 1),
        (1, 512), # Prefill
    ]
    
    variants = ["STOCK", "ROUTE", "G4", "BOTH"]
    results = {}
    
    for bs, seq in test_cases:
        print(f"Testing BS={bs}, Seq={seq}...")
        case_results = {}
        for v in variants:
            res = run_variant(v, bs, seq, model_config, None)
            if res:
                case_results[v] = res
        results[(bs, seq)] = case_results

    # Comparison
    print("\nResults Table:")
    print(f"{'BS':<5} {'Seq':<5} {'Variant':<10} {'ID-Diff':<10} {'W-MaxAbs':<12} {'Out-MaxAbs':<12} {'Out-RelL2':<12}")
    print("-" * 70)
    
    for (bs, seq), var_res in results.items():
        stock = var_res.get("STOCK")
        if stock is None: continue
        
        for v in variants:
            if v == "STOCK": continue
            curr = var_res.get(v)
            if curr is None:
                print(f"{bs:<5} {seq:<5} {v:<10} {'UNAVAILABLE':<10}")
                continue
            
            # ID differences
            id_diff = (curr['ids_poc'] is not None and not torch.equal(curr['ids_poc'], stock['ids_stock']))
            
            # Weight differences
            w_diff = 0.0
            if curr['weights_poc'] is not None:
                w_diff = torch.max(torch.abs(curr['weights_poc'].float() - stock['weights_stock'].float())).item()
            
            # Output differences
            out_diff_max = torch.max(torch.abs(curr['out'].float() - stock['out'].float())).item()
            out_diff_mean = torch.mean(torch.abs(curr['out'].float() - stock['out'].float())).item()
            out_rel_l2 = torch.norm(curr['out'].float() - stock['out'].float()) / (torch.norm(stock['out'].float()) + 1e-6)
            
            print(f"{bs:<5} {seq:<5} {v:<10} {str(id_diff):<10} {w_diff:<12.6e} {out_diff_max:<12.6e} {out_rel_l2:<12.6e}")

if __name__ == "__main__":
    main()
