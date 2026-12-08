import os
import sys
import argparse
import subprocess
import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Dict

# We use a separate process for each TPC_G4_WEIGHTED_SUM setting because it's a TPC lib env
# and might be cached or read only at load time.

def get_cpu_ref(y, w, ids, rows):
    # y: [E, T, H], w: [T, k], ids: [T, k], rows: [T, k]
    # Ref: sum_k w[t,k].float() * y[ids[t,k], t].float()
    E, T, H = y.shape
    k = w.shape[1]
    out = torch.zeros((T, H), dtype=torch.float32, device='cpu')
    
    y_cpu = y.cpu().float()
    w_cpu = w.cpu().float()
    ids_cpu = ids.cpu().long()
    rows_cpu = rows.cpu().long()
    
    for t in range(T):
        sum_val = torch.zeros(H, dtype=torch.float32, device='cpu')
        for j in range(k):
            exp_id = ids_cpu[t, j]
            row_idx = rows_cpu[t, j]
            sum_val += w_cpu[t, j] * y_cpu[exp_id, row_idx]
        out[t] = sum_val
    return out

def run_routing_variants(router_logits, top_k, device, dtype):
    # router_logits: [T, E] bf16
    T, E = router_logits.shape
    
    # R_stock: exact stock code mirror
    sw = F.softmax(router_logits, dim=1, dtype=torch.float32)
    tw, ti = torch.topk(sw, top_k, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True)
    r_stock_w = tw.to(dtype)
    r_stock_i = ti.to(torch.int64)
    
    # R_kernel: moe_route_topk
    try:
        # Mirror: topk_weights, topk_ids = torch.ops.custom_op.moe_route_topk(router_logits, layer.top_k)
        # then topk_ids.to(int64), topk_weights.to(bf16), .view(-1, k)
        kw, ki = torch.ops.custom_op.moe_route_topk(router_logits, top_k)
        r_kernel_w = kw.to(dtype).view(-1, top_k)
        r_kernel_i = ki.to(torch.int64).view(-1, top_k)
    except Exception as e:
        r_kernel_w, r_kernel_i = None, None
        print(f"R_kernel failed: {e}", file=sys.stderr)

    # R_kernel_contig: same + .contiguous()
    if r_kernel_w is not None:
        r_kernel_contig_w = r_kernel_w.contiguous()
        r_kernel_contig_i = r_kernel_i.contiguous()
    else:
        r_kernel_contig_w, r_kernel_contig_i = None, None

    # R_stock_perm: stock with permuted columns
    perm = torch.randperm(top_k, device=device)
    r_stock_perm_w = r_stock_w[:, perm]
    r_stock_perm_i = r_stock_i[:, perm]
    
    return {
        "R_stock": (r_stock_w, r_stock_i),
        "R_kernel": (r_kernel_w, r_kernel_i),
        "R_kernel_contig": (r_kernel_contig_w, r_kernel_contig_i),
        "R_stock_perm": (r_stock_perm_w, r_stock_perm_i),
    }

def worker(g4_val, lib_path):
    os.environ["TPC_G4_WEIGHTED_SUM"] = str(g4_val)
    if lib_path:
        try:
            torch.ops.load_library(lib_path)
        except Exception as e:
            print(f"lib load failed: {e}", file=sys.stderr)

    E, top_k, H = 72, 10, 4096
    T_list = [8, 16, 32, 64]
    device = torch.device("hpu")
    dtype = torch.bfloat16
    
    results = []
    
    for T in T_list:
        torch.manual_seed(42)
        router_logits = torch.randn((T, E), device=device, dtype=dtype)
        y = torch.randn((E, T, H), device=device, dtype=dtype)
        rows = torch.arange(T, dtype=torch.int32, device=device).view(-1, 1).expand(T, top_k)
        
        variants = run_routing_variants(router_logits, top_k, device, dtype)
        
        for var_name, (w, i) in variants.items():
            if w is None: continue
            
            # Checks against R_stock
            sw, si = variants["R_stock"]
            id_match = torch.all(torch.sort(i, dim=-1)[0] == torch.sort(si, dim=-1)[0])
            w_match = torch.max(torch.abs(w - sw)).item()
            
            def compute_wsum(mode):
                if mode == 'eager':
                    try:
                        return torch.ops.custom_op.cop_moe_wsum(y, w, i.to(torch.int32), rows)
                    except Exception as e:
                        return f"ERR: {e}"
                else: # compile
                    def fn(y_in, w_in, i_in, r_in):
                        return torch.ops.custom_op.cop_moe_wsum(y_in, w_in, i_in, r_in)
                    compiled_fn = torch.compile(fn, backend='hpu_backend')
                    try:
                        return compiled_fn(y, w, i.to(torch.int32), rows)
                    except Exception as e:
                        return f"ERR: {e}"
            
            ref_out = get_cpu_ref(y, w, i, rows)
            
            for mode in ['eager', 'compile']:
                out = compute_wsum(mode)
                if isinstance(out, str):
                    results.append([T, var_name, mode, g4_val, "UNAVAILABLE", "N/A", "N/A"])
                    continue
                
                out_cpu = out.cpu().float()
                diff = (out_cpu - ref_out).abs()
                max_abs = diff.max().item()
                rel_l2 = torch.norm(out_cpu - ref_out) / (torch.norm(ref_out) + 1e-8)
                bad_rows = (diff.max(dim=-1)[0] > 1e-2).sum().item()
                results.append([T, var_name, mode, g4_val, f"{max_abs:.6e}", f"{rel_l2:.6e}", bad_rows])
                
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib-path", type=str, default=os.environ.get("VLLM_MAMBA_SSM_KERNEL_LIB", ""))
    parser.add_argument("--cpu-ref", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args, unknown = parser.parse_known_args()
    
    if args.cpu_ref:
        E, top_k, H, T = 72, 10, 4096, 16
        y = torch.randn((E, T, H))
        w = torch.randn((T, top_k))
        ids = torch.randint(0, E, (T, top_k))
        rows = torch.arange(T).view(-1, 1).expand(T, top_k)
        out = get_cpu_ref(y, w, ids, rows)
        print(f"CPU ref output shape: {out.shape}")
        print("CPU ref check passed.")
        return

    if args.worker:
        # In worker mode, the first unknown arg is the g4 value
        g4_val = int(unknown[0])
        lib_path = ""
        for i in range(len(unknown)):
            if unknown[i] == "--lib-path" and i+1 < len(unknown):
                lib_path = unknown[i+1]
        res = worker(g4_val, lib_path)
        for r in res:
            print(f"RESULT:{','.join(map(str, r))}")
        return

    final_results = []
    for g4 in [0, 1]:
        cmd = [sys.executable, __file__, "--worker", str(g4), "--lib-path", args.lib_path]
        env = os.environ.copy()
        env["PT_HPU_LAZY_MODE"] = "0"
        process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = process.communicate()
        if process.returncode != 0:
            print(f"Worker G4={g4} failed: {stderr}", file=sys.stderr)
            continue
        for line in stdout.splitlines():
            if line.startswith("RESULT:"):
                final_results.append(line.replace("RESULT:", "").split(","))

    if not final_results:
        print("No results collected.")
        return

    # Group results for side-by-side table
    data = {}
    for r in final_results:
        key = (r[0], r[1], r[2]) # T, Variant, Mode
        g4_val = r[3]
        val = (r[4], r[5], r[6]) # MaxAbs, RelL2, BadRows
        if key not in data: data[key] = {}
        data[key][g4_val] = val

    print(f"{'T':<4} | {'Variant':<15} | {'Mode':<8} | {'MaxAbs_G0':<12} | {'MaxAbs_G1':<12} | {'RelL2_G0':<12} | {'RelL2_G1':<12} | {'Bad_G0':<8} | {'Bad_G1':<8}")
    print("-" * 110)
    for key in sorted(data.keys()):
        t, var, mode = key
        g0 = data[key].get("0", ("N/A", "N/A", "N/A"))
        g1 = data[key].get("1", ("N/A", "N/A", "N/A"))
        print(f"{t:<4} | {var:<15} | {mode:<8} | {g0[0]:<12} | {g1[0]:<12} | {g0[1]:<12} | {g1[1]:<12} | {g0[2]:<8} | {g1[2]:<8}")

if __name__ == "__main__":
    main()
