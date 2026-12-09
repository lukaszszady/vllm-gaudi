import os
import sys
from unittest.mock import MagicMock

# Create a mock package for vllm
vllm_mock = MagicMock()
sys.modules['vllm'] = vllm_mock
sys.modules['vllm.distributed'] = MagicMock()
sys.modules['vllm.distributed.device_communicators.base_device_communicator'] = MagicMock()
sys.modules['vllm.distributed.parallel_state'] = MagicMock()
sys.modules['vllm.config'] = MagicMock()
sys.modules['habana_frameworks'] = MagicMock()
sys.modules['habana_frameworks.torch'] = MagicMock()

import socket
import torch
import torch.distributed as dist
import multiprocessing as mp
from vllm_gaudi.distributed.device_communicators.hpu_communicator import _oneshot_all_reduce

def run_oneshot_ar_test(rank, world_size, port, dtype, is_contiguous=True, in_place=True):
    # Mocks for child processes
    vllm_mock_child = MagicMock()
    sys.modules['vllm'] = vllm_mock_child
    sys.modules['vllm.distributed'] = MagicMock()
    sys.modules['vllm.distributed.device_communicators.base_device_communicator'] = MagicMock()
    sys.modules['vllm.distributed.parallel_state'] = MagicMock()
    sys.modules['vllm.config'] = MagicMock()
    sys.modules['habana_frameworks'] = MagicMock()
    sys.modules['habana_frameworks.torch'] = MagicMock()
    
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    
    torch.manual_seed(rank)
    if dtype == torch.int32:
        val = torch.randint(0, 100, (10,), dtype=dtype)
    else:
        val = torch.randn((10,), dtype=dtype)
    
    if not is_contiguous:
        val = val.expand(10, 1).t() 
        
    group = dist.group.WORLD
    val_stock = val.clone()
    dist.all_reduce(val_stock, group=group)
    
    val_oneshot = val.clone() if not in_place else val
    _oneshot_all_reduce(val_oneshot, world_size, group)
    
    err = torch.abs(val_oneshot - val_stock).max().item()
    eps = 0 if dtype == torch.int32 else (1e-5 if dtype == torch.float32 else 1e-3)
    success = err <= eps
    dist.destroy_process_group()
    return success

def test_oneshot_ar():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        port = s.getsockname()[1]

    for world_size in [2, 4]:
        for dtype in [torch.float32, torch.bfloat16, torch.int32]:
            for contiguous in [True, False]:
                for in_place in [True, False]:
                    with mp.Pool(world_size) as pool:
                        results = pool.starmap(run_oneshot_ar_test, 
                                             [(r, world_size, port, dtype, contiguous, in_place) 
                                              for r in range(world_size)])
                        if not all(results):
                            return False, f"Failed for ws={world_size}, dtype={dtype}, cont={contiguous}, in_place={in_place}"
    return True, "Passed"

if __name__ == "__main__":
    res, msg = test_oneshot_ar()
    print(msg)
    sys.exit(0 if res else 1)
