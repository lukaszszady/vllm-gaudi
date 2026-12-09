# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024 Habana Labs Ltd.

import os
import socket
from pathlib import Path
import torch
import torch.distributed as dist
import multiprocessing as mp
import ast


def get_oneshot_all_reduce_func():
    path = Path(__file__).resolve().parents[3] / 'vllm_gaudi/distributed/device_communicators/hpu_communicator.py'
    with open(path) as f:
        tree = ast.parse(f.read())

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_oneshot_all_reduce":
            namespace = {"torch": torch, "dist": dist, "ProcessGroup": dist.ProcessGroup}
            exec(ast.unparse(node), namespace)
            return namespace["_oneshot_all_reduce"]
    raise ImportError("Could not find _oneshot_all_reduce in hpu_communicator.py")


def run_oneshot_ar_test(rank, world_size, port, dtype, is_contiguous=True, in_place=True):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

    _oneshot_all_reduce = get_oneshot_all_reduce_func()

    torch.manual_seed(rank)
    val = torch.randint(0, 100, (10, ), dtype=dtype) if dtype == torch.int32 else torch.randn((10, ), dtype=dtype)

    if not is_contiguous:
        if dtype == torch.int32:
            val = torch.randint(0, 100, (10, 2), dtype=dtype)[:, 0]
        else:
            val = torch.randn((10, 2), dtype=dtype)[:, 0]

    group = dist.group.WORLD
    val_stock = val.clone()
    dist.all_reduce(val_stock, group=group)

    val_oneshot = val.clone() if not in_place else val
    _oneshot_all_reduce(val_oneshot, world_size, group)

    if dtype == torch.int32:
        torch.testing.assert_close(val_oneshot, val_stock)
    elif dtype == torch.float32:
        torch.testing.assert_close(val_oneshot, val_stock, atol=1e-5, rtol=1e-5)
    else:  # bf16
        torch.testing.assert_close(val_oneshot, val_stock, atol=1e-2, rtol=1e-2)

    dist.destroy_process_group()


def test_oneshot_ar():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        port = s.getsockname()[1]

    for world_size in [2, 4]:
        for dtype in [torch.float32, torch.bfloat16, torch.int32]:
            for contiguous in [True, False]:
                for in_place in [True, False]:
                    with mp.Pool(world_size) as pool:
                        pool.starmap(run_oneshot_ar_test,
                                     [(r, world_size, port, dtype, contiguous, in_place) for r in range(world_size)])


if __name__ == "__main__":
    test_oneshot_ar()
