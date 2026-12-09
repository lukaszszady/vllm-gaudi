import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


class AllReduceShim:

    def __init__(self, world_size, device_group):
        self.world_size = world_size
        self.device_group = device_group

    def all_reduce(self, input_, oneshot_max_bytes):
        if oneshot_max_bytes > 0 and self.world_size > 1:
            size_bytes = input_.numel() * input_.element_size()
            if size_bytes <= oneshot_max_bytes:
                dtype, device = input_.dtype, input_.device
                out = torch.empty((self.world_size * input_.numel(), ), dtype=dtype, device=device)
                dist.all_gather_into_tensor(out, input_.contiguous().view(-1), group=self.device_group)
                out = out.view(self.world_size, *input_.shape)
                acc_dtype = torch.float32 if dtype.is_floating_point else None
                result = out.sum(dim=0, dtype=acc_dtype).to(dtype) if acc_dtype else out.sum(dim=0)
                input_.copy_(result)
                return input_
        dist.all_reduce(input_, group=self.device_group)
        return input_


def setup_dist(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29512'
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def run_rank(rank, world_size, scenarios):
    setup_dist(rank, world_size)
    comm = AllReduceShim(world_size, dist.group.WORLD)
    for name, params in scenarios.items():
        dtype = params['dtype']
        size = params['size']
        threshold = params['threshold']

        # Correct non-contiguous: create a larger tensor and slice it
        if params.get('non_contiguous', False):
            # Rank-based values in a non-contiguous slice
            base = torch.full((size, 2), float(rank + 1), dtype=dtype)
            input_tensor = base[:, 0]
        else:
            input_tensor = torch.full((size, ), float(rank + 1), dtype=dtype)

        expected_sum = sum(range(1, world_size + 1))
        result = comm.all_reduce(input_tensor, threshold)

        assert result is input_tensor
        if dtype == torch.float32:
            torch.testing.assert_close(input_tensor,
                                       torch.full_like(input_tensor, float(expected_sum)),
                                       atol=1e-6,
                                       rtol=1e-6)
        elif dtype == torch.bfloat16:
            torch.testing.assert_close(input_tensor, torch.full_like(input_tensor, float(expected_sum)))
        elif dtype == torch.int32:
            assert torch.equal(input_tensor, torch.full_like(input_tensor, expected_sum))
    dist.destroy_process_group()


def test_oneshot_ar():
    world_sizes = [2, 4]
    scenarios = {
        "small_bf16_oneshot": {
            "dtype": torch.bfloat16,
            "size": 10,
            "threshold": 1024
        },
        "small_fp32_oneshot": {
            "dtype": torch.float32,
            "size": 10,
            "threshold": 1024
        },
        "small_int32_oneshot": {
            "dtype": torch.int32,
            "size": 10,
            "threshold": 1024
        },
        "large_bf16_stock": {
            "dtype": torch.bfloat16,
            "size": 1000,
            "threshold": 10
        },
        "zero_thresh_stock": {
            "dtype": torch.float32,
            "size": 10,
            "threshold": 0
        },
        "non_contiguous_bf16": {
            "dtype": torch.bfloat16,
            "size": 10,
            "threshold": 1024,
            "non_contiguous": True
        },
    }
    for ws in world_sizes:
        mp.spawn(run_rank, args=(ws, scenarios), nprocs=ws, join=True)


if __name__ == "__main__":
    test_oneshot_ar()
