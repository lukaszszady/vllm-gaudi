# SPDX-License-Identifier: Apache-2.0

from typing import Optional
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup
from vllm.distributed.device_communicators.base_device_communicator     import DeviceCommunicatorBase
from vllm.distributed.parallel_state import GroupCoordinator, get_dp_group, get_tp_group, get_ep_group

import habana_frameworks.torch as htorch  # noqa: F401

import vllm_gaudi.envs as gaudi_envs
from vllm_gaudi.v1.worker.hpu_dp_utils import get_hpu_dp_metadata

_COLLECTIVE_MARK_STEP = gaudi_envs.VLLM_HPU_COLLECTIVE_MARK_STEP
_ONESHOT_AR_MAX_BYTES = gaudi_envs.VLLM_HPU_ONESHOT_AR_MAX_BYTES


def _oneshot_all_reduce(input_: torch.Tensor, world_size: int, group: ProcessGroup) -> torch.Tensor:
    # Flatten for all-gather
    flat_input = input_.flatten()
    # Output buffer for all-gather
    gathered = torch.empty(flat_input.numel() * world_size, dtype=flat_input.dtype, device=flat_input.device)
    dist.all_gather_into_tensor(gathered, flat_input, group=group)
    
    # Reshape to (world_size, ...)
    gathered = gathered.reshape(world_size, -1)
    
    # For floating point, use fp32 sum to reduce error
    if flat_input.is_floating_point():
        # Sum across ranks in fp32
        summed = gathered.to(torch.float32).sum(dim=0)
        # Cast back to original dtype and copy in-place
        input_.copy_(summed.to(flat_input.dtype).reshape(input_.shape))
    else:
        # Exact sum for integers
        summed = gathered.sum(dim=0)
        input_.copy_(summed.reshape(input_.shape))
    
    return input_


def _compile_on_one_rank() -> bool:
    """Returns whether torch's compile_on_one_rank mode is enabled, across its versioned config locations."""
    flag = getattr(getattr(torch.compiler, "config", None), "compile_on_one_rank", None)
    if flag is None:
        flag = getattr(getattr(dist, "config", None), "compile_on_one_rank", False)
    return bool(flag)


class HpuCommunicator(DeviceCommunicatorBase):

    def __init__(self,
                 cpu_group: ProcessGroup,
                 device: Optional[torch.device] = None,
                 device_group: Optional[ProcessGroup] = None,
                 unique_name: str = "",
                 **kwargs):
        super().__init__(cpu_group, device, device_group, unique_name, **kwargs)

        self.dp_group: Optional[GroupCoordinator] = None
        self.dp_rank = 0
        self.dp_world_size = 1
        if "ep" in unique_name:
            self.dp_group = get_dp_group()
            self.dp_rank = self.dp_group.rank_in_group
            self.dp_world_size = self.dp_group.world_size
            self.tp_group = get_tp_group()
        self.world_size = dist.get_world_size(group=self.cpu_group)
        self.rank = dist.get_rank(group=self.cpu_group)
        self.device_group_name = (self.device_group.group_name
                                  if self.device_group is not None and not _compile_on_one_rank() else None)

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if _COLLECTIVE_MARK_STEP:
            htorch.core.mark_step()
        if _ONESHOT_AR_MAX_BYTES > 0 and not torch.compiler.is_compiling() and input_.numel() * input_.element_size() <= _ONESHOT_AR_MAX_BYTES:
            return _oneshot_all_reduce(input_, self.world_size, self.device_group)
        if torch.compiler.is_compiling() and self.device_group_name is not None:
            reduced = torch.ops._c10d_functional.all_reduce(input_, "sum", self.device_group_name)
            input_.copy_(torch.ops._c10d_functional.wait_tensor(reduced))
            return input_
        dist.all_reduce(input_, group=self.device_group)
        return input_

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        world_size = self.world_size
        if dim < 0:
            dim += input_.dim()
        input_size = input_.size()
        output_size = (input_size[0] * world_size, ) + input_size[1:]
        output_tensor = torch.empty(output_size, dtype=input_.dtype, device=input_.device)
        if _COLLECTIVE_MARK_STEP:
            htorch.core.mark_step()
        dist.all_gather_into_tensor(output_tensor, input_, group=self.device_group)
        output_tensor = output_tensor.reshape((world_size, ) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        output_tensor = output_tensor.reshape(input_size[:dim] + (world_size * input_size[dim], ) +
                                              input_size[dim + 1:])
        return output_tensor

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if extra_tensors is not None:
            raise NotImplementedError("extra_tensors is not supported for HPU")
        return hidden_states, router_logits

    def combine(self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False) -> torch.Tensor:
        if htorch.utils.internal.is_lazy():
            htorch.core.mark_step()
        assert self.dp_group is not None
        assert hidden_states.dim() == 2, "Input hidden states must be 2D"

        dp_metadata = get_hpu_dp_metadata()
        if dp_metadata is not None:
            local_hidden_states = dp_metadata.local_hidden_states
        else:
            local_num_tokens = hidden_states.size(0) // self.world_size if is_sequence_parallel else hidden_states.size(
                0) // self.dp_world_size
            local_hidden_states = torch.empty((local_num_tokens, hidden_states.size(-1)),
                                              device=hidden_states.device,
                                              dtype=hidden_states.dtype)

        torch.distributed.reduce_scatter_tensor(
            local_hidden_states,
            hidden_states,
            group=get_ep_group().device_group if is_sequence_parallel else self.dp_group.device_group)
        hidden_states = local_hidden_states
        return hidden_states
