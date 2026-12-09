# SPDX-License-Identifier: Apache-2.0

from typing import Optional
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.base_device_communicator \
    import DeviceCommunicatorBase
from vllm.distributed.parallel_state import GroupCoordinator, get_dp_group, get_tp_group, get_ep_group

import habana_frameworks.torch as htorch  # noqa: F401

import vllm_gaudi.envs as gaudi_envs
from vllm_gaudi.v1.worker.hpu_dp_utils import get_hpu_dp_metadata

_COLLECTIVE_MARK_STEP = gaudi_envs.VLLM_HPU_COLLECTIVE_MARK_STEP
_ONESHOT_AR_MAX_BYTES = gaudi_envs.VLLM_HPU_ONESHOT_AR_MAX_BYTES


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
        # Forward any extra keyword arguments (e.g. ``global_ranks``,
        # ``global_world_size``, ``use_all2all``) to the upstream base
        # constructor. Upstream repeatedly churns this signature, so we
        # capture the trailing params via ``**kwargs`` rather than pinning a
        # fixed list that breaks whenever vLLM adds or removes one.
        super().__init__(cpu_group, device, device_group, unique_name, **kwargs)

        self.dp_group: Optional[GroupCoordinator] = None
        self.dp_rank = 0
        self.dp_world_size = 1
        # assume EP is enabled along with DP
        if "ep" in unique_name:
            self.dp_group = get_dp_group()
            self.dp_rank = self.dp_group.rank_in_group
            self.dp_world_size = self.dp_group.world_size
            self.tp_group = get_tp_group()
        self.world_size = dist.get_world_size(group=self.cpu_group)
        self.rank = dist.get_rank(group=self.cpu_group)
        # Resolved once here so that compiled all_reduce can pass a plain str to the functional op. Left unset
        # under compile_on_one_rank, which needs the live ProcessGroup so each rank resolves its own group.
        self.device_group_name = (self.device_group.group_name
                                  if self.device_group is not None and not _compile_on_one_rank() else None)

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        # FIXME(kzawora): this is a workaround for a bug in Habana PT bridge
        # occurring when PT_HPU_ENABLE_LAZY_COLLECTIVES=true env var is used
        # (which is required for tensor parallel HPUGraph inference)
        if _COLLECTIVE_MARK_STEP:
            htorch.core.mark_step()

        # One-shot all-reduce: replace reduce-scatter + all-gather with all-gather + local sum
        if not torch.compiler.is_compiling() and _ONESHOT_AR_MAX_BYTES > 0 and self.world_size > 1:
            size_bytes = input_.numel() * input_.element_size()
            if size_bytes <= _ONESHOT_AR_MAX_BYTES:
                dtype, device = input_.dtype, input_.device
                # Use concatenated layout for Gloo/HPU compatibility
                out = torch.empty((self.world_size * input_.numel(), ), dtype=dtype, device=device)
                dist.all_gather_into_tensor(out, input_.contiguous().view(-1), group=self.device_group)
                out = out.view(self.world_size, *input_.shape)

                acc_dtype = torch.float32 if dtype.is_floating_point else None
                result = out.sum(dim=0, dtype=acc_dtype).to(dtype) if acc_dtype else out.sum(dim=0)

                input_.copy_(result)
                return input_

        if torch.compiler.is_compiling() and self.device_group_name is not None:
            # Emit the ops dynamo would remap dist.all_reduce to, but skip the remap itself: it inlines
            # _functional_collectives, whose group resolution reads compile_on_one_rank from a ConfigModule
            # (torch.distributed.config, or torch.compiler.config on newer torch) and so bakes a slow config
            # guard into every cache entry holding an all_reduce.
            reduced = torch.ops._c10d_functional.all_reduce(input_, "sum", self.device_group_name)
            input_.copy_(torch.ops._c10d_functional.wait_tensor(reduced))
            return input_
        dist.all_reduce(input_, group=self.device_group)
        return input_

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        world_size = self.world_size
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()
        input_size = input_.size()
        # Allocate output tensor.
        # NOTE: we have to use concat-style all-gather here,
        # stack-style all-gather has compatibility issues with
        # torch.compile . see https://github.com/pytorch/pytorch/issues/138795
        output_size = (input_size[0] * world_size, ) + input_size[1:]
        output_tensor = torch.empty(output_size, dtype=input_.dtype, device=input_.device)
        # All-gather.
        if _COLLECTIVE_MARK_STEP:
            htorch.core.mark_step()
        dist.all_gather_into_tensor(output_tensor, input_, group=self.device_group)
        # Reshape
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
        # Use dispatch_tensor in the plugin FusedMoEMethod for better performance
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
