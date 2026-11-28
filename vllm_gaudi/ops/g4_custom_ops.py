"""Granite 4.0-H POC: custom TPC kernels exposed through the Habana user custom op API.

The library (granite4/custom_op/g4_ops*.so, or the single-op mamba2_ssm_op*.so of stage 1) is named by
VLLM_MAMBA_SSM_KERNEL_LIB; its kernels must be present in the libtpc_kernels.so on GC_KERNEL_PATH.
Ops are reached as torch.ops.custom_op.<name>.
"""
import os

import torch

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()
_loaded: bool | None = None


def load() -> bool:
    """Load the op library once; False if no library is configured."""
    global _loaded
    if _loaded is None:
        lib = os.environ.get("VLLM_MAMBA_SSM_KERNEL_LIB", "")
        _loaded = bool(lib)
        if lib:
            torch.ops.load_library(lib)
            logger.info("Granite4 custom TPC ops loaded from %s", lib)
    return _loaded


def has(name: str) -> bool:
    return load() and hasattr(torch.ops.custom_op, name)


def deinterleave(t: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Reorders the last dim per `block` elements to [even elements | odd elements].

    A bf16 TPC vector converts to two float32 vectors of its even and odd lanes, so the float32
    operands of a bf16 kernel are stored in that order.
    """
    idx = torch.arange(t.shape[-1], device=t.device).view(-1, block)
    return t.index_select(-1, torch.cat([idx[:, 0::2], idx[:, 1::2]], dim=1).flatten()).contiguous()
