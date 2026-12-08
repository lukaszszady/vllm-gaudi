"""Granite 4.0-H custom TPC kernels exposed through the Habana user custom op API.

The op library is named by VLLM_MAMBA_SSM_KERNEL_LIB; its kernels must be present in the libtpc_kernels.so on GC_KERNEL_PATH.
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
