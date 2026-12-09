# SPDX-License-Identifier: Apache-2.0
"""Llama-4 POC: report device memory of weights as read-only (VLLM_L4_READONLY=1)."""
import ctypes
import torch

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

_done = [False]


def get_storage_size(st):
    """Return the size of the storage in bytes."""
    if callable(st.nbytes):
        return st.nbytes()
    return st.nbytes


def collect_readonly_ranges(model, kv_caches=None, device_filter="hpu"):
    """Collect memory ranges of immutable model weights and INC tensors."""
    seen = set()
    begins, ends = [], []
    total = 0
    excluded = 0

    # 1. Named parameters and persistent buffers
    tensors = []
    for p in model.parameters():
        tensors.append(p)
    for b in model.buffers():
        if getattr(b, 'persistent', True):
            tensors.append(b)

    # 2. INC quantized tensors: identified by specific attribute names on modules
    inc_attr_names = {"weight", "scale_input", "scale_weight", "w13_list", "w2_list"}
    for m in model.modules():
        for name, attr in m.__dict__.items():
            if name in inc_attr_names and isinstance(attr, torch.Tensor):
                tensors.append(attr)

    # 3. Identify KV cache ranges to exclude
    kv_ranges = []
    if kv_caches:
        for cache in kv_caches:
            t_list = cache if isinstance(cache, (list, tuple)) else [cache]
            for t in t_list:
                if isinstance(t, torch.Tensor) and t.device.type == device_filter:
                    try:
                        st = t.untyped_storage()
                        size = get_storage_size(st)
                        kv_ranges.append((st.data_ptr(), st.data_ptr() + size))
                    except (RuntimeError, AttributeError):
                        continue

    for t in tensors:
        if not isinstance(t, torch.Tensor) or t.device.type != device_filter:
            continue
        try:
            st = t.untyped_storage()
            ptr = st.data_ptr()
            size = get_storage_size(st)
        except (RuntimeError, AttributeError):
            continue
        
        if ptr == 0 or ptr in seen:
            continue
        
        overlaps = False
        for kv_start, kv_end in kv_ranges:
            if not (ptr + size <= kv_start or ptr >= kv_end):
                overlaps = True
                break
        
        if overlaps:
            excluded += 1
            continue
            
        seen.add(ptr)
        begins.append(ptr)
        ends.append(ptr + size)
        total += size

    return begins, ends, total, excluded


def maybe_report(model, kv_caches=None):
    from vllm_gaudi.extension import features
    if not features.get_config().l4_readonly or _done[0]:
        return
    _done[0] = True
    try:
        fn = ctypes.CDLL(None).l4_set_readonly
    except AttributeError:
        logger.warning("L4_READONLY: the plugin has no l4_set_readonly (needs libs/pt57_g13s4 or later)")
        return

    begins, ends, total, excluded = collect_readonly_ranges(model, kv_caches, device_filter="hpu")
    n = len(begins)
    arr = ctypes.c_uint64 * n
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    fn(arr(*begins), arr(*ends), n)
    logger.info("L4_READONLY: %d storages, %.1f GiB reported as read-only (%d KV overlaps excluded)", 
                n, total / 2**30, excluded)
