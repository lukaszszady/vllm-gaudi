# SPDX-License-Identifier: Apache-2.0
"""Llama-4 POC: report the device memory of the weights to the PyTorch plugin as read-only (VLLM_L4_READONLY=1).

Every launch of an HPU graph segment registers all its inputs as written by it (write-after-read events) and waits
for the last producer of every input; for the weights both are useless after the warmup, nothing writes them. With
a PyTorch plugin that provides l4_set_readonly (enabled by PT_HPU_L4_FIX bit 16) the launches skip the inputs inside the reported ranges.
Reported once, at the first decode step after the warmup: the storages of all parameters and buffers of the model on
the device (the KV cache is not among them).
"""
import ctypes
import os

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

ENABLED = os.environ.get("VLLM_L4_READONLY", "0").lower() in ("1", "true")
_done = [False]


def maybe_report(model):
    if not ENABLED or _done[0]:
        return
    _done[0] = True
    try:
        fn = ctypes.CDLL(None).l4_set_readonly
    except AttributeError:
        logger.warning(
            "L4_READONLY: the plugin has no l4_set_readonly (needs a PyTorch plugin that provides l4_set_readonly)")
        return
    seen = set()
    begins, ends = [], []
    total = 0
    skipped = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.device.type != "hpu":
            continue
        try:
            st = t.untyped_storage()
            ptr = st.data_ptr()
        except RuntimeError:  # storages released by the INC conversion
            skipped += 1
            continue
        if ptr == 0 or ptr in seen:
            continue
        seen.add(ptr)
        begins.append(ptr)
        ends.append(ptr + st.nbytes())
        total += st.nbytes()
    n = len(begins)
    arr = ctypes.c_uint64 * n
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    fn(arr(*begins), arr(*ends), n)
    logger.info("L4_READONLY: %d storages, %.1f GiB reported as read-only (%d without a valid storage)", n,
                total / 2**30, skipped)
