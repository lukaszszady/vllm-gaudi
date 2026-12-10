# SPDX-License-Identifier: Apache-2.0
"""Llama-4 POC: CPU placement of the worker threads (VLLM_L4_PIN=1).

The HPU graph replay of a decode step is ~7.5 ms of C++ work on the worker's main thread; in every server instance
one or two ranks are ~25% slower in every stage of the launch path, and the slowest rank sets the step. Here the main
thread of every rank gets a physical core of its own on the NUMA node of its card (its SMT sibling stays idle), and
the other threads of the process get the rest of that node. Threads created later by the main thread inherit its
single CPU, so the placement is repeated every VLLM_L4_PIN_EVERY decode steps.

VLLM_L4_PIN_MAP=r:cpu,...   override the main CPU of a rank (default: 7 cores apart from the first core of the node)
"""
import os
import threading

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

ENABLED = os.environ.get("VLLM_L4_PIN", "0") == "1"
EVERY = int(os.environ.get("VLLM_L4_PIN_EVERY", "2000"))


def _read(path):
    try:
        return open(path).read().strip()
    except OSError:
        return ""


def _parse_list(s):
    out = set()
    for part in s.split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def _siblings(cpu):
    s = _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    return _parse_list(s) if s else {cpu}


def _node_cpus(node):
    return _parse_list(_read(f"/sys/devices/system/node/node{node}/cpulist"))


def _card_node(rank):
    """NUMA node of the card for a given local rank."""
    modules_env = os.environ.get("HABANA_VISIBLE_MODULES", "")
    if not modules_env:
        return 0
    modules = modules_env.split(",")
    if rank >= len(modules):
        return 0
    target_module_id = modules[rank]
    for d in sorted(os.listdir("/sys/class/accel")):
        if not d.startswith("accel") or "control" in d:
            continue
        if _read(f"/sys/class/accel/{d}/device/module_id") == target_module_id:
            n = _read(f"/sys/class/accel/{d}/device/numa_node")
            return int(n) if n and n.lstrip("-").isdigit() and int(n) >= 0 else 0
    return 0


class _Pin:

    def __init__(self):
        self.done = False
        self.steps = 0
        self.main_cpu = None
        self.others = None
        self.main_tid = None


_p = _Pin()


def _plan(rank, world=None):
    if world is None:
        from vllm_gaudi.v1.worker.hpu_worker import get_tensor_model_parallel_world_size
        world = get_tensor_model_parallel_world_size()
    allowed = os.sched_getaffinity(0)
    node = _card_node(rank)
    cpus = sorted(_node_cpus(node) & allowed)
    # physical cores of the node in order: the first CPU of each sibling set
    cores = []
    seen = set()
    for c in cpus:
        if c in seen:
            continue
        sib = _siblings(c)
        seen |= sib
        cores.append(min(sib & allowed) if sib & allowed else c)
    ranks_on_node = [r for r in range(world) if _card_node(r) == node]
    override = {}
    for kv in os.environ.get("VLLM_L4_PIN_MAP", "").split(","):
        if ":" in kv:
            r, c = kv.split(":")
            override[int(r)] = int(c)
    mains = {}
    for i, r in enumerate(ranks_on_node):
        mains[r] = override.get(r, cores[min(2 + 7 * i, len(cores) - 1)])
    reserved = set()
    for c in mains.values():
        reserved |= _siblings(c)
    others = set(cpus) - reserved
    return mains[rank], others, node


def maybe_pin(rank):
    if not ENABLED:
        return
    _p.steps += 1
    if _p.done and _p.steps % EVERY:
        return
    try:
        if not _p.done:
            _p.main_cpu, _p.others, node = _plan(rank)
            _p.main_tid = threading.get_native_id()
            os.sched_setaffinity(0, {_p.main_cpu})
            logger.info("L4_PIN rank %d: main thread %d -> cpu %d (node %d), %d other cpus", rank, _p.main_tid,
                        _p.main_cpu, node, len(_p.others))
            _p.done = True
        moved = 0
        for tid in os.listdir("/proc/self/task"):
            t = int(tid)
            if t == _p.main_tid:
                continue
            try:
                if os.sched_getaffinity(t) != _p.others:
                    os.sched_setaffinity(t, _p.others)
                    moved += 1
            except OSError:
                pass
        if moved and _p.steps > 1:
            logger.info("L4_PIN rank %d: %d threads moved off the main cpu at step %d", rank, moved, _p.steps)
    except Exception as e:  # never break the step over placement
        logger.warning("L4_PIN failed: %s", e)
        _p.done = True
