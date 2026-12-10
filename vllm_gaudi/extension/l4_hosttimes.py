# SPDX-License-Identifier: Apache-2.0
"""Llama-4 POC: host time of the decode steps without a profiler (VLLM_L4_HOST_TIMES=N).

Every worker records perf_counter_ns marks of the decode-only steps into a preallocated array and logs a summary
(p10/p50/p90 in ms) every N steps. A step is the span between two entries into execute_model; its parts are:
  upd      execute_model (state update of the input batch)
  gap      execute_model return -> sample_tokens entry (engine/worker loop)
  prep     input preparation (_prepare_inputs)
  pre      the rest of sample_tokens before the forward (kv connector, lora, mark_step)
  fwd      model.forward: the HPU graph replay, i.e. the launches of all its segments on the host
  logits   compute_logits (lm_head and the logits all-gather as lazy ops)
  samp     the sampler (lazy ops and their graph launch)
  post     the rest of sample_tokens (output object, asynchronous D2H copy)
  idle     sample_tokens return -> next execute_model entry
  wait     time get_output (async output thread) blocks in the event synchronize of the D2H copy
  lag      sample_tokens return -> the D2H copy of that step is done (how far the device is behind the host)

Sensitivity test switches (to tell which side sets the step):
  VLLM_L4_HOST_DELAY_US=U   busy-wait U microseconds on the worker thread (GIL held) before every decode forward
  VLLM_L4_DEV_DELAY=S       one extra bf16 matmul [S, S] x [S, S] per decode step on the compute stream, after the
                            forward; compare two sizes, which cost the same host launch but different device time
"""
import os
import time

import numpy as np

from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

N = int(os.environ.get("VLLM_L4_HOST_TIMES", "0"))
HOST_DELAY_NS = int(float(os.environ.get("VLLM_L4_HOST_DELAY_US", "0")) * 1000)
DEV_DELAY = int(os.environ.get("VLLM_L4_DEV_DELAY", "0"))
ENABLED = N > 0
ACTIVE = ENABLED or HOST_DELAY_NS > 0 or DEV_DELAY > 0
now = time.perf_counter_ns

FIELDS = ("exec_in", "exec_out", "st_in", "prep_out", "fwd_in", "fwd_out", "logits_out", "samp_out", "st_out")
_IDX = {f: i for i, f in enumerate(FIELDS)}
PARTS = ("period", "upd", "gap", "prep", "pre", "fwd", "logits", "samp", "post", "idle", "wait", "lag")


class _State:

    def __init__(self):
        self.cur = np.zeros(len(FIELDS), dtype=np.int64)
        self.rows = np.zeros((max(N, 1) + 1, len(FIELDS)), dtype=np.int64)
        self.seq = np.zeros(max(N, 1) + 1, dtype=np.int64)
        self.step = 0
        self.n = 0
        self.waits = []
        self.lags = []
        self.decode = False
        self.steps = 0
        self.dev_a = None


_s = _State()


def mark(field):
    _s.cur[_IDX[field]] = now()


def exec_in():
    t = now()
    _s.step += 1
    _s.cur[:] = 0
    _s.cur[_IDX["exec_in"]] = t


def set_decode(flag):
    _s.decode = flag


def host_delay():
    if HOST_DELAY_NS > 0 and _s.decode:
        end = now() + HOST_DELAY_NS
        while now() < end:
            pass


def dev_delay(device):
    if DEV_DELAY <= 0 or not _s.decode:
        return None
    import torch
    if _s.dev_a is None:
        _s.dev_a = torch.full((DEV_DELAY, DEV_DELAY), 0.001, dtype=torch.bfloat16, device=device)
    return torch.matmul(_s.dev_a, _s.dev_a)


def output_created():
    return now() if ENABLED else 0


def output_synced(t_created, t_wait_start):
    if not ENABLED or not t_created:
        return
    t = now()
    _s.waits.append(t - t_wait_start)
    _s.lags.append(t - t_created)


def st_out():
    t = now()
    _s.cur[_IDX["st_out"]] = t
    if not _s.decode:
        return
    row = _s.rows[_s.n]
    row[:] = _s.cur
    _s.seq[_s.n] = _s.step
    _s.n += 1
    if _s.n >= N:
        _summary()
        _s.n = 0


def _pct(x):
    x = np.asarray(x, dtype=np.float64) / 1e6
    if x.size == 0:
        return "-"
    p10, p50, p90 = np.percentile(x, [10, 50, 90])
    return f"{p10:.3f}/{p50:.3f}/{p90:.3f}"


def _summary():
    r = _s.rows[:_s.n]
    c = {f: r[:, _IDX[f]] for f in FIELDS}
    ok = np.all(r > 0, axis=1)
    parts = {
        "upd": c["exec_out"] - c["exec_in"],
        "gap": c["st_in"] - c["exec_out"],
        "prep": c["prep_out"] - c["st_in"],
        "pre": c["fwd_in"] - c["prep_out"],
        "fwd": c["fwd_out"] - c["fwd_in"],
        "logits": c["logits_out"] - c["fwd_out"],
        "samp": c["samp_out"] - c["logits_out"],
        "post": c["st_out"] - c["samp_out"],
    }
    period = np.diff(c["exec_in"])
    idle = c["exec_in"][1:] - c["st_out"][:-1]
    consecutive = ok[1:] & ok[:-1] & (np.diff(_s.seq[:_s.n]) == 1)
    out = {"period": period[consecutive], "idle": idle[consecutive]}
    out.update({k: v[ok] for k, v in parts.items()})
    out["wait"] = _s.waits
    out["lag"] = _s.lags
    _s.steps += _s.n
    msg = " ".join(f"{k}={_pct(out[k])}" for k in PARTS)
    logger.info("L4_HOST_TIMES steps=%d n=%d consecutive=%d (ms p10/p50/p90) %s", _s.steps, _s.n, int(consecutive.sum()),
                msg)
    _s.waits = []
    _s.lags = []
