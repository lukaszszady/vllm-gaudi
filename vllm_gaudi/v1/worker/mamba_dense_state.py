"""Bookkeeping for dense Mamba decode state buffers (Granite 4.0-H POC, VLLM_MAMBA_DENSE_STATE=1).

In the regular decode path every Mamba layer reads the conv/SSM state rows of the decode batch from the
state cache through slot indices and writes them back, every step. With dense buffers the state of the
decode batch stays in per-layer [batch, ...] tensors - the output of one step is the input of the next -
and the cache is only touched when the decode batch changes:

    MODE_CACHE   regular path (read the cache, write it back)
    MODE_REFILL  rows are read from the cache through the slot indices, the new state stays dense
    MODE_DENSE   rows are read from and written to the dense buffers only

Before a MODE_REFILL step the dense rows of requests that are still scheduled on the same state slots
are written back to the cache (flush); rows of requests that left the batch are dropped. The cache slot
of a dropped request is stale from then on, which is fine as long as that request never decodes again
without a prefill pass (finished requests; preempted requests are prefilled from scratch). That
assumption is checked: decoding a dropped request from its stale slot raises.

This file has no dependencies so the logic can be tested without a device (tools/test_dense_tracker.py).
"""

MODE_CACHE, MODE_REFILL, MODE_DENSE = 0, 1, 2


class DenseStateTracker:

    def __init__(self):
        self.reset()

    def reset(self):
        self.rows = None  # request ids of the decode rows held in the dense buffers, in row order
        self.row_slots = None  # state slots (one per cache group) of each of those rows
        self.padded_bs = 0  # padded batch size of the dense buffers
        self.dropped = {}  # request id -> slots whose cached state is stale

    def begin_step(self, rows, row_slots, padded_bs, scheduled_slots, prefill_req_ids=()):
        """Decide how the decode pass of this step handles the state. Call before any forward pass.

        rows: request ids of the decode batch rows, in row order (without padding rows).
        row_slots: for each of them the tuple of its state slots (one per cache group).
        padded_bs: padded decode batch size.
        scheduled_slots: callable returning {request id: slots tuple} of every request scheduled in
            this step (decodes and prefills); only called when the decode batch changed.
        prefill_req_ids: requests that run a prefill pass in this step (their cached state is rewritten).

        Returns (mode, flush). flush is None or one bool per dense row of the previous decode step:
        True = write this row back to its slots before any forward pass of this step.
        """
        rows = list(rows)
        row_slots = [tuple(s) for s in row_slots]
        for r in prefill_req_ids:
            self.dropped.pop(r, None)
        if (self.rows is not None and rows and rows == self.rows and padded_bs == self.padded_bs
                and row_slots == self.row_slots):
            return MODE_DENSE, None
        flush = None
        if self.rows is not None:
            scheduled = scheduled_slots()
            flush = []
            for r, s in zip(self.rows, self.row_slots):
                keep = scheduled.get(r) == s
                flush.append(keep)
                if keep:
                    self.dropped.pop(r, None)
                elif r not in prefill_req_ids:
                    self.dropped[r] = s
            self.rows = None
        stale = [r for r, s in zip(rows, row_slots) if self.dropped.get(r) == s]
        if stale:
            raise RuntimeError(f"Mamba dense state: requests {stale} decode from a state slot whose dense state "
                               "was dropped (unscheduled without preemption?); VLLM_MAMBA_DENSE_STATE is unsafe here")
        return (MODE_REFILL if rows else MODE_CACHE), flush

    def end_step(self, rows, row_slots, padded_bs):
        """The decode pass of this step ran in MODE_REFILL or MODE_DENSE: the dense buffers hold these rows."""
        self.rows = list(rows)
        self.row_slots = [tuple(s) for s in row_slots]
        self.padded_bs = padded_bs

    def prune(self, known_req_ids):
        """Forget dropped requests that no longer exist (finished); call now and then to bound the dict."""
        self.dropped = {r: s for r, s in self.dropped.items() if r in known_req_ids}
