# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU check of the device tensors HPUModelRunner._create_decode_input_data emits.

Plain decode input prep builds the HPU graph inputs on the host and copies them
to the device; on a CPU host the copies land on the same device, so the position
/ token / slot dtypes, shapes and values the attention kernels consume can be
asserted without a Gaudi card. The packed staging fast path (sync: a packed
buffer for slots/positions/token_ids, async scheduling: the same buffer with
slot_mapping and positions only) and the original per-tensor fallback are
exercised through the real function, and each path must stay dtype/shape/value
identical to the fallback.
"""
import sys
import types
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch

try:
    import habana_frameworks.torch  # noqa: F401

    _HAS_HPU_STACK = True
except ImportError:
    _HAS_HPU_STACK = False


def _install_habana_cpu_stub():
    """Stub the habana_frameworks modules the runner imports at module scope
    so it can be loaded on a host without a Gaudi stack. Attribute access on a
    stub raises, so any accidental device-side use fails loudly."""
    if _HAS_HPU_STACK:
        return

    def _getter(mod_name):

        def _attr(name):
            raise AttributeError(f"habana stub {mod_name}.{name} is not available on this host")

        return _attr

    def _ensure(name):
        if name in sys.modules:
            return sys.modules[name]
        mod = types.ModuleType(name)
        mod.__path__ = []
        mod.__dict__["__getattr__"] = _getter(name)
        sys.modules[name] = mod
        parent, _, child = name.rpartition(".")
        if parent:
            _ensure(parent)
            if not hasattr(sys.modules[parent], child):
                setattr(sys.modules[parent], child, mod)
        return mod

    for name in [
            "habana_frameworks", "habana_frameworks.torch", "habana_frameworks.torch.core",
            "habana_frameworks.torch.utils", "habana_frameworks.torch.utils.experimental",
            "habana_frameworks.torch.utils.internal", "habana_frameworks.torch.internal",
            "habana_frameworks.torch.internal.bridge_config", "habana_frameworks.torch.hpu",
            "habana_frameworks.torch.compile", "habana_frameworks.torch.dynamo",
            "habana_frameworks.torch.dynamo.config", "habana_frameworks.torch.vonneumann", "habana_frameworks.core",
            "habana_frameworks.kernels", "habana_frameworks.utils"
    ]:
        _ensure(name)
    # re-expose torch through the habana alias modules so 'from habana_frameworks.torch import torch' works
    ht = _ensure("habana_frameworks.torch")
    ht.torch = torch
    for k, v in torch.__dict__.items():
        if not k.startswith("_") and not hasattr(ht, k):
            setattr(ht, k, v)

    _ensure("habana_frameworks.torch.utils.internal").is_lazy = lambda: False
    _ensure("habana_frameworks.torch.utils.experimental")._get_device_type = lambda: 0
    _ensure("habana_frameworks.torch.utils.experimental").synDeviceType = SimpleNamespace(synDeviceGaudi2=2,
                                                                                          synDeviceGaudi3=3)
    if not hasattr(torch, "hpu"):
        hpu = types.ModuleType("torch.hpu")
        hpu.Stream = type("Stream", (), {})
        hpu.Event = type("Event", (), {})
        hpu.current_stream = lambda *a, **k: types.SimpleNamespace()
        hpu.is_available = lambda: False
        torch.hpu = hpu


_install_habana_cpu_stub()

from vllm_gaudi.extension.bucketing.common import HPUBucketingManager  # noqa: E402
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner  # noqa: E402

BLOCK_SIZE = 128
MAX_NUM_TOKENS = 64
BS_CASES = [1, 2, 4, 8, 16, 32]


def _init(max_num_tokens=MAX_NUM_TOKENS):
    r = HPUModelRunner.__new__(HPUModelRunner)
    r.device = torch.device("cpu")
    r.pin_memory = False
    r.max_num_tokens = max_num_tokens
    r.attn_block_size = BLOCK_SIZE
    r.model_config = SimpleNamespace(dtype=torch.bfloat16)
    r._PAD_SLOT_ID = -1
    r._PAD_BLOCK_ID = -1
    r.defragmenter = None
    r.uses_mrope = False
    r.use_async_scheduling = False
    r.use_async_spec_decode = False
    r.use_prefix_caching = False
    r.interleaved_sliding_window = False
    r.model_has_chunked_attention = False
    r.use_contiguous_pa = False
    r._mamba_spec_decode = False
    r.num_mamba_like_layers = 0
    r.dsa_index_topk = None
    r._async_spec_prev_num_valid = None
    r.get_dp_padding = partial(lambda n: 0)
    # position/id buffers hold the whole (padded) batch; the packed staging
    # buffer is sized max_num_tokens, which is what gates the fast path
    pos_cap = max(MAX_NUM_TOKENS, max_num_tokens)
    r.positions_cpu = torch.arange(pos_cap, dtype=torch.int64)
    r.input_ids_cpu = (torch.arange(pos_cap, dtype=torch.int32) % 100000) + 7
    r.speculative_config = None
    # stage into the same buffer the product allocates in __init__ (2 * max_num_tokens
    # int64 words, two pinned slots)
    r._decode_packed_cpu = [
        torch.zeros(2 * max_num_tokens, dtype=torch.int64),
        torch.zeros(2 * max_num_tokens, dtype=torch.int64),
    ]
    r._decode_packed_idx = 0
    r.vllm_config = SimpleNamespace(max_concurrent_batches=2)
    bm = HPUBucketingManager()
    bm.initialize(max_num_seqs=max(64, max_num_tokens),
                  max_num_prefill_seqs=1,
                  block_size=BLOCK_SIZE,
                  max_num_batched_tokens=max(64, max_num_tokens),
                  max_model_len=256)
    r.bucketing_manager = bm
    return r


def _case_input(bs):
    """Deterministic plain decode: one token per request, 3 blocks in use,
    non-identity block ids (a per-row 10 + i offset), so a slot computed from
    the positions or from another row's block table is detectable."""
    ctx = [BLOCK_SIZE * 2 + (i % 7) + 1 for i in range(bs)]
    pos = torch.tensor(ctx, dtype=torch.int64)
    tok = (torch.arange(bs, dtype=torch.int32) % 64) + 3
    tb = torch.zeros((bs, 8), dtype=torch.int32)
    for i in range(bs):
        n = (ctx[i] + 1) // BLOCK_SIZE + 1
        tb[i, :n] = torch.arange(n, dtype=torch.int32) + 10 + i
    nsched = [1] * bs
    ctx_np = np.array(ctx, dtype=np.int64)
    return pos, tok, tb, nsched, ctx_np


def _expected(bs, pos, tok, ctx):
    e_pos = pos.to(torch.int32)
    e_tok = tok
    e_s = []
    for i in range(bs):
        c = int(ctx[i])
        blk = c // BLOCK_SIZE
        off = c % BLOCK_SIZE
        # physical slot from row i's own (offset) block table, not from the position
        e_s.append((blk + 10 + i) * BLOCK_SIZE + off)
    return e_pos, e_tok, torch.tensor(e_s, dtype=torch.int64)


def _assert(out, bs, pos, tok, ctx):
    # valid rows are the first bs (bucketing pads after num_decodes)
    p = out.position_ids.reshape(-1)[:bs]
    t = out.token_ids.reshape(-1)[:bs]
    s = out.attn_metadata.slot_mapping.reshape(-1)[:bs]
    e_pos, e_tok, e_slot = _expected(bs, pos, tok, ctx)
    assert out.position_ids.dtype == torch.int32, f"positions dtype {out.position_ids.dtype} != int32"
    assert out.token_ids.dtype == torch.int32, f"token_ids dtype {out.token_ids.dtype} != int32"
    assert out.attn_metadata.slot_mapping.dtype == torch.int64, \
        f"slot_mapping dtype {out.attn_metadata.slot_mapping.dtype} != int64"
    torch.testing.assert_close(p, e_pos, msg=f"positions bs={bs}")
    torch.testing.assert_close(t, e_tok, msg=f"token_ids bs={bs}")
    torch.testing.assert_close(s, e_slot, msg=f"slot_mapping bs={bs}")


def _packed_batch_size(r, bs):
    """Padded rows the product stages for this test's batch (mirror of
    _case_input: one decode token per request); the helper buckets on the
    same inputs _create_decode_input_data uses."""
    ctx = np.array([BLOCK_SIZE * 2 + (i % 7) + 1 for i in range(bs)], dtype=np.int64)
    num_blocks = int(np.sum(np.ceil((ctx + 1) / BLOCK_SIZE).astype(np.int32)))
    return r.bucketing_manager.find_decode_bucket(bs, num_blocks, False)[0] + r.get_dp_padding(0)


@contextmanager
def _staging_transfer_widths(r, widths):
    """Record the byte width of every transfer issued from the packed
    staging slots (the rows x words extent is only visible at the .to(device)
    call, not in the finished tensors)."""
    slot_ptrs = {b.untyped_storage().data_ptr() for b in r._decode_packed_cpu}
    orig_to = torch.Tensor.to

    def record_to(self, *args, **kwargs):
        if self.untyped_storage().data_ptr() in slot_ptrs:
            widths.append(self.nbytes)
        return orig_to(self, *args, **kwargs)

    torch.Tensor.to = record_to
    try:
        yield
    finally:
        torch.Tensor.to = orig_to


def _run(bs, async_scheduling, max_num_tokens=MAX_NUM_TOKENS, max_concurrent_batches=2, widths=None):
    r = _init(max_num_tokens)
    r.use_async_scheduling = async_scheduling
    r.vllm_config.max_concurrent_batches = max_concurrent_batches
    pos, tok, tb, nsched, ctx = _case_input(bs)
    r.positions_cpu[:bs] = pos
    r.input_ids_cpu[:bs] = tok
    if widths is None:
        out = HPUModelRunner._create_decode_input_data.__get__(r)(bs, nsched, ctx, tb)
    else:
        with _staging_transfer_widths(r, widths):
            out = HPUModelRunner._create_decode_input_data.__get__(r)(bs, nsched, ctx, tb)
    return r, out


def test_decode_input_data_packed_path():
    """Fast path: rows <= max_num_tokens, positions int32, no async/spec.

    The three graph inputs come back from one packed source buffer, so in
    addition to the value/dtype/shape checks they must share that storage.
    """
    for bs in BS_CASES:
        widths: list[int] = []
        r, out = _run(bs, async_scheduling=False, widths=widths)
        pos, tok, tb, nsched, ctx = _case_input(bs)
        _assert(out, bs, pos, tok, ctx)
        p, t, s = out.position_ids, out.token_ids, out.attn_metadata.slot_mapping
        assert (p.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() == s.untyped_storage().data_ptr()), \
            "fast path must serve positions/token_ids/slot_mapping from one packed buffer"
        # one H2D per step, slots+positions+token_ids = 4 int32 words per (padded) row
        rows = _packed_batch_size(r, bs)
        assert widths == [rows * 16], f"sync packed transfer must move rows*16 bytes, got {widths}"
        assert r._decode_packed_idx == 1, "staged buffer index must flip after a run"


def test_decode_input_data_packed_identical_to_fallback():
    """The same inputs through packed staging (sync and async) and through
    per-tensor copies: everything must come back value-identical."""
    for bs in BS_CASES:
        _, out_syn = _run(bs, async_scheduling=False)
        _, out_async = _run(bs, async_scheduling=True)
        _, out_plain = _run(bs, async_scheduling=True, max_concurrent_batches=3)
        pos, tok, tb, nsched, ctx = _case_input(bs)
        e_pos, e_tok, e_slot = _expected(bs, pos, tok, ctx)
        triples = (("positions", out_syn.position_ids, out_async.position_ids, out_plain.position_ids, e_pos,
                    torch.int32), ("token_ids", out_syn.token_ids, out_async.token_ids, out_plain.token_ids, e_tok,
                                   torch.int32),
                   ("slot_mapping", out_syn.attn_metadata.slot_mapping, out_async.attn_metadata.slot_mapping,
                    out_plain.attn_metadata.slot_mapping, e_slot, torch.int64))
        for name, a, b, c, e, dt in triples:
            assert a.dtype == b.dtype == c.dtype == dt and a.shape == b.shape == c.shape
            # valid rows are the first bs (bucketing pads after num_decodes)
            torch.testing.assert_close(a.reshape(-1)[:bs], e.reshape(-1), msg=f"{name} staged vs expected bs={bs}")
            torch.testing.assert_close(a.reshape(-1), b.reshape(-1), msg=f"{name} sync vs async staged bs={bs}")
            torch.testing.assert_close(a.reshape(-1), c.reshape(-1), msg=f"{name} staged vs fallback bs={bs}")


def test_decode_input_data_per_tensor_path():
    """Fallback: an async pipeline queue deeper than two batches forces the
    per-tensor copies (the packed slots would be rearranged before the transfer)."""
    for bs in BS_CASES:
        r, out = _run(bs, async_scheduling=True, max_concurrent_batches=3)
        pos, tok, tb, nsched, ctx = _case_input(bs)
        _assert(out, bs, pos, tok, ctx)
        assert r._decode_packed_idx == 0, "no staging must happen with an async batch-queue depth above two"


def test_decode_input_data_async_packed_path():
    """Async fast path: slot_mapping and positions come back from the packed
    buffer, while token_ids stays on the async path's own copy."""
    for bs in BS_CASES:
        widths: list[int] = []
        r, out = _run(bs, async_scheduling=True, widths=widths)
        pos, tok, tb, nsched, ctx = _case_input(bs)
        _assert(out, bs, pos, tok, ctx)
        p = out.position_ids
        s = out.attn_metadata.slot_mapping
        t = out.token_ids
        assert p.untyped_storage().data_ptr() == s.untyped_storage().data_ptr(), \
            "async fast path must serve slot_mapping/positions from the packed buffer"
        assert t.untyped_storage().data_ptr() != p.untyped_storage().data_ptr(), \
            "token_ids must keep the async path's own copy"
        # token_ids is rewritten on device, so the H2D ships slots+positions = 3 words/row
        rows = _packed_batch_size(r, bs)
        assert widths == [rows * 12], f"async packed transfer must move rows*12 bytes, got {widths}"
        assert r._decode_packed_idx == 1, "staged buffer index must flip after a run"


def test_decode_input_data_async_double_buffering():
    """The packed staging is double-buffered: consecutive async steps must
    stage into different CPU slots and the third must reuse the first."""
    for bs in BS_CASES:
        r = _init(MAX_NUM_TOKENS)
        r.use_async_scheduling = True
        pos, tok, tb, nsched, ctx = _case_input(bs)
        r.positions_cpu[:bs] = pos
        r.input_ids_cpu[:bs] = tok
        fn = HPUModelRunner._create_decode_input_data.__get__(r)
        slots = [b.untyped_storage().data_ptr() for b in r._decode_packed_cpu]
        # on CPU the H2D keeps the staged storage, so the returned buffer's
        # pointer identifies which CPU slot the step staged into
        used = [fn(bs, nsched, ctx, tb).attn_metadata.slot_mapping.untyped_storage().data_ptr() for _ in range(3)]
        assert used == [slots[0], slots[1], slots[0]], \
            "consecutive async steps must use different CPU slots and the third must reuse the first"


def test_decode_input_data_async_oversize_fallback():
    """A batch too large for the async packed buffer uses per-tensor copies."""
    bs, max_num_tokens = 32, 16
    r, out = _run(bs, async_scheduling=True, max_num_tokens=max_num_tokens)
    pos, tok, tb, nsched, ctx = _case_input(bs)
    _assert(out, bs, pos, tok, ctx)
    assert r._decode_packed_idx == 0, "no staging must happen above max_num_tokens"
