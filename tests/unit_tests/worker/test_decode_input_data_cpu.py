# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU check of the device tensors HPUModelRunner._create_decode_input_data emits.

Plain decode input prep builds the HPU graph inputs on the host and copies them
to the device; on a CPU host the copies land on the same device, so the position
/ token / slot dtypes, shapes and values the attention kernels consume can be
asserted without a Gaudi card. Both the packed staging fast path and the
original per-tensor fallback are exercised through the real function. The fast
path must stay dtype/shape/value identical to the fallback and must serve the
three graph inputs from one packed buffer (one H2D on HPU).
"""
import sys
import types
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
    r._decode_packed_cpu = [
        torch.zeros(2 * max_num_tokens, dtype=torch.int64),
        torch.zeros(2 * max_num_tokens, dtype=torch.int64),
    ]
    r._decode_packed_idx = 0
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


def _run(bs, async_scheduling, max_num_tokens=MAX_NUM_TOKENS):
    r = _init(max_num_tokens)
    r.use_async_scheduling = async_scheduling
    pos, tok, tb, nsched, ctx = _case_input(bs)
    r.positions_cpu[:bs] = pos
    r.input_ids_cpu[:bs] = tok
    out = HPUModelRunner._create_decode_input_data.__get__(r)(bs, nsched, ctx, tb)
    return r, out


def test_decode_input_data_packed_path():
    """Fast path: rows <= max_num_tokens, positions int32, no async/spec.

    The three graph inputs come back from one packed source buffer, so in
    addition to the value/dtype/shape checks they must share that storage.
    """
    for bs in BS_CASES:
        r, out = _run(bs, async_scheduling=False)
        pos, tok, tb, nsched, ctx = _case_input(bs)
        _assert(out, bs, pos, tok, ctx)
        p, t, s = out.position_ids, out.token_ids, out.attn_metadata.slot_mapping
        assert (p.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() == s.untyped_storage().data_ptr()), \
            "fast path must serve positions/token_ids/slot_mapping from one packed buffer"
        assert r._decode_packed_idx == 1, "staged buffer index must flip after a run"


def test_decode_input_data_packed_identical_to_fallback():
    """Same inputs through both paths: the fast path must be value-identical."""
    for bs in BS_CASES:
        _, out_staged = _run(bs, async_scheduling=False)
        _, out_plain = _run(bs, async_scheduling=True)
        pos, tok, tb, nsched, ctx = _case_input(bs)
        e_pos, e_tok, e_slot = _expected(bs, pos, tok, ctx)
        for name, a, b, e, dt in (("positions", out_staged.position_ids, out_plain.position_ids, e_pos, torch.int32),
                                  ("token_ids", out_staged.token_ids, out_plain.token_ids, e_tok,
                                   torch.int32), ("slot_mapping", out_staged.attn_metadata.slot_mapping,
                                                  out_plain.attn_metadata.slot_mapping, e_slot, torch.int64)):
            assert a.dtype == b.dtype == dt and a.shape == b.shape
            torch.testing.assert_close(a.reshape(-1), b.reshape(-1), msg=f"{name} staged vs fallback bs={bs}")


def test_decode_input_data_per_tensor_path():
    """Fallback: async scheduling forces per-tensor copies."""
    for bs in BS_CASES:
        _, out = _run(bs, async_scheduling=True)
        pos, tok, tb, nsched, ctx = _case_input(bs)
        _assert(out, bs, pos, tok, ctx)


def test_decode_input_data_oversize_fallback():
    """A plain batch too large for the packed buffer uses per-tensor copies."""
    bs, max_num_tokens = 32, 16
    r, out = _run(bs, async_scheduling=False, max_num_tokens=max_num_tokens)
    pos, tok, tb, nsched, ctx = _case_input(bs)
    _assert(out, bs, pos, tok, ctx)
    assert r._decode_packed_idx == 0, "no staging must happen above max_num_tokens"
