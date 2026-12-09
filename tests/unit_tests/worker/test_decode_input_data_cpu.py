# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU check of the device tensors HPUModelRunner._create_decode_input_data emits.

Exercises the packed staging fast path (sync: slots/positions/token_ids,
async: slots/positions only) and the per-tensor fallback through the real
function; all outputs must stay dtype/shape/value identical.
"""
import sys
import types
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


_stubbed = set(sys.modules)
_had_hpu = hasattr(torch, "hpu")
_install_habana_cpu_stub()
try:
    from vllm_gaudi.extension.bucketing.common import HPUBucketingManager  # noqa: E402
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner  # noqa: E402
finally:
    if not _HAS_HPU_STACK:
        for _k in set(sys.modules) - _stubbed:
            if _k == "habana_frameworks" or _k.startswith("habana_frameworks."):
                sys.modules.pop(_k, None)
        if not _had_hpu:
            del torch.hpu

BLOCK_SIZE = 128
MAX_NUM_TOKENS = 64
BS_CASES = [1, 2, 4, 8, 16, 32]
# pad block whose pad row tops out at the int32 bound: int64 restore must sign-extend, not wrap
LARGE_PAD_BLOCK_ID = (2**31 - 1 - (BLOCK_SIZE - 1)) // BLOCK_SIZE
# spec_decode (num_tokens=2) contexts: block-boundary crossings, two-block rows and short rows
SPEC_CTX = [127, 126, 0, 125, 128, 200, 127, 64]


def _init(max_num_tokens=MAX_NUM_TOKENS, pad_block_id=-1):
    r = HPUModelRunner.__new__(HPUModelRunner)
    r.device = torch.device("cpu")
    r.pin_memory = False
    r.max_num_tokens = max_num_tokens
    r.attn_block_size = BLOCK_SIZE
    r.model_config = SimpleNamespace(dtype=torch.bfloat16)
    r._PAD_BLOCK_ID = pad_block_id
    r._PAD_SLOT_ID = pad_block_id * BLOCK_SIZE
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
    r.get_dp_padding = lambda n: 0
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


def _expected_full_slots(padded_bs, bs, ctx, pad_block_id):
    """Every decode row, padding included: the first bs rows address the request's
    own block, the padded rows cycle within the pad row (pad_block_id * BLOCK_SIZE).
    Compared against the whole vector so the int32->int64 slot restore is checked
    on the pad rows, which carry the large (near 2**31) and the negative values."""
    e = torch.empty(padded_bs, dtype=torch.int64)
    for i in range(bs):
        c = int(ctx[i])
        blk = c // BLOCK_SIZE
        off = c % BLOCK_SIZE
        e[i] = (blk + 10 + i) * BLOCK_SIZE + off
    pad_slot = pad_block_id * BLOCK_SIZE
    for k in range(bs, padded_bs):
        e[k] = pad_slot + (k - bs) % BLOCK_SIZE
    return e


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


def _assert_full_slots(out, bs, ctx, pad_block_id):
    # the full padded slot vector must be value-exact after the int32 transfer and
    # int64 restore; wrong restore corrupts the large/negative pad rows first
    s = out.attn_metadata.slot_mapping.reshape(-1)
    e = _expected_full_slots(s.numel(), bs, ctx, pad_block_id)
    torch.testing.assert_close(s, e, msg=f"full slot_mapping bs={bs}")


def _spec_case(bs=8):
    """Spec decode: two scheduled tokens per request, deterministic contexts
    spanning block-boundary crossings (pos%128==0), two-block rows, and short
    rows, with non-identity block ids."""
    num_tokens = 2
    ctx = list(SPEC_CTX[:bs])
    pos = torch.zeros(bs * num_tokens, dtype=torch.int64)
    tok = torch.zeros(bs * num_tokens, dtype=torch.int32)
    tb = torch.zeros((bs, 8), dtype=torch.int32)
    nsched = [num_tokens] * bs
    for i in range(bs):
        c = ctx[i]
        # positions: token j sits at context_lens[i]+j (seed token + draft)
        pos[i * num_tokens] = c
        pos[i * num_tokens + 1] = c + 1
        tok[i * num_tokens] = (i % 64) + 3
        tok[i * num_tokens + 1] = (i % 64) + 4
        # longest block the draft token can land in, in kernel-block units
        n = max((c + 1) // BLOCK_SIZE, (c + 2) // BLOCK_SIZE) + 1
        tb[i, :n] = torch.arange(n, dtype=torch.int32) + 100 + i
    return pos, tok, tb, nsched, np.array(ctx, dtype=np.int64), num_tokens


def _expected_spec(bs, pos, tok, ctx, num_tokens):
    """Closed-form positions / token_ids / slots for the num_tokens=2 rows."""
    e_pos = []
    e_tok = []
    e_slot = []
    for i in range(bs):
        c = int(ctx[i])
        for j in range(num_tokens):
            p = c + j
            e_pos.append(p)
            e_tok.append(int(tok[i * num_tokens + j]))
            blk = p // BLOCK_SIZE
            off = p % BLOCK_SIZE
            # block id from row i's own offset table (base 100+i)
            e_slot.append(((blk + 100 + i) * BLOCK_SIZE) + off)
    # positions come back int64: the spec path re-exports them through the int64
    # padded_index buffer (positions.num_tokens == 2)
    return (torch.tensor(e_pos,
                         dtype=torch.int64), torch.tensor(e_tok,
                                                          dtype=torch.int32), torch.tensor(e_slot, dtype=torch.int64))


def _run_spec(bs=8, async_scheduling=False, max_num_tokens=MAX_NUM_TOKENS, pad_block_id=-1):
    r = _init(max_num_tokens, pad_block_id=pad_block_id)
    r.use_async_scheduling = async_scheduling
    pos, tok, tb, nsched, ctx, num_tokens = _spec_case(bs)
    r.positions_cpu[:bs * num_tokens] = pos
    r.input_ids_cpu[:bs * num_tokens] = tok
    out = HPUModelRunner._create_decode_input_data.__get__(r)(bs, nsched, ctx, tb)
    return r, out, (pos, tok, ctx, num_tokens)


def test_decode_input_data_spec_flat_scatter_and_query_loc():
    """The num_tokens=2 path: flat scatter over the preallocated positions /
    token_ids buffers and the vectorized query_start_loc / logits_indices must
    carry each request's seed + draft tokens to the right physical slots."""
    for bs in (1, 2, 8):
        for async_scheduling in (False, True):
            for pad_block_id in (-1, LARGE_PAD_BLOCK_ID):
                r, out, (pos, tok, ctx, num_tokens) = _run_spec(bs, async_scheduling, pad_block_id=pad_block_id)
                e_pos, e_tok, e_slot = _expected_spec(bs, pos, tok, ctx, num_tokens)
                p = out.position_ids.reshape(-1)[:bs * num_tokens].to(torch.int64)
                t = out.token_ids.reshape(-1)[:bs * num_tokens]
                s = out.attn_metadata.slot_mapping.reshape(-1)[:bs * num_tokens]
                # positions may come back int64: in the packed path the high copy
                # casts the whole staging to int64
                assert out.token_ids.dtype == torch.int32
                assert out.attn_metadata.slot_mapping.dtype == torch.int64
                torch.testing.assert_close(p, e_pos, msg=f"positions spec bs={bs} async={async_scheduling}")
                torch.testing.assert_close(t, e_tok, msg=f"token_ids spec bs={bs} async={async_scheduling}")
                torch.testing.assert_close(s, e_slot, msg=f"slot_mapping spec bs={bs} async={async_scheduling}")
                # query_start_loc / logits_indices: last token of each request
                li = out.logits_indices.reshape(-1)[:bs]
                expect_li = torch.tensor([i * num_tokens + (num_tokens - 1) for i in range(bs)], dtype=torch.int32)
                torch.testing.assert_close(li, expect_li, msg=f"logits_indices spec bs={bs} async={async_scheduling}")


def test_decode_input_data_spec_mixed_drafts_pad_slots():
    """Mixed draft counts per request (nsched=[2,1,2,1], num_tokens=2).

    Requests with fewer scheduled tokens than the batch max carry padding rows
    in the [batch, num_tokens] grid; those rows must land in dummy slots (the
    pad block row) rather than address a real block. The real token slots, the
    padded-token slots (closed form PAD_SLOT_ID + k % BLOCK_SIZE, k continuing
    after the real rows) and logits_indices (last token per request) are all
    checked in closed form, independent of the implementation.
    """
    bs = 4
    nsched = [2, 1, 2, 1]
    num_tokens = 2
    # contexts chosen at/around the 128 boundary so the per-row n_j spans blocks
    ctx = [100, 127, 255, 1]
    pad = LARGE_PAD_BLOCK_ID
    r = _init(MAX_NUM_TOKENS, pad_block_id=pad)
    pad_slot = pad * BLOCK_SIZE

    # positions_cpu / input_ids_cpu are packed contiguously in row order
    # (total_num_scheduled_tokens cells, no per-row padding gap); the flat
    # scatter inside the runner restores the grid from them.
    total = sum(nsched)
    positions = torch.zeros(total, dtype=torch.int64)
    tokens = torch.zeros(total, dtype=torch.int32)
    tb = torch.zeros((bs, 8), dtype=torch.int32)
    k = 0
    for i in range(bs):
        c = ctx[i]
        for j in range(nsched[i]):
            positions[k] = c + j
            tokens[k] = k + 40
            k += 1
        # every logical block any token of this request may attend to, offset ids
        n = (c + nsched[i]) // BLOCK_SIZE + 1
        tb[i, :n] = torch.arange(n, dtype=torch.int32) + 100 + i
    ctx_np = np.array(ctx, dtype=np.int64)
    r.positions_cpu[:total] = positions
    r.input_ids_cpu[:total] = tokens
    out = HPUModelRunner._create_decode_input_data.__get__(r)(bs, nsched, ctx_np, tb)

    assert out.token_ids.dtype == torch.int32
    assert out.attn_metadata.slot_mapping.dtype == torch.int64
    s = out.attn_metadata.slot_mapping.reshape(-1)

    # closed-form expected slots: real tokens address their own row's block
    # (base 100+i); padded grid cells go to the pad row, advancing one slot
    # each in flattened row-major order (k continuing after the real rows)
    e = []
    k = 0
    for i in range(bs):
        c = ctx[i]
        for j in range(num_tokens):
            if j < nsched[i]:
                p = c + j
                blk = p // BLOCK_SIZE
                off = p % BLOCK_SIZE
                e.append((blk + 100 + i) * BLOCK_SIZE + off)
            else:
                e.append(pad_slot + k % BLOCK_SIZE)
                k += 1
    torch.testing.assert_close(s[:bs * num_tokens],
                               torch.tensor(e, dtype=torch.int64),
                               msg="mixed-draft slot_mapping closed form")

    # token_ids: grid cell (i, j) holds request i's j-th packed token, else 0
    row_start = np.concatenate(([0], np.cumsum(np.asarray(nsched, dtype=np.int64))[:-1]))
    t = out.token_ids.reshape(-1)
    et = []
    for i in range(bs):
        for j in range(num_tokens):
            et.append(int(tokens[row_start[i] + j]) if j < nsched[i] else 0)
    torch.testing.assert_close(t[:bs * num_tokens],
                               torch.tensor(et, dtype=torch.int32),
                               msg="mixed-draft token_ids closed form")

    # positions: token j sits at context_lens[i] + j; padded cells are 0
    p = out.position_ids.reshape(-1)
    ep = []
    for i in range(bs):
        for j in range(num_tokens):
            ep.append(ctx[i] + j if j < nsched[i] else 0)
    torch.testing.assert_close(p[:bs * num_tokens].to(torch.int64),
                               torch.tensor(ep, dtype=torch.int64),
                               msg="mixed-draft positions closed form")

    # logits_indices: last token index of each request in the flat column-major
    # grid (i * num_tokens + nsched[i] - 1), incl. the odd ones for 1-draft rows
    li = out.logits_indices.reshape(-1)[:bs]
    expect_li = torch.tensor([i * num_tokens + (n - 1) for i, n in enumerate(nsched)], dtype=torch.int32)
    torch.testing.assert_close(li, expect_li, msg="mixed-draft logits_indices")
    assert expect_li.tolist() == [1, 2, 5, 6]


def _run(bs, async_scheduling, max_num_tokens=MAX_NUM_TOKENS, max_concurrent_batches=2, pad_block_id=-1):
    r = _init(max_num_tokens, pad_block_id=pad_block_id)
    r.use_async_scheduling = async_scheduling
    r.vllm_config.max_concurrent_batches = max_concurrent_batches
    pos, tok, tb, nsched, ctx = _case_input(bs)
    r.positions_cpu[:bs] = pos
    r.input_ids_cpu[:bs] = tok
    out = HPUModelRunner._create_decode_input_data.__get__(r)(bs, nsched, ctx, tb)
    return r, out


def test_decode_input_data_packed_path():
    """Fast path: rows <= max_num_tokens, positions int32, no async/spec.

    Three graph inputs leave over one H2D of the packed staging buffer, so
    positions and token_ids (same dtype) stay views of it; slot_mapping is a
    separate value-exact int64 tensor (an int64 cast of the int32 staging).
    The full padded slot vector is checked, so the int32->int64 restore is
    verified on the pad rows carrying the large/negative values, for both the
    default pad row and one topping out at the int32 bound.
    """
    for pad_block_id in (-1, LARGE_PAD_BLOCK_ID):
        for bs in BS_CASES:
            r, out = _run(bs, async_scheduling=False, pad_block_id=pad_block_id)
            pos, tok, tb, nsched, ctx = _case_input(bs)
            _assert(out, bs, pos, tok, ctx)
            packed = r._decode_packed_cpu[0]
            p = out.position_ids
            t = out.token_ids
            s = out.attn_metadata.slot_mapping
            assert p.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr(), \
                "positions must be served from the packed buffer"
            assert t.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr(), \
                "token_ids must be served from the packed buffer"
            assert s.untyped_storage().data_ptr() != packed.untyped_storage().data_ptr(), \
                "slot_mapping must be the int64 cast, not a view of the int32 staging"
            _assert_full_slots(out, bs, ctx, pad_block_id)
            assert r._decode_packed_idx == 1, "staged buffer index must flip after a run"


def test_decode_input_data_packed_identical_to_fallback():
    """The same inputs through packed staging (sync and async) and through
    per-tensor copies: everything must come back value-identical, for the
    default pad row and for a pad row reaching the int32 bound (2**31), so the
    packed staging's int32 transfer and int64 restore is checked on the large
    pad values, not just the small valid slots."""
    for pad_block_id in (-1, LARGE_PAD_BLOCK_ID):
        for bs in BS_CASES:
            _, out_syn = _run(bs, async_scheduling=False, pad_block_id=pad_block_id)
            _, out_async = _run(bs, async_scheduling=True, pad_block_id=pad_block_id)
            _, out_plain = _run(bs, async_scheduling=True, max_concurrent_batches=3, pad_block_id=pad_block_id)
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
            # the full padded slot vectors must agree across every path
            for o in (out_syn, out_async, out_plain):
                _assert_full_slots(o, bs, ctx, pad_block_id)


def test_decode_input_data_per_tensor_path():
    """Fallback: an async pipeline queue deeper than two batches forces the
    per-tensor copies (the packed slots would be rearranged before the transfer)."""
    for bs in BS_CASES:
        r, out = _run(bs, async_scheduling=True, max_concurrent_batches=3)
        pos, tok, tb, nsched, ctx = _case_input(bs)
        _assert(out, bs, pos, tok, ctx)
        assert r._decode_packed_idx == 0, "no staging must happen with an async batch-queue depth above two"


def test_decode_input_data_async_packed_path():
    """Async fast path: positions come back as a view of the packed buffer and
    slot_mapping as a separate value-exact int64 cast of its staging, while
    token_ids stays on the async path's own copy (it is rewritten on device)."""
    for bs in BS_CASES:
        r, out = _run(bs, async_scheduling=True)
        pos, tok, tb, nsched, ctx = _case_input(bs)
        _assert(out, bs, pos, tok, ctx)
        p = out.position_ids
        s = out.attn_metadata.slot_mapping
        t = out.token_ids
        assert p.untyped_storage().data_ptr() == r._decode_packed_cpu[0].untyped_storage().data_ptr(), \
            "async fast path must serve positions from the packed buffer"
        assert s.untyped_storage().data_ptr() != p.untyped_storage().data_ptr(), \
            "slot_mapping must be the int64 cast, not a view of the staging"
        _assert_full_slots(out, bs, ctx, -1)
        assert t.untyped_storage().data_ptr() != p.untyped_storage().data_ptr(), \
            "token_ids must keep the async path's own copy"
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
        # on CPU the H2D keeps the staged storage, so a returned view's pointer
        # identifies which CPU slot the step staged into
        used = [fn(bs, nsched, ctx, tb).position_ids.untyped_storage().data_ptr() for _ in range(3)]
        assert used == [slots[0], slots[1], slots[0]], \
            "consecutive async steps must use different CPU slots and the third must reuse the first"


def test_decode_input_data_async_oversize_fallback():
    """A batch too large for the async packed buffer uses per-tensor copies."""
    bs, max_num_tokens = 32, 16
    r, out = _run(bs, async_scheduling=True, max_num_tokens=max_num_tokens)
    pos, tok, tb, nsched, ctx = _case_input(bs)
    _assert(out, bs, pos, tok, ctx)
    assert r._decode_packed_idx == 0, "no staging must happen above max_num_tokens"
