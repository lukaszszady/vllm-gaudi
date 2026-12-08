# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Added by the IBM Team, 2024
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/mamba_mixer2.py

import os

import torch
import torch.nn.functional as F
from torch import nn

from vllm.v1.attention.backend import AttentionMetadata
from vllm.config import CacheConfig, ModelConfig, get_current_vllm_config
from vllm.distributed import (
    divide,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)

from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    Mixer2RMSNormGated,
    MambaMixer2,
)

from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import (
    composed_weight_loader,
    sharded_weight_loader,
)
from vllm.model_executor.utils import set_weight_attrs

from vllm_gaudi.ops.granite_causal_conv1d import (
    granite_causal_conv1d_fn,
    granite_causal_conv1d_fn_token_major,
    granite_causal_conv1d_update,
    granite_causal_conv1d_update_token_major,
)
from vllm_gaudi.ops import g4_custom_ops
from vllm_gaudi.ops.ssd_combined import hpu_mamba_chunk_scan_combined_varlen
from vllm_gaudi.ops.ops_selector import get_selective_state_update_impl
from vllm_gaudi.extension.runtime import get_config
from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()

_FAST_DECODE = os.environ.get("VLLM_MAMBA_FAST_DECODE", "1") == "1"

# Granite 4.0-H POC, FP8 (VLLM_GRANITE_FP8_MAMBA_PROJ): in_proj (its two GEMMs) and out_proj of the mixer as FP8
# GEMMs. The stock quantization config keeps the whole mixer in bf16 (blocklist "mamba"); its projections
# are 137 + 67 MB of weights per layer and decode step, read at the memory limit (48 + 25 us of a 160 us
# mixer). INC cannot patch them here: this mixer calls F.linear on slices of the in_proj weight, not the
# module. So the weights are cast once after loading and the inputs with a static scale in the graph, the
# way INC's patched linears do it (HW-aligned power-of-two scales as CPU tensors for runtime scale patching).
#   measure   record the largest |input| of both projections per layer; the model runner writes them to
#             VLLM_GRANITE_FP8_MAMBA_PROJ_OUT every 500 decode steps
#   <file>    quantize with the input ranges of that file (weights: their own maxabs)
_FP8_PROJ = os.environ.get("VLLM_GRANITE_FP8_MAMBA_PROJ", "")
FP8_PROJ_MEASURE = _FP8_PROJ == "measure"
FP8_PROJ_OUT = os.environ.get("VLLM_GRANITE_FP8_MAMBA_PROJ_OUT", "/tmp/mamba_proj_amax.json")
_FP8_PROJ_FILE = "" if _FP8_PROJ in ("", "0", "measure") else _FP8_PROJ
# Which projections: "both", "in" or "out". The input of out_proj (the gated norm output) is heavy-tailed:
# its largest element is hundreds of times the typical one, so a static scale that covers it pushes the
# typical elements towards the subnormal range of fp8; in_proj reads a plain RMSNorm output.
_FP8_PROJ_WHICH = os.environ.get("VLLM_GRANITE_FP8_MAMBA_PROJ_WHICH", "both")
# Stage 5: finer choice, parts joined with "+": z (the gate GEMM of in_proj), x (the conv / SSM input columns of
# the states GEMM), bcdt (its B, C and dt columns: 384 of 16768 outputs), out (out_proj). "in" = z+x+bcdt,
# "both" = in+out, "inxz" = z+x. With x in FP8 and bcdt not, the states GEMM is split: x in FP8 and a small
# bf16 GEMM for B, C and dt. Reason: an FP8 GEMM output carries about 2% of rounding noise per element; on z
# and x that is noise on a feed-forward path, on dt, B and C it goes into the recurrence of the SSM state
# (h = h * exp(dt * A) + dt * B * x) at every token.
_FP8_PROJ_PARTS: set = set()
for _p in _FP8_PROJ_WHICH.replace(",", "+").split("+"):
    _FP8_PROJ_PARTS |= {"in": {"z", "x", "bcdt"}, "both": {"z", "x", "bcdt", "out"}, "inxz": {"z", "x"}}.get(_p, {_p})
if "bcdt" in _FP8_PROJ_PARTS and "x" not in _FP8_PROJ_PARTS:
    raise ValueError("VLLM_GRANITE_FP8_MAMBA_PROJ_WHICH: bcdt in FP8 needs x in FP8 (one states GEMM)")
# Channel equalization of out_proj (VLLM_GRANITE_FP8_MAMBA_PROJ_EQ=1, measure and quantize runs alike): the
# heavy tail of the gated norm output comes from its per-channel weight (median ~8, largest 70..280, smallest
# ~0). With s_c = that weight rounded to a power of two, the norm multiplies by weight_c / s_c (in [0.7, 1.4])
# and column c of the out_proj weight is multiplied by s_c: the product is unchanged (powers of two are exact
# in bf16), but the GEMM input is now a plain normalized vector and the spread moves into the weight, where
# the floating fp8 format absorbs it.
_FP8_PROJ_EQ = os.environ.get("VLLM_GRANITE_FP8_MAMBA_PROJ_EQ", "0") == "1"
_FP8_PROJ_RANGES: dict | None = None
_FP8_MAX = 448.0  # largest float8_e4m3fn value on Gaudi3


def _fp8_pow2_scale(maxabs: float, backoff: float) -> float:
    """INC's maxabs_hw: the smallest power of two that maps maxabs into backoff * the fp8 range."""
    import math
    return 2.0**math.ceil(math.log2(max(maxabs, 1e-12) / (_FP8_MAX * backoff)))


def _fp8_proj_ranges() -> dict:
    global _FP8_PROJ_RANGES
    if _FP8_PROJ_RANGES is None:
        import json
        with open(_FP8_PROJ_FILE) as f:
            _FP8_PROJ_RANGES = json.load(f)
    return _FP8_PROJ_RANGES
_PREFETCH_STATES = os.environ.get("VLLM_MAMBA_PREFETCH_STATES", "1") == "1"

# Dense decode state (VLLM_MAMBA_DENSE_STATE=1, fast decode path only): the conv/SSM state rows of the
# decode batch stay in per-layer [batch, ...] buffers between steps instead of being gathered from and
# copied back to the state cache every step. The model runner sets the mode before each decode forward
# (see vllm_gaudi/v1/worker/mamba_dense_state.py):
#   0  read the cache through the slot indices and write it back
#   1  read the cache through the slot indices, keep the new state rows dense (no write-back)
#   2  read and write the dense buffers only
DENSE_STATE = os.environ.get("VLLM_MAMBA_DENSE_STATE", "0") == "1"
# With VLLM_MAMBA_DENSE_CHECK=1 the cache is still written every step and, in mode 2, the dense rows are
# compared with the cache rows; mismatches are counted in HPUMambaMixer2._dense_mismatch.
DENSE_CHECK = os.environ.get("VLLM_MAMBA_DENSE_CHECK", "0") == "1"
_dense_state_mode = 0

# Granite 4.0-H POC, prefill (VLLM_GRANITE_PREFILL_FAST=1, or "conv" / "scan" for one part only):
#   conv  the causal conv1d runs in the (seqlen, dim) layout of the in_proj output, without the two
#         physical transposes of the whole tensor around it
#   scan  the chunk scan broadcasts the per-group B and C^T B terms over the heads inside the
#         element-wise kernels instead of materializing them per head (see ssd_combined.py)
# Both keep the arithmetic of the reference path.
PREFILL_TOKEN_MAJOR_CONV = os.environ.get("VLLM_GRANITE_PREFILL_FAST", "0") in ("1", "conv")


def set_dense_state_mode(mode: int) -> None:
    global _dense_state_mode
    _dense_state_mode = mode


def dense_state_mode() -> int:
    return _dense_state_mode if DENSE_STATE else 0


# custom_op::mamba2_ssm_state_update runs the mamba2_ssm_state_update_fwd_bf16 TPC kernel (see g4_custom_ops).
_SSM_STATE_KERNEL_MODE = os.environ.get("VLLM_MAMBA_SSM_STATE_KERNEL", "1")
_SSM_KERNEL = g4_custom_ops.has("mamba2_ssm_state_update") and _SSM_STATE_KERNEL_MODE == "1"

# Granite 4.0-H POC, stage 2 (VLLM_MAMBA_SSM_Y_KERNEL=1, or "fast"): the decode SSM step runs
# custom_op::mamba2_ssm_step[_fast], which updates the state rows and contracts them with C in one pass
# (no second read of the state by an einsum on the MME). The kernel needs the state transposed, dstate
# before head_dim, so the SSM state cache of the layer is kept in that layout: the tensor keeps its
# (slots, heads, head_dim, dstate) shape, but a slot holds (heads, dstate, head_dim) data. Prefill
# transposes the state it loads and stores; the dense decode state and its write-back copy raw rows.
# VLLM_MAMBA_SSM_KERNEL_LIB must point to a library with the op (custom_op/g4_ops*.so).
_SSM_Y_MODE = os.environ.get("VLLM_MAMBA_SSM_Y_KERNEL", "0")
_SSM_Y_KERNEL = _SSM_KERNEL and _SSM_Y_MODE in ("1", "fast") and g4_custom_ops.has("mamba2_ssm_step")
if _SSM_Y_MODE != "0":
    logger.info("Mamba2 decode SSM step with y in the kernel (VLLM_MAMBA_SSM_Y_KERNEL=%s): %s", _SSM_Y_MODE,
                "on" if _SSM_Y_KERNEL else "OFF, the op library has no mamba2_ssm_step")


# Granite 4.0-H POC, stage 2 (VLLM_GRANITE_GATED_NORM_KERNEL=1, or "decode" / "prefill" for one of the
# two): the gated RMS norm of the mixer (x * silu(gate), RMS over the row, weight) runs in one TPC kernel,
# custom_op::mamba2_gated_rmsnorm, instead of two fused kernels and a reduction (decode) or one fused
# kernel limited by its silu (prefill).
_GATED_NORM_MODE = os.environ.get("VLLM_GRANITE_GATED_NORM_KERNEL", "0")
# VLLM_GRANITE_GATED_NORM_VARIANT selects the kernel:
#   "exact"  bit-identical with the reference path: mamba2_gated_rmsnorm_v4 for decode batches and _v3 for
#            prefill passes. The two sum the squares of a row in the order of the reference on their side
#            (the reduce_mean kernel in decode, the fused kernel in prefill; the graph compiler picks one or
#            the other by the size of the tensor). Sizes between the two verified ranges
#            (VLLM_GRANITE_GATED_NORM_EXACT_DECODE_MAX, .._PREFILL_MIN) keep the reference path.
#   "_v1"    (default, for comparison) the same rounding of the last step as the reference, weight * (y * rs)
#            in float32 rounded once, but another order of the sum: about one element per hundred rows
#            differs in the last bf16 bit, which changes a third of the gsm8k answers and lowered the mean
#            accuracy by 0.3 pp. "" and "_v2" differ in the rounding of the last step as well.
_GATED_NORM_VARIANT = os.environ.get("VLLM_GRANITE_GATED_NORM_VARIANT", "_v1")
_GATED_NORM_EXACT = _GATED_NORM_VARIANT == "exact"
_GATED_NORM_OP = "mamba2_gated_rmsnorm" + ("_v3" if _GATED_NORM_EXACT else _GATED_NORM_VARIANT)
_GATED_NORM_OP_DECODE = "mamba2_gated_rmsnorm" + ("_v4" if _GATED_NORM_EXACT else _GATED_NORM_VARIANT)
_GATED_NORM_KERNEL = (_GATED_NORM_MODE in ("1", "decode", "prefill") and g4_custom_ops.has(_GATED_NORM_OP)
                      and g4_custom_ops.has(_GATED_NORM_OP_DECODE))
_GATED_NORM_DECODE_MAX_TOKENS = 64
# Verified ranges of "exact" (tools/dbg_gated_norm.py --repeat, 16 to 33 million elements per size): _v4
# has no differing element for 2, 4, 8, 16, 24 and 32 tokens (a single row is reduced in another way by the
# graph compiler: 14 of 8 million elements differ), _v3 none from 64 to 4096 tokens.
_GATED_NORM_EXACT_DECODE_MIN = int(os.environ.get("VLLM_GRANITE_GATED_NORM_EXACT_DECODE_MIN", "2"))
_GATED_NORM_EXACT_DECODE_MAX = int(os.environ.get("VLLM_GRANITE_GATED_NORM_EXACT_DECODE_MAX", "32"))
# VLLM_GRANITE_GATED_NORM_RELAY=1 (experiment): the output of the kernel goes through an exact element-wise
# node (maximum with itself) before out_proj, so that the GEMM is fed by a regular TPC node as in the
# reference graph and not directly by a custom op.
_GATED_NORM_RELAY = os.environ.get("VLLM_GRANITE_GATED_NORM_RELAY", "0") == "1"
_GATED_NORM_EXACT_PREFILL_MIN = int(os.environ.get("VLLM_GRANITE_GATED_NORM_EXACT_PREFILL_MIN", "1024"))
if _GATED_NORM_MODE != "0":
    logger.info("Mamba2 gated norm kernel (VLLM_GRANITE_GATED_NORM_KERNEL=%s): %s", _GATED_NORM_MODE,
                f"decode {_GATED_NORM_OP_DECODE}, prefill {_GATED_NORM_OP}" if _GATED_NORM_KERNEL else
                "OFF, the op library has no such kernel")
# VLLM_GRANITE_GATED_NORM_CHECK=1: wherever the kernel is used, the reference formula is evaluated on the
# same inputs as well and the elements that differ are counted in HPUMixer2RMSNormGated._check
# ([elements that differ, elements that differ by more than 2% or are NaN, rows with such an element, rows
# with any differing element]); the model runner logs the gross differences with the dense state statistics.
# Only those are meaningful: the fuser rounds the in-graph copy of the reference formula differently from
# the reference path (nearly every row differs in the last bit), so agreement at the ulp level has to come
# from the micro-test (tools/test_gated_norm.py) and from the fused kernels' IR. Slow, verification only.
GATED_NORM_CHECK = os.environ.get("VLLM_GRANITE_GATED_NORM_CHECK", "0") == "1"


# Granite 4.0-H POC, stage 2 (VLLM_MAMBA_DECODE_PREP_KERNEL=1, needs VLLM_MAMBA_SSM_Y_KERNEL=1): the decode
# mixer between the in_proj GEMM and the gated norm is two TPC kernels. mamba2_decode_prep does the
# causal conv with silu, the conv state shift, softplus(dt + dt_bias) and exp(dt * A) in one pass over
# the projection row; mamba2_ssm_step_x reads its outputs directly and also computes dt * x and the D
# term. The reference path is a chain of ~8 small dependent TPC nodes around the SSM kernel.
# The kernels follow the arithmetic the graph compiler runs for the reference chain (measured with
# granite4/tools/dbg_decode_prep.py): dt + dt_bias rounded to bf16, exp(dt * A) from the float32
# softplus, dt * x from the softplus rounded to bf16, y + x * D as one float32 multiply-add
# (VLLM_MAMBA_DECODE_PREP_D=0: two bf16 roundings as written in PyTorch). VLLM_MAMBA_DECODE_PREP_VARIANT
# selects the silu of the conv sum (bits 0-1; 1 = bf16 exp and div, the ComplexGuid expansion of silu
# for a bf16 tensor; 0 = float32 silu) and the conv sum (+4 = fused multiply-add chain).
_PREP_MODE = os.environ.get("VLLM_MAMBA_DECODE_PREP_KERNEL", "0")
_PREP_OP = "mamba2_decode_prep_v" + os.environ.get("VLLM_MAMBA_DECODE_PREP_VARIANT", "5")
_PREP_STEP_OP = "mamba2_ssm_step_x" + ("" if os.environ.get("VLLM_MAMBA_DECODE_PREP_D", "1") == "0" else "1")
_PREP_KERNEL = (_SSM_Y_KERNEL and _PREP_MODE == "1" and g4_custom_ops.has(_PREP_OP)
                and g4_custom_ops.has(_PREP_STEP_OP))
if _PREP_MODE != "0":
    logger.info("Mamba2 decode prep kernel (VLLM_MAMBA_DECODE_PREP_KERNEL=%s): %s", _PREP_MODE,
                f"{_PREP_OP} + {_PREP_STEP_OP}" if _PREP_KERNEL else "OFF, needs VLLM_MAMBA_SSM_Y_KERNEL=1 "
                "and an op library with the kernels")


def _gated_norm_op(x: torch.Tensor) -> str | None:
    """Name of the gated norm custom op for this input, None for the reference path (plain branches only:
    the shape can be symbolic while the graph is traced)."""
    if not (_GATED_NORM_KERNEL and x.dim() == 2 and x.dtype == torch.bfloat16 and x.shape[1] % 512 == 0):
        return None
    if x.shape[0] <= _GATED_NORM_DECODE_MAX_TOKENS:
        if _GATED_NORM_MODE == "prefill":
            return None
        if _GATED_NORM_EXACT:
            if x.shape[0] > _GATED_NORM_EXACT_DECODE_MAX:
                return None
            if x.shape[0] < _GATED_NORM_EXACT_DECODE_MIN:
                return None
        return _GATED_NORM_OP_DECODE
    if _GATED_NORM_MODE == "decode":
        return None
    if _GATED_NORM_EXACT:
        # mamba2_gated_rmsnorm_v3 has the row length of this model as a constant.
        if x.shape[0] < _GATED_NORM_EXACT_PREFILL_MIN:
            return None
        if x.shape[1] != 8192:
            return None
    return _GATED_NORM_OP


def _ssm_decode_update(
    ssm_state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    load_indices: torch.Tensor,
    store_indices: torch.Tensor,
    state: torch.Tensor | None = None,
    store_to: torch.Tensor | None = None,
    transposed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-token SSM state update for n_groups == 1; returns y (batch, nheads, head_dim) and the
    new state rows (batch, nheads, head_dim, dstate). The new rows are written to store_to (the state
    cache) at store_indices unless store_to is None.

    Bit-identical to the index_select + selective_state_update_ref + index_copy_ path: the same
    expanded dt/dt_bias/D math and the same einsum for y (a single (batch, nheads*head_dim, dstate)
    x (batch, dstate, 1) bmm is ~10x slower on the MME, and per-head softplus changes the fused
    kernel's rounding). The only difference is that the state rows may be gathered by the caller
    ahead of time, so the gather can overlap the in_proj GEMMs.

    ssm_state: (num_slots, nheads, head_dim, dstate); x: (batch, nheads, head_dim);
    dt: (batch, nheads); A (float32), D, dt_bias: (nheads,); B, C: (batch, dstate);
    state: ssm_state rows of load_indices if the caller gathered them already.
    transposed: ssm_state slots hold (nheads, dstate, head_dim) data (see _SSM_Y_KERNEL); the returned
    rows have the same layout. y then comes from the kernel (float32 sum rounded to bf16) instead of
    the einsum, so it can differ from the einsum result in the last bf16 bit.
    """
    nheads, head_dim = x.shape[1], x.shape[2]
    dt = F.softplus(dt[:, :, None].expand(-1, -1, head_dim) + dt_bias[:, None].expand(-1, head_dim),
                    threshold=20.0)
    dA = torch.exp(dt * A[None, :, None]).unsqueeze(-1)
    dx = (dt * x).unsqueeze(-1)
    if transposed:
        dstate = B.shape[-1]
        op = torch.ops.custom_op.mamba2_ssm_step_fast if _SSM_Y_MODE == "fast" else torch.ops.custom_op.mamba2_ssm_step
        rows, y = op(ssm_state.view(ssm_state.shape[0], nheads, dstate // 2, 2 * head_dim),
                     load_indices.to(torch.int32), dA[:, :, 0, 0].contiguous(), dx.squeeze(-1), B.contiguous(),
                     C.contiguous())
        state = rows.view(rows.shape[0], nheads, head_dim, dstate)
        y += (x * D[:, None].expand(-1, head_dim)).to(y.dtype)
        if store_to is not None:
            store_to.index_copy_(0, store_indices.long(), state)
        return y.to(x.dtype), state
    if _SSM_KERNEL and ssm_state.dtype == torch.bfloat16 and ssm_state.shape[-1] == 128 and head_dim % 4 == 0:
        # One TPC pass reads the state rows through the slot indices and writes the updated
        # rows, instead of a gather followed by a separate elementwise update.
        state = torch.ops.custom_op.mamba2_ssm_state_update(ssm_state, load_indices.to(torch.int32),
                                                           dA[:, :, 0, 0].contiguous(), dx.squeeze(-1),
                                                           B.contiguous())
    else:
        if state is None:
            state = torch.index_select(ssm_state, 0, load_indices.long())
        state = (state * dA + dx * B[:, None, None, :]).to(ssm_state.dtype)
    y = torch.einsum("bhdn,bhn->bhd", state, C[:, None, :].expand(-1, nheads, -1))
    y += (x * D[:, None].expand(-1, head_dim)).to(y.dtype)
    if store_to is not None:
        store_to.index_copy_(0, store_indices.long(), state)
    return y.to(x.dtype), state


def _select_cache_group(t: torch.Tensor, group_idx: torch.Tensor) -> torch.Tensor:
    """Row `group_idx` of a per-cache-group tensor shaped [num_groups, ...].

    group_idx is a 0-dim long tensor (see maybe_set_mamba_kv_cache_groups_ids)
    so torch.compile does not specialize on its value, which compiled every
    graph containing a mamba layer once per cache group. It must go through
    index_select: plain t[group_idx] makes dynamo call .item() on the index,
    a graph break (aten._local_scalar_dense). Same approach as
    HPUGatedDeltaNetAttention._resolve_state_indices.

    A Python int is rejected rather than indexed: it would silently bring the
    per-group specialization back. The isinstance check is resolved while
    tracing, so it adds no graph break.
    """
    if not isinstance(group_idx, torch.Tensor):
        raise TypeError(f"cache_group_idx must be a 0-dim tensor set by maybe_set_mamba_kv_cache_groups_ids, "
                        f"got {type(group_idx).__name__}")
    return t.index_select(0, group_idx.view(1)).squeeze(0)


# Adapted from vllm.model_executor.layers.mamba.mamba_mixer2.Mixer2RMSNormGated
@Mixer2RMSNormGated.register_oot
class HPUMixer2RMSNormGated(Mixer2RMSNormGated):

    def __init__(
        self,
        full_hidden_size: int,
        full_n_groups: int,
        use_rms_norm: bool = True,
        eps: float = 1e-6,
    ):
        CustomOp.__init__(self)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.full_hidden_size = full_hidden_size
        self.group_size = full_hidden_size // full_n_groups
        self.per_rank_hidden_size = full_hidden_size // self.tp_size
        self.n_groups = full_hidden_size // self.group_size

        self.variance_epsilon = eps
        self.use_rms_norm = use_rms_norm
        self._check = torch.zeros(4, dtype=torch.int32)
        if self.use_rms_norm:
            # Register norm weight only if we're actually applying RMSNorm
            self.weight = nn.Parameter(torch.ones(self.per_rank_hidden_size))
            set_weight_attrs(self.weight, {"weight_loader": sharded_weight_loader(0)})
        else:
            # Avoid checkpoint mismatch by skipping unused parameter
            self.register_parameter("weight", None)
        assert self.full_hidden_size % self.tp_size == 0, ("Tensor parallel world size must divide hidden size.")

    def forward_oot(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
    ):
        # Three tensor-parallel cases:
        #   1. n_groups is 1
        #      In this case we parallelize along the reduction dim.
        #      Each rank computes a local sum of squares followed by AllReduce
        #   2. tp_size divides n_groups
        #      Each rank only reduces within its local group(s).
        #      No collective ops necessary.
        #   3. The general case can be pretty complicated so we AllGather
        #      the input and then redundantly compute the RMSNorm.
        input_dtype = x.dtype
        op_name = None
        if (self.use_rms_norm and self.n_groups == 1 and self.tp_size == 1 and gate.shape == x.shape
                and gate.dtype == x.dtype):
            op_name = _gated_norm_op(x)
        if op_name is not None:
            eps = torch.full((1, ), self.variance_epsilon, dtype=torch.float32, device=x.device)
            out = getattr(torch.ops.custom_op, op_name)(x, gate, self.weight, eps)
            if _GATED_NORM_RELAY:
                out = torch.maximum(out, out)
            if GATED_NORM_CHECK:
                ref = x * nn.functional.silu(gate.to(torch.float32))
                ref = ref * torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
                ref = self.weight * ref.to(input_dtype)
                # Compared as bf16 tensors: a float32 consumer would let the fuser drop the rounding of the
                # reference, and every element would then differ by a fraction of an ulp.
                ne = out != ref
                diff = (out.float() - ref.float()).abs()
                far = (diff > 0.02 * ref.float().abs() + 1e-3) | torch.isnan(diff)
                counts = torch.stack([ne.sum(), far.sum(), far.any(-1).sum(), ne.any(-1).sum()]).to(torch.int32)
                self._check = self._check + counts
            return out
        x = x * nn.functional.silu(gate.to(torch.float32))
        if not self.use_rms_norm:
            return x.to(input_dtype)

        if self.n_groups == 1:
            if self.tp_size > 1:
                # Compute local sum and then reduce to obtain global sum
                local_sums = x.pow(2).sum(dim=-1, keepdim=True)
                global_sums = tensor_model_parallel_all_reduce(local_sums)
                # Calculate the variance
                count = self.tp_size * x.shape[-1]
                variance = global_sums / count

            else:
                variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + self.variance_epsilon)
        else:
            redundant_tp: bool = self.n_groups % self.tp_size != 0
            if redundant_tp:
                # To handle the general case, redundantly apply the variance
                x = tensor_model_parallel_all_gather(x, -1)

            *prefix_dims, hidden_dim = x.shape
            group_count = hidden_dim // self.group_size
            x_grouped = x.view(*prefix_dims, group_count, self.group_size)
            variance = x_grouped.pow(2).mean(-1, keepdim=True)
            x_grouped = x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            x = x_grouped.view(*prefix_dims, hidden_dim)

            if redundant_tp:
                start = self.per_rank_hidden_size * self.tp_rank
                end = start + self.per_rank_hidden_size
                x = x[..., start:end]

        return self.weight * x.to(input_dtype)


# Adapted from vllm.model_executor.layers.mamba.mamba_mixer2.MambaMixer2
@MambaMixer2.register_oot
class HPUMambaMixer2(MambaMixer2):

    def __init__(
        self,
        hidden_size: int,
        ssm_state_size: int,
        conv_kernel_size: int,
        intermediate_size: int,
        use_conv_bias: bool,
        use_bias: bool,
        n_groups: int = 1,
        num_heads: int = 128,
        head_dim: int = 64,
        rms_norm_eps: float = 1e-5,
        activation: str = "silu",
        use_rms_norm: bool = True,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super(MambaMixer2, self).__init__()

        self.tp_size = get_tensor_model_parallel_world_size()

        assert num_heads % self.tp_size == 0, ("Tensor parallel world size must divide num heads.")

        assert (n_groups %
                self.tp_size) == 0 or n_groups == 1, ("If tensor parallel world size does not divide num_groups, "
                                                      "then num_groups must equal 1.")

        assert n_groups % self.tp_size == 0

        self.ssm_state_size = ssm_state_size
        self.conv_kernel_size = conv_kernel_size
        self.activation = activation

        self.intermediate_size = intermediate_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.n_groups = n_groups

        self.num_spec = get_current_vllm_config().num_speculative_tokens

        self.groups_ssm_state_size = self.n_groups * self.ssm_state_size
        self.conv_dim = intermediate_size + 2 * self.groups_ssm_state_size

        self.conv1d = MergedColumnParallelLinear(
            input_size=conv_kernel_size,
            output_sizes=[
                intermediate_size,
                self.groups_ssm_state_size,
                self.groups_ssm_state_size,
            ],
            bias=use_conv_bias,
            quant_config=None,
            prefix=f"{prefix}.conv1d",
        )

        self.in_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[
                intermediate_size,
                intermediate_size,
                self.groups_ssm_state_size,
                self.groups_ssm_state_size,
                self.num_heads,
            ],
            bias=use_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj",
        )

        # unsqueeze to fit conv1d weights shape into the linear weights shape.
        # Can't do this in `weight_loader` since it already exists in
        # `ColumnParallelLinear` and `MergedColumnParallelLinear`,
        # and `set_weight_attrs` doesn't allow to override it
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        conv_weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        self.register_buffer("conv_weights", conv_weights, persistent=False)

        # - these are TPed by heads to reduce the size of the
        #   temporal shape
        self.A = nn.Parameter(torch.empty(
            divide(num_heads, self.tp_size),
            dtype=torch.float32,
        ))
        self.D = nn.Parameter(torch.ones(num_heads // self.tp_size))
        self.dt_bias = nn.Parameter(torch.ones(num_heads // self.tp_size))
        self.use_rms_norm = use_rms_norm

        set_weight_attrs(self.D, {"weight_loader": sharded_weight_loader(0)})
        a_weight_loader = composed_weight_loader(sharded_weight_loader(0), lambda x: -torch.exp(x.float()))
        set_weight_attrs(self.A, {"weight_loader": a_weight_loader})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        self.out_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=use_bias,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        self.norm = Mixer2RMSNormGated(intermediate_size, n_groups, self.use_rms_norm, eps=rms_norm_eps)

        # - get hidden_states, B and C after depthwise convolution.
        self.split_hidden_states_B_C_fn = lambda hidden_states_B_C: torch.split(
            hidden_states_B_C,
            [
                self.intermediate_size // self.tp_size,
                self.groups_ssm_state_size // self.tp_size,
                self.groups_ssm_state_size // self.tp_size,
            ],
            dim=-1,
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        # The tuple is (conv_state, ssm_state)
        self.kv_cache = (torch.tensor([]), torch.tensor([]))

        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix

        # ReplaySSM (upstream vLLM #48018) caches SSM decode inputs in extra
        # KV-cache tensors. The HPU conv+SSM path (conv_ssm_forward) and the
        # hardcoded 2-tuple self.kv_cache above implement only the non-replay
        # layout, so the feature is forced off on HPU. The base
        # MambaMixer2.__init__ sets these attributes and the inherited
        # get_state_shape()/get_state_dtype() read them during EngineCore
        # init; since HPUMambaMixer2 overrides __init__ entirely, set them
        # explicitly to avoid AttributeError.
        if cache_config is not None and getattr(cache_config, "use_replayssm", False):
            logger.warning("ReplaySSM is not supported on HPU; forcing use_replayssm=False for layer %s", prefix)
        self.use_replayssm = False
        self.replayssm_buffer_len = None

        # Pre-compute sizes for forward pass
        self.tped_intermediate_size = self.intermediate_size // self.tp_size
        self.tped_conv_size = self.conv_dim // self.tp_size
        self.tped_dt_size = self.num_heads // self.tp_size

        # Dense decode state rows of the previous decode step (see DENSE_STATE above).
        self._dense_conv: torch.Tensor | None = None
        self._dense_ssm: torch.Tensor | None = None
        self._dense_mismatch = torch.zeros((), dtype=torch.int32)

        # FP8 projections (VLLM_GRANITE_FP8_MAMBA_PROJ): set up in _init_split_weights.
        self._fp8_proj = False  # in_proj: any of its GEMMs in FP8 (the input is cast once)
        self._fp8_x = False  # states GEMM in FP8 (x, and B, C, dt unless _fp8_bcdt_split)
        self._fp8_z = False  # gate GEMM in FP8
        self._fp8_bcdt_split = False  # B, C, dt columns as a bf16 GEMM of their own
        self._fp8_out = False  # out_proj
        self._proj_amax = torch.zeros(2)  # measure mode: largest |input| of in_proj and of out_proj

        self._split_weights_ready = False
        # True when in_proj is quantized (e.g. FP8 compressed-tensors);
        # the raw-weight split-GEMM path is invalid there, so forward()
        # falls back to the quant-aware self.in_proj() call.
        self._quantized_in_proj = False

        self.split_hidden_states_B_C_fn = lambda hidden_states_B_C: torch.split(
            hidden_states_B_C,
            [
                self.tped_intermediate_size,
                self.groups_ssm_state_size // self.tp_size,
                self.groups_ssm_state_size // self.tp_size,
            ],
            dim=-1,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        mup_vector: torch.Tensor | None = None,
    ):
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        # Issued before in_proj so the TPC state gathers can overlap the MME GEMMs.
        prefetched = self._gather_decode_states()

        if self._quantized_in_proj:
            # Quantized in_proj: run the standard quant-aware projection and
            # split its output. gate is the leading tped_intermediate_size
            # block; the remainder (x, B, C, dt) is the states projection.
            projected, _ = self.in_proj(hidden_states)
            gate = projected[..., :self.tped_intermediate_size]
            states_proj = projected[..., self.tped_intermediate_size:]
        else:
            # 1. Split in_proj into two GEMMs for TPC/MME pipelining.
            #    GEMM 1 (states: x,B,C,dt) is dispatched to the MME first;
            #    GEMM 2 (gate) is dispatched second.  The Gaudi runtime can
            #    overlap GEMM 2 on the MME with conv+SSM TPC work that
            #    depends only on GEMM 1.
            if self._fp8_proj:
                # One cast of the input for both GEMMs; the dequantization is the exponent bias of the MME.
                xq = torch.ops.hpu.cast_to_fp8_v2(hidden_states, self._q_in_inv, False, False, torch.float8_e4m3fn)[0]
                if self._fp8_x:
                    states_proj = torch.ops.hpu.fp8_gemm_v2(xq, False, self._states_weight_q, False, None,
                                                            hidden_states.dtype, self._q_in, self._q_states, None,
                                                            False)
                    if self._fp8_bcdt_split:
                        # B, C and dt in bf16: a GEMM of 384 outputs next to the FP8 one of x
                        states_proj = torch.cat([states_proj, F.linear(hidden_states, self._bcdt_weight)], dim=-1)
                else:
                    states_proj = F.linear(hidden_states, self._states_weight)
                if self._fp8_z:
                    gate = torch.ops.hpu.fp8_gemm_v2(xq, False, self._gate_weight_q, False, None, hidden_states.dtype,
                                                     self._q_in, self._q_gate, None, False)
                else:
                    gate = F.linear(hidden_states, self._gate_weight)
                if self._states_bias is not None:
                    states_proj = states_proj + self._states_bias
                    gate = gate + self._gate_bias
            else:
                states_proj = F.linear(hidden_states, self._states_weight, self._states_bias)
                gate = F.linear(hidden_states, self._gate_weight, self._gate_bias)

        if mup_vector is not None:
            gate_size = self.tped_intermediate_size
            states_proj = states_proj * mup_vector[gate_size:]
            gate = gate * mup_vector[:gate_size]

        # 2. Prepare output buffer for conv + SSM
        ssm_output = torch.empty(
            [
                hidden_states.shape[0],
                (self.num_heads // self.tp_size) * self.head_dim,
            ],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        # 3. conv + SSM on TPC — overlaps with GEMM 2 on MME
        self.conv_ssm_forward(states_proj, ssm_output, prefetched)

        # 4. gated MLP (needs both gate from GEMM 2 and ssm_output)
        hidden_states_varlen = self.norm(ssm_output, gate)

        if FP8_PROJ_MEASURE:
            out_in = hidden_states_varlen * self._eq_inv if _FP8_PROJ_EQ else hidden_states_varlen
            self._proj_amax = torch.maximum(self._proj_amax,
                                            torch.stack([hidden_states.abs().max(), out_in.abs().max()]).float())

        # 5. Final linear projection
        if self._fp8_out:
            yq = torch.ops.hpu.cast_to_fp8_v2(hidden_states_varlen, self._q_out_inv, False, False,
                                              torch.float8_e4m3fn)[0]
            output = torch.ops.hpu.fp8_gemm_v2(yq, False, self._out_weight_q, False, None, hidden_states_varlen.dtype,
                                               self._q_out, self._q_outw, None, False)
            if self.out_proj.bias is not None:
                output = output + self.out_proj.bias
        else:
            output, _ = self.out_proj(hidden_states_varlen)

        # flatten_input models (e.g. nemotron_h) keep the whole model in the
        # flattened [num_tokens, hidden] layout, so the surrounding layers
        # (MoE/MLP) expect a 2D tensor. out_proj already produces that shape,
        # so return it as-is. Non-flatten mamba models run in the [batch, seq,
        # hidden] layout and need the leading dims restored below.
        if get_config().flatten_input:
            return output

        if get_forward_context().attn_metadata.is_prompt:
            output = output.view(1, output.shape[0], output.shape[1])
        else:
            output = output.view(output.shape[0], 1, output.shape[1])

        return output

    # ------------------------------------------------------------------
    # Pre-clone weight slices as standalone contiguous tensors so that
    # F.linear sees them as independent parameters.  The Habana bridge
    # recognises F.linear and maps it to an optimised MME recipe that
    # does NOT require a separate TPC transpose of the weight, unlike
    # a raw torch.mm or a non-contiguous view.
    #
    # Must be called AFTER checkpoint weights have been loaded into
    # self.in_proj.weight and BEFORE PT_COMPILE_ONLY_MODE warmup,
    # because .clone() does not copy data in compile-only mode.
    # Called from apply_model_specific_patches() in hpu_model_runner.
    # ------------------------------------------------------------------
    def _init_split_weights(self):
        # The split-GEMM optimization slices the raw in_proj weight and calls
        # a plain F.linear, which is only valid for an unquantized weight whose
        # logical layout is [out, hidden]. For a quantized in_proj (e.g. FP8
        # compressed-tensors) the stored weight is packed/scaled and must go
        # through the quant method's apply(); mark it so forward() uses the
        # standard self.in_proj() path instead.
        # (width, dim) float32 taps for granite_causal_conv1d_update_token_major.
        self.register_buffer("_conv_weight_t", self.conv_weights.t().float().contiguous(), persistent=False)
        self._prep_ready = False
        if (_PREP_KERNEL and self.conv1d.bias is not None and self._conv_weight_t.shape[0] == 4
                and self.A.shape[0] == 128 and self._conv_weight_t.shape[1] % 256 == 0):
            # float32 operands of mamba2_decode_prep in the lane order of the kernel.
            self.register_buffer("_prep_weight", g4_custom_ops.deinterleave(self._conv_weight_t, 128), persistent=False)
            self.register_buffer("_prep_bias", g4_custom_ops.deinterleave(self.conv1d.bias.float(), 128), persistent=False)
            self.register_buffer("_prep_A", g4_custom_ops.deinterleave(self.A.float(), 128), persistent=False)
            self.register_buffer("_prep_D", g4_custom_ops.deinterleave(self.D.float(), 128), persistent=False)
            self._prep_ready = True
        self._dense_mismatch = torch.zeros((), dtype=torch.int32, device=self.conv_weights.device)
        if not isinstance(self.in_proj.quant_method, UnquantizedLinearMethod):
            self._quantized_in_proj = True
            self._split_weights_ready = True
            return

        gate_size = self.tped_intermediate_size
        w = self.in_proj.weight  # [total_out, hidden_size]
        b = self.in_proj.bias  # [total_out] or None

        # Register as non-persistent buffers (same pattern as conv_weights)
        # so that model.to(device/dtype) moves them automatically.
        self.register_buffer("_states_weight", w[gate_size:].clone(), persistent=False)  # [states_out, hidden]
        self.register_buffer("_gate_weight", w[:gate_size].clone(), persistent=False)  # [gate_out, hidden]

        if b is not None:
            self.register_buffer("_states_bias", b[gate_size:].clone(), persistent=False)
            self.register_buffer("_gate_bias", b[:gate_size].clone(), persistent=False)
        else:
            self.register_buffer("_states_bias", None, persistent=False)
            self.register_buffer("_gate_bias", None, persistent=False)

        self._proj_amax = torch.zeros(2, dtype=torch.float32, device=w.device)
        if _FP8_PROJ_EQ and (FP8_PROJ_MEASURE or _FP8_PROJ_FILE) and getattr(self.norm, "weight", None) is not None:
            # s_c: the norm weight of channel c rounded to a power of two (tiny weights: 2^-8).
            mag = self.norm.weight.data.float().abs().clamp(min=2.0**-8, max=2.0**12)
            eq = torch.pow(2.0, torch.round(torch.log2(mag)))
            self.register_buffer("_eq", eq.to(self.norm.weight.dtype), persistent=False)
            self.register_buffer("_eq_inv", (1.0 / eq).to(self.norm.weight.dtype), persistent=False)
        if _FP8_PROJ_FILE:
            self._init_fp8_proj()
        self._split_weights_ready = True

    def _init_fp8_proj(self):
        """Quantize the three projection weights of this layer and make the scale tensors (FP8 projections)."""
        ranges = _fp8_proj_ranges().get(self.prefix)
        if ranges is None or self.tp_size != 1 or self._states_weight.dtype != torch.bfloat16:
            logger.warning("FP8 Mamba projections: no input ranges for %s (or TP > 1), layer stays bf16", self.prefix)
            return
        # Scales are 0-dim bf16 tensors on the CPU, as INC makes them for runtime scale patching.
        cpu = lambda v: torch.tensor(v, dtype=torch.bfloat16)  # noqa: E731

        def quantize(weight):  # [out, in] bf16 on the device -> fp8 [in, out] and its scale
            scale = _fp8_pow2_scale(float(weight.abs().max()), 0.5)
            q = torch.ops.hpu.cast_to_fp8_v2(weight.t().contiguous(), cpu(1.0 / scale), False, False,
                                             torch.float8_e4m3fn)[0]
            return q, cpu(scale)

        s_in = _fp8_pow2_scale(float(ranges["in"]), 0.25)
        s_out = _fp8_pow2_scale(float(ranges["out"]), 0.25)
        if _FP8_PROJ_PARTS & {"z", "x"}:
            self._q_in, self._q_in_inv = cpu(s_in), cpu(1.0 / s_in)
            self._fp8_proj = True
        if "x" in _FP8_PROJ_PARTS:
            nx = self.tped_intermediate_size
            if "bcdt" in _FP8_PROJ_PARTS:
                states_q, self._q_states = quantize(self._states_weight)
            else:
                # x in FP8; B, C and dt stay a bf16 GEMM of their own (rows nx.. of the states weight)
                states_q, self._q_states = quantize(self._states_weight[:nx])
                self.register_buffer("_bcdt_weight", self._states_weight[nx:].clone().contiguous(), persistent=False)
                self._fp8_bcdt_split = True
            self.register_buffer("_states_weight_q", states_q, persistent=False)
            self._fp8_x = True
        if "z" in _FP8_PROJ_PARTS:
            gate_q, self._q_gate = quantize(self._gate_weight)
            self.register_buffer("_gate_weight_q", gate_q, persistent=False)
            self._fp8_z = True
        if "out" in _FP8_PROJ_PARTS:
            out_w = self.out_proj.weight.data
            if _FP8_PROJ_EQ and hasattr(self, "_eq"):
                # Move the per-channel scale from the norm weight into the columns of the out_proj weight.
                out_w = out_w * self._eq[None, :]
                self.norm.weight.data.mul_(self._eq_inv)
            out_q, self._q_outw = quantize(out_w)
            self.register_buffer("_out_weight_q", out_q, persistent=False)
            self._q_out, self._q_out_inv = cpu(s_out), cpu(1.0 / s_out)
            self._fp8_out = True
        if ".layers.0." in self.prefix:
            logger.info("FP8 Mamba projections (%s): %s input ranges %g / %g -> scales %g / %g", _FP8_PROJ_WHICH,
                        self.prefix, float(ranges["in"]), float(ranges["out"]), s_in, s_out)

    def _use_fast_decode(self, conv_state: torch.Tensor) -> bool:
        return _FAST_DECODE and self.n_groups // self.tp_size == 1 and conv_state.shape[-1] == self.tped_conv_size

    def _ssm_transposed(self, conv_state: torch.Tensor, ssm_state: torch.Tensor) -> bool:
        """Whether the SSM state cache of this layer is kept transposed for mamba2_ssm_step (_SSM_Y_KERNEL).

        Decided by static properties only, so prefill and decode always agree. The kernel handles
        head_dim == 64 (one float32 vector) and dstate a multiple of 16 up to 128, bf16 state.
        """
        return (_SSM_Y_KERNEL and self._use_fast_decode(conv_state) and ssm_state.dtype == torch.bfloat16
                and self.head_dim == 64 and ssm_state.shape[-1] % 16 == 0 and ssm_state.shape[-1] <= 128
                and ssm_state.shape[-2] == self.head_dim)

    def _prep_kernel_ok(self, conv_state: torch.Tensor, ssm_state: torch.Tensor, states_proj: torch.Tensor) -> bool:
        """Whether the decode step of this layer runs as mamba2_decode_prep + mamba2_ssm_step_x (_PREP_KERNEL)."""
        return (getattr(self, "_prep_ready", False) and self._ssm_transposed(conv_state, ssm_state)
                and ssm_state.shape[-1] == 128 and states_proj.dtype == torch.bfloat16
                and conv_state.dtype == torch.bfloat16)

    def _gather_decode_states(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """conv/SSM state rows of the decode batch for the fast decode path, else None."""
        if not _PREFETCH_STATES:
            return None
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None or attn_metadata.is_prompt:
            return None
        conv_state, ssm_state = self.kv_cache[0], self.kv_cache[1]
        if not self._use_fast_decode(conv_state):
            return None
        if dense_state_mode() == 2 and not DENSE_CHECK:
            return None  # the state rows are already dense
        load = _select_cache_group(attn_metadata.load_indices_tensor, self.cache_group_idx)
        # The SSM kernel reads the state rows itself.
        init_ssm = None if _SSM_KERNEL else torch.index_select(ssm_state, 0, load.long())
        return conv_state.index_select(0, load), init_ssm

    def conv_ssm_forward(
        self,
        states_proj: torch.Tensor,
        output: torch.Tensor,
        prefetched: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        # states_proj contains [x, B, C, dt] (gate already split off).
        hidden_states_B_C, dt = torch.split(
            states_proj,
            [self.tped_conv_size, self.tped_dt_size],
            dim=-1,
        )

        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata

        assert self.cache_config is not None
        enable_prefix_caching = self.cache_config.enable_prefix_caching
        if attn_metadata is not None:
            self_kv_cache = self.kv_cache
            # conv_state = (..., dim, width-1) yet contiguous along 'dim'
            conv_state = self_kv_cache[0]
            ssm_state = self_kv_cache[1]

            load_indices_tensor = _select_cache_group(attn_metadata.load_indices_tensor, self.cache_group_idx)
            store_indices_tensor = _select_cache_group(attn_metadata.store_indices_tensor, self.cache_group_idx)
            if enable_prefix_caching and attn_metadata.is_prompt:
                blocks_caching_range = _select_cache_group(attn_metadata.blocks_caching_range, self.cache_group_idx)
                mamba_chunks_to_block_mapping = _select_cache_group(attn_metadata.mamba_chunks_to_block_mapping,
                                                                    self.cache_group_idx)
                seqlens_offsets_for_blocks = attn_metadata.seqlens_offsets_for_blocks
            else:
                blocks_caching_range = None
                mamba_chunks_to_block_mapping = None
                seqlens_offsets_for_blocks = None

            has_initial_states_p = attn_metadata.has_initial_states_p
            # is below sufficient to get chunk_size or does it need to passed via metadata
            assert self.model_config is not None
            chunk_size = self.model_config.get_mamba_chunk_size()
            query_start_loc_p = attn_metadata.query_start_loc_p
            last_chunk_indices_p = attn_metadata.last_chunk_indices_p
            padding_mask_flat = attn_metadata.padding_mask_flat

        if attn_metadata is None:
            # profile run
            hidden_states_B_C = (hidden_states_B_C.transpose(0, 1).clone().transpose(0, 1)).contiguous()
            hidden_states, _B, _C = self.split_hidden_states_B_C_fn(hidden_states_B_C)
            return hidden_states

        has_prefill = attn_metadata.is_prompt
        has_decode = not attn_metadata.is_prompt

        # Process prefill requests
        if has_prefill and PREFILL_TOKEN_MAJOR_CONV and not enable_prefix_caching \
                and conv_state.shape[-1] == self.tped_conv_size:
            assert padding_mask_flat is not None
            dt = dt * padding_mask_flat
            hidden_states_B_C = granite_causal_conv1d_fn_token_major(
                hidden_states_B_C,
                self._conv_weight_t,
                self.conv1d.bias,
                conv_state,
                query_start_loc_p,
                load_indices_tensor,
                store_indices_tensor,
                has_initial_state=has_initial_states_p,
                activation=self.activation,
            )
        elif has_prefill:
            assert padding_mask_flat is not None
            x = hidden_states_B_C.transpose(0, 1)
            hidden_states_B_C = hidden_states_B_C * padding_mask_flat
            dt = dt * padding_mask_flat

            hidden_states_B_C = granite_causal_conv1d_fn(
                x,
                self.conv_weights,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_states_p,
                enable_prefix_caching=enable_prefix_caching,
                load_cache_indices=load_indices_tensor,
                store_cache_indices=store_indices_tensor,
                blocks_caching_range=blocks_caching_range,
                seqlens_offsets_for_blocks=seqlens_offsets_for_blocks,
                metadata=attn_metadata,
                query_start_loc=query_start_loc_p,
                is_prompt=True,
            ).transpose(0, 1)

        if has_prefill:
            hidden_states_B_C = hidden_states_B_C * padding_mask_flat
            hidden_states_p, B_p, C_p = self.split_hidden_states_B_C_fn(hidden_states_B_C)

            # 3. State Space Model sequence transformation
            initial_states = None
            # A 0-dim tensor instead of a bool graph-breaks here, which splits
            # the prefill graph (see mamba_prep_initial_states).
            ssm_t = self._ssm_transposed(conv_state, ssm_state)
            if attn_metadata.prep_initial_states:
                initial_states = ssm_state[load_indices_tensor]
                if ssm_t:
                    initial_states = initial_states.view(initial_states.shape[0], initial_states.shape[1],
                                                         initial_states.shape[3],
                                                         initial_states.shape[2]).transpose(-1, -2)

            # NOTE: final output is an in-place update of out tensor
            varlen_states = hpu_mamba_chunk_scan_combined_varlen(
                hidden_states_p.view(hidden_states_p.shape[0], self.num_heads // self.tp_size, self.head_dim),
                dt,
                self.A,
                B_p.view(B_p.shape[0], self.n_groups // self.tp_size, -1),
                C_p.view(C_p.shape[0], self.n_groups // self.tp_size, -1),
                chunk_size=chunk_size,
                D=self.D,
                z=None,
                dt_bias=self.dt_bias,
                cu_seqlens=query_start_loc_p,
                last_chunk_indices=last_chunk_indices_p,
                initial_states=initial_states,
                dt_softplus=True,
                dt_limit=(0.0, float("inf")),
                out=output.view(output.shape[0], -1, self.head_dim),
                state_dtype=ssm_state.dtype,
                padding_mask=padding_mask_flat,
            )
            output = output * padding_mask_flat.view(output.shape[0], 1)

            if ssm_t:
                # Slots hold (heads, dstate, head_dim) data in the (heads, head_dim, dstate) shape.
                varlen_states = varlen_states.transpose(-1, -2).reshape(varlen_states.shape)
            if enable_prefix_caching:
                ssm_state[mamba_chunks_to_block_mapping] = varlen_states
            else:
                ssm_state[store_indices_tensor] = varlen_states[last_chunk_indices_p]

        # Process decode requests
        if has_decode and self._use_fast_decode(conv_state):
            init_conv, init_ssm = prefetched if prefetched is not None else (None, None)
            mode = dense_state_mode()
            store = mode == 0 or DENSE_CHECK
            ssm_src, ssm_idx = ssm_state, load_indices_tensor
            if mode == 2:
                # Dense rows of the previous decode step: row b of the buffers is row b of the batch.
                if DENSE_CHECK:
                    # The cache is still written every step, so its rows must equal the dense rows
                    # (padding rows share the last slot and are skipped).
                    ref_conv = init_conv
                    if ref_conv is None:
                        ref_conv = conv_state.index_select(0, load_indices_tensor)
                    ref_ssm = torch.index_select(ssm_state, 0, load_indices_tensor.long())
                    real = load_indices_tensor != ssm_state.shape[0] - 1
                    bad = ((ref_conv != self._dense_conv).flatten(1).any(1)
                           | (ref_ssm != self._dense_ssm).flatten(1).any(1))
                    self._dense_mismatch = self._dense_mismatch + (bad & real).sum().to(torch.int32)
                init_conv = self._dense_conv
                ssm_src = self._dense_ssm
                ssm_idx = torch.arange(ssm_src.shape[0], device=ssm_src.device, dtype=load_indices_tensor.dtype)
                init_ssm = None if _SSM_KERNEL else ssm_src
            if self._prep_kernel_ok(conv_state, ssm_state, states_proj):
                if init_conv is None:
                    init_conv = conv_state.index_select(0, load_indices_tensor)
                new_conv, xbc, dt_a = getattr(torch.ops.custom_op, _PREP_OP)(
                    states_proj, init_conv, self._prep_weight, self._prep_bias, self.dt_bias, self._prep_A)
                nheads, dstate = self.num_heads // self.tp_size, ssm_state.shape[-1]
                rows, y = getattr(torch.ops.custom_op, _PREP_STEP_OP)(
                    ssm_src.view(ssm_src.shape[0], nheads, dstate // 2, 2 * self.head_dim),
                    ssm_idx.to(torch.int32), dt_a, xbc, self._prep_D)
                new_ssm = rows.view(rows.shape[0], nheads, self.head_dim, dstate)
                if store:
                    conv_state.index_copy_(0, store_indices_tensor, new_conv)
                    ssm_state.index_copy_(0, store_indices_tensor.long(), new_ssm)
            else:
                hidden_states_B_C, new_conv = granite_causal_conv1d_update_token_major(
                    hidden_states_B_C,
                    conv_state,
                    self._conv_weight_t,
                    self.conv1d.bias,
                    self.activation,
                    load_indices_tensor,
                    store_indices_tensor,
                    init_state=init_conv,
                    store=store,
                )
                hidden_states_d, B_d, C_d = self.split_hidden_states_B_C_fn(hidden_states_B_C)
                y, new_ssm = _ssm_decode_update(
                    ssm_src,
                    hidden_states_d.view(-1, self.num_heads // self.tp_size, self.head_dim),
                    dt,
                    self.A,
                    B_d,
                    C_d,
                    self.D,
                    self.dt_bias,
                    ssm_idx,
                    store_indices_tensor,
                    state=init_ssm,
                    store_to=ssm_state if store else None,
                    transposed=self._ssm_transposed(conv_state, ssm_state),
                )
            if mode:
                self._dense_conv, self._dense_ssm = new_conv, new_ssm
            output.copy_(y.view(output.shape))
        elif has_decode:
            # 2. Convolution sequence transformation
            hidden_states_B_C = granite_causal_conv1d_update(
                hidden_states_B_C,
                conv_state,
                self.conv_weights,
                self.conv1d.bias,
                self.activation,
                load_cache_indices=load_indices_tensor,
                store_cache_indices=store_indices_tensor,
                query_start_loc=query_start_loc_p,
            )

            hidden_states_d, B_d, C_d = self.split_hidden_states_B_C_fn(hidden_states_B_C)

            # 3. State Space Model sequence transformation
            n_groups = self.n_groups // self.tp_size
            A_d = self.A.to(dtype=torch.float32)  # (nheads,) — keep compact, no expand
            dt = dt[:, :, None].expand(-1, -1, self.head_dim)
            dt_bias = self.dt_bias[:, None, ...].expand(-1, self.head_dim)
            D_d = self.D[:, None, ...].expand(-1, self.head_dim)
            B_d = B_d.view(-1, n_groups, B_d.shape[1] // n_groups)
            C_d = C_d.view(-1, n_groups, C_d.shape[1] // n_groups)
            hidden_states_d = hidden_states_d.view(-1, self.num_heads // self.tp_size, self.head_dim)

            # - the hidden is reshaped into (bs, num_heads, head_dim)
            # - mamba_cache_params.ssm_state's slots will be selected
            #   using state_indices_tensor
            # NOTE: final output is an in-place update of out tensor
            hpu_selective_state_update = get_selective_state_update_impl()
            hpu_selective_state_update(
                ssm_state,
                hidden_states_d,
                dt,
                A_d,
                B_d,
                C_d,
                D_d,
                z=None,
                dt_bias=dt_bias,
                dt_softplus=True,
                state_batch_indices=load_indices_tensor,
                dst_state_batch_indices=store_indices_tensor,
                out=output.view(output.shape[0], -1, self.head_dim),
            )
