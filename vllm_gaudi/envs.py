# SPDX-License-Identifier: Apache-2.0

import os
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    VLLM_USE_HPU_CONTIGUOUS_CACHE_FETCH: bool = True
    VLLM_HPU_FORCE_CHANNEL_FP8: bool = True
    VLLM_HPU_HETERO_KV_LAYOUT: bool = False
    VLLM_HPU_MULTI_MODEL_CONFIG: Optional[str] = None
    VLLM_NIXL_ABORT_REQUEST_TIMEOUT: float = 300.0
    VLLM_NIXL_SIDE_CHANNEL_HOST: str = "localhost"
    VLLM_NIXL_SIDE_CHANNEL_PORT: int = 5600
    VLLM_HPU_NIXL_JOINT_KV: bool = False
    VLLM_HPU_NIXL_STAGING_SLOTS: int = 0
    VLLM_MINIMAX_M3_MOE_TOKEN_TILE: int = 512
    VLLM_MINIMAX_M3_MOE_DECODE_GATHER: bool = True
    VLLM_MINIMAX_M3_MOE_GATHER_MAX_TOKENS: int = 16
    VLLM_MM_WARMUP_OUTSIDE_COMPILE_ONLY: bool = False
    VLLM_HPU_MOE_GATHER: bool = False
    VLLM_HPU_MOE_GATHER_RATIO: float = 0.4
    VLLM_HPU_MOE_GATHER_VERIFY: bool = False
    VLLM_HPU_MOE_STACKED_WEIGHTS: bool = False
    VLLM_COMPACT_GDN: bool = False
    HPU_KIMI_SITU_IMPL: str = "exact"
    HPU_KIMI_VIT_DP: bool = False
    HPU_KIMI_PREFILL_MERGE: bool = False
    HPU_KIMI_KDA_PREFILL_CHUNK: str = "64,16"
    HPU_KIMI_KDA_INTRA_SUB_CHUNK: str = "0"
    VLLM_HPU_TWO_STAGE_TOPK: bool = True
    VLLM_HPU_MIN_PREFILL_CHUNK: str = ""
    VLLM_HPU_COLLECTIVE_MARK_STEP: bool = True

# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.
# begin-env-vars-definition
environment_variables: dict[str, Callable[[], Any]] = {
    # Contiguous cache fetching to avoid using costly gather operation on
    "VLLM_USE_HPU_CONTIGUOUS_CACHE_FETCH":
    lambda: os.environ.get("VLLM_CONTIGUOUS_PA", "true").lower() in ("1", "true"),

    # Convert block fp8 to channel fp8 for HPU
    "VLLM_HPU_FORCE_CHANNEL_FP8":
    lambda: os.environ.get("VLLM_HPU_FORCE_CHANNEL_FP8", "true").lower() in
    ("1", "true") and os.environ.get("QUANT_CONFIG", None) is None,

    # Enable prefill side kv_layout and block_size for heterogeneous run.
    "VLLM_HPU_HETERO_KV_LAYOUT":
    lambda: os.environ.get("VLLM_HPU_HETERO_KV_LAYOUT", "false").lower() in ("0", "false"),

    # Path to a YAML config file describing the multi-model setup
    "VLLM_HPU_MULTI_MODEL_CONFIG":
    lambda: os.environ.get("VLLM_HPU_MULTI_MODEL_CONFIG", None),

    # Timeout in seconds for NIXL abort request handling
    "VLLM_NIXL_ABORT_REQUEST_TIMEOUT":
    lambda: float(os.environ.get("VLLM_NIXL_ABORT_REQUEST_TIMEOUT", "300")),

    # NIXL side channel host and port for KV transfer
    "VLLM_NIXL_SIDE_CHANNEL_HOST":
    lambda: os.environ.get("VLLM_NIXL_SIDE_CHANNEL_HOST", "localhost"),
    "VLLM_NIXL_SIDE_CHANNEL_PORT":
    lambda: int(os.environ.get("VLLM_NIXL_SIDE_CHANNEL_PORT", "5600")),

    # Enable joint-KV staging so an HPU prefill instance can serve a GPU
    "VLLM_HPU_NIXL_JOINT_KV":
    lambda: os.environ.get("VLLM_HPU_NIXL_JOINT_KV", "false").lower() in ("1", "true"),

    # Number of joint-KV staging slots for heterogeneous (HPU prefill ->
    "VLLM_HPU_NIXL_STAGING_SLOTS":
    lambda: int(os.environ.get("VLLM_HPU_NIXL_STAGING_SLOTS", "0")),

    # MiniMax-M3 SwiGLU-OAI expert execution tuning.
    "VLLM_MINIMAX_M3_MOE_TOKEN_TILE":
    lambda: int(os.environ.get("VLLM_MINIMAX_M3_MOE_TOKEN_TILE", "512")),
    "VLLM_MINIMAX_M3_MOE_DECODE_GATHER":
    lambda: os.environ.get("VLLM_MINIMAX_M3_MOE_DECODE_GATHER", "1").lower() in ("1", "true"),
    "VLLM_MINIMAX_M3_MOE_GATHER_MAX_TOKENS":
    lambda: int(os.environ.get("VLLM_MINIMAX_M3_MOE_GATHER_MAX_TOKENS", "16")),

    # Run multimodal warmup outside PT_COMPILE_ONLY_MODE for models with
    "VLLM_MM_WARMUP_OUTSIDE_COMPILE_ONLY":
    lambda: os.environ.get("VLLM_MM_WARMUP_OUTSIDE_COMPILE_ONLY", "false").strip().lower() in ("1", "true"),

    # EXPERIMENTAL custom gathered-expert FP8 MoE combine (silu only).
    "VLLM_HPU_MOE_GATHER":
    lambda: os.environ.get("VLLM_HPU_MOE_GATHER", "0").lower() in ("1", "true"),
    "VLLM_HPU_MOE_GATHER_RATIO":
    lambda: float(os.environ.get("VLLM_HPU_MOE_GATHER_RATIO", "0.4")),
    "VLLM_HPU_MOE_GATHER_VERIFY":
    lambda: os.environ.get("VLLM_HPU_MOE_GATHER_VERIFY", "0").lower() in ("1", "true"),

    # Stack the per-expert FP8 MoE weights of INC-converted models into one buffer per kind.
    "VLLM_HPU_MOE_STACKED_WEIGHTS":
    lambda: os.environ.get("VLLM_HPU_MOE_STACKED_WEIGHTS", "0").lower() in ("1", "true"),

    # Use the compact recurrent-state (conv/ssm) layout for gated delta net
    "VLLM_COMPACT_GDN":
    lambda: os.environ.get("VLLM_COMPACT_GDN", "0").strip().lower() in ("1", "true"),

    # Kimi-K3 routed experts use the SiTU activation (beta*tanh(gate/beta)*sigmoid(gate)*up, soft-clipped up), which
    "HPU_KIMI_SITU_IMPL":
    lambda: os.environ.get("HPU_KIMI_SITU_IMPL", "exact").strip().lower(),

    # Kimi-K3 video: shard the video chunks of the vision tower across the TP ranks
    "HPU_KIMI_VIT_DP":
    lambda: os.environ.get("HPU_KIMI_VIT_DP", "0").strip().lower() in ("1", "true", "on", "yes"),

    # Kimi-K3 KDA prefill "<chunk_size>,<vec_chunks>" (see kda_chunked_steps_vec)
    "HPU_KIMI_KDA_PREFILL_CHUNK":
    lambda: os.environ.get("HPU_KIMI_KDA_PREFILL_CHUNK", "64,16"),

    # Kimi-K3 KDA prefill: rows per block of the blockwise intra-chunk A / Aqk ("0" = full pairwise decay)
    "HPU_KIMI_KDA_INTRA_SUB_CHUNK":
    lambda: os.environ.get("HPU_KIMI_KDA_INTRA_SUB_CHUNK", "0"),

    # Kimi-K3 (no prefix caching): let several fresh prompts share one padded prefill batch
    "HPU_KIMI_PREFILL_MERGE":
    lambda: os.environ.get("HPU_KIMI_PREFILL_MERGE", "0").strip().lower() in ("1", "true"),

    # Grouped top-k router: top-k of wide expert rows (>= 512 experts) as a top-k per 128 experts, then over the winners
    "VLLM_HPU_TWO_STAGE_TOPK":
    lambda: os.environ.get("VLLM_HPU_TWO_STAGE_TOPK", "1").strip().lower() in ("1", "true"),

    # Async scheduler: smallest first chunk of a new prefill that may join a step already carrying another prefill
    "VLLM_HPU_MIN_PREFILL_CHUNK":
    lambda: os.environ.get("VLLM_HPU_MIN_PREFILL_CHUNK", ""),

    # Call htorch.core.mark_step before HPU collectives (workaround for
    "VLLM_HPU_COLLECTIVE_MARK_STEP":
    lambda: os.environ.get("VLLM_HPU_COLLECTIVE_MARK_STEP", "1").strip().lower() in ("1", "true"),
}

# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())
