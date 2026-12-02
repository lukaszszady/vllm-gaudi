# Lever #9 — MoE stacked per-expert weights: Llama-4 Maverick FP8 (image 1.24.4_57)

Task: make each kind of MoE weight/scale one HPU-graph input (stacked parent
tensor + per-expert views derived on-graph), env `VLLM_HPU_MOE_STACKED_WEIGHTS=1`,
default off. Goal: cut the HPU-launch host cost of the ~64 per-expert weight/scale
graph inputs per MoE layer (16 local experts/rank × 4 tensor kinds) on
Llama-4-Maverick-17B-128E FP8 TP8/EP8 serving.

Time-box (45 min) used on Step 1 (path confirmation) + reference study; no product
code was implemented — this note + the citation evidence is the hand-over.

## Step 1 finding: the active MoE forward is INC, not the vllm-gaudi FP8 op

**Maverick FP8 runs the INC (neural_compressor_pt==3.6) runtime-conversion path.**
The checkpoint is BF16; `--quantization inc` + `QUANT_CONFIG` cause vllm-gaudi to
FP8-convert at load. The MoE op selected at `vllm_gaudi/ops/hpu_compressed_tensors.py:440-475`
(`VllmMixtureOfExpertsOpFP8PerChannel`) is **never constructed for this job**:

- `hpu_model_runner.py:5203 _is_quant_with_inc()` — `quantization == "inc"` (or
  `QUANT_CONFIG` set) → True.
- `hpu_model_runner.py:6233-6274` (load_model): logs
  `Preparing model with INC..`, `config = FP8Config.from_json_file(QUANT_CONFIG)`
  (`:6236`; JSON in the job = `maxabs_quant_g3.json`: `mode=QUANTIZE, observer=maxabs,
  scale_method=unit_scale`), `self.model = convert(self.model, config)` (`:6274`),
  then `:6286 htcore.hpu_initialize(model, mark_only_scales_as_const=True)`.
  Org block: `_detach_moe_op_weights_to_independent` `:564`, `_sync_shared_moe_gates`
  `:6275`, `_rebind_moe_expert_weights` `:6281`, `_move_remaining_tensors_to_device`
  `:6282`, `_dedup_moe_op_weights` `:6283` (docstring at `:617`: "INC's fp8_quant
  conversion re-registers each per-expert weight as a fresh (transposed, contiguous)
  Parameter inside the patched moe_op; the original w13_weight/w2_weight Parameter
  is then dead", and "Doubling expert-weight memory").
- `hpu_compressed_tensors.py:446 process_weights_after_loading` is the only site
  that creates `VllmMixtureOfExpertsOpFP8PerChannel` (`:451`); it runs only for
  models with an **on-disk compressed-tensors FP8 config**. #1055 engine dump:
  `quantization=inc, quantization_config=None` → no such config, vLLM selects the
  unquantized MoE method `HPUUnquantizedFusedMoEMethod`
  (`vllm_gaudi/ops/hpu_fused_moe.py:429`), which builds the plain BF16
  `VllmMixtureOfExpertsOp` (`vllm_gaudi/extension/ops.py:714`, per-expert
  `MoeMatmul` children `:640`) — then INC patches both.
- vllm-gaudi pre-patches INC tables before conversion: `_apply_inc_patch()`
  (`hpu_model_runner.py:9497-9505`) adds `"MoeMatmul"` to INC
  `supported_dynamic_ops`; `_register_gate_linear_with_inc` (`:9512`, docstring
  `:9514-9516`: vLLM PR #58234 moved MoE routers of Llama 4 & co. to
  `GateLinear`). INC's class-name → patch map (3.6 `_core/patching_common.py:84-91`):
  `MoeMatmul -> PatchedMoeMatmul`, `VllmMixtureOfExpertsOp ->
  PatchedVllmMixtureOfExpertsOp`. INC itself is not forked/patched — only its
  tables are extended.
- Converter evidence (build #1055 = last image 1.24.4_57 baseline, 2026-12-02;
  server.log at `/jenkins_logs/qa-jenkins-ctrl02/<job>/1055/`):
  - `non-default args`: `model='/mnt/weka/llm/Llama-4-Maverick-17B-128E-Instruct/'`,
    `dtype='bfloat16'`, `quantization='inc'`, `kv_cache_dtype='fp8_inc'`, tp=8,
    `enable_expert_parallel=True`, `max_num_seqs=8`, `max_num_batched_tokens=8192`.
  - 8× logs `Preparing model with INC..` and 8× `Detached MoE expert weights to
    independent storage on 24 ops` (`hpu_model_runner.py:614`) → **24 MoE layers
    per rank**, and `Preparing model with INC took ~47.26 GB`.
  - 0× matches for compressed-tensors/FP8PerChannel logs in the file
    (`grep -c "compressed\|PerChannel"` → 1 incidental, 0 op-construction).

## The finally-called HPU op, and its argument list

`PatchedVllmMixtureOfExpertsOp.forward_quant`
(`neural_compressor_pt==3.6`,
`neural_compressor/torch/algorithms/fp8_quant/_quant_common/helper_modules.py:826-851`):
```
826:  def forward_quant(self, hidden_states, expert_routing_table, router_weights,
      permuted_weights=True, activation="silu"):
832:    experts_range = range(self.experts_used)
833:    w1_list  = [self.w13_list[i].weight       for i in experts_range]  # per-expert fp8
834:    w2_list  = [self.w2_list[i].weight        for i in experts_range]
835:    scale_w1 = [self.w13_list[i].scale_weight for i in experts_range]
836:    scale_w2 = [self.w2_list[i].scale_weight  for i in experts_range]
837:    qinput = self.quant_input(hidden_states)
838:    output = self.dynamic_moe_op(
839:        hidden_states=qinput, expert_routing_table=..., router_weights=...,
841:        w12=w1_list, w3=w2_list,
843:        d_scale_w12=scale_w1, d_scale_w3=scale_w2,
846:        d_scale_intermediate_hidden_states=self.scale_intermediate,
848:        permuted_weights=False, activation="silu",
849:        experts_min=..., experts_max=..., chunk_size=..., total_experts=...)
```
`self.dynamic_moe_op` (`helper_modules.py:820-821`, built in `__init__`) =
`QuantizedHpuDynamicMoeFusedWeights`
(`_core/quantized_func_wrappers/hpu/hpu_quantized_func_wrapper.py:163-178`),
dispatched by `get_quantized_func` (`:56-68`). All four op variants
(`fp8_fused_weights[_scalars][_dynamic]`) take per-expert `TensorList`s.

Graph input breakdown per MoE layer (E=16 local experts), derived from the
`__init__` registers at 3.6 `helper_modules.py:812-818`:
- `w12`: E weight tensors; `w3`: E weight tensors (2E = 32);
- `d_scale_w12`, `d_scale_w3`: E per-channel scale tensors each (2E = 32);
- `d_scale_hidden_states`: 1 scalar (`scale_input`);
- `d_scale_intermediate_hidden_states`: **a list of E per-expert scalars**
  (`scale_intermediate`) (E = 16);
- + 3 dynamic: `hidden_states`, `expert_routing_table`, `router_weights`.
- **Total = 3 + (5·E + 1) = 84 per MoE layer** — matches the POC's
  "5 * E + 1 instead-of" formula (Granite E=72: 361).

## Op signatures in the image pti (03aabb453) — no stacked-FP8 overload

`pytorch-integration @ 03aabb453`:
- `habana_kernels/lazy_custom_op_declarations.h` (lazy impl), e.g. line 79:
  ```
  at::Tensor mixture_of_experts_fp8_fused_weights_lazy(
      hidden_states, expert_routing_table, router_weights,
      w12, w3,                       // at::TensorList — per-expert, one Tensor each
      d_scale_hidden_states (Tensor),
      d_scale_intermediate_hidden_states,  // TensorList
      d_scale_w12, d_scale_w3,              // TensorList
      permuted_weights, activation, experts_min, experts_max,
      chunk_size=0, total_experts=0)
  ```
  Variants: `fp8_fused_weights_scals(_dynamic)`, `fp8_fused_weights_dynamic(_scs)`;
  also `fp8`, `fp8_dynamic(_scs)`, `bias_fp8_fused_weights(_scs)`,
  measurement ops.
- Eager: `habana_kernels/mixture_of_experts_gen.cpp:178/198` —
  `fused_weights = !stack.at(X).isTensorList()` is a **generator-side** check that
  selects per-op flavor (packed `(E,K,N)` vs 3×ETensorList); at dispatch time the
  weights are *already* TensorList for the flat FP8 variants — i.e. for every
  FP8 MoE op, the **accepted weight arg is a per-expert TensorList**, one input
  slot per expert in the lazy bridge.
- **There is no FP8 MoE op variant that accepts a single stacked
  `(E, ...) Tensor` as the weight argument.** So the lever must keep the
  per-expert `TensorList`s but feed them from one stacked parent:
  `w12 = w12_stacked.unbind(0)`, i.e. the *list contents* become slices of
  one buffer. That is exactly the Granite 4.0-H POC `vllm_gaudi/ops/
  granite_fp8_moe.py:StackedFp8MoE` (in the perf-init clone, at
  `/software/users/mkrzemie/perf-init/work/vllm-gaudi/vllm_gaudi/ops/
  granite_fp8_moe.py`; source at `moe_stacked.patch` is the BF16
  equivalent):
  - `__init__` (L33-61): `self.register_buffer("w12", _stack(w12_list))` +
    `"w3" ...` — one `(E, 2I_c, H)`/`(E, H, I_c)` fp8 buffer each
    (device-side `torch.stack`, host fallback L36-39); then rebinds each
    per-expert Parameter onto a slice view (L58-60):
    `op.w13_list[i].weight = nn.Parameter(self.w12[i])`, so INC's
    per-expert fp8 copies free up; L63-70 keeps INC's `quant_input`,
    `scale_input`, `_moe = op.dynamic_moe_op`, `_extra_kwargs`,
    `experts_min/max`, `dispatch`; L71-88 builds the 3 scale lists
    (intermediate, w12, w3) — mode 1 keeps the per-expert lists, mode
    "shared" folds each kind into one tensor when all E scalars are
    number-equal (else keeps list + warns, L87-88);
  - `forward` (L95-109): `qinput = self._dispatch(self.quant_input(
    hidden_states))` then `self._moe(hidden_states=qinput, ...,
    w12=self.w12.unbind(0), w3=self.w3.unbind(0),
    d_scale_w12=self._scales("w12"), d_scale_w3=self._scales("w3"),
    d_scale_hidden_states=self.scale_input,
    d_scale_intermediate_hidden_states=self._scales("intermediate"),
    permuted_weights=False, activation=activation,
    experts_min/max, **self._extra_kwargs(qinput.shape[0],
    activation=activation))` — identical args to INC's forward, only the
    weight tensors are slices of the 2 stacked buffers;
  - `_eligible` (L112-124): skips `dynamic_quantization`, `has_bias`,
    `moe_n_slice != 1`, missing `quant_input`; `install` (L127-150) walks
    `model.named_modules()`, swaps `p.moe_op = StackedFp8Moe(p.moe_op,
    ...)`. **Wired in the runner at the INC block, right after
    `hpu_initialize(mark_only_scales_as_const=True)`** — at `hpu_model_
    runner.py:5295-5299` in the POC's vLLM-0.33-era tree; the exact
    insertion point at image base `f27d25a3` (1.24.4_57) is after
    `_dedup_moe_op_weights(self.model)` (`:6283`) + `htcore.hpu_initialize(
    model, mark_only_scales_as_const=True)` (`:6286`), i.e. before
    `self.inc_initialized_successfully = True` (`:6287`).
  HPU-validated end-to-end in gdn-qa-tools `repro/granite4-1480-s5`
  (verdict 2026-11-30): image 1.24.4-38 + 3 custom libs (`libtpc_kernels.so`
  build s5k7, `libComplexGuid.so` s5k5, `libSynapse.so` syn5_x5), vllm-gaudi
  `a71c88ee` + patch, Granite 4.0-H, E=72, 40 MoE layers, mode "shared":
  `PASS  FP8 MoE in the server log: 40 ops with stacked weights (mode
  shared), graph inputs per op [6] instead of 5 * E + 1`, gsm8k 0.8529,
  1467 tok/s. **Caveats: (a) both models (Granite and Maverick) are BF16
  checkpoints FINISHED via INC at load — same mechanism, so the wrapper
  design transfers; (b) the [6] measurement is on 1.24.4-38 with custom
  tpc_kernels/ComplexGuid/Synapse libs, not the _57 stock stack — the
  per-slot behaviour (stacked parents as graph inputs) must be re-verified
  on _57 before claiming the effect for Maverick.**

## Step 2 verdict (per the task's branch)

**INC path is active → do not change INC; report what would have to change:**

1. New module `vllm_gaudi/ops/fp8_stacked_moe.py` (or generalize the POC's
   `granite_fp8_moe.py` under a neutral name; 150 lines, copy-isolatable):
   `StackedFp8Moe(nn.Module)` + `install(model)`.
2. `vllm_gaudi/v1/worker/hpu_model_runner.py`: env gate
   `VLLM_HPU_MOE_STACKED_WEIGHTS=1` (default off) → after `_dedup_moe_op_weights(self.model)`
   + `htcore.hpu_initialize(...)` inside the INC block (`:6278-:6286`), call
   `install(self.model)`. (The POC does exactly this at `:5295-:5298` of its
   tree; note that 5.5-byte difference = vLLM version re-app; the line in the
   *target* image base is the 5286/6286 region at `f27d25a3`.)
3. Bit-identical by construction: same HPU op + arg list (per-expert fp8 views,
   `permuted_weights=False`, same scales — scales stay INC-made, `shared` mode
   *not* selected for Maverick since per-channel scales are not per-expert
   equal); views share memory (`w13_stacked[i]` is a stride view, the same
   dtype `float8_e4m3fn`, the same device).
4. Memory: transient one-time `torch.stack` per MoE block (~E×expert_size fp8),
   original per-expert Parameters freed when re-bound to views (steady-state
   ~same as before; `mark_only_scales_as_const=True` call unchanged).
5. **Inputs per MoE layer (E=16): before `3 + (5E+1) = 84`** (above).
   **After, POC `std` mode** (per-channel INC scales are per-expert, so the
   3 scale lists stay live; only the 2E weight tensors fold into 2 stacked
   parents): **`3 + 3E = 51`** — 33 slots saved per MoE op (84 → 51; the POC
   formula `3 + scale-lists`, weights uncounted as they become internal
   views). **After, POC `shared` mode** (only if every scale-kind is
   **uniform-identical** across the 16 experts of a layer — true for the
   Granite recipe where scales were rebuilt by `quant/unify_scales.py`,
   NOT known for Maverick's `maxabs unit_scale` per-channel scales):
   **`3 + 3 = 6`**, the measured `[6]`. `granite_fp8_moe.py` falls back to
   the per-expert list (and logs which layers are non-uniform) when a kind's
   scales differ, so the safe default target for Maverick is `std` ≈ 51
   (−33/op). 24 MoE layers × every decode launch: host input-transform cost
   drops by ~25% (std) to ~90% (shared).
6. pti/synapse: **no op change needed** — the lever reuses stock
   `mixture_of_experts.fp8_fused_weights(_scalars)(_dynamic)` with the same
   `TensorList`s; the only question is how the **lazy bridge** counts the
   `unbind(0)`-derived slices within a `TensorList` argument (1 user input
   for the stacked parent, or 16 for the slices) — this is a bridge
   accounting property, not an op-signature property. **Unverified on the
   stock 1.24.4_57 pti/synapse** (needs one HPU probe: a PTI/bridge graph
   dump `numUserInputs` or the POC's `moe_stacked_input_reporting`-style
   log on a #1055-baseline build and the candidate build). The same POC
   module was HPU-validated end-to-end in the gdn-qa-tools Granite 4.0-H
   serving repro (verdict 2026-11-30): `graph inputs per op [6] instead of
   5 * E + 1` (E=72), `gsm8k 0.8529 (>= 0.84)`, `1467.47 tok/s` — that run's
   pti/synapse libs are the custom ones documented in
   `gdn-qa-tools …/docs/snapshot-fp8-README.md` (its "libs" table); the bit-
   identity claim (views of the same fp8 bytes, same scales, same op) makes
   it stack-independent, but the **slot-count effect is a stack property**
   and must be re-confirmed on 1.24.4_57 before the lever is reported
   effective for Maverick.

## Unverified (requires HPU/Jenkins)

- Actual per-op lazy input count on a #1055 baseline build before/after
  (the 64-67 "before" is a count of op arguments; whether the bridge already
  merges aliased ptrs (e.g. `mark_only_scales_as_const` **PASSED** scales) is
  unverified here — no HPU on this host).
- Bit-identality in a real run (the construction is bit-identical: same fp8
  bytes, scales, op; dtype floating-point ops untouched).
- Whether INC 3.6's `PatchedVllmMixtureOfExpertsOp.forward_quant` admits the
  `StackedFp8Moe` drop-in on the *exact* converter path taken by Maverick (POC
  validated on Granite with the same `mode=QUANTIZE` INC and same 2.8-op
  family; Maverick's `GateLinear` + unit_scale differs only in scale values,
  not in forward shape).
- Integration test: add a CPU-only unit test (fake `PatchedVllmMixtureOfExpert
  sOp` stub-like ... NOT allowed per rule — the test must exercise the *real*
  INC class; if INC is not importable on this host, mark as "run in pti-tox
  env" — the correctness gate is the HPU golden run.)
