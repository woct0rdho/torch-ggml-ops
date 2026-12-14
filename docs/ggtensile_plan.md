# GGTensile generation design

## Purpose

GGTensile (`tools/ggtensile/`) is the repository-local AMDGPU assembly generator for packed GGUF matrix multiplication on `gfx1151`. It turns one exact typed problem and one complete kernel specification into deterministic AMDGPU code-object-v5 assembly. It does not select runtime kernels, inspect PyTorch tensors, allocate workspaces, package code objects, or implement public API dispatch. Those boundaries live in `tools/` and `csrc/` (see `kernel_bundle.md`).

Tuning knobs, non-tuning-knob codegen optimizations, and hardware-specific closures are documented separately in `ggtensile_tuning_knobs_plan.md`. Format-specific measurements remain in `docs/experiment_ggtensile/*.md`.

## Scope

The generator targets:
- `gfx1151`, wave32, WMMA V1, and AMDGPU code-object version 5, with no external `rocisa` dependency (metadata and kernel descriptors are emitted directly in Python from `tools/abi.py:KernelAbi`).
- Ordinary MMQ forward and input-gradient kernels.
- Routed grouped single-projection forward and input-gradient kernels (`1 <= physical_experts <= 4096`, `1 <= max_route_entries <= 65535`).
- Fused paired grouped forward and input-gradient kernels.
- Batched Q8_0 forward and input-gradient kernels (`1 <= groups <= 65535`).
- Exact positive dimensions and explicit complete mechanism choices.

Current quant-format coverage:

| Family | Formats |
| --- | --- |
| Ordinary forward/backward | `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` |
| Grouped single forward/backward | `Q2_K`, `Q4_K`, `Q5_K`, `IQ2_S` |
| Grouped paired forward/backward | `Q3_K`, `IQ2_S`, `IQ2_XXS` |
| Batched forward/backward | `Q8_0` |

This is generator coverage, not a promise that every formula-capable shape is deployed publicly. Future prepacked BF16-WMMA (MMB) GGTensile families will build on the same composable primitive layer (`KernelEmissionPlan`, `DeterministicRegisterPlan`, `PhysicalResourceUsage`, MUBUF SRD load/store helpers, `bf16_tile_primitives.py`, unified `grouped_route.py` row-task prologues, `family_registry.py`, and `inspection.py`).

GGTensile does not implicitly provide edge repair, nearest-shape selection, atomics, split reduction with fixup, Stream-K, persistent traversal, dense shadows, hidden caches, online tuning, or runtime compilation. Any new execution contract requires an explicit problem model, ABI, physical plan, lowerer, validation, inspection, and qualification gate.

## Exact model, identity, and schema rules

Generation consumes immutable typed records:
- Problem contracts define quant format, arithmetic, ABI, ISA, and representation facts.
- Exact problems (`ProblemSize`, `GroupedForwardProblem`, `GroupedBackwardProblem`, `GroupedForwardPairProblem`, `GroupedBackwardPairProblem`, `BatchedForwardProblem`, `BatchedBackwardProblem`) define positive operation-specific axes.
- Kernel specifications (`ForwardKernelSpec`, `BackwardKernelSpec`, and family-specific specs) define every active mechanism choice.
- Derived states compute geometry, strides, loop counts, ownership, and launch parameters.
- Physical plans derive register roles, lifetimes, LDS layouts, and hardware resource usage once.
- `KernelInstance` joins `KernelFamily`, `KernelTarget`, `ProblemType`, exact problem, and kernel specification. It is passive. `family_registry.py` owns canonical serialization, stable SHA-256 identity hashing, symbol naming, ABI selection, launch metadata, validation, and emission-plan dispatch via declarative `FamilyDescriptor` entries.

### Strict schema and migration rules

- Every exact key contains `KernelFamily`, `Target`, `ProblemType`, `Problem`, and `KernelSpec`.
- Every selected catalog (`tools/ggtensile/configs/mmq_*_catalog.json`) contains exactly `KernelFamily`, `Target`, `ProblemType`, `KernelSpecs`, and `ExactLogic`. `KernelSpecs` holds distinct parameter-only specs. Every listed spec is referenced by at least one unique `ExactLogic` problem entry.
- Parsing (`schema.py`) is strict: unknown/missing fields reject (`SchemaError`). Booleans and integers are never coerced. Finite domains use exact enums. Aliases, inferred defaults, and inactive policy fields are rejected.
- Every accepted field must affect canonical identity and either validation or lowering.
- Schema changes are one-time clean migrations with no backward-compatibility layers or dual parsers: update all checked-in catalogs, structural evidence (`tests/ggtensile/data/canonical_structural_evidence.json`), tests, and bundle outputs together.

## Generation pipeline and validation

Every generation follows a single closed pipeline:
- Parse or construct one exact `KernelInstance`.
- Validate contract, linked policy fields, divisibility, 32-bit/64-bit byte-extent limits, and `gfx1151` resource capacity.
- Derive one canonical operation state and one concrete physical plan.
- Dispatch via `emission.py` to one mechanism lowerer, returning a `LoweringResult(body, trailing_sections)`.
- Render one `KernelEmissionPlan` (`kernel_writer_assembly.py`) emitting `.amdgcn_target`, `.text`, `.amdhsa_kernel` descriptor, exact `amdhsa.kernels` YAML metadata derived from `tools/abi.py:KernelAbi`, body, and ordered trailing `.rodata` sections (such as IQ2 codebooks).

Validation uses explicit exceptions (`require()` -> `ValueError`, `SchemaError`, `TypeError`, `InspectionError`, `CatalogError`) rather than bare `assert` statements so validation cannot be bypassed under `python -O`.

`tools/abi.py` is the single authority for kernarg order, widths, alignment, segment sizes, AMDHSA metadata arguments, and runtime packing across both HIP and GGTensile kernels.

## Module ownership

| Module(s) | Sole responsibility |
| --- | --- |
| `tools/abi.py` | Argument order, types, aligned offsets, kernarg sizes, AMDHSA metadata tuples, and runtime packing for every kernel ABI |
| `schema.py`, `identity.py`, `model.py` | Strict JSON/mapping validation (`require`, `SchemaError`), canonical hashing, `KernelFamily`, `KernelTarget`, `ProblemType`, `KernelInstance` |
| `family_registry.py`, `emission.py`, `launch.py`, `validation.py` | Declarative `FamilyDescriptor` table (`emission_plan_for_instance`), emission-plan builders, launch-grid/LDS metadata, and validation gates across all 8 families |
| `kernel_writer_assembly.py` | Direct AMDGPU code-object-v5 metadata/header renderer, `Assembly`, `KernelEmissionPlan`, `DeterministicRegisterPlan`/`Pool`, MUBUF SRD & load/store helpers (`SRD_UPPER_VALUE_GFX11`, `emit_srd_setup`, `emit_buffer_load`, `emit_buffer_store`), VOPD zeroing, batched BF16 RNE, bank-safe VGPR selection, 64-bit stride pointer rebasing, and workitem flattening |
| `bf16_tile_primitives.py` | MMQ-independent BF16-WMMA primitives shared with future MMB kernels: `Bf16LdsTile` (swizzled/padded/linear addressing and double-buffer swap), `emit_interleaved_bf16_wmma_pair`, register-only 4-lane DPP `emit_quad_transpose_bf16_epilogue` (`b64`), and `emit_narrow_bf16_epilogue` (`d16_hi_b16`) |
| `grouped_route.py` | Unified routed & device row-task ABI prologues (`GroupedRouteEmitter`, `GroupedPairRouteEmitter`, `emit_grouped_backward_kernarg_loads`, `emit_serial_route_load_and_guard`, `emit_row_task_load_and_guard`, `emit_grouped_pointer_rebase`) shared by grouped forward, backward, and future MMB |
| `physical_resources.py` | `gfx1151` hardware capacity, allocation granules, WGP occupancy model, and analytical 32-bank LDS block-carry check |
| `codebooks.py`, `quant_semantics.py`, `tuning_policy.py` | Cached IQ2_S/IQ2_XXS standard (`csrc/common/`) and perm-grid (`csrc/mmb/mmb_perm_grids.cuh`) `.rodata` builders, shared forward quant semantics, and shared tuning enums (`LdsBuffering`, etc.) |
| `mmq_fwd_spec.py`, `mmq_fwd_lds.py`, `mmq_fwd_physical*.py`, `mmq_fwd_lowering*.py` | Ordinary forward contracts, unified LDS layouts, physical plans, shared Q3_K ready-frontier / signed-int8 tiled-LDS mechanics, and Q3/Q4/Q5/Q6/Q8 lowerers |
| `mmq_bwd_spec.py`, `mmq_bwd_physical.py`, `mmq_bwd_lowering*.py`, `mmq_bwd_codecs_*.py` | Ordinary backward contracts, physical plan, shared BF16-WMMA compute emitter (`BackwardTileComputeEmitter`), and modular K-quant/Q8/IQ2 codecs |
| `grouped_mmq_fwd_*.py`, `grouped_mmq_fwd_pair_*.py` | Single and paired grouped forward contracts, shared K128 half-LDS mechanics and IQ2_S half-decode, and lowerers |
| `grouped_mmq_bwd_*.py`, `grouped_mmq_bwd_pair_*.py` | Single and paired grouped backward contracts, staged-lifetime scalar allocation (`grouped_mmq_bwd_physical.py`), hardware-OOB MUBUF SRD tile access, and lowerers |
| `batched_mmq_fwd_*.py`, `batched_mmq_bwd_*.py` | Batched multi-group Q8_0 contracts, physical plans, and thin ABI wrappers delegating to shared signed-int8 and backward compute emitters |
| `inspection.py`, `toolchain.py`, `equivalence.py`, `campaign.py`, `cli.py` | Unified ELF/disassembly artifact inspection across all families, `amdclang++`/`llvm-readelf`/`llvm-objdump` wrapper, canonical structural evidence capture, catalog discovery (`load_all_catalogs`, `catalog_instances`), and CLI |
| `asm_hazards.py` | Static AMDGPU control-flow hazard linter over generated bodies: LDS WAR/RAW with bank/codebook awareness, pending DS operations at `s_barrier`, VMEM/LGKM `s_waitcnt` RAW/WAW with in-order/completion-order, saturation and counter-depth semantics, waits that retire only dead values (backward liveness), wave-divergent barriers, `s_clause` coverage, and duplicate labels (`lint_assembly`, `lint_instance`, `lint_catalog`, `python -m tools.ggtensile.asm_hazards`, `--tightness` for the instruction-count debt of waits that retire nothing) |

Pure specification, validation, and physical-planning modules do not invoke the toolchain, read catalogs, or depend on PyTorch/benchmarking. Lowerers do not import catalogs, model names, or timing reports.

## Physical planning and `gfx1151` hardware model

### Unified deterministic register allocation

All forward and backward physical plans allocate registers deterministically through `DeterministicRegisterPlan` (lifetime-aware first-fit with explicit role order, width, alignment, minimum register, and optional `bank_mod4` constraint for VOPD dual-issue legality) and `DeterministicRegisterPool` (explicit checkout/checkin). Lowerers consume fixed register assignments and never repair register pressure at emission time.

### `gfx1151` occupancy and resource model

`physical_resources.py` encodes the `gfx1151` (RDNA 3.5) WGP physical limits directly:
- VGPRs: `1536` physical VGPRs per SIMD, allocated in 24-VGPR granules, max `256` VGPRs per wave, max `16` waves per SIMD (`wgp_occupancy_waves_per_simd`).
- SGPRs: max `106` SGPRs per wave (`max_sgprs=106`, up to 128 physical minus hardware reservations).
- LDS: 128 KiB WGP LDS pool, max 64 KiB per workgroup, allocated in 1024-byte granules (`allocated_lds_bytes`).
- Zero-spill contract: all accepted kernels must assemble with `private_segment_bytes == 0`, `vgpr_spill_count == 0`, `sgpr_spill_count == 0`, no scratch instructions, no function calls, and no dynamic stack.
- 32-bank LDS analysis: `lds_access_no_block_carry(byte_offsets, access_bytes)` analytically checks whether a wave's LDS accesses avoid bank conflicts.

Resource usage is derived once in the physical plan and enforced identically by validation, `.amdhsa_kernel` metadata emission, and ELF/disassembly inspection (`inspection.py`). Control-flow hazards that cannot be seen in a single kernel's structure - missing LDS retirement between tiles, pending `ds_write` at an `s_barrier`, and load/wait mismatches - are enforced statically over every catalog body by `asm_hazards.py`, and `tests/ggtensile/test_asm_hazards.py` wraps it together with GPU regression cases for the multi-tile routes.

## Offline search and qualification boundary

Generation is pure and completely decoupled from tuning search. Example search scripts are not kept inside `tools/ggtensile/`. Ad-hoc sweeps belong in `~/tmp/torch-ggml-ops/`, and automated search is deferred to an external harness (such as `~/evotensile/`) consuming `parse_instance`, `validate_instance`, `emission_plan_for_instance`, `catalog_instances`, `inspect_artifact`, and `tools/direct_launcher.py`.

Every catalog promotion or deliberate codegen change must pass:
- Strict schema round-trip and validation (including under `python -O`).
- Deterministic independent assembly/link (`amdclang++ -mcpu=gfx1151 -mno-wavefrontsize64 -mcode-object-version=5`) and unified artifact inspection (`inspection.py`).
- Unit test suite with 100% coverage on `tools/ggtensile/kernel_writer_assembly.py` (`pytest tests/ggtensile -n 8 --cov=tools/ggtensile --cov-fail-under=100`) and structural evidence checks.
- Full GPU external-oracle correctness across all public, direct, and generalized edge cases (`tests/test_deployment_correctness.py`, `tests/test_ggtensile_generalizations.py`).
- Pinned-clock (2500 MHz SCLK) interleaved A/B timing comparison on exact workload shapes and fitted expert priors (see `expert_distribution_prior.md`).

## Direction-specific contracts and MMB roadmap

- MMQ forward consumes an externally quantized `Q8_1` activation workspace, decodes integer weights, executes integer `v_wmma_i32_16x16x16_iu8`, applies format-specific scale/min corrections, and stores BF16. Because prepacked MMB (BF16-WMMA forward) supersedes MMQ forward on `gfx1151`, legacy MMQ forward is kept clean and bug-free without investing in speculative tuning sweeps.
- MMQ backward reads BF16 `grad_output`, decodes packed GGUF weights to BF16 in LDS, and shares one common BF16-WMMA compute emitter (`BackwardTileComputeEmitter`) with modular quant codecs (`mmq_bwd_codecs_k.py`, `mmq_bwd_codecs_iq.py`).
- Grouped & paired ownership composes serial routes, static route splits, or device-built row tasks (`DeviceRowTasks` via `GROUPED_*_ROW_TASK_ABI`) around the compute body without duplicating arithmetic.
- Future MMB GGTensile kernels will reuse `kernel_writer_assembly.py` (including `emit_srd_setup` / `emit_buffer_load` / `emit_buffer_store` for MUBUF hardware OOB clamping and `DeterministicRegisterPlan` with `bank_mod4`), `bf16_tile_primitives.py` (`Bf16LdsTile`, interleaved WMMA-pair scheduling, `QuadTransposeB64Epilogue`), `physical_resources.py`, `grouped_route.py` row-task prologues, `codebooks.py` perm-grid builders, `family_registry.py`, and `inspection.py`.
