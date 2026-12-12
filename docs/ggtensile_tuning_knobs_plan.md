# GGTensile tuning knobs and codegen optimizations

## Purpose

This document catalogs:
- Tuning knobs: serialized, identity-bearing policy fields in `KernelSpec` that vary across shapes, quant types, or workload priors and must be selected by pinned-clock (2500 MHz) measurement.
- Non-tuning-knob optimizations: always-on codegen improvements built directly into the physical plans and lowerers because they strictly dominate without expanding the search space.
- Closed directions on `gfx1151`: mechanisms proven inapplicable, unsupported by RDNA 3.5 hardware, or mathematically invalid for a given direction, recorded so they are not re-attempted.

General architecture, module boundaries, and schema rules live in `ggtensile_plan.md`.

## Tuning-knob contract

A field belongs in `KernelSpec` only if it is strictly serialized, enters candidate identity, is validated for the chosen problem/quant/mechanism, is reflected in derived physical resources, and selects a distinct codegen path. Inert fields, constant placeholders, and historical ablation toggles are removed rather than carried forward.

## Active tuning knobs by family

### Backward compute (`BackwardKernelSpec` - shared by Ordinary, Grouped, GroupedPair, Batched)

- Geometry (`Geometry`):
  - `WorkGroup`: `(32, wave_count, 1)`, where `wave_count` scales `macro_tile0 = 16 * m_tiles * wave_count`.
  - `MIWaveTile`: `(m_tiles, n_tiles)` per wave (`n_tiles >= 2`, power of two. `macro_tile1 = 16 * n_tiles`. `macro_tile1 <= 128` for `Q4_K`/`Q5_K`).
  - `DepthU`: contraction step along `out_features` (`32` or `64`).
  - `WorkGroupMapping`: power-of-two M-strip grouping factor (`1, 2, 4, ...`).
- LDS Layout (`Memory.LdsLayout`):
  - `Linear`: tight `2 * DepthU` row stride.
  - `Padded(LdsPadB)`: adds `LdsPadB` BF16 elements (multiple of 8) per row. Works with both `Single` and `Double` buffering (including non-power-of-two half-buffer sizes via signed SGPR `lds_buffer_delta`).
  - `Swizzled(LdsSwizzleChunkB)`: `4`, `8`, or `16` BF16-element XOR chunks. With the always-on `(element >> 1)` + `n_tile` fold below, `Swizzled(8)` and `Swizzled(4)` are read-conflict-free at `DepthU=32`.
- Pipeline (`Pipeline`):
  - `PrefetchGlobalRead` (`1` or `2`): number of `K=16` activation halves prefetched in registers.
  - `PrefetchLocalRead` (`1` or `2`): double-buffered `valu_b` LDS reads when `InterleaveWmmaWaits=True`.
  - `LdsBuffering` (`Single` or `Double`): ping-pong decoded-B LDS pipeline overlapping next-tile weight decode inside `after_wmma_pair`. Unlocked uniformly across all backward quants for `macro_tile1 in {32, 64, 128}`, `DepthU in {32, 64}`, and `num_threads >= 128` (requires `PrefetchGlobalRead=2`, `PrefetchLocalRead=1`, `PrefetchActivation=True`).
  - `PrefetchActivation` (`bool`): precompute A row bases and overlap A loads behind weight reads/decode.
  - `InterleaveWmmaWaits` (`bool`): fine-grained per-`m_tile` `vmcnt`/`lgkmcnt` waits.
  - `PrefetchNextPackedWeight` (`bool`): overlap next-iteration packed weight reads behind WMMA (`DepthU in {32, 64}` across all backward quants).
  - `PackedLoadGrouping` (`PerLane` or `LanePair`): `Q4_K`, `Q5_K`, `Q6_K` (`n_tiles >= 4`) nibble-pair load sharing via `v_mov_b32_dpp row_shr:2`.
- Quant Decode (`Decode`):
  - `Q2_K`, `Q4_K`: optional `DecodeDependencyWidth` (`1` or `4`, batching 4 elements through `valu_b` to hide FMA latency).
  - `Q3_K`: `PayloadExtraction` (`Packed` | `Scalar`) and `Pairing` (`Partial` | `Full`, VOPD dual-issue when `decoder.rows <= 2`).
  - `Q5_K`: `PayloadExtraction` (`Packed` | `Scalar`), `BitfieldShiftPlacement` (`Inline` | `Hoisted`), `MetadataLoad` (`Scalar` | `Vector` 128-bit metadata load).
  - `Q6_K`, `Q8_0`: `PayloadExtraction` (`Packed` | `PackedVopd` | `Scalar`).
- Store (`Store`):
  - `Priority`: `Normal` or `Raised` (`s_setprio 1` during BF16 stores).

### Grouped and Batched wrappers around Backward

- `GroupedBackward`:
  - `Ownership`: `Serial`, `RouteSplit(RouteSplitFactor)`, or `DeviceRowTasks(RowTaskRows)` (uses `GROUPED_BWD_ROW_TASK_ABI`, eliminates per-workgroup row loops when `row_task_rows <= macro_tile0`), paired with `EmptyTilePolicy` (`Suppress` | `Execute`).
  - `RowTail`: `Masked` or `SecondaryTile(ThresholdRows, TileRows)` (for serial `mapping=1` routes).
- `GroupedBackwardPair`:
  - `Projection`: `DualLds`, `CodebookStorage` (`Lds` | `Global` for `IQ2_S`), `SplitFullTiles` (unmasked fast path for complete `macro_tile0` tiles + masked tail), `PointerMode` (`Swapped` | `Direct`), `ReadConcurrency` (`Serial` | `OverlapSecond` | `Concurrent`), `PipelineK`.
  - `Ownership`: `Serial`, `PackedSplit(RouteSplitFactor)`, or `DeviceRowTasks(RowTaskRows)` (uses `GROUPED_PAIR_BWD_ROW_TASK_ABI`, compatible with `SplitFullTiles`).
- `BatchedBackward` (`Q8_0`, `1 <= groups <= 65535`):
  - `Addressing.WorkGroupOrder`: `MMajor` | `NMajor`.
  - `Epilogue.StoreSchedule`: `ElementSerial` | `ClausePairs` (batched 2-row BF16 RNE + `s_clause` stores).
  - Measured 2500 MHz result: unlocking `Double` + conflict-free `Swizzled(8)` + `PackedVopd` + `ClausePairs` at `MT128/NT128/DepthU32` improved `batched_bwd Q8_0 (g8, 8192x1024x4096)` by +2.93% (`20.23 -> 19.66 ms`, `27.17 -> 27.97 TFLOPS`) over the prior `DepthU64 Single Padded(8) ElementSerial` catalog entry, and was promoted to `mmq_batched_bwd_q8_0_catalog.json`.

### Forward families (`OrdinaryForward`, `GroupedForward`, `GroupedForwardPair`, `BatchedForward`)

MMQ forward is retained cleanly for existing deployments while new optimization work shifts to prepacked MMB:
- `OrdinaryForward`: `Geometry` (`WorkGroup`, `MatrixInstruction`, `DepthU`), `Ownership` (`MIWaveGroup`, `MIWaveTile`), `GlobalMemory` (`WeightStaging`, `ActivationStaging`, `GlobalReadCachePolicy`, plus mechanism-active `PayloadGlobalReadVectorWidth` / `MetadataLoadVectorWidth` / `PrefetchGlobalRead` on applicable mechanisms), `Lds` (`Layout`, `AddressHoist`, `PayloadLdsWriteVectorWidth`, `MetadataLdsWriteVectorWidth` where active), `Decode` (`MetadataConversion`, `DecodeProducerCount=2` on Q4/Q5 decoded LDS), `Epilogue` (`TilesAhead`, `DependencyWidth`, `Priority`, `Scope`), and `InstructionPolicy.DependencyDelayMode` (Q6_K).
- `GroupedForward`: `Geometry` (including `TailMacroTileM` for multi-way row-tile dispatch), `Lowering` (`WeightStaging`, `ActivationStaging`), `Decode`, `Epilogue`.
- `GroupedForwardPair` (`IQ2_S`, `IQ2_XXS`, `Q3_K`): `Geometry` (`MacroTile` `[64, 64]` or `[80, 64]` for `IQ2_XXS`), `Lowering.RouteOwnership` (`SerialRoutes` or `DeviceRowTasks(RowTaskRows)`, unlocked for all three paired quants including `IQ2_XXS`).
- `BatchedForward` (`Q8_0`, `1 <= groups <= 65535`): `Geometry` (`DepthU=32`, `MacroTile=[64, 64]`), `Lowering` (`WeightStaging=Q8SmallMTiledLds`, `LdsAddressHoist=CompactDepth32WeightRows`).

## Notable non-tuning-knob optimizations

These optimizations are built unconditionally into GGTensile's physical plans and lowerers. All performance gains below were measured against pre-optimization code objects at a pinned 2500 MHz `gfx1151` GPU clock:

### Backward & shared optimizations

- Register-only 4-lane DPP quad-transpose BF16 epilogue (`bf16_tile_primitives.py:emit_quad_transpose_bf16_epilogue`):
  - For every backward kernel with `n_tiles % 4 == 0` (all Ordinary, Batched, Grouped, and GroupedPair backward kernels except `Q6_K` `n_tiles == 2`), packs 4 consecutive `n_tiles` per half-wave via 4-wide batched RNE + `v_perm_b32` + `quad_perm:[1,0,3,2]` + `quad_perm:[2,3,0,1]` into 8 consecutive BF16 bytes per lane (`global_store_b64` / `buffer_store_b64`), issuing 4x fewer stores as full 128B cache-line writes with zero LDS, zero barriers, and zero extra VGPRs/SGPRs (reusing dead epilogue `valu_b` and SGPRs `loop_counter`, `scalar_temporary + 1`, `s4`).
  - For `n_quads == 1`, issuing each row's `b64` store immediately (rather than buffering 2 rows to emit `s_clause 1`) overlaps DPP transpose VALU with VMEM stores. Delaying across 2 rows regressed epilogue-heavy `dense_bwd Q5_K` by ~3.4% and `grouped_bwd Q2_K` by ~2.1% at 2500 MHz and was rejected.
- Multi-stage SGPR lifetimes + hardware-OOB MUBUF SRDs (`grouped_mmq_bwd_physical.py`, `grouped_mmq_bwd_lowering.py`, `grouped_mmq_bwd_pair_lowering.py`, `kernel_writer_assembly.py`):
  - Replaced flat `RegisterLifetime(0, 3)` in `allocate_grouped_backward_scalars` with 4 explicit stages (`prologue`, `rebase`, `rebase_only`, `compute`, `full`), shrinking single grouped SGPRs from `35 -> 28` (`38 -> 30` with codebook) and paired grouped SGPRs from `41 -> 38/40` while fitting 2-3 4-SGPR raw MUBUF SRDs (`SRD_UPPER_VALUE_GFX11 = 0x31016000`, `UFMT_32_FLOAT | RESOURCE_LEVEL | OOB_SELECT=3`).
  - `GroupedBackwardTileAccess` uses `buffer_load_b128` for bounded A loads and `buffer_store_b64` / `buffer_store_d16_hi_b16` for bounded C stores, eliminating 44-88 ops/K-iter of software zero-fill + `s_and_saveexec_b32` masks and all epilogue row masks across both `PrefetchActivation=True` and `PrefetchActivation=False` (and swapping `grad_output_srd <-> second_grad_output_srd` in `Swapped` paired mode).
- Scaled 3-magnitude BF16 palette for `IQ2_XXS` and global-codebook `IQ2_S` backward (`codebooks.py`, `mmq_bwd_codecs_iq.py`):
  - Parses authoritative `iq2xxs_perm_grid` (4 KiB) and `iq2s_perm_grid` (16 KiB) from `csrc/mmb/mmb_perm_grids.cuh`. Each row builds a 2-dword BF16 magnitude palette `{bf16(43*|db|), {bf16(25*|db|), bf16(8*|db|)}}` (absorbing negative `db` via 3-op `abs(db)` + sign-bit XOR so `v_bfi_b32(0x80008000, sign_mask, mag)` is bit-exact for all `db` signs) and decodes 4 BF16 values per `v_perm_b32 + v_bfi_b32` without integer-to-FP32 multiply chains.
  - Applied to all `IQ2_XXS` backward (4 KiB perm grid fits in LDS without changing WGP occupancy) and global-codebook `IQ2_S` (`grouped_pair_bwd IQ2_S`, 0 LDS cost). LDS-codebook `IQ2_S` (`grouped_bwd IQ2_S`) deliberately keeps the 8 KiB `iq2s_grid` + 4-wide VOPD decode because doubling its LDS grid to 16 KiB (`18 -> 26 KiB` total) would drop WGP occupancy from 6 to 4 WGs/WGP.
- Uniform 4-wide batched RNE + VOPD decode & loop-invariant shift hoisting across backward K-quants & `Q8_0` (`mmq_bwd_codecs_k.py`, `mmq_bwd_codecs_iq.py`, `mmq_bwd_lowering_quant.py`):
  - Hoisted loop-invariant `Q3_K`/`Q6_K` `quant_shift` and `low_bitfield_shift` out of the K-loop (eliminating duplicate `emit_lane_offset()` per K-iter in `Q3_K`).
  - Upgraded `Q3_K` (`Packed`/`Full`), `Q5_K` (`Packed`), `Q6_K` (`Packed`/`PackedVopd`), and `Q8_0` (`Packed`/`PackedVopd`) to 4-wide batched RNE + bank-safe VOPD (`pick_bank_safe_vgpr`) reusing dead `valu_b[0..7]` inside `decode_chunk` (0 extra VGPRs), and upgraded LDS-codebook `IQ2_S` sign-apply to 4-wide `_emit_iq2_apply_signs_batch`.
  - Unified non-pipelined `Swizzled(4)` LDS read address derivation onto `3x v_xor_b32 8/16/24` (`bf16_tile_primitives.py`, -6 VALU/k-tile).
  - Measured 2500 MHz A/B wins (interleaved against pre-refactor `.hsaco`s): `dense_bwd Q6_K` +18.1% (`11.811 -> 10.004 ms`, `22.05 -> 26.03 TFLOPS`), `grouped_pair_bwd Q3_K` +11.6% (`13.922 -> 12.478 ms`, `19.74 -> 22.03 TFLOPS`), `batched_bwd Q8_0` +11.4% (`19.464 -> 17.478 ms`, `28.24 -> 31.45 TFLOPS`), `dense_bwd Q3_K` +9.2% (`10.533 -> 9.642 ms`, `26.10 -> 28.51 TFLOPS`), `grouped_pair_bwd IQ2_XXS` +7.2% (`76.595 -> 71.443 ms`, `21.53 -> 23.09 TFLOPS`), `grouped_bwd Q5_K` +4.3% (`7.288 -> 6.986 ms`), `dense_bwd Q8_0` +4.1% (`16.704 -> 16.046 ms`, `32.91 -> 34.26 TFLOPS`), `grouped_bwd IQ2_S` +2.4% (`7.007 -> 6.846 ms`, `19.61 -> 20.08 TFLOPS`), `grouped_bwd Q4_K` +2.2% (`7.543 -> 7.384 ms`), `grouped_pair_bwd IQ2_S` +2.1% (`14.064 -> 13.774 ms`), `grouped_bwd Q2_K` +1.4%, `dense_bwd Q5_K` +0.8%.
- Conflict-free backward LDS swizzle (`(element >> 1)` + `n_tile` fold) (`mmq_bwd_physical.py`, `bf16_tile_primitives.py`):
  - At `DepthU=32` (`row_stride = 64 B = 16 banks`), the naive `residue = element & (residues - 1)` shares bit 0 with `16 * element (mod 32)`, causing 2-way `ds_load_b128` / `ds_load_b64` read conflicts (using only half the 32 LDS banks), while consecutive `n_tile` lanes (`1024 B` apart = `0 mod 128 B`) cause up to 16-way `ds_store_b16_d16_hi` write conflicts.
  - Shifting the row swizzle index by 1 (`residue = (element >> 1) % residues`, 1-instruction `v_bfe_u32` replacing `v_and_b32`) eliminates 100% of LDS read bank conflicts (`2-way -> 1-way`) for `Swizzled(8)` and `Swizzled(4)` at zero instruction or VGPR cost.
  - Replacing the `+32/-32` offset hack on `logical_k % 32` with `lds_address[residue ^ (residues // 2)]` also enables folding `n_tile & min(n_tiles - 1, 3)` into the prologue write bases, cutting write bank conflicts 4x (`16-way -> 4-way` at `N=128`. Zero extra read instructions for `Swizzled(4)`, simple address swap + 2-op `^ 32` toggle for `Swizzled(8)`).
  - 2500 MHz wins: `grouped_pair_bwd IQ2_XXS` +2.42% (`78.10 -> 76.25 ms`), `dense_bwd Q5_K` +1.50%, `dense_bwd Q4_K` +1.24%, and `batched_bwd Q8_0` +2.93% when paired with `LdsBuffering.Double`.
- `OrdinaryBackward` M-strip MALL launch ordering (`launch.py`, `mmq_bwd_lowering.py`):
  - Always launch `OrdinaryBackward` as `grid = (wgm, k_tiles, m_tiles // wgm)`. Even when `wgm == 1`, keeping `(1, k_tiles, m_tiles)` sweeps `k_tiles` fastest per `m_tile`, holding each `m_tile` slice of `grad_output` (~2 MiB) resident in the 32 MiB MALL across all `k_tiles`. Launching `(m_tiles, k_tiles, 1)` thrashes `grad_output` across MALL on every `k_tile` and causes a ~4x slowdown (`25.9 -> 6.3 TFLOPS` on `Q3_K`, `31.3 -> 10.1 TFLOPS` on `Q8_0`).
- Unified 4-wide VOPD decode for `IQ2_S` backward + guaranteed VOPD bank safety (`mmq_bwd_codecs_iq.py`, `mmq_bwd_physical.py`):
  - Replaced the serial 1-by-1 decode loop on LDS-codebook `IQ2_S` backward with the 4-wide `v_dual_mul_f32` decode (`+2` temp VGPRs staying inside the same 24-VGPR occupancy bucket) and selected `scale_copy` dynamically so `scale_copy % 4 != scale % 4` for every `row` in both `IQ2_S` and `IQ2_XXS`.
  - 2500 MHz win: `grouped_bwd IQ2_S` +5.30% (`7.40 -> 7.03 ms`, `18.57 -> 19.55 TFLOPS`).
- Single-instruction packed bytewise negation for `IQ2_S` / `IQ2_XXS` (`mmq_bwd_codecs_iq.py`, `grouped_mmq_fwd_pair_lowering_common.py`):
  - Every entry in `iq2s_grid` and `iq2xxs_grid` has byte values `>= 8` (never zero), so `v_sub_nc_u32 dst, 0x01010100, src` is bit-identical to `v_not_b32 + v_add_nc_u32 0x01010101` (every nonzero byte borrows 1 into the next byte), saving 1 VALU per dword across both forward and backward.
- Backward pipeline & prologue tightening (`kernel_writer_assembly.py`, `mmq_bwd_lowering.py`, `mmq_bwd_codecs_k.py`, `grouped_route.py`, `grouped_mmq_bwd_pair_lowering.py`):
  - VOPD `emit_zero_vgpr_pairs` (`32x v_dual_mov_b32`) replacing serial accumulator zeroing and retiring the custom `PendingZeroPairableOp` rewriter.
  - Hoisting the loop-exit branch above trailing `s_waitcnt lgkmcnt(0) + s_barrier` in `_emit_packed_weight_pipeline` and `_emit_dual_lds_k_pipeline` (removing an unnecessary final-K barrier before epilogue stores).
  - Skipping redundant `vmcnt` waits at `k_tile < 32` in `Double`/`Packed` pipelines where activation loads were already drained at loop entry.
  - Coalescing kernarg `s_waitcnt lgkmcnt(0)` into a single wait, removing dead `bytes_per_expert.hi` multiply, deleting dead `Q4_K` `_emit_q45_nibble_shift` (2 VALU/K-block saved. +1.55% interleaved on `grouped_bwd Q4_K`), hoisting `Q3_K` offset derivation out of the `decoder_rows` loop, and removing duplicate `IQ2_S` address adds.
- Non-power-of-two exact scaling & 64-bit pointer rebasing (`kernel_writer_assembly.py`, `batched_mmq_*_lowering.py`):
  - `emit_scale_u32` / `emit_scale_sgpr_u32` emit `lshl` for powers of two and `mul_lo` otherwise (zero overhead on power-of-two shapes, correct on arbitrary shapes).
  - Full 64-bit `s_mul_i32` / `s_mul_hi_u32` / `s_addc_u32` rebasing for expert and batched group strides.

### Forward optimizations

- Paired & single K128 forward (`IQ2_S`, `IQ2_XXS`, `Q3_K`):
  - Vectorized `IQ2_S` packed reads (`16x global_load_ushort` -> `2x global_load_b128` in single, `8x ushort` -> `2x b64` in pair).
  - Unified single `grouped_fwd IQ2_S` onto the K128 half-LDS layout (`30,720 -> 19,456 B` LDS, raising WGP occupancy from 4 -> 6 WGs/WGP at zero extra barriers) sharing `emit_iq2_s_weight_half_decode` with paired `IQ2_S`.
  - Fixed paired `IQ2_S` `part` clobber and per-group shift recomputation (shifting `qh`/`scales` once by `16 * part`, hoisting payload/scale LDS lane bases, precomputing all 8 codebook offsets for a single `s_clause 7` burst).
  - Paired `IQ2_XXS`: batched all 8 codebook `global_load_b64` under `s_clause 7`, hoisted `0.125 * d` and payload/scale LDS lane bases, eliminated repeated J80 activation address recomputation, replaced `2x ds_write_b32` with `1x ds_write2_b32`, and unified compute onto `GroupedK128Mechanics.emit_compute_projection(..., groups_per_scale=2)`.
  - Paired `Q3_K`: cached `hmask` + `metadata` across both K128 halves in `v148..v163` (`164` VGPRs, same 168-VGPR bucket), added `s_clause 2`, and replaced the depth-first serial decode chain with shared 4-wide ready-frontier payload & scale decode (`mmq_fwd_lowering_common.py`).
  - Shared batched BF16 RNE (`emit_bf16_rne_batch`) and single-multiply row-stride increment in `emit_store_projection`, prologue-hoisted `zero_accumulator` via `emit_zero_vgpr_pairs`, and stripped dead `RowLoop`/clamping/rewind on `DeviceRowTasks` when `row_task_rows <= macro_tile[0]` plus 2 dead high-word multiplies in `grouped_route.py`.
  - Measured 2500 MHz A/B wins (latest composable-primitive refactor vs pre-refactor `.hsaco`s): `grouped_pair_fwd Q3_K` +11.0% (`13.781 -> 12.419 ms`, `19.95 -> 22.13 TFLOPS`), `grouped_pair_fwd IQ2_S` +7.8% (`15.038 -> 13.944 ms`, `18.28 -> 19.71 TFLOPS`), `grouped_pair_fwd IQ2_XXS` +2.2% (`78.470 -> 76.800 ms`, `21.02 -> 21.47 TFLOPS`, on top of the earlier +7.02% win), `grouped_fwd IQ2_S` +1.7% (`7.879 -> 7.748 ms`, on top of earlier +3.70%).
- `Q4_K` / `Q5_K` / `Q2_K` / `Q3_K` forward:
  - Eliminated the wasted 512 B `activation_base` LDS gap (`activation_base = 0` in `DecodedLdsLayout`, saving 1 KiB LDS granule).
  - Vectorized `Q4_K`/`Q5_K`/`Q2_K` full-tile activation staging from `global_load_b32` + `ds_write2st64_b32` to `global_load_b128` + `ds_write_b128` (+ `b64`/`b32` tail where needed).
  - Hoisted `metadata_lds_address` out of the K-loop (using `decode_scratch` for staging addresses) and added `s_clause` global payload load bursts in `mmq_fwd_lowering_decoded_stage.py` (`grouped_fwd Q4_K` +0.8%, `grouped_fwd Q5_K` +0.7%, `dense_fwd Q4_K` +0.5% at 2500 MHz).
  - Placed `Q3_K` full-weight raw prefetch quads in the unused tail (`v200..v215`) of the 216-VGPR hardware granule (0 occupancy cost) to hoist next-block `s_clause 3` weight loads ahead of half-1's 64 WMMAs, plus batched RNE store (`dense_fwd Q3_K` +0.4% at 2500 MHz).
- `Q8_0` ordinary & batched forward:
  - Fixed premature `vmcnt(0)` on `w1` to exact `(w_group_loads + 3 * groups_per_lane, 3 * groups_per_lane)`.
  - Eliminated duplicate odd-`m_index` `s_waitcnt lgkmcnt(...)`, hoisted loop-invariant weight/scale addresses into prologue, switched BF16 stores to `offset:{4*element}` + batched RNE, paired `m_index` WMMA accumulation in `SignedInt8TiledLdsMechanics.emit_group` to shrink `c` from `64/32 -> 16` VGPRs (`240 -> 192` VGPRs on M128, `144 -> 128` on M64), and unified small-M/batched lowering onto `SignedInt8TiledLdsMechanics`.

### Shared primitives ready for future MMB GGTensile

- MUBUF SRD setup & transfer helpers (`SRD_UPPER_VALUE_GFX11 = 0x31016000`, `emit_srd_setup`, `emit_buffer_load`, `emit_buffer_store` in `kernel_writer_assembly.py`): already proven in production across all single and paired grouped backward kernels for zero-branch hardware OOB clamping.
- BF16 tile & epilogue primitives (`bf16_tile_primitives.py`): `Bf16LdsTile` (swizzled/padded/linear write/read/swap), `emit_interleaved_bf16_wmma_pair`, and register-only 4-lane DPP `emit_quad_transpose_bf16_epilogue` (`b64`).
- VOPD 4-bank register allocation & selection (`bank_mod4` in `DeterministicRegisterPlan`, `pick_bank_safe_vgpr` in `kernel_writer_assembly.py`): guarantees legal dual-issue register pairing when laying out fused MMB decode/FMA sequences.
- Unified `grouped_route.py` (`GroupedRouteEmitter`, `GroupedPairRouteEmitter`, `DeviceRowTasks` prologues) and `codebooks.py` perm-grid `.rodata` builders (`csrc/mmb/mmb_perm_grids.cuh`).

## Future MMB GGTensile knobs and non-obvious tunings to explore

When MMB (prepacked BF16-WMMA) kernels are added to GGTensile, the highest-value knobs and non-obvious tuning experiments - informed by both HIP MMB experiments and this refactor - are:
- Multi-stage LDS ring buffering (`STAGES=3` vs `Double`/`Single`): `STAGES=2` (`Double`) overlaps 1 tile of weight decode with WMMA, while `STAGES=3` can keep a global-load stage, a decode-to-LDS stage, and a WMMA-read stage simultaneously in flight at the cost of 1.5x LDS (sensitive to the 128 KiB WGP LDS pool and 4/6/8 WG-per-WGP occupancy cliffs).
- `CrossKTilePingPong` (`PrefetchLocalRead=2`) composed with `Double`/`Triple` LDS: `mmq_bwd_lowering.py` currently requires `PrefetchLocalRead=1` when `LdsBuffering=Double`, leaving `valu_b` single-buffered during `after_pair` decode overlap. `emit_interleaved_bf16_wmma_pair` already supports composing `after_pair` with `PrefetchLocalRead=2`. Benchmarking this composition on MMB (where extra `16` VGPRs may still stay inside the same 24-VGPR granule) is a high-leverage test.
- 2x2 DPP packed `ds_store_b32` vs `ds_store_b16_d16_hi` during BF16 weight decode: Packing two adjacent K elements across lane pairs (or within one lane) to halve LDS store instruction count and cut 16-bit write bank conflicts, traded against the extra DPP/perm VALU instructions and swizzle interaction.
- MUBUF cache policy sweeps (`glc` / `slc` / `dlc`) for streaming operands: On shapes where `CONTRACTED > WRITTEN` (high-K weight streaming or write-once epilogue stores), nontemporal/L2-bypass flags on weight loads or epilogue `buffer_store_b64` can prevent evicting hot activation or route tiles from the 32 MiB MALL. Needs workload-specific 2500 MHz sweeps (non-obvious: bypassing L2 hurts when multiple workgroups share the same weight tile under WGM).
- `DeviceRowTasks` + `SplitFullTiles` on single grouped forward/MMB & adaptive `RowTaskRows`: Extending `DeviceRowTasks` (already wired on paired forward/backward and single backward) to single grouped MMB, and tuning `RowTaskRows` (`64` vs `128`) jointly with `WorkGroupMapping` on skewed Zipf/MoE expert priors to eliminate straggler tails without inflating host/device task overhead.
- Paired dual weight-LDS ping-pong & free-granule VMEM-in-WMMA prefetch: Overlapping projection-2 weight decode with projection-1 WMMA inside a single barrier cycle on paired MMB kernels, and packing prefetched raw weight/activation loads into unused VGPRs within the current 24-VGPR allocation granule (`vgpr_count % 24` slack) to hide global memory latency at zero occupancy cost.
- Pure-BF16 weight decode (`v_perm_b32 + v_bfi_b32` bit-level LUT/exponent synthesis): Unscaled pure-BF16 decode (directly constructing BF16 without `int -> f32 -> bf16` round-trips, factoring the shared scale out after each `K=16` WMMA dot) for MMB forward, alongside the proven scaled 3-magnitude BF16 palette for IQ2 backward.
- Conflict-free LDS swizzle generalized to prepacked layouts: Generalizing the `(element >> 1)` + tile-index fold (`Bf16LdsTile`) to arbitrary MMB prepacked tile widths and `DepthU=32/64` stages.

## Closed directions on `gfx1151`

Do not reopen these without a changed hardware or algorithmic premise:
- `DirectToLds` (`buffer_load_* lds`): `gfx1151` (RDNA 3.5) has no asynchronous global-to-LDS bypass advantage for these quantized/BF16 tiles and imposes restrictive alignment/write constraints. Standard register-staged `global_load_b128` / `buffer_load_b128` + `ds_write_b128` is preferred.
- `StinkyTofu` / CDNA MFMA scheduling idioms: `gfx1151` is wave32 WMMA V1, not CDNA MFMA.
- `WGMXCC` (XCD chiplet swizzling): `gfx1151` is a single-die APU (1 XCD), not a multi-XCD MI300-class GPU.
- VGPR 4-bank staggering for single-issue `v_wmma`: Per the RDNA 3.5 ISA, each of the 4 VGPR bank caches has 3 dedicated read ports (`SRC0`, `SRC1`, `SRC2`), so single-issue `v_wmma` incurs zero VGPR bank conflicts even when `A % 4 == B % 4 == C % 4 == 0`. Reserve `bank_mod4` strictly for VOPD dual-issue (`v_dual_* :: v_dual_*`) operand legality.
- Unscaled pure-BF16 `v_perm_b32 + v_bfi_b32` LUT synthesis in MMQ/MMB backward: Backward reduces along `N` (weight rows), where each of the 16 elements in a WMMA dot has a distinct per-row `d * scale` that must be multiplied before WMMA - so unscaled LUT synthesis applies only to MMB forward (reduction along `K` within a shared scale block). By contrast, scaled 3-magnitude BF16 palette decoding (`v_perm_b32 + v_bfi_b32` with per-row `db` baked into 3 palette magnitudes and exact `abs(db)` sign folding) IS valid and proven faster in backward for `IQ2_XXS` (+7.2%) and global-codebook `IQ2_S` (+2.1%).
- `Q6_K` ordinary forward `GlobalReadCachePolicy` (`InvalidateL0` vs `Default`): Measured neutral at 2500 MHz (`8.2045 ms` vs `8.2002 ms`, `1.0005x`).
- Exhaustive legacy MMQ forward sweeps: Prepacked MMB supersedes MMQ forward. Focus new tuning surface on MMB GGTensile and shared infrastructure.
