# HIP Grouped MMQ Backward Pair IQ2_XXS Experiment

## Scope

This record covers the fused routed IQ2_XXS gate/up input-gradient kernel for DeepSeek.

Aggregate routed rows are `R=12288,49152,196608` for the DeepSeek keys and `R=16384,65536,262144` for the Qwen4-35B-A3B keys.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`: DPM pinned with `gpu_clock.sh fixed 2500` and EC performance mode, restored to `dynamic` after the run. The achieved level is read back from `pp_dpm_sclk` per case and was `2454-2500 MHz`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | --- | --- | --- | --- |
| 1 | `2 x (12288,2048,4096)` | 10.56 | 1.555x | `grouped_bwd_pair_task_iq2_xxs_n2048_k4096_mt128_nt64_s2_skip_g4_abar` |
| 4 | `2 x (49152,2048,4096)` | 21.86 | 1.603x | `grouped_bwd_pair_task_iq2_xxs_n2048_k4096_mt128_nt64_s2_skip_g4_abar` |
| 16 | `2 x (196608,2048,4096)` | 27.27 | 1.604x | `grouped_bwd_pair_task_iq2_xxs_n2048_k4096_mt128_nt64_s2_skip_g4_abar` |
| 1 (Qwen4-35B) | `2 x (16384,512,2048)` | 14.55 | 1.682x | `grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt128_nt64_s2_skip_g4_abar` |
| 4 (Qwen4-35B) | `2 x (65536,512,2048)` | 23.05 | 1.834x | `grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt128_nt64_s2_skip_g4_abar` |
| 16 (Qwen4-35B) | `2 x (262144,512,2048)` | 28.06 | 1.921x | `grouped_bwd_pair_task_iq2_xxs_n512_k2048_mt256_nt64_s2_skip_g4` |

The three DeepSeek rows were re-measured in this pass because the previous revision's clock state was not verified: at the pin they read `10.56/21.86/27.27` against the recorded `12.29/22.87/27.77`, and the ratio against the control moved with them (`1.555/1.603/1.604` against `1.472/1.629/1.856`). The largest difference is at batch 1, which is the case a DPM ramp-up window distorts most, so the pinned numbers are the ones this record keeps. The three Qwen4 rows are new and are described under `Qwen4-35B-A3B keys`.

Every shape uses a device row-task body, so one workgroup owns one tile of one expert instead of walking a whole expert's rows, and partial tasks carry suppression. All six shapes beat two predecoded BF16 AITER GMM calls, by `1.56x` to `1.92x`.

The padding, contraction-stage and wide-tile knobs were screened on this family with paired statistics and none was promoted. The table and the layout rule are in the IQ2_S pair record.

## Kernel implementation

The retained pair body consumes a device row-task bank with an N64 x M128 tile, a 32-wide contraction stage, two projection weight tiles per stage, two LDS stages and one plain barrier per stage. Four waves own 32 rows each, every thread decodes one 16-value lookup/sign/scale segment per projection and stage from one adjacent-code-word read, and activation rows are clamped so no load is predicated.

The retained pair body uses an N64 x M128 tile, a 32-wide contraction stage, two projection weight tiles per stage, two LDS stages and one plain barrier per stage. Four waves own 32 rows each, every thread decodes one 16-value lookup/sign/scale segment per projection and stage from one adjacent-code-word read, and activation rows are clamped so no load is predicated.

## Optimization log

### Swizzle fold

The decoded tile is written down its rows: a thread decodes sixteen consecutive output columns of one packed row, so its sixteen stores advance by the contraction stride while every lane starts at the same column. The plain chunk XOR (`chunk = (column / 4) ^ (row & 7)`) therefore gives the writer only the row bits the fragment reader also uses, and the counter run on the deployed Q2_0 pair body of the same shape reports `LDSBankConflict 58.75 %`. Folding the row bits one sixteen-row step above the low ones (`row ^ (row >> 4)`) adds the writer's row step without moving the reader's. The change is layout-only and the body is bit-identical to the deployed one (`max|base-candidate| 0.0` against the BF16 product for both).

Paired against the previous kernel in one process, both orders, rotating banks, and with both arms pinned by symbol:

| Route | against the previous kernel |
| --- | ---: |
| B1 | +0.1 % / +0.1 % |
| B4 | +3.4 % / +3.0 % |
| B16 | +5.6 % / +5.8 % |

The fold is not universal: it wins on the chunk-4 pair layouts and on the deep-contraction Q2_K single, and it loses on the Q4_K and Q5_K singles (`+0.1 % / +2.5 % / +2.9 %` and `+6.7 % / +6.2 % / +4.1 %` over the same protocol), whose decoders are expensive enough that the tile's bank pattern is not what limits them. Those two candidates are not deployed and their kernels are removed.

### Staged pair redesign

PC sampling of the deployed M128/N64 pair at B16 attributed `29%` of stalls to barrier waits, `26%` to ALU dependencies and `7%` to memory waits, with the barrier instruction itself the single most sampled PC. The body carried 239 VGPR / 54 SGPR, decoded the two packed rows with the generic per-value path, and predicated every activation load.

The staged redesign keeps the qualified M128/N64 geometry and the pair accumulation order and changes the skeleton: two projection tiles per stage, two LDS stages, one plain barrier per stage, one adjacent-code-word packed load per thread, projection and stage, and clamped activation rows. Reading the two 32-bit code words as one 8-byte load is timing-neutral here, so the decode keeps whichever form the compiler schedules best. Two LDS stages with M128/N64 is the best point of the M64/M128/M256 x two/three stage sweep at B1 and B4, and inactive-wave suppression takes B16 (`2-3%`). Suppression costs `5%` at B1, so the catalog enables it only for the large-route rule.

The staged bodies are `208`-`247` VGPR / `28` SGPR / `16` KB LDS and are bitwise identical to the deployed body. Their bench result is `11.09/20.14/20.52` TFLOPS at B1/B4/B16 against `10.59/15.71/17.24` for the previous selection. The wider M256 body loses `8%` at B16 for this decoder, so only the M128/N64 two-stage bodies are deployed.

### Initial exact pair body

The generic grouped backward path used narrow N16/K16 ownership and serial rows. The exact IQ2_XXS pair body moved to M64/N64/K32 ownership, cooperative width-16 decode, two weight LDS images, and pair accumulation. Swizzle4 improved all 12 historical points by roughly `20-28%` over unswizzled staging. Swizzle16 lost `24-39%` relative to swizzle4.

An early M128/N64 source form created an 8-byte private segment and was rejected before timing. A historical M192/N64 body used 32 private bytes, seven VGPR spills, and scratch instructions. Those failures do not close the later lower-state exact M128 identity, but they do close the spilling bodies.

### Unroll and inactive-M kernels

Width32 decode had mixed route movement and no legal shape-only separator, so width16 was retained. Inactive-M suppression improved every measured point by `0.58-8.44%` and reduced the complete matrix geometrically by `4.08%`. N-major ownership and broad row-task traversal were rejected.

The coefficient-only campaign promoted M128/N64 only at exact aggregate rows `R=49152` and `R=196608`. The repaired lower-state body confirmed approximately `1.1678x` at B4 and `1.1644x` at B16 against the retained parent, with every learned, hash, and mandatory kernel above `1.05x` in the final qualification.

### Balanced row-task ownership

Learned route banks carry a large `max/mean` expert row spread, so the serial pair bodies kept column tiles of small experts idle while tall experts still walked rows. The deployed body now consumes a device row-task bank built once per route by `grouped_row_task_setup`: one task per 128-row tile of each active expert, so a small expert keeps one task and a tall expert splits into many, and each workgroup runs exactly one tile. Measured against the serial M128/N64 bodies on identical prepared inputs, kernel-only gains were `1.056x/1.016x/1.230x` at B1/B4/B16, and the official protocol moved `20.52` to `25.56` TFLOPS at B16.

The task body carries inactive-wave suppression because the last task of every expert is partial. Wide-M task bodies were rejected (`m4n4` tasks reached only `0.61-0.67x` of the serial body), as were a third LDS stage and the projection-split decode. Reduction and projection splits were not pursued for this operator: the fused output is `rows x 4096` at a `2048`-wide reduction, so a global f32 partial round trip costs more than the multiply it would parallelize.

### Occupancy and stage sweep

A launch-bound and stage-count sweep over the retired staged serial pair bodies (`__launch_bounds__` second argument `2/3/4`, two, three and four LDS stages, and the inactive-wave suppression flag for the bodies that do not deploy it) changed no shape by more than measurement noise, and three or four stages lost `5-15%` on the small-route shapes through the larger LDS footprint. The two-stage, two-wave-per-SIMD geometry is retained. Evidence: `~/tmp/torch-ggml-ops/retune_pairs/run_pair_v2.py`.

### A-fragment hoist

PC sampling of the deployed body attributed `52-55 %` of wave stalls to the stage barrier, with `s_barrier` the single most sampled instruction, while VALU ran at a few percent of peak issue. The gradient fragments are private to the wave, so their global loads do not have to follow the barrier: issuing the first projection's fragment load before `s_barrier` lets the barrier wait cover the L2 latency the multiply would otherwise stall behind. Nothing else moves, and the hoisted arm is bit-identical to its parent (`max|base-candidate| 0.0`).

Paired in one process, both orders, rotating route banks, both arms pinned by symbol:

| Route | hoisted against its parent |
| --- | ---: |
| B1 | +2.8 % / +2.8 % |
| B4 | +2.8 % / +2.9 % |
| B16 | +3.3 % / +3.2 % |

The neighbouring latency variants are closed with numbers. Hoisting the second projection as well needs a third fragment set and measured neutral. Hoisting only that projection's first contraction tile splits its multiply and costs `5 %` to `15 %` on all four paired families, so the first projection remains the only hoisted load. A 512-row descriptor was rejected on arithmetic rather than measured: sixteen waves per workgroup at this register count leave one resident workgroup per compute unit, which halves the resident waves the barrier needs to hide behind.

## Qwen4-35B-A3B keys

The gate/up projections of decoder layers 0-23 are IQ2_XXS, so the pair input-gradient geometry this record did not cover is `2 x (R,512,2048)` at `R = 16384 / 65536 / 262144`, the routed rows of `qwen4-35b-learned` at physical B1/B4/B16. The `n=512, k=2048` pair input-gradient layout is what the IQ2_S and Q3_K pair records deploy, so the new geometry is this type moved onto it, and it is implemented and measured. Its three rows are in the results table above.

The work was not a rename, because this body's decoder carries the geometry as compile-time constants. `grouped_backward_pair_decoder_iq2_xxs` fixes `out_features = 2048`, `in_features = 4096` and `blocks_per_weight_row = 16`, and the tile body derives its contraction count, its activation strides and its packed row stride from those: a body built for 512 outputs over a 2048-wide contraction walked 2048 contraction stages over a 512-row weight and faulted on the first launch. The fix is two derived decoders (`..._iq2_xxs_qwen4` and `..._qwen4_g4`) that override the three constants and keep the decode, and four wrapper kinds that select them. Nothing in the tile, the stage count or the barrier structure moved.

The screened field was the task row tile and the two suppression/grouping forms that already exist for this family, on the same route bank, quantified activations and packed banks, with each arm checked against the float32 product of its dequantized weights (NRMSE `1.66e-3`, the two-projection sum):

| candidate | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| M128, `g4` + suppression | `13.74` TF | `23.35` TF | `27.16` TF |
| M128, `g4` | `13.61` | `23.08` | `26.95` |
| M256, `g4` | `12.20` | `22.69` | `27.82` |
| M128, plain | `13.32` | `21.95` | `25.37` |

The split confirms in pairs: at `R=262144` the 256-row task is `2.8 %` faster than the 128-row suppressed body (`0.972x` in both orders), and at `R=65536` the suppressed form is `0.9 %` faster than its unsuppressed twin (`0.991x` in both orders). The deployment therefore follows the same rule as the IQ2_S and Q3_K pair records - a 256-row task from `R=262144` up, the 128-row suppressed task below it - and the two screened-out candidates were removed from the catalog rather than kept as dead weight.

With the new decoders in place the old geometry was re-checked against the 256-row task as well, because the split that won here could have moved there too: it did not. The DeepSeek keys lose `10.5 %` at `R=196608` and `12.7 %` at `R=49152` to their deployed 128-row body (`1.105x` and `1.127x` in both orders), which confirms the earlier `8 %` B16 verdict on this decoder instead of overturning it, so the DeepSeek rows keep one body at all three row counts.

The three new rows read `14.55 / 23.05 / 28.06` TFLOPS at `1.682x / 1.834x / 1.921x` against the two AITER calls, and the public launch reproduces the external oracle for all three in `tests/test_public_deployment_correctness.py`.

The rows above are reproducible with the repository's own bench: the grouped workload registry now lists every family that asks a routed shape, so `bench/benchmark.py --operation GroupedBackwardPair --model-family qwen4-35b` selects both the IQ2_S and the IQ2_XXS 512x2048 keys and applies that family's law. An earlier revision attributed each shape to the family that named it first, which left `qwen4-35b` with no grouped cases at all and forced these rows onto a side harness.

## Resources

The deployed row-task pair body uses 208 VGPR / 28 SGPR / 16384 B LDS and runs one 128-row task per workgroup. The Qwen4 128-row body reads 211 VGPR / 54 SGPR and the Qwen4 256-row body 205 VGPR / 26 SGPR, both spill-free at 16384 B of LDS. The deployed staged pair bodies use 208 (B1/B4) and 247 (B16) VGPR / 28 SGPR / 16384 B LDS. The retired M128/N64 body used 239 / 54 / 8192. The deployed hoisted body allocates 216 VGPR / 16384 B LDS.

## Evidence

```text
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_pair_xxs_512_screen_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_pair_xxs_512_confirm_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_pair_xxs_512_final_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_pair_xxs_ds_refresh_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_pair_xxs_ds_m256_v1.txt
~/tmp/torch-ggml-ops/retune_pairs/official/pair_deepseek.json
~/tmp/torch-ggml-ops/retune_pairs/official/pair_deepseek_final.json
~/tmp/torch-ggml-ops/retune_pairs/sweep.py
~/tmp/torch-ggml-ops/retune_pairs/prof/pcs_results.db
~/tmp/torch-ggml-ops/grouped_mmq_bwd_deepseek_prior_retuned_final_9.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_iq2xxs_swizzle4_full.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_iq2xxs_swizzle16_focus.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_iq2xxs_width32_focus.json
~/tmp/torch-ggml-ops/grouped-bwd-finalists/deepseek_iq2xxs_m128_confirmation_25.json
~/tmp/torch-ggml-ops/grouped-bwd-production-final-correctness.json
```

The current HIP pair kernel is closed for broad J, width, and swizzle sweeps. The next material direction is lower-state IQ2_XXS decode or prepared weight reuse.
