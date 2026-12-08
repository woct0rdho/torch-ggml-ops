# HIP Grouped MMQ Backward IQ2_S Experiment

## Scope

This record covers the routed single-projection IQ2_S down input-gradient kernel for Qwen.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`: DPM pinned with `gpu_clock.sh fixed 2500` and EC performance mode, restored to `dynamic` after the run. The achieved level is read from `pp_dpm_sclk` per case and was `2450-2500 MHz`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | --- | --- | --- | --- |
| 1 | `(16384,2048,512)` | 10.80 | 1.083x | `grouped_bwd_row_task_iq2_s_n2048_k512_mt128_nt64_s2_abar` |
| 4 | `(65536,2048,512)` | 16.77 | 1.063x | `grouped_bwd_row_task_iq2_s_n2048_k512_mt128_nt64_s2_abar` |
| 16 | `(262144,2048,512)` | 20.74 | 1.117x | `grouped_bwd_row_task_iq2_s_n2048_k512_mt256_nt64_s2` |

The single-down IQ2_S body is ahead of predecoded BF16 AITER at all three shapes. The residual is grid lookup and sign reconstruction in the packed decode.

The table was refreshed at the pin in this pass, because the previous revision was measured before the clock state was verified. It read `12.34` TF / `1.145x`, `18.19` TF / `1.116x`, `22.24` TF / `1.080x` for the three rows. The control is AITER's current tuned entry, so part of the movement in the ratio column is the control's table rather than this kernel.

## Kernel implementation

The retained IQ2_S single-projection bodies use an M128/N64 tile, a 32-wide contraction stage, two LDS buffers and one plain barrier per stage: four waves own 32 rows each, every thread decodes one 16-value grid segment per stage, and the accumulator budget is half the previous M128/N128 body. Activation rows are clamped so no load is predicated, and waves whose first row is past the task end skip their activation loads, matrix work and stores.

## Optimization log

### Staged row-task redesign

PC sampling of the first-generation row-task body attributed most stalls to ALU dependencies, barrier waits and memory waits, with only about four resident waves per SIMD. The staged redesign keeps the same grid decode and changes the skeleton: an M128/N64 tile with a 32-wide contraction stage, two LDS buffers, one plain barrier per stage, and clamped activation rows. The smaller column tile halves the accumulator budget and roughly doubles the resident wave count. The extra column blocks only add L2-resident activation traffic. Two buffers measure better than three for this decoder, so the deployed body keeps two.

Waves whose first row is already past the task end skip their activation loads, matrix work and stores while still taking part in the shared decode. For this decoder that is worth `19%` at B1, `9%` at B4 and `7%` at B16, so the deployed body keeps the suppression. The same switch costs `3-5%` on the Q4_K and Q5_K decoders, which therefore keep it off.

The deployed body is `155` VGPR / `26` SGPR / `4` KB LDS per stage. Its bench result is `11.21/17.49/21.05` TFLOPS at B1/B4/B16 against `8.54/13.02/16.28` for the previous selection.

### Generic-to-tiled redesign

The original eight-wave N16/K16 body was spill-free but ownership-limited. Representative task timing improved the original serial B16 point from `38.992 ms` to `32.806 ms`.

N-major ordering nearly doubled B16 latency. A fixed 1,024-program traversal was slower and spilled Q5 kernels. Runtime full/tail branches created private segments and spills. Split full/tail lists regressed nonuniform routes due to the second launch.

### Decode, swizzle, and ownership kernels

Width-8 IQ2_S decode duplicated scale work and loader groups. M256/N64 doubled N workgroups and regressed B4/B16. The pair/down swizzle comparison showed opposite timing preferences, so the down layout remains independent. Inactive-M suppression was tested for the IQ2_S row-task body but produced mixed route movement and two regressions. It was rejected.

A learned B1 ownership screen compared the row-task body with the serial body for the exact B1 single-down geometry. Other route sizes retain their measured ownership bodies. No broad new J geometry passed the coefficient-only campaign.

### Bottleneck attribution

The residual is repeated grid lookup, sign reconstruction, shared scale extraction, `d` application, and packed LDS staging for each output tile. A decoded BF16 AITER baseline has already paid that representation cost outside timing. The kernel-level profiler and resource controls found no broad LDS-bank or spill issue that would justify another generic scheduling sweep.

### A-fragment hoist

PC sampling of the deployed body attributed `52-55 %` of wave stalls to the stage barrier, with `s_barrier` the single most sampled instruction, while VALU ran at a few percent of peak issue. The gradient fragments are private to the wave, so their global loads do not have to follow the barrier: issuing the first projection's fragment load before `s_barrier` lets the barrier wait cover the L2 latency the multiply would otherwise stall behind. Nothing else moves, and the hoisted arm is bit-identical to its parent (`max|base-candidate| 0.0`).

Paired in one process, both orders, rotating route banks, both arms pinned by symbol:

| Route | hoisted against its parent |
| --- | ---: |
| B1 | +7.8 % / +8.4 % |
| B4 | +6.4 % / +6.7 % |
| B16 | +0.9 % / +0.7 % |

### Shared backward arithmetic kernels

The grouped backward campaign tested reduced-precision accumulation as a separate kernel mechanism. Direct BF16-C reached `0.86089` NRMSE at 513 rows and was rejected for accuracy. Full-N FP32 K32/K64 slabs reached 256 VGPRs with 647/2,069 spills and 1,568/5,248 private bytes and were rejected before timing. Pair-serial slabs reached `0.01343/0.00959` NRMSE and were 35.0%/82.9% slower. Row-normalized FP16-C reached `0.00723-0.00727` NRMSE. Even without its scale scan it was 33.3% slower.

### Wide task tile

The task descriptor height sets how often the packed weights are decoded: a task decodes its own copy of the weight rows it needs, so the decode per output row is one weight matrix per descriptor, and a 256-row descriptor halves it. The wide body keeps the per-wave tile, the four-column tile count and therefore the accumulator budget of the deployed shape - eight waves of `M_TILES = 2` give the 256 rows - so the only costs are twice the shared memory per stage at the same stage count and more waves arriving at each barrier. Measured at the largest route, where a 256-row descriptor is well filled, paired in one process with both arms pinned by symbol:

| Variant | against the four-wave body at B16 |
| --- | ---: |
| K32 twin | `+2.7 % / +2.6 %` (official `21.18` to `22.24` TFLOPS) |

At the smaller routes the same body loses to the four-wave one (`-19 % / -6 %` for Q5_K's K32 twin at B1/B4, `-13 % / -6 %` for IQ2_S, `-30 % / -25 %` for Q4_K, `-7 %` for the IQ2_XXS pair at B16), because a 58-row expert cannot fill a 256-row descriptor and the wider workgroup pays more drift per barrier than it saves. The deployment therefore takes a `rows_at_least` rule per family instead of replacing the body outright, and Q4_K and the IQ2_XXS pair keep the four-wave body everywhere.

## Qwen4-35B-A3B keys

Qwen4-35B-A3B asks this exact input-gradient key at `(16384,2048,512)`, `(65536,2048,512)` and `(262144,2048,512)` under its own `qwen4-35b-learned` law. The body and the three records are shared - the shapes and the row counts are identical to the Qwen3.6-35B-A3B key, and only the route distribution differs - and the reuse was measured on the deployed bodies in one session under both laws:

| Batch | `qwen-learned` | `qwen4-35b-learned` | gap |
| ---: | --- | --- | ---: |
| 1 | `11.00` TF / `3.124 ms` | `11.74` TF / `2.928 ms` | `-6.3 %` |
| 4 | `16.72` TF / `8.218 ms` | `16.98` TF / `8.093 ms` | `-1.5 %` |
| 16 | `20.74` TF / `26.512 ms` | `20.83` TF / `26.391 ms` | `-0.5 %` |

The law is therefore free on this key too. The checkpoint's additions are quant types - IQ2_XS on layers 0-23 and IQ3_XXS on 32-39 against this record's IQ2_S on 24-31 - and neither needs a new shape, only a decode.

## Resources

Retained IQ2_S down bodies use 90 VGPR/22 SGPR/4096 B LDS for M64/N64, 161/30/4096 for M128/N64, 238/24/8192 for the retired row-task M128/N128, and 155/26/4096 per stage for the pre-hoist row-task M128/N64.

The hoisted body allocates 200 VGPR for the same 8192 B of shared memory, which trades resident waves for hidden gradient-load latency.

The wide B16 body allocates 240 VGPR / 16384 B LDS.

## Evidence

```text
~/tmp/torch-ggml-ops/qwen4_fwd/grouped_refresh_single_v1.txt
~/tmp/torch-ggml-ops/retune/official/GroupedBackward_qwen.json
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_pair_law_qwen_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_pair_law_qwen4_v1.txt
~/tmp/torch-ggml-ops/retune/official/GroupedBackward_qwen_iq2s.json
~/tmp/torch-ggml-ops/retune/run_final.py
~/tmp/torch-ggml-ops/grouped_mmq_bwd_qwen_prior_retuned_final_9.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step4_row_tasks_mmajor.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step4_row_tasks_nmajor.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step6_iq2.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step6_iq2_n64_reuse.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step7_iq2_width8.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step7_iq2_swizzle0.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step7_iq2_swizzle4.json
```

The remaining IQ2_S down loss is packed representation and decode cost. Another broad row-task, swizzle, or width sweep is closed.
