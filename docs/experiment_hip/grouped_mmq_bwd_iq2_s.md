# HIP Grouped MMQ Backward IQ2_S Experiment

## Scope

This record covers the routed single-projection IQ2_S down input-gradient kernel for Qwen.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`: DPM pinned with `gpu_clock.sh fixed 2500` and EC performance mode, restored to `dynamic` after the run. The achieved level is read from `pp_dpm_sclk` per case and was `2450-2500 MHz`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | --- | --- | --- | --- |
| 1 | `(16384,2048,512)` | 11.66 | 1.160x | `grouped_bwd_row_task_iq2_s_n2048_k512_mt128_nt64_s2_iq2_s_abar_pad8_skip` |
| 4 | `(65536,2048,512)` | 19.03 | 1.200x | `grouped_bwd_row_task_iq2_s_n2048_k512_mt128_nt64_s2_iq2_s_abar_pad8_skip` |
| 16 | `(262144,2048,512)` | 23.39 | 1.256x | `grouped_bwd_row_task_iq2_s_n2048_k512_mt128_nt64_s2_abar_pad8` |

The single-down IQ2_S body is ahead of predecoded BF16 AITER at all three shapes. The residual is grid lookup and sign reconstruction in the packed decode. Padding the shared tile is worth `6.3 %` at `65536` rows and `16.2 %` at `262144` (`23.29` against `20.74` TF for the wide body it replaced), and it is the same tile defect the Q4_K and Q2_K records repair. B1 keeps the unpadded body, where the extra stride costs rather than saves (`+1.2 %`).

The table was refreshed at the pin in this pass, because the previous revision was measured before the clock state was verified. It read `12.34` TF / `1.145x`, `18.19` TF / `1.116x`, `22.24` TF / `1.080x` for the three rows. The control is AITER's current tuned entry, so part of the movement in the ratio column is the control's table rather than this kernel.

### LDS padding and layout grain

The four single-projection decoders disagreed on which body is fastest, and the difference turned out to be the shared tile's row stride rather than the decode. With `N_TILES = 4` the decoded tile is 64 rows of 32 bf16 values, so an unpadded row is 64 bytes: every row starts on the same bank set, and the sixteen-value fragment reader then takes the same bank in every row of a stage. The decoders that already carry an eight- or four-chunk swizzle break that pattern. The ones with a sixteen-chunk swizzle only spread four chunks and do not. The forward bodies do not have the defect at all: their decoded-weight stride is `76` ints (`2 x 32 + 2 x 32 / 8 + 4`), so the bank phase already rotates by twelve per row, which is why the `sram_pad` knob that the forward config carries is unused in the catalog.

`backward_shared_b_tile` has always taken a `PADDING` template parameter, and every grouped body passed `0`. It is now a catalog field (`lds_padding`) next to the stage depth, the contraction stage, the fragment hoist and the layout grain, and `tools/mmq_bundle_wrapper_source.py` renders the body from those fields (`GENERIC_ROW_TASK` / `GENERIC_PAIR_TASK`) instead of baking a combination into an enum member. The screens below promote on paired log-time statistics (`stats.paired`, indifference zone `0.5 %`, `z = 1.96`): an arm is promoted only when the confidence interval of its matched-sample ratio excludes the zone, and undecided pairs are topped up to the sample count their measured noise implies, so no fixed percentage gate is applied to a noisy case.

Single-projection screen at the three deployed row counts, reference = the body that record deployed before this pass, paired, `n` samples per arm:

| candidate | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| Q4_K `mt128 s2 g4 abar pad8` | `-16.6 %` | `-15.1 %` | `-15.1 %` |
| Q4_K `mt128 s2 abar pad8` | `-12.3 %` | `-11.4 %` | `-11.4 %` |
| Q4_K `mt128 s2 g4 abar pad8 ki64` | `-5.3 %` | `-3.6 %` | `-3.4 %` |
| Q4_K `mt256 s2 g4 abar pad8` | `+0.9 %` | `-11.2 %` | `-16.6 %` |
| Q5_K `mt128 s2 g4 abar pad8` | `-1.5 %` | `-2.0 %` | `-2.2 %` |
| Q5_K `mt128 s2 abar pad8` (no grain) | `+4.3 %` | `+3.1 %` | `+2.5 %` |
| Q5_K `mt128 s2 abar ki64` | `+21.1 %` | `+19.5 %` | `+31.1 %` |
| IQ2_S `mt128 s2 abar pad8` | `+1.2 %` | `-6.3 %` | `-16.2 %` |
| IQ2_S `mt128 s2 abar sw8` | `+6.2 %` | `-2.8 %` | `-11.2 %` |
| IQ2_S `mt128 s2 g4 abar` (grain only) | `+17.1 %` | `+6.4 %` | `-1.1 %` |
| Q2_K `mt128 s3 g4 abar pad8` | `-8.1 %` | `-20.0 %` | `-24.8 %` |
| Q2_K `mt128 s3 g4 abar pad8 ki64` | `+27.6 %` | `+19.1 %` | `+16.1 %` |
| Q2_K `mt256 s3 g4 ki64 pad8` | `+60.6 %` | `+28.9 %` | `+15.3 %` |
| Q2_0 `mt128 s3 sw8 g4 abar pad8` | `+21.2 %` | `+18.6 %` | `+16.7 %` |

Three rules follow, and they are what the deployment now encodes:
- a sixteen-chunk decoder (Q4_K, Q2_K, IQ2_S) wants `pad8`, worth `11-25 %` beyond batch 4 and `8-17 %` at B1.
- an eight- or four-chunk decoder (Q5_K, Q2_0) is already spread, so `pad8` alone costs `2-21 %`. The grain is what helps Q5_K (`-1.5` to `-2.2 %`), and Q2_0 is at its optimum and stays.
- the wide 256-row body interacts with padding: on Q2_K and IQ2_S it substitutes for the pad (`30.14` and `20.97` TF against `30.53` and `23.18` TF padded at M128), and on Q4_K it wins only where the aggregate rows reach `262144` (`22.32` against `21.59` TF).

`ki64` - the 64-wide contraction stage that every dense backward body deploys - is a loss on all four grouped singles (`+3.4` to `+31 %`) and on every grouped pair (`+18` to `+41 %`). The dense family runs a 32-row tile per stage there. The grouped bodies already amortise the decode over 128-256 rows, so a deeper stage doubles the shared footprint without buying decode reuse.

The pair bodies were screened with the same protocol and the same knobs (`pad8`, `pad16`, `ki64`, `mt256` + `pad8`) on IQ2_S, Q3_K, IQ2_XXS at both geometries and Q2_0: every candidate loses, from `+0.3 %` (pad8 on the IQ2_S pair, inside the indifference zone) to `+41 %` (ki64 on the IQ2_XXS pair). The chunk-four pair layout plus its grain was already conflict-free, which is why the pair family needed none of this.

### Waveform suppression, stage depth and the small-group body

Three knobs that the generic config now carries were swept on the padded bodies with the same paired protocol (indifference zone `0.5 %`, `z = 1.96`, adaptive top-up. Reference = the body this record deployed before the sweep):

| candidate | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| suppression on | `-6.6 %` | `-2.9 %` | `-3.0 %` |
| 256-row body with suppression | `+1.8 %` | `+1.3 %` | `-3.2 %` |
| 256-row body, no suppression | `+21.4 %` | `+4.7 %` | `-2.2 %` |
| 32-column tile (`nt32`) | `+2.9 %` | `+6.0 %` | `+11.1 %` |
| 128-column tile (`nt128`) | `+77 %` | `+69 %` | `+65 %` |
| four LDS stages | `+4.5 %` | `+7.6 %` | `+6.6 %` |
| two LDS buffers without the hoist | `-0.3 %` | `+1.9 %` | `-1.3 %` |
| 64-row task (two waves) | `+7.2 %` | `+14.4 %` | `+8.5 %` |
| 32-row task (one wave) | `+45 %` | `+91 %` | `+92 %` |

Suppression of the waves whose first row is past the task end is a win at every row count here (`-6.6/-2.9/-3.0 %`), which retires the concern that it costs at small batches on this family: at B1 the learned prior leaves most tasks shorter than one 32-row wave stride, so the skipped matrix work outweighs the extra predication. The 256-row body with suppression is equal at B16 and worse below it, so one four-wave body now serves every route.

Resident workgroups were also raised from two to three through the second `__launch_bounds__` argument, which caps the VGPR budget at `512 / 3` per lane: the four grouped singles read `-0.7 %` to `+0.5 %` against the same body at two, and every pair body `-0.2 %` to `+0.1 %`, all inside the indifference zone. The residency knob is closed: the deployed bodies already sit where their register budget, not their launch bound, decides. The narrow and wide column tiles and the one- and two-wave tasks are all losses: at `N64` the decode of a stage is shared by four waves, and reducing either the columns per workgroup or the rows per task raises the decode work per matrix instruction. This is the same trade the Q2_0 record resolves the other way, where the contraction is only `640` deep and the decode is cheap enough that a 64-row task wins at the smallest route.

### Barrier-free bodies

The IQ2_S decoder was the second quant screened for the two barrier-free bodies the Q4_K record builds and describes, and it confirms the same trade: a wave-private stage, which gives each wave its own copy of the decoded tile and replaces the stage barrier with `s_waitcnt`, measured `+67.4 / +65.4 / +65.0 %` at rows `16384 / 65536 / 262144`, and the three-buffer form `+88.3 / +81.2 / +77.9 %`. The decode of a grid tile is the expensive half of this quant, so multiplying it by the wave count costs even more here than on Q4_K, while the column-private alternative that keeps the decode per lane loses on the activation volume instead. Neither replaces the deployed body.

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
~/tmp/torch-ggml-ops/qwen4_fwd/screen_iq2s_final.json
~/tmp/torch-ggml-ops/qwen4_fwd/screen_iq2s.json
~/tmp/torch-ggml-ops/qwen4_fwd/screen_barrier_free_iq2s.json
~/tmp/torch-ggml-ops/qwen4_fwd/screen_barrier_free_iq2s.log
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
