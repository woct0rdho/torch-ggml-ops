# HIP Grouped MMQ Backward Q2_K Experiment

## Scope

This record covers the routed Q2_K down input-gradient kernel for DeepSeek.

Aggregate routed rows are `R=12288,49152,196608`.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`: DPM pinned with `gpu_clock.sh fixed 2500` and EC performance mode, restored to `dynamic` after the run. The achieved level is read from `pp_dpm_sclk` per case and was `2450-2500 MHz`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | --- | --- | --- | --- |
| 1 | `(12288,4096,2048)` | 11.64 | 1.756x | `grouped_bwd_row_task_q2_k_n4096_k2048_mt128_nt64_s2_q2_k_g4_abar_pad8_skip` |
| 4 | `(49152,4096,2048)` | 24.87 | 1.577x | `grouped_bwd_row_task_q2_k_n4096_k2048_mt128_nt64_s2_q2_k_g4_abar_pad8_skip` |
| 16 | `(196608,4096,2048)` | 31.34 | 1.449x | `grouped_bwd_row_task_q2_k_n4096_k2048_mt128_nt64_s2_q2_k_g4_abar_pad8_skip` |

All three shapes are ahead of predecoded BF16 AITER, including the smallest groups once inactive waves skip their consumer work. The padded tile is worth `8.1 %` at B1, `20.0 %` at B4 and `24.8 %` at B16, which retires the `42`-wide depth-64 wide body from the large-route rule: one padded four-wave body now serves every row count.

The table was refreshed at the pin in this pass, because the previous revision was measured before the clock state was verified. It read `12.87` TF / `1.388x`, `21.48` TF / `1.347x`, `26.01` TF / `1.440x` for the three rows. The control is AITER's current tuned entry, so part of the movement in the ratio column is the control's table rather than this kernel.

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

### Stage depth: two buffers beat three

The deep-contraction Q2_K body is the one family where the stage count was worth re-sweeping after the tile padding landed. Reference = the three-buffer padded body, paired statistics, indifference zone `0.5 %`:

| candidate | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| two LDS buffers | `-0.7 %` | `-1.0 %` | `-1.7 %` |
| four LDS buffers | `+1.8 %` | `+2.6 %` | `+2.8 %` |
| suppression removed | `0.0 %` | `-0.1 %` | `-0.1 %` |
| 32-column tile | `+21.4 %` | `+26.0 %` | `+36.0 %` |
| 128-column tile | `+40.4 %` | `+50.4 %` | `+58.7 %` |
| 64-row task | `+32.6 %` | `+75.0 %` | `+82.8 %` |

Two buffers win at every row count, so the deployed body carries two stages of `4,608 B`. Suppression is neutral on this family (it was already on, and removing it changes nothing measurable), and every tile-shape change is a loss, so the four-wave `M128/N64/K32` shape is the family's optimum once the tile is padded.

### Barrier-free bodies

The two barrier-free variants built for the Q4_K record were screened on that quant and IQ2_S and closed there, so this family was not re-screened: both replacements trade the stage barrier for a multiple of the decode or of the activation traffic, and this body already loses on every knob that raises either one. See `grouped_mmq_bwd_q4_k.md`. The deployed Q2_K bodies keep their stage barrier.

## Kernel implementation

The retained Q2_K single-projection body uses an M128/N64 tile, a 32-wide contraction stage, three LDS buffers of `4,608 B` each (64 rows of 72 bf16 values, the padded stride) and one plain barrier per stage, with the packed two-bit segment loaded as one vector per thread and stage. Waves whose first row is past the task end skip their activation loads, matrix work and stores while still taking part in the shared decode, which is what lets one body serve every route size.

## Optimization log

### Swizzle fold

The decoded tile is written down its rows: a thread decodes sixteen consecutive output columns of one packed row, so its sixteen stores advance by the contraction stride while every lane starts at the same column. The plain chunk XOR (`chunk = (column / 4) ^ (row & 7)`) therefore gives the writer only the row bits the fragment reader also uses, and the counter run on the deployed Q2_0 pair body of the same shape reports `LDSBankConflict 58.75 %`. Folding the row bits one sixteen-row step above the low ones (`row ^ (row >> 4)`) adds the writer's row step without moving the reader's. The change is layout-only and the body is bit-identical to the deployed one (`max|base-candidate| 0.0` against the BF16 product for both).

Paired against the previous kernel in one process, both orders, rotating banks, and with both arms pinned by symbol:

| Route | against the previous kernel |
| --- | ---: |
| B1 | +5.9 % / +6.3 % |
| B4 | +7.1 % / +7.8 % |
| B16 | +7.3 % / +8.1 % |

The fold is not universal: it wins on the chunk-4 pair layouts and on the deep-contraction Q2_K single, and it loses on the Q4_K and Q5_K singles (`+0.1 % / +2.5 % / +2.9 %` and `+6.7 % / +6.2 % / +4.1 %` over the same protocol), whose decoders are expensive enough that the tile's bank pattern is not what limits them. Those two candidates are not deployed and their kernels are removed.

### Staged row-task redesign

The DeepSeek body kept its M128/N64 geometry but adopted the staged skeleton: a 32-wide contraction stage, three LDS buffers, one plain barrier per stage, a vectorised two-bit packed segment per thread, clamped activation rows, and inactive-wave suppression. Suppression is worth `29%` at B1 and `4%` at B16 here, because the learned prior leaves most experts with fewer rows than one tile. It also retires the separate M64 body that used to serve the smallest groups.

The deployed body is `149` VGPR / `24` SGPR / `4` KB LDS per stage. Its bench result is `11.97/19.67/22.57` TFLOPS at B1/B4/B16 against `9.34/15.95/16.96` for the previous selection, and it now leads predecoded BF16 AITER by `34%`, `37%` and `44%`.

### Exact body and reduction unroll

The generic grouped body used narrow N16/K16 ownership and scalar decode. Exact M64/M128 N64/K32 ownership increased reuse and removed much of the serial overhead. Width-16 decode shares each scale/minimum group and packed shift across sixteen values.

U2 improved all B4 routes but regressed B1 and one B16 boundary route, so it was kept as a bounded geometry. Sequential B4 kernels confirmed U2 over U1 by `1.83-2.83%`. U4 lost to U2 by `1.2-4.3%`.

### Inactive-M and N geometry

Inactive-M suppression skips cotangent loads, WMMA, and stores for wholly inactive 16-row minitiles while decode and barriers remain unconditional. It improved B1 by `8.69-15.15%`, kept B4 changes within `0.67%`, and improved the complete matrix geometrically by `4.73%`.

A valid N128/U1 body compiled at 255 VGPRs but lost every B16 route by `1.18-4.18%`, or `3.06%` geometrically. Row tasks were not added: N64 already launches 32 N workgroups per expert and thousands of workgroups overall, so extra descriptors would not remove rounded tail arithmetic.

### Bottleneck attribution

The selected B16 counter review measured:

| Metric | HIP/AITER result |
| --- | ---: |
| Total instructions | `10.88x` |
| VALU instructions | `24.27x` |
| VALU issue cycles | `22.39x` |
| Instruction-fetch waits | `10.36x` |
| Mean occupancy per active CU | `6.25 / 10.67` waves |
| Video-memory fetch | `0.585x` AITER bytes |
| ALU stalled by LDS | `0.088% / 33.78%` |

The packed kernel fetches fewer bytes but executes a much larger decode/instruction stream at lower residency. This is not a total-memory or LDS-bank problem.

### A-fragment hoist

PC sampling of the deployed body attributed `52-55 %` of wave stalls to the stage barrier, with `s_barrier` the single most sampled instruction, while VALU ran at a few percent of peak issue. The gradient fragments are private to the wave, so their global loads do not have to follow the barrier: issuing the first projection's fragment load before `s_barrier` lets the barrier wait cover the L2 latency the multiply would otherwise stall behind. Nothing else moves, and the hoisted arm is bit-identical to its parent (`max|base-candidate| 0.0`).

Paired in one process, both orders, rotating route banks, both arms pinned by symbol:

| Route | hoisted against its parent |
| --- | ---: |
| B1 | +2.5 % / +2.4 % |
| B4 | +0.7 % / +0.6 % |
| B16 | -0.3 % / +0.4 % |

### Shared backward arithmetic kernels

The grouped backward campaign tested reduced-precision accumulation as a separate kernel mechanism. Direct BF16-C reached `0.86089` NRMSE at 513 rows and was rejected for accuracy. Full-N FP32 K32/K64 slabs reached 256 VGPRs with 647/2,069 spills and 1,568/5,248 private bytes and were rejected before timing. Pair-serial slabs reached `0.01343/0.00959` NRMSE and were 35.0%/82.9% slower. Row-normalized FP16-C reached `0.00723-0.00727` NRMSE. Even without its scale scan it was 33.3% slower.

### Wide task tile

The task descriptor height sets how often the packed weights are decoded: a task decodes its own copy of the weight rows it needs, so the decode per output row is one weight matrix per descriptor, and a 256-row descriptor halves it. The wide body keeps the per-wave tile, the four-column tile count and therefore the accumulator budget of the deployed shape - eight waves of `M_TILES = 2` give the 256 rows - so the only costs are twice the shared memory per stage at the same stage count and more waves arriving at each barrier. Measured at the largest route, where a 256-row descriptor is well filled, paired in one process with both arms pinned by symbol:

| Variant | against the four-wave body at B16 |
| --- | ---: |
| K64 twin | `+3.5 % / +3.4 %` (official `24.75` to `26.01` TFLOPS). The K32 twin reaches `+1.5 %` |

At the smaller routes the same body loses to the four-wave one (`-19 % / -6 %` for Q5_K's K32 twin at B1/B4, `-13 % / -6 %` for IQ2_S, `-30 % / -25 %` for Q4_K, `-7 %` for the IQ2_XXS pair at B16), because a 58-row expert cannot fill a 256-row descriptor and the wider workgroup pays more drift per barrier than it saves. The deployment therefore takes a `rows_at_least` rule per family instead of replacing the body outright, and Q4_K and the IQ2_XXS pair keep the four-wave body everywhere.

## Resources

Retained Q2_K bodies use 102 VGPR/30 SGPR/4096 B LDS for M64/N64/U1, 146/31/4096 for M128/N64/U1, 160/31/4096 for U2, and 149/24/4096 per stage for the pre-hoist row-task M128/N64.

The hoisted body allocates 200 VGPR for the same 12288 B of shared memory, which trades resident waves for hidden gradient-load latency.

The wide B16 body allocates 240 VGPR / 24576 B LDS, twice the shared memory of the four-wave body at the same three stages.

## Evidence

```text
~/tmp/torch-ggml-ops/qwen4_fwd/screen_q2k.json
~/tmp/torch-ggml-ops/qwen4_fwd/grouped_refresh_single_v1.txt
~/tmp/torch-ggml-ops/retune/official/GroupedBackward_deepseek.json
~/tmp/torch-ggml-ops/retune/official/GroupedBackward_deepseek_q2k.json
~/tmp/torch-ggml-ops/retune/run_final.py
~/tmp/torch-ggml-ops/grouped_mmq_bwd_deepseek_prior_retuned_final_9.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q2k_u2_dispatch_control_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q2k_u1_dispatch_control_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q2k_n128_candidate_valid_b16_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q2k_n64_bracket_b16_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q2k_tail_predicate_candidate_25.json
```

The Q2_K campaign started from this generic DeepSeek kernel and exact tiled harness:

```text
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_baseline_b1_b4.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_qwen_pre_ds4_control.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_routed_harness_check.json
```

The remaining Q2_K loss is packed decode and instruction pressure. Broad N, U, row-task, and persistent traversal sweeps are closed.
