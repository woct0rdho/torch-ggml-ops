# HIP Grouped MMQ Backward Q5_K Experiment

## Scope

This record covers the routed Q5_K down input-gradient kernel for Qwen.

Aggregate rows are `R=16384,65536,262144`.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`: DPM pinned with `gpu_clock.sh fixed 2500` and EC performance mode, restored to `dynamic` after the run. The achieved level is read from `pp_dpm_sclk` per case and was `2450-2500 MHz`.

## Final kernel result

`HIP/AITER GMM` is the packed HIP throughput ratio against BF16 AITER GMM.

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | --- | --- | --- | --- |
| 1 | `(16384,2048,512)` | 11.36 | 1.044x | `grouped_bwd_row_task_q5_k_n2048_k512_mt128_nt64_s2_q5_k_g4_abar_pad8_skip` |
| 4 | `(65536,2048,512)` | 17.01 | 1.076x | `grouped_bwd_row_task_q5_k_n2048_k512_mt128_nt64_s2_q5_k_g4_abar_pad8_skip` |
| 16 | `(262144,2048,512)` | 21.39 | 1.146x | `grouped_bwd_row_task_q5_k_n2048_k512_mt256_nt64_s2` |

The remaining loss is Q5 high-bit reconstruction and packed metadata cost relative to predecoded BF16 weights, and it is now visible only at B1 (`0.974x`). The small-route bodies take the layout grain (`-1.5` to `-2.2 %` paired) and the wide body keeps the pad-free tile, which is the faster of the two at `262144` rows (`21.31` against `20.88` TF).

The table was refreshed at the pin in this pass, because the previous revision was measured before the clock state was verified. It read `10.31` TF / `0.955x`, `16.96` TF / `1.015x`, `21.86` TF / `1.056x` for the three rows. The control is AITER's current tuned entry, so part of the movement in the ratio column is the control's table rather than this kernel.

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

Q5_K shares the four-wave staged body of the Q4_K record, so the two barrier-free variants that record builds were not re-screened here: the wave-private stage multiplies this decoder's packed decode by the wave count and the column-private body multiplies the activation reads, and both quantities are the same vectors this family already loses on when the tile shrinks. See `grouped_mmq_bwd_q4_k.md` for the measurements and `grouped_mmq_bwd_iq2_s.md` for the second quant that confirms them. The deployed bodies keep their stage barrier.

## Kernel implementation

The retained Q5_K bodies use an M128/N64 tile, a 32-wide contraction stage, two LDS buffers and one plain barrier per stage: four waves own 32 rows each, every thread decodes one 16-value low/high segment per stage, and the accumulator budget is half the previous M128/N128 body. Activation rows are clamped so no load is predicated.

## Optimization log

### Swizzle grain screen

A tile-layout candidate (folding the writer's row bits above the reader's, see the Q2_0 pair record) was screened on this family. The comparison is void: the shared tile layout carried a defect that dropped the swizzle term for the default grain, so the kernel the candidate was measured against was itself regressed by roughly a fifth. The defect is repaired, the deployed kernel here is unchanged and reproduces its recorded rate, and no fold kernel is deployed.

### Staged row-task redesign

PC sampling of the first-generation row-task body attributed most stalls to ALU dependencies, barrier waits and memory waits, with only about four resident waves per SIMD. The staged redesign keeps the same decode primitives and changes the skeleton: an M128/N64 tile with a 32-wide contraction stage, two LDS buffers, one plain barrier per stage, and clamped activation rows. The smaller column tile halves the accumulator budget and roughly doubles the resident wave count. The extra column blocks only add L2-resident activation traffic. Two buffers measure better than three for this decoder, so the deployed body keeps two.

The deployed body is `147` VGPR / `24` SGPR / `4` KB LDS per stage. The padded tile stages `64 x 72 x 2 = 4,608 B` per buffer instead of `4,096 B`, which leaves the workgroup's shared request at fourteen residences per WGP against the register budget's nine, so the padding changes no residency and buys the fragment read its bank stride. Its bench result is `10.22/16.36/20.73` TFLOPS at B1/B4/B16 against `8.97/13.95/16.80` for the previous selection.

### Tiled body and task ownership

The original generic grouped kernel used eight waves, N16/K16 ownership, scalar decode, and serial row chunks. The Q5 body was rebuilt on the four-wave Q4 framework and specialized for low/high payload reconstruction. Device-built M-major row tasks improved the representative B16 uniform point from `37.421 ms` to `34.074 ms`.

N-major order nearly doubled B16 latency. Fixed 1,024-program traversal spilled Q5 state. Runtime full/tail branching and split task lists regressed nonuniform routes. Row-task setup is approximately `0.004 ms` and is not the residual cost.

### Extraction and swizzle kernels

Width-16 low/high decode and bounded packed prefetch improved the initial port by `12-24%`. A universal swizzle8 policy regressed M64/B1 by `5.6-22.5%`. Sequential row-task kernels improved B4/B16 by `4.2-6.4%` and `5.2-6.6%`, so swizzle8 remains row-task-specific.

Inactive-M suppression was retained for Q5 row tasks. The row-task body fell from 256 to 233 VGPRs before final suppression and remains near the resource warning boundary. M256/N64, width-8 decode, broad J changes, two-LDS caches, split-K, Stream-K, and persistent traversal were rejected.

### A-fragment hoist

PC sampling of the deployed body attributed `52-55 %` of wave stalls to the stage barrier, with `s_barrier` the single most sampled instruction, while VALU ran at a few percent of peak issue. The gradient fragments are private to the wave, so their global loads do not have to follow the barrier: issuing the first projection's fragment load before `s_barrier` lets the barrier wait cover the L2 latency the multiply would otherwise stall behind. Nothing else moves, and the hoisted arm is bit-identical to its parent (`max|base-candidate| 0.0`).

Paired in one process, both orders, rotating route banks, both arms pinned by symbol:

| Route | hoisted against its parent |
| --- | ---: |
| B1 | +3.5 % / +3.6 % |
| B4 | +3.5 % / +3.4 % |
| B16 | +1.5 % / +1.1 % |

### Shared backward arithmetic kernels

The grouped backward campaign tested reduced-precision accumulation as a separate kernel mechanism. Direct BF16-C reached `0.86089` NRMSE at 513 rows and was rejected for accuracy. Full-N FP32 K32/K64 slabs reached 256 VGPRs with 647/2,069 spills and 1,568/5,248 private bytes and were rejected before timing. Pair-serial slabs reached `0.01343/0.00959` NRMSE and were 35.0%/82.9% slower. Row-normalized FP16-C reached `0.00723-0.00727` NRMSE. Even without its scale scan it was 33.3% slower.

### Wide task tile

The task descriptor height sets how often the packed weights are decoded: a task decodes its own copy of the weight rows it needs, so the decode per output row is one weight matrix per descriptor, and a 256-row descriptor halves it. The wide body keeps the per-wave tile, the four-column tile count and therefore the accumulator budget of the deployed shape - eight waves of `M_TILES = 2` give the 256 rows - so the only costs are twice the shared memory per stage at the same stage count and more waves arriving at each barrier. Measured at the largest route, where a 256-row descriptor is well filled, paired in one process with both arms pinned by symbol:

| Variant | against the four-wave body at B16 |
| --- | ---: |
| K32 twin | `+3.8 % / +3.7 %` (official `20.64` to `21.86` TFLOPS) |

At the smaller routes the same body loses to the four-wave one (`-19 % / -6 %` for Q5_K's K32 twin at B1/B4, `-13 % / -6 %` for IQ2_S, `-30 % / -25 %` for Q4_K, `-7 %` for the IQ2_XXS pair at B16), because a 58-row expert cannot fill a 256-row descriptor and the wider workgroup pays more drift per barrier than it saves. The deployment therefore takes a `rows_at_least` rule per family instead of replacing the body outright, and Q4_K and the IQ2_XXS pair keep the four-wave body everywhere.

## Resources

Retained Q5_K bodies use 115 VGPR/22 SGPR/4096 B LDS for M64/N64, 234/26/8192 for the retired row-task M128/N128, and 147/24/4096 per stage for the pre-hoist row-task M128/N64.

The hoisted body allocates 200 VGPR for the same 8192 B of shared memory, which trades resident waves for hidden gradient-load latency.

The wide B16 body allocates 240 VGPR / 24576 B LDS, twice the shared memory of the four-wave body at the same three stages.

## Evidence

```text
~/tmp/torch-ggml-ops/qwen4_fwd/screen_q5k_final.json
~/tmp/torch-ggml-ops/qwen4_fwd/screen_q5k_b16.json
~/tmp/torch-ggml-ops/qwen4_fwd/grouped_refresh_single_v1.txt
~/tmp/torch-ggml-ops/retune/official/GroupedBackward_qwen.json
~/tmp/torch-ggml-ops/retune/run_final.py
~/tmp/torch-ggml-ops/grouped_mmq_bwd_qwen_prior_retuned_final_9.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step5_q5_prefetch.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_q5_sparse_s2_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_qwen_q5_swizzle8_rowtask_control_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_qwen_q5_swizzle4_rowtask_control_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_qwen_rowtask_tail_predicate_control_true_25.json
```

The remaining Q5_K loss is packed high-bit decode and accumulator/resource pressure. Further generic geometry work is closed.
