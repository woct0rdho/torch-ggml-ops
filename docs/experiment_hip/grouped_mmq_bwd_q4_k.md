# HIP Grouped MMQ Backward Q4_K Experiment

## Scope

This record covers the routed Q4_K down input-gradient kernel for Qwen.

Aggregate rows are `R=16384,65536,262144`.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`: DPM pinned with `gpu_clock.sh fixed 2500` and EC performance mode, restored to `dynamic` after the run. The achieved level is read from `pp_dpm_sclk` per case and was `2450-2500 MHz`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | --- | --- | --- | --- |
| 1 | `(16384,2048,512)` | 11.28 | 1.096x | `grouped_bwd_row_task_q4_k_n2048_k512_mt128_nt64_s2_q4_k_g4_abar_pad8_skip` |
| 4 | `(65536,2048,512)` | 17.98 | 1.133x | `grouped_bwd_row_task_q4_k_n2048_k512_mt128_nt64_s2_q4_k_g4_abar_pad8_skip` |
| 16 | `(262144,2048,512)` | 22.13 | 1.189x | `grouped_bwd_row_task_q4_k_n2048_k512_mt128_nt64_s2_q4_k_g4_abar_pad8_skip` |

The record is no longer the one sub-parity body of the grouped backward family. Its tile had an unpadded 64-element row stride, which is the one layout defect none of its siblings carried, and repairing it is worth `17-21 %`: the body is now at `1.006/1.080/1.197x` against predecoded BF16 AITER. AITER starts from predecoded BF16 weights, so what remains is the packed decode, not the tile.

The table was refreshed at the pin in this pass, because the previous revision was measured before the clock state was verified. It read `9.63` TF / `0.916x`, `16.60` TF / `0.999x`, `20.94` TF / `1.005x` for the three rows. The control is AITER's current tuned entry, so part of the movement in the ratio column is the control's table rather than this kernel.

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

The stage barrier is where a wave waits for the tile its neighbours decoded, and it is the single largest sampling site in the profile, so two bodies were built that delete it. A wave-private stage gives every wave its own copy of the decoded LDS tile and replaces the barrier with `s_waitcnt`. A column-private body instead partitions the output columns across the waves, so each wave decodes and consumes its own sixteen columns of the whole task row range and needs no handoff at all. Both were screened with the paired protocol against the deployed body (rows `16384 / 65536 / 262144`, indifference zone `0.5 %`, reference = the body this record deployed before the sweep):

| candidate | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| wave-private stage, two buffers | `+80.1 %` | `+63.7 %` | `+54.6 %` |
| wave-private stage, three buffers | `+132.7 %` | `+124.3 %` | `+118.3 %` |
| column-private, two buffers | `+37.0 %` | `+64.2 %` | `+112.4 %` |
| column-private, three buffers | `+36.8 %` | `+68.4 %` | `+113.4 %` |

Both are losses, and the reason is traffic rather than timing. A wave-private stage keeps the shared column tile's volume per wave but has only its own thirty-two lanes to decode it, so the decode work multiplies by the wave count and the LDS footprint by four. At three buffers the footprint crosses a residency boundary and the loss doubles. A column-private wave keeps the decode per lane and the matrix work per workgroup, but it reads the whole task row range of the activation for one column tile, so the activation volume also multiplies by the wave count. The barriers the profile reports are therefore cheap: they sit where a wave has nothing to do anyway, and every arrangement that removes them has to pay one of the two volumes that sharing avoids. Both knobs stay in the config as screened-out and refused combinations.

A first column-private build also showed why these candidates need the numeric check before the timer: the activation scoreboard index was missing the lane term, so every lane of a wave read the band's first row, the body measured `-16 %` at B1 and `-24 %` at B16, and the output error against the deployed body was `1.37` instead of zero. With the lane term restored the two bodies agree element for element and the same kernel measures `+37 %` and `+112 %`.

## Kernel implementation

The retained Q4_K bodies use an M128/N64 tile, a 32-wide contraction stage, three LDS buffers and one plain barrier per stage: four waves own 32 rows each, every thread decodes one 16-value packed segment per stage, and the accumulator budget is half the previous M128/N128 body. Activation rows are clamped so no load is predicated.

## Optimization log

### Swizzle grain screen

A tile-layout candidate (folding the writer's row bits above the reader's, see the Q2_0 pair record) was screened on this family. The comparison is void: the shared tile layout carried a defect that dropped the swizzle term for the default grain, so the kernel the candidate was measured against was itself regressed by roughly a fifth. The defect is repaired, the deployed kernel here is unchanged and reproduces its recorded rate, and no fold kernel is deployed.

### Staged row-task redesign

The first-generation row-task body spent most of its time waiting: PC sampling attributed `36%` of stalls to ALU dependencies, `19%` to barriers, and `18%` to memory waits, and the body was limited to about four resident waves per SIMD by its 128 SGPR/216 VGPR footprint. The staged redesign attacks every component at once.

The measured component costs, from an ablation of the deployed body at B16 (decode removed `-20%`, column-fragment LDS reads removed `-38%`, activation reads removed `-27%`, barriers removed `-25%`, matrix work removed `-8%`), drove three changes: a single plain `s_barrier` per stage instead of two `__syncthreads()` fences, double or triple LDS buffering so the decode of stage `i+1` overlaps the matrix work of stage `i`, and clamped activation rows so the boundary no longer costs a predicated load per element.

Halving the column tile from N128 to N64 halves the accumulator budget. The aspect-ratio sweep at B16 measured `20.61` TF for N64/M128 against `15.13` for N128/M128, `12.84` for N64/M64 and `17.34` for N64/M256, and the stage sweep measured `20.96/21.40` TF for two/three buffers. Removing the L1-invalidating fence is worth about `2%`, linear layouts about `5%`, and an explicit column-fragment prefetch nothing.

The deployed body is `150` VGPR / `24` SGPR / `4` KB LDS per stage against `216`/`128`/`8` KB, which raises the resident wave count per SIMD from about four to nine. The padded tile stages `64 x 72 x 2 = 4,608 B` per buffer instead of `4,096 B`, which leaves the workgroup's shared request at fourteen residences per WGP against the register budget's nine, so the padding changes no residency and buys the fragment read its bank stride. Its bench result is `9.63/16.60/20.94` TFLOPS at B1/B4/B16 against `7.65/13.02/16.23` for the previous selection.

### Initial tiled kernel

The generic grouped body used eight waves, N16/K16 ownership, scalar Q4 decode, and serial 128-row chunks. The first tiled Q4_K body established M128/N128/K32 ownership, width-16 decode, and sixteen-BF16 XOR LDS. It improved representative B4/B16 kernels by 5-8x over the generic baseline.

M64/N64 bodies were added for small groups. Universal M128 ownership was rejected because uniform 64-row groups became half-empty. M-major row tasks were retained for large routes. N-major ordering nearly doubled B16 latency.

### Row-task and tail kernels

The row-task body improved the representative Q4_K B16 uniform point from `40.270 ms` to `35.821 ms`. Fixed 1,024-program traversal, runtime full/tail branching, and split full/tail task lists were rejected for timing or resources. The task setup is about `0.004 ms`, so it is not the residual bottleneck.

Inactive-M suppression was applied around cotangent loads, WMMA, and stores while packed decode and barriers remained unconditional. It reduced Q4_K B4/B16 route costs by `5.27-11.60%` in the final kernels and was retained. Q4 and Q5 share this consumer mechanism but retain separate decode/resource identities.

### Decode and layout kernels

Width-16 decode, Q4-specific scale/minimum reconstruction, and the sixteen-BF16 XOR layout were retained. K64, broad swizzles, two LDS buffers, decoded-weight caching, direct-to-VGPR, split-K, GSU, Stream-K, and persistent traversal were rejected. The remaining loss is repeated packed scale/minimum decode and limited reuse, not a saturated LDS interface.

### A-fragment hoist

PC sampling of the deployed body attributed `52-55 %` of wave stalls to the stage barrier, with `s_barrier` the single most sampled instruction, while VALU ran at a few percent of peak issue. The gradient fragments are private to the wave, so their global loads do not have to follow the barrier: issuing the first projection's fragment load before `s_barrier` lets the barrier wait cover the L2 latency the multiply would otherwise stall behind. Nothing else moves, and the hoisted arm is bit-identical to its parent (`max|base-candidate| 0.0`).

Paired in one process, both orders, rotating route banks, both arms pinned by symbol:

| Route | hoisted against its parent |
| --- | ---: |
| B1 | -1.4 % / +1.4 % |
| B4 | -0.7 % / +0.6 % |
| B16 | +1.4 % / -1.0 % |

### Shared backward arithmetic kernels

The grouped backward campaign tested reduced-precision accumulation as a separate kernel mechanism. Direct BF16-C reached `0.86089` NRMSE at 513 rows and was rejected for accuracy. Full-N FP32 K32/K64 slabs reached 256 VGPRs with 647/2,069 spills and 1,568/5,248 private bytes and were rejected before timing. Pair-serial slabs reached `0.01343/0.00959` NRMSE and were 35.0%/82.9% slower. Row-normalized FP16-C reached `0.00723-0.00727` NRMSE. Even without its scale scan it was 33.3% slower.

## Resources

The deployed Q4_K row-task body uses 150 VGPR / 24 SGPR / 4096 B LDS per stage. The retired M128/N128 row-task body used 216 / 128 / 8192.

The hoisted twin measures neutral on this decoder and is not deployed. The kernel still allocates 152 VGPR over three 4096 B stages.

## Evidence

```text
~/tmp/torch-ggml-ops/qwen4_fwd/screen.py (paired-log screen driver)
~/tmp/torch-ggml-ops/qwen4_fwd/stats.py (paired log-time statistics)
~/tmp/torch-ggml-ops/qwen4_fwd/screen_q4k.json
~/tmp/torch-ggml-ops/qwen4_fwd/screen_q4k.log
~/tmp/torch-ggml-ops/qwen4_fwd/screen_barrier_free_q4k.json
~/tmp/torch-ggml-ops/qwen4_fwd/screen_barrier_free_q4k.log
~/tmp/torch-ggml-ops/qwen4_fwd/barrier_free_identity_check.log
~/tmp/torch-ggml-ops/qwen4_fwd/grouped_refresh_single_v1.txt
~/tmp/torch-ggml-ops/retune/official/GroupedBackward_qwen.json
~/tmp/torch-ggml-ops/retune/run_final.py
~/tmp/torch-ggml-ops/retune/run_ablation.py
~/tmp/torch-ggml-ops/retune/run_flex.py
~/tmp/torch-ggml-ops/retune/run_v6.py
~/tmp/torch-ggml-ops/retune/prof/pcs
~/tmp/torch-ggml-ops/grouped_mmq_bwd_qwen_prior_retuned_final_9.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step1_q4_matrix.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step3_s1.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step4_row_tasks_mmajor.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step4_row_tasks_nmajor.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step7_split_tasks.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_qwen_rowtask_tail_predicate_control_false_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_qwen_rowtask_tail_predicate_control_true_25.json
```

The Q4 sparse and small-group kernels that established the M64/M128 boundary are also retained:

```text
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step3_s2.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_q4_sparse_s2_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_q4_sparse_s1_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_step3_s1.json
```

The Q4_K residual is representation-level packed decode cost. No new generic row-task or LDS sweep is justified.
