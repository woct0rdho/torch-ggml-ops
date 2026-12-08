# HIP Grouped MMQ Forward Pair IQ2_S Experiment

## Scope

This record covers the fused routed IQ2_S gate/up forward kernel for Qwen on gfx1151.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | --- | --- | --- | --- |
| 1 | `2 x (16384,512,2048)` | 11.11 | 1.982x | `grouped_fwd_pair_fast_row_task_iq2_s_n512_k2048_j64` |
| 4 | `2 x (65536,512,2048)` | 16.05 | 1.425x | `grouped_fwd_pair_fast_row_task_iq2_s_n512_k2048_j64` |
| 16 | `2 x (262144,512,2048)` | 18.16 | 1.040x | `grouped_fwd_pair_fast_row_task_iq2_s_n512_k2048_j64` |

Measured at the pinned `2500 MHz` clock with `bench/`'s current protocol: the `qwen-learned` law, 60 route partitions per case, `30` repeats over `2` blocks, medians over the partition distribution, and the matched-partition paired ratio against two AITER gmm calls as the control. Activation quantization stays outside the timed window.

These rows replace the earlier ones, which came from the campaign harness rather than from this protocol: the per-projection composition that served the operation before the fused body measures `11.00/15.96/18.15` TFLOPS under today's protocol, so the refresh moves both the body and the measurement. The fused body is `0.2-0.8 %` ahead of that composition on the same partitions and `1.04-1.98x` ahead of AITER.

### The fused pair body

The pair operation is one launch of one body. `grouped_fwd_pair_fast_row_task_iq2_s_n512_k2048_j64` takes both packed banks and both outputs, folds the bank into the low bit of the fastest grid axis (`blockIdx.x & 1`, with the tile index shifted down), and runs the same geometry per workgroup as the single-projection body: four waves, a J64 row tile of one expert, the width-16 cooperative decode and the device row-task bank. The kernel-side change is one template flag (`pair_fast_x`) that rebases the tile index and selects the bank. Nothing in the tile, the decode or the register budget moved, so the body still reports `30,976 B` of dynamic LDS at the same occupancy.

Putting the bank in the fastest axis is what keeps the fusion from being a launch-count change only: as a grid plane (`blockIdx.z`) the whole of bank zero is dispatched before bank one, which is the composition minus one launch, while interleaved the two banks are co-scheduled tile by tile and read the same activation rows within moments of each other. On this type the axis itself is inside the noise (`5.24` against `5.25 ms` at B1 over three independent runs). It is worth `0.3-0.9 %` on IQ2_XXS and `2.3-4.4 %` on the Q2_0 keys, where the serial body has no task bank and the tail is a larger share of the kernel.

What the fusion does not buy is arithmetic: the staged activation tile is still loaded per bank, and a projection-inner body that keeps one tile in LDS across both banks would need a second live accumulator bank on a body already at `196 VGPR`. The measured headroom is small - the activation pass is a few percent of a decode-bound kernel at these shapes - so it was not attempted.

The three rows were re-measured at the pin in the clock-refresh pass and reproduce the table within `0.5 %` (`11.08/16.03/18.18` for IQ2_S, `12.85/17.95/20.30` for Q3_K, `17.69/21.48/24.41` for Q2_0), so this record needed no revision.

## Optimization log

### B1 ownership retune

The learned-route corpus exposed tall individual experts even when the aggregate average was below the original task threshold. The existing row-task pair body was tested as an ownership-only change. Prior, captured, and synthetic gains were `1.1122x`, `1.0213x`, and `1.0024x`. Reversed-order 25-repeat confirmation measured `1.1177x`, `1.0224x`, and `1.0038x`. The weakest captured and synthetic profiles were `0.9964x` and `0.9973x`, so the exact B1 row-task candidate passed its kernel-level retention kernels.

### Decoder width and pair layout

Width-8 duplicated scale work and loader groups and was rejected. IQ2_S pair retained its four-BF16 XOR layout. The single-down path prefers a different layout, and the pair/down swizzle experiment showed opposite timing directions.

The coefficient-only full campaign found no alternate J geometry that passed the exact-key timing and kernel gates. The M128 body is already near the register warning range, so wider ownership requires a lower-state decoder rather than another tile sweep.

### Sign-mask table

The loader rebuilt both per-value sign masks for every sign byte with a shift/or chain followed by two `__vcmpne4` emulations. Both masks are a pure function of that byte, so they now come from a `256`-entry table of `int2` masks: one eight-byte load replaces roughly ten vector ALU operations per value group.

The change was measured paired in one process against the previous build: `2.1%` at B1, `3.4%` at B4 and `4.6%` at B16 on the pair body, and `4.7%` at B1 on the single-projection body that shares the loader. Under the benchmark protocol the paired batches gain `1.9%` at B4 and B16 (the B1 difference is inside the run-to-run spread), which moves B16 from `0.960x` to `0.975x` against AITER GMM. The same table now serves every IQ2_S forward kernel.

### Ownership and prefetch checks

Both existing ownership variants were measured against the learned route: device row tasks win at every batch (`0.898x`, `0.812x`, `0.910x` of the serial body's time at B1/B4/B16), so the deployed choice is confirmed rather than prior-sensitive. Staging the second activation plane in registers (`MMQ_PREFETCH_ACT`) is neutral here (`1.000x` to `1.001x`), unlike the single-projection bodies: with K2048 the decode dominates and the pair body has no load latency to fill.

### Remaining bottleneck

The paired path shares activation preparation but each projection still performs its own IQ2_S lookup/sign decode, LDS staging, WMMA, and epilogue. A prepared activation can remove repeated producer work, but only a prepared weight representation or decode reuse can remove the dominant repeated packed work.

Pair and single-down swizzle kernels moved in opposite directions: the pair-preferred layout improved paired points by roughly `15-25%`, while applying that layout to single down regressed by roughly `20-35%`. This is why the two bodies keep distinct LDS arrangements. The pair's row-task retune remained an ownership-only experiment. Its weakest captured and synthetic profiles were `0.9964x` and `0.9973x`, above the retention floor.

Still open for this pair: the grid table lookup is now the largest single decode item (`10.3%` of the kernel when ablated, against `15.1%` for the sign chain that the table removed), and the two projections still stage the activation tile separately, so a fused body that keeps one activation tile in LDS across both projections is the remaining structural idea.

## Qwen4-35B-A3B keys

Qwen4-35B-A3B asks this exact key at `2 x (16384,512,2048)`, `2 x (65536,512,2048)` and `2 x (262144,512,2048)` under its own `qwen4-35b-learned` law. The body and the three records are shared: the two laws differ only in which expert receives how many of the 16384 routed rows, so the same launch, the same task bank and the same tiling apply.

The checkpoint's routed experts occupy exactly two weight shapes, and both are shapes this record and its single-projection sibling already serve. Read off the GGUF (`Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`, 911 tensors): every gate/up tensor is `[256, 512, 2048]` - 256 experts of a 512-wide output over a 2048-wide contraction, which is this pair's key - and every down tensor is `[256, 2048, 512]`. There are no other routed shapes, because the model has 256 experts, top-8, hidden 2048 and a 512-wide expert intermediate, the geometry Qwen3.6-35B-A3B already fixed. The row counts are the same three as well: 16384, 65536 and 262144 routed rows at physical batch 1, 4 and 16.

So the reuse question is a route-law question, not a shape question, and it is measured on the deployed body in one session under both laws:

| Batch | `qwen-learned` | `qwen4-35b-learned` | gap |
| ---: | --- | --- | ---: |
| 1 | `11.04` TF / `6.226 ms` | `11.96` TF / `5.747 ms` | `-7.7 %` |
| 4 | `15.90` TF / `17.288 ms` | `16.19` TF / `16.975 ms` | `-1.8 %` |
| 16 | `18.07` TF / `60.844 ms` | `18.10` TF / `60.753 ms` | `-0.1 %` |

The new law is not a cost at all: its routing is less concentrated, so the row-task bank imbalancing that dominates batch 1 gets slightly better, and the two larger batches are unchanged within a fifth of a percent. Against AITER the same runs read `1.874x`, `1.391x` and `1.071x`.

What Qwen4-35B-A3B does need is types, not shapes. Of the four quantised families its experts use, the pair key is IQ2_XXS on layers 0-23, IQ2_XS on 24-31 and IQ2_S on 32-39. IQ2_S is this record. IQ2_XXS has its decode but no `n512 k2048` pair record - the catalog's only IQ2_XXS pair is the 2048x4096 DeepSeek key - and IQ2_XS has no decode at all, so `grouped_mmq_fwd_pair_iq2_xs.md` is the record that would be written if it were. Nothing about either of those needs a new shape, a new tile, or a new ownership model.

## Evidence

Current measurement evidence for the table above, at the pinned `2500 MHz` clock:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/grouped_refresh_pair_fwd_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/pair_full_iq2_s.txt
~/tmp/torch-ggml-ops/qwen4_fwd/pair_law_qwen_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/pair_law_qwen4_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/pair_sweep_v1.txt
```

The harness is `~/tmp/torch-ggml-ops/qwen4_fwd/pair_fwd_ab.py`: it reproduces the `bench/` protocol for a paired routed case (fitted law, 60 partitions, 30 repeats over two blocks, matched-partition paired ratios, AITER as the control) and times the per-projection composition in a second paired measurement so the fusion's own contribution is visible. `pair_fwd_sweep.py` is the screening tier that ranks the catalogued bank axes and row tiles per key. `pair_sweep_v1.txt` holds its full run.

The original campaign evidence is:

```text
~/tmp/torch-ggml-ops/grouped_mmq_fwd_qwen_prior_retuned_final_9.json
~/tmp/torch-ggml-ops/hip-b1-rowtask-screen-9.json
~/tmp/torch-ggml-ops/hip-b1-rowtask-confirm-25.json
~/tmp/torch-ggml-ops/hip-b1-rowtask-retuned/qwen_learned_forward.json
~/tmp/torch-ggml-ops/grouped-fwd-all-confirm/production-finalist-correctness.json
```

IQ2_S pair kernel work is closed at the current packed representation. The next useful mechanism is lower-state IQ2_S decode or explicit model-owned weight reuse.
