# HIP Grouped MMQ Forward Pair Q3_K Experiment

## Scope

This record covers the fused routed Q3_K gate/up forward kernel on gfx1151.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | --- | --- | --- | --- |
| 1 | `2 x (16384,512,2048)` | 12.88 | 2.202x | `grouped_fwd_pair_fast_row_task_q3_k_n512_k2048_j64` |
| 4 | `2 x (65536,512,2048)` | 18.01 | 1.639x | `grouped_fwd_pair_fast_row_task_q3_k_n512_k2048_j64` |
| 16 | `2 x (262144,512,2048)` | 20.30 | 1.163x | `grouped_fwd_pair_fast_row_task_q3_k_n512_k2048_j64` |

Measured at the pinned `2500 MHz` clock with `bench/`'s current protocol: the `qwen-learned` law, 60 route partitions per case, `30` repeats over `2` blocks, medians over the partition distribution, and the matched-partition paired ratio against two AITER gmm calls. Activation quantization stays outside the timed window.

These rows replace the earlier ones, which came from the campaign harness. The per-projection composition that served the operation before the fused body measures `12.94/17.93/20.20` TFLOPS under today's protocol, so the fused body is `0.2-1.1 %` ahead of the composition it replaces and `1.16-2.20x` ahead of AITER.

### The fused pair body

The deployed body is `grouped_fwd_pair_fast_row_task_q3_k_n512_k2048_j64`: one launch, both packed banks, both outputs, the bank taken from the low bit of the fastest grid axis and the tile index shifted down to match. Everything else is the single-projection body - four waves, a J64 tile of one expert's rows, the width-16 decode with the variable bitfield extraction, the device row-task bank and `30,976 B` of dynamic LDS.

The bank axis is the whole of the kernel change. On a grid plane the two banks run back to back and the operation pays for two tails. Interleaved per tile they are co-scheduled and drain together. On this type the axis is inside the noise - `5.24` against `5.25 ms` at B1 across three independent 20-partition runs, and within `0.2-1.1 %` at the larger routes - so the whole of this row's movement against the previous revision is the measurement protocol plus the single launch.

## Address arithmetic sweep

A disassembly sweep of every installed kernel scores integer multiplies and 64-bit address add pairs, and this body is one of only two deployed kernels that carries forty or more integer multiplies: `40` of its `3335` instructions, about one percent. It is not an addressing dependency chain of the kind the Q6_K forward fix removed (`1.27-1.30x` for 128 multiplies per unrolled loop body), so no hoisting is warranted here.

The three rows were re-measured at the pin in the clock-refresh pass and reproduce the table within `0.5 %` (`11.08/16.03/18.18` for IQ2_S, `12.85/17.95/20.30` for Q3_K, `17.69/21.48/24.41` for Q2_0), so this record needed no revision.

## Optimization log

### Initial grouped redesign

The historical grouped baseline used eight waves, narrow N16/K16 ownership, scalar decode, and serial row work. The first four-wave tiled pair introduced exact `(N,K)=(512,2048)` ownership, cooperative decode, separate weight LDS images, pair accumulation, and one final BF16 store path per output. Representative B4/B16 points improved by roughly 8-14x over the generic baseline and beat AITER by about 2.1-2.9x in the early kernels.

The small-row M64 body and the larger M128 body were both measured. Universal M128 ownership was rejected because uniform 64-row groups would become half-empty bounded tiles. Serial and row-task ownership were therefore evaluated as separate kernel variants.

### Ownership retune

A learned-route B1 screen compared the existing serial body with the existing 64-row device-task body. Q3_K row tasks improved the fitted prior by `1.1074x` but reached only `1.0179x` on captured routes, so B1 retains serial ownership. The existing row-task J64 body remains the measured large-route choice at B4/B16. The screen changed ownership only and added no route readback or new decode mechanism.

The coefficient-only campaign retained exact Q3_K pair geometry and rejected alternate J choices. Width-16 decode, padded Q3 LDS rows, bounded decode state, and separate pair/down layouts remain the measured kernel foundation.

### Closed mechanisms

Width-8 decode duplicated metadata work and lost to width16. Larger N ownership increased pair accumulator pressure. Broad M256/N64, universal inactive-M suppression, generic swizzles, two-LDS decoded-weight caches, split-K, persistent workgroups, and compiler-managed prefetch arrays did not provide a valid timing/resource improvement under this packed contract.

Re-checked against the learned route with the existing bodies: the device row-task body wins at every batch (`0.966x`, `0.848x`, `0.915x` of the serial body's time), so the deployed ownership is confirmed. Its payload decode is the largest decode item (`13.2%` of the kernel when ablated) but has no cheap reformulation: the bitfield extraction is already two shifts, two masks and one saturating subtract per value group. Still open: a fused two-projection body that stages the activation tile once, and the grid-lookup latency shared with the IQ2_S family.

## Evidence

Current measurement evidence for the table above, at the pinned `2500 MHz` clock:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/grouped_refresh_pair_fwd_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/pair_full_q3_k.txt
~/tmp/torch-ggml-ops/qwen4_fwd/pair_sweep_v1.txt
```

The harness is `~/tmp/torch-ggml-ops/qwen4_fwd/pair_fwd_ab.py`: it reproduces the `bench/` protocol for a paired routed case (fitted law, 60 partitions, 30 repeats over two blocks, matched-partition paired ratios, AITER as the control) and times the per-projection composition in a second paired measurement so the fusion's own contribution is visible. `pair_fwd_sweep.py` is the screening tier that ranks the catalogued bank axes and row tiles per key. `pair_sweep_v1.txt` holds its full run.
