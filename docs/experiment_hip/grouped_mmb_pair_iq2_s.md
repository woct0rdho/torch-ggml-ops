# HIP MMB Prepacked IQ2_S Pair Experiment

## Scope

This record covers the MMB implementation family on the fused routed IQ2_S gate/up projection pair for Qwen: both projections in one launch over the same route bank and the same activations. It is the paired row of `grouped_mmb_iq2_s.md`, which covers the single-projection down projection, and its shapes and controls are the ones `grouped_mmq_fwd_pair_iq2_s.md` and `grouped_mmq_bwd_pair_iq2_s.md` use, so the comparison is per row rather than per family.

Every row is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md` (DPM pinned at `2500 MHz`, EC performance), with two AITER GMM calls as the control. Both prepacked banks are built once per case, before any timed region, and the kernels read them unchanged.

Aggregate rows are `R = 16384, 65536, 262144`, each covering `2 x (R, 512, 2048)`: one 512-row output panel and one 2048-deep contraction per projection.

## Final kernel result

| Batch | Logical shape | MMB direction | MMB ms | HIP TFLOPS | AITER/mmb | MMQ TFLOPS | MMQ/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `2 x (16384,512,2048)` | forward | 4.804 | 14.30 | 2.476x | 11.25 | 1.272x | `grouped_mmb_pair_forward_iq2_s_n512_k2048` |
| 4 | `2 x (65536,512,2048)` | forward | 12.259 | 22.42 | 2.013x | 15.99 | 1.402x | `grouped_mmb_pair_forward_iq2_s_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | forward | 41.505 | 26.49 | 1.642x | 18.08 | 1.465x | `grouped_mmb_pair_forward_iq2_s_n512_k2048` |
| 1 | `2 x (16384,512,2048)` | input gradient | 4.358 | 15.77 | 2.040x | 14.29 | 1.103x | `grouped_mmb_pair_backward_iq2_s_n512_k2048` |
| 4 | `2 x (65536,512,2048)` | input gradient | 10.911 | 25.19 | 2.186x | 22.42 | 1.124x | `grouped_mmb_pair_backward_iq2_s_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | input gradient | 35.723 | 30.78 | 2.191x | 28.45 | 1.082x | `grouped_mmb_pair_backward_iq2_s_n512_k2048` |

Every ratio in the table is a speed ratio, so a value above one means the prepacked kernel is the faster one: `AITER/mmb` is the control's time over the prepacked kernel's, and `MMQ/mmb` is the canonical pair body's time over it.

Measured with the repository's own protocol, which carries MMB as a first-class implementation:

```text
python -m bench.benchmark --operation GroupedForwardPair --model-family qwen \
    --implementation mmb --implementation baseline --expert-prior qwen-learned \
    --repeats 10 --blocks 2 --case ggpair_0d821a0c4f9dafa0 \
    --case ggpair_7bc3e427ffbd0b3a --case ggpair_d161b5a8be7347b4 --output report.json
```

Pinned clock, `qwen-learned` law, ten route partitions per case, ten repeats over two blocks, medians over the partition distribution, and the matched-partition paired ratio against two AITER GMM calls. The prepacked banks are built once per case by the launcher and never inside a timed region. Every MMB row reproduces the float32 product of the same route's dequantized weights: `1.644-1.663e-3` for the forward's two outputs, `1.657-1.658e-3` for the gradient, the same values the single-projection record reports.

Both controls are same-session `bench/benchmark.py` measurements run back to back with the prepacked arms on the same route bank: the `AITER/mmb` column is the paired ratio inside the baseline run, and `MMQ/mmb` the paired ratio inside the run that carries the deployed MMQ pair body beside the prepacked one. Those controls reproduce that record's rows (`11.11/16.05/18.16` forward, `13.49/22.56/28.63` gradient) to within `3 %`.

The prepacked pair is faster than the canonical pair in both directions at every batch: `1.21x`, `1.35x` and `1.43x` on the forward and `1.07x`, `1.08x` and `1.03x` on the gradient. The forward is where the prepack pays most, because the pair's forward is a long contraction (`K = 2048`) that the canonical body pays for in activation quantization and int8 decode on top of the same weight decode. The gradient contracts only `512`, so it is dominated by the weight stream and the epilogue, which the two families share - and where the prepack's remaining advantage comes from the decode itself, which the second pass of this record cut by a seventh.

## The two paired structures are not the same kernel

The directions fuse differently, and the second difference is forced by the arithmetic rather than chosen:
- forward pair: the bank is the low bit of the fastest grid axis. Both projections are independent products of the same activations, so `blockIdx.x & 1` selects the bank and `blockIdx.x >> 1` the written-axis panel. The two banks are co-scheduled tile by tile and read the same activation rows within moments of each other. One shared tile per stage is enough, so the body's LDS is unchanged from the single-projection forward. This mirrors the MMQ pair body's `pair_fast_x` layout for the same reason.
- gradient pair: both banks accumulate into one workgroup. `dX = dY0 @ W0 + dY1 @ W1` is one output, so the workgroup decodes both banks' tiles for the stage it is on and multiplies them into the same accumulators. That doubles the shared staging (`2 banks x STAGES x COLUMNS x K`), which is what fixes `k_stage 32` and two stages here: `2 x 2 x 64 x 32 x 2 B = 16,384 B`, exactly the eight-workgroup budget. The alternative the single-projection direction could use - one workgroup per bank writing two halves and a separate add pass - costs an extra read and write of the whole gradient (`1.1 GB` at batch 16), which is several times the kernel.

| body | VGPR | SGPR | resident waves | LDS | B16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| pair forward, `k_stage 32`, 3 stages, swizzle 8, grain 2 | 180 | 28 | 8 | 12,288 B | 42.56 ms |
| pair gradient, `k_stage 32`, 2 stages, swizzle 8, grain 4 | 184 | 28 | 8 | 16,384 B | 36.81 ms |
| MMQ pair gradient (same session) | 196 | - | - | 27,648 B | 38.18 ms |

The gradient's body ends the pass with fewer registers than it started with (`184` against `190`) and a faster kernel, because the wide decode below replaced two half-slot units per thread with one whole slot and lets the two banks be decoded by different halves of the workgroup.

## Geometry and layout screens

Paired log-time screens at `(262144)` with sixteen matched samples per arm, every candidate checked against the reference first. Reference body is the deployed row of its direction. The first two tables are the pass that built the pair. The third is the re-screen the second pass ran after the body changed.

Forward pair, first pass:

| candidate | TFLOPS | vs deployed |
| --- | ---: | ---: |
| `k32 s3 swizzle 8 grain 2` (deployed) | 25.75 | - |
| `k32 s3 swizzle 8 grain 0` | 25.16 | `+2.3 %` |
| `k32 s3 swizzle 8 grain 4` | 25.19 | `+2.2 %` |
| `k32 s2 swizzle 8 grain 4` | 24.19 | `+6.4 %` |
| `k64 s2 swizzle 8 grain 4` | 24.19 | `+6.4 %` |
| `k64 s2 swizzle 16 grain 3` (first build) | 23.37 | `+10.2 %` |
| `k32 s3 swizzle 4 grain 4` | 22.90 | `+12.4 %` |
| `k64 s3 swizzle 16 grain 3` | 22.56 | `+14.1 %` |
| `k32 s3 swizzle 16 grain 3` | 20.38 | `+26.4 %` |
| `k32 s4 swizzle 16 grain 3` | 20.17 | `+27.7 %` |

Gradient pair, first pass:

| candidate | TFLOPS | vs deployed |
| --- | ---: | ---: |
| `k32 s2 swizzle 4 grain 4` (first build) | 27.78 | - |
| `k32 s2 swizzle 8 grain 4` | 27.26 | `+1.9 %` |
| `k32 s2 swizzle 4 grain 0` | 27.00 | `+2.9 %` |
| `k32 s2 swizzle 4 grain 6` | 26.83 | `+3.5 %` |
| `k32 s2 swizzle 8 grain 6` | 26.73 | `+3.9 %` |
| `k32 s2 swizzle 4 grain 2` | 25.18 | `+10.3 %` |
| `k32 s3 swizzle 8 grain 4` | 25.19 | `+10.3 %` |
| `k32 s2 swizzle 16 grain 4` | 23.08 | `+20.4 %` |
| `k32 s2 swizzle 16 grain 3` | 21.20 | `+31.0 %` |
| `k64 s2 swizzle 8 grain 4` | 21.09 | `+31.7 %` |

The chunk and the grain are the same knob they were in the single-projection record - the four- and eight-value chunks with a folded row hash win, sixteen does not - but the pair's best geometries are the ones the single-projection shapes reject: `k_stage 32` for the forward, where the single-projection forward wants 64, and two stages for the gradient, where the single-projection wants three. The reason is the inverted contraction: the pair's forward contracts `2048` and its gradient `512`, so the forward wants the cheap stage and as many as fit while the gradient wants the shortest loop it can get without spending its shared-memory budget.

The re-screen after the second pass's body change, again at `(262144)`:

| direction | candidate | TFLOPS | vs deployed |
| --- | --- | ---: | ---: |
| forward | `k32 s3 swizzle 8 grain 2` (deployed) | 25.48 | - |
| forward | `k32 s3 swizzle 8 grain 3` | 25.10 | `+1.5 %` |
| forward | `k32 s3 swizzle 8 grain 6` | 25.01 | `+1.9 %` |
| forward | `k32 s3 swizzle 8 grain 4` | 24.97 | `+2.1 %` |
| forward | `k32 s3 swizzle 8 grain 0` | 24.96 | `+2.1 %` |
| forward | `k32 s3 swizzle 4 grain 2` | 22.71 | `+12.2 %` |
| gradient | `k32 s2 swizzle 8 grain 4` (deployed) | 28.98 | - |
| gradient | `k32 s2 swizzle 8 grain 0` | 28.82 | `+0.6 %` |
| gradient | `k32 s2 swizzle 8 grain 6` | 28.82 | `+0.6 %` |
| gradient | `k32 s2 swizzle 4 grain 0` | 28.51 | `+1.7 %` |
| gradient | `k32 s2 swizzle 4 grain 4` (first build) | 28.27 | `+2.5 %` |
| gradient | `k32 s2 swizzle 4 grain 2` | 26.45 | `+9.6 %` |

So the gradient moved from a four-value chunk to an eight-value one, worth `2.5 %`, and the forward's layout survives unchanged. The gradient also keeps `grain 4`: with a chunk of eight values the folded row hash has more to gain and less to lose than it did at four, which is why the same knob that was `+1.9 %` behind in the first pass is the winner in the second.

## Where the second pass went, and why it stopped

The first pass left the gradient `3.3 %` behind the canonical body at batch 16, so the second pass started from a profile rather than from a guess. Three numbers set the agenda, all measured at `(262144)` on the forward pair:
- A decode ablation. Replacing the decode's arithmetic with a constant - keeping the tile stores, the scale load, every multiply and every barrier - moves the forward from `25.48` to `33.06` TFLOPS. The decode's arithmetic is `30 %` of the kernel.
- An activation-load ablation. Returning from the fragment load without issuing it moves the same kernel to `30.97` TFLOPS. The activation path is another `18 %`.
- The instruction budget. Per iteration of the forward's inner loop the body issues `64` decode stores, `32` shared fragment reads, `16` activation vector loads and `16` multiply instructions. The decode is the largest single block, and its sign handling is `48` of its roughly `96` instructions per sixteen values.

The one durable win came from that last line. A fused pair's stage carries sixty-four slots per bank, so a unit of a whole slot - thirty-two values instead of sixteen - lands exactly one unit per thread when the two banks are split across the workgroup's half. The unit's place in the stage, its tile offset and its scale index are then computed once per thirty-two values, each thread decodes one bank only, so the two decodes stay independent, and the gradient gains `1.7 %` at batch 16 with `184` registers instead of `190`.

Everything else the profile suggested was measured and rejected:

| idea | measurement | verdict |
| --- | --- | --- |
| Sequential bank passes: one bank's tile resident, the contraction run twice into the same accumulators | `k32 s3` `22.45` TF, `k64 s2` `24.43` TF | `+14 %` to `+37 %` worse. The fused pair's doubled staging is not what costs it anything. Half the shared memory buys nothing and the second pass over the activation re-reads what the first pass already had. |
| More m-tiles (the decode per multiply halves) | forward `mt4 k32 s3` `20.74`, `mt4 k32 s3` diet `20.56`, `mt4 k64 s3 nt2` `18.06`. Gradient `mt4 k32 s2` `26.63`, `mt4 k64 s2 nt2` `20.87` | `+4 %` to `+41 %` worse. `mt4` needs `128` accumulator registers, so the body lands at five or six resident waves and loses more to occupancy than it gains from the decode. |
| A wider workgroup: `threads 256`, which decodes one weight tile for twice the rows with unchanged accumulators | forward `k32 s3` `20.14`, `k64 s3` `21.34`, `k32 s2` `19.11` | `+19 %` to `+33 %` worse. Two workgroups per compute unit overlap barriers far worse than four, and a barrier over eight waves costs more than the halved decode saves. |
| Decoding two banks in one pass to share the unit's geometry | forward `25.48`, gradient `26.89` | `+1.1 %` and `+3.3 %` worse. Two smaller independent decode blocks schedule better than one merged one. The saved arithmetic is not on the critical path. |
| Vectorising the activation fragment load | forward `26.09` (from `25.75`) | Already vectorised: the body emits sixteen-byte activation loads without help. The apparent gain was alignment luck and it cost the single-projection forward a resident wave. |
| Multiply before decode in the three-stage loop, so the multiplies cover the shared-store latency | forward `23.48` | `+8 %` worse. The barrier wants the stores already drained. Issuing multiplies first only delays the tile the next iteration reads. |
| A packed `f32` to `bf16` conversion and a packed sign, so a pair of values costs one conversion | does not compile | `v_cvt_pk_bf16_f32` is not supported on `gfx1151`, which is also why the compiler expands the scalar conversion into a compare and a select. This closes the decode's conversion and sign packing. |
| A bigger written tile, to cut the activation traffic which falls as `1 / COLUMNS` | - | Closed by the accumulator file: `n_tiles 8` at `mt2` needs `128` registers, and every shape that halves the activation traffic lands at five to seven waves, which the `mt4` rows above measure as a loss. |

The pass therefore ends where the arithmetic says it should: the decode is `30 %` of the forward and its per-value cost is three VALU operations for the sign, one for the magnitude conversion, one for the scale and one to store, and the activation path is `18 %` of a stream that every workgroup re-reads. Both are bounded by the accumulator file - the decode by the m-tiles it allows, the activation traffic by the written tile - and the accumulator file is bounded by eight resident waves.

## Test and benchmark infrastructure

The paired row is a first-class member of the MMB category, and the machinery it shares with the MMQ family is shared rather than duplicated:
- Category. `tools/configs/mmb_catalog.json` carries one row per (operation, quant, shape). Since the IQ2_XXS pass a key may also carry a second row that serves part of the batch range (`rows_min`/`rows_max`), with the batch-free row as the fallback, which is the same per-batch routing the MMQ catalog does with its row-tile suffixes. `select_mmb_kernel` takes the row count when the caller has one. The paired operations are `GroupedForwardPair` and `GroupedBackwardPair`, the same names the MMQ catalog uses, and the category module (`tools/mmb_kernels.py`) derives each row's `pair` flag from the operation so a row cannot disagree with its own name. Half of a key is not legal without a batch-free row to serve the rest, and two partial rows may not overlap. Both are checked in `mmb_table()`. `select_mmb_kernel` keys on the operation, so `(GroupedForwardPair, IQ2_S, 512, 2048)` and `(GroupedForward, IQ2_S, 2048, 512)` are different rows of one table.
- Prepack. The pair is two banks of the existing permutation, `prepack_experts` applied per projection, so the byte count is unchanged and `unpack` is the same inverse per bank.
- Launch. The launch module - `tools/mmb_hip.py` when this pass ran, and `tools/mmb_hip_launch.py` now - gains `InstalledMmbPairKernel`, whose `launch_forward` and `launch_backward` take the two banks and the outputs in the argument order the MMQ pair bodies use. `launch_plan` derives the grid from the operation: the paired forward doubles the fastest axis, the fused gradient does not. The public launch is the native operator `_grouped_mmb_pair_launch`, which resolves the same geometry from the generated record.
- ABI. `GROUPED_MMB_PAIR_FORWARD_ABI` and `GROUPED_MMB_PAIR_BACKWARD_ABI` live beside `GROUPED_MMB_ABI` in `tools/mmq_abi.py`, which is the single owner of the launch signatures. The public launch is a native operator and packs nothing in Python.
- Row-task bank. The pair reuses the row-task setup kernel and the bank's layout unchanged: both projections share the route, so the device task bank is the same one. The setup is `RowTaskSetup` in `tools/mmq_hip_row_task.py` for the direct tier, and the same artifact launched from C++ for the public one.
- Benchmark. `~/tmp/torch-ggml-ops/qwen4_fwd/mmb_pair.py` drives `tools/workload_data.prepare_input`, `bench/benchmark_baseline.prepare_baseline` and `bench/benchmark_common.measure`, the same protocol and the same AITER control the MMQ records use, and it carries a `--compare-mmq` arm that times the deployed MMQ pair row in the same process. The workload side of that - the case registry, the route sampling and the input materialization - lives in `tools/workload_cases.py`, `tools/workload_routes.py` and `tools/workload_data.py`, so the driver, the records' harnesses and the correctness tests share it without either of them importing the other.
- Tests. `tests/test_mmb_kernels.py` is new and is a device test: both directions of the single-projection row and both directions of the pair are launched over a real route bank and compared with the float32 product of the same route's dequantized weights, plus the launch-plan geometry and the category's key set. `tests/test_mmb_prepack.py` pins the byte budget, the exact inverse and the deployed layouts.
- One mapping, two callers. `mmb_config` in `tools/mmq_hip_kernel_spec.py` turns a catalog row into the wrapper configuration, and both the build and the layout test go through it, so a knob that reaches the rendered kernel in one place reaches it in the other. That test caught two knobs which had been read from the table and never rendered.
- The body is the row's. The renderer used to pick the body from the direction and the bank count, so a row that named a different body still rendered the standard one. It now renders `config.body` and only refuses a name whose direction disagrees with the row's, which is what lets the sequential variant below exist as a candidate without any code path outside the header.
- Candidates do not touch the deployed table. `MMB_EXTRA_CATALOG` names a second table. The build and the screens read it on top of the deployed one and the selector never sees it, so a candidate cannot be deployed by accident and the deployed table stays four rows wide. Every table in this record came from that mechanism.
- The row tile is derived, not assumed. `MmbKernel.row_tile` is the body's waves times its m-tiles times sixteen, and the launchers, the harnesses and the tests read it from there. It was a constant `128`, which would have silently half-idled any body whose workgroup covers more rows - the `threads 256` rows above are exactly that shape.

The tracked tool can also compare the two families against each other in one process, which is the strongest form of the MMQ comparison this record makes:

```text
python -m bench.benchmark --operation GroupedBackwardPair --model-family qwen \
    --implementation hip --implementation mmb --expert-prior qwen-learned \
    --repeats 10 --case ggbpair_470be6ff9e23a91c --output report.json
```

At all three batches that prints `4.905/12.352/38.175 ms` for the canonical body against `4.595/11.449/36.914 ms` for the prepacked one, so the prepacked gradient is `6.7 %`, `7.9 %` and `3.4 %` faster. The same command shape on the pair forward gives `6.215/17.180/60.674 ms` against `5.132/12.725/42.564 ms`, which is `17 %`, `26 %` and `30 %` faster.

Running the canonical pair forward through `bench/` needed two repairs, and both are inconsistencies the prepacked family does not have:
- The paired forward expressed row-task two ways. The forward pair was one module with optional `expert_indices` / `expert_offsets` / `tasks` arguments, while the paired backward is two classes, one per ownership. The shared launcher therefore passed the task bank in the backward pair's slot - the forward module read it as the route indices - so the row-task forward never launched through `bench/` at all. It is now `InstalledGroupedForwardPairBankKernel` (route form) and `InstalledGroupedForwardPairRowTaskKernel` (task form), the factory selects on ownership exactly as the paired backward's does, and every row-task call in the launcher names the bank (`tasks=`) instead of placing it, so no operand slot can swallow it again.
- The expert bound came from the route, not the bank. The row-task setup kernel drops every group whose id is at or above `num_experts`, and the launcher passed the group count. A benchmark route is full length, so `bench/` was never affected. The compacted route the deployment runner and the correctness tests use names eight groups with ids up to 19, so four groups - half the rows - were silently dropped there. The bound is now a field of the row-task workspace (`allocate(..., expert_bound=...)`), the setup launch reads it from there, and it rejects a route whose highest id exceeds it. `tests/test_public_deployment_correctness.py` grew a `hip` arm over one key per routed operation, which is the coverage that would have caught this: that file had only ever exercised the registered operator.

## The decode pass

The two changes recorded in `grouped_mmb_iq2_s.md` - the NaN-free packed bf16 conversion and the layout the wider store asks for - moved this record's rows by `-3.0 %` to `-4.0 %` at every batch in both directions, in the same-session alternating A/B described there, and the same pass re-measured the canonical MMQ body beside them. The whole table above is one session, so the `MMQ/mmb` column is now a same-session ratio and reads `1.08-1.47x` where the record's first pass measured `1.03-1.43x`: the prepacked body kept moving and the canonical one did not. That gradient column is the interesting one, because it is the pair where the canonical body came closest - `1.034x` at batch 16 when this record was written, `1.082x` now.

The layout screens that came with the pass leave this record's rows alone: the paired forward keeps `swizzle 8 grain 2` (`+2.8 %` for grain 4, `+28 %` for `swizzle 16`) and the paired gradient keeps `swizzle 8 grain 4` (`+3.4 %` for grain 3, `+4.8 %` for grain 6).

## What is left

The pair forward's `25.83` TF at batch 16 is the highest number this family produces at any shape, and the gradient's `29.79` the second, so the pair rows are no longer where this family's time is easiest to win. The nine-fold list above is what the profile offered and what measurement closed: every one of them is a way to hand the decode more values per multiply or the activation stream fewer re-reads, and every one of them pays for it in resident waves or in accumulator registers.

What the numbers leave open is narrower than what the first pass left open, and it is all in the decode:
- A per-value cost below three VALU operations for the sign. A pair costs five instructions to mask and one to apply, against two predicates and two selects per value today. What blocks the packed form is the missing `v_cvt_pk_bf16_f32`. On a target that has it, the same change would take the decode from six instructions per value to four and the forward from `25.8` to about `28` TF.
- A cheaper conversion. The body's `__float2bfloat16` expands to a float compare and a select because the target has no conversion instruction, so the sixteen values of a unit spend several instructions on NaN handling. A manual round-to-nearest-even in integer space is a candidate, and would trade two instructions for four.
- A tiled-activation producer. This family does not own one, and the activation path is `18 %` of the forward, so a producer that wrote a k-major or fractally tiled copy of the activation would pay for itself at batch 16 and lose at batch 1. That is the same trade the single-projection records priced and declined.

Provenance: `/tmp/bench_pf.log` and `/tmp/bench_pb4.log` (tracked protocol, baseline), `/tmp/bench_pf2.log` and `/tmp/bench_pb5.log` (tracked protocol, `hip` beside `mmb`), `/tmp/pair_table_v3.log` (the pair harness at ten partitions and ten repeats), `~/tmp/torch-ggml-ops/qwen4_fwd/pair_screen_v1.txt`, `cand_pair_v1.json`, `cand_pair_t256.json`, `cand_layout_v2.json`, and the ablations in `/tmp/abl_pair.log` and `/tmp/abl_a_f.log`.
