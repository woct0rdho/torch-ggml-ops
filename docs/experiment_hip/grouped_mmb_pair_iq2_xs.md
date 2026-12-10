# HIP MMB Prepacked Pair IQ2_XS Experiment

## Scope

This record covers the MMB implementation family on the fused routed IQ2_XS gate/up projection pair of Qwen4-35B-A3B: decoder layers 24-31, whose `ffn_gate_exps` and `ffn_up_exps` are separate `(256, 512, 2048)` tensors, forward and input gradient. The shapes are `2 x (R,512,2048)` at `R = 16384 / 65536 / 262144`, the routed rows of the `qwen4-35b-learned` law at physical B1/B4/B16, and the key serves that family alone.

Every row is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md` (DPM pinned at `2500 MHz`, EC performance). Prepacking happens once per case inside the launcher and never inside a timed region.

## Final kernel result

| Batch | Logical shape | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `2 x (16384,512,2048)` | forward | 4.122 | 16.67 | 2.604x | `grouped_mmb_pair_forward_iq2_xs_n512_k2048_mt1` |
| 4 | `2 x (65536,512,2048)` | forward | 12.414 | 22.14 | 1.869x | `grouped_mmb_pair_forward_iq2_xs_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | forward | 42.633 | 25.79 | 1.511x | `grouped_mmb_pair_forward_iq2_xs_n512_k2048` |
| 1 | `2 x (16384,512,2048)` | input gradient | 4.062 | 16.92 | 1.842x | `grouped_mmb_pair_backward_iq2_xs_n512_k2048` |
| 4 | `2 x (65536,512,2048)` | input gradient | 11.012 | 24.96 | 2.000x | `grouped_mmb_pair_backward_iq2_xs_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | input gradient | 36.469 | 30.15 | 2.075x | `grouped_mmb_pair_backward_iq2_xs_n512_k2048` |

`AITER/mmb` is a speed ratio, so a value above one means the prepacked kernel is the faster one: the control's time over the prepacked kernel's, as a matched-partition paired ratio inside one run at the pinned clock, ten route partitions per case and ten repeats over two blocks.

Both directions beat two predecoded BF16 AITER GMM calls at every batch, by `1.49-2.69x` forward and `1.88-1.94x` gradient. The forward's ratio falls as the batch grows because the control's own efficiency grows with it, which is the same shape of curve every record in this family reports.

Against the two sibling formats at the same geometry, the gradient is the interesting comparison: `29.48` TFLOPS here against `29.79` for IQ2_S and `30.52` for IQ2_XXS at batch 16, and the forward `25.90` against `25.83` and `26.24`. The ordering follows the weight stream - an IQ2_XXS block is 66 bytes per 256 values, an IQ2_XS block 74 and an IQ2_S block 82 - because the decode reads the weight bytes and the rest of the body is identical between the three. That the three land within `4 %` of each other in both directions is also the sign that none of them is losing to its own format's decode. The differences are the bytes.

## The prepack: the same split tile as the down projection

The layout is the one `grouped_mmb_iq2_xs.md` derives, because the format and not the direction decides it: a tile is sixteen weight rows of one thirty-two value group, a group is four sixteen-bit words (nine grid-index bits and a seven-bit sign code each) plus a scale byte that the block keeps eight bytes away, and a nine-byte row would misalign every multi-byte read. So the tile is a strip of sixteen rows of words (128 B) followed by a strip of sixteen scale bytes (16 B) - `144` bytes, which is nine bytes a row, exactly the canonical count.

| | IQ2_XS |
| --- | ---: |
| block | 74 B / 256 values |
| a thirty-two value group | 8 B of words plus a scale byte 8 B away |
| tile | 128 B of words + 16 B of scales = 144 B |
| `d` plane | one `uint16` per 256 values |

For this shape the tile count is `(512/16) x (2048/32) = 2,048` per expert, so one expert's `q_plane` is `294,912` bytes and a two-bank routed prepack is `2 x 512 x 2048/256 x 74 = 606,208` bytes, which is exactly the canonical size. `unpack_iq2_xs` is the exact inverse and one copy serves both directions. The decode is `decode_iq2_xs_group_16` applied to permuted bytes, so the values are bit-identical to the canonical decode of the same weights.

Nothing about the pair needed a different layout. The pair differs from the down projection in which axis is written and in staging two banks, and both of those are the body's business: the shared tile holds decoded bf16 values and its geometry is the same at either orientation.

## Geometry and screens

The deployed rows start from the IQ2_S pair winners at this geometry, because the decoded values, the shared tile, the accumulators and the staging are identical between the formats. The screens at `(262144)` with sixteen matched samples per arm confirm that this is the optimum, each candidate checked against the reference first.

Forward pair, `n_tiles 4`, two m-tiles per wave:

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k32 s3 swizzle 8 grain 2` (deployed) | 41.354 | 26.59 | - |
| `k32 s3 swizzle 8 grain 0` | 43.550 | 25.25 | `+5.3 %` |
| `k32 s3 swizzle 8 grain 3` | 43.655 | 25.19 | `+5.6 %` |
| `k32 s3 swizzle 8 grain 4` | 43.887 | 25.05 | `+6.1 %` |
| `k32 s4 swizzle 8 grain 2` | 45.218 | 24.32 | `+9.3 %` |
| `k32 s2 swizzle 8 grain 2` | 45.373 | 24.23 | `+9.7 %` |
| `k32 s3 swizzle 4 grain 2` | 47.744 | 23.03 | `+15.5 %` |
| `k64 s2 swizzle 8 grain 2` | 51.274 | 21.44 | `+24.0 %` |
| `mt1 k32 s3 swizzle 8 grain 2` | 51.337 | 21.42 | `+24.1 %` |
| `mt1 k64 s2 swizzle 8 grain 2` | 61.983 | 17.74 | `+49.9 %` |

Gradient pair, `n_tiles 4`, two m-tiles per wave:

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k32 s2 swizzle 8 grain 4` (deployed) | 37.984 | 28.95 | - |
| `k32 s2 swizzle 8 grain 0` | 39.240 | 28.02 | `+3.3 %` |
| `k32 s2 swizzle 8 grain 6` | 39.669 | 27.72 | `+4.4 %` |
| `k32 s2 swizzle 4 grain 4` | 40.836 | 26.93 | `+7.5 %` |
| `k32 s3 swizzle 8 grain 4` | 42.967 | 25.59 | `+13.1 %` |
| `k64 s2 swizzle 8 grain 4` | 51.156 | 21.49 | `+34.7 %` |
| `mt1 k32 s2 swizzle 8 grain 4` | 53.824 | 20.43 | `+41.7 %` |

Every knob holds the value the IQ2_S pair record chose, and by a wider margin than there, which is the same conclusion the IQ2_XXS pair record reached: the format changes the bytes the decode reads, not the geometry that suits the shape.

### The small batch takes the narrow tile

The one deployment difference from IQ2_S is the row tile at batch 1, and it is the same rule the IQ2_XXS pair record needed. A 128-row workgroup is half empty when the route's experts are short, so a second row serves the small batch with one m-tile per wave:

| batch | `m_tiles_per_wave 2` (128 rows) | `m_tiles_per_wave 1` (64 rows) |
| ---: | ---: | ---: |
| 1 (`16384`) | 4.364 ms, 15.75 TF | 4.003 ms, 17.17 TF |
| 4 (`65536`) | 11.798 ms, 23.30 TF | 12.731 ms, 21.59 TF |
| 16 (`262144`) | 41.354 ms, 26.59 TF | 51.337 ms, 21.42 TF |

The narrow tile wins the small batch by `9.0 %` and loses the two larger ones by `7.9 %` and `24.1 %`, so `grouped_mmb_pair_forward_iq2_xs_n512_k2048_mt1` serves batches up to `65535` and the batch-free row serves the rest. The gradient does not split: its narrow tile is `18.11` against `19.11` TFLOPS at batch 1 (`5.5 %` worse) and worse still above, so one row serves all three batches. That is the same verdict the IQ2_XXS pair record reports for its own gradient.

## Correctness

`tests/test_mmb_kernels.py` is parametrized over every deployed prepacked row - operation, shape, quantization type and the law its key serves - and compares each against the float32 product of the same route's dequantized weights. The IQ2_XS pair rows reproduce it at `nrmse 1.659-1.661e-3`, the value every prepacked row at this geometry reports, which is what a byte permutation of the same canonical blocks has to give. `tests/test_mmb_prepack.py` pins the format's byte budget, its exact inverse and its `144`-byte split tile.

One variant of the decode was measured and rejected: reading a whole eight-byte group per unit instead of four bytes per half. It costs the forward `4.4 %` and produces wrong values in the fused gradient at large routes, so the per-half load stays.

## Deployment

The pair key had no public case before this pass because it had no MMQ record, and the case enumeration now covers that case properly: the prepacked table declares a key's batch sizes, one case is enumerated per batch rather than per row, and each case carries the symbol the launch resolves for that batch. That last point is what makes a batch-split key come out right: `GroupedForwardPair IQ2_XS` at batch 1 names the `_mt1` row and the two larger batches name the shape-wide one, so the case list and the launch agree by construction.

Sharing a shape with the other two formats is a property of the key, not of the case: `(GroupedForwardPair, IQ2_S, 512, 2048)` is served by both families and takes its row counts from the MMQ deployment, while `IQ2_XS` at the same geometry is prepacked-only and declares its own. The device test and the bench both treat them identically.

## The decode pass

The conversion and the layout work recorded in `grouped_mmb_iq2_s.md` moved this type's paired rows by `-3.0 %` to `-4.0 %` at every batch in both directions (three alternating arms in one session, `--repeats 6 --blocks 2`), and its layout screen says the paired rows keep `swizzle 8 grain 2` forward and `swizzle 8 grain 4` backward: re-screening grain 3 and 6 on the gradient costs `3.4 %` and `4.8 %`, and grain 4 on the forward costs `2.8 %`. The table above is one session with its own AITER control. At `16384` it carries the narrow-tile row the batch rule selects.

## What is left

IQ3_XXS is now deployed as well, as `grouped_mmb_iq3_xxs.md`: the down projections of decoder layers 32-39, eight layers, `(2048, 512)`, a 98-byte block with four-value grid entries and a scale nibble per thirty-two values. With that record the four expert types of this checkpoint all have a prepacked kernel, and the shapes and the body are the same in every case.

What is left in this family is not a type but a question of value: the forward's small batch is the only row where the narrow tile wins, and whether the single-projection keys want the same rule is the next thing to measure - at this geometry they do not.

Provenance: `/tmp/bench_xsp_f.log` and `/tmp/bench_xsp_b.log` (the tracked protocol, prepacked against two AITER calls), `/tmp/cxp_f.log`, `/tmp/cxp_b.log`, `/tmp/xsp_f_b1b.log`, `/tmp/xsp_f_b4b.log`, `/tmp/xsp_b_b1b.log` (the screens), and `~/tmp/torch-ggml-ops/qwen4_fwd/cand_xs_pair_v1.json` (the screening table).
