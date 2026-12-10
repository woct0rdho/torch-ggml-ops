# HIP MMB Prepacked Pair IQ2_XXS Experiment

## Scope

This record covers the MMB implementation family on the fused routed IQ2_XXS gate/up projection pair of Qwen4-35B-A3B: both projections in one launch over the same route bank, forward and input gradient. The shapes are the Qwen decoder pair geometry, `2 x (R,512,2048)` at `R = 16384 / 65536 / 262144`, which is the second half of `grouped_mmq_fwd_pair_iq2_xxs.md` and `grouped_mmq_bwd_pair_iq2_xxs.md`, and the same three shapes the IQ2_S pair record covers for the Qwen family.

The route law is the case's own: these keys serve the `qwen4-35b` family alone, so every row here runs under `qwen4-35b-learned`. The IQ2_S pair record runs under `qwen-learned` because its keys serve `qwen` and `qwen4-35b` and the `qwen` law is the one that record declares. Both records take the family from the deployment case rather than naming a law in the harness, which is what makes the choice auditable rather than a convention.

Every row is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md` (DPM pinned at `2500 MHz`, EC performance). Prepacking happens once per case inside the launcher and never inside a timed region.

## Final kernel result

| Batch | Logical shape | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | MMQ TFLOPS | MMQ/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `2 x (16384,512,2048)` | forward | 4.125 | 16.66 | 2.728x | 13.94 | 1.195x | `grouped_mmb_pair_forward_iq2_xxs_n512_k2048_mt1` |
| 4 | `2 x (65536,512,2048)` | forward | 12.408 | 22.15 | 1.903x | 20.27 | 1.093x | `grouped_mmb_pair_forward_iq2_xxs_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | forward | 42.403 | 25.93 | 1.506x | 22.81 | 1.137x | `grouped_mmb_pair_forward_iq2_xxs_n512_k2048` |
| 1 | `2 x (16384,512,2048)` | input gradient | 4.321 | 15.90 | 1.865x | 14.26 | 1.116x | `grouped_mmb_pair_backward_iq2_xxs_n512_k2048` |
| 4 | `2 x (65536,512,2048)` | input gradient | 10.564 | 26.02 | 2.069x | 22.98 | 1.132x | `grouped_mmb_pair_backward_iq2_xxs_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | input gradient | 35.221 | 31.22 | 2.152x | 27.74 | 1.126x | `grouped_mmb_pair_backward_iq2_xxs_n512_k2048` |

Every ratio is a speed ratio, so a value above one means the prepacked kernel is the faster one: `AITER/mmb` is the control's time over the prepacked kernel's, and `MMQ/mmb` is the canonical pair body's time over it. `AITER/mmb` is the paired ratio inside the run against two AITER GMM calls and `MMQ/mmb` the paired ratio inside the run that carries the deployed MMQ pair body beside the prepacked one. Both runs use the pinned clock, ten route partitions per case and ten repeats over two blocks, and the two arms of each ratio share the route bank.

The prepacked pair is faster than the canonical pair at all six rows: `1.10x`, `1.06x` and `1.12x` on the forward and `1.08x`, `1.09x` and `1.04x` on the gradient. The controls reproduce their records: the canonical forward measures `15.39/21.49/23.53` where `grouped_mmq_fwd_pair_iq2_xxs.md` records `14.86/20.20/22.84`, and the canonical gradient measures `16.14/24.32/29.25` where `grouped_mmq_bwd_pair_iq2_xxs.md` records `14.55/23.05/28.06`.

The prepacked pair is also faster than its IQ2_S sibling at the same shape, by `3.5 %` on the forward and `3.2 %` on the gradient at batch 16 (`26.24` against `25.83`, `30.39` against `29.79`). That is the weight's size, not the kernel: an IQ2_XXS block is 66 bytes per 256 values against 82, so a workgroup decodes twenty percent fewer bytes for the same values, and the decode is where both formats spend most of their instructions.

## Does this format need its own prepack layout?

It needs a prepack, and it needs a simpler one than IQ2_S.

The reason to prepack is not the byte count, it is what a wave touches. A decode unit is one thirty-two value group of one weight row, and a tile is sixteen of them. In the canonical block layout one group is eight contiguous bytes, but consecutive weight rows are a whole block row apart - `66 * in/256 = 528` bytes at `in = 2048` - so a wave that decodes sixteen tile rows issues sixteen loads into sixteen different sectors, each one using eight of its thirty-two bytes. The prepack gathers sixteen groups into one 128-byte tile, so the same sixteen loads are two sectors wide and every byte of them is used. That is the same mechanism that paid `24-42 %` in the IQ2_S record, and it is why the forward's decode is the largest single term in this kernel's cost.

The layout that results is the IQ2_S tile with a narrower row:

| | IQ2_S | IQ2_XXS |
| --- | ---: | ---: |
| block | 82 B / 256 values | 66 B / 256 values |
| one thirty-two value group | 10 B, gathered from three block fields | 8 B, contiguous in the block |
| tile | 16 rows x 32 values | 16 rows x 32 values |
| tile row | `qs[8g:8g+8] \| qh[g] \| scales[g]` | `qs[4g:4g+8]` |
| tile bytes | 160 | 128 |
| `d` plane | one `uint16` per 256 values | one `uint16` per 256 values |

So the prepack is the same shape of permutation and, for this format, a copy of whole groups: the `q_plane` is `[n/16][k/32][16][8]` and the `d` plane is unchanged. The bytes are the canonical ones, the count is preserved exactly (`540,672` bytes per bank at `512x2048`, against `671,744` for IQ2_S), and `unpack_iq2_xxs` is the exact inverse. One copy still serves both directions, and the decode is `decode_iq2_xxs_group_16` applied to permuted bytes, so the values are bit-identical to the canonical decode of the same weights.

Two layout variants were considered and not taken. A sixty-four value tile row (two groups, 16 B) would make the gradient's decode one sixteen-byte load per row instead of two eight-byte ones, at the cost of a second tile shape in the same body and no measured gain to justify it. Widening the row to duplicate the scale byte beside each half's four bytes would cost twenty-five percent more weight bytes, which the prepack may not do.

The body itself is shared with IQ2_S: `csrc/mmb/grouped_mmb.cuh` gained a format trait (`mmb_format<QUANT>`) that supplies the tile row width and the decode, and the catalog row's body name selects it, so the body, the launch plan, the ABI and the prepack plumbing are the ones the IQ2_S pair record already deployed. The qualification `MmbKernel` gained is that a row's body must name its quant type, which is checked when the table loads. The row's direction and its bank count are derived from the operation rather than read from a field, so a row cannot disagree with its own name.

The second format is also why the row no longer has defaults for any knob that changes the code object - a row that forgot `stages` used to build a different kernel than the one it documented. The header also carries the two single-projection IQ2_XXS wrappers beside the paired ones, symmetric with the IQ2_S set and unused: no single-projection IQ2_XXS key is deployed, so no code object is built for them.

## Geometry and screens

The deployed rows start from the IQ2_S winners, because the decoded values, the shared tile and the accumulators are identical between the formats. Only the bytes the decode reads change. That turned out to be the right start, so the screens below are mostly confirmations at `(262144)` with sixteen matched samples per arm, each candidate checked against the reference first.

Forward pair, `k32 s3`, `n_tiles 4`, two m-tiles per wave:

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `swizzle 8 grain 2` (deployed) | 41.116 | 26.74 | - |
| `swizzle 8 grain 0` | 43.342 | 25.37 | `+5.4 %` |
| `swizzle 8 grain 3` | 43.371 | 25.35 | `+5.5 %` |
| `swizzle 8 grain 4` | 43.407 | 25.33 | `+5.6 %` |
| `swizzle 4 grain 2` | 44.940 | 24.47 | `+9.3 %` |
| `k32 s2` | 44.915 | 24.48 | `+9.2 %` |
| `k32 s4` | 44.471 | 24.72 | `+8.2 %` |
| `k64 s2` | 47.139 | 23.33 | `+14.7 %` |

Gradient pair, `k32 s2`, `n_tiles 4`, two m-tiles per wave:

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `swizzle 8 grain 4` (deployed) | 35.775 | 30.73 | - |
| `swizzle 8 grain 0` | 37.809 | 29.08 | `+5.7 %` |
| `swizzle 8 grain 6` | 38.063 | 28.89 | `+6.4 %` |
| `swizzle 4 grain 4` | 39.005 | 28.19 | `+9.0 %` |
| `k32 s3` | 42.178 | 26.07 | `+17.9 %` |
| `k64 s2` | 50.355 | 21.84 | `+40.8 %` |

Every knob holds the value the IQ2_S record chose, and by a wider margin than there: the eight-value chunk with a folded row hash, three stages for the forward and two for the gradient.

### The row tile is a batch rule

The one place where this format's deployment differs from IQ2_S is the row tile, and it is not a property of the format. At batch 1 the route's experts are short enough that a 128-row workgroup is half empty, and the canonical forward body answers that with a 64-row tile (`..._j64`). Measuring the prepacked forward at both tile heights:

| batch | `m_tiles_per_wave 2` (128 rows) | `m_tiles_per_wave 1` (64 rows) |
| ---: | ---: | ---: |
| 1 (`16384`) | 4.649 ms, 14.78 TF | 4.047 ms, 16.98 TF |
| 4 (`65536`) | 11.859 ms, 23.18 TF | 12.436 ms, 22.10 TF |
| 16 (`262144`) | 41.464 ms, 26.52 TF | 48.563 ms, 22.64 TF |

The narrow tile wins the small batch by `14.9 %` and loses the two larger ones by `4.9 %` and `17.1 %`, so the key carries two rows and the launch picks by row count: `grouped_mmb_pair_forward_iq2_xxs_n512_k2048_mt1` serves batches up to `65535` and the batch-free row serves the rest. The IQ2_XXS pair key is the first MMB key to split its batch range, and the gradient does not: its narrow and wide tiles measure `17.06` against `16.95` TF at batch 1 and `26.69` against `21.45` at batch 4, so one row serves all three batches.

The mechanism is the category's, not this record's: a row may declare `rows_min` and `rows_max`, `select_mmb_kernel` resolves a key with a row count to the most specific row that serves it, a key may not carry a partial row without a batch-free row, and two partial rows may not overlap. That is the same per-batch routing the MMQ catalog expresses in its row-tile suffixes.

## Correctness

Every row reproduces the float32 product of the same route's dequantized weights: `1.662e-3` and `1.655e-3` for the forward's two outputs at batch 1 and `1.659e-3` at the two larger batches, `1.659e-3` for the gradient. Those are the IQ2_S record's own values for this shape, which is the expected outcome of a byte permutation: both formats decode the same canonical blocks, so the prepack cannot move the error.

`tests/test_mmb_kernels.py` runs every deployed row - both formats, both directions - through `build_mmb_launcher`, which is the same case-scoped path `bench/` times: the same catalog selection, the same prepack, the same row-task bank and the same argument order. It therefore checks the shipped launch rather than a copy of it, and `tests/test_mmb_prepack.py` pins the byte budget, the exact inverse, the dispatch on the quantization type and the batch split. `tests/test_bench_workloads.py` pins the other half of the contract: every deployed case is reachable from `bench/` under each of its families, every family has a law, and every declared quantization type is one the bench can quantize.

## Resources

| body | VGPR | SGPR | resident waves | LDS |
| --- | ---: | ---: | ---: | ---: |
| pair forward, `k32 s3`, `mt2`, `swizzle 8 grain 2` | 181 | 28 | 8 | 12,288 B |
| pair forward, `k32 s3`, `mt1`, same layout | 132 | 29 | 10 | 12,288 B |
| pair gradient, `k32 s2`, `mt2`, `swizzle 8 grain 4` | 184 | 28 | 8 | 16,384 B |
| MMQ pair gradient at this shape (same session) | 211 | 54 | 7 | 16,384 B |

The prepacked bodies are the same size as their IQ2_S siblings to within one register, which is the point: the format changes the bytes the decode reads, not the accumulators, the staging or the schedule. The narrow forward row is the exception the batch rule buys: one m-tile per wave halves the accumulators, and its `132` registers therefore admit ten resident waves instead of eight.

## The decode pass

The NaN-free packed conversion and the layout re-screen recorded in `grouped_mmb_iq2_s.md` moved this type's paired rows by `-3.4 %` to `-4.0 %` at every batch and in both directions, and the pass re-measured the canonical body in the same session, so the `MMQ/mmb` column above is a same-session ratio. It reads `1.09-1.20x` on the forward and `1.12-1.13x` on the gradient where this record first measured `1.06-1.12x` and `1.04-1.09x`.

Two details of the measurement are worth keeping. The batch-1 forward row is the narrow-tile row and its `MMQ/mmb` compares against the canonical body's `4.930 ms` measured against the wide prepacked row, which is the honest pairing because the canonical body has no narrow-tile form. Against the wide prepacked row the same two bodies are `4.911` and `4.930 ms`, i.e. `1.004x`, the closest either family has come to the canonical body at any batch. And the gradient's `1.13x` at batch 16 is the pair's widest margin, which is the opposite of the single-projection family, where the gradient is the weak direction.

## What is left

The two costs this record measured are the ones the IQ2_S pair record measured and closed: the decode's arithmetic, which is about thirty percent of the forward, and the activation stream, which is about eighteen percent. Neither is reachable from a different prepack layout, because both are bounded by the accumulator file rather than by the weight bytes - the same conclusion, and the same list of closed doors, as `grouped_mmb_pair_iq2_s.md`.

What this format adds is a cheaper decode per byte: one sixty-four-bit row load replaces the IQ2_S decode's separate byte reads, and the seven-bit sign codes cost two operations per eight values plus the parity, which is a fifth of a value's three-operation sign select. That is why the format is `3.5 %` faster at equal values and not the twenty percent the byte count alone would suggest.

Provenance: `/tmp/bench_xxs_f_h2.log`, `/tmp/bench_xxs_b_h2.log` (tracked protocol, `hip` beside `mmb`), `/tmp/bench_xxs_f2.log`, `/tmp/bench_xxs_b.log` (the AITER control), `/tmp/cx_f.log`, `/tmp/cx_b.log`, `/tmp/cx_mt1_f_16384.log`, `/tmp/cx_mt1_f_262144.log`, `/tmp/cx_f_b4.log`, `/tmp/cx_b_b1.log`, `/tmp/cx_b_b4.log` (screens), and `~/tmp/torch-ggml-ops/qwen4_fwd/cand_xxs_v2.json` (the screening table).
