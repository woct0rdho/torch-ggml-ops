# HIP MMB Prepacked IQ2_XS Experiment

## Scope

This record covers the MMB implementation family on the non-paired IQ2_XS projection of Qwen4-35B-A3B: the `ffn_down_exps` of decoder layers 0-23, one `(256, 2048, 512)` tensor per layer, forward and input gradient. The shapes are `(R,2048,512)` at `R = 16384 / 65536 / 262144`, the routed rows of the `qwen4-35b-learned` law at physical B1/B4/B16, and the key serves that family alone.

Every row is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md` (DPM pinned at `2500 MHz`, EC performance). Prepacking happens once per case inside the launcher and never inside a timed region.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `(16384,2048,512)` | forward | 2.121 | 16.20 | 1.534x | `grouped_mmb_forward_iq2_xs_n2048_k512` |
| 4 | `(65536,2048,512)` | forward | 5.722 | 24.02 | 1.497x | `grouped_mmb_forward_iq2_xs_n2048_k512` |
| 16 | `(262144,2048,512)` | forward | 19.198 | 28.64 | 1.529x | `grouped_mmb_forward_iq2_xs_n2048_k512` |
| 1 | `(16384,2048,512)` | input gradient | 2.768 | 12.41 | 1.070x | `grouped_mmb_backward_iq2_xs_n2048_k512` |
| 4 | `(65536,2048,512)` | input gradient | 7.399 | 18.58 | 1.092x | `grouped_mmb_backward_iq2_xs_n2048_k512` |
| 16 | `(262144,2048,512)` | input gradient | 24.908 | 22.07 | 1.200x | `grouped_mmb_backward_iq2_xs_n2048_k512` |

`AITER/mmb` is a speed ratio, so a value above one means the prepacked kernel is the faster one: it is the control's time over the prepacked kernel's, measured as a matched-partition paired ratio inside one run at the pinned clock, ten route partitions per case and ten repeats over two blocks.

Both directions beat two predecoded BF16 AITER GMM calls at every batch, by `1.35-1.49x` forward and `1.05-1.09x` gradient. Two things about that spread are the family's, not this type's. The forward is much the stronger direction, because its contraction is the 512-wide expert intermediate while its written axis is 2048, so a workgroup owns one expert's whole contraction and writes 32 written-axis panels. The gradient runs the same shape the other way and pays 64 contraction stages per workgroup for 8 written panels. And the AITER control's own efficiency grows with the batch, which is why the forward's ratio falls from `1.49x` to `1.35x` while its TFLOPS climbs from `17.0` to `27.6`.

Against the IQ2_S rows the same records deploy at the same shape, this type is `23 %`, `9 %` and `4 %` faster on the forward and `10 %`, `5 %` and `3 %` faster on the gradient. That is the block size, not the kernel: an IQ2_XS block is 74 bytes per 256 values against 82, so the decode reads ten percent fewer bytes for the same values, and neither body changes.

## The prepack: a split tile row

The prepack is needed for the reason it is needed in every record of this family, and the argument is about what a wave touches rather than about bytes. A decode unit is one thirty-two value group of one weight row. In the canonical block that group is four sixteen-bit words, and its scale byte sits at the end of the block, eight bytes past the group it belongs to. A tile is sixteen such rows. Without a prepack a wave reads sixteen rows that are a whole block row apart - `74 * in/256 = 148` bytes at `in = 512` - so each of the sixteen loads lands in its own sector and uses nine of its thirty-two bytes. The prepack gathers sixteen groups into one 144-byte tile, which is five sectors, and every byte of them is used.

The one thing this type changes is how the tile is laid out, and the reason is alignment:

| | IQ2_S | IQ2_XXS | IQ2_XS |
| --- | ---: | ---: | ---: |
| block | 82 B / 256 values | 66 B / 256 values | 74 B / 256 values |
| a thirty-two value group | 10 B, gathered from three block fields | 8 B, contiguous | 8 B of words plus a scale byte 8 B away |
| tile row | `qs[8g:8g+8] \| qh[g] \| scales[g]` | `qs[4g:4g+8]` | `qs[8g:8g+8]` then `scales[g]` |
| tile | 16 x 10 = 160 B | 16 x 8 = 128 B | 128 B of words + 16 B of scales = 144 B |
| `d` plane | one `uint16` per 256 values | same | same |

A nine-byte row would put every row after the first at an odd offset, and the decode reads four bytes at a time, so the tile holds the words of all sixteen rows first and their scale bytes behind them. That is still nine bytes a row - `128 + 16 = 144 = 16 x 9` - so the byte count is exactly the canonical one (`303,104` bytes per bank at `2048x512`, against `335,872` for IQ2_S), `unpack_iq2_xs` is the exact inverse, and one copy still serves both directions.

The alternative was considered and rejected: padding each row to ten bytes, which is the IQ2_S tile, would cost a tenth of the weight payload for aligned reads the split layout already gives. Widening a row to two groups (sixteen words and two scale bytes) would halve the number of row loads for the gradient and add a fourth tile shape to the body for no measured gain.

## The decode

Per sixteen values the body reads one thirty-two bit word, which is two sub-groups, and one scale byte:
- each sub-group's sixteen-bit half of the word is a nine-bit index into the vendored `iq2xs_grid` (512 entries of eight unsigned magnitudes) and a seven-bit sign code.
- the sign code expands to eight sign bits arithmetically, `code ^ ((popcount(code) & 1) << 7)`. That parity rule is what `ksigns_iq2xs` tabulates in the canonical decode, so this body spends four instructions on it instead of a lookup.
- the scale nibble covers sixteen values, so the half picks the low or the high nibble, which is the IQ2_S convention, and `db = d * (0.5 + scale) * 0.25` is the same formula in all three formats.

The tile row's ninth byte being in its own strip is what makes that one word load per row possible: rows are eight bytes apart inside the words strip, so the load is naturally aligned in every row.

## Geometry and layout screens

The deployed rows start from the IQ2_S winners at this shape, because the decoded values, the shared tile, the accumulators and the staging are identical between the formats. Only the bytes the decode reads change. The screens confirm that this is still the optimum, at `(262144)` with sixteen matched samples per arm, each candidate checked against the reference first.

Forward, `n_tiles 4`, two m-tiles per wave:

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k64 s2 swizzle 16 grain 3` (deployed) | 19.314 | 28.46 | - |
| `k64 s2 swizzle 8 grain 4` | 19.310 | 28.47 | `+0.02 %` |
| `k64 s2 swizzle 8 grain 0` | 19.884 | 27.65 | `+3.0 %` |
| `k64 s2 swizzle 16 grain 4` | 20.213 | 27.20 | `+4.7 %` |
| `k64 s2 swizzle 8 grain 2` | 20.678 | 26.59 | `+7.1 %` |
| `k32 s3 swizzle 8 grain 4` | 20.527 | 26.78 | `+6.3 %` |
| `k64 s3 swizzle 8 grain 4` | 21.765 | 25.26 | `+12.7 %` |
| `k64 s2 nt2 swizzle 8 grain 4` | 23.156 | 23.74 | `+19.9 %` |

Gradient, `n_tiles 4`, two m-tiles per wave:

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k32 s3 swizzle 8 grain 4` (deployed) | 23.999 | 22.91 | - |
| `k32 s4 swizzle 8 grain 4` | 24.550 | 22.39 | `+2.3 %` |
| `k32 s3 swizzle 8 grain 0` | 25.186 | 21.83 | `+5.0 %` |
| `k32 s2 swizzle 8 grain 4` | 27.043 | 20.33 | `+12.7 %` |
| `k32 s3 swizzle 16 grain 3` | 27.206 | 20.21 | `+13.4 %` |
| `k32 s3 nt2 swizzle 8 grain 4` | 31.571 | 17.41 | `+31.6 %` |
| `k64 s2 swizzle 8 grain 4` | 33.159 | 16.58 | `+38.2 %` |
| `k64 s3 swizzle 8 grain 4` | 34.561 | 15.91 | `+44.0 %` |

The forward's deployed layout is the IQ2_S one - a sixteen-value chunk with the folded row hash, a sixty-four deep stage and two stages - and the eight-value chunk at the same geometry is within `0.02 %` of it, which is inside the protocol's spread. The deployed row keeps the inherited value rather than moving a kernel on a tie. Every other knob is worse, and by more than it is at the IQ2_S shape: this type's decode reads wider words, so the fragment reader's bank behaviour and the stage depth matter more than they did there. The gradient keeps the IQ2_S choice outright, at `k32 s3` with an eight-value chunk, and the alternatives lose `2-44 %`.

## Correctness

`tests/test_mmb_kernels.py` is parametrized over every deployed prepacked row - operation, shape, quantization type and the law its key serves - and compares each against the float32 product of the same route's dequantized weights. The IQ2_XS rows reproduce it at `nrmse 1.65e-3`, the same value the IQ2_S and IQ2_XXS rows at their shapes report, which is what a byte permutation of the same canonical blocks has to give. `tests/test_mmb_prepack.py` pins the byte budget, the exact inverse and the `144`-byte split tile for this format, and the dispatch of the prepack on the quantization type.

## Deployment and how this type stays consistent with the others

This key has no MMQ record, which used to mean it had no public case at all: `public_deployment_cases()` enumerates the deployment's kernels, so a key with no kernel was invisible to `bench/` and to the tests. Three things changed so that the prepacked family is a first-class implementation rather than a side harness:
- The catalog row declares the batch sizes its key is deployed at (`rows`), and `public_deployment_cases()` enumerates one case per batch for a key no MMQ record serves, with `implementation="mmb"`. `bench/` can then select the key by operation, family or case hash and ask for any implementation: `--implementation mmb` runs the prepacked body, and `hip` fails closed with `no deployed HIP routed kernel for GroupedForward IQ2_XS N=2048, K=512`, which is the truth for this type.
- A case's `implementation` field says which family serves it, so the MMQ-facing code reads `mmq_cases()` - the cases whose implementation names a compiled MMQ artifact - rather than the full list. The routed-rule coverage test, the launch-plan tests and the public correctness matrix all read it, and the prepacked rows are covered by the prepacked test instead. A key that both families serve is one case and is not enumerated twice.
- `MmbKernel` gained the two knobs this needs and one invariant: `rows_min`/`rows_max` for a key that splits its batch range (the IQ2_XXS pair forward does), `rows` for a key only the prepacked family serves, and a load-time check that a row's body name carries the row's quantization type, because the prepacked layout is part of the arithmetic contract and a body that decodes the wrong bytes would be a wrong kernel rather than a slow one.

## The decode pass

The decode's conversion now rounds to bf16 in integer space and packs two values per `v_perm_b32` instead of asking for `__float2bfloat16`, and the single-forward body took `swizzle 8 grain 4` because the wider store changed which row hash spreads the stores. Both are recorded in `grouped_mmb_iq2_s.md` with their instruction counts and their same-session A/B. This type's own share of it, at `--repeats 6 --blocks 2` and three alternating arms, is:

| arm | 16384 | 65536 | 262144 |
| --- | ---: | ---: | ---: |
| forward | -5.8 % | -4.2 % | -2.9 % |
| input gradient | -2.6 % | -1.3 % | -1.6 % |
| forward, layout re-screen on top | -1.3 % | -2.8 % | -3.8 % |

The table above is one session measured with its AITER control, which is the ratio that survives a session. The absolute milliseconds are not comparable across sessions.

## What is left

The other half of this type's payload is the gate/up pair of decoder layers 24-31, `2 x (R,512,2048)` IQ2_XS, which is now deployed and has its own record, `grouped_mmb_pair_iq2_xs.md`: it reuses this record's tile and decode unchanged and needs the small-batch row rule this record does not. The 8 layers of IQ3_XXS down projections are `grouped_mmb_iq3_xxs.md`, which reuses this record's body and splits nothing: its group is twelve bytes, which is a multiple of four, so unlike this format's nine the row needs no scale strip.

Provenance: `/tmp/bench_xs_f.log` and `/tmp/bench_xs_b.log` (the tracked protocol, prepacked against two AITER calls), `/tmp/xs_sf.log` and `/tmp/xs_sb.log` (the layout screens), and `~/tmp/torch-ggml-ops/qwen4_fwd/cand_xs_v1.json` (the screening table).
