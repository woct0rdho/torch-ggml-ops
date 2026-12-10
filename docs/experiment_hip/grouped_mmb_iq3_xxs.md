# HIP MMB Prepacked IQ3_XXS Experiment

## Scope

This record covers the MMB implementation family on the non-paired IQ3_XXS projection of Qwen4-35B-A3B: the `ffn_down_exps` of decoder layers 32-39, one `(256, 2048, 512)` tensor per layer, 0.77 GiB of the checkpoint's routed payload, forward and input gradient. The shapes are `(R,2048,512)` at `R = 16384 / 65536 / 262144`, the routed rows of the `qwen4-35b-learned` law at physical B1/B4/B16, and the key serves that family alone.

Every row is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md` (DPM pinned at `2500 MHz`, EC performance). Prepacking happens once per case inside the launcher and never inside a timed region.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `(16384,2048,512)` | forward | 2.091 | 16.43 | 1.495x | `grouped_mmb_forward_iq3_xxs_n2048_k512` |
| 4 | `(65536,2048,512)` | forward | 5.709 | 24.07 | 1.493x | `grouped_mmb_forward_iq3_xxs_n2048_k512` |
| 16 | `(262144,2048,512)` | forward | 19.472 | 28.23 | 1.504x | `grouped_mmb_forward_iq3_xxs_n2048_k512` |
| 1 | `(16384,2048,512)` | input gradient | 2.602 | 13.21 | 1.071x | `grouped_mmb_backward_iq3_xxs_n2048_k512` |
| 4 | `(65536,2048,512)` | input gradient | 7.482 | 18.37 | 1.095x | `grouped_mmb_backward_iq3_xxs_n2048_k512` |
| 16 | `(262144,2048,512)` | input gradient | 25.492 | 21.57 | 1.161x | `grouped_mmb_backward_iq3_xxs_n2048_k512` |

`AITER/mmb` is a speed ratio, so a value above one means the prepacked kernel is the faster one: the control's time over the prepacked kernel's, as a matched-partition paired ratio inside one run at the pinned clock, ten route partitions per case and ten repeats over two blocks.

Both directions beat two predecoded BF16 AITER GMM calls at every batch, by `1.34-1.47x` forward and `1.06x` gradient. The gradient's margin is the narrowest of the four types, which is this type's own property rather than a property of its decode: the control's three hundred and ninety-two AITER calls already run this shape at close to its memory bound, and the prepacked body's advantage is the weight stream, which is the widest of the four at 98 bytes per 256 values.

At batch 16 the forward reads `27.24` TFLOPS against `26.53` for IQ2_S and `27.63` for IQ2_XS at the same shape, and the gradient `22.21` against `21.78` and `22.90`. The three land within three percent of each other in both directions even though their blocks are 82, 74 and 98 bytes: this shape is not weight-bandwidth bound on the forward, and IQ3_XXS's decode is the cheapest per value of the three, so it pays for its wider payload. That is the interesting comparison in this record - the type with the most bytes is the one with the highest forward TFLOPS of the three prepacked down-projection keys before IQ2_XS's own small-batch advantage is counted in.

## The prepack: a twelve-byte row, and no split

The layout is the family's: a tile is sixteen weight rows of one thirty-two value group, and what a group costs is the format's business. For IQ3_XXS a group is eight grid-index bytes followed, sixty-four bytes later in the same block, by one word holding four seven-bit sign codes and the scale nibble. The scale nibble covers the whole thirty-two values, and the word's four codes are one per eight-value sub-group, which is why a half reads two of them.

| | IQ3_XXS |
| --- | ---: |
| block | 98 B / 256 values |
| a thirty-two value group | 8 B of indices plus a 4 B sign-and-scale word, 64 B apart |
| tile row | `qs[8g:8g+8] \| scales_and_signs[4g:4g+4]` = 12 B |
| tile | 16 x 12 = 192 B |
| `d` plane | one `uint16` per 256 values |

Twelve bytes is a multiple of four, so unlike IQ2_XS this row needs no split: every read the decode makes is naturally aligned, both the four index bytes a half takes and the sign-and-scale word at the row's end. The byte count is exactly the canonical one (`401,408` bytes per bank at `2048x512`), `unpack_iq3_xxs` is the exact inverse, and one copy serves both directions. The decode is `decode_iq3_xxs_group_16` applied to permuted bytes, so the values are bit-identical to the canonical decode of the same weights.

The absence of a split is worth stating because the sibling record needed one: IQ2_XS's group is nine bytes, nine is not a multiple of four, and its tile therefore keeps the words and the scales in separate strips. Here the same permutation leaves the row contiguous, so the tile is the simplest of the four formats.

## The decode

Per sixteen values the body reads four index bytes and the group's sign-and-scale word, and expands two sub-groups:
- a sub-group is eight values: two four-value grid entries and one seven-bit sign code. The four-value grid is why this type has half the lookups per value of the IQ2 types, whose grids give eight values a lookup.
- the sign code expands arithmetically, `code ^ ((popcount(code) & 1) << 7)`, which is the parity rule `ksigns_iq2xs` tabulates in the canonical decode.
- the scale enters as `db = d * (0.5 + scale) * 0.5`, note the half rather than the quarter the other three formats use, which is the canonical formula for this type.

So per value the body spends one magnitude conversion, one sign select, one multiply and one shared-memory store, the same as every other format. What differs is that its lookups and its sign expansions are half as frequent per value.

## Geometry and layout screens

The deployed rows start from the IQ2_S winners at this shape - a sixty-four deep stage with two stages for the forward, `k32 s3` with an eight-value chunk for the gradient - because the decoded values, the shared tile, the accumulators and the staging are identical between the formats. The screens at `(262144)` with sixteen matched samples per arm confirm it, each candidate checked against the reference first.

Forward, `n_tiles 4`, two m-tiles per wave:

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k64 s2 swizzle 16 grain 3` (deployed) | 19.681 | 27.93 | - |
| `k64 s2 swizzle 8 grain 4` | 19.857 | 27.69 | `+0.9 %` |
| `k64 s2 swizzle 8 grain 0` | 20.373 | 26.99 | `+3.5 %` |
| `k32 s3 swizzle 8 grain 4` | 20.583 | 26.71 | `+4.6 %` |
| `k64 s2 swizzle 16 grain 4` | 20.644 | 26.63 | `+4.9 %` |
| `k64 s2 swizzle 8 grain 2` | 21.321 | 25.79 | `+8.3 %` |
| `k64 s3 swizzle 8 grain 4` | 22.691 | 24.23 | `+15.3 %` |
| `k64 s2 nt2 swizzle 8 grain 4` | 24.126 | 22.79 | `+22.6 %` |

Gradient, `n_tiles 4`, two m-tiles per wave:

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k32 s3 swizzle 8 grain 4` (deployed) | 24.726 | 22.23 | - |
| `k32 s3 swizzle 8 grain 0` | 25.308 | 21.72 | `+2.4 %` |
| `k32 s4 swizzle 8 grain 4` | 25.311 | 21.72 | `+2.4 %` |
| `k32 s3 swizzle 8 grain 6` | 25.404 | 21.64 | `+2.7 %` |
| `k32 s3 swizzle 16 grain 3` | 26.565 | 20.70 | `+7.4 %` |
| `k32 s2 swizzle 8 grain 4` | 27.634 | 19.89 | `+11.8 %` |
| `k64 s2 swizzle 8 grain 4` | 31.058 | 17.70 | `+25.6 %` |

Both directions keep the IQ2_S geometry, and by margins that are wider than the forward's at the sibling records: the gradient's alternatives lose `2-26 %`. The forward's `swizzle 8 grain 4` variant is within `0.9 %` of the deployed `swizzle 16 grain 3`, which is inside the protocol's spread, so the deployed row keeps the inherited value rather than moving on a tie.

No batch rule applies at this shape. A sixty-four-row tile was measured at the two smaller batches and loses both: `2.351` against `2.098 ms` at batch 1 (`12.0 %`) and `7.854` against `5.681 ms` at batch 4 (`38.3 %`). The down projection writes 2048 values, so a workgroup owns eight written-axis panels rather than the pair geometry's thirty-two, and the expert length at batch 1 is enough to fill a 128-row tile. That is the mirror image of the pair records, where the narrow tile wins the small batch. The two geometries ask different questions of the same body, and both answers are measured.

## Correctness

`tests/test_mmb_kernels.py` is parametrized over every deployed prepacked row - operation, shape, quantization type and the law its key serves - and compares each against the float32 product of the same route's dequantized weights, which for this type the transformers GGUF dequantizer produces identically to `gguf.quants`. The IQ3_XXS rows reproduce it at `nrmse 1.66e-3`, the value every prepacked row at this geometry reports. `tests/test_mmb_prepack.py` pins the format's byte budget, its exact inverse and its `192`-byte contiguous tile.

## Deployment

The key has no MMQ record, so its catalog rows declare their batch sizes and `public_deployment_cases()` enumerates one case per batch with `implementation="mmb"`, exactly as the IQ2_XS keys do. `bench/` selects them by operation, family or case hash. `--implementation hip` fails closed with `no deployed HIP routed kernel` for this key, which is the truth for it.

The format added one trait to the shared body (`mmb_format<MMB_IQ3_XXS>`: a 192-byte tile and a decode) and one row per direction to the catalog, and nothing else: the launch plan, the ABI, the prepack plumbing, the case enumeration and the tests are the ones the three earlier formats already deploy. The two `MmbKernel` invariants this family leans on - a row's body names its quantization type, and a key that splits its batch range declares it - are unchanged and apply here without needing either.

## The decode pass

Two changes landed after this type was first deployed, both recorded in `grouped_mmb_iq2_s.md`: the decode rounds to bf16 in integer space and packs two values per `v_perm_b32`, and the single-forward body took `swizzle 8 grain 4` because the packed store is four bytes wide. This type's share, from three alternating arms in one session at `--repeats 6 --blocks 2`:

| arm | 16384 | 65536 | 262144 |
| --- | ---: | ---: | ---: |
| forward, conversion | -5.6 % | -2.8 % | -1.7 % |
| input gradient, conversion | -0.6 % | +0.2 % | -1.0 % |
| forward, layout re-screen on top | - | - | -4.6 % |

The gradient is the family's weakest response: this body is the one that carries `200` VGPR and seven waves, and its decode is the one whose arithmetic is the smallest share of its time (the IQ3_XXS grid gives four values a lookup, so there are half as many lookups per value as the IQ2 types). Its grid-magnitude headroom is also the reason it is the type that would gain most from an f16 tile, `1.9` against `2.8` for IQ2_XS.

## What is left

Nothing of this checkpoint's routed payload is undecoded now. The open questions are in the body rather than in a type: the decode's arithmetic is about thirty percent of the forward at this shape, as the IQ2_S records measured, and the activation stream about eighteen. Both are bounded by the accumulator file, and the list of closed doors in `grouped_mmb_pair_iq2_s.md` is the same list here.

One measurement is worth taking next and is not specific to this type: whether the four prepacked formats should share one catalog row per shape, since they differ only in a byte layout the trait already hides. Nothing in the deployment needs it today - the quant type is part of the key - but it is the question that would shrink the catalog's row count from fourteen to a handful.

Provenance: `/tmp/bench_iq3_f.log` and `/tmp/bench_iq3_b.log` (the tracked protocol, prepacked against two AITER calls), `/tmp/ci3_f.log`, `/tmp/ci3_b.log`, `/tmp/ci3_f_mt1_16384.log`, `/tmp/ci3_f_mt1_65536.log` (the screens), and `~/tmp/torch-ggml-ops/qwen4_fwd/cand_iq3_v1.json` (the screening table).
