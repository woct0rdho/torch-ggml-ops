# HIP MMB Prepacked IQ2_S Experiment

## Scope

This record covers the MMB implementation family for the routed (grouped) MMQ operations: bf16 WMMA in both directions over a prepacked weight that is a byte permutation of the canonical IQ2_S blocks. It starts with the non-paired IQ2_S down projection, forward and backward, which is the family that the MMQ records `grouped_mmq_fwd_iq2_s.md` and `grouped_mmq_bwd_iq2_s.md` cover.

Every row is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md` (DPM pinned at `2500 MHz`, EC performance), with the control being two AITER GMM calls, exactly as in the MMQ records. Prepacking the weights is outside the timed region: it happens once when the packed bank is loaded, and the benchmark times only the kernel.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | MMB direction | MMB ms | HIP TFLOPS | AITER/mmb | MMQ TFLOPS (its own session) | Kernel |
| ---: | --- | --- | ---: | --- | --- | --- | --- |
| 1 | `(16384,2048,512)` | forward | 2.303 | 14.92 | 1.491x | - | `grouped_mmb_forward_iq2_s_n2048_k512` |
| 4 | `(65536,2048,512)` | forward | 5.754 | 23.89 | 1.536x | - | `grouped_mmb_forward_iq2_s_n2048_k512` |
| 16 | `(262144,2048,512)` | forward | 19.415 | 28.32 | 1.548x | - | `grouped_mmb_forward_iq2_s_n2048_k512` |
| 1 | `(16384,2048,512)` | input gradient | 2.877 | 11.94 | 1.157x | 12.12 | `grouped_mmb_backward_iq2_s_n2048_k512` |
| 4 | `(65536,2048,512)` | input gradient | 7.489 | 18.35 | 1.158x | 19.08 | `grouped_mmb_backward_iq2_s_n2048_k512` |
| 16 | `(262144,2048,512)` | input gradient | 24.762 | 22.20 | 1.198x | 23.58 | `grouped_mmb_backward_iq2_s_n2048_k512` |

Every ratio in the table is a speed ratio, so a value above one means the prepacked kernel is the faster one: `AITER/mmb` is the control's time over the prepacked kernel's. The gradient rows are the ones where the canonical body was the faster of the two before the decode pass below. That pass moved the prepacked gradient by `-0.6 %` to `-2.6 %` at the same time as the canonical body stood still, so the ratio `MMQ/mmb` fell from `0.989 / 0.958 / 0.933` to roughly `0.96 / 0.93 / 0.90`, and the canonical column is left as measured in its own session rather than recomputed across two.

The MMB column is one session measured together with its AITER control: `AITER/mmb` is the ratio that survives a session, and the absolute milliseconds are reproducible to about one percent within a session but not across them.

Measured at the pinned clock with the `qwen-learned` law, ten route partitions per case, ten repeats over two blocks, medians over the partition distribution, and the matched-partition paired ratio against two AITER GMM calls.

The same rows through the repository's own protocol, which carries MMB as a first-class `--implementation mmb`:

```text
python -m bench.benchmark --operation GroupedForward --model-family qwen \
    --implementation mmb --implementation baseline --expert-prior qwen-learned \
    --repeats 10 --blocks 2 --case ggsol_bacad5f35e7d3cb5 \
    --case ggsol_ab0d8e160e3e389a --case ggsol_da1baae36eda6c5f --output report.json
```

| Batch | direction | MMB ms | TFLOPS | AITER/mmb |
| ---: | --- | ---: | ---: | ---: |
| 1 | forward | 2.633 | 13.05 | 1.385x |
| 4 | forward | 6.254 | 21.98 | 1.426x |
| 16 | forward | 20.786 | 26.45 | 1.445x |
| 1 | input gradient | 2.990 | 11.49 | 1.131x |
| 4 | input gradient | 7.659 | 17.94 | 1.122x |
| 16 | input gradient | 25.147 | 21.86 | 1.167x |

The two families can also be compared directly, in one process and one protocol:

```text
python -m bench.benchmark --operation GroupedBackward --model-family qwen \
    --implementation hip --implementation mmb --expert-prior qwen-learned \
    --repeats 10 --case ggsol_688fdac4a24cf1b7 --output report.json
```

At `(262144)` that prints `hip=23.289 ms mmb=25.003 ms mmb/hip=0.931x`, which is the same `7 %` deficit the harness table reports as `0.933x`, and it needs no separate session. The paired gradient compared the same way is `3-8 %` ahead at every batch, since the pair record's second pass cut its decode. `grouped_mmb_pair_iq2_s.md` carries that table.

Every row agrees with the harness table above to within `1 %` of the kernel's own time. The ratios move by a few percent because the control does. The tracked path is the one to quote, and `bench/` builds the prepacked banks once per case through `tools/mmb_launch.py` so they never enter a timed region. The prepacked bank is built once per case before the timed region and the kernels read it unchanged. Every row reproduces the dequantized reference to `1.65-1.66e-3` NRMSE, the same value the MMQ IQ2_S records report, which is the arithmetic identity the permutation is supposed to preserve.

Both directions are ahead of the control at every batch, and against the deployed canonical-layout gradient body the canonical body's speed over the prepacked one moved from `1.21-1.34x` to `0.99-0.93x`: at batch 1 the prepacked gradient is level with the canonical one (`0.989x`), and the residual is `4.4 %` and `7.2 %` at the two larger batches. The record's own first version is `fwd 13.16/20.72/24.43` at `1.315/1.336/1.328x` and `bwd 9.90/14.95/17.65` at `0.922/0.945/0.950x`, which the sections below take apart in the order the measurements came: the gradient is `+19.5/+21.1/+24.4 %` and the forward `+4.6/+6.6/+8.1 %` over that version.

The pair is what a training step pays, and there the families cross over. At `(262144,2048,512)` MMB's forward plus gradient is `20.72 + 24.83 = 45.6 ms` against the MMQ family's `26.5` (the `20.75` TF row of `grouped_mmq_fwd_iq2_s.md`, rescaled to this batch) `+ 23.31 = 49.8 ms`, so the pair is `8.5 %` faster even with the gradient `7.2 %` behind, because the forward's `1.44x` over AITER is larger than the gradient's deficit.

## Why a permutation and not a bf16 copy

The obvious MMB prepack is a bf16 copy of the dequantized weight: the kernels then stage bf16 operands with plain copies and no decode at all. Two properties forbid it here:
- Memory. IQ2_S is 82 bytes per 256 values (`2.5625` bits). A bf16 copy is `16 / 2.5625 = 6.24x` the bytes, so the routed-expert payload of the Qwen4 checkpoint (8.67 GiB) would need ~54 GiB, and the training loop's residency goal is 16 GiB.
- Error. bf16 has 8 mantissa bits. The IQ2_S block stores a `fp16` scale and integer codes, so a dequantized value is exact in bf16 for most blocks but not all. A copy would silently change the arithmetic the MMQ records pin with NRMSE. A permutation changes nothing: the same bytes decode to the same values.

So the prepack is a permutation, and the kernels keep a decode step. What the prepack buys is that the decode reads a layout in which one copy serves both directions, and in which the backward's operand - the direction whose staging the MMQ records identify as the expensive one - is a single contiguous 160-byte run per tile.

## The layout

Two planes per expert, concatenated in one buffer:

```text
d_plane  [n][k256]              2 B per (row, 256-value block)
q_plane  [n/16][k/32][16][10]   16 rows x (qs[8] qh[1] scales[1])
```

Canonical block: `d(2) | qs(64) | qh(8) | scales(8)` = 82 bytes for 256 values. A 16-value segment `s` uses `qs[4s:4s+4]`. A 32-value group `g = s // 2` uses `qh[g]` and `scales[g]`. A tile row is therefore `qs[8g:8g+8] | qh[g] | scales[g]`.

Both directions contract opposite axes of the weight, and each needs a 16-value run along its contraction:

| direction | contraction | operand run | where it lives |
| --- | --- | --- | --- |
| forward `Y = X @ W^T` | `K` | 16 `k` of one `n` | one row's 10 bytes within a tile |
| backward `dX = dY @ W` | `N` | 16 `n` of one `k` group | the tile's 16 rows, contiguous |

A warp staging a backward tile reads 160 contiguous bytes (five 32-byte requests). A warp staging a forward tile reads sixteen rows' ten bytes inside the same 160 bytes. That is the property the int8 ConvRot prepack (`~/ComfyUI-FeatherOps/docs/int8_convrot_prepacked_fwd_bwd_plan.md`) reports as a `4-10 %` backward win, and it is what makes one copy acceptable: the alternative is a transposed twin at `2x` the routed bytes.

`unpack` restores the canonical array byte for byte, so the prepack can be dropped without touching a checkpoint, and a future export path needs no requantization.

## Python surface

```python
from torch_ggml_ops.mmb_prepack import prepack_experts, prepacked_bytes, unpack_iq2_s

bank = prepack_experts(packed_bank, out_features=2048, in_features=512)
assert bank.numel() == prepacked_bytes(experts, 2048, 512)   # same bytes
assert unpack_iq2_s(bank[0], 2048, 512).equal(packed_bank[0])  # exact inverse
```

`packed_bank` is the checkpoint's `[experts, bytes]` IQ2_S block array for one projection. The call is the only prepack step and is not part of any timed region.

## Reuse the body, or write new ones?

New bodies. The plumbing is reused. The existing grouped bodies are int8 throughout: the activation operand is a Q8_1 tile from the quantizer workspace, the accumulator is `int32`, and the epilogue applies per-block scales and a correction term (`SignedIQ2SInt8ScaleIntegerWmmaF32Correction` in `tools/mmq_quant_formats.py`). MMB replaces the accumulator with `f32`, the activation with raw bf16, the epilogue with a plain RNE store, and the fragment sources with bf16 tiles decoded from the prepack - that is every line of the inner loop, so parameterizing the int8 body would touch more code than a sibling body and would put an `if constexpr` in the hot path of the MMQ family that is measured to be decode-bound.

What is reused unchanged:
- the routed plumbing: the device row-task bank (`grouped_row_task_setup`), the route walk for the serial form, and the launch geometry rules.
- the bf16 primitives: `wmma_f32_16x16x16_bf16`, the `bf16_fragment` map, and `backward_shared_b_tile` with its swizzle and fragment readers (`csrc/ck/mmq_backward_pipelined.cuh` already stages bf16 operands this way).
- the epilogue map (`c_row`, `c_column`) and the bf16 RNE store.

So the bodies are one file whose skeleton is the backward body's, with the decoder replaced by a prepack decoder and the MMA switched to bf16. One body covers both directions because the only difference between them is which axis the loop walks.

## Deployment category

MMB is a third category beside HIP MMQ and GGTensile MMQ:

```json
{"entries": [{"operation": "GroupedBackward", "quant_type": "IQ2_S",
              "out_features": 2048, "in_features": 512,
              "symbol": "...", "body": "...", "stages": 3, "k_stage": 32,
              "n_tiles": 4, "swizzle": 8, "grain": 4}]}
```

The category module, `tools/mmb_kernels.py`, loads that table, validates that every row names a known operation and a unique symbol, and exposes `mmb_catalog()`, `mmb_table()` and `select_mmb_kernel(operation, quant, out, in)`, which fails closed and lists what the category does carry. A new problem type is a name in `OPERATIONS` and a row. A new quant type is a row. Nothing else in the category moves, and the MMB category never shadows the HIP or GGTensile tables - a key is served by MMB only when the table names it.

A row now pins the shared-tile layout as well as the stage geometry, because both were worth `5-15 %` on the gradient and the layout cannot be inferred from the shape: `swizzle` is the tile's swizzle chunk in values, `grain` the width of the row hash it folds, and `padding` the unused values at the end of a tile row. Two invariants belong to the category rather than to a body, and the tests pin them: the prepack byte count equals the canonical byte count for every deployed row, and every row's shape tiles by the prepack's `(16 rows, 32 values)`.

## Target shapes

The same keys as the MMQ records, so the comparison is per row and not per family.

| Operation | Logical shape `(R,N,K)` | Rows `R` |
| --- | --- | --- |
| `GroupedForward` | `(R,2048,512)` | 16384 / 65536 / 262144 |
| `GroupedBackward` | `(R,2048,512)` | 16384 / 65536 / 262144 |

The paired (512x2048) family is the natural second row of the category: the same prepack question, with the weight's two projections in one launch. That row now exists and has its own record, `grouped_mmb_pair_iq2_s.md`: the paired forward is `17-30 %` faster than the canonical pair body and the paired gradient is `3-8 %` faster, measured in one process with `bench/benchmark.py` running `hip` beside `mmb`.

## Where the time went

The first version of this record shipped a forward at `13.16/20.72/24.43` TF and a gradient at `9.90/14.95/17.65`, the forward ahead of AITER and the gradient `0.92-0.95x` of it. Three findings took the gradient to `11.63/17.97/21.75` and the forward to `13.31/20.95/24.62`. Each was found by measurement, and two of them contradicted the plan that preceded them.

### The decode unit was half the workgroup

The prepack tiles the weight columns in thirty-two-value rows, so the body decoded one slot of thirty-two values per thread pass. In the forward that is exactly the workgroup: sixty-four written rows by a sixty-four-deep stage is `128` slots for `128` threads. In the gradient the stage is only thirty-two contraction values deep, so the same tile is `64` slots - and `64` threads of `128` sat out every decode while the other half decoded sixty-four values each.

The unit is now sixteen values, half a slot, which makes it `128` units in the gradient and `256` in the forward, and `DECODE_PASSES` spreads them over the workgroup in both directions. Nothing else changed. The mapping from a unit to a weight row and column is the same arithmetic with the half index folded in.

| body at `(262144,2048,512)` | before | after |
| --- | ---: | ---: |
| gradient | 31.11 ms (17.67 TF) | 26.54 ms (20.71 TF) |
| forward | 22.27 ms (24.68 TF) | 23.22 ms (23.68 TF) at the same layout, `22.25` at its own |

`-14.7 %` on the gradient, and the forward unchanged within noise, exactly as the slot arithmetic predicts.

### The shared tile was paired with the wrong axes

`backward_shared_b_tile` takes `(ROWS, COLUMNS)`, and the body indexes its tile as `written * K + contracted`. The MMB alias had been written as `<COLUMNS, K_STAGE, ...>`, which hands the written extent to `ROWS` and the stage depth to `COLUMNS` - correct for the body's stride, but the opposite of what the parameter names suggest, and worth pinning down because the other pairing compiles. Swapping it produced `1.657e-3` for the forward and `1.35` for the gradient: a scramble that only the forward survives, because the forward writes along the tile's fast axis and never notices which row it landed in.

With the pairing understood, the layout became a knob worth `5-15 %`. Screened at `(262144,2048,512)` with one process, sixteen paired samples per arm, paired against AITER in the same session:

| tile layout | gradient | forward |
| --- | ---: | ---: |
| `swizzle 8, grain 4` | 25.68 ms | 22.36 ms |
| `swizzle 8, grain 0` | 26.06 | 22.71 |
| `swizzle 8, grain 6` | 25.88 | - |
| `swizzle 4, grain 0` | 26.68 | 23.10 |
| `swizzle 16, grain 4` | 27.51 | 22.15 |
| `swizzle 16, grain 3` | - | 21.20 |
| `swizzle 32` (no swizzle) | 28.29 | 24.66 |
| `padding 8`, no swizzle | 35.66 | 24.17 |

The gradient wants a chunk of eight values with the row hash folded: eight is the widest chunk that keeps the fragment reader's sixteen-value load on the `ds_load_b128` path while still spreading the writer's stride-`K` stores, and the grain is what gives the hash enough bits to do it - the tile's own comment describes exactly this case, and the plain `row & mask` form it replaces cannot spread a writer whose rows advance in steps of one. The forward writes along the fast axis and instead wants the widest chunk, sixteen, which keeps its stores contiguous. Padding loses in both directions once the swizzle is doing its job.

The grain then turned out to be worth more than the chunk on the forward, and for a reason that shows up in the resources rather than in the conflicts: `grain 3` takes that body from `252` VGPR and five resident waves to `198` and seven, `-5.1 %` (`22.33` to `21.20 ms`), and it does that while executing more instructions (`2937` against `2804`). The two bodies build the same thirty-two `ds_load_b128` fragment reads off the same two base registers with immediate offsets, so the load pattern is not what changed. The register file is.

A `grain 4` twin reports `54` scalar registers where the `grain 3` body reports `24`, and the vector allocation follows the scalar one down by `54`. The fold decides how much of the row address has to be materialized as a live uniform value, and past a point that pressure is what spills into the vector file and costs the two waves. Neighbouring grains are worse (`grain 2`, `5`, `6` and `7` are all `22.3-22.6 ms`), so it is that one fold and not "a smaller shift".

### The addresses were 64-bit

Every per-lane offset in the body was `int64_t`: the activation panel's element offset, the tile's byte offset, the `d`-plane index, and the output store. The gradient body paid a carry pair per address, and `v_add_co_ci_u32_e64` alone was `3.5 %` of its samples.

None of these offsets needs 64 bits. One expert's prepacked block is `out_features * in_features` values at `2.5625` bits - `288 KiB` at this shape - and the largest index anywhere here is one activation row's stride times the row count, `262144 * 2048 = 5.4e8` elements, which is a factor of four inside `2^31`. The expert base pointer stays 64-bit. Everything below it is 32-bit.

That took the gradient body from `194` to `192` VGPR, and `192` is the eight-wave step of the occupancy law (`ceil(192/24)*24 = 192`, `1536/192 = 8`). Two registers were the whole difference between seven resident waves and eight:

| body | VGPR | waves | LDS | B16 |
| --- | ---: | ---: | ---: | ---: |
| gradient, 64-bit offsets | 194 | 7 | 12,288 B | 25.60 ms |
| gradient, 32-bit offsets | 192 | 8 | 12,288 B | 25.20 ms |
| deployed canonical-layout gradient | 189 | 8 | 10,240 B | 23.39 ms |
| forward, `grain 4` | 252 | 5 | 16,384 B | 22.33 ms |
| forward, `grain 3` (deployed) | 198 | 7 | 16,384 B | 21.21 ms |

### The decode arithmetic itself

With the unit width and the addresses settled, what is left of the decode is the per-value arithmetic, and two details of it were expensive for no reason:
- The grid's second half. `iq2s_grid` is a `uint64_t` per eight values, and `(grid >> (8 * index)) & 0xff` for `index >= 4` is a 64-bit shift, which on this target is two to three instructions. Splitting the entry into its two 32-bit halves once per group and shifting inside the half makes each extraction one shift and one mask, and the compiler then folds the mask into the conversion: the backward body went from `68` `v_cvt_f32_i32` to `10` `v_cvt_f32_ubyte0` and from `25` to `7` `v_lshrrev`.
- The sign. `db * static_cast<float>(magnitude * sign)` builds a signed integer and converts it, which costs an integer multiply and a sign extension per value (`v_ashrrev` was `75` in the histogram, the largest single integer op). Selecting between `db` and `-db` instead is one conditional move, and negation is exact, so `db * (mag * sign)` and `(sign ? -db : db) * mag` are the same bits - the reference check confirms it, `1.657e-3` and `1.659e-3` before and after, unchanged.

| body | before | after |
| --- | ---: | ---: |
| forward, `(262144,2048,512)` | 21.21 ms (25.93 TF) | 20.81 ms (26.42 TF) |
| forward, `(65536,2048,512)` | 6.363 | 6.222 |
| gradient, `(262144,2048,512)` | 25.25 (21.78) | 25.03 (21.96) |
| gradient, `(65536,2048,512)` | 7.634 | 7.592 |

`-1.8 %` and `-0.8 %`, in the same direction on all four rows at sixteen paired samples each, and the static instruction count drops from `2398` to `2300`.

The same two details sit in `decode_iq2_s_group_16` (`csrc/ck/gguf_decode.cuh`), which every canonical grouped body calls, so the sibling records can take this verbatim.

### The conversion, NaN-free and packed

The decode's last per-value cost was the f32-to-bf16 conversion. The body asked for `__float2bfloat16`, and on this target that expands to a NaN test, a select and a half-word move per value:

```text
v_cmp_u_f32   vcc, vX, vX        ; is it NaN?
v_cndmask_b32 vY, vY, 0x7fc0     ; then take the canonical NaN
v_mov_b16     vY.l, vZ.h         ; and pack the half into a dword
```

None of that is needed here: every value the decode produces is a finite scale times a finite magnitude, so it cannot be NaN or infinite, and the rounding is expressible in integer space. Round-to-nearest-even becomes one `v_add3_u32` and one parity bit, and two neighbouring values pack into one dword with a single `v_perm_b32` that truncates both and joins their high halves - the same trick the CUDA backend's MMB kernels use (`mmb_pack2` in `ggml/src/ggml-cuda/mmb.cu`).

The instruction count per sixteen decoded values, from a standalone disassembly count of four formulations of the same unit:

| formulation | instructions / 16 values | per value |
| --- | ---: | ---: |
| `__float2bfloat16` plus a manual pack | 100 | 6.25 |
| NaN-free integer RNE | 77 | 4.8 |
| NaN-free integer RNE with `v_alignbit_b32` packing | 62 | 3.9 |
| packed `v_cvt_pk_rtz_f16_f32` (a future f16 tile) | 54 | 3.4 |

The deployed decode takes the third form. Dynamically that is `VALUInsts` per workgroup `16238 -> 13775` on the single gradient body (`-15.2 %`) and `6954 -> 5844` on the paired gradient (`-16.0 %`), measured with `rocprofv3 --pmc VALUInsts`.

The cost side is registers. The singles' forward carried `199` VGPR and now carries `230`, which is six resident waves instead of seven. Nothing else moved (`184`, `180 -> 184`, `184`, `132 -> 134`). Raising the wave target to buy the wave back loses (below). It wins anyway:

| arm | rows | new / old |
| --- | ---: | ---: |
| paired forward, both types | 16384 / 65536 / 262144 | -4.0 / -3.2 / -3.2 % |
| paired gradient, both types | 16384 / 65536 / 262144 | -3.5 / -3.4 / -3.4 % |
| single forward, IQ2_XS | 16384 / 65536 / 262144 | -5.8 / -4.2 / -2.9 % |
| single forward, IQ3_XXS | 16384 / 65536 / 262144 | -5.6 / -2.8 / -1.7 % |
| single gradient, IQ2_XS | 16384 / 65536 / 262144 | -2.6 / -1.3 / -1.6 % |
| single gradient, IQ3_XXS | 16384 / 65536 / 262144 | -0.6 / +0.2 / -1.0 % |

Three arms alternating in one session - pass, pre-pass, pass again - over the tracked protocol at `--repeats 6 --blocks 2`, so the session's own drift cancels. The two pass arms agreed to `0.3 %`. The gradient of the IQ3_XXS single is the one row inside the noise, which is the row that also carried the most registers (`200`, seven waves).

The rounding is the same one the conversion instruction does, so the output is bit-identical for finite inputs and the reference check's `nrmse` did not move at all: `1.659e-03` on both banks of the paired forward and `1.657e-03` on its gradient, the same digits the record reported before the pass.

The epilogue's store conversion took the same rounding, since it was the last `__float2bfloat16` in the body. Its first form returned the low half of the rounded pattern instead of the high half, because the pair path hides that shift inside `v_perm_b32`. The device tests caught it as `nrmse nan` on all thirteen rows, which is what a scrambled exponent looks like.

### The layout the wider store asks for

The packed conversion changes the decode's shared-memory store from sixteen two-byte stores to two 128-bit ones, so the row hash that `backward_shared_b_tile` uses to spread stores across banks has a different job than it had when the grain was chosen. Re-screening `swizzle x grain` on the three single-forward bodies:

| body | deployed (`swizzle 16`, `grain 3`) | `swizzle 8`, `grain 4` | change |
| --- | ---: | ---: | ---: |
| forward IQ2_S, `262144` | 19.934 ms | 19.350 ms | -3.0 % |
| forward IQ2_XS, `262144` | 19.839 | 19.083 | -3.8 % |
| forward IQ3_XXS, `262144` | 20.422 | 19.475 | -4.6 % |

Grain 4 is the store width the packed path writes, four bytes per store, and it beats every other combination on all three types. At the smaller batches it also wins but by less (`IQ2_XS`: `-1.3 %` at `16384`, `-2.8 %` at `65536`), which is what a store-pattern effect should look like when the weight stream rather than the store dominates. The other eight rows keep their layouts, and the screens say so explicitly: the single gradient prefers `swizzle 8 grain 4` by `2.5 %` over grain 3, `4.7 %` over grain 6 and `6.7 %` over grain 2. The paired forward keeps `swizzle 8 grain 2` (`+2.8 %` for grain 4, `+28 %` for `swizzle 16`). The paired gradient keeps `swizzle 8 grain 4` (`+3.4 %` for grain 3, `+4.8 %` for grain 6).

### The next lever, priced and deferred

The decode now runs `62` instructions per sixteen values where it ran `100`. The next step is an f16 tile, which the target rewards with packed arithmetic (`v_pk_mul_f16`, `v_pk_add_f16`, `v_pk_fma_f16`, `v_cvt_pk_rtz_f16_f32`) that bf16 does not have at all, and which the checkpoint's measured operand ranges make safe by four decades on the weight side. It is priced, measured and deliberately deferred in `docs/mmb_f16_tile.md`: the blocker is that WMMA needs both operands in one family, so the tile cannot move without an f16 activation path, and that path costs more than the decode saves unless it is a separate producer.

### What the profile says now

Pinned stochastic PC sampling, sample attributed to the instruction that owns its address:

| kernel | issued | `s_barrier` | `v_wmma` | `ds_load_b128` | decode stores |
| --- | ---: | ---: | ---: | ---: | ---: |
| forward, before the decode work below | 47 % | 25.5 % | 15.7 % | 5.1 % | - |
| forward, now | 29 % | 17.3 % | 12.3 % | 16.4 % | - |
| gradient, now | 49 % | 29.1 % | 13.8 % | 6.0 % | 3.0 % |
| deployed gradient body | 59 % | 28.8 % | 14.4 % | 5.5 % | 3.8 % |

The two gradient bodies now agree on the arithmetic: `29.1` against `28.8 %` at the barrier, `13.8` against `14.4 %` at the MMA, the same shared-load count per MMA, the same store count per decoded value. What is left is `issued`, `49` against `59 %`, which is where the residual `3.6-7.1 %` lives.

The forward has crossed to a different regime. Its barrier share fell from `25.5` to `17.3 %` and `ds_load_b128` rose from `5.1` to `16.4 %`: it is now stalled on the shared-memory instruction queue rather than on the handoff. `~/ComfyUI-FeatherOps/docs/gfx1151_reference.md` documents exactly this signature - a `ds_load_b128` requests 512 bytes, the LDS unit retires 128 bytes per cycle, and with seven resident waves all issuing fragment reads the queue saturates and the sequencer reports the frozen `ds_load` as the sample.

The queue pressure is `512 B / M_TILES` of shared read per MMA, because a wave's B fragment is shared by its m-tiles, so the traffic per MMA halves with `M_TILES` and the only lever is more m-tiles. That lever is closed by the accumulators: `M_TILES = 4` needs `128` registers for them alone, and with the register budget forced to `192` the compiler spills `174` slots and the body runs at `76 ms`. The forward sits at the balance point between the LDS queue (`mt2`: `256 B/MMA`) and the register file. Both bodies place one barrier per sixteen MMAs, so the difference is not the count. It is how much of the wait the other resident waves can cover, and the deployed body's stage is shorter (`10,240 B` of padding-inflated shared memory against this record's `12,288`), which leaves it slacker.

An ablation with the grid lookup and the conversion replaced by a constant of the same store volume, taken before these changes, priced the decode arithmetic at `6.24 ms` of the gradient's `31.12 ms` (`20.0 %`) and `6.44 ms` of the forward's `22.27 ms` (`28.9 %`). The decode-unit fix above halved the gradient's decode width per thread and is most of its `-14.7 %`.

## What the pass ruled out

Kept because the next attempt should not repeat them. Every one was verified against the reference before its time was believed, except where the note says the check failed.

| candidate | gradient | forward | verdict |
| --- | ---: | ---: | --- |
| one m-tile per wave, 64-row tasks | 11.71 TF | 10.25 TF | loses: halves the reuse of each A fragment |
| written tile of 32 columns | 14.06 | 15.13 | loses: re-reads the activation panel twice as often |
| four m-tiles per wave | 15.67 | 9.47 | loses: accumulators cost 128 registers, and short tasks waste waves |
| `k_stage 64` (32 MMAs per iteration) | 14.98 / 17.85 | 25.09 | loses for the gradient (24 KB of shared memory), wins for the forward |
| 4 or 6 stages | 21.24 / 19.35 | 23.23 | loses: no shared-memory budget left for waves |
| 2 stages | 18.10 | 25.15 | mixed. The forward's `k_stage 64` two-stage form is the deployed row |
| tile padding, no swizzle | 15.42 | 22.74 | loses in both directions |
| `__launch_bounds__` wave target at two, three and four workgroups per unit | unchanged | unchanged | inert at those values, which is what made the earlier verdict wrong: HIP's second argument is a minimum waves-per-SIMD, and two to four are all below this body's natural seven or eight. At eight it does bite (`252 -> 192` on the forward) and the body is slower for it |
| `amdgpu_waves_per_eu(8,8)` function attribute | unchanged | unchanged | inert: the toolchain ignores it, and `-mllvm -amdgpu-waves-per-eu` does not exist here (`Unknown command line argument`) |
| packed bf16 decode and store (two values per dword), store side only | +1.2 % | +1.2 % | loses at every batch, same-run pairing: the eight dwords do fold into two `ds_store_b128`, but the pair packing costs more than the twelve store slots it saves. Packing instead of the conversion, rather than on top of it, wins - see the conversion section above. The difference is the NaN test and the half-word move, not the store |
| A fragments one k-tile at a time (the "A diet") | +6.6 % | +2.2 % | loses: the fragments' global latency is no longer covered across the barrier |
| minimum waves per SIMD raised to 8 (`__launch_bounds__`) | +7.2 % | +1.9 % | loses: it buys the wave and pays for it in instruction-level parallelism |
| `M_TILES 3` at the same occupancy (185 VGPR, 8 waves) | +22.3 % | - | loses although it halves the decode and cuts the barriers by a third: the register budget the extra accumulators need is what the schedule was using |
| `M_TILES 4` with a 192-VGPR cap | +214 % | +2.8 % | dead: `174` spill slots |
| `M_TILES 4`, `N_TILES 2`, `k_stage 64` | +79 % | +13.9 % | dead |
| four stages on the gradient | +1.3 % | - | loses at thirty-two paired samples, so the earlier `+0.8 %` at sixteen was a real loss, not noise |
| `s_setprio 1` over the decode region | +0.9 % | +0.01 % | no effect on the forward, slightly negative on the gradient |
| decode pointer cursors as loop induction variables | `NRMSE 1.31` | `NRMSE 1.38` | wrong (the restore dropped the row-within-tile offset) and register-negative (`192 -> 198` and `198 -> 248`), so it was reverted rather than repaired: recomputing the tile index is cheaper than keeping two pointers live |
| register-image decode commit (decode to registers, store after the multiply) | +22.5 % | +0.35 % | the forward's result is inside the noise floor and costs `197 -> 256` VGPR and two waves. The gradient loses four waves. The image spans the multiply, so it competes with the accumulators and the allocator pays far more than the eight registers it holds |
| one shared fragment read in flight (`#pragma unroll 1` on the tile loop) | +554 % | +549 % | the compiler's hoist of the whole iteration's reads is the machinery that hides shared-memory latency. Serialising it drops the body to ten resident waves and is `5.5x` slower. The fragment hoist depth is also not expressible from the source, because unrolling the tile loop makes the accumulator index dynamic |

| decode fetched a stage early, converted after the multiply | -5.4 % | -4.5 % | loses: the payload has to live across the multiply, which cost `199 -> 236` VGPR on the forward and `184 -> 203` on the gradient, one wave each. Where no wave was lost it was neutral (`41.43` against `41.53 ms` on the paired forward), so the load latency was already covered by the resident waves. Passing the three payload dwords as a struct rather than re-reading the tile pointer costs the same registers even with fetch and convert adjacent (`231 / 208 / 191 / 195`), which is why the body kept reading the tile twice |
| `waves_per_eu 8` on the single gradient (`184 -> 171` VGPR, still eight waves) | +5.5 % | - | loses without changing the wave count: the loss is the scheduling constraint itself, not occupancy. `waves_per_eu 10` with `a_all_k false` (`141` VGPR, ten waves) is `+12.2 %`, and `waves_per_eu 8` on the forward (`230 -> 174`, six to eight waves) is `+3.8 %` |
| streaming (`slc`) weight loads | not measured | not measured | rejected by the shape of the traffic: the weight slab of an expert is re-read by every row tile of that expert - `128` of them at the head of this skew - so it has to stay resident in the second-level cache. `slc` marks the line evict-first and would turn those re-reads into DRAM traffic |
| row padding on top of the swizzle (`padding 8` / `16`) | +4.5 / +2.2 % | -0.7 % | closed: the fragment reader casts the tile address to `uint4`, so the row stride has to stay a multiple of eight values, and every legal padding costs shared memory and therefore waves - the gradient goes eight to seven, the paired gradient eight to six or five. The forward keeps its waves (it is register-limited) and lands inside the noise floor, which is not a promotion |
| stage geometry re-screen after the decode pass (`k_stage` x stages, deployed swizzle and grain) | `k32 s4` +0.9 % | `k32 s3` +3.9 %, `k32 s2` +8.3 % | closed, and it is the cleanest statement of what this body wants: `k_stage 32` with three stages runs the forward at `182` VGPR and eight waves against the deployed `k64 s2` at `231` and six, with the same barrier count (sixteen per workgroup either way), and it is `3.9 %` slower. Sixty-four MMAs per barrier beat eight resident waves. The gradient's `k32 s4` is inside the floor at `+0.9 %` |
| grains 5, 7 and 8 at the deployed swizzles | +1.8 / - / +3.2 % | +0.5 / +3.2 / +3.6 % | closed: the row hash is `row ^ (row >> grain)` masked to 31, and with these the whole of `0-8` is now measured at the deployed swizzle. Grain 4 remains the only winner, and grain 5 is inside the floor |
| `swizzle 4` with `grain 4` (the other fragment-read path) | +11.5 % | +10.5 % | closed: `SWIZZLE_CHUNK == 4` makes the reader take four `uint2` loads instead of two `uint4`, so the shared-memory instruction count doubles, and it loses far more than any conflict saving. With `swizzle 4, grain 0` already screened before the decode pass, the four-value chunk is now closed on both grains |
| A fragments one k-tile at a time, re-tested on the current body | +7.1 % | +5.5 % | the pre-pass closure still holds, so it was not an artefact of the old decode: `242` VGPR and five waves on the forward against `230` and six, and the fragments' latency is exposed either way |

Two of these were in the plan and both were wrong for reasons the measurements gave. The plan's first item was a register diet to eight waves by halving the accumulators, and halving the accumulators was the one thing that lost everywhere: the A fragments are shared by the n-tiles, so an m-tile is the cheapest reuse in the body and cutting it doubles the barriers per unit of output. The eight waves were worth having, but they had to come from the addresses, not the accumulators. The plan's second item, the packed decode, is still on the table and still needs the tile store addressed through the tile's own index function.

What is left for the gradient's last `4-8 %`, in the order the profile justifies: the decode's `d`-plane fetch, which is a dependent 2-byte load feeding every value of the unit and is not prefetched, and the tile bytes with it. The packed decode above, now that the store path is understood, and strength-reducing the tile and `d`-plane pointers across the iteration loop instead of recomputing them from `iteration * K`. Each of the three costs registers, and the body is exactly on the eight-wave step, so each one has to buy back what it spends - which is why the wave-target attribute and the launch-bounds form were both tried and both came back inert.

One lead belongs to the sibling records rather than to this one. The forward's `grain 3` result is a property of `backward_shared_b_tile`'s row hash, not of the prepack, and the canonical-layout bodies stage through the same tile with whatever grain their decoder traits pin. A `-5.1 %` register-allocation step that no amount of conflict counting predicted is worth re-screening there: the MMQ forward records' bodies would gain the same two waves if the same fold lands on their address arithmetic the same way.

### Stage geometry

The bodies take six knobs from their catalog row: shared stages, contraction depth per stage, written-axis tiles per workgroup, rows per wave, and the tile's swizzle and grain. The deployed rows are `2 stages, k_stage 64, 4 tiles, swizzle 16, grain 3` for the forward (`198` VGPR, seven waves) and `3 stages, k_stage 32, 4 tiles, swizzle 8, grain 4` for the gradient (`192` VGPR, eight waves). A shallower stage on the forward is not the lever the waves make it look: `k_stage 32` reaches eight waves at `175` VGPR and costs `21.7 %` (`26.0` ms against `21.2`), because it doubles the iteration count and with it the barriers.

## Evidence

The prepack and category are pinned by `tests/test_mmb_prepack.py`. The two bodies and the six records above are measured by `~/tmp/torch-ggml-ops/qwen4_fwd/mmb_ab.py`, which also carries the same-session MMQ arm for the gradient direction (the forward's MMQ body is a serial-routed kernel with a different launcher, so its comparison is the record's numbers and the AITER pair). The screens are `~/tmp/torch-ggml-ops/qwen4_fwd/screen_mmb.py`, the profiles are `~/tmp/torch-ggml-ops/qwen4_fwd/prof_mmb.py` with `~/tmp/torch-ggml-ops/qwen4_fwd/pm_hist.py` for the attribution.

```text
~/tmp/torch-ggml-ops/qwen4_fwd/mmb_table_v7.txt
~/tmp/torch-ggml-ops/qwen4_fwd/mmb_layout_screen.txt
~/tmp/torch-ggml-ops/qwen4_fwd/prof/pm3/run_results.db
```
