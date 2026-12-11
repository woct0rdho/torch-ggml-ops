# HIP MMQ Forward Q4_K Experiment

## Scope

This record covers the gfx1151 HIP packed-MMQ forward kernels for Q4_K weights.

Q4_K carries ordinary projections of the Qwen3.6-35B-A3B (APEX-I-Mini) and Qwen3.8-Flash-Next (GSQ-RCO-Q2_0) checkpoints, so alongside the families measured first the record covers the QSA attention key/value and output, shared-expert gate/up, and GatedDeltaNet `in_proj_qkv`/`in_proj_z` shapes those checkpoints add at hidden size 2560, at the training token counts of a sequence length 2048 batch (B1/B4/B16).

Qwen4-35B-A3B adds the quantized hyper-connection `up` projection: 83 Q4_K `(8192,256)` tensors, whose contraction is a single 256-value stage and is served by its own exact body.

GatedDeltaNet `out_proj` is deferred because wiring it needs the activation permutation, and the size-32 `ssm_alpha` projections are below the kernel's 64-row tile.

## Benchmark clock

Every row below is measured with the shader clock pinned at `2500 MHz` and the EC power mode at `performance`, as required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final kernel result

| Family | `(M,N,K)` | HIP TFLOPS | HIP/torch.mm | Kernel |
| ---: | --- | --- | --- | --- |
| Query/query gate | `(2048,8192,2048)` | 25.122 | 1.29x | `dense_fwd_q4_k_k2048_j128_full_staged` |
| Query/query gate | `(8192,8192,2048)` | 25.648 | 1.29x | `dense_fwd_q4_k_k2048_j128_full_staged` |
| Query/query gate | `(32768,8192,2048)` | 25.840 | 1.29x | `dense_fwd_q4_k_k2048_j128_full_staged` |
| Narrow K/V/gate/up | `(2048,512,2048)` | 21.713 | 1.85x | `dense_fwd_q4_k_k2048_j128_full_staged` |
| Narrow K/V/gate/up | `(8192,512,2048)` | 24.227 | 1.53x | `dense_fwd_q4_k_k2048_j128_full_staged` |
| Narrow K/V/gate/up | `(32768,512,2048)` | 25.077 | 1.46x | `dense_fwd_q4_k_k2048_j128_full_staged` |
| Attention output | `(2048,2048,4096)` | 24.099 | 1.43x | `dense_fwd_q4_k_k4096_j128_full_staged` |
| Attention output | `(8192,2048,4096)` | 25.480 | 1.50x | `dense_fwd_q4_k_k4096_j128_full_staged` |
| Attention output | `(32768,2048,4096)` | 25.977 | 1.50x | `dense_fwd_q4_k_k4096_j128_full_staged` |
| Shared down | `(2048,2048,512)` | 21.903 | 1.45x | `dense_fwd_q4_k_k512_j128_full_staged` |
| Shared down | `(8192,2048,512)` | 23.253 | 1.43x | `dense_fwd_q4_k_k512_j128_full_staged` |
| Shared down | `(32768,2048,512)` | 23.969 | 1.44x | `dense_fwd_q4_k_k512_j128_full_staged` |
| QSA key/value | `(2048,512,2560)` | 21.887 | 1.84x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| QSA key/value | `(8192,512,2560)` | 24.281 | 1.50x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| QSA key/value | `(32768,512,2560)` | 25.232 | 1.45x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| QSA output | `(2048,2560,6144)` | 24.549 | 1.21x | `dense_fwd_q4_k_k6144_j128_full_staged` |
| QSA output | `(8192,2560,6144)` | 25.609 | 1.48x | `dense_fwd_q4_k_k6144_j128_full_staged` |
| QSA output | `(32768,2560,6144)` | 26.116 | 1.51x | `dense_fwd_q4_k_k6144_j128_full_staged` |
| Shared-expert gate/up | `(2048,640,2560)` | 23.040 | 1.892x | `dense_fwd_q4_k_k2560_j64_full_staged` |
| Shared-expert gate/up | `(8192,640,2560)` | 24.153 | 1.90x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| Shared-expert gate/up | `(32768,640,2560)` | 25.189 | 1.96x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| GatedDeltaNet QKV | `(2048,10240,2560)` | 25.304 | 1.23x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| GatedDeltaNet QKV | `(8192,10240,2560)` | 25.847 | 1.24x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| GatedDeltaNet QKV | `(32768,10240,2560)` | 25.971 | 1.24x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| GatedDeltaNet Z | `(2048,6144,2560)` | 25.029 | 1.23x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| GatedDeltaNet Z | `(8192,6144,2560)` | 25.685 | 1.23x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| GatedDeltaNet Z | `(32768,6144,2560)` | 25.942 | 1.23x | `dense_fwd_q4_k_k2560_j128_full_staged` |
| GatedDeltaNet Z APEX-I-Mini | `(2048,4096,2048)` | 24.532 | 1.36x | `dense_fwd_q4_k_k2048_j128_full_staged` |
| GatedDeltaNet Z APEX-I-Mini | `(8192,4096,2048)` | 25.428 | 1.42x | `dense_fwd_q4_k_k2048_j128_full_staged` |
| GatedDeltaNet Z APEX-I-Mini | `(32768,4096,2048)` | 25.742 | 1.43x | `dense_fwd_q4_k_k2048_j128_full_staged` |
| Hyper-connection `up` | `(2048,8192,256)` | 21.421 | 1.57x | `dense_fwd_q4_k_k256_j128_full_staged` |
| Hyper-connection `up` | `(8192,8192,256)` | 21.587 | 1.60x | `dense_fwd_q4_k_k256_j128_full_staged` |
| Hyper-connection `up` | `(32768,8192,256)` | 21.882 | 1.60x | `dense_fwd_q4_k_k256_j128_full_staged` |

Every row is the deployed staged write-back at a pinned `2500 MHz`, with the sample count sized from a `60 ms` measured-time budget per arm. Our bodies are paired against a second instance of themselves. The `HIP/torch.mm` ratio comes from a separate short `torch.mm` pass on the same tensors, because pairing a weight-bound row against the BF16 baseline depresses the measured HIP time. The bodies run at `240 VGPR / 28 SGPR` with no spills and `38,400 B` of dynamic LDS.

## Kernel implementation

The retained Q4_K body uses four wave32 waves, `I=64`, `J=128`, and K256 packed reductions. Exact K256, K512, K2048, K2560, K4096, and K6144 wrappers fold packed-row bytes, block counts, and full-tile bounds. The K256 body is the only deployed kernel that writes its tile back through the staged epilogue.

The Q8_1 F16_D4S4 producer emits four 32-value subblocks per 256-value Q4_K block.

### Minimum-term ablation

The dense forward body evaluates two epilogue terms per accumulator element and k block: `sum += dmA.x*dsB.x*C` for the quantized product, and `sum += dmA.y*dsB.y` for the block minimum, where `dmA.y` is the Q4_K block minimum and `dsB.y` the activation block sum. The second term does not depend on the matrix result, so the plan's affine-fold item proposes moving it into an extra contraction slot. Its size was measured first.

On `dense_fwd_q4_k_k2048_j128_full` (`(32768,8192,2048)`) two ablations were built from the same rendered source with the same flags and timed against the unmodified build under the official case protocol, in one harness (`~/tmp/torch-ggml-ops/r3_epilogue/`). Both are wrong by construction and only their timing is meaningful.

| variant | time | TFLOPS | against unmodified |
| --- | ---: | ---: | ---: |
| unmodified | 38.343 ms | 28.68 | 1.000x |
| minimum term dropped | 35.693 ms | 30.80 | 1.074x |
| the whole epilogue replaced by an integer sink | 38.425 ms | 28.61 | 0.998x |

The minimum term is worth `7.4%` on its own, which makes it the largest clean ceiling any dense body in this campaign has produced, and it is a clean ceiling because dropping a term removes work rather than replacing it. Replacing the whole epilogue with an integer chain, by contrast, buys nothing here.

The measured ceiling does not translate directly into a mechanism. Folding the term into the contraction needs both of its factors quantized to int8, and then the term's scale is the product of the two quantization scales, which is per block in `i` and per block in `j`, so the epilogue would still apply a per-element, per-block factor and the fold would remove the term's arithmetic and add a scale application.

Removing that factor requires coarsening the two quantization scales to a common per-stage value, which is the same structural requirement that closes the coarse-effective-scale item: the epilogue evaluates products of a row factor and a column factor, and only a group over which both are constant can be deferred. The `7.4%` is therefore an upper bound for a change that also carries the re-quantization of the minimum and block-sum values, and any implementation has to measure the equivalence error against the `5e-3` limit before it can claim any of it.

### Minimum-term precision measurement

The minimum term was worth `7.4%`, so the fold's other gate is precision. It was measured on the deployed case's real weights and activations (`(32768,8192,2048)`, the qwen attention projection) with `~/tmp/torch-ggml-ops/r3_epilogue/r4_precision.py`, which reads the packed Q4_K blocks and the Q8_1 activation metadata exactly as the control's tiles carry them (`d = amax/127`, the block sum `s = d*sum(q)`), forms the exact term `T = minimum_w @ s_act`, and re-forms it with both factors quantized to int8 under a scale constant over a group of blocks. The main term of the same outputs is `w_scaled @ x`, so the output-level error of the fold is measured directly rather than estimated.

| quantization group | term relative error | output NRMSE | gate |
| --- | ---: | ---: | --- |
| 32 values (one block, no coarsening) | 0.00000 | 0.00000 | passes, but saves nothing |
| 256 values (one k stage) | 0.0051 | 0.0114 | fails `5e-3` |
| 2048 values (whole row) | 0.0074 | 0.0166 | fails `5e-3` |

The flat case at 32 values is exact because one scale per block means one value per scale, which is exactly the granularity the deployed epilogue already applies. Every group large enough to remove a per-element factor from the epilogue fails the gate.

The reason is visible in the same run: the minimum term's RMS is `2.245` times the output RMS. The term is not a small correction, it is the larger component of a cancelling pair, so a relative error on it is amplified by about `2.2` at the output: `0.5%` on the term becomes `1.1%` on the output, more than twice the `5e-3` limit. That amplification also explains why the item looked so attractive in the ablation: dropping the term removes a large, real contribution to every output element.

The item is therefore closed, and no tolerance changes. The `7.4%` ceiling stands as a measurement of what the term costs, not as a reachable gain: the only exact quantization granularity is the one the epilogue already uses, and coarsening it costs about twice the accuracy the equivalence gate allows.

## Optimization log

### Producer and geometry

The first activation-quantizer campaign changed the launch from one 64-thread workgroup per padded row/block to one 512-thread workgroup per real row. At narrow M32768, quantizer time fell from `5,105.979 us` to `886.928 us`, while multiplication remained about `2,565.848 us`. This separated activation scheduling from the Q4_K multiplication body.

The first tiled Q4_K body established cooperative decode, LDS-staged weights, four-wave WMMA ownership, and exact full-tile arithmetic. The common geometry remained 128x128/K32. I128, global J64, smaller workgroups, and broad 2xM ownership did not improve the measured production mix.

The representative Qwen Q4_K redesign moved narrow M32768 from `48.332 ms` to `11.130 ms` and attention output M32768 from `487.945 ms` to `80.633 ms`. Compile-time shape specialization and full/tail separation later moved representative Q4 points from `6.874` to `2.842 ms`, then from `2.842` to `1.599 ms`.

### Packed extraction, padding, and local reads

Q4_K pre-layout kernels reported a repeated `79.2%` LDS-bank-conflict metric. Eight BF16 values of row padding changed the K32 LDS stride from 64 to 80 bytes and improved three of four M32768 kernels:

| Shape | Unpadded | Padded | Decision |
| --- | ---: | ---: | --- |
| Query | 54.895 ms | 46.295 ms | retain typed padding |
| Narrow | 3.273 ms | 2.907 ms | retain typed padding |
| Attention output | 26.875 ms | 23.177 ms | retain typed padding |
| Shared down | 5.261 ms | 5.389 ms | reject padding for this body |

Q4_K retains explicit packed-byte state and bounded current-phase prefetch. Keeping the next reduction iteration's packed fragments live across WMMA increased register lifetime and was rejected. Complete metadata vector loads, generic aligned fragment loads, broad swizzles, and custom barriers were not reliable improvements. Actual event timing, not instruction count or a conflict percentage alone, selected the layout.

The four-shape padding bracket was measured at M32768: query `54.895 -> 46.295 ms`, narrow `3.273 -> 2.907 ms`, attention output `26.875 -> 23.177 ms`, and shared down `5.261 -> 5.389 ms`. Padding is therefore retained for the first three Q4 bodies and rejected for shared down. K64 was neutral for Q4 shared down. Disabling packed-byte prefetch lowered allocation to 234 VGPRs but regressed that body to `6.186 ms`.

### Exact Qwen bodies

The exact Q4_K wrappers cover K512, K2048, and K4096. Exact specialization improved its generic kernels by `3.60-31.39%` across the measured matrix. Q4_K query/narrow and attention-output bodies use shape-specific local-load and LDS choices. Shared-down has a distinct 16-BF16 layout because its K512 cost model differs.

The Q4_K path remains representation- and decode-bound at the lower margin. A transient BF16 materialization floor was slower even when real decode work was excluded, so another global tile or buffer sweep is not justified without a changed representation premise.

### Hoisted epilogue metadata

The epilogue metadata of this quant was hoisted out of the column loop in the same way the Q6_K body deploys it. Over the full ordinary-shape A/B with the official protocol the change is neutral here (per-shape ratios inside `0.99x` to `1.01x`, no consistent direction), so the shipped body keeps the vendored target. The result is independent of tolerance because the body only moves loads: the arithmetic and the accumulation order are unchanged. Evidence: `~/tmp/torch-ggml-ops/retune_fwd/official/`.

### K2560 and K6144 exact specialization and the wide tile

The Qwen4-Exp and GatedDeltaNet shapes added two contraction lengths, `K=2560` and `K=6144` (ten and twenty-four `K=256` blocks per packed row). Exact specialization over the generic kernel is worth `3.6-11.9%` on the new shapes, in the same range as the K2048, K512 and K4096 wrappers: `1.086-1.119x` on the narrow `(512,2560)`, `1.046-1.083x` on the two Qwen4 GatedDeltaNet families, `1.038-1.046x` on the QSA output, and `1.079-1.095x` on the APEX-I-Mini `(4096,2048)`. The APEX-I-Mini `in_proj_qkv` `(8192,2048)` reuses the already-tabulated query shape and reproduces its rows.

The wide `I=128` dense tile that was built for the Q3_K shapes was rendered for this type as well and measured on the same points. It does not pay here either: `1.214x` slower on `(512,2560)` at `M=2048` and `1.066-1.068x` slower at `M=32768` on the three shapes with the largest activation re-read (`(2560,6144)`, `(10240,2560)`, `(6144,2560)`), so it is not deployed.

The retained Q4_K bodies are faster than the Q3_K record on the shapes the two share: `27-29` against `22.7-24.7` TFLOPS on the same families and the same protocol, `21-26` at the pin with the staged write-back. Evidence: `~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q4k_v1.txt`.

### Where the forward bodies stand against the backward ones

The forward and backward records have never been compared on identical work. Pairing each forward row `(M, N, K)` - contraction `K`, result width `N` - with the backward row of the same contraction and result width, the forward body was `0.65-0.79x` of the backward body on eighteen projection shapes (`21-24` TFLOPS against `30-36`), and ahead only where the backward orientation is the narrow-result/long-contraction one (up to `1.8x` on the shared-down rows). The bodies are not comparable in design: the forward body stages the packed weight blocks and multiplies them against a Q8_1 activation tile with `v_wmma_i32_16x16x16_iu8` (confirmed by disassembling all four sampled kernels, including this type's `_hoisted` twin), while the backward body dequantizes into an LDS tile and multiplies in bf16. Two structural differences stand out.

First, occupancy. A J128 forward body addresses `38,400 B` of dynamic LDS - the launcher's request, and the true minimum for the uint8 SRAM layout - which fits three workgroups per WGP, i.e. twelve waves. The backward pipelined bodies use `16-18 KB` and run `24-28` waves. The forward profile matches an issue-bound kernel: `7.5 %` WMMA (Q3_K) to `18 %` (Q2_0), with `19.7 %` conversions for Q4_0 and the remainder in arithmetic, shifts, the epilogue and barriers.

Second, the producer. The forward path quantizes its activations to Q8_1 in a separate kernel that the kernel tables do not time, because the tables measure the multiply on a prequantized workspace. Timed on the producer it costs `14.8 %` of the end-to-end path at `(M=2048, N=512, K=2048)`, `27.8 %` at `M=32768` on the same shape, `17.3 %` on the Q8_0 `(32768,1024,4096)` row, `6.2 %` on `(32768,2560,6144)` and `1.7 %` on the widest Q2_0 row. It is the one part of the forward path the backward path does not have at all.

The producer has two regimes and the deployed row body was built for neither of them well. Disassembled, it gives a thread four values: one 64-bit load, three LDS permutes to fold the 32-value group's amax, three more for its sum, two fully rounded IEEE divisions and a six-instruction `roundf` per value, about `39` SASS instructions per value, and every thread lives for exactly one group. It runs at `73` G values/s when the row set streams from memory - `227 GB/s`, at this APU's DRAM roofline - and at only `139` G values/s when the row set is cache resident, which is where the instruction count and the LDS round trips actually bind.

A grouped body removes that cost in the second regime: a thread takes half a 32-value group, so the group needs one lane exchange instead of six LDS permutes, the loads and stores become 16-byte vectors, the index arithmetic happens once, and the two IEEE divisions and the `roundf` stay, so the workspace is bitwise identical to the row body's. Measured over the deployed row sets, with every candidate checked against the row body byte for byte:

| rows x k | input | row G values/s | grouped G values/s | grouped / row |
| --- | ---: | ---: | ---: | ---: |
| `2048 x 2048` | 8 MB | 137 | 211 | `1.54x` |
| `2048 x 2560` | 10 MB | 168 | 192 | `1.15x` |
| `2048 x 4096` | 17 MB | 176 | 244 | `1.39x` |
| `2048 x 6144` | 25 MB | 72 | 72 | `1.00x` |
| `8192 x 2048` | 34 MB | 71 | 66 | `0.92x` |
| `32768 x 2048` | 134 MB | 73 | 67 | `0.92x` |
| `32768 x 4096` | 268 MB | 70 | 66 | `0.94x` |

The crossover is the cache, not the instruction count: up to about `17 MB` of activation the grouped body wins `1.15-1.54x`, at `25 MB` the two are equal and past `34 MB` the row body is `5-8 %` ahead, because both are then at the DRAM roofline and only the grouped body's slightly shorter blocks show. The dispatch therefore keeps both bodies and picks by activation bytes with a `20 MB` threshold, which is what the deployed quantizer does.

On the end-to-end path this moves `(M=2048, N=512, K=2048)` from `21.66` to `22.46` TFLOPS and the producer's share from `14.8 %` to `11.2 %`. The `M=32768` rows keep the row body and are unchanged. F16_D4S4 and F32_D4 both have grouped bodies. F16_D2S6 does not, because its scale spans 64 values rather than 32.

### Tuning knobs swept on the forward bodies

Three forward-body knobs were swept over ten keys (`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q2_0`, `IQ4_XS`, short and long contractions, narrow and wide results), four repeats per block, with every candidate checked against the external reference before it was timed.

A 64-row J tile was deployed only on the language-model-head chunks, because the earlier campaign closed the global J64 rule rather than the per-key choice. Per key it loses: `1.03-1.14x` on every measured projection key, and it takes the two-knob combination down with it. The head chunks keep it.

The compact SRAM stride (`MMQ_COMPACT_TILE`) only changes the stride for Q4_K and Q5_K (`36` against `76` ints). For the other types it is a no-op, which is why the first screen read it as neutral on `Q8_0`, `Q2_0` and `IQ4_XS`. For Q4_K and Q5_K it is not usable with the dense loader: launched at the shipped request it produces non-finite output, and the same body launched at any request produces non-finite output too, so the knob is rejected rather than tuned.

The dynamic-LDS request of every shipped body is nevertheless now derived from the layout in the launcher instead of hard-coded, which reproduces every shipped constant (`Q3_K` `40,448`, the Q8_1-layout types `38,400`, `J64` `28,928`, the level-table bodies `39,424`) and lets a future body declare its own.

A weight-tile pipeline - the backward stage order - was analyzed and not built. A second packed weight tile costs another `19.5 KB` at the uint8 layout, which would take the body to `57 KB` and two workgroups per WGP, i.e. eight waves against the current twelve. The backward record already shows its three-tile rotation losing for the same reason, so the forward pipeline needs a layout that shrinks first, and the compact stride that would have done it is rejected above.

### The epilogue pays only where its share is large

The non-hoisted dense forward bodies write their tile back through `mmq_write_back_bf16`: the gfx11 C fragment gives a thread every other column of one output row, so the store is two bytes wide, a warp scatters sixteen rows per instruction, and every value is rounded in software because the compiler must pre-round before the truncating half store. Disassembled, that write-back is 657 instructions per thread - 64 stores, and roughly nine instructions of rounding and addressing each - and it is the same code for every type and every contraction length.

A staged variant replaces it: the tile goes through LDS first, so the read side takes eight contiguous columns per lane, the store becomes one `global_store_b128`, and the rounding becomes one packed `__float22bfloat162_rn`. The exact-tile kernels have fixed shapes, so the staged path carries no boundary work at all. It reproduces the plain write-back bitwise. Measured on the same build of both bodies:

| epilogue | instructions | stores |
| --- | ---: | ---: |
| plain write-back | 657 | 64 x 2 B |
| staged write-back | 264 | 8 x 16 B |

The wall clock barely follows. Eight repeats per block in both measurement orders, byte-identical output on every row:

| shape | plain TFLOPS | staged TFLOPS | staged / plain |
| --- | ---: | ---: | ---: |
| Q4_K `(2048, 512, 2048)` | 25.38 | 25.16 | `-0.86 %` |
| Q4_K `(32768, 512, 2048)` | 28.37 | 28.38 | `+0.03 %` |
| Q8_0 `(32768, 1024, 4096)` | 30.36 | 30.73 | `+1.24 %` |
| Q6_K `(32768, 2560, 6144)` | 17.90 | 18.00 | `+0.59 %` |

The kernel band there is `+/- 2.6 %`, so none of those rows could resolve a `1-3 %` effect. Re-measured at the pin with a log-time confidence interval instead of a percentage gate, the staged write-back wins on every shape. Candidate first, so a negative gap means the candidate is faster. Both measurement orders, sample count from a `200 ms` per-arm budget:

| body | M | gap | 95 % CI | verdict |
| --- | ---: | ---: | --- | --- |
| staged vs plain, K2048 | 2048 | `-1.98 %` | `[-2.09, -1.87]` | staged |
| staged vs plain, K2048 | 32768 | `-2.74 %` | `[-2.82, -2.65]` | staged |
| staged vs plain, K4096 | 2048 | `-1.50 %` | `[-1.76, -1.23]` | staged |
| staged vs plain, K4096 | 32768 | `-2.06 %` | `[-2.21, -1.90]` | staged |
| staged vs plain, K512 | 2048 | `-5.95 %` | `[-6.24, -5.66]` | staged |
| staged vs plain, K512 | 32768 | `-4.54 %` | `[-4.64, -4.44]` | staged |
| staged vs plain, K2560, QSA k/v | 2048 | `-0.99 %` | `[-1.23, -0.74]` | staged |
| staged vs plain, K2560, QSA k/v | 32768 | `-1.82 %` | `[-1.98, -1.67]` | staged |
| staged vs plain, K6144 | 2048 | `-2.69 %` | `[-2.96, -2.41]` | staged |
| staged vs plain, K6144 | 32768 | `-1.80 %` | `[-1.94, -1.66]` | staged |
| staged vs plain, K2560, shared-expert | 2048 | `-1.19 %` | `[-1.37, -1.01]` | staged |
| staged vs plain, K2560, shared-expert | 32768 | `-0.89 %` | `[-1.02, -0.75]` | staged |
| staged vs plain, K2560, GatedDeltaNet QKV | 2048 | `-2.28 %` | `[-2.42, -2.14]` | staged |
| staged vs plain, K2560, GatedDeltaNet QKV | 32768 | `-2.77 %` | `[-2.87, -2.67]` | staged |
| staged vs plain, K2560, GatedDeltaNet Z | 2048 | `-1.79 %` | `[-1.90, -1.69]` | staged |
| staged vs plain, K2560, GatedDeltaNet Z | 32768 | `-2.50 %` | `[-2.64, -2.36]` | staged |
| staged vs plain, K2048, in_proj_z | 2048 | `-1.72 %` | `[-1.89, -1.55]` | staged |
| staged vs plain, K2048, in_proj_z | 32768 | `-2.59 %` | `[-2.71, -2.48]` | staged |

So the earlier "neutral" answer was the measurement band, not the epilogue: the staged write-back is worth `0.9-6.0 %` on this type and it now ships on every dense forward body, the hyper-connection one included. The instruction-bound argument still holds - the epilogue is a small share of the work - but the share is large enough to see once the clock and the comparison are honest. What is left is latency and occupancy - the body addresses `38,400 B` of dynamic LDS and runs three workgroups per WGP - which the tile and layout sweeps above already failed to move.

The staged body stays in `csrc/mmq/forward.cuh` behind `MmqForwardPolicy::staged_epilogue` with its `staged_epilogue` catalog flag, because it is exact, bitwise identical and free at build time. The K256 hyper-connection body is the one deployed kernel that sets it.

### Qwen4-35B-A3B hyper-connection `up` at K=256

The new projection is one 256-value stage per packed row, so the body loads one weight stage and runs two half-stage dots before the epilogue, and both the prologue and the epilogue are paid once per `2.1 M` multiply-accumulates instead of once per eight stages. The exact `blocks_per_weight_row = 1` wrapper is the only change the geometry needed. It reproduces the deployed arithmetic at `1.53e-02` NRMSE against the external reference on the real checkpoint tensor at all three token counts.

Screen at `10` repeats and `2` blocks at the pinned `2500 MHz`, all candidates exact, every row compared against the same reference:

| candidate | M=2048 | M=8192 | M=32768 |
| --- | ---: | ---: | ---: |
| exact J128, staged epilogue | 21.60 TF | 21.74 TF | 21.99 TF |
| exact J128, plain epilogue | 19.88 TF | 19.74 TF | 20.00 TF |
| exact J128, two J tiles per weight stage | 19.19 TF | 19.89 TF | 20.43 TF |
| exact J128, two J tiles, plain epilogue | 8.77 TF | 9.09 TF | 9.25 TF |

The two-tile variants are rejected for the reasons below. The plain two-tile body spills and lands at half speed. The screen of the plain, hoisted, `J64` and wide `I=128` candidates is directionally unchanged: `J = 64` and the wide tile lose `9-16 %` because the smaller J tile doubles the weight traffic per output row and the wide tile halves the resident workgroups, and the hoisted epilogue is neutral.

The staged epilogue is the one accepted change. It was confirmed in both measurement orders at `20` repeats and `3` blocks, and it is bitwise identical to the plain write-back on every row. The gain grows with the row count, `2.0 %` to `4.0 %`, which is the epilogue's share of a one-stage body: the staged write-back is worth `216 VGPR / 22 SGPR / 38,400 B LDS` against the plain body's `213 / 22 / 38,400`, and the extra three registers cost nothing. The family still lands `14-17 %` below the long-contraction rows at the pin (`21.4-21.9` against `24.5-26.1`) because the prologue, the barriers and the epilogue cannot be amortized over more than one stage. Closing that gap needs the weight stage to survive across several J tiles, which is a new mechanism rather than a knob. It was built and it does not pay, see below.

### Reusing one weight stage across several J tiles

The stage-reuse idea is the obvious one for a one-stage body: let a workgroup serve `J_TILES` J tiles from a single decoded weight stage, so the decode cost per output falls by the tile count while the LDS request, the block shape and the arithmetic stay unchanged. It is implemented as a `j_tiles` template parameter that wraps the existing stage loop in a tile loop, zeroes the accumulators between tiles, and offsets the activation and store addressing by `blockIdx.y * j_tiles + jt`. It needs the exact one-stage shape: a second tile's partial sums cannot share the accumulator registers, so the whole contraction has to be that one stage.

It reproduces the single-tile output bitwise, and it is slower:

| body | VGPR / spills | M=2048 | M=8192 | M=32768 | against single tile |
| --- | --- | ---: | ---: | ---: | ---: |
| one tile, staged | 216 / 0 | 24.55 TF | 23.62 TF | 23.53 TF | 1.00x |
| two tiles, staged | 247 / 0 | 22.19 TF | 21.79 TF | 21.74 TF | `1.08-1.11x` slower |
| four tiles, staged | 247 / 0 | 21.50 TF | 21.98 TF | 22.17 TF | `1.06-1.14x` slower |
| two tiles, plain epilogue | 256 / 118 | 10.13 TF | 10.52 TF | 10.66 TF | `2.21-2.42x` slower |

At the pin the deployed single tile reads `21.60`, `21.74` and `21.99` against `19.88`, `19.74` and `20.00` for two tiles, the same `1.09-1.11x` loss for the tiled body. The result locates the decode cost. Halving the number of decodes changes nothing except to make the body slower, so the gated decode is not on the critical path in the first place: it already overlaps the previous tile's dots, and the tile loop replaces that overlap with a serialising barrier boundary and 31 more live registers. Four tiles recover part of the loss, which is the same statement from the other side - the loop boundary is the cost, and amortising it over two tiles is not enough.

The plain-epilogue twin is the useful warning: the tiled body's extra live state pushes the plain write-back past the 256-VGPR limit, and it spills 118 registers into 476 bytes of scratch. A tiled body of this kind therefore needs the staged epilogue, not as an optimisation but as a prerequisite.

The three tiled bodies stay in the catalog as the evidence and are not deployed. The direction is closed at this LDS budget: a second activation tile would let the loads overlap across the boundary, but that is `56,832 B` and two resident workgroups, which the occupancy curve above already rejects.

### The 640-wide row at M=2048 takes the J64 tile

The global J64 rule is closed - the tile doubles the weight traffic per output row and loses `1.03-1.14x` on the projection shapes - but the rule was screened against J128-tuned competitors at `M=2048` and above, and the narrowest result in a family at the smallest row count is exactly where the grid is thinnest. Six keys were re-screened at the pin, both orders, with the twin checked bitwise against the deployed body:

| key | tile | gap | 95 % CI |
| --- | --- | ---: | --- |
| `(2048,640,2560)` | J64 vs J128 | `-8.38 %` | `[-8.72, -8.05]` |
| `(2048,512,2560)` | J64 vs J128 | `+4.27 %` | `[+3.74, +4.80]` |
| `(2048,512,2048)` | J64 vs J128 | `+7.07 %` | `[+6.53, +7.61]` |
| `(2048,512,2048)` Q6_K | J64 vs J128 | `+8.51 %` | `[+8.07, +8.96]` |
| `(2048,1024,4096)` Q8_0 | J64 vs J128 | `+11.54 %` | `[+10.95, +12.12]` |
| `(2048,2048,4096)` Q8_0 | J64 vs J128 | `+6.69 %` | `[+6.44, +6.95]` |

One key of six moves. At `(2048,640,2560)` the result is only 640 wide, so J128 gives five column tiles and `M=2048` gives sixteen row tiles: eighty workgroups against three per WGP, i.e. two thirds of the resident capacity. J64 doubles the row tiles to a hundred and sixty and halves the tile, and on this type that is worth `9.4 %` of wall clock (`21.06` to `23.04` TFLOPS). The same body on the 512-wide row loses, because 512 is four column tiles and the grid is already fuller. `Q5_K` takes the same change (`6.2 %`, `21.18` to `22.57`), and `Q6_K` is dead level there (`+0.01 %`, `[-0.59, +0.61]`), so this is a per-key choice that happens to split by type.

### What the counters say: the forward body is VALU-bound, and its bank conflicts are not the limiter

One profiled run per type at `(8192,512,2048)`, `rocprofv3` with `L2CacheHit VALUInsts LDSBankConflict`, six launches after two untimed ones:

| body | least-perturbed time | VALUInsts | L2 hit | LDS bank conflict |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 `k2048_j128_full_staged` | `0.618 ms` | 11163 | `74.3 %` | `8.4 %` |
| Q4_K `k2048_j128_full_staged` | `0.679 ms` | 17883 | `76.0 %` | `12.3 %` |
| Q5_K `k2048_j128_full_staged` | `0.710 ms` | 18928 | `75.3 %` | `12.3 %` |
| Q6_K `k2048_j128_full_hoisted_staged` | `0.764 ms` | 26395 | `77.0 %` | `43.5 %` |

The VALU count orders exactly like the wall clock (`2.36x` from Q8_0 to Q6_K against `1.24x` of time), which is the "FP convert tax" of the reference record: on this part a VALU instruction cannot overlap a `v_wmma`, so the decode share caps the matrix-unit share. The L2 hit rate is flat at `74-77 %`, so these rows are not bandwidth-limited, and all four bodies sit at three workgroups per WGP (`37.5 KiB`).

Q6_K's `43.5 %` bank conflicts look like an obvious target, and they are a red herring. The decoded tile's row stride is 76 ints for all four types, so the conflict rate is not a stride artifact. A `sram_pad` knob was added to the catalog for this probe, and the results kill the hypothesis outright:

| Q6_K body | LDS bank conflict | time |
| --- | ---: | ---: |
| no pad (deployed) | `43.5 %` | `0.764 ms` |
| `pad 1` | `26.1 %` | `0.889 ms` |
| `pad 4` | `54.2 %` | `0.812 ms` |
| `pad 8` | `43.5 %` | `0.784 ms` |
| `pad 16` | `43.5 %` | `0.780 ms` |

Halving the conflict rate makes the body slower, so the counter is reporting the decode stores' pattern rather than a stall on the critical path. The knob stays in the catalog with its evidence bodies and is not deployed by any key.

### What occupancy is worth, and why the forward body cannot buy it

The dense forward body addresses `38,400 B` of dynamic LDS and every byte is used: `512 B` of header, `18,432 B` of activation tile (`J = 128` tokens x one 128-value Q8_1 block of 144 B) and `19,456 B` of weight tile (`MMQ_I = 64` rows x 304 B, which is 256 B of expanded int8 quants plus 48 B of per-stage scales and minima). Three workgroups fit in the 128 KB a WGP holds (`115,200 B`), four would need the request under `32,768 B`.

The value of a resident workgroup is easy to measure without touching the kernel: the same code, the same work and the same output, only the dynamic LDS request changes. Inflating the request only changes how many workgroups fit, and the readings are identical whether the request is 42, 48 or 64 KB, which confirms the count and not the size is what matters:

| key | three workgroups | two workgroups | delta |
| --- | ---: | ---: | ---: |
| Q4_K `(32768, 512, 2048)` | 28.39 TF | 23.59 TF | `-16.9 %` |
| Q4_K `(2048, 512, 2048)` | 25.30 TF | 19.30 TF | `-23.7 %` |
| Q8_0 `(32768, 1024, 4096)` | 29.97 TF | 25.76 TF | `-14.1 %` |
| Q6_K `(32768, 2560, 6144)` | 23.57 TF | 21.25 TF | `-9.8 %` |
| Q2_0 `(32768, 12288, 2560)` | 32.28 TF | 26.81 TF | `-17.0 %` |

One workgroup out of three is worth `9.4 %` to `23.7 %`, which is larger than any single knob left in this record, and it is also the difference that separates the forward and backward bodies: the backward pipelined bodies address `16-18 KB`, run six to seven workgroups and are faster on identical work.

Buying a fourth workgroup means giving up the tile that fills the LDS, and the two ways to do that are measurable. A `J = 64` tile halves the activation tile to `28,928 B` and fits four workgroups, but it doubles the weight tile's traffic per output row because every block still loads the full `19,456 B` for half as many rows. Screened with the occupancy effect separated from the tile effect by launching the twin at both requests:

| key | J128 at three workgroups | J64 at four workgroups | J64 at three workgroups | occupancy part |
| --- | ---: | ---: | ---: | ---: |
| Q4_K `(2048, 512, 2048)` | 25.38 TF | 23.61 TF (`-7.0 %`) | 25.38 TF (`+0.0 %`) | `-6.9 %` |
| Q8_0 `(32768, 1024, 4096)` | 29.98 TF | 27.38 TF (`-8.7 %`) | 27.26 TF (`-9.0 %`) | `+0.5 %` |
| Q6_K `(32768, 2560, 6144)` | 23.53 TF | 21.24 TF (`-9.7 %`) | 20.51 TF (`-12.5 %`) | `+3.5 %` |
| Q2_0 `(32768, 12288, 2560)` | 32.29 TF | 28.86 TF (`-10.6 %`) | 25.04 TF (`-21.6 %`) | `+15.3 %` |

The fourth workgroup is real - it returns up to `15.3 %` where the tile meets it well - but the smaller tile costs more than it returns on every key, so `J = 64` stays rejected, now with the reason measured rather than assumed. The same arithmetic closes `MMQ_I = 32`.

One lever remained that would buy a workgroup without paying traffic: halving the stage depth (`MMQ_ITER_K` 256 to 128). The weight tile then holds `64 x 160 B = 10,240 B` instead of `19,456 B`, the request falls from `38,400 B` to `29,184 B` and four workgroups fit, while the bytes loaded and the barriers per 256 values stay the same because a stage's weight and activation loads already share one barrier. The weight row layout turned out to be exactly two 128-value halves side by side, so a stage is one of them: the loader writes one half, the dot's scale base moves to `MMQ_QUANT_INTS`, and the body runs one dot per stage. Q8_0 is the prototype, behind `MMQ_HALF_STAGE` with a `half_stage` catalog flag.

It reproduces the full-stage body bitwise, and it is slower:

| key | full stage, three workgroups | half stage, four workgroups | half stage, three workgroups | occupancy part |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 `(32768, 1024, 4096)` | 30.26 TF | 28.90 TF (`-4.51 %`) | 29.62 TF (`-2.08 %`) | `-2.43 %` |
| Q8_0 `(2048, 1024, 4096)` | 30.76 TF | 26.78 TF (`-12.92 %`) | 28.86 TF (`-3.28 %`) | `-7.21 %` |
| Q8_0 `(32768, 4096, 2048)` | 29.99 TF | 29.05 TF (`-3.11 %`) | 29.11 TF (`-2.83 %`) | `-0.21 %` |

Halving the stage costs `2-3 %` on its own - the loader and the dot each run twice as often for the same bytes - and the fourth workgroup pays nothing back, and on the smallest row set it costs another `7 %`. Together with the workgroup-inflation curve this locates the curve's shape: going from three workgroups down to two is expensive (`9-24 %`), but at three the body is already past the steep part, and the only way found to reach four - a smaller tile or a shorter stage - costs more than the extra waves return. The half-stage body stays in the tree behind its macro because it is exact, verified bitwise and inert for every deployed kernel, and because it is the only working four-workgroup forward body a future shape can start from.

## Resources

Retained Q4_K J128 bodies use `223 VGPR / 28-29 SGPR / 38,400 B LDS`. The K256 staged body uses `216 VGPR / 22 SGPR / 38,400 B LDS`. Its plain twin uses `213 / 22 / 38,400`.

## Evidence

```text
~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q4k_fixed2500.txt
~/tmp/torch-ggml-ops/qwen4_fwd/fwd_j64_m2048_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/fwd_j64_k2560_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/fwd_j64_final_v1.txt
~/tmp/torch-ggml-ops/prof/summary_fwd_wide.txt
~/tmp/torch-ggml-ops/prof/summary_q6k_pad.txt
~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q4k_v2.txt
~/tmp/torch-ggml-ops/qwen4_fwd/screen_k256_jtiles.txt
~/tmp/torch-ggml-ops/qwen4_fwd/ab_staged_k256.py
~/tmp/torch-ggml-ops/qwen4_fwd/cold_vs_warm.py
~/mgpusim/amd/tests/deterministic/gfx1151/gpu_clock.sh
~/mgpusim/amd/tests/deterministic/gfx1151/gpu_clock_helper.sh
~/tmp/torch-ggml-ops/qwen4_fwd/retune_log.txt
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_exact_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_before_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_after_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_exact_bracket_25.txt
~/tmp/torch-ggml-ops/mmq_fwd_final_components.txt
```

The Qwen4-Exp and GatedDeltaNet points are HIP-selected public cases: those shapes have no GGTensile problem key, so the deployment table serves them with HIP kernels. The harness launches the selected HIP body directly rather than through the public operator, whose window would include the activation producer. Their runs use the deployed Q8_1 producer and the same prepared inputs, the same `torch.mm` BF16 baseline on the same activation tensor, the same paired timing as the official protocol, and the same pinned `2500 MHz` clock as the table above:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q4k_v1.txt
```

The shared dense-forward kernels used to qualify the exact Q4 body are also retained here:

```text
~/tmp/torch-ggml-ops/mmq_fwd_baseline_primary_sequential.json
~/tmp/torch-ggml-ops/mmq_fwd_final_full.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_plan_control_9.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_before_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_after_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_exact_bracket_25.txt
```

Closed Q4_K directions include global J64/I128 rules, activation-half double buffering, decoded-weight LDS caching, speculative prefetch, split-K, persistent workgroups, direct-to-LDS forms unavailable on gfx1151, global padding/swizzle policies, and the wide `I=128` dense tile measured above. Any reopening must name a new decode or residency mechanism.
