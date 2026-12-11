# The MMB tile in f16 instead of bf16

Status: design record, not implemented. It exists so the next pass starts from the measurements rather than from the idea, and so the range analysis does not have to be redone.

## Why f16, when bf16 is the safer format

bf16 is the safer range. f16 is the faster arithmetic, and on this target the difference is not the conversion instruction - it is packed math:
- `gfx1151` has `V_PK_MUL_F16`, `V_PK_ADD_F16` and `V_PK_FMA_F16`: one VALU instruction operating on two 16-bit values, one per half of a VGPR (RDNA3.5 ISA §7.5, "Packed Math"). It has no packed bf16 arithmetic at all - the packed-math opcode table lists only `V_DOT2_F32_BF16` and the WMMA families, and no `V_PK_*_BF16`. So a bf16 decode pays one instruction per value for every multiply, and an f16 decode pays one per two.
- It has `V_CVT_PK_RTZ_F16_F32`: two f32 values to two f16 values in one instruction, round toward zero. There is no bf16 equivalent (`V_CVT_PK_BF16_F32` does not exist on this target, which is why the current decode synthesises the conversion from `v_add3_u32` plus a parity bit and packs with `v_perm_b32`).
- The WMMA rate is identical: `V_WMMA_F32_16X16X16_F16` and `..._BF16` both run at the measured `47.4` TFLOPS peak (`~/ComfyUI-FeatherOps/docs/gfx1151_reference.md`).

Precision also moves the right way. f16 carries ten mantissa bits and bf16 seven. bf16's advantage is only its eight-bit exponent. Inside the tile the values are products of a block scale and a small codebook magnitude, which is exactly the regime where the mantissa matters and the exponent does not.

Instruction counts per sixteen decoded values, from a standalone disassembly count of four formulations of the same unit (`~/tmp/torch-ggml-ops/f16_pass1/perm_probe.cu` and `decode_probe.cu`):

| formulation | instructions / 16 values | per value |
| --- | ---: | ---: |
| `__float2bfloat16` plus a manual pack (before the decode pass) | 100 | 6.25 |
| NaN-free integer RNE, `v_or` packing | 77 | 4.8 |
| NaN-free integer RNE, `v_perm_b32` packing (deployed now) | 62 | 3.9 |
| `v_cvt_pk_rtz_f16_f32`, f16 tile | 54 | 3.4 |
| `v_pk_fma_f16` on a subnormal-mantissa code, f16 tile | ~2 per pair | ~1 |

That last row is what the sibling implementation does: `ggml/src/ggml-cuda/mmb.cu` builds `{f16(d * 2^19), f16(m)}` and places the integer code at f16 mantissa bits [5,10), which is exactly `q * 2^-19` as a subnormal, so `v_pk_fma_f16(w, d*2^19, m)` produces two weights per instruction with no conversion at all.

The measured value of decode instructions is about `0.2 %` of wall time per `1 %` of the decode's VALU, taken from the 2026 decode pass: `-15.2 %` of `VALUInsts` bought `-2.9 %` on the single forward and `-3.4 %` on the paired gradient. A move from `62` to `~20` instructions per sixteen values is therefore worth roughly `7-9 %`, before the activation-stream consequences below.

## What the change touches

| piece | change |
| --- | --- |
| prepack (`torch_ggml_ops/mmb_prepack.py`) | none. f16 and bf16 are both two bytes, the tile byte counts and every alignment argument are unchanged |
| tile type (`backward_shared_b_tile`) | parameterise the element type, or alias it. The swizzle, grain, padding and fragment readers are dtype-independent at the byte level |
| swizzle / grain | unchanged in principle, but re-screen: the decode's store width and the fragment read width both stay four bytes per store, so the deployed `swizzle 8` / `grain 4` (forward) and `swizzle 8` / `grain 4` (backward) are the right starting points |
| the four decoders | the tail becomes `mmb_f16_pair(low, high)` = one `v_cvt_pk_rtz_f16_f32`, or the subnormal-mantissa form with `v_pk_mul_f16` |
| MMA | `wmma_f32_16x16x16_bf16` becomes `wmma_f32_16x16x16_f16`. The fragment type follows |
| epilogue | the accumulator is still f32 and the output tensor is still bf16, so the store conversion stays as it is, plus the reciprocal scale if the backward pre-scale is used |
| the A operand | this is the real change: WMMA requires both operands to be the same type, so the activation stream has to become f16 too |
| tests | the device tests compare against the float product of the dequantized weights, so they are unaffected by the tile's internal dtype. Only a changed accuracy gate would move |

The A operand is the whole difficulty, and it has three options, priced below.

## The range analysis

All of it is measured, not assumed. Artifacts: `~/tmp/torch-ggml-ops/f16_range/` (`weights.txt`, `swiglu.log`, `gradients2.log`, `e2e.log`).

### Weights: exact bound over every block of every expert tensor

Read from the real checkpoint (`Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`, 125.6 M blocks, every block's own scale nibble and its `d`):

| type | tensors | blocks | largest block scale `d` | bound on \|value\| | headroom to 65504 |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2_S | 24 | 25,165,824 | 0.01431 | 2.385 | 27,470x |
| IQ2_XS | 40 | 41,943,040 | 0.01663 | 2.771 | 23,640x |
| IQ2_XXS | 48 | 50,331,648 | 0.01515 | 1.873 | 34,970x |
| IQ3_XXS | 8 | 8,388,608 | 0.00395 | 1.897 | 34,530x |

The bound is the block's own `d` times the largest scale nibble (`15.5`) times the format factor (`0.25` for the IQ2 types, `0.5` for IQ3_XXS) times the largest codebook magnitude (`43`, `43`, `43`, `62`). It is an upper bound, and the structural statement is stronger than the measurement: `|value| <= d * 166.6` for IQ2 and `d * 480.5` for IQ3_XXS, so the weight side can only overflow f16 if a block scale above `136-393` appears, which is four orders of magnitude beyond any scale a quantizer produces. `d` itself is stored as f16 in the block header, so the only way out of range is the product.

### Forward activations: real forward pass

Forty MoE layers, real tokenized corpus, the top-8 routed experts of each token, evaluating `silu(gate_e(x)) * up_e(x)` with the checkpoint's own slabs:

| stream | max \|value\| | values above 65504 | below f16's smallest normal |
| --- | ---: | ---: | ---: |
| gate/up input (normed hidden) | 6.72 | 0 | 0.1-0.7 % |
| down input (SwiGLU, unscaled) | 8.04 | 0 | 0-0.7 % |
| down input times routing weight | 53.53 | 0 | - |

### Backward activations: real training step

One real step - next-token cross entropy, token mean, no loss scaling - through the same checkpoint, hooks at every MoE block, 40 layers x 64 tokens for the routed-output gradient and a four-token-per-layer sample for the gate and up gradients:

| stream | max \|value\| | margin to 65504 | below f16's smallest normal | below the subnormal floor |
| --- | ---: | ---: | ---: | ---: |
| gradient at the routed output (the down kernel's A) | 0.0513 | 1.3e6x | 8.7 % | 1.57 % |
| the same, times the routing weight | 0.470 | 1.4e5x | - | - |
| gradient at the expert input | 0.0223 | 2.9e6x | - | - |
| gradient at the gate / up outputs (the pair's A) | 0.0066 / 0.0069 | ~1e7x | - | - |

So the backward does not overflow either - it underflows. Its stream sits about `160x` below the forward's, and `8.7 %` of it is below f16's smallest normal while `1.57 %` is below the subnormal floor and would quantise to zero. Those values are about `3 %` of the per-layer RMS, so their energy share in a 2048-term dot product is `~1e-3`. The loss is real but small.

### Spike tolerance

Gradient magnitude scales with the loss convention, so the question is how far a spike can exceed the measured step. From twelve real runs (~250 k optimizer steps, `train/grad_norm`, pre-clip, fetched with `wandb.Api().scan_history`):

| run | steps | median | p99.9 | max | max/median |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen3-30b-a3b | 83,310 | 0.159 | 0.483 | 3.06 | 19.3x |
| qwen2.5-7b | 79,414 | 0.248 | 0.403 | 5.20 | 21.0x |
| deepseek-v4-flash | 28,930 | 0.422 | 0.989 | 7.06 | 16.7x |
| qwen3.6-35b-a3b | 10,203 | 0.184 | 0.598 | 2.64 | 14.4x |
| qwen3.8-125b-a6b | 10,979 | 0.256 | 0.638 | 1.98 | 7.8x |
| qwen3-235b-a22b | 14,307 | 0.163 | 1.136 | 44.53 | 272.7x |

Spikes are transient - one to nine steps above ten times the median out of tens of thousands - and the worst event in the project is `273x`. Applied to the measured activation gradient that is `0.0513 x 273 = 14.0`, still `4,700x` below the ceiling. The routing-weighted form reaches `128`, `511x` below. Reaching f16's limit would take a `1.3e6x` spike.

### Whole-model f16, as an upper bound on the damage

The same checkpoint run end to end with every tensor in f16 (weights dequantised to f16, residual stream, norms, router, embeddings - far more than this design changes), 128 real tokens: zero non-finite values in all forty layer outputs and in the logits, `max|logit| = 14.41` against bf16's `14.38`, identical top-1, cosine similarity `0.99727`. The whole-model drift is the residual stream losing bf16's exponent range, not overflow.

## The scaling policy this implies

- Weights: no scaling and no saturation. Measured headroom `23,600x`. The bound is structural.
- Forward activation: no scaling needed for this checkpoint (`8.04` against `65,504`), but a saturating conversion costs one packed `min`/`max` per two values and makes the kernel correct for any model. That is `mmb_f2h_sat` in the sibling implementation.
- Backward activation: an exact power-of-two pre-scale. `x 2^4` drops the subnormal share from `8.7 %` to `0.54 %`. `x 2^8` makes the whole distribution normal (RMS 0.8) and moves the flush threshold from `6e-8` to `2.3e-10`. A power-of-two scale is exact in f16, and the f32 epilogue divides by the same constant, so the cost is one immediate operand.
- If the subnormal-mantissa decode is used, the guard is `d * 2^19 <= 65504`, i.e. `d < 0.125`. The measured maximum is `0.0166`, a `7.5x` margin, and it is checkable at prepack time per tensor, which is where a fallback to the current bf16 decode belongs.

This is deliberately weaker than the sibling implementation's policy, which pays a saturating conversion on the hot path because its kernel serves any model at any scale. Here the guard can be a validation test: one case in `tests/test_mmb_kernels.py` that asserts `max|A| < 65504` and reports the subnormal share, so a future checkpoint that breaks the assumption fails a test instead of silently producing infinities.

## The A-stream decision

WMMA needs both operands in the same family, so the activation stream has to become f16. Three options, with their measured costs:

| option | cost | expected |
| --- | --- | :--- |
| convert in `load_a` | bf16 to f16 is exact for normal values: two shifts and one `v_cvt_pk_rtz_f16_f32` per pair, so `1.5` instructions per value. The forward loads `128` A values per lane per stage against `32` decoded values, so this adds `~96` instructions per stage for the `~54` the decode saves | loses |
| a producer kernel writing an f16 copy once per call | one pass of `M x K` reads and writes: `2.1 ms` at batch 16 on the down shape (`536 MB` at `256 GB/s`), `8.5 %` of that kernel's `24.8 ms`. It also removes the activation re-read pressure the ablation priced at `18 %` of the paired forward | plausible, needs measurement |
| keep A in bf16 and convert the fragment at read time | four packed conversions per MMA, and the fragment is read once per MMA | loses |

So the f16 tile is really the producer project: an f16 (or k-major f16) activation copy is what makes the decode cheap, and the decode's own gain is the smaller half of the case. That is consistent with the two ablations that exist: the paired forward spends `30 %` on the decode arithmetic and `18 %` on the activation loads, and both are additive on top of a `42.3 TF` core.

## Implementation sketch, if it is taken up

- `csrc/common/bf16_wmma.cuh`: add an f16 fragment and `wmma_f32_16x16x16_f16`, or templatise the existing pair on the element type.
- `csrc/common/shared_tile.cuh`: templatise `shared_bf16_tile`'s element type. The byte-level swizzle is unchanged.
- `csrc/mmb/grouped_mmb.cuh`: a format trait that produces `uint32_t` pairs of f16 (`v_cvt_pk_rtz_f16_f32`, or the subnormal-mantissa form), the A stream converted to f16, the epilogue's reciprocal scale for the backward.
- `torch_ggml_ops/mmb_prepack.py`: unchanged, then extended only if the subnormal-mantissa decode wants the `d` field folded into the row.
- Tests: keep the reference (the dequantised float product) and the existing `nrmse < 2.5e-3` gate. Add the range assertion above. The tile's dtype is internal, so a correct f16 tile should land at the same `nrmse` the bf16 tile does, `1.66e-3`.

## How to decide it, before writing the kernel

- Disassemble a decode probe with `v_cvt_pk_rtz_f16_f32` and with the subnormal-mantissa form and count instructions per 16 values. If it is not below `40`, the arithmetic half of the case is gone and only the producer is left.
- Probe `v_pk_mul_f16` and `v_cvt_pk_rtz_f16_f32` for denormal behaviour on this target with subnormal inputs. The ISA notes `DOT2_BF16_BF16` disables denorms and `DOT2_F16_F16` supports them, but says nothing about the packed arithmetic, and the backward's pre-scale decision depends on it.
- Measure the producer in isolation: one pass converting `M x K` bf16 to f16 at the three batches, against the activation-load share the ablation measured.
- Only then the body, as a candidate row against the deployed bf16 row in one session, with the alternating-arm protocol the 2026 decode pass used.

## What would close it

- A decode probe that does not get below `40` instructions per sixteen values: the arithmetic argument collapses.
- A producer that costs more than the activation share it removes: the paired forward's `18 %` is the ceiling, and at batch 16 the producer is already `8.5 %` of the down kernel.
- `v_pk_mul_f16` flushing denormals: the subnormal-mantissa decode cannot work, leaving only the conversion path.
- An `nrmse` that moves outside the gate for the deployed four types: unlikely given three more mantissa bits, but it is the one thing that cannot be reasoned about.

Provenance: `~/tmp/torch-ggml-ops/f16_range/{capture_activations.py, capture_swiglu.py, capture_gradients.py, e2e_f16_vs_bf16.py}` and their logs `weights.txt`, `swiglu.log`, `gradients2.log`, `e2e.log`. The wandb statistics in `/tmp/wandb_gradnorm.txt` and `/tmp/wandb_gradnorm35.txt`. The instruction-count probes in `~/tmp/torch-ggml-ops/f16_pass1/` (`perm_probe.cu`, `decode_probe.cu`). The sibling implementation `~/llama.cpp/ggml/src/ggml-cuda/mmb.cu` (`mmb_f2bf`, `mmb_pack2`, `g2_hs`, `g2_cvt8`, `mmb_f2h_sat`, `r2_bf2h2`, and commit `1b268381c` for the G2/G6 down kernels and their KLD measurement).
