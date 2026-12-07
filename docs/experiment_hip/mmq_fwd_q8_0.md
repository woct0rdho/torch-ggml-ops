# HIP MMQ Forward Q8_0 Experiment

## Scope

This record covers gfx1151 HIP packed-MMQ forward for DeepSeek Q8_0 weights.

The ordinary workload contains six geometry families. the language-model head is also retained as a separate Q8_0 chunk geometry. Q8_0 also carries the shared-expert down projection of the `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0` checkpoint, `(2560,640)` at the training token counts of a sequence length 2048 batch (B1/B4/B16). Its contraction is two and a half `K=256` stages, which the stage-indexed body of the other types cannot express, so it has a tail body of its own.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final kernel result

| Family | `(M,N,K)` | HIP TFLOPS | HIP/torch.mm | Kernel |
| ---: | --- | --- | --- | --- |
| Q-A | `(2048,1024,4096)` | 27.047 | 1.80x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| Q-A | `(8192,1024,4096)` | 27.676 | 1.47x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| Q-A | `(32768,1024,4096)` | 28.367 | 1.46x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| Q-B | `(2048,32768,1024)` | 25.961 | 1.45x | `dense_fwd_q8_0_k1024_j128_full_staged` |
| Q-B | `(8192,32768,1024)` | 26.215 | 1.46x | `dense_fwd_q8_0_k1024_j128_full_staged` |
| Q-B | `(32768,32768,1024)` | 26.249 | 1.46x | `dense_fwd_q8_0_k1024_j128_full_staged` |
| KV | `(2048,512,4096)` | 24.825 | 2.06x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| KV | `(8192,512,4096)` | 27.269 | 1.66x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| KV | `(32768,512,4096)` | 27.938 | 1.60x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| Output B | `(2048,4096,8192)` | 26.407 | 1.46x | `dense_fwd_q8_0_k8192_j128_full_staged` |
| Output B | `(8192,4096,8192)` | 27.173 | 1.44x | `dense_fwd_q8_0_k8192_j128_full_staged` |
| Output B | `(32768,4096,8192)` | 27.513 | 1.45x | `dense_fwd_q8_0_k8192_j128_full_staged` |
| Shared gate/up | `(2048,2048,4096)` | 27.457 | 1.63x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| Shared gate/up | `(8192,2048,4096)` | 28.098 | 1.65x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| Shared gate/up | `(32768,2048,4096)` | 28.630 | 1.65x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| Shared down | `(2048,4096,2048)` | 26.972 | 1.49x | `dense_fwd_q8_0_k2048_j128_full_staged` |
| Shared down | `(8192,4096,2048)` | 28.043 | 1.56x | `dense_fwd_q8_0_k2048_j128_full_staged` |
| Shared down | `(32768,4096,2048)` | 28.531 | 1.58x | `dense_fwd_q8_0_k2048_j128_full_staged` |
| Shared-expert down Qwen4 | `(2048,2560,640)` | 24.292 | 1.50x | `dense_fwd_q8_0_k640_j128_full_staged` |
| Shared-expert down Qwen4 | `(8192,2560,640)` | 25.792 | 1.21x | `dense_fwd_q8_0_k640_j128_full_staged` |
| Shared-expert down Qwen4 | `(32768,2560,640)` | 26.590 | 1.20x | `dense_fwd_q8_0_k640_j128_full_staged` |
| Shared-expert gate/up Qwen4-35B-A3B | `(2048,512,2048)` | 23.826 | 2.02x | `dense_fwd_q8_0_k2048_j128_full_staged` |
| Shared-expert gate/up Qwen4-35B-A3B | `(8192,512,2048)` | 26.855 | 1.68x | `dense_fwd_q8_0_k2048_j128_full_staged` |
| Shared-expert gate/up Qwen4-35B-A3B | `(32768,512,2048)` | 27.587 | 1.60x | `dense_fwd_q8_0_k2048_j128_full_staged` |
| Shared-expert down Qwen4-35B-A3B | `(2048,2048,512)` | 23.874 | 1.58x | `dense_fwd_q8_0_k512_j128_full_staged` |
| Shared-expert down Qwen4-35B-A3B | `(8192,2048,512)` | 25.469 | 1.56x | `dense_fwd_q8_0_k512_j128_full_staged` |
| Shared-expert down Qwen4-35B-A3B | `(32768,2048,512)` | 26.146 | 1.57x | `dense_fwd_q8_0_k512_j128_full_staged` |
| Hyper-connection `up` Qwen4-35B-A3B | `(2048,8192,256)` | 22.646 | 1.62x | `dense_fwd_q8_0_k256_j128_full_staged` |
| Hyper-connection `up` Qwen4-35B-A3B | `(8192,8192,256)` | 23.122 | 1.72x | `dense_fwd_q8_0_k256_j128_full_staged` |
| Hyper-connection `up` Qwen4-35B-A3B | `(32768,8192,256)` | 23.563 | 1.75x | `dense_fwd_q8_0_k256_j128_full_staged` |
| Hyper-connection `down` Qwen4-35B-A3B | `(2048,256,8192)` | 20.957 | 1.54x | `dense_fwd_q8_0_k8192_j128_full_staged` |
| Hyper-connection `down` Qwen4-35B-A3B | `(8192,256,8192)` | 27.041 | 2.75x | `dense_fwd_q8_0_k8192_j128_full_staged` |
| Hyper-connection `down` Qwen4-35B-A3B | `(32768,256,8192)` | 27.132 | 2.63x | `dense_fwd_q8_0_k8192_j128_full_staged` |
| LM head | `(32,129280,4096)` | 11.624 | 1.93x | `dense_fwd_q8_0_k4096_j64_bounded` |
| LM head | `(64,129280,4096)` | 23.175 | 3.44x | `dense_fwd_q8_0_k4096_j64_full_staged` |
| LM head | `(128,129280,4096)` | 26.684 | 2.93x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| LM head | `(256,129280,4096)` | 26.802 | 2.59x | `dense_fwd_q8_0_k4096_j128_full_staged` |
| LM head | `(512,129280,4096)` | 26.934 | 1.48x | `dense_fwd_q8_0_k4096_j128_full_staged` |

Every row is the deployed HIP body at a pinned `2500 MHz`, with the sample count sized from a `60 ms` measured-time budget per arm. Our bodies are paired against a second instance of themselves. The `HIP/torch.mm` ratio comes from a separate short `torch.mm` pass, because pairing a weight-bound row against the BF16 baseline depresses the measured HIP time. The ordinary rows run the exact staged `dense_fwd_q8_0_k<K>_j128_full_staged` artifacts. The LM head runs the bounded J64 body at M32 (the staged write-back is exact-tile only, so the bounded partial tile cannot use it), the full J64 staged body at M64, and the J128 staged bodies at M128 and above.

### The M=32 chunk keeps its J64 tile

The `(32,129280,4096)` chunk is the smallest row count in this matrix and runs at `11.62` TFLOPS against `23-27` for its siblings, so the tile was re-examined. A `J = 32` body would fill the chunk exactly instead of half a J64 tile, and it is `21.2 %` slower (`9.61` against `11.62`, `[+20.6, +21.7]` in both orders, bitwise identical output): a 32-row tile still runs the four-wave workgroup, so half the waves carry no rows and the weight traffic per output row doubles.

J64 stays, and the chunk is not a tiling problem at all: 129280 rows of 4096 eight-and-a-half-bit weights are `563 MB`, and the row's `2.917 ms` is `193 GB/s` against a measured DRAM ceiling near `250 GB/s`. A split-contraction cannot reduce those bytes - it spreads the same reads over more workgroups and adds partial writes and a reduction pass - so this row is at its roofline and stays where it is.

## Kernel implementation

The generic Q8_0 body used runtime M/N/K state, 248 VGPRs, 29 SGPRs, and 38,400 bytes of dynamic LDS. Exact specialization folds K, full-tile bounds, address state, and LM chunk geometry. The retained ordinary body uses a four-wave 128x128/K32 layout with width-16 Q8_0 decode and row-dependent LDS padding. The LM head uses active-two-wave M32, compact M64/M128 bodies, and two M256-style workgroups for M512.

Width32 decode, broad scalarization, and generic alternate row layouts were evaluated as kernel mechanisms rather than as host policy.

### Epilogue ablation

The dense forward body applies the weight scale and the activation scale per accumulator element per k block. Two ablations of that epilogue were built from the same rendered source with the same flags and timed against the unmodified build under the official case protocol on `dense_fwd_q8_0_k4096_j128_full` (`(2048,1024,4096)`), in one harness (`~/tmp/torch-ggml-ops/r3_epilogue/`). Both are wrong by construction and only their timing is meaningful.

| variant | time | TFLOPS | against unmodified |
| --- | ---: | ---: | ---: |
| unmodified | 0.557 ms | 30.85 | 1.000x |
| weight scale taken from one value per thread tile, conversion and final multiply kept | 0.520 ms | 33.02 | 1.070x |
| the whole per-element epilogue replaced by an integer sink | 0.697 ms | 24.66 | 0.799x |

The second row is not a usable mechanism and must not be read as one. The physical C fragment of this body is lane-major in the result rows, so each thread owns eight different rows and the ablation gives it a single row's weight scale, which coarsens the scale across rows where the quantizer genuinely assigns different values. What the measurement says is therefore narrower than it first appears: the per-element shared load and the extra product are worth `7%` if a single scale could serve a thread's rows, which no coarse effective scale block along the contraction can provide, because the epilogue evaluates `C * dA(row, block) * dB(column, block)` and both factors still vary per block after any contraction-side coarsening.

Deferring the scale needs both factors constant over the accumulation group, which in this body is only the 32 values of one block step, so the deferrable group is at most two matrix steps and the epilogue work can only halve, and only with a loop interchange that reloads the weight fragments.

The third row is the stronger signal: replacing the arithmetic with an integer chain is `20%` slower than the body it replaces, so the epilogue's conversions and multiplies sit in latency the body absorbs rather than in a resource it is short of. Together with the grouped measurements in `experiment_hip_grouped_mmq_fwd_q2_k.md` and `experiment_hip_grouped_mmq_fwd_pair_iq2_xxs.md`, this closes the coarse-scale item for the deployed bodies.

### Staged epilogue on every exact body

The Q8_0 bodies shipped the vendored write-back until the staged write-back was tested on them at the pinned clock, in both measurement orders, with a `200 ms` per-arm sample budget and a log-time confidence interval instead of a percentage gate. The candidate is the first arm, so a negative gap means the staged body is faster:

| body | M | gap | 95 % CI | verdict |
| --- | ---: | ---: | --- | --- |
| staged vs vendored, K4096 | 2048 | `-1.35 %` | `[-1.46, -1.25]` | staged |
| staged vs vendored, K8192 | 32768 | `-1.97 %` | `[-2.16, -1.79]` | staged |
| staged vs vendored, K2048 | 2048 | `-1.27 %` | `[-1.46, -1.08]` | staged |
| staged vs vendored, K1024 | 2048 | `-3.49 %` | `[-3.62, -3.37]` | staged |
| staged vs vendored, K640 tail | 2048 | `-4.21 %` | `[-4.42, -4.00]` | staged |
| staged vs vendored, K512 | 32768 | `-4.51 %` | `[-4.61, -4.41]` | staged |
| staged vs vendored, K256 | 32768 | `-8.08 %` | `[-8.26, -7.89]` | staged |
| staged vs vendored, K8192, 256 wide | 2048 | `-0.59 %` | `[-0.74, -0.45]` | staged |
| staged vs vendored, K2048, 512 wide | 2048 | `-0.90 %` | `[-1.24, -0.55]` | staged |
| staged vs vendored, J64 LM head | 64 | `-0.42 %` | `[-0.52, -0.32]` | staged |

The gain follows the epilogue's share exactly: `8.1 %` on the one-stage `K=256` hyper-connection `up`, `4.2-4.5 %` on the two-stage `K=512` and tail `K=640` bodies, `1.3-3.5 %` on four to sixteen stages, and `0.4-0.9 %` on the head and the narrow `K=8192` shape where the contraction is long and the tile is small. Every exact Q8_0 dense-forward control now ships the staged write-back.

The bounded LM-head body at `M=32` cannot: the staged write-back asserts an exact tile (`MMQ_EPILOGUE_STAGED` static-asserts `full_j`), because it reads back whole `J`-wide rows from LDS, and a bounded partial tile has no such row set. That body keeps the vendored write-back, so the `M=32` row is the one row in the table measured without it.

## Optimization log

### Baseline and exact shapes

The first DeepSeek baseline found ordinary Q8_0 at about `18.4-23.4` logical TFLOP/s. The generic LM-head M32/M64/M128 bodies took `5.395/5.630/5.859 ms`, exposing padded-row work. Quantization was only `0.3%` of LM M32 and `0.4%` of Q-B B1, but reached `26.3%` of KV B16 and `3.2%` of output-B B1.

The first exact Q8_0 bodies covered six ordinary geometries plus full and bounded LM rows. Exact specialization improved all 18 ordinary points by `9.18-21.75%`. LM M32/M64 improved by `47.40%/49.47%`, and M128/M256/M512 improved by `12.02-12.96%`. All retained bodies are zero-private and zero-spill.

The generic ordinary body was `248 VGPR / 29 SGPR / 38,400 B LDS`. Exact J128 reduced it to `216 VGPR / 28 SGPR`, and exact/bounded J64 used `132 VGPR / 28 SGPR`. A first I64/J32/K4096 body was rejected before timing because it created 48 private bytes and 11 VGPR spills. The retained exact policy therefore uses J64 only where small rows would otherwise be padded.

### Geometry, traversal, and LDS

J64 lost on full ordinary tiles: K4096 families lost `4.03-8.85%`, Q-B lost `6.03-8.78%`, K8192 output-B lost `3.75-7.12%`, and K2048 shared down lost `4.94-5.58%`. J64 remains useful only where small M would otherwise carry padded work.

The retained ordinary geometry was G2 128x128/K32. G0 64x64/K16, G1 128x64/K32, and G3 256x64/K32 were slower across the production families. Q8_0 row padding reduced representative LDS conflicts and derived latency, but stride 77 lowered the conflict metric while increasing actual LDS stalls and regressing every point by `3.83-12.86%`.

The accepted stride-76 body measured `7.73%` LDS bank conflict, about `7.5%` ALU stalled by LDS, 128-cycle derived LDS latency, about 11.6 active waves per CU, and about 66% L2 hit rate. Stride 77 reduced conflict to `5.12%` but raised LDS-stalled ALU to about `14.3%`. Its lower conflict score was not a performance win.

LM geometry retained active-two-wave M32, G0 M64, G1 M128, and G3 M256/M512. M32 limits cotangent loads, WMMA, and stores to two waves while retaining cooperative decode and barriers. Packed extraction and compact ownership improve the small chunks. M256/M512 remain constrained by packed traffic and accumulator occupancy.

### Traversal and closed controls

Changing only grouped-M traversal reduced Q-B B4/B16 by `38.77%/40.16%` and output-B B4/B16 by `42.03%/42.21%`. Further complete traversal correction reduced weighted ordinary packed latency by `4.51%/18.85%/26.41%` at B1/B4/B16. The normalized disassembly remained `98.16-98.83%` opcode-identical, showing that locality and launch mapping, not a new decoder, supplied the gain.

Activation-half double buffering was spill-free but lost `2-26%` because extra LDS and altered cadence outweighed fewer barriers. K-loop unrolling, stride-77 padding, broad width32 decode, decoded-weight LDS caching, split-K, GSU, Stream-K, persistent workgroups, and direct-to-LDS/direct-to-VGPR rewrites are closed for the current representation.

The remaining Q8_0 limit is representation cost: the packed kernel reconstructs int8 weights and scales while BF16 `torch.mm` starts from already decoded weights. A lossless payload/scale preparation layout is the next meaningful mechanism. A hidden BF16 shadow is not.

### Tail stage for the Qwen4 contraction

The Qwen4 shared-expert down shape contracts `640` values, which is two and a half `K=256` stages. The stage-indexed loader addresses rows in `K=256` units, so no stage count can express that length and the generic body silently computes a two-stage, 512-value contraction. The retained body gains a tail stage: the exact contraction length carries a `tail_values` of 128, the last stage loads the packed window that ends at the row end (values 384 to 639, still inside the row) and consumes only its upper half, which is exactly the last 128 values, and its stride is the true row length rather than the stage count so every stage addresses whole rows.

Only the Q8_0 loader indexes rows in 32-value blocks, so the mechanism exists for this type alone. The tail branch is compiled out of every other control, and all 243 pre-existing artifacts are byte-identical after the change.

A zero-padded `K=768` contraction would reach the same keys by doing `20%` more arithmetic, which the measured rate does not need: the tail body reaches `28.126/28.681/28.612 TFLOPS` at B1/B4/B16, in the same band as the other Q8_0 bodies, against `1.48x/1.20x/1.16x` over the BF16 baseline. Evidence: `~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q8k_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/fwd_q80_m32_j32_v1.txt`.

### Hoisted epilogue metadata

The epilogue metadata of this quant was hoisted out of the column loop in the same way the Q6_K body deploys it. Over the full ordinary-shape A/B with the official protocol the change is neutral here (per-shape ratios inside `0.99x` to `1.01x`, no consistent direction), so the shipped body keeps the vendored target. The result is independent of tolerance because the body only moves loads: the arithmetic and the accumulation order are unchanged. Evidence: `~/tmp/torch-ggml-ops/retune_fwd/official/`.

## Resources

Exact ordinary J128 bodies use `217 VGPR / 27 SGPR / 38,400 B LDS` staged (`216 / 28` vendored). The one-stage `K=256` body uses `205 VGPR / 21 SGPR`, and the tail `K=640` body `216 VGPR / 29 SGPR`. Exact J64 bodies use `134 VGPR / 27 SGPR / 28,928 B LDS` staged, and the bounded `M=32` body `132 VGPR / 27 SGPR`. No body spills.

## Evidence

```text
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_stride76_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p1_generic_before_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p1_exact_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p1_generic_after_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_k4096_j64_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_other_j64_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_stride77_25.json
~/tmp/torch-ggml-ops/mmq_fwd_final_components.txt
```

The Qwen4-Exp and Qwen4-35B-A3B points are HIP-only deployment cases: the deployment table carries them by geometry and the public launch resolves them from the HIP catalog (GGTensile is preferred wherever its catalog carries a key, and that comparison is out of scope here). Its run uses the deployed Q8_1 producer and the same prepared inputs, the same `torch.mm` BF16 baseline on the same activation tensor, and the same paired timing as the official protocol:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q8k_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q8k_v2.txt
~/tmp/torch-ggml-ops/qwen4_fwd/ab_q8k.txt
~/tmp/torch-ggml-ops/qwen4_fwd/ab_dense.py
~/tmp/torch-ggml-ops/qwen4_fwd/stats.py
~/tmp/torch-ggml-ops/qwen4_fwd/bf16_rows.py
```

Additional source-of-record artifacts for the initial DeepSeek geometry and standalone-bundle controls are:

```text
~/tmp/torch-ggml-ops/mmq_fwd_ds4_plan_baseline_9.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p1_exact_bracket_25.txt
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_k4096_j128_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_k4096_j64_control_25.txt
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_other_j128_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_other_j64_control_25.txt
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_prefetch_y_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_prefetch_baseline_25.json
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_prefetch_y_control_25.txt
~/tmp/torch-ggml-ops/mmq_fwd_ds4_p2_stride77_control_25.txt
~/tmp/torch-ggml-ops/mmq_fwd_qwen_plan_control_9.json
```

The kernel result is complete for the current packed Q8_0 arithmetic and traversal contract. Further gains require a new lossless representation or explicit activation reuse.
