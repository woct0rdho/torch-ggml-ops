# HIP MMQ Forward Q5_K Experiment

## Scope

This record covers gfx1151 HIP packed-MMQ forward for Q5_K weights.

Q5_K carries ordinary projections of the Qwen3.6-35B-A3B (APEX-I-Mini) and Qwen3.8-Flash-Next (GSQ-RCO-Q2_0) checkpoints, so alongside the families measured first the record covers the QSA attention key/value and output, shared-expert gate/up, GatedDeltaNet `in_proj_qkv`, and the language model head, at the training token counts of a sequence length 2048 batch (B1/B4/B16). The head is the untied `output.weight` of `(248320,2560)` and is called in chunks of 64, 128 and 256 rows.

GatedDeltaNet `out_proj` is deferred because wiring it needs the activation permutation.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final kernel result

| Family | `(M,N,K)` | HIP TFLOPS | HIP/torch.mm | Kernel |
| ---: | --- | --- | --- | --- |
| Narrow K/V/gate/up | `(2048,512,2048)` | 21.711 | 1.85x | `dense_fwd_q5_k_k2048_j128_full_staged` |
| Narrow K/V/gate/up | `(8192,512,2048)` | 23.593 | 1.48x | `dense_fwd_q5_k_k2048_j128_full_staged` |
| Narrow K/V/gate/up | `(32768,512,2048)` | 25.152 | 1.46x | `dense_fwd_q5_k_k2048_j128_full_staged` |
| Shared down | `(2048,2048,512)` | 21.960 | 1.45x | `dense_fwd_q5_k_k512_j128_full_staged` |
| Shared down | `(8192,2048,512)` | 23.437 | 1.44x | `dense_fwd_q5_k_k512_j128_full_staged` |
| Shared down | `(32768,2048,512)` | 24.133 | 1.44x | `dense_fwd_q5_k_k512_j128_full_staged` |
| QSA key/value | `(2048,512,2560)` | 22.248 | 1.87x | `dense_fwd_q5_k_k2560_j128_full` |
| QSA key/value | `(8192,512,2560)` | 23.734 | 1.47x | `dense_fwd_q5_k_k2560_j128_full` |
| QSA key/value | `(32768,512,2560)` | 25.201 | 1.44x | `dense_fwd_q5_k_k2560_j128_full` |
| QSA output | `(2048,2560,6144)` | 24.858 | 1.22x | `dense_fwd_q5_k_k6144_j128_full` |
| QSA output | `(8192,2560,6144)` | 25.784 | 1.50x | `dense_fwd_q5_k_k6144_j128_full` |
| QSA output | `(32768,2560,6144)` | 26.092 | 1.51x | `dense_fwd_q5_k_k6144_j128_full` |
| Shared-expert gate/up | `(2048,640,2560)` | 22.570 | 1.843x | `dense_fwd_q5_k_k2560_j64_full_staged` |
| Shared-expert gate/up | `(8192,640,2560)` | 24.220 | 1.904x | `dense_fwd_q5_k_k2560_j128_full_staged` |
| Shared-expert gate/up | `(32768,640,2560)` | 25.324 | 1.97x | `dense_fwd_q5_k_k2560_j128_full` |
| GatedDeltaNet QKV APEX-I-Mini | `(2048,8192,2048)` | 25.330 | 1.31x | `dense_fwd_q5_k_k2048_j128_full_staged` |
| GatedDeltaNet QKV APEX-I-Mini | `(8192,8192,2048)` | 25.849 | 1.31x | `dense_fwd_q5_k_k2048_j128_full_staged` |
| GatedDeltaNet QKV APEX-I-Mini | `(32768,8192,2048)` | 25.979 | 1.30x | `dense_fwd_q5_k_k2048_j128_full_staged` |
| Language model head | `(64,248320,2560)` | 23.752 | 3.91x | `dense_fwd_q5_k_k2560_j64_full` |
| Language model head | `(128,248320,2560)` | 24.890 | 2.772x | `dense_fwd_q5_k_k2560_j128_full_staged` |
| Language model head | `(256,248320,2560)` | 25.155 | 1.391x | `dense_fwd_q5_k_k2560_j128_full_staged` |
| Language model head Qwen4-35B-A3B | `(64,248320,2048)` | 23.814 | 4.36x | `dense_fwd_q5_k_k2048_j64_full` |
| Language model head Qwen4-35B-A3B | `(128,248320,2048)` | 24.887 | 2.77x | `dense_fwd_q5_k_k2048_j128_full_staged` |
| Language model head Qwen4-35B-A3B | `(256,248320,2048)` | 25.146 | 1.40x | `dense_fwd_q5_k_k2048_j128_full_staged` |
| Language model head Qwen4-35B-A3B | `(512,248320,2048)` | 25.339 | 1.46x | `dense_fwd_q5_k_k2048_j128_full_staged` |

## Kernel implementation

The retained body uses the four-wave `I=64`, `J=128`, K256 geometry with Q5-specific low/high payload reconstruction, signed scales, and FP32 correction. Exact K512, K2048, K2560, and K6144 wrappers fold packed-row bytes and full-tile bounds while preserving a generic bounds-safe fallback. The 64-row head chunk uses a J64 exact body so a chunk smaller than one J128 tile does not idle half of it.

Q5-specific payload state is kept bounded to the active reduction phase. Broad cross-iteration packed prefetch was rejected because longer live ranges outweighed the load savings.

## Optimization log

### Initial producer and tiled body

The shared Q8_1 producer was changed from one 64-thread workgroup per padded row/block to one 512-thread workgroup per real row. The narrow Q4_K producer diagnostic fell from `5,105.979 us` to `886.928 us` at M32768. The four-wave tiled MMQ body then became the retained Q5_K foundation, replacing scalar 16x16 ownership with cooperative decode, LDS staging, and multiple WMMA accumulators.

### Q5 extraction and LDS choices

Q5_K padding did not transfer from Q4_K: the broad padded layout regressed Q5_K and was rejected. Explicit aligned fragment loads also regressed Q5_K by about `2-4%` in the shared cross-format kernels. The final Q5 path therefore keeps its own packed extraction and four-BF16 shared-down layout rather than inheriting a global padding or vector-load rule.

The exact Qwen wrappers improved their generic kernels by `11.66-32.60%`. Narrow Q5 extraction is selected by row regime in the measured kernel records: scalar extraction improved the smallest row count by `17.41%`, but regressed the larger row counts by `2.34%` and `6.52%`. Shared-down Q5 retained the four-BF16 XOR layout after an isolated swizzle8 gain failed to survive the complete matrix.

The cross-format extraction kernels also established that Q5 padding regresses, while generic aligned fragment loads lose about `2-4%`. Shared-down alternatives with 4x4 or 1x16 ownership reached roughly `7.3-9.2 ms`. K64 reached `6.565 ms`, and disabling packed-byte prefetch reduced the artifact to 234 VGPRs but reached `6.186 ms`. These kernels closed the local tile and register-pressure neighborhood rather than only one source variant.

The standalone small-route J32 body improved nonuniform routes by approximately `14-16%` but regressed the uniform route. That is why the small-row mechanism is retained as a bounded Q5 identity and not treated as a universal replacement.

### Closed mechanisms

Global J64, I128, alternate workgroup sizes, K64, activation-half double buffering, decoded-weight LDS caching, broad packed prefetch, split-K, persistent workgroups, generic swizzle rules, and the wide `I=128` dense tile are closed for the current Q5 representation. A future experiment must first demonstrate lower decode state or a lossless prepared representation.

### Staged epilogue, and the decision rule behind it

The staged write-back replaces the per-row half store with an LDS round trip, eight contiguous columns per lane and one `global_store_b128`. It is bitwise identical to the plain write-back. Every candidate below was measured at the pinned `2500 MHz`, in both measurement orders, with the sample count sized from a `60 ms` measured-time budget per arm (`200 ms` for these A/B runs) and the decision taken from a 95 % confidence interval on the log-time gap rather than a fixed percentage gate. The first arm of each row is the candidate, so a negative gap means the candidate is faster.

| body | M | gap | 95 % CI | verdict |
| --- | ---: | ---: | --- | --- |
| staged vs plain, K512 | 2048 | `-5.96 %` | `[-6.31, -5.62]` | staged |
| staged vs plain, K512 | 8192 | `-3.44 %` | `[-3.56, -3.31]` | staged |
| staged vs plain, K512 | 32768 | `-3.78 %` | `[-3.88, -3.68]` | staged |
| staged vs plain, K2048 | 2048 | `-1.08 %` | `[-1.24, -0.92]` | staged |
| staged vs plain, K2048 | 8192 | `-1.49 %` | `[-1.66, -1.31]` | staged |
| staged vs plain, K2048 | 32768 | `-1.50 %` | `[-1.61, -1.38]` | staged |
| staged vs plain, K2048, J64 head | 64 | `-0.08 %` | `[-0.23, +0.07]` | equivalent |
| staged vs plain, K2560 | 2048 | `-0.15 %` | `[-0.39, +0.10]` | equivalent |
| staged vs plain, K6144 | 2048 | `+0.75 %` | `[+0.37, +1.13]` | plain |
| staged vs plain, K6144 | 32768 | `-0.26 %` | `[-0.39, -0.12]` | staged |

The short contractions are where the epilogue has weight: on `K512` two stages pay one write-back per `2.1 M` multiply-accumulates and the staged path is worth `3.4-6.0 %`. On `K2048` it is worth `1.0-1.5 %`. On ten and twenty-four stages the gap is at or below the resolution of the pair, and `K6144` even pays a little at `M=2048`. `K512` and `K2048` therefore ship the staged body and `K2560`, `K6144` and the 64-row head keep the plain one. The `K2048` J64 head body is unchanged: its interval straddles zero.

Two protocol bugs were found and fixed while doing this. The clock ramp helper enqueued its warm-up launches without synchronizing, so a two-second ramp left a multi-second device backlog that the first `measure` call paid for (a head row read `45.8 s` of wall clock for `0.1 s` of kernel time). The ramp now synchronizes every launch. And the sweep used to pair every row against the BF16 baseline, which at a weight-bound `M=64` head row depressed the measured HIP time by `2.9x`. Our bodies are now paired against a second instance of themselves, and `torch.mm` is timed separately only for the ratio column.

### The Qwen4-35B-A3B untied head at K=2048

The second Qwen4 checkpoint's head is `Q5_K (248320,2048)`, the counterpart of the Qwen3.6 head at `K=2560` and of the Q6_K Qwen4 head at the same geometry. The `K2048` exact wrappers already existed, so the head needed only the J64 chunk body (`dense_fwd_q5_k_k2048_j64_full`) and the exact `M=64` launch.

A chunk smaller than one J128 tile idles half of it: at `M=64` the J64 body runs `2.733 ms` against `5.279 ms` for J128, a `93 %` gap whose interval is `[+92.7, +93.6]` measured the other way round. The J128 bodies serve the 128-, 256- and 512-row chunks, where the staged write-back is worth `1.0-1.6 %`.

The rows are deployed through the HIP-only path: `(Q5_K, 248320, 2048)` has no GGTensile problem key, so the deployment table carries it by geometry and the public launch resolves it from the HIP catalog, which is the same route the Q4_K hyper-connection projections take. The deployment inventory is keyed by geometry rather than by checkpoint, so the same entries serve any checkpoint with these shapes.

### J64 on the 640-wide row at M=2048

The `(2048,640,2560)` row takes the J64 tile: the result is five column tiles wide, so at `M=2048` the J128 grid is eighty workgroups against three per WGP, and halving the tile doubles the row tiles and the resident workgroups. It is worth `6.2 %` (`21.18` to `22.57` TFLOPS, `[-6.59, -5.85]` in the paired protocol, bitwise identical to the J128 body). The same twin is `7.1 %` slower on the 512-wide row of the same contraction, and `Q4_K` takes the identical change on the 640-wide row (`-8.38 %`) while `Q6_K` is dead level there, so the tile is a per-key choice rather than a new global rule.

### Staged write-back on the K2560 chunks

This type's `K2560` and `K6144` rows shipped the plain write-back, and the staged twin existed for the `K2560` wrappers without ever being screened on them: the epilogue round that introduced the staged body for this type only covered `K512` and `K2048`. Screened at the pin, twelve `K2560`/`K6144` rows against their staged twin, three take it and nine keep the plain body:

| key | gap | 95 % CI |
| --- | ---: | --- |
| `(8192,640,2560)` | `-1.48 %` | `[-1.79, -1.17]` |
| `(128,248320,2560)` | `-0.73 %` | `[-0.88, -0.58]` |
| `(256,248320,2560)` | `-1.13 %` | `[-1.29, -0.97]` |

Every other row is inside its interval or prefers the plain body - at `(32768,640,2560)` the staged body is `0.36 %` slower with an interval that excludes zero - and several comparisons disagree between measurement orders at the `0.2-0.3 %` scale, which is why only the three rows above moved. `K6144` keeps the plain body everywhere, as the Q6_K record also found for that contraction.

### Hoisted epilogue metadata

The epilogue metadata of this quant was hoisted out of the column loop in the same way the Q6_K body deploys it. Over the full ordinary-shape A/B with the official protocol the change is neutral here (per-shape ratios inside `0.99x` to `1.01x`, no consistent direction), so the shipped body keeps the vendored target. The result is independent of tolerance because the body only moves loads: the arithmetic and the accumulation order are unchanged. Evidence: `~/tmp/torch-ggml-ops/retune_fwd/official/`.

### K2560, K6144, and the chunked head

The Qwen4-Exp shapes added two contraction lengths, `K=2560` and `K=6144`, and the untied head. Exact specialization over the generic kernel is worth `2.4-13.6%` on the new projection shapes (`1.082-1.136x` on the narrow `(512,2560)`, `1.024-1.046x` on the QSA output, `1.051-1.066x` on shared-expert gate/up, `1.081-1.089x` on the APEX-I-Mini `(8192,2048)`), in the same range as the K512 and K2048 wrappers.

The wide `I=128` tile was rendered for this type as well. It does not pay: `1.210x` slower on `(512,2560)` at `M=2048` and `1.052-1.057x` slower at `M=32768` on the two widest shapes, so it is not deployed.

The head is a `(248320,2560)` projection called in chunks, and each chunk size is its own problem key, so the deployment carries a body for every chunk a caller may feed it. A 64-row chunk fills half of a J128 tile, so it gets its own J64 body: `2.733 ms` against `5.279 ms` at the pinned clock, a `93 %` gap. The 128-, 256- and 512-row chunks take the J128 staged body. At `M=512` it runs `25.339` against `25.146 TFLOPS` at `M=256`, and how many rows to feed per call is the caller's trade against its logits footprint (`127 MB` at 256 rows, `254 MB` at 512) rather than a kernel property.

## Resources

Retained Q5_K J128 bodies use `226 VGPR / 27 SGPR / 38,400 B LDS`. The staged write-back adds three registers for `245 VGPR / 27 SGPR / 38,400 B LDS` with no spills. The J64 head body uses `152 VGPR / 27 SGPR / 28,928 B LDS` (`154` staged).

## Evidence

```text
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_exact_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_before_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_after_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_exact_bracket_25.txt
~/tmp/torch-ggml-ops/mmq_fwd_final_components.txt
```

The Qwen4-Exp, GatedDeltaNet and head points are HIP-selected public cases: those shapes have no GGTensile problem key, so the deployment table serves them with HIP kernels. The harness launches the selected HIP body directly rather than through the public operator, whose window would include the activation producer. Their runs use the deployed Q8_1 producer and the same prepared inputs, the same `torch.mm` BF16 baseline on the same activation tensor, and the same paired timing as the official protocol:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q5k_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q5k_v2.txt
~/tmp/torch-ggml-ops/qwen4_fwd/fwd_q5k_staged_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/fwd_j64_k2560_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/fwd_j64_final_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/ab_dense.py
~/tmp/torch-ggml-ops/qwen4_fwd/stats.py
~/tmp/torch-ggml-ops/qwen4_fwd/bf16_rows.py
```

The exact Q5 qualification also uses the common sequential baseline and full exact-wrapper bracket:

```text
~/tmp/torch-ggml-ops/mmq_fwd_baseline_primary_sequential.json
~/tmp/torch-ggml-ops/mmq_fwd_final_full.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_plan_control_9.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_before_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_after_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_exact_bracket_25.txt
```

The current result is a shape-specific packed decoder, not evidence that Q5_K should use the Q4_K schedule or that a single padding/swizzle policy is portable across quant types.
