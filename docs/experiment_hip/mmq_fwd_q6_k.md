# HIP MMQ Forward Q6_K Experiment

## Scope

This record covers the Qwen language-model-head Q6_K forward kernel on gfx1151, and the Qwen4-Exp ordinary projections that share the type.

Q6_K also carries the QSA attention key/value and output and shared-expert gate/up shapes of the `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0` checkpoint at hidden size 2560, at the training token counts of a sequence length 2048 batch (B1/B4/B16).

The type appears in no GatedDeltaNet `in_proj_qkv` or `in_proj_z` tensor, and GatedDeltaNet `out_proj` stays deferred because wiring it needs the activation permutation.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final kernel result

| Family | `(M,N,K)` | HIP TFLOPS | HIP/torch.mm | Kernel |
| ---: | --- | --- | --- | --- |
| Language model head | `(64,248320,2048)` | 19.817 | 3.60x | `dense_fwd_q6_k_k2048_j64_full_hoisted_staged` |
| Language model head | `(128,248320,2048)` | 21.929 | 2.43x | `dense_fwd_q6_k_k2048_j128_full_hoisted_staged` |
| Language model head | `(256,248320,2048)` | 21.979 | 1.22x | `dense_fwd_q6_k_k2048_j128_full_hoisted_staged` |
| QSA key/value | `(2048,512,2560)` | 18.908 | 1.59x | `dense_fwd_q6_k_k2560_j128_full_hoisted` |
| QSA key/value | `(8192,512,2560)` | 21.575 | 1.34x | `dense_fwd_q6_k_k2560_j128_full_hoisted` |
| QSA key/value | `(32768,512,2560)` | 22.122 | 1.26x | `dense_fwd_q6_k_k2560_j128_full_hoisted` |
| QSA output | `(2048,2560,6144)` | 22.339 | 1.10x | `dense_fwd_q6_k_k6144_j128_full_hoisted` |
| QSA output | `(8192,2560,6144)` | 22.439 | 1.30x | `dense_fwd_q6_k_k6144_j128_full_hoisted` |
| QSA output | `(32768,2560,6144)` | 22.573 | 1.31x | `dense_fwd_q6_k_k6144_j128_full_hoisted` |
| Shared-expert gate/up | `(2048,640,2560)` | 19.237 | 1.59x | `dense_fwd_q6_k_k2560_j128_full_hoisted` |
| Shared-expert gate/up | `(8192,640,2560)` | 22.032 | 1.74x | `dense_fwd_q6_k_k2560_j128_full_hoisted` |
| Shared-expert gate/up | `(32768,640,2560)` | 22.247 | 1.73x | `dense_fwd_q6_k_k2560_j128_full_hoisted` |
| QSA query (Qwen4-35B-A3B) | `(2048,8192,2048)` | 21.966 | 1.14x | `dense_fwd_q6_k_k2048_j128_full_hoisted_staged` |
| QSA query (Qwen4-35B-A3B) | `(8192,8192,2048)` | 22.288 | 1.12x | `dense_fwd_q6_k_k2048_j128_full_hoisted_staged` |
| QSA query (Qwen4-35B-A3B) | `(32768,8192,2048)` | 22.330 | 1.12x | `dense_fwd_q6_k_k2048_j128_full_hoisted_staged` |
| QSA key/value (Qwen4-35B-A3B) | `(2048,512,2048)` | 18.641 | 1.60x | `dense_fwd_q6_k_k2048_j128_full_hoisted_staged` |
| QSA key/value (Qwen4-35B-A3B) | `(8192,512,2048)` | 21.427 | 1.36x | `dense_fwd_q6_k_k2048_j128_full_hoisted_staged` |
| QSA key/value (Qwen4-35B-A3B) | `(32768,512,2048)` | 22.121 | 1.29x | `dense_fwd_q6_k_k2048_j128_full_hoisted_staged` |
| QSA output / GatedDeltaNet out_proj (Qwen4-35B-A3B) | `(2048,2048,4096)` | 21.992 | 1.31x | `dense_fwd_q6_k_k4096_j128_full_hoisted` |
| QSA output / GatedDeltaNet out_proj (Qwen4-35B-A3B) | `(8192,2048,4096)` | 22.336 | 1.32x | `dense_fwd_q6_k_k4096_j128_full_hoisted` |
| QSA output / GatedDeltaNet out_proj (Qwen4-35B-A3B) | `(32768,2048,4096)` | 22.539 | 1.31x | `dense_fwd_q6_k_k4096_j128_full_hoisted` |

Every row is the deployed HIP body at a pinned `2500 MHz`, with the sample count sized from a `60 ms` measured-time budget per arm. Our bodies are paired against a second instance of themselves. The `HIP/torch.mm` ratio comes from a separate short `torch.mm` pass, because pairing a weight-bound row against the BF16 baseline depresses the measured HIP time. The head chunks beat BF16 `torch.mm` by `3.60x` at `M=64` and `1.22x` at `M=256`, and the projection shapes stay above the baseline from `1.10x` up.

## Kernel implementation

Q6_K retains the four-wave MMQ foundation. The exact production bodies use J64 for small rows and J128 for larger rows. M256 uses two M128-style workgroups rather than one wider accumulator tile. The deployed bodies use the hoisted epilogue described below: the per-row scale pair is read and converted once per contraction step instead of once per accumulator element and column tile.

The common exact geometry is `I=64`, with 128 threads and K256 reduction steps, and exact wrappers for K2048, K2560, K4096 and K6144. The `K4096` wrapper is the one the Qwen4-35B-A3B `o_proj`/`out_proj` shape added, and it is a plain exact specialization of the same body. Q6-specific state is kept separate from Q3_K, Q4_K, and Q5_K identities. It is not valid to infer Q6 performance from another quant decoder's extraction or LDS layout.

## Optimization log

### Small-row geometry

The forward-specific source matrix is the final table above. A historical Q6 forward control improved M64 from `7.413 ms` to `4.202 ms` after J64 removed padded-row arithmetic. M128 and M256 did not benefit from a global J64 rule. The `5.357/9.863`, `9.084/14.480`, and `11.726/19.010 ms` rows belong to the separate backward Q6 experiment and are intentionally not copied into this forward record.

The M64 128-byte decoded-weight stride mapped row starts to the same LDS bank phase. The 16-BF16 XOR layout roughly halved latency without increasing LDS. M128 benefited from exact loader ownership. M256 was faster as two smaller workgroups because added workgroup parallelism and lower accumulator pressure outweighed repeated packed decode.

Two apparently fast M256 N=5/N=7 measurements were invalid because the N tile did not divide the 2,048-column result. The corrected N=7 body measured `29.628 ms`. K16/K64, M128 N3, M64 N3/N4, and alternate four-/16-BF16 layouts were rejected.

### Exact specialization and arithmetic boundary

Exact Q6 specialization reduced bounds and K state while retaining the packed arithmetic order. Q6 M256 is representation/arithmetic-bound: Q8_1 preparation is below `0.1%` of the call, exact bounds/K state adds only `2.09-2.56%`, and the packed result remains `16.568 ms` versus `13.462 ms` BF16.

A possible effective-scale loader would stage `float(block_d * scale)` once per row/K iteration. Any future test requires a stable complete-call gain and no M64/M128 regression.

### Hoisted epilogue metadata

The vendored Q6_K vec-dot target reloads `x_df` and the int8 scale array inside the column loop even though both depend only on the row and the contraction step. The hoisted body computes the row product `x_df[i * sram_stride] * sc[k01 / 4]` once per row and contraction step, outside the column loop, and keeps the same association and accumulation order, so the arithmetic is unchanged and only the placement of the loads moves.

A dense-forward A/B over all 50 ordinary shapes with the official protocol reports `1.270x`, `1.300x` and `1.299x` for the three language-model-head shapes and neutral or sub-percent effects for Q3_K, Q4_K, Q5_K and Q8_0, whose targets are either dominated by other costs or already hoisted by the compiler. Only the Q6_K keys deploy the hoisted body. Evidence: `~/tmp/torch-ggml-ops/retune_fwd/official/hoisted_OrdinaryForward_qwen.json`, `~/tmp/torch-ggml-ops/retune_fwd/ab.py`.

### K2560, K6144, and the hoisted epilogue on the new shapes

The Qwen4-Exp shapes added two contraction lengths, `K=2560` and `K=6144`, to the head's `K=2048`. The hoisted epilogue is not a head-only effect: on the nine new projection points it beats the vendored target by `1.247-1.354x`, and it beats the generic control by `1.336-1.404x`, so the new keys deploy the hoisted K2560 and K6144 bodies. On the head it reproduces the recorded movement (`1.286-1.317x` over the vendored target, `2.404x` at `M=64` where the generic control is also stuck on a J128 tile), so the head rows are unchanged. Hoisted and vendored outputs are bitwise identical on all new shapes and both head chunks, which is the expected result of moving loads without touching the arithmetic.

### Staged epilogue on Q6_K, and the Qwen4-35B-A3B projections

Q6_K already deploys the hoisted metadata body. The staged write-back was tested on top of it, in both measurement orders, with the sample count from a `200 ms` per-arm budget and a log-time confidence interval instead of a percentage gate. The candidate is the first arm, so a negative gap means the staged body is faster:

| body | M | gap | 95 % CI | verdict |
| --- | ---: | ---: | --- | --- |
| staged vs hoisted, head J64 | 64 | `-0.66 %` | `[-0.76, -0.56]` | staged |
| staged vs hoisted, head J128 | 128 | `-0.30 %` | `[-0.39, -0.21]` | staged |
| staged vs hoisted, head J128 | 256 | `-0.40 %` | `[-0.49, -0.32]` | staged |
| staged vs hoisted, K2048, 512 wide | 2048 | `-0.44 %` | `[-0.69, -0.19]` | staged |
| staged vs hoisted, K2048, 512 wide | 32768 | `-1.00 %` | `[-1.10, -0.91]` | staged |
| staged vs hoisted, K2048, 8192 wide | 2048 | `-0.13 %` | `[-0.23, -0.02]` | staged |
| staged vs hoisted, K2048, 8192 wide | 32768 | `-0.73 %` | `[-0.86, -0.59]` | staged |
| staged vs hoisted, K2560 | 2048 | `+0.37 %` | `[+0.17, +0.58]` | hoisted |
| staged vs hoisted, K2560 | 32768 | `-0.17 %` | `[-0.25, -0.08]` | staged |
| staged vs hoisted, K4096 | 2048 | `+0.72 %` | `[+0.64, +0.80]` | hoisted |
| staged vs hoisted, K4096 | 32768 | `+0.73 %` | `[+0.53, +0.92]` | hoisted |
| staged vs hoisted, K6144 | 2048 | `+0.61 %` | `[+0.51, +0.71]` | hoisted |

The `K2048` keys are where the epilogue keeps a visible share of a short contraction, so those deploy the staged write-back: the head at `M=64` uses the J64 staged body and the 128/256 chunks and both Qwen4-35B-A3B `K2048` keys use the J128 one. `K2560`, `K4096` and `K6144` keep the hoisted body, where staging is neutral at best and `0.6-0.7 %` slower at worst. Hoisting itself remains the large effect: a staged-but-not-hoisted twin runs `33 %` slower on `K2048` and `37-39 %` slower on `K4096`.

The same A/B qualified the new keys. `(2048,4096)` is a new wrapper, and the vendored target is `37.9-39.0 %` slower than the hoisted one there, which is the same relationship the head and the `K2560`/`K6144` shapes recorded. The three Qwen4-35B-A3B keys deploy as HIP controls. The public launch still prefers GGTensile where its catalog carries the key, and a HIP-versus-GGTensile speed comparison is deliberately out of scope here.

### Where the remaining gap sits

One `rocprofv3` run of this body at `(8192,512,2048)` with `L2CacheHit VALUInsts LDSBankConflict` reads `0.764 ms`, `26395` VALU instructions, a `77.0 %` L2 hit rate and `43.5 %` LDS bank conflicts, against `0.618 ms` and `11163` VALU instructions for the Q8_0 body at the same key. The VALU count is the decode, and it is the whole gap: the two bodies have the same LDS request, the same occupancy and the same L2 behaviour. The bank-conflict rate is not the lever - a stride-pad probe on this body halves it (`43.5 %` to `26.1 %`) and makes the body `16 %` slower, so the counter is reporting the 6-bit decode stores rather than a critical-path stall. The record's `F16`/effective-scale experiments and a decode-strength rewrite are the directions that survive that measurement. The stride, the epilogue and the occupancy are all measured and closed.

### Closed mechanisms

Global J64, I128, workgroup-size, K-unroll, activation double buffering, decoded-weight LDS caching, speculative prefetch, split-K, persistent workgroups, and broad swizzle sweeps are closed. A transient BF16 stage lost by `44.21%` even while excluding decode computation and required about 1.145 GB incremental peak allocation.

## Resources

Retained Q6_K J128 bodies use `210 VGPR / 27 SGPR / 38,400 B LDS` (`212` staged). The small-row J64 body uses `136 VGPR / 27 SGPR / 28,928 B LDS` (`144` staged). No body spills.

## Evidence

```text
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_exact_25.json
~/tmp/torch-ggml-ops/mmq_fwd_final_components.txt
```

The Qwen4-Exp and Qwen4-35B-A3B points are HIP-only deployment cases: the deployment table carries them by geometry, the public launch resolves them from the HIP catalog, and the harness measures the HIP body the table selects. Their runs use the deployed Q8_1 producer, the same prepared inputs, the same `torch.mm` BF16 baseline on the same activation tensor, and the same paired timing as the tracked protocol:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q6k_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/pc_sample_q6k_fwd_v1.txt
~/tmp/torch-ggml-ops/prof/summary_fwd_wide.txt
~/tmp/torch-ggml-ops/prof/summary_q6k_pad.txt
~/tmp/torch-ggml-ops/qwen4_fwd/sweep_q6k_v2.txt
~/tmp/torch-ggml-ops/qwen4_fwd/ab_q6k.txt
~/tmp/torch-ggml-ops/qwen4_fwd/ab_dense.py
~/tmp/torch-ggml-ops/qwen4_fwd/stats.py
~/tmp/torch-ggml-ops/qwen4_fwd/bf16_rows.py
```

The source-of-record set also includes the generic Qwen matrix and the exact wrapper bracket used to separate Q6 movement from placement variance:

```text
~/tmp/torch-ggml-ops/mmq_fwd_baseline_primary_sequential.json
~/tmp/torch-ggml-ops/mmq_fwd_final_full.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_plan_control_9.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_before_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_generic_after_25.json
~/tmp/torch-ggml-ops/mmq_fwd_qwen_p4_exact_bracket_25.txt
```

A prepared integer-plus-scale representation remains the only credible path beyond the current Q6 packed decoder. It would need explicit storage, preparation, invalidation, and memory accounting. Those are outside this kernel record.
