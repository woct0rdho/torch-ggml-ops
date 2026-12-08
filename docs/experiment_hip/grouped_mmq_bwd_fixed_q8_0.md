# HIP Fixed-Grouped MMQ Backward Q8_0 Experiment

## Scope

This record covers the fixed eight-group DeepSeek Q8_0 input-gradient kernel.

## Final kernel result

| Batch | Logical shape `(T,N,K)` | HIP TFLOPS | HIP/torch.bmm | Kernel |
| ---: | --- | --- | --- | --- |
| 1 | `8 x (2048,1024,4096)` | 22.989 | 1.036x | `grouped_bwd_tuned_fixed_q8_0_g8_k4096_mt192_nt64` |
| 4 | `8 x (8192,1024,4096)` | 23.837 | 1.011x | `grouped_bwd_tuned_fixed_q8_0_g8_k4096_mt192_nt64` |
| 16 | `8 x (32768,1024,4096)` | 25.054 | 1.057x | `grouped_bwd_tuned_fixed_q8_0_g8_k4096_mt192_nt64` |

The multiply-only result is above the BF16 BMM baseline at all three token counts: a clear win at 2,048 and 32,768 tokens, and parity within measurement noise at 8,192 tokens (`throughput_ratio.paired` `1.0335/1.0096/1.0521`, pass-to-pass ratio spread `0.14%/0.22%/0.93%`). The earlier claim of an advantage at all three counts was not reproducible with the M256/N64 kernel: HIP now runs the tuned M192/N64 body at every size (see the kernel implementation section).

## Kernel implementation

The retained body uses exact per-group `(N,K)=(1024,4096)` geometry, four wave32 waves, M192/N64 ownership, width-16 Q8_0 decode, one unswizzled N64/K32 weight tile per fixed group, and BF16 stores. `InstalledFixedGroupedQ8BackwardModule` selects the tuned M192/N64 body at every deployed token count. The M256/N64 body remains built with the same arithmetic and bitwise-identical output, and was 4.5%/8.5% slower at 2,048/8,192 tokens when both were measured under the current protocol (`5.881/22.900/86.677 ms` M192 versus `6.160/25.040/95.434 ms` M256). This kernel is the comparison point for the fixed-group Q8_0 problem: the public route selects the GGTensile instance for that key, so the HIP body is built and benchmarked rather than deployed, and the M256/N64 body is kept beside it for the same reason.

No routed task descriptors, inactive-expert suppression, or fabricated route metadata are involved.

## Optimization log

### Initial fixed-group redesign

The generic baseline used narrow eight-wave N16/K16 ownership and serial row work. The first exact four-wave M256/N64/K32 body improved representative B1/B4/B16 times by `8.09x`, `8.33x`, and `8.75x` over that generic fixed kernel.

M64 and M128 alternatives were slower at B1/B4. Width32 decode, swizzle4, and M512 were rejected by timing or resource limits. The selected fixed body retains unswizzled staging because its layout and group ownership are distinct from routed Q8_0.

### Exact-token geometry

The coefficient-only campaign screened M256 and the exact M192 alternative at token rows `2048`, `8192`, and `32768`, along with decoder width, swizzle, and ownership kernels. M192/N64 was retained for the 32,768-token geometry. M256 remains the other exact fixed-group body.

The fixed path has no route imbalance or inactive expert work to remove. Its remaining comparison advantage comes from compact packed traffic and geometry, while any direct comparison with BMM must account for BMM starting from decoded BF16 weights.

### Reduced-precision kernels

Direct BF16-C was rejected for `0.86089` NRMSE at 513 rows. Full-N FP32 slabs crossed the resource gate with 647/2,069 spills and 1,568/5,248 private bytes. Pair-serial K32/K64 slabs had `0.01343/0.00959` NRMSE and were 35.0%/82.9% slower. Row-normalized FP16-C remained `0.00723-0.00727` NRMSE and was 33.3% slower even without its scale scan.

A prepared lossless payload/scale layout is the only credible next representation mechanism.

### Shared backward arithmetic kernels

The grouped backward campaign tested reduced-precision accumulation as a separate kernel mechanism. Direct BF16-C reached `0.86089` NRMSE at 513 rows and was rejected for accuracy. Full-N FP32 K32/K64 slabs reached 256 VGPRs with 647/2,069 spills and 1,568/5,248 private bytes and were rejected before timing. Pair-serial slabs reached `0.01343/0.00959` NRMSE and were 35.0%/82.9% slower. Row-normalized FP16-C reached `0.00723-0.00727` NRMSE. Even without its scale scan it was 33.3% slower.

## Resources

Retained M256/N64 uses 209 VGPR/23 SGPR/4096 B LDS.

## Evidence

```text
~/tmp/torch-ggml-ops/grouped_mmq_bwd_deepseek_prior_retuned_final_9.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q80_m256_control_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q80_m128_control_25.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q80_generic_control_25.json
~/tmp/torch-ggml-ops/grouped-bwd-finalists/deepseek_fixed_m192_b16_confirmation_25.json
~/tmp/torch-ggml-ops/grouped-bwd-production-final-correctness.json
```

The fixed-group geometry screen also retained the generic and per-M kernels that led to the M256 choice:

```text
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_baseline_b1_b4.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q80_m64_full.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q80_m128_full.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q80_m256_full.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q80_m256_w32_full.json
~/tmp/torch-ggml-ops/grouped_mmq_bwd_ds4_q80_m256_s4_full.json
```

The fixed Q8_0 kernel is complete for the current packed representation and exact FP32 arithmetic contract.
