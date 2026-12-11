# HIP Batched MMQ Backward Q8_0 Experiment

## Scope

This record covers the eight-group batched DeepSeek Q8_0 input-gradient kernel (`batched_bwd`).

## Final kernel result

Measured at pinned 2500 MHz GPU clock (see `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`):

| Batch | Logical shape `(T,N,K)` | HIP TFLOPS | HIP/torch.bmm | Kernel |
| ---: | --- | ---: | ---: | --- |
| 1 | `8 x (2048,1024,4096)` | 28.576 | 1.326x | `batched_bwd_q8_0_g8_n1024_k4096_mt192_nt64` |
| 4 | `8 x (8192,1024,4096)` | 28.675 | 1.252x | `batched_bwd_q8_0_g8_n1024_k4096_mt192_nt64` |
| 16 | `8 x (32768,1024,4096)` | 29.957 | 1.302x | `batched_bwd_q8_0_g8_n1024_k4096_mt192_nt64` |

The multiply-only result beats the BF16 `torch.bmm` baseline by `1.25x-1.33x` across all three token counts (`paired_ratio` `1.3235/1.2515/1.3014`, block spread `0.38%/0.26%/0.05%`).

## Optimization log

### Initial fixed-group redesign

The generic baseline used narrow eight-wave N16/K16 ownership and serial row work. The first exact four-wave M256/N64/K32 body improved representative B1/B4/B16 times by `8.09x`, `8.33x`, and `8.75x` over that generic fixed kernel. M64 and M128 alternatives were slower at B1/B4, and width-32 decode, swizzle4, and M512 were rejected by timing or resource limits.

### Exact-token geometry

Screening M256 against M192 at token rows `2048`, `8192`, and `32768` selected M192/N64 (`batched_bwd_q8_0_g8_n1024_k4096_mt192_nt64`, originally `grouped_bwd_tuned_fixed_q8_0_g8_k4096_mt192_nt64`), which beat M256/N64 by `4.5%-8.5%` across all three sizes (`22.989/23.837/25.054` TFLOPS before pipelining).

### Reduced-precision kernels

Direct BF16-C was rejected for `0.86089` NRMSE at 513 rows. Full-N FP32 K32/K64 slabs crossed the resource gate with 647/2,069 spills and 1,568/5,248 private bytes. Pair-serial K32/K64 slabs reached `0.01343/0.00959` NRMSE and were 35.0%/82.9% slower. Row-normalized FP16-C reached `0.00723-0.00727` NRMSE and was 33.3% slower even without its scale scan.

### Two-stage pipeline, swizzled LDS, and vectorized Q8_0 decode (2500 MHz)

Modernizing `csrc/mmq/backward_batched.cuh` with a two-stage `shared_bf16_tile` pipeline (`SWIZZLE=16, GRAIN=4`, 8192 B LDS), single-`uint4` `decode_gguf_group16<GGML_TYPE_Q8_0, true>` weight loads (reducing global loads per stage from 112 to 28), A-fragment loads hoisted before local-only `lds_barrier()` (halving barriers from 4 to 2 and eliminating `buffer_gl0_inv`), and inactive-wave early exit improved B1 at pinned 2500 MHz from `6.634 ms` (`20.72` TFLOPS) to `4.810 ms` (`28.58` TFLOPS, `+38%`), reaching `28.58/28.68/29.96` TFLOPS at B1/B4/B16 with `182 VGPR / 30 SGPR / 8192 B LDS` and zero spills.
