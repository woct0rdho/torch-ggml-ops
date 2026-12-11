# HIP MMB Prepacked IQ3_XXS Experiment

## Scope

This record covers the HIP MMB prepacked kernels on the non-paired IQ3_XXS `ffn_down_exps` projection of Qwen4-35B-A3B (decoder layers 32-39, `0.77 GiB` routed payload): `(R, 2048, 512)` at `R = 16384 / 65536 / 262144` under the `qwen4-35b-learned` route prior, forward and input gradient. All rows are measured at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`), with prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `(16384,2048,512)` | forward | 2.091 | 16.43 | 1.495x | `grouped_mmb_forward_iq3_xxs_n2048_k512` |
| 4 | `(65536,2048,512)` | forward | 5.709 | 24.07 | 1.493x | `grouped_mmb_forward_iq3_xxs_n2048_k512` |
| 16 | `(262144,2048,512)` | forward | 19.472 | 28.23 | 1.504x | `grouped_mmb_forward_iq3_xxs_n2048_k512` |
| 1 | `(16384,2048,512)` | input gradient | 2.602 | 13.21 | 1.071x | `grouped_mmb_backward_iq3_xxs_n2048_k512` |
| 4 | `(65536,2048,512)` | input gradient | 7.482 | 18.37 | 1.095x | `grouped_mmb_backward_iq3_xxs_n2048_k512` |
| 16 | `(262144,2048,512)` | input gradient | 25.492 | 21.57 | 1.161x | `grouped_mmb_backward_iq3_xxs_n2048_k512` |

`AITER/mmb` is a speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster) measured as a matched-partition paired ratio against two AITER GMM calls over 10 route partitions and 10 repeats across 2 blocks.

- Both directions beat predecoded BF16 AITER GMM at every batch (`1.49-1.50x` forward, `1.07-1.16x` input gradient).
- Despite IQ3_XXS having the largest block size (`98 B` per 256 values vs `82 B` IQ2_S and `74 B` IQ2_XS), forward throughput at B16 lands within `~1.5%` of IQ2_XS and IQ2_S (`28.23` vs `28.64` and `28.32` TF): forward is not weight-bandwidth bound here, and IQ3_XXS's 4-value grid halves sign-expansion and scale work per value. On input gradient, the wider weight stream narrows the margin to `1.07-1.16x`.
- Deployed resources (post-refactor):
  - `grouped_mmb_forward_iq3_xxs_n2048_k512` (`k64 s2 nt4 mt2 sw8 gr4`): `230 VGPR / 24 SGPR / 16,384 B LDS / 0 B scratch` (6 waves/SIMD).
  - `grouped_mmb_backward_iq3_xxs_n2048_k512` (`k32 s3 nt4 mt2 sw8 gr4`): `184 VGPR / 24 SGPR / 12,288 B LDS / 0 B scratch` (8 waves/SIMD).

## Optimization log

### Prepack tile and decode characteristics

An IQ3_XXS 32-value group is 12 bytes (`8 B` grid indices + `4 B` sign-and-scale word, `192 B` per 16x32 tile). Because 12 bytes is already 4-byte aligned, the tile row stays contiguous with no split scale strip (unlike IQ2_XS's 9-byte row). Sign codes expand arithmetically via the 7-bit parity rule (`code ^ ((popcount(code) & 1) << 7)`), avoiding `ksigns_iq2xs` lookups.

### Initial geometry, layout, and small-batch tile screens (pre-conversion pass)

Screened at `(262144,2048,512)` with 16 matched samples per arm before the packed RNE conversion pass.

Forward (`n_tiles = 4`, `m_tiles_per_wave = 2`):

| candidate | MMB ms | TFLOPS | vs baseline |
| --- | ---: | ---: | ---: |
| `k64 s2 swizzle 16 grain 3` (pre-pass winner) | 19.681 | 27.93 | - |
| `k64 s2 swizzle 8 grain 4` | 19.857 | 27.69 | `+0.9 %` |
| `k64 s2 swizzle 8 grain 0` | 20.373 | 26.99 | `+3.5 %` |
| `k32 s3 swizzle 8 grain 4` | 20.583 | 26.71 | `+4.6 %` |
| `k64 s2 swizzle 16 grain 4` | 20.644 | 26.63 | `+4.9 %` |
| `k64 s2 swizzle 8 grain 2` | 21.321 | 25.79 | `+8.3 %` |
| `k64 s3 swizzle 8 grain 4` | 22.691 | 24.23 | `+15.3 %` |
| `k64 s2 nt2 swizzle 8 grain 4` | 24.126 | 22.79 | `+22.6 %` |

Input gradient (`n_tiles = 4`, `m_tiles_per_wave = 2`):

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k32 s3 swizzle 8 grain 4` (deployed) | 24.726 | 22.23 | - |
| `k32 s3 swizzle 8 grain 0` | 25.308 | 21.72 | `+2.4 %` |
| `k32 s4 swizzle 8 grain 4` | 25.311 | 21.72 | `+2.4 %` |
| `k32 s3 swizzle 8 grain 6` | 25.404 | 21.64 | `+2.7 %` |
| `k32 s3 swizzle 16 grain 3` | 26.565 | 20.70 | `+7.4 %` |
| `k32 s2 swizzle 8 grain 4` | 27.634 | 19.89 | `+11.8 %` |
| `k64 s2 swizzle 8 grain 4` | 31.058 | 17.70 | `+25.6 %` |

- Narrow 64-row tile (`m_tiles_per_wave = 1`) rejected at small batches: `2.351` vs `2.098 ms` (`+12.0%`) at B1 (`16384`) and `7.854` vs `5.681 ms` (`+38.3%`) at B4 (`65536`), so no batch split applies to the down projection (unlike the pair forward keys).

### Packed RNE conversion, layout re-screen, and HIP refactor

Switching the decode to NaN-free integer RNE + `v_perm_b32` (`grouped_mmb_iq2_s.md`) and re-screening forward to `swizzle 8, grain 4` (`20.422 -> 19.475 ms` at `262144`) measured as follows in three alternating arms (`--repeats 6 --blocks 2`):

| arm | 16384 | 65536 | 262144 |
| --- | ---: | ---: | ---: |
| forward, packed RNE conversion | -5.6 % | -2.8 % | -1.7 % |
| input gradient, packed RNE conversion | -0.6 % | +0.2 % | -1.0 % |
| forward, `swizzle 8 grain 4` re-screen on top | - | - | -4.6 % |

The gradient originally showed the weakest response because its decode has the smallest arithmetic share and it sat at `200` VGPR (7 waves/SIMD). The subsequent HIP kernel refactor (`lds_barrier()`, single-barrier 2-stage loop, `store_row_16`, and templated wrapper consolidation) lowered `grouped_mmb_backward_iq3_xxs_n2048_k512` from `200` to `184` VGPR, lifting occupancy from 7 to 8 waves/SIMD.
