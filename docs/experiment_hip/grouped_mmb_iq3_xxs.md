# HIP MMB Prepacked IQ3_XXS Experiment

## Scope

This record covers the HIP MMB prepacked kernels on the non-paired IQ3_XXS `ffn_down_exps` projection of Qwen4-35B-A3B (decoder layers 32-39, `0.77 GiB` routed payload): `(R, 2048, 512)` at `R = 16384 / 65536 / 262144` under the `qwen4-35b-learned` route prior, forward and input gradient. All rows are measured at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`) via `python -m bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache` (MALL-cold), with prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `(16384,2048,512)` | forward | 1.440 | 23.87 | 2.191x | `grouped_mmb_forward_iq3_xxs_n2048_k512` |
| 4 | `(65536,2048,512)` | forward | 4.374 | 31.42 | 1.941x | `grouped_mmb_forward_iq3_xxs_n2048_k512` |
| 16 | `(262144,2048,512)` | forward | 15.464 | 35.55 | 1.892x | `grouped_mmb_forward_iq3_xxs_n2048_k512` |
| 1 | `(16384,2048,512)` | input gradient | 1.687 | 20.37 | 1.630x | `grouped_mmb_backward_iq3_xxs_n2048_k512_mt1` |
| 4 | `(65536,2048,512)` | input gradient | 5.046 | 27.24 | 1.641x | `grouped_mmb_backward_iq3_xxs_n2048_k512` |
| 16 | `(262144,2048,512)` | input gradient | 16.110 | 34.12 | 1.796x | `grouped_mmb_backward_iq3_xxs_n2048_k512` |

`AITER/mmb` is a matched-partition speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster) measured via `bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache`:
- Both directions beat predecoded BF16 AITER GMM at every batch (`1.89-2.19x` forward, `1.63-1.80x` input gradient).
- Despite IQ3_XXS having the largest block size (`98 B` per 256 values vs `82 B` IQ2_S and `74 B` IQ2_XS) and an 8-level magnitude palette, a single wide `t256 nt8 mt1 s2 k64` forward kernel reaches `23.87 / 31.42 / 35.55 TF` across all batches (eliminating the separate `_mt1` forward entry), and `pad8` backward with 2x2 DPP `ds_store_b32` matches IQ2_S/IQ2_XS at `34.12 TF`.
- Deployed resources (zero spills, zero scratch):
  - `grouped_mmb_forward_iq3_xxs_n2048_k512` (`t256 k64 s2 nt8 mt1 sw8 gr0`, all `R`): `178 VGPR / 27 SGPR / 32,768 B LDS` (8 waves/SIMD).
  - `grouped_mmb_backward_iq3_xxs_n2048_k512_mt1` (`t128 k64 s2 nt4 mt1 pad8`, `R <= 32768`): `143 VGPR / 30 SGPR / 18,432 B LDS` (7 waves/SIMD by LDS).
  - `grouped_mmb_backward_iq3_xxs_n2048_k512` (`t128 k64 s2 nt4 mt2 pad8`, `R > 32768`): `208 VGPR / 30 SGPR / 18,432 B LDS` (7 waves/SIMD).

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

### Prepack v2, two-bank `v_perm_b32` decode, and reopened geometry sweeps

Applying the shared MMB pass (`grouped_mmb_iq2_s.md`) split each `192 B` IQ3_XXS tile into an 8B-aligned `128 B [16][8]` index strip plus a `64 B [16][4]` sign-and-scale strip (zero VRAM overhead), transposed `d_plane` to `[k256][n]`, and decoded the 8-level magnitude palette via two `v_perm_b32` banks (`{4,12,20,28}*db` and `{36,44,52,62}*db`) backed by a `4 KiB` `iq3xxs_perm_grid` table. Reopened geometry screens flipped both directions:
- Forward: `s2_k64_mt1_sw8g4` jumped B1/B4 to `22.78 / 29.45 TF` (overturning the pre-conversion `mt1` rejection), and `s3_k32_mt2_sw8g2` (`153 VGPR`, 9 waves/SIMD) reached `33.61 TF` at B16 (`+19.1%` over pre-pass `28.23 TF`).
- Input gradient: `s2_k64_mt1_sw8g4` reached `18.49 TF` at B1 (`+40.0%` over `13.21 TF`), and `s2_k64_mt2_pad8` reached `25.86 / 32.74 TF` at B4/B16 (`+40.8% / +51.8%` over `18.37 / 21.57 TF`).

### Profile-guided final HIP pass: unified `t256 nt8 mt1 k64` forward and `pad8` 2x2 backward

- Forward (`t256 nt8 mt1 s2 k64 sw8 gr0`): Unlike IQ2_S/IQ2_XS (where `s3 k32 mt2` leads at B16), IQ3_XXS's 8-level palette makes `WIDE_DECODE` (1 palette setup per 32 values) + 2x activation reuse (`N=128`) decisive: one `t256 nt8 mt1 s2 k64 sw8 gr0` kernel (`178 VGPR`, 8 waves/SIMD) beat both the old `_mt1` and `mt2` at every batch (`22.78 / 29.45 / 33.61 -> 23.87 / 31.42 / 35.55 TF`, `+4.8% / +6.7% / +5.8%`), retiring `grouped_mmb_forward_iq3_xxs_n2048_k512_mt1`.
- Input gradient (`pad8` + coalesced 2x2 DPP `ds_store_b32` + raw buffer loads/stores): Upgrading both `mt1` and `mt2` to `pad8` with 2x2 `ds_store_b32` and raw buffer loads/stores (`grouped_mmb_iq2_s.md`) lifted B1/B4/B16 from `18.49 / 25.86 / 32.74` to `20.37 / 27.24 / 34.12 TF` (`+10.2% / +5.3% / +4.2%`).
- Rejected: Reverting to 1x `b32` `iq3xxs_grid` + `v_cvt_f32_ubyte` + `v_mul_f32` lost `-7%` to `-10%` against `iq3xxs_perm_grid` (`33.16` vs `35.66 TF` forward, `30.76` vs `34.17 TF` backward).
