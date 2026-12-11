# HIP MMB Prepacked IQ2_XS Experiment

## Scope

This record covers the HIP MMB prepacked kernels on the non-paired IQ2_XS `ffn_down_exps` projection of Qwen4-35B-A3B (decoder layers 0-23): `(R, 2048, 512)` at `R = 16384 / 65536 / 262144` under the `qwen4-35b-learned` route prior, forward and input gradient. All rows are measured at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`) via `python -m bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache` (MALL-cold), with prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `(16384,2048,512)` | forward | 1.432 | 23.99 | 2.248x | `grouped_mmb_forward_iq2_xs_n2048_k512_mt1` |
| 4 | `(65536,2048,512)` | forward | 4.364 | 31.49 | 1.945x | `grouped_mmb_forward_iq2_xs_n2048_k512_mt1` |
| 16 | `(262144,2048,512)` | forward | 15.156 | 36.27 | 1.939x | `grouped_mmb_forward_iq2_xs_n2048_k512` |
| 1 | `(16384,2048,512)` | input gradient | 1.748 | 19.65 | 1.552x | `grouped_mmb_backward_iq2_xs_n2048_k512_mt1` |
| 4 | `(65536,2048,512)` | input gradient | 4.862 | 28.27 | 1.675x | `grouped_mmb_backward_iq2_xs_n2048_k512` |
| 16 | `(262144,2048,512)` | input gradient | 16.014 | 34.33 | 1.823x | `grouped_mmb_backward_iq2_xs_n2048_k512` |

`AITER/mmb` is a matched-partition speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster) measured via `bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache`:
- Both directions beat predecoded BF16 AITER GMM by wide margins at every batch (`1.94-2.25x` forward, `1.55-1.82x` input gradient).
- Deployed resources (zero spills, zero scratch):
  - `grouped_mmb_forward_iq2_xs_n2048_k512_mt1` (`t128 k32 s2 nt8 mt1 sw8 gr2`, `R <= 65536`): `138 VGPR / 31 SGPR / 16,384 B LDS` (8 waves/SIMD by LDS).
  - `grouped_mmb_forward_iq2_xs_n2048_k512` (`t128 k32 s3 nt4 mt2 sw8 gr2`, `R > 65536`): `141 VGPR / 31 SGPR / 12,288 B LDS` (10 waves/SIMD).
  - `grouped_mmb_backward_iq2_xs_n2048_k512_mt1` (`t128 k64 s2 nt4 mt1 pad8`, `R <= 32768`): `126 VGPR / 31 SGPR / 18,432 B LDS` (7 waves/SIMD by LDS).
  - `grouped_mmb_backward_iq2_xs_n2048_k512` (`t128 k64 s2 nt4 mt2 pad8`, `R > 32768`): `191 VGPR / 31 SGPR / 18,432 B LDS` (7 waves/SIMD by LDS).

## Optimization log

### Prepack alignment: split tile row vs padding

An IQ2_XS 32-value group is 9 bytes (`8 B` words + `1 B` scale). Storing 9-byte rows contiguously would misalign 32-bit word loads on odd rows, so each 16x32 tile splits into a `128 B` word strip followed by a `16 B` scale strip (`144 B` total, exact canonical size, naturally 4-byte aligned, 5 contiguous cache sectors instead of 16 strided sectors at `148 B` canonical row stride).
- Rejected: padding each tile row to 10 bytes (costs `+11%` weight memory for alignment the split layout provides free).
- Rejected: widening a tile row to two groups (adds a separate tile shape with no measured gain).
- Decode expands the 7-bit sign code arithmetically via parity (`code ^ ((popcount(code) & 1) << 7)`) in 4 instructions rather than looking up `ksigns_iq2xs`.

### Initial geometry and layout screens (pre-conversion pass)

Screened at `(262144,2048,512)` with 16 matched samples per arm before the packed RNE conversion pass.

Forward (`n_tiles = 4`, `m_tiles_per_wave = 2`):

| candidate | MMB ms | TFLOPS | vs baseline |
| --- | ---: | ---: | ---: |
| `k64 s2 swizzle 16 grain 3` (pre-pass winner) | 19.314 | 28.46 | - |
| `k64 s2 swizzle 8 grain 4` | 19.310 | 28.47 | `-0.02 %` |
| `k64 s2 swizzle 8 grain 0` | 19.884 | 27.65 | `+3.0 %` |
| `k64 s2 swizzle 16 grain 4` | 20.213 | 27.20 | `+4.7 %` |
| `k64 s2 swizzle 8 grain 2` | 20.678 | 26.59 | `+7.1 %` |
| `k32 s3 swizzle 8 grain 4` | 20.527 | 26.78 | `+6.3 %` |
| `k64 s3 swizzle 8 grain 4` | 21.765 | 25.26 | `+12.7 %` |
| `k64 s2 nt2 swizzle 8 grain 4` | 23.156 | 23.74 | `+19.9 %` |

Input gradient (`n_tiles = 4`, `m_tiles_per_wave = 2`):

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k32 s3 swizzle 8 grain 4` (deployed) | 23.999 | 22.91 | - |
| `k32 s4 swizzle 8 grain 4` | 24.550 | 22.39 | `+2.3 %` |
| `k32 s3 swizzle 8 grain 0` | 25.186 | 21.83 | `+5.0 %` |
| `k32 s2 swizzle 8 grain 4` | 27.043 | 20.33 | `+12.7 %` |
| `k32 s3 swizzle 16 grain 3` | 27.206 | 20.21 | `+13.4 %` |
| `k32 s3 nt2 swizzle 8 grain 4` | 31.571 | 17.41 | `+31.6 %` |
| `k64 s2 swizzle 8 grain 4` | 33.159 | 16.58 | `+38.2 %` |
| `k64 s3 swizzle 8 grain 4` | 34.561 | 15.91 | `+44.0 %` |

### Packed RNE conversion and post-pass layout re-screen

Switching the decode from `__float2bfloat16` to NaN-free integer RNE + `v_perm_b32` (`grouped_mmb_iq2_s.md`) enabled 128-bit packed LDS stores and shifted the single-forward optimum from `swizzle 16, grain 3` to `swizzle 8, grain 4` (`19.839 -> 19.083 ms` at B16). Measured in three alternating arms per session (`--repeats 6 --blocks 2`):

| arm | 16384 | 65536 | 262144 |
| --- | ---: | ---: | ---: |
| forward, packed RNE conversion | -5.8 % | -4.2 % | -2.9 % |
| input gradient, packed RNE conversion | -2.6 % | -1.3 % | -1.6 % |
| forward, `swizzle 8 grain 4` re-screen on top | -1.3 % | -2.8 % | -3.8 % |

The subsequent HIP refactor applied local-only `lds_barrier()`, the single-barrier `STAGES == 2` forward loop, and explicit `shared_bf16_tile::store_row_16` vector stores across all single-projection MMB formats (`grouped_mmb_iq2_s.md`).

### Prepack v2, `v_perm_b32 + v_bfi_b32` decode, and reopened geometry sweeps

Applying the shared MMB pass (`grouped_mmb_iq2_s.md`: `[k256][n]` transposed `d_plane`, `8 KiB` `iq2xs_perm_grid` `v_perm_b32 + v_bfi_b32` streaming decode, scalar bases, DPP `global_store_b64` epilogue with selective nontemporal stores, and `b[2]` ping-pong) plus reopened geometry screens lifted MALL-cold 2500 MHz throughput across all batches:
- Forward: `s2_k64_mt1_sw8g4` jumped B1/B4 to `23.59 / 30.84 TF` (vs `19.13 / 29.86 TF` on `s2_k64_mt2`), and `s3_k32_mt2_sw8g2` (10 waves/SIMD) lifted B16 to `36.00 TF` (`+4.9%` over `s2_k64_mt2` `34.29 TF`, `+25.7%` over pre-pass `28.64 TF`).
- Input gradient: `s2_k64_mt1_sw8g4` jumped B1 to `19.55 TF` (`+57.5%` over `12.41 TF`), and `s2_k64_mt2_pad8` (`183 VGPR`, 8 waves/SIMD) jumped B4/B16 to `27.35 / 32.88 TF` (`+47.2% / +49.0%` over `18.58 / 22.07 TF`).

### Profile-guided final HIP pass

Applying the final HIP pass (`grouped_mmb_iq2_s.md`: `PRELOAD_TWO_D` + remainder-peeled `STAGES` unrolling + `buffer_load_b128 dlc` on `s3` forward, `t128 nt8 mt1 s2 k32 sw8 gr2` on small-batch forward, and coalesced 2x2 DPP `ds_store_b32` + raw buffer loads/stores on `pad8` backward) lifted IQ2_XS further across all batches:
- Forward: B1/B4/B16 improved from `23.59 / 30.84 / 36.00` to `23.99 / 31.49 / 36.27 TF` (`+1.7% / +2.1% / +0.7%`).
- Input gradient: B1/B4/B16 improved from `19.55 / 27.35 / 32.88` to `19.65 / 28.27 / 34.33 TF` (`+0.6% / +3.4% / +4.4%`).
