# HIP MMB Prepacked Pair IQ2_XXS Experiment

## Scope

This record covers the HIP MMB prepacked kernels on the fused routed IQ2_XXS gate/up projection pair of Qwen4-35B-A3B (decoder layers 0-23): `2 x (R, 512, 2048)` at `R = 16384 / 65536 / 262144` under the `qwen4-35b-learned` route prior, forward and input gradient. All rows are measured at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`) via `python -m bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache` (MALL-cold), with prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | MMQ TFLOPS | MMQ/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `2 x (16384,512,2048)` | forward | 2.747 | 25.02 | 4.037x | 16.53 | 1.510x | `grouped_mmb_pair_forward_iq2_xxs_n512_k2048_mt1` |
| 4 | `2 x (65536,512,2048)` | forward | 8.208 | 33.49 | 2.784x | 22.53 | 1.485x | `grouped_mmb_pair_forward_iq2_xxs_n512_k2048_mt1` |
| 16 | `2 x (262144,512,2048)` | forward | 27.801 | 39.55 | 2.312x | 24.65 | 1.605x | `grouped_mmb_pair_forward_iq2_xxs_n512_k2048` |
| 1 | `2 x (16384,512,2048)` | input gradient | 2.775 | 24.76 | 2.693x | 16.04 | 1.537x | `grouped_mmb_pair_backward_iq2_xxs_n512_k2048_mt1` |
| 4 | `2 x (65536,512,2048)` | input gradient | 8.345 | 32.94 | 2.640x | 23.55 | 1.395x | `grouped_mmb_pair_backward_iq2_xxs_n512_k2048_mt1` |
| 16 | `2 x (262144,512,2048)` | input gradient | 28.651 | 38.38 | 2.658x | 26.48 | 1.445x | `grouped_mmb_pair_backward_iq2_xxs_n512_k2048` |

Every ratio is a matched-partition speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster) measured via `bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache` against two AITER GMM calls (`AITER/mmb`) and against canonical HIP MMQ (`MMQ/mmb`):
- Prepacked MMB beats canonical HIP MMQ by `1.49-1.61x` forward and `1.40-1.54x` input gradient, and beats AITER BF16 GMM by `2.31-4.04x` forward and `2.64-2.69x` input gradient.
- With the `4 KiB` `iq2xxs_perm_grid` and one shared `db` palette per 32-value slot, IQ2_XXS leads all MMB formats at `39.55 TF` forward (`83.4%` of measured `47.4 TF` BF16 WMMA peak) and `38.38 TF` input gradient (`81.0%` of peak, MALL-cold at 2500 MHz).
- Deployed resources (zero spills, zero scratch):
  - `grouped_mmb_pair_forward_iq2_xxs_n512_k2048_mt1` (`t128 k64 s2 nt4 mt1 sw8 gr0`, `R <= 65536`): `117 VGPR / 36 SGPR / 16,384 B LDS` (8 waves/SIMD by LDS).
  - `grouped_mmb_pair_forward_iq2_xxs_n512_k2048` (`t128 k64 s2 nt4 mt2 sw8 gr0`, `R > 65536`): `184 VGPR / 36 SGPR / 16,384 B LDS` (8 waves/SIMD).
  - `grouped_mmb_pair_backward_iq2_xxs_n512_k2048_mt1` (`t256 k32 s2 nt8 mt1 sw8 gr2`, `R <= 65536`): `136 VGPR / 46 SGPR / 32,768 B LDS` (8 waves/SIMD).
  - `grouped_mmb_pair_backward_iq2_xxs_n512_k2048` (`t128 k32 s2 nt4 mt2 sw8 gr2`, `R > 65536`): `157 VGPR / 46 SGPR / 16,384 B LDS` (8 waves/SIMD by LDS).

## Optimization log

### Prepack tile rationale and rejected variants

Even though each 32-value IQ2_XXS group is already 8 contiguous bytes inside a canonical block, consecutive weight rows sit `66 * (2048 / 256) = 528 B` apart, so loading 16 tile rows touches 16 separate 32-byte sectors at 25% utilization. Gathering 16 groups into a contiguous `128 B` tile collapses that to 4 full sectors at the exact canonical byte count.
- Rejected: 64-value (2-group, `16 B`) tile rows (second tile shape in the kernel body for no measured gain).
- Rejected: duplicating the scale byte beside each 4-byte half (`+25%` weight memory).

### Geometry and layout screens (pre-conversion pass)

Screened at `(262144,512,2048)` with 16 matched samples per arm, confirming the IQ2_S pair optimum by wider margins.

Forward pair (`k32 s3`, `n_tiles = 4`, `m_tiles_per_wave = 2` unless noted):

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `swizzle 8 grain 2` (deployed) | 41.116 | 26.74 | - |
| `swizzle 8 grain 0` | 43.342 | 25.37 | `+5.4 %` |
| `swizzle 8 grain 3` | 43.371 | 25.35 | `+5.5 %` |
| `swizzle 8 grain 4` | 43.407 | 25.33 | `+5.6 %` |
| `swizzle 4 grain 2` | 44.940 | 24.47 | `+9.3 %` |
| `k32 s2` | 44.915 | 24.48 | `+9.2 %` |
| `k32 s4` | 44.471 | 24.72 | `+8.2 %` |
| `k64 s2` | 47.139 | 23.33 | `+14.7 %` |

Gradient pair (`k32 s2`, `n_tiles = 4`, `m_tiles_per_wave = 2` unless noted):

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `swizzle 8 grain 4` (deployed) | 35.775 | 30.73 | - |
| `swizzle 8 grain 0` | 37.809 | 29.08 | `+5.7 %` |
| `swizzle 8 grain 6` | 38.063 | 28.89 | `+6.4 %` |
| `swizzle 4 grain 4` | 39.005 | 28.19 | `+9.0 %` |
| `k32 s3` | 42.178 | 26.07 | `+17.9 %` |
| `k64 s2` | 50.355 | 21.84 | `+40.8 %` |

### Small-batch narrow tile (`mt1` vs `mt2`)

Measuring `m_tiles_per_wave = 1` (64 rows, 10 waves/SIMD) against `m_tiles_per_wave = 2` (128 rows, 8 waves/SIMD) on the forward pair:

| batch | `m_tiles_per_wave = 2` (128 rows) | `m_tiles_per_wave = 1` (64 rows) |
| ---: | ---: | ---: |
| 1 (`16384`) | 4.649 ms, 14.78 TF | 4.047 ms, 16.98 TF |
| 4 (`65536`) | 11.859 ms, 23.18 TF | 12.436 ms, 22.10 TF |
| 16 (`262144`) | 41.464 ms, 26.52 TF | 48.563 ms, 22.64 TF |

`mt1` wins B1 by `+14.9%` and loses B4/B16 by `-4.9% / -17.1%`, so `_mt1` serves `R <= 65535` and `mt2` serves larger batches. Gradient does not split (`17.06` vs `16.95` TF at B1, `21.45` vs `26.69` TF at B4).

### Packed RNE conversion and HIP refactor

- Switching to NaN-free integer RNE + `v_perm_b32` (`grouped_mmb_iq2_s.md`) gained `-3.4%` to `-4.0%` at every batch and direction, raising same-session `MMQ/mmb` from `1.06-1.12x` (forward) and `1.04-1.09x` (gradient) to `1.09-1.20x` and `1.12-1.13x`.
- The subsequent HIP kernel refactor replaced an unaligned 64-bit pointer cast in `iq2_xxs` tile decoding with `__builtin_memcpy` and applied `lds_barrier()`, the single-barrier 2-stage gradient loop, and explicit `store_row_16` vector stores (`grouped_mmb_pair_iq2_s.md`).

### Prepack v2, `v_perm_b32 + v_bfi_b32` decode, and `s2_k64` forward pair

Applying the shared MMB optimization pass (`grouped_mmb_iq2_s.md`, `grouped_mmb_pair_iq2_s.md`) with the `4 KiB` `iq2xxs_perm_grid` and one shared `db` palette per 32-value slot lifted IQ2_XXS pair forward from `16.66 / 22.15 / 25.93 TF` to `24.41 / 32.74 / 39.02 TF` (`+46.5% / +47.8% / +50.5%`, extending `mt1` to `R <= 65536` where `s2_k64_mt1_sw8g0` edged `mt2` at B4: `33.13` vs `33.04 TF`). Paired input gradient dropped from `184` (8 waves) to `168` VGPR (9 waves/SIMD), reaching `20.67 / 30.90 / 37.30 TF` (`+30.0% / +18.8% / +19.5%`).

### Profile-guided final HIP pass

Applying the final HIP pass (`grouped_mmb_pair_iq2_s.md`: epilogue fast path, `raw_buffer_load_b128 dlc` on `_mt1` pair forward, `sw8 gr2` on `mt2` pair backward, and `grouped_mmb_pair_backward_iq2_xxs_n512_k2048_mt1` with `t256 nt8 mt1 s2 k32 sw8 gr2` + coalesced `slot % K` for `R <= 65536`) pushed IQ2_XXS pair to new highs at every batch:
- Forward pair: `24.41 / 32.74 / 39.02 -> 25.02 / 33.49 / 39.55 TF` (`+2.5% / +2.3% / +1.4%`).
- Gradient pair: `20.67 / 30.90 / 37.30 -> 24.76 / 32.94 / 38.38 TF` (`+19.8% / +6.6% / +2.9%`).
