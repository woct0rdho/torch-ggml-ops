# HIP MMB Prepacked Pair IQ2_XXS Experiment

## Scope

This record covers the HIP MMB prepacked kernels on the fused routed IQ2_XXS gate/up projection pair of Qwen4-35B-A3B (decoder layers 0-23): `2 x (R, 512, 2048)` at `R = 16384 / 65536 / 262144` under the `qwen4-35b-learned` route prior, forward and input gradient. All rows are measured at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`), with prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | MMQ TFLOPS | MMQ/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `2 x (16384,512,2048)` | forward | 4.125 | 16.66 | 2.728x | 13.94 | 1.195x | `grouped_mmb_pair_forward_iq2_xxs_n512_k2048_mt1` |
| 4 | `2 x (65536,512,2048)` | forward | 12.408 | 22.15 | 1.903x | 20.27 | 1.093x | `grouped_mmb_pair_forward_iq2_xxs_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | forward | 42.403 | 25.93 | 1.506x | 22.81 | 1.137x | `grouped_mmb_pair_forward_iq2_xxs_n512_k2048` |
| 1 | `2 x (16384,512,2048)` | input gradient | 4.321 | 15.90 | 1.865x | 14.26 | 1.116x | `grouped_mmb_pair_backward_iq2_xxs_n512_k2048` |
| 4 | `2 x (65536,512,2048)` | input gradient | 10.564 | 26.02 | 2.069x | 22.98 | 1.132x | `grouped_mmb_pair_backward_iq2_xxs_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | input gradient | 35.221 | 31.22 | 2.152x | 27.74 | 1.126x | `grouped_mmb_pair_backward_iq2_xxs_n512_k2048` |

Every ratio is a speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster), measured back-to-back in the same session over 10 route partitions and 10 repeats across 2 blocks against two AITER GMM calls (`AITER/mmb`) and against the deployed canonical HIP MMQ pair kernel (`MMQ/mmb`):
- Prepacked MMB beats canonical HIP MMQ across all six rows (`1.09-1.20x` forward, `1.12-1.13x` input gradient). At B1 forward, the `mt1` row beats canonical MMQ (`4.930 ms`, which has no narrow-tile variant) by `1.195x`. The wide `mt2` MMB row alone matched canonical MMQ (`4.911` vs `4.930 ms`, `1.004x`).
- Compared to IQ2_S at the same shape (`grouped_mmb_pair_iq2_s.md`), the smaller `66 B` vs `82 B` block (`-20%` weight bytes) and cheaper sign-parity expansion gave `~3.2-3.5%` pre-pass gains, showing runtime is bounded by decode/accumulator work rather than weight bandwidth alone.
- Deployed resources (post-refactor):
  - `grouped_mmb_pair_forward_iq2_xxs_n512_k2048_mt1` (`k32 s3 nt4 mt1 sw8 gr2`, `R <= 65535`): `135 VGPR / 28 SGPR / 12,288 B LDS / 0 B scratch` (10 waves/SIMD).
  - `grouped_mmb_pair_forward_iq2_xxs_n512_k2048` (`k32 s3 nt4 mt2 sw8 gr2`): `185 VGPR / 28 SGPR / 12,288 B LDS / 0 B scratch` (8 waves/SIMD).
  - `grouped_mmb_pair_backward_iq2_xxs_n512_k2048` (`k32 s2 nt4 mt2 sw8 gr4`): `184 VGPR / 28 SGPR / 16,384 B LDS / 0 B scratch` (8 waves/SIMD).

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
