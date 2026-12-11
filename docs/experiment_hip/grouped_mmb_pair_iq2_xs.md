# HIP MMB Prepacked Pair IQ2_XS Experiment

## Scope

This record covers the HIP MMB prepacked kernels on the fused routed IQ2_XS gate/up projection pair of Qwen4-35B-A3B (decoder layers 24-31): `2 x (R, 512, 2048)` at `R = 16384 / 65536 / 262144` under the `qwen4-35b-learned` route prior, forward and input gradient. All rows are measured at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`) via `python -m bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache` (MALL-cold), with prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `2 x (16384,512,2048)` | forward | 2.892 | 23.76 | 3.761x | `grouped_mmb_pair_forward_iq2_xs_n512_k2048_mt1` |
| 4 | `2 x (65536,512,2048)` | forward | 8.516 | 32.28 | 2.714x | `grouped_mmb_pair_forward_iq2_xs_n512_k2048_mt1` |
| 16 | `2 x (262144,512,2048)` | forward | 28.642 | 38.39 | 2.262x | `grouped_mmb_pair_forward_iq2_xs_n512_k2048` |
| 1 | `2 x (16384,512,2048)` | input gradient | 3.080 | 22.32 | 2.645x | `grouped_mmb_pair_backward_iq2_xs_n512_k2048_mt1` |
| 4 | `2 x (65536,512,2048)` | input gradient | 8.603 | 31.95 | 2.574x | `grouped_mmb_pair_backward_iq2_xs_n512_k2048_mt1` |
| 16 | `2 x (262144,512,2048)` | input gradient | 29.951 | 36.71 | 2.535x | `grouped_mmb_pair_backward_iq2_xs_n512_k2048` |

`AITER/mmb` is a matched-partition speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster) measured via `bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache`:
- Both directions beat predecoded BF16 AITER GMM by wide margins at every batch (`2.26-3.76x` forward, `2.54-2.65x` input gradient).
- Deployed resources (zero spills, zero scratch):
  - `grouped_mmb_pair_forward_iq2_xs_n512_k2048_mt1` (`t128 k64 s2 nt4 mt1 sw8 gr0`, `R <= 65536`): `127 VGPR / 36 SGPR / 16,384 B LDS` (8 waves/SIMD by LDS).
  - `grouped_mmb_pair_forward_iq2_xs_n512_k2048` (`t128 k64 s2 nt4 mt2 sw8 gr0`, `R > 65536`): `192 VGPR / 38 SGPR / 16,384 B LDS` (8 waves/SIMD).
  - `grouped_mmb_pair_backward_iq2_xs_n512_k2048_mt1` (`t256 k32 s2 nt8 mt1 sw8 gr2`, `R <= 65536`): `145 VGPR / 46 SGPR / 32,768 B LDS` (8 waves/SIMD).
  - `grouped_mmb_pair_backward_iq2_xs_n512_k2048` (`t128 k32 s2 nt4 mt2 sw8 gr2`, `R > 65536`): `166 VGPR / 46 SGPR / 16,384 B LDS` (8 waves/SIMD by LDS).

## Optimization log

### Geometry and layout screens (pre-conversion pass)

Reuses the `144 B` split IQ2_XS tile (`grouped_mmb_iq2_xs.md`) and confirms the IQ2_S pair geometries at `(262144,512,2048)` (16 matched samples per arm).

Forward pair (`n_tiles = 4`, `m_tiles_per_wave = 2` unless noted):

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k32 s3 swizzle 8 grain 2` (deployed) | 41.354 | 26.59 | - |
| `k32 s3 swizzle 8 grain 0` | 43.550 | 25.25 | `+5.3 %` |
| `k32 s3 swizzle 8 grain 3` | 43.655 | 25.19 | `+5.6 %` |
| `k32 s3 swizzle 8 grain 4` | 43.887 | 25.05 | `+6.1 %` |
| `k32 s4 swizzle 8 grain 2` | 45.218 | 24.32 | `+9.3 %` |
| `k32 s2 swizzle 8 grain 2` | 45.373 | 24.23 | `+9.7 %` |
| `k32 s3 swizzle 4 grain 2` | 47.744 | 23.03 | `+15.5 %` |
| `k64 s2 swizzle 8 grain 2` | 51.274 | 21.44 | `+24.0 %` |
| `mt1 k32 s3 swizzle 8 grain 2` | 51.337 | 21.42 | `+24.1 %` |
| `mt1 k64 s2 swizzle 8 grain 2` | 61.983 | 17.74 | `+49.9 %` |

Gradient pair (`n_tiles = 4`, `m_tiles_per_wave = 2` unless noted):

| candidate | MMB ms | TFLOPS | vs deployed |
| --- | ---: | ---: | ---: |
| `k32 s2 swizzle 8 grain 4` (deployed) | 37.984 | 28.95 | - |
| `k32 s2 swizzle 8 grain 0` | 39.240 | 28.02 | `+3.3 %` |
| `k32 s2 swizzle 8 grain 6` | 39.669 | 27.72 | `+4.4 %` |
| `k32 s2 swizzle 4 grain 4` | 40.836 | 26.93 | `+7.5 %` |
| `k32 s3 swizzle 8 grain 4` | 42.967 | 25.59 | `+13.1 %` |
| `k64 s2 swizzle 8 grain 4` | 51.156 | 21.49 | `+34.7 %` |
| `mt1 k32 s2 swizzle 8 grain 4` | 53.824 | 20.43 | `+41.7 %` |

### Small-batch narrow tile (`mt1` vs `mt2`)

At B1, short per-expert row counts leave a 128-row (`mt2`) workgroup half empty. Deploying `m_tiles_per_wave = 1` (64 rows, 10 waves/SIMD) for `R <= 65535` gained `+9.0%` at B1 while keeping `mt2` at B4/B16:

| batch | `m_tiles_per_wave = 2` (128 rows) | `m_tiles_per_wave = 1` (64 rows) |
| ---: | ---: | ---: |
| 1 (`16384`) | 4.364 ms, 15.75 TF | 4.003 ms, 17.17 TF |
| 4 (`65536`) | 11.798 ms, 23.30 TF | 12.731 ms, 21.59 TF |
| 16 (`262144`) | 41.354 ms, 26.59 TF | 51.337 ms, 21.42 TF |

Gradient does not split: `mt1` measured `18.11` vs `19.11` TF (`-5.5%`) at B1 and worse at larger batches.

### Rejected decode variant and packed RNE pass

- Whole-group 8-byte load (rejected): reading an 8-byte group per unit instead of 4 bytes per half regressed forward by `4.4%` and produced wrong results in the fused gradient at large routes. Per-half loads were retained.
- Packed RNE conversion + HIP refactor: switching to NaN-free integer RNE + `v_perm_b32` (`grouped_mmb_iq2_s.md`) gained `-3.0%` to `-4.0%` across all batches and directions (`--repeats 6 --blocks 2`, three alternating arms). Re-screening confirmed `swizzle 8 grain 2` forward (`+2.8%` grain 4) and `swizzle 8 grain 4` gradient (`+3.4%` grain 3, `+4.8%` grain 6). The HIP kernel refactor then applied `lds_barrier()`, the single-barrier 2-stage gradient loop, and `store_row_16` across all pair bodies (`grouped_mmb_pair_iq2_s.md`).

### Prepack v2, `v_perm_b32 + v_bfi_b32` decode, and `s2_k64` forward pair

Applying the shared MMB optimization pass (`grouped_mmb_iq2_s.md`, `grouped_mmb_pair_iq2_s.md`) lifted IQ2_XS pair forward from `16.67 / 22.14 / 25.79 TF` to `23.66 / 31.47 / 37.15 TF` (`+41.9% / +42.1% / +44.0%`) by switching to `s2_k64_sw8g0` with `WIDE_DECODE`, `CACHE_FORWARD_D`, `b[2]` ping-pong, and nontemporal stores on `mt2`. Paired input gradient dropped from `197` (7 waves) to `176` VGPR (8 waves/SIMD), reaching `18.31 / 30.13 / 36.35 TF` (`+8.2% / +20.7% / +20.6%`).

### Profile-guided final HIP pass

Applying the final HIP pass (`grouped_mmb_pair_iq2_s.md`: epilogue fast path, `raw_buffer_load_b128 dlc` on `_mt1` pair forward extending `_mt1` to `R <= 65536`, `sw8 gr2` on `mt2` pair backward, and `grouped_mmb_pair_backward_iq2_xs_n512_k2048_mt1` with `t256 nt8 mt1 s2 k32 sw8 gr2` + coalesced `slot % K` for `R <= 65536`) lifted IQ2_XS pair across every batch:
- Forward pair: `23.66 / 31.47 / 37.15 -> 23.76 / 32.28 / 38.39 TF` (`+0.4% / +2.6% / +3.3%`).
- Gradient pair: `18.31 / 30.13 / 36.35 -> 22.32 / 31.95 / 36.71 TF` (`+21.9% / +6.1% / +1.0%`).
