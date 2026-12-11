# HIP MMB Prepacked IQ2_XS Experiment

## Scope

This record covers the HIP MMB prepacked kernels on the non-paired IQ2_XS `ffn_down_exps` projection of Qwen4-35B-A3B (decoder layers 0-23): `(R, 2048, 512)` at `R = 16384 / 65536 / 262144` under the `qwen4-35b-learned` route prior, forward and input gradient. All rows are measured at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`), with prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | MMB direction | MMB ms | MMB TFLOPS | AITER/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | `(16384,2048,512)` | forward | 2.121 | 16.20 | 1.534x | `grouped_mmb_forward_iq2_xs_n2048_k512` |
| 4 | `(65536,2048,512)` | forward | 5.722 | 24.02 | 1.497x | `grouped_mmb_forward_iq2_xs_n2048_k512` |
| 16 | `(262144,2048,512)` | forward | 19.198 | 28.64 | 1.529x | `grouped_mmb_forward_iq2_xs_n2048_k512` |
| 1 | `(16384,2048,512)` | input gradient | 2.768 | 12.41 | 1.070x | `grouped_mmb_backward_iq2_xs_n2048_k512` |
| 4 | `(65536,2048,512)` | input gradient | 7.399 | 18.58 | 1.092x | `grouped_mmb_backward_iq2_xs_n2048_k512` |
| 16 | `(262144,2048,512)` | input gradient | 24.908 | 22.07 | 1.200x | `grouped_mmb_backward_iq2_xs_n2048_k512` |

`AITER/mmb` is a speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster) measured as a matched-partition paired ratio against two AITER GMM calls over 10 route partitions and 10 repeats across 2 blocks.

- Both directions beat predecoded BF16 AITER GMM at every batch (`1.50-1.53x` forward, `1.07-1.20x` input gradient). Forward outperforms gradient because contracting `K = 512` across `N = 2048` gives a short loop over 32 written panels, whereas gradient contracts `2048` over 8 written panels.
- Compared to IQ2_S at the same shape (`grouped_mmb_iq2_s.md`), IQ2_XS benefits from a smaller block size (`74 B` vs `82 B` per 256 values, `-9.8%` weight bytes) with identical staging and MMA work.
- Deployed resources (post-refactor):
  - `grouped_mmb_forward_iq2_xs_n2048_k512` (`k64 s2 nt4 mt2 sw8 gr4`): `232 VGPR / 24 SGPR / 16,384 B LDS / 0 B scratch` (6 waves/SIMD).
  - `grouped_mmb_backward_iq2_xs_n2048_k512` (`k32 s3 nt4 mt2 sw8 gr4`): `182 VGPR / 24 SGPR / 12,288 B LDS / 0 B scratch` (8 waves/SIMD).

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
