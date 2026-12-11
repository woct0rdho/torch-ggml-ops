# HIP MMB Prepacked IQ2_S Pair Experiment

## Scope

This record covers the HIP MMB prepacked kernels on the fused routed Qwen IQ2_S gate/up projection pair: `2 x (R, 512, 2048)` at `R = 16384 / 65536 / 262144` under the `qwen-learned` route prior, forward and input gradient. All rows are measured at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`), with prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape | MMB direction | MMB ms | HIP TFLOPS | AITER/mmb | MMQ TFLOPS | MMQ/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `2 x (16384,512,2048)` | forward | 4.804 | 14.30 | 2.476x | 11.25 | 1.272x | `grouped_mmb_pair_forward_iq2_s_n512_k2048` |
| 4 | `2 x (65536,512,2048)` | forward | 12.259 | 22.42 | 2.013x | 15.99 | 1.402x | `grouped_mmb_pair_forward_iq2_s_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | forward | 41.505 | 26.49 | 1.642x | 18.08 | 1.465x | `grouped_mmb_pair_forward_iq2_s_n512_k2048` |
| 1 | `2 x (16384,512,2048)` | input gradient | 4.358 | 15.77 | 2.040x | 14.29 | 1.103x | `grouped_mmb_pair_backward_iq2_s_n512_k2048` |
| 4 | `2 x (65536,512,2048)` | input gradient | 10.911 | 25.19 | 2.186x | 22.42 | 1.124x | `grouped_mmb_pair_backward_iq2_s_n512_k2048` |
| 16 | `2 x (262144,512,2048)` | input gradient | 35.723 | 30.78 | 2.191x | 28.45 | 1.082x | `grouped_mmb_pair_backward_iq2_s_n512_k2048` |

Every ratio is a speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster), measured back-to-back in the same session over 10 route partitions and 10 repeats across 2 blocks against two AITER GMM calls (`AITER/mmb`) and against the deployed canonical HIP MMQ pair kernel (`MMQ/mmb`):
- Prepacked MMB beats canonical HIP MMQ at every batch in both directions: `1.27-1.47x` forward (long `K = 2048` contraction avoids Q8_1 quantization and int8 decode overhead) and `1.08-1.12x` input gradient.
- Deployed resources (post-refactor):
  - `grouped_mmb_pair_forward_iq2_s_n512_k2048` (`k32 s3 nt4 mt2 sw8 gr2`): `182 VGPR / 28 SGPR / 12,288 B LDS / 0 B scratch` (8 waves/SIMD).
  - `grouped_mmb_pair_backward_iq2_s_n512_k2048` (`k32 s2 nt4 mt2 sw8 gr4`): `195 VGPR / 28 SGPR / 16,384 B LDS / 0 B scratch` (7 waves/SIMD).

## Optimization log

### Paired fusion structure

- Forward pair: `blockIdx.x & 1` selects the weight bank and `blockIdx.x >> 1` the written panel, co-scheduling both banks over the same L2-resident activation rows while keeping single-bank LDS (`12,288 B`).
- Gradient pair: `dX = dY0 @ W0 + dY1 @ W1` accumulates both banks in one workgroup, avoiding a separate read-modify-write add pass (`1.1 GB` at B16). Staging both banks doubles LDS (`2 x 2 x 64 x 32 x 2 B = 16,384 B`), pinning `k_stage = 32, stages = 2`.

### First-pass geometry and layout screens

Screened at `(262144,512,2048)` with 16 matched samples per arm.

Forward pair (first pass):

| candidate | TFLOPS | vs deployed |
| --- | ---: | ---: |
| `k32 s3 swizzle 8 grain 2` (deployed) | 25.75 | - |
| `k32 s3 swizzle 8 grain 0` | 25.16 | `+2.3 %` |
| `k32 s3 swizzle 8 grain 4` | 25.19 | `+2.2 %` |
| `k32 s2 swizzle 8 grain 4` | 24.19 | `+6.4 %` |
| `k64 s2 swizzle 8 grain 4` | 24.19 | `+6.4 %` |
| `k64 s2 swizzle 16 grain 3` (first build) | 23.37 | `+10.2 %` |
| `k32 s3 swizzle 4 grain 4` | 22.90 | `+12.4 %` |
| `k64 s3 swizzle 16 grain 3` | 22.56 | `+14.1 %` |
| `k32 s3 swizzle 16 grain 3` | 20.38 | `+26.4 %` |
| `k32 s4 swizzle 16 grain 3` | 20.17 | `+27.7 %` |

Gradient pair (first pass):

| candidate | TFLOPS | vs first build |
| --- | ---: | ---: |
| `k32 s2 swizzle 4 grain 4` (first build) | 27.78 | - |
| `k32 s2 swizzle 8 grain 4` | 27.26 | `+1.9 %` |
| `k32 s2 swizzle 4 grain 0` | 27.00 | `+2.9 %` |
| `k32 s2 swizzle 4 grain 6` | 26.83 | `+3.5 %` |
| `k32 s2 swizzle 8 grain 6` | 26.73 | `+3.9 %` |
| `k32 s2 swizzle 4 grain 2` | 25.18 | `+10.3 %` |
| `k32 s3 swizzle 8 grain 4` | 25.19 | `+10.3 %` |
| `k32 s2 swizzle 16 grain 4` | 23.08 | `+20.4 %` |
| `k32 s2 swizzle 16 grain 3` | 21.20 | `+31.0 %` |
| `k64 s2 swizzle 8 grain 4` | 21.09 | `+31.7 %` |

Inverted contraction depths (`K = 2048` forward vs `512` gradient) flip the optimal stage geometry relative to the single down projection: forward prefers `k32 s3` (cheaper stage, 3 deep), while gradient prefers `k32 s2` (fits both banks in `16 KiB` LDS).

### Second pass: ablations, bank-split full-slot decode, and re-screen

Before the second pass, gradient lagged canonical MMQ by `3.3%` at B16. Ablations on the forward pair at `262144`:
- Replacing decode arithmetic with a constant (keeping stores, scale loads, WMMA, and barriers): `25.48 -> 33.06` TF (`30%` of runtime).
- Eliding activation fragment loads: `25.48 -> 30.97` TF (`18%` of runtime).
- Inner-loop mix: `64` decode stores, `32` shared fragment reads, `16` activation vector loads, `16` WMMA instructions. Sign handling was `48` of `~96` decode instructions per 16 values.

Splitting the two gradient banks across halves of the 128-thread workgroup gave each thread one whole 32-value slot in one bank (computing tile/scale indexing once per 32 values and keeping both banks independent). That gained `+1.7%` at B16 while dropping VGPRs from `190` to `184`, and flipped the gradient layout screen from `swizzle 4 grain 4` to `swizzle 8 grain 4` (`+2.5%`), moving paired gradient to `1.07 / 1.08 / 1.03x` over canonical MMQ (`4.595 / 11.449 / 36.914 ms` vs `4.905 / 12.352 / 38.175 ms`):

| direction | candidate | TFLOPS | vs deployed |
| --- | --- | ---: | ---: |
| forward | `k32 s3 swizzle 8 grain 2` (deployed) | 25.48 | - |
| forward | `k32 s3 swizzle 8 grain 3` | 25.10 | `+1.5 %` |
| forward | `k32 s3 swizzle 8 grain 6` | 25.01 | `+1.9 %` |
| forward | `k32 s3 swizzle 8 grain 4` | 24.97 | `+2.1 %` |
| forward | `k32 s3 swizzle 8 grain 0` | 24.96 | `+2.1 %` |
| forward | `k32 s3 swizzle 4 grain 2` | 22.71 | `+12.2 %` |
| gradient | `k32 s2 swizzle 8 grain 4` (deployed) | 28.98 | - |
| gradient | `k32 s2 swizzle 8 grain 0` | 28.82 | `+0.6 %` |
| gradient | `k32 s2 swizzle 8 grain 6` | 28.82 | `+0.6 %` |
| gradient | `k32 s2 swizzle 4 grain 0` | 28.51 | `+1.7 %` |
| gradient | `k32 s2 swizzle 4 grain 4` (first build) | 28.27 | `+2.5 %` |
| gradient | `k32 s2 swizzle 4 grain 2` | 26.45 | `+9.6 %` |

### Third pass: NaN-free packed RNE conversion

Replacing `__float2bfloat16` with NaN-free integer RNE + `v_perm_b32` (`grouped_mmb_iq2_s.md`) gained `-3.0%` to `-4.0%` at every batch in both directions (lifting `MMQ/mmb` from `1.03-1.43x` to `1.08-1.47x`). Re-screening confirmed both layouts unchanged: paired forward kept `swizzle 8 grain 2` (`+2.8%` for grain 4, `+28%` for `swizzle 16`) and paired gradient kept `swizzle 8 grain 4` (`+3.4%` grain 3, `+4.8%` grain 6).

### HIP kernel refactor (`lds_barrier`, single-barrier 2-stage loop, `store_row_16`)

Replacing `__syncthreads()` with local-only `lds_barrier()`, removing the redundant second barrier in `STAGES == 2` paired-gradient loops, and explicit `shared_bf16_tile::store_row_16` vector stores improved pinned-2500 MHz `M = 16384` time:
- `grouped_mmb_pair_forward_iq2_s_n512_k2048`: `4.808 -> 4.680 ms` (`14.68 TF`, `+2.7%`).
- `grouped_mmb_pair_backward_iq2_s_n512_k2048`: `4.563 -> 4.550 ms` (`15.10 TF`, `+0.3%`, 1 barrier/stage vs 2).

### Ruled-out candidates

| idea | measurement | verdict |
| --- | --- | --- |
| Sequential bank passes (1 bank in LDS, 2 passes over activations) | `k32 s3` `22.45` TF, `k64 s2` `24.43` TF | `+14%` to `+37%` worse: re-reading activations costs far more than doubled LDS |
| `m_tiles_per_wave = 4` (halves decode per WMMA) | fwd `20.74 / 20.56 / 18.06` TF, grad `26.63 / 20.87` TF | `+4%` to `+41%` worse: 128 accumulator VGPRs drop occupancy to 5-6 waves |
| `threads = 256` (2x rows per decoded weight tile) | fwd `k32 s3` `20.14`, `k64 s3` `21.34`, `k32 s2` `19.11` TF | `+19%` to `+33%` worse: 8-wave barriers and 2 WGs/CU overlap poorly |
| Merged two-bank decode in one pass | fwd `25.48`, grad `26.89` TF | `+1.1%` / `+3.3%` worse: independent per-bank blocks schedule better |
| Manual activation fragment vectorization | fwd `26.09` TF | compiler already emits 16-byte loads. Cost single forward a resident wave |
| Multiply before decode in 3-stage loop | fwd `23.48` TF | `+8%` worse: delays shared stores behind barrier |
| `v_cvt_pk_bf16_f32` packed conversion | does not compile | unsupported on `gfx1151` (f16 tile path deferred to `docs/mmb_f16_tile.md`) |
| Wider written tile (`n_tiles = 8`) | - | closed by 128-VGPR accumulator budget (5-7 waves, same loss as `mt4`) |
| Tiled activation producer (targets `18%` activation share) | - | deferred: would pay off only at B16 and lose at B1 |
