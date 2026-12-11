# HIP MMB Prepacked IQ2_S Pair Experiment

## Scope

This record covers the HIP MMB prepacked kernels on the fused routed Qwen IQ2_S gate/up projection pair: `2 x (R, 512, 2048)` at `R = 16384 / 65536 / 262144` under the `qwen-learned` route prior, forward and input gradient. All rows are measured at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`) via `python -m bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache` (MALL-cold), with prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape | MMB direction | MMB ms | HIP TFLOPS | AITER/mmb | MMQ TFLOPS | MMQ/mmb | Kernel |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `2 x (16384,512,2048)` | forward | 2.977 | 23.09 | 3.864x | 13.47 | 1.709x | `grouped_mmb_pair_forward_iq2_s_n512_k2048_mt1` |
| 4 | `2 x (65536,512,2048)` | forward | 8.424 | 32.63 | 2.953x | 18.84 | 1.722x | `grouped_mmb_pair_forward_iq2_s_n512_k2048_mt1` |
| 16 | `2 x (262144,512,2048)` | forward | 28.487 | 38.60 | 2.452x | 20.68 | 1.865x | `grouped_mmb_pair_forward_iq2_s_n512_k2048` |
| 1 | `2 x (16384,512,2048)` | input gradient | 3.067 | 22.40 | 3.009x | 14.19 | 1.571x | `grouped_mmb_pair_backward_iq2_s_n512_k2048_mt1` |
| 4 | `2 x (65536,512,2048)` | input gradient | 8.640 | 31.81 | 2.778x | 22.98 | 1.379x | `grouped_mmb_pair_backward_iq2_s_n512_k2048_mt1` |
| 16 | `2 x (262144,512,2048)` | input gradient | 29.955 | 36.71 | 2.611x | 26.01 | 1.408x | `grouped_mmb_pair_backward_iq2_s_n512_k2048` |

Every ratio is a matched-partition speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster) measured via `bench.benchmark --repeats 10 --blocks 2 --launches-per-sample 1 --flush-cache` against two AITER GMM calls (`AITER/mmb`) and against canonical HIP MMQ (`MMQ/mmb`):
- Prepacked MMB beats canonical HIP MMQ by `1.71-1.87x` forward and `1.38-1.57x` input gradient, and beats AITER BF16 GMM by `2.45-3.86x` forward and `2.61-3.01x` input gradient. At B16, gradient-checkpointed `2 * fwd + 1 * bwd` drops from `148.59 ms` (MMQ) to `87.03 ms` (MMB, `1.71x` faster).
- Deployed resources (zero spills, zero scratch):
  - `grouped_mmb_pair_forward_iq2_s_n512_k2048_mt1` (`t128 k64 s2 nt4 mt1 sw8 gr0`, `R <= 65536`): `127 VGPR / 36 SGPR / 16,384 B LDS` (8 waves/SIMD by LDS).
  - `grouped_mmb_pair_forward_iq2_s_n512_k2048` (`t128 k64 s2 nt4 mt2 sw8 gr0`, `R > 65536`): `192 VGPR / 38 SGPR / 16,384 B LDS` (8 waves/SIMD).
  - `grouped_mmb_pair_backward_iq2_s_n512_k2048_mt1` (`t256 k32 s2 nt8 mt1 sw8 gr2`, `R <= 65536`): `145 VGPR / 46 SGPR / 32,768 B LDS` (8 waves/SIMD).
  - `grouped_mmb_pair_backward_iq2_s_n512_k2048` (`t128 k32 s2 nt4 mt2 sw8 gr2`, `R > 65536`): `166 VGPR / 46 SGPR / 16,384 B LDS` (8 waves/SIMD by LDS).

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
| Inverted `A-in-LDS, W-in-register` (Pure BF16, `v_permlanex16_b32`) | fwd `19.27 / 27.84 / 31.76` TF (cold & warm) | rejected: decode-VALU bound (4x vs 8x M-reuse of decoded weights) vs `38.35 TF` `W-in-LDS` |

### Fourth pass: prepack v2, `v_perm_b32 + v_bfi_b32` decode, selective nontemporal stores, and `s2_k64`

Applying the shared MMB optimization pass (`grouped_mmb_iq2_s.md`) plus pair-specific changes lifted paired IQ2_S throughput to `38.15 TF` forward (`+44.0%` over `26.49 TF`) and `36.35 TF` input gradient (`+18.1%` over `30.78 TF`) at B16:
- Forward pair (`s2_k64_sw8g0`, `mt1` for `R <= 65536`, `mt2` for `R > 65536`): Reopening `STAGES = 2, K = 64` (with `lds_barrier()`, `WIDE_DECODE`, `CACHE_FORWARD_D` per 256-value block, `UNROLL_FACTOR = 2`, `b[2]` ping-pong, and `__builtin_nontemporal_store` on `mt2` so outputs do not evict shared `K=2048` activations from L2/MALL, `+5.1%` at B16) jumped B16 from `33.82 -> 38.35 TF` (`192 VGPR`, 8 waves/SIMD), while adding `grouped_mmb_pair_forward_iq2_s_n512_k2048_mt1` jumped B1 from `14.30 -> 22.76 TF` (`+59%`) and B4 from `22.42 -> 32.09 TF` (`+43%`).
- Gradient pair (`s2_k32_mt2_sw8g4`): Wave-uniform `decode_bank` (`readfirstlane`) halved decode code size, streaming `store_group` + `b[2]` ping-pong dropped VGPRs from `195` (7 waves) to `176` (8 waves/SIMD), and DPP `global_store_b64` with normal cached stores (write-heavy `WRITTEN = 2048`) lifted B1/B4/B16 to `18.00 / 29.50 / 36.35 TF`.

### Fifth pass: `sw8 gr2`, wide `t256 nt8 mt1` paired backward, `dlc` `mt1` loads, and epilogue fast path

- Forward pair: Hoisting the wave-uniform full-tile epilogue branch lifted B16 `mt2` (`192 VGPR`, 8 waves/SIMD) from `38.15 -> 38.60 TF` (`+1.2%`), and adding `raw_buffer_load_b128(..., aux=4 /* dlc */)` on `_mt1` lifted B1/B4 from `22.76 / 32.09` to `23.09 / 32.63 TF` (`+1.4% / +1.7%`). Wave-split fused 2-bank `pair_fwd` (`t256`, bank 0 on waves 0-3 and bank 1 on waves 4-7) was rejected (`34.74` vs `38.60 TF`) due to 8-wave barrier overhead.
- Gradient pair: Switching `mt2` from `sw8 gr4` (`44.2%` LDS bank conflicts at `K=32`) to `sw8 gr2` (zero `ds_load_b128` conflicts) + epilogue fast path dropped VGPRs `176 -> 166` and lifted B16 from `36.35 -> 36.71 TF`. Deploying `grouped_mmb_pair_backward_iq2_s_n512_k2048_mt1` (`t256 nt8 mt1 s2 k32 sw8 gr2`, coalesced `slot % K`, `R <= 65536`) jumped B1 from `18.00 -> 22.40 TF` (`+24.5%`) and B4 from `29.50 -> 31.81 TF` (`+7.8%`).
