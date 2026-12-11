# HIP MMB Prepacked IQ2_S Experiment

## Scope

This record covers the HIP MMB prepacked kernels (`bf16` WMMA in both directions over a byte-permuted IQ2_S weight layout) on the single-projection Qwen IQ2_S down projection: `(R, 2048, 512)` at `R = 16384 / 65536 / 262144` under the `qwen-learned` route prior. All measurements run at pinned `2500 MHz` GPU clock (`~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`), with weight prepacking outside the timed region.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | MMB direction | MMB ms | HIP TFLOPS | AITER/mmb | MMQ TFLOPS (its own session) | Kernel |
| ---: | --- | --- | ---: | --- | --- | --- | --- |
| 1 | `(16384,2048,512)` | forward | 2.303 | 14.92 | 1.491x | - | `grouped_mmb_forward_iq2_s_n2048_k512` |
| 4 | `(65536,2048,512)` | forward | 5.754 | 23.89 | 1.536x | - | `grouped_mmb_forward_iq2_s_n2048_k512` |
| 16 | `(262144,2048,512)` | forward | 19.415 | 28.32 | 1.548x | - | `grouped_mmb_forward_iq2_s_n2048_k512` |
| 1 | `(16384,2048,512)` | input gradient | 2.877 | 11.94 | 1.157x | 12.12 | `grouped_mmb_backward_iq2_s_n2048_k512` |
| 4 | `(65536,2048,512)` | input gradient | 7.489 | 18.35 | 1.158x | 19.08 | `grouped_mmb_backward_iq2_s_n2048_k512` |
| 16 | `(262144,2048,512)` | input gradient | 24.762 | 22.20 | 1.198x | 23.58 | `grouped_mmb_backward_iq2_s_n2048_k512` |

`AITER/mmb` is a speed ratio (`control_ms / mmb_ms`, `> 1` means MMB is faster) measured as a matched-partition paired ratio against two AITER GMM calls over 10 route partitions and 10 repeats across 2 blocks:
- Both directions beat the AITER BF16 baseline at every batch (`1.49-1.55x` forward, `1.16-1.20x` input gradient).
- On the input gradient alone, canonical HIP MMQ stayed ahead (`0.931x` in same-process comparison at B16 before the packed conversion pass. ~`0.96 / 0.93 / 0.90x` against MMQ's own session after), while the combined forward + backward step time favors MMB because the forward's lead over canonical MMQ outweighs the gradient deficit (`45.6 ms` vs `49.8 ms`, `-8.5%` at B16 even before the packed conversion and layout pass).
- Deployed resources (post-refactor):
  - `grouped_mmb_forward_iq2_s_n2048_k512` (`k64 s2 nt4 mt2 sw8 gr4`): `230 VGPR / 24 SGPR / 16,384 B LDS / 0 B scratch` (6 waves/SIMD).
  - `grouped_mmb_backward_iq2_s_n2048_k512` (`k32 s3 nt4 mt2 sw8 gr4`): `184 VGPR / 24 SGPR / 12,288 B LDS / 0 B scratch` (8 waves/SIMD).

## Optimization log

### Prepack design: byte permutation vs bf16 copy

A pre-dequantized bf16 weight copy was rejected for two reasons: IQ2_S is 82 B per 256 values (`2.5625` bits), so a bf16 copy inflates the 8.67 GiB routed payload by `6.24x` (~54 GiB, far past the 16 GiB residency budget), and rounding fp16-scaled values to bf16 alters arithmetic. Permuting canonical bytes into 16x32 tiles (`160 B` per tile + `d` plane, exact same byte count) lets one copy serve both directions so each warp reads 5 contiguous 32-byte sectors per tile instead of strided rows across blocks.

### Initial baseline and half-slot decode unit

The first shipped version reached `13.16 / 20.72 / 24.43` TF forward (`1.315 / 1.336 / 1.328x` vs AITER) and `9.90 / 14.95 / 17.65` TF gradient (`0.922 / 0.945 / 0.950x`).

The initial body decoded one 32-value slot per thread pass. In the forward (`k_stage = 64`), 64 written rows gave 128 slots for 128 threads. In the gradient (`k_stage = 32`), the tile had only 64 slots, leaving half the workgroup idle during decode. Shrinking the decode unit to 16 values (half a slot) yielded 128 units in the gradient and 256 in the forward:

| body at `(262144,2048,512)` | before | after |
| --- | ---: | ---: |
| gradient | 31.11 ms (17.67 TF) | 26.54 ms (20.71 TF) |
| forward | 22.27 ms (24.68 TF) | 23.22 ms (23.68 TF) at same layout, `22.25 ms` at its own |

This cut gradient runtime by `-14.7%` while leaving forward unchanged within noise.

### Shared-tile swizzle and grain (pre-conversion screen)

Initial `shared_bf16_tile` layout screen at `(262144,2048,512)` (16 paired samples per arm, prior to the packed conversion pass):

| tile layout | gradient | forward |
| --- | ---: | ---: |
| `swizzle 8, grain 4` | 25.68 ms | 22.36 ms |
| `swizzle 8, grain 0` | 26.06 | 22.71 |
| `swizzle 8, grain 6` | 25.88 | - |
| `swizzle 4, grain 0` | 26.68 | 23.10 |
| `swizzle 16, grain 4` | 27.51 | 22.15 |
| `swizzle 16, grain 3` | - | 21.20 |
| `swizzle 32` (no swizzle) | 28.29 | 24.66 |
| `padding 8`, no swizzle | 35.66 | 24.17 |

- Gradient favored `swizzle 8, grain 4`: widest chunk keeping `ds_load_b128` fragment reads while spreading stride-`K` stores via the folded row hash.
- Before packed stores, forward favored `swizzle 16, grain 3` due to register allocation rather than bank conflicts: `grain 3` dropped scalar/vector pressure (`54 -> 24` SGPR, `252 -> 198` VGPR, `5 -> 7` waves/SIMD, `-5.1%` at `21.20 ms` vs `22.33 ms`, despite slightly more instructions `2937` vs `2804`). Neighboring grains (`2, 5, 6, 7`) all ran `22.3-22.6 ms`.

### 32-bit per-lane offsets

All per-lane offsets (activation panel offset, tile byte offset, `d`-plane index, output store) were originally `int64_t`. `v_add_co_ci_u32_e64` accounted for `3.5%` of gradient samples. Keeping only expert base pointers 64-bit and narrowing per-lane offsets to 32-bit dropped the gradient from `194` to `192` VGPR, crossing the 8-wave/SIMD step (`ceil(192/24)*24 = 192`):

| body (pre-conversion) | VGPR | waves | LDS | B16 |
| --- | ---: | ---: | ---: | ---: |
| gradient, 64-bit offsets | 194 | 7 | 12,288 B | 25.60 ms |
| gradient, 32-bit offsets | 192 | 8 | 12,288 B | 25.20 ms |
| deployed canonical MMQ gradient | 189 | 8 | 10,240 B | 23.39 ms |
| forward, `grain 4` | 252 | 5 | 16,384 B | 22.33 ms |
| forward, `grain 3` | 198 | 7 | 16,384 B | 21.21 ms |

### Grid-shift split and sign select

Two per-value decode changes cut static instructions from `2398` to `2300` without changing output bits:
- Splitting `uint64_t` `iq2s_grid` loads into two 32-bit halves eliminated 64-bit shifts, letting the compiler fold shifts into byte conversions (`68 v_cvt_f32_i32 -> 10 v_cvt_f32_ubyte0`, `25 -> 7 v_lshrrev`).
- Replacing `db * static_cast<float>(mag * sign)` (`75 v_ashrrev`, the single largest integer op) with `(sign ? -db : db) * mag` replaced integer multiply + sign extension with a conditional move.

| body | before | after |
| --- | ---: | ---: |
| forward, `(262144,2048,512)` | 21.21 ms (25.93 TF) | 20.81 ms (26.42 TF) |
| forward, `(65536,2048,512)` | 6.363 ms | 6.222 ms |
| gradient, `(262144,2048,512)` | 25.25 ms (21.78 TF) | 25.03 ms (21.96 TF) |
| gradient, `(65536,2048,512)` | 7.634 ms | 7.592 ms |

### NaN-free integer RNE conversion and packed `v_perm_b32`

`__float2bfloat16` expanded to a per-value NaN compare, select, and half-word move (`v_cmp_u_f32` + `v_cndmask_b32` + `v_mov_b16`). Because decoded weights and activations are strictly finite (`docs/mmb_f16_tile.md`), integer RNE (`v_add3_u32` + parity bit) paired via `v_perm_b32` produces bit-identical finite results in fewer instructions:

| formulation | instructions / 16 values | per value |
| --- | ---: | ---: |
| `__float2bfloat16` + manual pack | 100 | 6.25 |
| NaN-free integer RNE | 77 | 4.8 |
| NaN-free integer RNE + `v_perm_b32` packing (deployed) | 62 | 3.9 |
| packed `v_cvt_pk_rtz_f16_f32` (deferred f16 tile) | 54 | 3.4 |

Dynamically (`rocprofv3 --pmc VALUInsts`), per-workgroup VALU count fell `16238 -> 13775` (`-15.2%`) on single gradient and `6954 -> 5844` (`-16.0%`) on paired gradient. Single forward VGPRs rose `199 -> 230` (7 -> 6 waves), yet all arms improved in alternating 3-arm A/B sessions (`--repeats 6 --blocks 2`, pass arms agreeing to `0.3%`):

| arm | rows | new / old |
| --- | ---: | ---: |
| paired forward (IQ2_S, IQ2_XXS, IQ2_XS) | 16384 / 65536 / 262144 | -4.0 / -3.2 / -3.2 % |
| paired gradient (IQ2_S, IQ2_XXS, IQ2_XS) | 16384 / 65536 / 262144 | -3.5 / -3.4 / -3.4 % |
| single forward, IQ2_XS | 16384 / 65536 / 262144 | -5.8 / -4.2 / -2.9 % |
| single forward, IQ3_XXS | 16384 / 65536 / 262144 | -5.6 / -2.8 / -1.7 % |
| single gradient, IQ2_XS | 16384 / 65536 / 262144 | -2.6 / -1.3 / -1.6 % |
| single gradient, IQ3_XXS | 16384 / 65536 / 262144 | -0.6 / +0.2 / -1.0 % |

The next decode lever (an f16 WMMA tile using packed `v_pk_*_f16` / `v_cvt_pk_rtz_f16_f32`) is priced and deferred in `docs/mmb_f16_tile.md` because WMMA requires both operands in f16.

### Post-conversion layout re-screen (`swizzle 8, grain 4` on single forward)

Packing the decode output changed LDS writes from sixteen 2-byte stores to two 128-bit stores. Re-screening `swizzle x grain` moved all three single-forward bodies from `swizzle 16, grain 3` to `swizzle 8, grain 4`:

| body at `(262144,2048,512)` | old (`swizzle 16, grain 3`) | new (`swizzle 8, grain 4`) | change |
| --- | ---: | ---: | ---: |
| forward IQ2_S | 19.934 ms | 19.350 ms | -3.0 % |
| forward IQ2_XS | 19.839 ms | 19.083 ms | -3.8 % |
| forward IQ3_XXS | 20.422 ms | 19.475 ms | -4.6 % |

Smaller batches gained less (`IQ2_XS`: `-1.3%` at `16384`, `-2.8%` at `65536`), matching a store-pattern win once compute dominates weight streaming. Single gradient kept `swizzle 8, grain 4` (`+2.5%` gr3, `+4.7%` gr6, `+6.7%` gr2), paired forward kept `swizzle 8, grain 2` (`+2.8%` gr4, `+28%` sw16), and paired gradient kept `swizzle 8, grain 4` (`+3.4%` gr3, `+4.8%` gr6).

### HIP kernel refactor (`lds_barrier`, single-barrier 2-stage loop, `store_row_16`)

Three code-generation cleanups in `csrc/common/shared_tile.cuh` and `csrc/mmb/grouped_mmb.cuh`:
- Replaced `__syncthreads()` with local-only `lds_barrier()` (`s_waitcnt lgkmcnt(0)` + `s_barrier`, eliminating `buffer_gl0_inv`).
- Removed the redundant second barrier in `STAGES == 2` main loops (`grouped_mmb_forward_*` now issues 1 barrier per stage instead of 2).
- Added explicit vector `shared_bf16_tile::store_row_16` (`uint4` / `uint2`) after converting `shared_bf16_tile` to direct unsigned XOR swizzle, preserving `ds_store_b128` stores (without it, scalarized stores regressed forward by `-8.4%`).

Measured at pinned `2500 MHz` (`M = 16384`, direct kernel timing before vs after):
- `grouped_mmb_forward_iq2_s_n2048_k512`: `2.264 -> 2.156 ms` (`15.94 TF`, `+5.0%`).
- `grouped_mmb_backward_iq2_s_n2048_k512`: `2.850 -> 2.730 ms` (`12.59 TF`, `+4.4%`).

### Profile breakdown

Pinned stochastic PC sampling (post-decode optimizations):

| kernel | issued | `s_barrier` | `v_wmma` | `ds_load_b128` | decode stores |
| --- | ---: | ---: | ---: | ---: | ---: |
| forward, pre-decode pass | 47 % | 25.5 % | 15.7 % | 5.1 % | - |
| forward, post-decode pass | 29 % | 17.3 % | 12.3 % | 16.4 % | - |
| gradient, post-decode pass | 49 % | 29.1 % | 13.8 % | 6.0 % | 3.0 % |
| canonical MMQ gradient | 59 % | 28.8 % | 14.4 % | 5.5 % | 3.8 % |

- Forward shifted from barrier-bound (`25.5 -> 17.3%`) to LDS instruction-queue stalled (`ds_load_b128` `5.1 -> 16.4%`, `256 B/MMA` at `mt2`). Raising `M_TILES` to 4 needs 128 accumulator registers and spills `174` slots (`76 ms`).
- Gradient matches canonical MMQ on barrier/WMMA/LDS shares. The residual gap is `issued` (`49%` vs `59%`) and stage LDS size (`12,288 B` vs `10,240 B`).
- Replacing decode grid lookup + conversion with a constant (pre-unit-fix ablation) priced decode arithmetic at `6.24 ms` of `31.12 ms` (`20.0%`) on gradient and `6.44 ms` of `22.27 ms` (`28.9%`) on forward.

### Ruled-out candidates

Relative percentages below are runtime deltas (`+` = slower):

| candidate | gradient | forward | verdict |
| --- | ---: | ---: | --- |
| `m_tiles_per_wave = 1`, 64-row tasks | 11.71 TF | 10.25 TF | loses: halves reuse of each A fragment |
| written tile of 32 columns (`n_tiles = 2`) | 14.06 TF | 15.13 TF | loses: re-reads activation panel twice as often |
| `m_tiles_per_wave = 4` | 15.67 TF | 9.47 TF | loses: 128 accumulator VGPRs. Short tasks waste waves |
| `k_stage = 64` (32 MMAs/iter) | 14.98 / 17.85 TF | 25.09 TF | loses for gradient (`24 KiB` LDS), wins for forward |
| 4 or 6 stages | 21.24 / 19.35 TF | 23.23 TF | loses: exhausts LDS occupancy budget |
| 2 stages (`k_stage = 32` grad / `64` fwd) | 18.10 TF | 25.15 TF | mixed: loses on gradient, deployed on forward (`k64 s2`) |
| tile padding, no swizzle | 15.42 TF | 22.74 TF | loses in both directions |
| `__launch_bounds__` min waves 2-4 | unchanged | unchanged | inert (below natural 7-8 waves/SIMD) |
| `__launch_bounds__` min waves 8 | +7.2 % | +1.9 % | loses: trades too much ILP for the extra wave |
| `waves_per_eu` 8 on single gradient (`184 -> 171` VGPR) | +5.5 % | +3.8 % | loses even at unchanged wave count. `waves_per_eu 10` (`a_all_k=false`, `141` VGPR) is `+12.2%` |
| `amdgpu_waves_per_eu(8,8)` / `-amdgpu-waves-per-eu` | unchanged | unchanged | inert or unsupported by toolchain |
| packed bf16 store on top of `__float2bfloat16` | +1.2 % | +1.2 % | loses: packing overhead exceeds saved stores unless NaN-free RNE replaces `__float2bfloat16` |
| A fragments loaded one k-tile at a time ("A diet") | +6.6 / +7.1 % | +2.2 / +5.5 % | loses both pre- and post-conversion: exposes global load latency (`242` VGPR / 5 waves on fwd) |
| `M_TILES = 3` at 8 waves (`185` VGPR) | +22.3 % | - | loses: extra accumulators starve instruction scheduling |
| `M_TILES = 4` with 192-VGPR cap | +214 % | +2.8 % | dead: `174` spill slots |
| `M_TILES = 4`, `N_TILES = 2`, `k_stage = 64` | +79 % | +13.9 % | dead |
| 4 stages on gradient (32 paired samples) | +1.3 % | - | real loss |
| `s_setprio 1` over decode region | +0.9 % | +0.01 % | neutral on forward, slightly negative on gradient |
| decode pointer cursors as loop induction vars | wrong | wrong | register-negative (`192 -> 198`, `198 -> 248`). Recomputing index is cheaper |
| register-image decode commit (store after WMMA) | +22.5 % | +0.35 % | loses 2-4 waves (`197 -> 256` VGPR on fwd) competing with accumulators |
| `#pragma unroll 1` on tile loop | +554 % | +549 % | serializes shared fragment loads. Compiler hoist hides LDS latency |
| fetch decode payload 1 stage early, convert after WMMA | +5.4 % | +4.5 % | loses (`199 -> 236` fwd, `184 -> 203` grad). Neutral on pair fwd when no wave lost (`41.43` vs `41.53 ms`) |
| streaming (`slc`) weight loads | - | - | rejected: expert weights are reused across up to `128` row tiles in L2 |
| row padding on top of swizzle (`padding 8 / 16`) | +4.5 / +2.2 % | -0.7 % | loses waves on gradient (8 -> 7). Forward within noise |
| post-pass stage re-screen (`k32 s3` / `k32 s2` / `k32 s4`) | `k32 s4` +0.9 % | `k32 s3` +3.9 %, `k32 s2` +8.3 % | 64 MMAs/barrier at `k64 s2` (6 waves) beats `k32 s3` (8 waves, `182` VGPR) |
| grains `5, 7, 8` at deployed swizzle | +1.8 / - / +3.2 % | +0.5 / +3.2 / +3.6 % | `grain 4` remains best across `0..8` |
| `swizzle 4, grain 4` | +11.5 % | +10.5 % | doubles LDS fragment instructions (`4 x uint2` vs `2 x uint4`) |
