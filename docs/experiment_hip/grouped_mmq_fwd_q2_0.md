# HIP Grouped MMQ Forward Q2_0 Experiment

## Scope

This record covers the routed Q2_0 down forward kernel (`N=2560, K=640`) for `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0` (`qwen3.8`, 512 experts, top-10 routing) on gfx1151, measured at pinned 2500 MHz GPU clock (see `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`).

## Final kernel result

| Batch | Logical shape | Aggregate rows | Experts | HIP TFLOPS | HIP/bf16 GMM | Kernel |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `(20480,2560,640)` | 20480 | 352 | 18.64 | 2.334x | `grouped_fwd_serial_q2_0_n2560_k640_j64_j32_j16_frag_table` |
| 4 | `(81920,2560,640)` | 81920 | 458 | 23.73 | 1.633x | `grouped_fwd_serial_q2_0_n2560_k640_j64_j32_j16_frag_table` |
| 16 | `(327680,2560,640)` | 327680 | 497 | 25.39 | 1.321x | `grouped_fwd_serial_q2_0_n2560_k640_j64_j32_j16_frag_table` |

Measured against the prepared AITER Triton BF16 grouped matmul baseline (`baseline` in `bench.benchmark`) over `qwen3.8-learned` route banks (`10` route vectors rotated per sample). `grouped_fwd_serial_q2_0_n2560_k640_j64_j32_j16_frag_table` uses `211 VGPR / 70 SGPR / 0 B scratch / 21,504 B dynamic LDS` (zero spills).

## Optimization log

### Tile height

The prior's padding inflation is the whole cost structure of this family: at B1 the groups are so small that most of a tile is empty rows. Pairing each tile height against `J = 128` on the same bank, both orders, six repeats per block:

| Batch | J=128 | J=64 | J=32 | trade |
| ---: | ---: | ---: | ---: | --- |
| 1 | 6.59 TF | 11.93 TF | 11.23 TF | `1.81x` |
| 4 | 11.30 TF | 18.85 TF | 14.10 TF | `1.67x` |
| 16 | 15.20 TF | 23.64 TF | 15.00 TF | `1.56x` |

`J = 32` doubles weight traffic per output row and overshoots at every batch. `J = 64` is the optimum of the three.

### Mixed J32 and J16 tails

Routing groups whose remainder is `<= 32` rows to a `J=32` tile and `<= 16` rows to a `J=16` tile cuts padded work at B1 from `1.82x` down to `1.29x` of real rows:
- `J32` tail (fragment path): `+3.9% / +4.1%` at B1, `+2.7% / +0.8%` at B4, `-0.75% / -0.73%` at B16.
- `J16` tail below `J32`: `+14.5% / +14.3%` at B1, `+4.9% / +4.7%` at B4, `+0.9% / +1.0%` at B16.

### Fragment-order activation reads

Keeping only the 16-byte per-token metadata header in LDS and reading Q8_1 payload fragments directly from the padded activation workspace reduced dynamic LDS from `28,928 B` to `20,480 B` (lifting occupancy from 4 to 6 workgroups/WGP) and gained `+10.0-10.7%` at B1, `+9.7-10.9%` at B4, and `+4.1-4.9%` at B16.

### Spill elimination, fused tail loop, and level table (2500 MHz)

The earlier `_frag` kernel (without `table_decode`) spilled `116-144 B` of scratch at `256 VGPR` (`5 waves/SIMD`, below the `6 waves/SIMD` LDS cap) because `grouped_mmq_row_tile` emitted `mmq_load_window` twice per inlined tile (`J64 full`, `J64 tail`, `J32 tail`, `J16 tail`) and `mmq_load_window` previously ignored `table_decode` for `Q2_0`.

Three fixes in `csrc/mmq/forward.cuh` and `csrc/mmq/load_tiles.cuh`:
- Replacing `__syncthreads()` with local-only `lds_barrier()` (zero `buffer_gl0_inv`) and 32-bit SWAR `sub_u8x4_bias` improved B1 from `15.66` to `17.71` TF (`3.790 ms`, still spilling `144 B`).
- Fusing the `K_TAIL_VALUES = 128` stage into the single `kb` loop in `grouped_mmq_row_tile` (halving inlined `mmq_load_window` copies from 8 to 4) eliminated all `144 B` of scratch spill (`256 -> 226 VGPR`, `7,112 -> 4,554` instructions), gaining `+5.7% / +3.4% / +1.4%` at B1/B4/B16 (`18.73 / 23.25 / 24.99` TF).
- Enabling the fixed `256`-entry LDS level table (`table_decode = true`, `21,504 B` dynamic LDS, still 6 workgroups/WGP) further dropped VGPRs to `211` (`4,028` instructions, `0 B` scratch) and beat the non-table 0-spill body at every batch size (`+6.4% / +5.9% / +4.1%` over the spilling body. `18.64 / 23.73 / 25.39` TF in official `bench.benchmark`, `+19.0% / +13.9% / +9.3%` over the prior 2500 MHz table).

### Closed and deferred mechanisms

- Activation prefetch (`prefetch_activation`): inert for `K = 640` (uses the tail-window loop, not the 2-block prefetch path).
- Row-task ownership: cannot merge different experts in one tile, so padding reduction must come from mixed `J32`/`J16` tails rather than task banks. Load imbalance on very large groups at B16 remains open.
