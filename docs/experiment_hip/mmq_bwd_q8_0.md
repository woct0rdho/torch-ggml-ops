# HIP MMQ Backward Q8_0 Experiment

## Scope

This record covers gfx1151 HIP packed-MMQ input-gradient kernels for DeepSeek Q8_0 weights.

The record covers seven ordinary projection families and the LM-head chunk shapes. One of the seven is the Qwen4-Exp checkpoint `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0` shared-expert down projection. Its row counts are tokens of a sequence length 2048 batch, and the training path calls the smallest of them. The 48 layers mix recipes - the same projection family is a different quant type in different layers - so every type that appears needs a body, or those layers fall back to a dequantizing multiply.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final Results

The `Kernel` column names the deployed body for each exact key. The language-model-head chunks run the split-contraction bodies described below. The other families run the pipelined or exact-dimension dense-backward bodies.

| Family | `(M,N,K)` | HIP TFLOPS | HIP/torch.mm | Kernel |
| --- | ---: | ---: | ---: | --- |
| Q-A | `(2048,1024,4096)` | 32.212 | 1.549x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Q-A | `(8192,1024,4096)` | 28.964 | 1.272x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` |
| Q-A | `(32768,1024,4096)` | 31.124 | 2.455x | `dense_bwd_q8_0_pipea_nt64_ki64_mw4_sw16_prefetch` |
| Q-B | `(2048,32768,1024)` | 17.100 | 0.852x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8_gm2` |
| Q-B | `(8192,32768,1024)` | 21.688 | 1.076x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` |
| Q-B | `(32768,32768,1024)` | 22.506 | 1.042x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` |
| KV | `(2048,512,4096)` | 30.095 | 1.572x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| KV | `(8192,512,4096)` | 30.798 | 1.368x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| KV | `(32768,512,4096)` | 33.147 | 1.443x | `dense_bwd_q8_0_pipea_nt64_ki64_mw4_sw16_prefetch` |
| Output B | `(2048,4096,8192)` | 30.289 | 1.379x | `dense_bwd_q8_0_pipea_nt64_ki64_mw4_sw16_prefetch` |
| Output B | `(8192,4096,8192)` | 30.700 | 1.335x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` |
| Output B | `(32768,4096,8192)` | 26.700 | 1.142x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_sw16` |
| Shared gate/up | `(2048,2048,4096)` | 31.905 | 1.504x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` |
| Shared gate/up | `(8192,2048,4096)` | 28.699 | 1.252x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` |
| Shared gate/up | `(32768,2048,4096)` | 27.678 | 1.194x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_sw16` |
| Shared down | `(2048,4096,2048)` | 29.094 | 1.966x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` |
| Shared down | `(8192,4096,2048)` | 27.890 | 1.762x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_sw16_prefetch` |
| Shared down | `(32768,4096,2048)` | 29.350 | 1.832x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` |
| Shared down Qwen4-Exp | `(2048,2560,640)` | 23.159 | 1.649x | `dense_bwd_q8_0_exact_n2560k640_g2_group_m2_padding8` |
| Shared down Qwen4-Exp | `(8192,2560,640)` | 25.698 | 1.769x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Shared down Qwen4-Exp | `(32768,2560,640)` | 29.564 | 1.890x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Qwen4-35B-A3B gate/up | `(2048,512,2048)` | 25.727 | 1.286x | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` |
| Qwen4-35B-A3B gate/up | `(8192,512,2048)` | 29.125 | 1.320x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Qwen4-35B-A3B gate/up | `(32768,512,2048)` | 30.916 | 1.358x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Qwen4-35B-A3B down | `(2048,2048,512)` | 16.630 | 1.514x | `dense_bwd_q8_0_pipea_nt128_ki32_mw2_pad8` |
| Qwen4-35B-A3B down | `(8192,2048,512)` | 15.498 | 1.180x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Qwen4-35B-A3B down | `(32768,2048,512)` | 18.012 | 1.255x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Qwen4-35B-A3B hc-up | `(2048,8192,256)` | 11.765 | 1.123x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Qwen4-35B-A3B hc-up | `(8192,8192,256)` | 9.000 | 0.814x | `dense_bwd_q8_0_pipea_nt128_ki32_mw1_pad8` |
| Qwen4-35B-A3B hc-up | `(32768,8192,256)` | 12.818 | 1.100x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Qwen4-35B-A3B hc-down | `(2048,256,8192)` | 28.616 | 1.483x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Qwen4-35B-A3B hc-down | `(8192,256,8192)` | 28.583 | 1.102x | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` |
| Qwen4-35B-A3B hc-down | `(32768,256,8192)` | 30.277 | 1.131x | `dense_bwd_q8_0_pipea_nt64_ki64_mw4_sw16_prefetch` |
| LM head | `(32,129280,4096)` | 8.112 | 1.156x | `dense_bwd_q8_0_exact_lm_head_splitk_m32_s4_full_aw2` |
| LM head | `(64,129280,4096)` | 17.068 | 1.212x | `dense_bwd_q8_0_exact_lm_head_splitk_m64_s4` |
| LM head | `(128,129280,4096)` | 21.601 | 1.316x | `dense_bwd_q8_0_exact_lm_head_splitk_m128_s16` |
| LM head | `(256,129280,4096)` | 32.588 | 1.838x | `dense_bwd_q8_0_exact_lm_head_splitk_m256_s16` |
| LM head | `(512,129280,4096)` | 25.305 | 1.653x | `dense_bwd_q8_0_exact_lm_head_splitk_m512_s32` |

All five language-model-head chunks run the split-contraction body, with the slice count fitted per chunk. Every row comes from one official run against the same BF16 `torch.mm` baseline.

The table is the HIP kernel record, and the `Kernel` column names the HIP body each key deploys. In the public API twenty-three of these thirty-eight keys resolve to a GGTensile instance, because GGTensile is preferred wherever its catalog carries the key. The other fifteen are served by the HIP bodies in the table, which is what those bodies are deployed for. For the twenty-three, the HIP body stays the measured comparison point, and the deployed comparison between the two is deferred to a separate campaign.

### Split-contraction deployment

The LM-head chunks launch a small number of workgroups against a contraction of 129,280, so the machine is starved at the narrow chunk and the ordinary tile cannot grow without giving up resident workgroups. The deployed mechanism splits the contraction: the same tile, decode and matrix work run over one contiguous slice per workgroup (`grid.z` is the slice index), each slice writes an FP32 partial tile, and a second kernel sums the slices in ascending order and rounds once to BF16. The slice width is a per-chunk constant rounded up to the 32-wide contraction step, so no slice can overlap its neighbour, and the partial workspace is sized `[slices][rows][in_features]` in FP32.

Both kernels run inside the timed region, and the slice bodies carry the same exact dimensions as the single-pass bodies, which is what makes them competitive: with runtime contraction and result widths the same tile reached only `0.43-0.59x` of the single-pass body at one slice. With exact dimensions one slice matches or beats the single-pass body (`0.977-1.010x`) and the slices then pay for themselves on the starved chunks: `1.258x` at M64 with four, `1.894x` at M128 and `2.184x` at M256 with sixteen, and `1.598x` at M512 with thirty-two, against the BF16 `torch.mm` baseline, all measured under the official protocol in one run. The Q8_0 numbers above are that run.

The M32 chunk needs one more change on top of the slice body. Its deployed bounded tile runs `active_waves = 4` over a 32-row chunk, so only two waves hold rows, and the full grid is 128 workgroups at two slices. Under repeated launches the unguarded full-tile form with four slices is `34.4%` faster than that body - `3.914` against `5.97 ms`, `8.66` against `5.67 TFLOPS`, `95%` interval `-34.5%..-34.3%` over forty samples per body - and it is the one head chunk that beats the BF16 baseline (`1.174x`) rather than trailing it.

The guard is not the cause on its own: the full-tile form with two slices and the same 128-workgroup grid measured `5.05 ms`, and four and eight slices hold the same time, so the difference follows the grid size. Single-launch samples of the bounded body range from `3.91` to `5.95 ms` across runs while the full-tile body held `3.91-3.93` in every run, which is why the earlier single-shot screens of this chunk could not separate the two. The M32 key therefore deploys the unguarded tile with two active waves, which makes its row block exactly the chunk, and four slices, which doubles the grid to 256 workgroups.

### Retune at the pinned clock

The twenty-one ordinary keys and the five head chunks were re-measured at the pin against every Q8_0 body the catalog carries, including four bodies built for this pass (a 32-deep contraction stage, a 16-deep one, a 32-column workgroup and the non-pipelined 128-column `_g2` geometry). Eleven keys changed body:

| key | from | to | gap | 95 % CI |
| --- | --- | --- | ---: | --- |
| `(32768,32768,1024)` | `exact_n32768k1024_g2_group_m1_padding8` | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` | `-13.57 %` | `[-13.96, -13.17]` |
| `(8192,32768,1024)` | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` | `-6.59 %` | `[-7.50, -5.66]` |
| `(8192,4096,8192)` | `dense_bwd_q8_0_pipea_nt64_ki64_mw4_sw16_prefetch` | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` | `-5.94 %` | `[-6.64, -5.23]` |
| `(2048,2048,4096)` | `dense_bwd_q8_0_pipea_nt64_ki64_mw4_sw16_prefetch` | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` | `-5.40 %` | `[-6.00, -4.79]` |
| `(32768,4096,2048)` | `pipea_nt64_ki64_mw2_sw16` | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` | `-4.23 %` | `[-4.50, -3.97]` |
| `(2048,4096,2048)` | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` | `-3.86 %` | `[-4.47, -3.25]` |
| `(8192,1024,4096)` | `dense_bwd_q8_0_pipea_nt64_ki64_mw4_sw16_prefetch` | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` | `-2.84 %` | `[-3.40, -2.28]` |
| `(2048,32768,1024)` | `exact_n32768k1024_g2_group_m1_padding8` | `dense_bwd_q8_0_g2_nt128_ki32_mw2_pad8` | `-1.70 %` | `[-3.30, -0.07]` |
| `(8192,512,4096)` | `dense_bwd_q8_0_pipea_nt64_ki64_mw4_sw16_prefetch` | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` | `-1.49 %` | `[-1.96, -1.03]` |
| `(32768,2560,640)` | `pipea_nt64_ki64_mw2_sw16` | `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` | `-1.39 %` | `[-2.22, -0.55]` |
| `(8192,2048,4096)` | `pipea_nt64_ki64_mw2_sw16` | `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` | `-0.98 %` | `[-1.24, -0.71]` |

The dominant finding is the 32-deep contraction stage. It was never built on this type, whose pipelined bodies all ran a 64-value stage, and it takes eight of the eleven retunes - the query B rows at `M=8192` and `M=32768`, the output B row at `M=8192`, the shared-down rows at `M=2048` and `M=32768`, the two shared gate/up rows below `M=32768`, and the query A row at `M=8192`. The effect scales with the contraction: `-13.6 %` at `k=32768` where a 32-deep stage halves the stage count from 1024 to 512 and halves the decoded tile to 10 KiB, `-5.9 %` at `k=8192`, `-5.4 %` at `k=4096`, and `-0.98 %` at `k=4096` on the already-deep row count. Every retune reproduces in a second run of the same protocol.

Two found side effects are worth recording. The 16-deep stage is rejected outright: it loses `24-82 %` everywhere it was tried, including on the deepest contractions, because the stage then carries only two decoded rows per wave and the decode itself becomes the pipeline's bottleneck. And `(2048,4096,8192)` looked like a `-1.88 %` win for the swizzle body in the first pass but did not reproduce - the deployed `mw4_sw16_prefetch` body is level with it in the second - so that key keeps its body. `(512,129280,4096)` is the one head chunk whose split body was challenged: the single-pass bodies come within `0.7-1.7 %` (inside their intervals) rather than the `5 %` the first pass suggested, so the chunk keeps its 32-slice body.

### Pipelined 128-column tile on the k=512 keys

The shallow-contraction rows are the weakest family in this matrix (`14.9-18.7` TFLOPS against `25-35` on every `k>=2048` shape, in all four types). This type's smallest row was on the non-pipelined 128-column `_g2` body, which had won before the pipelined tile was extended to that width. The pipelined 128-column, 32-deep twin did not exist for Q8_0 and was built for this pass:

| key | from | to | gap | 95 % CI |
| --- | --- | --- | ---: | --- |
| `(2048,2048,512)` | `g2_nt128_ki32_mw2_pad8` | `pipea_nt128_ki32_mw2_pad8` | `-9.98 %` | `[-10.75, -9.21]` |

The row now reads `16.63` TFLOPS (`1.514x` against BF16, was `1.351x`). At `M=8192` and `M=32768` the same body is screened out, so only the smallest row count takes it: the wide tile halves the activation re-reads, and the pipelined stage order is what stops that from costing the decode amortisation the `_g2` form still needs at the larger row counts. The same body takes the Q5_K row on this shape (`-9.21 %`), while Q4_K screens it out - the superblock decode pays twice when the tile widens, where the byte-aligned types do not.

### The hyper-connection dip, profiled

The `(m,8192,256)` family reads `11.77/8.30/12.82` TFLOPS at `M=2048/8192/32768`, and the profiled runs show why: the `M=8192` row is the only one whose L2 hit rate drops (`55.6 %` against `61.6 %` and `62.8 %`), and it runs `36 %` longer per row block than either neighbour. The same dip, with the same shape and the same L2 signature, appears in the Q4_K record on an unrelated body, so it is a property of the shape - a 256-wide result forces four passes over each row block's gradient slab, and at `M=8192` the grid is large enough that dozens of slabs are live at once. The two knobs that could bound that count are measured and lose on this type as well, but a 128-column tile at one row tile per wave takes `4.7 %` off the dip row (`[-7.73, -1.63]`), so part of what the dip costs is recoverable tile shape rather than pure capacity.

### Wider output tiles, and the launch-order swizzle

The Q-B row at `M=2048` and the hc-up row at `M=8192` are the two rows under parity in this matrix, and both are narrow results over a deep contraction, so both re-read the gradient slab once per output tile. At `(2048,32768,1024)` the slab is `128 MB` and the 64-column tile makes sixteen passes over it, `2.05 GB` of DRAM traffic in `8.4 ms` - the row sits at the memory ceiling, not at a kernel defect. Two ways to cut the passes were built and measured.

The first is a wider tile. `nt256` bodies (sixteen output tiles, one row tile) halve to a quarter the passes, and they are `122 %` slower (`18.6` against `8.4 ms`), because the accumulator budget is fixed at sixteen `v8i32` registers: widening the output tile forces one row tile per wave, which halves the B-fragment reuse and doubles the decode per multiply. The `ki64` form of the same body needs `72 KB` of LDS and does not compile, and the `ki32` form lands at `251 VGPR` and `40 KB`. The width axis is closed by the register file, not by measurement noise.

The second is a launch-order swizzle, which needs no new kernel: `group_m` already exists and reorders the grid so that a supertile of row blocks walks every output tile before moving on, which keeps one slab in L2 across those tiles. It wins exactly where the slab is larger than L2 and the row count is small enough for the supertile to fit:

| key | `group_m=2` vs deployed | 95 % CI |
| --- | ---: | --- |
| Q-B `(2048,32768,1024)` | `-7.00 %` | `[-10.21, -3.67]` |
| Q-B `(8192,32768,1024)` | `+2.76 %` | `[+1.90, +3.63]` |
| hc-up `(2048,8192,256)` | `+2.04 %` | `[+0.77, +3.33]` |
| hc-up `(8192,8192,256)` | `+4.47 %` | `[+0.96, +8.11]` |
| hc-up `(32768,8192,256)` | `+8.75 %` | `[+5.30, +12.31]` |

The Q4_K record carries the same sweep on its own hc-up bodies (`+3.3` to `+4.5 %`, all three row counts), so the swizzle's verdict does not depend on the type.

`group_m=4` and `8` lose everywhere they were run, including on Q-B, so the supertile that pays is the smallest one. Only the `M=2048` Q-B row takes the swizzle. The 64-deep-stage `_gm2` and `_gm4` forms land `1.5-2.8 %` behind the 32-deep one there and are kept as evidence rather than deployed. The Q8_0 `hc-up` dip row instead takes the 128-column one-row-tile body from the shutdown of the width axis (`-4.73 %`, `[-7.73, -1.63]`), which is the one place where a wider tile at one row tile wins.

## Kernel implementation

The initial generic body used 64x64/reduction-16 ownership, 92 VGPRs, 17 SGPRs, and 2 KiB LDS. The ordinary bodies use exact Q8_0 shapes with a four-wave 128x128/K32 geometry, width-16 decode, and row-dependent LDS padding. M1/M2 traversal is measured per shape and row count.

The catalog carries the bodies these keys deploy: the pipelined `nt64` tile in four layouts (64-deep padding, 32-deep padding, 64-deep swizzle, and the four-row-tile 64-deep swizzle with the packed prefetch), the non-pipelined 128-column `_g2` geometry at `n_tiles=8`/`k_iteration=32` in both a generic and two exact forms, and the five split-contraction head bodies. The retune moved eleven ordinary keys, eight of them onto the 32-deep stage: it is the same tile and decode with half the contraction stage, so its decoded shared tile is 10 KiB instead of 18 and it runs twice as many stages. The retired `exact_n{N}k{K}` generation spelled the reduction length as `k`. The surviving variants spell the contraction stage `ki`. The plain `_g1` and `_g3` generations and the traversal twins the two campaigns screened are recorded in this log rather than built.

The LM head uses active-two-wave M32, G0 M64, G1 M128, and G3 M256/M512 bodies. M512 launches two exact M256-style tiles. The single-pass campaign timed the built chunk bodies per `M` and selected `_bounded` at M32, `_full` at M64, `_g1` at M128, and `_g3` at M256/M512. The split-contraction campaign then replaced every chunk's single-pass body with an exact slice body whose slice count is fitted per chunk. `_g2` lost at M128/M256/M512, `_full` lost at M128 and above, `_bounded` lost at M64 and above, `_m32_active2` tied with the deployed `_bounded` body inside `0.2%` at M32, and `_g3` faults at M128, which `_g1` covers.

The ordinary G2 body is `192 VGPR / 14 SGPR / 8 KiB LDS`, and `padding8` adds 2 KiB of LDS to it. The deployed pipelined bodies use `208 VGPR / 22 SGPR` at 16 KiB (128-row) and `216 VGPR / 22 SGPR` at 16 KiB (256-row), both spill-free. The isolated LM bodies use 91-194 VGPR and 2-4 KiB LDS.

Measured from the hash-named code objects, the Q8_0 backward bodies split as follows, all spill-free:

| Body | VGPR | SGPR | LDS |
| --- | ---: | ---: | ---: |
| `dense_bwd_q8_0_pipea_nt64_ki64_mw2_pad8` | 164 | 20 | 18 KiB |
| `dense_bwd_q8_0_pipea_nt64_ki32_mw2_pad8` | 154 | 19 | 10 KiB |
| `pipea_nt64_ki16_mw2_pad8` | 112 | 19 | 6 KiB |
| `pipea_nt32_ki64_mw2_pad8` | 108 | 20 | 9 KiB |
| `dense_bwd_q8_0_g2_nt128_ki32_mw2_pad8` | 176 | 18 | 10 KiB |
| `pipea_nt64_ki64_mw2_sw16` | 148 | 20 | 16 KiB |
| `pipea_nt64_ki64_mw2_sw16_prefetch` | 144 | 19 | 16 KiB |
| `dense_bwd_q8_0_pipea_nt64_ki64_mw4_sw16_prefetch` | 203 | 19 | 16 KiB |
| `exact_n2560k640_g2_group_m2_padding8` | 192 | 14 | 10 KiB |
| `exact_n32768k1024_g2_group_m1_padding8` | 192 | 14 | 10 KiB |

The 32-deep stage is the only one of the four bodies built for this pass that deploys. The 16-deep stage is the cheapest of the family at 6 KiB and 112 VGPR and still loses, which is the useful negative result: on this type the stage width is not an occupancy lever, it is a pipeline-depth lever, and half of 64 is the point where the fill and drain stop mattering without starving the decode.

### Pipelined tile

The pipelined stage order was screened on five of the seven ordinary families at `M=2048` and `32768` with the eight-column, `ki32` tile. It wins on the query A rows (`1.17x` at `M=2048`, level at `32768`), which are the deepest grid-starved points, and loses or collapses elsewhere: the swizzle-flavoured twins are `1.03-1.21x` behind on the query B, output B and shared down rows, the padded twin is `1.06x` behind on the shared down rows, and two configurations degenerate at `M=32768` (`10.1-10.8` against `19.6-22.8 TFLOPS`), the same pathology the non-pipelined padded body shows on that family.

### The four-column pipelined tile

The eight-column tile that screen used is not the shape the later records deploy. The four-column, 64-value-stage twin with a 128-row rotation - the geometry Q2_0, Q4_0 and Q5_0 deploy, and which this type never built - takes sixteen of the twenty-one ordinary keys, `12-35%` ahead of the exact `_g2` bodies: `35%` on the output B row at `M=8192`, `33%` on the shared-expert down row at `M=8192`, `18-24%` on the shared-expert gate/up and query A rows, and `18-21%` on the query key/value rows.

The query B rows keep their `group_m1_padding8` body, where the same tile is `1.2-1.4x` behind because its `32768`-wide result already fills the grid, and the 640-wide shared-expert down row keeps its `_g2_group_m2_padding8` body at `M=2048`, where the 256-row rotation starves a 640-wide result. The output B and shared-expert gate/up rows take the 256-row rotation at some row counts.

### Swizzle chunk on the pipelined tile

The pipelined tile's decoded-weights swizzle was 16 values per chunk on every type, a setting inherited from the first-generation tiles rather than swept on this body. The chunk is now screened on the six pipelined families at all three row counts, and it is not a general lever: chunk 32 loses `7-38%` everywhere, chunk 4 is inside noise, and chunk 8 is inside noise on most keys with `2-7%` losses on the larger row counts of the output-shaped families. It wins where the resident grid is thinnest, `M=2048` on the query and shared-expert down rows, by `5-7%`. Those keys deploy the chunk-8 twin and the rest keep chunk 16.

## Closed dtype and distribution avenues

The compute dtype is never the lever on this hardware. A pure WMMA probe measured `v_wmma_f32_16x16x16_bf16` at `54.93` TFLOPS, `v_wmma_i32_16x16x16_iu8` at `54.25` and both f16 forms at `54.5-54.9`, so int8, bf16 and f16 all run at the same rate, and the f16-accumulate form occupies the same eight registers as the f32 form, so it buys no occupancy either. There is no dtype swap that improves throughput by itself.

For the same reason an int8 backward path for the q8_0-class quants is not queued: it would add activation quantization and an epilogue to a body that is already decode and barrier limited, so it needs a profile that shows the bf16 decode dominating before it is worth building.

Stream-K-style work distribution was screened over all one hundred deployed dense keys. Eleven of them have a starved grid, and every one of those has a contraction of at least `2,048` rows, i.e. at least `64` slices, so split-contraction already reaches thousands of blocks and the slice sweep saturates before the contraction bound. Stream-K's extra freedom is granularity below the k stage and smoothing of the tail wave, which can only pay where the contraction is short enough to bound the slice count, so the mechanism stays screened out until a key appears with a short contraction and a starved grid.

## Optimization log

### Baseline and exact shape specialization

The generic baseline was resource-light but ownership-limited:

| Batch | Historical packed/BF16 weighted ms | Throughput ratio |
| ---: | ---: | ---: |
| 1 | `3266.8/767.4` | `0.235x` |
| 4 | `16920.7/3075.7` | `0.182x` |
| 16 | `72146.2/12140.1` | `0.168x` |

The first exact Q8_0 wrappers removed runtime shape, bounds, and address state. Exact specialization improved all 18 ordinary points by `11.32-246.14%`, with a `60.58%` geometric gain. The full ordinary wrappers remained resource-clean.

The generic body used `92 VGPR / 17 SGPR / 2 KiB LDS`. The geometry screen compared G0 `64x64/K16` at 92 VGPR, G1 `128x64/K32` at 118, G2 `128x128/K32` at 192, and G3 `256x64/K32` at 194. G2 won all six ordinary shape families. The first exact-shape bracket improved the full ordinary matrix by `77.49%` geometrically and by `86.99%/96.51%/99.95%` at B1/B4/B16 weighted latency.

### Ordinary geometry and padding

G2 128x128/K32 beat G0 64x64/K16, G1 128x64/K32, and G3 256x64/K32 across the six ordinary families. Unpadded G2 reported a repeated `79.17%` LDS-conflict metric. Padding8 lowered Q-A B1 conflict from `79.17%` to `58.33%`, derived LDS latency from about 585 to 245 cycles, and ALU stall from LDS from `24.19%` to `15.26%`.

Padding was retained only where exact row cost justified it. Q-B and output-B required separate traversal and padding decisions. Global J64 lost full ordinary tiles by `3.75-8.85%` depending on K and family.

### LM chunk geometries

The isolated backward medians for Q8_0 LM chunks were `8.297/7.459/7.569/10.386/23.206 ms` at M32/M64/M128/M256/M512. M32 keeps all waves for decode and barriers but limits cotangent loads, WMMA, and stores to two waves. M128 improved `19.48%`. M256/M512 improved `51.85%/60.64%` over the preceding kernels.

### Traversal on the pipelined tile

The grouped-M screen was re-run on the pipelined projection bodies of the Q4_0, IQ4_XS, Q6_K, Q2_0 and Q3_K records. For every result wider than 640 columns the result repeats the pre-pipeline finding: the M-fastest order is `2.1-9.7x` behind the deployed order at `M=32768` and `1.4-2.5x` behind at `M=2048`, while a two-block M group stays within `1.24x` and usually within `3%`. The one exception is the 640-column shared-expert down family at `M=2048`, whose grid is 160 workgroups: there the M-fastest order is `1.19-1.35x` ahead under repeated launches, which is also why a slice body, which forces that order, looked competitive on the same row. Those keys are handled per type in the Q4_0, Q5_0 and IQ4_NL records.

### Traversal and closed kernels

Changing only grouped-M traversal reduced Q-B B4/B16 by `38.77%/40.16%` and output-B B4/B16 by `42.03%/42.21%`. The later complete traversal correction reduced weighted packed latency by `4.51%/18.85%/26.41%` at B1/B4/B16. Normalized disassembly was `98.16-98.83%` opcode-identical, so locality and mapping, not a new decoder, supplied the improvement.

The DB8 screen retained M2 for Q-A, KV, shared gate/up, and shared down at the longer row counts, and M1 only for Q-B B1. Representative all-M-to-M2 times were Q-A B16 `32.386 -> 13.184 ms`, KV B16 `23.194 -> 5.253 ms`, shared gate B16 `54.401 -> 27.955 ms`, and shared down B16 `49.452 -> 27.961 ms`. Q-B B1 used the `7.241/6.923/7.509 ms` M2/M1/M2 bracket. L2 hit rate rose by `30.6-47.4` percentage points, while occupancy changed only modestly. `MemUnitBusy` was unavailable because rocprofv3 rejected its non-windowable `TA_TA_BUSY` dependency.

K-loop unrolling, width32 decode, stride77 padding, GSU, persistent workgroups, and direct-to-LDS/direct-to-VGPR rewrites are closed for the current packed representation. Activation-half double buffering and decoded-weight caching were closed for the single-tile body and are what the pipelined tile below deploys instead. Split-K and Stream-K are closed on the ordinary keys and deployed on the head chunks. The current split-contraction slice body is exact-dimension by construction, so the `_full` twist on the ordinary keys is closed only in its runtime-dimension form.

Width32 decode is closed structurally rather than by measurement: the staged decode reads one sixteen-value group per pass, so a width-32 kernel leaves the upper half of every group uninitialized in the shared tile, and the body now rejects the width at compile time. The `__launch_bounds__` minimum-wave hint is closed by measurement: on six dense bodies it leaves every VGPR, SGPR and spill count unchanged, compiles three of them to identical code, and ties or loses on every measured point (the Q2_0 record carries the sweep).

### Qwen4-Exp shared-expert down

The seventh ordinary family is the Qwen4-Exp shared-expert down projection, `(M,2560,640)`: the result is only `640` wide, so a G2 workgroup covers a fifth of it and the whole grid is `64 x 5` workgroups at `M=8192`. The family's eight candidate bodies were timed on all three row counts. The `_g2_group_m2_padding8` body wins every point, by `1.18-1.33x` over the unpadded `_g2` bodies, `1.25-3.61x` over `_g1`, `1.49-5.60x` over `_g3`, and `2.10-3.49x` over the pre-G plain wrapper. The padding carries the win at `M=2048` and the grouped-M traversal carries it at the larger row counts. The body is the family's standing choice for a narrow result and deploys on all three keys.

### Swizzle against padding

Seven swizzle-only twins of the padded G2 bodies were built (`_g2_*_sw8`/`_sw16`, 8 KiB rather than 10 KiB) and screened on the DeepSeek families at `M=2048` and `32768`. Padding wins on six of the seven: the swizzle twins are `1.05-1.18x` slower on the query A, query B, KV, output B and shared gate/up shapes, and `1.15-1.36x` slower at `sw16`.

The exception is the shared down projection, whose result is `(M,2048)`: there `sw8` is `1.20x` ahead at `M=2048`, level at `M=8192` and `1.11x` ahead at `M=32768`, and the padded body collapses at the larger row counts (`10.8` against `19.6-22.8 TFLOPS`), which is why those three keys were never deployed with padding above `M=2048`. Those three keys later moved to the pipelined four-column tile, which is faster still on every row count. Everything else keeps padding. Evidence: `~/tmp/torch-ggml-ops/qwen4_fwd/bwd_swz_q80.txt`, `bwd_final_decisions.txt` and `bwd_deploy_confirm.txt`.

### Pipelined split-contraction head

The head chunks were retried with the pipelined slice body. The first attempt returned results 2.9x too large, which was two bugs in the new decode: the Q8_0 payload word was read as unsigned bytes, so every negative quant shifted by `+256`, and a slice whose last stage is shorter than the stage width needed the shipped body's zero-fill guard (the head's `129,280`-value contraction with sixteen or thirty-two slices does not divide by the 32-value step). With both fixed the body is correct on all four chunks, and it is not faster: `0.81x`/`0.87x` behind the deployed slice bodies at `M=64`/`128` and level at `M=256`/`512` (`1.01x`). The deployed bodies therefore stay, and the finding is that this type's slices are already deep in stage terms (about 250 stages each), so a stage pipeline has nothing left to overlap.

### Split-contraction measurement

The split-K closure above was a contract deferral, not a measurement. Retested with a dedicated split-contraction body: the deployed tile, decode and matrix work are unchanged, each workgroup takes one contiguous slice of the contraction, writes an FP32 partial tile, and a second kernel sums the slices in ascending order and rounds once to BF16. Both sides consume the same prepared gradient and the same packed weights, and the partial write plus the reduction are inside the timed region.

The first form used runtime contraction and result widths, so its loop bounds and the gradient row stride were runtime values. It lost everywhere (`0.43-0.59x` at one slice). Folding the exact dimensions into the body the way the deployed twins do restores parity at one slice (`0.977-1.010x`), and the split then pays where the ordinary grid is starved: `1.916x` at the M64 chunk (four slices), `1.275x` at M128, `1.202x` at M256 and `1.058x` at M512, with the best slice count between sixteen and thirty-two. The mechanism therefore needs per-shape, per-slice-count exact instantiations. The slice count is a per-key choice. Evidence and the experimental body live under `~/tmp/torch-ggml-ops/retune_dense_bwd/`.

### Padding on the pipelined tile

The pipelined tile's layout was chosen when the tile was first built - sixteen-value swizzle chunks, no padding - and the chunk was later swept on this body without revisiting padding. The layout is now screened over every deployed dense-backward key: the padding twin of each deployed body (eight values of row padding, no swizzle) is timed against it at the key's own row counts, four repeats per block, and every screen winner is then re-timed at eight repeats over two blocks in both measurement orders, so a key moves only when the padding body wins in both directions.

Padding is not a general replacement for the swizzle. It wins where the resident grid is thin and the result is narrow - the `M=2048` rows and the 512- and 640-wide results - and loses on the wide results at the largest row counts, where the decoded tile's shared-memory traffic is high enough that the swizzle's bank pattern still pays. The split is per key rather than per type: on this type three `M=2048` rows move: the shared-expert down row (`9.8%`), the query A row (`3.4%`) and the key/value row (`1.6%`). The DeepSeek wide rows at the larger counts and the language-model head chunks keep the swizzle. The query B rows and the wide attention rows were already on the padded `_g2` bodies.

A second layout round then screened three further combinations on every officially measured body - sixteen-value padding, four-value padding, and eight-value padding with an eight-value swizzle chunk - at the deployed row counts. Nothing survives the confirmation: each candidate measures within `1-3%` of the deployed tile in one measurement order and loses in the other, so all three are rejected and none is built. The layout neighborhood is closed at the combinations the deployment uses.

### Reassignment of the sub-parity rows

The tables' slowest rows were then revisited as a group. For every key whose ratio to BF16 sat at or below parity, each catalog body of the same type whose exact dimensions and tile geometry can express the shape was timed against the deployed body, four repeats per block, and every winner was re-timed at eight repeats over two blocks in both measurement orders. The pattern the screen found is systematic rather than specific: these families still ran first-generation tiles that the pipelined rollout never revisited for those particular shapes, so the fix is reassignment rather than a new mechanism.

On this type the Qwen4-Exp shared-expert down row at `M=8192` was the type's one cross-type outlier (`25.0` TFLOPS against a `29.4` median over the five types that carry the `(2560,640)` shape) and it moves to the pipelined padding tile, `13.3%` ahead in both measurement orders (`28.8` TFLOPS, `1.768x`). The `M=2048` and `M=32768` rows of that family stay where they are, at and above the cross-type median.

The query B rows are the rows in the matrix that lose to BF16. Their 32768-wide contraction and 1024-wide result run the exact `_g2_group_m1_padding8` tile, and at `M=8192` the pipelined four-column padding tile is `3.4%` ahead (`19.8` against `19.2` TFLOPS), while `M=2048` and `M=32768` keep the `_g2` tile, where the pipelined twin is `1.15-1.69x` behind. The family therefore stays below BF16 (`0.891x` at `M=8192`), and the reason is structural: the same activation slab is read once per 128-column result block with a 512-stage contraction, so the body is bandwidth-bound at a ratio the surrounding shapes do not share.

The traversal knob was also swept on this type's starved `M=2048` keys as twins of both the deployed and the pipelined bodies. `group_m = 0` does not win on them (`1.14x` behind at `M=2048` and `1.8-4.4x` behind at the larger row counts), so no key here moves to it.

### The Qwen4-35B-A3B families

The twelve Qwen4-35B-A3B records are four new shapes: `(512,2048)` is a 512-wide result over a 2048 contraction, `(2048,512)` is a 2048-wide result over a 512 contraction, `(8192,256)` is the narrowest result in the matrix, and `(256,8192)` is the narrowest result over the longest contraction. They are in the results table with the DeepSeek and Qwen4-Exp families.

They land on three bodies because they stress three different things. The 512-wide family takes the 64-column pipelined tile in the 32-deep stage at its smallest row count and in the 64-deep padding form above it. The 2048-wide `down_proj` family is a four-stage contraction over a grid that is already full (32 whole tiles at `M=2048`), so its smallest row count takes the 128-column pipelined 32-deep body - `11.2-11.8 %` ahead of the 64-column 32-deep tile there and screened out from `M=8192` on. The hyper-connection `down` key at `M=32768` is the only key in the matrix where the extra row tile pays (`2.2-5.0 %` over the padding tile across four paired runs), because 256 columns wide and 8192 deep is the smallest result and the deepest contraction at once.

The hyper-connection `up` row at `M=8192` was the only row under parity when the eight pipelined bodies were the whole field, and it is not a deployment gap: the padding tile was the fastest of those eight at that key by `12-88 %`, and its time is identical (`4.12-4.14 ms`) across two independent processes. The family is non-monotonic in the row count - `11.8` TFLOPS at `M=2048`, `8.3` at `M=8192`, `12.8` at `M=32768` - with only four contraction stages in total, which points at the decode side rather than the matrix side. It stays this type's open item, though the 128-column one-row-tile body below takes `4.7 %` off the dip row itself (`8.30` to `9.00` TFLOPS, `0.751x` to `0.814x`).

## Evidence

Every row in both tables is measured at the pinned clock by `~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k.py`, the harness shared with the Q4_K, Q5_K and Q6_K records: it resolves each key's deployed body through `select_hip_kernel`, synthesizes the case for a key that has no deployment entry yet, ranks the screened survivors on a warmed median, and then runs the paired protocol in both orders against the deployed body with the same `torch.mm` BF16 reference.

```text
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_prev1_v1.txt   (Q-A, KV, shared gate/up)
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_gm_screen_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_hcup_gm_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_gm_final_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_gm_v1.txt
~/tmp/torch-ggml-ops/cross_quant_band.py
~/tmp/torch-ggml-ops/prof/summary_hcup.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_k512_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_prev2_v1.txt   (Q-B, output B, shared down, shared down Qwen4-Exp, head chunks)
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_new_v1.txt     (twelve Qwen4-35B-A3B keys)
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_retune_v1.txt  (screens, replications and the fixed-up keys)
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_screen_v1.txt  (first twelve-key screen)
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q8k_screen_new_v1.txt (same keys against the four new geometries)
```

The earlier Qwen4-Exp rows came from `~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q80_final.txt` (screen in `bwd_q80_v1.txt`), which used the same harness even before the clock was pinned.

Current measurement evidence for both tables:

```text
~/tmp/torch-ggml-ops/hip_vs_baseline/pass11_ordbwd_deepseek.json
~/tmp/torch-ggml-ops/hip_selection/           (per-key candidate campaign)
```

The original campaign evidence is:

```text
~/tmp/torch-ggml-ops/mmq_bwd_ds4_db8_final_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p0_baseline_9.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p1_generic_before_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p1_exact_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p1_generic_after_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p2_corrected_selected_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p4_control_before_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p4_selected_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_final_25.json
```

The source log's retained DB7/DB8 kernels include the shape-specific traversal brackets:

```text
~/tmp/torch-ggml-ops/mmq_bwd_ds4_db6_final_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_qb_control_before_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_qb_m2_candidate_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_qb_control_after_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_output_control_before_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_output_m2_candidate_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_output_control_after_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_m2_before_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_m1_candidate_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_group_m_m2_after_25.json
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_reopen_traversal.txt     (grouped-M screen on the pipelined tile)
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_reopen_confirm.txt       (repeated-launch paired confirmation)
```

The current source closes the broad dense Q8_0 geometry and traversal neighborhood. A lossless prepared payload/scale representation is the next kernel premise worth testing.
