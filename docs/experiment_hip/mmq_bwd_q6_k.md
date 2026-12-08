# HIP MMQ Backward Q6_K Experiment

## Scope

This record covers gfx1151 HIP packed-MMQ input-gradient kernels for Q6_K weights.

Backward shapes are written `(M,N,K)`, matching the weight's `(N,K) = (out_features, in_features)`. The type carries the Qwen4-Exp checkpoint `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0` (`qwen4_exp_text`, 48 layers, hidden size 2560, 512 experts with top-10 routing): the QSA attention key/value and output projections and the shared-expert gate/up projection, at the training token counts of a sequence length 2048 batch (B1/B4/B16), and the chunked language model head of the Qwen3.6-35B-A3B (APEX-I-Mini) checkpoint at 64/128/256 rows.

It also carries the Qwen4-35B-A3B (APEX-I-Mini) projections: the QSA `q_proj` with the output gate fused into its rows, the `k_proj`/`v_proj` pair, and the `o_proj`/GatedDeltaNet `out_proj` pair, at the same three row counts. The 48 layers mix recipes - the same projection family is a different quant type in different layers - so every type that appears needs a body, or those layers fall back to a dequantizing multiply.

## GatedDeltaNet target shapes

`in_proj_qkv` and `in_proj_z` are in scope. `out_proj` is deferred. Both carry only the tiled -> grouped value-head reorder, which the loader applies to their packed rows as whole blocks, so the packed weight as loaded is already in the model's ordinary layout: a kernel takes the packed tensor and the layer input as they are, with no permutation, copy or transpose (`gated_delta_net_layout.md`).

Neither checkpoint carries this type in `in_proj_qkv` or `in_proj_z`, so this section adds no key. The Qwen4-Exp `ssm_out` `(2560,6144)` twice has the shape of the QSA output rows below, so its kernel exists. Only its wiring is deferred, for the activation permutation the Q4_K record names. The Qwen4-35B-A3B `out_proj` is `(2048,4096)`, and that key is added below.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final kernel result

| Family | `(M,N,K)` | HIP TFLOPS | HIP/torch.mm | Kernel |
| --- | ---: | ---: | ---: | --- |
| QSA key/value | `(2048,512,2560)` | 26.390 | 1.481x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| QSA key/value | `(8192,512,2560)` | 28.921 | 1.195x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| QSA key/value | `(32768,512,2560)` | 32.208 | 1.300x | `dense_bwd_q6_k_pipea_nt64_ki64_mw4_pad8_sw8_prefetch` |
| QSA output | `(2048,2560,6144)` | 31.687 | 1.456x | `dense_bwd_q6_k_pipea_nt64_ki64_mw4_sw16_prefetch` |
| QSA output | `(8192,2560,6144)` | 33.647 | 1.473x | `dense_bwd_q6_k_pipea_nt64_ki64_mw4_sw16_prefetch` |
| QSA output | `(32768,2560,6144)` | 28.350 | 1.224x | `dense_bwd_q6_k_pipe_nt64_ki64_mw4_sw16` |
| Shared-expert gate/up | `(2048,640,2560)` | 30.874 | 1.653x | `dense_bwd_q6_k_mt256_full_nt64_ki64_mw4` |
| Shared-expert gate/up | `(8192,640,2560)` | 34.567 | 1.362x | `dense_bwd_q6_k_mt256_full_nt64_ki64_mw4` |
| Shared-expert gate/up | `(32768,640,2560)` | 33.343 | 1.270x | `dense_bwd_q6_k_mt256_full_nt64_ki64_mw4` |
| Language model head | `(64,248320,2048)` | 11.840 | 2.090x | `dense_bwd_q6_k_pipesplit_m64_s2` |
| Language model head | `(128,248320,2048)` | 21.789 | 2.827x | `dense_bwd_q6_k_pipesplit_m128_s80` |
| Language model head | `(256,248320,2048)` | 20.462 | 1.734x | `dense_bwd_q6_k_pipesplit_m256_s40` |
| Qwen4-35B-A3B QSA `q_proj` (output gate fused) | `(2048,8192,2048)` | 22.761 | 1.558x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Qwen4-35B-A3B QSA `q_proj` (output gate fused) | `(8192,8192,2048)` | 25.316 | 1.620x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_sw16` |
| Qwen4-35B-A3B QSA `q_proj` (output gate fused) | `(32768,8192,2048)` | 22.087 | 1.392x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_sw16` |
| Qwen4-35B-A3B QSA `k_proj`, `v_proj` | `(2048,512,2048)` | 23.733 | 1.198x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Qwen4-35B-A3B QSA `k_proj`, `v_proj` | `(8192,512,2048)` | 27.403 | 1.252x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Qwen4-35B-A3B QSA `k_proj`, `v_proj` | `(32768,512,2048)` | 29.258 | 1.288x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Qwen4-35B-A3B QSA `o_proj`, GatedDeltaNet `out_proj` | `(2048,2048,4096)` | 29.999 | 1.418x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Qwen4-35B-A3B QSA `o_proj`, GatedDeltaNet `out_proj` | `(8192,2048,4096)` | 28.085 | 1.225x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| Qwen4-35B-A3B QSA `o_proj`, GatedDeltaNet `out_proj` | `(32768,2048,4096)` | 26.267 | 1.133x | `dense_bwd_q6_k_pipea_nt64_ki64_mw2_sw16_prefetch` |

Every row is measured at the pin with the twin-paired protocol: five-sample screening, then both measurement orders over a sample count sized from a measured-time budget, with the decision taken from a log-time confidence interval. The `HIP/torch.mm` ratio comes from a separate short BF16 pass on the same prepared gradient, so it is a reference rather than a paired arm.

The Qwen4-Exp rows above the language-model head are the record's original families. The last nine rows are the Qwen4-35B-A3B keys added in this pass: the QSA `q_proj` with the output gate fused into rows `4096:8192`, the `k_proj`/`v_proj` pair, and the `o_proj`/GatedDeltaNet `out_proj` pair whose 40 tensors share one key. They deploy the pipelined 256-column tile in both of its layout forms. The four geometry variants built for them (128- and 256-column workgroups, a 32-column workgroup, and a 32-deep contraction stage) all lost on shared memory or on repeat decode, as the implementation section records.

M256 is the primary large chunk, with M64 and M128 as smaller exact geometries. The `Kernel` column names the deployed body for each chunk. All three head chunks deploy a split-contraction body: M64 and M128 use the slice bodies measured below, and M256 moved to the pipelined slice body when it measured `1.07x` ahead of the single-pass body that chunk used to keep. The `_full_*` bodies are the unbounded exact variants (`_bounded` builds exist for shapes outside the exact-tile contract).

### Split-contraction deployment

The Q6_K language-model-head chunks launch 32 or 64 workgroups against a contraction of 248,320, so the machine is starved exactly as it is for the Q8_0 chunks, and the same mechanism applies: each workgroup takes one contiguous slice of the contraction, writes an FP32 partial tile, and a deterministic reduce kernel sums the slices in ascending order with a single BF16 rounding. M64 runs two slices, M128 runs forty, and both kernels are inside the timed region.

Parity at one slice was the prerequisite, and it needed two changes beyond the Q8_0 form. First, the deployed bodies use the unguarded full-tile path, and the same body with the bounded path costs more than half the throughput: the bounded slice body reached only `0.49x` of the deployed single-pass body at one slice, while the full-tile form with the deployed exact dimensions reaches `1.04x`. The exact dimensions alone account for that `1.04x`, since the single-pass bodies resolve both bounds at runtime. Second, the paired local-prefetch schedule of the deployed bodies is part of the slice body as well, which is worth a few percent here but was required for the Q8_0 slice bodies to match their single-pass twins.

A slice whose last stage is shorter than the stage width has to zero-fill the tile columns past the slice: a column beyond the slice would otherwise keep the previous stage's decoded weights and multiply them with real activations. Where a slice body is built but the stage alignment cannot be guaranteed, it is the bounded body that carries the guard.

Measured against the deployed single-pass bodies, the slice bodies gain `1.25x` at M64 with two slices and `1.71x` at M128 with forty. At M256 the same body was worth `1.07x` in the A/B harness and `+2%` under the official protocol, which at the time read as inside the run-to-run spread, so M256 kept its single-pass body. The pipelined slice body later measured `1.07x` ahead of that body at the same chunk and took the key.

The A/B slice sweep, all against the same prepared gradient and packed weights: M64 `1.041x` at one slice, `1.251x` at two, `1.169x` at twenty, `1.247x` at forty, with a reproducible dip to `0.72x` at four slices. M128 `1.050x` at one, `1.566x` at four, `1.577x` at sixteen, `1.715x` at forty, `1.749x` at eighty. M256 `1.041x` at one, `0.947x` at sixteen, `1.071x` at forty, `1.077x` at eighty, and `0.239x` at 1,940 slices where the partial workspace dominates.

### Exact-dimension twins

The deployed bodies on this record resolve both the contraction and the result width at runtime. Twins that copy the deployed geometry exactly and only substitute the two compile-time bounds were built and measured against the deployed bodies in one interleaved A/B run: `0.990x` at `(256,248320,2048)`. Exact dimensions are therefore not deployed on these keys. Where the mechanism looked positive on the Q6_K M64 chunk, the measurement also carried the split-contraction body.

### Retune at the pinned clock

The twelve Qwen4-Exp keys were re-measured against every Q6_K body in the catalog under the pinned-clock protocol. Two keys changed body:

| key | from | to | gap | 95 % CI |
| --- | --- | --- | ---: | --- |
| `(2048,512,2560)` | `pipea_nt64_ki64_mw2_sw16` | `pipea_nt64_ki64_mw2_pad8_prefetch` | `-6.67 %` | `[-7.04, -6.30]` |
| `(32768,640,2560)` | `mt256_full_nt64_ki64_mw4_pad8` | `mt256_full_nt64_ki64_mw4` | `-1.89 %` | `[-1.95, -1.83]` |

The `(2048,512,2560)` swap reproduces three times (`-6.48 %`, `-6.77 %`, `-6.67 %`, each with an interval of about `0.4 %`), and it restores the padding form that the row had lost to the swizzle in the earlier padding round. The `(32768,640,2560)` swap reproduces at `-1.94 %` and `-1.81 %` in the two confirmation runs, and it makes the shared-expert family uniform: all three row counts now deploy the swizzle-8 unpadded tile.

The remaining ten keys kept their body. Two of them produced a challenger inside the interval, `(8192,2560,6144)` at `+0.48 %` and `(2048,2560,6144)` at `+0.01 %`, and one key is unstable rather than merely inconclusive: at `(32768,2560,6144)` the `mw2_sw16` challenger measured `-14.35 %`, `+16.53 %` and `-14.60 %` in three runs of the same pinned protocol, so the point estimate flips sign and the key keeps its `pipe_nt64_ki64_mw4_sw16` body.

### Second retune: the packed prefetch and the head slices

Two rows were the only ones where this type sat behind its neighbours, and both were a catalog gap rather than a decode cost. On the `o_proj` family the deployed body was `mw2_sw16` without `prefetch_packed` and without `pack_q6_quant_bytes`, while the catalog crossed the two knobs only as `mw2 + pad8 + prefetch + pack` and `mw4 + sw16 + prefetch + pack`: the cell this key wants, `mw2 + sw16 + prefetch + pack`, did not exist for any type. Built and screened:

| key | from | to | gap | 95 % CI |
| --- | --- | --- | ---: | --- |
| `(8192,2048,4096)` | `pipea_nt64_ki64_mw2_sw16` | `pipea_nt64_ki64_mw2_sw16_prefetch` | `-2.55 %` | `[-3.38, -1.70]` |
| `(32768,2048,4096)` | `pipea_nt64_ki64_mw2_sw16` | `pipea_nt64_ki64_mw2_sw16_prefetch` | `-1.92 %` | `[-2.15, -1.68]` |

At `(2048,2048,4096)` the same body is `4.24 %` slower, and the deployed `mw2_pad8_prefetch` stays, so the cell is per-key like every other layout choice. The two rows now read `28.09` and `26.27` TFLOPS, and Q6_K is no longer last on that family at `M=8192`.

The `M=128` head chunk moved from forty slices to eighty (`21.79` against `21.29`, `-2.94 %`, `[-3.42, -2.46]`), which is the count this record's own sweep had already found better before the pipelined slice body replaced the single-pass one. Three neighbours were re-checked and kept: `M=256` at eighty is inside its interval (`+0.37 %`), and at `M=64` four and eight slices are `11 %` behind the deployed two.

One negative result belongs here too. The 640-wide bodies are VGPR-bound at `232 VGPR`, which allocates in twenty-four register blocks to `240` and gives six waves where `216` would give seven. A `decoder_width = 0` twin was built to try to cross that boundary: it compiles with the same `232 VGPR`, because the pipelined decode asserts a width of sixteen and the peak register pressure is not in the decoder index. The knob is not an occupancy lever on this body and is not deployed.

## Kernel implementation

The three head chunks use `dense_bwd_q6_k_pipesplit_m64_s2`, `dense_bwd_q6_k_pipesplit_m128_s40`, and `dense_bwd_q6_k_pipesplit_m256_s40`: M64/N32/K64 for M64, M128/N64/K32 for M128, and two M128-style workgroups for M256. The Qwen4-Exp projection keys use the reusable pipelined tile (`csrc/ck/mmq_backward_pipelined.cuh`) at `n_tiles = 4` and a 64-value contraction stage over two shared tiles, with the activation prefetch, at 128 row tiles per wave on the QSA key/value rows and 256 on the QSA output rows, and with the prefetched payload read on four of the five changed keys.

The Qwen4-35B-A3B projection keys use the same tile with two 128-row tiles per wave, the local prefetch and the packed prefetch, in the eight-value padding form on the two `K=2048` families and in the sixteen-value swizzle form on the wide and long-contraction rows. The shared-expert gate/up keys keep the first redesign's `mt256_full_nt64_ki64_mw4` single-tile body. The decoded-weight LDS layout, packed extraction, and register lifetime are Q6-specific. The `_bounded` twins and the `nt128_ki16_g2`/`nt256_ki16_g2` generics are not in the catalog. The four Q6_K geometry variants measured in this pass are catalog entries that carry no deployed key, so they stay buildable as evidence. Their measurements are in this log.

The Qwen4-35B-A3B keys also carried four geometry variants built for them, and all four are rejected by measurement rather than by preference. A 128-column workgroup (`n_tiles = 8`) needs 36 KiB of shared memory and 256 VGPR, so it loses `12-34 %` across the nine keys. A 256-column workgroup (`n_tiles = 16`) needs the full 64 KiB with 256 VGPR, and 64 KiB is the per-workgroup allocation limit, so it fits two workgroups per WGP - `12.5 %` of the wave slots against the deployed tiles' `38-56 %` - and loses `3-4x`.

The 32-column workgroup is cheap (`9 KiB`, 119 VGPR) but repeats the packed decode over twice as many workgroups and loses `21-86 %`, and a 32-deep contraction stage (`10 KiB`, 136 VGPR) loses `6-20 %` at every key, most on the longest contraction, where it doubles the stage count without buying back the fill and drain.

The deployed bodies sit at 16-18 KiB with 158-174 VGPR, which is the only point in that neighborhood that keeps two workgroups per WGP with one decode per output tile.

## Exact-shape closure detail

The exact-shape twins were measured against the deployed single-pass bodies and lose (`0.990x` here, `0.858x` and `0.886x` on the two Q4_K keys), so exact dimensions are not a general win. The one case that looked positive, the M64 language-model-head chunk, was measured with the slice body, so its gain is not separable from the slice and the exact-dimension bound cannot be credited on its own.

## Optimization log

### Initial tiled redesign

The first redesign added four wave32 waves, LDS-staged decoded weights, multiple WMMA accumulators, cooperative packed decode, and exact row geometry. The representative LM-head Q6_K case moved from `158.209 ms` to `26.130 ms` for M256.

The selected small-row geometry screen was:

| M | Retained geometry and layout | Packed/BF16 timing |
| ---: | --- | ---: |
| 64 | M64/N32/K64, 16-BF16 XOR | `5.357/9.863 ms`, `1.84x` |
| 128 | M128/N64/K32, eight-BF16 XOR | `9.084/14.480 ms`, `1.59x` |
| 256 | Two M128/N64/K32 workgroups, packed extraction, eight-BF16 XOR | `11.726/19.010 ms`, `1.62x` |

M64 benefited from a 16-BF16 XOR layout that changed the decoded row bank phase without increasing LDS. M128 benefited from exact loader ownership. M256 was faster as two smaller workgroups because parallelism and lower accumulator pressure outweighed repeated packed decode.

### Invalid and rejected shapes

Two apparently fast M256 N=5/N=7 measurements were invalid: the selected N tile did not divide the 2,048-column result. The corrected N=7 body measured `29.628 ms`. K16/K64, M128 N3, M64 N3/N4, and alternate four-/16-BF16 layouts were rejected.

Packed extraction remained selected for M256. Scalar extraction regressed `2.14%`. Exact bounds and K state accounted for only `2.09-2.56%` of the final M64/M128/M256 result, so the remaining M256 cost is packed Q6 arithmetic/representation rather than generic bounds handling.

### Arithmetic boundary

An effective-scale loader could stage `float(block_d * scale)` once per decoded row/K iteration. A future approximate-order experiment must show stable complete-kernel timing across all three chunks.

Global J64, I128, broad K64, activation double buffering, decoded-weight caching, speculative prefetch, split-K, persistent workgroups, and broad swizzle sweeps are closed for the present arithmetic contract.

### Projection-body screen

The head lineage does not transfer to the Qwen4-Exp projection shapes. On them its best member reaches only `6-17 TFLOPS` against `28-30` for the BF16 baseline, while a `mt128_nt128_ki32_full` body built from the Q4_K and Q5_K knob set reaches `25-27`. On the shared-expert gate/up at `M=32768` the ratio between the two is `4.5-5.0x`. The projection bodies below are that family.

Its first screen, on all three shapes, compared the deployed knob set (`_k2048`: eight output tiles, 32-wide contract stage, two row tiles per wave, swizzle eight) against a 16-tile and a four-tile variant, a swizzle-zero variant with `8`-word padding, a zero decoder-width and a non-prefetching variant, and 64-wide contract stages.

Four output tiles (`64` columns per workgroup) is the large win, `+12-16%` over eight tiles. A 64-wide contract stage and four row tiles per wave add `+10-21%` on the two shapes whose result is 2560 wide, and nothing beyond noise on the 6144-wide one, where four output tiles with the deployed row geometry stay ahead. A zero decoder width and disabling packed prefetch measure within noise, and padding on that first tile or 16 output tiles lose `+7%` and `5x` respectively. The padding result does not carry to the pipelined tile, where the screen at the end of this log moves two rows to it.

### Pipelined tile

The Q2_0 record showed that a two-tile pipeline, one barrier per contraction stage, pays on the backward skeleton. The pilot here reuses that body (`csrc/ck/mmq_backward_pipelined.cuh`, generalized to the six staged weight types) at the deployed geometry, and includes the same body with the pipeline switched off so the two effects and the width-16 group decode can be read apart. Against the deployed `mt256_full_nt64_ki64_mw4` body: the pipelined body is `1.02x` on the QSA output rows, `1.06-1.52x` on the QSA key/value rows (the narrowest result and the starved grid), and `0.96-1.04x` on the shared-expert gate/up rows, where the contraction is only ten stages deep and the pipeline's fill and drain dominate.

Isolating the pipeline at fixed geometry and decode gives `1.003-1.18x` on all six measured points. The width-16 group decode on its own is not better than the deployed per-value path (`0.93-1.08x`), so the deployed bodies keep the pipelined tile with the group decode paired with the 64-value stage and four row tiles per wave. The key/value and output projection keys now deploy `pipe_nt64_ki64_mw4_sw16`. The shared-expert keys keep their single-tile body.

### Split-contraction measurement

The split-K closure above was a contract deferral, not a measurement, so the language-model-head keys were retested with a dedicated split-contraction body: the deployed tile, decode and matrix work are unchanged, each workgroup takes one contiguous slice of the contraction, writes an FP32 partial tile, and a second kernel sums the slices in ascending order and rounds once to BF16. Both sides consume the same prepared gradient and the same packed weights.

Two forms were measured. The runtime-dimension form loses on all three chunks (`0.56-0.59x` at one slice, `0.74-0.78x` at the best slice count), and unlike the Q8_0 keys the deployed Q6_K bodies also carry runtime dimensions, so the remaining gap belongs to the experimental body's missing vectorised fragment loads and local prefetch rather than to shape specialization alone. The mechanism is therefore neither confirmed nor rejected here: the next step is a Q6_K split body that carries the deployed body's loader and exact dimensions and matches it at one slice before any slice count is judged. Evidence and the experimental body live under `~/tmp/torch-ggml-ops/retune_dense_bwd/`.

### Pipelined split-contraction head

The projection screen that selected the deployed single-tile bodies used the 256-row pipelined twin only, so the geometry it rejected on the QSA rows is the same one the other records reject there. The 128-row twin of the pipelined tile takes the QSA key/value rows at every row count (`5-12%` ahead) and the two smaller QSA output rows (`6-7%` ahead). The QSA output row at `M=32768` and all three shared-expert gate/up rows keep the bodies they had, where the 128-row tile is level and `5-23%` behind respectively.

The head chunks keep their split-contraction contract but take the pipelined stage order (`dense_mmq_pipelined_splitk_body`). Against the deployed slice bodies it is `1.06x` ahead at `M=64` and `1.03x` at `M=128`. At `M=256` it is `1.07x` ahead of the single-pass body that chunk used to keep, so the chunk moves to the pipelined slice body as well and all three keys deploy one. The prefetched decode that the projection rows use is neutral here (`0.94-1.01x`), so the projection keys keep the group decode while the head keys take the prefetched one because it is what the split body is built with.

### Padding on the pipelined tile

The pipelined tile's layout was chosen when the tile was first built - sixteen-value swizzle chunks, no padding - and the chunk was later swept on this body without revisiting padding. The layout is now screened over every deployed dense-backward key: the padding twin of each deployed body (eight values of row padding, no swizzle) is timed against it at the key's own row counts, four repeats per block, and every screen winner is then re-timed at eight repeats over two blocks in both measurement orders, so a key moves only when the padding body wins in both directions.

Padding is not a general replacement for the swizzle. It wins where the resident grid is thin and the result is narrow - the `M=2048` rows and the 512- and 640-wide results - and loses on the wide results at the largest row counts, where the decoded tile's shared-memory traffic is high enough that the swizzle's bank pattern still pays. The split is per key rather than per type: on this type three rows move: the QSA key/value row at `M=8192` (`2.6%`) and the shared-expert gate/up row at `M=32768` (`2.3%`) take padding alone, and the QSA key/value row at `M=32768` takes a different combination - eight-value padding with an eight-value swizzle chunk, `7.2%` ahead of the swizzled tile, which the layout round below measured as a separate candidate. The remaining QSA key/value and shared-expert rows keep the plain swizzle.

A second layout round screened three further combinations on every officially measured body: sixteen-value padding, four-value padding, and eight-value padding with an eight-value swizzle chunk, each at the deployed row counts. Nothing survives the confirmation except the eight-value pair above: the other candidates measure within `1-3%` in one measurement order and lose in the other, so they are rejected rather than built. The layout neighborhood is closed at the combinations the deployment uses.

Two of the moves recorded in this section did not survive the pinned-clock retune: the shared-expert gate/up row at `M=32768` returns to the unpadded swizzle tile, and the QSA key/value row at `M=2048` returns to padding. The per-key split is still the finding, and it holds in the Qwen4-35B-A3B keys as well. Which side of it a key lands on is exactly what the pinned-clock protocol re-measures, and the deployment now follows the retune rather than the first round.

## Next

The pipelined tile is deployed on the key/value and output projections here, on the Qwen4-35B-A3B keys, and on every Q2_0 key. The remaining rollout is one screen per type on the same pattern: Q5_K and Q4_K first (their tiles are 8-10 KiB, so the pipeline costs a workgroup per WGP rather than the occupancy a Q8_0-shaped 4 KiB tile keeps), then Q8_0 (whose decode is as cheap as Q2_0's, so its barrier share should resemble this record's), then Q3_K. That rollout has since closed for Q4_K and Q5_K backward, whose records carry the pinned-clock retunes.

This record now covers every Qwen4-Exp and Qwen4-35B-A3B Q6_K input-gradient shape the campaign names, with the twenty-one deployed keys above. Each type needs its own per-key screen afterwards, because this pilot reproduced the Q2_0 finding that the pipeline changes which tile geometry wins: here the pipelined body only pays at the 64-value stage with four row tiles per wave, and the width-16 group decode that comes with it is slower than the deployed per-value path at the smaller geometry.

## Resources

Retained head bodies use `87/138/137 VGPR` for M64/M128/M256, `15/16/15 SGPR`, and 4 KiB LDS. When the pipelined tile was first deployed its projection bodies measured `208 VGPR / 22 SGPR` at 16 KiB (128-row) and `216 VGPR / 22 SGPR` at 16 KiB (256-row). The current build, measured from the hash-named code objects, gives:

| Body | VGPR | SGPR | LDS |
| --- | ---: | ---: | ---: |
| `pipea_nt64_ki64_mw2_pad8_prefetch` | 174 | 20 | 18 KiB |
| `pipea_nt64_ki64_mw2_sw16` | 158 | 20 | 16 KiB |
| `pipea_nt64_ki64_mw4_sw16_prefetch` | 223 | 22 | 16 KiB |
| `pipea_nt64_ki64_mw4_pad8_sw8_prefetch` | 232 | 20 | 18 KiB |
| `mt256_full_nt64_ki64_mw4` | 232 | 17 | 8 KiB |
| `pipe_nt64_ki64_mw4_sw16` | 223 | 22 | 16 KiB |
| `pipesplit_m64_s2` / `m128_s40` / `m256_s40` | 87 / 138 / 137 | 15 / 16 / 15 | 4 KiB |
| `pipea_nt128_ki64_mw2_pad8_prefetch` | 256 | 32 | 36 KiB |
| `pipea_nt256_ki64_mw2_sw16_prefetch` | 256 | 30 | 64 KiB |
| `pipea_nt32_ki64_mw2_pad8_prefetch` | 119 | 19 | 9 KiB |
| `pipea_nt64_ki32_mw2_pad8_prefetch` | 136 | 19 | 10 KiB |

The rows below the split bodies are the rejected geometry variants, and the split rows carry the retained head bodies.

## Evidence

Every row in the table above is measured at the pinned clock by `~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k.py` (generated for the Q4_K record and generalized since), which resolves each key's deployed body through `select_hip_control`, synthesizes the case for a key that has no deployment entry yet, screens every candidate body, and then runs the paired protocol in both orders against the deployed body:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q6k_clock_v1.txt        (twelve Qwen4-Exp keys)
~/tmp/torch-ggml-ops/cross_quant_band.py
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q6k_new_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q6k_prefetch_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q6k_head_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q6k_final_v1.txt          (nine Qwen4-35B-A3B keys)
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q6k_screen_v1.txt       (screen of the twelve Qwen4-Exp keys)
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q6k_screen_v2.txt       (screen of the nine new keys against the four rejected geometries)
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q6k_retune_v1.txt       (retune confirmations and the unstable key)
```

The earlier Qwen4-Exp projection rows came from `~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q6k_final.txt` (with the screens in `bwd_q6k_v2.txt` and `bwd_q6k_v4.txt`), which used the same harness and the same `torch.mm` BF16 reference even before the clock was pinned.

Current measurement evidence for the table above:

```text
~/tmp/torch-ggml-ops/hip_vs_baseline/pass11_ordbwd_qwen.json
~/tmp/torch-ggml-ops/hip_selection/           (per-key candidate campaign)
```

The original campaign evidence is:

```text
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb1_q6_m256_packed_before_25.json
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb1_q6_m256_scalar_25.json
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb1_q6_m256_packed_after_25.json
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb1_final_narrow_q5_25.json
```

The Q6-specific shape and arithmetic controls are:

```text
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb1_q6_m256_packed_before_25.json
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb1_q6_m256_scalar_25.json
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb1_q6_m256_packed_after_25.json
~/tmp/torch-ggml-ops/mmq_bwd_qwen_post_ds4_p3_control_9.json
```
