# HIP MMQ Backward Q4_K Experiment

## Scope

This record covers gfx1151 HIP packed-MMQ input-gradient kernels for Q4_K weights.

Backward shapes are written `(M,N,K)`, matching the weight's `(N,K) = (out_features, in_features)`. Beyond the Qwen query, narrow, attention-output and shared-down families measured first, the type carries the QSA attention key/value and output, shared-expert gate/up and GatedDeltaNet `in_proj_qkv` and `in_proj_z` projections of the Qwen4-Exp checkpoint `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0` (hidden size 2560) and the GatedDeltaNet `in_proj_z` of the Qwen3.6-35B-A3B (APEX-I-Mini) checkpoint, at the training token counts of a sequence length 2048 batch (B1/B4/B16). The APEX-I-Mini `in_proj_qkv` `(8192,2048)` shares the already tabulated query shape.

GatedDeltaNet `out_proj` is deferred because wiring it needs the activation permutation.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final kernel result

| Family | `(M,N,K)` | HIP TFLOPS | HIP/torch.mm | Kernel |
| --- | ---: | ---: | ---: | --- |
| Query/query gate | `(2048,8192,2048)` | 24.586 | 1.678x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Query/query gate | `(8192,8192,2048)` | 26.044 | 1.659x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| Query/query gate | `(32768,8192,2048)` | 24.021 | 1.508x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| Narrow K/V/gate/up | `(2048,512,2048)` | 24.327 | 1.206x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Narrow K/V/gate/up | `(8192,512,2048)` | 27.530 | 1.255x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Narrow K/V/gate/up | `(32768,512,2048)` | 29.193 | 2.612x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Attention output | `(2048,2048,4096)` | 30.755 | 1.460x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Attention output | `(8192,2048,4096)` | 28.049 | 1.226x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Attention output | `(32768,2048,4096)` | 28.574 | 2.935x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Shared down | `(2048,2048,512)` | 15.491 | 1.400x | `dense_bwd_q4_k_mt128_nt128_ki32_full_sw16` |
| Shared down | `(8192,2048,512)` | 17.310 | 1.322x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Shared down | `(32768,2048,512)` | 18.710 | 1.306x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| QSA key/value | `(2048,512,2560)` | 26.267 | 1.472x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| QSA key/value | `(8192,512,2560)` | 28.989 | 1.204x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| QSA key/value | `(32768,512,2560)` | 30.544 | 1.229x | `dense_bwd_q4_k_pipea_nt64_ki64_mw4_pad8_prefetch` |
| QSA output | `(2048,2560,6144)` | 32.497 | 1.499x | `dense_bwd_q4_k_pipea_nt64_ki64_mw4_sw16_prefetch` |
| QSA output | `(8192,2560,6144)` | 30.223 | 1.325x | `dense_bwd_q4_k_pipea_nt64_ki64_mw4_sw16_prefetch` |
| QSA output | `(32768,2560,6144)` | 30.194 | 1.295x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16` |
| Shared-expert gate/up | `(2048,640,2560)` | 30.770 | 1.667x | `dense_bwd_q4_k_pipea_nt64_ki64_mw4_pad8_prefetch` |
| Shared-expert gate/up | `(8192,640,2560)` | 33.957 | 1.340x | `dense_bwd_q4_k_pipea_nt64_ki64_mw4_pad8_prefetch` |
| Shared-expert gate/up | `(32768,640,2560)` | 35.555 | 1.355x | `dense_bwd_q4_k_pipea_nt64_ki64_mw4_pad8_prefetch` |
| GatedDeltaNet Z | `(2048,6144,2560)` | 27.222 | 1.316x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| GatedDeltaNet Z | `(8192,6144,2560)` | 27.429 | 1.197x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| GatedDeltaNet Z | `(32768,6144,2560)` | 25.923 | 1.112x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| GatedDeltaNet QKV | `(2048,10240,2560)` | 26.786 | 1.288x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| GatedDeltaNet QKV | `(8192,10240,2560)` | 25.744 | 1.120x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| GatedDeltaNet QKV | `(32768,10240,2560)` | 23.938 | 1.025x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| GatedDeltaNet Z APEX-I-Mini | `(2048,4096,2048)` | 27.746 | 1.886x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8` |
| GatedDeltaNet Z APEX-I-Mini | `(8192,4096,2048)` | 26.626 | 1.694x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| GatedDeltaNet Z APEX-I-Mini | `(32768,4096,2048)` | 25.907 | 1.629x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_sw16_prefetch` |
| Hyper-connection `up` Qwen4-35B-A3B | `(2048,8192,256)` | 14.779 | 1.412x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Hyper-connection `up` Qwen4-35B-A3B | `(8192,8192,256)` | 10.409 | 0.937x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |
| Hyper-connection `up` Qwen4-35B-A3B | `(32768,8192,256)` | 14.002 | 1.199x | `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` |

### Qwen4-Exp and GatedDeltaNet shapes

The new shapes span contraction lengths from `2048` to `10240` and result widths from `512` to `2560`, all whole multiples of the `ki32` step and the 128-wide tiles, so the three tuned variants serve them without a new body. All three were timed on every point.

The `_k512` variant loses everywhere on the new points (`1.13-1.32x` behind the winner), which leaves the choice between `_k4096` and `_k2048`: the QSA key/value, QSA output, shared-expert gate/up and APEX-I-Mini `in_proj_z` rows take `_k4096` at every M (`1.02-1.06x` ahead), while the two long-contraction Qwen4 GatedDeltaNet rows, `(M,6144,2560)` and `(M,10240,2560)`, take `_k4096` at `M=2048` and `_k2048` above it, where it is `1.9-3.0%` faster. The deployed body therefore follows the measurement per key rather than the suffix.

Six of the new rows are below the BF16 `torch.mm` baseline (the long contractions, at `0.92-0.96x`) and twelve are above it (`0.95-1.44x`), the same spread the rows measured first show, so the new shapes change the mixture rather than the conclusion: the remaining cost is the packed decode the BF16 baseline does not pay.

### Exact-dimension twins

The deployed bodies on this record resolve both the contraction and the result width at runtime. Twins that copy the deployed geometry exactly and only substitute the two compile-time bounds were built and measured against the deployed bodies in one interleaved A/B run: `0.858x` at `(8192,8192,2048)` and `0.886x` at `(32768,2048,512)`. Exact dimensions are therefore not deployed on these keys. Where the mechanism looked positive on the Q6_K M64 chunk, the measurement also carried the split-contraction body.

### Retune of the narrow 512-wide keys, and the 256-wide hyper-connection

Every key was re-screened against all seven Q4_K bodies at the pinned clock, with a five-sample probe and then the paired protocol in both measurement orders, and the decision taken from a log-time confidence interval rather than a percentage gate. Most keys confirmed their deployed body. Three did not: the narrow 512-wide keys prefer the prefetched pipelined tile.

| body | M | gap vs deployed | 95 % CI | verdict |
| --- | ---: | ---: | --- | --- |
| prefetched vs plain, `(M,512,2048)` | 2048 | `-1.68 %` | `[-2.08, -1.28]` | prefetched |
| prefetched vs plain, `(M,512,2560)` | 2048 | `-2.63 %` | `[-3.01, -2.25]` | prefetched |
| prefetched vs plain, `(M,512,2560)` | 8192 | `-3.12 %` | `[-3.31, -2.92]` | prefetched |

Those three keys now deploy `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch`. The `M=32768` rows of the same families already deployed it (or the `mw4` form), and the swizzled twin stays behind on every narrow point (`+2.4-6.9 %`), so the padding is still the right shared-tile form for a 512-wide result.

Contraction 256 is new for this type and needed no new body: the existing pipelined tile addresses whole rows at any stage count, so `(M,8192,256)` is served by the same six bodies. Screened on all seven, only the prefetched `mw2` form and the `mw4` forms survive the probe, and the paired runs leave `dense_bwd_q4_k_pipea_nt64_ki64_mw2_pad8_prefetch` ahead of `mw4sw16p` by `10.5 %` at `M=2048` and by more at the larger row counts. The key measures `14.78/10.41/14.00 TFLOPS` against BF16 baselines of `10.47/11.10/11.68`, so it is `1.41x` and `1.20x` ahead at `M=2048` and `32768` and `0.94x` behind at `M=8192`.

### Split-K on the 256-wide key

The 256-wide result leaves only four result blocks per row block, so the key looked like the textbook case for a split contraction: `M=2048` runs 64 workgroups on hardware that holds about 120. Nine split-K controls were built from the deployed pipelined body (`mw2`, `ki=64`, padding and swizzle forms, `s = 2/4/8/16/32`), each with the exact `8192` contraction bound the pipelined split template needs, and screened against the non-split body at all three row counts. Every one of them lost, and by a wide margin:

| slices | `M=2048` gap | `M=8192` gap | `M=32768` gap |
| ---: | ---: | ---: | ---: |
| 2 | `+71 %` | `+128 %` | `+181 %` |
| 4 | `+185 %` | `+105 %` | `+203 %` |
| 8 | `+200 %` | `+141 %` | `+323 %` |
| 16 | `+210 %` | `+295 %` | `+690 %` |
| 32 | `+283 %` | `+522 %` | `+1263 %` |

The screen intervals are tighter than the smallest gap in the table, so no paired run was needed. The reason is traffic, not parallelism: the key reads about `1.2 MB` of packed weight per row block, while a split writes `slices * rows * 256 * 4 B` of FP32 partials and then reads them back in the reduction - `67 MB` at `s=2, M=32768`, against a `524 MB` activation that is read once either way. The split therefore buys occupancy with memory the body does not have to spare, and the cost grows with the slice count exactly as the table shows.

Split-K stays deployed where the Q5_K, Q6_K and Q8_0 records put it, on the small-row head chunks whose contraction is a 100k-wide weight. It is closed for this key. Stream-K is not implemented in this repository - the Q4_K records list it as closed with the persistent-workgroup forms - and it would have to solve the same partial-tile accounting rather than inherit a fix from split-K.

### What is left for the 256-wide key

Two structural attacks were built and measured after the split-K attempt, and both lose. The first was a wider result tile: the deployed body computes 64 result columns per block, so the activation is streamed once per result tile - four passes over `grad_row x 8192 x 2 B`. Pipelined twins with `n_tiles = 8` (128 columns, two passes) were built at three row tilings. They read `30-96 %` slower at every row count (`+30.6 %` for the best one at `M=8192`, `+45.6 %` at `M=32768`), because the wider tile doubles the shared weight tile and lifts the body to `234-252 VGPR` with no spills but fewer resident waves. The accumulator pressure costs more than the halved activation traffic saves. A `n_tiles = 16` single-pass twin does not fit: its shared footprint is `73,728 B` against the `65,536 B` limit, so it cannot be built on this body at all.

The second reading is what the traffic says about the ceiling. At `M=32768` the key moves about `4 x 512 MB` of activation in `9.8 ms`, which is `204 GB/s` - close to this APU's practical DRAM rate. The remaining lever is therefore not a new tile but the schedule: the four result blocks of one row block share the same `2 MB` activation slab, which fits L2 comfortably, so a launch order that runs those four blocks concurrently (result tile varying fastest within a row block) should turn three of the four passes into L2 hits.

That was checked, not assumed: the derived launch configuration already puts the result tile innermost (`group_m = 1` produces `grid = (1, n_blocks, m_blocks)`), so the four blocks of a row block are dispatched together and the 2 MB slab is already an L2 hit for three of them. The measured `204 GB/s` is therefore L2-served, and the section above records the schedule search that follows from it.

For context, the same family in the forward direction is not affected: `(m,8192,256)` forward is a single 256-value stage and measures `21.4-21.9 TFLOPS`, and the backward key's deficit is specific to a 256-wide result against an 8192-deep contraction.

### Schedule search on the 256-wide key

With the tile route closed by LDS and the split route closed by partial traffic, the remaining freedom is the schedule inside the same body. Sixteen configurations were built and screened on all three row counts, always against the deployed `nt64_ki64_mw2_pad8_prefetch` (64 result columns, 64-value stage, two row tiles per wave, padded shared tile, packed prefetch):

| schedule change | body | gap at M=2048 | M=8192 | M=32768 |
| --- | --- | ---: | ---: | ---: |
| result tile 128, stage 64 | `nt128_ki64_mw2` | `+55.6 %` | `+30.6 %` | `+45.6 %` |
| result tile 128, stage 32 | `nt128_ki32_mw2` | `+59.6 %` | screened | screened |
| result tile 128, stage 32, one row tile | `nt128_ki32_mw1` | `+26.1 %` | screened | screened |
| stage 128, result tile 64 | `nt64_ki128_mw2` | `+44.1 %` | screened | screened |
| stage 32, result tile 64 | `nt64_ki32_mw2` | `+6.4 %` | screened | `+4.9 %` |
| swizzled shared tile instead of padding | `mw2_sw16_prefetch` | `+3.2 %` | screened | screened |
| four row tiles per wave | `nt64_ki64_mw4` | `+11.4 %` | screened | screened |
| split contraction, 2-32 slices | `pipesplit_*` | `+71 %` to `+283 %` | up to `+522 %` | up to `+1263 %` |

The best challenger is the deployed body itself (`pad8p` against its twin: `-0.98 % [-2.07, +0.11]`, `-1.33 % [-5.20, +2.69]`, `-0.47 % [-2.06, +1.15]`, all inconclusive), and every real alternative is `3-90 %` behind. The picture is consistent across the four axes that matter: a 64-column result tile keeps the accumulator set at `127 VGPR` and the shared tiles small enough for several resident waves. The 64-value stage balances barrier count against tile latency. The padded shared tile beats the swizzle on this pattern, and the packed prefetch hides the decode.

That closes the schedule space of this body for the key. The remaining idea is a different body: make the workgroup persistent over row blocks so the `1.15 MB` packed weight of one result tile is streamed from DRAM once instead of once per row block (`256 x 1.15 MB = 294 MB` at `M=32768`, against a `512 MB` activation). That is a scheduling redesign inside the pipelined tile - the activation fragments and accumulators still have to be re-established per row block - and it is the next step, not a knob.

### The hyper-connection dip is an L2 effect of the shape

The hyper-connection `(m,8192,256)` family is the one shape in this matrix that is non-monotonic in the row count: the deployed body reads `14.78/10.41/14.00` TFLOPS at `M=2048/8192/32768`, and the Q8_0 record shows the same dip in an unrelated body. One profiled run per row count, `rocprofv3` with `L2CacheHit VALUInsts LDSBankConflict`, isolates it:

| key | time (least perturbed) | L2 hit | per row-block time |
| --- | ---: | ---: | ---: |
| `(2048,8192,256)` | `0.587 ms` | `66.0 %` | `0.587 ms` |
| `(8192,8192,256)` | `3.201 ms` | `54.7 %` | `0.800 ms` |
| `(32768,8192,256)` | `9.422 ms` | `66.1 %` | `0.589 ms` |

The `M=8192` row runs `36 %` longer per row block than either neighbour, and it is the only row whose L2 hit rate drops - by eleven points, to `54.7 %`. The shape explains it: a workgroup covers 64 of the 256 written columns, so the gradient slab of one row block is read four times, and at `M=8192` the grid is 128 workgroups, which is more than the machine can hold at three workgroups per WGP, so dozens of distinct 2 MB slabs are live at once and the 32 MB L2 thrashes. At `M=2048` only eight blocks exist and all of them fit. At `M=32768` the grid is large enough that each slab is re-read by four co-scheduled tiles before it is evicted.

The knobs that could bound the live slab count are measured and lose: `mw4` costs `11 %` on this family, a launch-order swizzle that walks every output tile of one row-block supertile before moving on - the change that turns the same re-reads into L2 hits on the Q-B row of the Q8_0 record - costs `3.3-4.5 %` on all three row counts here, and a wider result tile is blocked by the accumulator budget (a 256-column tile is four times the accumulators). The row is therefore recorded as an L2-capacity effect of the shape, not a body defect.

### Backward is not decode-bound: the cross-type profile

One profiled run per type at `(8192,512,2048)`, the same counters:

| body | time | VALUInsts | L2 hit | LDS bank conflict |
| --- | ---: | ---: | ---: | ---: |
| Q4_K `pipea_nt64_ki64_mw2_pad8_prefetch` | `0.599 ms` | 3746 | `87.5 %` | `37.5 %` |
| Q6_K `pipea_nt64_ki64_mw2_pad8_prefetch` | `0.602 ms` | 3929 | `90.0 %` | `37.5 %` |

Two types whose packed payloads differ by `1.46x` in bits execute `4.9 %` different VALU instructions and take the same time, which is the mechanism behind the `1.00x` cross-type spread on the narrow rows: the backward decode is one byte-field extraction per value for every layout, so its cost is type-independent, and the deployed bodies are limited by the activation traffic and the stage structure instead. That is also why the stage-width sweep is a Q8_0-only lever: halving the stage changes the pipeline granularity and the LDS footprint, and only a type whose decode is free can spend the extra decodes.

### Re-verification of the QSA output row and the k=512 retune

The `(8192,2560,6144)` row read `19.323` TFLOPS in the previous revision, `1.61x` below the Q5_K and Q6_K bodies on the same configuration and the largest cross-type gap in the backward matrix. Re-measured at the pin it is `30.223` (`8.50 ms`) with its BF16 reference at `22.8` rather than the `12.8` the old ratio implies, so the old row was measured while the whole machine was about `35 %` slow: both arms dropped together and the ratio stayed normal, which is why nothing flagged it.

The table now carries the re-measured value, and the neighbouring `(2048,2560,6144)` row was re-measured in the same run (`32.50` against `32.79`). The lesson is recorded as a guard rather than a kernel finding: `tests/test_mmq_hip_deployment.py` now pins every ordinary key to a body of its own direction and quant type, and a cross-quant band check is the natural next instrument.

One key did move. The `(8192,2048,512)` row takes the prefetched padded tile instead of its plain twin, `17.31` against `16.91` (`-2.07 %`, `[-3.64, -0.48]`), and `(32768,2048,512)` keeps the prefetched body it already had. The k=512 family's other rows were re-checked and kept: the 128-column pipelined body that wins this shape on Q5_K and Q8_0 is screened out here (`+16.8 %` at `M=2048`), which is the same asymmetry this record already documents for the 128-column tile on the projection rows - Q4_K's superblock decode pays twice when the tile widens, where the byte-aligned types do not.

## Kernel implementation

Q4_K's payload is a 144-byte block: two 32-byte high planes, a 64-byte low plane and 16 bytes of scale metadata for `QK_K = 256` weights. The deployed bodies are the reusable pipelined tile (`csrc/ck/mmq_backward_pipelined.cuh`) on twenty-four of the thirty keys and the first redesign's padded `mt128_nt128_ki32_full_sw16` tile on the six whose shapes the pipelined screen did not cover.

The pipelined tile runs a 128-thread workgroup, a 64-value contraction stage, `n_tiles = 4` result columns of 16 per wave, 128-row result blocks (`mw2`) or 256-row ones (`mw4`), two shared tiles with one barrier per stage, register double-buffered activation fragments, and either the width-16 cooperative decode or the prefetched `uint4` form.

The catalog carries the six bodies these keys deploy and nothing else: the bounded tails and generic fallbacks the first screens measured are recorded here, not built.

## Optimization log

### Swizzle-only twins of the padded tile

The `_k4096` body carried `lds_padding = 8` instead of the LDS swizzle its `_k2048` and `_k512` siblings use, and the Q2_0 campaign showed the padding is the LDS cost while the swizzle is what actually breaks the decoded tile's bank pattern. Swizzle-only twins (`_k4096_sw8`, `_k4096_sw16`, both at 8 KiB rather than 10 KiB) were screened against it. Padding survives on the narrow contraction shapes (`(512,2560)` and `(640,2560)`, `0.97-1.01x` either way) and loses everywhere else: `1.064/1.058/1.075x` on `(6144,2560)`, `1.066/1.067/1.070x` on `(10240,2560)` and `1.040/1.066/1.074x` on `(2048,4096)` across `M=2048/8192/32768`.

The swizzle twin also beats the `_k2048` body that those two wide shapes deploy above `M=2048` (`1.044-1.053x` at `M=8192` and `32768`), so all nine wide-contraction keys now deploy `_k4096_sw16` and the Qwen4 and APEX GatedDeltaNet keys gain `4-7%` over the previous bodies. The A/B harness for this screen is `~/tmp/torch-ggml-ops/qwen4_fwd/bwd_final_decisions.txt` and the deployed-body confirmation is `bwd_deploy_confirm.txt`.

### Qwen tiled geometry

The first redesign replaced scalar 16x16 ownership with four wave32 waves, multiple accumulators, cooperative packed decode, and LDS-staged weights. The common retained geometry is 128x128/K32. Early global J64 and larger ownership alternatives lost reuse, parallelism, or residency.

Q4_K shape-specific controls retain padded vector local loads for query/narrow and a 16-BF16 XOR layout for shared down. Shared-down K512 is a distinct cost model and does not inherit the query layout.

### Padding and local-load experiments

Pre-layout Q4_K controls reported a repeated `79.2%` LDS-bank-conflict metric. Eight BF16 values of row padding changed the K32 stride from 64 to 80 bytes and improved query, narrow, and attention-output representative points, while shared down regressed:

| Shape | Unpadded | Padded | Decision |
| --- | ---: | ---: | --- |
| Query | 54.895 ms | 46.295 ms | retain typed padding |
| Narrow | 3.273 ms | 2.907 ms | retain typed padding |
| Attention output | 26.875 ms | 23.177 ms | retain typed padding |
| Shared down | 5.261 ms | 5.389 ms | reject padding for this body |

Explicit aligned fragment loads helped narrow Q3_K and attention-output Q4_K but regressed query Q4_K, Q5_K, and shared-down controls. Lower instruction count did not predict lower event time or LDS stalls.

### Pipeline and exact-shape work

The true two-buffer decoded-weight pipeline reduced aggregate wave cycles and wait/barrier stalls in the selected controls. It required a live-range repair after K64 reused addresses still needed by later WMMA pairs. The corrected handoff is exact at K32, K64, K96, and K512.

Exact-shape simplifications removed dead dimension loads, shortened address state, strength-reduced power-of-two strides, removed a fixed final `s_nop 7`, and normalized packed Q4 nibbles once per dword. These changes are resource-neutral or reducing and preserve the 40-byte ABI and output order.

### Pipelined tile on the narrow-result rows

The Q5_K and Q6_K records show the pipelined stage order paying where the result is narrow. The same body was built here at that geometry (`_pipea_nt64_ki64_mw4_sw16`) and screened against the deployed swizzle tile on three families at `M=2048` and `32768`: it wins on the QSA key/value rows (`1.12x` and `1.15x`), ties on the GatedDeltaNet `(2560,6144)` rows (`1.07x` at `M=2048`, `0.99x` at `32768`) and loses on the APEX-I-Mini `(8192,2048)` rows (`0.96x` and `0.92x`), so only the two measured QSA key/value rows took it at the time.

The screen covered one row-tile count on five shapes, and the losses it recorded belong to the 256-row block: the `M=2048` APEX loss is a grid that cannot fill from 256-row blocks, and the 128-row twin of the same body is what every record tuned after this one deploys. With both decode forms that twin takes twenty-three of these keys, `4-29%` ahead of the swizzle and padded tiles: `26-29%` on the shared-expert gate/up rows, where the 256-row prefetch twin is the fastest of the three, `13-26%` on the QSA output rows, `8-21%` on the QSA key/value rows, and `10-21%` on the query and GatedDeltaNet rows.

The QSA key/value row at `M=32768` and the shared-down and attention-output shapes outside the screen keep their first-generation bodies. The deeper three-tile rotation screened on Q2_0, Q4_0, IQ4_XS, Q5_K and Q8_0 loses here as well (`1.03-1.21x`), so two shared tiles stay.

The pipelined twins of the eight-column tile, at `sw8` and `sw16`, lose `1.03-1.39x` on all six points, and the eight-column tile pays a decode penalty the deployed `prefetch_packed` path does not.

### Prefetched decode on the pipelined tile

The pipelined QSA key/value rows used the width-16 group decode, which is what caps them against the deployed `prefetch_packed` bodies. Reading the payload planes as `uint4` before decoding closes that gap: the prefetched twin is `1.02x` and `1.00x` ahead of the group-decoding pipelined tile on those two rows, which now deploy it.

## Resources

The deployed pipelined bodies use `208 VGPR / 22 SGPR` at 16 KiB (`mw2`) and `216 VGPR / 22 SGPR` at 16 KiB (`mw4`), spill-free. The first-generation bodies kept for the shapes outside the pipelined screen use `222 VGPR / 20 SGPR / 10 KiB LDS` (`mt128_nt128_ki32_full_sw16`) and `220 VGPR / 16 SGPR / 8 KiB LDS` (`_k512`).

### Padding on the pipelined tile

The pipelined tile's layout was chosen when the tile was first built - sixteen-value swizzle chunks, no padding - and the chunk was later swept on this body without revisiting padding. The layout is now screened over every deployed dense-backward key: the padding twin of each deployed body (eight values of row padding, no swizzle) is timed against it at the key's own row counts, four repeats per block, and every screen winner is then re-timed at eight repeats over two blocks in both measurement orders, so a key moves only when the padding body wins in both directions.

Padding is not a general replacement for the swizzle. It wins where the resident grid is thin and the result is narrow - the `M=2048` rows and the 512- and 640-wide results - and loses on the wide results at the largest row counts, where the decoded tile's shared-memory traffic is high enough that the swizzle's bank pattern still pays.

The split is per key rather than per type: on this type eleven rows move, the largest group of any type: `14.4%` on the GatedDeltaNet `in_proj_z` eye at `M=2048`, `10.7%` on the narrow key at that row count, `8.0%` on the query row, and `4-6%` on the QSA key/value rows at `M=8192`, the narrow key at `M=8192`, the shared-expert gate/up rows and the remaining `M=2048` rows. The wide attention-output rows and the APEX GatedDeltaNet rows at `M=32768` keep their swizzled bodies.

A second layout round then screened three further combinations on every officially measured body - sixteen-value padding, four-value padding, and eight-value padding with an eight-value swizzle chunk - at the deployed row counts. Nothing survives the confirmation: each candidate measures within `1-3%` of the deployed tile in one measurement order and loses in the other, so all three are rejected and none is built. The layout neighborhood is closed at the combinations the deployment uses.

### Reassignment of the sub-parity rows

The tables' slowest rows were then revisited as a group. For every key whose ratio to BF16 sat at or below parity, each catalog body of the same type whose exact dimensions and tile geometry can express the shape was timed against the deployed body, four repeats per block, and every winner was re-timed at eight repeats over two blocks in both measurement orders. The pattern the screen found is systematic rather than specific: these families still ran first-generation tiles that the pipelined rollout never revisited for those particular shapes, so the fix is reassignment rather than a new mechanism.

On this type the shared-down `(M,512,2048)` rows were the worst in the matrix (`0.745x` and `0.789x` against BF16 at `M=8192` and `32768`), because their 2048-wide contraction ran the first-generation `_k4096` and `_k512` tiles. The pipelined four-column tile takes `M=8192` and `M=32768` (`32.8%` and `34.3%` ahead in both measurement orders, `16.4` and `19.0` TFLOPS against BF16 baselines of `15.2` and `16.6`), and `M=2048` keeps a single-tile body but takes the swizzled `_k4096_sw16` twin (`9.4%` ahead, `20.6` TFLOPS). The GatedDeltaNet `(10240,2560)` row at `M=32768` also moves from the group-decoding pipelined tile to the prefetched one (`1.8%`).

### The narrow-result shape is a shape cost, not a body cost

The shared-down family came out of the reassignment with the best body the catalog holds, but still `1.6x` behind its mirror (`(M,512,2048)` against `(M,2048,512)`), so the tile space around it was probed directly instead of assumed closed. The same padding-prefetch body was measured on both orientations at `M=32768` and gives `18.4` against `30.1` TFLOPS: with a 512-wide result the contraction is 2048 deep, so a block runs 32 stages for the same tile that the mirror clears in 8, and the grid is only 8 result blocks deep, so the resident set spans many more activation slabs.

Three further tiles were built and rejected against the deployed four-column, 64-value, two-row-tile body in both measurement orders: a 128-column tile at the same stage depth (`+17%` on the mirror and `+37%` on the narrow shape at `M=32768`, `+45%` at `M=8192`), the same tile with a 128-value stage (`+35%` to `+90%`), and 32-column tiles with eight and four row tiles (`+10%` to `+46%` on the narrow shape, up to `+316%` at the lower row counts).

Padding, swizzle, prefetching and the group decode were already screened on the family, and the single-row-tile and wider-stage directions are the two the earlier Q5_K and Q6_K screens had rejected as well. Every axis of the expressible tile space is therefore measured on this shape: width `2/4/8`, height `2/4` row tiles, depth `32/64/128`, both layouts, both decodes.

The deployed body is the optimum of that space, and the residual gap to the mirror is the price of a long contraction over a narrow result - the barrier wait at the pipeline sync is `29%` of issue slots on the narrow orientation against `13.6%` on the mirror, with the same instruction and byte mix per stage. Removing it would need a barrier-free decode that gives up the cooperative decode's fourfold sharing, i.e. a different data flow rather than another tile.

The same screen also closed the two knobs that had never been swept on this type's keys. The attention-output `(M,2048,4096)` family was the last one still on a first-generation tile - its record's layout screen had compared padding and swizzle within that family, never against the pipelined tile - and the pipelined four-column padding body takes all three row counts: `26.6%`, `15.0%` and `14.3%` ahead in both measurement orders, i.e. `34.2`, `29.4` and `29.5` TFLOPS at ratios `1.224-1.493x` against `18.3`, `23.6` and `24.5` before.

The traversal knob (`group_m = 0`) was built as twins of both the deployed and the pipelined bodies for the starved narrow-result `M=2048` keys. It loses there by `1.14x` and by `1.8-4.4x` at the larger row counts, so the M-grouped order stays everywhere except the 640-wide family where the earlier traversal screen deployed it.

### The cross-quant band check

The corrected row above was found by hand, so the check is now a script: `~/tmp/torch-ggml-ops/cross_quant_band.py` parses every dense record's results table, groups the keys two or more types share, and lists any row more than ten percent below the median of its neighbours. On the current tables it reports eighteen rows, and they separate cleanly into real gaps and things already explained:
- every Q6_K forward row (`-10` to `-15 %`), which is the decode-count gap this pass profiled and could not close without a decode rewrite.
- the backward `hc-up` and `hc-down` Q8_0 rows (`-11 %`), which are the eight-and-a-half-bit weight stream on a 256-wide result.
- the backward `(8192,2048,512)` Q8_0 row (`-10.5 %`), the shallow-contraction family where Q8_0 streams nearly twice the weight bytes of Q4_K with the same body family.
- the backward Q6_K head at `M=64` (`-11 %`), which is measured rather than stale: the Q5_K head at that chunk is unusually fast, not Q6_K slow.

None of the eighteen is an artifact of the kind fixed above. The harness now also reports the achieved clock per key (`clock_probe.report_achieved`, read from `pp_dpm_sclk`), because the pin only proves what was requested and the corrected row failed exactly that way.

## Evidence

Current measurement evidence for the table above:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_hcup_gm_v1.txt
~/tmp/torch-ggml-ops/prof/summary_hcup.txt
~/tmp/torch-ggml-ops/prof/summary_bwd_wide.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_reverify_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_k512_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_v2.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_v3.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_splitk.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_wide.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_sched.txt
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_r2.log
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k_r3.log
~/tmp/torch-ggml-ops/qwen4_fwd/bwd_q4k.py
~/tmp/torch-ggml-ops/qwen4_fwd/stats.py
~/tmp/torch-ggml-ops/hip_vs_baseline/pass11_ordbwd_qwen.json
~/tmp/torch-ggml-ops/hip_selection/           (per-key candidate campaign)
```

The original campaign evidence is:

```text
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb1_final_narrow_q5_25.json
~/tmp/torch-ggml-ops/mmq_bwd_qwen_post_db8_control_9.json
~/tmp/torch-ggml-ops/mmq_bwd_final_full_v3.json
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb0_folded_25.json
```

Additional retained Q4 controls include the generic/exact DeepSeek build bracket and the Qwen baseline matrix:

```text
~/tmp/torch-ggml-ops/mmq_bwd_baseline_primary_sequential.json
~/tmp/torch-ggml-ops/mmq_bwd_final_full_v3.json
~/tmp/torch-ggml-ops/mmq_bwd_qwen_qb1_final_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p1_generic_before_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p1_exact_25.json
~/tmp/torch-ggml-ops/mmq_bwd_ds4_p1_generic_after_25.json
```

Global J64, I128, broad K64, split-K, GSU, Stream-K, persistent workgroups, compiler-managed prefetch arrays, decoded-weight LDS caching, and universal swizzle policies are closed for the current Q4_K representation. The pipelined tile below supersedes part of that list for the keys it took: the activation prefetch, the swizzle-only shared tile and the stage overlap are deployed there, while global J64, I128, broad K64, split-K, GSU, Stream-K and the persistent-workgroup forms stay closed.
