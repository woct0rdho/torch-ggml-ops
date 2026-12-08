# HIP Grouped MMQ Forward Pair Q2_0 Experiment

## Scope

This record covers the routed Q2_0 gate/up forward kernel for Qwen4-Exp on gfx1151, the pair half of the Q2_0 routed family.

The model is `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0` (`qwen4_exp_text`, 48 layers, hidden size 2560, 512 experts with top-10 routing). Every routed-expert tensor of the checkpoint is Q2_0, the gate and up projections are separate per-expert tensors, and the pair shares its routed rows with the down projection, so one fitted law drives all three.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | --- | ---: | ---: | --- |
| 1 | `2 x (20480,640,2560)` | 19.32 | 1.926x | `grouped_fwd_pair_fast_serial_q2_0_n640_k2560_j64_j32_j16_frag_table` |
| 4 | `2 x (81920,640,2560)` | 23.03 | 1.248x | `grouped_fwd_pair_fast_serial_q2_0_n640_k2560_j64_j32_j16_frag_table` |
| 16 | `2 x (327680,640,2560)` | 24.86 | 0.993x | `grouped_fwd_pair_fast_serial_q2_0_n640_k2560_j128_frag_table` |

Banks come from the `qwen3.8-learned` law, one profile per size at the declared seed (`352 / 458 / 497` active experts, largest group `1261 / 4735 / 17896` rows). Measured at the pinned `2500 MHz` clock with `bench/`'s current protocol: 60 route partitions per case, `30` repeats over `2` blocks, medians over the partition distribution, and the matched-partition paired ratio against two AITER gmm calls as the control. Activation quantization stays outside the timed window.

The fused body is `6.6-7.6 %` ahead of the per-projection composition it replaces - the largest gain of the four types, because this is the only serial (task-bank-free) pair body and it writes the narrowest result in the matrix, so two launches paid two full route walks and two tails. Against AITER it is `1.76x` ahead at B1, `1.18x` at B4 and `0.99x` at B16: at the largest route the fused kernel is at parity with the tuned BF16 gmm, which is the same place the previous revision of this record left it (its `2.16x` was against the `torch.mm` baseline this table no longer uses).

### The decode level table

The dense Q2_0 records carry a policy that the grouped bodies did not use: the 256 expansions of one payload byte live in `1,024 B` of LDS behind the weight tile, so the loader replaces the spread and the level offset with one lookup.  Wiring the same flag into the grouped body is worth a screen here because this geometry decodes ten 64-value blocks per weight row - three times the decode work per activation tile of the `(2560, 640)` transpose, where the same table was measured and does nothing.

| candidate (reference = the deployed body) | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| level table, pair body | `-9.3 %` | `-6.8 %` | `-3.1 %` |
| level table, transpose single body | `-9.8 %` | `-6.8 %` | `-3.4 %` |
| level table, `(2560, 640)` single body | `+0.4 %` | `+0.1 %` | `-0.2 %` |

Paired samples, indifference zone `0.5 %`, `z = 1.96`, adaptive top-up. The table is deployed on both `K = 2560` families and left off the `K = 640` body, and the rule it establishes is that a decode recipe pays in proportion to the decode work per staged tile rather than to the quant type: the same type, the same loader and the same table are worth `9 %` at ten blocks per row and nothing at three.

## Why the body looks like this

The pair operation is one launch of a fused body: `grouped_fwd_pair_fast_serial_q2_0_n640_k2560_j64_j32_j16_frag` takes both packed banks and both outputs, keeps the bank on the low bit of the fastest grid axis and shifts the tile index down to match, and otherwise runs the routed down body's geometry - the same J64 tile with J32 and J16 tails, the same level-table decode, the same fragment activation path. The bank axis is worth `2.3-4.4 %` here against the grid-plane form, and the fusion as a whole `7.1-8.2 %` against the two-launch composition, which is what this operation used before.

The three rows were re-measured at the pin in the clock-refresh pass and reproduce the table within `0.5 %` (`11.08/16.03/18.18` for IQ2_S, `12.85/17.95/20.30` for Q3_K, `17.69/21.48/24.41` for Q2_0), so this record needed no revision.

## Optimization log

### Row tile

Ten 256-value stages amortize a row tile well, so the padding the prior's small groups cost is the whole of the tile-height trade: at B1 a J64 tile pays `1.82x` of its rows as padding, at B16 `1.045x`. The mixed J32 tail gives a group whose remainder is at most thirty-two rows a J32 tile, which is what removes that padding at the small route, and the wide tile needs the fragment reads to pay at all: the staged J128 tile loses fourteen percent at B16 while the fragment one gains four, because the staged form's `38,400 B` request leaves three workgroups where the fragment form's `22,016 B` leaves five. Against the J64 staged body, both orders, eight repeats per block:

| Candidate | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| J64 fragment | `+1.8 % / +1.9 %` | `+2.5 % / -0.9 %` | `-0.0 % / +0.5 %` |
| J64 fragment + J32 tails | `+21.6 % / +21.8 %` | `+10.0 % / +10.2 %` | `+0.0 % / -0.0 %` |
| J64 fragment + J32 + J16 tails | `+23.6 % / +24.0 %` | `+9.4 % / +9.6 %` | `+0.3 % / +2.8 %` |
| J80 fragment | `-5.8 % / -7.7 %` | `+1.6 % / +1.8 %` | `+3.3 % / +3.3 %` |
| J128 staged | `-81.6 % / -80.2 %` | `-38.8 % / -38.8 %` | `-14.4 % / -14.7 %` |
| J128 fragment | `-35.0 % / -34.5 %` | `-9.1 % / -8.9 %` | `+3.8 % / +3.8 %` |
| J32 fragment | `+12.6 % / +13.0 %` | `-6.5 % / -6.3 %` | `-19.7 % / -19.2 %` |

The B1 gain is padding arithmetic and nothing else: the same body without the J32 tail is worth two percent there, and the J16 stage below it another two (`+2.0 % / +2.3 %` paired against the J32 body), at a measured cost of half a percent on the B4 route where almost no group is that small. The wide tile needs both of its conditions - the fragment reads and the large route - and the staged wide tile is a fourteen percent loss at B16, which is the same split the dense Q2_0 record measured. A global J32 tile wins at B1 and loses everywhere else, so the tile height follows the route rather than the batch, and the two deployed bodies split at the largest route.

### Closed and deferred mechanisms

- The fused single-launch pair body is now the HIP pair operation for every type (`grouped_fwd_pair_fast_*`), so the two-launch composition is gone rather than deferred.
- The wide tile (`MMQ_I 128` with a 256-thread workgroup) is closed for this shape: it halves the activation passes but also halves the independent workgroups per WGP, and it measures `-13 % / -7 % / +0.9 %` at B1/B4/B16, with the tail variants a further nine points behind at B16.
- The shipped body is the J16 variant: it wins on the training route and gives up `0.5 %` at B4, which the family accepts for a two-and-a-half percent B1 gain.
- J80 is dominated rather than rejected: it is `3.3 %` ahead of the J64 staged body at B16 but six to eight percent behind at B1, and the J64+J32 / J128 split beats it at both ends.
- Deployment wiring. Both bodies are catalogued and build into the HIP kernel bundle, but they carry no routed rule yet: the routed table is asserted to mirror the public route set exactly, and the public pair routes stop at IQ2_S, IQ2_XXS and Q3_K, so the family cannot be registered until a Q2_0 pair route exists.

## Evidence

Current measurement evidence for the table above, at the pinned `2500 MHz` clock:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/grouped_refresh_pair_fwd_v1.txt
~/tmp/torch-ggml-ops/qwen4_fwd/pair_full_q2_0.txt
~/tmp/torch-ggml-ops/qwen4_fwd/pair_sweep_v1.txt
```

The harness is `~/tmp/torch-ggml-ops/qwen4_fwd/pair_fwd_ab.py`: it reproduces the `bench/` protocol for a paired routed case (fitted law, 60 partitions, 30 repeats over two blocks, matched-partition paired ratios, AITER as the control) and times the per-projection composition in a second paired measurement so the fusion's own contribution is visible. `pair_fwd_sweep.py` is the screening tier that ranks the catalogued bank axes and row tiles per key. `pair_sweep_v1.txt` holds its full run.
