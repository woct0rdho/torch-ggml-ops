# HIP Grouped MMQ Forward Q2_K Experiment

## Scope

This record covers the routed Q2_K down kernel for DeepSeek.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`: DPM pinned with `gpu_clock.sh fixed 2500` and EC performance mode, restored to `dynamic` after the run. The achieved level is read from `pp_dpm_sclk` per case and was `2450-2500 MHz`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | ---: | ---: | ---: | --- |
| 1 | `(12288,4096,2048)` | 11.33 | 1.987x | `grouped_fwd_serial_q2_k_n4096_k2048_j32_j16` |
| 4 | `(49152,4096,2048)` | 13.04 | 1.078x | `grouped_fwd_serial_q2_k_n4096_k2048_j32_j16` |
| 16 | `(196608,4096,2048)` | 13.35 | 1.058x | `grouped_fwd_serial_q2_k_n4096_k2048_j32` |

The B1/B4 bodies are the mixed J32/J16 and J32 variants. They trail their uniform-route control by `9%`/`4%`, and B16 is level (`0%`). The B4/B16 gap remains repeated Q2_K scale/minimum reconstruction and limited N64 reuse against predecoded BF16 weights. Flagged prior-sensitive at B1: the J32/J16 routing threshold may need a learned-route retune.

## Issue-mix and ablation measurements

### Dynamic LDS request

The compact weight tile halves the stride of the shared layout, and the deployment helper priced the request from the full stride: the kernel asked for `30,336 B` while its body addresses `14,976 B`, which left it four workgroups per WGP where its register budget allows six. Requesting the footprint instead is a pure occupancy change with the identical code object:

| Route | request `30,336 B` | request `14,976 B` | delta |
| --- | ---: | ---: | ---: |
| B1 (`12288`) | 18.674 ms | 17.293 ms | `+7.4 %` |
| B4 (`49152`) | 61.973 ms | 59.924 ms | `+3.3 %` |
| B16 (`196608`) | 251.355 ms | 244.662 ms | `+2.7 %` |

The deployment helper now takes the compact stride from the kernel's own tile shape, and the same fix is what any future compact kernel needs.

The fragment-order activation reads that pay on Q2_0 and IQ2_S do not transfer to this type: its workspace uses the `F16_D2S6` metadata layout, whose per-token header covers twice the values per entry, and the fragment body reproduces neither the values nor the plane geometry. The staged form stays.

The deployed `grouped_fwd_serial_q2_k_n4096_k2048_j32` route for `(196608, 4096, 2048)` was profiled with PC sampling and PMC counters (`~/tmp/torch-ggml-ops/mmb_probe/pcs_q2k_gfwd/`). Samples with an issued instruction are `38%` of the total (`62%` find none available), the issued mix is `33.8%` mixed-precision FMA, `18.7%` int-to-float conversion, `20.0%` register moves, `5.8%` masked moves and `2.2%` shared loads, and the stall reasons are `ARBITER_NOT_WIN` `26.2%`, `BARRIER_WAIT` `18.5%`, `WAITCNT` `18.2%`, `ALU_DEPENDENCY` `18.2%` and `ARBITER_WIN_EX_STALL` `17.5%`.

The counters report `321.0G` `VALU` instructions and `24.7G` shared-load instructions over `167.6G` busy cycles, i.e. `0.48` `VALU` per busy cycle and about half of the machine's issue capacity, so the kernel is neither issue-saturated nor `VALU`-saturated even though its instruction mix is dominated by decode and epilogue arithmetic.

Four ablations were then built from the same rendered source with the same flags. Each is wrong by construction, so only the timing is meaningful:

| variant | time | against unmodified |
| --- | ---: | ---: |
| unmodified | 254.3 ms | 1.000x |
| per-element epilogue replaced by an integer sink | 255.9 ms | 0.994x |
| packed-weight global loads removed | 256.0 ms | 0.995x |
| activation global loads removed | 239.6 ms | 1.069x |
| loader decode replaced by the raw words (loads and stores kept) | 252.0 ms | 0.992x |
| `__launch_bounds__` min-blocks raised from 2 to 3, 4 and 6 | 256.0-256.8 ms | 0.997-0.994x |

The epilogue ablation is a ceiling rather than a removal, and it says that replacing about half of the issued instructions with an integer chain buys nothing, while the dense Q8_0 body shows the same replacement can even be `20%` slower. The packed-weight loads are a clean ceiling and they are free as well. Only the activation loads move the needle, at `6.9%`, and that is consistent with the tiling: every activation element is read once per output tile, so this key re-reads each activation element 128 times through L2.

Raising the launch-bounds minimum from two to six workgroups per unit changes nothing, so the kernel is not occupancy limited either. Its remaining levers are therefore structural, in the tiling that determines how often the activations are re-read, rather than in the instruction mix that the profile shows.

## Activation-side tiling

The ablations above are the reason this campaign stopped trusting instruction counts: a body can be far above the non-matrix instruction budget and still not improve when those instructions are removed, so each ablation here is read as a ceiling on the mechanism it removes before anything is implemented.

The activation-load ablation is the only clean ceiling this body has (`1.069x` with the activation global loads removed), and it is a property of the tiling rather than of the instruction stream: each activation element is re-read once per output tile, `128` times for this key. Widening the weight-row tile from `I = 64` to `I = 128` would halve that, but the shared memory grows to `54.6 KiB`, which drops the kernel to one workgroup per compute unit and costs more than the `6.9%` it recovers.

Keeping the two workgroups by halving the staged k width instead (stride `100 -> 50` at `I = 128`) holds the same `29.6 KiB`, but it changes three coupled things at once - the staged k width in the loader, the `k00` walk in the vector dot, and the k iterator plus `blocks_per_weight_row` in the caller and its launcher - which is not worth a `6.9%` ceiling. The activation-side avenue is therefore closed by budget rather than by measurement.

The residual this body carries is representation cost: repeated packed scale and minimum reconstruction, and each activation element's reuse distance. Only a different payload or scale-preparation layout would change that, and no lossless form of it has been tried.

The table was refreshed at the pin in this pass, because the previous revision was measured before the clock state was verified. It read `12.08` TF / `1.934x`, `13.14` TF / `0.978x`, `13.34` TF / `0.861x` for the three rows. The control is AITER's current tuned entry, so part of the movement in the ratio column is the control's table rather than this kernel.

## Optimization log

### Exact geometry and decode

The generic grouped baseline used narrow N16/K16 ownership. Exact Q2_K M64/M128 and J32 geometry increased N reuse and removed much of the serial overhead. Width-16 decode shares each scale/min group and packed shift across natural value groups.

Reduction unroll U2 improved all B4 routes but regressed B1 and one B16 boundary point, so it remained a bounded kernel variant. U4 lost to U2 by `1.2-4.3%`. A valid N128/U1 kernel compiled at 255 VGPRs but lost every B16 route by `1.18-4.18%`. N128 was rejected.

The retained Q2_K bodies use `208 VGPR / 38 SGPR / 4096 B LDS` for the regular J32 body and `213 VGPR / 43 SGPR / 4096 B LDS` for the J32/J16 mixed body. The exact B4 mixed kernel reached `1.0227x` in search and `1.0247x` in disjoint confirmation, with minimum learned/hash gains `1.0169x/1.0173x` and minimum kernels `0.9998x/0.9996x`.

### B4 mixed tail

The existing J32/J16 body was measured at exact B4 aggregate rows `R=49152`. The longer confirmation improved the selected body by `1.0247x`. Minimum learned/hash prior gains were `1.0169x/1.0173x`, and minimum mandatory kernels were `0.9998x/0.9996x`.

The coefficient-only campaign found no benefit from row tasks: Q2_K already exposes 32 N workgroups per expert and thousands of total workgroups, while row tasks would not remove rounded tail arithmetic.

### Compact single-stage weight tile

The weight tile now holds one 128-value stage per row - 32 quant ints plus that stage's eight 16-value scale/minimum pairs - instead of a whole 256-value block, so the two stages of a k block share one footprint and the per-row stride drops from `100` to `40` ints. The dynamic LDS of the J32 body falls from `30,336` to `14,976` bytes, which lifts the resident workgroups per WGP from four to eight. Everything else (decode width, tail bodies, activation staging) is unchanged.

Under the benchmark protocol the three batches gain `4.0-4.5%` (`11.12`/`12.41`/`12.54` TFLOPS against `10.65`/`11.85`/`12.04`), and the within-tree A/B is `5-8%`. A narrower row stride alone (`80` ints, the minimum the plain layout allows) is neutral, so the gain is not simply occupancy: this family is instruction-bound, which is also why the activation prefetch and row-task ownership were rejected here.

### Bottleneck attribution

Stochastic PC sampling of the deployed J32 body at B16 puts `64%` of samples on vector ALU work (`24.9%` epilogue math, `19.6%` other VALU, `14.7%` half-to-float conversion, `4.0%` shifts), against `11.5%` LDS loads, `10.4%` barriers and `4.5%` WMMA, with `ARBITER_NOT_WIN` (`37.5%`), `ALU_DEPENDENCY` (`22.8%`) and `ARBITER_WIN_EX_STALL` (`19.3%`) as the leading stalls. The body is issue-bound on vector ALU, not limited by the matrix unit or by LDS capacity.

A static census of one k-block dot region (`637` instructions) confirms the shape of the cost: `224` fused multiply-adds, `96` int-to-float conversions, `133` register moves, `33` selects, `34` LDS accesses and `12` WMMA instructions. The twelve WMMA instructions carry all of the arithmetic. Everything else is epilogue and glue. Removing the accumulator setup and scale application would therefore matter far more than any change to the tile geometry.

Measured against that model and rejected: hoisting the round-trip metadata decode out of the `j0` loop is neutral (`-0.2%` to `-0.8%`, the compiler already keeps the decode in registers), full unrolling of the `k01` loop is much worse (`-47%`, register pressure. The bounded `#pragma unroll 4` is required), and the redundant barrier that the compact tile had placed in front of the second weight stage was removed as a cleanup with no measurable change.

The remaining leads are all in the epilogue: keeping all eight sub-block activation sums so the `Cm` correction path disappears, and the accumulator register-group shuffles that account for most of the register moves.

LDS bank conflicts were probed directly by padding the compact weight tile: the stride of `40` ints rotates over four bank groups for the sixteen rows a warp reads, `44` and `52` rotate over eight, and `48` collapses to two. The measured order follows the model (`48` loses `10%`, `44`/`52` gain `1.4-1.6%` at B1) but the gain is inside the run-to-run spread at B4/B16, so no stride change was kept. Bank conflicts are real but they are not the lever: the same census shows the twelve WMMA instructions of a k-block dot region carrying all of the arithmetic.

### Learned-route retune

The flagged prior-sensitive batches were re-swept under the learned route law: J bodies of the same geometry (J16, J32, J64, J80, J128), adaptive J cascades (64/32/16 by remaining rows), 8-wave workgroups with the J tile split across two warp groups, and a compact single-stage weight tile that halves the LDS footprint.

What the measurements show for this kernel family:
- The limiting resource is the number of independent workgroups resident per WGP, not the wave count. Reserving more dynamic LDS on one fixed body costs `15%` at four to three resident workgroups and `40%` at four to two, and a J32 body with a fifth workgroup gains about `11%`. Doubling the waves per workgroup (8-wave, J-split) changes nothing because the waves inside a workgroup stay phase-locked by the barriers.
- The kernel is not barrier- or traffic-bound: removing the barriers saves `2%`, and removing the activation or weight global loads (keeping the LDS stores) saves `22%`/`4%`.
- The scale/minimum epilogue is latency filling, not waste. Replacing its FMAs with a bare accumulate makes the body `1.8x` slower because nothing covers the WMMA and LDS latency any more.
- Masked rows of a large J tile cost much less than the per-tile weight decode: adaptive cascades, J16 and J128/J80 bodies all lose to the plain J32 (small routes) and J64 (large routes) bodies.
- The compact single-stage weight tile fits half the LDS, but the extra per-stage loader calls cancel the occupancy gain at the same J.

Still open after this round: keeping all eight sub-block activation sums in the tile so the `Cm` correction path and its selects disappear, the accumulator register-group shuffles that dominate the register-move count, a compact single-stage tile for the IQ2_S bodies (measured and rejected here), and a swizzled activation tile with matching dot addressing for the `14%` LDS bank-conflict share.

### Activation prefetch

The activation stream was the next target: staging the second activation plane in registers before the first dot and storing it afterwards costs `1-2%` on this family, so the Q2_K kernels keep the `prefetch_activation` knob off. Their decode-bound instruction stream leaves no slack for the staging registers to fill, unlike the three Qwen families where the same change is worth `1.6-3.2%` at B1/B4. Row-task ownership of the `n4096k2048` shapes was not pursued further because the single-projection row-task bodies already lose on the Qwen shapes that share the tiling.

Measured instructions are `34%` of issue slots and WMMA is about `8%` of sampled stalls (VALU `52%`, barriers `14%`, LDS `10%`), so the remaining limit is the tile load, decode and LDS-store stream rather than the matrix unit.

The deployed mixed J32/J16 (small routes) and J32 bodies remain the fastest. The J64 body is `2x` slower and J16 loses to the mixed tail.

## Evidence

Current measurement evidence for the table above:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/grouped_refresh_single_v1.txt
~/tmp/torch-ggml-ops/grouped_fwd_current/pass13_fwd_deepseek_default.json
~/tmp/torch-ggml-ops/grouped_fwd_current/pass13b_fwd_deepseek_default.json
```

The original campaign evidence is:

```text
~/tmp/torch-ggml-ops/grouped_mmq_fwd_deepseek_prior_retuned_final_9.json
~/tmp/torch-ggml-ops/grouped-fwd-all-confirm/deepseek_q2_down_mixed_b4_search_25.json
~/tmp/torch-ggml-ops/grouped-fwd-all-confirm/deepseek_q2_down_mixed_b4_confirmation_25.json
~/tmp/torch-ggml-ops/profile-grouped-fwd-20260812/deepseek_q2k_down_b16_packed_v2/trace_results.db
~/tmp/torch-ggml-ops/profile-grouped-fwd-20260812/deepseek_q2k_down_b16_aiter/trace_results.db
```

The remaining Q2_K loss is packed decode and instruction pressure. Another broad N/tail sweep is closed.

The counter-qualified profile behind this attribution is:

```text
~/tmp/torch-ggml-ops/profile-grouped-fwd-20260812/deepseek_q2_b16_profile_summary.md
~/tmp/torch-ggml-ops/profile-grouped-fwd-20260812/deepseek_q2k_down_b16_packed_v2/trace_results.db
~/tmp/torch-ggml-ops/profile-grouped-fwd-20260812/deepseek_q2k_down_b16_aiter/trace_results.db
```
