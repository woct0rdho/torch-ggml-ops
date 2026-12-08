# HIP Grouped MMQ Forward Q4_K Experiment

## Scope

This record covers the routed Q4_K down kernel for Qwen on gfx1151.

Every row below is measured at the clock state required by `~/ComfyUI-FeatherOps/docs/gfx1151_benchmark_clock.md`: DPM pinned with `gpu_clock.sh fixed 2500` and EC performance mode, restored to `dynamic` after the run. The achieved level is read from `pp_dpm_sclk` per case and was `2450-2500 MHz`.

## Final kernel result

| Batch | Logical shape `(R,N,K)` | HIP TFLOPS | HIP/AITER GMM | Kernel |
| ---: | ---: | ---: | ---: | --- |
| 1 | `(16384,2048,512)` | 16.83 | 1.678x | `grouped_fwd_serial_q4_k_n2048_k512_j32` |
| 4 | `(65536,2048,512)` | 21.43 | 1.381x | `grouped_fwd_serial_q4_k_n2048_k512_j64` |
| 16 | `(262144,2048,512)` | 23.48 | 1.282x | `grouped_fwd_serial_q4_k_n2048_k512_j64` |

The small-route batch now uses the pure J32 body: it removes masked rows and fits a fifth workgroup per WGP, which is worth `5-10%` at B1. B4/B16 keep the J64 mixed-tail body, which is level with the uniform-route control at B16 (`4%`). The B4/B16 residual remains packed scale/minimum reconstruction against predecoded BF16 weights. Flagged prior-sensitive at B1/B4.

The table was refreshed at the pin in this pass, because the previous revision was measured before the clock state was verified. It read `18.30` TF / `1.595x`, `23.30` TF / `1.230x`, `24.42` TF / `1.077x` for the three rows. The control is AITER's current tuned entry, so part of the movement in the ratio column is the control's table rather than this kernel.

### The structural knobs are closed

The int8 forward path was screened against every structural lever the body exposes, at the pin, with paired statistics (indifference zone `0.5 %`, `z = 1.96`, adaptive top-up). The reference is the deployed body of each family.

| knob | what it changes | Q4_K B16 | Q5_K B16 | IQ2_S B16 |
| --- | --- | ---: | ---: | ---: |
| `j_tiles = 2` | one decoded weight stage serves two row tiles | `+0.5 %` | - | `+0.3 %` |
| `j_tiles = 4` | same, four row tiles | `-0.1 %` | - | `-0.0 %` |
| `half_stage` | half a weight block staged per barrier, half the shared request | `+1.2 %` | `+1.5 %` | - |
| `wide_tile` (`I = 128`) | double the weight-row tile, half the activation re-reads | `+14.6 %` | `+11.1 %` | - |
| `hoisted_epilogue` | activation metadata hoisted out of the column loop | `+0.0 %` | `-0.5 %` | invalid |
| `staged_epilogue` | write-back through a scratch tile | `+0.1 %` | - | `+0.1 %` |

Nothing moves. Halving or quartering the weight decode per output is worth nothing, and the same is true of halving the shared request, which is the occupancy lever. The bodies are therefore not decode-throughput or occupancy-limited. That matches their own profiles: `62-71 %` of samples have no instruction available, so the limit is exposed latency in the staged load and the epilogue, not the work those instructions represent. The two knobs that are large are the two that change volume per output element and the tile aspect (`wide_tile` doubles the weight tile and loses `11-15 %`), and neither direction has an untried variant.

Two further knobs that no deployed body carries were measured and are closed: the register weight-payload pipeline (`MMQ_WEIGHT_PIPELINE`, one and two blocks ahead) reads `-0.6 %` to `+0.1 %` on this body and `+1.6 %` to `+2.7 %` on the IQ2_XXS pair, and the SRAM stride pad is not wired for a routed body at all - it moved the loader's stride but not the fragment reader's, and the screened body timed `0.0 %` different while reporting an error of `0.3` against the reference. `ForwardConfig` now refuses the pad outside the dense kind.

One more storage-class experiment is closed with numbers: the IQ lookup tables (`iq2s_grid` is `1,024` eight-byte entries) live in global memory, and moving them to the constant bank through a macro-gated storage class reads `-0.1 %` on this body, `+0.0 %` on the IQ2_XXS pair and `-0.0 %` on the IQ2_XXS backward pair. The decode's table lookup is therefore not a memory-path cost that the cache already hides. The dependency it creates is what the earlier ablation priced.

The `hoisted_epilogue` arm for IQ2_S is worth recording as a hazard: the hoisted targets for the sixteen-value layouts read the activation metadata themselves, so pairing them with a fragment-activation workspace decodes the wrong scales. The body runs `3.3x` faster and its output error is `1.0` against the dequantized product, which is exactly the kind of number that a timing-only screen would promote. `ForwardConfig` now refuses the combination.

### Mixed-tail retune

The routed forward bodies end an expert with one partial row tile, and the J64 body can run that tail either as a masked J64 tile or as a J32 tile. The rule is a catalog field (`mixed_j32_tails`, `mixed_j32_limit`, `mixed_j32_loop`, `mixed_j16_tails`), so the whole space is data. Screened with paired statistics (reference = the deployed body. Indifference zone `0.5 %`, `z = 1.96`):

| candidate | B1 | B4 | B16 |
| --- | ---: | ---: | ---: |
| J32 tail loop over the whole tail | `-0.2 %` | `-0.4 %` | `-0.4 %` |
| J32 tail loop, Q5_K body (no tail rule before) | - | `-1.7 %` | `-0.9 %` |
| J32 tail loop, Q4_K body | - | `-0.4 %` | `-1.5 %` |
| threshold tightened to 24 rows | `+2.7 %` | `+2.0 %` | `+0.7 %` |
| unconditional single J32 tail | - | `-0.2 %` | `-0.9 %` |
| J16 last tile | `+112 %` | `+36 %` | `+9 %` |
| J32 tail loop on the Q2_0 `K=2560` body | `+8.7 %` | `+3.0 %` | `+2.8 %` |

Two things are established. The J16 tile is unusable at this width - the block keeps 128 threads and serves 16 rows, so the decode is amortised over a quarter of the rows - and this family's own `mixed_j16_tails` rule, which the Q2_0 body carries, is a loss there too (`+2.8 %` to `+8.7 %` for the loop that uses it). The J32 tail loop is worth `0.4-1.7 %`, and at that size the two protocols here disagree: the paired screen reads `-1.7 %` at B4 for the Q5_K body while the public single-arm refresh of the same body reads `20.47` against `20.63` TFLOPS (`-0.8 %`, opposite sign). A `1 %` effect is below what the single-arm protocol resolves on this part, so the loop is not deployed. The field stays, the measurement is recorded, and the deployed bodies keep the rule they had.

## Optimization log

### Mixed J32 tails

A bounded J64/J32 tail body was promoted at aggregate rows `R=16384` and `R=65536`. Weighted search/confirmation gains were `1.0591x/1.0828x` at B1 and `1.0243x/1.0279x` at B4. B16 retained the pure J64 tail after its confirmed movement was only `1.0124x` in the final campaign.

The pure J32 B4 typed probe was resource-clean but reached only `0.8970x` weighted prior speedup and `0.8466x` on the worst synthetic control, so it was rejected. The mixed tail is a bounded kernel mechanism, not a universal J32 replacement.

### Geometry campaign

The coefficient-only campaign screened exact J values, row-task alternatives, linked tail fields, decoder width, LDS layout, and bounded prefetch. Q4_K retained J64 with the measured J32 tails. Broad row-task geometry and inactive-M policies were not promoted for this forward body. The retained Q4 path uses width-16 decode and a Q4-specific LDS arrangement.

### Balance and decomposition screen

Each routed expert's rows are walked serially, so the largest expert sets each launch's length. A device row-task body was built for `n2048_k512_j32` and `j64` and measured on identical prepared inputs. It was removed rather than deployed. Its timings were mixed at best: `+3-4%` at B16 for Q4_K/Q5_K (`24.42 -> 25.32` TFLOPS for Q4_K), and `3-45%` slower at B1 and B4, with Q2_K collapsing to `0.55x` at B4/B16, so the balance mechanism has no headroom here.

Reduction and column splits were not pursued. The forward output is `rows x 2048` bf16, so an f32 partial round trip costs 3.2-6.4 GB per pass against a 22 ms multiply at B16, and the packed weight decode dominates per-block work rather than parallelism.

### Loop-invariant weight decode

The row-tile inner loop (`ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma`) re-reads and converts the weight scale/minimum pair `x_dm[i*sram_stride + k0/QI8_1]` for every one of the J row tiles, although the pair depends only on the mini tile element and the contraction block. Two ways of decoding it once per block were built and measured against the deployed body on identical prepared inputs (same packed banks, same Q8_1 activation workspace, same route bank), with `VALUInsts` and `LDSBankConflict` for attribution.

| build | VALUInsts per launch | LDS bank conflicts | B16 time |
| --- | ---: | ---: | ---: |
| deployed | 1,358,520 | 13.5% | 21.36 ms |
| decoded pairs hoisted into registers | 1,358,520 | 13.5% | 21.34 ms |
| decoded pairs staged in LDS | 1,424,550 | 38.9% | 91.7 ms |

- Registers: the pairs cannot stay live. The first build without loop pinning spilled instead of hoisting (`256` VGPR, `1515` spills, 4124 byte private segment, `5814 -> 17698` static instructions) and ran `4.4x` slower. Pinning the contraction loop with `#pragma unroll 1` restored `237` VGPR and no spills, and the `VALUInsts` count is then identical to the deployed body, i.e. LLVM rematerialises the decode per use rather than keeping it live. The kernel already owns `237` of the `256` VGPRs a thread can own and the accumulators alone are 64 floats, so there is no room for a per-lane copy. Forcing it would need an opaque register barrier, which is the spilling case measured above.
- LDS: staging decoded pairs per half wave (all 16 lanes of a half wave need the same pairs, so the staging area is only 512 bytes) removes the conversions but adds a staged read per use and cannot use a 64 bit read while the staging is volatile, which the compiler requires to stop it from promoting the values into registers again. The result is `+4.9%` more VALU instructions and `13.5% -> 38.9%` bank conflicts, and `4.3x` slower at every shape.
- The unroll pin alone is within run-to-run noise across all twelve grouped-forward shapes (largest movement `+3.1%` at Q5_K B16, others `+-1.5%`), so it was not deployed either.
- J64 beats J32 on every down shape and quant (`25.7` against `24.1` TFLOPS at B16 for Q4_K), so the tile size is not the lever.

Conclusion: the packed weight decode of this body is closed for the current tile shape, with dynamic evidence rather than inference. Any further decode work needs a structure whose accumulators cost less than 64 f32 per lane, which means splitting the contraction across workgroups and paying the partial round trip that the earlier split-K screen already rejected for these shapes.

The measured Q4 residual is repeated packed scale/minimum reconstruction rather than cache misses or high LDS stalls. Wider ownership, broad swizzles, two-LDS decoded-weight caches, split-K, Stream-K, persistent groups, and direct-to-LDS forms are closed.

The early Q4 redesign moved a representative B1 point from `6.874 ms` to `2.842 ms`. Exact full-row and bounded-tail specialization later moved it to `1.599 ms`. The retained Q4 row-task body is `242 VGPR / 46 SGPR`. These measurements explain the accepted tiled/tail mechanism without replacing the final matrix above.

### Learned-route retune

The flagged prior-sensitive batches were re-swept under the learned route law: J bodies of the same geometry (J16, J32, J64, J80, J128), adaptive J cascades (64/32/16 by remaining rows), 8-wave workgroups with the J tile split across two warp groups, and a compact single-stage weight tile that halves the LDS footprint.

What the measurements show for this kernel family:
- The limiting resource is the number of independent workgroups resident per WGP, not the wave count. Reserving more dynamic LDS on one fixed body costs `15%` at four to three resident workgroups and `40%` at four to two, and a J32 body with a fifth workgroup gains about `11%`. Doubling the waves per workgroup (8-wave, J-split) changes nothing because the waves inside a workgroup stay phase-locked by the barriers.
- The kernel is not barrier- or traffic-bound: removing the barriers saves `2%`, and removing the activation or weight global loads (keeping the LDS stores) saves `22%`/`4%`.
- The scale/minimum epilogue is latency filling, not waste. Replacing its FMAs with a bare accumulate makes the body `1.8x` slower because nothing covers the WMMA and LDS latency any more.
- Masked rows of a large J tile cost much less than the per-tile weight decode: adaptive cascades, J16 and J128/J80 bodies all lose to the plain J32 (small routes) and J64 (large routes) bodies.
- The compact single-stage weight tile fits half the LDS, but the extra per-stage loader calls cancel the occupancy gain at the same J. Re-measured on the current tree (activation prefetch enabled, staged-barrier redundancy removed) it is still inside the run-to-run spread: `+0.8%`/`+1.1%`/`-2.8%` for Q4_K and `+0.8%`/`-0.5%`/`-2.9%` for Q5_K at B1/B4/B16, against a `0.7%` spread between two builds of the identical deployed body. The LDS saving is real (`28,928` to `18,688` bytes, four to seven resident workgroups) but this family does not convert occupancy into time.

Still open after this round, in measured-payoff order: a swizzled activation tile and matching dot addressing to remove the `14%` LDS bank-conflict share (every 16-byte-aligned row stride this layout allows still conflicts, so this needs a layout change rather than padding), a permute-based nibble expansion for the decode-bound Q2_K bodies, and the I=32 tile that trades activation reuse for a smaller LDS footprint and a higher resident-workgroup count. The activation tile copy is closed: its 128-bit vectorised form is neutral, and the register prefetch above already covers the load latency.

### Activation fragment reads

The fragment-order activation reads that pay on Q2_0 and IQ2_S were screened on the deployed Q4_K bodies per route, both orders, rotating route banks: the fragment twin of the J64 body loses `9.0 % / 1.3 % / 5.3 %` and the twin of the J32 body `-5.6 % / -2.5 % / -6.4 %` at B1/B4/B16. Q4_K's decode is cheap enough that the sixteen scattered 32-byte groups per load cost more than the coalesced LDS tile they replace, which is the same conclusion the dense Q8_0 screen reached.

### Activation prefetch

The ablation that removed the activation global reads (keeping the LDS stores) was worth about a fifth of the runtime, so the next retune overlapped that latency instead of shrinking the copy: the second activation plane of each k block is now loaded into registers before the first dot and only stored to LDS after it.

Within one build tree the staged body is `1.9%` faster at the largest batch and `2-3.5%` faster at the smaller ones. Under the benchmark protocol the three Qwen families gain `1.6-3.2%` at B1/B4 and are neutral at B16, where the groups are large enough that the serial row-tile loop already covers the load latency. The DeepSeek Q2_K bodies keep the knob off: their decode-bound instruction stream has no slack to fill, and the staging registers cost `1-2%`.

Two neighbouring ideas were measured and rejected on the same route banks: a 128-bit vectorised activation copy is neutral (so it is the load latency, not the copy instruction count, that matters), and row-task ownership of the `n2048k512` shapes loses at B16 (`+2.2%` for Q4_K, `-2.4%` for Q5_K, `-8.9%` for IQ2_S) because one workgroup per J tile pays the per-workgroup setup that the serial row loop amortises.

Measured instructions are `34%` of issue slots and WMMA is about `8%` of sampled stalls (VALU `52%`, barriers `14%`, LDS `10%`), so the remaining limit is the tile load, decode and LDS-store stream rather than the matrix unit.

The small-route batch now runs a pure J32 body (`grouped_fwd_serial_q4_k_n2048_k512_j32`, 24,192 B LDS) while the J64 mixed-tail body stays for the larger batches. J80 loses at every row count.

## Evidence

Current measurement evidence for the table above:

```text
~/tmp/torch-ggml-ops/qwen4_fwd/grouped_refresh_single_v1.txt
~/tmp/torch-ggml-ops/grouped_fwd_current/pass13_fwd_qwen_default.json
```

The original campaign evidence is:

```text
~/tmp/torch-ggml-ops/grouped_mmq_fwd_qwen_prior_retuned_final_9.json
~/tmp/torch-ggml-ops/fwd-dispatch-screen/qwen_iq2s_j32_b4_9.json
~/tmp/torch-ggml-ops/fwd-dispatch-screen/qwen_iq2s_j32_b4_25.json
~/tmp/torch-ggml-ops/grouped-fwd-all-confirm/qwen_q4_down_bounded_mixed_search_25.json
~/tmp/torch-ggml-ops/grouped-fwd-all-confirm/qwen_q4_down_bounded_mixed_confirmation_25.json
```

The next meaningful Q4_K experiment must reduce packed scale/minimum decode or change the weight representation.

The final campaign also retained the shared grouped-forward kernels and exact-key resource evidence:

```text
~/tmp/torch-ggml-ops/grouped-fwd-prior-v1.json
~/tmp/torch-ggml-ops/grouped-fwd-candidate-resources.json
~/tmp/torch-ggml-ops/grouped-fwd-all-confirm/qwen_q4_down_bounded_mixed_search_25.json
~/tmp/torch-ggml-ops/grouped-fwd-all-confirm/qwen_q4_down_bounded_mixed_confirmation_25.json
~/tmp/torch-ggml-ops/grouped-fwd-all-confirm/production-finalist-correctness.json
~/tmp/torch-ggml-ops/grouped-fwd-production-final-resources.json
```
