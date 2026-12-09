# Expert Distribution Prior and Benchmark Policy

## Status and authority

This document is the authority for expert-route workload fitting and performance-benchmark input selection. It supplements `ggtensile_plan.md`: the plan defines generator architecture and exact kernel identity. This document defines the route distribution used to rank optimization candidates.

Historical experiment records preserve the distributions and timing procedures that were actually used at the time. They are evidence, not current instructions. In particular, references to five medoids, captured-route replay, corpus mixtures, or synthetic timing controls are superseded for a new optimization campaign by the single-prior route-bank policy below. Historical result documents are not rewritten when this protocol changes.

## Normative policy

For every workload family or explicitly declared problem type, select exactly one fitted expert prior law. The law is the optimization target. Do not rank a candidate against a different distribution, a second fitted law, a medoid bank, or a weighted mixture of fitted laws.

The fitting phase and the benchmark phase are separate:
- An offline fitting job may read captured route data and, where needed, token IDs and frozen router tables.
- The job emits one fit artifact containing the law, coefficients, fit corpus identity, fit seed, and validation statistics.
- Benchmark tooling consumes only that fitted law and the exact problem metadata. It does not read route captures, language corpora, checkpoint reports, or route-analysis JSON.
- For each exact problem key, the law is evaluated at its physical token/row size and produces a deterministic bank of complete expert-route vectors. The bank is generated before timing from the benchmark seed mixed with the exact problem key, and it holds exactly one vector per timing sample. Each vector is materialized in the production caller's contract: int64 expert ids for every physical expert, int32 group sizes over every expert with zero rows for inactive experts, and int32 cumulative offsets over every group. The active support is recorded as report provenance. Candidate and retained-parent timing use the same vector at each paired sample.

If the fitting inputs or method change, repeat qualification for the resulting fit. Do not mix profiles from different fits or silently add another benchmark distribution.

The workload family is defined by routing semantics and physical contract, not by quantization alone. A law may be shared by compatible Qwen shapes, for example, while a distinct learned-router or hash-router contract receives its own law. Learned and hash routing must not be combined into a `40/43` plus `3/43` timing mixture. Either they are declared separate problem families with one law each, or one explicitly fitted law is selected for the combined problem type before timing begins.

Paired gate/up projections reuse each route vector for their shared routed rows. Their packed weights, outputs, arithmetic, and timing records remain separate where the exact operator contracts differ.

`uniform`, `skewed`, `sparse`, `repeated`, `boundary`, alternate language corpora, and exact captured profiles may still be used for non-timed correctness, malformed-route, tail, mutation, and ABI coverage. They are not optimization targets, ranking inputs, weights, fallback gates, or performance controls. A correctness matrix must not be reported as evidence for which candidate is faster.

No medoid reduction is part of the current policy. If the fitted law is stochastic, choose and serialize one deterministic seed and generate the route bank directly. Do not generate a search bank, reduce it with k-medoids, retain medoid weights, replay captured routes, or mix alternate route controls into the timed result.

## Distributional route-bank benchmark protocol

The route bank is the distributional measurement unit for grouped direct-kernel and public-API benchmarks. The benchmark allocates route tensors, activation workspaces, and any paired row-task workspaces before the timing loop. For paired IQ2_S direct kernels, the deployed J64 row-task descriptors are built once for every route vector before timing. Activation quantization and row-task setup are outside the multiply-only timing surface. Both implementations receive that same production route representation: the direct kernels consume the ids and cumulative offsets, and the routed AITER baseline consumes the full-expert group sizes together with the dense BF16 expert weights.

The timing loop takes exactly one timing sample for each selected route vector, and the bank contains exactly that many vectors. The same bank and the same route tensors are reused by every block. A route is selected once, then the identical route tensors are passed to HIP and GGTensile. `launches_per_sample` may average multiple launches inside that one timed event. It does not select another route or create another sample. The sample loop runs `--repeats` samples per block over `--blocks` blocks (default `10` and `2`), and the starting implementation order flips between blocks, so both implementations occupy the first and second alternation position equally often and `--repeats` must be even.

Each sample is timed inside a pre-submitted event pair: one unmeasured launch keeps the device busy while the measured window is enqueued, so host launch cost is not charged to the kernel. Warmup runs at least `--warmup` iterations per implementation and at least `--warmup-seconds` (default `0.5`) of device time before sampling. Numeric activation and weight values remain fixed across the bank. Expert IDs may change packed-weight addresses, cache behavior, and work partitioning, which is intentional route variability.

The timed route count is the fixed `--repeats` sample count per block. The bank is generated once at that size before timing, so no route tensor or allocation is created inside the timed loop. Dense and fixed non-routed direct-kernel and public-API measurements use the same estimator with one ordinary timing sample per iteration rather than one route vector. Adaptive route-count stopping is not part of the current harness.

Each implementation records its per-route samples together with the median, mean, minimum, maximum, and population standard deviation, plus the measurement-stability fields: host launch cost per call and its device/host ratio with a host-bound flag, per-position sample counts, medians and gaps, and the per-block medians and their spread. The primary speedup is the ratio of median times, reported as `throughput_ratio.value`. The report also carries `throughput_ratio.paired`, the median of the paired per-sample ratios, which is immune to any residual alternation-position asymmetry. Per-route observations, the sample order, the complete protocol block, and the stability block remain in the report. This reports a paired distributional comparison without replacing the route bank with a single aggregate row count.

## Fit contract

The only route information needed after fitting is the fitted law. The law may depend on physical size `T = physical_batch * sequence_length` and on the declared routing family. Model names, layer labels, checkpoint labels, corpus names, and benchmark weights are fit provenance. They are not runtime dispatch inputs or candidate identity fields.

The fit may pool layers, depth, and base/checkpoint states when that is part of the declared model-level law. Those dimensions must not become hidden benchmark selectors. A fit report must state the pooling decision, the captured corpus, the route semantics, the physical-size range, and the reason the resulting law is valid for the target family.

The minimum fit artifact records:
- family/problem-type identifier and fit provenance.
- captured corpus and tokenizer/router-table identity, if applicable.
- physical sizes and top-k contract.
- fitted coefficients and residual laws.
- deterministic benchmark seed and profile-generation algorithm.
- goodness-of-fit and residual diagnostics.
- known limitations and the exact re-fit trigger.

After the artifact is accepted, a benchmark must be reproducible without access to the captured data or the source language corpus. The benchmark may load packed GGUF weights, but it must not import `~/test_no_unsloth`, read `~/tmp` route captures, inspect live model routes, or perform host-side route collection.

## Captured evidence migrated from the prior plan

The previous committed `ggtensile_plan.md` established why a route law is needed. Static model inspection, aggregate active-expert counts, and one captured batch do not describe grouped work. The pilot captured 16 shuffled B1 microbatches at sequence length 2,048 with seed `19260817`.

| Model/state | Router population | Captured B1 observation | B16 aggregate observation |
| --- | --- | --- | --- |
| Qwen checkpoint `7400` | 40 learned routers, top-8 | Maximum `M_g` `516-2047`, median `1675`. Active experts `73-256`, median `192`. Layer-max padding inflation median `18.22x`, maximum `29.15x` | Sum of 16 independent B1 histograms: active experts `226-256`, median `253`. Maximum `M_g` `10399-31956`, median `24928`. Padding inflation median `24.00x` |
| DeepSeek zero-B initial state | 40 learned top-6 routers plus 3 hash routers | Learned active experts `178-253`, median `235`. Learned maximum `M_g` `477-1982`, median `1074`. Learned padding inflation median `20.08x`, maximum `37.64x`. Hash routers use all 256 experts with maximum `M_g` `168-291` | Sum of 16 independent B1 histograms: learned active experts `248-256`, median `255`. Learned maximum `M_g` `10162-26070`, median `14969.5`. Learned padding inflation median `19.34x` |
| Qwen3.8 released checkpoint (`qwen4exp`) | 48 learned top-10 routers, 512 experts, no hash router | Active experts `134-453`, median `355`. Maximum `M_g` `606-2047`, median `1396`. Layer-max padding inflation `11.79x-34.88x`, median `22.59x` | Sum of 16 independent B1 histograms: active experts `446-510`, median `496`. Maximum `M_g` `9835-26741`, median `18207`. Padding inflation `15.28x-38.58x`, median `27.61x` |

These observations are fit evidence, not dispatch constants. Qwen base-to-checkpoint replay changed `67.6%` of token-layer top-8 expert sets, `12.4%` of route memberships, and `53.0%` of ordered slots across four paired samples. The DeepSeek one-step audit changed route histograms in `40/43` layers. Repeated checkpoint replay without an update was histogram-identical, so the observed changes were model-state effects rather than collector nondeterminism.

The capture schema used one record per `(model, checkpoint, physical batch, router kind, layer, sample, projection, quant-shape key)`, including the complete `rows_per_expert[256]`, selected-token count, top-k, sample identity, and training-state metadata. This schema remains fit provenance. It is not a benchmark input schema.

## One fitted learned-router law

For the Qwen learned top-8, Qwen4-35B-A3B learned top-8, DeepSeek learned top-6 and Qwen3.8 learned top-10 families, the pooled law samples active support and ranked skew from physical size:

```text
x = log(T / 2048)
y_A = a0 + a_log_tokens*x + epsilon_A
A = round((E + 1)*sigmoid(y_A) - 0.5), clipped to [top_k, E]
log(alpha) = b0 + b_log_tokens*x + b_active_residual*epsilon_A + epsilon_alpha
q_r = min(1, C*(r + shift)^(-alpha)), 1 <= r <= A
q_r = 0, r > A
sum(q_r) = top_k
```

`E` is the model's physical expert count and is the only place the family's expert count enters: `E = 256` for the Qwen top-8, Qwen4-35B-A3B top-8 and DeepSeek top-6 families, `E = 512` for the Qwen3.8 top-10 family. For the two migrated families the generalized line is identically the `257*sigmoid(y_A) - 0.5` form they were fitted and validated with.

One law per family, one formula, and `T` is the only size input. No law has a per-batch, per-layer or per-checkpoint variant: `x = log(T / 2048)` is the only place the physical size enters, and B1/S2048, B4/S2048 and B16/S2048 are three evaluation points of that one function (`T` = 2,048 / 8,192 / 32,768), never three fits. Everything below that reports B1/B4/B16 separately is a validation table, not a parameter set.

Each residual is a clipped location-scale Student-t variate. The fitted residual laws were:

| Family | Residual | `nu` | `loc` | `scale` | Clip `[lo,hi]` |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen learned | `epsilon_A` | `8.3978226526` | `-0.0335118652` | `0.9830493404` | `[-2.5036492445,3.7809143778]` |
| Qwen learned | `epsilon_alpha` | `5.2038953632` | `0.0054814884` | `0.1025706842` | `[-0.4463245132,0.3833201702]` |
| DeepSeek learned | `epsilon_A` | `33.5987235964` | `-0.0013194870` | `0.8328268568` | `[-1.6829685257,2.7587218851]` |
| DeepSeek learned | `epsilon_alpha` | `5.1551932778` | `-0.0071110386` | `0.0923527684` | `[-0.3180690433,0.3604795507]` |
| Qwen3.8 learned | `epsilon_A` | `7.4647474580` | `0.0130546014` | `0.4915605168` | `[-1.4935692978,1.9212931553]` |
| Qwen3.8 learned | `epsilon_alpha` | `8469463127.5627` | `0.0002737558` | `0.0870558989` (calibrated) | `[-0.2081819082,0.2166008918]` (calibrated) |
| Qwen4-35B-A3B learned | `epsilon_A` | `1069202902347.8667` | `-0.0027498560` | `0.5927727071` | `[-1.0075925049,1.6798367861]` |
| Qwen4-35B-A3B learned | `epsilon_alpha` | `10.8962183391` | `0.0039092932` | `0.1077338437` | `[-0.3351380452,0.2866458983]` |

After solving for `q`, apply the fitted head multiplier:

```text
q1_adjusted = min(1, h*q1)
q_r_adjusted = q_r*(top_k-q1_adjusted)/(top_k-q1), r = 2..A
```

Constrained largest-remainder rounding of `T*q_r_adjusted` produces `M_g`. One deterministic permutation assigns ranks to physical expert IDs. The learned coefficients are:

| Family | `shift` | `h` | `a0` | `a_log_tokens` | `b0` | `b_log_tokens` | `b_active_residual` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen learned | `11.5465232873` | `1.1255020052` | `1.3568429238` | `1.1367804236` | `0.7376182182` | `-0.0215993943` | `-0.1730074363` |
| DeepSeek learned | `6.3223820835` | `1.0643729189` | `2.2468973539` | `0.8906164814` | `0.4081577973` | `-0.0211298377` | `-0.0754167931` |
| Qwen3.8 learned | `20.7163112483` | `1.1946652586` | `0.7076361999` | `0.9702739281` | `0.7505135414` | `-0.0229817472` | `-0.2302367069` |
| Qwen4-35B-A3B learned | `15.4902420915` | `1.0606941847` | `0.5731764226` | `0.5661429970` | `1.0193360081` | `-0.0227997873` | `-0.2143646031` |

The active-residual term is part of the single law because support and skew are coupled. The pooled captured correlations were `-0.778` for Qwen, `-0.616` for DeepSeek learned, `-0.772` for Qwen3.8 learned and `-0.747` for Qwen4-35B-A3B routes. Removing the term reduced log-alpha regression `R^2` from `0.702` to `0.011` for Qwen, from `0.257` to `0.031` for DeepSeek, from `0.451` to `0.017` for Qwen3.8, and from `0.542` to `0.021` for Qwen4-35B-A3B. A compact ablation is not a second benchmark law. It is an invalid substitute unless the fit is explicitly changed and requalified.

### Qwen3.8 dispersion calibration

The Qwen3.8 `epsilon_alpha` law carries one deliberate deviation from "residual exactly as fitted": its scale and clip are multiplied by `0.6` (so the residual keeps its `nu` and location and its shape under scaling). The reason is that a per-profile `alpha` is obtained by minimizing the rank-curve TV, which trades the head against the body, so its residual spread over-states the layer-to-layer spread that the route metrics actually see. The uncalibrated law reproduces the mean route metrics but predicts `p05-p95` widths `1.2-1.75x` the observed ones for `max(M_g)/T`, effective experts and padding inflation at every captured size.

With the calibration those widths match: effective-expert `p95` ratio against the captures `1.34 -> 1.17` at B4 and `1.44 -> 1.25` at B16, static-grid slots `1.14 -> 1.03` and `1.21 -> 1.09`, with the data-carrying tile count unchanged, and the median prior-predictive KS improves at B4 (`0.120 -> 0.076`) and B16 (`0.182 -> 0.135`) at a cost at B1 (`0.113 -> 0.135`). Calibrating the support residual instead, alone or together with the skew residual, makes every shape worse, so only the skew residual is calibrated. The two migrated families keep their residuals exactly as fitted.

## Qwen3.8 (Qwen4-Exp) learned-router fit

The third family is the Qwen3.8-Flash-Next (`qwen4exp`) MoE: 48 learned `Qwen4ExpTextTopKRouter` layers, top-10 over 512 experts, and no hash router, so one learned law covers the whole model. The fit uses 16 shuffled B1/S2048 microbatches of the Chinese-dialogue training corpus at seed `19260817` (the same corpus, seed and protocol as the two migrated families), plus B2/S1024 and B4/S512 partitions of the same token counts. The procedure is the pooled `v2` fit with the expert count generalized to 512. The coefficients are in the tables above, and the skew residual is calibrated as described there.

Three checks the migrated families did not receive were run on this fit.

### Prior-predictive and held-out quality

Observed against predicted medians (calibrated law, 10,000 draws per size):

| Size | active | `max(M_g)/T` | maximum `M_g` | padding inflation | median KS |
| --- | --- | --- | --- | --- | --- |
| B1/S2048 | `355 -> 345` | `0.682 -> 0.627` | `1396 -> 1284` | `22.6x -> 20.7x` | `0.135` |
| B4/S2048 | `454 -> 455` | `0.588 -> 0.583` | `4816 -> 4772` | `26.1x -> 26.2x` | `0.076` |
| B16/S2048 | `496 -> 496` | `0.556 -> 0.555` | `18207 -> 18191` | `27.6x -> 27.5x` | `0.135` |

Rank-curve TV (median over profiles) is `0.060 / 0.059 / 0.056` at B1/B4/B16, against `0.065 / 0.063 / 0.063` for Qwen and `0.072 / 0.071 / 0.069` for DeepSeek learned.

Held out by fitting on 8 of the 16 blocks and predicting the other 8, under the identical protocol for all three learned families:

| Family | held-out median KS, B1 / B4 | held-out errors (active, max share, effective experts, inflation) |
| --- | --- | --- |
| Qwen3.8 top-10 | `0.151 / 0.147` | `6.9% / 2.3% / 12.7% / 7.3%` at B1, `2.0% / 2.0% / 13.8% / 1.1%` at B4 |
| Qwen top-8 | `0.168 / 0.165` | `4.3% / 1.8% / 4.5% / 5.3%` at B1, `1.2% / 1.7% / 2.3% / 0.2%` at B4 |
| DeepSeek learned top-6 | `0.154 / 0.176` | `0.9% / 8.3% / 9.5% / 9.1%` at B1, `0.0% / 7.6% / 11.1% / 8.4%` at B4 |

The Qwen3.8 law generalizes at least as well as the two migrated learned laws (best median KS of the three, best maximum-share error), and its weakest metric is the effective-expert count, which is what the dispersion calibration above addresses. Fitting and predicting on the same half gives `0.107`/`0.117`, so the gap to `0.151`/`0.157` is the intrinsic dispersion misfit rather than parameter noise.

### Kernel-relevant sensitivity of the bank

Grouped cost is set by tile issue counts and group heights, not by the aggregate row count, so the fit error was translated into those units. Ratios of the bank to the captures: median, with the p95 in parentheses.

| Size | active | `max(M_g)` | tiles(64) | worst(64) | static slots = worst*active | tile-rounding padding |
| --- | --- | --- | --- | --- | --- | --- |
| B1/S2048 | `0.97 (1.03)` | `0.92 (1.10)` | `0.98 (1.02)` | `0.96 (1.10)` | `0.91 (0.99)` | `0.98 (1.02)` |
| B4/S2048 | `1.00 (1.02)` | `1.00 (1.19)` | `0.99 (1.01)` | `1.01 (1.19)` | `1.01 (1.14)` | `0.99 (1.01)` |
| B16/S2048 | `1.00 (1.00)` | `1.00 (1.17)` | `0.99 (1.00)` | `1.00 (1.16)` | `0.99 (1.21)` | `0.99 (1.01)` |

The multiply work is within `1-3%` at the median and within `2%` at the p95 at every captured size, while the concentration tail is over-stated: `worst(64)` and the static-grid slot count are `10-21%` high at the p95 before calibration and roughly half that after. A paired candidate/retained-parent comparison is unaffected because both see the same route tensors, absolute numbers are pessimistic by a few percent, and the decisions a heavier tail can influence are the ones named in the grouped records: small-route bodies, inactive-wave and inactive-M suppression, static-versus-row-task ownership, and split factors.

### Depth

From the same captures, 16 profiles per layer:

| Quantity | `epsilon_A` | `epsilon_alpha` | head share |
| --- | ---: | ---: | ---: |
| total scatter | `0.488` | `0.140` | - |
| per-layer-mean scatter | `0.395` | `0.125` | - |
| between-layer variance share (ICC) | `0.633` | `0.770` | `0.559` |

| Depth band | active | head share | effective experts | `epsilon_A` | `epsilon_alpha` |
| --- | ---: | ---: | ---: | ---: | ---: |
| early 0-15 | `376` | `0.622` | `57.6` | `+0.302` | `-0.039` |
| middle 16-31 | `364` | `0.646` | `51.1` | `+0.164` | `-0.014` |
| late 32-47 | `306` | `0.756` | `32.4` | `-0.368` | `+0.098` |

Routing becomes steadily more concentrated with depth, and early-versus-late KS is `0.53` for the skew residual and `0.63` for the support residual, so the layers are not exchangeable. The law nevertheless pools all layers, exactly as the two migrated families do, because the benchmark family is the layer population at a physical size: the exact keys carry no layer or depth input, every MoE layer repeats the same expert shapes, and the marginal over layers is therefore the target.

The residual laws are what make that pooled law stochastic, and the depth extremes stay inside the bank rather than outside it: late layers sit at the bank's `10th` percentile of concentration and `79th` of head share, early layers at `71st` and `49th`. The law must not be read per-layer, and depth must not become a dispatch input: for late layers the pooled prediction under-states concentration by about `50%`.

### Corpus sensitivity

The same fit was run on three additional captures of 16 blocks each at B1/S2048: Chinese Wikipedia (`wikimedia/wikipedia 20231101.zh`), English WikiText-2 (`Salesforce/wikitext` streaming), and uniform random token IDs (seed `20260812`, the seed the hash-router study used).

| Corpus | active | effective experts | head share | padding inflation |
| --- | ---: | ---: | ---: | ---: |
| Chinese dialogue (declared fit corpus) | `355` | `48.3` | `0.682` | `22.6x` |
| Chinese Wikipedia | `373` | `67.6` | `0.577` | `20.1x` |
| English WikiText-2 | `405` | `78.1` | `0.541` | `21.3x` |
| Uniform random token IDs | `250` | `20.9` | `0.974` | `22.5x` |

Applying the declared Chinese-dialogue law to the other captures costs `28%` (Chinese Wikipedia) and `38%` (English) on the effective-expert median and `8%` / `15%` on the head share, while padding inflation stays within `2.6-8.4%`. The random arm costs `133%` on the effective-expert median and `36%` on the head share.

The direction for the two realistic corpora matches the hash-router study below: non-dialogue text is flatter than the Chinese baseline (`max(M_g)/T` `0.111` Chinese against `0.097` English there. Effective experts `48.3` against `78.1` here), with a larger effect for the learned router. The random arm is the opposite of that study's and does not transfer: random token IDs saturate a learned router onto a small expert set (effective experts `21`, head share `0.97`), because the route is a function of the hidden state rather than of the token ID, whereas the hash law's random arm was nearly uniform.

The tile issue count is again far less corpus-sensitive than the shape metrics: at B16 `tiles(64)` is `5402/5396/5386/5368` across the four corpora (`0.3%` spread) while static-grid slots range over `0.52x-1.25x`. The declared corpus remains the Chinese-dialogue training corpus.

### Implementation and consumption status

The law is implemented in `tools/workload_prior.py` (and in `~/test_no_unsloth/expert_distribution_prior.py`, which the AITER tooling imports) with a per-law expert count: `LearnedLaw.experts` is 512 for this law, the support transform is `A = round((E + 1)*sigmoid(y_A) - 0.5)` clipped to `[10, E]`, and `rows_per_expert` / `group_sizes` are 512 entries long. The two modules agree bitwise on the sampled rows and on `expert_prior_metadata()` for every law and seed. The prior is declared by the caller (`--expert-prior` for the benchmark, a required argument at adapter registration on the training side). Nothing infers it from a quantization type, as the Qwen4-35B-A3B section explains.

A Qwen3.5-family quantization type never resolves a Qwen3.8 geometry. `tools/aiter_gmm_heuristics.py` carries the 54 measured `qwen3.8-learned` GMM/PTGMM keys over physical B1/B4/B16. The tuning campaign, its probe-screen protocol, and the confirmed gains are documented in `~/test_no_unsloth/docs/aiter_gmm_ptgmm_coefficient_prior_tuning.md`.

The law's alpha residual carries `nu = 8.47e9`. That is the t-fit diverging to "`nu = infinity`" on a near-Gaussian residual (the fit's KS statistic for the t and for a plain normal agree to `5e-6`, and the clipped tail mass differs from the normal by `1.5e-9`). The value is kept exactly as fitted because the tuned route banks are keyed to this sampler, and sampling it is numerically benign: a standard normal numerator over a chi-square denominator that concentrates on `nu` with relative spread `1/sqrt(nu) ~ 3e-6`, followed by the clip to `+/-0.21`, leaves the rank exponent within `[1.04, 2.52]` over the fitted size range.

## Qwen4-35B-A3B (Qwen4-Exp, 256 experts, top-8) learned-router fit

The fourth learned family is `Qwen4-35B-A3B-UD-IQ2_XXS`, a released `qwen4exp` checkpoint with 40 decoder layers (30 GatedDeltaNet, 10 QSA), 256 experts, top-8, expert and shared-expert intermediate 512, and no hash router. It is not a resumption of Qwen3.8-Flash-Next and not a finetune of Qwen3.5/3.6-35B-A3B: it is a different model whose geometry happens to equal Qwen3.6's:
- Capture: `~/tmp/test_no_unsloth/capture_qwen4_35b_routes.py`, which is `capture_qwen4_routes.py` with the checkpoint, `E = 256` and top-8 changed and nothing else: `load_from_disk(...).shuffle(seed=19260817)` then samples 0..15, the collator's padding mask, a `.mlp.gate` hook reading `router_indices`, and `model.model(...)` so the LM head is not part of the pass. That yields 640 B1/S2048 layer-profiles plus 160 B4 and 40 B16 aggregates.
- Fit: `~/tmp/test_no_unsloth/fit_qwen4_35b_route_prior.py`, a faithful port of the recovered `v2` module with `E = 256` and top-8. Its outputs are under `~/tmp/test_no_unsloth/qwen4_35b/prior/`.
- Corpus: the Chinese-dialogue training corpus, the declared fit corpus of the other three learned laws. One model state (the released checkpoint), like Qwen3.8.

Before the captures were used the model was cross-checked against llama.cpp on the same three rows' text: `llama-perplexity -c 2048 --chunks 3` gives PPL `19.66`, and the transformers path gives per-row loss `3.130 / 2.970 / 3.367` (PPL `22.87 / 19.49 / 28.99`), which brackets it. The load path, the fused-tensor splits and the PLE gather therefore agree with an independent implementation, so the concentration below is a property of the router and not of a mis-wiring.

`qwen4-35b-learned` is the most concentrated of the five laws. Its B1 medians are 163 active experts, `max(M_g)/T = 0.87` and 21.8 effective experts, against Qwen's 200 / 0.81 / 26.4 and Qwen3.8's 355 / 0.68 / 48.3: about 87 % of tokens select the single busiest expert, and the support is the smallest of the learned families.

### Prior-predictive quality

Calibrated law with 10,000 draws per size. Each row is one evaluation point of the same law:

| Size | active | `max(M_g)/T` | effective experts | padding inflation | median KS |
| --- | --- | --- | --- | --- | ---: |
| B1/S2048 | `163 -> 163` | `0.870 -> 0.884` | `21.83 -> 21.88` | `16.55 -> 16.71` | `0.080` |
| B4/S2048 | `201 -> 204` | `0.813 -> 0.842` | `24.04 -> 23.34` | `20.27 -> 20.65` | `0.112` |
| B16/S2048 | `222 -> 229` | `0.806 -> 0.803` | `23.97 -> 24.83` | `21.80 -> 22.32` | `0.181` |

Rank-curve TV (median over profiles, probability space) is `0.0679 / 0.0690 / 0.0715` at B1/B4/B16, against `0.060 / 0.059 / 0.056` for Qwen3.8 and `0.065 / 0.063 / 0.063` for Qwen. Held out by fitting on blocks 0-7 and predicting 8-15, in both directions, the median KS is `0.120 / 0.158` and `0.114 / 0.145` at B1/B4, which is the best held-out record of the four learned laws (`0.147`-`0.176` for Qwen, DeepSeek learned and Qwen3.8). Fitted dispersion calibration is `1.0`: the Qwen3.8-style shrink was scanned over `1.0 ... 0.6` and 1.0 is best on both the prior-predictive KS (`0.1267` against `0.1306 / 0.1398 / 0.1373 / 0.1451`) and the kernel-unit error below, so none is applied.

### Kernel-relevant sensitivity

The grouped kernels' cost is set by tile counts, not by the aggregate row count, so the bank was translated into those units (`tiles(t) = sum_experts ceil(M_g/t)`, `worst(t) = max_experts ceil(M_g/t)`, `static(t) = worst(t) * active`), predicted / observed:

| Size | tiles(32) | tiles(64) | tiles(128) | worst(64) | static(64) | `max(M_g)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1/S2048 | `1.00` | `1.000` | `1.004` | `1.036` | `1.006` | `1.016` |
| B4/S2048 | `1.00` | `0.994` | `0.998` | `1.029` | `1.028` | `1.036` |
| B16/S2048 | `1.00` | `0.996` | `0.995` | `0.996` | `1.010` | `0.995` |

The multiply work is exact to `0.6 %` and the tail to `4 %`, which is what makes this law usable for kernel choices rather than only for shape reporting.

### One law, five conventions: what was measured, and which convention wins

The conventions were not inherited on authority. Four axes differ across the recorded fits, and they were crossed into 16 cells, each fitted to this checkpoint's captures and scored by (a) the mean absolute log-ratio of predicted to observed `tiles(64)`, `worst(64)`, `static(64)`, max group and active ("kernel error") and (b) the prior-predictive median KS:

| Rank | `shift` fit set | Head multiplier | Regression weights | Residual law | Kernel error | Median KS |
| ---: | --- | --- | --- | --- | ---: | ---: |
| 1 | B16 | head ratio | per-size equal | raw min/max clip | `0.0139` | `0.1261` |
| 2 | B16 | head ratio | per-size equal | bootstrap + quantile clip | `0.0144` | `0.1267` |
| 3 | all sizes | head ratio | per-size equal | bootstrap + quantile clip | `0.0187` | `0.1275` |
| 4 | B16 | head ratio | uniform | bootstrap + quantile clip | `0.0178` | `0.1412` |
| 5 | all sizes | head ratio | uniform | bootstrap + quantile clip | `0.0176` | `0.1403` |
| 9-12 | B16 | TV-optimized | either | either | `0.0281`-`0.0350` | `0.1434`-`0.1521` |
| 13-16 | all sizes | TV-optimized | either | either | `0.1128`-`0.1139` | `0.2917`-`0.3127` |
| reference | B16 | none, full 256-rank support (v1 family) | uniform | raw min/max | `0.1290` | `0.3358` |

The recorded `v2` conventions are therefore the right ones, and they are reproduced exactly by this family's fit:
- One observed rank curve per profile, in probability space. `probabilities = sorted(counts) / sum(counts)`, so the curve and its TV sum to 1. Reporting TV in row-share space (curves summing to `top_k`) inflates it by `top_k` and once produced a wrong "the family cannot represent this routing" reading of a `0.069` TV as `0.555`.
- Shift fitted on the largest aggregate only (B16), by the rank-curve TV. 17-point coarse grid over `[0, 64]` then a bounded refine. Each profile's alpha is solved inside the objective by bounded `minimize_scalar` over `alpha` in `[0.02, 12]` (`xatol 1e-7`) against `sum |p_observed - p_model|`, i.e. twice the TV. B16-only wins `0.0144` against `0.0187`: the head/body transition is identified where the groups are tallest, and a B1-dominated pool moves `shift` from `15.49` to `17.87` for a `30 %` worse bank.
- The head multiplier is a moment match at B16. `h = clip(exp(mean(log(observed_head / predicted_head))), 1.0, 2.0)` over the B16 profiles, after which `shift` is fitted again. This beats a TV-optimized head by `2.4x` (`0.0144` against `0.0343`) and the TV variant collapses to `0.113` without the B16-only shift, because a rank-curve TV objective trades the head against bodies of incompatible sizes.
- Each physical size carries equal total regression weight. `w = 1 / count(group_size)`, so the 640 B1 profiles do not outvote the 40 B16 ones in the size term (`0.0144` against `0.0178`, and `0.1267` against `0.1412` on KS). Both the support-logit and log-alpha regressions use these weights, and `R^2` is reported weighted.
- Residuals are clipped Student-t laws fitted to a 20,000-draw weighted bootstrap, with the clip at the `0.5 %` and `99.5 %` quantiles of that sample and the normal fit's KS recorded alongside to justify the t. On this data the clip choice is not resolvable (raw min/max is `0.0005` of kernel error better, which is noise), so the recorded bootstrap version is kept: it honours the weights, is not moved by a single outlier, and is what all four existing laws use.

Two negative results belong to the record. The v1 family (`fit_model_level_route_prior`: full 256-rank support, no head multiplier, only `shift` plus an exponent distribution) predicts 256 active experts against `163/201/222` observed and carries a kernel error of `0.129`, nine times the v2 family's, which is the measured reason the support regression exists. And the Qwen3.8 dispersion calibration does not transfer: 1.0 is best on both metrics here, so this law carries its residuals exactly as fitted.

### Conventions of the laws that came before

The same recovery was done on the laws that preceded this one, so that "consistent with the existing models" is a statement about their code and not about their prose. The reconstructed sources are `~/tmp/test_no_unsloth/qwen4_35b/prior/session_mine/recovered_fit_model_level_route_prior_v1.py` and `..._v2.py`, replayed from the session transcripts' writes and edits, and `.../v2_module/`, `.../v1_module/` keep the raw fragments.

| Law | Fit source | Conventions |
| --- | --- | --- |
| `qwen-learned` (256, top-8) | `fit_model_level_route_prior_v2.py` `main()`, pooled over the base and checkpoint-7400 captures | the v2 set above |
| `deepseek-learned` (256, top-6) | the same v2 run, component `deepseek_learned` | identical code path |
| `deepseek-hash` (256, top-6) | v2 artifact: a captured ranked-profile bootstrap keyed by `T`. Deployed law in `tools/workload_prior.py`: the separate parametric head+body formula | deliberately different: the exact token/table projection cannot be a capture-free law |
| `qwen3.8-learned` (512, top-10) | `fit_qwen4_route_prior.py` = v2 instantiated at `E = 512`, plus a separate calibration script | the v2 set, plus the `0.6` alpha-residual calibration |
| `qwen4-35b-learned` (256, top-8) | this fit | the v2 set, no calibration |
| (predecessor) v1 | `fit_model_level_route_prior.py` | full support, no head multiplier |

Two inconsistencies in the historical record are named here so they are not copied: the v2 artifact's `deepseek_hash` component is captured data (implementing it literally as a benchmark law would violate the law-only rule below. The deployed parametric surrogate is the correct artifact), and the v2 artifact's model declaration blends `deepseek_hash` `3/43` with `deepseek_learned` `40/43`, which the normative policy above forbids in one timed family. Neither applies to Qwen4-35B-A3B, which has one learned router per layer and no hash router.

The previously fitted laws are not changed. v1's conventions and Qwen3.8's calibration stay as they are. The only law added is this one, and the only behaviour change is in the dispatch described next.

### The prior is declared, never inferred

Two routed families now share an expert geometry and a routed row count class: `qwen` and `qwen4-35b` are both 256 experts at top-8, with hidden 2048 and expert intermediate 512, and both recipes carry `IQ2_S` experts. Neither a quantization type nor a matrix shape can tell them apart, and attempting it produced a compatibility layer (`tools/aiter_gmm_compat.py`) that guessed a family from a type. That layer is deleted: the prior is a property of the workload family, so every consumer declares it:
- `tools/workload_prior.py` and `~/test_no_unsloth/expert_distribution_prior.py` carry the laws and the two maps: `LEARNED_PRIOR_FOR_FAMILY` (family to its learned law) and `PRIOR_FAMILIES` (law to family).
- `bench/benchmark.py` takes `--model-family`, which selects the cases and supplies that family's law, plus an optional `--expert-prior` that must name the law of a family the case actually serves. A shared key is timed under the law of the family the run names. A law from any other family is an error, not a fallback. The report records both.
- `tools/mmq_correctness.py` carries the declared law on the prepared case and hands it to the AITER reference. The quant-type argument that existed only to infer a law is gone.
- The training side declares it at registration: `register_qwen4_exp_adapters(..., expert_prior=...)` is a required argument, `qwen3.8-learned` for Qwen3.8-Flash-Next and `qwen4-35b-learned` for this checkpoint. The module-level default is gone.
- `tools/aiter_gmm_heuristics.py` (and its `~/test_no_unsloth/moe_gmm_configs.py` mirror) answer exact `(prior, m, K, N, layout)` keys only. `qwen4-35b-learned` has no entries yet. The campaign that produces them is the next tuning round.

The keys this checkpoint's routed path actually asks for were recorded by driving `fast_moe_lora._lora_grouped_linear` through a forward and a backward with the AITER calls replaced by recorders (`~/tmp/test_no_unsloth/probe_aiter_keys.py`). At B1 the eight GMM shapes are `(2048,4,T)`, `(4,1024,T)`, `(1024,4,F)`, `(4,2048,F)`, `(512,4,T)`, `(4,2048,T)`, `(2048,4,F)`, `(4,512,F)` and the four PTGMM shapes are `(4,1024)`, `(2048,4)`, `(4,2048)`, `(512,4)`. At B4/B16 only the row count changes. Note that the fused gate/up factor's output width is `2 * 512 = 1024`, which is why `(4, 1024, T)` appears for this 512-intermediate model and why `(4, 512, T)` does not appear at all. All 36 keys (12 shapes x 3 row counts) resolve and equal the Qwen seed.

### Fit limitations and re-fit triggers

- One model state (the released checkpoint). A run that trains the routers, or a different checkpoint of this model, triggers a refit.
- One sequence length, `S = 2048`. Shorter sequences change the routing at equal token count for the Qwen3.8 family, so no other sequence length is in contract here.
- One corpus, the declared Chinese-dialogue training corpus. A change of training corpus triggers a refit rather than a second law.
- Depth is pooled by design and measured: active `190 / 162 / 133` and head share `0.877 / 0.831 / 0.885` in the early/middle/late bands, with between-layer variance share `0.986` for `epsilon_active` and `0.717` for `epsilon_alpha`. Depth must not become a dispatch input, exactly as for the other three learned laws.
- The captures are fit and validation evidence only. Every timed benchmark materializes its bank from the declared law at the exact problem key, records the law identity and the bank seed, and is reproducible without the captures.

## One fitted hash-router law

When token IDs and the frozen `tid2eid` table are available during fitting, the exact hash projection defines the law for the declared hash problem type:

```text
M_l,e = sum_v n_v * sum_(j=1..6) 1[H_l(v,j) = e]
```

Here `n_v` is the count of token ID `v` and `H_l(v,j)` is slot `j` of layer `l`'s table. A frequent token creates a correlated six-expert head. An independent rank law cannot represent that structure. After the fit is accepted, benchmark generation uses the declared law/profile and does not read token sequences, route captures, or live router tables.

For capture-free use, the prior plan fit one exchangeable head-plus-body law. It is one law, not a bank of alternatives:

```text
kappa_B = B*(kappa_rho + 1) - 1
rho ~ Beta(mu_rho*kappa_B, (1-mu_rho)*kappa_B)
a(T) = a0 * B^beta
u ~ Dirichlet(a(T) * 1_E)
H = a uniform k-subset of {0,..,E-1}
p_e = (1-rho)*u_e + (rho/k)*1[e in H]
M = bounded_largest_remainder(k*T*p, lower=1, upper=T)
```

The migrated coefficients are:

| Coefficient | Value |
| --- | ---: |
| `mu_rho` | `0.0765686035` |
| `kappa_rho` | `111.4009102046` |
| `a0` | `6.6600305083` |
| `beta` | `0.4771750368` |

The sampler emits all 256 experts, `sum(M_g)=6T`, and `M_g<=T`. The prior-predictive checks from the initial capture were:

| `T` | Metric | Observed | Formula |
| ---: | --- | ---: | ---: |
| `2048` | `max(M_g)/T` | `0.11084` | `0.10742` |
| `2048` | effective experts | `181.53` | `188.69` |
| `8192` | `max(M_g)/T` | `0.10638` | `0.10583` |
| `8192` | effective experts | `195.04` | `195.78` |
| `32768` | `max(M_g)/T` | `0.09845` | `0.10373` |
| `32768` | effective experts | `200.87` | `200.44` |

If the exact table projection is used, it replaces the capture-free surrogate for that hash problem type. The two must not be blended in one objective.

## Corpus and language sensitivity analysis

The previous plan compared three 16-block inputs projected through the same three frozen DeepSeek `tid2eid` tables: the original Chinese baseline, a streaming WikiText-2 English sample, and uniformly random model vocabulary IDs. This was fit sensitivity analysis, not authorization for three benchmark distributions.

| Corpus | `mu_rho` | `kappa_rho` | `a0` | `beta` |
| --- | ---: | ---: | ---: | ---: |
| Chinese baseline | `0.0765686` | `111.401` | `6.66003` | `0.477175` |
| English WikiText-2 | `0.0477295` | `289.340` | `2.68470` | `0.0833506` |
| Uniform random IDs | `0.0001831` | `2002.111` | `47.4263` | `0.650482` |

The English sample read 588 streaming records to obtain 32,768 tokens and was 99.85% predominantly ASCII. The random control sampled `[0,129280)` with seed `20260812`. The corpus comparison showed that a hash prior can be corpus-sensitive: the English changes in `mu_rho`, `a0`, and `beta` excluded zero in a 4,000-replicate conditional block bootstrap, while the beta-concentration difference was inconclusive at 16 blocks. The 16 captured S2048 samples had median `979` unique token IDs per sample (5th-95th percentile `837-1137`) and median maximum token multiplicity `173.5` (range `123.5-215.8`).

The exact projection's observed/projected shape metrics were:

| Hash metric | B1 observed / projected | B4 observed / projected | B16 observed / projected |
| --- | ---: | ---: | ---: |
| Active experts | `256 / 256` | `256 / 256` | `256 / 256` |
| `max(M_g)/T` | `0.111 / 0.115` | `0.106 / 0.109` | `0.098 / 0.105` |
| Effective experts | `181.5 / 180.7` | `195.0 / 193.8` | `200.9 / 198.9` |
| Maximum-padding inflation | `4.73x / 4.90x` | `4.54x / 4.64x` | `4.20x / 4.46x` |

A one-parameter symmetric Dirichlet-multinomial, a one-parameter logistic-normal multinomial, and a token-frequency Zipf fit were rejected as replacement laws: the Dirichlet fit predicted only `165.6` effective experts at B16 versus `200.9` observed, the logistic-normal fit predicted `max(M_g)/T=0.0833` versus `0.0984`, and the Zipf fit had mean/median token-histogram TV `0.101/0.096` while missing special-token spikes.

Exact projected medians were:

| Corpus | `B` | `max(M_g)/T` | Effective experts | Maximum-padding inflation |
| --- | ---: | ---: | ---: | ---: |
| Chinese | 1 | `0.11084` | `181.53` | `4.73x` |
| Chinese | 4 | `0.10638` | `195.04` | `4.54x` |
| Chinese | 16 | `0.09845` | `200.87` | `4.20x` |
| English | 1 | `0.09692` | `178.07` | `4.14x` |
| English | 4 | `0.09094` | `183.57` | `3.88x` |
| English | 16 | `0.08813` | `185.92` | `3.76x` |
| Random | 1 | `0.03369` | `250.31` | `1.44x` |
| Random | 4 | `0.02887` | `254.14` | `1.23x` |
| Random | 16 | `0.02682` | `255.07` | `1.14x` |

Applying the Chinese law unchanged to English B16 predicted `max(M_g)/T=0.10381` and `200.42` effective experts versus exact `0.08813` and `185.92`. Applied to random IDs it predicted `0.10373` and `200.52` versus exact `0.02682` and `255.07`. The comparison demonstrated why the fit corpus must be declared and recorded. It did not authorize English, random, or Chinese profiles as concurrent optimization targets.

The old plan also replayed these profiles through DeepSeek grouped paths. At B16, packed-throughput/AITER ratios were `0.942x/1.031x/0.854x` for the IQ2_XXS pair and `0.698x/0.747x/0.537x` for Q2_K down on Chinese/English/random inputs. Those crossovers are historical sensitivity evidence only. They must not be used to select a kernel under the single-prior policy.

## Fit limitations and required breadth

The DeepSeek one-step assignment audit changed route histograms in `40/43` layers. Its histogram-derived assignment lower bound was `1.4%` at the median and `2.1%` at the maximum, so the current corpus cannot support a claim that the pooled learned law is training-state invariant. The summed DeepSeek B16 learned captures also reached maximum-padding inflation of `33.95x`. The median alone understates the long-tail geometry that grouped kernels must handle.

The capture-free hash surrogate tracks the observed shape reasonably but is not exact token/table projection: the two independent shape metrics stayed under `4%` error at B1 and B4, while the B16 maximum-group metric was `5.4%` high. This is a fit diagnostic and a reason to record the exact hash projection when token IDs and `tid2eid` are available, not a reason to add another timed law.

Before claiming production-frequency weighting, extend the corpus with early, middle, and late checkpoints or training states, multiple data seeds, same-batch before/after-update captures where router trainability matters, and explicit layer and projection invocation frequencies. A pooled fit may remain the selected one-law model after that work, but the fit report must show why its pooling and weights represent the declared workload family. These breadth requirements trigger a new fit and requalification of the one-law route-bank benchmark procedure. They do not authorize concurrent laws, medoid banks, or profile mixtures.

The Qwen4-35B-A3B family adds the same open items as Qwen3.8, one for one: it was captured in one model state (the released checkpoint), its captures are at `S = 2048` only, and its fit corpus is the declared Chinese-dialogue corpus. Its routing is outside the parameterization of neither family but at the concentrated end of all of them (`max(M_g)/T = 0.87` at B1), which is why the ablation above was run before the law was adopted.

The Qwen3.8 family adds three open items of its own. It was captured in one model state (the released checkpoint), so no checkpoint-invariance evidence exists for it. Its captures are at `S=2048`, and the routing is measurably flatter at the same token count with a shorter sequence (`B4/S512`: `+14%` active experts and `+25%` effective experts against the same-token `B1/S2048` prediction), so no other sequence length is in contract for this family. The fit corpus is the Chinese-dialogue training corpus, whose sensitivity is recorded above, and a change of training corpus triggers a refit rather than a second law. Depth is deliberately not an open item: it is pooled by design, its measured structure is recorded above, and depth must not become a dispatch input.

## Historical multi-medoid analysis

This section migrates the former medoid analysis so that old campaign reports remain intelligible. The procedure below was useful for studying route sensitivity, but it is superseded as a performance-benchmark input method. A medoid was a representative sampled route profile. It was never a second fitted law.

### Why multiple medoids were explored

A stochastic fitted law spans full physical row vectors, not just one scalar row count. At a fixed physical size `T`, draws can differ in active support, maximum `M_g`, concentration, long-tail group heights, and the physical expert IDs that own those rows. A single aggregate row count or a few marginal medians cannot preserve that geometry. The former campaigns therefore used several representative profiles to approximate the law's expected timing and to expose sensitivity to route shape:

```text
score(candidate) = sum_j cluster_mass_j * median_t latency(candidate, medoid_j)
```

This made the old objective sensitive to both the common route shapes and low-mass tall-expert tails. It also kept physical expert identities in the comparison instead of sorting away ownership information. The purpose was analysis of expected performance and robustness, not a claim that five profiles were the law itself.

### Former deterministic procedure

For each family, router component, physical batch, and bank, the old generator:
- Produced an independent 512-draw search bank and 512-draw confirmation bank from the fitted coefficient law. The search seeds were `8314159 + B * 104729 + i`. Confirmation added `1,000,003`, and the DeepSeek hash component added `31,000`.
- Represented every draw as the complete physical `rows_per_expert[256]` vector. All rows in one bank had the same routed-row sum, so normalized-L1 distance compared physical load geometry rather than changing the total work.
- Reduced each bank to five physical-ID medoids with deterministic k-medoids. Initialization started at source index zero, added the farthest source at each step, selected the lowest source index for ties, and iterated medoid assignments until stable.
- Assigned every source draw to its nearest medoid. The medoid weight was its cluster mass, `number of assigned draws / 512`, rather than an equal five-way weight.
- Serialized the source seed, bank, active expert IDs, group sizes, full row vector, row sum, maximum group, cluster membership, and cluster mass so that the historical timing could be reproduced exactly.

The coefficient-only banks were generated without captured routes. Captured learned medoids, exact DeepSeek token/`tid2eid` projections, and `uniform`, `skewed`, `sparse`, and `boundary` profiles were subsequently replayed as additional historical controls. DeepSeek reports sometimes combined learned and hash results with `40/43` and `3/43` reporting weights. That was campaign reporting metadata, not permission to blend two laws in a current benchmark.

### What the analysis showed

The underlying route evidence justified looking beyond aggregate rows. Qwen B1 captures had maximum expert heights from `516` to `2047` and active support from `73` to `256`. DeepSeek learned B1 captures had maximum heights from `477` to `1982` and active support from `178` to `253`. At larger physical batches, summed histograms approached full support while retaining materially different maximum-group and padding behavior. The medoid bank retained those dimensions for timing rather than collapsing them into one average group size.

The profile weights were often highly uneven. In one historical B16 ownership screen, a `94.14%`-weight medoid regressed to `0.8802x` for the candidate while four low-weight long-tail medoids improved from `1.2166x` through `1.6098x`. The weighted result still rejected the candidate at `0.9049x`. In another screen, a single medoid with weight `0.90234375` made a geometry appear favorable while the other four profiles regressed. These results showed why medoids were useful sensitivity evidence: a weighted aggregate can hide which route shapes are driving an apparent win or loss.

Route shape and corpus also changed comparator ranking. The historical DeepSeek B16 replay measured packed grouped-MMQ versus the BF16 AITER reference at `0.942x`, `1.031x`, and `0.854x` for the IQ2_XXS pair on Chinese, English, and random inputs, respectively. The Q2_K down path measured `0.698x`, `0.747x`, and `0.537x`. The English case crossed ownership relative to the other two corpora. This was evidence that candidate ranking is route-sensitive, not evidence that every corpus or every medoid should become a timed optimization target.

### Current one-law route-bank rule

The fitted law remains the workload model. Each exact problem key now materializes a deterministic route bank from that law before timing and uses the same route tensors for the candidate and retained parent. The law is still distributional. The bank is a finite paired sample, not a claim that its finite median exhausts the residual support or is mathematically equivalent to integrating over the law.

Current benchmarks therefore do not generate five medoids, average or rotate over medoids, replay captures, or include synthetic route controls in performance ranking. They do generate a seeded bank of complete prior samples and measure one sample per selected route. Historical medoid tables remain useful for fit validation, route-sensitivity discussion, and non-timed correctness, ABI, mutation, malformed-route, and tail coverage. They cannot select a candidate, supply benchmark weights, or silently broaden the declared optimization target.

## Fit validation and benchmark handoff

The migrated non-hash prior-predictive medians were:

| Component and `T` | Observed | Prior |
| --- | --- | --- |
| Qwen, B1/S2048 | `(200, 0.811, 26.4, 18.6x)` | `(202, 0.799, 27.6, 18.1x)` |
| Qwen, B4/S2048 | `(241, 0.758, 29.0, 21.8x)` | `(243, 0.752, 30.1, 22.0x)` |
| Qwen, B16/S2048 | `(254, 0.748, 29.5, 23.7x)` | `(254, 0.719, 32.0, 22.7x)` |
| DeepSeek learned, B1/S2048 | `(230, 0.537, 34.4, 19.9x)` | `(232, 0.503, 37.3, 18.9x)` |
| DeepSeek learned, B4/S2048 | `(249, 0.486, 38.2, 19.8x)` | `(249, 0.471, 40.9, 19.3x)` |
| DeepSeek learned, B16/S2048 | `(254, 0.479, 39.6, 20.0x)` | `(254, 0.446, 44.0, 18.8x)` |
| Qwen3.8, B1/S2048 | `(355, 0.682, 1396, 22.6x)` | `(345, 0.627, 1284, 20.7x)` |
| Qwen3.8, B4/S2048 | `(454, 0.588, 4816, 26.1x)` | `(455, 0.583, 4772, 26.2x)` |
| Qwen3.8, B16/S2048 | `(496, 0.556, 18207, 27.6x)` | `(496, 0.555, 18191, 27.5x)` |
| Qwen4-35B-A3B, B1/S2048 | `(163, 0.870, 1802, 16.6x)` | `(163, 0.884, 1811, 16.7x)` |
| Qwen4-35B-A3B, B4/S2048 | `(201, 0.813, 6686, 20.3x)` | `(204, 0.842, 6898, 20.7x)` |
| Qwen4-35B-A3B, B16/S2048 | `(222, 0.806, 26426, 21.8x)` | `(229, 0.803, 26305, 22.3x)` |

The prior remained compatible with the Qwen equal-total-token partition check at B1/S2048, B2/S1024, and B4/S512. DeepSeek extrapolation beyond S2048 was not established. These limitations belong in the fit artifact and do not justify changing the one-law route-bank benchmark procedure.

A benchmark report must record the fit provenance, exact problem key, physical size, deterministic route-bank seed, vector count, timing policy and sample metadata, route entries, and complete route tensors or a digest of them. It must state that no captured data, medoid bank, alternate corpus, or synthetic timing control was used. Candidate and retained-parent timings must use identical frozen route tensors and the same allocation/launch contract. For paired IQ2_S, it must also record that J64 row-task descriptors were prepared for every route before timing.

The current optimization claim is therefore narrow: performance is improved or rejected under one declared fitted prior law for one declared workload family/problem type. Correctness and malformed-route coverage can be broader, but no broader route result can be used to silently change the optimization target.
