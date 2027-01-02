# When CUDA Graphs Reverse the Ranking of Dense and Low-Rank Inference

**On one NVIDIA A10 with Pythia-1B in BF16, switching the dense model from eager execution to explicit CUDA Graph decode replay gave a 2.079× synchronized wall request speedup for the original batch-1 128-prompt/64-output workload. Under that same replay path, AA1024 added only a 1.086× speedup over dense replay.** The incremental factorization value is smaller than the execution speedup and depends on workload and runtime. This is a mechanism study: dense BF16 remains the practical baseline, and AA1024 remains a diagnostic target that failed the historical quality constraint.

Here **AA1024** is activation-aware SVD at rank 1024 on all 16 MLP expansion projections (`gpt_neox.layers.i.mlp.dense_h_to_4h`), with BF16 factors and the original bias after the second linear map. **AA1536 partial** means activation-aware SVD at rank 1536 on blocks 0–7 only. Historical public quality summaries (not re-evaluated here) report held-out WikiText-2 Raw test perplexity changes of **+44.69%** for AA1024 and **+2.47%** (95% CI 2.31–2.62%) for AA1536 partial; the latter saved **16 MiB** of static BF16 weights. See [historical quality context](tables/quality_context.csv) and the [existing low-rank study](../low_rank_study/README.md).

## 1. Practical question: does factorization help on the same workload and execution path?

In the six-cell full-request comparison (batch 1, 128 prompt tokens, 64 generated tokens; 10 randomized paired blocks × 5 matched prompts = 50 observations per cell; one A10):

| Representation | Eager wall mean [95% CI] | Replay wall mean [95% CI] | Eager→replay speedup | Eager speedup vs dense | Replay speedup vs dense |
|---|---:|---:|---:|---:|---:|
| Dense BF16 | 701.18 ms [697.84, 704.00] | 337.26 ms [336.95, 337.54] | **2.079×** [2.070, 2.087] | 1.000× | 1.000× |
| AA1024 | 750.77 ms [745.63, 755.67] | 310.43 ms [310.12, 310.70] | **2.418×** [2.402, 2.434] | **0.934×** [0.931, 0.938] | **1.086×** [1.085, 1.088] |
| AA1536 partial (blocks 0–7) | 722.02 ms [717.42, 726.02] | 336.81 ms [336.45, 337.18] | 2.144× [2.129, 2.156] | 0.971× [0.968, 0.974] | **1.0013×** [0.9999, 1.0025] |

Speedups are dense/variant (or eager/replay) ratios of summed synchronized wall times; values above 1 mean faster. In eager execution AA1024 was **7.07% slower** than dense; under replay it was **8.18% faster**. The interaction ratio is `R = (AA replay / dense replay) / (AA eager / dense eager) = 0.8597` [0.8551, 0.8645] (cached-decode `R = 0.8542` [0.8498, 0.8588]); `R < 1` means replay benefits AA1024 relative to dense.

The independent anchor A from the five-workload map is a separate run and is **not pooled** with the table above. It repeats the same direction: dense eager→replay `2.0836×` [2.0712, 2.0959], AA1024 own replay speedup `2.4288×` [2.4103, 2.4511], AA1024 incremental speedup vs dense replay `1.0891×` [1.0862, 1.0915], eager ratio `1.0703` [1.0661, 1.0745], replay ratio `0.9182` [0.9162, 0.9206], and `R = 0.8579` [0.8542, 0.8624]. See [primary request summary](tables/primary_request_summary.csv), [primary request effects](tables/primary_request_effects.csv) and [anchor summary](tables/anchor_request_summary.csv).

**Practical quality-qualified comparison.** AA1536 partial saved 16 MiB of static weights and had the smallest historical quality penalty, but under replay it reached only **`1.0013×` [0.9999, 1.0025]** versus dense replay, with both the point estimate and entire 95% interval below the 1.05× request-speedup target (the interval also crosses parity). Under eager execution it was slower than dense (`1.0297×` latency ratio). No new quality evaluation, tuning, rank selection or deployment-memory claim is made.

![Matched-runtime ranking](figures/matched_runtime_ranking.svg)

*Left: mean synchronized wall request latency for the six-cell full-request comparison. Middle: eager→replay speedup within each representation; the independent workload-map anchor A is shown with open diamonds and not pooled. Right: factorization speedup versus matched dense under the same runtime; the 1.05× target is drawn on the speedup axis, never on a raw latency ratio. Error bars are 95% matched-block bootstrap intervals (ratio of sums, 5,000 resamples, seed 2027.*

## 2. Evidence chain

### 2.1 The eager regression reproduces; uncorrected trace gaps are excluded

In the eager request comparison (5 randomized blocks × 5 matched prompt sets × 2 conditions × 2 batches = 100 rows; 25 observations per condition/batch), AA1024 was slower than dense:

- Batch 1: wall speedup `0.9374×` [0.9174, 0.9633] (+6.68% time), decode per token `0.9374×` [0.9182, 0.9625], prefill time to first token `0.9360×` [0.8744, 1.0043] (interval crosses 1).
- Batch 8: wall `0.9326×` [0.9196, 0.9449] (+7.23%), decode `0.9268×` [0.9134, 0.9393], while prefill was faster `1.0839×` [1.0754, 1.0923].

Values are for repeated matched measurements within one job, not independent prompt-population samples. Uncorrected trace-gap and module-attribution fields from this eager-request scope were invalid and are **not** included in the public inputs or used in any analysis. Full numbers are in [eager request effects](tables/eager_request_effects.csv).

### 2.2 Corrected traces: thousands of kernels execute, one graph is submitted

The corrected forced-history eight-step traces separate the amount of GPU work from how it is submitted:

- Dense executed **4,080 kernels** in both eager and replay; AA1024 executed **4,208 kernels** in both. Within each representation the eager and replay **kernel-name multisets were identical** (0 mismatches).
- Eager host submission issued 4,080 (dense) and 4,208 (AA1024) kernel launches; replay issued **one `cudaGraphLaunch`** per trace and zero per-kernel launches.
- The aggregate extra 128 kernels for AA1024 are consistent with one extra linear call per replaced layer per decoded step (16 layers × 8 steps); this is an aggregate count, not direct family attribution.
- In the clean matched eight-step segment (10 randomized paired blocks × 5 matched histories = 50 observations per cell), dense eager/replay means were 90.68/40.70 ms and AA1024 eager/replay 96.63/37.24 ms. Eager AA/dense ratio was `1.0656` [1.0648, 1.0665], replay ratio `0.9148` [0.9130, 0.9168], dense replay speedup `2.2277×` [2.2234, 2.2324], AA1024 replay speedup `2.5949×` [2.5913, 2.5997], and **`R = 0.8585` [0.8569, 0.8603]** (CUDA-event cross-check `R = 0.8585` [0.8568, 0.8603]).
- Active-module eager trace attribution (separate module-range pass): MLP-expansion linear GPU event-duration sums were **9.55 ms dense vs 6.34 ms AA1024**, while other linear (22.31 vs 22.30 ms), attention (1.16 vs 1.18), cache (2.97 vs 2.97) and other compute (5.83 vs 5.80) were similar.
- **Strong profiling perturbation:** plain profiled/unprofiled wall ratios were `1.626×` dense eager and `1.313×` AA1024 eager, versus `1.033×` and `1.039×` under replay. A separate unprofiled module-range hook pass added 28.92 ms dense (ratio 1.318) and 11.12 ms AA1024 (ratio 1.094). Trace timings are perturbed diagnostics, never substituted for clean timing.
- Corrected plain-trace internal gaps were 105.1 ms dense eager and 115.7 ms AA1024 eager versus 0.81 and 0.80 ms under replay. These are timeline observations and are **not** a measurement of exact CPU time saved.

This segment excludes prefill, staging and setup: it is not an end-to-end generation speedup. Replay staging outside the segment averaged 12.82 ms (dense) and 13.35 ms (AA1024) eager versus 0.27–0.28 ms replay. Tables: [segment summary](tables/decode_segment_summary.csv), [segment effects](tables/decode_segment_effects.csv), [trace summary](tables/decode_trace_summary.csv), [kernel comparisons](tables/decode_trace_kernel_comparisons.csv), [active-module attribution](tables/decode_trace_family_attribution.csv), [instrumentation](tables/decode_trace_instrumentation.csv).

![Mechanism figure](figures/mechanism.svg)

*Eager regression, kernel/submission counts, corrected trace gaps, active-module timing, clean eight-step interaction and profiling perturbation. Perturbed trace diagnostics are kept separate from clean timing.*

### 2.3 Full greedy requests and capture setup

The full-request comparison adds fresh prefill, first-token production, post-prefill staging, on-device greedy token feedback and all 63 cached decode steps inside synchronized wall time. Every request performs its own fresh prefill and prefix-KV copy; tokens are never read back to the host between steps; no precomputed prompt KV is reused during scoring.

An explicit graph for a **fixed** prompt length, batch, output length and cache layout differs from a general serving runtime: it is captured once per representation and shape, replays a fixed number of decode steps, and still depends on eager prefill and per-request prefix staging. It does not provide dynamic batching, variable output lengths, cache eviction or request scheduling. Capture setup and warm-up are therefore reported separately from recurring request work: full-request main-graph setup was 2.18–2.36 s per representation (including two side-stream warm-up iterations plus pure capture) and amortized after **6 requests** against each model's own eager saving. Correctness preflight, balanced warm-up requests, common loading and factor construction are separate. Capture setup and warm-up definitions are in [capture setup summary](tables/capture_setup_summary.csv).

### 2.4 Workload map: where the reversal holds and where it changes size

Five workloads vary output length, prompt length and batch (5 randomized paired blocks × 5 prompt sets × 4 cells = 100 scored requests per workload, 500 total; 25 observations per cell):

- **A (1×128→64), B (1×128→4), D (1×1024→64), E (8×128→64):** AA1024 lost in eager and won under replay. The incremental replay speedup over dense was `1.089×` (A), `1.008×` (B), `1.080×` (D) and `1.057×` (E); `R` was 0.858, 0.933, 0.870 and 0.873, all intervals below 1.
- **B is barely a win:** AA1024's absolute replay advantage over dense was only **0.25 ms** (30.39 vs 30.64 ms mean wall; replay latency ratio `0.9919` [0.9893, 0.9952]), against the historical **+44.69%** test-perplexity penalty. It wins neither magnitude nor practicality.
- **C (1×1024→4) changes the eager sign:** AA1024 was **4.24% faster than dense even eager** (`AA/dense = 0.9576` [0.9549, 0.9602]) and 5.33% faster under replay (`0.9467` [0.9435, 0.9494]), with `R = 0.9887` [0.9864, 0.9907] closest to parity.
- **Why C's replay benefit is small:** first-token time is 65–68% of wall at C, but that share alone does not explain it. Dense C wall was 61.44 ms eager and 59.69 ms replay: first token stayed ~40 ms, decode over only three cached steps fell from 21.20 to 19.03 ms, and replay staging added 0.61 ms. Compare D (same 1024-token prompts, 64 outputs): dense decode fell from 797.79 to 387.08 ms and wall speedup rose to `1.9615×` [1.9497, 1.9734]. Compare B (same 4 outputs, 128-token prompts): shorter prefill left decode a larger share (40.36 vs 15.09 ms), giving `1.8230×` speedup at B versus `1.0292×` at C. The small C replay benefit reflects the short decode window and staging against an eager prefill, not high first-token share alone.
- **Cross-workload contrasts are descriptive, not uniquely causal.** A→B reduces output length 64→4 on the same short prompts: AA/dense replay ratio rises (worsens) by `1.080×` [1.076, 1.085], dense replay speedup falls to `0.875×` [0.866, 0.884] of A. B→C changes prompt 128→1024 at 4 outputs (different short vs long tokens): dense speedup ratio `0.565×` [0.560, 0.569]. C→D changes output 4→64 on the same long prompts: dense speedup ratio `1.906×` [1.893, 1.919]. A→D increases prompt 128→1024 at 64 outputs (aligned long prompts): dense speedup ratio `0.941×` [0.933, 0.950]. A→E changes batch 1→8 using different original prompt sets: dense speedup ratio `0.937×` [0.929, 0.946] and AA1024 speedup ratio `0.922×` [0.902, 0.942]. Interval methods resample blocks independently across workloads; they are within-job descriptive contrasts, not isolated-dimension causal effects.
- **Scope notes:** workloads were processed in order A, B, C, E, D. Long prompts for C/D were all aligned to the same articles and start offsets as the short prompts (5/5; no fallback, no padding); context requirement max 1087 vs declared capacity 2048. Batch-8 E uses different prompt sets than A. Some E wall-derived block spreads exceed the 5% flag (`R` 5.16%, AA replay speedup 6.61%, AA eager cell mean 6.64%); point estimates and intervals are reported with these flags, and no slow observations were dropped. Output lengths 4 and 64 bracket a change in the eager sign at 1024 prompts but do not identify an exact crossover; no linear per-token model is used. All individual block estimates are retained.

![Workload map](figures/workload_map.svg)

*Factorization latency change within runtime, replay speedup within each model, interaction R and measured prefill share across workloads A–E. Error bars: 95% matched-block bootstrap intervals (ratio of sums).*

Tables: [workload latency summary](tables/workload_latency_summary.csv), [workload effects](tables/workload_effects.csv), [AA-minus-dense phase breakdown in ms](tables/workload_additive_breakdown.csv), [effect contrasts](tables/workload_effect_contrasts.csv), [cell wall contrasts](tables/workload_cell_wall_contrasts.csv), [block estimates](tables/block_estimates.csv).

## 3. Resource interpretation

Capture amortization uses unrounded values: setup is per-representation main-graph capture including side-stream warm-up iterations (two for the full-request and workload-map graphs; three recorded in the forced-segment capture routine); recurring saving is mean synchronized wall time saved versus that model's own eager path. Balanced warm-up requests, correctness preflight, common model/data loading and factor construction are excluded. At 128→64, setup amortized after **6 requests** for dense, AA1024 and AA1536 partial. Across workloads, amortization was 6–8 requests for A/B/D/E, but **129 requests dense / 99 AA1024 at C**, where recurring savings are only 1.74/2.32 ms. See [capture setup summary](tables/capture_setup_summary.csv).

Normalized warm compute estimates use total synchronized wall request seconds / total generated tokens × 1,000,000 × combined hourly rate / 3600. A batch request counts `B*G` generated tokens (e.g., 64 for batch 1, 512 for batch 8). Combined rate-card assumption: `$0.99` GPU/h + 2 CPU cores × `$0.0473`/core/h + 16 GiB × `$0.008`/GiB/h = `$1.2126`/h; GPU-only `$0.99`/h is reported separately. These are **model-based warm compute estimates** for scored request wall time, excluding capture, warm-up, preflight, setup, idle time, credits and service overhead; they are not invoices. Pooling the four arms in a workload gives a benchmark average, not a configuration's inference cost; the [per-workload, per-representation, per-runtime table](tables/warm_compute_costs.csv) gives configuration-specific rows. Combined-rate USD per million output tokens:

| Scope / workload | Dense eager | Dense replay | AA1024 eager | AA1024 replay |
|---|---:|---:|---:|---:|
| Full-request 128→64 | 3.690 | 1.775 | 3.951 | 1.634 |
| A · 1×128→64 | 3.715 | 1.783 | 3.977 | 1.637 |
| B · 1×128→4 | 4.704 | 2.580 | 4.999 | 2.559 |
| C · 1×1024→4 | 5.174 | 5.027 | 4.954 | 4.759 |
| D · 1×1024→64 | 4.402 | 2.244 | 4.685 | 2.079 |
| E · 8×128→64 | 0.572 | 0.293 | 0.621 | 0.277 |

## 4. Protocol, boundaries and verification

- **Original predictions kept separate:** pre-timing prediction statements are preserved verbatim in [predeclared predictions](tables/predeclared_predictions.csv) and [`data/predeclared_predictions.json`](data/predeclared_predictions.json), separate from retrospective effect tables. The segment prediction was `R < 1` if replay removes a disproportionate submission penalty; the full-request primary prediction was AA1024 slower eager and faster replay; the workload predictions were recurrence at A, reduced absolute replay advantage at B, and smaller dense replay speedup at C than A. Point directions were consistent with these predeclared statements; intervals are reported separately.
- **Boundaries and units:** all boundary columns are explicitly labeled in milliseconds in [boundary validation](tables/boundary_validation.csv). The phase residual (`request event − (first token + staging + decode)`) had maximum absolute value `5.8e-5 ms`; stored vs recomputed residuals differed by at most `3.7e-9 ms`; wall−event per request differed by at most `0.673 ms` in the eager-request scope and `0.142 ms` across full-request/workload-map scopes; the algebraic wall/event/phase reconciliation identity gap was `0 ms`. These boundary differences are retained, not mixed with phase units or hidden in means.
- **Correctness and implementation controls (retained summaries):** 230/230 workload-map preflight rows, 69/69 full-request preflight rows and 26/26 segment preflight rows passed; 200 balanced warm-up rows, 60 full-request warm-up rows, 40 segment warm-up rows and 8 eager-request warm-up rows were separate. Factor checks, prompt identity/hash checks, restoration/dtype checks, eager attention, `DynamicCache`, on-device greedy feedback and genuine graph-handle launch checks passed. Public inputs contain no raw prompts, article IDs, token IDs, text, logits, KV, weights, raw traces, logs or credentials. Details: [methods](methods.md).
- **Rebuild and verify offline** from the 13 allowlisted files under [`data/`](data/) only; this reanalyzes saved timing rows and compact audited summaries and does not rerun GPU inference:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/cuda_graph_study.py build
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/cuda_graph_study.py verify
```

The build writes the 21 tables under [`tables/`](tables/), three SVG figures under [`figures/`](figures/) and [`verification.json`](verification.json). The verifier recomputes from public inputs, checks numerical agreement with retained analysis references (4,429 numeric comparisons across scopes, plus trace checks) and confirms existing tables and verification. See [methods](methods.md) for estimators, pairing, intervals, resource assumptions, prompts, trace scope and limitations.
