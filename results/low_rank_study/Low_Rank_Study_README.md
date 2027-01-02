# When does low-rank compression accelerate transformer inference?

**On Pythia-1B, activation-aware SVD at rank 1024 sped up isolated MLP projections by 1.46× during batch-1 decode. The full model took 8.6% longer per cached decode step.** At batch 8, the same factorization sped up prefill by 1.09×, but the 63 subsequent decode steps outweighed that gain.

We compared five low-rank variants with the dense BF16 checkpoint on an NVIDIA A10. Each request used 128 input tokens and 64 greedy outputs. All five variants reduced static weight storage. All five increased request latency at both batch sizes.

For this workload, **we would keep the dense model**. Our target required fewer weight bytes, at most a 5% increase in perplexity and at least 1.05× request speedup at batch 1. The only compressed variant within the quality limit saved 16 MiB, or 0.83% of the model's BF16 weights. Its average request took 653.80 ms, up from 636.92 ms.

## Quality, storage and request latency

We replaced the first linear projection of the MLP in all 16 transformer blocks or in blocks 0–7 only. **AA** means activation-aware SVD and **T** means truncated SVD. Speedup is dense time divided by variant time, so values below 1 indicate slower execution.

| Variant | Blocks | BF16 saved | Test PPL | Change vs dense | Speedup B=1 | Speedup B=8 |
|---|---|---:|---:|---:|---:|---:|
| Dense | — | — | 12.57 | — | 1.000× | 1.000× |
| AA 1024 | 0–15 | 192 MiB | 18.18 | +44.69% | 0.921× | 0.920× |
| T 1024 | 0–15 | 192 MiB | 487.13 | +3,776.63% | 0.931× | 0.928× |
| AA 1536 | 0–15 | 32 MiB | 13.64 | +8.52% | 0.951× | 0.929× |
| T 1536 | 0–15 | 32 MiB | 38.04 | +202.73% | 0.947× | 0.936× |
| AA 1536 | 0–7 | 16 MiB | 12.88 | **+2.47%** | **0.974×** | **0.957×** |

**How to read the comparison.** Quality comes from teacher-forced WikiText-2 Raw test scoring with SDPA. Latency comes from a separate generation benchmark on validation prompts with eager attention and a KV cache. We kept each path fixed across variants. The experiment did not measure test-set latency.

![Paired differences in test loss at equal rank and the trade-off between test perplexity and request speedup](figures/study_overview.svg)

The partial AA 1536 variant was selected on validation data before opening the test split. Its test perplexity rose 2.47% (95% interval 2.31–2.62%). Request speedup was 0.974× (0.962–0.987) at batch 1 and 0.957× (0.939–0.977) at batch 8. Every compressed request-speed interval lay below 1. Intervals shown throughout are 95% paired bootstrap intervals.

[Full comparison with intervals and extra bits per token](tables/condition_release_table.csv) · [Phase timings and throughput](tables/h4_condition_summary.csv)

## Where the speedup disappeared

For **AA 1024** we timed projections on captured inputs, replayed transformer block 8 separately and measured generation through the whole model. Projection replay aggregates all 16 layers. Block replay measures a single block with its surrounding operations and matched cache state.

| Batch | Phase | Projection | Block 8 | Predicted model phase | Measured model phase |
|---:|---|---:|---:|---:|---:|
| 1 | Prefill | 1.170× | 0.984× | 1.024× | 0.929× |
| 1 | Decode | 1.461× | 0.948× | 1.052× | 0.921× |
| 8 | Prefill | 1.430× | 1.084× | 1.076× | 1.089× |
| 8 | Decode | 1.315× | 0.950× | 1.040× | 0.913× |

At batch 8, median time to first token fell from 27.73 to 25.43 ms. Each subsequent step took 10.85 ms versus 9.81 ms for dense. The median prefill saving of 2.3 ms came once. The roughly 1 ms penalty per decode step applied 63 times. Median wall time for the full batch rose from 646 to 709 ms.

![Projection, block and model measurements alongside predictions for AA 1024](figures/gain_disappearance.svg)

### Could we predict this from the dense model? (H4)

Before timing compressed requests we estimated the share $f$ of dense phase time spent in the affected projections. For isolated projection speedup $S$, Amdahl's model gives

$$
S_{\mathrm{phase}} = \frac{1}{(1-f)+f/S}.
$$

At batch 1 during decode, $f$ was about 15.6%. Combining that estimate with a 1.461× local gain predicted 1.052×. The measured phase speedup was 0.921×.

**Dilution alone cannot reverse a gain.** For any positive fraction up to one, a local speedup above one yields a prediction above one. An inaccurate fraction within that range can change the predicted magnitude but cannot explain the sign. The local gain may change in context, or the factorization may add work outside the measured projection. We lack generation traces that would distinguish dispatch, memory traffic, launch overhead and other possible causes.

Across ten comparisons (five variants × two batches), the model predicted seven request gains and we observed zero. Mean absolute relative prediction error was 3.23% for prefill, 8.39% for decode and 8.18% for wall requests. We kept the original predictions.

[Measurements by level](tables/h4_aa1024_levels.csv) · [Prediction errors](tables/h4_compressed_prediction_error_summary.csv) · [All predictions](tables/h4_prediction_comparison.csv)

## Which information should the factors preserve? (H3)

At a fixed rank both methods use the same multiplication shapes and storage. At rank 1024, changing how the factors were chosen brought test perplexity down from 487.13 to 18.18. Dense perplexity was 12.57.

The two prespecified tests compared mean negative log-likelihood (NLL) on identical targets. Negative differences favor activation-aware SVD.

| Rank across 16 blocks | AA minus T, nats/token | 95% paired article interval |
|---:|---:|---:|
| 1024 | −3.288 | [−3.351, −3.222] |
| 1536 | −1.026 | [−1.063, −0.990] |

### How the approximation works

Write the expansion as $XW+b$, where $W$ has shape $2048 \times 8192$. We approximate $W$ by $AB$ with inner dimension $r$ and compute $(XA)B+b$. GELU follows the bias. All other projections, attention, residual connections and the pretrained output head are unchanged.

Truncated SVD minimizes squared weight error. Activation-aware SVD gives more weight to directions the dense model actually uses. For each layer we collected the uncentered second moment $C=X^T X/n$ from 32,768 training positions and used $\lambda=10^{-3}\,\mathrm{tr}(C)/2048$. The objective is

$$
\frac{1}{n}\lVert X(W-AB)\rVert_F^2 + \lambda\lVert W-AB\rVert_F^2.
$$

We formed $R^T R=C+\lambda I$, truncated the SVD of $RW$ and used a triangular solve to recover the factors. Each layer reused one FP32 decomposition per method across ranks. Inference used BF16 factors without recovery training. The whitening step follows [SVD-LLM](https://arxiv.org/abs/2403.07378). This comparison omits sequential weight updates.

### When local error gives the wrong ranking

On 1,024 matched positions across 52 validation articles, T 1536 had lower pre-bias projection error than AA 1024 in **11 of 16 layers** on identical dense inputs. Yet AA 1024 produced lower NLL on the same positions (2.717 vs 3.488 nats/token). Its accumulated final hidden-state deviation was also smaller. This example shows why we evaluated full models after measuring individual projections. It cannot identify which layers caused the difference.

![Local projection errors and accumulated hidden-state deviations for AA 1024 and T 1536](figures/local_error_counterexample.svg)

[Paired test contrasts](tables/h3_contrasts.csv) · [Validation sensitivity and selection](tables/validation_sensitivity_summary.csv) · [Layer errors](tables/validation_local_projection_comparison.csv) · [Matched model outputs, summarized](tables/validation_matched_controls.csv) · [Propagation](tables/validation_propagated_deviation.csv)

## What the projection benchmark predicted (H1 and H2)

A dense projection stores $KN$ weights. Two factors store $r(K+N)$. With $K=2048$ and $N=8192$, storage and ideal arithmetic break even at rank 1638.4. The second multiplication and the intermediate tensor can move the measured crossover.

**H1.** On 15 held-out synthetic shapes per weight-reuse mode, a calibrated Roofline model sharply reduced median absolute percentage error for factored latency. Direction was harder to predict close to parity.

| Weight reuse | FLOP-only error | Nominal Roofline | Calibrated | Correct gain decisions, calibrated vs always gain |
|---|---:|---:|---:|---:|
| Repeated | 58.1% | 52.1% | 6.0% | 13/15 vs 12/15 |
| Rotating | 58.4% | 51.9% | 7.5% | 12/15 vs 13/15 |

**H2.** Across six input row counts and two reuse modes, the largest tested winning rank was 1280 in nine cases and 1536 in three. The three wins at 1536 were only 0.27–1.11%, inside the ±2% near-tie band. When every tested rank won, the grid left the crossover unlocated. At eight rows with repeated weights, rank 1536 tied dense exactly.

[Projection study, predictions and figures](../projection_results/README.md) · [Scores](../projection_results/tables/performance_scores.csv) · [Speedups by rank](../projection_results/tables/h2_speedups.csv)

## Methods and limits

- **Checkpoint and data.** [EleutherAI Pythia-1B](https://huggingface.co/EleutherAI/pythia-1b/tree/f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2) and its tokenizer share the linked revision. We used [Salesforce WikiText](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3), configuration `wikitext-2-raw-v1`. The upstream model and corpus list Apache 2.0 and CC BY-SA 3.0 respectively. The public inputs exclude model weights and corpus text.
- **Quality.** Calibration used train only. We screened placements and regularization on 52 validation articles and fixed the six configurations before one test evaluation. All 62 test articles contributed 287,215 eligible targets. We used 1,024-token windows with stride 512 within articles, scoring each target once. PPL is the exponential of summed NLL divided by target count. Log probabilities used FP32 and sums used FP64. Intervals use 5,000 paired whole-article bootstrap draws, seed 2027.
- **Timing.** One A10 job used PyTorch 2.16.0+cu132 and Transformers 5.27.1 with device-resident inputs, fresh DynamicCache per request, last-token logits and fixed-length generation. Two warm-ups per condition and batch preceded five randomized blocks of five matched sets, giving 300 observations. Speedups use ratios of summed synchronized wall times. CUDA events measure time to first token and the 63 cached steps. [Text processing was measured separately](tables/h4_text_path_summary.csv).
- **Uncertainty.** Timing intervals resample five matched blocks 5,000 times, seed 2027. They describe variation within one job. Wall speedup spread exceeded 5% for AA 1024 at batch 1 and partial AA 1536 at batch 8. Separate instrumentation changed median phase times by 1.5–20.1%, which limits [time-fraction estimates](tables/h4_profiling_summary.csv).
- **Numerical checks.** The cached helper matched native cached execution exactly in 192 cases. Comparing cached with fresh BF16 execution yielded nine tolerance exceedances and 15 greedy changes near ties. All six selected FP32 controls reduced discrepancies by over three orders of magnitude.
- **Memory and scope.** The dense model has 1,929.82 MiB of BF16 weights. Static savings exclude unchanged biases. The [allocator probe](tables/h4_allocator_probe_by_condition.csv) kept dense weights and multiple factor sets resident. Deployment peak memory, compiled execution, other GPUs, other models and serving under load remain open questions.

## Reproduce the analysis

From the repository root with project dependencies installed, run

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/low_rank_study.py build
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/low_rank_study.py verify
```

The [analysis script](../../experiments/low_rank_study.py) uses [anonymized inputs](data/) to rebuild [tables](tables/), [figures](figures/) and the [verification record](verification.json). It recomputes the main estimates and intervals from article scores and timing observations. It does not rerun inference or load corpus text. The [projection analysis](../projection_results/README.md) has its own inputs and build command.
