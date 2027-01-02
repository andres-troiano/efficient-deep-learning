# When does low-rank compression accelerate transformer inference?

**On Pythia-1B, activation-aware SVD (AA) at rank 1024 sped up isolated MLP projections by 1.46× during batch-1 decode when aggregated across all 16 layers. In the full model, cached decode time per token was 8.6% longer (0.921× speedup).** At batch 8, the same factorization accelerated the measured full-model prefill phase by 1.089×, but the 63 subsequent cached decode steps (0.913× per token) outweighed that gain: the synchronized wall request was 0.920× (8.7% longer).

We compared five low-rank variants with the dense BF16 checkpoint on an NVIDIA A10. Each request used 128 input tokens and 64 greedy outputs. All five variants reduced static weight storage. All five were slower on synchronized wall request latency at both batch sizes.

For this workload, **we would keep the dense model**. Our target required fewer static weight bytes, at most a 5% relative increase in held-out test perplexity and at least a 1.05× synchronized wall request speedup at batch 1. The only compressed variant within the quality limit saved 16 MiB, or 0.83% of the model's BF16 weights. Its mean synchronized wall request latency over the 25 matched batch-1 requests was 653.80 ms, up from 636.92 ms for dense (2.65% longer; speedup 0.974×).

## Quality, storage and request latency

We compared dense with four full-16-layer variants—AA and truncated SVD (**T**) at ranks 1024 and 1536—and one partial variant selected on validation: AA at rank 1536 on blocks 0–7 only. Partial placement was tested only for that variant in the final six-configuration grid. Speedup is dense time divided by variant time, so values below 1 indicate slower execution; the last two columns are synchronized wall request speedups on validation prompts, computed from ratios of summed times.

| Variant | Blocks | BF16 saved | Test PPL | Change vs dense | Wall speedup B=1 | Wall speedup B=8 |
|---|---|---:|---:|---:|---:|---:|
| Dense | — | — | 12.57 | — | 1.000× | 1.000× |
| AA 1024 | 0–15 | 192 MiB | 18.18 | +44.69% | 0.921× | 0.920× |
| T 1024 | 0–15 | 192 MiB | 487.13 | +3,776.63% | 0.931× | 0.928× |
| AA 1536 | 0–15 | 32 MiB | 13.64 | +8.52% | 0.951× | 0.929× |
| T 1536 | 0–15 | 32 MiB | 38.04 | +202.73% | 0.947× | 0.936× |
| AA 1536 partial | 0–7 | 16 MiB | 12.88 | **+2.47%** | **0.974×** | **0.957×** |

**How to read the comparison.** Quality comes from teacher-forced WikiText-2 Raw test scoring with SDPA. Request speedup comes from a separate generation benchmark on validation prompts with eager attention and a KV cache. We kept each path fixed across variants. The experiment did not measure test-set latency. Wall speedups are ratios of summed times; medians quoted in the text are identified separately.

![Trade-off between held-out test perplexity change and synchronized wall request speedup](figures/study_overview.svg)

*Held-out test PPL change vs synchronized wall request speedup on validation prompts (not test-set timing). Filled circles: batch 1; open diamonds: batch 8. Horizontal bars: 95% matched-block timing intervals; vertical bars: 95% paired whole-article test-quality intervals (shared across batches). Shaded area: joint speed/quality target (speedup ≥1.05×, PPL increase ≤+5%); all compressed variants also save static weight bytes.*

The partial AA 1536 candidate (blocks 0–7) was selected on reused validation data (exploratory) before opening the test split. Its test perplexity rose 2.47% (95% interval 2.31–2.62%). Synchronized wall request speedup was 0.974× (0.962–0.987) at batch 1 and 0.957× (0.939–0.977) at batch 8. Every compressed request-speed interval lay below 1. Quality intervals use 5,000 paired whole-article bootstrap draws (seed 2027); timing intervals resample the five matched blocks 5,000 times (seed 2027).

[Full comparison with intervals and extra bits per token](tables/condition_release_table.csv) · [Phase timings and throughput](tables/h4_condition_summary.csv)

## Where the speedup disappeared

For **AA 1024** we timed isolated projections on captured inputs, replayed block 8 separately and measured generation through the whole model. Projection replay aggregates all 16 layers. Block replay measures block 8 only, with its surrounding operations and matched cache state.

| Batch | Phase | Projection replay (all 16 layers) | Block 8 replay (block 8 only) | Predicted phase (Amdahl) | Measured phase |
|---:|---|---:|---:|---:|---:|
| 1 | Prefill | 1.170× | 0.984× | 1.024× | 0.929× |
| 1 | Decode | 1.461× | 0.948× | 1.052× | 0.921× |
| 8 | Prefill | 1.430× | 1.084× | 1.076× | 1.089× |
| 8 | Decode | 1.315× | 0.950× | 1.040× | 0.913× |

At batch 8, median time to first token fell from 27.73 to 25.43 ms. Each subsequent cached token took 10.85 ms versus 9.81 ms for dense. The median prefill saving of 2.3 ms came once. The roughly 1 ms penalty per decode step applied 63 times. Median wall time for the full batch rose from 646 to 709 ms. These are medians; the phase speedups in the table and summary use ratios of summed times.

![Projection, block and model measurements alongside predictions for AA 1024](figures/gain_disappearance.svg)

### Could we predict this from the dense model? (H4)

Before timing compressed requests we estimated the share $f$ of dense phase time spent in the affected projections (using a separate instrumented dense pass). For isolated projection speedup $S$ aggregated over all 16 layers, Amdahl's model gives

$$
S_{\mathrm{phase}} = \frac{1}{(1-f)+f/S}.
$$

At batch 1 during decode, $f$ was about 15.6%. Combining that estimate with a 1.461× local gain predicted a decode-phase speedup of 1.052×. The measured full-model decode phase speedup was 0.921×.

**Dilution alone cannot reverse a gain.** For any $0<f\le1$ and local speedup $S>1$, a prediction above one follows (at $f=0$ it equals one). A wrong positive fraction within that range can change the predicted magnitude but cannot explain the sign. The local gain may change in context, or the factorization may add work outside the measured projection. We lack profiler traces or hardware counters for the generation run that would distinguish dispatch, memory traffic, launch overhead and other possible causes.

Across ten compressed-only comparisons (five variants × two batches; dense is 1 by construction), the model predicted seven synchronized wall request gains and we observed zero. Mean absolute relative prediction error (observed denominator) was 3.23% for prefill, 8.39% for decode and 8.18% for wall requests; the CUDA request-event cross-check agrees with wall to rounding and is not an independent sample. We kept the original predictions.

[Measurements by level](tables/h4_aa1024_levels.csv) · [Prediction errors](tables/h4_compressed_prediction_error_summary.csv) · [All predictions](tables/h4_prediction_comparison.csv)

## Which information should the factors preserve? (H3)

At a fixed rank both methods use the same multiplication shapes and storage. At rank 1024, changing how the factors were chosen brought test perplexity down from 487.13 to 18.18. Dense perplexity was 12.57.

The two prespecified tests compared mean negative log-likelihood (NLL) on identical targets. Negative differences favor activation-aware SVD.

| Rank across 16 blocks | AA minus T, nats/token | 95% paired article interval |
|---:|---:|---:|
| 1024 | −3.288 | [−3.351, −3.222] |
| 1536 | −1.026 | [−1.063, −0.990] |

![Paired test NLL differences at equal rank for activation-aware and truncated SVD](figures/h3_contrasts.svg)

*Negative values favor activation-aware SVD. Points and bars show the paired mean NLL difference and its 95% paired whole-article bootstrap interval (5,000 draws, seed 2027); ranks are reported separately.*

### How the approximation works

Write the expansion as $XW+b$, where $X$ has shape $n \times 2048$ and $W$ has shape $2048 \times 8192$. We approximate $W$ by $AB$ with inner dimension $r$ and compute $(XA)B+b$. The original bias is added after the second factor and before GELU. All other projections, attention, residual connections and the pretrained output head are unchanged.

Truncated SVD minimizes squared weight error. Activation-aware SVD weights errors by the dense uncentered input second moment. For each layer we collected the uncentered second moment $C=X^T X/n$ from 32,768 training positions and used $\lambda=10^{-3}\,\mathrm{tr}(C)/2048$. The objective is

$$
\frac{1}{n}\lVert X(W-AB)\rVert_F^2 + \lambda\lVert W-AB\rVert_F^2.
$$

We formed $R^T R=C+\lambda I$, truncated the SVD of $RW$ and used a triangular solve to recover the factors. Each layer reused one FP32 decomposition per method across the final ranks at fixed $\alpha$. Inference used BF16 factors without recovery training. The whitening step follows [SVD-LLM](https://arxiv.org/abs/2403.07378) (Wang et al.; [reference implementation](https://github.com/AIoT-MLSys-Lab/SVD-LLM)), adapted here as a one-shot per-layer construction. This comparison omits SVD-LLM's sequential weight updates and any recovery training.

### When local error gives the wrong ranking

On 1,024 matched positions across 52 validation articles, T 1536 had lower pre-bias/pre-GELU projection error than AA 1024 in **11 of 16 layers** on identical dense inputs. Yet AA 1024 produced lower NLL on the same positions (2.717 vs 3.488 nats/token). Its accumulated final hidden-state deviation from dense was also smaller (0.115 vs 0.536). This example shows why we evaluated full models after measuring individual projections. It cannot identify which layers caused the difference.

![Local projection errors and mean NLL for AA 1024 and T 1536](figures/local_error_counterexample.svg)

*Left: pre-bias/pre-GELU relative squared output error on 1,024 matched validation positions. Right: mean NLL on the matched subset, full validation and held-out test. Local error alone does not rank full-model quality here.*

[Paired test contrasts](tables/h3_contrasts.csv) · [Validation sensitivity and selection](tables/validation_sensitivity_summary.csv) · [Layer errors](tables/validation_local_projection_comparison.csv) · [Matched model outputs, summarized](tables/validation_matched_controls.csv) · [Propagation](tables/validation_propagated_deviation.csv)

## What the projection benchmark predicted (H1 and H2)

A dense projection stores $KN$ weights. Two factors store $r(K+N)$. With $K=2048$ and $N=8192$, storage and ideal arithmetic break even at rank 1638.4. The second multiplication and the intermediate tensor can move the measured crossover.

**H1.** On 15 primary held-out synthetic shapes per weight-reuse mode, a calibrated Roofline model sharply reduced median absolute percentage error for factored latency. Direction was harder to predict close to parity: FLOP-only and nominal Roofline predicted gains at all 15 primary shapes, while calibrated gain decisions were 13/15 (repeated) and 12/15 (rotating). Factored-latency errors measure absolute latency; gain decisions compare median paired speedup with 1.

| Weight reuse | FLOP-only factored-latency MdAPE | Nominal Roofline | Calibrated | Correct gain decisions, calibrated vs always gain |
|---|---:|---:|---:|---:|
| Repeated | 58.1% | 52.1% | 6.0% | 13/15 vs 12/15 |
| Rotating | 58.4% | 51.9% | 7.5% | 12/15 vs 13/15 |

**H2.** Across six input row counts and two reuse modes, the largest tested winning rank was 1280 in nine cases and 1536 in three. A win means median paired speedup >1; an exact tie is non-positive. The three wins at 1536 were only 0.27–1.11% above 1, inside the ±2% near-tie band. When every tested rank won, the crossover was left unlocated beyond the top tested rank 1536; no precise crossover is inferred. For $M=8$ rows with repeated weights, rank 1536 tied dense exactly at 1.000×—a gain-to-tie transition, not a loss. Other below-1 rank-1536 cells are losses. Development shapes ($M=1,128,1024$) are not scored; diagnostic shapes ($M=224,256$) are separate, and modes are not pooled.

[Projection study, predictions and figures](../projection_results/README.md) · [Scores](../projection_results/tables/performance_scores.csv) · [Speedups by rank](../projection_results/tables/h2_speedups.csv)

## Methods and limits

Detailed protocol, provenance, diagnostics and verification notes are collected in [methods.md](methods.md).

- **Checkpoint and data.** [EleutherAI Pythia-1B](https://huggingface.co/EleutherAI/pythia-1b/tree/f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2) (tokenizer same revision) and [Salesforce WikiText](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3), configuration `wikitext-2-raw-v1`; upstream model and corpus list Apache 2.0 and CC BY-SA 3.0. Public inputs exclude weights and corpus text.
- **Quality.** Calibration used train only. Validation screening was exploratory on reused data: the partial AA 1536 candidate was selected there; H3 contrasts were prespecified. All 62 test articles contributed 287,215 targets (1,024-token windows, stride 512, each target once; FP32 log-probabilities, FP64 sums). Quality intervals use 5,000 paired whole-article bootstrap draws, seed 2027.
- **Timing.** One A10 job used PyTorch 2.16.0+cu132 and Transformers 5.27.1 with device-resident inputs, fresh `DynamicCache`, last-token logits and fixed-length generation. Two warm-ups per condition/batch preceded five randomized blocks of five matched sets (300 observations). Request speedups are ratios of summed synchronized wall times; phase speedups are ratios of summed CUDA-event times, not ratios of medians. [Text path measured separately](tables/h4_text_path_summary.csv).
- **Uncertainty.** Timing intervals resample five matched blocks 5,000 times (seed 2027), describing variation within one job, not independent jobs or hardware. Wall spread exceeded 5% for AA 1024 batch 1 and partial AA 1536 batch 8. Median instrumented/clean phase-time ratios (1.015–1.201; +1.5% to +20.1%) limit [time-fraction estimates](tables/h4_profiling_summary.csv).
- **Numerical checks.** The cached helper matched native cached execution exactly in 192 cases. Versus fresh BF16 execution there were nine tolerance exceedances and 15 near-tie greedy changes. Six selected FP32 controls reduced discrepancies by over three orders of magnitude; they do not cover all 192 cases, and the native BF16 discrepancy remains disclosed.
- **Memory and scope.** The dense model has 1,929.82 MiB of BF16 weights; static savings exclude unchanged biases. The [allocator probe](tables/h4_allocator_probe_by_condition.csv) kept dense weights and all cached factor sets resident. Deployment memory, compiled execution, other GPUs, other models and serving under load remain open.

## Reproduce the analysis

From the repository root with project dependencies installed, run

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/low_rank_study.py build
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/low_rank_study.py verify
```

The [analysis script](../../experiments/low_rank_study.py) uses [anonymized inputs](data/) to rebuild [tables](tables/), [figures](figures/) and the [verification record](verification.json). It recomputes the main estimates and intervals from article scores and timing observations. It does not rerun inference or load corpus text. The [projection analysis](../projection_results/README.md) has its own inputs and build command.
