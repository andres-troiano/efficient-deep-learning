# Efficient Deep Learning

**Research question.** When does reducing parameters, bytes or FLOPs make a transformer faster on a real GPU, how much predictive quality does it cost, and how well can we predict the outcome before deployment?

## Status

The repository currently contains an **analytical performance model** for dense and low-rank projections, applied to the Pythia-1B MLP expansion projection ($K = 2048 \to N = 8192$, BF16) on a nominal NVIDIA A10 BF16 dense configuration. It predicts operation counts, logical traffic, arithmetic intensity, break-even ranks, nominal Roofline times and projection speedups for 36 primary configurations (six workloads, one dense baseline and five factored ranks each), with a sensitivity analysis for hypothetical per-product overheads of 0, 2, 4 and 10 µs. Six separate diagnostic configurations near the dense ridge crossing ($M \in \{224, 256\}$, dense baseline plus ranks 512 and 1600) probe predictor disagreement and the non-monotonic speedup versus workload.

All reported numbers are analytical predictions from nominal hardware specifications, not measured GPU latency. The 0–10 µs overheads are illustrative assumptions, not A10 measurements, and the overhead margin is a sensitivity measure under the assumed hardware rates and overhead model. No model quality, training or hardware measurements are reported yet.

- Methodology: [`docs/analytical_performance_model.md`](docs/analytical_performance_model.md)
- Curated outputs: [`results/analytical/`](results/analytical/)

## Setup and tests

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. The core package has no runtime dependencies; `pytest` and `matplotlib` are development/analysis dependencies. No GPU, model files, credentials or network access at runtime are required for the model, tests or experiment.

```bash
uv sync
uv run pytest
```

Reproduce the curated CSVs and figures (written to `results/analytical/` as canonical SVGs, with 250 DPI PNG copies under `artifacts/figures/`, which is ignored by Git):

```bash
uv run python experiments/analytical_performance_model.py
```

The experiment is deterministic and rerunnable without private inputs.

## Repository map

| Path | Contents |
|---|---|
| `src/efficient_deep_learning/` | Reusable analytical code. `projections.py`: exact weight, FLOP and logical-traffic counts, reductions and break-even thresholds. `roofline.py`: hardware description, per-product Roofline timing, speedup predictors, overhead margins and workload crossovers. |
| `experiments/` | Runnable studies. `analytical_performance_model.py` generates the primary grid, diagnostic grid, overhead sensitivity and figures (SVG plus PNG copies). |
| `docs/` | Public methods and reproduction notes. |
| `results/analytical/` | Curated analytical outputs: `primary_predictions.csv`, `product_breakdown.csv`, `overhead_sensitivity.csv`, `diagnostic_predictions.csv` and `figures/*.svg`. |
| `tests/` | Automated checks for the analytical model and experiment outputs. |
