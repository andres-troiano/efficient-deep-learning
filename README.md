# Efficient Deep Learning

**Research question.** When does reducing parameters, bytes or FLOPs make a transformer faster on a real GPU, how much predictive quality does it cost, and how well can we predict the outcome before deployment?

## Status

The repository currently contains an **analytical performance model** for dense and low-rank projections, applied to the Pythia-1B MLP expansion projection ($K = 2048 \to N = 8192$, BF16) on a nominal NVIDIA A10 BF16 dense configuration. It predicts operation counts, logical traffic, arithmetic intensity, break-even ranks, nominal Roofline times and projection speedups for 36 primary configurations (six workloads, one dense baseline and five factored ranks each), with a sensitivity analysis for hypothetical per-product overheads of 0, 2, 4 and 10 µs. Six separate diagnostic configurations near the dense ridge crossing ($M \in \{224, 256\}$, dense baseline plus ranks 512 and 1600) probe predictor disagreement and the non-monotonic speedup versus workload.

All reported numbers are analytical predictions from nominal hardware specifications, not measured GPU latency. The 0–10 µs overheads are illustrative assumptions, not A10 measurements, and the overhead margin is a sensitivity measure under the assumed hardware rates and overhead model. No model quality, training or hardware measurements are reported yet.

The repository also contains an optional **PyTorch synthetic projection benchmark** with a local dry run, a labelled CPU smoke test and a bounded Modal entry point for a one-A10 pilot. It reuses the analytical shapes, identifiers and predictions and supports primary and separate diagnostic configurations. Local validation is CPU-only; a first authorized single A10 pilot was subsequently run with the bounded entry point, and its raw outputs are stored under ignored `artifacts/modal_pilot_runs/` (no curated public pilot results yet).

- Analytical methodology: [`docs/analytical_performance_model.md`](docs/analytical_performance_model.md)
- Curated analytical outputs: [`results/analytical/`](results/analytical/)
- Synthetic benchmark and future pilot: [`docs/synthetic_projection_benchmark.md`](docs/synthetic_projection_benchmark.md)

## Setup and tests

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. The core package has no runtime dependencies; `pytest` and `matplotlib` are development/analysis dependencies. PyTorch and Modal are optional extras (`benchmark` and `pilot`) imported lazily. No GPU, model files, credentials or network access at runtime are required for the analytical model, tests, dry run or CPU smoke test.

```bash
# Analytical-only environment and tests (PyTorch/Modal tests skip when extras are absent)
uv sync
uv run pytest

# Optional benchmark environment (PyTorch; CPU smoke and benchmark tests)
uv sync --extra benchmark
uv run pytest
```

Reproduce the curated CSVs and figures (written to `results/analytical/` as canonical SVGs, with 250 DPI PNG copies under `artifacts/figures/`, which is ignored by Git):

```bash
uv run python experiments/analytical_performance_model.py
```

The analytical experiment is deterministic and rerunnable without private inputs.

Local synthetic benchmark validation (no GPU or credentials required):

```bash
# Pilot dry run: writes a unique directory under artifacts/dry_runs/
uv run python experiments/synthetic_projection_benchmark.py dry-run

# Tiny labelled CPU smoke test (not GPU evidence): writes under artifacts/cpu_smoke/
uv run python experiments/synthetic_projection_benchmark.py cpu-smoke
```

The bounded Modal pilot is defined in `experiments/modal_a10_pilot.py`; it is never invoked by local tests. See the [synthetic benchmark documentation](docs/synthetic_projection_benchmark.md) for its bounds, environment, source inclusion, the first authorized run and remaining unverified items.

## Repository map

| Path | Contents |
|---|---|
| `src/efficient_deep_learning/` | Reusable code. `projections.py` and `roofline.py`: analytical counts, thresholds, Roofline timing and speedup predictors. `synthetic_projection.py`: benchmark planning, schedules, rotation and memory estimates (pure Python). `projection_benchmark.py`: optional PyTorch operators, preparation, untimed sanity check and CUDA event/CPU smoke timing. `benchmark_results.py`: analytical linkage, summaries and run outputs. |
| `experiments/` | `analytical_performance_model.py` (primary/diagnostic analytical grids, overhead sensitivity, figures), `synthetic_projection_benchmark.py` (`dry-run`, `cpu-smoke`, `cuda-run` CLI), `profile_projection.py` (profiling plan dry run) and optional Modal entry points `modal_a10_pilot.py` / `modal_a10_profile.py` (never invoked by local tests). |
| `docs/` | Public methods and reproduction notes. |
| `results/analytical/` | Curated analytical outputs: `primary_predictions.csv`, `product_breakdown.csv`, `overhead_sensitivity.csv`, `diagnostic_predictions.csv` and `figures/*.svg`. |
| `tests/` | Automated checks for the analytical model, benchmark planning/operators/scheduling/budget/summaries, dry run and optional Modal definition (CUDA test marked and skipped without CUDA). |
