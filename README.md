# Efficient Deep Learning

**Research question.** When does reducing parameters, bytes or FLOPs make a transformer faster on a real GPU, how much predictive quality does it cost, and how well can we predict the outcome before deployment?

## Status

The repository currently contains an **analytical performance model** for dense and low-rank projections, applied to the Pythia-1B MLP expansion projection ($K = 2048 \to N = 8192$, BF16) on a nominal NVIDIA A10 BF16 dense configuration. It predicts operation counts, logical traffic, arithmetic intensity, break-even ranks, nominal Roofline times and projection speedups for 36 primary configurations (six workloads, one dense baseline and five factored ranks each), with a sensitivity analysis for hypothetical per-product overheads of 0, 2, 4 and 10 µs. Six separate diagnostic configurations near the dense ridge crossing ($M \in \{224, 256\}$, dense baseline plus ranks 512 and 1600) probe predictor disagreement and the non-monotonic speedup versus workload.

Analytical numbers are predictions from nominal hardware specifications, not measured GPU latency; the 0–10 µs overheads are illustrative assumptions. A curated empirical projection results page now reports a single unprofiled NVIDIA A10 CUDA-event study of synthetic projections, including calibrated effective-Roofline predictions, held-out primary/diagnostic scores, development coverage, H2 rank brackets, block variability and the focused profiling kernel-structure insight. Fitted rates there are effective model parameters, not physical hardware measurements; no model quality, training or language-model benchmark results are reported.

The repository also contains an optional **PyTorch synthetic projection benchmark** with a local dry run, a labelled CPU smoke test and bounded Modal entry points; raw outputs remain under ignored `artifacts/`. A PyTorch low-rank operator module implements truncated and activation-aware SVD with streaming uncentered input moments and a small synthetic CPU example. A single-projection Pythia-1B pilot, a 16-layer MLP expansion operator comparison, a full-model validation study, a validation sensitivity/error-propagation study and an H4 generation-timing pilot with cached-decoding diagnostics share offline dry runs, tiny synthetic CPU fixtures and bounded Modal entry points; returned raw evidence and failure diagnostics remain under ignored `artifacts/`. The bounded M2.6 H4 timing pilot completed on one A10: cached-vs-fresh diagnostics confirmed production/native-path equivalence (with genuine FP32 controls removing the BF16 discrepancies), and all six conditions were timed on paired generated requests. All compressed conditions were slower than dense; the validation-selected AA1536 layers 0–7 candidate measured 0.974x batch-1 synchronized wall request speedup (95% CI [0.962, 0.987]) while still meeting the +5% validation perplexity target, so it fails the 1.05x speed target (see `internal/reports/m2_6_pythia_h4_timing.md`). The single prespecified M2.7 final held-out WikiText-2 Raw test evaluation has also completed: on 62 test articles (287,215 eligible targets), both H3 equal-rank contrasts strongly favor activation-aware SVD, and the validation-selected candidate measured +2.467% test perplexity vs dense (95% CI [2.307%, 2.622%], completely below +5%) while retaining its M2.6 validation-prompt timing of ~0.974x batch-1 wall speedup; no further test evaluation was run (see `internal/reports/m2_7_pythia_heldout.md`).

- Analytical methodology: [`docs/analytical_performance_model.md`](docs/analytical_performance_model.md)
- Curated analytical outputs: [`results/analytical/`](results/analytical/)
- Empirical projection results and offline regeneration: [`results/projection_results/`](results/projection_results/)
- Synthetic benchmark methods: [`docs/synthetic_projection_benchmark.md`](docs/synthetic_projection_benchmark.md)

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

Regenerate the empirical projection tables and figure offline from the compact anonymized derived inputs under `results/projection_results/data/` (no raw run directory or private files needed), and run the small synthetic low-rank example:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/projection_results.py build
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/low_rank_operators.py
```

Offline Pythia-1B single-projection pilot checks (no network, model/corpus download, credentials or Modal call):

```bash
# Pure offline plan: no torch/transformers/datasets/Modal imports
uv run python experiments/pythia_projection.py dry-run

# Tiny seeded CPU fixture exercising hooks, masks, SVD reuse, metrics and BF16 diagnostics
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/pythia_projection.py synthetic-offline

# 16-layer Pythia-1B study offline dry run (pure offline plan)
uv run python experiments/pythia_projection.py layer-dry-run

# Full-model validation study offline dry run (optionally supply M2.3 metadata for the exclusion list)
uv run python experiments/pythia_full_model.py dry-run --m23-metadata artifacts/modal_pythia_layer_runs/<run>/metadata.json

# Verify an extracted compact full-model run and recompute paired bootstrap analysis locally
uv run python experiments/pythia_full_model.py analyze --run-dir artifacts/modal_pythia_full_model_runs/<run>

# Validation sensitivity study offline dry run and local analysis
uv run python experiments/pythia_sensitivity.py dry-run --m23-metadata artifacts/modal_pythia_layer_runs/<run>/metadata.json
uv run python experiments/pythia_sensitivity.py analyze --run-dir artifacts/modal_pythia_sensitivity_runs/<run>

# H4 generation-timing pilot offline dry run and local raw-data analysis
uv run python experiments/pythia_h4_timing.py dry-run --m23-metadata artifacts/modal_pythia_layer_runs/<run>/metadata.json
uv run python experiments/pythia_h4_timing.py analyze --run-dir artifacts/modal_pythia_h4_timing_runs/<run>

# M2.7 held-out evaluation offline dry run (no test access) and local verification
uv run python experiments/pythia_heldout.py dry-run
uv run python experiments/pythia_heldout.py analyze --run-dir artifacts/modal_pythia_heldout_runs/<run>
```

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
| `src/efficient_deep_learning/` | Reusable code. `projections.py` and `roofline.py`: analytical counts, thresholds, Roofline timing and speedup predictors. `synthetic_projection.py`: benchmark planning, schedules, rotation and memory estimates (pure Python). `projection_benchmark.py`: optional PyTorch operators, preparation, untimed sanity check and CUDA event/CPU smoke timing. `benchmark_results.py`: analytical linkage, summaries and run outputs. `projection_results.py`: empirical per-cell outcomes, H2 summaries, confusion audit and offline public outputs. `low_rank.py`: optional PyTorch truncated and activation-aware SVD plus streaming input moments. `pythia_projection.py`: single-projection Pythia-1B pilot planning, hooks/capture, window policy, CPU/GPU preparation comparison and numerics. `pythia_layers.py`: 16-layer Pythia-1B MLP expansion planning, shared-hook capture, per-layer spectra/operator/BF16 metrics and compact outputs. `pythia_full_model.py`: full-model validation planning, factor replacement, whole-article teacher-forcing scoring, KL diagnostic, paired bootstrap analysis and compact outputs. `pythia_validation_sensitivity.py`: fixed-grid alpha/half sensitivity, spread-position diagnostics, matched local/propagated errors, subset replacement and bootstrap/interaction analysis. `pythia_h4_timing.py`: H4 generation timing planning, cached greedy generation, projection/block replay, dense-fraction profiling, Amdahl predictions, raw timing analysis and verification. `pythia_cached_decoding.py`: memoized cache-interface resolution, cache-length and immutable snapshot helpers, and dtype-preserving BF16/FP32 promotion audits. `pythia_h4_diagnostics.py`: A/B/C/D cached-decoding grid, structural checks, FP32 screen, tiny GPTNeoX offline check, recovery decision rules and diagnostic evidence. `pythia_heldout.py`: M2.7 fixed six-condition held-out preparation/scoring, train/test split isolation, weighted NLL/bootstrap/contrasts, local verification and release-table/dry-run helpers. |
| `experiments/` | `analytical_performance_model.py` (primary/diagnostic analytical grids, overhead sensitivity, figures), `projection_results.py` (`derive`, `verify`, `build` empirical results CLI), `low_rank_operators.py` (synthetic low-rank numerical example), `pythia_projection.py` (`dry-run`, `synthetic-offline`, `layer-dry-run` CLI), `pythia_full_model.py` (`dry-run`, `analyze` full-model validation CLI), `pythia_sensitivity.py` (`dry-run`, `analyze` validation sensitivity CLI), `pythia_h4_timing.py` (`dry-run`, `analyze` H4 timing CLI), `pythia_heldout.py` (`dry-run`, `analyze` held-out CLI), `synthetic_projection_benchmark.py` (`dry-run`, `cpu-smoke`, `cuda-run` CLI), `profile_projection.py` (profiling plan dry run) and optional Modal entry points, including `modal_a10_pythia_projection.py`, `modal_a10_pythia_layers.py`, `modal_a10_pythia_full_model.py`, `modal_a10_pythia_sensitivity.py`, `modal_a10_pythia_h4_timing.py` and `modal_a10_pythia_heldout.py` (never invoked by local tests). |
| `docs/` | Public methods and reproduction notes. |
| `results/analytical/` | Curated analytical outputs: `primary_predictions.csv`, `product_breakdown.csv`, `overhead_sensitivity.csv`, `diagnostic_predictions.csv` and `figures/*.svg`. |
| `results/projection_results/` | Empirical projection results page, anonymized derived inputs, machine-readable tables and calibrated-prediction figure. |
| `tests/` | Automated checks for the analytical model, benchmark planning/operators/scheduling/budget/summaries, empirical projection results, low-rank operators, dry runs, H4 cached-decoding diagnostics/decision rules, M2.7 held-out scoring/bootstrap/isolation tests and optional Modal definitions (CUDA test marked and skipped without CUDA). |
