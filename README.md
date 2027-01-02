# Efficient Deep Learning

**Research question.** When does reducing parameters, bytes or FLOPs make a transformer faster on a real GPU, how much predictive quality does it cost, and how well can we predict the outcome before deployment?

## First study: when does low-rank compression accelerate transformer inference?

On one NVIDIA A10 running EleutherAI Pythia-1B in BF16 (validation-prompt generation with 128 prompt tokens and 64 greedy output tokens; held-out WikiText-2 Raw test quality by teacher forcing), **no tested low-rank MLP expansion factorization met the practical target** of fewer static weight bytes, at most +5% relative held-out test-perplexity change, and at least 1.05× synchronized wall request speedup at batch 1. The only compressed variant within the quality target (activation-aware SVD rank 1536 on blocks 0–7 only; exploratory validation-selected) saved 16 MiB and measured **+2.47%** held-out test perplexity change (95% CI 2.31–2.62%), but its mean batch-1 synchronized wall request latency was 653.80 ms versus 636.92 ms for dense (0.974× speedup; 95% CI 0.962–0.987), and 0.957× at batch 8. All five compressed variants were slower than dense at both batches. Activation-aware SVD strongly outperformed truncated SVD at equal rank on held-out test quality. Quality used teacher-forced SDPA; timing used validation prompts with eager attention and KV cache, not test-set timing and not a single matched-backend measurement.

![Low-rank study main figure](results/low_rank_study/figures/study_overview.svg)

**Study:** [`results/low_rank_study/README.md`](results/low_rank_study/README.md)

Rebuild and verify the study offline from public inputs only:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/low_rank_study.py build
```

(The companion `verify` subcommand recomputes from the same public inputs and checks the saved reference summaries and generated outputs.)

## Companion CUDA Graph study: when does replay reverse the ranking?

The companion study [**When CUDA Graphs Reverse the Ranking of Dense and Low-Rank Inference**](results/cuda_graph_study/README.md) asks whether factorization helps on the same workload and execution path. On the original batch-1 128-prompt/64-output workload, switching dense BF16 to explicit CUDA Graph decode replay gave a **2.079×** synchronized wall request speedup, while AA1024 added only a **1.086×** speedup over dense replay; AA1024 was slower than dense under eager execution and remains a diagnostic target with a historical **+44.69%** test-perplexity penalty. The quality-qualified partial AA1536 candidate saved 16 MiB but reached only **1.0013×** under replay, below the 1.05× target. The study traces the evidence from the eager regression and corrected launch/kernel traces through full greedy requests and five workload shapes, with separate resource and boundary checks.

The study is self-contained under [`results/cuda_graph_study/`](results/cuda_graph_study/); all public inputs, tables, SVG figures and verification rebuild offline from allowlisted anonymized inputs only:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/cuda_graph_study.py build
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/cuda_graph_study.py verify
```

## Project contents

The repository contains an **analytical performance model** for dense and low-rank projections, applied to the Pythia-1B MLP expansion projection ($K=2048 \to N=8192$, BF16) on a nominal NVIDIA A10 BF16 dense configuration, with break-even ranks, nominal Roofline predictions and overhead sensitivity. Analytical numbers are predictions from nominal hardware specifications, not measured GPU latency; overhead assumptions are illustrative.

A curated [empirical projection results](results/projection_results/README.md) page reports a single unprofiled NVIDIA A10 CUDA-event study of synthetic projections, including calibrated effective-Roofline predictions, held-out scores and H2 rank brackets. Fitted rates there are effective model parameters, not physical hardware measurements. The repository also includes an optional **PyTorch synthetic projection benchmark** with a local dry run, labelled CPU smoke test and bounded Modal entry points; raw outputs remain under ignored local artifacts. A PyTorch low-rank operator module implements truncated and activation-aware SVD with streaming uncentered input moments and a small synthetic CPU example.

The **first low-rank study** under [`results/low_rank_study/`](results/low_rank_study/README.md) reports the six-configuration comparison, projection prediction context, H3 equal-rank contrasts and H4 generation-timing evidence. All public study tables, figures and verification rebuild offline from allowlisted anonymized inputs under [`results/low_rank_study/data/`](results/low_rank_study/data/); no corpus text, prompts, token IDs, weights, logits, raw archives or logs are bundled. Pythia studies also share offline dry runs, tiny synthetic CPU fixtures and bounded Modal entry points; large raw evidence stays in ignored local working directories.

- Analytical methodology: [`docs/analytical_performance_model.md`](docs/analytical_performance_model.md)
- Curated analytical outputs: [`results/analytical/`](results/analytical/)
- Empirical projection results and offline regeneration: [`results/projection_results/`](results/projection_results/)
- Self-contained low-rank study: [`results/low_rank_study/`](results/low_rank_study/)
- Companion CUDA Graph study: [`results/cuda_graph_study/`](results/cuda_graph_study/)
- Synthetic benchmark methods: [`docs/synthetic_projection_benchmark.md`](docs/synthetic_projection_benchmark.md)

## Setup and tests

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. The core package has no runtime dependencies; `pytest` and `matplotlib` are development/analysis dependencies. PyTorch and Modal are optional extras (`benchmark` and `pilot`) imported lazily. No GPU, model files, credentials or network access at runtime are required for the analytical model, public result builds, tests, dry runs or CPU smoke test.

```bash
# Analytical-only environment and tests (PyTorch/Modal tests skip when extras are absent)
uv sync
uv run pytest

# Optional benchmark environment (PyTorch; CPU smoke and benchmark tests)
uv sync --extra benchmark
uv run pytest
```

Reproduce the curated analytical CSVs and figures:

```bash
uv run python experiments/analytical_performance_model.py
```

Regenerate the empirical projection tables and figure offline from the compact anonymized derived inputs under `results/projection_results/data/` (no raw run directory or private files needed), run the synthetic low-rank example, and rebuild/verify the self-contained low-rank study:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/projection_results.py build
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/low_rank_operators.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/low_rank_study.py build
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/low_rank_study.py verify
```

Offline Pythia-1B pilot dry runs and synthetic CPU checks (no network, model/corpus download, credentials or Modal call):

```bash
# Pure offline plan: no torch/transformers/datasets/Modal imports
uv run python experiments/pythia_projection.py dry-run

# Tiny seeded CPU fixture exercising hooks, masks, SVD reuse, metrics and BF16 diagnostics
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/pythia_projection.py synthetic-offline

# 16-layer Pythia-1B study offline plan
uv run python experiments/pythia_projection.py layer-dry-run

# Full-model validation, validation-sensitivity, generation-timing and held-out offline plans
uv run python experiments/pythia_full_model.py dry-run
uv run python experiments/pythia_sensitivity.py dry-run
uv run python experiments/pythia_h4_timing.py dry-run
uv run python experiments/pythia_decode_profiling.py dry-run
uv run python experiments/pythia_cuda_graph_decode.py dry-run
uv run python experiments/pythia_cuda_graph_request.py dry-run
uv run python experiments/pythia_cuda_graph_workload_map.py dry-run
uv run python experiments/pythia_heldout.py dry-run
```

Local verification/analysis of an extracted M3A.1 decode-profiling run (compact returned files only; no model, GPU or network):

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/pythia_decode_profiling.py analyze --run-dir <extracted_run_dir>
```

The Pythia `analyze` commands in `experiments/` verify compact saved evidence for maintainers; they are optional and require saved run evidence not included in the repository. The public low-rank study never requires them: its `build` and `verify` commands use only [`results/low_rank_study/data/`](results/low_rank_study/data/) and public code.

Local synthetic benchmark validation (no GPU or credentials required):

```bash
# Pilot dry run
uv run python experiments/synthetic_projection_benchmark.py dry-run

# Tiny labelled CPU smoke test (not GPU evidence)
uv run python experiments/synthetic_projection_benchmark.py cpu-smoke
```

The bounded Modal pilot is defined in `experiments/modal_a10_pilot.py`; it is never invoked by local tests. See the [synthetic benchmark documentation](docs/synthetic_projection_benchmark.md) for its bounds, environment, source inclusion, the first authorized run and remaining unverified items.

## Repository map

| Path | Contents |
|---|---|
| `src/efficient_deep_learning/` | Reusable code. `projections.py` and `roofline.py`: analytical counts, thresholds, Roofline timing and speedup predictors. `pythia_decode_profiling.py`: focused dense vs activation-aware SVD rank-1024 clean generation timing and separate forced-history decode/prefill tracing with bounded summaries (`experiments/pythia_decode_profiling.py` dry-run/analyze/verify CLI; `experiments/modal_a10_pythia_decode_profiling.py` bounded A10 entry). `pythia_cuda_graph_decode.py`: 2×2 dense/AA1024 eager vs explicit CUDA Graph replay forced eight-step decode mechanism experiment with correctness preflight and post-scoring traces (`experiments/pythia_cuda_graph_decode.py` dry-run/analyze/verify CLI; `experiments/modal_a10_pythia_cuda_graph_decode.py` bounded A10 entry). `pythia_cuda_graph_request.py`: M3A.3a full batch-1 128-input/64-output greedy request, dense/AA1024/AA1536-blocks0-7 eager vs explicit CUDA Graph replay with native reference checks and capture amortization (`experiments/pythia_cuda_graph_request.py` dry-run/analyze/verify CLI; `experiments/modal_a10_pythia_cuda_graph_request.py` bounded A10 entry). `pythia_cuda_graph_workload_map.py`: M3A.3b workload map varying output length, prompt length and batch for dense/AA1024 eager vs explicit CUDA Graph replay with per-workload correctness, capture amortization and normalized warm compute cost (`experiments/pythia_cuda_graph_workload_map.py` dry-run/analyze/verify CLI; `experiments/modal_a10_pythia_cuda_graph_workload_map.py` bounded A10 entry). `synthetic_projection.py`: benchmark planning, schedules, rotation and memory estimates (pure Python). `projection_benchmark.py`: optional PyTorch operators, preparation, untimed sanity check and CUDA event/CPU smoke timing. `benchmark_results.py`: analytical linkage, summaries and run outputs. `projection_results.py`: empirical per-cell outcomes, H2 summaries, confusion audit and offline public outputs. `low_rank.py`: optional PyTorch truncated and activation-aware SVD plus streaming input moments. `pythia_projection.py`: single-projection Pythia-1B pilot planning, hooks/capture, window policy, CPU/GPU preparation comparison and numerics. `pythia_layers.py`: 16-layer Pythia-1B MLP expansion planning, shared-hook capture, per-layer spectra/operator/BF16 metrics and compact outputs. `pythia_full_model.py`: full-model validation planning, factor replacement, whole-article teacher-forcing scoring, KL diagnostic, paired bootstrap analysis and compact outputs. `pythia_validation_sensitivity.py`: fixed-grid alpha/half sensitivity, spread-position diagnostics, matched local/propagated errors, subset replacement and bootstrap/interaction analysis. `pythia_h4_timing.py`: H4 generation timing planning, cached greedy generation, projection/block replay, dense-fraction profiling, Amdahl predictions, raw timing analysis and verification. `pythia_cached_decoding.py`: memoized cache-interface resolution, cache-length and immutable snapshot helpers, and dtype-preserving BF16/FP32 promotion audits. `pythia_h4_diagnostics.py`: cached-decoding diagnostic grid, structural checks, FP32 screen, tiny GPTNeoX offline check, recovery decision rules and diagnostic evidence. `pythia_heldout.py`: fixed six-condition held-out preparation/scoring, train/test split isolation, weighted NLL/bootstrap/contrasts, local verification and release-table/dry-run helpers. `low_rank_study.py`: allowlisted public study extraction, offline recomputation/verification, public tables and figure rendering. `cuda_graph_study.py`: companion CUDA Graph study extraction, offline analysis/verification, public tables and SVG figures. |
| `experiments/` | `analytical_performance_model.py` (primary/diagnostic analytical grids, overhead sensitivity, figures), `projection_results.py` (`derive`, `verify`, `build` empirical results CLI), `low_rank_operators.py` (synthetic low-rank numerical example), `low_rank_study.py` (`derive`, `build`, `verify` public study CLI), `pythia_projection.py` (`dry-run`, `synthetic-offline`, `layer-dry-run` CLI), `pythia_full_model.py` (`dry-run`, `analyze` full-model validation CLI), `pythia_sensitivity.py` (`dry-run`, `analyze` validation sensitivity CLI), `pythia_h4_timing.py` (`dry-run`, `analyze` H4 timing CLI), `pythia_heldout.py` (`dry-run`, `analyze` held-out CLI), `pythia_decode_profiling.py` (`dry-run`, `analyze`, `verify` decode-profiling CLI), `pythia_cuda_graph_decode.py` (`dry-run`, `analyze`, `verify` CUDA Graph decode CLI), `pythia_cuda_graph_request.py` (`dry-run`, `analyze`, `verify` full-request CUDA Graph CLI), `pythia_cuda_graph_workload_map.py` (`dry-run`, `analyze`, `verify` workload-map CUDA Graph CLI), `cuda_graph_study.py` (`build`, `verify`, maintainer `derive` companion CUDA Graph study CLI), `synthetic_projection_benchmark.py` (`dry-run`, `cpu-smoke`, `cuda-run` CLI), `profile_projection.py` (profiling plan dry run) and optional Modal entry points, including `modal_a10_pythia_projection.py`, `modal_a10_pythia_layers.py`, `modal_a10_pythia_full_model.py`, `modal_a10_pythia_sensitivity.py`, `modal_a10_pythia_h4_timing.py`, `modal_a10_pythia_heldout.py`, `modal_a10_pythia_decode_profiling.py`, `modal_a10_pythia_cuda_graph_decode.py`, `modal_a10_pythia_cuda_graph_request.py` and `modal_a10_pythia_cuda_graph_workload_map.py` (never invoked by local tests). |
| `docs/` | Public methods and reproduction notes. |
| `results/analytical/` | Curated analytical outputs: `primary_predictions.csv`, `product_breakdown.csv`, `overhead_sensitivity.csv`, `diagnostic_predictions.csv` and `figures/*.svg`. |
| `results/projection_results/` | Empirical projection results page, anonymized derived inputs, machine-readable tables and calibrated-prediction figure. |
| `results/low_rank_study/` | Self-contained first study overview and [methods notes](results/low_rank_study/methods.md), allowlisted anonymized inputs, generated tables, figures, verification record and offline reproduction instructions. |
| `results/cuda_graph_study/` | Companion CUDA Graph study overview and [methods appendix](results/cuda_graph_study/methods.md), allowlisted anonymized inputs, generated tables, SVG figures, verification record and offline rebuild instructions. |
| `tests/` | Automated checks for the analytical model, benchmark planning/operators/scheduling/budget/summaries, empirical projection results, low-rank operators, dry runs, cached-decoding diagnostics/decision rules, held-out scoring/bootstrap/isolation tests, public low-rank study build/verification/links and optional Modal definitions (CUDA test marked and skipped without CUDA). |
