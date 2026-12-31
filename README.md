# Efficient Deep Learning

**Research question.** When does reducing parameters, bytes or FLOPs make a transformer faster on a real GPU, how much predictive quality does it cost, and how well can we predict the outcome before deployment?

## Status

Repository scaffold only. There are no experimental results yet. Reusable analytical and numerical code, experiments, method notes and curated findings will be added as the work produces them.

## Setup and tests

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. No GPU, network access at runtime, model files or credentials are needed to import the package or run the tests.

```bash
uv sync
uv run pytest
```

The package can also be imported directly after syncing:

```bash
uv run python -c "import efficient_deep_learning; print(efficient_deep_learning.__version__)"
```

## Repository map

| Path | Contents |
|---|---|
| `src/efficient_deep_learning/` | Reusable analytical and numerical code, independent of device selection, storage and job submission. |
| `experiments/` | Runnable studies and scripts. |
| `docs/` | Public methods and reproduction notes. |
| `results/` | Curated findings, summaries and figures. |
| `tests/` | Automated checks for public code. |

These locations are populated as they become useful rather than kept as empty placeholders.
