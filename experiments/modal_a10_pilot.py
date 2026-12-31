"""Optional Modal entry point for the future one-A10 synthetic projection pilot.

Local validation and tests never invoke this script or contact Modal. To run
the future pilot, install the optional pilot dependencies, authenticate with
Modal and check the current A10 pricing and workspace billing controls first::

    uv sync --extra pilot
    modal run experiments/modal_a10_pilot.py

Remote environment: Debian slim Python 3.12 with pinned PyTorch (matching the
local lockfile), project ``src/`` and ``results/analytical/`` copied into the
image, and bounded local thread environment variables. The remote function runs
on one A10, one container at a time, with a 1,800-second timeout and zero
configured application retries. It uses no persistent volume: results are
written to a new unique temporary run directory inside the container and
returned to the caller, which saves them under a new unique local directory in
ignored ``artifacts/modal_pilot_runs/`` so prior runs are never overwritten.
"""

from __future__ import annotations

from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/efficient-deep-learning"
APP_NAME = "efficient-deep-learning-a10-pilot"
PILOT_GPU = "A10"
PILOT_TIMEOUT_SECONDS = 1800
PILOT_MAX_CONTAINERS = 1
PILOT_RETRIES = 0
REMOTE_RUN_ROOT = "/tmp/efficient_deep_learning_pilot_runs"
LOCAL_RUN_ROOT = REPO_ROOT / "artifacts" / "modal_pilot_runs"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.16.0")
    .add_local_dir(
        str(REPO_ROOT / "src"),
        remote_path=f"{REMOTE_ROOT}/src",
        copy=True,
    )
    .add_local_dir(
        str(REPO_ROOT / "results" / "analytical"),
        remote_path=f"{REMOTE_ROOT}/results/analytical",
        copy=True,
    )
    .env(
        {
            "PYTHONPATH": f"{REMOTE_ROOT}/src",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
)

app = modal.App(APP_NAME)


def _utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_remote_pilot() -> dict[str, object]:
    """Implementation separated from the Modal decorator for local inspection."""
    from efficient_deep_learning import benchmark_results as results
    from efficient_deep_learning import projection_benchmark as benchmark
    from efficient_deep_learning import synthetic_projection as plan

    torch_module = benchmark.import_torch()
    device = "cuda"
    benchmark.resolve_device(torch_module, device)
    config = plan.BenchmarkConfig()
    predictions = results.load_analytical_predictions(results.default_analytical_dir())
    run_dir = results.create_run_directory(Path(REMOTE_RUN_ROOT), "a10_pilot")
    outcome = benchmark.run_benchmark(
        torch_module,
        plan.pilot_comparisons(),
        config,
        device=device,
        reuse_modes=plan.REUSE_MODES,
        precision="bfloat16",
        threads=1,
        include_wall_timing=False,
    )
    raw_rows = results.build_raw_rows(
        outcome["measurements"],
        predictions,
        run_id=run_dir.name,
        pool_size=config.pool_size,
        seed=config.seed,
    )
    case_rows, comparison_rows = results.summarize_raw_rows(raw_rows, predictions)
    metadata = results.assemble_run_metadata(
        outcome["run_info"],
        run_id=run_dir.name,
        created_utc=_utc_now_iso(),
    )
    results.write_run_outputs(run_dir, metadata, raw_rows, case_rows, comparison_rows)
    return {
        "run_id": run_dir.name,
        "remote_run_dir": str(run_dir),
        "metadata": metadata,
        "raw_observations": raw_rows,
        "summary_cases": case_rows,
        "summary_comparisons": comparison_rows,
    }


@app.function(
    image=image,
    gpu=PILOT_GPU,
    timeout=PILOT_TIMEOUT_SECONDS,
    max_containers=PILOT_MAX_CONTAINERS,
    retries=PILOT_RETRIES,
)
def run_a10_pilot() -> dict[str, object]:
    """Future bounded pilot: one warm A10, nine pilot comparisons, both reuse modes."""
    return _run_remote_pilot()


@app.local_entrypoint()
def main() -> None:
    """Submit the bounded pilot and save returned results to a new local run dir."""
    from efficient_deep_learning import benchmark_results as results

    result = run_a10_pilot.remote()
    local_dir = results.create_run_directory(LOCAL_RUN_ROOT, "modal_a10_pilot")
    metadata = dict(result["metadata"])
    metadata["run_id"] = local_dir.name
    metadata["remote_run_id"] = result["run_id"]
    metadata["remote_run_dir"] = result["remote_run_dir"]
    raw_rows = []
    for row in result["raw_observations"]:
        updated = dict(row)
        updated["run_id"] = local_dir.name
        raw_rows.append(updated)
    case_rows = []
    for row in result["summary_cases"]:
        updated = dict(row)
        updated["run_id"] = local_dir.name
        case_rows.append(updated)
    comparison_rows = []
    for row in result["summary_comparisons"]:
        updated = dict(row)
        updated["run_id"] = local_dir.name
        comparison_rows.append(updated)
    results.write_run_outputs(
        local_dir, metadata, raw_rows, case_rows, comparison_rows
    )
    print(
        f"Saved {len(raw_rows)} raw observations, {len(case_rows)} case summaries "
        f"and {len(comparison_rows)} comparison summaries to {local_dir}"
    )
