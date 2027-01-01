"""Optional Modal entry point for the bounded one-A10 synthetic projection pilot.

Local validation never invokes this script or contacts Modal. An authorized
future pilot requires Modal authentication, a current A10 pricing/workspace
billing review and explicit authorization::

    uv sync --extra pilot
    modal run experiments/modal_a10_pilot.py

Remote environment: Debian slim Python 3.12 with pinned PyTorch matching the
local lockfile, project ``src/`` and only the public ``primary_predictions.csv``
copied into the image, and bounded thread environment variables. The remote
function runs on one A10, one container at a time, with a 1,800-second timeout
and zero configured application retries. It validates the device and precision,
runs untimed float64 reconstruction and CUDA BF16 operator checks, then runs the
existing synthetic pilot in the same function. No persistent volume is used:
results are written to a unique temporary run directory inside the container
and returned to the caller, which saves them under a new unique local directory
in ignored ``artifacts/modal_pilot_runs/`` so prior runs are never overwritten.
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
PILOT_EXPECTED_GPU_NAME_SUBSTRING = "A10"
PILOT_EXPECTED_GPU_CAPABILITY = "8.6"
PILOT_TORCH_VERSION = "2.16.0"
REMOTE_RUN_ROOT = "/tmp/efficient_deep_learning_pilot_runs"
LOCAL_RUN_ROOT = REPO_ROOT / "artifacts" / "modal_pilot_runs"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"torch=={PILOT_TORCH_VERSION}")
    .run_commands(f"mkdir -p {REMOTE_ROOT}/results/analytical")
    .add_local_dir(
        str(REPO_ROOT / "src"),
        remote_path=f"{REMOTE_ROOT}/src",
        copy=True,
    )
    .add_local_file(
        str(REPO_ROOT / "results" / "analytical" / "primary_predictions.csv"),
        remote_path=f"{REMOTE_ROOT}/results/analytical/primary_predictions.csv",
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


def _failure_result(
    *,
    status: str,
    diagnostics: dict[str, object],
    created_utc: str,
    started: float,
    environment: dict[str, object] | None = None,
) -> dict[str, object]:
    import time

    duration = time.perf_counter() - started
    return {
        "status": status,
        "diagnostics": diagnostics,
        "metadata": {
            "run_id": None,
            "created_utc": created_utc,
            "status": status,
            "environment": environment,
            "function_duration_seconds": duration,
            "raw_observations_count": 0,
            "summary_cases_count": 0,
            "summary_comparisons_count": 0,
        },
        "raw_observations": [],
        "summary_cases": [],
        "summary_comparisons": [],
        "function_duration_seconds": duration,
    }


def _run_remote_pilot() -> dict[str, object]:
    """Implementation separated from the Modal decorator for local inspection."""
    import time

    from efficient_deep_learning import benchmark_results as results
    from efficient_deep_learning import projection_benchmark as benchmark
    from efficient_deep_learning import synthetic_projection as plan

    started = time.perf_counter()
    created_utc = _utc_now_iso()
    torch_module = benchmark.import_torch()
    device = "cuda"
    config = plan.BenchmarkConfig()
    comparisons = plan.pilot_comparisons()
    try:
        benchmark.resolve_device(torch_module, device)
        gpu_check = benchmark.require_expected_cuda_device(
            torch_module,
            device,
            expected_name_substring=PILOT_EXPECTED_GPU_NAME_SUBSTRING,
            expected_capability=PILOT_EXPECTED_GPU_CAPABILITY,
        )
        predictions = results.load_analytical_predictions(
            results.default_analytical_dir(), include_diagnostic=False
        )
        outcome = benchmark.run_benchmark(
            torch_module,
            comparisons,
            config,
            device=device,
            reuse_modes=plan.REUSE_MODES,
            precision="bfloat16",
            threads=1,
            include_wall_timing=False,
        )
    except benchmark.CudaUnavailableError as exc:
        return _failure_result(
            status="device_check_failed",
            diagnostics={"error": str(exc)},
            created_utc=created_utc,
            started=started,
            environment=benchmark.environment_info(torch_module, device),
        )
    except benchmark.DeviceCompatibilityError as exc:
        return _failure_result(
            status="device_check_failed",
            diagnostics=exc.diagnostics,
            created_utc=created_utc,
            started=started,
            environment=benchmark.environment_info(torch_module, device),
        )
    except benchmark.PreflightCheckError as exc:
        return _failure_result(
            status="validation_failed",
            diagnostics=exc.diagnostics,
            created_utc=created_utc,
            started=started,
            environment=benchmark.environment_info(torch_module, device),
        )

    run_dir = results.create_run_directory(Path(REMOTE_RUN_ROOT), "a10_pilot")
    raw_rows = results.build_raw_rows(
        outcome["measurements"],
        predictions,
        run_id=run_dir.name,
        pool_size=config.pool_size,
        seed=config.seed,
    )
    validation = results.validate_raw_rows(
        raw_rows,
        predictions,
        config=config,
        comparisons=comparisons,
        modes=plan.REUSE_MODES,
        timing_method="cuda_event",
    )
    case_rows, comparison_rows = results.summarize_raw_rows(raw_rows, predictions)
    metadata = results.assemble_run_metadata(
        outcome["run_info"],
        run_id=run_dir.name,
        created_utc=created_utc,
    )
    metadata["status"] = "completed"
    metadata["gpu_check"] = gpu_check
    metadata["evidence_validation"] = validation
    metadata["pilot_comparisons"] = [comparison.comparison_id for comparison in comparisons]
    metadata["diagnostics_included"] = False
    metadata["timing_pilot"] = {"include_wall_timing": False, "profiler": None}
    metadata["function_duration_seconds"] = time.perf_counter() - started
    results.write_run_outputs(run_dir, metadata, raw_rows, case_rows, comparison_rows)
    return {
        "status": "completed",
        "run_id": run_dir.name,
        "remote_run_dir": str(run_dir),
        "metadata": metadata,
        "raw_observations": raw_rows,
        "summary_cases": case_rows,
        "summary_comparisons": comparison_rows,
        "function_duration_seconds": time.perf_counter() - started,
    }


@app.function(
    image=image,
    gpu=PILOT_GPU,
    timeout=PILOT_TIMEOUT_SECONDS,
    max_containers=PILOT_MAX_CONTAINERS,
    retries=PILOT_RETRIES,
)
def run_a10_pilot() -> dict[str, object]:
    """Bounded pilot: one warm A10, nine pilot comparisons, both reuse modes."""
    return _run_remote_pilot()


@app.local_entrypoint()
def main() -> None:
    """Submit the bounded pilot and save returned results to a new local run dir."""
    import time

    from efficient_deep_learning import benchmark_results as results

    client_started = time.perf_counter()
    result = run_a10_pilot.remote()
    client_elapsed_seconds = time.perf_counter() - client_started
    if result.get("status") != "completed":
        failure_dir = results.create_run_directory(
            LOCAL_RUN_ROOT, "modal_a10_pilot_failure"
        )
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed_seconds
        results.write_json(failure_dir / "failure_diagnostics.json", payload)
        print(
            f"Pilot did not complete timing: status={result.get('status')}; "
            f"saved diagnostics to {failure_dir}"
        )
        return
    local_dir = results.create_run_directory(LOCAL_RUN_ROOT, "modal_a10_pilot")
    metadata = dict(result["metadata"])
    metadata["run_id"] = local_dir.name
    metadata["remote_run_id"] = result["run_id"]
    metadata["remote_run_dir"] = result["remote_run_dir"]
    metadata["client_elapsed_seconds"] = client_elapsed_seconds
    metadata["function_duration_seconds"] = result.get(
        "function_duration_seconds", metadata.get("function_duration_seconds")
    )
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
    print(
        f"function_duration_seconds={metadata['function_duration_seconds']:.3f} "
        f"client_elapsed_seconds={client_elapsed_seconds:.3f}"
    )
