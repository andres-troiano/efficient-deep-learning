"""Bounded Modal entry point for focused A10 projection profiling.

Local tests never invoke this script or contact Modal. After explicit
authorization, a current pricing/billing review and budget check::

    uv sync --extra pilot
    modal run experiments/modal_a10_profile.py

The single remote function runs device/BF16 checks, a short warmed unprofiled
paired CUDA-event target comparison (M=128, r=512, both reuse modes) plus a
M=128, r=1024 repeated-mode control, then separate bounded torch.profiler
CPU+CUDA captures (M=128, r=512 in both modes; M=128, r=1024 repeated control).
All performance evidence comes from the unprofiled pass. Results, compact traces
and diagnostics return to the caller and are saved under a new unique ignored
directory in ``artifacts/modal_profiling_runs/``.
"""

from __future__ import annotations

import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/efficient-deep-learning"
APP_NAME = "efficient-deep-learning-a10-profiling"
PROFILE_GPU = "A10"
PROFILE_TIMEOUT_SECONDS = 600
PROFILE_MAX_CONTAINERS = 1
PROFILE_RETRIES = 0
PROFILE_EXPECTED_GPU_NAME_SUBSTRING = "A10"
PROFILE_EXPECTED_GPU_CAPABILITY = "8.6"
PROFILE_TORCH_VERSION = "2.16.0"
REMOTE_RUN_ROOT = "/tmp/efficient_deep_learning_profiling_runs"
LOCAL_RUN_ROOT = REPO_ROOT / "artifacts" / "modal_profiling_runs"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"torch=={PROFILE_TORCH_VERSION}")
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
        },
        "function_duration_seconds": duration,
    }


def _run_remote_profiling() -> dict[str, object]:
    from efficient_deep_learning import projection_benchmark as benchmark
    from efficient_deep_learning import projection_profiling as profiling

    started = time.perf_counter()
    created_utc = _utc_now_iso()
    torch_module = benchmark.import_torch()
    device = "cuda"
    try:
        result = profiling.run_profiling_session(
            torch_module,
            run_root=Path(REMOTE_RUN_ROOT),
            expected_name_substring=PROFILE_EXPECTED_GPU_NAME_SUBSTRING,
            expected_capability=PROFILE_EXPECTED_GPU_CAPABILITY,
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
    result["function_duration_seconds"] = time.perf_counter() - started
    return result


@app.function(
    image=image,
    gpu=PROFILE_GPU,
    timeout=PROFILE_TIMEOUT_SECONDS,
    max_containers=PROFILE_MAX_CONTAINERS,
    retries=PROFILE_RETRIES,
)
def run_a10_profiling() -> dict[str, object]:
    """One bounded A10 profiling invocation: unprofiled check then traces."""
    return _run_remote_profiling()


@app.local_entrypoint()
def main() -> None:
    """Submit the bounded profiling run and save outputs to a new local directory."""
    from efficient_deep_learning import benchmark_results as results

    client_started = time.perf_counter()
    result = run_a10_profiling.remote()
    client_elapsed_seconds = time.perf_counter() - client_started
    if result.get("status") != "completed":
        failure_dir = results.create_run_directory(
            LOCAL_RUN_ROOT, "modal_a10_profiling_failure"
        )
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed_seconds
        results.write_json(failure_dir / "failure_diagnostics.json", payload)
        print(
            f"Profiling run did not complete: status={result.get('status')}; "
            f"saved diagnostics to {failure_dir}"
        )
        return

    local_dir = results.create_run_directory(LOCAL_RUN_ROOT, "modal_a10_profiling")
    saved_unprofiled: dict[str, dict[str, object]] = {}
    for subrun_name in ("unprofiled_target", "unprofiled_control"):
        subrun = result[subrun_name]
        local_run_id = f"{local_dir.name}_{subrun_name}"
        metadata = dict(subrun["metadata"])
        metadata["run_id"] = local_run_id
        metadata["remote_run_id"] = subrun["run_id"]
        raw_rows = []
        for row in subrun["raw_observations"]:
            updated = dict(row)
            updated["run_id"] = local_run_id
            raw_rows.append(updated)
        case_rows = []
        for row in subrun["summary_cases"]:
            updated = dict(row)
            updated["run_id"] = local_run_id
            case_rows.append(updated)
        comparison_rows = []
        for row in subrun["summary_comparisons"]:
            updated = dict(row)
            updated["run_id"] = local_run_id
            comparison_rows.append(updated)
        results.write_run_outputs(
            local_dir / subrun_name, metadata, raw_rows, case_rows, comparison_rows
        )
        saved_unprofiled[subrun_name] = {
            "run_id": local_run_id,
            "raw_observations": len(raw_rows),
            "summary_cases": len(case_rows),
            "summary_comparisons": len(comparison_rows),
        }

    traces_dir = local_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    for filename, text in sorted(result["traces"].items()):
        (traces_dir / filename).write_text(text, encoding="utf-8")
    profiling_summary = dict(result["profiling_summary"])
    profiling_summary["run_id"] = local_dir.name
    profiling_summary["remote_run_id"] = result["run_id"]
    results.write_json(local_dir / "profiling_summary.json", profiling_summary)
    overall_metadata = {
        "run_id": local_dir.name,
        "remote_run_id": result["run_id"],
        "remote_run_dir": result["remote_run_dir"],
        "created_utc": _utc_now_iso(),
        "status": "completed",
        "profile_kind": "torch_profiler_cpu_cuda",
        "command": "uv run --extra pilot modal run experiments/modal_a10_profile.py",
        "client_elapsed_seconds": client_elapsed_seconds,
        "function_duration_seconds": result.get("function_duration_seconds"),
        "gpu_check": result["gpu_check"],
        "environment": result["unprofiled_target"]["metadata"]["environment"],
        "sanity_check": result["unprofiled_target"]["metadata"]["sanity_check"],
        "bf16_sanity_check": result["unprofiled_target"]["metadata"]["bf16_sanity_check"],
        "cuda_memory": result["unprofiled_target"]["metadata"]["cuda_memory"],
        "unprofiled": saved_unprofiled,
        "trace_files": {
            "traces/" + filename: (traces_dir / filename).stat().st_size
            for filename in sorted(result["traces"])
        },
        "profiling_summary": "profiling_summary.json",
        "evidence_scope": (
            "Unprofiled CUDA-event pass is performance evidence; trace durations are "
            "profiler-perturbed illustrations."
        ),
    }
    results.write_json(local_dir / "metadata.json", overall_metadata)
    print(
        f"Saved profiling outputs to {local_dir}: "
        f"unprofiled target={saved_unprofiled['unprofiled_target']['raw_observations']} rows, "
        f"control={saved_unprofiled['unprofiled_control']['raw_observations']} rows, "
        f"traces={len(result['traces'])}"
    )
    print(
        f"function_duration_seconds={overall_metadata['function_duration_seconds']:.3f} "
        f"client_elapsed_seconds={client_elapsed_seconds:.3f}"
    )
