"""Bounded Modal entry point for the M1.5 A10 calibration and held-out study.

Local tests never invoke this script or contact Modal. After explicit
authorization, pricing/billing review and budget check::

    uv sync --extra pilot
    modal run experiments/modal_a10_calibration.py

One ephemeral A10 function (one container, timeout 900 s, retries 0) runs
device/BF16 checks, calibration timing, fit, prediction generation and saving,
then primary held-out, diagnostic held-out and development timing on the same
warm device. The full run directory is returned as a lossless tar.gz archive
plus compact summaries; the local entry point extracts it into a new unique
ignored directory under artifacts/modal_calibration_runs/.
"""

from __future__ import annotations

import base64
import hashlib
import io
import tarfile
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/efficient-deep-learning"
APP_NAME = "efficient-deep-learning-a10-calibration"
CALIBRATION_GPU = "A10"
CALIBRATION_TIMEOUT_SECONDS = 900
CALIBRATION_MAX_CONTAINERS = 1
CALIBRATION_RETRIES = 0
CALIBRATION_EXPECTED_GPU_NAME_SUBSTRING = "A10"
CALIBRATION_EXPECTED_GPU_CAPABILITY = "8.6"
CALIBRATION_TORCH_VERSION = "2.16.0"
REMOTE_RUN_ROOT = "/tmp/efficient_deep_learning_calibration_runs"
LOCAL_RUN_ROOT = REPO_ROOT / "artifacts" / "modal_calibration_runs"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"torch=={CALIBRATION_TORCH_VERSION}")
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
    .add_local_file(
        str(REPO_ROOT / "results" / "analytical" / "diagnostic_predictions.csv"),
        remote_path=f"{REMOTE_ROOT}/results/analytical/diagnostic_predictions.csv",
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
    archive: dict[str, object] | None = None,
    partial_run_dir: str | None = None,
) -> dict[str, object]:
    duration = time.perf_counter() - started
    payload: dict[str, object] = {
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
    if archive is not None:
        payload["archive"] = archive
        payload["partial_run_dir"] = partial_run_dir
    return payload


def _latest_partial_run_dir() -> Path | None:
    root = Path(REMOTE_RUN_ROOT)
    if not root.exists():
        return None
    candidates = [path for path in root.iterdir() if path.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _archive_run_dir(run_dir: Path) -> dict[str, object]:
    """Losslessly archive a completed run directory as base64 tar.gz."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                archive.add(path, arcname=str(path.relative_to(run_dir)))
    raw = buffer.getvalue()
    return {
        "archive_b64": base64.b64encode(raw).decode("ascii"),
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "archive_size_bytes": len(raw),
        "run_dir_name": run_dir.name,
    }


def _run_remote_study() -> dict[str, object]:
    import json

    from efficient_deep_learning import calibration_runner as runner
    from efficient_deep_learning import projection_benchmark as benchmark

    started = time.perf_counter()
    created_utc = _utc_now_iso()
    torch_module = benchmark.import_torch()
    device = "cuda"
    try:
        result = runner.run_calibration_study(
            torch_module,
            run_root=Path(REMOTE_RUN_ROOT),
            expected_name_substring=CALIBRATION_EXPECTED_GPU_NAME_SUBSTRING,
            expected_capability=CALIBRATION_EXPECTED_GPU_CAPABILITY,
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
    except Exception as exc:  # preserve partial results if timing fails mid-run
        partial_dir = _latest_partial_run_dir()
        archive = None
        if partial_dir is not None and any(partial_dir.rglob("*")):
            archive = _archive_run_dir(partial_dir)
        return _failure_result(
            status="run_failed",
            diagnostics={"error": repr(exc)},
            created_utc=created_utc,
            started=started,
            environment=benchmark.environment_info(torch_module, device),
            archive=archive,
            partial_run_dir=str(partial_dir) if partial_dir is not None else None,
        )
    run_dir = Path(result["remote_run_dir"])
    archive = _archive_run_dir(run_dir)
    # Return compact JSON-serializable summaries; full raw/prediction/score
    # files travel in the lossless archive.
    compact = {
        key: value
        for key, value in result.items()
        if key
        not in {
            "predictions",
            "fit_payload",
            "fitted_parameters",
            "phase_manifests",
            "study_metadata",
        }
    }
    compact["status"] = result["status"]
    compact["run_id"] = result["run_id"]
    compact["remote_run_dir"] = str(run_dir)
    compact["archive"] = archive
    compact["function_duration_seconds"] = time.perf_counter() - started
    compact["study_metadata_summary"] = {
        "status": result.get("study_metadata", {}).get("status"),
        "predictions": result.get("study_metadata", {}).get("predictions"),
        "phase_elapsed_seconds": result.get("study_metadata", {}).get(
            "phase_elapsed_seconds"
        ),
        "cuda_memory": result.get("study_metadata", {}).get("cuda_memory"),
        "preflight": result.get("preflight"),
    }
    # Include predictions and fit JSON text directly as required returned outputs.
    if result.get("status") == "completed":
        compact["predictions_json"] = json.dumps(result["predictions"])
        compact["fitted_parameters_json"] = json.dumps(result["fitted_parameters"])
    return compact


@app.function(
    image=image,
    gpu=CALIBRATION_GPU,
    timeout=CALIBRATION_TIMEOUT_SECONDS,
    max_containers=CALIBRATION_MAX_CONTAINERS,
    retries=CALIBRATION_RETRIES,
)
def run_a10_calibration() -> dict[str, object]:
    """One bounded A10 invocation for calibration, prediction and held-out study."""
    return _run_remote_study()


@app.local_entrypoint()
def main() -> None:
    """Submit the bounded calibration study, extract archive and save summaries."""
    import json
    import tarfile

    from efficient_deep_learning import benchmark_results as results

    client_started = time.perf_counter()
    result = run_a10_calibration.remote()
    client_elapsed_seconds = time.perf_counter() - client_started
    archive = result.get("archive")
    extraction: dict[str, object] | None = None
    if result.get("status") not in ("completed", "stability_stop"):
        failure_dir = results.create_run_directory(
            LOCAL_RUN_ROOT, "modal_a10_calibration_failure"
        )
        local_dir = failure_dir
        if archive:
            raw = base64.b64decode(archive["archive_b64"])
            if hashlib.sha256(raw).hexdigest() != archive["archive_sha256"]:
                raise RuntimeError("archive checksum mismatch")
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
                members = tar.getmembers()
                for member in members:
                    if member.name.startswith("/") or ".." in Path(member.name).parts:
                        raise RuntimeError(f"unsafe archive member {member.name!r}")
                tar.extractall(local_dir)
            extraction = {
                "archive_sha256": archive["archive_sha256"],
                "archive_size_bytes": archive["archive_size_bytes"],
                "extracted_file_count": len(members),
                "partial_run_dir": result.get("partial_run_dir"),
            }
        payload = {key: value for key, value in result.items() if key != "archive"}
        payload["client_elapsed_seconds"] = client_elapsed_seconds
        payload["archive_extraction"] = extraction
        results.write_json(failure_dir / "failure_diagnostics.json", payload)
        print(
            f"Calibration study did not complete: status={result.get('status')}; "
            f"saved diagnostics to {failure_dir}"
        )
        return

    local_dir = results.create_run_directory(LOCAL_RUN_ROOT, "modal_a10_calibration")
    if not archive:
        raise RuntimeError("remote result did not include an output archive")
    raw = base64.b64decode(archive["archive_b64"])
    if hashlib.sha256(raw).hexdigest() != archive["archive_sha256"]:
        raise RuntimeError("archive checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise RuntimeError(f"unsafe archive member {member.name!r}")
        tar.extractall(local_dir)
    retrieval = {
        "local_run_id": local_dir.name,
        "remote_run_id": result.get("run_id"),
        "remote_run_dir": result.get("remote_run_dir"),
        "status": result.get("status"),
        "client_elapsed_seconds": client_elapsed_seconds,
        "function_duration_seconds": result.get("function_duration_seconds"),
        "archive_sha256": archive["archive_sha256"],
        "archive_size_bytes": archive["archive_size_bytes"],
        "extracted_file_count": len(members),
        "command": "uv run --extra pilot modal run experiments/modal_a10_calibration.py",
        "evidence_scope": "Unprofiled CUDA-event device timings on one warm NVIDIA A10",
        "profiling_enabled": False,
        "wall_timing_enabled": False,
    }
    if result.get("predictions_json"):
        (local_dir / "returned_predictions.json").write_text(
            result["predictions_json"], encoding="utf-8"
        )
    if result.get("fitted_parameters_json"):
        (local_dir / "returned_fitted_parameters.json").write_text(
            result["fitted_parameters_json"], encoding="utf-8"
        )
    results.write_json(local_dir / "retrieval.json", retrieval)
    if result.get("status") == "completed":
        scores = json.loads((local_dir / "scores.json").read_text(encoding="utf-8"))
        summary = {
            "local_run_id": local_dir.name,
            "remote_run_id": result.get("run_id"),
            "status": "completed",
            "client_elapsed_seconds": client_elapsed_seconds,
            "function_duration_seconds": result.get("function_duration_seconds"),
            "retrieval": "retrieval.json",
            "primary_heldout_has_scores": "primary_heldout" in scores,
            "diagnostic_heldout_has_scores": "diagnostic_heldout" in scores,
            "development_scored": scores.get("development", {}).get("scored"),
        }
    else:
        summary = {
            "local_run_id": local_dir.name,
            "remote_run_id": result.get("run_id"),
            "status": result.get("status"),
            "client_elapsed_seconds": client_elapsed_seconds,
            "function_duration_seconds": result.get("function_duration_seconds"),
            "stability": result.get("stability"),
        }
    results.write_json(local_dir / "summary.json", summary)
    print(
        f"Saved calibration study outputs to {local_dir} (status={result.get('status')}, "
        f"files={len(members)}, archive_bytes={archive['archive_size_bytes']})"
    )
    print(
        f"function_duration_seconds={result.get('function_duration_seconds'):.3f} "
        f"client_elapsed_seconds={client_elapsed_seconds:.3f}"
    )
