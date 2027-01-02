"""Bounded Modal entry point for the M2.5 Pythia validation sensitivity study.

Local tests never invoke this script or contact Modal. One ephemeral A10
function (one container, timeout 900 s, retries 0), reusing the M2.2-M2.4
image/package pattern and only mounting ``src/``. The local entrypoint reads
only the eight excluded validation article IDs from the successful M2.3
metadata and passes that small exclusion list to the remote job.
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
APP_NAME = "efficient-deep-learning-a10-pythia-sensitivity"
PILOT_GPU = "A10"
PILOT_TIMEOUT_SECONDS = 900
PILOT_MAX_CONTAINERS = 1
PILOT_RETRIES = 0
PILOT_EXPECTED_GPU_NAME_SUBSTRING = "A10"
PILOT_EXPECTED_GPU_CAPABILITY = "8.6"
PILOT_TORCH_VERSION = "2.16.0"
PILOT_OPTIONAL_PACKAGES = ("transformers", "datasets", "safetensors", "huggingface_hub")
REMOTE_RUN_ROOT = "/tmp/efficient_deep_learning_pythia_sensitivity_runs"
LOCAL_RUN_ROOT = REPO_ROOT / "artifacts" / "modal_pythia_sensitivity_runs"
EXPECTED_EXCLUSIONS = 8

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        f"torch=={PILOT_TORCH_VERSION}",
        *PILOT_OPTIONAL_PACKAGES,
    )
    .add_local_dir(
        str(REPO_ROOT / "src"),
        remote_path=f"{REMOTE_ROOT}/src",
        copy=True,
    )
    .env(
        {
            "PYTHONPATH": f"{REMOTE_ROOT}/src",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_TELEMETRY": "1",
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


def _archive_run_dir(run_dir: Path) -> dict[str, object]:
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


def _extract_archive_bytes(raw: bytes, destination: Path) -> dict[str, object]:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = archive.getmembers()
        names: list[str] = []
        for member in members:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError(f"unsafe archive member {member.name!r}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"archive links are not allowed: {member.name!r}")
            if member.isfile():
                names.append(member.name)
        archive.extractall(destination, filter="data")
    return {"extracted_file_count": len(names), "member_names": sorted(names)}


def _run_remote_pilot(excluded_validation_article_ids: list[str] | tuple[str, ...]) -> dict[str, object]:
    from efficient_deep_learning import projection_benchmark as benchmark
    from efficient_deep_learning import pythia_validation_sensitivity as sensitivity

    started = time.perf_counter()
    created_utc = _utc_now_iso()
    torch_module = benchmark.import_torch()
    device = "cuda"
    try:
        benchmark.resolve_device(torch_module, device)
        if not bool(torch_module.cuda.is_bf16_supported()):
            raise benchmark.DeviceCompatibilityError(
                "native BF16 support is required for the Pythia validation sensitivity study",
                {"device": device, "native_bf16_supported": False},
            )
        gpu_check = benchmark.require_expected_cuda_device(
            torch_module,
            device,
            expected_name_substring=PILOT_EXPECTED_GPU_NAME_SUBSTRING,
            expected_capability=PILOT_EXPECTED_GPU_CAPABILITY,
        )
        environment = benchmark.environment_info(torch_module, device)
        exclusions = tuple(str(value) for value in excluded_validation_article_ids)
        if len(exclusions) != EXPECTED_EXCLUSIONS or len(set(exclusions)) != EXPECTED_EXCLUSIONS:
            raise ValueError(
                f"expected exactly {EXPECTED_EXCLUSIONS} unique excluded validation article IDs"
            )
        config = sensitivity.default_sensitivity_config(
            excluded_validation_article_ids=exclusions,
            expected_exclusions=EXPECTED_EXCLUSIONS,
            device=device,
        )
        if len(sensitivity.condition_specs(config)) != 17:
            raise ValueError("M2.5 fixed grid did not produce 17 conditions")
        result = sensitivity.run_real_pythia_sensitivity(
            config, run_root=Path(REMOTE_RUN_ROOT), device=device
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
    except Exception as exc:
        return _failure_result(
            status="pilot_failed",
            diagnostics={"error": repr(exc)},
            created_utc=created_utc,
            started=started,
            environment=benchmark.environment_info(torch_module, device),
        )
    run_dir = Path(result["run_dir"])
    archive = _archive_run_dir(run_dir)
    metadata = result["metadata"]
    compact = {
        "status": "completed",
        "run_id": result.get("run_id"),
        "remote_run_dir": str(run_dir),
        "function_duration_seconds": time.perf_counter() - started,
        "gpu_check": gpu_check,
        "environment": environment,
        "revisions": result.get("revisions"),
        "software": result.get("software"),
        "counts": metadata.get("counts"),
        "checks_summary": metadata.get("checks_summary"),
        "memory": metadata.get("memory"),
        "timings": metadata.get("timings"),
        "factor_construction_summary": {
            key: metadata.get("factor_construction", {}).get(key)
            for key in (
                "alphas",
                "reference_alpha",
                "ranks",
                "svd_count_expected",
                "factor_cache_bytes",
                "factor_cache_mib",
                "factor_checks_total",
                "factor_checks_passed",
                "factor_checks_failed",
                "conditions_skipped_invalid",
                "local_error_rows",
                "propagated_deviation_rows",
            )
        },
        "model": {
            "total_parameters": metadata.get("model", {}).get("total_parameters"),
            "total_parameter_bytes": metadata.get("model", {}).get("total_parameter_bytes"),
            "head": metadata.get("model", {}).get("head"),
            "dense_expansion_modules": metadata.get("model", {}).get(
                "dense_expansion_modules"
            ),
        },
        "data": {
            "validation": metadata.get("data", {}).get("validation"),
            "validation_scoring_plan": metadata.get("data", {}).get(
                "validation_scoring_plan"
            ),
            "selected_positions": {
                key: value
                for key, value in metadata.get("selected_positions", {}).items()
                if key != "allocation"
            },
            "test_split_loaded": metadata.get("data", {}).get("test_split_loaded"),
        },
        "archive": archive,
    }
    return compact


@app.function(
    image=image,
    gpu=PILOT_GPU,
    timeout=PILOT_TIMEOUT_SECONDS,
    max_containers=PILOT_MAX_CONTAINERS,
    retries=PILOT_RETRIES,
)
def run_a10_pythia_sensitivity(
    excluded_validation_article_ids: list[str],
) -> dict[str, object]:
    """One bounded A10 invocation for the M2.5 validation sensitivity study."""
    return _run_remote_pilot(excluded_validation_article_ids)


@app.local_entrypoint()
def main() -> None:
    """Submit the bounded sensitivity study, retrieve archive and verify outputs."""
    from efficient_deep_learning import benchmark_results as results
    from efficient_deep_learning import pythia_full_model as full_model
    from efficient_deep_learning import pythia_validation_sensitivity as sensitivity

    metadata_path = REPO_ROOT / full_model.M23_METADATA_RELATIVE_PATH
    exclusions = full_model.load_validation_exclusions_from_m23_metadata(metadata_path)
    if len(exclusions) != EXPECTED_EXCLUSIONS:
        raise RuntimeError("M2.3 metadata did not provide eight unique exclusions")
    client_started = time.perf_counter()
    result = run_a10_pythia_sensitivity.remote(
        excluded_validation_article_ids=list(exclusions)
    )
    client_elapsed = time.perf_counter() - client_started
    if result.get("status") != "completed":
        failure_dir = results.create_run_directory(
            LOCAL_RUN_ROOT, "modal_a10_pythia_sensitivity_failure"
        )
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed
        payload["excluded_validation_article_ids"] = list(exclusions)
        results.write_json(failure_dir / "failure_diagnostics.json", payload)
        print(
            f"Pythia sensitivity study did not complete: status={result.get('status')}; "
            f"saved diagnostics to {failure_dir}"
        )
        return
    local_dir = results.create_run_directory(LOCAL_RUN_ROOT, "modal_a10_pythia_sensitivity")
    archive = result.get("archive")
    if not archive:
        raise RuntimeError("remote result did not include an output archive")
    raw = base64.b64decode(archive["archive_b64"])
    if hashlib.sha256(raw).hexdigest() != archive["archive_sha256"]:
        raise RuntimeError("archive checksum mismatch")
    archive_path = local_dir / "returned_archive.tar.gz"
    archive_path.write_bytes(raw)
    extracted = _extract_archive_bytes(raw, local_dir)
    retrieval = {
        "local_run_id": local_dir.name,
        "remote_run_id": result.get("run_id"),
        "remote_run_dir": result.get("remote_run_dir"),
        "status": result.get("status"),
        "client_elapsed_seconds": client_elapsed,
        "function_duration_seconds": result.get("function_duration_seconds"),
        "archive_sha256": archive["archive_sha256"],
        "archive_size_bytes": archive["archive_size_bytes"],
        "returned_archive_path": str(archive_path),
        "extracted_file_count": extracted["extracted_file_count"],
        "extracted_member_names": extracted["member_names"],
        "command": "uv run --extra pilot modal run experiments/modal_a10_pythia_sensitivity.py",
        "evidence_scope": "Validation sensitivity/error-propagation study reusing M2.4 validation; exploratory; not test or speed evidence",
        "profiling_enabled": False,
        "excluded_validation_article_ids": list(exclusions),
    }
    results.write_json(local_dir / "retrieval.json", retrieval)
    compact = {k: v for k, v in result.items() if k != "archive"}
    compact["local_run_id"] = local_dir.name
    compact["client_elapsed_seconds"] = client_elapsed
    compact["excluded_validation_article_ids"] = list(exclusions)
    results.write_json(local_dir / "summary.json", compact)
    verification = sensitivity.verify_extracted_sensitivity_run(local_dir)
    results.write_json(local_dir / "verification.json", verification)
    print(f"Saved Pythia sensitivity study outputs to {local_dir}")
    print(
        f"files={extracted['extracted_file_count']} archive_bytes={archive['archive_size_bytes']} "
        f"function_duration_seconds={result.get('function_duration_seconds'):.3f} "
        f"client_elapsed_seconds={client_elapsed:.3f}"
    )
    print(
        f"verified={verification['verified']} evaluated={len(verification['evaluated_conditions'])} "
        f"skipped={verification['skipped_conditions']}"
    )
