"""Bounded Modal entry point for the M2.6 Pythia-1B H4 generation timing pilot.

Local tests never invoke this script or contact Modal. One ephemeral A10
function (one container, timeout 900 s, retries 0), reusing the M2.2-M2.5
image/package pattern and only mounting ``src/``. The local entrypoint reads
only the eight excluded validation article IDs from the successful M2.3
metadata and passes that small list to the remote job.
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
APP_NAME = "efficient-deep-learning-a10-pythia-h4-timing"
PILOT_GPU = "A10"
PILOT_TIMEOUT_SECONDS = 900
PILOT_MAX_CONTAINERS = 1
PILOT_RETRIES = 0
PILOT_EXPECTED_GPU_NAME_SUBSTRING = "A10"
PILOT_EXPECTED_GPU_CAPABILITY = "8.6"
PILOT_TORCH_VERSION = "2.16.0"
PILOT_OPTIONAL_PACKAGES = ("transformers", "datasets", "safetensors", "huggingface_hub")
REMOTE_RUN_ROOT = "/tmp/efficient_deep_learning_pythia_h4_timing_runs"
LOCAL_RUN_ROOT = REPO_ROOT / "artifacts" / "modal_pythia_h4_timing_runs"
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
    from efficient_deep_learning import benchmark_results as results
    from efficient_deep_learning import pythia_full_model as full_model
    from efficient_deep_learning import pythia_h4_diagnostics as h4d
    from efficient_deep_learning import pythia_h4_timing as h4
    from efficient_deep_learning import projection_benchmark as benchmark

    started = time.perf_counter()
    created_utc = _utc_now_iso()
    torch_module = benchmark.import_torch()
    device = "cuda"
    run_dir: Path | None = None
    try:
        benchmark.resolve_device(torch_module, device)
        if not bool(torch_module.cuda.is_bf16_supported()):
            raise benchmark.DeviceCompatibilityError(
                "native BF16 support is required for the Pythia H4 timing pilot",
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
        run_dir = results.create_run_directory(Path(REMOTE_RUN_ROOT), "pythia_h4_timing")
        # Tiny actual GPTNeoX check runs before loading real weights.
        tiny = h4d.run_tiny_gpt_neox_offline_check(device=device, output_dir=run_dir)
        if not bool(tiny.get("all_passed")):
            results.write_json(
                run_dir / "failure_diagnostics.json",
                {
                    "status": "diagnostic_only",
                    "diagnostics": {
                        "error": "tiny GPTNeoX offline check failed before loading real weights",
                        "tiny_check": tiny,
                    },
                    "metadata": {
                        "run_id": run_dir.name,
                        "created_utc": created_utc,
                        "status": "diagnostic_only",
                        "environment": environment,
                        "function_duration_seconds": time.perf_counter() - started,
                    },
                },
            )
            archive = _archive_run_dir(run_dir)
            return {
                "status": "diagnostic_only",
                "diagnostics": {
                    "error": "tiny GPTNeoX offline check failed before loading real weights",
                    "tiny_check": tiny,
                },
                "metadata": {
                    "run_id": run_dir.name,
                    "created_utc": created_utc,
                    "status": "diagnostic_only",
                    "environment": environment,
                    "function_duration_seconds": time.perf_counter() - started,
                },
                "run_dir": str(run_dir),
                "function_duration_seconds": time.perf_counter() - started,
                "gpu_check": gpu_check,
                "environment": environment,
                "archive": archive,
            }
        config = h4.default_h4_timing_config(
            excluded_validation_article_ids=exclusions,
            expected_exclusions=EXPECTED_EXCLUSIONS,
            device=device,
        )
        if len(h4.condition_specs(config)) != 6:
            raise ValueError("M2.6 fixed grid did not produce six conditions")
        result = h4.run_real_pythia_h4_timing(
            config,
            run_root=Path(REMOTE_RUN_ROOT),
            device=device,
            run_dir=run_dir,
        )
        if result.get("run_dir"):
            run_dir = Path(str(result["run_dir"]))
    except benchmark.CudaUnavailableError as exc:
        archive = _archive_run_dir(run_dir) if run_dir is not None else None
        return {
            **_failure_result(
                status="device_check_failed",
                diagnostics={"error": str(exc)},
                created_utc=created_utc,
                started=started,
                environment=benchmark.environment_info(torch_module, device),
            ),
            **({"archive": archive, "run_dir": str(run_dir)} if archive else {}),
        }
    except benchmark.DeviceCompatibilityError as exc:
        archive = _archive_run_dir(run_dir) if run_dir is not None else None
        return {
            **_failure_result(
                status="device_check_failed",
                diagnostics=exc.diagnostics,
                created_utc=created_utc,
                started=started,
                environment=benchmark.environment_info(torch_module, device),
            ),
            **({"archive": archive, "run_dir": str(run_dir)} if archive else {}),
        }
    except Exception as exc:
        environment = benchmark.environment_info(torch_module, device)
        failure_payload: dict[str, object] = {
            "status": "pilot_failed",
            "diagnostics": {"error": repr(exc)},
            "created_utc": created_utc,
            "function_duration_seconds": time.perf_counter() - started,
            "environment": environment,
        }
        if run_dir is not None:
            try:
                results.write_json(run_dir / "failure_diagnostics.json", failure_payload)
            except Exception:
                pass
            archive = _archive_run_dir(run_dir)
            return {
                "status": "pilot_failed",
                "diagnostics": {"error": repr(exc)},
                "metadata": {
                    "run_id": run_dir.name,
                    "created_utc": created_utc,
                    "status": "pilot_failed",
                    "environment": environment,
                    "function_duration_seconds": time.perf_counter() - started,
                },
                "run_dir": str(run_dir),
                "function_duration_seconds": time.perf_counter() - started,
                "archive": archive,
            }
        return _failure_result(
            status="pilot_failed",
            diagnostics={"error": repr(exc)},
            created_utc=created_utc,
            started=started,
            environment=environment,
        )
    if run_dir is None:
        return _failure_result(
            status="pilot_failed",
            diagnostics={"error": "run directory was not created"},
            created_utc=created_utc,
            started=started,
            environment=environment,
        )
    archive = _archive_run_dir(run_dir)
    metadata = result["metadata"]
    compact = {
        "status": result.get("status", "completed"),
        "diagnostic_status": result.get("diagnostic_status"),
        "run_id": result.get("run_id"),
        "remote_run_dir": str(run_dir),
        "function_duration_seconds": time.perf_counter() - started,
        "gpu_check": gpu_check,
        "environment": environment,
        "revisions": result.get("revisions"),
        "software": result.get("software"),
        "counts": metadata.get("counts"),
        "checks_summary": metadata.get("checks_summary"),
        "timing_verified_condition_ids": metadata.get(
            "timing_verified_condition_ids"
        ),
        "timing_missing_condition_ids": metadata.get(
            "timing_missing_condition_ids"
        ),
        "cached_decoding_diagnostics": {
            key: (metadata.get("cached_decoding_diagnostics") or {}).get(key)
            for key in (
                "status",
                "stop_reason",
                "decisions",
                "failures",
                "fp32_selected_cases",
                "cache_interface",
                "native_model_forward",
                "seconds",
            )
        },
        "memory": {
            key: metadata.get("memory", {}).get(key)
            for key in (
                "shared_baseline_allocated_bytes",
                "shared_baseline_reserved_bytes",
                "per_request_max_peak_allocated_bytes",
                "per_request_max_peak_reserved_bytes",
                "per_request_max_incremental_allocated_bytes",
            )
        },
        "request_plan": metadata.get("request_plan"),
        "predictions": metadata.get("predictions"),
        "timings": metadata.get("timings"),
        "runtime_settings": metadata.get("runtime_settings"),
        "model": {
            "total_parameters": metadata.get("model", {}).get("total_parameters"),
            "total_parameter_bytes": metadata.get("model", {}).get("total_parameter_bytes"),
            "head": metadata.get("model", {}).get("head"),
            "attention_implementation": metadata.get("model", {}).get(
                "attention_implementation"
            ),
            "attention_implementation_requested": metadata.get("model", {}).get(
                "attention_implementation_requested"
            ),
            "attention_fallback_reason": metadata.get("model", {}).get(
                "attention_fallback_reason"
            ),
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
def run_a10_pythia_h4_timing(
    excluded_validation_article_ids: list[str],
) -> dict[str, object]:
    """One bounded A10 invocation for the M2.6 H4 timing pilot."""
    return _run_remote_pilot(excluded_validation_article_ids)


@app.local_entrypoint()
def main() -> None:
    """Submit the bounded H4 timing recovery, retrieve archive and verify outputs."""
    from efficient_deep_learning import benchmark_results as results
    from efficient_deep_learning import pythia_full_model as full_model
    from efficient_deep_learning import pythia_h4_timing as h4

    metadata_path = REPO_ROOT / full_model.M23_METADATA_RELATIVE_PATH
    exclusions = full_model.load_validation_exclusions_from_m23_metadata(metadata_path)
    if len(exclusions) != EXPECTED_EXCLUSIONS:
        raise RuntimeError("M2.3 metadata did not provide eight unique exclusions")
    client_started = time.perf_counter()
    result = run_a10_pythia_h4_timing.remote(
        excluded_validation_article_ids=list(exclusions)
    )
    client_elapsed = time.perf_counter() - client_started
    status = str(result.get("status", "pilot_failed"))
    archive = result.get("archive")
    is_scored_run = status in ("completed", "completed_partial")
    is_diagnostic_only = status == "diagnostic_only"
    if archive is None and status not in ("completed", "completed_partial"):
        failure_dir = results.create_run_directory(
            LOCAL_RUN_ROOT, "modal_a10_pythia_h4_timing_failure"
        )
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed
        payload["excluded_validation_article_ids"] = list(exclusions)
        results.write_json(failure_dir / "failure_diagnostics.json", payload)
        print(
            f"Pythia H4 timing pilot did not complete: status={status}; "
            f"saved diagnostics to {failure_dir}"
        )
        return
    if archive is None:
        raise RuntimeError("remote result did not include an output archive")
    run_prefix = (
        "modal_a10_pythia_h4_timing"
        if (is_scored_run or is_diagnostic_only)
        else "modal_a10_pythia_h4_timing_failure"
    )
    local_dir = results.create_run_directory(LOCAL_RUN_ROOT, run_prefix)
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
        "status": status,
        "diagnostic_status": result.get("diagnostic_status"),
        "client_elapsed_seconds": client_elapsed,
        "function_duration_seconds": result.get("function_duration_seconds"),
        "archive_sha256": archive["archive_sha256"],
        "archive_size_bytes": archive["archive_size_bytes"],
        "returned_archive_path": str(archive_path),
        "extracted_file_count": extracted["extracted_file_count"],
        "extracted_member_names": extracted["member_names"],
        "command": "uv run --extra pilot modal run experiments/modal_a10_pythia_h4_timing.py",
        "evidence_scope": "M2.6 H4 generation timing recovery with cached-decoding diagnostics; prefill/cached decode/request/text-path separate; validation quality reused; not test evidence",
        "profiling_enabled": False,
        "excluded_validation_article_ids": list(exclusions),
    }
    results.write_json(local_dir / "retrieval.json", retrieval)
    compact = {k: v for k, v in result.items() if k != "archive"}
    compact["local_run_id"] = local_dir.name
    compact["client_elapsed_seconds"] = client_elapsed
    compact["excluded_validation_article_ids"] = list(exclusions)
    results.write_json(local_dir / "summary.json", compact)
    if not is_scored_run:
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed
        payload["excluded_validation_article_ids"] = list(exclusions)
        if (local_dir / "failure_diagnostics.json").exists():
            results.write_json(local_dir / "retrieval_failure_summary.json", payload)
        else:
            results.write_json(local_dir / "failure_diagnostics.json", payload)
        print(
            f"Pythia H4 timing recovery saved diagnostics to {local_dir} "
            f"(status={status}; diagnostic_status={result.get('diagnostic_status')}; "
            f"files={extracted['extracted_file_count']} archive_bytes={archive['archive_size_bytes']} "
            f"function_duration_seconds={result.get('function_duration_seconds'):.3f} "
            f"client_elapsed_seconds={client_elapsed:.3f})"
        )
        return
    analysis = h4.analyze_h4_timing_run(local_dir)
    print(f"Saved Pythia H4 timing outputs to {local_dir}")
    print(
        f"files={extracted['extracted_file_count']} archive_bytes={archive['archive_size_bytes']} "
        f"function_duration_seconds={result.get('function_duration_seconds'):.3f} "
        f"client_elapsed_seconds={client_elapsed:.3f}"
    )
    print(
        f"verified={analysis['verified']} prediction_error_overall={analysis['prediction_error_summary']['overall']}"
    )
