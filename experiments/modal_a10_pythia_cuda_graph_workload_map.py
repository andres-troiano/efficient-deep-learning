"""Bounded Modal entry point for the M3A.3b CUDA Graph workload-map experiment.

Local tests never invoke this script or contact Modal. One ephemeral A10
function (one container, timeout 900 s, retries 0, 2 CPU cores, 16 GiB RAM),
reusing the M3A.3a image pattern and only mounting ``src/``.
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
APP_NAME = "efficient-deep-learning-a10-pythia-cuda-graph-workload-map"
PILOT_GPU = "A10"
PILOT_TIMEOUT_SECONDS = 900
PILOT_MAX_CONTAINERS = 1
PILOT_RETRIES = 0
PILOT_CPU_CORES = 2.0
PILOT_MEMORY_MIB = 16384
PILOT_EXPECTED_GPU_NAME_SUBSTRING = "A10"
PILOT_EXPECTED_GPU_CAPABILITY = "8.6"
PILOT_TORCH_VERSION = "2.16.0"
PILOT_OPTIONAL_PACKAGES = ("transformers", "datasets", "safetensors", "huggingface_hub")
REMOTE_RUN_ROOT = "/tmp/efficient_deep_learning_pythia_cuda_graph_workload_map_runs"
LOCAL_RUN_ROOT = REPO_ROOT / "artifacts" / "modal_pythia_cuda_graph_workload_map_runs"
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


def _run_remote_job(
    excluded_validation_article_ids: list[str] | tuple[str, ...],
    reference_evidence: dict[str, object] | None = None,
) -> dict[str, object]:
    from efficient_deep_learning import benchmark_results as results
    from efficient_deep_learning import pythia_cuda_graph_workload_map as wm
    from efficient_deep_learning import pythia_decode_profiling as dp
    from efficient_deep_learning import pythia_h4_diagnostics as h4d
    from efficient_deep_learning import projection_benchmark as benchmark

    started = time.perf_counter()
    created_utc = _utc_now_iso()
    torch_module = benchmark.import_torch()
    device = "cuda"
    run_dir: Path | None = None
    environment: dict[str, object] = {}
    try:
        benchmark.resolve_device(torch_module, device)
        if not bool(torch_module.cuda.is_bf16_supported()):
            raise benchmark.DeviceCompatibilityError(
                "native BF16 support required for M3A.3b",
                {"device": device, "native_bf16_supported": False},
            )
        gpu_check = benchmark.require_expected_cuda_device(
            torch_module,
            device,
            expected_name_substring=PILOT_EXPECTED_GPU_NAME_SUBSTRING,
            expected_capability=PILOT_EXPECTED_GPU_CAPABILITY,
        )
        environment = benchmark.environment_info(torch_module, device)
        exclusions = tuple(str(v) for v in excluded_validation_article_ids)
        if len(exclusions) != EXPECTED_EXCLUSIONS or len(set(exclusions)) != EXPECTED_EXCLUSIONS:
            raise ValueError(
                f"expected exactly {EXPECTED_EXCLUSIONS} unique excluded validation article IDs"
            )
        run_dir = results.create_run_directory(Path(REMOTE_RUN_ROOT), "pythia_cuda_graph_workload_map")
        tiny = h4d.run_tiny_gpt_neox_offline_check(device=device, output_dir=run_dir)
        if not bool(tiny.get("all_passed")):
            failure_payload = {
                "status": "pilot_failed",
                "diagnostics": {
                    "error": "tiny GPTNeoX offline check failed before loading real weights",
                    "tiny_check": tiny,
                },
                "metadata": {
                    "run_id": run_dir.name,
                    "created_utc": created_utc,
                    "status": "pilot_failed",
                    "environment": environment,
                    "function_duration_seconds": time.perf_counter() - started,
                },
            }
            dp.h4.write_json_overwrite(run_dir / "failure_diagnostics.json", failure_payload)
            archive = _archive_run_dir(run_dir)
            return {
                **failure_payload,
                "run_dir": str(run_dir),
                "function_duration_seconds": time.perf_counter() - started,
                "gpu_check": gpu_check,
                "environment": environment,
                "archive": archive,
            }
        config = wm.default_workload_map_config(
            excluded_validation_article_ids=exclusions,
            expected_exclusions=EXPECTED_EXCLUSIONS,
            device=device,
        )
        result = wm.run_real_pythia_workload_map(
            config,
            run_root=Path(REMOTE_RUN_ROOT),
            device=device,
            run_dir=run_dir,
            reference_evidence=reference_evidence,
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
        try:
            environment = benchmark.environment_info(torch_module, device)
        except Exception:
            pass
        failure_payload: dict[str, object] = {
            "status": "pilot_failed",
            "diagnostics": {"error": f"{type(exc).__name__}: {exc}"},
            "created_utc": created_utc,
            "function_duration_seconds": time.perf_counter() - started,
            "environment": environment,
        }
        if run_dir is not None:
            try:
                dp.h4.write_json_overwrite(run_dir / "failure_diagnostics.json", failure_payload)
            except Exception:
                pass
            archive = _archive_run_dir(run_dir)
            return {
                "status": "pilot_failed",
                "diagnostics": {"error": failure_payload["diagnostics"]["error"]},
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
            diagnostics={"error": failure_payload["diagnostics"]["error"]},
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
        "completed_workloads": metadata.get("completed_workloads"),
        "missing_workloads": metadata.get("missing_workloads"),
        "scope_reduction": metadata.get("scope_reduction"),
        "workloads": metadata.get("workloads"),
        "resources": metadata.get("resources"),
        "timings": metadata.get("timings"),
        "prompt_reference_check": metadata.get("prompt_reference_check"),
        "storage_audit": metadata.get("storage_audit"),
        "archive": archive,
    }
    return compact


@app.function(
    image=image,
    gpu=PILOT_GPU,
    timeout=PILOT_TIMEOUT_SECONDS,
    max_containers=PILOT_MAX_CONTAINERS,
    retries=PILOT_RETRIES,
    cpu=PILOT_CPU_CORES,
    memory=PILOT_MEMORY_MIB,
)
def run_a10_pythia_cuda_graph_workload_map(
    excluded_validation_article_ids: list[str],
    reference_evidence: dict[str, object] | None = None,
) -> dict[str, object]:
    """One bounded A10 invocation for the M3A.3b workload-map experiment."""
    return _run_remote_job(excluded_validation_article_ids, reference_evidence)


def _retrieve_remote_result(
    result: dict[str, object],
    *,
    local_run_root: Path,
    excluded_validation_article_ids: list[str] | tuple[str, ...],
    client_elapsed_seconds: float,
    write_analysis: bool = True,
) -> dict[str, object]:
    from efficient_deep_learning import benchmark_results as results
    from efficient_deep_learning import pythia_cuda_graph_workload_map as wm
    from efficient_deep_learning import pythia_decode_profiling as dp

    status = str(result.get("status", "pilot_failed"))
    archive = result.get("archive")
    exclusions = [str(v) for v in excluded_validation_article_ids]
    if archive is None and status not in ("completed", "completed_partial"):
        failure_dir = results.create_run_directory(
            local_run_root, "modal_a10_pythia_cuda_graph_workload_map_failure"
        )
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed_seconds
        payload["excluded_validation_article_ids"] = exclusions
        dp.h4.write_json_overwrite(failure_dir / "failure_diagnostics.json", payload)
        return {
            "status": status,
            "local_dir": str(failure_dir),
            "archive_retrieved": False,
            "analysis": None,
        }
    if archive is None:
        raise RuntimeError("remote result did not include an output archive")
    is_clean_run = status in ("completed", "completed_partial")
    run_prefix = (
        "modal_a10_pythia_cuda_graph_workload_map"
        if is_clean_run
        else "modal_a10_pythia_cuda_graph_workload_map_failure"
    )
    local_dir = results.create_run_directory(local_run_root, run_prefix)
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
        "client_elapsed_seconds": client_elapsed_seconds,
        "function_duration_seconds": result.get("function_duration_seconds"),
        "archive_sha256": archive["archive_sha256"],
        "archive_size_bytes": archive["archive_size_bytes"],
        "returned_archive_path": str(archive_path),
        "extracted_file_count": extracted["extracted_file_count"],
        "extracted_member_names": extracted["member_names"],
        "command": "uv run --extra pilot modal run experiments/modal_a10_pythia_cuda_graph_workload_map.py",
        "evidence_scope": (
            "M3A.3b CUDA Graph workload map: dense/AA1024 eager vs replay across batches, "
            "prompt lengths and output lengths; mechanism study, not quality or serving evidence"
        ),
        "profiling_enabled": True,
        "excluded_validation_article_ids": exclusions,
    }
    results.write_json(local_dir / "retrieval.json", retrieval)
    compact = {k: v for k, v in result.items() if k != "archive"}
    compact["local_run_id"] = local_dir.name
    compact["client_elapsed_seconds"] = client_elapsed_seconds
    compact["excluded_validation_article_ids"] = exclusions
    results.write_json(local_dir / "summary.json", compact)
    analysis = None
    analysis_error = None
    if write_analysis and is_clean_run:
        try:
            analysis = wm.analyze_workload_map_run(local_dir)
        except Exception as exc:
            analysis_error = f"{type(exc).__name__}: {exc}"
            dp.h4.write_json_overwrite(
                local_dir / "local_analysis_failure.json", {"error": analysis_error}
            )
    if not is_clean_run:
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed_seconds
        payload["excluded_validation_article_ids"] = exclusions
        if analysis_error:
            payload["local_analysis_error"] = analysis_error
        if (local_dir / "failure_diagnostics.json").exists():
            results.write_json(local_dir / "retrieval_failure_summary.json", payload)
        else:
            results.write_json(local_dir / "failure_diagnostics.json", payload)
    return {
        "status": status,
        "local_dir": str(local_dir),
        "archive_retrieved": True,
        "extracted_file_count": extracted["extracted_file_count"],
        "analysis": analysis,
        "analysis_error": analysis_error,
    }


@app.local_entrypoint()
def main() -> None:
    from efficient_deep_learning import pythia_cuda_graph_workload_map as wm
    from efficient_deep_learning import pythia_decode_profiling as dp
    from efficient_deep_learning import pythia_full_model as full_model

    metadata_path = REPO_ROOT / full_model.M23_METADATA_RELATIVE_PATH
    exclusions = full_model.load_validation_exclusions_from_m23_metadata(metadata_path)
    if len(exclusions) != EXPECTED_EXCLUSIONS:
        raise RuntimeError("M2.3 metadata did not provide eight unique exclusions")
    reference_evidence = dp.load_reference_prompt_evidence(
        REPO_ROOT / dp.M26_SUCCESS_RUN_SUBPATH
    )
    client_started = time.perf_counter()
    result = run_a10_pythia_cuda_graph_workload_map.remote(
        excluded_validation_article_ids=list(exclusions),
        reference_evidence=reference_evidence,
    )
    client_elapsed = time.perf_counter() - client_started
    retrieved = _retrieve_remote_result(
        result,
        local_run_root=LOCAL_RUN_ROOT,
        excluded_validation_article_ids=exclusions,
        client_elapsed_seconds=client_elapsed,
        write_analysis=True,
    )
    local_dir = Path(retrieved["local_dir"])
    print(
        f"M3A.3b workload-map status={retrieved['status']} "
        f"local_run_dir={local_dir} extracted_files={retrieved.get('extracted_file_count')} "
        f"analysis_error={retrieved.get('analysis_error')}"
    )
    analysis = retrieved.get("analysis")
    if analysis:
        print(
            f"available_workloads={analysis['available_workloads']} "
            f"missing_workloads={analysis['missing_workloads']} rows={analysis['rows_verified']} "
            f"launch_check_valid={analysis['lightweight_launch_check_valid']}"
        )
        for wid, wres in analysis["analysis"]["workloads"].items():
            wall = wres["metrics"]["wall_request_seconds"]["derived"]
            print(
                f"workload {wid}: R={wall['R_aa1024_full']['point_ratio_of_sums']:.4f} "
                f"[{wall['R_aa1024_full']['ci95_low']:.4f}, {wall['R_aa1024_full']['ci95_high']:.4f}] "
                f"AA/dense eager={wall['aa1024_eager_dense_ratio']['point_ratio_of_sums']:.4f} "
                f"replay={wall['aa1024_replay_dense_ratio']['point_ratio_of_sums']:.4f} "
                f"dense speedup={wall['dense_eager_replay_speedup']['point_ratio_of_sums']:.4f} "
                f"AA speedup={wall['aa1024_eager_replay_speedup']['point_ratio_of_sums']:.4f}"
            )
        checks = analysis["analysis"]["prediction_checks"]
        print(
            f"predictions: A_recurrence={checks['A_recurrence_prediction_supported']} "
            f"A_vs_B_advantage_reduced={checks['A_vs_B_absolute_replay_advantage_reduced']} "
            f"C_vs_A_dense_speedup_smaller={checks['C_vs_A_dense_eager_replay_speedup_smaller']}"
        )
