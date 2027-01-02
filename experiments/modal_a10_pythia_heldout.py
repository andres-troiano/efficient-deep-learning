"""Bounded Modal entry point for the M2.7 final held-out Pythia-1B test evaluation.

One ephemeral A10 function (one container, timeout 900 s, retries 0), only
``src/`` mounted, no secrets/volumes/persistent storage. The reserved test
split is opened only inside the remote function after train-only calibration,
factor construction and pre-test checks have been recorded.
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
APP_NAME = "efficient-deep-learning-a10-pythia-heldout"
PILOT_GPU = "A10"
PILOT_TIMEOUT_SECONDS = 900
PILOT_MAX_CONTAINERS = 1
PILOT_RETRIES = 0
PILOT_EXPECTED_GPU_NAME_SUBSTRING = "A10"
PILOT_EXPECTED_GPU_CAPABILITY = "8.6"
PILOT_TORCH_VERSION = "2.16.0"
PILOT_OPTIONAL_PACKAGES = ("transformers", "datasets", "safetensors", "huggingface_hub")
REMOTE_RUN_ROOT = "/tmp/efficient_deep_learning_pythia_heldout_runs"
LOCAL_RUN_ROOT = REPO_ROOT / "artifacts" / "modal_pythia_heldout_runs"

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


def _run_remote_pilot() -> dict[str, object]:
    from efficient_deep_learning import benchmark_results as results
    from efficient_deep_learning import pythia_heldout as ho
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
                "native BF16 support is required for the M2.7 held-out evaluation",
                {"device": device, "native_bf16_supported": False},
            )
        gpu_check = benchmark.require_expected_cuda_device(
            torch_module,
            device,
            expected_name_substring=PILOT_EXPECTED_GPU_NAME_SUBSTRING,
            expected_capability=PILOT_EXPECTED_GPU_CAPABILITY,
        )
        environment = benchmark.environment_info(torch_module, device)
        config = ho.default_heldout_config(device=device)
        run_dir = results.create_run_directory(Path(REMOTE_RUN_ROOT), "pythia_heldout")
        # Record fixed choices before any dataset download/test access.
        results.write_json(
            run_dir / "analysis_plan.json",
            ho.build_analysis_plan(config),
        )
        result = ho.run_real_pythia_heldout(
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
        environment = benchmark.environment_info(torch_module, device) if torch_module is not None else None
        progress = None
        if run_dir is not None and (run_dir / "run_progress.json").is_file():
            try:
                progress = __import__("json").loads(
                    (run_dir / "run_progress.json").read_text(encoding="utf-8")
                )
            except Exception:
                progress = None
        failure_payload: dict[str, object] = {
            "status": "pilot_failed",
            "diagnostics": {
                "error": repr(exc),
                "progress": progress,
            },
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
                "diagnostics": failure_payload["diagnostics"],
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
        "run_id": result.get("run_id", run_dir.name),
        "remote_run_dir": str(run_dir),
        "function_duration_seconds": time.perf_counter() - started,
        "gpu_check": gpu_check,
        "environment": environment,
        "revisions": result.get("revisions"),
        "software": result.get("software"),
        "counts": metadata.get("counts"),
        "checks_summary": metadata.get("checks_summary"),
        "timings": metadata.get("timings"),
        "model": {
            "model_class": metadata.get("model", {}).get("model_class"),
            "total_parameters": metadata.get("model", {}).get("total_parameters"),
            "attention_implementation": metadata.get("model", {}).get("attention_implementation"),
            "head": metadata.get("model", {}).get("head"),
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
def run_a10_pythia_heldout() -> dict[str, object]:
    """One bounded A10 invocation for the M2.7 held-out evaluation."""
    return _run_remote_pilot()


@app.local_entrypoint()
def main() -> None:
    """Submit the bounded held-out evaluation, retrieve archive and verify locally."""
    from efficient_deep_learning import benchmark_results as results
    from efficient_deep_learning import pythia_heldout as ho

    client_started = time.perf_counter()
    result = run_a10_pythia_heldout.remote()
    client_elapsed = time.perf_counter() - client_started
    status = str(result.get("status", "pilot_failed"))
    archive = result.get("archive")
    is_completed = status == "completed"
    if archive is None:
        failure_dir = results.create_run_directory(
            LOCAL_RUN_ROOT, "modal_a10_pythia_heldout_failure"
        )
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed
        results.write_json(failure_dir / "failure_diagnostics.json", payload)
        print(
            f"Pythia held-out evaluation did not complete: status={status}; "
            f"saved diagnostics to {failure_dir}"
        )
        return
    run_prefix = "modal_a10_pythia_heldout" if is_completed else "modal_a10_pythia_heldout_failure"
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
        "client_elapsed_seconds": client_elapsed,
        "function_duration_seconds": result.get("function_duration_seconds"),
        "archive_sha256": archive["archive_sha256"],
        "archive_size_bytes": archive["archive_size_bytes"],
        "returned_archive_path": str(archive_path),
        "extracted_file_count": extracted["extracted_file_count"],
        "extracted_member_names": extracted["member_names"],
        "command": "uv run --extra pilot modal run experiments/modal_a10_pythia_heldout.py",
        "evidence_scope": "M2.7 final held-out WikiText-2 Raw test evaluation; train-only calibration; validation quality and M2.6 timing separate",
        "test_split_accessed": True,
    }
    results.write_json(local_dir / "retrieval.json", retrieval)
    compact = {k: v for k, v in result.items() if k != "archive"}
    compact["local_run_id"] = local_dir.name
    compact["client_elapsed_seconds"] = client_elapsed
    results.write_json(local_dir / "summary.json", compact)
    if not is_completed:
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed
        if (local_dir / "failure_diagnostics.json").exists():
            results.write_json(local_dir / "retrieval_failure_summary.json", payload)
        else:
            results.write_json(local_dir / "failure_diagnostics.json", payload)
        print(
            f"Pythia held-out evaluation archived partial/failure evidence to {local_dir} "
            f"(status={status}; files={extracted['extracted_file_count']} "
            f"archive_bytes={archive['archive_size_bytes']} "
            f"function_duration_seconds={result.get('function_duration_seconds'):.3f} "
            f"client_elapsed_seconds={client_elapsed:.3f})"
        )
        return
    analysis = ho.analyze_heldout_run(local_dir)
    print(f"Saved Pythia held-out outputs to {local_dir}")
    print(
        f"files={extracted['extracted_file_count']} archive_bytes={archive['archive_size_bytes']} "
        f"function_duration_seconds={result.get('function_duration_seconds'):.3f} "
        f"client_elapsed_seconds={client_elapsed:.3f}"
    )
    print(
        f"verified={analysis['verified']} max_diff={analysis['max_abs_diff_vs_remote']} "
        f"test_articles={analysis['test_coverage']['article_count']} targets={analysis['test_coverage']['total_eligible_targets']}"
    )
