"""Bounded Modal entry point for the single-projection Pythia-1B pilot.

Local tests never invoke this script or contact Modal. This entry point is
prepared only; the remote run requires separate explicit authorization after
reviewing current pricing/spend controls and the offline dry-run estimate::

    uv sync --extra pilot
    modal run experiments/modal_a10_pythia_projection.py

One ephemeral A10 function (one container, timeout 900 s, retries 0) runs
device/BF16 checks, resolves exact upstream revisions, loads only the train
and validation splits of the public corpus, captures block-8 expansion inputs
through a scoped hook, runs bounded CPU vs GPU economy-SVD preparation
comparison, reuses the GPU decomposition for all ranks, writes compact numeric
outputs (train moment, spectra, metrics; no weights/text/activation dumps), and
returns a lossless compressed archive extracted into a new ignored local
directory under artifacts/modal_pythia_projection_runs/.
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
APP_NAME = "efficient-deep-learning-a10-pythia-projection"
PILOT_GPU = "A10"
PILOT_TIMEOUT_SECONDS = 900
PILOT_MAX_CONTAINERS = 1
PILOT_RETRIES = 0
PILOT_EXPECTED_GPU_NAME_SUBSTRING = "A10"
PILOT_EXPECTED_GPU_CAPABILITY = "8.6"
PILOT_TORCH_VERSION = "2.16.0"
PILOT_OPTIONAL_PACKAGES = ("transformers", "datasets", "safetensors", "huggingface_hub")
REMOTE_RUN_ROOT = "/tmp/efficient_deep_learning_pythia_projection_runs"
LOCAL_RUN_ROOT = REPO_ROOT / "artifacts" / "modal_pythia_projection_runs"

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


def _run_remote_pilot() -> dict[str, object]:
    from efficient_deep_learning import projection_benchmark as benchmark
    from efficient_deep_learning import pythia_projection as pilot

    started = time.perf_counter()
    created_utc = _utc_now_iso()
    torch_module = benchmark.import_torch()
    device = "cuda"
    try:
        benchmark.resolve_device(torch_module, device)
        if not bool(torch_module.cuda.is_bf16_supported()):
            raise benchmark.DeviceCompatibilityError(
                "native BF16 support is required for the Pythia projection pilot",
                {"device": device, "native_bf16_supported": False},
            )
        gpu_check = benchmark.require_expected_cuda_device(
            torch_module,
            device,
            expected_name_substring=PILOT_EXPECTED_GPU_NAME_SUBSTRING,
            expected_capability=PILOT_EXPECTED_GPU_CAPABILITY,
        )
        environment = benchmark.environment_info(torch_module, device)
        config = pilot.PythiaProjectionConfig(device=device)
        result = pilot.run_real_pythia_projection(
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
    except pilot.PythiaProjectionError as exc:
        return _failure_result(
            status="pilot_failed",
            diagnostics={"error": str(exc)},
            created_utc=created_utc,
            started=started,
            environment=benchmark.environment_info(torch_module, device),
        )
    except Exception as exc:  # preserve explicit diagnostics without retries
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
        "capture_summary": {
            "train": metadata.get("capture", {}).get("train"),
            "validation": metadata.get("capture", {}).get("validation"),
            "hook_count_after": metadata.get("capture", {}).get("hook_count_after"),
            "module_equivalence": metadata.get("capture", {}).get("module_equivalence"),
        },
        "activation_metric": metadata.get("activation_metric"),
        "spectrum_summary": metadata.get("spectrum_summary"),
        "checks_passed": all(check.get("passed") for check in metadata.get("checks", [])),
        "phase_timings": metadata.get("phase_timings"),
        "preparation_comparison": metadata.get("preparation_comparison"),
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
def run_a10_pythia_projection() -> dict[str, object]:
    """One bounded A10 invocation for the single-projection Pythia-1B pilot."""
    return _run_remote_pilot()


@app.local_entrypoint()
def main() -> None:
    """Submit the bounded pilot, extract its archive and save local summaries."""
    from efficient_deep_learning import benchmark_results as results

    client_started = time.perf_counter()
    result = run_a10_pythia_projection.remote()
    client_elapsed = time.perf_counter() - client_started
    if result.get("status") != "completed":
        failure_dir = results.create_run_directory(
            LOCAL_RUN_ROOT, "modal_a10_pythia_projection_failure"
        )
        payload = dict(result)
        payload["client_elapsed_seconds"] = client_elapsed
        results.write_json(failure_dir / "failure_diagnostics.json", payload)
        print(
            f"Pythia projection pilot did not complete: status={result.get('status')}; "
            f"saved diagnostics to {failure_dir}"
        )
        return
    local_dir = results.create_run_directory(LOCAL_RUN_ROOT, "modal_a10_pythia_projection")
    archive = result.get("archive")
    if not archive:
        raise RuntimeError("remote result did not include an output archive")
    raw = base64.b64decode(archive["archive_b64"])
    if hashlib.sha256(raw).hexdigest() != archive["archive_sha256"]:
        raise RuntimeError("archive checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            if Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                raise RuntimeError(f"unsafe archive member {member.name!r}")
        tar.extractall(local_dir, filter="data")
    retrieval = {
        "local_run_id": local_dir.name,
        "remote_run_id": result.get("run_id"),
        "remote_run_dir": result.get("remote_run_dir"),
        "status": result.get("status"),
        "client_elapsed_seconds": client_elapsed,
        "function_duration_seconds": result.get("function_duration_seconds"),
        "archive_sha256": archive["archive_sha256"],
        "archive_size_bytes": archive["archive_size_bytes"],
        "extracted_file_count": len(members),
        "command": "uv run --extra pilot modal run experiments/modal_a10_pythia_projection.py",
        "evidence_scope": "single-projection Pythia-1B operator diagnostic; preparation timings are not inference performance",
        "profiling_enabled": False,
    }
    results.write_json(local_dir / "retrieval.json", retrieval)
    compact = {k: v for k, v in result.items() if k != "archive"}
    compact["local_run_id"] = local_dir.name
    compact["client_elapsed_seconds"] = client_elapsed
    results.write_json(local_dir / "summary.json", compact)
    print(f"Saved Pythia projection outputs to {local_dir}")
    print(
        f"files={len(members)} archive_bytes={archive['archive_size_bytes']} "
        f"function_duration_seconds={result.get('function_duration_seconds'):.3f} "
        f"client_elapsed_seconds={client_elapsed:.3f}"
    )
