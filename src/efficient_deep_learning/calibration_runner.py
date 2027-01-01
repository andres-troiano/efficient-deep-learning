"""PyTorch/Modal orchestration for the M1.5 calibration and evaluation study.

PyTorch is imported lazily by callers and passed in; this module has no
top-level torch or modal import. The phase order is enforced here:

calibration measurements -> stability check -> fit (calibration only) ->
write fitted parameters and all evaluation predictions -> evaluation phases
(primary held-out, diagnostic held-out, development) -> scores.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import benchmark_results as results
from . import calibration as cal
from . import projection_benchmark as benchmark
from .synthetic_projection import (
    BenchmarkConfig,
    estimate_plan_memory,
    peak_memory_estimate,
    enforce_memory_budget,
    derive_counts,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _gpu_telemetry() -> dict[str, object] | None:
    """Opportunistic cheap clocks/temperature/power read outside timed groups."""
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode != 0:
            return None
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if not lines:
            return None
        values = [part.strip() for part in lines[0].split(",")]
        return {
            "raw": lines,
            "sm_clock_mhz": float(values[0]) if len(values) > 0 and values[0] else None,
            "temperature_c": float(values[1]) if len(values) > 1 and values[1] else None,
            "power_draw_w": float(values[2]) if len(values) > 2 and values[2] else None,
        }
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _write_csv_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for row in rows:
        if list(row.keys()) != fieldnames:
            missing = set(fieldnames) - set(row)
            extra = set(row) - set(fieldnames)
            if missing or extra:
                raise KeyError(f"inconsistent row keys: missing={missing}, extra={extra}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        f"{value:.9g}"
                        if isinstance(value, float)
                        else ("true" if value is True else ("false" if value is False else value))
                    )
                    for key, value in row.items()
                }
            )


def _preflight(
    torch_module: Any,
    device: str,
    config: BenchmarkConfig,
    *,
    expected_name_substring: str = "A10",
    expected_capability: str = "8.6",
) -> dict[str, object]:
    benchmark.resolve_device(torch_module, device)
    if not bool(torch_module.cuda.is_bf16_supported()):
        raise benchmark.DeviceCompatibilityError(
            "native BF16 support is required for the calibration study",
            {"device": device, "native_bf16_supported": False},
        )
    gpu_check = benchmark.require_expected_cuda_device(
        torch_module,
        device,
        expected_name_substring=expected_name_substring,
        expected_capability=expected_capability,
    )
    sanity = benchmark.reconstruction_sanity_check(torch_module, device=device, seed=config.seed)
    if not sanity["passed"]:
        raise benchmark.PreflightCheckError(
            f"float64 reconstruction sanity check failed on {device}: {sanity['errors']}",
            {"float64_sanity_check": sanity},
        )
    bf16_sanity = benchmark.bf16_sanity_check(torch_module, device=device, seed=config.seed)
    if not bf16_sanity["passed"]:
        raise benchmark.PreflightCheckError(
            "CUDA BF16 operator sanity check failed: "
            f"worst relative error={bf16_sanity['worst_checked_relative_error']}",
            {"float64_sanity_check": sanity, "bf16_sanity_check": bf16_sanity},
        )
    return {
        "gpu_check": gpu_check,
        "float64_sanity_check": sanity,
        "bf16_sanity_check": bf16_sanity,
    }


def execute_phase(
    torch_module: Any,
    phase: str,
    config: BenchmarkConfig,
    predictions_map: Mapping[str, Mapping[str, object]],
    *,
    run_root: Path,
    run_id: str,
    device: str,
    preflight: Mapping[str, object],
    environment: Mapping[str, object],
) -> dict[str, object]:
    """Measure one phase with randomized context/block order and validation."""
    phase_dir = Path(run_root) / phase
    comparisons = cal.phase_comparisons(phase)
    paths = cal.phase_paths(phase)
    modes = cal.MODES
    peak = peak_memory_estimate(comparisons, config, modes)
    enforce_memory_budget(peak, config.memory_budget_bytes)
    context_order = cal.phase_context_order(phase, config)
    telemetry_before = _gpu_telemetry()
    phase_started_perf = time.perf_counter()
    phase_start_utc = _utc_now_iso()
    measurements: list[dict[str, object]] = []
    context_manifest: list[dict[str, object]] = []
    for context in context_order:
        comparison = context["comparison"]
        assert comparison is not None
        mode = str(context["reuse_mode"])
        telemetry_context_start = None  # phase-level telemetry only avoids extra subprocess cost
        context_started_perf = time.perf_counter()
        context_start_utc = _utc_now_iso()
        prepared = benchmark.prepare_comparison(
            torch_module,
            comparison,
            mode,  # type: ignore[arg-type]
            config,
            device=device,
            precision="bfloat16",
            enforce_budget=True,
            shared_dense_input_seeds=True,
        )
        schedule = cal.build_randomized_context_schedule(
            comparison, mode, config, phase, paths=paths
        )
        entries = schedule["entries"]
        context_measurements = benchmark.measure_prepared_comparison(
            torch_module,
            prepared,
            entries,  # type: ignore[arg-type]
            config,
            timing_mode="cuda_events",
            include_wall_timing=False,
            paths=paths,
            preserve_block_order=True,
        )
        context_ended_perf = time.perf_counter()
        context_end_utc = _utc_now_iso()
        measurements.extend(context_measurements)
        context_manifest.append(
            {
                "context_order_index": int(context["context_order_index"]),
                "comparison_id": comparison.comparison_id,
                "workload_rows": comparison.workload_rows,
                "rank": comparison.rank,
                "reuse_mode": mode,
                "paths": list(paths),
                "block_order": list(schedule["block_order"]),
                "block_order_seed": int(schedule["block_order_seed"]),
                "schedule_seed": int(schedule["schedule_seed"]),
                "schedule_sha256": schedule["schedule_sha256"],
                "context_start_utc": context_start_utc,
                "context_end_utc": context_end_utc,
                "context_elapsed_seconds": context_ended_perf - context_started_perf,
                "n_measurements": len(context_measurements),
                "telemetry_context_start": telemetry_context_start,
            }
        )
        del prepared
    phase_ended_perf = time.perf_counter()
    phase_end_utc = _utc_now_iso()
    telemetry_after = _gpu_telemetry()

    raw_rows = results.build_raw_rows(
        measurements,
        predictions_map,
        run_id=run_id,
        pool_size=config.pool_size,
        seed=config.seed,
    )
    validation = results.validate_raw_rows(
        raw_rows,
        predictions_map,
        config=config,
        comparisons=comparisons,
        modes=modes,
        timing_method="cuda_event",
        paths=paths,
    )
    case_rows, comparison_rows = results.summarize_raw_rows(raw_rows, predictions_map)
    counts = derive_counts(comparisons, config, modes, paths=paths)
    phase_manifest = {
        "run_id": run_id,
        "phase": phase,
        "created_utc": _utc_now_iso(),
        "start_utc": phase_start_utc,
        "end_utc": phase_end_utc,
        "elapsed_seconds": phase_ended_perf - phase_started_perf,
        "context_count": len(context_order),
        "contexts": context_manifest,
        "context_order": [
            {"order": int(c["context_order_index"]), "reuse_mode": c["reuse_mode"], "comparison_id": c["comparison_id"]}
            for c in context_order
        ],
        "block_order_recorded_per_context": True,
        "timing_method": "cuda_event",
        "paths": list(paths),
        "reuse_modes": list(modes),
        "counts": counts.as_dict(),
        "validation": validation,
        "randomization": {
            "context_order_seed_label": f"{phase}:context_order",
            "block_order_seed_labels": "phase:mode:comparison:block_order",
            "pair_order_seed_labels": "phase:mode:comparison:schedule",
            "base_seed": config.seed,
        },
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
    }
    metadata = {
        "run_id": run_id,
        "phase": phase,
        "created_utc": phase_manifest["created_utc"],
        "timing_mode": "cuda_events",
        "timing_method": "cuda_event",
        "timing_method_description": "CUDA event elapsed time around a group of operator repetitions",
        "evidence_scope": "cuda_device_time",
        "include_wall_timing": False,
        "device": device,
        "precision": "bfloat16",
        "bytes_per_element": 2,
        "reuse_modes": list(modes),
        "paths": list(paths),
        "shared_dense_input_seeds": True,
        "pool_size": config.pool_size,
        "pool_policy": "repeated_single_set + rotating_pool_8",
        "seed": config.seed,
        "blocks": config.blocks,
        "groups_per_block": config.groups_per_block,
        "repetitions": config.repetitions,
        "warmup_executions": config.warmup_executions,
        "timed_groups_per_path_per_comparison": config.timed_groups_per_path,
        "counts": counts.as_dict(),
        "memory_budget_bytes": config.memory_budget_bytes,
        "memory_estimate_peak": peak.as_dict(),
        "evidence_validation": validation,
        "environment": dict(environment),
        "gpu_check": preflight["gpu_check"],
        "sanity_check": preflight["float64_sanity_check"],
        "bf16_sanity_check": preflight["bf16_sanity_check"],
        "cuda_memory": benchmark.cuda_memory_stats(torch_module),
        "phase_elapsed_seconds": phase_manifest["elapsed_seconds"],
        "phase_start_utc": phase_start_utc,
        "phase_end_utc": phase_end_utc,
        "context_order_recorded_in": "phase_manifest.json",
        "profiling_enabled": False,
    }
    results.write_run_outputs(
        phase_dir, metadata, raw_rows, case_rows, comparison_rows
    )
    results.write_json(phase_dir / "phase_manifest.json", phase_manifest)
    return {
        "phase": phase,
        "directory": str(phase_dir),
        "raw_observations": raw_rows,
        "summary_cases": case_rows,
        "summary_comparisons": comparison_rows,
        "metadata": metadata,
        "manifest": phase_manifest,
        "validation": validation,
        "counts": counts.as_dict(),
        "phase_elapsed_seconds": phase_manifest["elapsed_seconds"],
    }


def run_calibration_study(
    torch_module: Any,
    *,
    run_root: Path | str,
    config: BenchmarkConfig | None = None,
    expected_name_substring: str = "A10",
    expected_capability: str = "8.6",
    predictions_dir: Path | str | None = None,
) -> dict[str, object]:
    """Run the complete M1.5 local/remote study workflow on one warm CUDA device."""
    started = time.perf_counter()
    created_utc = _utc_now_iso()
    config = config or BenchmarkConfig()
    device = "cuda"
    preflight = _preflight(
        torch_module,
        device,
        config,
        expected_name_substring=expected_name_substring,
        expected_capability=expected_capability,
    )
    predictions_map = cal.augmented_predictions_map(predictions_dir)
    environment = benchmark.environment_info(torch_module, device)
    run_dir = results.create_run_directory(Path(run_root), "m15_calibration")
    torch_module.cuda.reset_peak_memory_stats()
    phase_log: list[dict[str, object]] = []

    # 1) Calibration phase: all four paths on calibration-only shapes.
    calibration_output = execute_phase(
        torch_module,
        "calibration",
        config,
        predictions_map,
        run_root=run_dir,
        run_id=f"{run_dir.name}_calibration",
        device=device,
        preflight=preflight,
        environment=environment,
    )
    phase_log.append(
        {
            "phase": "calibration",
            "started_utc": calibration_output["manifest"]["start_utc"],
            "ended_utc": calibration_output["manifest"]["end_utc"],
            "elapsed_seconds": calibration_output["phase_elapsed_seconds"],
        }
    )
    raw_calibration = calibration_output["raw_observations"]
    stability = cal.assess_calibration_stability(
        calibration_output["summary_comparisons"]
    )
    results.write_json(run_dir / "stability.json", stability)
    if stability["material_defect"]:
        study_metadata = {
            "run_id": run_dir.name,
            "created_utc": created_utc,
            "status": "stability_stop",
            "reason": "material calibration measurement instability; stopped before fitting/evaluation",
            "stability": stability,
            "phase_log": phase_log,
            "preflight": preflight,
            "environment": environment,
            "function_duration_seconds": time.perf_counter() - started,
            "cuda_memory": benchmark.cuda_memory_stats(torch_module),
        }
        results.write_json(run_dir / "study_metadata.json", study_metadata)
        return {
            "status": "stability_stop",
            "run_id": run_dir.name,
            "remote_run_dir": str(run_dir),
            "stability": stability,
            "study_metadata": study_metadata,
            "phase_log": phase_log,
            "function_duration_seconds": time.perf_counter() - started,
        }

    # 2) Fit on calibration-only dense/isolated first/isolated second observations.
    fit = cal.fit_calibration_modes(raw_calibration)
    fit_payload = {
        "generated_utc": _utc_now_iso(),
        "fit_scope": "calibration-only dense, isolated first and isolated second path medians",
        "complete_factored_timings_used_for_fit": False,
        "fits": fit["fits"],
        "parameterization": fit["parameterization"],
        "fit_constraints": fit["fit_constraints"],
        "observations": [asdict(obs) for obs in fit["observations"]],
    }
    results.write_json(run_dir / "fitted_parameters.json", fit_payload)
    phase_log.append(
        {
            "phase": "fit",
            "completed_utc": fit_payload["generated_utc"],
        }
    )

    # 3) Generate and save ALL evaluation predictions BEFORE evaluation timing.
    predictions = cal.generate_predictions(fit["fits"])
    predictions_path = run_dir / "predictions.json"
    results.write_json(predictions_path, predictions)
    prediction_rows = cal.flatten_prediction_rows(predictions)
    _write_csv_rows(run_dir / "predictions.csv", prediction_rows)
    predictions_sha256 = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    prediction_timestamp = _utc_now_iso()
    results.write_json(
        run_dir / "prediction_manifest.json",
        {
            "predictions_generated_utc": predictions["generated_utc"],
            "predictions_saved_utc": prediction_timestamp,
            "predictions_sha256": predictions_sha256,
            "n_prediction_rows": len(predictions["entries"]),
            "phases": list(cal.PHASES),
            "generated_before_evaluation_timing": True,
            "evaluation_timing_started_utc": None,
        },
    )
    phase_log.append(
        {
            "phase": "generate_and_save_predictions",
            "completed_utc": prediction_timestamp,
            "predictions_sha256": predictions_sha256,
            "n_prediction_rows": len(predictions["entries"]),
        }
    )
    if not predictions_path.is_file():
        raise RuntimeError("evaluation predictions were not saved before timing")
    torch_module.cuda.synchronize()

    # 4) Evaluation phases: primary held-out, diagnostic held-out, development last.
    eval_started_utc = _utc_now_iso()
    phase_outputs: dict[str, dict[str, object]] = {}
    paired_savings: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    for phase in cal.EVALUATION_PHASES:
        phase_start = _utc_now_iso()
        output = execute_phase(
            torch_module,
            phase,
            config,
            predictions_map,
            run_root=run_dir,
            run_id=f"{run_dir.name}_{phase}",
            device=device,
            preflight=preflight,
            environment=environment,
        )
        phase_outputs[phase] = output
        paired_savings[phase] = cal.pair_savings_from_raw(output["raw_observations"])
        phase_log.append(
            {
                "phase": phase,
                "started_utc": phase_start,
                "ended_utc": output["manifest"]["end_utc"],
                "elapsed_seconds": output["phase_elapsed_seconds"],
            }
        )
        # Drop raw rows after summaries/savings are computed to bound live memory.
        output.pop("raw_observations", None)

    # 5) Score using the predictions file saved before evaluation timing.
    saved_predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    if hashlib.sha256(predictions_path.read_bytes()).hexdigest() != predictions_sha256:
        raise RuntimeError("saved predictions changed after evaluation timing")
    primary_scores = cal.score_heldout_phase(
        "primary_heldout",
        saved_predictions["entries"],
        phase_outputs["primary_heldout"]["summary_comparisons"],
        paired_savings=paired_savings["primary_heldout"],
    )
    diagnostic_scores = cal.score_heldout_phase(
        "diagnostic_heldout",
        saved_predictions["entries"],
        phase_outputs["diagnostic_heldout"]["summary_comparisons"],
        paired_savings=paired_savings["diagnostic_heldout"],
    )
    development_summary = cal.summarize_development_phase(
        saved_predictions["entries"],
        phase_outputs["development"]["summary_comparisons"],
        paired_savings=paired_savings["development"],
    )
    score_rows = primary_scores.pop("score_rows") + diagnostic_scores.pop("score_rows")
    scores = {
        "generated_utc": _utc_now_iso(),
        "predictions_sha256": predictions_sha256,
        "primary_heldout": primary_scores,
        "diagnostic_heldout": diagnostic_scores,
        "development": development_summary,
        "units": {
            "latency": "microseconds per operator execution",
            "speedup": "dense latency / factored latency (dimensionless)",
            "ape": "absolute percentage error against measured value (%)",
        },
        "notes": [
            "Primary held-out and diagnostic held-out scores are separate.",
            "Development shapes are measured for coverage/drift checks and are not scored in held-out metrics.",
            "Direction positive means speedup > 1; confusion tables use predicted gain vs actual gain.",
            "Five blocks from one device do not establish independent run-to-run uncertainty.",
        ],
    }
    results.write_json(run_dir / "scores.json", scores)
    _write_csv_rows(run_dir / "score_rows.csv", score_rows)
    results.write_json(
        run_dir / "development_rows.json",
        {
            "scored": False,
            "rows_by_mode": {
                mode: development_summary["modes"][mode]["rows"]
                for mode in cal.MODES
            },
        },
    )
    phase_log.append(
        {
            "phase": "score",
            "started_utc": eval_started_utc,
            "completed_utc": _utc_now_iso(),
            "evaluation_prediction_sha256_unchanged": True,
        }
    )
    cuda_memory = benchmark.cuda_memory_stats(torch_module)
    study_metadata = {
        "run_id": run_dir.name,
        "created_utc": created_utc,
        "status": "completed",
        "command": "uv run --extra pilot modal run experiments/modal_a10_calibration.py",
        "preflight": preflight,
        "environment": environment,
        "config": {
            "blocks": config.blocks,
            "groups_per_block": config.groups_per_block,
            "repetitions": config.repetitions,
            "warmup_executions": config.warmup_executions,
            "pool_size": config.pool_size,
            "seed": config.seed,
            "memory_budget_bytes": config.memory_budget_bytes,
        },
        "split": cal.split_summary(),
        "stability": stability,
        "fit_summary": {
            mode: {
                "params": fit["fits"][mode]["params"],
                "convergence": fit["fits"][mode]["convergence"],
                "boundary_parameters": fit["fits"][mode]["boundary_parameters"],
                "identifiability": fit["fits"][mode]["identifiability"],
                "regime_coverage": fit["fits"][mode]["regime_coverage"],
                "counts_by_path": fit["fits"][mode]["counts_by_path"],
            }
            for mode in cal.MODES
        },
        "predictions": {
            "file": "predictions.json",
            "rows_file": "predictions.csv",
            "sha256": predictions_sha256,
            "n_rows": len(saved_predictions["entries"]),
            "generated_utc": saved_predictions["generated_utc"],
            "generated_before_evaluation_timing": True,
        },
        "phase_log": phase_log,
        "evaluation_started_utc": eval_started_utc,
        "phase_elapsed_seconds": {
            phase: phase_outputs[phase]["phase_elapsed_seconds"]
            for phase in cal.EVALUATION_PHASES
        },
        "cuda_memory": cuda_memory,
        "function_duration_seconds": time.perf_counter() - started,
        "profiling_enabled": False,
        "wall_timing_enabled": False,
    }
    results.write_json(run_dir / "study_metadata.json", study_metadata)
    return {
        "status": "completed",
        "run_id": run_dir.name,
        "remote_run_dir": str(run_dir),
        "preflight": preflight,
        "environment": environment,
        "stability": stability,
        "fitted_parameters": fit["fits"],
        "fit_payload": fit_payload,
        "predictions": saved_predictions,
        "prediction_manifest": {
            "predictions_saved_utc": prediction_timestamp,
            "predictions_sha256": predictions_sha256,
            "generated_before_evaluation_timing": True,
        },
        "scores": scores,
        "phase_manifests": {
            phase: {
                "start_utc": output["manifest"]["start_utc"],
                "end_utc": output["manifest"]["end_utc"],
                "elapsed_seconds": output["phase_elapsed_seconds"],
                "counts": output["counts"],
                "validation": output["validation"],
                "context_count": output["manifest"]["context_count"],
                "block_order_recorded_per_context": True,
            }
            for phase, output in {
                "calibration": {
                    "manifest": calibration_output["manifest"],
                    "phase_elapsed_seconds": calibration_output["phase_elapsed_seconds"],
                    "counts": calibration_output["counts"],
                    "validation": calibration_output["validation"],
                },
                **phase_outputs,
            }.items()
        },
        "study_metadata": study_metadata,
        "function_duration_seconds": time.perf_counter() - started,
        "score_rows_count": len(score_rows),
    }
