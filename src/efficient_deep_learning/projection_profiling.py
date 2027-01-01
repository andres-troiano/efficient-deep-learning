"""Focused torch.profiler trace planning, capture and Chrome-trace analysis.

PyTorch is imported lazily only by :func:`capture_profile_context`. Ordinary
benchmark timing (:mod:`projection_benchmark`) is not instrumented by this
module. The primary profiling targets are M=128, r=512 in repeated and rotating
modes, with M=128, r=1024 repeated as a same-workload control; diagnostic and
held-out shapes are excluded.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .benchmark_results import (
    assemble_run_metadata,
    build_raw_rows,
    create_run_directory,
    default_analytical_dir,
    load_analytical_predictions,
    summarize_raw_rows,
    validate_raw_rows,
    write_json,
    write_run_outputs,
)
from .synthetic_projection import (
    BenchmarkConfig,
    ComparisonSpec,
    PATHS,
    REUSE_MODES as PLAN_REUSE_MODES,
    case_id,
    case_slot_sequences,
    derive_counts,
    estimate_comparison_memory,
)

PROFILE_REPETITIONS = 16
PROFILE_WARMUP_EXECUTIONS = 20
PROFILE_POOL_SIZE = 8
PROFILE_BLOCKS = 1
PROFILE_GROUPS_PER_BLOCK = 1
PROFILE_MEMORY_BUDGET_BYTES = 2 * 1024**3

PROFILE_CONTEXTS: tuple[tuple[str, ComparisonSpec, str], ...] = (
    ("M128_r512_repeated_weights", ComparisonSpec(128, 512), "repeated_weights"),
    ("M128_r512_rotating_weights", ComparisonSpec(128, 512), "rotating_weights"),
    ("M128_r1024_repeated_weights", ComparisonSpec(128, 1024), "repeated_weights"),
)
UNPROFILED_TARGET = ComparisonSpec(128, 512)
UNPROFILED_CONTROL = ComparisonSpec(128, 1024)
TRACE_LABEL_PREFIX = "profile::"


def build_profile_config() -> BenchmarkConfig:
    """Bounded single-group capture config: 16 repetitions covers two pool-8 cycles."""
    return BenchmarkConfig(
        blocks=PROFILE_BLOCKS,
        groups_per_block=PROFILE_GROUPS_PER_BLOCK,
        repetitions=PROFILE_REPETITIONS,
        warmup_executions=PROFILE_WARMUP_EXECUTIONS,
        pool_size=PROFILE_POOL_SIZE,
        seed=0,
        memory_budget_bytes=PROFILE_MEMORY_BUDGET_BYTES,
    )


def build_profile_plan() -> dict[str, object]:
    """Pure-Python plan for profiling, unprofiled checks and dry run."""
    config = build_profile_config()
    contexts: list[dict[str, object]] = []
    total_trace_ops = 0
    total_trace_mm = 0
    peak_estimate = None
    for label, specification, mode in PROFILE_CONTEXTS:
        estimate = estimate_comparison_memory(
            specification, mode, pool_size=config.pool_size
        )
        if peak_estimate is None or estimate.total_bytes > peak_estimate.total_bytes:
            peak_estimate = estimate
        path_rows = []
        for path in PATHS:
            matrix_multiplications = 2 if path == "factored" else 1
            path_rows.append(
                {
                    "path": path,
                    "label": f"{TRACE_LABEL_PREFIX}{label}::{path}",
                    "repetitions": config.repetitions,
                    "matrix_multiplications_per_execution": matrix_multiplications,
                    "operator_executions": config.repetitions,
                    "matrix_multiplications": config.repetitions * matrix_multiplications,
                }
            )
            total_trace_ops += config.repetitions
            total_trace_mm += config.repetitions * matrix_multiplications
        slots = case_slot_sequences(
            mode, 1, repetitions=config.repetitions, pool_size=config.pool_size
        )[0]
        contexts.append(
            {
                "label": label,
                "comparison_id": specification.comparison_id,
                "workload_rows": specification.workload_rows,
                "rank": specification.rank,
                "reuse_mode": mode,
                "paths": path_rows,
                "warmup_executions_per_path": config.warmup_executions,
                "warmup_operator_executions": len(PATHS) * config.warmup_executions,
                "trace_file": f"traces/trace_{label}.json",
                "memory_estimate": estimate.as_dict(),
                "pool_slot_cycle_preview": list(slots),
                "slot_cycle_cycles": config.repetitions / config.pool_size,
            }
        )
    unprofiled_config = BenchmarkConfig()
    unprofiled_target_counts = derive_counts(
        [UNPROFILED_TARGET], unprofiled_config, PLAN_REUSE_MODES
    ).as_dict()
    unprofiled_control_counts = derive_counts(
        [UNPROFILED_CONTROL], unprofiled_config, ("repeated_weights",)
    ).as_dict()
    diagnostic_pairs = {(224, 512), (224, 1600), (256, 512), (256, 1600)}
    profile_pairs = {(s.workload_rows, s.rank) for _, s, _ in PROFILE_CONTEXTS}
    return {
        "plan_kind": "profiling_dry_run",
        "primary_target": {
            "workload_rows": 128,
            "in_features": 2048,
            "out_features": 8192,
            "rank": 512,
            "precision": "bfloat16",
            "reuse_modes": ["repeated_weights", "rotating_weights"],
        },
        "control_target": {
            "workload_rows": 128,
            "rank": 1024,
            "reuse_mode": "repeated_weights",
            "comparison_id": "M128_r1024",
        },
        "profiled_contexts": contexts,
        "trace_capture": {
            "profiler": "torch.profiler",
            "activities": ["CPU", "CUDA"],
            "repr": "labeled ranges around four short path groups per context",
            "blocks": config.blocks,
            "groups_per_block": config.groups_per_block,
            "repetitions_per_group": config.repetitions,
            "warmup_executions_per_path_before_profiling": config.warmup_executions,
            "synchronization": "before/after capture and at labeled group boundaries; never between the two products of a complete factored repetition",
            "allocations_inside_profiler_range": False,
            "trace_files": [ctx["trace_file"] for ctx in contexts],
        },
        "profile_counts": {
            "contexts": len(contexts),
            "paths_per_context": len(PATHS),
            "labeled_capture_groups": len(contexts) * len(PATHS),
            "operator_executions": total_trace_ops,
            "matrix_multiplications": total_trace_mm,
            "warmup_operator_executions": len(contexts) * len(PATHS) * config.warmup_executions,
        },
        "unprofiled_target": {
            "comparison_ids": [UNPROFILED_TARGET.comparison_id],
            "reuse_modes": list(PLAN_REUSE_MODES),
            "config": {
                "blocks": unprofiled_config.blocks,
                "groups_per_block": unprofiled_config.groups_per_block,
                "repetitions": unprofiled_config.repetitions,
                "warmup_executions": unprofiled_config.warmup_executions,
                "pool_size": unprofiled_config.pool_size,
                "seed": unprofiled_config.seed,
            },
            "counts": unprofiled_target_counts,
            "timing_method": "cuda_event",
        },
        "unprofiled_control": {
            "comparison_ids": [UNPROFILED_CONTROL.comparison_id],
            "reuse_modes": ["repeated_weights"],
            "config": {
                "blocks": unprofiled_config.blocks,
                "groups_per_block": unprofiled_config.groups_per_block,
                "repetitions": unprofiled_config.repetitions,
                "warmup_executions": unprofiled_config.warmup_executions,
                "pool_size": unprofiled_config.pool_size,
                "seed": unprofiled_config.seed,
            },
            "counts": unprofiled_control_counts,
            "timing_method": "cuda_event",
        },
        "memory_estimate_peak": peak_estimate.as_dict(),
        "memory_budget_bytes": config.memory_budget_bytes,
        "diagnostics_excluded": True,
        "held_out_shapes_excluded": True,
        "diagnostic_pairs_excluded": sorted(diagnostic_pairs),
        "profile_pairs": sorted(profile_pairs),
        "notes": [
            "Profiled trace durations are perturbed illustrations, not performance evidence.",
            "All performance evidence comes from the separate unprofiled CUDA-event pass.",
            "Only M=128, r=512 both modes and M=128, r=1024 repeated control are profiled.",
        ],
    }


def write_profile_dry_run(output_root: Path | str) -> tuple[Path, dict[str, object]]:
    """Write the profiling dry-run plan to a new unique ignored directory."""
    payload = build_profile_plan()
    run_dir = create_run_directory(Path(output_root), "profiling_dry_run")
    payload = {"run_id": run_dir.name, **payload}
    write_json(run_dir / "dry_run.json", payload)
    return run_dir, payload


def _freeze_sample(value: object) -> str:
    if isinstance(value, (list, tuple)):
        return "x".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _summarize_kernel_events(kernel_events: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for event in kernel_events:
        grouped.setdefault(str(event.get("name", "")), []).append(event)
    rows: list[dict[str, object]] = []
    for name, events in grouped.items():
        durations = [float(event.get("dur", 0.0)) for event in events]

        def sample(key: str) -> list[str]:
            values = set()
            for event in events:
                args = event.get("args") or {}
                if isinstance(args, Mapping) and key in args:
                    values.add(_freeze_sample(args[key]))
            return sorted(values)[:12]

        correlations = []
        for event in events:
            args = event.get("args") or {}
            if isinstance(args, Mapping) and "correlation" in args:
                correlations.append(args["correlation"])
        sorted_durations = sorted(durations)
        count = len(sorted_durations)
        median_duration = (
            sorted_durations[count // 2]
            if count % 2 == 1
            else 0.5
            * (sorted_durations[count // 2 - 1] + sorted_durations[count // 2])
        )
        rows.append(
            {
                "name": name,
                "count": count,
                "total_duration_us": sum(durations),
                "median_duration_us": median_duration,
                "min_duration_us": min(durations) if durations else 0.0,
                "max_duration_us": max(durations) if durations else 0.0,
                "grid_samples": sample("grid"),
                "block_samples": sample("block"),
                "register_per_thread_samples": sample("registers per thread"),
                "shared_memory_samples": sample("shared memory"),
                "stream_samples": sample("stream"),
                "correlation_ids_present": len(correlations),
            }
        )
    rows.sort(key=lambda row: (-float(row["total_duration_us"]), str(row["name"])))
    return rows


def analyze_chrome_trace(source: Path | str | Mapping[str, object]) -> dict[str, object]:
    """Parse a torch.profiler Chrome trace and validate real GPU kernel attribution.

    Reports kernel event counts/durations/names (with grid/block samples when
    present), CPU annotations, GPU copy/memset events, correlation coverage and
    temporal containment of kernels in synchronized labeled ranges. It does not
    infer DRAM traffic, occupancy, cache hits or Tensor Core utilization.
    """
    if isinstance(source, Mapping):
        trace = dict(source)
        source_label = "<in-memory>"
    else:
        path = Path(source)
        source_label = str(path)
        trace = json.loads(path.read_text(encoding="utf-8"))
    events = trace.get("traceEvents")
    if not isinstance(events, list):
        raise ValueError("Chrome trace has no traceEvents list")
    categories = Counter(str(event.get("cat", "")) for event in events)
    kernel_events = [
        event
        for event in events
        if str(event.get("cat", "")) == "kernel" and event.get("ph") == "X"
    ]
    gpu_copy_events = [
        event for event in events if str(event.get("cat", "")) == "gpu_memcpy"
    ]
    gpu_memset_events = [
        event for event in events if str(event.get("cat", "")) == "gpu_memset"
    ]
    runtime_events = [
        event
        for event in events
        if str(event.get("cat", "")) in ("cuda_runtime", "cuda_driver")
    ]
    cpu_ops = [event for event in events if str(event.get("cat", "")) == "cpu_op"]
    annotations = [
        event
        for event in events
        if str(event.get("cat", "")) == "user_annotation"
        and str(event.get("name", "")).startswith(TRACE_LABEL_PREFIX)
    ]

    kernel_summary = _summarize_kernel_events(kernel_events)
    kernel_correlations: set[object] = set()
    for event in kernel_events:
        args = event.get("args") or {}
        if isinstance(args, Mapping) and "correlation" in args:
            kernel_correlations.add(args["correlation"])
    runtime_correlations: set[object] = set()
    runtime_names: Counter[str] = Counter()
    for event in runtime_events:
        args = event.get("args") or {}
        runtime_names[str(event.get("name", ""))] += 1
        if isinstance(args, Mapping) and "correlation" in args:
            runtime_correlations.add(args["correlation"])
    matched_correlations = kernel_correlations & runtime_correlations
    annotation_summaries: list[dict[str, object]] = []
    for annotation in annotations:
        start = float(annotation.get("ts", 0.0))
        duration = float(annotation.get("dur", 0.0))
        end = start + duration
        inside_kernels = [
            event
            for event in kernel_events
            if start - 1e-6 <= float(event.get("ts", 0.0)) <= end + 1e-6
        ]
        inside_names = Counter(str(event.get("name", "")) for event in inside_kernels)
        inside_correlations = set()
        for event in inside_kernels:
            args = event.get("args") or {}
            if isinstance(args, Mapping) and "correlation" in args:
                inside_correlations.add(args["correlation"])
        inside_cpu_ops = [
            event
            for event in cpu_ops
            if start - 1e-6 <= float(event.get("ts", 0.0)) <= end + 1e-6
        ]
        annotation_summaries.append(
            {
                "name": str(annotation.get("name", "")),
                "ts_us": start,
                "dur_us": duration,
                "kernel_event_count": len(inside_kernels),
                "kernel_total_duration_us": sum(
                    float(event.get("dur", 0.0)) for event in inside_kernels
                ),
                "kernel_names": dict(sorted(inside_names.items())),
                "cpu_op_count_inside": len(inside_cpu_ops),
                "kernel_correlations_inside": len(inside_correlations),
                "matched_runtime_correlations_inside": len(
                    inside_correlations & runtime_correlations
                ),
            }
        )

    kernel_durations = [float(event.get("dur", 0.0)) for event in kernel_events]
    all_kernels_positive = bool(kernel_events) and all(
        math.isfinite(value) and value > 0.0 for value in kernel_durations
    )
    annotations_with_kernels = sum(
        1 for item in annotation_summaries if int(item["kernel_event_count"]) > 0
    )
    correlation_coverage = (
        len(kernel_correlations) / len(kernel_events) if kernel_events else 0.0
    )
    matched_coverage = (
        len(matched_correlations) / len(kernel_correlations)
        if kernel_correlations
        else 0.0
    )
    has_kernel_events = bool(kernel_events)
    has_annotations = bool(annotation_summaries)
    all_annotations_contain_kernels = has_annotations and (
        annotations_with_kernels == len(annotation_summaries)
    )
    attribution_reliable = (
        has_kernel_events
        and all_kernels_positive
        and all_annotations_contain_kernels
        and len(matched_correlations) > 0
    )
    warnings: list[str] = []
    if not has_kernel_events:
        warnings.append("no GPU kernel events found in trace")
    if has_kernel_events and not all_kernels_positive:
        warnings.append("some GPU kernel events lack finite positive durations")
    if not has_annotations:
        warnings.append("no labeled user_annotation ranges found")
    if has_annotations and not all_annotations_contain_kernels:
        warnings.append("some labeled ranges contain no temporally contained GPU kernels")
    if has_kernel_events and len(matched_correlations) == 0:
        warnings.append("no kernel correlation IDs matched CUDA runtime events")
    if 0.0 < matched_coverage < 1.0:
        warnings.append(
            f"only {matched_coverage:.3f} of kernel correlation IDs matched runtime events"
        )
    return {
        "trace_source": source_label,
        "categories": dict(sorted(categories.items())),
        "trace_event_count": len(events),
        "kernel_event_count": len(kernel_events),
        "gpu_memcpy_event_count": len(gpu_copy_events),
        "gpu_memset_event_count": len(gpu_memset_events),
        "cpu_op_event_count": len(cpu_ops),
        "cuda_runtime_event_count": len(runtime_events),
        "kernel_names_distinct": len(kernel_summary),
        "kernel_summary_by_name": kernel_summary,
        "annotations": annotation_summaries,
        "runtime_event_names": dict(sorted(runtime_names.items())),
        "correlation": {
            "kernel_events_with_correlation": sum(
                1
                for event in kernel_events
                if isinstance(event.get("args"), Mapping)
                and "correlation" in event["args"]  # type: ignore[operator]
            ),
            "runtime_events_with_correlation": len(runtime_correlations),
            "unique_kernel_correlations": len(kernel_correlations),
            "unique_runtime_correlations": len(runtime_correlations),
            "matched_kernel_correlations": len(matched_correlations),
            "kernel_correlation_coverage": correlation_coverage,
            "matched_runtime_coverage": matched_coverage,
        },
        "capability_diagnostics": {
            "trace_parsed": True,
            "has_gpu_kernel_events": has_kernel_events,
            "all_kernel_durations_finite_positive": all_kernels_positive,
            "has_labeled_annotations": has_annotations,
            "annotations_with_kernels": annotations_with_kernels,
            "all_annotations_contain_kernels": all_annotations_contain_kernels,
            "has_gpu_correlation_links": len(matched_correlations) > 0,
            "attribution_reliable": attribution_reliable,
            "warnings": warnings,
            "counters_note": (
                "Counters for DRAM traffic, occupancy, cache hits and Tensor Core "
                "utilization are not collected by torch.profiler."
            ),
        },
    }


def capture_profile_context(
    torch_module: Any,
    prepared: Any,
    profile_config: BenchmarkConfig,
    trace_path: Path,
    context_label: str,
) -> dict[str, object]:
    """Warm each path, then capture one bounded torch.profiler CPU+CUDA trace.

    Labeled ``record_function`` ranges wrap short groups of actual prepared
    operators. No markers, synchronization or allocations occur between the two
    products of a complete factored repetition; synchronization happens only at
    group boundaries and around the profiler region. Profiling failures return
    capability diagnostics without aborting the caller.
    """
    if not str(prepared.device).startswith("cuda"):
        raise ValueError("profiling capture requires a prepared CUDA comparison")
    if profile_config.blocks * profile_config.groups_per_block != 1:
        raise ValueError("profiling capture expects exactly one prepared group per path")
    trace_path = Path(trace_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "context_label": context_label,
        "comparison_id": prepared.comparison.comparison_id,
        "reuse_mode": prepared.reuse_mode,
        "device": prepared.device,
        "precision": prepared.precision,
        "repetitions_per_group": profile_config.repetitions,
        "warmup_executions_per_path": profile_config.warmup_executions,
        "trace_file": str(trace_path),
        "capture_order": list(PATHS),
        "profiler": "torch.profiler",
        "activities": ["CPU", "CUDA"],
        "capability_diagnostics": {
            "capture_attempted": True,
            "capture_succeeded": False,
            "error": None,
        },
    }
    started = time.perf_counter()
    try:
        import torch.profiler as torch_profiler  # type: ignore[import-not-found]

        with torch_module.inference_mode():
            # Warm every path before entering the profiled region.
            for path in PATHS:
                case = prepared.cases[
                    case_id(prepared.comparison.comparison_id, prepared.reuse_mode, path)
                ]
                for _ in range(profile_config.warmup_executions):
                    case.dispatch(case.warmup_operand)
            torch_module.cuda.synchronize()
            activities = [
                torch_profiler.ProfilerActivity.CPU,
                torch_profiler.ProfilerActivity.CUDA,
            ]
            with torch_profiler.profile(
                activities=activities,
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            ) as profiler:
                for path in PATHS:
                    case = prepared.cases[
                        case_id(
                            prepared.comparison.comparison_id,
                            prepared.reuse_mode,
                            path,
                        )
                    ]
                    group = case.groups[0]
                    label = f"{TRACE_LABEL_PREFIX}{context_label}::{path}"
                    with torch_profiler.record_function(label):
                        for operands in group:
                            case.dispatch(operands)
                        # Synchronize only at the labeled group boundary, after all
                        # repetitions; never between products of a factored repetition.
                        torch_module.cuda.synchronize()
                torch_module.cuda.synchronize()
        export_started = time.perf_counter()
        profiler.export_chrome_trace(str(trace_path))
        export_seconds = time.perf_counter() - export_started
        summary["export_seconds"] = export_seconds
        summary["capture_seconds"] = time.perf_counter() - started
        summary["trace_file_exists"] = trace_path.is_file()
        summary["trace_file_size_bytes"] = trace_path.stat().st_size if trace_path.is_file() else 0
        try:
            key_averages = []
            for row in profiler.key_averages():
                key_averages.append(
                    {
                        "key": str(row.key),
                        "count": int(row.count),
                        "self_cpu_time_total_us": float(getattr(row, "self_cpu_time_total", 0.0)),
                        "self_cuda_time_total_us": float(getattr(row, "self_cuda_time_total", 0.0)),
                        "cpu_time_total_us": float(getattr(row, "cpu_time_total", 0.0)),
                        "cuda_time_total_us": float(getattr(row, "cuda_time_total", 0.0)),
                    }
                )
            key_averages.sort(
                key=lambda row: (
                    -float(row["self_cuda_time_total_us"]),
                    -float(row["self_cpu_time_total_us"]),
                )
            )
            summary["key_averages_top"] = key_averages[:40]
        except Exception as exc:  # pragma: no cover - defensive profiling diagnostic
            summary["key_averages_error"] = f"{type(exc).__name__}: {exc}"
        if trace_path.is_file():
            trace_analysis = analyze_chrome_trace(trace_path)
            summary["trace_analysis"] = trace_analysis
            summary["capability_diagnostics"] = {
                "capture_attempted": True,
                "capture_succeeded": True,
                "error": None,
                **trace_analysis["capability_diagnostics"],
            }
        else:
            summary["capability_diagnostics"] = {
                "capture_attempted": True,
                "capture_succeeded": False,
                "error": "profiler did not create a trace file",
                "trace_parsed": False,
                "attribution_reliable": False,
            }
    except Exception as exc:  # pragma: no cover - hardware/runtime dependent
        summary["capture_seconds"] = time.perf_counter() - started
        summary["trace_file_exists"] = trace_path.is_file()
        summary["trace_file_size_bytes"] = trace_path.stat().st_size if trace_path.is_file() else 0
        summary["capability_diagnostics"] = {
            "capture_attempted": True,
            "capture_succeeded": False,
            "error": f"{type(exc).__name__}: {exc}",
            "trace_parsed": False,
            "attribution_reliable": False,
        }
    return summary


def _utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_subrun(
    directory: Path,
    run_id: str,
    outcome: Mapping[str, object],
    predictions: Mapping[str, Mapping[str, object]],
    *,
    comparisons: Sequence[ComparisonSpec],
    modes: Sequence[str],
    role: str,
    gpu_check: Mapping[str, object],
    created_utc: str,
    config: BenchmarkConfig,
) -> dict[str, object]:
    raw_rows = build_raw_rows(
        outcome["measurements"],  # type: ignore[arg-type]
        predictions,
        run_id=run_id,
        pool_size=config.pool_size,
        seed=config.seed,
    )
    validation = validate_raw_rows(
        raw_rows,
        predictions,
        config=config,
        comparisons=comparisons,
        modes=modes,  # type: ignore[arg-type]
        timing_method="cuda_event",
    )
    case_rows, comparison_rows = summarize_raw_rows(raw_rows, predictions)
    metadata = assemble_run_metadata(
        outcome["run_info"],  # type: ignore[arg-type]
        run_id=run_id,
        created_utc=created_utc,
    )
    metadata["status"] = "completed"
    metadata["role"] = role
    metadata["gpu_check"] = dict(gpu_check)
    metadata["evidence_validation"] = validation
    metadata["include_wall_timing"] = False
    metadata["diagnostics_included"] = False
    paths = write_run_outputs(
        directory, metadata, raw_rows, case_rows, comparison_rows
    )
    return {
        "run_id": run_id,
        "role": role,
        "directory": str(directory),
        "files": {key: str(value) for key, value in paths.items()},
        "metadata": metadata,
        "raw_observations": raw_rows,
        "summary_cases": case_rows,
        "summary_comparisons": comparison_rows,
        "validation": validation,
    }


def run_profiling_session(
    torch_module: Any,
    *,
    run_root: Path | str,
    expected_name_substring: str = "A10",
    expected_capability: str = "8.6",
    predictions_dir: Path | str | None = None,
) -> dict[str, object]:
    """Run unprofiled paired events, then separate bounded profiling captures.

    Device gate, BF16/float64 checks, unprofiled target/control runs and trace
    captures all execute in this one call. All performance evidence comes from
    the unprofiled CUDA-event passes; profiling is separate.
    """
    from . import benchmark_results as results
    from . import projection_benchmark as benchmark

    started = time.perf_counter()
    created_utc = _utc_now_iso()
    device = "cuda"
    benchmark.resolve_device(torch_module, device)
    gpu_check = benchmark.require_expected_cuda_device(
        torch_module,
        device,
        expected_name_substring=expected_name_substring,
        expected_capability=expected_capability,
    )
    predictions = load_analytical_predictions(
        Path(predictions_dir) if predictions_dir is not None else default_analytical_dir(),
        include_diagnostic=False,
    )
    run_dir = create_run_directory(Path(run_root), "m14_profile")
    unprofiled_config = BenchmarkConfig()

    # 1) Unprofiled, warmed paired CUDA-event target (M=128, r=512, both modes).
    target_outcome = benchmark.run_benchmark(
        torch_module,
        [UNPROFILED_TARGET],
        unprofiled_config,
        device=device,
        reuse_modes=tuple(PLAN_REUSE_MODES),  # type: ignore[arg-type]
        precision="bfloat16",
        threads=1,
        include_wall_timing=False,
    )
    unprofiled_target = _write_subrun(
        run_dir / "unprofiled_target",
        f"{run_dir.name}_unprofiled_target",
        target_outcome,
        predictions,
        comparisons=[UNPROFILED_TARGET],
        modes=tuple(PLAN_REUSE_MODES),
        role="unprofiled_target_M128_r512_repeated_and_rotating",
        gpu_check=gpu_check,
        created_utc=created_utc,
        config=unprofiled_config,
    )

    # 2) Optional same-workload control, unprofiled and repeated mode only.
    control_outcome = benchmark.run_benchmark(
        torch_module,
        [UNPROFILED_CONTROL],
        unprofiled_config,
        device=device,
        reuse_modes=("repeated_weights",),
        precision="bfloat16",
        threads=1,
        include_wall_timing=False,
    )
    unprofiled_control = _write_subrun(
        run_dir / "unprofiled_control",
        f"{run_dir.name}_unprofiled_control",
        control_outcome,
        predictions,
        comparisons=[UNPROFILED_CONTROL],
        modes=("repeated_weights",),
        role="unprofiled_control_M128_r1024_repeated",
        gpu_check=gpu_check,
        created_utc=created_utc,
        config=unprofiled_config,
    )

    # 3) Separate profiling captures, one context/trace at a time.
    profile_config = build_profile_config()
    trace_dir = run_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    context_summaries: list[dict[str, object]] = []
    trace_payloads: dict[str, str] = {}
    for label, specification, mode in PROFILE_CONTEXTS:
        prepared = benchmark.prepare_comparison(
            torch_module,
            specification,
            mode,
            profile_config,
            device=device,
            precision="bfloat16",
            enforce_budget=True,
        )
        trace_path = trace_dir / f"trace_{label}.json"
        summary = capture_profile_context(
            torch_module, prepared, profile_config, trace_path, label
        )
        context_summaries.append(summary)
        if trace_path.is_file():
            trace_payloads[trace_path.name] = trace_path.read_text(encoding="utf-8")
        del prepared
    profiling_summary = {
        "run_id": run_dir.name,
        "created_utc": created_utc,
        "status": "completed",
        "primary_target": "M128_r512 repeated_weights and rotating_weights",
        "control_target": "M128_r1024 repeated_weights",
        "profiler": "torch.profiler",
        "activities": ["CPU", "CUDA"],
        "capture_config": {
            "blocks": profile_config.blocks,
            "groups_per_block": profile_config.groups_per_block,
            "repetitions_per_group": profile_config.repetitions,
            "warmup_executions_per_path": profile_config.warmup_executions,
            "pool_size": profile_config.pool_size,
            "selection": "four path groups (dense, factored, first, second) per context; 16 repetitions covers two pool-8 cycles",
        },
        "contexts": context_summaries,
        "all_traces_attribution_reliable": all(
            bool(item.get("capability_diagnostics", {}).get("attribution_reliable"))
            for item in context_summaries
        ),
        "trace_files": sorted(trace_payloads),
        "torch_profiling_note": (
            "Trace durations are profiler-perturbed illustrations and are not used as "
            "performance evidence. DRAM traffic, occupancy, cache hits and Tensor Core "
            "utilization require hardware counters not collected by torch.profiler."
        ),
        "cuda_memory_at_end": benchmark.cuda_memory_stats(torch_module),
        "gpu_check": gpu_check,
    }
    write_json(run_dir / "profiling_summary.json", profiling_summary)
    write_json(
        run_dir / "session_metadata.json",
        {
            "run_id": run_dir.name,
            "created_utc": created_utc,
            "status": "completed",
            "profile_kind": "torch_profiler_cpu_cuda",
            "target": "M128_r512_both_modes",
            "control": "M128_r1024_repeated",
            "diagnostics_included": False,
            "wall_timing": False,
            "profiler": "torch.profiler",
            "gpu_check": gpu_check,
        },
    )
    return {
        "status": "completed",
        "run_id": run_dir.name,
        "remote_run_dir": str(run_dir),
        "gpu_check": gpu_check,
        "unprofiled_target": unprofiled_target,
        "unprofiled_control": unprofiled_control,
        "profiling_summary": profiling_summary,
        "traces": trace_payloads,
        "trace_files": {
            item["context_label"]: item["trace_file"]
            for item in context_summaries
            if "context_label" in item
        },
        "function_duration_seconds": time.perf_counter() - started,
    }
