"""M1.5 calibration, prediction, split and scoring utilities (pure standard library).

Calibration uses only dense, isolated-first and isolated-second path medians on
the calibration workloads. Complete-factored timings, speedups, profiler data,
kernel counts and evaluation outcomes are never used for fitting. Evaluation
predictions are generated from fitted parameters before evaluation timing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .benchmark_results import (
    analytical_link,
    create_run_directory,
    load_analytical_predictions,
    median,
    percentile,
    write_json,
)
from .projections import (
    arithmetic_break_even_rank,
    compare_projection,
    dense_projection_counts,
    factored_projection_counts,
    logical_traffic_break_even_rank,
    logical_traffic_workload_crossover,
    weight_break_even_rank,
)
from .roofline import (
    NOMINAL_A10_BF16,
    model_projection_timing,
    overhead_margin_s,
    predict_speedups,
)
from .synthetic_projection import (
    BenchmarkConfig,
    ComparisonSpec,
    PATHS,
    build_comparison_schedule,
    build_comparisons,
    comparison_id,
    configuration_id,
    case_id,
    derive_counts,
    peak_memory_estimate,
    schedule_digest,
)

IN_FEATURES = 2048
OUT_FEATURES = 8192
BYTES_PER_ELEMENT = 2
REUSE_MODES = ("repeated_weights", "rotating_weights")
STANDARD_RANKS = (512, 768, 1024, 1280, 1536)

CALIBRATION_WORKLOADS = (4, 32, 64, 192, 320, 384, 768, 1536)
PRIMARY_HELDOUT_WORKLOADS = (8, 512, 2048)
DIAGNOSTIC_HELDOUT_WORKLOADS = (224, 256)
DIAGNOSTIC_HELDOUT_RANKS = (512, 1600)
DEVELOPMENT_WORKLOADS = (1, 128, 1024)

PHASES = ("calibration", "primary_heldout", "diagnostic_heldout", "development")
EVALUATION_PHASES = ("primary_heldout", "diagnostic_heldout", "development")
MODES = REUSE_MODES

FIT_BOUNDS = {
    "tau_us": (0.0, 1000.0),
    "peak_tflops": (1.0, 250.0),
    "bandwidth_gbs": (6.0, 1200.0),
}
FIT_PARAMETER_NAMES = ("tau_us", "peak_tflops", "bandwidth_gbs")
WEAK_CONDITION_THRESHOLD = 1e4
BOUNDARY_NORMALIZED_TOLERANCE = 1e-7
STABILITY_BLOCK_RANGE_THRESHOLD_PCT = 5.0
MATERIAL_DEFECT_FRACTION = 0.25
MATERIAL_DEFECT_MAX_RANGE_PCT = 30.0


# ---------------------------------------------------------------------------
# Split and plans
# ---------------------------------------------------------------------------


def calibration_comparisons() -> tuple[ComparisonSpec, ...]:
    return build_comparisons(CALIBRATION_WORKLOADS, STANDARD_RANKS)


def primary_heldout_comparisons() -> tuple[ComparisonSpec, ...]:
    return build_comparisons(PRIMARY_HELDOUT_WORKLOADS, STANDARD_RANKS)


def diagnostic_heldout_comparisons() -> tuple[ComparisonSpec, ...]:
    return build_comparisons(
        DIAGNOSTIC_HELDOUT_WORKLOADS, DIAGNOSTIC_HELDOUT_RANKS
    )


def development_comparisons() -> tuple[ComparisonSpec, ...]:
    return build_comparisons(DEVELOPMENT_WORKLOADS, STANDARD_RANKS)


def phase_comparisons(phase: str) -> tuple[ComparisonSpec, ...]:
    if phase == "calibration":
        return calibration_comparisons()
    if phase == "primary_heldout":
        return primary_heldout_comparisons()
    if phase == "diagnostic_heldout":
        return diagnostic_heldout_comparisons()
    if phase == "development":
        return development_comparisons()
    raise ValueError(f"unknown phase {phase!r}")


def phase_paths(phase: str) -> tuple[str, ...]:
    if phase == "calibration":
        return PATHS
    if phase in ("primary_heldout", "diagnostic_heldout", "development"):
        return ("dense", "factored")
    raise ValueError(f"unknown phase {phase!r}")


def _pair_set(comparisons: Iterable[ComparisonSpec]) -> set[tuple[int, int]]:
    return {(comparison.workload_rows, comparison.rank) for comparison in comparisons}


def split_summary() -> dict[str, object]:
    """Return split memberships and assert pairwise disjointness."""
    phases = {phase: phase_comparisons(phase) for phase in PHASES}
    pairs = {phase: _pair_set(comparisons) for phase, comparisons in phases.items()}
    names = list(PHASES)
    overlaps: dict[str, list[tuple[int, int]]] = {}
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            common = sorted(pairs[first] & pairs[second])
            if common:
                overlaps[f"{first}&{second}"] = common
    if overlaps:
        raise AssertionError(f"study splits overlap: {overlaps}")
    diagnostic_r1600 = sorted(
        pair for pair in pairs["diagnostic_heldout"] if pair[1] == 1600
    )
    return {
        "workloads": {
            "calibration": list(CALIBRATION_WORKLOADS),
            "primary_heldout": list(PRIMARY_HELDOUT_WORKLOADS),
            "diagnostic_heldout": list(DIAGNOSTIC_HELDOUT_WORKLOADS),
            "development": list(DEVELOPMENT_WORKLOADS),
        },
        "ranks": {
            "calibration": list(STANDARD_RANKS),
            "primary_heldout": list(STANDARD_RANKS),
            "diagnostic_heldout": list(DIAGNOSTIC_HELDOUT_RANKS),
            "development": list(STANDARD_RANKS),
        },
        "comparisons_by_phase": {
            phase: [comparison.comparison_id for comparison in comparisons]
            for phase, comparisons in phases.items()
        },
        "comparison_counts": {phase: len(comparisons) for phase, comparisons in phases.items()},
        "context_counts_both_modes": {
            phase: len(comparisons) * len(MODES) for phase, comparisons in phases.items()
        },
        "paths_by_phase": {phase: list(phase_paths(phase)) for phase in PHASES},
        "diagnostic_r1600_pairs": [list(pair) for pair in diagnostic_r1600],
        "disjoint": True,
        "overlaps": overlaps,
    }


def _stable_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def phase_context_order(
    phase: str,
    config: BenchmarkConfig,
    modes: Sequence[str] = MODES,
) -> list[dict[str, object]]:
    """Reproducibly shuffle (mode, comparison) contexts for one phase."""
    contexts = [
        {"reuse_mode": mode, "comparison": comparison}
        for mode in modes
        for comparison in phase_comparisons(phase)
    ]
    rng = random.Random(_stable_seed(config.seed, f"{phase}:context_order"))
    rng.shuffle(contexts)
    ordered: list[dict[str, object]] = []
    for index, context in enumerate(contexts):
        comparison = context["comparison"]
        assert isinstance(comparison, ComparisonSpec)
        ordered.append(
            {
                "context_order_index": index,
                "comparison_id": comparison.comparison_id,
                "workload_rows": comparison.workload_rows,
                "rank": comparison.rank,
                "reuse_mode": context["reuse_mode"],
                "comparison": comparison,
            }
        )
    return ordered


def build_randomized_context_schedule(
    comparison: ComparisonSpec,
    mode: str,
    config: BenchmarkConfig,
    phase: str,
    paths: Sequence[str] | None = None,
) -> dict[str, object]:
    """Build a schedule with deterministic pair order and shuffled block rounds.

    Blocks are permuted reproducibly and ``case_group_index`` is reassigned in
    actual execution order so per-case rotation advances across executed groups.
    Dense/factored pairs stay adjacent within each block.
    """
    selected_paths = tuple(paths) if paths is not None else phase_paths(phase)
    schedule_seed = _stable_seed(
        config.seed, f"{phase}:{mode}:{comparison.comparison_id}:schedule"
    )
    block_order_seed = _stable_seed(
        config.seed, f"{phase}:{mode}:{comparison.comparison_id}:block_order"
    )
    schedule_config = replace(config, seed=schedule_seed)
    entries = list(
        build_comparison_schedule(
            comparison, mode, schedule_config, paths=selected_paths  # type: ignore[arg-type]
        )
    )
    blocks = sorted({entry.block for entry in entries})
    rng = random.Random(block_order_seed)
    block_order = list(blocks)
    rng.shuffle(block_order)
    by_block: dict[int, list] = defaultdict(list)
    for entry in entries:
        by_block[entry.block].append(entry)
    group_counters: dict[str, int] = defaultdict(int)
    flattened = []
    for block in block_order:
        for entry in by_block[block]:
            new_index = group_counters[entry.case_id]
            group_counters[entry.case_id] += 1
            flattened.append(replace(entry, case_group_index=new_index))
    expected_groups_per_case = config.blocks * config.groups_per_block
    if any(count != expected_groups_per_case for count in group_counters.values()):
        raise AssertionError("reordered schedule did not preserve per-case group counts")
    return {
        "entries": tuple(flattened),
        "block_order": block_order,
        "block_order_seed": block_order_seed,
        "schedule_seed": schedule_seed,
        "phase": phase,
        "comparison_id": comparison.comparison_id,
        "reuse_mode": mode,
        "paths": list(selected_paths),
        "schedule_sha256": schedule_digest(flattened),
    }


def scan_prior_timing_overlap(
    artifacts_root: Path | str | None,
    planned_pairs: Iterable[tuple[int, int]] | None = None,
) -> dict[str, object]:
    """Scan saved raw observations for prior timings on planned held-out pairs."""
    planned = set(planned_pairs) if planned_pairs is not None else (
        _pair_set(primary_heldout_comparisons()) | _pair_set(diagnostic_heldout_comparisons())
    )
    if artifacts_root is None:
        return {
            "scanned": False,
            "planned_heldout_pairs": sorted(planned),
            "files_scanned": 0,
            "overlaps": [],
            "has_prior_overlap": False,
        }
    root = Path(artifacts_root)
    if not root.exists():
        return {
            "scanned": False,
            "planned_heldout_pairs": sorted(planned),
            "files_scanned": 0,
            "overlaps": [],
            "has_prior_overlap": False,
        }
    files_scanned = 0
    overlaps: list[dict[str, object]] = []
    for path in sorted(root.rglob("raw_observations.csv")):
        files_scanned += 1
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        except (OSError, csv.Error):
            continue
        seen: set[tuple[int, int]] = set()
        for row in rows:
            if row.get("path") not in ("dense", "factored"):
                continue
            try:
                seen.add((int(row["workload_rows"]), int(row["rank"])))
            except (KeyError, TypeError, ValueError):
                continue
        overlap = sorted(seen & planned)
        if overlap:
            overlaps.append({"file": str(path), "overlapping_pairs": [list(p) for p in overlap]})
    return {
        "scanned": True,
        "planned_heldout_pairs": sorted(planned),
        "files_scanned": files_scanned,
        "overlaps": overlaps,
        "has_prior_overlap": bool(overlaps),
    }


def build_study_plan(
    config: BenchmarkConfig | None = None,
    *,
    artifacts_root: Path | str | None = None,
) -> dict[str, object]:
    """Pure dry-run plan with split, stage counts, memory and overlap check."""
    config = config or BenchmarkConfig()
    split = split_summary()
    phases: dict[str, object] = {}
    total_groups = 0
    total_operator_executions = 0
    total_matrix_multiplications = 0
    total_warmup_operator_executions = 0
    total_warmup_matrix_multiplications = 0
    for phase in PHASES:
        comparisons = phase_comparisons(phase)
        paths = phase_paths(phase)
        counts = derive_counts(comparisons, config, MODES, paths=paths)
        peak = peak_memory_estimate(comparisons, config, MODES)
        contexts = phase_context_order(phase, config)
        phases[phase] = {
            "comparisons": len(comparisons),
            "modes": list(MODES),
            "paths": list(paths),
            "contexts": len(contexts),
            "context_order_digest": hashlib.sha256(
                json.dumps(
                    [(c["reuse_mode"], c["comparison_id"]) for c in contexts]
                ).encode("utf-8")
            ).hexdigest(),
            "counts": counts.as_dict(),
            "paired_dense_factored_pairs": len(comparisons)
            * len(MODES)
            * config.blocks
            * config.groups_per_block,
            "peak_memory_estimate": peak.as_dict(),
            "evaluation_predictions_generated_before_timing": phase in EVALUATION_PHASES,
        }
        total_groups += counts.timed_groups
        total_operator_executions += counts.operator_executions
        total_matrix_multiplications += counts.matrix_multiplications
        total_warmup_operator_executions += counts.warmup_operator_executions
        total_warmup_matrix_multiplications += counts.warmup_matrix_multiplications
    overlap = scan_prior_timing_overlap(artifacts_root)
    return {
        "plan_kind": "calibration_dry_run",
        "config": {
            "blocks": config.blocks,
            "groups_per_block": config.groups_per_block,
            "repetitions": config.repetitions,
            "warmup_executions": config.warmup_executions,
            "pool_size": config.pool_size,
            "seed": config.seed,
            "memory_budget_bytes": config.memory_budget_bytes,
        },
        "split": split,
        "phases": phases,
        "totals": {
            "timed_groups": total_groups,
            "operator_executions": total_operator_executions,
            "matrix_multiplications": total_matrix_multiplications,
            "warmup_operator_executions": total_warmup_operator_executions,
            "warmup_matrix_multiplications": total_warmup_matrix_multiplications,
            "paired_dense_factored_pairs": sum(
                int(entry["paired_dense_factored_pairs"]) for entry in phases.values()
            ),
        },
        "prior_timing_overlap": overlap,
        "phase_order": ["calibration", "fit", "generate_and_save_predictions", "primary_heldout", "diagnostic_heldout", "development", "score"],
        "prediction_before_evaluation": True,
        "fit_inputs": "calibration dense/isolated-first/isolated-second path medians only; complete factored timings excluded",
        "expected_runtime_cost_estimate": {
            "basis": "M1.3 7,200 groups / 12.6 s and M1.4 1,200 groups / 4.7 s on one A10; larger calibration/evaluation shapes and contexts add time",
            "expected_function_seconds_range": [120, 420],
            "timeout_seconds": 900,
            "a10_rate_usd_per_hour": 0.99,
            "expected_gpu_cost_usd_range_before_linger": [0.03, 0.12],
            "note": "Planning estimate only; recheck pricing and expected duration before any remote submission.",
        },
    }


def write_study_dry_run(
    output_root: Path | str,
    *,
    config: BenchmarkConfig | None = None,
    artifacts_root: Path | str | None = None,
) -> tuple[Path, dict[str, object]]:
    payload = build_study_plan(config, artifacts_root=artifacts_root)
    run_dir = create_run_directory(Path(output_root), "calibration_dry_run")
    payload = {"run_id": run_dir.name, **payload}
    write_json(run_dir / "dry_run.json", payload)
    return run_dir, payload


# ---------------------------------------------------------------------------
# Analytical products and augmented predictions map
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProductSpec:
    path: str
    configuration_id: str
    rows: int
    inner: int
    cols: int
    flops: int
    logical_bytes: int
    weight_elements: int
    nominal_roofline_us: float
    flop_only_us: float
    limiting_resource: str

    @property
    def shape_key(self) -> str:
        return f"{self.rows}x{self.inner}x{self.cols}"


def comparison_products(workload_rows: int, rank: int) -> dict[str, ProductSpec]:
    """Analytical product quantities using existing projections/roofline code."""
    dense_counts = dense_projection_counts(
        workload_rows, IN_FEATURES, OUT_FEATURES, BYTES_PER_ELEMENT
    )
    factored_counts = factored_projection_counts(
        workload_rows, IN_FEATURES, OUT_FEATURES, rank, BYTES_PER_ELEMENT
    )
    dense_timing = model_projection_timing(dense_counts, NOMINAL_A10_BF16)
    factored_timing = model_projection_timing(factored_counts, NOMINAL_A10_BF16)
    peak = NOMINAL_A10_BF16.peak_compute_flops_per_s

    def flop_only_us(flops: int) -> float:
        return flops / peak * 1e6

    dense_product = dense_counts.products[0]
    first, second = factored_counts.products
    dense_timing_product = dense_timing.product_timings[0]
    first_timing, second_timing = factored_timing.product_timings
    dense_spec = ProductSpec(
        path="dense",
        configuration_id=configuration_id(workload_rows, None),
        rows=dense_product.rows,
        inner=dense_product.inner,
        cols=dense_product.cols,
        flops=dense_product.flops,
        logical_bytes=int(dense_product.logical_bytes),
        weight_elements=dense_product.weight_elements,
        nominal_roofline_us=dense_timing_product.roofline_time_s * 1e6,
        flop_only_us=flop_only_us(dense_product.flops),
        limiting_resource=dense_timing_product.limiting_resource,
    )
    first_spec = ProductSpec(
        path="first",
        configuration_id=configuration_id(workload_rows, rank),
        rows=first.rows,
        inner=first.inner,
        cols=first.cols,
        flops=first.flops,
        logical_bytes=int(first.logical_bytes),
        weight_elements=first.weight_elements,
        nominal_roofline_us=first_timing.roofline_time_s * 1e6,
        flop_only_us=flop_only_us(first.flops),
        limiting_resource=first_timing.limiting_resource,
    )
    second_spec = ProductSpec(
        path="second",
        configuration_id=configuration_id(workload_rows, rank),
        rows=second.rows,
        inner=second.inner,
        cols=second.cols,
        flops=second.flops,
        logical_bytes=int(second.logical_bytes),
        weight_elements=second.weight_elements,
        nominal_roofline_us=second_timing.roofline_time_s * 1e6,
        flop_only_us=flop_only_us(second.flops),
        limiting_resource=second_timing.limiting_resource,
    )
    factored_spec = ProductSpec(
        path="factored",
        configuration_id=configuration_id(workload_rows, rank),
        rows=workload_rows,
        inner=IN_FEATURES,
        cols=OUT_FEATURES,
        flops=int(factored_counts.flops),
        logical_bytes=int(first.logical_bytes + second.logical_bytes),
        weight_elements=int(first.weight_elements + second.weight_elements),
        nominal_roofline_us=(first_spec.nominal_roofline_us + second_spec.nominal_roofline_us),
        flop_only_us=flop_only_us(int(factored_counts.flops)),
        limiting_resource=f"{first_spec.limiting_resource};{second_spec.limiting_resource}",
    )
    return {
        "dense": dense_spec,
        "factored": factored_spec,
        "first": first_spec,
        "second": second_spec,
    }


def _computed_analytical_row(workload_rows: int, rank: int, variant: str) -> dict[str, object]:
    """Build a CSV-compatible analytical row for calibration-only sizes."""
    dense_counts = dense_projection_counts(
        workload_rows, IN_FEATURES, OUT_FEATURES, BYTES_PER_ELEMENT
    )
    factored_counts = factored_projection_counts(
        workload_rows, IN_FEATURES, OUT_FEATURES, rank, BYTES_PER_ELEMENT
    )
    comparison = compare_projection(
        workload_rows, IN_FEATURES, OUT_FEATURES, rank, BYTES_PER_ELEMENT
    )
    dense_timing = model_projection_timing(dense_counts, NOMINAL_A10_BF16)
    factored_timing = model_projection_timing(factored_counts, NOMINAL_A10_BF16)
    dense_product = dense_timing.product_timings[0]
    first_timing, second_timing = factored_timing.product_timings
    dense_timing_product = dense_product
    predictions = predict_speedups(dense_counts, factored_counts, NOMINAL_A10_BF16)

    def product_fields(timing) -> dict[str, object]:
        counts = timing.counts
        return {
            "rows": counts.rows,
            "inner": counts.inner,
            "cols": counts.cols,
            "weight_elements": counts.weight_elements,
            "flops": counts.flops,
            "logical_bytes": int(counts.logical_bytes),
            "arithmetic_intensity_flops_per_byte": counts.arithmetic_intensity,
            "limiting_resource": timing.limiting_resource,
            "compute_time_us": timing.compute_time_s * 1e6,
            "memory_time_us": timing.memory_time_s * 1e6,
            "roofline_time_us": timing.roofline_time_s * 1e6,
        }

    row: dict[str, object] = {
        "configuration_id": configuration_id(
            workload_rows, None if variant == "dense" else rank
        ),
        "variant": variant,
        "rank": "" if variant == "dense" else rank,
        "workload_rows": workload_rows,
        "in_features": IN_FEATURES,
        "out_features": OUT_FEATURES,
        "bytes_per_element": BYTES_PER_ELEMENT,
        "device": NOMINAL_A10_BF16.device,
        "precision": NOMINAL_A10_BF16.precision,
        "weight_elements": int(
            dense_counts.weight_elements
            if variant == "dense"
            else factored_counts.weight_elements
        ),
        "weight_bytes": int(
            dense_counts.weight_bytes
            if variant == "dense"
            else factored_counts.weight_bytes
        ),
        "flops": int(dense_counts.flops if variant == "dense" else factored_counts.flops),
        "logical_elements": int(
            dense_counts.logical_elements
            if variant == "dense"
            else factored_counts.logical_elements
        ),
        "logical_bytes": int(
            dense_counts.logical_bytes
            if variant == "dense"
            else factored_counts.logical_bytes
        ),
        "dense_weight_elements": dense_counts.weight_elements,
        "dense_flops": dense_counts.flops,
        "dense_logical_bytes": int(dense_counts.logical_bytes),
        "dense_arithmetic_intensity_flops_per_byte": dense_counts.arithmetic_intensity,
        "dense_limiting_resource": dense_timing_product.limiting_resource,
        "dense_nominal_roofline_time_us": dense_product.roofline_time_s * 1e6,
        "weight_reduction_elements": comparison.weight_reduction.absolute,
        "weight_reduction_fraction": comparison.weight_reduction.relative,
        "flop_reduction": comparison.flop_reduction.absolute,
        "flop_reduction_fraction": comparison.flop_reduction.relative,
        "logical_traffic_reduction_bytes": comparison.logical_traffic_reduction.absolute,
        "logical_traffic_reduction_fraction": comparison.logical_traffic_reduction.relative,
        "intermediate_write_read_bytes": comparison.intermediate_write_read_bytes,
        "strict_weight_saving": comparison.weight_reduction.absolute > 0,
        "strict_flop_saving": comparison.flop_reduction.absolute > 0,
        "strict_logical_traffic_saving": comparison.logical_traffic_reduction.absolute > 0,
        "weight_break_even_rank": comparison.weight_break_even_rank,
        "arithmetic_break_even_rank": comparison.arithmetic_break_even_rank,
        "logical_traffic_break_even_rank": comparison.logical_traffic_break_even_rank,
        "logical_traffic_workload_crossover_rows": comparison.logical_traffic_workload_crossover,
        "flop_only_speedup": predictions.flop_only,
        "nominal_roofline_speedup": (
            dense_timing.roofline_time_s / factored_timing.roofline_time_s
        ),
        "nominal_roofline_speedup_gt_one": predictions.factored_faster_at_zero_overhead,
        "overhead_margin_us": overhead_margin_s(dense_counts, factored_counts, NOMINAL_A10_BF16)
        * 1e6,
    }
    for name, value in product_fields(dense_product).items():
        row[f"product_1_{name}"] = value
    if variant == "dense":
        for name in product_fields(dense_product):
            row[f"product_2_{name}"] = ""
        # Dense rows have empty comparison fields in the primary CSV layout.
        for key in (
            "weight_reduction_elements",
            "weight_reduction_fraction",
            "flop_reduction",
            "flop_reduction_fraction",
            "logical_traffic_reduction_bytes",
            "logical_traffic_reduction_fraction",
            "intermediate_write_read_bytes",
            "strict_weight_saving",
            "strict_flop_saving",
            "strict_logical_traffic_saving",
            "weight_break_even_rank",
            "arithmetic_break_even_rank",
            "logical_traffic_break_even_rank",
            "logical_traffic_workload_crossover_rows",
            "flop_only_speedup",
            "nominal_roofline_speedup",
            "nominal_roofline_speedup_gt_one",
            "overhead_margin_us",
        ):
            row[key] = ""
        row["nominal_roofline_time_us"] = dense_product.roofline_time_s * 1e6
        row["limiting_resources"] = dense_product.limiting_resource
    else:
        row["product_1_rows"] = first_timing.counts.rows
        for name, value in product_fields(first_timing).items():
            row[f"product_1_{name}"] = value
        for name, value in product_fields(second_timing).items():
            row[f"product_2_{name}"] = value
        row["nominal_roofline_time_us"] = factored_timing.roofline_time_s * 1e6
        row["limiting_resources"] = ";".join(factored_timing.limiting_resources)
    return row


def augmented_predictions_map(
    predictions_dir: Path | str | None = None,
) -> dict[str, dict[str, object]]:
    """Existing primary/diagnostic prediction rows plus computed calibration rows.

    Prior CSV files are never modified; calibration-only configuration IDs
    (M=4,32,64,192,320,384,768,1536) are generated from the existing
    projections/roofline functions with grid label ``calibration``.
    """
    loaded = load_analytical_predictions(predictions_dir, include_diagnostic=True)
    merged: dict[str, dict[str, object]] = {}
    for config_id, entry in loaded.items():
        merged[config_id] = {"grid": entry["grid"], "row": dict(entry["row"])}
    for comparison in calibration_comparisons():
        dense_id = configuration_id(comparison.workload_rows, None)
        factored_id = comparison.factored_configuration_id
        if dense_id not in merged:
            merged[dense_id] = {
                "grid": "calibration",
                "row": _computed_analytical_row(
                    comparison.workload_rows, comparison.rank, "dense"
                ),
            }
        if factored_id not in merged:
            merged[factored_id] = {
                "grid": "calibration",
                "row": _computed_analytical_row(
                    comparison.workload_rows, comparison.rank, "factored"
                ),
            }
    return merged


# ---------------------------------------------------------------------------
# Calibration observations and fitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EffectiveRooflineParams:
    tau_us: float
    peak_tflops: float
    bandwidth_gbs: float

    def as_dict(self) -> dict[str, float]:
        return {
            "tau_us": self.tau_us,
            "peak_tflops": self.peak_tflops,
            "bandwidth_gbs": self.bandwidth_gbs,
        }


@dataclass(frozen=True)
class ProductObservation:
    reuse_mode: str
    path: str
    workload_rows: int
    rank: int | None
    shape_key: str
    flops: int
    logical_bytes: int
    measured_us: float
    source_configurations: tuple[str, ...]
    weighting_note: str


def _execution_us(row: Mapping[str, object]) -> float:
    if "seconds_per_rep" in row:
        return float(row["seconds_per_rep"]) * 1e6
    return float(row["elapsed_s"]) / int(row["repetitions"]) * 1e6


def build_calibration_observations(
    calibration_raw_rows: Sequence[Mapping[str, object]],
    *,
    modes: Sequence[str] = MODES,
) -> list[ProductObservation]:
    """Build fit observations from calibration raw rows only.

    Dense path medians are collapsed across five rank comparisons with a
    median; isolated first and second path medians each contribute one value
    per distinct shape. Complete-factored timings are never used.
    """
    grouped: dict[tuple[str, int, int, str], list[float]] = defaultdict(list)
    configurations: dict[tuple[str, int, int], str] = {}
    for row in calibration_raw_rows:
        workload = int(row["workload_rows"])
        rank = int(row["rank"])
        if workload not in CALIBRATION_WORKLOADS:
            raise ValueError(
                f"non-calibration workload {workload} found in calibration observations"
            )
        if rank not in STANDARD_RANKS:
            raise ValueError(
                f"non-calibration rank {rank} found in calibration observations"
            )
        mode = str(row["reuse_mode"])
        if mode not in modes:
            raise ValueError(f"unexpected calibration mode {mode!r}")
        path = str(row["path"])
        if path not in ("dense", "factored", "first", "second"):
            raise ValueError(f"unexpected path {path!r}")
        grouped[(mode, workload, rank, path)].append(_execution_us(row))
        configurations[(mode, workload, rank)] = str(row["analytical_configuration_id"])

    observations: list[ProductObservation] = []
    for mode in modes:
        # Dense: collapse five rank-comparison medians per workload with a median.
        for workload in CALIBRATION_WORKLOADS:
            rank_medians: list[float] = []
            sources: list[str] = []
            for rank in STANDARD_RANKS:
                values = grouped.get((mode, workload, rank, "dense"))
                if not values:
                    raise ValueError(
                        f"missing dense calibration observations for {mode} M={workload} r={rank}"
                    )
                rank_medians.append(median(values))
                sources.append(configuration_id(workload, None))
            dense_spec = comparison_products(workload, STANDARD_RANKS[0])["dense"]
            observations.append(
                ProductObservation(
                    reuse_mode=mode,
                    path="dense",
                    workload_rows=workload,
                    rank=None,
                    shape_key=dense_spec.shape_key,
                    flops=dense_spec.flops,
                    logical_bytes=dense_spec.logical_bytes,
                    measured_us=median(rank_medians),
                    source_configurations=tuple(sorted(set(sources))),
                    weighting_note="median of five rank-comparison dense path medians; one point per workload",
                )
            )
        # Isolated first and second: one path median per distinct shape.
        for workload in CALIBRATION_WORKLOADS:
            for rank in STANDARD_RANKS:
                products = comparison_products(workload, rank)
                for path in ("first", "second"):
                    values = grouped.get((mode, workload, rank, path))
                    if not values:
                        raise ValueError(
                            f"missing {path} calibration observations for {mode} M={workload} r={rank}"
                        )
                    spec = products[path]
                    observations.append(
                        ProductObservation(
                            reuse_mode=mode,
                            path=path,
                            workload_rows=workload,
                            rank=rank,
                            shape_key=spec.shape_key,
                            flops=spec.flops,
                            logical_bytes=spec.logical_bytes,
                            measured_us=median(values),
                            source_configurations=(
                                configuration_id(workload, rank),
                            ),
                            weighting_note=f"median of isolated {path} path groups for this shape",
                        )
                    )
        # Ensure each distinct product shape contributes exactly one observation.
        mode_observations = [o for o in observations if o.reuse_mode == mode]
        shape_keys = [o.shape_key for o in mode_observations]
        if len(set(shape_keys)) != len(shape_keys):
            raise ValueError(f"duplicate product shape keys in calibration fit for {mode}")
        if (
            sum(o.path == "dense" for o in mode_observations) != len(CALIBRATION_WORKLOADS)
            or sum(o.path == "first" for o in mode_observations)
            != len(CALIBRATION_WORKLOADS) * len(STANDARD_RANKS)
            or sum(o.path == "second" for o in mode_observations)
            != len(CALIBRATION_WORKLOADS) * len(STANDARD_RANKS)
        ):
            raise AssertionError("unexpected calibration observation counts")
    return observations


def predict_product_latency_us(
    params: EffectiveRooflineParams, flops: int, logical_bytes: int
) -> float:
    """Effective Roofline T_us = tau + max(F/(P*1e6), Q/(BW*1e3))."""
    if params.peak_tflops <= 0 or params.bandwidth_gbs <= 0 or params.tau_us < 0:
        raise ValueError("effective rates must be positive and tau nonnegative")
    if flops <= 0 or logical_bytes <= 0:
        raise ValueError("flops and logical_bytes must be positive")
    compute_us = flops / (params.peak_tflops * 1e6)
    memory_us = logical_bytes / (params.bandwidth_gbs * 1e3)
    return params.tau_us + max(compute_us, memory_us)


def _product_regime(
    params: EffectiveRooflineParams, flops: int, logical_bytes: int
) -> str:
    compute_us = flops / (params.peak_tflops * 1e6)
    memory_us = logical_bytes / (params.bandwidth_gbs * 1e3)
    return "compute" if compute_us >= memory_us else "memory"


def _normalized_bounds(bounds: Mapping[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    return {
        "log_peak": (math.log(bounds["peak_tflops"][0]), math.log(bounds["peak_tflops"][1])),
        "log_bandwidth": (
            math.log(bounds["bandwidth_gbs"][0]),
            math.log(bounds["bandwidth_gbs"][1]),
        ),
        "tau": bounds["tau_us"],
    }


def _decode_normalized(
    x: Sequence[float], bounds: Mapping[str, tuple[float, float]]
) -> EffectiveRooflineParams:
    normalized = _normalized_bounds(bounds)
    def lerp_log(key: str, value: float) -> float:
        low, high = normalized[key]
        clipped = min(max(float(value), 0.0), 1.0)
        return math.exp(low + clipped * (high - low))
    tau_low, tau_high = normalized["tau"]
    tau_x = min(max(float(x[2]), 0.0), 1.0)
    return EffectiveRooflineParams(
        tau_us=tau_low + tau_x * (tau_high - tau_low),
        peak_tflops=lerp_log("log_peak", float(x[0])),
        bandwidth_gbs=lerp_log("log_bandwidth", float(x[1])),
    )


def _encode_normalized(
    params: EffectiveRooflineParams, bounds: Mapping[str, tuple[float, float]]
) -> list[float]:
    normalized = _normalized_bounds(bounds)
    def inv_log(key: str, value: float) -> float:
        low, high = normalized[key]
        value = min(max(value, math.exp(low)), math.exp(high))
        return (math.log(value) - low) / (high - low)
    tau_low, tau_high = normalized["tau"]
    tau_value = min(max(params.tau_us, tau_low), tau_high)
    tau_x = 0.0 if tau_high == tau_low else (tau_value - tau_low) / (tau_high - tau_low)
    return [
        inv_log("log_peak", params.peak_tflops),
        inv_log("log_bandwidth", params.bandwidth_gbs),
        tau_x,
    ]


def _log_sse(
    x: Sequence[float],
    observations: Sequence[ProductObservation],
    bounds: Mapping[str, tuple[float, float]],
) -> float:
    params = _decode_normalized(x, bounds)
    total = 0.0
    for obs in observations:
        prediction = predict_product_latency_us(params, obs.flops, obs.logical_bytes)
        if not math.isfinite(prediction) or prediction <= 0:
            return 1e300
        diff = math.log(prediction) - math.log(obs.measured_us)
        total += diff * diff
    return total


def _pattern_search(
    objective,
    start: Sequence[float],
    *,
    initial_step: float = 0.25,
    min_step: float = 1e-9,
    max_evaluations: int = 30000,
) -> dict[str, object]:
    x = [min(max(float(value), 0.0), 1.0) for value in start]
    if len(x) != 3:
        raise ValueError("pattern search expects three normalized parameters")
    f = objective(x)
    evaluations = 1
    step = float(initial_step)
    converged = False
    while evaluations < max_evaluations:
        if step < min_step:
            converged = True
            break
        improved = False
        for dimension in range(3):
            for direction in (1.0, -1.0):
                candidate = list(x)
                candidate[dimension] = min(
                    max(x[dimension] + direction * step, 0.0), 1.0
                )
                if candidate[dimension] == x[dimension]:
                    continue
                value = objective(candidate)
                evaluations += 1
                if value < f - 1e-15:
                    x = candidate
                    f = value
                    improved = True
                if evaluations >= max_evaluations:
                    break
            if evaluations >= max_evaluations:
                break
        if not improved:
            step *= 0.5
    return {
        "x": x,
        "objective": f,
        "evaluations": evaluations,
        "final_step": step,
        "converged": converged and math.isfinite(f),
    }


def _jacobi_eigenvalues_symmetric_3x3(matrix: list[list[float]]) -> list[float]:
    a = [row[:] for row in matrix]
    for _ in range(60):
        off = abs(a[0][1]) + abs(a[0][2]) + abs(a[1][2])
        if off < 1e-14:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            if abs(a[p][q]) < 1e-16:
                continue
            theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
            t = (1.0 if theta >= 0 else -1.0) / (
                abs(theta) + math.sqrt(theta * theta + 1.0)
            )
            c = 1.0 / math.sqrt(t * t + 1.0)
            s = t * c
            for k in range(3):
                akp = a[k][p]
                akq = a[k][q]
                a[k][p] = c * akp - s * akq
                a[k][q] = s * akp + c * akq
            for k in range(3):
                apk = a[p][k]
                aqk = a[q][k]
                a[p][k] = c * apk - s * aqk
                a[q][k] = s * apk + c * aqk
    return sorted((a[0][0], a[1][1], a[2][2]))


def fit_mode_parameters(
    observations: Sequence[ProductObservation],
    reuse_mode: str,
    *,
    bounds: Mapping[str, tuple[float, float]] = FIT_BOUNDS,
    start_grid: Sequence[float] = (0.1, 0.5, 0.9),
    initial_step: float = 0.25,
    min_step: float = 1e-9,
    max_evaluations_per_start: int = 30000,
) -> dict[str, object]:
    """Fit (tau_us, peak_tflops, bandwidth_gbs) with equal-weight log-latency SSE."""
    selected = [obs for obs in observations if obs.reuse_mode == reuse_mode]
    if not selected:
        raise ValueError(f"no calibration observations for mode {reuse_mode!r}")
    if any(obs.path == "factored" for obs in selected):
        raise ValueError("complete factored observations must not be used for fitting")
    if any(not (math.isfinite(obs.measured_us) and obs.measured_us > 0) for obs in selected):
        raise ValueError("calibration observations must have finite positive latency")

    def objective(x: Sequence[float]) -> float:
        return _log_sse(x, selected, bounds)

    starts: list[list[float]] = []
    for x0 in start_grid:
        for x1 in start_grid:
            for x2 in start_grid:
                starts.append([float(x0), float(x1), float(x2)])
    search_results = []
    for start in starts:
        result = _pattern_search(
            objective,
            start,
            initial_step=initial_step,
            min_step=min_step,
            max_evaluations=max_evaluations_per_start,
        )
        search_results.append(result)
    best = min(search_results, key=lambda item: (float(item["objective"]), item["x"]))
    x_best = [float(value) for value in best["x"]]
    params = _decode_normalized(x_best, bounds)
    objective_value = float(best["objective"])
    n_obs = len(selected)
    log_rmse = math.sqrt(objective_value / n_obs)

    # Boundary diagnostics from normalized coordinates.
    boundary_parameters: list[str] = []
    names = ("peak_tflops", "bandwidth_gbs", "tau_us")
    for name, value in zip(names, x_best):
        if value <= BOUNDARY_NORMALIZED_TOLERANCE or value >= 1.0 - BOUNDARY_NORMALIZED_TOLERANCE:
            boundary_parameters.append(name)

    # Finite-difference Jacobian of log predictions wrt normalized parameters.
    h = 1e-5
    base_log_predictions = [
        math.log(predict_product_latency_us(params, obs.flops, obs.logical_bytes))
        for obs in selected
    ]
    columns: list[list[float]] = []
    for dimension in range(3):
        direction = h if x_best[dimension] + h <= 1.0 else -h
        x_perturbed = list(x_best)
        x_perturbed[dimension] += direction
        perturbed_params = _decode_normalized(x_perturbed, bounds)
        perturbed_log_predictions = [
            math.log(
                predict_product_latency_us(
                    perturbed_params, obs.flops, obs.logical_bytes
                )
            )
            for obs in selected
        ]
        columns.append(
            [
                (perturbed - base) / direction
                for perturbed, base in zip(perturbed_log_predictions, base_log_predictions)
            ]
        )
    gram = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            gram[i][j] = sum(a * b for a, b in zip(columns[i], columns[j]))
    eigenvalues = _jacobi_eigenvalues_symmetric_3x3(gram)
    singular_values = [math.sqrt(max(value, 0.0)) for value in eigenvalues]
    if singular_values[-1] > 1e-12:
        condition_number: float | None = singular_values[-1] / max(
            singular_values[0], 1e-300
        )
    else:
        condition_number = None

    # Regime coverage at fitted parameters.
    regime_counts = {"compute": 0, "memory": 0}
    regime_by_path: dict[str, dict[str, int]] = {}
    for obs in selected:
        regime = _product_regime(params, obs.flops, obs.logical_bytes)
        regime_counts[regime] += 1
        regime_by_path.setdefault(obs.path, {"compute": 0, "memory": 0})[regime] += 1
    compute_fraction = regime_counts["compute"] / n_obs

    weak_reasons: list[str] = []
    if boundary_parameters:
        weak_reasons.append("parameter at bound: " + ", ".join(boundary_parameters))
    if condition_number is None:
        weak_reasons.append("rank-deficient sensitivity Jacobian")
    elif condition_number > WEAK_CONDITION_THRESHOLD:
        weak_reasons.append(f"ill-conditioned sensitivity (condition {condition_number:.3g})")
    if regime_counts["compute"] == 0 or regime_counts["memory"] == 0:
        weak_reasons.append(
            f"incomplete regime coverage at fit (compute={regime_counts['compute']}, memory={regime_counts['memory']})"
        )
    weak_identification = bool(weak_reasons)

    counts_by_path = Counter(obs.path for obs in selected)
    return {
        "reuse_mode": reuse_mode,
        "params": params.as_dict(),
        "fit_scope": "calibration dense/isolated-first/isolated-second path medians only",
        "used_complete_factored_timings": False,
        "used_measured_speedups": False,
        "used_profiler_or_kernel_counts": False,
        "objective": "equal-weight sum of squared log-latency errors",
        "objective_log_sse": objective_value,
        "log_rmse": log_rmse,
        "n_observations": n_obs,
        "counts_by_path": dict(sorted(counts_by_path.items())),
        "dense_weighting": "one median value per calibration workload after collapsing five rank-comparison dense path medians",
        "dense_workloads": list(CALIBRATION_WORKLOADS),
        "calibration_ranks": list(STANDARD_RANKS),
        "bounds": {key: list(value) for key, value in bounds.items()},
        "optimizer": {
            "method": "deterministic multi-start bounded coordinate pattern search in normalized transform",
            "parameter_transform": "log-scaled positive rates within bounds; linear tau within bounds",
            "n_starts": len(starts),
            "n_starts_converged": sum(1 for item in search_results if item["converged"]),
            "best_evaluations": int(best["evaluations"]),
            "best_final_step_normalized": float(best["final_step"]),
            "min_step_normalized": min_step,
            "best_converged": bool(best["converged"]),
            "objective_finite": math.isfinite(objective_value),
        },
        "convergence": {
            "converged": bool(best["converged"]) and math.isfinite(objective_value),
            "final_step_normalized": float(best["final_step"]),
            "min_step_normalized": min_step,
            "objective_log_sse": objective_value,
        },
        "boundary_parameters": boundary_parameters,
        "identifiability": {
            "normalized_x": x_best,
            "gram_eigenvalues": eigenvalues,
            "singular_values": singular_values,
            "condition_number": condition_number,
            "weak_identification": weak_identification,
            "reasons": weak_reasons,
        },
        "regime_coverage": {
            "compute_bound_count": regime_counts["compute"],
            "memory_bound_count": regime_counts["memory"],
            "compute_bound_fraction": compute_fraction,
            "memory_bound_fraction": 1.0 - compute_fraction,
            "by_path": regime_by_path,
        },
    }


def params_from_fit(fit_result: Mapping[str, object]) -> EffectiveRooflineParams:
    params = fit_result["params"]
    assert isinstance(params, Mapping)
    return EffectiveRooflineParams(
        tau_us=float(params["tau_us"]),
        peak_tflops=float(params["peak_tflops"]),
        bandwidth_gbs=float(params["bandwidth_gbs"]),
    )


def fit_calibration_modes(
    calibration_raw_rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Build calibration observations, fit one triple per mode, return metadata."""
    observations = build_calibration_observations(calibration_raw_rows)
    fits = {
        mode: fit_mode_parameters(observations, mode) for mode in MODES
    }
    return {
        "observations": observations,
        "fits": fits,
        "parameterization": "T_us = tau_us + max(F/(peak_tflops*1e6), Q/(bandwidth_gbs*1e3))",
        "fit_constraints": {
            "equal_weight": True,
            "positive_effective_rates": True,
            "nonnegative_tau": True,
            "bounds": {key: list(value) for key, value in FIT_BOUNDS.items()},
            "separate_parameters_per_reuse_mode": True,
        },
    }


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


def predict_comparison(
    params_by_mode: Mapping[str, EffectiveRooflineParams],
    comparison: ComparisonSpec,
    phase: str,
    reuse_mode: str,
) -> dict[str, object]:
    """Return FLOP-only, nominal Roofline and calibrated predictions for one cell."""
    if reuse_mode not in params_by_mode:
        raise KeyError(f"missing fitted parameters for mode {reuse_mode!r}")
    params = params_by_mode[reuse_mode]
    products = comparison_products(comparison.workload_rows, comparison.rank)
    path_rows: dict[str, dict[str, object]] = {}
    for path in ("dense", "factored", "first", "second"):
        spec = products[path]
        if path == "factored":
            calibrated_us = (
                predict_product_latency_us(
                    params, products["first"].flops, products["first"].logical_bytes
                )
                + predict_product_latency_us(
                    params, products["second"].flops, products["second"].logical_bytes
                )
            )
        else:
            calibrated_us = predict_product_latency_us(
                params, spec.flops, spec.logical_bytes
            )
        path_rows[path] = {
            "configuration_id": spec.configuration_id,
            "rows": spec.rows,
            "inner": spec.inner,
            "cols": spec.cols,
            "flops": spec.flops,
            "logical_bytes": spec.logical_bytes,
            "flop_only_us": spec.flop_only_us,
            "nominal_roofline_us": spec.nominal_roofline_us,
            "calibrated_us": calibrated_us,
        }
    dense = path_rows["dense"]
    factored = path_rows["factored"]
    speedups = {
        "flop_only": float(dense["flop_only_us"]) / float(factored["flop_only_us"]),
        "nominal_roofline": float(dense["nominal_roofline_us"])
        / float(factored["nominal_roofline_us"]),
        "calibrated": float(dense["calibrated_us"]) / float(factored["calibrated_us"]),
    }
    return {
        "phase": phase,
        "reuse_mode": reuse_mode,
        "comparison_id": comparison.comparison_id,
        "configuration_id": comparison.factored_configuration_id,
        "dense_configuration_id": comparison.dense_configuration_id,
        "workload_rows": comparison.workload_rows,
        "rank": comparison.rank,
        "paths": path_rows,
        "speedups": speedups,
    }


def generate_predictions(
    fits: Mapping[str, object],
    *,
    generated_utc: str | None = None,
) -> dict[str, object]:
    """Generate predictions for all phases/modes/comparisons from fitted params only."""
    from datetime import datetime, timezone

    params_by_mode = {
        mode: params_from_fit(fits[mode]) for mode in MODES
    }
    entries: list[dict[str, object]] = []
    for phase in PHASES:
        for reuse_mode in MODES:
            for comparison in phase_comparisons(phase):
                entries.append(
                    predict_comparison(params_by_mode, comparison, phase, reuse_mode)
                )
    return {
        "generated_utc": generated_utc
        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_before_evaluation_timing": True,
        "fit_parameters": {
            mode: fits[mode]["params"] for mode in MODES
        },
        "predictors": ["flop_only", "nominal_roofline", "calibrated"],
        "entries": entries,
    }


def flatten_prediction_rows(predictions: Mapping[str, object]) -> list[dict[str, object]]:
    """Flatten predictions for CSV output (one row per phase/mode/comparison)."""
    rows: list[dict[str, object]] = []
    for entry in predictions["entries"]:  # type: ignore[index]
        assert isinstance(entry, Mapping)
        paths = entry["paths"]
        assert isinstance(paths, Mapping)
        speedups = entry["speedups"]
        assert isinstance(speedups, Mapping)
        row: dict[str, object] = {
            "phase": entry["phase"],
            "reuse_mode": entry["reuse_mode"],
            "configuration_id": entry["configuration_id"],
            "dense_configuration_id": entry["dense_configuration_id"],
            "workload_rows": entry["workload_rows"],
            "rank": entry["rank"],
        }
        for path in ("dense", "factored", "first", "second"):
            path_row = paths[path]
            assert isinstance(path_row, Mapping)
            for key in (
                "flops",
                "logical_bytes",
                "flop_only_us",
                "nominal_roofline_us",
                "calibrated_us",
            ):
                row[f"{path}_{key}"] = path_row[key]
        for name in ("flop_only", "nominal_roofline", "calibrated"):
            row[f"speedup_{name}"] = speedups[name]
        rows.append(row)
    return rows


def prediction_fields() -> list[str]:
    sample = flatten_prediction_rows(
        generate_predictions(
            {
                mode: {
                    "params": {
                        "tau_us": 0.0,
                        "peak_tflops": 125.0,
                        "bandwidth_gbs": 600.0,
                    }
                }
                for mode in MODES
            }
        )
    )
    return list(sample[0].keys())


# ---------------------------------------------------------------------------
# Stability and scoring
# ---------------------------------------------------------------------------


def assess_calibration_stability(
    calibration_summary_comparisons: Sequence[Mapping[str, object]],
    *,
    threshold_pct: float = STABILITY_BLOCK_RANGE_THRESHOLD_PCT,
    material_fraction: float = MATERIAL_DEFECT_FRACTION,
    material_max_range_pct: float = MATERIAL_DEFECT_MAX_RANGE_PCT,
) -> dict[str, object]:
    """Flag calibration contexts with between-block paired-speedup range > threshold."""
    if not calibration_summary_comparisons:
        raise ValueError("calibration summary comparisons are empty")
    ranges = []
    flagged: list[dict[str, object]] = []
    by_mode: dict[str, list[float]] = defaultdict(list)
    for row in calibration_summary_comparisons:
        value = float(row["between_block_paired_speedup_range_pct"])
        mode = str(row["reuse_mode"])
        ranges.append(value)
        by_mode[mode].append(value)
        if value > threshold_pct:
            flagged.append(
                {
                    "reuse_mode": mode,
                    "comparison_id": str(row["comparison_id"]),
                    "workload_rows": int(row["workload_rows"]),
                    "rank": int(row["rank"]),
                    "median_paired_speedup": float(row["median_paired_speedup"]),
                    "block_median_paired_speedups": row.get(
                        "block_median_paired_speedups"
                    ),
                    "between_block_paired_speedup_range_pct": value,
                    "between_block_paired_speedup_max_deviation_pct": float(
                        row["between_block_paired_speedup_max_deviation_pct"]
                    ),
                }
            )
    max_range = max(ranges)
    flagged_fraction = len(flagged) / len(ranges)
    material_defect = (
        flagged_fraction > material_fraction or max_range > material_max_range_pct
    )
    return {
        "threshold_pct": threshold_pct,
        "material_defect_rules": {
            "flagged_fraction_above": material_fraction,
            "max_block_range_above_pct": material_max_range_pct,
        },
        "context_count": len(ranges),
        "flagged_count": len(flagged),
        "flagged_fraction": flagged_fraction,
        "median_block_range_pct": median(ranges),
        "p95_block_range_pct": percentile(ranges, 0.95),
        "max_block_range_pct": max_range,
        "by_mode": {
            mode: {
                "count": len(values),
                "median_pct": median(values),
                "p95_pct": percentile(values, 0.95),
                "max_pct": max(values),
                "flagged_count": sum(1 for value in values if value > threshold_pct),
            }
            for mode, values in sorted(by_mode.items())
        },
        "flagged": sorted(
            flagged,
            key=lambda item: (
                -float(item["between_block_paired_speedup_range_pct"]),
                str(item["reuse_mode"]),
                str(item["comparison_id"]),
            ),
        ),
        "instability_pattern": (
            "none" if not flagged else ("widespread" if material_defect else "isolated")
        ),
        "material_defect": material_defect,
        "material_defect_reason": (
            f"flagged_fraction={flagged_fraction:.3f}, max_block_range_pct={max_range:.2f}"
        ),
    }


def pair_savings_from_raw(
    raw_rows: Sequence[Mapping[str, object]],
) -> dict[tuple[str, str], dict[str, float]]:
    """Median paired dense-minus-factored saving per (mode, comparison)."""
    dense: dict[tuple[str, str, int, int], float] = {}
    factored: dict[tuple[str, str, int, int], float] = {}
    for row in raw_rows:
        path = str(row["path"])
        if path not in ("dense", "factored"):
            continue
        key = (
            str(row["reuse_mode"]),
            str(row["comparison_id"]),
            int(row["block"]),
            int(row["pair_index"]),
        )
        value = _execution_us(row)
        target = dense if path == "dense" else factored
        if key in target:
            raise ValueError(f"duplicate {path} pair key {key}")
        target[key] = value
    if set(dense) != set(factored):
        raise ValueError("unpaired dense/factored rows when computing paired savings")
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for key in dense:
        grouped[(key[0], key[1])].append(dense[key] - factored[key])
    result: dict[tuple[str, str], dict[str, float]] = {}
    for key, values in grouped.items():
        result[key] = {
            "n_pairs": float(len(values)),
            "median_paired_saving_us": median(values),
            "p05_paired_saving_us": percentile(values, 0.05),
            "p95_paired_saving_us": percentile(values, 0.95),
        }
    return result


def _ape_pct(predicted: float, measured: float) -> float:
    if measured == 0:
        raise ValueError("measured value must be nonzero for APE")
    return abs(predicted - measured) / abs(measured) * 100.0


def _error_summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("no values to summarize")
    return {
        "n": float(len(values)),
        "median_ape_pct": median(values),
        "mean_ape_pct": sum(values) / len(values),
        "max_ape_pct": max(values),
    }


def score_heldout_phase(
    phase: str,
    predictions: Sequence[Mapping[str, object]],
    summary_comparisons: Sequence[Mapping[str, object]],
    *,
    paired_savings: Mapping[tuple[str, str], Mapping[str, float]] | None = None,
    block_range_threshold_pct: float = STABILITY_BLOCK_RANGE_THRESHOLD_PCT,
) -> dict[str, object]:
    """Score primary or diagnostic held-out measurements against fixed predictions."""
    if phase not in ("primary_heldout", "diagnostic_heldout"):
        raise ValueError(f"score_heldout_phase does not score phase {phase!r}")
    comparisons = phase_comparisons(phase)
    comparison_ids = {comparison.comparison_id for comparison in comparisons}
    pred_lookup: dict[tuple[str, str], Mapping[str, object]] = {}
    for entry in predictions:
        if entry["phase"] == phase:
            pred_lookup[(str(entry["reuse_mode"]), str(entry["comparison_id"]))] = entry
    measured_lookup: dict[tuple[str, str], Mapping[str, object]] = {}
    for row in summary_comparisons:
        measured_lookup[
            (str(row["reuse_mode"]), str(row["comparison_id"]))
        ] = row
    modes = {}
    score_rows: list[dict[str, object]] = []
    predictor_names = ("flop_only", "nominal_roofline", "calibrated")
    for mode in MODES:
        expected_keys = {(mode, comp_id) for comp_id in comparison_ids}
        if expected_keys - set(pred_lookup):
            raise ValueError(
                f"missing predictions for {phase}/{mode}: {sorted(expected_keys - set(pred_lookup))}"
            )
        if expected_keys - set(measured_lookup):
            raise ValueError(
                f"missing measurements for {phase}/{mode}: {sorted(expected_keys - set(measured_lookup))}"
            )
        per_predictor_rows: dict[str, list[dict[str, object]]] = {
            name: [] for name in predictor_names
        }
        actual_gains = 0
        actual_losses = 0
        block_ranges: list[float] = []
        for comparison in comparisons:
            key = (mode, comparison.comparison_id)
            pred = pred_lookup[key]
            measured = measured_lookup[key]
            pred_paths = pred["paths"]
            pred_speedups = pred["speedups"]
            assert isinstance(pred_paths, Mapping) and isinstance(pred_speedups, Mapping)
            measured_dense = float(measured["median_dense_s_per_rep"]) * 1e6
            measured_factored = float(measured["median_factored_s_per_rep"]) * 1e6
            measured_speedup = float(measured["median_paired_speedup"])
            block_range = float(measured["between_block_paired_speedup_range_pct"])
            block_ranges.append(block_range)
            actual_gain = measured_speedup > 1.0
            if actual_gain:
                actual_gains += 1
            else:
                actual_losses += 1
            saving = None
            if paired_savings is not None:
                saving = paired_savings.get(key)
            for name in predictor_names:
                pred_dense = float(pred_paths["dense"][f"{name}_us"])
                pred_factored = float(pred_paths["factored"][f"{name}_us"])
                pred_speedup = float(pred_speedups[name])
                pred_dense_ape = _ape_pct(pred_dense, measured_dense)
                pred_factored_ape = _ape_pct(pred_factored, measured_factored)
                pred_speedup_ape = _ape_pct(pred_speedup, measured_speedup)
                predicted_gain = pred_speedup > 1.0
                correct_direction = predicted_gain == actual_gain
                row = {
                    "phase": phase,
                    "reuse_mode": mode,
                    "workload_rows": comparison.workload_rows,
                    "rank": comparison.rank,
                    "comparison_id": comparison.comparison_id,
                    "predictor": name,
                    "predicted_dense_us": pred_dense,
                    "measured_dense_us": measured_dense,
                    "dense_ape_pct": pred_dense_ape,
                    "dense_residual_us": pred_dense - measured_dense,
                    "predicted_factored_us": pred_factored,
                    "measured_factored_us": measured_factored,
                    "factored_ape_pct": pred_factored_ape,
                    "factored_residual_us": pred_factored - measured_factored,
                    "predicted_speedup": pred_speedup,
                    "measured_speedup_median_paired_ratio": measured_speedup,
                    "speedup_ape_pct": pred_speedup_ape,
                    "speedup_residual": pred_speedup - measured_speedup,
                    "predicted_gain": predicted_gain,
                    "actual_gain": actual_gain,
                    "direction_correct": correct_direction,
                    "measured_paired_saving_us": saving["median_paired_saving_us"]
                    if saving is not None
                    else None,
                    "measured_paired_saving_p05_us": saving["p05_paired_saving_us"]
                    if saving is not None
                    else None,
                    "measured_paired_saving_p95_us": saving["p95_paired_saving_us"]
                    if saving is not None
                    else None,
                    "predicted_saving_us": pred_dense - pred_factored,
                    "between_block_paired_speedup_range_pct": block_range,
                    "between_block_paired_speedup_max_deviation_pct": float(
                        measured["between_block_paired_speedup_max_deviation_pct"]
                    ),
                }
                per_predictor_rows[name].append(row)
                score_rows.append(row)

        # Dense latency collapsed across rank comparisons per unique workload M.
        unique_workloads = sorted({comparison.workload_rows for comparison in comparisons})
        dense_by_m: dict[int, dict[str, object]] = {}
        for workload in unique_workloads:
            comps = [c for c in comparisons if c.workload_rows == workload]
            measured_values = [
                float(measured_lookup[(mode, c.comparison_id)]["median_dense_s_per_rep"])
                * 1e6
                for c in comps
            ]
            measured_collapsed = median(measured_values)
            predictors_for_m: dict[str, dict[str, object]] = {}
            for name in predictor_names:
                predicted_values = [
                    float(pred_lookup[(mode, c.comparison_id)]["paths"]["dense"][f"{name}_us"])
                    for c in comps
                ]
                if max(predicted_values) - min(predicted_values) > 1e-9:
                    raise ValueError(
                        f"dense prediction varies across ranks for {phase}/{mode}/M={workload}"
                    )
                predicted_value = predicted_values[0]
                predictors_for_m[name] = {
                    "predicted_dense_us": predicted_value,
                    "measured_dense_us": measured_collapsed,
                    "dense_ape_pct": _ape_pct(predicted_value, measured_collapsed),
                    "dense_residual_us": predicted_value - measured_collapsed,
                }
            dense_by_m[workload] = {
                "workload_rows": workload,
                "rank_dense_medians_us": {
                    str(c.rank): float(
                        measured_lookup[(mode, c.comparison_id)]["median_dense_s_per_rep"]
                    )
                    * 1e6
                    for c in comps
                },
                "dense_rank_spread_pct": (
                    100.0 * (max(measured_values) - min(measured_values)) / measured_collapsed
                ),
                "predictors": predictors_for_m,
            }

        predictor_summaries: dict[str, object] = {}
        for name in predictor_names:
            rows = per_predictor_rows[name]
            tp = sum(1 for row in rows if row["predicted_gain"] and row["actual_gain"])
            fp = sum(1 for row in rows if row["predicted_gain"] and not row["actual_gain"])
            tn = sum(1 for row in rows if not row["predicted_gain"] and not row["actual_gain"])
            fn = sum(1 for row in rows if not row["predicted_gain"] and row["actual_gain"])
            predicted_gains = tp + fp
            n_shapes = len(rows)
            direction_accuracy = (tp + tn) / n_shapes
            balanced_accuracy = None
            if (tp + fn) > 0 and (tn + fp) > 0:
                balanced_accuracy = 0.5 * (
                    tp / (tp + fn) + tn / (tn + fp)
                )
            dense_apes = [dense_by_m[m]["predictors"][name]["dense_ape_pct"] for m in unique_workloads]
            dense_residuals = [
                dense_by_m[m]["predictors"][name]["dense_residual_us"] for m in unique_workloads
            ]
            factored_residuals = [float(row["factored_residual_us"]) for row in rows]
            predictor_summaries[name] = {
                "factored_latency": _error_summary(
                    [float(row["factored_ape_pct"]) for row in rows]
                ),
                "dense_latency": {
                    **_error_summary(dense_apes),
                    "n_unique_workloads": len(unique_workloads),
                    "by_workload": {
                        str(workload): dense_by_m[workload]["predictors"][name]
                        for workload in unique_workloads
                    },
                },
                "speedup": {
                    **_error_summary([float(row["speedup_ape_pct"]) for row in rows]),
                    "n_shapes": n_shapes,
                    "direction_accuracy": direction_accuracy,
                    "always_gain_direction_accuracy": actual_gains / n_shapes,
                    "balanced_accuracy": balanced_accuracy,
                    "actual_gains": actual_gains,
                    "actual_losses": actual_losses,
                    "predicted_gains": predicted_gains,
                    "predicted_losses": n_shapes - predicted_gains,
                    "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
                },
                "factored_residual_us": {
                    "median": median(factored_residuals),
                    "p05": percentile(factored_residuals, 0.05),
                    "p95": percentile(factored_residuals, 0.95),
                },
                "dense_residual_us": {
                    "median": median(dense_residuals),
                    "p05": percentile(dense_residuals, 0.05),
                    "p95": percentile(dense_residuals, 0.95),
                },
            }
            for workload in unique_workloads:
                for row in [
                    r for r in rows if int(r["workload_rows"]) == workload
                ]:
                    row["collapsed_dense_measured_us"] = dense_by_m[workload][
                        "predictors"
                    ][name]["measured_dense_us"]
                    row["collapsed_dense_predicted_us"] = dense_by_m[workload][
                        "predictors"
                    ][name]["predicted_dense_us"]

        flagged_contexts = [
            {
                "comparison_id": comparison.comparison_id,
                "workload_rows": comparison.workload_rows,
                "rank": comparison.rank,
                "between_block_paired_speedup_range_pct": float(
                    measured_lookup[(mode, comparison.comparison_id)][
                        "between_block_paired_speedup_range_pct"
                    ]
                ),
            }
            for comparison in comparisons
            if float(
                measured_lookup[(mode, comparison.comparison_id)][
                    "between_block_paired_speedup_range_pct"
                ]
            )
            > block_range_threshold_pct
        ]
        modes[mode] = {
            "n_shapes": len(comparisons),
            "n_unique_workloads": len(unique_workloads),
            "actual_gains": actual_gains,
            "actual_losses": actual_losses,
            "predictors": predictor_summaries,
            "measured_paired_saving_us": {
                comparison.comparison_id: (
                    paired_savings[(mode, comparison.comparison_id)]
                    if paired_savings is not None
                    and (mode, comparison.comparison_id) in paired_savings
                    else None
                )
                for comparison in comparisons
            },
            "block_spread": {
                "threshold_pct": block_range_threshold_pct,
                "median_block_range_pct": median(block_ranges),
                "max_block_range_pct": max(block_ranges),
                "flagged_count": len(flagged_contexts),
                "flagged_contexts": flagged_contexts,
            },
            "dense_drift_across_ranks": {
                str(workload): {
                    "rank_dense_medians_us": dense_by_m[workload]["rank_dense_medians_us"],
                    "dense_rank_spread_pct": dense_by_m[workload]["dense_rank_spread_pct"],
                }
                for workload in unique_workloads
            },
        }
    return {"phase": phase, "modes": modes, "score_rows": score_rows}


def summarize_development_phase(
    predictions: Sequence[Mapping[str, object]],
    summary_comparisons: Sequence[Mapping[str, object]],
    *,
    paired_savings: Mapping[tuple[str, str], Mapping[str, float]] | None = None,
    block_range_threshold_pct: float = STABILITY_BLOCK_RANGE_THRESHOLD_PCT,
) -> dict[str, object]:
    """Describe development measurements (coverage, drift, block spread); not scored."""
    comparisons = development_comparisons()
    comparison_ids = {comparison.comparison_id for comparison in comparisons}
    pred_lookup = {
        (str(entry["reuse_mode"]), str(entry["comparison_id"])): entry
        for entry in predictions
        if entry["phase"] == "development"
    }
    measured_lookup = {
        (str(row["reuse_mode"]), str(row["comparison_id"])): row
        for row in summary_comparisons
    }
    modes = {}
    for mode in MODES:
        expected = {(mode, cid) for cid in comparison_ids}
        if expected - set(pred_lookup) or expected - set(measured_lookup):
            raise ValueError(f"missing development predictions or measurements for {mode}")
        rows = []
        block_ranges = []
        actual_gains = 0
        for comparison in comparisons:
            measured = measured_lookup[(mode, comparison.comparison_id)]
            pred = pred_lookup[(mode, comparison.comparison_id)]
            speedup = float(measured["median_paired_speedup"])
            block_range = float(measured["between_block_paired_speedup_range_pct"])
            block_ranges.append(block_range)
            if speedup > 1.0:
                actual_gains += 1
            rows.append(
                {
                    "phase": "development",
                    "reuse_mode": mode,
                    "workload_rows": comparison.workload_rows,
                    "rank": comparison.rank,
                    "comparison_id": comparison.comparison_id,
                    "measured_dense_us": float(measured["median_dense_s_per_rep"]) * 1e6,
                    "measured_factored_us": float(measured["median_factored_s_per_rep"])
                    * 1e6,
                    "measured_speedup_median_paired_ratio": speedup,
                    "calibrated_predicted_speedup": float(pred["speedups"]["calibrated"]),
                    "between_block_paired_speedup_range_pct": block_range,
                    "actual_gain": speedup > 1.0,
                    "measured_paired_saving_us": (
                        paired_savings[(mode, comparison.comparison_id)][
                            "median_paired_saving_us"
                        ]
                        if paired_savings is not None
                        and (mode, comparison.comparison_id) in paired_savings
                        else None
                    ),
                }
            )
        dense_drift = {}
        for workload in sorted({comparison.workload_rows for comparison in comparisons}):
            comps = [c for c in comparisons if c.workload_rows == workload]
            values = [
                float(measured_lookup[(mode, c.comparison_id)]["median_dense_s_per_rep"])
                * 1e6
                for c in comps
            ]
            dense_drift[str(workload)] = {
                "rank_dense_medians_us": {
                    str(c.rank): value for c, value in zip(comps, values)
                },
                "dense_rank_spread_pct": 100.0 * (max(values) - min(values)) / median(values),
            }
        flagged = [
            {
                "comparison_id": row["comparison_id"],
                "between_block_paired_speedup_range_pct": row[
                    "between_block_paired_speedup_range_pct"
                ],
            }
            for row in rows
            if row["between_block_paired_speedup_range_pct"] > block_range_threshold_pct
        ]
        modes[mode] = {
            "scored": False,
            "n_shapes": len(rows),
            "actual_gains": actual_gains,
            "actual_losses": len(rows) - actual_gains,
            "block_spread": {
                "threshold_pct": block_range_threshold_pct,
                "median_block_range_pct": median(block_ranges),
                "max_block_range_pct": max(block_ranges),
                "flagged_count": len(flagged),
                "flagged_contexts": flagged,
            },
            "dense_drift_across_ranks": dense_drift,
            "rows": rows,
        }
    return {"phase": "development", "scored": False, "modes": modes}
