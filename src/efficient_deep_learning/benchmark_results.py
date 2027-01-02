"""Raw-record enrichment, summaries, analytical linkage and run directory output.

This module uses only the Python standard library. It links empirical benchmark
rows to the existing analytical predictions in ``results/analytical`` without
recomputing the Roofline model, computes paired speedups and descriptive
statistics, and writes raw observations plus summaries to a unique run
directory. Logical traffic and modeled FLOPs are reported separately from
hardware counters; CPU smoke observations are kept distinct by their
``timing_method`` label.
"""

from __future__ import annotations

import csv
import json
import math
import re
import secrets
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .synthetic_projection import (
    BenchmarkConfig,
    ComparisonSpec,
    MEMORY_EXCLUSIONS,
    PATHS,
    REUSE_MODES,
    ReuseMode,
    build_schedule,
    case_id,
    case_slot_sequences,
    diagnostic_comparisons,
    derive_counts,
    estimate_plan_memory,
    peak_memory_estimate,
    pilot_comparisons,
    projection_configurations,
    rotation_slots,
    schedule_digest,
    schedule_preview,
)

LAYOUT_STRING = "row-major: X[M,K]; W[N,K]; A[r,K]; B[N,r]; outputs row-major"
RAW_FIELDS: tuple[str, ...] = (
    "run_id",
    "case_id",
    "comparison_id",
    "analytical_configuration_id",
    "configuration_grid",
    "reuse_mode",
    "pool_policy",
    "weight_pool_sets",
    "path",
    "workload_rows",
    "rank",
    "block",
    "pair_index",
    "order_in_block",
    "block_entry_index",
    "case_group_index",
    "paired_with",
    "repetitions",
    "matrix_multiplications",
    "pool_slots",
    "elapsed_s",
    "seconds_per_rep",
    "timing_method",
    "device",
    "precision",
    "layout",
    "seed",
    "modeled_flops",
    "modeled_logical_bytes",
    "analytical_weight_bytes",
    "analytical_nominal_time_us",
    "analytical_limiting_resource",
)

CASE_SUMMARY_FIELDS: tuple[str, ...] = (
    "run_id",
    "case_id",
    "comparison_id",
    "analytical_configuration_id",
    "configuration_grid",
    "reuse_mode",
    "pool_policy",
    "weight_pool_sets",
    "path",
    "workload_rows",
    "rank",
    "timing_method",
    "device",
    "precision",
    "seed",
    "blocks",
    "observations",
    "repetitions_per_group",
    "median_s_per_rep",
    "p05_s_per_rep",
    "p95_s_per_rep",
    "between_block_range_pct",
    "between_block_max_deviation_pct",
    "block_medians_s_per_rep",
    "modeled_flops",
    "modeled_logical_bytes",
    "effective_tflops",
    "modeled_logical_bandwidth_gbps",
    "analytical_weight_bytes",
    "analytical_nominal_time_us",
    "analytical_limiting_resource",
)

COMPARISON_SUMMARY_FIELDS: tuple[str, ...] = (
    "run_id",
    "comparison_id",
    "analytical_configuration_id",
    "configuration_grid",
    "reuse_mode",
    "pool_policy",
    "weight_pool_sets",
    "timing_method",
    "device",
    "precision",
    "seed",
    "workload_rows",
    "rank",
    "blocks",
    "pairs",
    "median_dense_s_per_rep",
    "median_factored_s_per_rep",
    "median_paired_speedup",
    "p05_paired_speedup",
    "p95_paired_speedup",
    "between_block_paired_speedup_range_pct",
    "between_block_paired_speedup_max_deviation_pct",
    "block_median_paired_speedups",
    "analytical_flop_only_speedup",
    "analytical_nominal_roofline_speedup",
    "analytical_overhead_margin_us",
)

SUMMARY_METADATA_FIELDS = (
    "run_id",
    "created_utc",
    "timing_method",
    "timing_method_description",
    "evidence_scope",
    "python_version",
    "platform",
    "torch_version",
    "cuda_version",
    "cudnn_version",
    "device_name",
    "device_capability",
    "device_total_memory_bytes",
    "multi_processor_count",
    "native_bf16_supported",
    "cuda_driver_version",
    "nvidia_smi",
    "pair",
    "stream",
    "cache_policy",
    "grouping",
    "precision",
    "bytes_per_element",
    "layout",
    "weight_reuse_modes",
    "pool_policy",
    "pool_size",
    "working_set",
    "seed",
    "tensor_scales",
    "warmup_executions",
    "blocks",
    "groups_per_block",
    "repetitions",
    "timed_groups_per_path_per_comparison",
    "counts",
    "memory_estimates",
    "memory_budget_bytes",
    "memory_budget_estimate_mib",
    "memory_exclusions",
    "sanity_check",
    "bf16_sanity_check",
    "cuda_memory",
    "schedule_sha256",
    "schedule_preview",
)


def default_analytical_dir() -> Path:
    """Return the repository's curated analytical directory for an editable checkout."""
    return Path(__file__).resolve().parents[2] / "results" / "analytical"


def load_analytical_predictions(
    predictions_dir: Path | str | None = None,
    *,
    include_diagnostic: bool = True,
) -> dict[str, dict[str, object]]:
    """Load existing analytical prediction rows keyed by configuration ID.

    Both ``primary_predictions.csv`` and ``diagnostic_predictions.csv`` are
    read by default; their configuration IDs are disjoint. Rows retain their
    source grid. With ``include_diagnostic=False`` only the primary CSV is
    required, which lets the pilot image include only the inputs it needs.
    """
    directory = Path(predictions_dir) if predictions_dir is not None else default_analytical_dir()
    merged: dict[str, dict[str, object]] = {}
    sources = [("primary", "primary_predictions.csv")]
    if include_diagnostic:
        sources.append(("diagnostic", "diagnostic_predictions.csv"))
    for grid, filename in sources:
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"analytical prediction file not found: {path}")
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                config = row["configuration_id"]
                if config in merged:
                    raise ValueError(
                        f"duplicate analytical configuration {config!r} in {path}"
                    )
                merged[config] = {"grid": grid, "row": row}
    return merged


def _optional_float(row: Mapping[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value in ("", None):
        return None
    return float(value)


def analytical_link(
    predictions: Mapping[str, Mapping[str, object]],
    configuration: str,
    path: str,
) -> dict[str, object]:
    """Return the analytical predictions linked to one benchmark path.

    Dense paths link to the dense analytical row (``M<M>_dense``); factored
    complete, first-product and second-product paths link to the factored row
    (``M<M>_r<r>``). Product paths read ``product_1_*`` or ``product_2_*``
    columns. Modeled FLOPs and logical bytes are copied, not re-derived, and no
    Roofline calculation is duplicated here.
    """
    if path not in PATHS:
        raise ValueError(f"unknown path {path!r}; expected one of {PATHS}")
    if configuration not in predictions:
        raise KeyError(f"no analytical prediction row for configuration {configuration!r}")
    entry = predictions[configuration]
    row = entry["row"]
    assert isinstance(row, Mapping)
    variant = row["variant"]
    bpe = int(row["bytes_per_element"])
    if path == "dense":
        if variant != "dense":
            raise ValueError(
                f"dense path requires a dense analytical row, got {variant!r} for {configuration!r}"
            )
        product_prefix = None
        flops = int(row["dense_flops"])
        logical_bytes = int(row["dense_logical_bytes"])
        weight_bytes = int(row["weight_bytes"])
        nominal_time_us = float(row["dense_nominal_roofline_time_us"])
        limiting_resource = row["dense_limiting_resource"]
    else:
        if variant != "factored":
            raise ValueError(
                f"factored path requires a factored analytical row, got {variant!r} for {configuration!r}"
            )
        if path == "factored":
            product_prefix = None
            flops = int(row["flops"])
            logical_bytes = int(row["logical_bytes"])
            weight_bytes = int(row["weight_bytes"])
            nominal_time_us = float(row["nominal_roofline_time_us"])
            limiting_resource = row["limiting_resources"]
        else:
            index = "1" if path == "first" else "2"
            product_prefix = f"product_{index}"
            flops = int(row[f"{product_prefix}_flops"])
            logical_bytes = int(row[f"{product_prefix}_logical_bytes"])
            weight_bytes = int(row[f"{product_prefix}_weight_elements"]) * bpe
            nominal_time_us = float(row[f"{product_prefix}_roofline_time_us"])
            limiting_resource = row[f"{product_prefix}_limiting_resource"]
    return {
        "analytical_configuration_id": configuration,
        "configuration_grid": entry["grid"],
        "analytical_flops": flops,
        "analytical_logical_bytes": logical_bytes,
        "analytical_weight_bytes": weight_bytes,
        "analytical_nominal_time_us": nominal_time_us,
        "analytical_limiting_resource": limiting_resource,
        "analytical_flop_only_speedup": _optional_float(row, "flop_only_speedup"),
        "analytical_nominal_roofline_speedup": _optional_float(row, "nominal_roofline_speedup"),
        "analytical_overhead_margin_us": _optional_float(row, "overhead_margin_us"),
        "analytical_product_prefix": product_prefix,
    }


def build_raw_rows(
    measurements: Sequence[Mapping[str, object]],
    predictions: Mapping[str, Mapping[str, object]],
    *,
    run_id: str,
    pool_size: int,
    seed: int,
    layout: str = LAYOUT_STRING,
) -> list[dict[str, object]]:
    """Enrich raw timing measurements with run metadata and analytical links."""
    rows: list[dict[str, object]] = []
    for measurement in measurements:
        mode = measurement["mode"]
        path = measurement["path"]
        if mode not in REUSE_MODES:
            raise ValueError(f"unknown reuse mode {mode!r}")
        if path not in PATHS:
            raise ValueError(f"unknown path {path!r}")
        configuration = measurement["analytical_configuration_id"]
        link = analytical_link(predictions, str(configuration), str(path))
        pool_sets = 1 if mode == "repeated_weights" else pool_size
        pool_policy = (
            "repeated_single_set" if mode == "repeated_weights" else f"rotating_pool_{pool_size}"
        )
        raw_slots = measurement["pool_slots"]
        if isinstance(raw_slots, str):
            pool_slots = raw_slots
        else:
            pool_slots = " ".join(str(int(slot)) for slot in raw_slots)  # type: ignore[union-attr]
        row = {
            "run_id": run_id,
            "case_id": measurement["case_id"],
            "comparison_id": measurement["comparison_id"],
            "analytical_configuration_id": configuration,
            "configuration_grid": link["configuration_grid"],
            "reuse_mode": mode,
            "pool_policy": pool_policy,
            "weight_pool_sets": pool_sets,
            "path": path,
            "workload_rows": measurement["workload_rows"],
            "rank": measurement["rank"],
            "block": measurement["block"],
            "pair_index": measurement["pair_index"],
            "order_in_block": measurement["order_in_block"],
            "block_entry_index": measurement["block_entry_index"],
            "case_group_index": measurement["case_group_index"],
            "paired_with": measurement["paired_with"],
            "repetitions": measurement["repetitions"],
            "matrix_multiplications": measurement["matrix_multiplications"],
            "pool_slots": pool_slots,
            "elapsed_s": float(measurement["elapsed_s"]),
            "seconds_per_rep": float(measurement["seconds_per_rep"]),
            "timing_method": measurement["timing_method"],
            "device": measurement["device"],
            "precision": measurement["precision"],
            "layout": layout,
            "seed": seed,
            "modeled_flops": link["analytical_flops"],
            "modeled_logical_bytes": link["analytical_logical_bytes"],
            "analytical_weight_bytes": link["analytical_weight_bytes"],
            "analytical_nominal_time_us": link["analytical_nominal_time_us"],
            "analytical_limiting_resource": link["analytical_limiting_resource"],
        }
        missing = set(RAW_FIELDS) - set(row)
        if missing:
            raise KeyError(f"raw row missing fields: {sorted(missing)}")
        rows.append(row)
    return rows


def percentile(values: Iterable[float], fraction: float) -> float:
    """Linear-interpolated percentile (same convention as numpy's default)."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def median(values: Iterable[float]) -> float:
    return percentile(values, 0.5)


def _block_medians(rows: Sequence[Mapping[str, object]], value_key: str) -> list[tuple[int, float]]:
    by_block: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        by_block[int(row["block"])].append(float(row[value_key]))
    return [(block, median(by_block[block])) for block in sorted(by_block)]


def _between_block_stats(
    block_medians: Sequence[tuple[int, float]], overall_median: float
) -> tuple[float, float, str]:
    values = [value for _, value in block_medians]
    if overall_median <= 0.0:
        raise ValueError("overall median must be positive")
    if not values:
        raise ValueError("at least one block median is required")
    range_pct = 100.0 * (max(values) - min(values)) / overall_median
    max_deviation_pct = 100.0 * max(abs(value - overall_median) for value in values) / overall_median
    serialized = ";".join(f"{block}:{value:.9g}" for block, value in block_medians)
    return range_pct, max_deviation_pct, serialized


def summarize_raw_rows(
    raw_rows: Sequence[Mapping[str, object]],
    predictions: Mapping[str, Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Summarize enriched raw rows into per-case and paired-comparison rows.

    Summaries are grouped by timing method so optional synchronized wall timing
    and CPU smoke timings remain separate from CUDA event timing. Group-time
    observations are divided by their repetition count before summarization;
    repetitions are not treated as independent samples.
    """
    if not raw_rows:
        return [], []
    case_groups: dict[tuple[str, str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in raw_rows:
        key = (
            str(row["timing_method"]),
            str(row["reuse_mode"]),
            str(row["comparison_id"]),
            str(row["path"]),
        )
        case_groups[key].append(row)

    case_summaries: list[dict[str, object]] = []
    for key in sorted(case_groups):
        rows = case_groups[key]
        timing_method, reuse_mode, comparison_id, path = key
        case_ids = {str(row["case_id"]) for row in rows}
        if len(case_ids) != 1:
            raise ValueError(f"multiple case IDs in case group {key}: {sorted(case_ids)}")
        repetitions = {int(row["repetitions"]) for row in rows}
        if len(repetitions) != 1:
            raise ValueError(f"inconsistent repetitions in case group {key}")
        values = [float(row["seconds_per_rep"]) for row in rows]
        overall_median = median(values)
        block_medians = _block_medians(rows, "seconds_per_rep")
        range_pct, max_deviation_pct, serialized_blocks = _between_block_stats(
            block_medians, overall_median
        )
        first = rows[0]
        flops = int(first["modeled_flops"])
        logical_bytes = int(first["modeled_logical_bytes"])
        case_summaries.append(
            {
                "run_id": first["run_id"],
                "case_id": first["case_id"],
                "comparison_id": comparison_id,
                "analytical_configuration_id": first["analytical_configuration_id"],
                "configuration_grid": first["configuration_grid"],
                "reuse_mode": reuse_mode,
                "pool_policy": first["pool_policy"],
                "weight_pool_sets": first["weight_pool_sets"],
                "path": path,
                "workload_rows": first["workload_rows"],
                "rank": first["rank"],
                "timing_method": timing_method,
                "device": first["device"],
                "precision": first["precision"],
                "seed": first["seed"],
                "blocks": len(block_medians),
                "observations": len(rows),
                "repetitions_per_group": next(iter(repetitions)),
                "median_s_per_rep": overall_median,
                "p05_s_per_rep": percentile(values, 0.05),
                "p95_s_per_rep": percentile(values, 0.95),
                "between_block_range_pct": range_pct,
                "between_block_max_deviation_pct": max_deviation_pct,
                "block_medians_s_per_rep": serialized_blocks,
                "modeled_flops": flops,
                "modeled_logical_bytes": logical_bytes,
                "effective_tflops": flops / overall_median / 1e12,
                "modeled_logical_bandwidth_gbps": logical_bytes / overall_median / 1e9,
                "analytical_weight_bytes": first["analytical_weight_bytes"],
                "analytical_nominal_time_us": first["analytical_nominal_time_us"],
                "analytical_limiting_resource": first["analytical_limiting_resource"],
            }
        )

    comparison_groups: dict[tuple[str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in raw_rows:
        if row["path"] in ("dense", "factored"):
            key = (
                str(row["timing_method"]),
                str(row["reuse_mode"]),
                str(row["comparison_id"]),
            )
            comparison_groups[key].append(row)

    comparison_summaries: list[dict[str, object]] = []
    for key in sorted(comparison_groups):
        rows = comparison_groups[key]
        timing_method, reuse_mode, comparison = key
        dense_rows = [row for row in rows if row["path"] == "dense"]
        factored_rows = [row for row in rows if row["path"] == "factored"]
        dense_by_pair = {(int(row["block"]), int(row["pair_index"])): row for row in dense_rows}
        factored_by_pair = {
            (int(row["block"]), int(row["pair_index"])): row for row in factored_rows
        }
        if len(dense_by_pair) != len(dense_rows):
            raise ValueError(f"duplicate dense pair keys in comparison group {key}")
        if len(factored_by_pair) != len(factored_rows):
            raise ValueError(f"duplicate factored pair keys in comparison group {key}")
        if set(dense_by_pair) != set(factored_by_pair):
            raise ValueError(f"unpaired dense/factored rows in comparison group {key}")
        if not dense_rows:
            raise ValueError(f"no paired rows in comparison group {key}")
        paired_rows: list[dict[str, object]] = []
        speedups: list[float] = []
        for pair_key in sorted(dense_by_pair):
            dense_row = dense_by_pair[pair_key]
            factored_row = factored_by_pair[pair_key]
            if dense_row["paired_with"] != factored_row["case_id"] or factored_row["paired_with"] != dense_row["case_id"]:
                raise ValueError(f"paired_with mismatch in comparison group {key}, pair {pair_key}")
            speedup = float(dense_row["seconds_per_rep"]) / float(factored_row["seconds_per_rep"])
            speedups.append(speedup)
            paired_rows.append({"block": pair_key[0], "paired_speedup": speedup})
        median_speedup = median(speedups)
        block_medians = _block_medians(paired_rows, "paired_speedup")
        range_pct, max_deviation_pct, serialized_blocks = _between_block_stats(
            block_medians, median_speedup
        )
        first = factored_rows[0]
        configuration_id = str(first["analytical_configuration_id"])
        link = analytical_link(predictions, configuration_id, "factored")
        dense_values = [float(row["seconds_per_rep"]) for row in dense_rows]
        factored_values = [float(row["seconds_per_rep"]) for row in factored_rows]
        comparison_summaries.append(
            {
                "run_id": first["run_id"],
                "comparison_id": comparison,
                "analytical_configuration_id": configuration_id,
                "configuration_grid": first["configuration_grid"],
                "reuse_mode": reuse_mode,
                "pool_policy": first["pool_policy"],
                "weight_pool_sets": first["weight_pool_sets"],
                "timing_method": timing_method,
                "device": first["device"],
                "precision": first["precision"],
                "seed": first["seed"],
                "workload_rows": first["workload_rows"],
                "rank": first["rank"],
                "blocks": len(block_medians),
                "pairs": len(speedups),
                "median_dense_s_per_rep": median(dense_values),
                "median_factored_s_per_rep": median(factored_values),
                "median_paired_speedup": median_speedup,
                "p05_paired_speedup": percentile(speedups, 0.05),
                "p95_paired_speedup": percentile(speedups, 0.95),
                "between_block_paired_speedup_range_pct": range_pct,
                "between_block_paired_speedup_max_deviation_pct": max_deviation_pct,
                "block_median_paired_speedups": serialized_blocks,
                "analytical_flop_only_speedup": link["analytical_flop_only_speedup"],
                "analytical_nominal_roofline_speedup": link["analytical_nominal_roofline_speedup"],
                "analytical_overhead_margin_us": link["analytical_overhead_margin_us"],
            }
        )
    return case_summaries, comparison_summaries


def validate_raw_rows(
    raw_rows: Sequence[Mapping[str, object]],
    predictions: Mapping[str, Mapping[str, object]],
    *,
    config: BenchmarkConfig,
    comparisons: Sequence[ComparisonSpec],
    modes: Sequence[ReuseMode] = REUSE_MODES,
    timing_method: str | None = None,
    paths: Sequence[str] = PATHS,
) -> dict[str, object]:
    """Validate completeness, uniqueness, timing, rotation coverage and linkage.

    Raises ValueError/KeyError with a specific message on any failed invariant;
    returns a compact validation summary for metadata on success. Matrix
    multiplication counts are scheduled products, not profiler kernel launches.
    """
    if not raw_rows:
        raise ValueError("raw observations are empty")
    comparisons = tuple(comparisons)
    modes = tuple(modes)
    selected_paths = tuple(paths)
    if not selected_paths or any(path not in PATHS for path in selected_paths):
        raise ValueError(f"invalid paths {selected_paths!r}; expected subset of {PATHS}")
    if len(set(selected_paths)) != len(selected_paths):
        raise ValueError(f"paths must be unique, got {selected_paths}")
    if ("dense" in selected_paths) != ("factored" in selected_paths):
        raise ValueError("dense and factored paths must be validated together as a pair")
    for mode in modes:
        if mode not in REUSE_MODES:
            raise ValueError(f"unknown reuse mode {mode!r}")
    counts = derive_counts(comparisons, config, modes, paths=selected_paths)
    expected_pairs = (
        len(comparisons) * len(modes) * config.blocks * config.groups_per_block
    )
    expected_case_count = len(comparisons) * len(modes) * len(selected_paths)
    group_keys: set[tuple[object, object, object]] = set()
    case_group_keys: set[tuple[object, object]] = set()
    case_rows: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    mode_methods: set[str] = set()
    operator_executions = 0
    matrix_multiplications = 0
    for row in raw_rows:
        missing = set(RAW_FIELDS) - set(row)
        if missing:
            raise ValueError(f"raw row missing fields: {sorted(missing)}")
        method = str(row["timing_method"])
        mode_methods.add(method)
        if timing_method is not None and method != timing_method:
            raise ValueError(
                f"unexpected timing_method {method!r}; expected {timing_method!r}"
            )
        elapsed_s = float(row["elapsed_s"])
        seconds_per_rep = float(row["seconds_per_rep"])
        repetitions = int(row["repetitions"])
        if not (math.isfinite(elapsed_s) and elapsed_s > 0.0):
            raise ValueError(f"non-finite or non-positive elapsed_s: {elapsed_s!r}")
        if not (math.isfinite(seconds_per_rep) and seconds_per_rep > 0.0):
            raise ValueError(
                f"non-finite or non-positive seconds_per_rep: {seconds_per_rep!r}"
            )
        if repetitions < 1:
            raise ValueError(f"repetitions must be positive, got {repetitions}")
        if not math.isclose(
            seconds_per_rep, elapsed_s / repetitions, rel_tol=1e-9, abs_tol=1e-15
        ):
            raise ValueError(
                "seconds_per_rep does not match elapsed_s / repetitions: "
                f"{seconds_per_rep!r} vs {elapsed_s!r} / {repetitions}"
            )
        matrix_multiplications_per_rep = int(row["matrix_multiplications"])
        operator_executions += repetitions
        matrix_multiplications += repetitions * matrix_multiplications_per_rep
        case_identifier = str(row["case_id"])
        group_key = (case_identifier, int(row["block"]), int(row["pair_index"]))
        if group_key in group_keys:
            raise ValueError(f"duplicate timed group key: {group_key}")
        group_keys.add(group_key)
        group_index = int(row["case_group_index"])
        case_group_key = (case_identifier, group_index)
        if case_group_key in case_group_keys:
            raise ValueError(f"duplicate case group index: {case_group_key}")
        case_group_keys.add(case_group_key)
        case_rows[case_identifier].append(row)

        mode = str(row["reuse_mode"])
        slots_text = str(row["pool_slots"])
        try:
            slots = [int(item) for item in slots_text.split()]
        except ValueError as exc:
            raise ValueError(f"invalid pool_slots value: {slots_text!r}") from exc
        if len(slots) != repetitions:
            raise ValueError(
                f"pool_slots length {len(slots)} does not match repetitions {repetitions}"
            )
        if mode == "repeated_weights" and any(slot != 0 for slot in slots):
            raise ValueError(f"repeated_weights case {case_identifier} used nonzero slots")
        if mode == "rotating_weights" and any(
            slot < 0 or slot >= config.pool_size for slot in slots
        ):
            raise ValueError(
                f"rotating_weights case {case_identifier} used slot outside pool range"
            )

        path = str(row["path"])
        workload = int(row["workload_rows"])
        rank = int(row["rank"])
        expected_configuration = (
            f"M{workload}_dense" if path == "dense" else f"M{workload}_r{rank}"
        )
        if row["analytical_configuration_id"] != expected_configuration:
            raise ValueError(
                f"analytical_configuration_id mismatch for {case_identifier}: "
                f"{row['analytical_configuration_id']!r} != {expected_configuration!r}"
            )
        if expected_configuration not in predictions:
            raise KeyError(
                f"missing analytical prediction for {expected_configuration!r}"
            )
        link = analytical_link(predictions, expected_configuration, path)
        if int(row["modeled_flops"]) != int(link["analytical_flops"]):
            raise ValueError(f"modeled_flops mismatch for {case_identifier}")
        if int(row["modeled_logical_bytes"]) != int(link["analytical_logical_bytes"]):
            raise ValueError(f"modeled_logical_bytes mismatch for {case_identifier}")
        if int(row["analytical_weight_bytes"]) != int(link["analytical_weight_bytes"]):
            raise ValueError(f"analytical_weight_bytes mismatch for {case_identifier}")
        if row["configuration_grid"] != link["configuration_grid"]:
            raise ValueError(f"configuration_grid mismatch for {case_identifier}")
        if row["analytical_limiting_resource"] != link["analytical_limiting_resource"]:
            raise ValueError(f"analytical limiting resource mismatch for {case_identifier}")

    if len(raw_rows) != counts.timed_groups:
        raise ValueError(
            f"expected {counts.timed_groups} timed groups, found {len(raw_rows)}"
        )
    if operator_executions != counts.operator_executions:
        raise ValueError(
            f"expected {counts.operator_executions} operator executions, "
            f"found {operator_executions}"
        )
    if matrix_multiplications != counts.matrix_multiplications:
        raise ValueError(
            f"expected {counts.matrix_multiplications} matrix multiplications, "
            f"found {matrix_multiplications}"
        )
    if len(case_rows) != expected_case_count:
        raise ValueError(
            f"expected {expected_case_count} path cases, found {len(case_rows)}"
        )

    # Per-case block/group completeness and exact expected rotation coverage.
    for case_identifier, rows in sorted(case_rows.items()):
        if len(rows) != config.timed_groups_per_path:
            raise ValueError(
                f"case {case_identifier} has {len(rows)} groups; expected "
                f"{config.timed_groups_per_path}"
            )
        group_indices = sorted(int(row["case_group_index"]) for row in rows)
        if group_indices != list(range(config.timed_groups_per_path)):
            raise ValueError(f"case {case_identifier} has incomplete group indices")
        blocks = Counter(int(row["block"]) for row in rows)
        if sorted(blocks) != list(range(config.blocks)):
            raise ValueError(f"case {case_identifier} has incomplete blocks: {blocks}")
        if any(blocks[block] != config.groups_per_block for block in range(config.blocks)):
            raise ValueError(
                f"case {case_identifier} does not have {config.groups_per_block} groups per block"
            )
        mode = str(rows[0]["reuse_mode"])
        expected_slot_counter = Counter(
            slot
            for group in case_slot_sequences(
                mode,  # type: ignore[arg-type]
                config.timed_groups_per_path,
                repetitions=config.repetitions,
                pool_size=config.pool_size,
            )
            for slot in group
        )
        actual_slot_counter: Counter[int] = Counter()
        for row in rows:
            actual_slot_counter.update(
                int(item) for item in str(row["pool_slots"]).split()
            )
        if actual_slot_counter != expected_slot_counter:
            raise ValueError(
                f"case {case_identifier} pool slot coverage mismatch: "
                f"actual={dict(actual_slot_counter)} expected={dict(expected_slot_counter)}"
            )

    # Matched dense/factored pairs and unpaired isolated observations.
    paired: dict[tuple[str, str, int, int], dict[str, Mapping[str, object]]] = defaultdict(dict)
    for row in raw_rows:
        path = str(row["path"])
        if path in ("dense", "factored"):
            key = (
                str(row["reuse_mode"]),
                str(row["comparison_id"]),
                int(row["block"]),
                int(row["pair_index"]),
            )
            if path in paired[key]:
                raise ValueError(f"duplicate {path} row for pair {key}")
            paired[key][path] = row
        else:
            if row.get("paired_with"):
                raise ValueError(f"isolated path {path} must not have paired_with")
    pair_count = 0
    for key, entries in paired.items():
        if set(entries) != {"dense", "factored"}:
            raise ValueError(f"incomplete dense/factored pair {key}: {sorted(entries)}")
        dense_row = entries["dense"]
        factored_row = entries["factored"]
        if (
            dense_row.get("paired_with") != factored_row["case_id"]
            or factored_row.get("paired_with") != dense_row["case_id"]
        ):
            raise ValueError(f"paired_with mismatch for dense/factored pair {key}")
        pair_count += 1
    if pair_count != expected_pairs:
        raise ValueError(
            f"expected {expected_pairs} dense/factored pairs, found {pair_count}"
        )

    mode_coverage: dict[str, dict[str, int]] = {}
    for mode in modes:
        counter: Counter[int] = Counter()
        for row in raw_rows:
            if row["reuse_mode"] == mode:
                counter.update(
                    int(item) for item in str(row["pool_slots"]).split()
                )
        mode_coverage[mode] = {str(slot): count for slot, count in sorted(counter.items())}
        expected_slots = {0} if mode == "repeated_weights" else set(range(config.pool_size))
        if set(counter) != expected_slots:
            raise ValueError(
                f"pool coverage for mode {mode!r} is {sorted(counter)}, "
                f"expected {sorted(expected_slots)}"
            )

    return {
        "valid": True,
        "timed_groups": len(raw_rows),
        "operator_executions": operator_executions,
        "matrix_multiplications": matrix_multiplications,
        "paired_dense_factored_pairs": pair_count,
        "paired_rows": pair_count * 2,
        "cases": len(case_rows),
        "unique_timed_group_keys": len(group_keys),
        "unique_case_group_keys": len(case_group_keys),
        "all_times_finite_positive": True,
        "timing_methods": sorted(mode_methods),
        "pool_coverage_by_mode": mode_coverage,
        "analytical_links_checked": len(raw_rows),
        "analytical_configuration_ids": sorted(
            {str(row["analytical_configuration_id"]) for row in raw_rows}
        ),
        "note": (
            "Matrix multiplications are scheduled products, not profiler kernel "
            "launch counts. Pool coverage is checked from recorded per-group slot sequences."
        ),
    }


def _format_value(value: object, *, digits: int | None = None) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if digits is not None:
            return f"{value:.{digits}g}"
        return f"{value:.12g}"
    return value


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    fieldnames: Sequence[str],
    *,
    digits: int | None,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(fieldnames), lineterminator="\n", extrasaction="raise"
        )
        writer.writeheader()
        for row in rows:
            missing = set(fieldnames) - set(row)
            if missing:
                raise KeyError(f"row for {path.name} missing fields: {sorted(missing)}")
            writer.writerow({key: _format_value(row[key], digits=digits) for key in fieldnames})


def write_run_outputs(
    run_dir: Path,
    metadata: Mapping[str, object],
    raw_rows: Sequence[Mapping[str, object]],
    case_rows: Sequence[Mapping[str, object]],
    comparison_rows: Sequence[Mapping[str, object]],
) -> dict[str, Path]:
    """Write metadata, raw observations and summaries without overwriting files."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metadata": run_dir / "metadata.json",
        "raw_observations": run_dir / "raw_observations.csv",
        "summary_cases": run_dir / "summary_cases.csv",
        "summary_comparisons": run_dir / "summary_comparisons.csv",
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing run outputs: {existing}")
    payload = dict(metadata)
    payload.setdefault("run_id", run_dir.name)
    paths["metadata"].write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(paths["raw_observations"], raw_rows, RAW_FIELDS, digits=None)
    _write_csv(paths["summary_cases"], case_rows, CASE_SUMMARY_FIELDS, digits=9)
    _write_csv(paths["summary_comparisons"], comparison_rows, COMPARISON_SUMMARY_FIELDS, digits=9)
    return paths


def create_run_directory(
    root: Path,
    label: str,
    *,
    now: datetime | None = None,
    token: str | None = None,
) -> Path:
    """Create a new unique run directory under an ignored artifact root.

    Raises FileExistsError rather than reusing an existing directory, so prior
    runs are never overwritten.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^a-zA-Z0-9_.-]+", "_", label).strip("_") or "run"
    timestamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attempts = 1 if token is not None else 8
    for _ in range(attempts):
        suffix = token if token is not None else secrets.token_hex(4)
        candidate = root / f"{timestamp}_{safe_label}_{suffix}"
        try:
            candidate.mkdir(parents=False, exist_ok=False)
        except FileExistsError:
            if token is not None:
                raise
            continue
        return candidate
    raise FileExistsError(f"could not create a unique run directory under {root}")


def write_json(path: Path, payload: Mapping[str, object]) -> Path:
    """Write a JSON document without overwriting an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False, default=str)
        handle.write("\n")
    return path


def _pool_policy_description(modes: Sequence[str], pool_size: int) -> str:
    labels: list[str] = []
    for mode in modes:
        labels.append(
            "repeated_single_set" if mode == "repeated_weights" else f"rotating_pool_{pool_size}"
        )
    return " + ".join(labels)


def build_dry_run_payload(
    comparisons: Sequence[ComparisonSpec] | None = None,
    config: BenchmarkConfig | None = None,
    modes: Sequence[ReuseMode] = REUSE_MODES,
    *,
    predictions_dir: Path | str | None = None,
) -> dict[str, object]:
    """Build a local dry-run plan without importing PyTorch or touching a GPU."""
    comparisons = tuple(comparisons) if comparisons is not None else pilot_comparisons()
    config = config or BenchmarkConfig()
    modes = tuple(modes)
    for mode in modes:
        if mode not in REUSE_MODES:
            raise ValueError(f"unknown reuse mode {mode!r}; expected one of {REUSE_MODES}")
    predictions = load_analytical_predictions(predictions_dir)
    schedule = build_schedule(comparisons, config, modes)
    counts = derive_counts(comparisons, config, modes)
    projection_configs = projection_configurations(comparisons)
    memory_estimates = estimate_plan_memory(comparisons, config, modes)
    peak = peak_memory_estimate(comparisons, config, modes)

    # Derive schedule totals independently from the materialized schedule.
    schedule_groups = len(schedule)
    schedule_operator_executions = sum(int(entry.repetitions) for entry in schedule)
    schedule_matrix_multiplications = sum(
        int(entry.repetitions) * int(entry.matrix_multiplications) for entry in schedule
    )
    schedule_consistent = (
        schedule_groups == counts.timed_groups
        and schedule_operator_executions == counts.operator_executions
        and schedule_matrix_multiplications == counts.matrix_multiplications
    )
    if not schedule_consistent:
        raise AssertionError("materialized schedule disagrees with derived plan counts")

    analytical_links = {
        configuration.configuration_id: predictions.get(configuration.configuration_id)
        for configuration in projection_configs
    }
    missing_links = sorted(
        config_id for config_id, value in analytical_links.items() if value is None
    )
    if missing_links:
        raise KeyError(f"missing analytical predictions for pilot configurations: {missing_links}")

    cases: list[dict[str, object]] = []
    for mode in modes:
        for comparison in comparisons:
            for path in PATHS:
                cases.append(
                    {
                        "case_id": case_id(comparison.comparison_id, mode, path),
                        "reuse_mode": mode,
                        "comparison_id": comparison.comparison_id,
                        "analytical_configuration_id": comparison.analytical_configuration_id(path),
                        "path": path,
                        "matrix_multiplications": 1 if path in ("dense", "first", "second") else 2,
                    }
                )

    paired_comparisons = [
        {
            "comparison_id": comparison.comparison_id,
            "workload_rows": comparison.workload_rows,
            "rank": comparison.rank,
            "grid": comparison.grid,
        }
        for comparison in comparisons
    ]
    unique_projections = [
        {
            "configuration_id": configuration.configuration_id,
            "variant": configuration.variant,
            "workload_rows": configuration.workload_rows,
            "rank": configuration.rank,
            "analytical_grid": analytical_links[configuration.configuration_id]["grid"],
        }
        for configuration in projection_configs
    ]
    pilot_pairs = {(comparison.workload_rows, comparison.rank) for comparison in comparisons}
    diagnostic_pairs = {
        (comparison.workload_rows, comparison.rank)
        for comparison in diagnostic_comparisons()
    }
    if pilot_pairs & diagnostic_pairs:
        raise AssertionError("diagnostic configurations must stay out of the pilot")

    rotation_example_groups = 2
    repeated_example = [
        [0] * config.repetitions for _ in range(rotation_example_groups)
    ]
    rotating_example = [
        list(group)
        for group in rotation_slots(
            rotation_example_groups,
            repetitions=config.repetitions,
            pool_size=config.pool_size,
            initial_cursor=0,
        )
    ]

    return {
        "plan_kind": "dry_run",
        "pilot": {
            "workloads": [comparison.workload_rows for comparison in comparisons],
            "ranks": sorted({comparison.rank for comparison in comparisons}),
            "in_features": comparisons[0].in_features,
            "out_features": comparisons[0].out_features,
            "bytes_per_element": comparisons[0].bytes_per_element,
            "precision": "bfloat16",
            "reuse_modes": list(modes),
        },
        "unique_projection_configuration_count": len(unique_projections),
        "paired_comparison_count": len(paired_comparisons),
        "unique_projection_configurations": unique_projections,
        "paired_comparisons": paired_comparisons,
        "diagnostic_comparisons_excluded": [
            comparison.comparison_id for comparison in diagnostic_comparisons()
        ],
        "diagnostics_in_pilot": False,
        "calibration_data": False,
        "cases": cases,
        "case_count": len(cases),
        "config": {
            "blocks": config.blocks,
            "groups_per_block": config.groups_per_block,
            "repetitions": config.repetitions,
            "warmup_executions": config.warmup_executions,
            "pool_size": config.pool_size,
            "seed": config.seed,
            "memory_budget_bytes": config.memory_budget_bytes,
        },
        "counts": counts.as_dict(),
        "schedule_consistent": schedule_consistent,
        "schedule_sha256": schedule_digest(schedule),
        "schedule_preview": schedule_preview(schedule),
        "rotation_example": {
            "pool_size": config.pool_size,
            "repetitions": config.repetitions,
            "initial_cursor": 0,
            "groups": rotation_example_groups,
            "repeated_weights": repeated_example,
            "rotating_weights": rotating_example,
        },
        "memory_estimate_peak": peak.as_dict(),
        "memory_estimates": [estimate.as_dict() for estimate in memory_estimates],
        "memory_budget_ok": peak.total_bytes <= config.memory_budget_bytes,
        "memory_exclusions": list(MEMORY_EXCLUSIONS),
        "analytical_linkage": {
            "predictions_dir": str(
                Path(predictions_dir) if predictions_dir is not None else default_analytical_dir()
            ),
            "linked_configurations": len(unique_projections),
            "all_pilot_configurations_linked": True,
        },
        "notes": [
            "Dry run only: no PyTorch, GPU, credentials or remote service is used.",
            "Diagnostic configurations are excluded from the pilot and calibration.",
            "Timed counts exclude warm-up and any optional synchronized wall timing.",
            "Rotating weights probe working-set sensitivity and do not guarantee a cold cache; caches are not cleared between observations.",
            "Actual CUDA kernel launch counts require a trace and may differ from matrix-multiplication counts.",
        ],
    }


def run_dry_run(
    output_root: Path,
    *,
    comparisons: Sequence[ComparisonSpec] | None = None,
    config: BenchmarkConfig | None = None,
    modes: Sequence[ReuseMode] = REUSE_MODES,
    predictions_dir: Path | str | None = None,
    label: str = "pilot_dry_run",
) -> tuple[Path, dict[str, object]]:
    """Write a dry-run plan payload to a new unique run directory."""
    payload = build_dry_run_payload(
        comparisons, config, modes, predictions_dir=predictions_dir
    )
    run_dir = create_run_directory(output_root, label)
    payload = {"run_id": run_dir.name, **payload}
    write_json(run_dir / "dry_run.json", payload)
    return run_dir, payload


def assemble_run_metadata(
    run_info: Mapping[str, object],
    *,
    run_id: str,
    created_utc: str,
    layout: str = LAYOUT_STRING,
) -> dict[str, object]:
    """Assemble self-contained run metadata from benchmark runner information."""
    environment = dict(run_info["environment"])  # type: ignore[arg-type]
    modes = list(run_info["reuse_modes"])  # type: ignore[arg-type]
    pool_size = int(run_info["pool_size"])  # type: ignore[arg-type]
    blocks = int(run_info["blocks"])  # type: ignore[arg-type]
    groups_per_block = int(run_info["groups_per_block"])  # type: ignore[arg-type]
    repetitions = int(run_info["repetitions"])  # type: ignore[arg-type]
    metadata: dict[str, object] = {
        "run_id": run_id,
        "created_utc": created_utc,
        "timing_mode": run_info["timing_mode"],
        "timing_method": run_info["timing_method"],
        "timing_method_description": run_info["timing_method_description"],
        "evidence_scope": run_info["evidence_scope"],
        "include_wall_timing": run_info["include_wall_timing"],
        "python_version": environment.get("python_version"),
        "platform": environment.get("platform"),
        "torch_version": environment.get("torch_version"),
        "cuda_version": environment.get("cuda_version"),
        "cudnn_version": environment.get("cudnn_version"),
        "device_name": environment.get("device_name"),
        "device_capability": environment.get("device_capability"),
        "device_total_memory_bytes": environment.get("device_total_memory_bytes"),
        "multi_processor_count": environment.get("multi_processor_count"),
        "native_bf16_supported": environment.get("native_bf16_supported"),
        "cuda_driver_version": environment.get("cuda_driver_version"),
        "nvidia_smi": environment.get("nvidia_smi"),
        "environment": environment,
        "pair": (
            "dense and complete factored paths randomized within each pair; "
            "isolated first and second products measured as separate unpaired observations"
        ),
        "stream": "current PyTorch stream (default stream); no custom streams are created",
        "cache_policy": (
            "no cache clearing between observations; rotating weights probe "
            "working-set sensitivity and do not guarantee a cold cache"
        ),
        "grouping": (
            f"{blocks} randomized paired blocks x {groups_per_block} pairs per block; "
            f"each timed group runs {repetitions} operator repetitions back-to-back; "
            "one observation is group elapsed time divided by repetitions; "
            "repetitions are not independent samples"
        ),
        "precision": run_info["precision"],
        "bytes_per_element": run_info["bytes_per_element"],
        "layout": layout,
        "weight_reuse_modes": modes,
        "pool_policy": _pool_policy_description(modes, pool_size),
        "pool_size": pool_size,
        "working_set": {
            "peak_live_tensor_estimate": run_info["peak_memory_estimate"],
            "per_comparison_mode_estimates": run_info["memory_estimates"],
            "exclusions": list(MEMORY_EXCLUSIONS),
        },
        "seed": run_info["seed"],
        "tensor_scales": run_info["tensor_scales"],
        "warmup_executions": run_info["warmup_executions"],
        "blocks": blocks,
        "groups_per_block": groups_per_block,
        "repetitions": repetitions,
        "timed_groups_per_path_per_comparison": run_info[
            "timed_groups_per_path_per_comparison"
        ],
        "counts": run_info["counts"],
        "memory_estimates": run_info["memory_estimates"],
        "memory_budget_bytes": run_info["memory_budget_bytes"],
        "memory_budget_estimate_mib": run_info["memory_budget_estimate_mib"],
        "memory_exclusions": list(MEMORY_EXCLUSIONS),
        "sanity_check": run_info["sanity_check"],
        "bf16_sanity_check": run_info.get("bf16_sanity_check"),
        "cuda_memory": run_info.get("cuda_memory"),
        "schedule_sha256": run_info["schedule_sha256"],
        "schedule_preview": run_info["schedule_preview"],
        "device": run_info["device"],
        "run_info": {
            key: value
            for key, value in run_info.items()
            if key
            not in {
                "environment",
                "memory_estimates",
                "peak_memory_estimate",
                "tensor_scales",
                "schedule_preview",
                "sanity_check",
            }
        },
    }
    return metadata
