"""Paired analysis of saved synthetic projection pilot runs.

Pure-standard-library helpers that join dense and factored raw observations on
their actual unique pair keys, compute per-execution savings and residuals
against the existing analytical Roofline predictions, and summarize isolated
paths and execution order. They do not modify saved runs or fit predictors.
Within-run quantiles are descriptive; the two weight modes are kept separate.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .benchmark_results import (
    analytical_link,
    load_analytical_predictions,
    median,
    percentile,
    validate_raw_rows,
)
from .synthetic_projection import (
    BenchmarkConfig,
    PATHS,
    build_schedule,
    pilot_comparisons,
    schedule_digest,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _execution_us(row: Mapping[str, object]) -> float:
    """Per-execution latency in microseconds from a raw or summary row."""
    if "seconds_per_rep" in row:
        return float(row["seconds_per_rep"]) * 1e6
    repetitions = int(row["repetitions"])
    if repetitions < 1:
        raise ValueError(f"invalid repetitions {repetitions}")
    return float(row["elapsed_s"]) / repetitions * 1e6


def join_dense_factored_pairs(
    raw_rows: Sequence[Mapping[str, object]],
    predictions: Mapping[str, Mapping[str, object]],
    *,
    summary_comparisons: Sequence[Mapping[str, object]] | None = None,
    reproduction_tolerance: float = 1e-6,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Join dense and complete-factored rows on (mode, comparison, block, pair).

    Returns one record per matched pair with per-execution microseconds, the
    dense-minus-factored saving, the dense/factored ratio, the zero-overhead
    nominal Roofline prediction for each path, and path/saving residuals
    (measured minus nominal). If summary rows are given, reproduces their
    median paired speedups and reports the maximum absolute discrepancy.
    """
    dense_rows: dict[tuple[str, str, int, int], Mapping[str, object]] = {}
    factored_rows: dict[tuple[str, str, int, int], Mapping[str, object]] = {}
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
        target = dense_rows if path == "dense" else factored_rows
        if key in target:
            raise ValueError(f"duplicate {path} row for pair key {key}")
        target[key] = row
    dense_keys = set(dense_rows)
    factored_keys = set(factored_rows)
    if dense_keys != factored_keys:
        missing_factored = sorted(dense_keys - factored_keys)
        missing_dense = sorted(factored_keys - dense_keys)
        raise ValueError(
            "ambiguous dense/factored pair keys: "
            f"missing factored={missing_factored[:5]}, missing dense={missing_dense[:5]}"
        )

    pairs: list[dict[str, object]] = []
    for key in sorted(dense_keys):
        mode, comparison, block, pair_index = key
        dense_row = dense_rows[key]
        factored_row = factored_rows[key]
        if (
            dense_row.get("paired_with") != factored_row["case_id"]
            or factored_row.get("paired_with") != dense_row["case_id"]
        ):
            raise ValueError(f"paired_with does not match for pair key {key}")
        if (
            int(dense_row["workload_rows"]) != int(factored_row["workload_rows"])
            or int(dense_row["rank"]) != int(factored_row["rank"])
            or str(dense_row["case_id"]) == str(factored_row["case_id"])
        ):
            raise ValueError(f"inconsistent dense/factored metadata for pair key {key}")
        dense_us = _execution_us(dense_row)
        factored_us = _execution_us(factored_row)
        dense_link = analytical_link(
            predictions, str(dense_row["analytical_configuration_id"]), "dense"
        )
        factored_link = analytical_link(
            predictions, str(factored_row["analytical_configuration_id"]), "factored"
        )
        nominal_dense_us = float(dense_link["analytical_nominal_time_us"])
        nominal_factored_us = float(factored_link["analytical_nominal_time_us"])
        nominal_saving_us = nominal_dense_us - nominal_factored_us
        saving_us = dense_us - factored_us
        pairs.append(
            {
                "reuse_mode": mode,
                "comparison_id": comparison,
                "workload_rows": int(dense_row["workload_rows"]),
                "rank": int(dense_row["rank"]),
                "block": block,
                "pair_index": pair_index,
                "dense_case_id": str(dense_row["case_id"]),
                "factored_case_id": str(factored_row["case_id"]),
                "dense_order_in_block": int(dense_row["order_in_block"]),
                "factored_order_in_block": int(factored_row["order_in_block"]),
                "dense_us": dense_us,
                "factored_us": factored_us,
                "saving_us": saving_us,
                "ratio": dense_us / factored_us,
                "nominal_dense_us": nominal_dense_us,
                "nominal_factored_us": nominal_factored_us,
                "nominal_saving_us": nominal_saving_us,
                "dense_residual_us": dense_us - nominal_dense_us,
                "factored_residual_us": factored_us - nominal_factored_us,
                "saving_residual_us": saving_us - nominal_saving_us,
                "nominal_flop_only_speedup": float(
                    factored_link["analytical_flop_only_speedup"]
                ),
                "nominal_roofline_speedup": float(
                    factored_link["analytical_nominal_roofline_speedup"]
                ),
            }
        )

    pairs.sort(
        key=lambda p: (
            int(p["workload_rows"]),
            int(p["rank"]),
            str(p["reuse_mode"]),
            int(p["block"]),
            int(p["pair_index"]),
        )
    )
    reproduction: dict[str, object] = {"checked": False, "reproduced": None}
    if summary_comparisons is not None:
        reported = {
            (str(row["reuse_mode"]), str(row["comparison_id"])): row
            for row in summary_comparisons
        }
        computed: dict[tuple[str, str], list[float]] = defaultdict(list)
        for pair in pairs:
            computed[(str(pair["reuse_mode"]), str(pair["comparison_id"]))].append(
                float(pair["ratio"])
            )
        if set(reported) != set(computed):
            raise ValueError(
                "summary comparison keys do not match paired raw keys: "
                f"missing={sorted(set(reported) - set(computed))}, "
                f"extra={sorted(set(computed) - set(reported))}"
            )
        differences: dict[str, float] = {}
        for key, values in sorted(computed.items()):
            computed_median = median(values)
            reported_median = float(reported[key]["median_paired_speedup"])
            differences[f"{key[0]}:{key[1]}"] = abs(computed_median - reported_median)
            if abs(computed_median - reported_median) > reproduction_tolerance:
                raise ValueError(
                    f"median paired speedup mismatch for {key}: "
                    f"computed={computed_median} reported={reported_median}"
                )
        max_diff = max(differences.values()) if differences else 0.0
        reproduction = {
            "checked": True,
            "reproduced": True,
            "comparison_mode_rows": len(computed),
            "max_abs_difference": max_diff,
            "tolerance": reproduction_tolerance,
        }
    return pairs, reproduction


def _quantile_summary(values: Iterable[float]) -> dict[str, float]:
    ordered = [float(value) for value in values]
    if not ordered:
        raise ValueError("cannot summarize empty values")
    return {
        "median": median(ordered),
        "p05": percentile(ordered, 0.05),
        "p95": percentile(ordered, 0.95),
        "mean": sum(ordered) / len(ordered),
        "min": min(ordered),
        "max": max(ordered),
    }


def summarize_pairs(pairs: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Median paired statistics by comparison and reuse mode (modes separate)."""
    grouped: dict[tuple[str, int, int], list[Mapping[str, object]]] = defaultdict(list)
    for pair in pairs:
        grouped[
            (str(pair["reuse_mode"]), int(pair["workload_rows"]), int(pair["rank"]))
        ].append(pair)
    summaries: list[dict[str, object]] = []
    for (mode, workload, rank) in sorted(grouped, key=lambda k: (k[2], k[1], k[0])):
        rows = grouped[(mode, workload, rank)]
        dense_values = [float(row["dense_us"]) for row in rows]
        factored_values = [float(row["factored_us"]) for row in rows]
        block_summaries: list[dict[str, object]] = []
        for block in sorted({int(row["block"]) for row in rows}):
            block_rows = [row for row in rows if int(row["block"]) == block]
            block_summaries.append(
                {
                    "block": block,
                    "n_pairs": len(block_rows),
                    "dense_median_us": median(
                        [float(row["dense_us"]) for row in block_rows]
                    ),
                    "factored_median_us": median(
                        [float(row["factored_us"]) for row in block_rows]
                    ),
                    "saving_median_us": median(
                        [float(row["saving_us"]) for row in block_rows]
                    ),
                    "ratio_median": median(
                        [float(row["ratio"]) for row in block_rows]
                    ),
                    "dense_residual_median_us": median(
                        [float(row["dense_residual_us"]) for row in block_rows]
                    ),
                    "factored_residual_median_us": median(
                        [float(row["factored_residual_us"]) for row in block_rows]
                    ),
                    "saving_residual_median_us": median(
                        [float(row["saving_residual_us"]) for row in block_rows]
                    ),
                }
            )
        dense_before = [
            row
            for row in rows
            if int(row["dense_order_in_block"]) < int(row["factored_order_in_block"])
        ]
        factored_before = [
            row
            for row in rows
            if int(row["factored_order_in_block"]) < int(row["dense_order_in_block"])
        ]
        summaries.append(
            {
                "reuse_mode": mode,
                "workload_rows": workload,
                "rank": rank,
                "comparison_id": f"M{workload}_r{rank}",
                "n_pairs": len(rows),
                "nominal_dense_us": float(rows[0]["nominal_dense_us"]),
                "nominal_factored_us": float(rows[0]["nominal_factored_us"]),
                "nominal_saving_us": float(rows[0]["nominal_saving_us"]),
                "nominal_flop_only_speedup": float(rows[0]["nominal_flop_only_speedup"]),
                "nominal_roofline_speedup": float(rows[0]["nominal_roofline_speedup"]),
                "dense_us": _quantile_summary(dense_values),
                "factored_us": _quantile_summary(factored_values),
                "saving_us": _quantile_summary(
                    [float(row["saving_us"]) for row in rows]
                ),
                "ratio": _quantile_summary([float(row["ratio"]) for row in rows]),
                "dense_residual_us": _quantile_summary(
                    [float(row["dense_residual_us"]) for row in rows]
                ),
                "factored_residual_us": _quantile_summary(
                    [float(row["factored_residual_us"]) for row in rows]
                ),
                "saving_residual_us": _quantile_summary(
                    [float(row["saving_residual_us"]) for row in rows]
                ),
                "marginal_dense_median_us": median(dense_values),
                "marginal_factored_median_us": median(factored_values),
                "difference_of_marginal_medians_us": median(dense_values)
                - median(factored_values),
                "median_paired_saving_us": median(
                    [float(row["saving_us"]) for row in rows]
                ),
                "median_paired_ratio": median([float(row["ratio"]) for row in rows]),
                "block_summaries": block_summaries,
                "order_summary": {
                    "dense_before_factored": {
                        "n_pairs": len(dense_before),
                        "dense_median_us": median(
                            [float(row["dense_us"]) for row in dense_before]
                        )
                        if dense_before
                        else None,
                        "factored_median_us": median(
                            [float(row["factored_us"]) for row in dense_before]
                        )
                        if dense_before
                        else None,
                        "ratio_median": median(
                            [float(row["ratio"]) for row in dense_before]
                        )
                        if dense_before
                        else None,
                        "saving_median_us": median(
                            [float(row["saving_us"]) for row in dense_before]
                        )
                        if dense_before
                        else None,
                    },
                    "factored_before_dense": {
                        "n_pairs": len(factored_before),
                        "dense_median_us": median(
                            [float(row["dense_us"]) for row in factored_before]
                        )
                        if factored_before
                        else None,
                        "factored_median_us": median(
                            [float(row["factored_us"]) for row in factored_before]
                        )
                        if factored_before
                        else None,
                        "ratio_median": median(
                            [float(row["ratio"]) for row in factored_before]
                        )
                        if factored_before
                        else None,
                        "saving_median_us": median(
                            [float(row["saving_us"]) for row in factored_before]
                        )
                        if factored_before
                        else None,
                    },
                },
            }
        )
    return summaries


def summarize_paths(
    raw_rows: Sequence[Mapping[str, object]],
    predictions: Mapping[str, Mapping[str, object]],
) -> list[dict[str, object]]:
    """Measured vs nominal zero-overhead Roofline residuals for every path.

    Complete factored, dense, isolated first and isolated second paths are
    summarized separately; summed isolated medians are never presented as a
    measurement of the complete factored path.
    """
    grouped: dict[tuple[str, int, int, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in raw_rows:
        path = str(row["path"])
        if path not in PATHS:
            continue
        grouped[
            (
                str(row["reuse_mode"]),
                int(row["workload_rows"]),
                int(row["rank"]),
                path,
            )
        ].append(row)
    summaries: list[dict[str, object]] = []
    for (mode, workload, rank, path) in sorted(
        grouped, key=lambda k: (k[2], k[1], k[0], PATHS.index(k[3]))
    ):
        rows = grouped[(mode, workload, rank, path)]
        configuration = (
            str(rows[0]["analytical_configuration_id"])
        )
        link = analytical_link(predictions, configuration, path)
        nominal_us = float(link["analytical_nominal_time_us"])
        measured_values = [_execution_us(row) for row in rows]
        residual_values = [value - nominal_us for value in measured_values]
        block_medians = []
        for block in sorted({int(row["block"]) for row in rows}):
            block_rows = [row for row in rows if int(row["block"]) == block]
            block_medians.append(
                {
                    "block": block,
                    "measured_median_us": median(
                        [_execution_us(row) for row in block_rows]
                    ),
                    "residual_median_us": median(
                        [_execution_us(row) - nominal_us for row in block_rows]
                    ),
                }
            )
        summaries.append(
            {
                "reuse_mode": mode,
                "workload_rows": workload,
                "rank": rank,
                "comparison_id": f"M{workload}_r{rank}",
                "path": path,
                "analytical_configuration_id": configuration,
                "nominal_zero_overhead_roofline_us": nominal_us,
                "measured_us": _quantile_summary(measured_values),
                "residual_us": _quantile_summary(residual_values),
                "block_summaries": block_medians,
            }
        )
    return summaries


def verify_schedule_and_order(
    raw_rows: Sequence[Mapping[str, object]],
    metadata: Mapping[str, object],
    *,
    comparisons: Sequence[object] | None = None,
    config: BenchmarkConfig | None = None,
) -> dict[str, object]:
    """Verify the recorded schedule digest and summarize dense time by order.

    The schedule order is reconstructed deterministically from the recorded
    seed/config/comparisons and checked against ``schedule_sha256``. Comparison
    execution order follows mode-major, comparison-minor processing; the
    recorded schedule has no wall-clock timestamps or clock/temperature
    telemetry, which is flagged as missing evidence.
    """
    comparisons = tuple(comparisons) if comparisons is not None else pilot_comparisons()
    config = config or BenchmarkConfig()
    modes = tuple(metadata.get("reuse_modes", metadata.get("weight_reuse_modes", ())))
    if not modes:
        raise ValueError("metadata does not record reuse modes")
    schedule = build_schedule(comparisons, config, modes)  # type: ignore[arg-type]
    computed_digest = schedule_digest(schedule)
    recorded_digest = str(metadata.get("schedule_sha256", ""))
    digest_matches = computed_digest == recorded_digest
    if not digest_matches:
        raise ValueError(
            f"reconstructed schedule digest {computed_digest} does not match recorded {recorded_digest}"
        )
    comparison_order = {
        comparison.comparison_id: index for index, comparison in enumerate(comparisons)
    }
    dense_by_order: list[dict[str, object]] = []
    for mode_index, mode in enumerate(modes):
        for comparison in comparisons:
            rows = [
                row
                for row in raw_rows
                if row["reuse_mode"] == mode
                and row["comparison_id"] == comparison.comparison_id
                and row["path"] == "dense"
            ]
            if not rows:
                continue
            values = [_execution_us(row) for row in rows]
            block_medians = [
                {
                    "block": block,
                    "dense_median_us": median(
                        [_execution_us(row) for row in rows if int(row["block"]) == block]
                    ),
                    "n_groups": sum(1 for row in rows if int(row["block"]) == block),
                }
                for block in sorted({int(row["block"]) for row in rows})
            ]
            dense_by_order.append(
                {
                    "reuse_mode": mode,
                    "mode_order_index": mode_index,
                    "comparison_id": comparison.comparison_id,
                    "comparison_order_index": comparison_order[comparison.comparison_id],
                    "workload_rows": comparison.workload_rows,
                    "rank": comparison.rank,
                    "n_groups": len(rows),
                    "dense_median_us": median(values),
                    "dense_p05_us": percentile(values, 0.05),
                    "dense_p95_us": percentile(values, 0.95),
                    "block_medians": block_medians,
                }
            )
    return {
        "schedule_digest_matches": True,
        "schedule_sha256": computed_digest,
        "reuse_modes": list(modes),
        "comparison_execution_order": [c.comparison_id for c in comparisons],
        "dense_by_comparison_order": dense_by_order,
        "missing_evidence": [
            "No per-group wall-clock start timestamps or GPU clock/temperature/power telemetry are recorded.",
            "Comparison order is fixed (mode-major, pilot comparison order) rather than randomized.",
            "Dense weights are seeded with the comparison ID, so different comparisons use different random weight values of the same shape.",
        ],
    }


def analyze_pilot_run(
    run_dir: Path | str,
    predictions_dir: Path | str | None = None,
) -> dict[str, object]:
    """Validate a saved pilot run and reproduce paired/residual/order findings."""
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    raw_rows = _read_csv(run_dir / "raw_observations.csv")
    summary_comparisons = _read_csv(run_dir / "summary_comparisons.csv")
    predictions = load_analytical_predictions(
        Path(predictions_dir) if predictions_dir is not None else None,
        include_diagnostic=False,
    )
    config = BenchmarkConfig(
        blocks=int(metadata["blocks"]),
        groups_per_block=int(metadata["groups_per_block"]),
        repetitions=int(metadata["repetitions"]),
        warmup_executions=int(metadata["warmup_executions"]),
        pool_size=int(metadata["pool_size"]),
        seed=int(metadata["seed"]),
        memory_budget_bytes=int(metadata["memory_budget_bytes"]),
    )
    present_pairs = {(int(row["workload_rows"]), int(row["rank"])) for row in raw_rows}
    comparisons = tuple(
        comparison
        for comparison in pilot_comparisons()
        if (comparison.workload_rows, comparison.rank) in present_pairs
    )
    modes = tuple(metadata.get("reuse_modes", metadata.get("weight_reuse_modes", ())))
    validation = validate_raw_rows(
        raw_rows,
        predictions,
        config=config,
        comparisons=comparisons,
        modes=modes,  # type: ignore[arg-type]
        timing_method=str(metadata.get("timing_method")) if metadata.get("timing_method") else None,
    )
    pairs, reproduction = join_dense_factored_pairs(
        raw_rows, predictions, summary_comparisons=summary_comparisons
    )
    pair_summaries = summarize_pairs(pairs)
    path_summaries = summarize_paths(raw_rows, predictions)
    order = verify_schedule_and_order(
        raw_rows, metadata, comparisons=comparisons, config=config
    )
    return {
        "run_dir": str(run_dir),
        "metadata": {
            "run_id": metadata.get("run_id"),
            "timing_method": metadata.get("timing_method"),
            "precision": metadata.get("precision"),
            "device": metadata.get("device"),
            "seed": metadata.get("seed"),
            "blocks": config.blocks,
            "groups_per_block": config.groups_per_block,
            "repetitions": config.repetitions,
            "pool_size": config.pool_size,
            "reuse_modes": list(modes),
            "schedule_sha256": metadata.get("schedule_sha256"),
        },
        "validation": validation,
        "pair_reproduction": reproduction,
        "n_pairs": len(pairs),
        "pair_summaries": pair_summaries,
        "path_summaries": path_summaries,
        "order_analysis": order,
    }
