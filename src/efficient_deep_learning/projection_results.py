"""Reusable empirical projection result analysis (pure standard library).

This module works with derived per-cell measurements/predictions and with raw
paired observations from the projection benchmark. It does not fit models or
change predictions: it consumes saved predictions and saved paired timings and
produces descriptive outcomes, confusion tables, H2 speedup summaries and
compact anonymized derived inputs for public regeneration.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .benchmark_results import median, percentile

MODES = ("repeated_weights", "rotating_weights")
PREDICTORS = ("flop_only", "nominal_roofline", "calibrated")
PHASES = ("primary_heldout", "diagnostic_heldout", "development")
HELD_OUT_PHASES = ("primary_heldout", "diagnostic_heldout")
STANDARD_RANKS = (512, 768, 1024, 1280, 1536)
ORIGINAL_WORKLOADS = (1, 8, 128, 512, 1024, 2048)
BLOCK_RANGE_FLAG_PCT = 5.0
NEAR_TIE_ABS_TOLERANCE = 0.02
MATERIAL_DEFECT_FLAGGED_FRACTION = 0.25
MATERIAL_DEFECT_MAX_RANGE_PCT = 30.0
BASE_FIELDS = (
    "phase",
    "reuse_mode",
    "configuration_id",
    "workload_rows",
    "rank",
    "pair_count",
    "measured_dense_us",
    "measured_factored_us",
    "measured_speedup_median",
    "measured_speedup_p05",
    "measured_speedup_p95",
    "measured_saving_median_us",
    "measured_saving_p05_us",
    "measured_saving_p95_us",
    "predicted_dense_flop_only_us",
    "predicted_factored_flop_only_us",
    "predicted_speedup_flop_only",
    "predicted_dense_nominal_roofline_us",
    "predicted_factored_nominal_roofline_us",
    "predicted_speedup_nominal_roofline",
    "predicted_dense_calibrated_us",
    "predicted_factored_calibrated_us",
    "predicted_speedup_calibrated",
)
BLOCK_FIELDS = (
    "phase",
    "reuse_mode",
    "configuration_id",
    "workload_rows",
    "rank",
    "block",
    "pair_count",
    "dense_us_median",
    "factored_us_median",
    "paired_speedup_median",
)
CALIBRATION_FIELDS = (
    "reuse_mode",
    "configuration_id",
    "workload_rows",
    "rank",
    "pair_count",
    "measured_speedup_median",
    "block_0_speedup_median",
    "block_1_speedup_median",
    "block_2_speedup_median",
    "block_3_speedup_median",
    "block_4_speedup_median",
)
FITTED_FIELDS = (
    "reuse_mode",
    "tau_us",
    "peak_tflops",
    "bandwidth_gbs",
    "objective_log_sse",
    "log_rmse",
    "converged",
    "boundary_parameters",
    "condition_number",
    "weak_identification",
    "compute_bound_count",
    "memory_bound_count",
    "n_observations",
    "dense_observations",
    "first_observations",
    "second_observations",
)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no", ""):
        return False
    raise ValueError(f"invalid boolean value {value!r}")


def _format_number(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value cannot be written: {value!r}")
        return f"{value:.12g}"
    if value is None:
        return ""
    return str(value)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            missing = set(fieldnames) - set(row)
            if missing:
                raise KeyError(f"row missing fields {sorted(missing)} for {path.name}")
            writer.writerow({key: _format_number(row[key]) for key in fieldnames})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _parse_raw_observations(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in _read_csv(path):
        path_name = raw.get("path", "")
        if path_name not in ("dense", "factored"):
            continue
        try:
            seconds_per_rep = float(raw["seconds_per_rep"])
            block = int(raw["block"])
            pair_index = int(raw["pair_index"])
            workload_rows = int(raw["workload_rows"])
            rank = int(raw["rank"])
            repetitions = int(raw["repetitions"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed raw observation row in {path}: {raw!r}") from exc
        if not (math.isfinite(seconds_per_rep) and seconds_per_rep > 0.0):
            raise ValueError(f"non-finite or non-positive seconds_per_rep in {path}")
        rows.append(
            {
                "path": path_name,
                "reuse_mode": str(raw["reuse_mode"]),
                "comparison_id": str(raw["comparison_id"]),
                "case_id": str(raw.get("case_id", "")),
                "paired_with": str(raw.get("paired_with", "")),
                "workload_rows": workload_rows,
                "rank": rank,
                "block": block,
                "pair_index": pair_index,
                "seconds_per_rep": seconds_per_rep,
                "repetitions": repetitions,
                "timing_method": str(raw.get("timing_method", "")),
                "device": str(raw.get("device", "")),
                "precision": str(raw.get("precision", "")),
            }
        )
    if not rows:
        raise ValueError(f"no dense/factored observations found in {path}")
    return rows


def summarize_paired_observations(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    phase: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join dense/factored observations by pair key and summarize per cell/block.

    Returns ``(cells, block_rows)``. Every saved timed pair must be complete;
    incomplete or duplicated dense/factored pair keys raise ValueError.
    """
    if phase not in ("calibration",) + PHASES:
        raise ValueError(f"unknown phase {phase!r}")
    paired: dict[tuple[str, str, int, int], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in raw_rows:
        key = (
            str(row["reuse_mode"]),
            str(row["comparison_id"]),
            int(row["block"]),
            int(row["pair_index"]),
        )
        path_name = str(row["path"])
        if path_name in paired[key]:
            raise ValueError(f"duplicate {path_name} row for pair {key}")
        paired[key][path_name] = row
    for key, entries in paired.items():
        if set(entries) != {"dense", "factored"}:
            raise ValueError(f"incomplete dense/factored pair {key}: {sorted(entries)}")
        dense = entries["dense"]
        factored = entries["factored"]
        if dense.get("paired_with") and dense["paired_with"] != factored.get("case_id"):
            raise ValueError(f"paired_with mismatch for pair {key}")
        if factored.get("paired_with") and factored["paired_with"] != dense.get("case_id"):
            raise ValueError(f"paired_with mismatch for pair {key}")
        if dense["workload_rows"] != factored["workload_rows"] or dense["rank"] != factored["rank"]:
            raise ValueError(f"workload/rank mismatch for pair {key}")

    cells: dict[tuple[str, str], dict[str, Any]] = {}
    for (mode, comparison_id, block, pair_index), entries in paired.items():
        dense = entries["dense"]
        factored = entries["factored"]
        dense_us = float(dense["seconds_per_rep"]) * 1e6
        factored_us = float(factored["seconds_per_rep"]) * 1e6
        key = (mode, comparison_id)
        cell = cells.setdefault(
            key,
            {
                "phase": phase,
                "reuse_mode": mode,
                "configuration_id": comparison_id,
                "workload_rows": int(dense["workload_rows"]),
                "rank": int(dense["rank"]),
                "records": [],
            },
        )
        if cell["workload_rows"] != int(dense["workload_rows"]) or cell["rank"] != int(dense["rank"]):
            raise ValueError(f"inconsistent workload/rank inside cell {key}")
        cell["records"].append(
            {
                "block": int(block),
                "pair_index": int(pair_index),
                "dense_us": dense_us,
                "factored_us": factored_us,
                "speedup": dense_us / factored_us,
                "saving_us": dense_us - factored_us,
            }
        )

    cell_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    for (mode, comparison_id) in sorted(
        cells, key=lambda k: (k[0], cells[k]["workload_rows"], cells[k]["rank"], k[1])
    ):
        cell = cells[(mode, comparison_id)]
        records = cell["records"]
        speedups = [record["speedup"] for record in records]
        savings = [record["saving_us"] for record in records]
        dense_values = [record["dense_us"] for record in records]
        factored_values = [record["factored_us"] for record in records]
        speedup_med = median(speedups)
        cell_rows.append(
            {
                "phase": phase,
                "reuse_mode": mode,
                "configuration_id": comparison_id,
                "workload_rows": cell["workload_rows"],
                "rank": cell["rank"],
                "pair_count": len(records),
                "measured_dense_us": median(dense_values),
                "measured_factored_us": median(factored_values),
                "measured_speedup_median": speedup_med,
                "measured_speedup_p05": percentile(speedups, 0.05),
                "measured_speedup_p95": percentile(speedups, 0.95),
                "measured_saving_median_us": median(savings),
                "measured_saving_p05_us": percentile(savings, 0.05),
                "measured_saving_p95_us": percentile(savings, 0.95),
            }
        )
        by_block: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            by_block[record["block"]].append(record)
        for block in sorted(by_block):
            block_records = by_block[block]
            block_rows.append(
                {
                    "phase": phase,
                    "reuse_mode": mode,
                    "configuration_id": comparison_id,
                    "workload_rows": cell["workload_rows"],
                    "rank": cell["rank"],
                    "block": block,
                    "pair_count": len(block_records),
                    "dense_us_median": median([r["dense_us"] for r in block_records]),
                    "factored_us_median": median([r["factored_us"] for r in block_records]),
                    "paired_speedup_median": median([r["speedup"] for r in block_records]),
                }
            )
    return cell_rows, block_rows


def _prediction_entry_map(predictions_payload: Mapping[str, Any]) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    entries = predictions_payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError("predictions payload must contain an 'entries' list")
    mapped: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for entry in entries:
        key = (str(entry["phase"]), str(entry["reuse_mode"]), str(entry["comparison_id"]))
        if key in mapped:
            raise ValueError(f"duplicate prediction entry {key}")
        mapped[key] = entry
    return mapped


def attach_saved_predictions(
    cells: Sequence[Mapping[str, Any]],
    predictions_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    entries = _prediction_entry_map(predictions_payload)
    enriched: list[dict[str, Any]] = []
    for cell in cells:
        key = (str(cell["phase"]), str(cell["reuse_mode"]), str(cell["configuration_id"]))
        if key not in entries:
            raise KeyError(f"missing saved prediction for {key}")
        entry = entries[key]
        paths = entry["paths"]
        speedups = entry["speedups"]
        row = dict(cell)
        for predictor in PREDICTORS:
            row[f"predicted_dense_{predictor}_us"] = float(paths["dense"][f"{predictor}_us"])
            row[f"predicted_factored_{predictor}_us"] = float(paths["factored"][f"{predictor}_us"])
            row[f"predicted_speedup_{predictor}"] = float(speedups[predictor])
        enriched.append(row)
    return enriched


def derive_cells_from_run(raw_run_dir: Path | str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read saved raw observations/predictions and return derived cells, blocks, calibration cells."""
    root = Path(raw_run_dir)
    predictions_payload = json.loads((root / "predictions.json").read_text(encoding="utf-8"))
    all_cells: list[dict[str, Any]] = []
    all_blocks: list[dict[str, Any]] = []
    for phase in PHASES:
        raw_path = root / phase / "raw_observations.csv"
        if not raw_path.is_file():
            raise FileNotFoundError(f"missing raw observations: {raw_path}")
        raw_rows = _parse_raw_observations(raw_path)
        cells, blocks = summarize_paired_observations(raw_rows, phase=phase)
        cells = attach_saved_predictions(cells, predictions_payload)
        all_cells.extend(cells)
        all_blocks.extend(blocks)
    calibration_raw_path = root / "calibration" / "raw_observations.csv"
    if calibration_raw_path.is_file():
        calibration_raw = _parse_raw_observations(calibration_raw_path)
        calibration_cells, _ = summarize_paired_observations(calibration_raw, phase="calibration")
    else:
        calibration_cells = []
    return all_cells, all_blocks, calibration_cells


def derive_fitted_parameters(raw_run_dir: Path | str) -> list[dict[str, Any]]:
    path = Path(raw_run_dir) / "fitted_parameters.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing fitted parameters: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for mode in MODES:
        fit = payload["fits"][mode]
        params = fit["params"]
        ident = fit["identifiability"]
        conv = fit["convergence"]
        regimes = fit["regime_coverage"]
        counts = fit["counts_by_path"]
        rows.append(
            {
                "reuse_mode": mode,
                "tau_us": float(params["tau_us"]),
                "peak_tflops": float(params["peak_tflops"]),
                "bandwidth_gbs": float(params["bandwidth_gbs"]),
                "objective_log_sse": float(fit["objective_log_sse"]),
                "log_rmse": float(fit["log_rmse"]),
                "converged": bool(conv["converged"]),
                "boundary_parameters": ";".join(fit.get("boundary_parameters", [])),
                "condition_number": (
                    float(ident["condition_number"])
                    if ident.get("condition_number") is not None
                    else None
                ),
                "weak_identification": bool(ident["weak_identification"]),
                "compute_bound_count": int(regimes["compute_bound_count"]),
                "memory_bound_count": int(regimes["memory_bound_count"]),
                "n_observations": int(fit["n_observations"]),
                "dense_observations": int(counts.get("dense", 0)),
                "first_observations": int(counts.get("first", 0)),
                "second_observations": int(counts.get("second", 0)),
            }
        )
    return rows


def derive_study_metadata(raw_run_dir: Path | str) -> dict[str, Any]:
    """Build compact anonymized study description (no run IDs, paths or accounts)."""
    root = Path(raw_run_dir)
    metadata_path = root / "study_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    preflight = metadata.get("preflight", {})
    gpu = preflight.get("gpu_check", {}) if isinstance(preflight, Mapping) else {}
    environment = metadata.get("environment", {}) if isinstance(metadata, Mapping) else {}
    config = metadata.get("config", {}) if isinstance(metadata, Mapping) else {}
    return {
        "study": "Empirical projection latency calibration and held-out evaluation",
        "device": {
            "name": str(gpu.get("device_name", "NVIDIA A10")),
            "compute_capability": str(gpu.get("device_capability", "8.6")),
            "multiprocessor_count": int(gpu.get("multi_processor_count", 72)),
            "native_bfloat16": bool(gpu.get("native_bf16_supported", True)),
        },
        "software": {
            "torch": str(environment.get("torch_version", "2.16.0+cu132")),
            "cuda": str(environment.get("cuda_version", "13.2")),
            "cudnn": int(environment.get("cudnn_version", 92801)),
        },
        "precision": "bfloat16",
        "bytes_per_element": 2,
        "in_features": 2048,
        "out_features": 8192,
        "layout": "X[M,K], stored linear weight W.T[N,K]; dense X@W.T; factored (X@A.T)@B.T",
        "reuse_modes": list(MODES),
        "predictors": list(PREDICTORS),
        "model": "T_us = tau_us + max(F/(peak_tflops*1e6), Q/(bandwidth_gbs*1e3))",
        "fit_scope": "calibration-only dense/isolated-first/isolated-second path medians; fitted rates are effective model parameters, not physical measurements",
        "timing": {
            "method": "CUDA events",
            "blocks": int(config.get("blocks", 5)),
            "groups_per_block": int(config.get("groups_per_block", 20)),
            "repetitions_per_group": int(config.get("repetitions", 10)),
            "warmup_executions_per_path": int(config.get("warmup_executions", 20)),
            "pool_size": int(config.get("pool_size", 8)),
            "profiling": False,
            "wall_timing": False,
        },
        "splits": {
            "calibration": {
                "workload_rows": [4, 32, 64, 192, 320, 384, 768, 1536],
                "ranks": [512, 768, 1024, 1280, 1536],
                "paths": ["dense", "factored", "first", "second"],
            },
            "primary_heldout": {
                "workload_rows": [8, 512, 2048],
                "ranks": [512, 768, 1024, 1280, 1536],
                "paths": ["dense", "factored"],
            },
            "diagnostic_heldout": {
                "workload_rows": [224, 256],
                "ranks": [512, 1600],
                "paths": ["dense", "factored"],
            },
            "development": {
                "workload_rows": [1, 128, 1024],
                "ranks": [512, 768, 1024, 1280, 1536],
                "paths": ["dense", "factored"],
            },
        },
        "calibration_stability_rules": {
            "block_range_flag_pct": BLOCK_RANGE_FLAG_PCT,
            "material_defect_flagged_fraction_above": MATERIAL_DEFECT_FLAGGED_FRACTION,
            "material_defect_max_block_range_pct": MATERIAL_DEFECT_MAX_RANGE_PCT,
        },
    }


def write_derived_data(raw_run_dir: Path | str, data_dir: Path | str) -> dict[str, Any]:
    """Write anonymized compact derived inputs from a saved raw run directory."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    cells, blocks, calibration_cells = derive_cells_from_run(raw_run_dir)
    fitted = derive_fitted_parameters(raw_run_dir)
    study = derive_study_metadata(raw_run_dir)

    _write_csv(data_path / "cells.csv", BASE_FIELDS, cells)
    _write_csv(data_path / "block_medians.csv", BLOCK_FIELDS, blocks)
    _write_csv(data_path / "fitted_parameters.csv", FITTED_FIELDS, fitted)

    calibration_rows: list[dict[str, Any]] = []
    # Calibration block medians are recomputed from the raw calibration observations
    # for the compact wide table (five blocks in this study).
    calibration_raw_path = Path(raw_run_dir) / "calibration" / "raw_observations.csv"
    if calibration_raw_path.is_file():
        calibration_raw = _parse_raw_observations(calibration_raw_path)
        _, cal_blocks = summarize_paired_observations(calibration_raw, phase="calibration")
        grouped_blocks: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        meta: dict[tuple[str, str], Mapping[str, Any]] = {}
        for block_row in cal_blocks:
            key = (block_row["reuse_mode"], block_row["configuration_id"])
            grouped_blocks[key][int(block_row["block"])] = float(block_row["paired_speedup_median"])
            pair_counts[key] += int(block_row["pair_count"])
            meta[key] = block_row
        for cell in calibration_cells:
            key = (cell["reuse_mode"], cell["configuration_id"])
            block_map = grouped_blocks.get(key, {})
            row = {
                "reuse_mode": cell["reuse_mode"],
                "configuration_id": cell["configuration_id"],
                "workload_rows": cell["workload_rows"],
                "rank": cell["rank"],
                "pair_count": pair_counts.get(key, cell["pair_count"]),
                "measured_speedup_median": cell["measured_speedup_median"],
            }
            for block in range(5):
                row[f"block_{block}_speedup_median"] = block_map.get(block)
            calibration_rows.append(row)
    _write_csv(data_path / "calibration_contexts.csv", CALIBRATION_FIELDS, calibration_rows)
    (data_path / "study.json").write_text(
        json.dumps(study, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {
        "cells": len(cells),
        "blocks": len(blocks),
        "calibration_contexts": len(calibration_rows),
        "fitted_modes": len(fitted),
    }


# ---------------------------------------------------------------------------
# Offline summaries from derived inputs
# ---------------------------------------------------------------------------


def load_cells(data_dir: Path | str) -> list[dict[str, Any]]:
    """Read derived cells.csv into typed dictionaries for offline summaries."""
    return _read_cells(Path(data_dir))


def load_block_medians(data_dir: Path | str) -> list[dict[str, Any]]:
    """Read derived block_medians.csv into typed dictionaries."""
    return _read_block_medians(Path(data_dir))


def _read_cells(data_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in _read_csv(data_dir / "cells.csv"):
        row: dict[str, Any] = {}
        for key, value in raw.items():
            if key in ("phase", "reuse_mode", "configuration_id"):
                row[key] = value
            elif key in ("workload_rows", "rank", "pair_count"):
                row[key] = int(value)
            else:
                row[key] = float(value)
        rows.append(row)
    return rows


def _read_block_medians(data_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in _read_csv(data_dir / "block_medians.csv"):
        rows.append(
            {
                "phase": raw["phase"],
                "reuse_mode": raw["reuse_mode"],
                "configuration_id": raw["configuration_id"],
                "workload_rows": int(raw["workload_rows"]),
                "rank": int(raw["rank"]),
                "block": int(raw["block"]),
                "pair_count": int(raw["pair_count"]),
                "dense_us_median": float(raw["dense_us_median"]),
                "factored_us_median": float(raw["factored_us_median"]),
                "paired_speedup_median": float(raw["paired_speedup_median"]),
            }
        )
    return rows


def _block_summary_by_cell(block_rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str], list[Mapping[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in block_rows:
        key = (str(row["phase"]), str(row["reuse_mode"]), str(row["configuration_id"]))
        grouped[key].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda item: int(item["block"]))
    return grouped


def _block_stats(
    block_values: Sequence[float], overall_speedup: float
) -> dict[str, Any]:
    if not block_values:
        raise ValueError("at least one block median is required")
    block_min = min(block_values)
    block_max = max(block_values)
    range_pct = 100.0 * (block_max - block_min) / overall_speedup
    max_deviation_pct = 100.0 * max(abs(v - overall_speedup) for v in block_values) / overall_speedup
    straddles = block_min < 1.0 < block_max
    exceeds = range_pct > BLOCK_RANGE_FLAG_PCT
    near_tie_median = abs(overall_speedup - 1.0) <= NEAR_TIE_ABS_TOLERANCE
    near_tie = near_tie_median or straddles
    reasons = []
    if near_tie_median:
        reasons.append("median within 2% of 1")
    if straddles:
        reasons.append("block medians straddle 1")
    return {
        "block_0_speedup_median": block_values[0] if len(block_values) > 0 else None,
        "block_1_speedup_median": block_values[1] if len(block_values) > 1 else None,
        "block_2_speedup_median": block_values[2] if len(block_values) > 2 else None,
        "block_3_speedup_median": block_values[3] if len(block_values) > 3 else None,
        "block_4_speedup_median": block_values[4] if len(block_values) > 4 else None,
        "block_speedup_min": block_min,
        "block_speedup_max": block_max,
        "block_range_pct": range_pct,
        "block_max_deviation_pct": max_deviation_pct,
        "block_range_straddles_unity": straddles,
        "block_range_exceeds_5pct": exceeds,
        "near_tie": near_tie,
        "near_tie_basis": "; ".join(reasons),
    }


def _enrich_cells_with_blocks(
    cells: Sequence[Mapping[str, Any]], block_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    grouped = _block_summary_by_cell(block_rows)
    enriched: list[dict[str, Any]] = []
    for cell in cells:
        key = (str(cell["phase"]), str(cell["reuse_mode"]), str(cell["configuration_id"]))
        blocks = grouped.get(key)
        if not blocks:
            raise ValueError(f"missing block medians for {key}")
        block_values = [float(row["paired_speedup_median"]) for row in blocks]
        stats = _block_stats(block_values, float(cell["measured_speedup_median"]))
        row = dict(cell)
        row.update(stats)
        enriched.append(row)
    return enriched


def compute_performance_scores(cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute held-out metrics separately for primary and diagnostic phases."""
    results: list[dict[str, Any]] = []
    for phase in HELD_OUT_PHASES:
        phase_cells = [cell for cell in cells if cell["phase"] == phase]
        for mode in MODES:
            mode_cells = [cell for cell in phase_cells if cell["reuse_mode"] == mode]
            if not mode_cells:
                raise ValueError(f"no cells for {phase}/{mode}")
            n_shapes = len(mode_cells)
            actual_gains = sum(1 for cell in mode_cells if cell["measured_speedup_median"] > 1.0)
            actual_ties = sum(1 for cell in mode_cells if cell["measured_speedup_median"] == 1.0)
            actual_non_gains = n_shapes - actual_gains
            prevalence = actual_gains / n_shapes
            unique_workloads = sorted({int(cell["workload_rows"]) for cell in mode_cells})
            dense_unique_label = ";".join(str(m) for m in unique_workloads)
            unique_dense_measured = {}
            for workload in unique_workloads:
                values = [
                    float(cell["measured_dense_us"])
                    for cell in mode_cells
                    if int(cell["workload_rows"]) == workload
                ]
                unique_dense_measured[workload] = median(values)
            for predictor in PREDICTORS:
                tp = fp = tn = fn = 0
                predicted_gains = 0
                factored_apes: list[float] = []
                speedup_apes: list[float] = []
                dense_apes: list[float] = []
                factored_residuals: list[float] = []
                for cell in mode_cells:
                    measured_speed = float(cell["measured_speedup_median"])
                    predicted_speed = float(cell[f"predicted_speedup_{predictor}"])
                    actual_positive = measured_speed > 1.0
                    predicted_positive = predicted_speed > 1.0
                    if actual_positive and predicted_positive:
                        tp += 1
                    elif not actual_positive and predicted_positive:
                        fp += 1
                    elif not actual_positive and not predicted_positive:
                        tn += 1
                    else:
                        fn += 1
                    predicted_gains += int(predicted_positive)
                    measured_f = float(cell["measured_factored_us"])
                    predicted_f = float(cell[f"predicted_factored_{predictor}_us"])
                    measured_d = float(cell["measured_dense_us"])
                    predicted_d = float(cell[f"predicted_dense_{predictor}_us"])
                    factored_apes.append(abs(predicted_f - measured_f) / measured_f * 100.0)
                    speedup_apes.append(abs(predicted_speed - measured_speed) / measured_speed * 100.0)
                    factored_residuals.append(predicted_f - measured_f)
                dense_residuals: list[float] = []
                for workload in unique_workloads:
                    workload_cells = [
                        cell for cell in mode_cells if int(cell["workload_rows"]) == workload
                    ]
                    measured_dense = unique_dense_measured[workload]
                    predicted_dense_values = [
                        float(cell[f"predicted_dense_{predictor}_us"]) for cell in workload_cells
                    ]
                    if max(predicted_dense_values) - min(predicted_dense_values) > 1e-8:
                        raise ValueError(
                            f"dense prediction differs across ranks for {phase}/{mode}/M={workload}"
                        )
                    dense_residual = predicted_dense_values[0] - measured_dense
                    dense_residuals.append(dense_residual)
                    dense_apes.append(
                        abs(dense_residual) / measured_dense * 100.0
                    )
                direction_accuracy = (tp + tn) / n_shapes
                if (tp + fn) > 0 and (tn + fp) > 0:
                    balanced_accuracy = 0.5 * (
                        tp / (tp + fn) + tn / (tn + fp)
                    )
                else:
                    balanced_accuracy = None
                results.append(
                    {
                        "phase": phase,
                        "reuse_mode": mode,
                        "predictor": predictor,
                        "n_shapes": n_shapes,
                        "actual_gains": actual_gains,
                        "actual_non_gains": actual_non_gains,
                        "actual_ties": actual_ties,
                        "prevalence": prevalence,
                        "always_gain_accuracy": prevalence,
                        "predicted_gains": predicted_gains,
                        "predicted_losses": n_shapes - predicted_gains,
                        "direction_accuracy": direction_accuracy,
                        "balanced_accuracy": balanced_accuracy,
                        "tp": tp,
                        "fp": fp,
                        "tn": tn,
                        "fn": fn,
                        "factored_latency_MdAPE_pct": median(factored_apes),
                        "factored_latency_MAPE_pct": sum(factored_apes) / len(factored_apes),
                        "factored_latency_max_APE_pct": max(factored_apes),
                        "dense_latency_unique_M": dense_unique_label,
                        "dense_latency_MdAPE_pct": median(dense_apes),
                        "dense_latency_MAPE_pct": sum(dense_apes) / len(dense_apes),
                        "dense_latency_max_APE_pct": max(dense_apes),
                        "speedup_MdAPE_pct": median(speedup_apes),
                        "speedup_MAPE_pct": sum(speedup_apes) / len(speedup_apes),
                        "speedup_max_APE_pct": max(speedup_apes),
                        "factored_residual_median_us": median(factored_residuals),
                        "dense_residual_median_us": median(dense_residuals),
                    }
                )
    return results


def classification_errors(cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for cell in cells:
        if cell["phase"] not in HELD_OUT_PHASES:
            continue
        measured = float(cell["measured_speedup_median"])
        actual_positive = measured > 1.0
        for predictor in PREDICTORS:
            predicted = float(cell[f"predicted_speedup_{predictor}"])
            predicted_positive = predicted > 1.0
            if actual_positive == predicted_positive:
                continue
            errors.append(
                {
                    "phase": cell["phase"],
                    "reuse_mode": cell["reuse_mode"],
                    "predictor": predictor,
                    "workload_rows": int(cell["workload_rows"]),
                    "rank": int(cell["rank"]),
                    "configuration_id": cell["configuration_id"],
                    "actual_speedup_median": measured,
                    "actual_positive": actual_positive,
                    "predicted_speedup": predicted,
                    "error_type": "FP" if predicted_positive else "FN",
                    "near_tie": bool(cell.get("near_tie", False)),
                }
            )
    errors.sort(
        key=lambda row: (
            row["phase"],
            row["reuse_mode"],
            row["predictor"],
            int(row["workload_rows"]),
            int(row["rank"]),
        )
    )
    return errors


def compute_h2_tables(
    cells: Sequence[Mapping[str, Any]],
    block_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return H2 per-M/rank speedup rows and per-M/mode summary rows."""
    enriched = _enrich_cells_with_blocks(cells, block_rows)
    by_key = {
        (str(cell["phase"]), str(cell["reuse_mode"]), int(cell["workload_rows"]), int(cell["rank"])): cell
        for cell in enriched
    }
    speedup_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for mode in MODES:
        for workload in ORIGINAL_WORKLOADS:
            candidates = [
                cell
                for cell in enriched
                if cell["reuse_mode"] == mode
                and int(cell["workload_rows"]) == workload
                and cell["phase"] in ("development", "primary_heldout")
            ]
            if len(candidates) != len(STANDARD_RANKS):
                raise ValueError(
                    f"expected five standard-rank cells for M={workload}/{mode}, found {len(candidates)}"
                )
            ranks_map = {int(cell["rank"]): cell for cell in candidates}
            if set(ranks_map) != set(STANDARD_RANKS):
                raise ValueError(
                    f"unexpected ranks for M={workload}/{mode}: {sorted(ranks_map)}"
                )
            phase_values = {cell["phase"] for cell in candidates}
            if len(phase_values) != 1:
                raise ValueError(f"mixed phases for M={workload}/{mode}: {phase_values}")
            phase = next(iter(phase_values))
            split_role = "development" if phase == "development" else "primary_heldout"
            signs: list[str] = []
            for rank in STANDARD_RANKS:
                cell = ranks_map[rank]
                speedup = float(cell["measured_speedup_median"])
                positive = speedup > 1.0
                signs.append("+" if positive else "-")
                speedup_rows.append(
                    {
                        "split_role": split_role,
                        "phase": phase,
                        "reuse_mode": mode,
                        "workload_rows": workload,
                        "rank": rank,
                        "measured_speedup_median": speedup,
                        "measured_speedup_p05": float(cell["measured_speedup_p05"]),
                        "measured_speedup_p95": float(cell["measured_speedup_p95"]),
                        "measured_saving_median_us": float(cell["measured_saving_median_us"]),
                        "block_0_speedup_median": cell["block_0_speedup_median"],
                        "block_1_speedup_median": cell["block_1_speedup_median"],
                        "block_2_speedup_median": cell["block_2_speedup_median"],
                        "block_3_speedup_median": cell["block_3_speedup_median"],
                        "block_4_speedup_median": cell["block_4_speedup_median"],
                        "block_speedup_min": cell["block_speedup_min"],
                        "block_speedup_max": cell["block_speedup_max"],
                        "block_range_pct": cell["block_range_pct"],
                        "block_range_straddles_unity": cell["block_range_straddles_unity"],
                        "block_range_exceeds_5pct": cell["block_range_exceeds_5pct"],
                        "near_tie": cell["near_tie"],
                        "positive_gt_one": positive,
                    }
                )
            winning_ranks = [rank for rank in STANDARD_RANKS if ranks_map[rank]["measured_speedup_median"] > 1.0]
            crossing_intervals = []
            for left_index in range(len(STANDARD_RANKS) - 1):
                if signs[left_index] != signs[left_index + 1]:
                    crossing_intervals.append(
                        f"{STANDARD_RANKS[left_index]}-{STANDARD_RANKS[left_index + 1]}"
                    )
            speedup_sequence = [float(ranks_map[rank]["measured_speedup_median"]) for rank in STANDARD_RANKS]
            decreasing = all(
                speedup_sequence[i] > speedup_sequence[i + 1]
                for i in range(len(speedup_sequence) - 1)
            )
            summary_rows.append(
                {
                    "split_role": split_role,
                    "phase": phase,
                    "reuse_mode": mode,
                    "workload_rows": workload,
                    "signs_by_rank_512_768_1024_1280_1536": "".join(signs),
                    "largest_tested_rank_gt_one": max(winning_ranks) if winning_ranks else None,
                    "all_tested_ranks_gt_one": len(winning_ranks) == len(STANDARD_RANKS),
                    "no_tested_rank_gt_one": len(winning_ranks) == 0,
                    "crossing_intervals": ";".join(crossing_intervals),
                    "crossing_count": len(crossing_intervals),
                    "speedup_monotone_decreasing": decreasing,
                    "near_tie_ranks": ";".join(
                        str(rank)
                        for rank in STANDARD_RANKS
                        if ranks_map[rank]["near_tie"]
                    ),
                }
            )
    return speedup_rows, summary_rows


def compute_paired_savings_summary(cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for phase in ("primary_heldout", "diagnostic_heldout", "development"):
        for mode in MODES:
            selected = [
                cell
                for cell in cells
                if cell["phase"] == phase and cell["reuse_mode"] == mode
            ]
            if not selected:
                continue
            ordered = sorted(selected, key=lambda cell: float(cell["measured_saving_median_us"]))
            savings = [float(cell["measured_saving_median_us"]) for cell in selected]
            rows.append(
                {
                    "phase": phase,
                    "reuse_mode": mode,
                    "n_cells": len(selected),
                    "median_of_cell_median_paired_saving_us": median(savings),
                    "min_cell_median_paired_saving_us": min(savings),
                    "min_cell": ordered[0]["configuration_id"],
                    "max_cell_median_paired_saving_us": max(savings),
                    "max_cell": ordered[-1]["configuration_id"],
                    "negative_cells": sum(1 for value in savings if value < 0.0),
                    "not_gain_or_tie_cells": sum(
                        1
                        for cell in selected
                        if float(cell["measured_speedup_median"]) <= 1.0
                    ),
                }
            )
    return rows


def compute_calibration_stability(calibration_contexts: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not calibration_contexts:
        return [], []
    def summarize(group_rows: Sequence[Mapping[str, Any]], group: str) -> dict[str, Any]:
        ranges = []
        flagged = []
        for row in group_rows:
            speedup = float(row["measured_speedup_median"])
            block_values = [
                float(row[f"block_{block}_speedup_median"])
                for block in range(5)
                if row.get(f"block_{block}_speedup_median") not in (None, "")
            ]
            stats = _block_stats(block_values, speedup)
            ranges.append(stats["block_range_pct"])
            if stats["block_range_exceeds_5pct"]:
                flagged.append(
                    {
                        "reuse_mode": row["reuse_mode"],
                        "configuration_id": row["configuration_id"],
                        "workload_rows": int(row["workload_rows"]),
                        "rank": int(row["rank"]),
                        "measured_speedup_median": speedup,
                        "block_range_pct": stats["block_range_pct"],
                        "block_max_deviation_pct": stats["block_max_deviation_pct"],
                        "block_0_speedup_median": stats["block_0_speedup_median"],
                        "block_1_speedup_median": stats["block_1_speedup_median"],
                        "block_2_speedup_median": stats["block_2_speedup_median"],
                        "block_3_speedup_median": stats["block_3_speedup_median"],
                        "block_4_speedup_median": stats["block_4_speedup_median"],
                    }
                )
        flagged_count = len(flagged)
        flagged_fraction = flagged_count / len(ranges)
        max_range = max(ranges)
        material_defect = (
            flagged_fraction > MATERIAL_DEFECT_FLAGGED_FRACTION
            or max_range > MATERIAL_DEFECT_MAX_RANGE_PCT
        )
        if not flagged:
            pattern = "none"
        elif material_defect:
            pattern = "widespread"
        else:
            pattern = "isolated"
        return {
            "group": group,
            "context_count": len(ranges),
            "flagged_count": flagged_count,
            "flagged_fraction": flagged_fraction,
            "median_block_range_pct": median(ranges),
            "p95_block_range_pct": percentile(ranges, 0.95),
            "max_block_range_pct": max_range,
            "material_defect": material_defect,
            "instability_pattern": pattern,
        }
    summary = [summarize(calibration_contexts, "overall")]
    flagged_all: list[dict[str, Any]] = []
    by_mode: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in calibration_contexts:
        by_mode[str(row["reuse_mode"])].append(row)
    for mode in MODES:
        if mode in by_mode:
            summary.append(summarize(by_mode[mode], mode))
            # Recompute flagged rows for this mode (same rule).
            for row in by_mode[mode]:
                block_values = [
                    float(row[f"block_{block}_speedup_median"])
                    for block in range(5)
                    if row.get(f"block_{block}_speedup_median") not in (None, "")
                ]
                stats = _block_stats(block_values, float(row["measured_speedup_median"]))
                if stats["block_range_exceeds_5pct"]:
                    flagged_all.append(
                        {
                            "reuse_mode": row["reuse_mode"],
                            "configuration_id": row["configuration_id"],
                            "workload_rows": int(row["workload_rows"]),
                            "rank": int(row["rank"]),
                            "measured_speedup_median": float(row["measured_speedup_median"]),
                            "block_range_pct": stats["block_range_pct"],
                            "block_max_deviation_pct": stats["block_max_deviation_pct"],
                            "block_0_speedup_median": stats["block_0_speedup_median"],
                            "block_1_speedup_median": stats["block_1_speedup_median"],
                            "block_2_speedup_median": stats["block_2_speedup_median"],
                            "block_3_speedup_median": stats["block_3_speedup_median"],
                            "block_4_speedup_median": stats["block_4_speedup_median"],
                        }
                    )
    return summary, flagged_all


def write_public_outputs(data_dir: Path | str, results_dir: Path | str) -> dict[str, Any]:
    """Generate compact public tables offline from anonymized derived inputs only."""
    data_path = Path(data_dir)
    results_path = Path(results_dir)
    table_dir = results_path / "tables"
    figure_dir = results_path / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    cells = _read_cells(data_path)
    block_rows = _read_block_medians(data_path)
    enriched = _enrich_cells_with_blocks(cells, block_rows)

    for phase, filename in (
        ("primary_heldout", "primary_outcomes.csv"),
        ("diagnostic_heldout", "diagnostic_outcomes.csv"),
        ("development", "development_outcomes.csv"),
    ):
        phase_rows = [row for row in enriched if row["phase"] == phase]
        fields = list(BASE_FIELDS) + [
            "block_0_speedup_median",
            "block_1_speedup_median",
            "block_2_speedup_median",
            "block_3_speedup_median",
            "block_4_speedup_median",
            "block_speedup_min",
            "block_speedup_max",
            "block_range_pct",
            "block_max_deviation_pct",
            "block_range_straddles_unity",
            "block_range_exceeds_5pct",
            "near_tie",
            "near_tie_basis",
        ]
        _write_csv(table_dir / filename, fields, phase_rows)

    score_rows = compute_performance_scores(enriched)
    score_fields = [
        "phase",
        "reuse_mode",
        "predictor",
        "n_shapes",
        "actual_gains",
        "actual_non_gains",
        "actual_ties",
        "prevalence",
        "always_gain_accuracy",
        "predicted_gains",
        "predicted_losses",
        "direction_accuracy",
        "balanced_accuracy",
        "tp",
        "fp",
        "tn",
        "fn",
        "factored_latency_MdAPE_pct",
        "factored_latency_MAPE_pct",
        "factored_latency_max_APE_pct",
        "dense_latency_unique_M",
        "dense_latency_MdAPE_pct",
        "dense_latency_MAPE_pct",
        "dense_latency_max_APE_pct",
        "speedup_MdAPE_pct",
        "speedup_MAPE_pct",
        "speedup_max_APE_pct",
        "factored_residual_median_us",
        "dense_residual_median_us",
    ]
    _write_csv(table_dir / "performance_scores.csv", score_fields, score_rows)

    h2_speedup_rows, h2_summary_rows = compute_h2_tables(cells, block_rows)
    _write_csv(
        table_dir / "h2_speedups.csv",
        [
            "split_role",
            "phase",
            "reuse_mode",
            "workload_rows",
            "rank",
            "measured_speedup_median",
            "measured_speedup_p05",
            "measured_speedup_p95",
            "measured_saving_median_us",
            "block_0_speedup_median",
            "block_1_speedup_median",
            "block_2_speedup_median",
            "block_3_speedup_median",
            "block_4_speedup_median",
            "block_speedup_min",
            "block_speedup_max",
            "block_range_pct",
            "block_range_straddles_unity",
            "block_range_exceeds_5pct",
            "near_tie",
            "positive_gt_one",
        ],
        h2_speedup_rows,
    )
    _write_csv(
        table_dir / "h2_summary.csv",
        [
            "split_role",
            "phase",
            "reuse_mode",
            "workload_rows",
            "signs_by_rank_512_768_1024_1280_1536",
            "largest_tested_rank_gt_one",
            "all_tested_ranks_gt_one",
            "no_tested_rank_gt_one",
            "crossing_intervals",
            "crossing_count",
            "speedup_monotone_decreasing",
            "near_tie_ranks",
        ],
        h2_summary_rows,
    )

    errors = classification_errors(enriched)
    _write_csv(
        table_dir / "classification_errors.csv",
        [
            "phase",
            "reuse_mode",
            "predictor",
            "workload_rows",
            "rank",
            "configuration_id",
            "actual_speedup_median",
            "actual_positive",
            "predicted_speedup",
            "error_type",
            "near_tie",
        ],
        errors,
    )

    block_flag_rows = [
        {
            "phase": row["phase"],
            "reuse_mode": row["reuse_mode"],
            "configuration_id": row["configuration_id"],
            "workload_rows": row["workload_rows"],
            "rank": row["rank"],
            "measured_speedup_median": row["measured_speedup_median"],
            "block_0_speedup_median": row["block_0_speedup_median"],
            "block_1_speedup_median": row["block_1_speedup_median"],
            "block_2_speedup_median": row["block_2_speedup_median"],
            "block_3_speedup_median": row["block_3_speedup_median"],
            "block_4_speedup_median": row["block_4_speedup_median"],
            "block_speedup_min": row["block_speedup_min"],
            "block_speedup_max": row["block_speedup_max"],
            "block_range_pct": row["block_range_pct"],
            "block_max_deviation_pct": row["block_max_deviation_pct"],
            "block_range_straddles_unity": row["block_range_straddles_unity"],
            "block_range_exceeds_5pct": row["block_range_exceeds_5pct"],
            "near_tie": row["near_tie"],
            "near_tie_basis": row["near_tie_basis"],
        }
        for row in enriched
    ]
    _write_csv(
        table_dir / "block_spread_flags.csv",
        [
            "phase",
            "reuse_mode",
            "configuration_id",
            "workload_rows",
            "rank",
            "measured_speedup_median",
            "block_0_speedup_median",
            "block_1_speedup_median",
            "block_2_speedup_median",
            "block_3_speedup_median",
            "block_4_speedup_median",
            "block_speedup_min",
            "block_speedup_max",
            "block_range_pct",
            "block_max_deviation_pct",
            "block_range_straddles_unity",
            "block_range_exceeds_5pct",
            "near_tie",
            "near_tie_basis",
        ],
        block_flag_rows,
    )
    savings_rows = compute_paired_savings_summary(enriched)
    _write_csv(
        table_dir / "paired_savings_summary.csv",
        [
            "phase",
            "reuse_mode",
            "n_cells",
            "median_of_cell_median_paired_saving_us",
            "min_cell_median_paired_saving_us",
            "min_cell",
            "max_cell_median_paired_saving_us",
            "max_cell",
            "negative_cells",
            "not_gain_or_tie_cells",
        ],
        savings_rows,
    )

    calibration_path = data_path / "calibration_contexts.csv"
    calibration_rows: list[dict[str, Any]] = []
    if calibration_path.is_file():
        for raw in _read_csv(calibration_path):
            row: dict[str, Any] = {
                "reuse_mode": raw["reuse_mode"],
                "configuration_id": raw["configuration_id"],
                "workload_rows": int(raw["workload_rows"]),
                "rank": int(raw["rank"]),
                "pair_count": int(raw["pair_count"]),
                "measured_speedup_median": float(raw["measured_speedup_median"]),
            }
            for block in range(5):
                key = f"block_{block}_speedup_median"
                row[key] = float(raw[key]) if raw.get(key) not in (None, "") else None
            calibration_rows.append(row)
    cal_summary, cal_flagged = compute_calibration_stability(calibration_rows)
    _write_csv(
        table_dir / "calibration_stability.csv",
        [
            "group",
            "context_count",
            "flagged_count",
            "flagged_fraction",
            "median_block_range_pct",
            "p95_block_range_pct",
            "max_block_range_pct",
            "material_defect",
            "instability_pattern",
        ],
        cal_summary,
    )
    _write_csv(
        table_dir / "calibration_flagged_contexts.csv",
        [
            "reuse_mode",
            "configuration_id",
            "workload_rows",
            "rank",
            "measured_speedup_median",
            "block_range_pct",
            "block_max_deviation_pct",
            "block_0_speedup_median",
            "block_1_speedup_median",
            "block_2_speedup_median",
            "block_3_speedup_median",
            "block_4_speedup_median",
        ],
        cal_flagged,
    )

    return {
        "cells": len(cells),
        "blocks": len(block_rows),
        "score_rows": len(score_rows),
        "h2_speedup_rows": len(h2_speedup_rows),
        "h2_summary_rows": len(h2_summary_rows),
        "classification_errors": len(errors),
        "block_flag_rows": len(block_flag_rows),
        "calibration_summary_rows": len(cal_summary),
    }


def verify_score_reproduction(cells: Sequence[Mapping[str, Any]], corrected_scores: Mapping[str, Any]) -> dict[str, Any]:
    """Compare locally computed scores with the saved corrected scores JSON.

    Returns maximum absolute metric differences and per-field mismatch list.
    """
    computed = compute_performance_scores(cells)
    lookup = {
        (row["phase"], row["reuse_mode"], row["predictor"]): row for row in computed
    }
    mismatches: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    for phase in HELD_OUT_PHASES:
        for mode in MODES:
            saved_mode = corrected_scores[phase]["modes"][mode]
            saved_predictors = saved_mode["predictors"]
            for predictor in PREDICTORS:
                row = lookup[(phase, mode, predictor)]
                saved = saved_predictors[predictor]
                pairs = [
                    ("factored_latency_MdAPE_pct", row["factored_latency_MdAPE_pct"], saved["factored_latency"]["median_ape_pct"]),
                    ("factored_latency_MAPE_pct", row["factored_latency_MAPE_pct"], saved["factored_latency"]["mean_ape_pct"]),
                    ("factored_latency_max_APE_pct", row["factored_latency_max_APE_pct"], saved["factored_latency"]["max_ape_pct"]),
                    ("dense_latency_MdAPE_pct", row["dense_latency_MdAPE_pct"], saved["dense_latency"]["median_ape_pct"]),
                    ("dense_latency_MAPE_pct", row["dense_latency_MAPE_pct"], saved["dense_latency"]["mean_ape_pct"]),
                    ("dense_latency_max_APE_pct", row["dense_latency_max_APE_pct"], saved["dense_latency"]["max_ape_pct"]),
                    ("speedup_MdAPE_pct", row["speedup_MdAPE_pct"], saved["speedup"]["median_ape_pct"]),
                    ("speedup_MAPE_pct", row["speedup_MAPE_pct"], saved["speedup"]["mean_ape_pct"]),
                    ("speedup_max_APE_pct", row["speedup_max_APE_pct"], saved["speedup"]["max_ape_pct"]),
                    ("direction_accuracy", row["direction_accuracy"], saved["speedup"]["direction_accuracy"]),
                    ("balanced_accuracy", row["balanced_accuracy"], saved["speedup"]["balanced_accuracy"]),
                    ("always_gain_accuracy", row["always_gain_accuracy"], saved["speedup"]["always_gain_direction_accuracy"]),
                    ("tp", row["tp"], saved["speedup"]["confusion"]["tp"]),
                    ("fp", row["fp"], saved["speedup"]["confusion"]["fp"]),
                    ("tn", row["tn"], saved["speedup"]["confusion"]["tn"]),
                    ("fn", row["fn"], saved["speedup"]["confusion"]["fn"]),
                    ("factored_residual_median_us", row["factored_residual_median_us"], saved["factored_residual_us"]["median"]),
                    ("dense_residual_median_us", row["dense_residual_median_us"], saved["dense_residual_us"]["median"]),
                ]
                for name, local_value, saved_value in pairs:
                    if local_value is None and saved_value is None:
                        continue
                    if saved_value is None:
                        mismatches.append({"phase": phase, "mode": mode, "predictor": predictor, "field": name, "local": local_value, "saved": saved_value})
                        continue
                    diff = abs(float(local_value) - float(saved_value))
                    max_abs_diff = max(max_abs_diff, diff)
                    denom = max(abs(float(saved_value)), 1e-300)
                    max_rel_diff = max(max_rel_diff, diff / denom)
                    if diff > 1e-6 and name not in ("tp", "fp", "tn", "fn"):
                        mismatches.append({"phase": phase, "mode": mode, "predictor": predictor, "field": name, "local": local_value, "saved": saved_value})
                    elif name in ("tp", "fp", "tn", "fn") and int(local_value) != int(saved_value):
                        mismatches.append({"phase": phase, "mode": mode, "predictor": predictor, "field": name, "local": local_value, "saved": saved_value})
    # Dense spread correction check against saved rank medians.
    spread_max_abs_diff = 0.0
    for phase in HELD_OUT_PHASES:
        for mode in MODES:
            for workload_text, entry in corrected_scores[phase]["modes"][mode]["dense_drift_across_ranks"].items():
                values = [float(v) for v in entry["rank_dense_medians_us"].values()]
                expected = 100.0 * (max(values) - min(values)) / median(values)
                spread_max_abs_diff = max(
                    spread_max_abs_diff,
                    abs(expected - float(entry["dense_rank_spread_pct"])),
                )
    return {
        "score_mismatches": mismatches,
        "max_abs_difference_vs_corrected_scores": max_abs_diff,
        "max_relative_difference_vs_corrected_scores": max_rel_diff,
        "dense_rank_spread_max_abs_difference": spread_max_abs_diff,
        "conclusions_unchanged": not mismatches,
    }


def diff_scores_original_vs_corrected(
    original_scores: Mapping[str, Any], corrected_scores: Mapping[str, Any]
) -> dict[str, Any]:
    """Classify every difference between original and corrected scores JSON."""
    metric_differences: list[dict[str, Any]] = []
    metadata_differences: list[dict[str, Any]] = []

    def walk(orig: Any, corr: Any, path: str) -> None:
        if isinstance(orig, dict) and isinstance(corr, dict):
            for key in sorted(set(orig) | set(corr)):
                child = f"{path}/{key}" if path else key
                if key not in orig:
                    metadata_differences.append({"path": child, "kind": "missing_in_original", "corrected": corr[key]})
                elif key not in corr:
                    metadata_differences.append({"path": child, "kind": "missing_in_corrected", "original": orig[key]})
                else:
                    walk(orig[key], corr[key], child)
        elif isinstance(orig, list) and isinstance(corr, list):
            if len(orig) != len(corr):
                metadata_differences.append({"path": path, "kind": "length_changed", "original_length": len(orig), "corrected_length": len(corr)})
            for index, (left, right) in enumerate(zip(orig, corr)):
                walk(left, right, f"{path}/{index}")
        elif orig != corr:
            if path.endswith("/dense_rank_spread_pct"):
                metric_differences.append({"path": path, "original": orig, "corrected": corr})
            else:
                metadata_differences.append({"path": path, "kind": "value_changed", "original": orig, "corrected": corr})

    walk(original_scores, corrected_scores, "")
    allowed_metadata_paths = {"notes", "rescore_note"}
    only_spread = all(
        item["path"].endswith("/dense_rank_spread_pct") for item in metric_differences
    )
    only_notes_metadata = all(
        item.get("path") in allowed_metadata_paths for item in metadata_differences
    )
    return {
        "only_metric_changed_is_dense_rank_spread_pct": only_spread and only_notes_metadata,
        "metric_differences": metric_differences,
        "metadata_differences": metadata_differences,
    }

def padded_log_limits(
    values: Sequence[float],
    *,
    include: Sequence[float] = (),
    pad_fraction: float = 0.14,
    min_log_pad: float = 0.07,
) -> tuple[float, float]:
    """Return padded positive log-scale limits for a figure row.

    Only finite positive predictions/measurements and explicit reference values
    (for example parity or speedup=1) contribute. Padding is applied
    multiplicatively in log10 space so markers and reference lines stay inside
    the plotted canvas.
    """
    finite_positive: list[float] = []
    for value in list(values) + list(include):
        if value is None:
            continue
        number = float(value)
        if math.isfinite(number) and number > 0.0:
            finite_positive.append(number)
    if not finite_positive:
        raise ValueError("padded_log_limits requires at least one finite positive value")
    if pad_fraction < 0.0 or min_log_pad < 0.0:
        raise ValueError("padding must be nonnegative")
    log_low = math.log10(min(finite_positive))
    log_high = math.log10(max(finite_positive))
    span = max(log_high - log_low, 0.0)
    pad = max(pad_fraction * span, min_log_pad)
    return 10.0 ** (log_low - pad), 10.0 ** (log_high + pad)


def log_tick_values(lo: float, hi: float, *, preferred: Sequence[float] = ()) -> list[float]:
    """Return clean log-axis ticks inside [lo, hi].

    Preferred values (such as 0.8, 1.0, 1.5, 2.0, 3.0 for speedup) are kept
    when they fall inside the limits; otherwise 1-2-5 decade ticks are used.
    """
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError("lo and hi must be finite positive with lo < hi")
    if preferred:
        chosen = [float(v) for v in preferred if lo <= float(v) <= hi]
        if len(chosen) >= 2:
            return sorted(set(chosen))
    candidates: list[float] = []
    start = math.floor(math.log10(lo)) - 1
    end = math.ceil(math.log10(hi)) + 1
    for exponent in range(start, end + 1):
        for mantissa in (1.0, 2.0, 5.0):
            value = mantissa * (10.0 ** exponent)
            if lo <= value <= hi:
                candidates.append(value)
    values = sorted(set(candidates))
    if len(values) < 2:
        return [lo, hi]
    return values

