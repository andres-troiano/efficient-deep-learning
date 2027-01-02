"""Self-contained public CUDA Graph companion study.

The public study under ``results/cuda_graph_study/`` is rebuilt offline from a
small allowlisted set of anonymized public inputs.  The ``derive`` path is a
separate maintainer utility that extracts those inputs from saved compact run
evidence; it is never used by ``build`` or ``verify``.

No raw archives, logs, prompts, corpus text, token IDs, model weights, logits,
KV states, credentials or machine-specific metadata are needed or included.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from efficient_deep_learning import pythia_cuda_graph_decode as cgd
from efficient_deep_learning import pythia_cuda_graph_request as cgr
from efficient_deep_learning import pythia_cuda_graph_workload_map as cgw
from efficient_deep_learning import pythia_decode_profiling as pdp

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_SUBPATH = Path("results") / "cuda_graph_study"
DEFAULT_DATA_DIR = REPO_ROOT / RESULTS_SUBPATH / "data"
DEFAULT_RESULTS_DIR = REPO_ROOT / RESULTS_SUBPATH
DEFAULT_PNG_DIR = REPO_ROOT / "artifacts" / "figures"

TITLE = "When CUDA Graphs Reverse the Ranking of Dense and Low-Rank Inference"
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 2027
REF_ABS_TOL = 1e-8
REF_REL_TOL = 1e-11

WORKLOAD_IDS = ("A", "B", "C", "D", "E")
WORKLOAD_PROCESS_ORDER = ("A", "B", "C", "E", "D")
WORKLOAD_LABELS = {
    "A": "A · 1×128→64",
    "B": "B · 1×128→4",
    "C": "C · 1×1024→4",
    "D": "D · 1×1024→64",
    "E": "E · 8×128→64",
}
CELL_IDS = ("dense_eager", "dense_replay", "aa1024_eager", "aa1024_replay")
FULL_REQUEST_CELL_IDS = (
    "dense_eager",
    "dense_replay",
    "aa1024_eager",
    "aa1024_replay",
    "aa1536_layers0_7_eager",
    "aa1536_layers0_7_replay",
)
REPRESENTATIONS = ("dense", "aa1024")
FULL_REQUEST_REPRESENTATIONS = ("dense", "aa1024", "aa1536_layers0_7")
RUN_MODES = ("eager", "replay")

# Resource interpretation assumptions.  These are public rate-card inputs,
# not invoices or measured charges.
GPU_USD_PER_HOUR = 0.99
CPU_CORES = 2
CPU_USD_PER_CORE_HOUR = 0.0473
MEMORY_GIB = 16
MEMORY_USD_PER_GIB_HOUR = 0.008
GPU_ONLY_USD_PER_HOUR = GPU_USD_PER_HOUR
COMBINED_USD_PER_HOUR = (
    GPU_USD_PER_HOUR
    + CPU_CORES * CPU_USD_PER_CORE_HOUR
    + MEMORY_GIB * MEMORY_USD_PER_GIB_HOUR
)

PUBLIC_DATA_FILES = [
    "study_provenance.json",
    "predeclared_predictions.json",
    "quality_context.json",
    "eager_request_rows.csv",
    "eager_request_setup.json",
    "decode_segment_rows.csv",
    "decode_trace_summary.json",
    "decode_setup.json",
    "full_request_rows.csv",
    "full_request_setup.json",
    "workload_map_rows.csv",
    "workload_map_setup.json",
    "saved_reference_values.json",
]

EAGER_REQUEST_COLUMNS = [
    "batch_size",
    "condition_id",
    "block_index",
    "request_set_id",
    "condition_order_in_block",
    "request_order_in_block",
    "prompt_tokens",
    "generated_tokens",
    "decode_steps_after_first_token",
    "output_tokens_total",
    "ttft_event_seconds",
    "decode_total_event_seconds",
    "decode_per_token_event_seconds",
    "request_event_seconds",
    "wall_request_seconds",
    "output_tokens_per_second_wall",
    "output_tokens_per_second_event",
    "attn_implementation",
    "cache_type",
    "final_cache_length",
    "fresh_cache_started",
    "early_stop_enabled",
]

DECODE_SEGMENT_COLUMNS = [
    "block_index",
    "history_id",
    "cell_id",
    "condition_id",
    "representation",
    "mode",
    "cell_order_in_history",
    "request_order_in_block",
    "prefix_cache_length",
    "slice_length",
    "final_cache_length",
    "mode_is_real_cuda_graph",
    "staging_ops",
    "staging_wall_seconds",
    "staging_event_seconds",
    "wall_seconds",
    "event_seconds",
    "per_step_wall_seconds",
    "per_step_event_seconds",
]

FULL_REQUEST_COLUMNS = [
    "block_index",
    "prompt_id",
    "cell_id",
    "representation",
    "condition_id",
    "mode",
    "cell_order_in_prompt",
    "request_order_in_block",
    "prompt_tokens",
    "generated_tokens",
    "decode_steps",
    "output_tokens_total",
    "wall_request_seconds",
    "request_event_seconds",
    "first_token_availability_seconds",
    "post_prefill_staging_seconds",
    "decode_total_seconds",
    "event_phase_residual_seconds",
    "output_tokens_per_second_wall",
    "output_tokens_per_second_event",
    "final_cache_length",
    "mode_is_real_cuda_graph",
]

WORKLOAD_MAP_COLUMNS = [
    "workload_id",
    "batch_size",
    "cell_id",
    "representation",
    "condition_id",
    "mode",
    "block_index",
    "prompt_id",
    "prompt_kind",
    "cell_order_in_prompt",
    "request_order_in_block",
    "prompt_tokens",
    "generated_tokens",
    "decode_steps",
    "sequences_per_request",
    "output_tokens_total",
    "wall_request_seconds",
    "request_event_seconds",
    "first_token_availability_seconds",
    "post_prefill_staging_seconds",
    "decode_total_seconds",
    "event_phase_residual_seconds",
    "output_tokens_per_second_wall",
    "output_tokens_per_second_event",
    "final_cache_length",
    "first_token_fraction_of_wall",
    "decode_fraction_of_wall",
    "replay_used_real_cuda_graph",
]

# ---------------------------------------------------------------------------
# Basic I/O and formatting helpers
# ---------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value {value!r}")
        return repr(float(value))
    if isinstance(value, (list, tuple)):
        return ";".join(_format_cell(item) for item in value)
    return str(value)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _format_cell(row.get(field, "")) for field in fieldnames})


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _as_float(value: Any) -> float:
    return float(str(value).strip())


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"not a boolean: {value!r}")


def _source_rows(
    path: Path,
    columns: Sequence[str],
    *,
    expected_rows: int | None = None,
) -> list[dict[str, str]]:
    rows = _read_csv(path)
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(f"{path.name}: expected {expected_rows} rows, found {len(rows)}")
    if rows:
        missing = [column for column in columns if column not in rows[0]]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
    return [{column: row[column] for column in columns} for row in rows]


def _copy_allowlisted(
    source: Path,
    destination: Path,
    columns: Sequence[str],
    *,
    expected_rows: int | None = None,
) -> list[dict[str, str]]:
    rows = _source_rows(source, columns, expected_rows=expected_rows)
    _write_csv(destination, list(columns), rows)
    return rows


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_numeric_text(text: str) -> bool:
    text = text.strip()
    if text == "":
        return False
    try:
        float(text)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# Maintainer extraction (never called by public build/verify)
# ---------------------------------------------------------------------------


def _verify_saved_run(
    run_dir: Path,
    *,
    scope: str,
    expected_rows: int,
) -> dict[str, Any]:
    """Verify source run identity by retained content, not directory name."""
    verification_path = run_dir / "verification.json"
    metadata_path = run_dir / "metadata.json"
    if not verification_path.is_file() or not metadata_path.is_file():
        raise ValueError(f"{scope}: missing verification or metadata")
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if verification.get("verified") is not True:
        raise ValueError(f"{scope}: saved verification is not true")
    if metadata.get("status") != "completed":
        raise ValueError(f"{scope}: saved metadata status is not completed")
    if verification.get("run_status") not in (None, "completed"):
        raise ValueError(f"{scope}: saved verification run status is not completed")
    rows_key = "rows_verified" if "rows_verified" in verification else "raw_clean_request_rows"
    if int(verification.get(rows_key, -1)) != int(expected_rows):
        raise ValueError(f"{scope}: unexpected verified row count")
    prompt_check = metadata.get("reference_prompt_check") or metadata.get("prompt_reference_check")
    if scope in {"full_request", "workload_map"}:
        if not isinstance(prompt_check, dict) or prompt_check.get("passed") is not True:
            raise ValueError(f"{scope}: prompt reference identity not matched")
    if scope == "workload_map":
        if verification.get("available_workloads") != list(WORKLOAD_IDS):
            raise ValueError("workload_map: incomplete saved workload set")
        if verification.get("lightweight_launch_check_valid") is not True:
            raise ValueError("workload_map: saved launch check not valid")
    if scope == "full_request" and verification.get("lightweight_launch_check_valid") is not True:
        raise ValueError("full_request: saved launch check not valid")
    if scope == "decode_intervention" and verification.get("trace_evidence_valid") is not True:
        raise ValueError("decode_intervention: saved trace evidence not valid")
    if scope == "eager_request":
        if verification.get("diagnostics_status") != "completed":
            raise ValueError("eager_request: saved diagnostics not completed")
    return {
        "verification": verification,
        "metadata": metadata,
        "content_verified": True,
    }


def _compact_reference_value(value: Any) -> Any:
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    raise TypeError(f"non-scalar reference value: {type(value)}")


def _flatten_numeric_fields(prefix: str, row: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in fields:
        if field in row:
            value = row[field]
            if isinstance(value, (bool, str, int, float)) or value is None:
                out[f"{prefix}|{field}"] = value
    return out


def _reference_from_eager_effects(effects: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fields = (
        "observations",
        "blocks",
        "dense_sum_seconds",
        "variant_sum_seconds",
        "ratio_of_sums_speedup",
        "ratio_of_sums_ci95_low",
        "ratio_of_sums_ci95_high",
        "percent_time_change_ratio_of_sums",
        "percent_time_change_ci95_low",
        "percent_time_change_ci95_high",
        "block_spread_pct_of_median_block_speedup",
        "spread_above_5pct",
        "dense_median_seconds",
        "variant_median_seconds",
        "median_output_tokens_per_second_wall",
        "median_output_tokens_per_second_event",
    )
    out: dict[str, Any] = {}
    for row in effects:
        key = f"{row['condition_id']}|{row['batch_size']}|{row['metric']}"
        out.update(_flatten_numeric_fields(key, row, fields))
    return out


def _reference_from_decode_analysis(analysis: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "rows_verified": analysis["rows_verified"],
        "histories": analysis["histories"],
        "blocks": analysis["blocks"],
        "observations_per_cell": analysis["observations_per_cell"],
        "segment_steps": analysis["segment_steps"],
    }
    abs_fields = (
        "observations",
        "mean_seconds",
        "median_seconds",
        "mean_ci95_low",
        "mean_ci95_high",
        "mean_per_step_seconds",
        "median_per_step_seconds",
        "staging_mean_seconds",
        "staging_median_seconds",
    )
    for metric in ("wall_seconds", "event_seconds"):
        block = analysis["by_metric"][metric]
        for cid, row in block["absolute"].items():
            out.update(_flatten_numeric_fields(f"{metric}|abs|{cid}", row, abs_fields))
        for name, row in block["bootstrap_joint"]["derived"].items():
            if isinstance(row, dict):
                for field in ("point_ratio_of_sums", "ci95_low", "ci95_high"):
                    out[f"{metric}|derived|{name}|{field}"] = row[field]
            else:
                out[f"{metric}|derived|{name}"] = row
        for name, val in block["block_spread_pct_of_median"].items():
            out[f"{metric}|spread|{name}"] = val
        for cid, val in block["cell_block_spread_pct_of_median"].items():
            out[f"{metric}|cell_spread|{cid}"] = val
        for entry in block["block_estimates"]:
            b = entry["block_index"]
            for cid in CELL_IDS:
                out[f"{metric}|block_mean|{b}|{cid}"] = entry["cell_means_seconds"][cid]
            for name in (
                "aa_dense_eager_ratio",
                "aa_dense_replay_ratio",
                "dense_replay_speedup",
                "aa_replay_speedup",
                "R",
            ):
                out[f"{metric}|block_derived|{b}|{name}"] = entry[name]
    return out


def _reference_from_full_request_analysis(root: Mapping[str, Any]) -> dict[str, Any]:
    analysis = root["analysis"]
    out: dict[str, Any] = {
        "rows_verified": analysis["rows_verified"],
        "prompts": analysis["prompts"],
        "blocks": analysis["blocks"],
        "observations_per_cell": analysis["observations_per_cell"],
    }
    abs_all = (
        "observations",
        "mean_seconds",
        "median_seconds",
        "mean_ci95_low",
        "mean_ci95_high",
        "per_decode_step_mean_seconds",
        "mean_output_tokens_per_second_wall",
        "median_output_tokens_per_second_wall",
    )
    for metric in (
        "wall_request_seconds",
        "request_event_seconds",
        "first_token_availability_seconds",
        "post_prefill_staging_seconds",
        "decode_total_seconds",
    ):
        block = analysis["metrics"][metric]
        for cid, row in block["absolute"].items():
            out.update(_flatten_numeric_fields(f"{metric}|abs|{cid}", row, abs_all))
        for name, row in block["derived"].items():
            for field in ("point_ratio_of_sums", "ci95_low", "ci95_high"):
                out[f"{metric}|derived|{name}|{field}"] = row[field]
        for name, val in block["block_spread_pct_of_median"].items():
            out[f"{metric}|spread|{name}"] = val
        if metric == "wall_request_seconds":
            for entry in block["block_estimates"]:
                b = entry["block_index"]
                for cid in FULL_REQUEST_CELL_IDS:
                    out[f"{metric}|block_mean|{b}|{cid}"] = entry["cell_means_seconds"][cid]
                for name, val in entry["derived"].items():
                    out[f"{metric}|block_derived|{b}|{name}"] = val
    for key in (
        "aa1024_eager_slower_than_dense",
        "aa1024_replay_faster_than_dense",
        "opposite_ordering_prediction_supported",
    ):
        out[f"prediction|{key}"] = analysis["prediction_checks"][key]
    practical = analysis["practical_comparison"]
    for field in ("point_ratio_of_sums", "ci95_low", "ci95_high"):
        out[f"practical|speedup|{field}"] = practical["speedup"][field]
    for field in ("target_speedup", "point_reaches_1_05", "interval_clears_1_05", "interval_below_1_05"):
        out[f"practical|{field}"] = practical[field]
    for rep, row in (root.get("capture_amortization") or {}).items():
        for field in (
            "incremental_capture_setup_seconds",
            "mean_request_savings_seconds_vs_own_eager",
            "positive_savings",
            "requests_to_amortize_rounded_up",
        ):
            out[f"capture_amortization|{rep}|{field}"] = row[field]
    return out


def _reference_from_workload_map_analysis(root: Mapping[str, Any]) -> dict[str, Any]:
    analysis = root["analysis"]
    out: dict[str, Any] = {
        "rows_verified": int(sum(int(v["rows_verified"]) for v in analysis["workloads"].values())),
        "workloads": list(analysis["workloads"].keys()),
    }
    abs_fields = (
        "observations",
        "mean_seconds",
        "median_seconds",
        "mean_ci95_low",
        "mean_ci95_high",
        "min_seconds",
        "max_seconds",
        "per_decode_step_mean_seconds",
        "per_decode_step_median_seconds",
        "mean_output_tokens_per_second_wall",
        "median_output_tokens_per_second_wall",
        "output_tokens_per_second_ratio_of_sums",
        "first_token_fraction_of_wall_mean",
        "first_token_fraction_of_wall_median",
        "decode_fraction_of_wall_mean",
        "decode_fraction_of_wall_median",
    )
    for wid in WORKLOAD_IDS:
        w = analysis["workloads"][wid]
        for metric in (
            "wall_request_seconds",
            "request_event_seconds",
            "first_token_availability_seconds",
            "post_prefill_staging_seconds",
            "decode_total_seconds",
        ):
            block = w["metrics"][metric]
            for cid, row in block["absolute"].items():
                out.update(_flatten_numeric_fields(f"{wid}|{metric}|abs|{cid}", row, abs_fields))
            for name, row in block["derived"].items():
                for field in ("point_ratio_of_sums", "ci95_low", "ci95_high"):
                    out[f"{wid}|{metric}|derived|{name}|{field}"] = row[field]
                out[f"{wid}|{metric}|derived|{name}|interval_direction"] = row.get("interval_direction")
            for name, val in block["block_spread_pct_of_median"].items():
                out[f"{wid}|{metric}|spread|{name}"] = val
            for cid, val in block["cell_block_spread_pct_of_median"].items():
                out[f"{wid}|{metric}|cell_spread|{cid}"] = val
            if metric in ("wall_request_seconds", "decode_total_seconds"):
                for entry in block["block_estimates"]:
                    b = entry["block_index"]
                    for cid in CELL_IDS:
                        out[f"{wid}|{metric}|block_mean|{b}|{cid}"] = entry["cell_means_seconds"][cid]
                    for name, val in entry["derived"].items():
                        out[f"{wid}|{metric}|block_derived|{b}|{name}"] = val
        for mode in ("eager", "replay"):
            additive = w["additive_breakdown"][mode]
            for metric_name, row in additive["phases"].items():
                for field in (
                    "aa_minus_dense_seconds",
                    "aa_minus_dense_ms",
                    "ci95_low_ms",
                    "ci95_high_ms",
                    "interval_excludes_zero",
                    "direction",
                ):
                    out[f"{wid}|additive|{mode}|{metric_name}|{field}"] = row[field]
            for field in (
                "phase_sum_aa_minus_dense_seconds",
                "phase_sum_aa_minus_dense_ms",
            ):
                out[f"{wid}|additive|{mode}|{field}"] = additive[field]
            for field in (
                "wall_minus_phase_sum_ms",
                "event_minus_phase_sum_ms",
                "wall_minus_event_ms",
            ):
                out[f"{wid}|additive|{mode}|reconciliation|{field}"] = additive[
                    "reconciliation_boundary"
                ][field]
        out[f"{wid}|event_wall_max_abs_seconds"] = w["event_wall_max_abs_seconds"]
        out[f"{wid}|event_phase_residual_max_abs_seconds"] = w[
            "event_phase_residual_max_abs_seconds"
        ]
    for pair_id, contrast in analysis["contrasts"].items():
        for name, row in contrast["effect_ratios_w2_over_w1"].items():
            for field in (
                "point_ratio",
                "ci95_low",
                "ci95_high",
                "workload_1_value",
                "workload_2_value",
            ):
                out[f"contrast|{pair_id}|{name}|{field}"] = row[field]
        for cid, row in contrast["cell_wall_contrasts"].items():
            for field in (
                "workload_1_mean_wall_seconds",
                "workload_2_mean_wall_seconds",
                "mean_wall_change_ms",
                "mean_wall_change_ci95_low_ms",
                "mean_wall_change_ci95_high_ms",
                "mean_wall_ratio_w2_over_w1",
                "mean_wall_ratio_ci95_low",
                "mean_wall_ratio_ci95_high",
            ):
                out[f"contrast|{pair_id}|cell|{cid}|{field}"] = row[field]
    for key, value in analysis["prediction_checks"].items():
        if isinstance(value, (bool, int, float, str)) or value is None:
            out[f"prediction|{key}"] = value
    for wid, row in analysis["normalized_warm_compute_costs"].items():
        for field in (
            "warm_scored_request_wall_seconds_sum",
            "warm_scored_output_tokens_total",
            "warm_compute_cost_usd_excluding_setup",
            "usd_per_million_output_tokens",
            "gpu_only_usd_per_million_output_tokens",
        ):
            out[f"normalized_cost|{wid}|{field}"] = row[field]
    for wid, reps in (root.get("capture_amortization") or {}).items():
        for rep, row in reps.items():
            for field in (
                "incremental_capture_setup_seconds",
                "mean_request_savings_seconds_vs_own_eager",
                "positive_savings",
                "requests_to_amortize_rounded_up",
            ):
                out[f"capture_amortization|{wid}|{rep}|{field}"] = row[field]
    return out


def _assert_scalar_reference_map(name: str, mapping: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        if isinstance(value, list):
            if all(isinstance(v, (str, int, float, bool)) or v is None for v in value):
                out[key] = list(value)
            else:
                raise TypeError(f"{name}: non-scalar list at {key}")
        else:
            out[key] = _compact_reference_value(value)
    return out


def _extract_trace_summary(trace_summary: Mapping[str, Any], metadata: Mapping[str, Any]) -> dict[str, Any]:
    traces = []
    for trace in trace_summary["traces"]:
        rep = str(trace["representation"])
        kind = str(trace["trace_kind"])
        trace_key = f"{rep}_{kind}"
        traces.append(
            {
                "trace_key": trace_key,
                "representation": rep,
                "trace_kind": kind,
                "status": str(trace["status"]),
                "window_seconds": float(trace["window_seconds"]),
                "gpu_busy_seconds": float(trace["gpu_busy_seconds"]),
                "leading_seconds": float(trace["leading_seconds"]),
                "trailing_seconds": float(trace["trailing_seconds"]),
                "internal_gap_seconds": float(trace["internal_gap_seconds"]),
                "gpu_kernel_event_count": int(trace["gpu_kernel_event_count"]),
                "gpu_copy_event_count": int(trace["gpu_copy_event_count"]),
                "gpu_memcpy_event_count": int(trace["gpu_memcpy_event_count"]),
                "gpu_memset_event_count": int(trace["gpu_memset_event_count"]),
                "cpu_runtime_launch_kernel_event_count": int(
                    trace["cpu_runtime_launch_kernel_event_count"]
                ),
                "cpu_runtime_graph_launch_event_count": int(
                    trace["cpu_runtime_graph_launch_event_count"]
                ),
                "graph_launch_event_count": int(trace["graph_launch_event_count"]),
                "graph_launch_event_names": list(trace.get("graph_launch_event_names", [])),
                "module_range_annotation_count": int(trace["module_range_annotation_count"]),
                "family_duration_seconds": {
                    str(k): float(v)
                    for k, v in trace["gpu_duration_sum_seconds_by_family"].items()
                },
                "family_event_counts": {
                    str(k): int(v) for k, v in trace["gpu_event_counts_by_family"].items()
                },
            }
        )
    kernel_comparisons = [
        {
            "representation": str(row["representation"]),
            "eager_kernel_events": int(row["eager_kernel_events"]),
            "replay_kernel_events": int(row["replay_kernel_events"]),
            "eager_graph_launch_event_count": int(row["eager_graph_launch_event_count"]),
            "replay_graph_launch_event_count": int(row["replay_graph_launch_event_count"]),
            "kernel_name_multiset_equal": bool(row["kernel_name_multiset_equal"]),
            "kernel_name_multiset_mismatch_count": int(
                row["kernel_name_multiset_mismatch_count"]
            ),
        }
        for row in trace_summary["kernel_comparisons"]
    ]
    perturbation_rows = [
        {
            "cell_id": str(row["cell_id"]),
            "representation": str(row["representation"]),
            "trace_kind": str(row["trace_kind"]),
            "profiled_wall_seconds": float(row["profiled_wall_seconds"]),
            "unprofiled_wall_seconds": float(row["unprofiled_wall_seconds"]),
            "profiled_over_unprofiled_wall_ratio": float(
                row["profiled_over_unprofiled_wall_ratio"]
            ),
        }
        for row in trace_summary["perturbation_rows"]
    ]
    hook_cost_rows = [
        {
            "representation": str(row["representation"]),
            "unprofiled_plain_wall_seconds": float(row["unprofiled_plain_wall_seconds"]),
            "unprofiled_with_module_ranges_wall_seconds": float(
                row["unprofiled_with_module_ranges_wall_seconds"]
            ),
            "hook_pass_minus_plain_seconds": float(row["hook_pass_minus_plain_seconds"]),
            "hook_pass_over_plain_ratio": float(row["hook_pass_over_plain_ratio"]),
        }
        for row in trace_summary["hook_cost_rows"]
    ]
    return {
        "schema_version": 1,
        "scope": "Corrected forced-history eight-step decode traces; diagnostic timings are perturbed and never substituted for clean scored segment timing.",
        "history_protocol": {
            "prefix_cache_length": 159,
            "slice_length": 8,
            "forced_history_not_free_running": True,
            "common_history_across_passes": True,
            "trace_activities": list(trace_summary.get("activities_requested", [])),
        },
        "traces": traces,
        "kernel_comparisons": kernel_comparisons,
        "perturbation_rows": perturbation_rows,
        "hook_cost_rows": hook_cost_rows,
        "trace_evidence_valid_any": bool(trace_summary.get("trace_evidence_valid_any")),
        "trace_status": str(trace_summary.get("status")),
        "failures": list(trace_summary.get("failures", [])),
        "no_causal_projection_onto_clean_timings": True,
    }


def extract_public_inputs(
    *,
    output_data_dir: Path | str,
    eager_run_dir: Path | str,
    decode_run_dir: Path | str,
    full_request_run_dir: Path | str,
    workload_run_dir: Path | str,
    quality_table_path: Path | str | None = None,
) -> dict[str, Any]:
    """Extract allowlisted anonymized public inputs from saved run evidence.

    This maintainer path is intentionally separate from public build/verify.
    It verifies each saved run by retained content, copies only explicit
    allowlisted columns/fields and writes no run IDs, paths, timestamps,
    credentials, raw prompts/tokens, logits, KV/weights or raw profiler traces.
    """
    out = Path(output_data_dir)
    out.mkdir(parents=True, exist_ok=True)
    eager_dir = Path(eager_run_dir)
    decode_dir = Path(decode_run_dir)
    full_dir = Path(full_request_run_dir)
    workload_dir = Path(workload_run_dir)
    quality_source = (
        Path(quality_table_path)
        if quality_table_path is not None
        else REPO_ROOT / "results" / "low_rank_study" / "tables" / "condition_release_table.csv"
    )

    eager_verified = _verify_saved_run(eager_dir, scope="eager_request", expected_rows=100)
    decode_verified = _verify_saved_run(decode_dir, scope="decode_intervention", expected_rows=200)
    full_verified = _verify_saved_run(full_dir, scope="full_request", expected_rows=300)
    workload_verified = _verify_saved_run(workload_dir, scope="workload_map", expected_rows=500)

    counts: dict[str, int] = {}

    # 1. Timing rows (allowlisted, anonymized pairing keys only).
    _copy_allowlisted(
        eager_dir / "raw_clean_requests.csv",
        out / "eager_request_rows.csv",
        EAGER_REQUEST_COLUMNS,
        expected_rows=100,
    )
    counts["eager_request_rows.csv"] = 100
    _copy_allowlisted(
        decode_dir / "raw_scored_segments.csv",
        out / "decode_segment_rows.csv",
        DECODE_SEGMENT_COLUMNS,
        expected_rows=200,
    )
    counts["decode_segment_rows.csv"] = 200
    _copy_allowlisted(
        full_dir / "raw_scored_requests.csv",
        out / "full_request_rows.csv",
        FULL_REQUEST_COLUMNS,
        expected_rows=300,
    )
    counts["full_request_rows.csv"] = 300
    workload_rows: list[dict[str, str]] = []
    for wid in WORKLOAD_IDS:
        source = workload_dir / "workloads" / wid / "raw_scored_requests.csv"
        rows = _source_rows(source, WORKLOAD_MAP_COLUMNS, expected_rows=100)
        workload_rows.extend(rows)
    _write_csv(out / "workload_map_rows.csv", WORKLOAD_MAP_COLUMNS, workload_rows)
    counts["workload_map_rows.csv"] = 500

    # 2. Decode trace compact retained summary.
    decode_trace = _extract_trace_summary(
        json.loads((decode_dir / "trace_summary.json").read_text(encoding="utf-8")),
        decode_verified["metadata"],
    )
    _write_json(out / "decode_trace_summary.json", decode_trace)
    counts["decode_trace_summary.json"] = 1

    # 3. Setup / checks metadata.
    eager_md = eager_verified["metadata"]
    eager_setup = {
        "scope": "Matched eager full requests on validation prompts, batch 1 and 8, 128 prompt tokens and 64 greedy outputs.",
        "rows": 100,
        "blocks": 5,
        "request_sets_per_block": 5,
        "batches": [1, 8],
        "conditions": ["dense", "activation_aware_svd_r1024"],
        "prompt_tokens": 128,
        "generated_tokens": 64,
        "decode_steps": 63,
        "warmup_rows": 8,
        "prompt_reference_matched": True,
        "retained_checks": {
            "validation_checks_passed": 28,
            "factor_checks_passed": 48,
            "diagnostic_cases": 64,
            "diagnostic_comparisons": 448,
            "diagnostic_fp32_rows": 52,
        },
        "trace_note": "Uncorrected trace-gap and module-attribution fields from this scope are not included or used; corrected intervention traces are in decode_trace_summary.json.",
    }
    _write_json(out / "eager_request_setup.json", eager_setup)
    counts["eager_request_setup.json"] = 1

    decode_md = decode_verified["metadata"]
    decode_cfg = decode_md["config"]
    capture_meta = {}
    for rep in REPRESENTATIONS:
        row = decode_md["capture_metadata"][rep]
        capture_meta[rep] = {
            "backend": str(row["backend"]),
            "capture_seconds": float(row["capture_seconds"]),
            "warmup_iterations": int(row["warmup_iterations"]),
            "initial_cache_length": int(row["initial_cache_length"]),
            "final_cache_length_after_capture": int(row["final_cache_length_after_capture"]),
            "initial_kv_storage_bytes": int(row["initial_kv_storage_bytes"]),
            "side_stream_warmup_ordered": bool(row["side_stream_warmup_ordered"]),
            "is_real_cuda_graph": bool(row["is_real_cuda_graph"]),
        }
    setup_costs = decode_md["setup_costs"]
    decode_setup = {
        "scope": "Matched forced-history eight-step cached decode segment on five histories; staging and setup are outside segment timing.",
        "rows": 200,
        "blocks": 10,
        "histories": 5,
        "fixed_slice_prefix_length": int(decode_cfg["fixed_slice_prefix_length"]),
        "fixed_slice_tokens": int(decode_cfg["fixed_slice_tokens"]),
        "capture_warmup_iterations": int(decode_cfg["capture_warmup_iterations"]),
        "capture_metadata": capture_meta,
        "setup_costs": {
            "prefix_snapshots_total_seconds": float(setup_costs["prefix_snapshots_total_seconds"]),
            "capture_total_seconds": float(setup_costs["capture_total_seconds"]),
            "correctness_preflight_seconds": float(setup_costs["correctness_preflight_seconds"]),
            "aa1024_prefix_snapshots_seconds": float(setup_costs["aa1024_prefix_snapshots_seconds"]),
            "dense_prefix_snapshots_seconds": float(setup_costs["dense_prefix_snapshots_seconds"]),
        },
        "warmup_rows": 40,
        "warmup_iterations_per_cell_history": int(decode_cfg["warmup_iterations_per_cell_history"]),
        "retained_checks": {
            "preflight_rows": 26,
            "preflight_status": "passed",
            "validation_checks_passed": 15,
            "factor_checks_passed": 48,
            "trace_failures": 0,
            "traces_recorded": 6,
            "prompt_reference_matched": True,
        },
    }
    _write_json(out / "decode_setup.json", decode_setup)
    counts["decode_setup.json"] = 1

    full_md = full_verified["metadata"]
    full_main = {}
    for rep in FULL_REQUEST_REPRESENTATIONS:
        row = full_md["graph_capture"]["main_scored_graphs"][rep]
        full_main[rep] = {
            "backend": str(row["backend"]),
            "decode_steps": int(row["decode_steps"]),
            "initial_cache_length": int(row["initial_cache_length"]),
            "final_cache_length": int(row["final_cache_length"]),
            "layer_count": int(row["layer_count"]),
            "initial_kv_storage_bytes": int(row["initial_kv_storage_bytes"]),
            "warmup_iterations": int(row["warmup_iterations"]),
            "warmup_seconds": float(row["warmup_seconds"]),
            "capture_seconds": float(row["capture_seconds"]),
            "total_capture_seconds": float(row["total_capture_seconds"]),
            "side_stream_warmup_ordered": bool(row["side_stream_warmup_ordered"]),
            "is_real_cuda_graph": bool(row["is_real_cuda_graph"]),
        }
    launch_check = json.loads((full_dir / "lightweight_launch_check.json").read_text(encoding="utf-8"))
    full_setup = {
        "scope": "Fresh full batch-1 greedy request, 128 prompt and 64 generated tokens: prefill/first token, post-prefill staging and 63 cached steps.",
        "rows": 300,
        "blocks": 10,
        "prompts": 5,
        "cells": list(FULL_REQUEST_CELL_IDS),
        "prompt_tokens": 128,
        "generated_tokens": 64,
        "decode_steps": 63,
        "warmup_rows": 60,
        "capture_metadata": full_main,
        "capture_instruction": "Capture setup includes side-stream warm-up iterations plus pure graph capture; temporary probe graphs were deleted before scoring.",
        "storage_audit": {
            rep: {
                "static_bf16_savings_mib": float(full_md["storage_audit"][rep]["static_bf16_savings_mib"]),
                "measured_factor_bf16_bytes": int(
                    full_md["storage_audit"][rep]["measured_factor_bf16_bytes"]
                ),
                "replaced_layers": list(full_md["storage_audit"][rep]["replaced_layers"]),
            }
            for rep in FULL_REQUEST_REPRESENTATIONS
        },
        "launch_check": {
            "status": str(launch_check["status"]),
            "checks": [
                {
                    "representation": str(c["representation"]),
                    "status": str(c["status"]),
                    "graph_launch_event_count": int(c["graph_launch_event_count"]),
                    "kernel_event_count": int(c["kernel_event_count"]),
                    "copy_event_count": int(c["copy_event_count"]),
                    "is_real_cuda_graph_handle": bool(c["is_real_cuda_graph_handle"]),
                }
                for c in launch_check["checks"]
            ],
        },
        "retained_checks": {
            "preflight_rows": 69,
            "preflight_status": "passed",
            "validation_checks_passed": 18,
            "factor_checks_passed": 96,
            "prompt_reference_matched": True,
            "warmup_rows": 60,
        },
    }
    _write_json(out / "full_request_setup.json", full_setup)
    counts["full_request_setup.json"] = 1

    workload_md = workload_verified["metadata"]
    workload_prompts = json.loads((workload_dir / "prompts.json").read_text(encoding="utf-8"))
    capture_by_workload: dict[str, Any] = {}
    launch_by_workload: dict[str, Any] = {}
    for wid in WORKLOAD_IDS:
        wm = json.loads((workload_dir / "workloads" / wid / "metadata.json").read_text(encoding="utf-8"))
        main = {}
        for rep in REPRESENTATIONS:
            row = wm["graph_capture"]["main_scored_graphs"][rep]
            main[rep] = {
                "backend": str(row["backend"]),
                "batch_size": int(row["batch_size"]),
                "prompt_length": int(row["prompt_length"]),
                "generated_tokens": int(row["generated_tokens"]),
                "decode_steps": int(row["decode_steps"]),
                "initial_cache_length": int(row["initial_cache_length"]),
                "final_cache_length": int(row["final_cache_length"]),
                "initial_kv_storage_bytes": int(row["initial_kv_storage_bytes"]),
                "warmup_iterations": int(row["warmup_iterations"]),
                "warmup_seconds": float(row["warmup_seconds"]),
                "capture_seconds": float(row["capture_seconds"]),
                "total_capture_seconds": float(row["total_capture_seconds"]),
                "side_stream_warmup_ordered": bool(row["side_stream_warmup_ordered"]),
                "is_real_cuda_graph": bool(row["is_real_cuda_graph"]),
            }
        capture_by_workload[wid] = main
        lc = json.loads(
            (workload_dir / "workloads" / wid / "lightweight_launch_check.json").read_text(
                encoding="utf-8"
            )
        )
        launch_by_workload[wid] = [
            {
                "representation": str(c["representation"]),
                "status": str(c["status"]),
                "graph_launch_event_count": int(c["graph_launch_event_count"]),
                "is_real_cuda_graph_handle": bool(c["is_real_cuda_graph_handle"]),
            }
            for c in lc["checks"]
        ]
    workload_defs = {}
    for wid in WORKLOAD_IDS:
        spec = workload_md["workloads"][wid]["workload_spec"]
        workload_defs[wid] = {
            "batch_size": int(spec["batch_size"]),
            "prompt_length": int(spec["prompt_length"]),
            "generated_tokens": int(spec["generated_tokens"]),
            "decode_steps": int(spec["decode_steps"]),
            "output_tokens_per_request": int(spec["batch_size"]) * int(spec["generated_tokens"]),
            "final_cache_length": int(spec["final_cache_length"]),
            "context_required_length": int(spec["context_required_length"]),
            "prompt_domain": str(spec["prompt_domain"]),
        }
    long_summary = workload_prompts["long"]["overlap_summary"]
    workload_setup = {
        "scope": "Five workloads A-E varying output length, prompt length and batch; dense vs AA1024, eager vs explicit CUDA Graph replay.",
        "rows": 500,
        "workloads": workload_defs,
        "process_order": list(WORKLOAD_PROCESS_ORDER),
        "prompt_protocol": {
            "short_prompt_rows": int(workload_prompts["short"]["prompt_article_count"]),
            "short_prompt_length": int(workload_prompts["short"]["prompt_length"]),
            "long_prompt_count": int(workload_prompts["long"]["prompt_count"]),
            "long_prompt_length": int(workload_prompts["long"]["prompt_length"]),
            "long_aligned_same_article_start": int(long_summary["same_article_same_start_count"]),
            "long_fallback_distinct_article": int(long_summary["fallback_distinct_article_count"]),
            "long_overlap_with_short_pool": int(long_summary["overlap_with_short_prompt_pool_count"]),
            "long_all_distinct": bool(long_summary["all_long_prompts_distinct"]),
            "batch8_prompt_sets": 5,
            "same_prompts_across_output_lengths": "A/B share short batch-1 prompts; C/D share long batch-1 prompts; E uses original batch-8 prompt sets.",
            "padded": False,
            "context_capacity_max_position_embeddings": 2048,
            "context_capacity_max_required_length": 1087,
        },
        "capture_metadata": capture_by_workload,
        "capture_instruction": "Capture setup includes two side-stream warm-up iterations plus pure graph capture per main graph; temporary probe graphs were deleted before scoring; graphs/buffers were released between workloads.",
        "launch_checks": launch_by_workload,
        "warmup_rows": 200,
        "warmup_iterations_per_cell_prompt_set": 2,
        "retained_checks": {
            "preflight_rows": 230,
            "preflight_status_by_workload": {wid: "passed" for wid in WORKLOAD_IDS},
            "factor_checks_passed": 48,
            "common_validation_checks_passed": 9,
            "completed_workloads": 5,
            "launch_check_valid": True,
            "prompt_reference_matched": True,
        },
    }
    _write_json(out / "workload_map_setup.json", workload_setup)
    counts["workload_map_setup.json"] = 1

    # 4. Historical quality context from existing public low-rank study summary.
    quality_rows = {row["condition_id"]: row for row in _read_csv(quality_source)}
    quality_conditions = {}
    quality_fields = (
        "label",
        "method",
        "rank",
        "replaced_layer_count",
        "selected_on_validation",
        "static_bf16_savings_mib",
        "test_perplexity",
        "test_percent_ppl_change_vs_dense",
        "test_percent_ppl_ci95_low",
        "test_percent_ppl_ci95_high",
        "wall_speedup_batch1",
        "wall_speedup_batch1_ci95_low",
        "wall_speedup_batch1_ci95_high",
        "wall_speedup_batch8",
        "wall_speedup_batch8_ci95_low",
        "wall_speedup_batch8_ci95_high",
    )
    for cid in (
        "dense",
        "activation_aware_svd_r1024",
        "activation_aware_svd_r1536_layers0_7",
    ):
        row = quality_rows[cid]
        quality_conditions[cid] = {field: row[field] for field in quality_fields}
    quality_context = {
        "source_table": "../low_rank_study/tables/condition_release_table.csv",
        "note": "Historical public quality summaries copied from the existing low-rank study; no new quality evaluation, tuning or selection.",
        "conditions": quality_conditions,
    }
    _write_json(out / "quality_context.json", quality_context)
    counts["quality_context.json"] = 1

    # 5. Predeclared predictions, kept separate from retrospective comparisons.
    eager_prior = json.loads((eager_dir / "prior_directions.json").read_text(encoding="utf-8"))
    decode_prediction = json.loads((decode_dir / "prediction.json").read_text(encoding="utf-8"))
    full_prediction = json.loads((full_dir / "prediction.json").read_text(encoding="utf-8"))
    workload_prediction = json.loads((workload_dir / "prediction.json").read_text(encoding="utf-8"))
    full_hist = full_prediction["historical_quality_context_only"]
    workload_hist = workload_prediction["historical_quality_context_only"]
    predeclared = {
        "schema_version": 1,
        "note": "Original pre-timing prediction statements are preserved here separately from retrospective comparisons. Internal provenance labels are omitted; numerical statements are unchanged.",
        "eager_request": {
            "recorded_before_timing": bool(eager_prior["recorded_before_timing"]),
            "scope": "Prior eager generation timing context; separate run, not pooled.",
            "prior_values": dict(eager_prior["prior_values"]),
            "expected_directions": dict(eager_prior["expected_directions_from_prior_evidence"]),
            "forecast_residual_note": str(eager_prior["forecast_residual_note"]),
        },
        "decode_intervention": {
            "recorded_before_timing": bool(decode_prediction["recorded_before_timing"]),
            "definition": str(decode_prediction["definition"]),
            "interpretation_limit": str(decode_prediction["interpretation_limit"]),
            "prediction": str(decode_prediction["prediction"]),
            "separate_checks_required": list(decode_prediction["separate_checks_required"]),
            "prior_eager_request_context": {
                "batch1_decode_percent_time_change": float(
                    decode_prediction["prior_m3a_1_context"]["batch1_decode_percent_time_change"]
                ),
                "batch1_decode_ratio_of_sums_speedup": float(
                    decode_prediction["prior_m3a_1_context"][
                        "batch1_decode_ratio_of_sums_speedup"
                    ]
                ),
                "note": "Prior eager request is a matched free-running request; the intervention measures only a forced eight-step segment and is not an end-to-end generation speedup.",
            },
        },
        "full_request": {
            "recorded_before_timing": bool(full_prediction["recorded_before_timing"]),
            "primary_prediction": str(full_prediction["primary_prediction"]),
            "practical_comparison_separate": str(full_prediction["practical_comparison_separate"]),
            "historical_quality_context_only": {
                "aa1024": "failed quality constraint; held-out test PPL +44.69% from historical public summary",
                "aa1536_layers0_7": "validation-selected exploratory candidate; validation +2.624% PPL (95% CI 2.415-2.828), held-out test +2.4672% (95% CI 2.3072-2.6221) from historical public summaries",
                "note": "No new quality evaluation or selection; historical quality context only.",
            },
            "prior_eight_step_context": {
                "note": "Prior fixed eight-step forced-history segment; full-request run tests whether reversal survives a complete greedy request with staging included.",
                "segment_R_aa1024": float(full_prediction["m3a_2_context"]["segment_R_aa1024"]),
                "segment_R_ci95": list(full_prediction["m3a_2_context"]["segment_R_ci95"]),
            },
        },
        "workload_map": {
            "recorded_before_timing": bool(workload_prediction["recorded_before_timing"]),
            "predictions": dict(workload_prediction["predictions"]),
            "prediction_check_definitions": dict(workload_prediction["prediction_check_definitions"]),
            "historical_quality_context_only": {
                "aa1024": "failed the historical quality constraint (held-out test PPL +44.69%); diagnostic mechanism target only.",
                "note": "No quality tuning, rank selection, quality re-evaluation or new quality claim.",
            },
            "prior_full_request_context": {
                "anchor_workload": "A=(1,128,64) is a fresh run separate from the full-request comparison and is not pooled with it.",
                "full_request_observed_R_aa1024": float(
                    workload_prediction["m3a_3a_context"]["m3a_3a_observed_R_aa1024_full"]
                ),
                "full_request_R_ci95": list(workload_prediction["m3a_3a_context"]["m3a_3a_R_ci95"]),
            },
        },
    }
    _write_json(out / "predeclared_predictions.json", predeclared)
    counts["predeclared_predictions.json"] = 1

    # 6. Curated provenance (no run IDs, paths, account data or timestamps).
    revisions = workload_verified["metadata"]["revisions"]
    if revisions["model"]["resolved_revision"] != "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2":
        raise ValueError("model revision mismatch in retained evidence")
    if revisions["dataset"]["resolved_revision"] != "b08601e04326c79dfdd32d625aee71d232d685c3":
        raise ValueError("dataset revision mismatch in retained evidence")
    provenance = {
        "schema_version": 1,
        "title": TITLE,
        "description": "Companion study of eager versus explicit CUDA Graph decode replay for dense BF16 and activation-aware rank-1024 factorization on Pythia-1B across execution and workload changes.",
        "upstreams": {
            "model": {
                "name": "EleutherAI/pythia-1b",
                "revision": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
                "declared_license": "Apache-2.0 (as declared by the upstream checkpoint)",
                "attribution": "Pythia-1B by EleutherAI; model weights are not redistributed here.",
            },
            "tokenizer": {
                "name": "EleutherAI/pythia-1b",
                "revision": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
            },
            "dataset": {
                "name": "Salesforce/wikitext",
                "config": "wikitext-2-raw-v1",
                "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
                "license": "CC BY-SA 3.0 (upstream dataset)",
                "attribution": "WikiText-2 Raw by Salesforce; no corpus text, prompts or token IDs are bundled here.",
            },
        },
        "software": {
            "python": workload_verified["metadata"]["software"]["python"],
            "torch": workload_verified["metadata"]["software"]["torch"],
            "transformers": workload_verified["metadata"]["software"]["transformers"],
            "datasets": workload_verified["metadata"]["software"]["datasets"],
            "model_class": workload_verified["metadata"]["software"]["model_class"],
        },
        "device": {
            "gpu": "NVIDIA A10",
            "compute_capability": "8.6",
            "device_memory_bytes": 23707451392,
            "native_bfloat16": True,
            "scope_note": "Single A10 device per study stage; timing intervals describe within-job block variation only.",
        },
        "precision": {
            "model_parameters": "bfloat16",
            "lm_head": "bfloat16",
            "factors": "bfloat16",
            "factor_construction": "float32",
            "attention_backend": "eager",
            "cache_type": "DynamicCache",
            "torch_num_threads": 2,
            "torch_num_interop_threads": 1,
            "float32_matmul_precision": "highest",
            "tf32_matmul": False,
            "vocabulary_projection": "last_token_only_using_pretrained_head",
            "greedy_decoding": "on-device GPU argmax; no early stop; fresh cache per request",
        },
        "factorization": {
            "method": "activation_aware_svd",
            "rank": 1024,
            "alpha": 0.001,
            "replaced_module": "gpt_neox.layers.i.mlp.dense_h_to_4h",
            "replaced_layers_aa1024": list(range(16)),
            "replaced_layers_aa1536_partial": list(range(8)),
            "forward_map": "two BF16 linear maps with original bias after second factor and before unchanged GELU",
            "static_savings_note": "Static BF16 matrix bytes replaced; not deployment memory or allocator peak.",
        },
        "scopes": {
            "eager_request": "Matched eager full requests on validation prompts, batch 1 and 8, 128 prompt and 64 generated tokens; 5 randomized paired blocks x 5 request sets x 2 conditions x 2 batches = 100 rows.",
            "decode_intervention": "Forced-history eight-step cached decode segment on five matched histories, 10 randomized paired blocks x 4 cells = 200 rows; prefix cache 159, slice 8; staging and capture setup excluded from segment timing.",
            "full_request": "Fresh batch-1 greedy request, 128 prompt and 64 generated tokens (prefill/first token, post-prefill staging, 63 cached steps), 10 randomized paired blocks x 5 prompts x 6 cells = 300 rows.",
            "workload_map": "Five workloads A-E varying output length, prompt length and batch; 5 randomized paired blocks x 5 prompt sets x 4 cells = 100 rows per workload, 500 total; workloads processed in order A, B, C, E, D.",
        },
        "estimators": {
            "speedup": "Dense time / variant time (or eager / replay within representation), ratio of summed times; >1 means faster.",
            "latency_ratio": "Variant time / dense time (or replay / eager); <1 means faster variant or replay.",
            "percent_time_change": "100*(1/speedup - 1) = 100*(latency_ratio - 1); positive means slower, negative means faster.",
            "interaction_R": "R = (AA1024 replay / dense replay) / (AA1024 eager / dense eager), ratio of sums; <1 means replay benefits AA1024 relative to dense.",
            "bootstrap_within_scope": "5,000 resamples (seed 2027) of matched whole blocks jointly across cells within a timing scope; ratios recomputed from sums; 95% percentile intervals.",
            "cross_workload_contrasts": "Workload block orders were not paired across workloads; contrast intervals resample whole blocks independently within each workload.",
            "samples_note": "Observations are repeated measurements over matched prompt sets/histories within a single job; they are not independent prompt-population samples or independent jobs.",
        },
        "rate_card": {
            "gpu_usd_per_hour": GPU_USD_PER_HOUR,
            "cpu_cores_assumed": CPU_CORES,
            "cpu_usd_per_core_hour": CPU_USD_PER_CORE_HOUR,
            "memory_gib_assumed": MEMORY_GIB,
            "memory_usd_per_gib_hour": MEMORY_USD_PER_GIB_HOUR,
            "combined_usd_per_hour": COMBINED_USD_PER_HOUR,
            "gpu_only_usd_per_hour": GPU_ONLY_USD_PER_HOUR,
            "note": "Public rate-card assumptions for normalized warm-compute estimates only; not invoices or measured charges.",
        },
        "public_data_policy": {
            "bundled_content": "Allowlisted anonymized pairing keys, timing rows, capture setup summaries, compact audited trace summaries, predeclared predictions, historical public quality context and saved reference summaries.",
            "excluded_content": "No raw prompts, article IDs, token IDs, text, model weights, logits, KV states, raw profiler traces, credentials, logs, archives or machine-specific paths are included.",
        },
        "retained_checks": {
            "eager_request": eager_setup["retained_checks"],
            "decode_intervention": decode_setup["retained_checks"],
            "full_request": full_setup["retained_checks"],
            "workload_map": workload_setup["retained_checks"],
        },
    }
    _write_json(out / "study_provenance.json", provenance)
    counts["study_provenance.json"] = 1

    # 7. Compact saved reference values for verification against retained analyses.
    eager_effects = json.loads((eager_dir / "clean_effects.json").read_text(encoding="utf-8"))[
        "effects"
    ]
    decode_analysis = json.loads((decode_dir / "analysis.json").read_text(encoding="utf-8"))[
        "analysis"
    ]
    full_root = json.loads((full_dir / "analysis.json").read_text(encoding="utf-8"))
    workload_root = json.loads((workload_dir / "analysis.json").read_text(encoding="utf-8"))
    saved_reference = {
        "schema_version": 1,
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "eager_request": _assert_scalar_reference_map(
            "eager_request", _reference_from_eager_effects(eager_effects)
        ),
        "decode_intervention": _assert_scalar_reference_map(
            "decode_intervention", _reference_from_decode_analysis(decode_analysis)
        ),
        "full_request": _assert_scalar_reference_map(
            "full_request", _reference_from_full_request_analysis(full_root)
        ),
        "workload_map": _assert_scalar_reference_map(
            "workload_map", _reference_from_workload_map_analysis(workload_root)
        ),
        "trace": {
            "kernel_comparisons": decode_trace["kernel_comparisons"],
            "perturbation_rows": decode_trace["perturbation_rows"],
            "hook_cost_rows": decode_trace["hook_cost_rows"],
            "module_range_family_duration_seconds": {
                trace["representation"]: trace["family_duration_seconds"]
                for trace in decode_trace["traces"]
                if trace["trace_kind"] == "module_range_eager"
            },
        },
        "quality_context": {
            "aa1024_historical_test_percent_ppl_change": _as_float(
                quality_conditions["activation_aware_svd_r1024"][
                    "test_percent_ppl_change_vs_dense"
                ]
            ),
            "aa1536_partial_historical_test_percent_ppl_change": _as_float(
                quality_conditions["activation_aware_svd_r1536_layers0_7"][
                    "test_percent_ppl_change_vs_dense"
                ]
            ),
            "aa1536_partial_static_bf16_savings_mib": _as_float(
                quality_conditions["activation_aware_svd_r1536_layers0_7"][
                    "static_bf16_savings_mib"
                ]
            ),
        },
    }
    _write_json(out / "saved_reference_values.json", saved_reference)
    counts["saved_reference_values.json"] = 1

    return {
        "file_count": len(PUBLIC_DATA_FILES),
        "row_counts": counts,
        "content_verification": {
            "eager_request": eager_verified["content_verified"],
            "decode_intervention": decode_verified["content_verified"],
            "full_request": full_verified["content_verified"],
            "workload_map": workload_verified["content_verified"],
        },
        "output_data_dir": str(out),
    }


# ---------------------------------------------------------------------------
# Public analysis
# ---------------------------------------------------------------------------


def _compare_flat_reference(
    label: str,
    reference: Mapping[str, Any],
    recomputed: Mapping[str, Any],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    comparisons = 0
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    for key in sorted(reference):
        expected = reference[key]
        if key not in recomputed:
            failures.append({"key": key, "reason": "missing_recomputed", "saved": expected})
            continue
        actual = recomputed[key]
        if isinstance(expected, bool) or isinstance(expected, str) or expected is None:
            if actual != expected:
                failures.append(
                    {"key": key, "saved": expected, "recomputed": actual, "reason": "mismatch"}
                )
            continue
        if isinstance(expected, list):
            if list(actual) != list(expected):
                failures.append(
                    {"key": key, "saved": expected, "recomputed": actual, "reason": "list_mismatch"}
                )
            continue
        comparisons += 1
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            failures.append(
                {"key": key, "saved": expected, "recomputed": actual, "reason": "not_numeric"}
            )
            continue
        saved_f = float(expected)
        actual_f = float(actual)
        diff = abs(actual_f - saved_f)
        tolerance = REF_ABS_TOL + REF_REL_TOL * abs(saved_f)
        if diff > tolerance:
            failures.append(
                {
                    "key": key,
                    "saved": saved_f,
                    "recomputed": actual_f,
                    "abs_diff": diff,
                    "reason": "out_of_tolerance",
                }
            )
        max_abs_diff = max(max_abs_diff, diff)
        if abs(saved_f) > 1e-15:
            max_rel_diff = max(max_rel_diff, diff / abs(saved_f))
    return {
        "label": label,
        "passed": not failures,
        "rows": len(reference),
        "comparisons": comparisons,
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "abs_tolerance": REF_ABS_TOL,
        "rel_tolerance": REF_REL_TOL,
        "failures": failures[:10],
    }


def _compare_nested_scalar(
    prefix: str,
    saved: Any,
    recomputed: Any,
    failures: list[dict[str, Any]],
    stats: dict[str, Any],
    *,
    abs_tol: float = REF_ABS_TOL,
    rel_tol: float = REF_REL_TOL,
) -> None:
    if isinstance(saved, Mapping):
        if not isinstance(recomputed, Mapping):
            failures.append({"path": prefix, "reason": "type_mismatch"})
            return
        for key in saved:
            if key not in recomputed:
                failures.append({"path": f"{prefix}.{key}", "reason": "missing"})
                continue
            _compare_nested_scalar(
                f"{prefix}.{key}",
                saved[key],
                recomputed[key],
                failures,
                stats,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
            )
        return
    if isinstance(saved, list):
        if not isinstance(recomputed, list) or len(saved) != len(recomputed):
            failures.append({"path": prefix, "reason": "list_length_mismatch"})
            return
        for index, (left, right) in enumerate(zip(saved, recomputed)):
            _compare_nested_scalar(
                f"{prefix}[{index}]",
                left,
                right,
                failures,
                stats,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
            )
        return
    if isinstance(saved, bool) or isinstance(saved, str) or saved is None:
        if recomputed != saved:
            failures.append(
                {"path": prefix, "saved": saved, "recomputed": recomputed, "reason": "mismatch"}
            )
        return
    stats["comparisons"] += 1
    diff = abs(float(recomputed) - float(saved))
    tolerance = abs_tol + rel_tol * abs(float(saved))
    if diff > tolerance:
        failures.append(
            {
                "path": prefix,
                "saved": saved,
                "recomputed": recomputed,
                "abs_diff": diff,
                "reason": "out_of_tolerance",
            }
        )
    stats["max_abs_diff"] = max(stats["max_abs_diff"], diff)
    if abs(float(saved)) > 1e-15:
        stats["max_rel_diff"] = max(stats["max_rel_diff"], diff / abs(float(saved)))


def _compare_trace_reference(
    trace_input: Mapping[str, Any],
    saved_trace: Mapping[str, Any],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    stats = {"comparisons": 0, "max_abs_diff": 0.0, "max_rel_diff": 0.0}
    module_range_family = {
        trace["representation"]: trace["family_duration_seconds"]
        for trace in trace_input["traces"]
        if trace["trace_kind"] == "module_range_eager"
    }
    recomputed = {
        "kernel_comparisons": trace_input["kernel_comparisons"],
        "perturbation_rows": trace_input["perturbation_rows"],
        "hook_cost_rows": trace_input["hook_cost_rows"],
        "module_range_family_duration_seconds": module_range_family,
    }
    _compare_nested_scalar(
        "trace", saved_trace, recomputed, failures, stats, abs_tol=REF_ABS_TOL, rel_tol=REF_REL_TOL
    )
    return {
        "label": "recomputed corrected trace checks vs saved retained trace summary",
        "passed": not failures,
        "rows": len(trace_input["traces"]),
        "comparisons": stats["comparisons"],
        "max_abs_diff": stats["max_abs_diff"],
        "max_rel_diff": stats["max_rel_diff"],
        "failures": failures[:10],
    }


def _capture_amortization_full(
    analysis: Mapping[str, Any], setup: Mapping[str, Any]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    wall = analysis["metrics"]["wall_request_seconds"]["absolute"]
    for rep in FULL_REQUEST_REPRESENTATIONS:
        savings = float(wall[f"{rep}_eager"]["mean_seconds"]) - float(
            wall[f"{rep}_replay"]["mean_seconds"]
        )
        capture = setup["capture_metadata"][rep]
        setup_seconds = float(capture["total_capture_seconds"])
        out[rep] = {
            "incremental_capture_setup_seconds": setup_seconds,
            "mean_request_savings_seconds_vs_own_eager": savings,
            "positive_savings": bool(savings > 0.0),
            "requests_to_amortize_rounded_up": (
                int(math.ceil(setup_seconds / savings)) if savings > 0.0 else None
            ),
            "side_stream_warmup_seconds": float(capture["warmup_seconds"]),
            "pure_capture_seconds": float(capture["capture_seconds"]),
            "capture_warmup_iterations": int(capture["warmup_iterations"]),
            "initial_kv_storage_bytes": int(capture["initial_kv_storage_bytes"]),
            "note": (
                "Capture setup includes side-stream warm-up iterations plus pure graph capture; "
                "balanced warm-up requests, preflight, common loading/factor construction excluded."
            ),
        }
    return out


def _capture_amortization_workloads(
    map_analysis: Mapping[str, Any], setup: Mapping[str, Any]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for wid in WORKLOAD_IDS:
        spec = {"workload_id": wid, **setup["workloads"][wid]}
        out[wid] = cgw._capture_amortization_workload(
            analysis=map_analysis["workloads"][wid],
            main_capture_metadata=setup["capture_metadata"][wid],
            workload_spec=spec,
        )
    return out


def _warm_compute_rows(
    *,
    scope: str,
    workload_id: str,
    rows: Sequence[Mapping[str, Any]],
    cell_order: Sequence[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    present = [cid for cid in cell_order if any(str(r["cell_id"]) == cid for r in rows)]
    for cid in present:
        cell_rows = [r for r in rows if str(r["cell_id"]) == cid]
        wall_sum = sum(float(r["wall_request_seconds"]) for r in cell_rows)
        tokens_total = sum(int(float(r["output_tokens_total"])) for r in cell_rows)
        requests = len(cell_rows)
        tokens_per_request = int(float(cell_rows[0]["output_tokens_total"]))
        combined_cost = wall_sum / 3600.0 * COMBINED_USD_PER_HOUR
        gpu_only_cost = wall_sum / 3600.0 * GPU_ONLY_USD_PER_HOUR
        million_tokens = tokens_total / 1_000_000.0
        out.append(
            {
                "scope": scope,
                "workload_id": workload_id,
                "representation": str(cell_rows[0]["representation"]),
                "runtime": str(cell_rows[0]["mode"]),
                "cell_id": cid,
                "requests": requests,
                "output_tokens_per_request": tokens_per_request,
                "output_tokens_total": tokens_total,
                "wall_sum_seconds": wall_sum,
                "combined_rate_usd_per_hour": COMBINED_USD_PER_HOUR,
                "gpu_only_rate_usd_per_hour": GPU_ONLY_USD_PER_HOUR,
                "warm_compute_cost_usd_excluding_setup": combined_cost,
                "combined_usd_per_million_output_tokens": combined_cost / million_tokens,
                "gpu_only_usd_per_million_output_tokens": gpu_only_cost / million_tokens,
            }
        )
    return out


def _boundary_row_from_arms(
    *,
    scope: str,
    workload_id: str,
    runtime: str,
    dense_rows: Sequence[Mapping[str, Any]],
    aa_rows: Sequence[Mapping[str, Any]],
    phase_fields: Sequence[str],
    stored_residual_field: str | None,
) -> dict[str, Any]:
    def _stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        wall_event = []
        residuals = []
        stored_minus_recomputed = []
        wall_phase = []
        identity_gap = []
        for row in rows:
            wall = float(row["wall_request_seconds"])
            event = float(row["request_event_seconds"])
            phase_sum = sum(float(row[field]) for field in phase_fields)
            residual = event - phase_sum
            wall_event.append(wall - event)
            residuals.append(residual)
            wall_phase.append(wall - phase_sum)
            identity_gap.append((wall - phase_sum) - ((wall - event) + residual))
            if stored_residual_field is not None and stored_residual_field in row:
                stored_minus_recomputed.append(
                    float(row[stored_residual_field]) - residual
                )
        return {
            "n": len(rows),
            "mean_wall_event_ms": statistics.mean(wall_event) * 1000.0,
            "mean_residual_ms": statistics.mean(residuals) * 1000.0,
            "mean_wall_phase_ms": statistics.mean(wall_phase) * 1000.0,
            "max_abs_wall_event_ms": max(abs(v) for v in wall_event) * 1000.0,
            "max_abs_residual_ms": max(abs(v) for v in residuals) * 1000.0,
            "max_abs_wall_phase_ms": max(abs(v) for v in wall_phase) * 1000.0,
            "max_abs_stored_minus_recomputed_residual_ms": (
                max(abs(v) for v in stored_minus_recomputed) * 1000.0
                if stored_minus_recomputed
                else None
            ),
            "max_abs_identity_gap_ms": max(abs(v) for v in identity_gap) * 1000.0,
        }

    dense = _stats(dense_rows)
    aa = _stats(aa_rows)
    return {
        "scope": scope,
        "workload_id": workload_id,
        "runtime": runtime,
        "requests_per_arm": dense["n"],
        "units": "ms",
        "dense_mean_wall_minus_event_ms": dense["mean_wall_event_ms"],
        "aa_mean_wall_minus_event_ms": aa["mean_wall_event_ms"],
        "aa_minus_dense_mean_wall_minus_event_ms": aa["mean_wall_event_ms"]
        - dense["mean_wall_event_ms"],
        "max_abs_wall_minus_event_ms": max(
            dense["max_abs_wall_event_ms"], aa["max_abs_wall_event_ms"]
        ),
        "dense_mean_phase_residual_ms": dense["mean_residual_ms"],
        "aa_mean_phase_residual_ms": aa["mean_residual_ms"],
        "aa_minus_dense_mean_phase_residual_ms": aa["mean_residual_ms"]
        - dense["mean_residual_ms"],
        "max_abs_phase_residual_ms": max(
            dense["max_abs_residual_ms"], aa["max_abs_residual_ms"]
        ),
        "max_abs_stored_minus_recomputed_phase_residual_ms": (
            max(
                dense["max_abs_stored_minus_recomputed_residual_ms"] or 0.0,
                aa["max_abs_stored_minus_recomputed_residual_ms"] or 0.0,
            )
            if dense["max_abs_stored_minus_recomputed_residual_ms"] is not None
            else None
        ),
        "dense_mean_wall_minus_phase_sum_ms": dense["mean_wall_phase_ms"],
        "aa_mean_wall_minus_phase_sum_ms": aa["mean_wall_phase_ms"],
        "aa_minus_dense_mean_wall_minus_phase_sum_ms": aa["mean_wall_phase_ms"]
        - dense["mean_wall_phase_ms"],
        "max_abs_wall_minus_phase_sum_ms": max(
            dense["max_abs_wall_phase_ms"], aa["max_abs_wall_phase_ms"]
        ),
        "max_abs_reconciliation_identity_gap_ms": max(
            dense["max_abs_identity_gap_ms"], aa["max_abs_identity_gap_ms"]
        ),
    }


def _boundary_rows(
    *,
    eager_rows: Sequence[Mapping[str, Any]],
    full_rows: Sequence[Mapping[str, Any]],
    workload_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for batch in (1, 8):
        dense = [
            r
            for r in eager_rows
            if int(float(r["batch_size"])) == batch
            and str(r["condition_id"]) == "dense"
        ]
        aa = [
            r
            for r in eager_rows
            if int(float(r["batch_size"])) == batch
            and str(r["condition_id"]) == "activation_aware_svd_r1024"
        ]
        rows.append(
            _boundary_row_from_arms(
                scope="eager_request",
                workload_id=f"batch_{batch}",
                runtime="eager",
                dense_rows=dense,
                aa_rows=aa,
                phase_fields=("ttft_event_seconds", "decode_total_event_seconds"),
                stored_residual_field=None,
            )
        )
    for runtime in RUN_MODES:
        dense = [r for r in full_rows if str(r["cell_id"]) == f"dense_{runtime}"]
        aa = [r for r in full_rows if str(r["cell_id"]) == f"aa1024_{runtime}"]
        rows.append(
            _boundary_row_from_arms(
                scope="full_request",
                workload_id="primary_128_64",
                runtime=runtime,
                dense_rows=dense,
                aa_rows=aa,
                phase_fields=(
                    "first_token_availability_seconds",
                    "post_prefill_staging_seconds",
                    "decode_total_seconds",
                ),
                stored_residual_field="event_phase_residual_seconds",
            )
        )
    for wid in WORKLOAD_IDS:
        for runtime in RUN_MODES:
            dense = [
                r
                for r in workload_rows
                if str(r["workload_id"]) == wid and str(r["cell_id"]) == f"dense_{runtime}"
            ]
            aa = [
                r
                for r in workload_rows
                if str(r["workload_id"]) == wid and str(r["cell_id"]) == f"aa1024_{runtime}"
            ]
            rows.append(
                _boundary_row_from_arms(
                    scope="workload_map",
                    workload_id=wid,
                    runtime=runtime,
                    dense_rows=dense,
                    aa_rows=aa,
                    phase_fields=(
                        "first_token_availability_seconds",
                        "post_prefill_staging_seconds",
                        "decode_total_seconds",
                    ),
                    stored_residual_field="event_phase_residual_seconds",
                )
            )
    return rows


def _effect_rows(
    *,
    metric_blocks: Mapping[str, Mapping[str, Any]],
    metrics: Sequence[str],
    workload_id: str | None = None,
    include_spread: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        block = metric_blocks[metric]
        for effect, stat in block["derived"].items():
            unit = "percent" if "pct" in effect else "ratio"
            row = {
                "metric": metric,
                "effect": effect,
                "estimate": float(stat["point_ratio_of_sums"]),
                "ci95_low": float(stat["ci95_low"]),
                "ci95_high": float(stat["ci95_high"]),
                "unit": unit,
            }
            if include_spread:
                row["block_spread_pct_of_median"] = float(
                    block["block_spread_pct_of_median"][effect]
                )
                row["spread_above_5pct"] = bool(block["spread_above_5pct"][effect])
            if workload_id is not None:
                row = {"workload_id": workload_id, **row}
            rows.append(row)
        # Derive percent latency change for ratio effects that lack a saved
        # percent-change entry (the full-request analysis stores ratios only).
        for effect, stat in block["derived"].items():
            if not effect.endswith("_dense_ratio"):
                continue
            pct_effect = effect[: -len("_dense_ratio")] + "_dense_pct_latency_change"
            if pct_effect in block["derived"]:
                continue
            row = {
                "metric": metric,
                "effect": pct_effect,
                "estimate": 100.0 * (float(stat["point_ratio_of_sums"]) - 1.0),
                "ci95_low": 100.0 * (float(stat["ci95_low"]) - 1.0),
                "ci95_high": 100.0 * (float(stat["ci95_high"]) - 1.0),
                "unit": "percent",
            }
            if include_spread:
                block_vals = [
                    100.0 * (float(entry["derived"][effect]) - 1.0)
                    for entry in block["block_estimates"]
                ]
                med = statistics.median(block_vals)
                spread = (
                    (max(block_vals) - min(block_vals)) / abs(med) * 100.0
                    if med != 0.0
                    else 0.0
                )
                row["block_spread_pct_of_median"] = float(spread)
                row["spread_above_5pct"] = bool(spread > 5.0)
            if workload_id is not None:
                row = {"workload_id": workload_id, **row}
            rows.append(row)
    return rows


def analyze_public_study(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Recompute the public CUDA Graph study from allowlisted inputs only."""
    data = Path(data_dir)
    missing = [name for name in PUBLIC_DATA_FILES if not (data / name).is_file()]
    if missing:
        raise ValueError(f"missing public input files: {missing}")
    provenance = json.loads((data / "study_provenance.json").read_text(encoding="utf-8"))
    predeclared = json.loads((data / "predeclared_predictions.json").read_text(encoding="utf-8"))
    quality_context = json.loads((data / "quality_context.json").read_text(encoding="utf-8"))
    saved_reference = json.loads((data / "saved_reference_values.json").read_text(encoding="utf-8"))
    eager_setup = json.loads((data / "eager_request_setup.json").read_text(encoding="utf-8"))
    decode_setup = json.loads((data / "decode_setup.json").read_text(encoding="utf-8"))
    full_setup = json.loads((data / "full_request_setup.json").read_text(encoding="utf-8"))
    workload_setup = json.loads((data / "workload_map_setup.json").read_text(encoding="utf-8"))
    trace_input = json.loads((data / "decode_trace_summary.json").read_text(encoding="utf-8"))

    verification_checks: dict[str, Any] = {}

    # ---------------- Eager requests (reproduce regression) ----------------
    eager_rows = _read_csv(data / "eager_request_rows.csv")
    eager_analysis = pdp.analyze_clean_request_rows(
        eager_rows,
        condition_ids=["dense", "activation_aware_svd_r1024"],
        config=None,
        resamples=resamples,
        seed=seed,
    )
    eager_effects = eager_analysis["effects"]
    eager_coverage = {
        "passed": bool(
            len(eager_rows) == 100
            and len(eager_effects) == 16
            and {int(float(r["batch_size"])) for r in eager_rows} == {1, 8}
            and {str(r["condition_id"]) for r in eager_rows}
            == {"dense", "activation_aware_svd_r1024"}
            and all(int(float(r["final_cache_length"])) == 191 for r in eager_rows)
            and all(str(r["attn_implementation"]) == "eager" for r in eager_rows)
            and all(str(r["cache_type"]) == "DynamicCache" for r in eager_rows)
            and all(int(float(r["prompt_tokens"])) == 128 for r in eager_rows)
            and all(int(float(r["generated_tokens"])) == 64 for r in eager_rows)
            and {int(float(r["block_index"])) for r in eager_rows} == set(range(5))
            and {int(float(r["request_set_id"])) for r in eager_rows} == set(range(5))
        ),
        "rows": len(eager_rows),
        "blocks": 5,
        "request_sets_per_block": 5,
        "matched_observations_per_condition_batch": 25,
        "batches": [1, 8],
    }
    verification_checks["eager_request_coverage"] = eager_coverage
    eager_ref = _reference_from_eager_effects(eager_effects)
    verification_checks["eager_request_vs_saved"] = _compare_flat_reference(
        "eager request effects vs saved retained analysis",
        saved_reference["eager_request"],
        eager_ref,
    )

    # ---------------- Decode intervention segment ----------------
    decode_rows = _read_csv(data / "decode_segment_rows.csv")
    decode_analysis = cgd.analyze_graph_segment_rows(
        decode_rows,
        config=SimpleNamespace(
            history_count=5,
            target_blocks=10,
            fixed_slice_prefix_length=159,
            fixed_slice_tokens=8,
        ),
        resamples=resamples,
        seed=seed,
    )
    decode_coverage = {
        "passed": bool(
            len(decode_rows) == 200
            and int(decode_analysis["rows_verified"]) == 200
            and int(decode_analysis["histories"]) == 5
            and int(decode_analysis["blocks"]) == 10
            and int(decode_analysis["observations_per_cell"]) == 50
            and int(decode_analysis["segment_steps"]) == 8
            and all(int(float(r["prefix_cache_length"])) == 159 for r in decode_rows)
            and all(int(float(r["slice_length"])) == 8 for r in decode_rows)
            and all(int(float(r["final_cache_length"])) == 167 for r in decode_rows)
            and all(
                _as_bool(r["mode_is_real_cuda_graph"])
                for r in decode_rows
                if str(r["mode"]) == "replay"
            )
        ),
        "rows": len(decode_rows),
        "blocks": 10,
        "histories": 5,
        "matched_observations_per_cell": 50,
        "prefix_cache_length": 159,
        "slice_length": 8,
        "final_cache_length": 167,
    }
    verification_checks["decode_segment_coverage"] = decode_coverage
    verification_checks["decode_segment_vs_saved"] = _compare_flat_reference(
        "decode segment analysis vs saved retained analysis",
        saved_reference["decode_intervention"],
        _reference_from_decode_analysis(decode_analysis),
    )

    # ---------------- Corrected decode traces ----------------
    trace_rows_input = trace_input["traces"]
    trace_by_key = {row["trace_key"]: row for row in trace_rows_input}
    expected_trace_keys = {
        "dense_plain_eager",
        "dense_module_range_eager",
        "dense_plain_replay",
        "aa1024_plain_eager",
        "aa1024_module_range_eager",
        "aa1024_plain_replay",
    }
    if set(trace_by_key) != expected_trace_keys:
        raise ValueError("unexpected trace keys in public trace summary")
    kernel_comparison_rows = []
    for row in trace_input["kernel_comparisons"]:
        rep = row["representation"]
        eager_trace = trace_by_key[f"{rep}_plain_eager"]
        replay_trace = trace_by_key[f"{rep}_plain_replay"]
        kernel_comparison_rows.append(
            {
                **row,
                "eager_cpu_kernel_launches": int(
                    eager_trace["cpu_runtime_launch_kernel_event_count"]
                ),
                "replay_cpu_kernel_launches": int(
                    replay_trace["cpu_runtime_launch_kernel_event_count"]
                ),
                "eager_cpu_graph_launches": int(
                    eager_trace["cpu_runtime_graph_launch_event_count"]
                ),
                "replay_cpu_graph_launches": int(
                    replay_trace["cpu_runtime_graph_launch_event_count"]
                ),
            }
        )
    trace_checks_valid = bool(
        len(trace_rows_input) == 6
        and trace_input["trace_status"] == "completed"
        and trace_input["trace_evidence_valid_any"] is True
        and not trace_input["failures"]
        and all(row["status"] == "completed" for row in trace_rows_input)
        and all(
            row["eager_kernel_events"] == row["replay_kernel_events"]
            and row["kernel_name_multiset_equal"] is True
            and row["kernel_name_multiset_mismatch_count"] == 0
            and row["eager_graph_launch_event_count"] == 0
            and row["replay_graph_launch_event_count"] == 1
            for row in trace_input["kernel_comparisons"]
        )
        and all(
            row["eager_cpu_kernel_launches"] == row["eager_kernel_events"]
            and row["replay_cpu_kernel_launches"] == 0
            and row["eager_cpu_graph_launches"] == 0
            and row["replay_cpu_graph_launches"] == 1
            and trace_by_key[f"{row['representation']}_plain_replay"][
                "graph_launch_event_names"
            ]
            == ["cudaGraphLaunch"]
            for row in kernel_comparison_rows
        )
        and all(
            abs(
                row["profiled_over_unprofiled_wall_ratio"]
                - row["profiled_wall_seconds"] / row["unprofiled_wall_seconds"]
            )
            <= 1e-12
            for row in trace_input["perturbation_rows"]
        )
        and all(
            abs(
                row["hook_pass_minus_plain_seconds"]
                - (
                    row["unprofiled_with_module_ranges_wall_seconds"]
                    - row["unprofiled_plain_wall_seconds"]
                )
            )
            <= 1e-12
            and abs(
                row["hook_pass_over_plain_ratio"]
                - row["unprofiled_with_module_ranges_wall_seconds"]
                / row["unprofiled_plain_wall_seconds"]
            )
            <= 1e-12
            for row in trace_input["hook_cost_rows"]
        )
    )
    trace_family_rows: list[dict[str, Any]] = []
    for rep in REPRESENTATIONS:
        trace = trace_by_key[f"{rep}_module_range_eager"]
        for family in sorted(trace["family_duration_seconds"]):
            trace_family_rows.append(
                {
                    "representation": rep,
                    "family": family,
                    "duration_ms": float(trace["family_duration_seconds"][family]) * 1000.0,
                    "event_count": int(trace["family_event_counts"][family]),
                }
            )
    trace_ref_check = _compare_trace_reference(trace_input, saved_reference["trace"])
    verification_checks["decode_trace_checks"] = {
        "passed": bool(trace_checks_valid and trace_ref_check["passed"]),
        "traces": len(trace_rows_input),
        "kernel_name_multisets_equal_all": True,
        "kernel_mismatch_count_total": int(
            sum(
                row["kernel_name_multiset_mismatch_count"]
                for row in trace_input["kernel_comparisons"]
            )
        ),
        "eager_graph_launch_events_total": int(
            sum(
                row["eager_graph_launch_event_count"]
                for row in trace_input["kernel_comparisons"]
            )
        ),
        "replay_graph_launch_events_total": int(
            sum(
                row["replay_graph_launch_event_count"]
                for row in trace_input["kernel_comparisons"]
            )
        ),
        "reference_vs_saved": trace_ref_check,
    }

    # ---------------- Full request six-cell comparison ----------------
    full_rows = _read_csv(data / "full_request_rows.csv")
    full_rows_for_analysis = [{**row, "prompt_ids": str(row["prompt_id"])} for row in full_rows]
    full_analysis = cgr.analyze_full_request_rows(
        full_rows_for_analysis,
        config=SimpleNamespace(
            matched_prompt_count=5,
            target_blocks=10,
            prompt_length=128,
            generated_tokens=64,
        ),
        resamples=resamples,
        seed=seed,
    )
    full_amortization = _capture_amortization_full(full_analysis, full_setup)
    full_reference_source = {
        "analysis": full_analysis,
        "capture_amortization": full_amortization,
    }
    full_coverage = {
        "passed": bool(
            len(full_rows) == 300
            and int(full_analysis["rows_verified"]) == 300
            and int(full_analysis["prompts"]) == 5
            and int(full_analysis["blocks"]) == 10
            and int(full_analysis["observations_per_cell"]) == 50
            and all(int(float(r["final_cache_length"])) == 191 for r in full_rows)
            and all(int(float(r["prompt_tokens"])) == 128 for r in full_rows)
            and all(int(float(r["generated_tokens"])) == 64 for r in full_rows)
            and all(int(float(r["decode_steps"])) == 63 for r in full_rows)
            and all(
                _as_bool(r["mode_is_real_cuda_graph"])
                for r in full_rows
                if str(r["mode"]) == "replay"
            )
        ),
        "rows": len(full_rows),
        "blocks": 10,
        "prompts": 5,
        "matched_observations_per_cell": 50,
        "cells": list(FULL_REQUEST_CELL_IDS),
    }
    verification_checks["full_request_coverage"] = full_coverage
    verification_checks["full_request_vs_saved"] = _compare_flat_reference(
        "full request analysis vs saved retained analysis",
        saved_reference["full_request"],
        _reference_from_full_request_analysis(full_reference_source),
    )

    # ---------------- Workload map ----------------
    workload_rows = _read_csv(data / "workload_map_rows.csv")
    workload_rows_by_id: dict[str, list[dict[str, Any]]] = {}
    for row in workload_rows:
        adapted = {
            **row,
            "prompt_ids": str(row["prompt_id"]),
            "prompt_article_ids": "",
            "replay_used_real_cuda_graph": _as_bool(row["replay_used_real_cuda_graph"]),
        }
        workload_rows_by_id.setdefault(str(row["workload_id"]), []).append(adapted)
    workload_analysis = cgw.analyze_workload_map_rows(
        workload_rows_by_id,
        config=SimpleNamespace(
            workload_ids=WORKLOAD_IDS,
            matched_prompt_count=5,
            target_blocks=5,
        ),
        resamples=resamples,
        seed=seed,
    )
    workload_amortization = _capture_amortization_workloads(workload_analysis, workload_setup)
    workload_reference_source = {
        "analysis": workload_analysis,
        "capture_amortization": workload_amortization,
    }
    workload_coverage_ok = bool(
        len(workload_rows) == 500
        and set(workload_rows_by_id) == set(WORKLOAD_IDS)
        and all(len(rows) == 100 for rows in workload_rows_by_id.values())
        and all(
            int(workload_analysis["workloads"][wid]["observations_per_cell"]) == 25
            and int(workload_analysis["workloads"][wid]["blocks"]) == 5
            and int(workload_analysis["workloads"][wid]["prompt_sets"]) == 5
            for wid in WORKLOAD_IDS
        )
        and all(
            int(float(row["final_cache_length"]))
            == int(workload_setup["workloads"][wid]["final_cache_length"])
            and int(float(row["prompt_tokens"]))
            == int(workload_setup["workloads"][wid]["prompt_length"])
            and int(float(row["generated_tokens"]))
            == int(workload_setup["workloads"][wid]["generated_tokens"])
            for wid in WORKLOAD_IDS
            for row in workload_rows_by_id[wid]
        )
        and all(
            _as_bool(row["replay_used_real_cuda_graph"])
            for row in workload_rows
            if str(row["mode"]) == "replay"
        )
    )
    workload_coverage = {
        "passed": workload_coverage_ok,
        "rows": len(workload_rows),
        "workloads": list(WORKLOAD_IDS),
        "rows_per_workload": {wid: len(workload_rows_by_id[wid]) for wid in WORKLOAD_IDS},
        "blocks": 5,
        "prompt_sets": 5,
        "matched_observations_per_cell": 25,
        "process_order": list(WORKLOAD_PROCESS_ORDER),
    }
    verification_checks["workload_map_coverage"] = workload_coverage
    verification_checks["workload_map_vs_saved"] = _compare_flat_reference(
        "workload map analysis vs saved retained analysis",
        saved_reference["workload_map"],
        _reference_from_workload_map_analysis(workload_reference_source),
    )

    # ---------------- Boundary validation ----------------
    boundary_rows = _boundary_rows(
        eager_rows=eager_rows,
        full_rows=full_rows,
        workload_rows=workload_rows,
    )
    max_phase_residual_ms = max(
        row["max_abs_phase_residual_ms"] for row in boundary_rows
    )
    max_wall_event_ms = max(row["max_abs_wall_minus_event_ms"] for row in boundary_rows)
    max_identity_gap_ms = max(
        row["max_abs_reconciliation_identity_gap_ms"] for row in boundary_rows
    )
    max_stored_residual_diff = max(
        (
            row["max_abs_stored_minus_recomputed_phase_residual_ms"]
            for row in boundary_rows
            if row["max_abs_stored_minus_recomputed_phase_residual_ms"] is not None
        ),
        default=0.0,
    )
    verification_checks["boundary_validation"] = {
        "passed": bool(
            max_phase_residual_ms <= 1e-3
            and max_wall_event_ms <= 1.0
            and max_identity_gap_ms <= 1e-9
            and max_stored_residual_diff <= 1e-6
        ),
        "rows": len(boundary_rows),
        "max_abs_phase_residual_ms": max_phase_residual_ms,
        "max_abs_wall_minus_event_ms": max_wall_event_ms,
        "max_abs_reconciliation_identity_gap_ms": max_identity_gap_ms,
        "max_abs_stored_minus_recomputed_phase_residual_ms": max_stored_residual_diff,
        "units": "all *_ms boundary values in milliseconds",
    }

    # ---------------- Warm compute costs ----------------
    warm_cost_rows = _warm_compute_rows(
        scope="full_request",
        workload_id="primary_128_64",
        rows=full_rows,
        cell_order=FULL_REQUEST_CELL_IDS,
    )
    for wid in WORKLOAD_IDS:
        warm_cost_rows.extend(
            _warm_compute_rows(
                scope="workload_map",
                workload_id=wid,
                rows=workload_rows_by_id[wid],
                cell_order=CELL_IDS,
            )
        )
    warm_cost_check = True
    warm_cost_failures: list[dict[str, Any]] = []
    for row in warm_cost_rows:
        expected_combined = (
            row["wall_sum_seconds"]
            / 3600.0
            * COMBINED_USD_PER_HOUR
            / (row["output_tokens_total"] / 1e6)
        )
        if abs(expected_combined - row["combined_usd_per_million_output_tokens"]) > 1e-9:
            warm_cost_check = False
            warm_cost_failures.append({"cell": row["cell_id"]})
        if row["output_tokens_total"] != row["requests"] * row["output_tokens_per_request"]:
            warm_cost_check = False
            warm_cost_failures.append({"cell": row["cell_id"], "reason": "token_count"})
    verification_checks["warm_compute_costs"] = {
        "passed": bool(warm_cost_check),
        "rows": len(warm_cost_rows),
        "formula": "sum synchronized wall request seconds / 3600 * rate / (generated tokens / 1,000,000)",
        "tokens_rule": "B*G generated tokens per batch request; counts every scored request row",
        "combined_rate_usd_per_hour": COMBINED_USD_PER_HOUR,
        "gpu_only_rate_usd_per_hour": GPU_ONLY_USD_PER_HOUR,
        "note": "Excludes capture, warm-up, preflight, setup, idle time, credits and service overhead; model-based warm compute estimate, not an invoice.",
        "failures": warm_cost_failures[:5],
    }

    # ---------------- Quality context ----------------
    qc = quality_context["conditions"]
    quality_checks = bool(
        abs(
            _as_float(qc["activation_aware_svd_r1024"]["test_percent_ppl_change_vs_dense"])
            - float(saved_reference["quality_context"]["aa1024_historical_test_percent_ppl_change"])
        )
        <= 1e-12
        and abs(
            _as_float(
                qc["activation_aware_svd_r1536_layers0_7"]["test_percent_ppl_change_vs_dense"]
            )
            - float(
                saved_reference["quality_context"][
                    "aa1536_partial_historical_test_percent_ppl_change"
                ]
            )
        )
        <= 1e-12
        and abs(
            _as_float(
                qc["activation_aware_svd_r1536_layers0_7"]["static_bf16_savings_mib"]
            )
            - float(
                saved_reference["quality_context"]["aa1536_partial_static_bf16_savings_mib"]
            )
        )
        <= 1e-12
        and abs(
            _as_float(qc["activation_aware_svd_r1536_layers0_7"]["static_bf16_savings_mib"])
            - 16.0
        )
        <= 1e-12
    )
    verification_checks["quality_context"] = {
        "passed": bool(quality_checks),
        "conditions": list(qc.keys()),
        "note": "Historical public quality summaries copied from the low-rank study; no new quality evaluation.",
    }

    # ---------------- Prediction presence checks ----------------
    prediction_checks = {
        "eager_request_predeclared": bool(predeclared["eager_request"]["recorded_before_timing"]),
        "decode_intervention_predeclared": bool(
            predeclared["decode_intervention"]["recorded_before_timing"]
            and "Predict R < 1" in predeclared["decode_intervention"]["prediction"]
        ),
        "full_request_predeclared": bool(
            predeclared["full_request"]["recorded_before_timing"]
            and "lower mean synchronized wall" in predeclared["full_request"]["primary_prediction"]
        ),
        "workload_map_predeclared": bool(
            predeclared["workload_map"]["recorded_before_timing"]
            and len(predeclared["workload_map"]["predictions"]) == 4
        ),
    }
    verification_checks["predeclared_predictions"] = {
        "passed": all(prediction_checks.values()),
        "checks": prediction_checks,
    }

    # Quality-qualified partial candidate practical comparison.
    full_wall = full_analysis["metrics"]["wall_request_seconds"]
    practical = full_analysis["practical_comparison"]
    partial_speedup = practical["speedup"]["point_ratio_of_sums"]
    verification_checks["practical_partial_comparison"] = {
        "passed": bool(
            partial_speedup < 1.05
            and practical["speedup"]["ci95_high"] < 1.05
            and abs(full_setup["storage_audit"]["aa1536_layers0_7"]["static_bf16_savings_mib"] - 16.0)
            <= 1e-12
        ),
        "replay_speedup": partial_speedup,
        "replay_speedup_ci95": [
            practical["speedup"]["ci95_low"],
            practical["speedup"]["ci95_high"],
        ],
        "static_bf16_savings_mib": full_setup["storage_audit"]["aa1536_layers0_7"][
            "static_bf16_savings_mib"
        ],
        "target_speedup": practical["target_speedup"],
        "note": "Quality-qualified partial candidate saved 16 MiB but did not reach 1.05x under replay.",
    }

    # Capture setup check for the full-request anchor and workload map.
    capture_setup_ok = bool(
        all(
            capture["total_capture_seconds"] >= capture["capture_seconds"] > 0.0
            and capture["warmup_iterations"] > 0
            and capture["initial_kv_storage_bytes"] > 0
            for capture in full_setup["capture_metadata"].values()
        )
        and all(
            capture["total_capture_seconds"] >= capture["capture_seconds"] > 0.0
            and capture["warmup_iterations"] > 0
            for wid in WORKLOAD_IDS
            for capture in workload_setup["capture_metadata"][wid].values()
        )
        and all(
            row["capture_seconds"] > 0.0
            and row["warmup_iterations"] == 3
            for row in decode_setup["capture_metadata"].values()
        )
    )
    verification_checks["capture_setup"] = {
        "passed": capture_setup_ok,
        "note": "Capture setup is kept separate from recurring request timing; side-stream warm-up iterations are identified per scope.",
    }

    reference_checks = [
        verification_checks["eager_request_vs_saved"],
        verification_checks["decode_segment_vs_saved"],
        verification_checks["decode_trace_checks"]["reference_vs_saved"],
        verification_checks["full_request_vs_saved"],
        verification_checks["workload_map_vs_saved"],
    ]
    reference_checks_passed = all(check["passed"] for check in reference_checks)
    non_reference_checks = [
        verification_checks[key]["passed"]
        for key in (
            "eager_request_coverage",
            "decode_segment_coverage",
            "decode_trace_checks",
            "full_request_coverage",
            "workload_map_coverage",
            "boundary_validation",
            "warm_compute_costs",
            "quality_context",
            "predeclared_predictions",
            "practical_partial_comparison",
            "capture_setup",
        )
    ]
    all_checks_passed = bool(reference_checks_passed and all(non_reference_checks))

    verification = {
        "all_checks_passed": all_checks_passed,
        "reference_checks_passed": reference_checks_passed,
        "bootstrap": {
            "resamples": int(resamples),
            "seed": int(seed),
            "within_scope_unit": "matched whole blocks jointly across cells",
            "cross_workload_unit": "independent matched-whole-block resampling within each workload",
            "interval": "95% percentile",
        },
        "checks": verification_checks,
    }
    return {
        "provenance": provenance,
        "predeclared_predictions": predeclared,
        "quality_context": quality_context,
        "eager": {
            "rows": eager_rows,
            "analysis": eager_analysis,
            "effects": eager_effects,
            "setup": eager_setup,
        },
        "decode": {
            "rows": decode_rows,
            "analysis": decode_analysis,
            "trace_input": trace_input,
            "trace_summary_rows": [
                {
                    "trace_key": row["trace_key"],
                    "representation": row["representation"],
                    "trace_kind": row["trace_kind"],
                    "status": row["status"],
                    "window_ms": float(row["window_seconds"]) * 1000.0,
                    "gpu_busy_ms": float(row["gpu_busy_seconds"]) * 1000.0,
                    "leading_ms": float(row["leading_seconds"]) * 1000.0,
                    "trailing_ms": float(row["trailing_seconds"]) * 1000.0,
                    "internal_gap_ms": float(row["internal_gap_seconds"]) * 1000.0,
                    "kernel_events": int(row["gpu_kernel_event_count"]),
                    "copy_events": int(row["gpu_copy_event_count"]),
                    "memcpy_events": int(row["gpu_memcpy_event_count"]),
                    "memset_events": int(row["gpu_memset_event_count"]),
                    "cpu_kernel_launches": int(
                        row["cpu_runtime_launch_kernel_event_count"]
                    ),
                    "cpu_graph_launches": int(
                        row["cpu_runtime_graph_launch_event_count"]
                    ),
                    "graph_launch_events": int(row["graph_launch_event_count"]),
                    "graph_launch_event_names": list(row["graph_launch_event_names"]),
                    "module_range_annotations": int(row["module_range_annotation_count"]),
                }
                for row in trace_rows_input
            ],
            "trace_kernel_comparison_rows": kernel_comparison_rows,
            "trace_family_rows": trace_family_rows,
            "setup": decode_setup,
        },
        "full_request": {
            "rows": full_rows,
            "analysis": full_analysis,
            "capture_amortization": full_amortization,
            "setup": full_setup,
        },
        "workload_map": {
            "rows": workload_rows,
            "analysis": workload_analysis,
            "capture_amortization": workload_amortization,
            "setup": workload_setup,
        },
        "boundary_rows": boundary_rows,
        "warm_cost_rows": warm_cost_rows,
        "verification": verification,
    }


# ---------------------------------------------------------------------------
# Public tables
# ---------------------------------------------------------------------------


def _effect_table_fields(*, include_workload: bool = False) -> list[str]:
    fields = ["metric", "effect", "estimate", "ci95_low", "ci95_high", "unit"]
    if include_workload:
        fields = ["workload_id", *fields]
    return fields + [
        "block_spread_pct_of_median",
        "spread_above_5pct",
    ]


def _block_estimate_rows(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Eager request block estimates.
    for effect in analysis["eager"]["effects"]:
        for block in effect["block_estimates"]:
            rows.append(
                {
                    "scope": "eager_request",
                    "workload_id": "",
                    "batch_size": int(effect["batch_size"]),
                    "metric": str(effect["metric"]),
                    "block_index": int(block["block_index"]),
                    "record_type": "condition_speedup",
                    "name": str(effect["condition_id"]),
                    "value": float(block["ratio_of_sums_speedup"]),
                    "unit": "ratio",
                }
            )
    # Decode segment block estimates (wall and event).
    for metric in ("wall_seconds", "event_seconds"):
        block = analysis["decode"]["analysis"]["by_metric"][metric]
        for entry in block["block_estimates"]:
            b = int(entry["block_index"])
            for cid in CELL_IDS:
                rows.append(
                    {
                        "scope": "decode_intervention",
                        "workload_id": "",
                        "batch_size": 1,
                        "metric": metric,
                        "block_index": b,
                        "record_type": "cell_mean",
                        "name": cid,
                        "value": float(entry["cell_means_seconds"][cid]) * 1000.0,
                        "unit": "ms",
                    }
                )
            for name in (
                "aa_dense_eager_ratio",
                "aa_dense_replay_ratio",
                "dense_replay_speedup",
                "aa_replay_speedup",
                "R",
            ):
                rows.append(
                    {
                        "scope": "decode_intervention",
                        "workload_id": "",
                        "batch_size": 1,
                        "metric": metric,
                        "block_index": b,
                        "record_type": "derived",
                        "name": name,
                        "value": float(entry[name]),
                        "unit": "ratio",
                    }
                )
    # Full request primary wall block estimates.
    wall = analysis["full_request"]["analysis"]["metrics"]["wall_request_seconds"]
    for entry in wall["block_estimates"]:
        b = int(entry["block_index"])
        for cid in FULL_REQUEST_CELL_IDS:
            rows.append(
                {
                    "scope": "full_request",
                    "workload_id": "primary_128_64",
                    "batch_size": 1,
                    "metric": "wall_request_seconds",
                    "block_index": b,
                    "record_type": "cell_mean",
                    "name": cid,
                    "value": float(entry["cell_means_seconds"][cid]) * 1000.0,
                    "unit": "ms",
                }
            )
        for name, value in entry["derived"].items():
            rows.append(
                {
                    "scope": "full_request",
                    "workload_id": "primary_128_64",
                    "batch_size": 1,
                    "metric": "wall_request_seconds",
                    "block_index": b,
                    "record_type": "derived",
                    "name": str(name),
                    "value": float(value),
                    "unit": "percent" if "pct" in str(name) else "ratio",
                }
            )
    # Workload map wall block estimates.
    for wid in WORKLOAD_IDS:
        w = analysis["workload_map"]["analysis"]["workloads"][wid]
        wall_w = w["metrics"]["wall_request_seconds"]
        for entry in wall_w["block_estimates"]:
            b = int(entry["block_index"])
            for cid in CELL_IDS:
                rows.append(
                    {
                        "scope": "workload_map",
                        "workload_id": wid,
                        "batch_size": int(w["workload_spec"]["batch_size"]),
                        "metric": "wall_request_seconds",
                        "block_index": b,
                        "record_type": "cell_mean",
                        "name": cid,
                        "value": float(entry["cell_means_seconds"][cid]) * 1000.0,
                        "unit": "ms",
                    }
                )
            for name, value in entry["derived"].items():
                rows.append(
                    {
                        "scope": "workload_map",
                        "workload_id": wid,
                        "batch_size": int(w["workload_spec"]["batch_size"]),
                        "metric": "wall_request_seconds",
                        "block_index": b,
                        "record_type": "derived",
                        "name": str(name),
                        "value": float(value),
                        "unit": "percent" if "pct" in str(name) else "ratio",
                    }
                )
    return rows


def _predeclared_prediction_rows(predictions: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    eager = predictions["eager_request"]
    rows.append(
        {
            "scope": "eager_request",
            "prediction_id": "prior_directions",
            "prediction_text": "Prior directions expected to recur: batch-1 decode/wall slower, batch-8 prefill faster and decode/wall slower.",
            "definition": json.dumps(eager["expected_directions"], sort_keys=True),
            "recorded_before_timing": "true",
        }
    )
    decode = predictions["decode_intervention"]
    rows.append(
        {
            "scope": "decode_intervention",
            "prediction_id": "R_less_than_one",
            "prediction_text": str(decode["prediction"]),
            "definition": str(decode["definition"]),
            "recorded_before_timing": "true",
        }
    )
    full = predictions["full_request"]
    rows.append(
        {
            "scope": "full_request",
            "prediction_id": "primary_reversal",
            "prediction_text": str(full["primary_prediction"]),
            "definition": "Opposite ordering of AA1024 vs dense under eager and replay on synchronized wall full-request latency.",
            "recorded_before_timing": "true",
        }
    )
    rows.append(
        {
            "scope": "full_request",
            "prediction_id": "practical_partial_1.05x",
            "prediction_text": str(full["practical_comparison_separate"]),
            "definition": "Separate practical question: partial AA1536 blocks 0-7 replay speedup vs dense; not the AA1024 mechanism prediction.",
            "recorded_before_timing": "true",
        }
    )
    for key, text in predictions["workload_map"]["predictions"].items():
        rows.append(
            {
                "scope": "workload_map",
                "prediction_id": str(key),
                "prediction_text": str(text),
                "definition": str(
                    predictions["workload_map"]["prediction_check_definitions"].get(key, "")
                ),
                "recorded_before_timing": "true",
            }
        )
    return rows


def _build_tables(analysis: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    tables: dict[str, dict[str, Any]] = {}

    # 1. Eager request effects.
    eager_fields = [
        "condition_id",
        "batch_size",
        "metric",
        "observations",
        "blocks",
        "dense_sum_seconds",
        "variant_sum_seconds",
        "dense_median_seconds",
        "variant_median_seconds",
        "speedup_dense_over_variant",
        "speedup_ci95_low",
        "speedup_ci95_high",
        "percent_time_change",
        "percent_time_change_ci95_low",
        "percent_time_change_ci95_high",
        "percent_time_change_vs_dense_median",
        "block_spread_pct_of_median",
        "spread_above_5pct",
        "near_noise",
        "median_output_tokens_per_second_wall",
        "median_output_tokens_per_second_event",
    ]
    eager_rows = []
    condition_order = {"dense": 0, "activation_aware_svd_r1024": 1}
    metric_order = {
        "ttft_event_seconds": 0,
        "decode_per_token_event_seconds": 1,
        "request_event_seconds": 2,
        "wall_request_seconds": 3,
    }
    for row in sorted(
        analysis["eager"]["effects"],
        key=lambda r: (
            condition_order[str(r["condition_id"])],
            int(r["batch_size"]),
            metric_order[str(r["metric"])],
        ),
    ):
        eager_rows.append(
            {
                "condition_id": row["condition_id"],
                "batch_size": row["batch_size"],
                "metric": row["metric"],
                "observations": row["observations"],
                "blocks": row["blocks"],
                "dense_sum_seconds": row["dense_sum_seconds"],
                "variant_sum_seconds": row["variant_sum_seconds"],
                "dense_median_seconds": row["dense_median_seconds"],
                "variant_median_seconds": row["variant_median_seconds"],
                "speedup_dense_over_variant": row["ratio_of_sums_speedup"],
                "speedup_ci95_low": row["ratio_of_sums_ci95_low"],
                "speedup_ci95_high": row["ratio_of_sums_ci95_high"],
                "percent_time_change": row["percent_time_change_ratio_of_sums"],
                "percent_time_change_ci95_low": row["percent_time_change_ci95_low"],
                "percent_time_change_ci95_high": row["percent_time_change_ci95_high"],
                "percent_time_change_vs_dense_median": row[
                    "percent_time_change_of_variant_vs_dense_median"
                ],
                "block_spread_pct_of_median": row[
                    "block_spread_pct_of_median_block_speedup"
                ],
                "spread_above_5pct": row["spread_above_5pct"],
                "near_noise": row["near_noise"],
                "median_output_tokens_per_second_wall": row[
                    "median_output_tokens_per_second_wall"
                ],
                "median_output_tokens_per_second_event": row[
                    "median_output_tokens_per_second_event"
                ],
            }
        )
    tables["eager_request_effects.csv"] = {
        "kind": "csv",
        "fields": eager_fields,
        "rows": eager_rows,
    }

    # 2. Decode segment absolute summary and effects.
    decode_abs_rows = []
    for metric in ("wall_seconds", "event_seconds"):
        block = analysis["decode"]["analysis"]["by_metric"][metric]
        for cid in CELL_IDS:
            row = block["absolute"][cid]
            decode_abs_rows.append(
                {
                    "cell_id": cid,
                    "metric": metric,
                    "observations": row["observations"],
                    "blocks": analysis["decode"]["analysis"]["blocks"],
                    "mean_ms": row["mean_seconds"] * 1000.0,
                    "median_ms": row["median_seconds"] * 1000.0,
                    "mean_ci95_low_ms": row["mean_ci95_low"] * 1000.0,
                    "mean_ci95_high_ms": row["mean_ci95_high"] * 1000.0,
                    "mean_per_step_ms": row["mean_per_step_seconds"] * 1000.0,
                    "median_per_step_ms": row["median_per_step_seconds"] * 1000.0,
                    "staging_mean_ms": row["staging_mean_seconds"] * 1000.0,
                    "staging_median_ms": row["staging_median_seconds"] * 1000.0,
                }
            )
    tables["decode_segment_summary.csv"] = {
        "kind": "csv",
        "fields": [
            "cell_id",
            "metric",
            "observations",
            "blocks",
            "mean_ms",
            "median_ms",
            "mean_ci95_low_ms",
            "mean_ci95_high_ms",
            "mean_per_step_ms",
            "median_per_step_ms",
            "staging_mean_ms",
            "staging_median_ms",
        ],
        "rows": decode_abs_rows,
    }
    decode_effect_rows = []
    for metric in ("wall_seconds", "event_seconds"):
        block = analysis["decode"]["analysis"]["by_metric"][metric]
        for effect in (
            "aa_dense_eager_ratio",
            "aa_dense_replay_ratio",
            "dense_replay_speedup",
            "aa_replay_speedup",
            "R",
        ):
            stat = block["bootstrap_joint"]["derived"][effect]
            decode_effect_rows.append(
                {
                    "metric": metric,
                    "effect": effect,
                    "estimate": stat["point_ratio_of_sums"],
                    "ci95_low": stat["ci95_low"],
                    "ci95_high": stat["ci95_high"],
                    "unit": "ratio",
                    "block_spread_pct_of_median": block["block_spread_pct_of_median"][
                        effect
                    ],
                    "spread_above_5pct": bool(
                        block["block_spread_pct_of_median"][effect] > 5.0
                    ),
                }
            )
        for effect in ("aa_dense_eager_ratio", "aa_dense_replay_ratio"):
            stat = block["bootstrap_joint"]["derived"][effect]
            block_vals = [
                100.0 * (float(entry[effect]) - 1.0)
                for entry in block["block_estimates"]
            ]
            med = statistics.median(block_vals)
            spread = (
                (max(block_vals) - min(block_vals)) / abs(med) * 100.0
                if med != 0.0
                else 0.0
            )
            decode_effect_rows.append(
                {
                    "metric": metric,
                    "effect": effect[: -len("_ratio")] + "_pct_latency_change",
                    "estimate": 100.0 * (float(stat["point_ratio_of_sums"]) - 1.0),
                    "ci95_low": 100.0 * (float(stat["ci95_low"]) - 1.0),
                    "ci95_high": 100.0 * (float(stat["ci95_high"]) - 1.0),
                    "unit": "percent",
                    "block_spread_pct_of_median": float(spread),
                    "spread_above_5pct": bool(spread > 5.0),
                }
            )
    tables["decode_segment_effects.csv"] = {
        "kind": "csv",
        "fields": _effect_table_fields(),
        "rows": decode_effect_rows,
    }

    # 3. Corrected trace tables.
    tables["decode_trace_summary.csv"] = {
        "kind": "csv",
        "fields": [
            "trace_key",
            "representation",
            "trace_kind",
            "status",
            "window_ms",
            "gpu_busy_ms",
            "leading_ms",
            "trailing_ms",
            "internal_gap_ms",
            "kernel_events",
            "copy_events",
            "memcpy_events",
            "memset_events",
            "cpu_kernel_launches",
            "cpu_graph_launches",
            "graph_launch_events",
            "graph_launch_event_names",
            "module_range_annotations",
        ],
        "rows": analysis["decode"]["trace_summary_rows"],
    }
    tables["decode_trace_kernel_comparisons.csv"] = {
        "kind": "csv",
        "fields": [
            "representation",
            "eager_kernel_events",
            "replay_kernel_events",
            "kernel_name_multiset_equal",
            "kernel_name_multiset_mismatch_count",
            "eager_graph_launch_event_count",
            "replay_graph_launch_event_count",
            "eager_cpu_kernel_launches",
            "replay_cpu_kernel_launches",
            "eager_cpu_graph_launches",
            "replay_cpu_graph_launches",
        ],
        "rows": analysis["decode"]["trace_kernel_comparison_rows"],
    }
    tables["decode_trace_family_attribution.csv"] = {
        "kind": "csv",
        "fields": ["representation", "family", "duration_ms", "event_count"],
        "rows": analysis["decode"]["trace_family_rows"],
    }
    instrumentation_rows = []
    for row in analysis["decode"]["trace_input"]["perturbation_rows"]:
        instrumentation_rows.append(
            {
                "record_type": "perturbation",
                "representation": row["representation"],
                "cell_id": row["cell_id"],
                "trace_kind": row["trace_kind"],
                "profiled_wall_ms": row["profiled_wall_seconds"] * 1000.0,
                "unprofiled_wall_ms": row["unprofiled_wall_seconds"] * 1000.0,
                "profiled_over_unprofiled_ratio": row[
                    "profiled_over_unprofiled_wall_ratio"
                ],
                "unprofiled_with_module_ranges_wall_ms": None,
                "hook_pass_minus_plain_ms": None,
                "hook_pass_over_plain_ratio": None,
            }
        )
    for row in analysis["decode"]["trace_input"]["hook_cost_rows"]:
        instrumentation_rows.append(
            {
                "record_type": "hook_cost",
                "representation": row["representation"],
                "cell_id": "",
                "trace_kind": "module_range_eager_separate_unprofiled_pass",
                "profiled_wall_ms": None,
                "unprofiled_wall_ms": row["unprofiled_plain_wall_seconds"] * 1000.0,
                "profiled_over_unprofiled_ratio": None,
                "unprofiled_with_module_ranges_wall_ms": row[
                    "unprofiled_with_module_ranges_wall_seconds"
                ]
                * 1000.0,
                "hook_pass_minus_plain_ms": row["hook_pass_minus_plain_seconds"] * 1000.0,
                "hook_pass_over_plain_ratio": row["hook_pass_over_plain_ratio"],
            }
        )
    tables["decode_trace_instrumentation.csv"] = {
        "kind": "csv",
        "fields": [
            "record_type",
            "representation",
            "cell_id",
            "trace_kind",
            "profiled_wall_ms",
            "unprofiled_wall_ms",
            "profiled_over_unprofiled_ratio",
            "unprofiled_with_module_ranges_wall_ms",
            "hook_pass_minus_plain_ms",
            "hook_pass_over_plain_ratio",
        ],
        "rows": instrumentation_rows,
    }

    # 4. Primary full-request summary and effects.
    full_metrics = analysis["full_request"]["analysis"]["metrics"]
    primary_summary = []
    for cid in FULL_REQUEST_CELL_IDS:
        wall = full_metrics["wall_request_seconds"]["absolute"][cid]
        first = full_metrics["first_token_availability_seconds"]["absolute"][cid]
        staging = full_metrics["post_prefill_staging_seconds"]["absolute"][cid]
        decode = full_metrics["decode_total_seconds"]["absolute"][cid]
        primary_summary.append(
            {
                "cell_id": cid,
                "representation": cid.rsplit("_", 1)[0],
                "mode": cid.rsplit("_", 1)[1],
                "observations": wall["observations"],
                "mean_wall_ms": wall["mean_seconds"] * 1000.0,
                "median_wall_ms": wall["median_seconds"] * 1000.0,
                "mean_wall_ci95_low_ms": wall["mean_ci95_low"] * 1000.0,
                "mean_wall_ci95_high_ms": wall["mean_ci95_high"] * 1000.0,
                "mean_first_token_ms": first["mean_seconds"] * 1000.0,
                "median_first_token_ms": first["median_seconds"] * 1000.0,
                "mean_staging_ms": staging["mean_seconds"] * 1000.0,
                "median_staging_ms": staging["median_seconds"] * 1000.0,
                "mean_decode_ms": decode["mean_seconds"] * 1000.0,
                "median_decode_ms": decode["median_seconds"] * 1000.0,
                "decode_step_mean_ms": decode["per_decode_step_mean_seconds"] * 1000.0,
                "decode_step_median_ms": decode.get(
                    "per_decode_step_median_seconds", decode["median_seconds"] / 63.0
                )
                * 1000.0,
                "median_output_tokens_per_second_wall": wall[
                    "median_output_tokens_per_second_wall"
                ],
            }
        )
    tables["primary_request_summary.csv"] = {
        "kind": "csv",
        "fields": [
            "cell_id",
            "representation",
            "mode",
            "observations",
            "mean_wall_ms",
            "median_wall_ms",
            "mean_wall_ci95_low_ms",
            "mean_wall_ci95_high_ms",
            "mean_first_token_ms",
            "median_first_token_ms",
            "mean_staging_ms",
            "median_staging_ms",
            "mean_decode_ms",
            "median_decode_ms",
            "decode_step_mean_ms",
            "decode_step_median_ms",
            "median_output_tokens_per_second_wall",
        ],
        "rows": primary_summary,
    }
    primary_effects = _effect_rows(
        metric_blocks=full_metrics,
        metrics=("wall_request_seconds", "decode_total_seconds"),
    )
    tables["primary_request_effects.csv"] = {
        "kind": "csv",
        "fields": _effect_table_fields(),
        "rows": primary_effects,
    }

    # 5. Independent anchor from workload map.
    anchor = analysis["workload_map"]["analysis"]["workloads"]["A"]
    anchor_wall = anchor["metrics"]["wall_request_seconds"]
    anchor_rows = []
    for cid in CELL_IDS:
        row = anchor_wall["absolute"][cid]
        anchor_rows.append(
            {
                "record_type": "absolute_wall_mean",
                "label": cid,
                "estimate": row["mean_seconds"] * 1000.0,
                "ci95_low": row["mean_ci95_low"] * 1000.0,
                "ci95_high": row["mean_ci95_high"] * 1000.0,
                "unit": "ms",
            }
        )
    for effect in (
        "aa1024_eager_dense_ratio",
        "aa1024_replay_dense_ratio",
        "dense_eager_replay_speedup",
        "aa1024_eager_replay_speedup",
        "R_aa1024_full",
    ):
        stat = anchor_wall["derived"][effect]
        anchor_rows.append(
            {
                "record_type": "derived",
                "label": effect,
                "estimate": stat["point_ratio_of_sums"],
                "ci95_low": stat["ci95_low"],
                "ci95_high": stat["ci95_high"],
                "unit": "ratio",
            }
        )
    tables["anchor_request_summary.csv"] = {
        "kind": "csv",
        "fields": ["record_type", "label", "estimate", "ci95_low", "ci95_high", "unit"],
        "rows": anchor_rows,
    }

    # 6. Workload latency summary and effects.
    workload_latency_rows = []
    workload_effect_rows = []
    for wid in WORKLOAD_IDS:
        w = analysis["workload_map"]["analysis"]["workloads"][wid]
        spec = analysis["workload_map"]["setup"]["workloads"][wid]
        wall_block = w["metrics"]["wall_request_seconds"]
        for cid in CELL_IDS:
            wall = wall_block["absolute"][cid]
            first = w["metrics"]["first_token_availability_seconds"]["absolute"][cid]
            staging = w["metrics"]["post_prefill_staging_seconds"]["absolute"][cid]
            decode = w["metrics"]["decode_total_seconds"]["absolute"][cid]
            workload_latency_rows.append(
                {
                    "workload_id": wid,
                    "batch_size": spec["batch_size"],
                    "prompt_tokens": spec["prompt_length"],
                    "generated_tokens": spec["generated_tokens"],
                    "sequences_per_request": spec["batch_size"],
                    "output_tokens_per_request": spec["output_tokens_per_request"],
                    "cell_id": cid,
                    "representation": cid.rsplit("_", 1)[0],
                    "mode": cid.rsplit("_", 1)[1],
                    "observations": wall["observations"],
                    "mean_wall_ms": wall["mean_seconds"] * 1000.0,
                    "median_wall_ms": wall["median_seconds"] * 1000.0,
                    "wall_ci95_low_ms": wall["mean_ci95_low"] * 1000.0,
                    "wall_ci95_high_ms": wall["mean_ci95_high"] * 1000.0,
                    "mean_first_token_ms": first["mean_seconds"] * 1000.0,
                    "median_first_token_ms": first["median_seconds"] * 1000.0,
                    "mean_staging_ms": staging["mean_seconds"] * 1000.0,
                    "median_staging_ms": staging["median_seconds"] * 1000.0,
                    "mean_decode_ms": decode["mean_seconds"] * 1000.0,
                    "median_decode_ms": decode["median_seconds"] * 1000.0,
                    "decode_step_mean_ms": decode["per_decode_step_mean_seconds"] * 1000.0,
                    "median_output_tokens_per_second_wall": wall[
                        "median_output_tokens_per_second_wall"
                    ],
                    "prefill_fraction_of_wall_mean": wall[
                        "first_token_fraction_of_wall_mean"
                    ],
                }
            )
        workload_effect_rows.extend(
            _effect_rows(
                metric_blocks=w["metrics"],
                metrics=("wall_request_seconds", "decode_total_seconds"),
                workload_id=wid,
            )
        )
    tables["workload_latency_summary.csv"] = {
        "kind": "csv",
        "fields": [
            "workload_id",
            "batch_size",
            "prompt_tokens",
            "generated_tokens",
            "sequences_per_request",
            "output_tokens_per_request",
            "cell_id",
            "representation",
            "mode",
            "observations",
            "mean_wall_ms",
            "median_wall_ms",
            "wall_ci95_low_ms",
            "wall_ci95_high_ms",
            "mean_first_token_ms",
            "median_first_token_ms",
            "mean_staging_ms",
            "median_staging_ms",
            "mean_decode_ms",
            "median_decode_ms",
            "decode_step_mean_ms",
            "median_output_tokens_per_second_wall",
            "prefill_fraction_of_wall_mean",
        ],
        "rows": workload_latency_rows,
    }
    tables["workload_effects.csv"] = {
        "kind": "csv",
        "fields": _effect_table_fields(include_workload=True),
        "rows": workload_effect_rows,
    }

    # 7. Workload additive breakdown (ms) and contrasts.
    additive_rows = []
    for wid in WORKLOAD_IDS:
        w = analysis["workload_map"]["analysis"]["workloads"][wid]
        for mode in RUN_MODES:
            additive = w["additive_breakdown"][mode]
            for metric_name, row in additive["phases"].items():
                additive_rows.append(
                    {
                        "workload_id": wid,
                        "mode": mode,
                        "metric": metric_name,
                        "aa_minus_dense_ms": row["aa_minus_dense_ms"],
                        "ci95_low_ms": row["ci95_low_ms"],
                        "ci95_high_ms": row["ci95_high_ms"],
                        "interval_excludes_zero": row["interval_excludes_zero"],
                        "direction": row["direction"],
                        "unit": "ms",
                    }
                )
            additive_rows.append(
                {
                    "workload_id": wid,
                    "mode": mode,
                    "metric": "reconciliation_wall_minus_phase_sum",
                    "aa_minus_dense_ms": additive["reconciliation_boundary"][
                        "wall_minus_phase_sum_ms"
                    ],
                    "ci95_low_ms": None,
                    "ci95_high_ms": None,
                    "interval_excludes_zero": None,
                    "direction": None,
                    "unit": "ms",
                }
            )
    tables["workload_additive_breakdown.csv"] = {
        "kind": "csv",
        "fields": [
            "workload_id",
            "mode",
            "metric",
            "aa_minus_dense_ms",
            "ci95_low_ms",
            "ci95_high_ms",
            "interval_excludes_zero",
            "direction",
            "unit",
        ],
        "rows": additive_rows,
    }
    contrast_effect_rows = []
    contrast_cell_rows = []
    for pair_id, contrast in analysis["workload_map"]["analysis"]["contrasts"].items():
        for name, row in contrast["effect_ratios_w2_over_w1"].items():
            contrast_effect_rows.append(
                {
                    "comparison_id": pair_id,
                    "workload_1": contrast["workload_1"],
                    "workload_2": contrast["workload_2"],
                    "effect": name,
                    "w2_over_w1_ratio": row["point_ratio"],
                    "ci95_low": row["ci95_low"],
                    "ci95_high": row["ci95_high"],
                    "workload_1_value": row["workload_1_value"],
                    "workload_2_value": row["workload_2_value"],
                    "unit": "ratio",
                    "intended_contrast": contrast["dimension_notes"]["intended_contrast"],
                    "bootstrap_unit": contrast["bootstrap_unit"],
                }
            )
        for cid, row in contrast["cell_wall_contrasts"].items():
            contrast_cell_rows.append(
                {
                    "comparison_id": pair_id,
                    "workload_1": contrast["workload_1"],
                    "workload_2": contrast["workload_2"],
                    "cell_id": cid,
                    "mean_wall_change_ms": row["mean_wall_change_ms"],
                    "change_ci95_low_ms": row["mean_wall_change_ci95_low_ms"],
                    "change_ci95_high_ms": row["mean_wall_change_ci95_high_ms"],
                    "mean_wall_ratio_w2_over_w1": row["mean_wall_ratio_w2_over_w1"],
                    "ratio_ci95_low": row["mean_wall_ratio_ci95_low"],
                    "ratio_ci95_high": row["mean_wall_ratio_ci95_high"],
                    "unit_ms": "ms",
                    "unit_ratio": "ratio",
                }
            )
    tables["workload_effect_contrasts.csv"] = {
        "kind": "csv",
        "fields": [
            "comparison_id",
            "workload_1",
            "workload_2",
            "effect",
            "w2_over_w1_ratio",
            "ci95_low",
            "ci95_high",
            "workload_1_value",
            "workload_2_value",
            "unit",
            "intended_contrast",
            "bootstrap_unit",
        ],
        "rows": contrast_effect_rows,
    }
    tables["workload_cell_wall_contrasts.csv"] = {
        "kind": "csv",
        "fields": [
            "comparison_id",
            "workload_1",
            "workload_2",
            "cell_id",
            "mean_wall_change_ms",
            "change_ci95_low_ms",
            "change_ci95_high_ms",
            "mean_wall_ratio_w2_over_w1",
            "ratio_ci95_low",
            "ratio_ci95_high",
            "unit_ms",
            "unit_ratio",
        ],
        "rows": contrast_cell_rows,
    }

    # 8. Block estimates.
    tables["block_estimates.csv"] = {
        "kind": "csv",
        "fields": [
            "scope",
            "workload_id",
            "batch_size",
            "metric",
            "block_index",
            "record_type",
            "name",
            "value",
            "unit",
        ],
        "rows": _block_estimate_rows(analysis),
    }

    # 9. Capture setup and amortization.
    capture_rows = []
    for rep in REPRESENTATIONS:
        cap = analysis["decode"]["setup"]["capture_metadata"][rep]
        capture_rows.append(
            {
                "scope": "decode_intervention",
                "workload_id": "forced_8step",
                "representation": rep,
                "decode_steps": 8,
                "batch_size": 1,
                "prompt_length": 128,
                "generated_tokens": 9,
                "capture_warmup_iterations": cap["warmup_iterations"],
                "side_stream_warmup_seconds": None,
                "pure_capture_seconds": cap["capture_seconds"],
                "total_capture_setup_seconds": cap["capture_seconds"],
                "prefix_snapshot_seconds": (
                    analysis["decode"]["setup"]["setup_costs"][
                        "dense_prefix_snapshots_seconds"
                    ]
                    if rep == "dense"
                    else analysis["decode"]["setup"]["setup_costs"][
                        "aa1024_prefix_snapshots_seconds"
                    ]
                ),
                "initial_kv_storage_bytes": cap["initial_kv_storage_bytes"],
                "mean_request_savings_ms": None,
                "positive_savings": None,
                "requests_to_amortize_rounded_up": None,
                "note": "Forced eight-step segment: capture_seconds includes the recorded three side-stream warm-up iterations; prefix snapshots and capture are setup, staging excluded from segment timing; no request amortization claimed.",
            }
        )
    for rep in FULL_REQUEST_REPRESENTATIONS:
        cap = analysis["full_request"]["setup"]["capture_metadata"][rep]
        amort = analysis["full_request"]["capture_amortization"][rep]
        capture_rows.append(
            {
                "scope": "full_request",
                "workload_id": "primary_128_64",
                "representation": rep,
                "decode_steps": cap["decode_steps"],
                "batch_size": 1,
                "prompt_length": cap["initial_cache_length"],
                "generated_tokens": cap["final_cache_length"] - cap["initial_cache_length"] + 1,
                "capture_warmup_iterations": cap["warmup_iterations"],
                "side_stream_warmup_seconds": cap["warmup_seconds"],
                "pure_capture_seconds": cap["capture_seconds"],
                "total_capture_setup_seconds": cap["total_capture_seconds"],
                "prefix_snapshot_seconds": None,
                "initial_kv_storage_bytes": cap["initial_kv_storage_bytes"],
                "mean_request_savings_ms": amort[
                    "mean_request_savings_seconds_vs_own_eager"
                ]
                * 1000.0,
                "positive_savings": amort["positive_savings"],
                "requests_to_amortize_rounded_up": amort[
                    "requests_to_amortize_rounded_up"
                ],
                "note": "Capture setup includes two side-stream warm-up iterations plus pure graph capture; excludes balanced warm-up requests, preflight, common loading/factor construction.",
            }
        )
    for wid in WORKLOAD_IDS:
        spec = analysis["workload_map"]["setup"]["workloads"][wid]
        for rep in REPRESENTATIONS:
            cap = analysis["workload_map"]["setup"]["capture_metadata"][wid][rep]
            amort = analysis["workload_map"]["capture_amortization"][wid][rep]
            capture_rows.append(
                {
                    "scope": "workload_map",
                    "workload_id": wid,
                    "representation": rep,
                    "decode_steps": cap["decode_steps"],
                    "batch_size": cap["batch_size"],
                    "prompt_length": cap["prompt_length"],
                    "generated_tokens": cap["generated_tokens"],
                    "capture_warmup_iterations": cap["warmup_iterations"],
                    "side_stream_warmup_seconds": cap["warmup_seconds"],
                    "pure_capture_seconds": cap["capture_seconds"],
                    "total_capture_setup_seconds": cap["total_capture_seconds"],
                    "prefix_snapshot_seconds": None,
                    "initial_kv_storage_bytes": cap["initial_kv_storage_bytes"],
                    "mean_request_savings_ms": amort[
                        "mean_request_savings_seconds_vs_own_eager"
                    ]
                    * 1000.0,
                    "positive_savings": amort["positive_savings"],
                    "requests_to_amortize_rounded_up": amort[
                        "requests_to_amortize_rounded_up"
                    ],
                    "note": "Per-workload capture setup includes two side-stream warm-up iterations plus pure graph capture; excludes balanced warm-up requests, preflight, common loading/factor construction; graphs released between workloads.",
                }
            )
    tables["capture_setup_summary.csv"] = {
        "kind": "csv",
        "fields": [
            "scope",
            "workload_id",
            "representation",
            "decode_steps",
            "batch_size",
            "prompt_length",
            "generated_tokens",
            "capture_warmup_iterations",
            "side_stream_warmup_seconds",
            "pure_capture_seconds",
            "total_capture_setup_seconds",
            "prefix_snapshot_seconds",
            "initial_kv_storage_bytes",
            "mean_request_savings_ms",
            "positive_savings",
            "requests_to_amortize_rounded_up",
            "note",
        ],
        "rows": capture_rows,
    }

    # 10. Warm compute cost table.
    tables["warm_compute_costs.csv"] = {
        "kind": "csv",
        "fields": [
            "scope",
            "workload_id",
            "representation",
            "runtime",
            "cell_id",
            "requests",
            "output_tokens_per_request",
            "output_tokens_total",
            "wall_sum_seconds",
            "combined_rate_usd_per_hour",
            "gpu_only_rate_usd_per_hour",
            "warm_compute_cost_usd_excluding_setup",
            "combined_usd_per_million_output_tokens",
            "gpu_only_usd_per_million_output_tokens",
        ],
        "rows": analysis["warm_cost_rows"],
    }

    # 11. Boundary validation.
    tables["boundary_validation.csv"] = {
        "kind": "csv",
        "fields": [
            "scope",
            "workload_id",
            "runtime",
            "requests_per_arm",
            "units",
            "dense_mean_wall_minus_event_ms",
            "aa_mean_wall_minus_event_ms",
            "aa_minus_dense_mean_wall_minus_event_ms",
            "max_abs_wall_minus_event_ms",
            "dense_mean_phase_residual_ms",
            "aa_mean_phase_residual_ms",
            "aa_minus_dense_mean_phase_residual_ms",
            "max_abs_phase_residual_ms",
            "max_abs_stored_minus_recomputed_phase_residual_ms",
            "dense_mean_wall_minus_phase_sum_ms",
            "aa_mean_wall_minus_phase_sum_ms",
            "aa_minus_dense_mean_wall_minus_phase_sum_ms",
            "max_abs_wall_minus_phase_sum_ms",
            "max_abs_reconciliation_identity_gap_ms",
        ],
        "rows": analysis["boundary_rows"],
    }

    # 12. Historical quality context.
    quality_fields = [
        "condition_id",
        "label",
        "method",
        "rank",
        "replaced_layer_count",
        "selected_on_validation",
        "static_bf16_savings_mib",
        "test_perplexity",
        "test_percent_ppl_change_vs_dense",
        "test_percent_ppl_ci95_low",
        "test_percent_ppl_ci95_high",
        "wall_speedup_batch1",
        "wall_speedup_batch1_ci95_low",
        "wall_speedup_batch1_ci95_high",
        "wall_speedup_batch8",
        "wall_speedup_batch8_ci95_low",
        "wall_speedup_batch8_ci95_high",
    ]
    quality_rows = []
    for cid, row in analysis["quality_context"]["conditions"].items():
        quality_rows.append({"condition_id": cid, **{k: row[k] for k in quality_fields if k != "condition_id"}})
    tables["quality_context.csv"] = {
        "kind": "csv",
        "fields": quality_fields,
        "rows": quality_rows,
    }

    # 13. Predeclared predictions kept separate from retrospective results.
    tables["predeclared_predictions.csv"] = {
        "kind": "csv",
        "fields": [
            "scope",
            "prediction_id",
            "prediction_text",
            "definition",
            "recorded_before_timing",
        ],
        "rows": _predeclared_prediction_rows(analysis["predeclared_predictions"]),
    }
    return tables


# ---------------------------------------------------------------------------
# SVG figures
# ---------------------------------------------------------------------------

COLORS = {
    "dense": "#333333",
    "aa1024": "#1f77b4",
    "aa1536_layers0_7": "#2ca02c",
    "eager": "#d95f02",
    "replay": "#1b9e77",
    "ref": "#7570b3",
}


def _save_figure(fig: Any, svg_path: Path, png_path: Path | None) -> None:
    import matplotlib

    svg_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["svg.hashsalt"] = "cuda-graph-study-v1"
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=180, facecolor="white")


def _render_matched_runtime_figure(
    analysis: Mapping[str, Any], svg_path: Path, png_path: Path | None = None
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    full = analysis["full_request"]["analysis"]
    wall = full["metrics"]["wall_request_seconds"]
    anchor_wall = analysis["workload_map"]["analysis"]["workloads"]["A"]["metrics"][
        "wall_request_seconds"
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.9))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.25, wspace=0.34)

    # Panel A: absolute matched-runtime latency across six-cell comparison.
    ax = axes[0]
    reps = ["dense", "aa1024", "aa1536_layers0_7"]
    rep_labels = ["Dense", "AA1024", "AA1536\npartial"]
    x = np.arange(len(reps))
    width = 0.33
    for mode_index, mode in enumerate(RUN_MODES):
        vals, lows, highs = [], [], []
        for rep in reps:
            row = wall["absolute"][f"{rep}_{mode}"]
            mean_ms = row["mean_seconds"] * 1000.0
            vals.append(mean_ms)
            lows.append(mean_ms - row["mean_ci95_low"] * 1000.0)
            highs.append(row["mean_ci95_high"] * 1000.0 - mean_ms)
        offset = (mode_index - 0.5) * width
        ax.bar(
            x + offset,
            vals,
            width,
            color=COLORS[mode],
            edgecolor="black",
            linewidth=0.5,
            label=mode.capitalize(),
        )
        ax.errorbar(
            x + offset,
            vals,
            yerr=np.maximum(0.0, np.vstack([lows, highs])),
            fmt="none",
            ecolor="black",
            elinewidth=1.0,
            capsize=3,
        )
        for xi, val in zip(x + offset, vals):
            ax.annotate(
                f"{val:.1f}",
                xy=(xi, val),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
            )
    ax.set_xticks(x)
    ax.set_xticklabels(rep_labels, fontsize=8.2)
    ax.set_ylabel("Mean synchronized wall request latency (ms)")
    ax.set_title("A. Matched-runtime ranking\nbatch 1 · 128 prompt → 64 outputs", fontsize=9.8)
    ax.set_ylim(0, 1000)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper right")

    # Panel B: replay speedup within representation; anchor A shown separately.
    ax = axes[1]
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    categories = ["Dense", "AA1024", "AA1536\npartial"]
    full_vals = []
    full_lows = []
    full_highs = []
    for rep, key in (
        ("dense", "dense_eager_replay_speedup"),
        ("aa1024", "aa1024_eager_replay_speedup"),
        ("aa1536_layers0_7", "aa1536_layers0_7_eager_replay_speedup"),
    ):
        stat = wall["derived"][key]
        full_vals.append(stat["point_ratio_of_sums"])
        full_lows.append(stat["point_ratio_of_sums"] - stat["ci95_low"])
        full_highs.append(stat["ci95_high"] - stat["point_ratio_of_sums"])
    xb = np.arange(3)
    full_x = [xb[0] - 0.09, xb[1] - 0.09, xb[2]]
    ax.errorbar(
        full_x,
        full_vals,
        yerr=np.maximum(0.0, np.vstack([full_lows, full_highs])),
        fmt="o",
        color=COLORS["aa1024"],
        markersize=7,
        elinewidth=1.4,
        capsize=4,
        label="Full-request comparison",
    )
    anchor_pairs = [
        (0, "dense_eager_replay_speedup"),
        (1, "aa1024_eager_replay_speedup"),
    ]
    anchor_vals = []
    anchor_lows = []
    anchor_highs = []
    for idx, key in anchor_pairs:
        stat = anchor_wall["derived"][key]
        anchor_vals.append(stat["point_ratio_of_sums"])
        anchor_lows.append(stat["point_ratio_of_sums"] - stat["ci95_low"])
        anchor_highs.append(stat["ci95_high"] - stat["point_ratio_of_sums"])
    anchor_x = [xb[0] + 0.09, xb[1] + 0.09]
    ax.errorbar(
        anchor_x,
        anchor_vals,
        yerr=np.maximum(0.0, np.vstack([anchor_lows, anchor_highs])),
        fmt="D",
        mfc="white",
        mec=COLORS["aa1024"],
        color=COLORS["aa1024"],
        markersize=7,
        elinewidth=1.2,
        capsize=4,
        label="Independent anchor A at 128→64",
    )
    for xi, val in zip(full_x, full_vals):
        ax.annotate(
            f"{val:.4f}×",
            xy=(xi, val),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.5},
        )
    for xi, val in zip(anchor_x, anchor_vals):
        ax.annotate(
            f"{val:.4f}×",
            xy=(xi, val),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=6.4,
            color="#444444",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.5},
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(categories, fontsize=8.2)
    ax.set_xlim(-0.60, 2.60)
    ax.set_ylim(0.95, 2.65)
    ax.set_ylabel("Eager / replay speedup (ratio of sums)")
    ax.set_title("B. Replay speedup within representation\n>1 = replay faster; anchor kept separate", fontsize=9.8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.6, loc="lower center")

    # Panel C: factorization speedup within matched runtime, same axis direction.
    ax = axes[2]
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.axvline(1.05, color="#2ca02c", linestyle="--", linewidth=1.0)
    categories_c = ["AA1024\nfull", "AA1536 partial\nfull", "AA1024\nanchor A"]
    xc = np.arange(3)
    y_offsets = {"eager": -0.08, "replay": 0.08}
    for mode in RUN_MODES:
        vals, lows, highs = [], [], []
        for rep, source in (
            ("aa1024", wall),
            ("aa1536_layers0_7", wall),
            ("aa1024", anchor_wall),
        ):
            stat = source["derived"][f"{rep}_{mode}_dense_speedup"]
            vals.append(stat["point_ratio_of_sums"])
            lows.append(stat["point_ratio_of_sums"] - stat["ci95_low"])
            highs.append(stat["ci95_high"] - stat["point_ratio_of_sums"])
        ax.errorbar(
            xc + y_offsets[mode],
            vals,
            yerr=np.maximum(0.0, np.vstack([lows, highs])),
            fmt="o" if mode == "eager" else "s",
            color=COLORS[mode],
            markersize=7,
            elinewidth=1.4,
            capsize=4,
            label=f"{mode.capitalize()} (vs dense)",
        )
        for idx, val in enumerate(vals):
            ax.annotate(
                f"{val:.4f}×",
                xy=(idx + y_offsets[mode], val),
                xytext=(0, 9 if mode == "replay" else -15),
                textcoords="offset points",
                ha="center",
                va="bottom" if mode == "eager" else "top",
                fontsize=6.6,
                color="#222222",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.5},
            )
    ax.set_xticks(xc)
    ax.set_xticklabels(categories_c, fontsize=7.8)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0.90, 1.11)
    ax.set_ylabel("Dense / variant speedup within runtime")
    ax.set_title("C. Factorization value within matched runtime\n>1 = variant faster; 1.05× target on speedup axis", fontsize=9.8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.4, loc="center right")
    ax.annotate(
        "1.05× target",
        xy=(1.05, 1.105),
        xytext=(3, 0),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=6.5,
        color="#2ca02c",
    )

    fig.suptitle(
        "Matched-runtime ranking: replay speedup is not the same as the incremental value of factorization",
        fontsize=10.8,
    )
    fig.text(
        0.5,
        0.105,
        "Mean synchronized wall request; error bars: 95% matched-block bootstrap CI (ratio of sums, 5,000 draws, seed 2027). Full-request 6-cell comparison: 10 blocks × 5 matched prompts = 50 observations/cell.\n"
        "Independent anchor A (workload map): separate job, 5 blocks × 5 prompt sets = 25 observations/cell; not pooled. AA = activation-aware SVD; partial = AA1536 on blocks 0–7 only (16 MiB saved).",
        ha="center",
        va="bottom",
        fontsize=6.7,
        color="0.25",
    )
    _save_figure(fig, svg_path, png_path)
    plt.close(fig)


def _render_mechanism_figure(
    analysis: Mapping[str, Any], svg_path: Path, png_path: Path | None = None
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.5))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.12, wspace=0.36, hspace=0.52)

    # A. Reproduce eager regression.
    ax = axes[0, 0]
    eager_effects = {
        (row["condition_id"], int(row["batch_size"]), row["metric"]): row
        for row in analysis["eager"]["effects"]
    }
    labels = ["Batch 1\nwall", "Batch 1\nprefill", "Batch 1\ndecode/token", "Batch 8\nwall", "Batch 8\nprefill", "Batch 8\ndecode/token"]
    specs = [
        (1, "wall_request_seconds"),
        (1, "ttft_event_seconds"),
        (1, "decode_per_token_event_seconds"),
        (8, "wall_request_seconds"),
        (8, "ttft_event_seconds"),
        (8, "decode_per_token_event_seconds"),
    ]
    y = np.arange(len(specs))[::-1]
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    for yi, (batch, metric) in zip(y, specs):
        row = eager_effects[("activation_aware_svd_r1024", batch, metric)]
        pct = float(row["percent_time_change_ratio_of_sums"])
        lo = float(row["percent_time_change_ci95_low"])
        hi = float(row["percent_time_change_ci95_high"])
        ax.errorbar(
            [pct],
            [yi],
            xerr=[[abs(pct - lo)], [abs(hi - pct)]],
            fmt="o",
            color=COLORS["eager"],
            markersize=6.5,
            elinewidth=1.4,
            capsize=3,
        )
        ax.annotate(
            f"{pct:+.1f}%",
            xy=(pct, yi),
            xytext=(7 if pct >= 0 else -7, 0),
            textcoords="offset points",
            ha="left" if pct >= 0 else "right",
            va="center",
            fontsize=6.7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.4},
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_xlim(-12.0, 17.0)
    ax.set_xlabel("AA1024 vs dense time change (%)", fontsize=7.8)
    ax.set_title("A. Eager regression reproduced\n(AA1024 loses despite lower local cost)", fontsize=9.2)
    ax.grid(axis="x", alpha=0.25)

    # B. Kernels executed versus host submissions.
    ax = axes[0, 1]
    trace_rows = {row["trace_key"]: row for row in analysis["decode"]["trace_summary_rows"]}
    comp = {row["representation"]: row for row in analysis["decode"]["trace_kernel_comparison_rows"]}
    cats = ["Dense\neager", "Dense\nreplay", "AA1024\neager", "AA1024\nreplay"]
    kernels = [
        comp["dense"]["eager_kernel_events"],
        comp["dense"]["replay_kernel_events"],
        comp["aa1024"]["eager_kernel_events"],
        comp["aa1024"]["replay_kernel_events"],
    ]
    submissions = [
        trace_rows["dense_plain_eager"]["cpu_kernel_launches"],
        trace_rows["dense_plain_replay"]["graph_launch_events"],
        trace_rows["aa1024_plain_eager"]["cpu_kernel_launches"],
        trace_rows["aa1024_plain_replay"]["graph_launch_events"],
    ]
    x = np.arange(4)
    width = 0.36
    ax.bar(x - width / 2, kernels, width, color="#7fb3d5", edgecolor="black", linewidth=0.5, label="GPU kernels executed")
    ax.bar(x + width / 2, submissions, width, color="#1f77b4", edgecolor="black", linewidth=0.5, label="Host submissions")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 50000)
    for xi, val in zip(x - width / 2, kernels):
        ax.annotate(f"{val:,}", xy=(xi, val), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=5.9)
    for xi, val in zip(x + width / 2, submissions):
        ax.annotate(f"{val:,}", xy=(xi, val), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=5.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.8)
    ax.set_ylabel("Count per eight-step trace (log scale)", fontsize=7.8)
    ax.set_title("B. Same kernels execute; host submission collapses\nkernel-name multiset equal (0 mismatches)", fontsize=9.2)
    ax.legend(fontsize=6.4, loc="upper right")
    ax.grid(axis="y", which="major", alpha=0.25)

    # C. Corrected trace timeline busy vs gap.
    ax = axes[0, 2]
    keys = ["dense_plain_eager", "dense_plain_replay", "aa1024_plain_eager", "aa1024_plain_replay"]
    labels_c = ["Dense\neager", "Dense\nreplay", "AA1024\neager", "AA1024\nreplay"]
    busy = [trace_rows[k]["gpu_busy_ms"] for k in keys]
    gaps = [trace_rows[k]["internal_gap_ms"] for k in keys]
    xc = np.arange(4)
    ax.bar(xc, busy, 0.58, color="#7fb3d5", edgecolor="black", linewidth=0.5, label="GPU busy (interval union)")
    ax.bar(xc, gaps, 0.58, bottom=busy, color="#fdae6b", edgecolor="black", linewidth=0.5, label="Internal timeline gap")
    for xi, bval, gval in zip(xc, busy, gaps):
        ax.annotate(
            f"gap {gval:.1f} ms",
            xy=(xi, bval + gval),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.3,
        )
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=6.8)
    ax.set_ylim(0, 195)
    ax.set_ylabel("Trace window component (ms)", fontsize=7.8)
    ax.set_title("C. Corrected traces: internal gaps collapse under replay\nperturbed diagnostic, not exact CPU time saved", fontsize=9.2)
    ax.legend(fontsize=6.3, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # D. Active-module eager attribution.
    ax = axes[1, 0]
    family_rows = analysis["decode"]["trace_family_rows"]
    families = ["mlp_expansion_linear", "other_linear", "attention", "cache", "other_compute", "copy"]
    family_labels = ["MLP expansion\n(active module)", "Other linear", "Attention", "Cache", "Other compute", "Copy"]
    by_rep_family = {
        (row["representation"], row["family"]): row for row in family_rows
    }
    y_pos = np.arange(len(families))[::-1]
    height = 0.34
    dense_vals = [by_rep_family[("dense", f)]["duration_ms"] for f in families]
    aa_vals = [by_rep_family[("aa1024", f)]["duration_ms"] for f in families]
    ax.barh(y_pos + height / 2, dense_vals, height, color=COLORS["dense"], edgecolor="black", linewidth=0.4, label="Dense")
    ax.barh(y_pos - height / 2, aa_vals, height, color=COLORS["aa1024"], edgecolor="black", linewidth=0.4, label="AA1024")
    for yi, dv, av in zip(y_pos, dense_vals, aa_vals):
        ax.annotate(f"{dv:.2f}", xy=(dv, yi + height / 2), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.1)
        ax.annotate(f"{av:.2f}", xy=(av, yi - height / 2), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(family_labels, fontsize=6.8)
    ax.set_xlabel("GPU event-duration sum in module-range eager trace (ms)", fontsize=7.6)
    ax.set_title("D. Active-module eager trace attribution\nMLP expansion lower; other families similar", fontsize=9.2)
    ax.set_xlim(0, 27.5)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # E. Matched eight-step clean interaction.
    ax = axes[1, 1]
    decode_abs = analysis["decode"]["analysis"]["by_metric"]["wall_seconds"]["absolute"]
    cells = list(CELL_IDS)
    means = [decode_abs[c]["mean_seconds"] * 1000.0 for c in cells]
    lows = [means[i] - decode_abs[c]["mean_ci95_low"] * 1000.0 for i, c in enumerate(cells)]
    highs = [decode_abs[c]["mean_ci95_high"] * 1000.0 - means[i] for i, c in enumerate(cells)]
    xd = np.arange(4)
    ax.bar(xd, means, 0.58, color=[COLORS["eager"], COLORS["replay"], COLORS["eager"], COLORS["replay"]], edgecolor="black", linewidth=0.5)
    ax.errorbar(xd, means, yerr=np.maximum(0.0, np.vstack([lows, highs])), fmt="none", ecolor="black", elinewidth=1.1, capsize=3)
    for xi, val in zip(xd, means):
        ax.annotate(f"{val:.2f}", xy=(xi, val), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(xd)
    ax.set_xticklabels(["Dense\neager", "Dense\nreplay", "AA1024\neager", "AA1024\nreplay"], fontsize=6.9)
    ax.set_ylabel("Mean eight-step segment latency (ms)", fontsize=7.8)
    ax.set_title("E. Matched eight-step clean interaction\nR = 0.8585 [0.8569, 0.8603]; not end-to-end", fontsize=9.2)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.25)

    # F. Profiling perturbation.
    ax = axes[1, 2]
    pert = analysis["decode"]["trace_input"]["perturbation_rows"]
    pert_by_cell = {row["cell_id"]: row for row in pert}
    cells_f = ["dense_eager", "dense_replay", "aa1024_eager", "aa1024_replay"]
    labels_f = ["Dense\neager", "Dense\nreplay", "AA1024\neager", "AA1024\nreplay"]
    ratios = [pert_by_cell[c]["profiled_over_unprofiled_wall_ratio"] for c in cells_f]
    xf = np.arange(4)
    ax.bar(xf, ratios, 0.58, color=["#d95f02", "#1b9e77", "#d95f02", "#1b9e77"], edgecolor="black", linewidth=0.5)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    for xi, val in zip(xf, ratios):
        ax.annotate(f"{val:.3f}×", xy=(xi, val), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(xf)
    ax.set_xticklabels(labels_f, fontsize=6.9)
    ax.set_ylim(0, 1.95)
    ax.set_ylabel("Profiled / unprofiled wall ratio", fontsize=7.8)
    ax.set_title("F. Strong profiling perturbation\nhook pass +28.9 ms dense, +11.1 ms AA1024", fontsize=9.2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Mechanism chain: eager regression, launch collapse, corrected traces, active-module timing and matched segment check",
        fontsize=10.6,
    )
    fig.text(
        0.5,
        0.035,
        "A/E: clean synchronized wall timings (A: 25 matched requests per condition/batch; E: 50 matched segment observations per cell; ratio-of-sums 95% block-bootstrap CI).\n"
        "B–D/F: perturbed diagnostic traces outside clean timing; gaps are timeline observations, not exact CPU time saved; hook and profiler perturbation shown separately.",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color="0.25",
    )
    _save_figure(fig, svg_path, png_path)
    plt.close(fig)


def _render_workload_figure(
    analysis: Mapping[str, Any], svg_path: Path, png_path: Path | None = None
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    workloads = analysis["workload_map"]["analysis"]["workloads"]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.19, wspace=0.28, hspace=0.44)
    x = np.arange(len(WORKLOAD_IDS))
    short_labels = ["A\n1×128→64", "B\n1×128→4", "C\n1×1024→4", "D\n1×1024→64", "E\n8×128→64"]

    # A. Factorization latency change vs dense, consistent direction.
    ax = axes[0, 0]
    eager_pct, eager_lo, eager_hi = [], [], []
    replay_pct, replay_lo, replay_hi = [], [], []
    for wid in WORKLOAD_IDS:
        derived = workloads[wid]["metrics"]["wall_request_seconds"]["derived"]
        e = derived["aa1024_eager_dense_pct_latency_change"]
        r = derived["aa1024_replay_dense_pct_latency_change"]
        eager_pct.append(e["point_ratio_of_sums"])
        eager_lo.append(e["point_ratio_of_sums"] - e["ci95_low"])
        eager_hi.append(e["ci95_high"] - e["point_ratio_of_sums"])
        replay_pct.append(r["point_ratio_of_sums"])
        replay_lo.append(r["point_ratio_of_sums"] - r["ci95_low"])
        replay_hi.append(r["ci95_high"] - r["point_ratio_of_sums"])
    width = 0.34
    ax.bar(x - width / 2, eager_pct, width, color=COLORS["eager"], edgecolor="black", linewidth=0.5, label="Eager")
    ax.bar(x + width / 2, replay_pct, width, color=COLORS["replay"], edgecolor="black", linewidth=0.5, label="Replay")
    ax.errorbar(x - width / 2, eager_pct, yerr=np.maximum(0.0, np.vstack([eager_lo, eager_hi])), fmt="none", ecolor="black", capsize=3, elinewidth=1.0)
    ax.errorbar(x + width / 2, replay_pct, yerr=np.maximum(0.0, np.vstack([replay_lo, replay_hi])), fmt="none", ecolor="black", capsize=3, elinewidth=1.0)
    for i, wid in enumerate(WORKLOAD_IDS):
        ax.annotate(
            f"{eager_pct[i]:+.1f}%",
            xy=(x[i] - width / 2, eager_pct[i]),
            xytext=(0, 5 if eager_pct[i] >= 0 else -13),
            textcoords="offset points",
            ha="center",
            va="bottom" if eager_pct[i] >= 0 else "top",
            fontsize=6.6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.4},
        )
        ax.annotate(
            f"{replay_pct[i]:+.1f}%",
            xy=(x[i] + width / 2, replay_pct[i]),
            xytext=(0, 5 if replay_pct[i] >= 0 else -13),
            textcoords="offset points",
            ha="center",
            va="bottom" if replay_pct[i] >= 0 else "top",
            fontsize=6.6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.4},
        )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.3)
    ax.set_ylim(-12.5, 17.0)
    ax.set_ylabel("AA1024 vs dense wall latency change (%)")
    ax.set_title("A. Factorization effect within runtime\n(+ slower, − faster; 95% CI)", fontsize=9.6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper left")

    # B. Replay speedup within each model, around one.
    ax = axes[0, 1]
    dense_sp, dense_lo, dense_hi = [], [], []
    aa_sp, aa_lo, aa_hi = [], [], []
    for wid in WORKLOAD_IDS:
        derived = workloads[wid]["metrics"]["wall_request_seconds"]["derived"]
        d = derived["dense_eager_replay_speedup"]
        a = derived["aa1024_eager_replay_speedup"]
        dense_sp.append(d["point_ratio_of_sums"])
        dense_lo.append(d["point_ratio_of_sums"] - d["ci95_low"])
        dense_hi.append(d["ci95_high"] - d["point_ratio_of_sums"])
        aa_sp.append(a["point_ratio_of_sums"])
        aa_lo.append(a["point_ratio_of_sums"] - a["ci95_low"])
        aa_hi.append(a["ci95_high"] - a["point_ratio_of_sums"])
    ax.errorbar(x - 0.08, dense_sp, yerr=np.maximum(0.0, np.vstack([dense_lo, dense_hi])), fmt="o", color=COLORS["dense"], markersize=6.5, elinewidth=1.4, capsize=3, label="Dense")
    ax.errorbar(x + 0.08, aa_sp, yerr=np.maximum(0.0, np.vstack([aa_lo, aa_hi])), fmt="s", color=COLORS["aa1024"], markersize=6.5, elinewidth=1.4, capsize=3, label="AA1024")
    for i in range(5):
        ax.annotate(f"{dense_sp[i]:.3f}", xy=(x[i] - 0.08, dense_sp[i]), xytext=(-6, 7), textcoords="offset points", ha="right", va="bottom", fontsize=6.3)
        ax.annotate(f"{aa_sp[i]:.3f}", xy=(x[i] + 0.08, aa_sp[i]), xytext=(6, 7), textcoords="offset points", ha="left", va="bottom", fontsize=6.3)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.3)
    ax.set_xlim(-0.65, 4.65)
    ax.set_ylim(0.90, 2.85)
    ax.set_ylabel("Eager / replay speedup (ratio of sums)")
    ax.set_title("B. Replay speedup within each model\n(>1 = replay faster; 95% CI)", fontsize=9.6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper right")

    # C. R interaction, around one.
    ax = axes[1, 0]
    r_vals, r_lo, r_hi = [], [], []
    for wid in WORKLOAD_IDS:
        stat = workloads[wid]["metrics"]["wall_request_seconds"]["derived"]["R_aa1024_full"]
        r_vals.append(stat["point_ratio_of_sums"])
        r_lo.append(stat["point_ratio_of_sums"] - stat["ci95_low"])
        r_hi.append(stat["ci95_high"] - stat["point_ratio_of_sums"])
    ax.errorbar(x, r_vals, yerr=np.maximum(0.0, np.vstack([r_lo, r_hi])), fmt="D", color=COLORS["ref"], markersize=6.5, elinewidth=1.4, capsize=3)
    for i in range(5):
        ax.annotate(f"{r_vals[i]:.4f}", xy=(x[i], r_vals[i]), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=6.6)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.3)
    ax.set_xlim(-0.65, 4.65)
    ax.set_ylim(0.835, 1.012)
    ax.set_ylabel("R = (AA replay / dense replay) /\n(AA eager / dense eager)")
    ax.set_title("C. Relative replay benefit favoring AA1024\n(R < 1; 95% CI)", fontsize=9.6)
    ax.grid(axis="y", alpha=0.25)

    # D. Prefill share of wall by workload and cell.
    ax = axes[1, 1]
    markers = {"dense_eager": ("o", COLORS["eager"]), "dense_replay": ("o", COLORS["replay"]), "aa1024_eager": ("s", COLORS["eager"]), "aa1024_replay": ("s", COLORS["replay"])}
    offsets = {"dense_eager": -0.21, "dense_replay": -0.07, "aa1024_eager": 0.07, "aa1024_replay": 0.21}
    for cid, (marker, color) in markers.items():
        vals = [
            workloads[wid]["metrics"]["wall_request_seconds"]["absolute"][cid][
                "first_token_fraction_of_wall_mean"
            ]
            * 100.0
            for wid in WORKLOAD_IDS
        ]
        ax.plot(
            x + offsets[cid],
            vals,
            linestyle="none",
            marker=marker,
            color=color,
            markersize=5.4,
            markeredgecolor="black" if marker == "o" else color,
            markeredgewidth=0.4,
            label=f"{cid.replace('_', ' ')}",
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.3)
    ax.set_xlim(-0.65, 4.65)
    ax.set_ylim(0, 78)
    ax.set_ylabel("Mean first-token / wall time (%)")
    ax.set_title("D. Prefill share of synchronized wall time\n(actual measured fraction; no linear token model)", fontsize=9.6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=5.7, loc="upper right", ncol=1)

    fig.suptitle(
        "Workload map: output length, prompt length and batch change the size of the reversal",
        fontsize=10.9,
    )
    fig.text(
        0.5,
        0.035,
        "Warm synchronized full requests; 5 randomized blocks × 5 prompt sets × 4 cells per workload (100 scored/workload; 500 total); ratio-of-sums 95% matched-block bootstrap CI (5,000 draws, seed 2027).\n"
        "Workloads measured in order A, B, C, E, D; batch-8 E uses different original prompt sets than A; some E block spreads exceed 5%. Warm model-request timing only.",
        ha="center",
        va="bottom",
        fontsize=6.7,
        color="0.25",
    )
    _save_figure(fig, svg_path, png_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Build and verify
# ---------------------------------------------------------------------------


def write_public_outputs(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    *,
    png_dir: Path | str | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Rebuild all public study tables, verification and figures offline."""
    data = Path(data_dir)
    results = Path(results_dir)
    table_dir = results / "tables"
    figure_dir = results / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    analysis = analyze_public_study(data, resamples=resamples, seed=seed)
    verification = dict(analysis["verification"])
    verification["public_input_sha256"] = {
        name: _sha256_file(data / name) for name in PUBLIC_DATA_FILES
    }
    tables = _build_tables(analysis)
    for name, entry in tables.items():
        _write_csv(table_dir / name, entry["fields"], entry["rows"])
    _write_json(results / "verification.json", verification)

    png_root = Path(png_dir) if png_dir is not None and str(png_dir) != "" else None
    _render_matched_runtime_figure(
        analysis,
        figure_dir / "matched_runtime_ranking.svg",
        (png_root / "cuda_graph_study_matched_runtime.png") if png_root else None,
    )
    _render_mechanism_figure(
        analysis,
        figure_dir / "mechanism.svg",
        (png_root / "cuda_graph_study_mechanism.png") if png_root else None,
    )
    _render_workload_figure(
        analysis,
        figure_dir / "workload_map.svg",
        (png_root / "cuda_graph_study_workload_map.png") if png_root else None,
    )
    return {
        "data_dir": str(data),
        "results_dir": str(results),
        "tables_written": len(tables),
        "figures_written": 3,
        "png_preview_dir": str(png_root) if png_root is not None else None,
        "all_checks_passed": verification["all_checks_passed"],
        "reference_checks_passed": verification["reference_checks_passed"],
        "verification": verification,
    }


def _compare_csv_table(
    name: str,
    saved_rows: Sequence[Mapping[str, str]],
    recomputed_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    if len(saved_rows) != len(recomputed_rows):
        return {
            "file": name,
            "exists": True,
            "matches_recomputed": False,
            "rows_saved": len(saved_rows),
            "rows_recomputed": len(recomputed_rows),
            "failures": [{"reason": "row_count"}],
        }
    if not recomputed_rows:
        return {
            "file": name,
            "exists": True,
            "matches_recomputed": True,
            "rows_saved": 0,
            "rows_recomputed": 0,
            "failures": [],
        }
    fields = list(recomputed_rows[0].keys())
    for index, (saved, recomputed) in enumerate(zip(saved_rows, recomputed_rows)):
        for field in fields:
            expected_text = _format_cell(recomputed.get(field, ""))
            actual_text = str(saved.get(field, ""))
            if expected_text == actual_text:
                continue
            if _is_numeric_text(expected_text) and _is_numeric_text(actual_text):
                expected_f = float(expected_text)
                actual_f = float(actual_text)
                if abs(expected_f - actual_f) <= 1e-12 + 1e-12 * abs(expected_f):
                    continue
            failures.append(
                {
                    "row": index,
                    "field": field,
                    "saved": actual_text,
                    "recomputed": expected_text,
                }
            )
            if len(failures) >= 10:
                break
        if len(failures) >= 10:
            break
    return {
        "file": name,
        "exists": True,
        "matches_recomputed": not failures,
        "rows_saved": len(saved_rows),
        "rows_recomputed": len(recomputed_rows),
        "failures": failures,
    }


def verify_public_study(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Verify public inputs against saved references and existing outputs."""
    data = Path(data_dir)
    results = Path(results_dir)
    analysis = analyze_public_study(data, resamples=resamples, seed=seed)
    verification = dict(analysis["verification"])
    verification["public_input_sha256"] = {
        name: _sha256_file(data / name) for name in PUBLIC_DATA_FILES
    }
    tables = _build_tables(analysis)
    table_dir = results / "tables"
    existing_checks: list[dict[str, Any]] = []
    for name, entry in tables.items():
        path = table_dir / name
        if not path.is_file():
            existing_checks.append(
                {"file": name, "exists": False, "matches_recomputed": False}
            )
            continue
        saved_rows = _read_csv(path)
        existing_checks.append(_compare_csv_table(name, saved_rows, entry["rows"]))
    verification_path = results / "verification.json"
    verification_match = False
    if verification_path.is_file():
        saved_verification = json.loads(verification_path.read_text(encoding="utf-8"))
        verification_match = saved_verification == verification
    figure_names = [
        "matched_runtime_ranking.svg",
        "mechanism.svg",
        "workload_map.svg",
    ]
    figures_present = all((results / "figures" / name).is_file() for name in figure_names)
    tables_present = all((table_dir / name).is_file() for name in tables)
    result = {
        "verified": bool(
            verification["all_checks_passed"]
            and (
                not tables_present
                or (
                    all(item["matches_recomputed"] for item in existing_checks)
                    and verification_match
                )
            )
        ),
        "reference_checks_passed": verification["reference_checks_passed"],
        "all_checks_passed": verification["all_checks_passed"],
        "tables_present": tables_present,
        "tables_checked": len(existing_checks),
        "tables_matching_recomputed": sum(
            1 for item in existing_checks if item["matches_recomputed"]
        ),
        "verification_json_matches_recomputed": verification_match,
        "figures_present": figures_present,
        "figures_expected": figure_names,
        "existing_table_checks": existing_checks,
        "verification": verification,
    }
    return result
