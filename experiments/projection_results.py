"""Reproduce public empirical projection summaries and figure offline.

Commands
--------
``derive`` (local raw run input):
    Read saved paired observations, saved predictions, fitted parameters and
    study metadata from a raw run directory and write compact anonymized
    derived CSV/JSON inputs (no run IDs, paths or account details).

``verify`` (local raw run input):
    Recompute per-cell outcomes and scores from saved paired observations and
    cross-check summary/scores files without overwriting them.

``build`` (offline from derived inputs only):
    Regenerate public tables and the canonical SVG figure from the compact
    derived inputs in ``results/projection_results/data``. This command never
    reads private working material or a raw run directory.

Run with ``OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`` for bounded CPU use.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from efficient_deep_learning import calibration as cal
from efficient_deep_learning import projection_results as pr

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "projection_results"
DEFAULT_DATA_DIR = DEFAULT_RESULTS_DIR / "data"
DEFAULT_PNG_DIR = REPO_ROOT / "artifacts" / "figures"


def _build_figure(cells: Sequence[Mapping[str, Any]], svg_path: Path, png_path: Path | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    phases = (
        ("primary_heldout", "Primary held-out\n(held-out evaluation, scored)"),
        ("diagnostic_heldout", "Diagnostic held-out\n(held-out evaluation, scored; r=1600 included)"),
        ("development", "Development\n(not scored; excluded from fit/held-out metrics)"),
    )
    rank_colors = {
        512: "#1f77b4",
        768: "#ff7f0e",
        1024: "#2ca02c",
        1280: "#d62728",
        1536: "#9467bd",
        1600: "#8c564b",
    }
    m_sizes = {0: 24, 1: 60, 2: 105}
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 8.2))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.20, hspace=0.36, wspace=0.24)
    for col, (phase, title) in enumerate(phases):
        rows = [cell for cell in cells if cell["phase"] == phase]
        m_values = sorted({int(cell["workload_rows"]) for cell in rows})
        m_index = {m: i for i, m in enumerate(m_values)}
        ax_lat = axes[0, col]
        ax_spd = axes[1, col]
        for cell in rows:
            rank = int(cell["rank"])
            color = rank_colors[rank]
            size = m_sizes[m_index[int(cell["workload_rows"])]]
            filled = cell["reuse_mode"] == "repeated_weights"
            face = color if filled else "none"
            alpha = 0.82 if filled else 1.0
            ax_lat.scatter(
                float(cell["predicted_factored_calibrated_us"]),
                float(cell["measured_factored_us"]),
                s=size,
                facecolors=face,
                edgecolors=color,
                linewidths=1.4,
                alpha=alpha,
                zorder=3,
            )
            ax_spd.scatter(
                float(cell["predicted_speedup_calibrated"]),
                float(cell["measured_speedup_median"]),
                s=size,
                facecolors=face,
                edgecolors=color,
                linewidths=1.4,
                alpha=alpha,
                zorder=3,
            )
        lat_values = [
            float(cell["predicted_factored_calibrated_us"]) for cell in rows
        ] + [float(cell["measured_factored_us"]) for cell in rows]
        lat_lo, lat_hi = pr.padded_log_limits(lat_values)
        ax_lat.plot([lat_lo, lat_hi], [lat_lo, lat_hi], color="0.35", linestyle="--", linewidth=1.0, zorder=1)
        ax_lat.set_xscale("log")
        ax_lat.set_yscale("log")
        ax_lat.set_xlim(lat_lo, lat_hi)
        ax_lat.set_ylim(lat_lo, lat_hi)
        lat_ticks = pr.log_tick_values(lat_lo, lat_hi)
        ax_lat.set_xticks(lat_ticks)
        ax_lat.set_yticks(lat_ticks)
        ax_lat.set_xticklabels([f"{t:g}" for t in lat_ticks])
        ax_lat.set_yticklabels([f"{t:g}" for t in lat_ticks])
        ax_lat.minorticks_off()
        ax_lat.set_title(title, fontsize=10)
        ax_lat.grid(True, which="both", color="0.9", linewidth=0.5)
        ax_lat.set_xlabel("Predicted factored latency (µs)", fontsize=9)
        if col == 0:
            ax_lat.set_ylabel("Measured factored latency (µs)", fontsize=9)
        ax_lat.text(
            0.97,
            0.06,
            f"M = {', '.join(str(m) for m in m_values)} (size ↑)\n"
            "open = rotating; filled = repeated",
            transform=ax_lat.transAxes,
            fontsize=7.5,
            va="bottom",
            ha="right",
            color="0.25",
        )
        speed_values = [
            float(cell["predicted_speedup_calibrated"]) for cell in rows
        ] + [float(cell["measured_speedup_median"]) for cell in rows]
        speed_lo, speed_hi = pr.padded_log_limits(speed_values, include=(1.0,))
        ax_spd.plot([speed_lo, speed_hi], [speed_lo, speed_hi], color="0.35", linestyle="--", linewidth=1.0, zorder=1)
        ax_spd.axhline(1.0, color="0.6", linestyle=":", linewidth=0.9, zorder=0)
        ax_spd.axvline(1.0, color="0.6", linestyle=":", linewidth=0.9, zorder=0)
        ax_spd.set_xscale("log")
        ax_spd.set_yscale("log")
        ax_spd.set_xlim(speed_lo, speed_hi)
        ax_spd.set_ylim(speed_lo, speed_hi)
        spd_ticks = pr.log_tick_values(
            speed_lo, speed_hi, preferred=(0.8, 1.0, 1.5, 2.0, 3.0)
        )
        ax_spd.set_xticks(spd_ticks)
        ax_spd.set_yticks(spd_ticks)
        ax_spd.set_xticklabels([f"{t:g}" for t in spd_ticks])
        ax_spd.set_yticklabels([f"{t:g}" for t in spd_ticks])
        ax_spd.minorticks_off()
        ax_spd.grid(True, which="both", color="0.9", linewidth=0.5)
        ax_spd.set_xlabel("Predicted speedup (dense / factored)", fontsize=9)
        if col == 0:
            ax_spd.set_ylabel("Measured median paired speedup", fontsize=9)
        note = (
            "Development not scored\n(held-out metrics excluded)"
            if phase == "development"
            else "dashed: parity; dotted: speedup = 1"
        )
        ax_spd.text(
            0.97,
            0.06,
            note,
            transform=ax_spd.transAxes,
            fontsize=7.5,
            va="bottom",
            ha="right",
            color="0.25",
        )
    rank_handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=color, markeredgecolor=color,
               markersize=6, label=f"rank {rank}")
        for rank, color in rank_colors.items()
    ]
    mode_handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="0.4", markeredgecolor="0.4",
               markersize=6, label="repeated weights (filled)"),
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none", markeredgecolor="0.4",
               markeredgewidth=1.4, markersize=6, label="rotating weights (open)"),
    ]
    fig.legend(handles=mode_handles, loc="lower center", ncol=2, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.075))
    fig.legend(handles=rank_handles, loc="lower center", ncol=6, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.015),
               title="Color = rank (r=1600 appears only in diagnostic)")
    fig.suptitle(
        "Calibrated effective Roofline predictions vs unprofiled A10 CUDA-event measurements",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.105,
        "Fitted rates are effective model parameters, not physical measurements; five blocks within one device run are descriptive within-run variability.",
        ha="center",
        fontsize=8,
        color="0.35",
    )
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=250, facecolor="white")
    plt.close(fig)


def command_derive(args: argparse.Namespace) -> int:
    summary = pr.write_derived_data(args.raw_run, args.data_dir)
    print(f"Derived anonymized inputs written to {args.data_dir}: {summary}")
    return 0


def _summary_comparison_rows_for_raw(cells: Sequence[Mapping[str, Any]], blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    blocks_by_cell: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for block in blocks:
        key = (str(block["reuse_mode"]), str(block["configuration_id"]))
        blocks_by_cell[key][int(block["block"])] = float(block["paired_speedup_median"])
    rows = []
    for cell in cells:
        key = (str(cell["reuse_mode"]), str(cell["configuration_id"]))
        block_values = blocks_by_cell[key]
        range_pct = 100.0 * (max(block_values.values()) - min(block_values.values())) / float(cell["measured_speedup_median"])
        max_dev_pct = 100.0 * max(
            abs(value - float(cell["measured_speedup_median"])) for value in block_values.values()
        ) / float(cell["measured_speedup_median"])
        rows.append(
            {
                "reuse_mode": cell["reuse_mode"],
                "comparison_id": cell["configuration_id"],
                "workload_rows": int(cell["workload_rows"]),
                "rank": int(cell["rank"]),
                "median_dense_s_per_rep": float(cell["measured_dense_us"]) * 1e-6,
                "median_factored_s_per_rep": float(cell["measured_factored_us"]) * 1e-6,
                "median_paired_speedup": float(cell["measured_speedup_median"]),
                "between_block_paired_speedup_range_pct": range_pct,
                "between_block_paired_speedup_max_deviation_pct": max_dev_pct,
            }
        )
    return rows


def _compare_score_payload(recomputed: Mapping[str, Any], saved: Mapping[str, Any], phase: str) -> dict[str, Any]:
    max_abs = 0.0
    max_rel = 0.0
    mismatches = []
    for mode in pr.MODES:
        for predictor in pr.PREDICTORS:
            local = recomputed["modes"][mode]["predictors"][predictor]
            target = saved[phase]["modes"][mode]["predictors"][predictor]
            pairs = [
                (local["factored_latency"]["median_ape_pct"], target["factored_latency"]["median_ape_pct"], "factored_MdAPE"),
                (local["factored_latency"]["mean_ape_pct"], target["factored_latency"]["mean_ape_pct"], "factored_MAPE"),
                (local["dense_latency"]["median_ape_pct"], target["dense_latency"]["median_ape_pct"], "dense_MdAPE"),
                (local["dense_latency"]["mean_ape_pct"], target["dense_latency"]["mean_ape_pct"], "dense_MAPE"),
                (local["speedup"]["median_ape_pct"], target["speedup"]["median_ape_pct"], "speedup_MdAPE"),
                (local["speedup"]["mean_ape_pct"], target["speedup"]["mean_ape_pct"], "speedup_MAPE"),
                (local["speedup"]["direction_accuracy"], target["speedup"]["direction_accuracy"], "direction_accuracy"),
                (local["speedup"]["balanced_accuracy"], target["speedup"]["balanced_accuracy"], "balanced_accuracy"),
            ]
            for local_value, target_value, field in pairs:
                if local_value is None and target_value is None:
                    continue
                diff = abs(float(local_value) - float(target_value))
                max_abs = max(max_abs, diff)
                max_rel = max(max_rel, diff / max(abs(float(target_value)), 1e-300))
                if diff > 1e-6:
                    mismatches.append({"mode": mode, "predictor": predictor, "field": field, "local": local_value, "saved": target_value})
            for key in ("tp", "fp", "tn", "fn"):
                if int(local["speedup"]["confusion"][key]) != int(target["speedup"]["confusion"][key]):
                    mismatches.append({"mode": mode, "predictor": predictor, "field": key, "local": local["speedup"]["confusion"][key], "saved": target["speedup"]["confusion"][key]})
    return {
        "max_abs_difference": max_abs,
        "max_relative_difference": max_rel,
        "mismatches": mismatches,
        "matches": not mismatches,
    }


def command_verify(args: argparse.Namespace) -> int:
    raw_run = Path(args.raw_run)
    cells, blocks, calibration_cells = pr.derive_cells_from_run(raw_run)
    predictions_payload = json.loads((raw_run / "predictions.json").read_text(encoding="utf-8"))
    corrected_scores = json.loads((raw_run / "scores.json").read_text(encoding="utf-8"))
    original_scores = json.loads((raw_run / "scores_returned_original.json").read_text(encoding="utf-8"))
    local_check = pr.verify_score_reproduction(cells, corrected_scores)
    diff_check = pr.diff_scores_original_vs_corrected(original_scores, corrected_scores)

    # Existing calibration scoring functions recomputed from raw-derived summaries.
    existing_checks = {}
    for phase in pr.HELD_OUT_PHASES:
        phase_cells = [cell for cell in cells if cell["phase"] == phase]
        phase_blocks = [block for block in blocks if block["phase"] == phase]
        summaries = _summary_comparison_rows_for_raw(phase_cells, phase_blocks)
        savings = {
            (cell["reuse_mode"], cell["configuration_id"]): {
                "median_paired_saving_us": float(cell["measured_saving_median_us"]),
                "p05_paired_saving_us": float(cell["measured_saving_p05_us"]),
                "p95_paired_saving_us": float(cell["measured_saving_p95_us"]),
                "n_pairs": float(cell["pair_count"]),
            }
            for cell in phase_cells
        }
        recomputed = cal.score_heldout_phase(phase, predictions_payload["entries"], summaries, paired_savings=savings)
        recomputed.pop("score_rows", None)
        existing_checks[phase] = _compare_score_payload(recomputed, corrected_scores, phase)

    # Compare raw-derived cell medians with saved summary_comparisons CSV.
    max_summary_diffs: dict[str, float] = {}
    for phase in pr.PHASES:
        path = raw_run / phase / "summary_comparisons.csv"
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            saved_rows = list(csv.DictReader(handle))
        saved_by_key = {(row["reuse_mode"], row["comparison_id"]): row for row in saved_rows}
        max_diff = 0.0
        for cell in [c for c in cells if c["phase"] == phase]:
            key = (cell["reuse_mode"], cell["configuration_id"])
            if key not in saved_by_key:
                raise KeyError(f"saved summary missing {key}")
            saved = saved_by_key[key]
            for local_field, saved_field, scale in (
                ("measured_dense_us", "median_dense_s_per_rep", 1e6),
                ("measured_factored_us", "median_factored_s_per_rep", 1e6),
                ("measured_speedup_median", "median_paired_speedup", 1.0),
            ):
                max_diff = max(
                    max_diff,
                    abs(float(cell[local_field]) - float(saved[saved_field]) * scale),
                )
        max_summary_diffs[phase] = max_diff

    report = {
        "raw_run_verified_without_modifying_originals": True,
        "cells_recomputed": len(cells),
        "blocks_recomputed": len(blocks),
        "calibration_contexts_recomputed": len(calibration_cells),
        "raw_vs_saved_summary_max_abs_difference": max_summary_diffs,
        "score_reproduction_vs_corrected_scores": local_check,
        "existing_calibration_scorer_vs_corrected_scores": existing_checks,
        "original_vs_corrected_scores": diff_check,
        "scientific_conclusions_unchanged": bool(
            local_check["conclusions_unchanged"]
            and all(item["matches"] for item in existing_checks.values())
            and diff_check["only_metric_changed_is_dense_rank_spread_pct"]
        ),
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["scientific_conclusions_unchanged"] else 1


def command_build(args: argparse.Namespace) -> int:
    summary = pr.write_public_outputs(args.data_dir, args.results_dir)
    cells = pr.load_cells(args.data_dir)
    svg_path = Path(args.results_dir) / "figures" / "calibrated_predictions_vs_measured.svg"
    png_path = Path(args.png_dir) / "projection_calibrated_predictions.png" if args.png_dir else None
    _build_figure(cells, svg_path, png_path)
    print(f"Public projection result tables and figure regenerated offline: {summary}")
    print(f"SVG figure: {svg_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    derive = subparsers.add_parser("derive", help="write anonymized compact inputs from a saved raw run")
    derive.add_argument("--raw-run", type=Path, required=True)
    derive.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    derive.set_defaults(func=command_derive)
    verify = subparsers.add_parser("verify", help="recompute outcomes/scores and cross-check saved evidence")
    verify.add_argument("--raw-run", type=Path, required=True)
    verify.add_argument("--output", type=Path, default=None)
    verify.set_defaults(func=command_verify)
    build = subparsers.add_parser("build", help="regenerate public tables and figure offline from derived inputs")
    build.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    build.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    build.add_argument("--png-dir", type=Path, default=DEFAULT_PNG_DIR)
    build.set_defaults(func=command_build)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
