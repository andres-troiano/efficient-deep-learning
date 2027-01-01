"""Tests for empirical projection summaries, H2, flags and offline public build."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from efficient_deep_learning import projection_results as pr

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_ROOT = REPO_ROOT / "results" / "projection_results"
PUBLIC_DATA = PUBLIC_ROOT / "data"
PUBLIC_TABLES = PUBLIC_ROOT / "tables"
PUBLIC_SCRIPT = REPO_ROOT / "experiments" / "projection_results.py"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_summarize_paired_observations_from_synthetic_rows() -> None:
    rows = []
    # Two blocks, two pairs each; dense/factored ratios: block0 {2.0, 2.0}, block1 {1.0, 0.0?}
    # Use positive times: ratios block0 2.0, 2.5 (median 2.25); block1 1.0, 0.5? factored larger 0.5.
    pair_specs = [
        (0, 0, 20.0, 10.0),
        (0, 1, 25.0, 10.0),
        (1, 0, 10.0, 10.0),
        (1, 1, 10.0, 20.0),
    ]
    for block, pair_index, dense_us, factored_us in pair_specs:
        for path_name, us in (("dense", dense_us), ("factored", factored_us)):
            rows.append(
                {
                    "path": path_name,
                    "reuse_mode": "repeated_weights",
                    "comparison_id": "M8_r512",
                    "case_id": f"M8_r512__repeated_weights__{path_name}",
                    "paired_with": f"M8_r512__repeated_weights__{'factored' if path_name == 'dense' else 'dense'}",
                    "workload_rows": 8,
                    "rank": 512,
                    "block": block,
                    "pair_index": pair_index,
                    "seconds_per_rep": us * 1e-6,
                    "repetitions": 10,
                }
            )
    cells, blocks = pr.summarize_paired_observations(rows, phase="primary_heldout")
    assert len(cells) == 1 and len(blocks) == 2
    cell = cells[0]
    assert cell["pair_count"] == 4
    # ratios sorted 0.5, 1, 2, 2.5; median 1.5; savings 10, -10, 15, 0 -> median 5
    assert cell["measured_speedup_median"] == pytest.approx(1.5)
    assert cell["measured_saving_median_us"] == pytest.approx(5.0)
    block_by_id = {row["block"]: row for row in blocks}
    assert block_by_id[0]["paired_speedup_median"] == pytest.approx(2.25)
    assert block_by_id[1]["paired_speedup_median"] == pytest.approx(0.75)
    # Dropping a factored partner is rejected.
    with pytest.raises(ValueError, match="incomplete dense/factored pair"):
        pr.summarize_paired_observations(rows[:-1], phase="primary_heldout")


def test_public_data_metrics_and_confusion_audit() -> None:
    cells = pr.load_cells(PUBLIC_DATA)
    assert len(cells) == 68
    scores = pr.compute_performance_scores(cells)
    lookup = {(row["phase"], row["reuse_mode"], row["predictor"]): row for row in scores}
    primary_rot_cal = lookup[("primary_heldout", "rotating_weights", "calibrated")]
    assert (primary_rot_cal["tp"], primary_rot_cal["fp"], primary_rot_cal["tn"], primary_rot_cal["fn"]) == (12, 2, 0, 1)
    assert primary_rot_cal["actual_gains"] == 13
    assert primary_rot_cal["actual_non_gains"] == 2
    assert primary_rot_cal["actual_ties"] == 0
    assert primary_rot_cal["prevalence"] == pytest.approx(13 / 15)
    assert primary_rot_cal["always_gain_accuracy"] == pytest.approx(13 / 15)
    assert primary_rot_cal["direction_accuracy"] == pytest.approx(0.8)
    assert primary_rot_cal["balanced_accuracy"] == pytest.approx(12 / 13 * 0.5)
    assert primary_rot_cal["dense_latency_unique_M"] == "8;512;2048"
    primary_rep_cal = lookup[("primary_heldout", "repeated_weights", "calibrated")]
    assert primary_rep_cal["actual_ties"] == 1  # exact tie at M=8, r=1536 is non-positive
    assert (primary_rep_cal["tp"], primary_rep_cal["fp"], primary_rep_cal["tn"], primary_rep_cal["fn"]) == (12, 2, 1, 0)
    diag_rep_cal = lookup[("diagnostic_heldout", "repeated_weights", "calibrated")]
    assert diag_rep_cal["dense_latency_unique_M"] == "224;256"
    assert diag_rep_cal["direction_accuracy"] == pytest.approx(1.0)
    assert diag_rep_cal["balanced_accuracy"] == pytest.approx(1.0)
    assert diag_rep_cal["prevalence"] == pytest.approx(0.5)

    enriched = pr._enrich_cells_with_blocks(cells, pr.load_block_medians(PUBLIC_DATA))
    errors = pr.classification_errors(enriched)
    calibrated_rot_errors = [
        (row["workload_rows"], row["rank"], row["error_type"])
        for row in errors
        if row["phase"] == "primary_heldout"
        and row["reuse_mode"] == "rotating_weights"
        and row["predictor"] == "calibrated"
    ]
    assert calibrated_rot_errors == [(8, 1536, "FN"), (512, 1536, "FP"), (2048, 1536, "FP")]
    # The missed cell is a tiny gain (1.0027), not an actual loss.
    fn_row = [row for row in errors if row["configuration_id"] == "M8_r1536" and row["reuse_mode"] == "rotating_weights" and row["predictor"] == "calibrated"][0]
    assert fn_row["actual_speedup_median"] > 1.0
    assert fn_row["predicted_speedup"] < 1.0


def test_h2_summary_tables_and_mode_separation() -> None:
    cells = pr.load_cells(PUBLIC_DATA)
    blocks = pr.load_block_medians(PUBLIC_DATA)
    speedups, summary = pr.compute_h2_tables(cells, blocks)
    assert len(speedups) == 60
    assert len(summary) == 12
    lookup = {(row["reuse_mode"], row["workload_rows"]): row for row in summary}
    assert lookup[("repeated_weights", 8)]["largest_tested_rank_gt_one"] == 1280
    assert lookup[("repeated_weights", 8)]["crossing_intervals"] == "1280-1536"
    assert lookup[("repeated_weights", 8)]["signs_by_rank_512_768_1024_1280_1536"] == "++++-"
    assert lookup[("rotating_weights", 8)]["all_tested_ranks_gt_one"] is True
    assert lookup[("rotating_weights", 8)]["largest_tested_rank_gt_one"] == 1536
    assert lookup[("rotating_weights", 8)]["crossing_intervals"] == ""
    for mode in pr.MODES:
        assert lookup[(mode, 1024)]["all_tested_ranks_gt_one"] is True
        assert lookup[(mode, 1024)]["split_role"] == "development"
        for m in (1, 128):
            assert lookup[(mode, m)]["split_role"] == "development"
            assert lookup[(mode, m)]["largest_tested_rank_gt_one"] == 1280
            assert lookup[(mode, m)]["crossing_intervals"] == "1280-1536"
        for m in (8, 512, 2048):
            assert lookup[(mode, m)]["split_role"] == "primary_heldout"
        if mode == "repeated_weights":
            assert lookup[(mode, 8)]["largest_tested_rank_gt_one"] == 1280
            assert lookup[(mode, 8)]["crossing_intervals"] == "1280-1536"
        for m in (512, 2048):
            assert lookup[(mode, m)]["largest_tested_rank_gt_one"] == 1280
            assert lookup[(mode, m)]["crossing_intervals"] == "1280-1536"
    # All speedup sequences are monotone decreasing across the five tested ranks.
    assert all(row["speedup_monotone_decreasing"] is True for row in summary)
    # Standard H2 ranks exclude diagnostic r=1600.
    h2_ranks = {row["rank"] for row in speedups}
    assert h2_ranks == set(pr.STANDARD_RANKS)


def test_paired_savings_and_calibration_stability() -> None:
    cells = pr.load_cells(PUBLIC_DATA)
    savings = {
        (row["phase"], row["reuse_mode"]): row
        for row in pr.compute_paired_savings_summary(cells)
    }
    primary_rep = savings[("primary_heldout", "repeated_weights")]
    assert primary_rep["median_of_cell_median_paired_saving_us"] == pytest.approx(45.56799829, rel=1e-8)
    assert primary_rep["min_cell"] == "M2048_r1536"
    assert primary_rep["max_cell"] == "M2048_r512"
    diag_rep = savings[("diagnostic_heldout", "repeated_weights")]
    assert diag_rep["min_cell_median_paired_saving_us"] == pytest.approx(-11.878407001, rel=1e-8)
    diag_rot = savings[("diagnostic_heldout", "rotating_weights")]
    assert diag_rot["min_cell"] == "M256_r1600"
    assert diag_rot["max_cell"] == "M224_r512"

    with (PUBLIC_DATA / "calibration_contexts.csv").open(newline="", encoding="utf-8") as handle:
        calibration_rows = []
        for raw in csv.DictReader(handle):
            row = dict(raw)
            row["workload_rows"] = int(row["workload_rows"])
            row["rank"] = int(row["rank"])
            for key in ("measured_speedup_median", *[f"block_{i}_speedup_median" for i in range(5)]):
                row[key] = float(row[key])
            calibration_rows.append(row)
    summary, flagged = pr.compute_calibration_stability(calibration_rows)
    by_group = {row["group"]: row for row in summary}
    assert by_group["overall"]["context_count"] == 80
    assert by_group["overall"]["flagged_count"] == 1
    assert by_group["overall"]["max_block_range_pct"] == pytest.approx(5.78095288261, rel=1e-8)
    assert by_group["overall"]["material_defect"] is False
    assert by_group["overall"]["instability_pattern"] == "isolated"
    assert len(flagged) == 1
    assert flagged[0]["configuration_id"] == "M32_r512"
    assert flagged[0]["reuse_mode"] == "rotating_weights"


def test_public_block_flags_and_near_ties_from_offline_build(tmp_path: Path) -> None:
    pr.write_public_outputs(PUBLIC_DATA, tmp_path / "results")
    flags = _rows(tmp_path / "results" / "tables" / "block_spread_flags.csv")
    assert len(flags) == 68
    straddles = {
        (row["phase"], row["reuse_mode"], row["configuration_id"])
        for row in flags
        if row["block_range_straddles_unity"] == "true"
    }
    assert straddles == {
        ("primary_heldout", "repeated_weights", "M8_r1536"),
        ("primary_heldout", "rotating_weights", "M8_r1536"),
    }
    flagged_gt5 = sorted(
        (row["phase"], row["reuse_mode"], row["configuration_id"])
        for row in flags
        if row["block_range_exceeds_5pct"] == "true"
    )
    assert set(flagged_gt5) == {
        ("development", "repeated_weights", "M1_r512"),
        ("development", "repeated_weights", "M128_r1536"),
        ("diagnostic_heldout", "repeated_weights", "M224_r512"),
        ("primary_heldout", "rotating_weights", "M8_r512"),
    }
    near_ties = [row for row in flags if row["near_tie"] == "true"]
    assert len(near_ties) == 10
    assert all(row["rank"] == "1536" for row in near_ties)
    # All five block medians are present for every cell in the derived block table.
    block_rows = pr.load_block_medians(PUBLIC_DATA)
    counts: dict[tuple[str, str, str], int] = {}
    for row in block_rows:
        key = (row["phase"], row["reuse_mode"], row["configuration_id"])
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 68 and set(counts.values()) == {5}


def test_scores_original_vs_corrected_diff_scopes_only_dense_spread() -> None:
    original = {
        "primary_heldout": {
            "modes": {
                "repeated_weights": {
                    "dense_drift_across_ranks": {"8": {"dense_rank_spread_pct": 1e-6}}
                }
            }
        },
        "notes": ["a"],
    }
    corrected = {
        "primary_heldout": {
            "modes": {
                "repeated_weights": {
                    "dense_drift_across_ranks": {"8": {"dense_rank_spread_pct": 1.0}}
                }
            }
        },
        "notes": ["a", "note"],
        "rescore_note": "spread only",
    }
    diff = pr.diff_scores_original_vs_corrected(original, corrected)
    assert diff["only_metric_changed_is_dense_rank_spread_pct"] is True
    assert len(diff["metric_differences"]) == 1
    corrected_bad = json.loads(json.dumps(corrected))
    corrected_bad["primary_heldout"]["modes"]["repeated_weights"]["dense_drift_across_ranks"]["8"]["some_other_metric"] = 1.0
    diff_bad = pr.diff_scores_original_vs_corrected(original, corrected_bad)
    assert diff_bad["only_metric_changed_is_dense_rank_spread_pct"] is False


def test_public_offline_cli_builds_without_raw_run_or_private_files(tmp_path: Path) -> None:
    data_copy = tmp_path / "data"
    data_copy.mkdir()
    for path in PUBLIC_DATA.iterdir():
        if path.is_file():
            (data_copy / path.name).write_bytes(path.read_bytes())
    results_dir = tmp_path / "results"
    png_dir = tmp_path / "png"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    completed = subprocess.run(
        [
            sys.executable,
            str(PUBLIC_SCRIPT),
            "build",
            "--data-dir",
            str(data_copy),
            "--results-dir",
            str(results_dir),
            "--png-dir",
            str(png_dir),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (results_dir / "tables" / "performance_scores.csv").is_file()
    assert (results_dir / "tables" / "h2_summary.csv").is_file()
    assert (results_dir / "tables" / "classification_errors.csv").is_file()
    svg = results_dir / "figures" / "calibrated_predictions_vs_measured.svg"
    assert svg.is_file() and "Calibrated effective Roofline predictions" in svg.read_text(encoding="utf-8")
    assert (png_dir / "projection_calibrated_predictions.png").is_file()
    # Public inputs/tables/README do not contain private paths, run IDs or account details.
    forbidden = ["/Users/", "andrestroiano", "modal_calibration", "internal/", "20270101T", "ap-"]
    for path in list((PUBLIC_ROOT / "data").glob("*")) + list((PUBLIC_ROOT / "tables").glob("*.csv")) + [
        PUBLIC_ROOT / "README.md",
        PUBLIC_SCRIPT,
        REPO_ROOT / "src" / "efficient_deep_learning" / "projection_results.py",
    ]:
        if path.is_file() and path.suffix in (".csv", ".json", ".md", ".py"):
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in text, f"forbidden token {token!r} in {path}"


def test_public_figure_log_limits_include_extreme_points_and_references() -> None:
    cells = pr.load_cells(PUBLIC_DATA)
    for phase in pr.PHASES:
        rows = [cell for cell in cells if cell["phase"] == phase]
        lat_values = [float(cell["predicted_factored_calibrated_us"]) for cell in rows] + [
            float(cell["measured_factored_us"]) for cell in rows
        ]
        lo, hi = pr.padded_log_limits(lat_values)
        assert lo < min(lat_values) * 0.9
        assert hi > max(lat_values) * 1.1
        assert all(lo < value < hi for value in lat_values)
        ticks = pr.log_tick_values(lo, hi)
        assert all(lo <= tick <= hi for tick in ticks)
        speed_values = [float(cell["predicted_speedup_calibrated"]) for cell in rows] + [
            float(cell["measured_speedup_median"]) for cell in rows
        ]
        slo, shi = pr.padded_log_limits(speed_values, include=(1.0,))
        assert slo < min(speed_values + [1.0]) * 0.9
        assert shi > max(speed_values + [1.0]) * 1.1
        assert slo < 1.0 < shi
        assert all(slo < value < shi for value in speed_values + [1.0])
        speed_ticks = pr.log_tick_values(
            slo, shi, preferred=(0.8, 1.0, 1.5, 2.0, 3.0)
        )
        assert all(slo <= tick <= shi for tick in speed_ticks)
        assert 1.0 in speed_ticks
    primary_rows = [cell for cell in cells if cell["phase"] == "primary_heldout"]
    primary_lat = [float(cell["predicted_factored_calibrated_us"]) for cell in primary_rows] + [
        float(cell["measured_factored_us"]) for cell in primary_rows
    ]
    _, primary_hi = pr.padded_log_limits(primary_lat)
    assert primary_hi > 1216.56291531  # M=2048 repeated r=1536 prediction no longer clipped
    assert max(primary_lat) > 1216.5 and max(primary_lat) < primary_hi
    primary_speed = [float(cell["predicted_speedup_calibrated"]) for cell in primary_rows] + [
        float(cell["measured_speedup_median"]) for cell in primary_rows
    ]
    _, primary_speed_hi = pr.padded_log_limits(primary_speed, include=(1.0,))
    assert primary_speed_hi > max(primary_speed)
    assert max(primary_speed) > 3.1


def test_public_results_h2_clarification_prose() -> None:
    text = (PUBLIC_ROOT / "README.md").read_text(encoding="utf-8")
    assert "9 of 12 rows" in text
    assert "3 of 12 rows" in text
    assert "gain-to-tie" in text
    assert "not a strict reversal" in text
    assert "The three extra r=1536 wins are all inside the existing ±2% near-tie band" in text
    assert "If all five tested ranks win, the data do not locate a crossing" in text
