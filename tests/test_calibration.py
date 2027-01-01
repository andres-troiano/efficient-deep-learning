"""Focused tests for the M1.5 split, fitting, predictions, scoring and plans."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from efficient_deep_learning import benchmark_results as br
from efficient_deep_learning import calibration as cal
from efficient_deep_learning import synthetic_projection as plan

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYTICAL_DIR = REPO_ROOT / "results" / "analytical"
DRY_RUN_SCRIPT = REPO_ROOT / "experiments" / "calibration_study.py"
MODAL_CALIBRATION_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_calibration.py"


def _load_script(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_split_integrity_and_prior_overlap_scan(tmp_path: Path) -> None:
    split = cal.split_summary()
    assert split["disjoint"] is True
    assert split["comparison_counts"] == {
        "calibration": 40,
        "primary_heldout": 15,
        "diagnostic_heldout": 4,
        "development": 15,
    }
    assert split["context_counts_both_modes"] == {
        "calibration": 80,
        "primary_heldout": 30,
        "diagnostic_heldout": 8,
        "development": 30,
    }
    assert split["workloads"] == {
        "calibration": [4, 32, 64, 192, 320, 384, 768, 1536],
        "primary_heldout": [8, 512, 2048],
        "diagnostic_heldout": [224, 256],
        "development": [1, 128, 1024],
    }
    assert split["diagnostic_r1600_pairs"] == [[224, 1600], [256, 1600]]
    assert cal.phase_paths("calibration") == plan.PATHS
    for phase in cal.EVALUATION_PHASES:
        assert cal.phase_paths(phase) == ("dense", "factored")
    assert len(cal.phase_context_order("calibration", plan.BenchmarkConfig())) == 80
    order = cal.phase_context_order("primary_heldout", plan.BenchmarkConfig())
    assert len(order) == 30
    assert len({(c["reuse_mode"], c["comparison_id"]) for c in order}) == 30
    repeated = cal.phase_context_order("primary_heldout", plan.BenchmarkConfig())
    assert [(c["reuse_mode"], c["comparison_id"]) for c in order] == [
        (c["reuse_mode"], c["comparison_id"]) for c in repeated
    ]

    # Prior overlap scan: development pair alone is fine; held-out pair is flagged.
    no_overlap_root = tmp_path / "no_overlap"
    (no_overlap_root / "run1").mkdir(parents=True)
    with (no_overlap_root / "run1" / "raw_observations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["workload_rows", "rank", "path"])
        writer.writeheader()
        writer.writerow({"workload_rows": "1", "rank": "512", "path": "dense"})
        writer.writerow({"workload_rows": "4", "rank": "512", "path": "dense"})
    scan_clean = cal.scan_prior_timing_overlap(no_overlap_root)
    assert scan_clean["scanned"] is True
    assert scan_clean["overlaps"] == []
    assert scan_clean["has_prior_overlap"] is False

    overlap_root = tmp_path / "with_overlap"
    (overlap_root / "run2").mkdir(parents=True)
    with (overlap_root / "run2" / "raw_observations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["workload_rows", "rank", "path"])
        writer.writeheader()
        writer.writerow({"workload_rows": "8", "rank": "512", "path": "dense"})
        writer.writerow({"workload_rows": "224", "rank": "1600", "path": "factored"})
    scan_overlap = cal.scan_prior_timing_overlap(overlap_root)
    assert scan_overlap["has_prior_overlap"] is True
    assert scan_overlap["overlaps"][0]["overlapping_pairs"] == [[8, 512], [224, 1600]]


def test_calibration_dry_run_plan_and_cli(tmp_path: Path) -> None:
    payload = cal.build_study_plan(artifacts_root=tmp_path / "empty")
    assert payload["prediction_before_evaluation"] is True
    assert payload["phase_order"][0] == "calibration"
    assert payload["phase_order"].index("generate_and_save_predictions") < payload["phase_order"].index("primary_heldout")
    phases = payload["phases"]
    assert phases["calibration"]["counts"]["timed_groups"] == 32_000
    assert phases["calibration"]["counts"]["operator_executions"] == 320_000
    assert phases["calibration"]["counts"]["matrix_multiplications"] == 400_000
    assert phases["calibration"]["paths"] == ["dense", "factored", "first", "second"]
    assert phases["primary_heldout"]["counts"]["timed_groups"] == 6_000
    assert phases["primary_heldout"]["counts"]["operator_executions"] == 60_000
    assert phases["primary_heldout"]["counts"]["matrix_multiplications"] == 90_000
    assert phases["primary_heldout"]["paths"] == ["dense", "factored"]
    assert phases["diagnostic_heldout"]["counts"]["timed_groups"] == 1_600
    assert phases["diagnostic_heldout"]["counts"]["matrix_multiplications"] == 24_000
    assert phases["development"]["counts"]["timed_groups"] == 6_000
    assert phases["development"]["counts"]["matrix_multiplications"] == 90_000
    totals = payload["totals"]
    assert totals["timed_groups"] == 45_600
    assert totals["operator_executions"] == 456_000
    assert totals["matrix_multiplications"] == 604_000
    assert totals["paired_dense_factored_pairs"] == 14_800
    assert payload["prior_timing_overlap"]["has_prior_overlap"] is False
    estimate = payload["expected_runtime_cost_estimate"]
    assert estimate["timeout_seconds"] == 900
    assert estimate["a10_rate_usd_per_hour"] == 0.99

    script = _load_script("calibration_study_dry_run", DRY_RUN_SCRIPT)
    assert (
        script.main(
            [
                "dry-run",
                "--output-root",
                str(tmp_path / "dry"),
                "--artifacts-root",
                str(tmp_path / "missing_artifacts"),
            ]
        )
        == 0
    )
    dry_files = list((tmp_path / "dry").rglob("dry_run.json"))
    assert len(dry_files) == 1
    saved = json.loads(dry_files[0].read_text(encoding="utf-8"))
    assert saved["totals"]["timed_groups"] == 45_600
    assert saved["split"]["disjoint"] is True


def test_augmented_predictions_and_analytical_reuse() -> None:
    primary_csv = ANALYTICAL_DIR / "primary_predictions.csv"
    diagnostic_csv = ANALYTICAL_DIR / "diagnostic_predictions.csv"
    primary_before = primary_csv.read_bytes()
    diagnostic_before = diagnostic_csv.read_bytes()
    preds = cal.augmented_predictions_map(ANALYTICAL_DIR)
    assert len(preds) == 90
    grids = {}
    for entry in preds.values():
        grids[entry["grid"]] = grids.get(entry["grid"], 0) + 1
    assert grids == {"primary": 36, "diagnostic": 6, "calibration": 48}
    for config_id in ("M4_dense", "M4_r512", "M1536_r1536", "M156_dense"):
        if config_id == "M156_dense":
            assert config_id not in preds
        else:
            assert config_id in preds
    assert "M4_dense" in preds and preds["M4_dense"]["grid"] == "calibration"

    # Reused existing functions agree with prior primary/diagnostic CSV predictions.
    for workload, rank in ((1, 1536), (128, 512), (512, 1024), (224, 1600)):
        products = cal.comparison_products(workload, rank)
        factored_link = br.analytical_link(preds, f"M{workload}_r{rank}", "factored")
        dense_link = br.analytical_link(preds, f"M{workload}_dense", "dense")
        assert products["factored"].nominal_roofline_us == pytest.approx(
            factored_link["analytical_nominal_time_us"], rel=1e-7
        )
        assert products["dense"].nominal_roofline_us == pytest.approx(
            dense_link["analytical_nominal_time_us"], rel=1e-7
        )
        assert products["dense"].flop_only_us / products["factored"].flop_only_us == pytest.approx(
            factored_link["analytical_flop_only_speedup"], rel=1e-7
        )
        assert products["factored"].nominal_roofline_us == pytest.approx(
            products["first"].nominal_roofline_us + products["second"].nominal_roofline_us,
            rel=1e-12,
        )
    # Calibration rows work through existing validation/analytical_link helpers.
    calibration_link = br.analytical_link(preds, "M32_r768", "factored")
    assert calibration_link["configuration_grid"] == "calibration"
    assert calibration_link["analytical_flops"] == cal.comparison_products(32, 768)["factored"].flops
    assert calibration_link["analytical_nominal_roofline_speedup"] > 0
    # Prior public CSVs remain byte-identical.
    assert primary_csv.read_bytes() == primary_before
    assert diagnostic_csv.read_bytes() == diagnostic_before


def _synthetic_identifiable_observations(mode: str, true_params: cal.EffectiveRooflineParams) -> list[cal.ProductObservation]:
    observations: list[cal.ProductObservation] = []
    for workload in cal.CALIBRATION_WORKLOADS:
        dense = cal.comparison_products(workload, cal.STANDARD_RANKS[0])["dense"]
        observations.append(
            cal.ProductObservation(
                mode, "dense", workload, None, dense.shape_key, dense.flops, dense.logical_bytes,
                cal.predict_product_latency_us(true_params, dense.flops, dense.logical_bytes),
                (f"M{workload}_dense",), "synthetic",
            )
        )
        for rank in cal.STANDARD_RANKS:
            products = cal.comparison_products(workload, rank)
            for path in ("first", "second"):
                spec = products[path]
                observations.append(
                    cal.ProductObservation(
                        mode, path, workload, rank, spec.shape_key, spec.flops, spec.logical_bytes,
                        cal.predict_product_latency_us(true_params, spec.flops, spec.logical_bytes),
                        (f"M{workload}_r{rank}",), "synthetic",
                    )
                )
    return observations


def test_parameter_recovery_on_identifiable_synthetic_data() -> None:
    true_params = cal.EffectiveRooflineParams(
        tau_us=15.0, peak_tflops=55.0, bandwidth_gbs=320.0
    )
    observations = _synthetic_identifiable_observations(
        "repeated_weights", true_params
    )
    assert len(observations) == 88
    fit = cal.fit_mode_parameters(observations, "repeated_weights")
    params = fit["params"]
    assert fit["convergence"]["converged"] is True
    assert fit["objective_log_sse"] == pytest.approx(0.0, abs=1e-10)
    assert params["tau_us"] == pytest.approx(15.0, abs=1e-3)
    assert params["peak_tflops"] == pytest.approx(55.0, rel=1e-4)
    assert params["bandwidth_gbs"] == pytest.approx(320.0, rel=1e-4)
    assert fit["boundary_parameters"] == []
    assert fit["identifiability"]["weak_identification"] is False
    assert fit["regime_coverage"]["compute_bound_count"] > 0
    assert fit["regime_coverage"]["memory_bound_count"] > 0
    assert fit["used_complete_factored_timings"] is False
    assert fit["counts_by_path"] == {"dense": 8, "first": 40, "second": 40}
    assert fit["optimizer"]["n_starts"] == 27
    assert fit["optimizer"]["n_starts_converged"] == 27


def test_nonidentifiable_fit_cases_are_flagged_and_bounded() -> None:
    # One compute-bound shape repeated with different labels cannot identify all three parameters.
    dense = cal.comparison_products(1024, 512)["dense"]
    true_params = cal.EffectiveRooflineParams(tau_us=5.0, peak_tflops=60.0, bandwidth_gbs=300.0)
    measured = cal.predict_product_latency_us(true_params, dense.flops, dense.logical_bytes)
    one_point = [
        cal.ProductObservation(
            "rotating_weights", "dense", 1024, None, dense.shape_key, dense.flops, dense.logical_bytes,
            measured, ("M1024_dense",), "synthetic",
        )
    ]
    fit = cal.fit_mode_parameters(one_point, "rotating_weights")
    assert fit["identifiability"]["weak_identification"] is True
    assert fit["identifiability"]["reasons"]
    assert fit["params"]["tau_us"] >= 0.0
    assert fit["bounds"]["tau_us"][0] <= fit["params"]["tau_us"] <= fit["bounds"]["tau_us"][1]
    assert fit["bounds"]["peak_tflops"][0] <= fit["params"]["peak_tflops"] <= fit["bounds"]["peak_tflops"][1]
    assert fit["bounds"]["bandwidth_gbs"][0] <= fit["params"]["bandwidth_gbs"] <= fit["bounds"]["bandwidth_gbs"][1]

    # Flat objective from identical duplicated shapes yields a boundary/weak diagnostic.
    duplicate_obs = [
        cal.ProductObservation(
            "rotating_weights", "dense", 1024, None, dense.shape_key, dense.flops, dense.logical_bytes,
            measured, ("M1024_dense",), "synthetic",
        ),
        cal.ProductObservation(
            "rotating_weights", "dense", 1024, None, dense.shape_key, dense.flops, dense.logical_bytes,
            measured, ("M1024_dense",), "synthetic",
        ),
    ]
    fit_flat = cal.fit_mode_parameters(duplicate_obs, "rotating_weights")
    assert fit_flat["identifiability"]["weak_identification"] is True
    assert fit_flat["convergence"]["converged"] is True


def test_fit_rejects_complete_factored_observations() -> None:
    dense = cal.comparison_products(32, 512)["dense"]
    bad = cal.ProductObservation(
        "repeated_weights", "factored", 32, 512, "32x2048x8192", dense.flops, dense.logical_bytes,
        10.0, ("M32_r512",), "bad",
    )
    with pytest.raises(ValueError, match="complete factored observations"):
        cal.fit_mode_parameters([bad], "repeated_weights")


def test_calibration_observations_dense_collapse_and_isolation() -> None:
    rows: list[dict[str, object]] = []
    dense_values_by_rank = {
        512: 10.0, 768: 20.0, 1024: 30.0, 1280: 40.0, 1536: 50.0,
    }
    for workload in cal.CALIBRATION_WORKLOADS:
        for rank in cal.STANDARD_RANKS:
            base_case = plan.case_id(f"M{workload}_r{rank}", "repeated_weights", "dense")
            for path in plan.PATHS:
                if path == "dense":
                    values = [dense_values_by_rank[rank], dense_values_by_rank[rank] + 1.0]
                elif path == "first":
                    values = [1.0, 2.0]
                elif path == "second":
                    values = [3.0, 4.0]
                else:
                    values = [1e6, 1e6]
                for index, us in enumerate(values):
                    rows.append(
                        {
                            "reuse_mode": "repeated_weights",
                            "workload_rows": str(workload),
                            "rank": str(rank),
                            "path": path,
                            "analytical_configuration_id": f"M{workload}_dense"
                            if path == "dense"
                            else f"M{workload}_r{rank}",
                            "seconds_per_rep": str(us * 1e-6),
                            "repetitions": "1",
                        }
                    )
    observations = cal.build_calibration_observations(
        rows, modes=("repeated_weights",)
    )
    assert len(observations) == 88
    dense_obs = [obs for obs in observations if obs.path == "dense"]
    first_obs = [obs for obs in observations if obs.path == "first"]
    second_obs = [obs for obs in observations if obs.path == "second"]
    assert len(dense_obs) == 8 and len(first_obs) == 40 and len(second_obs) == 40
    # Dense collapse: median of rank medians (10.5, 20.5, 30.5, 40.5, 50.5) = 30.5 us.
    assert dense_obs[0].measured_us == pytest.approx(30.5)
    assert all(obs.measured_us == pytest.approx(30.5) for obs in dense_obs)
    assert first_obs[0].measured_us == pytest.approx(1.5)
    assert second_obs[0].measured_us == pytest.approx(3.5)
    assert dense_obs[0].source_configurations == ("M4_dense",)
    assert len({obs.shape_key for obs in observations}) == 88
    # Complete-factored rows were present but never contributed their 1e6 us values.
    assert max(obs.measured_us for obs in observations) < 100.0

    leaked = [dict(rows[0], workload_rows="8")]
    with pytest.raises(ValueError, match="non-calibration workload"):
        cal.build_calibration_observations(leaked, modes=("repeated_weights",))


def test_per_product_prediction_units_and_factored_sum() -> None:
    params = cal.EffectiveRooflineParams(tau_us=10.0, peak_tflops=50.0, bandwidth_gbs=100.0)
    # F = 50e6 FLOPs -> compute = 1 us; Q = 100e3 bytes -> memory = 1 us; tie -> plus tau.
    assert cal.predict_product_latency_us(params, 50_000_000, 100_000) == pytest.approx(11.0)
    assert cal.predict_product_latency_us(params, 100_000_000, 50_000) == pytest.approx(12.0)
    assert cal.predict_product_latency_us(params, 25_000_000, 200_000) == pytest.approx(12.0)
    assert cal.predict_product_latency_us(params, 25_000_000, 50_000) == pytest.approx(10.5)
    with pytest.raises(ValueError, match="positive"):
        cal.predict_product_latency_us(params, 0, 100)
    with pytest.raises(ValueError, match="tau nonnegative"):
        cal.predict_product_latency_us(
            cal.EffectiveRooflineParams(tau_us=-1.0, peak_tflops=50.0, bandwidth_gbs=100.0),
            50_000_000,
            100_000,
        )

    params_by_mode = {
        "repeated_weights": params,
        "rotating_weights": cal.EffectiveRooflineParams(tau_us=12.0, peak_tflops=45.0, bandwidth_gbs=90.0),
    }
    comparison = plan.ComparisonSpec(128, 512)
    prediction = cal.predict_comparison(params_by_mode, comparison, "primary_heldout", "repeated_weights")
    paths = prediction["paths"]
    assert paths["factored"]["calibrated_us"] == pytest.approx(
        paths["first"]["calibrated_us"] + paths["second"]["calibrated_us"], rel=1e-12
    )
    assert paths["factored"]["flops"] == paths["first"]["flops"] + paths["second"]["flops"]
    assert paths["factored"]["logical_bytes"] == paths["first"]["logical_bytes"] + paths["second"]["logical_bytes"]
    assert prediction["speedups"]["calibrated"] == pytest.approx(
        paths["dense"]["calibrated_us"] / paths["factored"]["calibrated_us"]
    )
    assert prediction["speedups"]["flop_only"] == pytest.approx(3.2)


def test_predictions_generation_and_scoring_metrics() -> None:
    fits = {
        mode: {
            "params": {"tau_us": 10.0, "peak_tflops": 50.0, "bandwidth_gbs": 300.0}
        }
        for mode in cal.MODES
    }
    predictions = cal.generate_predictions(fits, generated_utc="2027-01-01T00:00:00Z")
    assert predictions["generated_before_evaluation_timing"] is True
    entries = predictions["entries"]
    assert len(entries) == 2 * (40 + 15 + 4 + 15)
    phases = {entry["phase"] for entry in entries}
    assert phases == set(cal.PHASES)
    assert sum(1 for e in entries if e["phase"] == "primary_heldout") == 30
    assert sum(1 for e in entries if e["phase"] == "diagnostic_heldout") == 8
    flat = cal.flatten_prediction_rows(predictions)
    assert len(flat) == len(entries)
    assert {"phase", "reuse_mode", "speedup_calibrated", "factored_calibrated_us"} <= set(flat[0])

    # Construct measured summaries from predictions with a uniform +10% factored offset
    # and a controlled sign change to test APE, dense collapse, confusion and direction.
    primary_entries = [e for e in entries if e["phase"] == "primary_heldout"]
    summary_rows = []
    for entry in primary_entries:
        mode = entry["reuse_mode"]
        d_pred = float(entry["paths"]["dense"]["calibrated_us"])
        f_pred = float(entry["paths"]["factored"]["calibrated_us"])
        measured_factored = f_pred * 1.10
        rank_factor = {512: 0.98, 768: 0.99, 1024: 1.0, 1280: 1.01, 1536: 1.02}[int(entry["rank"])]
        measured_dense = d_pred * 1.05 * rank_factor
        measured_speedup = measured_dense / measured_factored
        summary_rows.append(
            {
                "reuse_mode": mode,
                "comparison_id": entry["comparison_id"],
                "workload_rows": entry["workload_rows"],
                "rank": entry["rank"],
                "median_dense_s_per_rep": measured_dense * 1e-6,
                "median_factored_s_per_rep": measured_factored * 1e-6,
                "median_paired_speedup": measured_speedup,
                "between_block_paired_speedup_range_pct": 2.0,
                "between_block_paired_speedup_max_deviation_pct": 1.0,
            }
        )
    scores = cal.score_heldout_phase(
        "primary_heldout", entries, summary_rows
    )
    repeated = scores["modes"]["repeated_weights"]
    calibrated = repeated["predictors"]["calibrated"]
    # Calibrated predictions equal d_pred/f_pred; measured speedup uses 1.05*d / (1.10*f).
    # APE of measured_factored vs predicted_factored is 10/110*100.
    assert calibrated["factored_latency"]["median_ape_pct"] == pytest.approx(
        10.0 / 110.0 * 100.0
    )
    # Dense pred / measured = 1/1.05 -> APE 5/105*100, collapsed over 5 ranks per M.
    assert calibrated["dense_latency"]["n_unique_workloads"] == 3
    # Rank factors 0.98..1.02 have median 1.00, so collapsed measured dense is 1.05*d_pred
    # and APE is 5/105*100 for every unique workload M.
    assert calibrated["dense_latency"]["median_ape_pct"] == pytest.approx(5.0 / 105.0 * 100.0)
    spread = repeated["dense_drift_across_ranks"]["8"]["dense_rank_spread_pct"]
    # Five rank medians span 0.98..1.02 of a constant = 4/1.0 * 100 = 4%.
    assert spread == pytest.approx(4.0, rel=1e-6)
    # Direction uses measured speedup > 1 as actual gain; report both gains and losses.
    expected_gains = sum(1 for row in summary_rows if row["reuse_mode"] == "repeated_weights" and row["median_paired_speedup"] > 1.0)
    assert repeated["actual_gains"] == expected_gains
    assert repeated["actual_losses"] == 15 - expected_gains
    assert expected_gains + repeated["actual_losses"] == 15
    confusion = calibrated["speedup"]["confusion"]
    assert confusion["tp"] + confusion["fn"] == expected_gains
    assert confusion["tn"] + confusion["fp"] == 15 - expected_gains
    assert confusion["tp"] + confusion["fp"] + confusion["tn"] + confusion["fn"] == 15
    assert calibrated["speedup"]["always_gain_direction_accuracy"] == pytest.approx(expected_gains / 15.0)
    assert repeated["block_spread"]["flagged_count"] == 0
    assert set(repeated["dense_drift_across_ranks"]) == {"8", "512", "2048"}
    # Diagnostic scoring stays separate; primary score contains no diagnostic/r1600 rows.
    assert scores["phase"] == "primary_heldout"
    assert all("M224" not in row["comparison_id"] for row in scores["score_rows"])
    with pytest.raises(ValueError, match="does not score"):
        cal.score_heldout_phase("development", entries, summary_rows)


def test_stability_assessment_flags_isolated_and_material_cases() -> None:
    rows = []
    for index in range(20):
        rows.append(
            {
                "reuse_mode": "repeated_weights" if index % 2 == 0 else "rotating_weights",
                "comparison_id": f"M{index}_r512",
                "workload_rows": index,
                "rank": 512,
                "median_paired_speedup": 1.0,
                "block_median_paired_speedups": "0:1;1:1.01",
                "between_block_paired_speedup_range_pct": 8.0 if index == 0 else 2.0,
                "between_block_paired_speedup_max_deviation_pct": 4.0 if index == 0 else 1.0,
            }
        )
    isolated = cal.assess_calibration_stability(rows)
    assert isolated["flagged_count"] == 1
    assert isolated["max_block_range_pct"] == 8.0
    assert isolated["material_defect"] is False
    for row in rows[:6]:
        row["between_block_paired_speedup_range_pct"] = 12.0
    material = cal.assess_calibration_stability(rows)
    assert material["flagged_count"] == 6
    assert material["material_defect"] is True


def test_randomized_context_schedule_preserves_pairs_and_covers_groups() -> None:
    config = plan.BenchmarkConfig(blocks=5, groups_per_block=20, repetitions=10, pool_size=8)
    comparison = plan.ComparisonSpec(8, 512)
    schedule = cal.build_randomized_context_schedule(
        comparison, "rotating_weights", config, "primary_heldout", paths=("dense", "factored")
    )
    entries = schedule["entries"]
    assert len(entries) == 5 * 20 * 2  # 200 dense/factored groups
    assert sorted(schedule["block_order"]) == [0, 1, 2, 3, 4]
    assert all(entry.path in ("dense", "factored") for entry in entries)
    assert all("first" not in entry.path and "second" not in entry.path for entry in entries)
    # Each case has group indices 0..99 and 100 entries.
    for path in ("dense", "factored"):
        path_entries = [entry for entry in entries if entry.path == path]
        assert len(path_entries) == 100
        assert sorted(entry.case_group_index for entry in path_entries) == list(range(100))
        assert sorted(entry.block for entry in path_entries) == [b for b in range(5) for _ in range(20)]
    # Pair entries stay adjacent (two entries per pair index per block, with paired_with links).
    for entry in entries:
        if entry.path == "dense":
            partner = next(
                other for other in entries
                if other.block == entry.block and other.pair_index == entry.pair_index and other.path == "factored"
            )
            assert abs(entries.index(entry) - entries.index(partner)) == 1
            assert entry.paired_with == partner.case_id and partner.paired_with == entry.case_id
    # Reproducible for same seed/phase; changes with phase label.
    again = cal.build_randomized_context_schedule(
        comparison, "rotating_weights", config, "primary_heldout", paths=("dense", "factored")
    )
    assert again == schedule
    other_phase = cal.build_randomized_context_schedule(
        comparison, "rotating_weights", config, "development", paths=("dense", "factored")
    )
    assert other_phase["schedule_sha256"] != schedule["schedule_sha256"]
    assert schedule["schedule_sha256"] != ""


def test_modal_calibration_script_is_bounded_and_scoped() -> None:
    modal = pytest.importorskip("modal")
    module = _load_script("modal_a10_calibration_test", MODAL_CALIBRATION_SCRIPT)
    assert module.CALIBRATION_GPU == "A10"
    assert module.CALIBRATION_TIMEOUT_SECONDS == 900
    assert module.CALIBRATION_MAX_CONTAINERS == 1
    assert module.CALIBRATION_RETRIES == 0
    assert module.CALIBRATION_EXPECTED_GPU_CAPABILITY == "8.6"
    assert module.CALIBRATION_TORCH_VERSION == "2.16.0"
    assert module.APP_NAME == "efficient-deep-learning-a10-calibration"
    assert isinstance(module.run_a10_calibration, modal.Function)
    assert module.run_a10_calibration._spec_.gpus == "A10"
    assert callable(module.main)
    source = MODAL_CALIBRATION_SCRIPT.read_text(encoding="utf-8")
    assert "timeout=CALIBRATION_TIMEOUT_SECONDS" in source
    assert "max_containers=CALIBRATION_MAX_CONTAINERS" in source
    assert "retries=CALIBRATION_RETRIES" in source
    assert "gpu=CALIBRATION_GPU" in source
    assert "primary_predictions.csv" in source and "diagnostic_predictions.csv" in source
    assert "modal.Secret" not in source


def test_calibration_modules_import_without_torch_or_modal() -> None:
    code = (
        "import sys; "
        "import efficient_deep_learning.calibration; "
        "import efficient_deep_learning.calibration_runner; "
        "assert 'torch' not in sys.modules; "
        "assert 'modal' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def test_runner_enforces_prediction_before_evaluation_and_stability_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from efficient_deep_learning import calibration_runner as runner

    class FakeCuda:
        def reset_peak_memory_stats(self) -> None:
            return None

        def synchronize(self) -> None:
            return None

    class FakeTorch:
        cuda = FakeCuda()

    fake_fits = {
        mode: {
            "params": {"tau_us": 5.0, "peak_tflops": 50.0, "bandwidth_gbs": 300.0},
            "convergence": {"converged": True},
            "boundary_parameters": [],
            "identifiability": {"weak_identification": False},
            "regime_coverage": {"compute_bound_count": 1, "memory_bound_count": 1},
            "counts_by_path": {"dense": 8, "first": 40, "second": 40},
        }
        for mode in cal.MODES
    }
    predicted = {
        "generated_utc": "2027-01-01T00:00:00Z",
        "generated_before_evaluation_timing": True,
        "fit_parameters": {mode: fake_fits[mode]["params"] for mode in cal.MODES},
        "predictors": ["flop_only", "nominal_roofline", "calibrated"],
        "entries": [],
    }
    monkeypatch.setattr(runner, "_preflight", lambda *args, **kwargs: {"gpu_check": {}})
    monkeypatch.setattr(runner.benchmark, "environment_info", lambda *args, **kwargs: {})
    monkeypatch.setattr(runner.benchmark, "cuda_memory_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cal,
        "fit_calibration_modes",
        lambda raw: {
            "observations": [],
            "fits": fake_fits,
            "parameterization": "synthetic",
            "fit_constraints": {},
        },
    )
    monkeypatch.setattr(cal, "generate_predictions", lambda fits: predicted)
    monkeypatch.setattr(cal, "pair_savings_from_raw", lambda rows: {})
    monkeypatch.setattr(
        cal,
        "score_heldout_phase",
        lambda phase, entries, rows, paired_savings=None: {"phase": phase, "score_rows": []},
    )
    monkeypatch.setattr(
        cal,
        "summarize_development_phase",
        lambda entries, rows, paired_savings=None: {
            "scored": False,
            "modes": {mode: {"rows": []} for mode in cal.MODES},
        },
    )

    observed: list[tuple[str, bool]] = []

    def fake_execute_phase(torch_module, phase, config, predictions_map, **kwargs):
        run_root = Path(kwargs["run_root"])
        predictions_exist = (run_root / "predictions.json").is_file()
        observed.append((phase, predictions_exist))
        summary = [
            {
                "reuse_mode": mode,
                "comparison_id": c.comparison_id,
                "workload_rows": c.workload_rows,
                "rank": c.rank,
                "between_block_paired_speedup_range_pct": 1.0,
                "between_block_paired_speedup_max_deviation_pct": 0.5,
            }
            for mode in cal.MODES
            for c in cal.phase_comparisons(phase)
        ]
        return {
            "phase": phase,
            "directory": str(run_root / phase),
            "raw_observations": [],
            "summary_cases": [],
            "summary_comparisons": summary,
            "metadata": {},
            "manifest": {
                "start_utc": "2027-01-01T00:00:00Z",
                "end_utc": "2027-01-01T00:00:01Z",
                "context_count": len(summary),
            },
            "validation": {"valid": True},
            "counts": {},
            "phase_elapsed_seconds": 1.0,
        }

    monkeypatch.setattr(runner, "execute_phase", fake_execute_phase)
    result = runner.run_calibration_study(FakeTorch(), run_root=tmp_path)
    assert result["status"] == "completed"
    assert [phase for phase, _ in observed] == [
        "calibration",
        "primary_heldout",
        "diagnostic_heldout",
        "development",
    ]
    assert observed[0][1] is False
    assert all(exists for phase, exists in observed[1:])
    run_dir = Path(result["remote_run_dir"])
    # Predictions manifest was saved before evaluation started, and scores kept separate.
    manifest = json.loads((run_dir / "prediction_manifest.json").read_text(encoding="utf-8"))
    metadata = json.loads((run_dir / "study_metadata.json").read_text(encoding="utf-8"))
    assert manifest["predictions_sha256"] == metadata["predictions"]["sha256"]
    assert manifest["generated_before_evaluation_timing"] is True
    assert manifest["predictions_saved_utc"] <= metadata["evaluation_started_utc"]
    assert metadata["status"] == "completed"
    assert (run_dir / "fitted_parameters.json").is_file()
    assert (run_dir / "scores.json").is_file()

    # Material calibration defect stops after preserving the calibration phase.
    stop_root = tmp_path / "stop"
    monkeypatch.setattr(
        cal,
        "assess_calibration_stability",
        lambda rows: {"material_defect": True, "instability_pattern": "widespread"},
    )
    stop_observed: list[str] = []

    def fake_stop_execute(torch_module, phase, config, predictions_map, **kwargs):
        stop_observed.append(phase)
        return {
            "phase": phase,
            "raw_observations": [],
            "summary_comparisons": [],
            "manifest": {
                "start_utc": "2027-01-01T00:00:00Z",
                "end_utc": "2027-01-01T00:00:01Z",
            },
            "validation": {"valid": True},
            "counts": {},
            "phase_elapsed_seconds": 1.0,
        }

    monkeypatch.setattr(runner, "execute_phase", fake_stop_execute)
    stopped = runner.run_calibration_study(FakeTorch(), run_root=stop_root)
    assert stopped["status"] == "stability_stop"
    assert stop_observed == ["calibration"]
    stop_dir = Path(stopped["remote_run_dir"])
    assert (stop_dir / "stability.json").is_file()
    assert not (stop_dir / "predictions.json").exists()
    assert json.loads((stop_dir / "study_metadata.json").read_text(encoding="utf-8"))["status"] == "stability_stop"
