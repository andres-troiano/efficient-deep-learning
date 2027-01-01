"""Pure-Python tests for benchmark planning, scheduling, rotation and summaries."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pytest

from efficient_deep_learning import benchmark_results as results
from efficient_deep_learning import synthetic_projection as plan

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYTICAL_DIR = REPO_ROOT / "results" / "analytical"


def test_pilot_primary_and_diagnostic_configuration_sets() -> None:
    pilot = plan.pilot_comparisons()
    assert len(pilot) == 9
    assert {(c.workload_rows, c.rank) for c in pilot} == {
        (m, r) for m in (1, 128, 1024) for r in (512, 1024, 1536)
    }
    assert len({c.comparison_id for c in pilot}) == 9
    assert all(c.grid == "primary" for c in pilot)

    pilot_configs = plan.projection_configurations(pilot)
    assert len(pilot_configs) == 12
    assert {config.variant for config in pilot_configs} == {"dense", "factored"}
    assert {config.configuration_id for config in pilot_configs} == {
        "M1_dense",
        "M1_r512",
        "M1_r1024",
        "M1_r1536",
        "M128_dense",
        "M128_r512",
        "M128_r1024",
        "M128_r1536",
        "M1024_dense",
        "M1024_r512",
        "M1024_r1024",
        "M1024_r1536",
    }

    primary = plan.primary_comparisons()
    assert len(primary) == 30
    assert len(plan.projection_configurations(primary)) == 36
    assert all(c.grid == "primary" for c in primary)

    diagnostic = plan.diagnostic_comparisons()
    assert len(diagnostic) == 4
    assert {(c.workload_rows, c.rank) for c in diagnostic} == {
        (224, 512),
        (224, 1600),
        (256, 512),
        (256, 1600),
    }
    diagnostic_configs = plan.projection_configurations(diagnostic)
    assert len(diagnostic_configs) == 6
    assert all(c.grid == "diagnostic" for c in diagnostic)
    assert {(c.workload_rows, c.rank) for c in diagnostic}.isdisjoint(
        {(c.workload_rows, c.rank) for c in pilot}
    )
    assert {(c.workload_rows, c.rank) for c in diagnostic}.isdisjoint(
        {(c.workload_rows, c.rank) for c in primary}
    )
    assert plan.ComparisonSpec(3, 2, in_features=8, out_features=16, bytes_per_element=4).grid is None


def test_identifiers_match_analytical_convention() -> None:
    assert plan.configuration_id(1024, None) == "M1024_dense"
    assert plan.configuration_id(1024, 1536) == "M1024_r1536"
    assert plan.comparison_id(224, 1600) == "M224_r1600"
    assert plan.case_id("M1_r512", "repeated_weights", "factored") == (
        "M1_r512__repeated_weights__factored"
    )
    with pytest.raises(ValueError, match="unknown reuse mode"):
        plan.case_id("M1_r512", "unknown", "dense")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown path"):
        plan.case_id("M1_r512", "repeated_weights", "other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rank must satisfy"):
        plan.ComparisonSpec(4, 9, in_features=8, out_features=16)


def test_default_pilot_schedule_counts_are_derived_correctly() -> None:
    config = plan.BenchmarkConfig()
    assert config.blocks == 5
    assert config.groups_per_block == 20
    assert config.timed_groups_per_path == 100
    assert config.repetitions == 10
    assert config.warmup_executions == 20
    assert config.pool_size == 8

    comparisons = plan.pilot_comparisons()
    counts = plan.derive_counts(comparisons, config)
    assert counts.comparisons == 9
    assert counts.modes == 2
    assert counts.projection_configurations == 12
    assert counts.path_comparisons == 72
    assert counts.timed_groups_per_path_per_comparison == 100
    assert counts.timed_groups == 7_200
    assert counts.operator_executions == 72_000
    assert counts.matrix_multiplications == 90_000
    assert counts.warmup_operator_executions == 1_440
    assert counts.warmup_matrix_multiplications == 1_800
    assert counts.optional_wall_timing_groups == 7_200

    schedule = plan.build_schedule(comparisons, config)
    assert len(schedule) == 7_200
    assert len(schedule) == counts.timed_groups
    assert sum(entry.repetitions for entry in schedule) == counts.operator_executions
    assert (
        sum(entry.repetitions * entry.matrix_multiplications for entry in schedule)
        == counts.matrix_multiplications
    )
    assert len(plan.schedule_digest(schedule)) == 64
    assert plan.schedule_digest(schedule) == plan.schedule_digest(list(schedule))
    assert len(plan.schedule_preview(schedule, limit=4)) == 4

    # Diagnostics are planned separately and never appear in the pilot schedule.
    diagnostic_ids = {c.comparison_id for c in plan.diagnostic_comparisons()}
    assert diagnostic_ids.isdisjoint({entry.comparison_id for entry in schedule})


def test_schedule_pairing_order_and_group_indices() -> None:
    config = plan.BenchmarkConfig(blocks=2, groups_per_block=3, repetitions=4, pool_size=4)
    comparison = plan.pilot_comparisons()[0]
    entries = plan.build_comparison_schedule(comparison, "repeated_weights", config)
    assert len(entries) == 2 * 3 * 4

    for block in (0, 1):
        block_entries = [entry for entry in entries if entry.block == block]
        assert len(block_entries) == 12
        assert [entry.order_in_block for entry in block_entries] == list(range(12))
        assert [entry.block_entry_index for entry in block_entries] == list(range(12))
        assert all(entry.comparison_id == "M1_r512" for entry in block_entries)
        for path in plan.PATHS:
            path_entries = [e for e in block_entries if e.path == path]
            assert len(path_entries) == 3
            assert [e.pair_index for e in path_entries] == [0, 1, 2]
        for pair_index in (0, 1, 2):
            pair_entries = [e for e in block_entries if e.pair_index == pair_index]
            dense = [e for e in pair_entries if e.path == "dense"]
            factored = [e for e in pair_entries if e.path == "factored"]
            first = [e for e in pair_entries if e.path == "first"]
            second = [e for e in pair_entries if e.path == "second"]
            assert len(dense) == len(factored) == len(first) == len(second) == 1
            assert dense[0].paired_with == factored[0].case_id
            assert factored[0].paired_with == dense[0].case_id
            assert abs(dense[0].order_in_block - factored[0].order_in_block) == 1
            assert first[0].paired_with is None and second[0].paired_with is None
            assert first[0].case_id != second[0].case_id
            assert first[0].path == "first" and second[0].path == "second"

    for path in plan.PATHS:
        path_entries = [entry for entry in entries if entry.path == path]
        assert [entry.case_group_index for entry in path_entries] == [0, 1, 2, 3, 4, 5]
        assert len({entry.case_id for entry in path_entries}) == 1

    # Randomized pair order is deterministic for a seed and both orders occur.
    pilot_schedule = plan.build_schedule(
        plan.pilot_comparisons(),
        plan.BenchmarkConfig(blocks=1, groups_per_block=2, repetitions=2),
        modes=["repeated_weights"],
    )
    pair_orders = []
    for comparison_id in sorted({e.comparison_id for e in pilot_schedule}):
        for pair_index in range(2):
            pair_entries = sorted(
                (
                    e
                    for e in pilot_schedule
                    if e.comparison_id == comparison_id
                    and e.mode == "repeated_weights"
                    and e.block == 0
                    and e.pair_index == pair_index
                    and e.path in ("dense", "factored")
                ),
                key=lambda e: e.order_in_block,
            )
            pair_orders.append(tuple(e.path for e in pair_entries))
    assert ("dense", "factored") in pair_orders
    assert ("factored", "dense") in pair_orders
    repeated = plan.build_schedule(
        plan.pilot_comparisons(),
        plan.BenchmarkConfig(blocks=1, groups_per_block=2, repetitions=2),
        modes=["repeated_weights"],
    )
    assert repeated == pilot_schedule
    different_seed = plan.build_schedule(
        plan.pilot_comparisons(),
        plan.BenchmarkConfig(blocks=1, groups_per_block=2, repetitions=2, seed=123),
        modes=["repeated_weights"],
    )
    assert different_seed != pilot_schedule


def test_rotation_slots_match_required_pool8_example() -> None:
    groups = plan.rotation_slots(2, repetitions=10, pool_size=8, initial_cursor=0)
    assert groups[0] == (0, 1, 2, 3, 4, 5, 6, 7, 0, 1)
    assert groups[1] == (2, 3, 4, 5, 6, 7, 0, 1, 2, 3)
    assert plan.rotation_slots(2, 10, 8, initial_cursor=8) == groups
    assert plan.rotation_slots(2, 10, 8, initial_cursor=2) == tuple(
        tuple((slot + 2) % 8 for slot in group) for group in groups
    )

    repeated = plan.case_slot_sequences("repeated_weights", 2, repetitions=10, pool_size=8)
    assert repeated == ((0,) * 10, (0,) * 10)
    rotating = plan.case_slot_sequences("rotating_weights", 2, repetitions=10, pool_size=8)
    assert rotating == groups
    # Every case starts from a fresh cursor at zero.
    assert plan.case_slot_sequences("rotating_weights", 2, 10, 8) == groups

    with pytest.raises(ValueError, match="unknown reuse mode"):
        plan.case_slot_sequences("bad", 2, 10, 8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_groups"):
        plan.rotation_slots(0)
    with pytest.raises(ValueError, match="pool_size"):
        plan.rotation_slots(2, repetitions=10, pool_size=0)
    with pytest.raises(TypeError, match="initial_cursor"):
        plan.rotation_slots(2, 10, 8, initial_cursor=True)  # type: ignore[arg-type]


def test_memory_estimate_for_pilot_and_budget_enforcement() -> None:
    comparison = plan.ComparisonSpec(1024, 1536)
    repeated = plan.estimate_comparison_memory(comparison, "repeated_weights")
    rotating = plan.estimate_comparison_memory(comparison, "rotating_weights", pool_size=8)
    b = 2
    m, k, n, r = 1024, 2048, 8192, 1536
    assert repeated.pool_sets == 1
    assert rotating.pool_sets == 8
    assert repeated.input_bytes == m * k * b == 4 * 1024**2
    assert repeated.dense_weight_pool_bytes == n * k * b == 32 * 1024**2
    assert repeated.factored_weight_pool_bytes == (r * k + n * r) * b == 30 * 1024**2
    assert repeated.output_bytes == 3 * m * n * b == 48 * 1024**2
    assert repeated.intermediate_buffer_bytes == 3 * m * r * b == 9 * 1024**2
    assert repeated.total_bytes == (4 + 32 + 30 + 48 + 9) * 1024**2
    assert rotating.dense_weight_pool_bytes == 8 * 32 * 1024**2
    assert rotating.factored_weight_pool_bytes == 8 * 30 * 1024**2
    assert rotating.total_bytes == 584_056_832 == 557 * 1024**2
    assert rotating.total_bytes == (
        rotating.input_bytes
        + rotating.dense_weight_pool_bytes
        + rotating.factored_weight_pool_bytes
        + rotating.output_bytes
        + rotating.intermediate_buffer_bytes
    )
    estimate_dict = rotating.as_dict()
    assert estimate_dict["total_mib"] == 557.0
    assert estimate_dict["exclusions"]

    config = plan.BenchmarkConfig()
    peak = plan.peak_memory_estimate(plan.pilot_comparisons(), config)
    assert peak.comparison_id == "M1024_r1536"
    assert peak.reuse_mode == "rotating_weights"
    assert peak.total_bytes == 557 * 1024**2
    assert peak.total_bytes < config.memory_budget_bytes
    assert len(plan.estimate_plan_memory(plan.pilot_comparisons(), config)) == 18

    plan.enforce_memory_budget(rotating, rotating.total_bytes)
    with pytest.raises(plan.MemoryBudgetExceeded) as excinfo:
        plan.enforce_memory_budget(rotating, rotating.total_bytes - 1)
    message = str(excinfo.value)
    assert "M1024_r1536" in message
    assert "rotating_weights" in message
    assert str(rotating.total_bytes) in message
    assert excinfo.value.estimate == rotating


def test_dry_run_payload_distinguishes_configurations_and_comparisons(tmp_path: Path) -> None:
    payload = results.build_dry_run_payload(predictions_dir=ANALYTICAL_DIR)
    assert payload["unique_projection_configuration_count"] == 12
    assert payload["paired_comparison_count"] == 9
    assert len(payload["unique_projection_configurations"]) == 12
    assert len(payload["paired_comparisons"]) == 9
    assert payload["case_count"] == 72
    assert len(payload["cases"]) == 72
    counts = payload["counts"]
    assert counts["timed_groups"] == 7_200
    assert counts["operator_executions"] == 72_000
    assert counts["matrix_multiplications"] == 90_000
    assert payload["schedule_consistent"] is True
    assert payload["diagnostics_in_pilot"] is False
    assert payload["calibration_data"] is False
    assert set(payload["diagnostic_comparisons_excluded"]) == {
        "M224_r512",
        "M224_r1600",
        "M256_r512",
        "M256_r1600",
    }
    assert payload["memory_estimate_peak"]["total_bytes"] == 557 * 1024**2
    assert payload["memory_budget_ok"] is True
    assert payload["rotation_example"]["rotating_weights"] == [
        [0, 1, 2, 3, 4, 5, 6, 7, 0, 1],
        [2, 3, 4, 5, 6, 7, 0, 1, 2, 3],
    ]
    assert payload["rotation_example"]["repeated_weights"] == [[0] * 10, [0] * 10]
    assert payload["analytical_linkage"]["all_pilot_configurations_linked"] is True
    assert payload["analytical_linkage"]["linked_configurations"] == 12

    run_dir, _ = results.run_dry_run(tmp_path, predictions_dir=ANALYTICAL_DIR)
    assert run_dir.is_dir()
    saved = json.loads((run_dir / "dry_run.json").read_text(encoding="utf-8"))
    assert saved["run_id"] == run_dir.name
    assert saved["unique_projection_configuration_count"] == 12
    assert saved["paired_comparison_count"] == 9
    second_dir, _ = results.run_dry_run(tmp_path, predictions_dir=ANALYTICAL_DIR)
    assert second_dir != run_dir
    assert (second_dir / "dry_run.json").is_file()

    oversized = plan.BenchmarkConfig(memory_budget_bytes=1024**2)
    tiny_budget_payload = results.build_dry_run_payload(
        config=oversized, predictions_dir=ANALYTICAL_DIR
    )
    assert tiny_budget_payload["memory_budget_ok"] is False


def test_run_directory_and_json_never_overwrite(tmp_path: Path) -> None:
    fixed_now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    first = results.create_run_directory(
        tmp_path, "label", now=fixed_now, token="abc123"
    )
    assert first.name == "20260102T030405Z_label_abc123"
    with pytest.raises(FileExistsError):
        results.create_run_directory(tmp_path, "label", now=fixed_now, token="abc123")
    second = results.create_run_directory(tmp_path, "label", now=fixed_now)
    third = results.create_run_directory(tmp_path, "label", now=fixed_now)
    assert len({first, second, third}) == 3

    json_path = tmp_path / "payload.json"
    results.write_json(json_path, {"a": 1})
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"a": 1}
    with pytest.raises(FileExistsError):
        results.write_json(json_path, {"a": 2})


def test_analytical_linkage_for_primary_and_diagnostic_rows() -> None:
    predictions = results.load_analytical_predictions(ANALYTICAL_DIR)
    assert "M1024_r1536" in predictions
    assert predictions["M1024_r1536"]["grid"] == "primary"
    assert predictions["M224_r1600"]["grid"] == "diagnostic"

    dense = results.analytical_link(predictions, "M1024_dense", "dense")
    assert dense["configuration_grid"] == "primary"
    assert dense["analytical_flops"] == 34_359_738_368
    assert dense["analytical_logical_bytes"] == 54_525_952
    assert dense["analytical_weight_bytes"] == 33_554_432
    assert dense["analytical_nominal_time_us"] == pytest.approx(274.877907, abs=1e-6)
    assert dense["analytical_limiting_resource"] == "compute"
    assert dense["analytical_flop_only_speedup"] is None

    factored = results.analytical_link(predictions, "M1024_r1536", "factored")
    assert factored["analytical_flops"] == 32_212_254_720
    assert factored["analytical_logical_bytes"] == 58_720_256
    assert factored["analytical_weight_bytes"] == 31_457_280
    assert factored["analytical_nominal_time_us"] == pytest.approx(257.698038, abs=1e-6)
    assert factored["analytical_limiting_resource"] == "compute;compute"
    assert factored["analytical_flop_only_speedup"] == pytest.approx(1.06666667)
    assert factored["analytical_nominal_roofline_speedup"] == pytest.approx(1.06666667)
    assert factored["analytical_overhead_margin_us"] == pytest.approx(17.1798692)

    first = results.analytical_link(predictions, "M1024_r1536", "first")
    assert first["analytical_flops"] == 6_442_450_944
    assert first["analytical_logical_bytes"] == 13_631_488
    assert first["analytical_weight_bytes"] == 3_145_728 * 2
    assert first["analytical_nominal_time_us"] == pytest.approx(51.5396076, abs=1e-6)
    assert first["analytical_limiting_resource"] == "compute"

    second = results.analytical_link(predictions, "M1024_r1536", "second")
    assert second["analytical_flops"] == 25_769_803_776
    assert second["analytical_logical_bytes"] == 45_088_768
    assert second["analytical_weight_bytes"] == 12_582_912 * 2
    assert second["analytical_nominal_time_us"] == pytest.approx(206.15843, abs=1e-6)

    diagnostic = results.analytical_link(predictions, "M224_r1600", "factored")
    assert diagnostic["configuration_grid"] == "diagnostic"
    assert diagnostic["analytical_nominal_roofline_speedup"] == pytest.approx(0.983315734)
    assert diagnostic["analytical_flop_only_speedup"] == pytest.approx(1.024)
    assert diagnostic["analytical_overhead_margin_us"] < 0
    diagnostic_dense = results.analytical_link(predictions, "M224_dense", "dense")
    assert diagnostic_dense["configuration_grid"] == "diagnostic"
    assert diagnostic_dense["analytical_limiting_resource"] == "memory"

    with pytest.raises(ValueError, match="dense path requires a dense analytical row"):
        results.analytical_link(predictions, "M1024_r1536", "dense")
    with pytest.raises(ValueError, match="factored path requires a factored analytical row"):
        results.analytical_link(predictions, "M1024_dense", "factored")
    with pytest.raises(KeyError, match="no analytical prediction row"):
        results.analytical_link(predictions, "M999_r1", "factored")
    with pytest.raises(ValueError, match="unknown path"):
        results.analytical_link(predictions, "M1024_r1536", "other")


def _measurements_for_schedule(
    entries: list[plan.ScheduleEntry],
    *,
    timing_method: str,
    dense_seconds_by_block: dict[int, float],
    factored_seconds_by_block: dict[int, float],
) -> list[dict[str, object]]:
    measurements: list[dict[str, object]] = []
    for entry in entries:
        if entry.path == "dense":
            seconds = dense_seconds_by_block[entry.block]
        elif entry.path == "factored":
            seconds = factored_seconds_by_block[entry.block]
        elif entry.path == "first":
            seconds = 0.25
        else:
            seconds = 0.5
        row = asdict(entry)
        row.update(
            {
                "pool_slots": " ".join(["0"] * entry.repetitions),
                "elapsed_s": seconds * entry.repetitions,
                "seconds_per_rep": seconds,
                "timing_method": timing_method,
                "device": "cpu",
                "precision": "float32",
            }
        )
        measurements.append(row)
    return measurements


def test_summaries_paired_speedups_percentiles_and_timing_method_separation() -> None:
    config = plan.BenchmarkConfig(blocks=2, groups_per_block=2, repetitions=2, pool_size=2)
    comparison = plan.pilot_comparisons()[0]  # M1_r512
    entries = list(
        plan.build_comparison_schedule(comparison, "repeated_weights", config)
    )
    assert len(entries) == 2 * 2 * 4
    predictions = results.load_analytical_predictions(ANALYTICAL_DIR)

    # Dense = 2 s (block 0), 3 s (block 1); factored = 1 s (block 0), 2 s (block 1).
    # Pair speedups are therefore 2.0, 2.0 (block 0) and 1.5, 1.5 (block 1).
    measurements = _measurements_for_schedule(
        entries,
        timing_method="cuda_event",
        dense_seconds_by_block={0: 2.0, 1: 3.0},
        factored_seconds_by_block={0: 1.0, 1: 2.0},
    )
    # Add a separate timing method with different times to verify separation.
    wall_measurements = _measurements_for_schedule(
        entries[:8],
        timing_method="cuda_synchronized_wall",
        dense_seconds_by_block={0: 4.0},
        factored_seconds_by_block={0: 2.0},
    )
    raw_rows = results.build_raw_rows(
        measurements + wall_measurements,
        predictions,
        run_id="run-test",
        pool_size=config.pool_size,
        seed=config.seed,
    )
    assert len(raw_rows) == len(entries) + 8
    assert all(set(results.RAW_FIELDS) == set(row) for row in raw_rows)
    first_raw = raw_rows[0]
    assert first_raw["run_id"] == "run-test"
    assert first_raw["pool_policy"] == "repeated_single_set"
    assert first_raw["weight_pool_sets"] == 1
    assert first_raw["configuration_grid"] == "primary"
    assert first_raw["modeled_flops"] > 0
    assert first_raw["modeled_logical_bytes"] > 0
    assert first_raw["seed"] == 0

    case_rows, comparison_rows = results.summarize_raw_rows(raw_rows, predictions)
    event_comparisons = [
        row for row in comparison_rows if row["timing_method"] == "cuda_event"
    ]
    wall_comparisons = [
        row for row in comparison_rows if row["timing_method"] == "cuda_synchronized_wall"
    ]
    assert len(event_comparisons) == 1
    assert len(wall_comparisons) == 1
    summary = event_comparisons[0]
    assert summary["comparison_id"] == "M1_r512"
    assert summary["blocks"] == 2
    assert summary["pairs"] == 4
    assert summary["median_dense_s_per_rep"] == pytest.approx(2.5)
    assert summary["median_factored_s_per_rep"] == pytest.approx(1.5)
    assert summary["median_paired_speedup"] == pytest.approx(1.75)
    assert summary["p05_paired_speedup"] == pytest.approx(1.5)
    assert summary["p95_paired_speedup"] == pytest.approx(2.0)
    assert summary["between_block_paired_speedup_range_pct"] == pytest.approx(
        100 * 0.5 / 1.75
    )
    assert summary["between_block_paired_speedup_max_deviation_pct"] == pytest.approx(
        100 * 0.25 / 1.75
    )
    assert summary["block_median_paired_speedups"] == "0:2;1:1.5"
    assert summary["analytical_flop_only_speedup"] == pytest.approx(3.2)
    assert summary["analytical_nominal_roofline_speedup"] == pytest.approx(3.19508868)
    assert summary["analytical_overhead_margin_us"] == pytest.approx(38.4443733)
    assert summary["pool_policy"] == "repeated_single_set"

    wall_summary = wall_comparisons[0]
    assert wall_summary["median_paired_speedup"] == pytest.approx(2.0)
    assert wall_summary["pairs"] == 2

    event_cases = [row for row in case_rows if row["timing_method"] == "cuda_event"]
    assert len(event_cases) == 4
    dense_case = next(row for row in event_cases if row["path"] == "dense")
    assert dense_case["case_id"] == "M1_r512__repeated_weights__dense"
    assert dense_case["analytical_configuration_id"] == "M1_dense"
    assert dense_case["observations"] == 4
    assert dense_case["blocks"] == 2
    assert dense_case["repetitions_per_group"] == 2
    assert dense_case["median_s_per_rep"] == pytest.approx(2.5)
    assert dense_case["p05_s_per_rep"] == pytest.approx(2.0)
    assert dense_case["p95_s_per_rep"] == pytest.approx(3.0)
    assert dense_case["between_block_range_pct"] == pytest.approx(40.0)
    assert dense_case["between_block_max_deviation_pct"] == pytest.approx(20.0)
    assert dense_case["block_medians_s_per_rep"] == "0:2;1:3"
    assert dense_case["modeled_flops"] == 33_554_432
    assert dense_case["effective_tflops"] == pytest.approx(33_554_432 / 2.5 / 1e12)
    assert dense_case["modeled_logical_bandwidth_gbps"] == pytest.approx(
        33_574_912 / 2.5 / 1e9
    )
    factored_case = next(row for row in event_cases if row["path"] == "factored")
    assert factored_case["analytical_configuration_id"] == "M1_r512"
    assert factored_case["median_s_per_rep"] == pytest.approx(1.5)
    assert factored_case["modeled_flops"] == 10_485_760
    second_case = next(row for row in event_cases if row["path"] == "second")
    assert second_case["median_s_per_rep"] == pytest.approx(0.5)
    assert second_case["modeled_flops"] == 8_388_608

    # Dropping a paired partner must raise instead of silently producing a summary.
    without_partner = [
        measurement
        for measurement in measurements
        if not (measurement["path"] == "factored" and measurement["block"] == 1)
    ]
    broken_rows = results.build_raw_rows(
        without_partner, predictions, run_id="run-test", pool_size=2, seed=0
    )
    with pytest.raises(ValueError, match="unpaired dense/factored"):
        results.summarize_raw_rows(broken_rows, predictions)


def test_write_run_outputs_and_refuse_overwrite(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    metadata = {"run_id": "run", "timing_method": "cpu_perf_counter_smoke"}
    case_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    paths = results.write_run_outputs(
        run_dir, metadata, raw_rows, case_rows, comparison_rows
    )
    assert paths["metadata"].read_text(encoding="utf-8").startswith("{")
    with (run_dir / "raw_observations.csv").open(newline="", encoding="utf-8") as handle:
        assert tuple(next(csv.reader(handle))) == results.RAW_FIELDS
    with (run_dir / "summary_cases.csv").open(newline="", encoding="utf-8") as handle:
        assert tuple(next(csv.reader(handle))) == results.CASE_SUMMARY_FIELDS
    with (run_dir / "summary_comparisons.csv").open(newline="", encoding="utf-8") as handle:
        assert tuple(next(csv.reader(handle))) == results.COMPARISON_SUMMARY_FIELDS
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        results.write_run_outputs(run_dir, metadata, [], [], [])


def test_core_planning_and_results_import_without_torch_or_modal() -> None:
    code = (
        "import sys; "
        "import efficient_deep_learning.synthetic_projection; "
        "import efficient_deep_learning.benchmark_results; "
        "import efficient_deep_learning.projection_benchmark; "
        "assert 'torch' not in sys.modules; "
        "assert 'modal' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def test_primary_only_prediction_loading_for_pilot_inputs(tmp_path: Path) -> None:
    primary_csv = ANALYTICAL_DIR / "primary_predictions.csv"
    (tmp_path / "primary_predictions.csv").write_bytes(primary_csv.read_bytes())
    predictions = results.load_analytical_predictions(
        tmp_path, include_diagnostic=False
    )
    assert len(predictions) == 36
    assert all(entry["grid"] == "primary" for entry in predictions.values())
    assert "M1_r1536" in predictions
    assert "M224_r1600" not in predictions
    with pytest.raises(FileNotFoundError, match="diagnostic_predictions.csv"):
        results.load_analytical_predictions(tmp_path, include_diagnostic=True)


def test_remote_source_layout_imports_without_repo_or_private_files(tmp_path: Path) -> None:
    """Simulate the clean Modal container layout: only src/ and primary CSV."""
    import shutil

    remote_root = tmp_path / "remote_root"
    shutil.copytree(
        REPO_ROOT / "src" / "efficient_deep_learning",
        remote_root / "src" / "efficient_deep_learning",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    analytical_dir = remote_root / "results" / "analytical"
    analytical_dir.mkdir(parents=True)
    shutil.copy2(
        ANALYTICAL_DIR / "primary_predictions.csv",
        analytical_dir / "primary_predictions.csv",
    )
    code = (
        "from pathlib import Path; "
        "import efficient_deep_learning as package; "
        "from efficient_deep_learning import benchmark_results as results; "
        "from efficient_deep_learning import projection_profiling as profiling; "
        f"root = Path({str(remote_root)!r}).resolve(); "
        "assert root in Path(package.__file__).resolve().parents; "
        "predictions = results.load_analytical_predictions("
        "results.default_analytical_dir(), include_diagnostic=False); "
        "assert len(predictions) == 36; "
        "link = results.analytical_link(predictions, 'M1_r1536', 'factored'); "
        "assert link['analytical_flops'] == 31457280; "
        "assert abs(link['analytical_nominal_roofline_speedup'] - 1.066415143433292) < 1e-6; "
        "assert profiling.build_profile_plan()['profile_counts']['labeled_capture_groups'] == 12; "
        "print(len(predictions))"
    )
    env = {"PYTHONPATH": str(remote_root / "src"), "PATH": "/usr/bin:/bin"}
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "36"
