"""Tests for the runnable analytical experiment and its curated outputs."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_PATH = REPO_ROOT / "experiments" / "analytical_performance_model.py"


def _load_experiment() -> ModuleType:
    spec = importlib.util.spec_from_file_location("analytical_performance_model", EXPERIMENT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def experiment() -> ModuleType:
    return _load_experiment()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_primary_grid_has_36_unique_configurations_with_explicit_baselines(
    experiment: ModuleType,
) -> None:
    rows = experiment.build_primary_rows()
    assert len(rows) == 36

    workloads = (1, 8, 128, 512, 1024, 2048)
    ranks = (512, 768, 1024, 1280, 1536)
    keys = [(row["workload_rows"], row["variant"], row["rank"]) for row in rows]
    expected = {
        (workload, "dense", "") for workload in workloads
    } | {
        (workload, "factored", rank) for workload in workloads for rank in ranks
    }
    assert len(keys) == len(set(keys)) == 36
    assert set(keys) == expected
    expected_ids = []
    for row in rows:
        if row["variant"] == "dense":
            expected_ids.append(f"M{row['workload_rows']}_dense")
        else:
            expected_ids.append(f"M{row['workload_rows']}_r{row['rank']}")
    assert [row["configuration_id"] for row in rows] == expected_ids
    assert len({row["configuration_id"] for row in rows}) == 36

    for workload in workloads:
        group = [row for row in rows if row["workload_rows"] == workload]
        assert len(group) == 6
        assert group[0]["variant"] == "dense"
        assert group[0]["rank"] == ""
        assert [row["variant"] for row in group[1:]] == ["factored"] * 5
        assert [row["rank"] for row in group[1:]] == list(ranks)
        assert all(row["rank"] != 0 and row["rank"] != "0" for row in rows)
        dense_rows = [row for row in group if row["variant"] == "dense"]
        assert len(dense_rows) == 1
        assert dense_rows[0]["product_count"] == 1
        assert dense_rows[0]["product_2_rows"] == ""
        assert all(row["product_count"] == 2 for row in group[1:])

    # Dense rows carry no factored comparison fields; factored rows carry all.
    comparison_fields = (
        "weight_reduction_fraction",
        "flop_reduction_fraction",
        "logical_traffic_reduction_fraction",
        "logical_traffic_workload_crossover_rows",
        "flop_only_speedup",
        "nominal_roofline_speedup",
        "overhead_margin_us",
    )
    for row in rows:
        if row["variant"] == "dense":
            assert all(row[field] == "" for field in comparison_fields)
        else:
            assert all(row[field] != "" for field in comparison_fields)


def test_primary_rows_match_reference_values(experiment: ModuleType) -> None:
    rows = experiment.build_primary_rows()
    by_id = {row["configuration_id"]: row for row in rows}

    dense = by_id["M1024_dense"]
    assert dense["rank"] == ""
    assert dense["weight_elements"] == 16_777_216
    assert dense["weight_bytes"] == 33_554_432
    assert dense["flops"] == 34_359_738_368
    assert dense["logical_bytes"] == 54_525_952
    assert dense["limiting_resources"] == "compute"
    assert dense["nominal_roofline_time_us"] == pytest.approx(274.877907, abs=1e-6)
    assert dense["dense_nominal_roofline_time_us"] == pytest.approx(274.877907, abs=1e-6)

    row = by_id["M1024_r1536"]
    assert row["variant"] == "factored"
    assert row["rank"] == 1536
    assert row["weight_elements"] == 15_728_640
    assert row["weight_bytes"] == 31_457_280
    assert row["flops"] == 32_212_254_720
    assert row["logical_bytes"] == 58_720_256
    assert row["aggregate_arithmetic_intensity_flops_per_byte"] == pytest.approx(
        548.571429, abs=1e-6
    )
    assert row["limiting_resources"] == "compute;compute"
    assert row["dense_weight_elements"] == 16_777_216
    assert row["dense_flops"] == 34_359_738_368
    assert row["dense_logical_bytes"] == 54_525_952
    assert row["dense_limiting_resource"] == "compute"
    assert row["dense_nominal_roofline_time_us"] == pytest.approx(274.877907, abs=1e-6)
    assert row["nominal_roofline_time_us"] == pytest.approx(257.698038, abs=1e-6)
    assert row["ridge_point_flops_per_byte"] == pytest.approx(208.333333, abs=1e-6)

    assert row["weight_reduction_elements"] == 1_048_576
    assert row["weight_reduction_fraction"] == pytest.approx(0.0625)
    assert row["flop_reduction"] == 2_147_483_648
    assert row["flop_reduction_fraction"] == pytest.approx(0.0625)
    assert row["logical_traffic_reduction_bytes"] == -4_194_304
    assert row["logical_traffic_reduction_fraction"] == pytest.approx(-1 / 13)
    assert row["intermediate_write_read_bytes"] == 6_291_456
    assert row["strict_weight_saving"] is True
    assert row["strict_flop_saving"] is True
    assert row["strict_logical_traffic_saving"] is False

    assert row["weight_break_even_rank"] == pytest.approx(1638.4)
    assert row["arithmetic_break_even_rank"] == pytest.approx(1638.4)
    assert row["logical_traffic_break_even_rank"] == pytest.approx(1365.333333, abs=1e-6)
    assert row["logical_traffic_workload_crossover_rows"] == pytest.approx(
        341.333333, abs=1e-6
    )
    assert row["flop_only_speedup"] == pytest.approx(1.06666667, abs=1e-8)
    assert row["nominal_roofline_speedup"] == pytest.approx(1.06666667, abs=1e-8)
    assert row["nominal_roofline_speedup_gt_one"] is True
    assert row["overhead_margin_us"] == pytest.approx(17.1798692, abs=1e-6)

    assert row["product_1_rows"] == 1024
    assert row["product_1_inner"] == 2048
    assert row["product_1_cols"] == 1536
    assert row["product_1_flops"] == 6_442_450_944
    assert row["product_1_logical_bytes"] == 13_631_488
    assert row["product_1_limiting_resource"] == "compute"
    assert row["product_2_rows"] == 1024
    assert row["product_2_inner"] == 1536
    assert row["product_2_cols"] == 8192
    assert row["product_2_flops"] == 25_769_803_776
    assert row["product_2_logical_bytes"] == 45_088_768
    assert row["product_2_limiting_resource"] == "compute"
    assert row["product_1_roofline_time_us"] == pytest.approx(51.5396076, abs=1e-6)
    assert row["product_2_roofline_time_us"] == pytest.approx(206.15843, abs=1e-6)


def test_product_breakdown_reconstructs_primary_totals(experiment: ModuleType) -> None:
    primary = experiment.build_primary_rows()
    products = experiment.build_product_rows()
    assert len(products) == 66  # 6 dense x 1 product + 30 factored x 2 products
    assert len({(p["configuration_id"], p["product_index"]) for p in products}) == 66

    for row in primary:
        matching = [p for p in products if p["configuration_id"] == row["configuration_id"]]
        assert len(matching) == row["product_count"]
        assert [p["product_index"] for p in matching] == list(
            range(1, int(row["product_count"]) + 1)
        )
        assert sum(p["flops"] for p in matching) == row["flops"]
        assert sum(p["logical_bytes"] for p in matching) == row["logical_bytes"]
        assert sum(p["weight_elements"] for p in matching) == row["weight_elements"]
        assert sum(p["roofline_time_us"] for p in matching) == pytest.approx(
            row["nominal_roofline_time_us"], rel=1e-8
        )
        assert ";".join(p["limiting_resource"] for p in matching) == row["limiting_resources"]
        if row["variant"] == "dense":
            assert [p["product_label"] for p in matching] == ["XW"]
            assert matching[0]["rank"] == ""
        else:
            assert [p["product_label"] for p in matching] == ["XA", "ZB"]
            assert matching[0]["inner"] == row["in_features"]
            assert matching[0]["cols"] == row["rank"]
            assert matching[1]["inner"] == row["rank"]
            assert matching[1]["cols"] == row["out_features"]


def test_overhead_sensitivity_rows_and_reversal(experiment: ModuleType) -> None:
    rows = experiment.build_overhead_rows()
    assert len(rows) == 120  # 30 factored primary configurations x 4 overheads
    overheads = (0.0, 2.0, 4.0, 10.0)
    by_key: dict[tuple[int, int, float], dict[str, object]] = {}
    for row in rows:
        assert row["overhead_basis"] == "illustrative_assumption_not_measured"
        key = (row["workload_rows"], row["rank"], float(row["per_product_overhead_us"]))
        assert key not in by_key
        by_key[key] = row

    expected_keys = {
        (workload, rank, overhead)
        for workload in (1, 8, 128, 512, 1024, 2048)
        for rank in (512, 768, 1024, 1280, 1536)
        for overhead in overheads
    }
    assert set(by_key) == expected_keys

    # At zero overhead, sensitivity speedups equal the primary nominal speedup.
    primary = {
        (row["workload_rows"], row["rank"]): row
        for row in experiment.build_primary_rows()
        if row["variant"] == "factored"
    }
    for (workload, rank), row in primary.items():
        zero = by_key[(workload, rank, 0.0)]
        assert zero["roofline_speedup"] == pytest.approx(row["nominal_roofline_speedup"], rel=1e-8)
        assert zero["dense_time_us"] == pytest.approx(row["dense_nominal_roofline_time_us"], rel=1e-8)
        assert zero["factored_time_us"] == pytest.approx(row["nominal_roofline_time_us"], rel=1e-8)

    # M=1, r=1536: nominal advantage at 0 and 2 us, reversed at 4 and 10 us.
    assert by_key[(1, 1536, 0.0)]["factored_faster"] is True
    assert by_key[(1, 1536, 2.0)]["factored_faster"] is True
    assert by_key[(1, 1536, 4.0)]["factored_faster"] is False
    assert by_key[(1, 1536, 10.0)]["factored_faster"] is False
    assert by_key[(1, 1536, 4.0)]["roofline_speedup"] == pytest.approx(
        0.9914840476, rel=1e-7
    )
    assert by_key[(1, 1536, 4.0)]["remaining_margin_us"] == pytest.approx(
        3.4850133333 - 4.0, abs=1e-6
    )

    # M=1024, r=1536 remains faster at every tested overhead.
    for overhead in overheads:
        row = by_key[(1024, 1536, overhead)]
        assert row["factored_faster"] is True
        assert row["overhead_margin_us"] == pytest.approx(17.1798692, abs=1e-6)
        assert row["remaining_margin_us"] == pytest.approx(17.1798692 - overhead, abs=1e-5)

    # M=128, r=1536 also reverses at 4 us, while r=1024 keeps its advantage.
    assert by_key[(128, 1536, 2.0)]["factored_faster"] is True
    assert by_key[(128, 1536, 4.0)]["factored_faster"] is False
    assert by_key[(1, 1024, 10.0)]["factored_faster"] is True

    # Every matrix product pays the overhead: dense once, factored twice.
    row_4 = by_key[(1024, 1536, 4.0)]
    assert row_4["dense_time_us"] == pytest.approx(274.877906944 + 4.0, abs=1e-6)
    assert row_4["factored_time_us"] == pytest.approx(257.69803776 + 8.0, abs=1e-6)
    assert row_4["roofline_speedup"] == pytest.approx(
        (274.877906944 + 4.0) / (257.69803776 + 8.0), rel=1e-8
    )


def test_diagnostic_grid_has_six_unique_configurations_separate_from_primary(
    experiment: ModuleType,
) -> None:
    rows = experiment.build_diagnostic_rows()
    assert len(rows) == 6

    keys = [(row["workload_rows"], row["variant"], row["rank"]) for row in rows]
    expected = {
        (224, "dense", ""),
        (224, "factored", 512),
        (224, "factored", 1600),
        (256, "dense", ""),
        (256, "factored", 512),
        (256, "factored", 1600),
    }
    assert len(keys) == len(set(keys)) == 6
    assert set(keys) == expected

    diagnostic_ids = {row["configuration_id"] for row in rows}
    primary_ids = {row["configuration_id"] for row in experiment.build_primary_rows()}
    assert diagnostic_ids == {
        "M224_dense",
        "M224_r512",
        "M224_r1600",
        "M256_dense",
        "M256_r512",
        "M256_r1600",
    }
    assert diagnostic_ids.isdisjoint(primary_ids)
    assert len(experiment.build_primary_rows()) == 36

    for workload in (224, 256):
        group = [row for row in rows if row["workload_rows"] == workload]
        assert len(group) == 3
        assert group[0]["variant"] == "dense"
        assert group[0]["rank"] == ""
        assert group[0]["product_count"] == 1
        assert [row["variant"] for row in group[1:]] == ["factored", "factored"]
        assert [row["rank"] for row in group[1:]] == [512, 1600]
        assert all(row["product_count"] == 2 for row in group[1:])
    assert all(row["rank"] != 0 and row["rank"] != "0" for row in rows)


def test_diagnostic_rows_match_reference_predictions_and_directions(
    experiment: ModuleType,
) -> None:
    rows = experiment.build_diagnostic_rows()
    by_id = {row["configuration_id"]: row for row in rows}

    # Dense baseline switches from nominally memory-bound to compute-bound.
    assert by_id["M224_dense"]["dense_limiting_resource"] == "memory"
    assert by_id["M256_dense"]["dense_limiting_resource"] == "compute"
    assert by_id["M224_dense"]["nominal_roofline_time_us"] == pytest.approx(
        63.56992, abs=1e-6
    )
    assert by_id["M256_dense"]["nominal_roofline_time_us"] == pytest.approx(
        68.7194767, abs=1e-6
    )
    crossing = experiment.compute_memory_workload_crossover(
        experiment.IN_FEATURES, experiment.OUT_FEATURES, experiment.HARDWARE
    )
    assert crossing is not None and 224.0 < crossing < 256.0

    # Reference zero-overhead nominal Roofline speedups.
    assert by_id["M224_r512"]["nominal_roofline_speedup"] == pytest.approx(
        2.45570, abs=1e-5
    )
    assert by_id["M256_r512"]["nominal_roofline_speedup"] == pytest.approx(
        2.53688, abs=1e-5
    )
    assert by_id["M224_r1600"]["nominal_roofline_speedup"] == pytest.approx(
        0.98332, abs=1e-5
    )
    assert by_id["M256_r1600"]["nominal_roofline_speedup"] == pytest.approx(
        1.01472, abs=1e-5
    )

    # FLOP-only speedups depend on rank, not workload.
    for workload, rank, expected in (
        (224, 512, 3.2),
        (256, 512, 3.2),
        (224, 1600, 1.024),
        (256, 1600, 1.024),
    ):
        row = by_id[f"M{workload}_r{rank}"]
        assert row["flop_only_speedup"] == pytest.approx(expected, rel=1e-12)

    # Opposite predicted directions at M=224 versus M=256 for rank 1600.
    r224 = by_id["M224_r1600"]
    r256 = by_id["M256_r1600"]
    assert r224["nominal_roofline_speedup"] < 1.0
    assert r224["nominal_roofline_speedup_gt_one"] is False
    assert r224["flop_only_speedup"] > 1.0  # FLOP-only disagrees in sign
    assert r256["nominal_roofline_speedup"] > 1.0
    assert r256["nominal_roofline_speedup_gt_one"] is True
    assert r256["flop_only_speedup"] > r256["nominal_roofline_speedup"] > 1.0
    assert r224["nominal_roofline_speedup"] < r256["nominal_roofline_speedup"]
    assert r224["limiting_resources"] == "memory;memory"
    assert r256["limiting_resources"] == "memory;compute"
    assert r224["overhead_margin_us"] == pytest.approx(-1.0786, abs=1e-4)
    assert r256["overhead_margin_us"] == pytest.approx(0.9968, abs=1e-4)
    assert r224["overhead_margin_us"] < 0 < r256["overhead_margin_us"]

    # Rank 1600 increases logical traffic at both workloads; rank 512 reduces it.
    assert r224["logical_traffic_reduction_fraction"] < 0
    assert r256["logical_traffic_reduction_fraction"] < 0
    assert by_id["M224_r512"]["logical_traffic_reduction_fraction"] > 0
    assert by_id["M256_r512"]["logical_traffic_reduction_fraction"] > 0
    assert by_id["M224_r512"]["limiting_resources"] == "memory;memory"
    assert by_id["M256_r512"]["limiting_resources"] == "memory;memory"


def test_experiment_outputs_are_complete_and_deterministic(
    experiment: ModuleType, tmp_path: Path
) -> None:
    from PIL import Image

    output_dir = tmp_path / "analytical"
    png_dir = tmp_path / "png"
    outputs = experiment.run_experiment(output_dir, png_dir=png_dir)
    svg_stems = (
        "arithmetic_intensity_vs_workload",
        "break_even_rank_vs_workload",
        "predicted_speedup",
        "roofline_diagram",
    )
    expected_names = {
        "primary_predictions",
        "product_breakdown",
        "overhead_sensitivity",
        "diagnostic_predictions",
        *svg_stems,
        *(f"{stem}_png" for stem in svg_stems),
    }
    assert set(outputs) == expected_names
    assert all(path.exists() and path.stat().st_size > 0 for path in outputs.values())

    primary = _read_csv(outputs["primary_predictions"])
    products = _read_csv(outputs["product_breakdown"])
    overhead = _read_csv(outputs["overhead_sensitivity"])
    diagnostic = _read_csv(outputs["diagnostic_predictions"])
    assert len(primary) == 36
    assert len(products) == 66
    assert len(overhead) == 120
    assert len(diagnostic) == 6
    assert list(diagnostic[0].keys()) == list(primary[0].keys())

    # Curated directory contains CSV and canonical SVG only; PNGs live elsewhere.
    figure_dir = output_dir / "figures"
    assert sorted(path.name for path in figure_dir.iterdir()) == [
        f"{stem}.svg" for stem in sorted(svg_stems)
    ]
    assert sorted(path.name for path in output_dir.glob("*.csv")) == [
        "diagnostic_predictions.csv",
        "overhead_sensitivity.csv",
        "primary_predictions.csv",
        "product_breakdown.csv",
    ]
    assert sorted(path.name for path in png_dir.iterdir()) == [
        f"{stem}.png" for stem in sorted(svg_stems)
    ]

    for stem in svg_stems:
        svg_text = (figure_dir / f"{stem}.svg").read_text(encoding="utf-8")
        assert "<svg" in svg_text and "</svg>" in svg_text
        assert "A10" in svg_text or "Break-even" in svg_text or "Workload" in svg_text
        png_path = png_dir / f"{stem}.png"
        assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(png_path) as image:
            assert image.width >= 1500 and image.height >= 900
            dpi = image.info.get("dpi")
            assert dpi is not None
            assert dpi[0] == pytest.approx(250.0, abs=0.1)
            assert dpi[1] == pytest.approx(250.0, abs=0.1)
            pixel = image.convert("RGBA").getpixel((0, 0))
            assert pixel == (255, 255, 255, 255)

    speedup_svg = (figure_dir / "predicted_speedup.svg").read_text(encoding="utf-8")
    assert "dense ridge crossing" in speedup_svg
    break_even_svg = (figure_dir / "break_even_rank_vs_workload.svg").read_text(encoding="utf-8")
    for rank in (512, 768, 1024, 1280, 1536):
        assert f"r = {rank}" in break_even_svg

    # Rerunning into the same directories reproduces byte-identical outputs.
    def snapshot() -> dict[Path, bytes]:
        return {
            path.relative_to(tmp_path): path.read_bytes()
            for base in (output_dir, png_dir)
            for path in base.rglob("*")
            if path.is_file()
        }

    first_snapshot = snapshot()
    experiment.run_experiment(output_dir, png_dir=png_dir)
    assert snapshot() == first_snapshot


def test_curated_outputs_are_present_and_match_csv_builders(
    experiment: ModuleType, tmp_path: Path
) -> None:
    curated = REPO_ROOT / "results" / "analytical"
    if not curated.exists():
        pytest.skip("curated results directory has not been generated")
    primary = _read_csv(curated / "primary_predictions.csv")
    assert len(primary) == 36
    assert {row["workload_rows"] for row in primary} == {"1", "8", "128", "512", "1024", "2048"}
    assert len(_read_csv(curated / "product_breakdown.csv")) == 66
    assert len(_read_csv(curated / "overhead_sensitivity.csv")) == 120
    diagnostic = _read_csv(curated / "diagnostic_predictions.csv")
    assert len(diagnostic) == 6
    assert {row["workload_rows"] for row in diagnostic} == {"224", "256"}
    assert list(diagnostic[0].keys()) == list(primary[0].keys())
    figure_files = sorted((curated / "figures").glob("*.svg"))
    assert [path.name for path in figure_files] == [
        "arithmetic_intensity_vs_workload.svg",
        "break_even_rank_vs_workload.svg",
        "predicted_speedup.svg",
        "roofline_diagram.svg",
    ]
    assert all(path.stat().st_size > 5_000 for path in figure_files)
    assert list(curated.glob("*.png")) == []

    generated = {
        "primary_predictions.csv": (experiment.build_primary_rows(), experiment.PRIMARY_FIELDS),
        "product_breakdown.csv": (experiment.build_product_rows(), experiment.PRODUCT_BREAKDOWN_FIELDS),
        "overhead_sensitivity.csv": (experiment.build_overhead_rows(), experiment.OVERHEAD_FIELDS),
        "diagnostic_predictions.csv": (experiment.build_diagnostic_rows(), experiment.PRIMARY_FIELDS),
    }
    for name, (rows, fields) in generated.items():
        path = tmp_path / name
        experiment._write_csv(path, rows, fields)
        assert path.read_bytes() == (curated / name).read_bytes(), (
            f"{name} is stale; rerun experiments/analytical_performance_model.py"
        )
