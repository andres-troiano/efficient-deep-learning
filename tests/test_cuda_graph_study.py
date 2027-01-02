"""Offline tests for the self-contained public CUDA Graph companion study."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from efficient_deep_learning import cuda_graph_study as cgs

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_ROOT = REPO_ROOT / "results" / "cuda_graph_study"
PUBLIC_DATA = PUBLIC_ROOT / "data"
PUBLIC_TABLES = PUBLIC_ROOT / "tables"
PUBLIC_FIGURES = PUBLIC_ROOT / "figures"
PUBLIC_SCRIPT = REPO_ROOT / "experiments" / "cuda_graph_study.py"
PUBLIC_MODULE = REPO_ROOT / "src" / "efficient_deep_learning" / "cuda_graph_study.py"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_public_inputs_allowlisted_coverage_and_hygiene() -> None:
    files = sorted(path.name for path in PUBLIC_DATA.iterdir() if path.is_file())
    assert files == sorted(cgs.PUBLIC_DATA_FILES)
    assert len(files) == 13
    eager = _rows(PUBLIC_DATA / "eager_request_rows.csv")
    decode = _rows(PUBLIC_DATA / "decode_segment_rows.csv")
    full = _rows(PUBLIC_DATA / "full_request_rows.csv")
    workload = _rows(PUBLIC_DATA / "workload_map_rows.csv")
    assert len(eager) == 100
    assert len(decode) == 200
    assert len(full) == 300
    assert len(workload) == 500
    assert {r["batch_size"] for r in eager} == {"1", "8"}
    assert {r["condition_id"] for r in eager} == {"dense", "activation_aware_svd_r1024"}
    assert {r["cell_id"] for r in full} == set(cgs.FULL_REQUEST_CELL_IDS)
    assert len({(r["condition_id"], r["batch_size"], r["block_index"], r["request_set_id"]) for r in eager}) == 100
    assert len({(r["cell_id"], r["block_index"], r["history_id"]) for r in decode}) == 200
    assert len({(r["cell_id"], r["block_index"], r["prompt_id"]) for r in full}) == 300
    assert len({(r["workload_id"], r["cell_id"], r["block_index"], r["prompt_id"]) for r in workload}) == 500
    for wid in cgs.WORKLOAD_IDS:
        assert sum(1 for r in workload if r["workload_id"] == wid) == 100
    assert {r["attn_implementation"] for r in eager} == {"eager"}
    assert {r["cache_type"] for r in eager} == {"DynamicCache"}
    assert {r["final_cache_length"] for r in eager} == {"191"}
    assert {r["final_cache_length"] for r in full} == {"191"}
    assert {r["prefix_cache_length"] for r in decode} == {"159"}
    assert {r["slice_length"] for r in decode} == {"8"}
    assert {r["final_cache_length"] for r in decode} == {"167"}
    # No raw article/prompt IDs, token IDs, text, logits, KV or weights columns.
    forbidden_columns = {
        "input_ids",
        "attention_mask",
        "token_ids",
        "text",
        "logits",
        "hidden_states",
        "weights",
        "decoded_text",
        "article_id",
        "prompt_ids",
        "prompt_article_ids",
        "history_sha256",
        "run_dir",
        "run_id",
    }
    for path in PUBLIC_DATA.glob("*.csv"):
        headers = set(_rows(path)[0].keys())
        assert not (headers & forbidden_columns), f"forbidden columns in {path.name}"
    trace = json.loads((PUBLIC_DATA / "decode_trace_summary.json").read_text(encoding="utf-8"))
    assert len(trace["traces"]) == 6
    assert {row["trace_key"] for row in trace["traces"]} == {
        "dense_plain_eager",
        "dense_module_range_eager",
        "dense_plain_replay",
        "aa1024_plain_eager",
        "aa1024_module_range_eager",
        "aa1024_plain_replay",
    }
    assert all(row["kernel_name_multiset_equal"] for row in trace["kernel_comparisons"])
    assert all(row["kernel_name_multiset_mismatch_count"] == 0 for row in trace["kernel_comparisons"])
    assert [row["eager_kernel_events"] for row in trace["kernel_comparisons"]] == [4080, 4208]
    assert [row["replay_kernel_events"] for row in trace["kernel_comparisons"]] == [4080, 4208]
    assert [row["eager_graph_launch_event_count"] for row in trace["kernel_comparisons"]] == [0, 0]
    assert [row["replay_graph_launch_event_count"] for row in trace["kernel_comparisons"]] == [1, 1]
    quality = json.loads((PUBLIC_DATA / "quality_context.json").read_text(encoding="utf-8"))
    assert float(quality["conditions"]["activation_aware_svd_r1024"]["test_percent_ppl_change_vs_dense"]) == pytest.approx(44.68944171630293, rel=1e-12)
    assert float(quality["conditions"]["activation_aware_svd_r1536_layers0_7"]["test_percent_ppl_change_vs_dense"]) == pytest.approx(2.467239243451978, rel=1e-12)
    assert float(quality["conditions"]["activation_aware_svd_r1536_layers0_7"]["static_bf16_savings_mib"]) == 16.0
    predictions = json.loads((PUBLIC_DATA / "predeclared_predictions.json").read_text(encoding="utf-8"))
    assert predictions["decode_intervention"]["recorded_before_timing"] is True
    assert "Predict R < 1" in predictions["decode_intervention"]["prediction"]
    assert predictions["full_request"]["recorded_before_timing"] is True
    assert predictions["workload_map"]["recorded_before_timing"] is True
    assert "A_recurrence" in predictions["workload_map"]["predictions"]
    # M3A.1 trace fields are explicitly excluded from this public input set.
    assert not any("gap" in name.lower() for name in files)
    assert "uncorrected trace-gap" in (PUBLIC_DATA / "eager_request_setup.json").read_text(encoding="utf-8").lower()


def test_public_analysis_matches_saved_references_and_headline_claims() -> None:
    analysis = cgs.analyze_public_study(PUBLIC_DATA)
    verification = analysis["verification"]
    assert verification["all_checks_passed"] is True
    assert verification["reference_checks_passed"] is True
    checks = verification["checks"]
    assert checks["eager_request_coverage"]["passed"] is True
    assert checks["eager_request_vs_saved"]["comparisons"] == 240
    assert checks["decode_segment_vs_saved"]["comparisons"] == 305
    assert checks["full_request_vs_saved"]["comparisons"] == 657
    assert checks["workload_map_vs_saved"]["comparisons"] == 3227
    for key in (
        "eager_request_vs_saved",
        "decode_segment_vs_saved",
        "full_request_vs_saved",
        "workload_map_vs_saved",
    ):
        assert checks[key]["passed"] is True
        assert checks[key]["max_abs_diff"] == 0.0
    assert checks["decode_trace_checks"]["kernel_name_multisets_equal_all"] is True
    assert checks["decode_trace_checks"]["kernel_mismatch_count_total"] == 0
    assert checks["decode_trace_checks"]["eager_graph_launch_events_total"] == 0
    assert checks["decode_trace_checks"]["replay_graph_launch_events_total"] == 2
    assert checks["boundary_validation"]["passed"] is True
    assert checks["boundary_validation"]["max_abs_reconciliation_identity_gap_ms"] == 0.0
    assert checks["boundary_validation"]["max_abs_stored_minus_recomputed_phase_residual_ms"] < 1e-6
    assert checks["practical_partial_comparison"]["passed"] is True
    assert checks["practical_partial_comparison"]["replay_speedup"] == pytest.approx(1.0013143989566406, rel=1e-9)
    assert checks["practical_partial_comparison"]["replay_speedup_ci95"][1] < 1.05
    assert checks["practical_partial_comparison"]["static_bf16_savings_mib"] == 16.0

    # Eager regression reproduced.
    eager = {(r["condition_id"], int(r["batch_size"]), r["metric"]): r for r in analysis["eager"]["effects"]}
    assert eager[("activation_aware_svd_r1024", 1, "wall_request_seconds")]["ratio_of_sums_speedup"] == pytest.approx(0.9373935765146956, rel=1e-9)
    assert eager[("activation_aware_svd_r1024", 8, "ttft_event_seconds")]["ratio_of_sums_speedup"] == pytest.approx(1.0838591660452226, rel=1e-9)

    # Decode intervention clean interaction.
    decode_wall = analysis["decode"]["analysis"]["by_metric"]["wall_seconds"]
    assert decode_wall["bootstrap_joint"]["derived"]["R"]["point_ratio_of_sums"] == pytest.approx(0.8584748571166786, rel=1e-9)
    assert decode_wall["absolute"]["dense_eager"]["mean_seconds"] == pytest.approx(0.09067783292, rel=1e-9)
    assert decode_wall["absolute"]["aa1024_replay"]["mean_seconds"] == pytest.approx(0.03723756992, rel=1e-9)
    family = {(r["representation"], r["family"]): r for r in analysis["decode"]["trace_family_rows"]}
    assert family[("dense", "mlp_expansion_linear")]["duration_ms"] == pytest.approx(9.550732000000034, rel=1e-9)
    assert family[("aa1024", "mlp_expansion_linear")]["duration_ms"] == pytest.approx(6.343732999999968, rel=1e-9)
    assert family[("dense", "mlp_expansion_linear")]["duration_ms"] > family[("aa1024", "mlp_expansion_linear")]["duration_ms"]
    pert = {r["cell_id"]: r for r in analysis["decode"]["trace_input"]["perturbation_rows"]}
    assert pert["dense_eager"]["profiled_over_unprofiled_wall_ratio"] == pytest.approx(1.6259828438783526, rel=1e-9)
    assert pert["aa1024_eager"]["profiled_over_unprofiled_wall_ratio"] == pytest.approx(1.313227178996261, rel=1e-9)
    assert pert["aa1024_replay"]["profiled_over_unprofiled_wall_ratio"] == pytest.approx(1.0389404361140984, rel=1e-9)

    # Primary six-cell matched-runtime comparison and separate anchor.
    wall = analysis["full_request"]["analysis"]["metrics"]["wall_request_seconds"]
    derived = wall["derived"]
    assert derived["dense_eager_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(2.079075, rel=1e-4)
    assert derived["aa1024_eager_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(2.418462552, rel=1e-4)
    assert derived["aa1024_replay_dense_speedup"]["point_ratio_of_sums"] == pytest.approx(1.086413614, rel=1e-4)
    assert derived["aa1024_eager_dense_ratio"]["point_ratio_of_sums"] == pytest.approx(1.070713154, rel=1e-4)
    assert derived["R_aa1024_full"]["point_ratio_of_sums"] == pytest.approx(0.8596744344, rel=1e-4)
    assert analysis["full_request"]["analysis"]["metrics"]["decode_total_seconds"]["derived"]["R_aa1024_decode"]["point_ratio_of_sums"] == pytest.approx(0.8541740318, rel=1e-4)
    anchor = analysis["workload_map"]["analysis"]["workloads"]["A"]["metrics"]["wall_request_seconds"]["derived"]
    assert anchor["dense_eager_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(2.0836038912, rel=1e-4)
    assert anchor["aa1024_replay_dense_speedup"]["point_ratio_of_sums"] == pytest.approx(1.089046, rel=1e-3)
    assert anchor["R_aa1024_full"]["point_ratio_of_sums"] == pytest.approx(0.8578866263, rel=1e-4)
    # Runs are separate, not pooled.
    assert derived["dense_eager_replay_speedup"]["point_ratio_of_sums"] != anchor["dense_eager_replay_speedup"]["point_ratio_of_sums"]

    # Workload map findings and spread flags.
    workloads = analysis["workload_map"]["analysis"]["workloads"]
    c_wall = workloads["C"]["metrics"]["wall_request_seconds"]["derived"]
    assert c_wall["aa1024_eager_dense_ratio"]["point_ratio_of_sums"] == pytest.approx(0.95756, rel=1e-3)
    assert c_wall["dense_eager_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(1.0292268, rel=1e-4)
    b_abs = workloads["B"]["metrics"]["wall_request_seconds"]["absolute"]
    b_advantage_ms = (
        b_abs["dense_replay"]["mean_seconds"] - b_abs["aa1024_replay"]["mean_seconds"]
    ) * 1000.0
    assert b_advantage_ms == pytest.approx(0.24930384, rel=1e-2)
    assert b_advantage_ms < 0.5
    e_spread = workloads["E"]["metrics"]["wall_request_seconds"]["spread_above_5pct"]
    assert e_spread["R_aa1024_full"] is True
    assert e_spread["aa1024_eager_replay_speedup"] is True
    assert workloads["E"]["metrics"]["wall_request_seconds"][
        "cell_block_spread_pct_of_median"
    ]["aa1024_eager"] > 5.0
    assert workloads["C"]["metrics"]["wall_request_seconds"]["absolute"]["dense_eager"][
        "first_token_fraction_of_wall_mean"
    ] > 0.6
    assert workloads["B"]["metrics"]["wall_request_seconds"]["absolute"]["dense_eager"][
        "first_token_fraction_of_wall_mean"
    ] < 0.3

    # Warm compute estimates and boundary checks.
    warm = analysis["warm_cost_rows"]
    assert len(warm) == 26
    for row in warm:
        assert row["output_tokens_total"] == row["requests"] * row["output_tokens_per_request"]
        expected = (
            row["wall_sum_seconds"]
            / 3600.0
            * cgs.COMBINED_USD_PER_HOUR
            / (row["output_tokens_total"] / 1_000_000.0)
        )
        assert row["combined_usd_per_million_output_tokens"] == pytest.approx(expected, rel=1e-12)
        assert row["gpu_only_usd_per_million_output_tokens"] < row[
            "combined_usd_per_million_output_tokens"
        ]
    e_row = next(r for r in warm if r["scope"] == "workload_map" and r["workload_id"] == "E" and r["cell_id"] == "aa1024_replay")
    assert e_row["output_tokens_per_request"] == 512
    assert e_row["requests"] == 25
    c_row = next(r for r in warm if r["scope"] == "workload_map" and r["workload_id"] == "C" and r["cell_id"] == "dense_eager")
    assert c_row["output_tokens_per_request"] == 4

    # Deterministic recomputation.
    second = cgs.analyze_public_study(PUBLIC_DATA)
    assert second["verification"] == analysis["verification"]
    assert second["warm_cost_rows"] == analysis["warm_cost_rows"]


def test_public_build_cli_isolated_temp_tree_stable_outputs_and_mismatch(tmp_path: Path) -> None:
    data_copy = tmp_path / "data"
    shutil.copytree(PUBLIC_DATA, data_copy)
    results_one = tmp_path / "results_one"
    png_one = tmp_path / "png_one"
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
            str(results_one),
            "--png-dir",
            str(png_one),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert len(list((results_one / "tables").iterdir())) == 21
    assert len(list((results_one / "figures").iterdir())) == 3
    assert len(list(png_one.glob("*.png"))) == 3
    for name in ("matched_runtime_ranking.svg", "mechanism.svg", "workload_map.svg"):
        assert (results_one / "figures" / name).is_file()
    for name in (
        "matched_runtime_ranking.svg",
        "mechanism.svg",
        "workload_map.svg",
    ):
        assert (results_one / "figures" / name).read_bytes() == (PUBLIC_FIGURES / name).read_bytes()
    for path in (PUBLIC_TABLES).iterdir():
        assert (results_one / "tables" / path.name).read_bytes() == path.read_bytes()
    assert (results_one / "verification.json").read_bytes() == (PUBLIC_ROOT / "verification.json").read_bytes()
    verification = json.loads((results_one / "verification.json").read_text(encoding="utf-8"))
    assert verification["all_checks_passed"] is True
    assert verification["reference_checks_passed"] is True
    assert "public_input_sha256" in verification
    assert sorted(verification["public_input_sha256"].keys()) == sorted(cgs.PUBLIC_DATA_FILES)
    assert all(len(digest) == 64 for digest in verification["public_input_sha256"].values())

    verify = cgs.verify_public_study(data_copy, results_one)
    assert verify["verified"] is True
    assert verify["tables_checked"] == 21
    assert verify["tables_matching_recomputed"] == 21
    assert verify["verification_json_matches_recomputed"] is True
    assert verify["figures_present"] is True

    # Stable outputs: a second fresh build is byte-identical for public outputs.
    results_two = tmp_path / "results_two"
    completed_two = subprocess.run(
        [
            sys.executable,
            str(PUBLIC_SCRIPT),
            "build",
            "--data-dir",
            str(data_copy),
            "--results-dir",
            str(results_two),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed_two.returncode == 0, completed_two.stderr
    for sub in ("tables", "figures"):
        names_one = sorted(path.name for path in (results_one / sub).iterdir())
        names_two = sorted(path.name for path in (results_two / sub).iterdir())
        assert names_one == names_two
        for name in names_one:
            assert (results_one / sub / name).read_bytes() == (results_two / sub / name).read_bytes()
    assert (results_one / "verification.json").read_bytes() == (
        results_two / "verification.json"
    ).read_bytes()

    # Corrupting a generated table value is detected by verify.
    target = results_one / "tables" / "quality_context.csv"
    text = target.read_text(encoding="utf-8")
    corrupted = text.replace("44.68944171630293", "99.0", 1)
    assert corrupted != text
    target.write_text(corrupted, encoding="utf-8")
    bad = cgs.verify_public_study(data_copy, results_one)
    assert bad["verified"] is False
    assert bad["tables_matching_recomputed"] < bad["tables_checked"]


def test_public_build_does_not_call_private_extractor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("public build must not call private extraction")

    monkeypatch.setattr(cgs, "extract_public_inputs", fail)
    result = cgs.write_public_outputs(
        PUBLIC_DATA,
        tmp_path / "results",
        png_dir=None,
    )
    assert result["tables_written"] == 21
    assert result["figures_written"] == 3
    assert result["all_checks_passed"] is True
    assert result["reference_checks_passed"] is True


def test_derive_content_verification_rejects_unverified_run(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "verification.json").write_text(
        json.dumps({"verified": False, "run_status": "completed", "rows_verified": 100}),
        encoding="utf-8",
    )
    (run / "metadata.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="verification is not true"):
        cgs._verify_saved_run(run, scope="eager_request", expected_rows=100)


def test_public_links_hygiene_and_table_units() -> None:
    readme = (PUBLIC_ROOT / "README.md").read_text(encoding="utf-8")
    methods = (PUBLIC_ROOT / "methods.md").read_text(encoding="utf-8")
    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "results/cuda_graph_study/README.md" in root_readme
    assert "experiments/cuda_graph_study.py build" in root_readme
    assert "Companion CUDA Graph study" in root_readme
    assert "methods.md" in readme
    for figure in (
        "figures/matched_runtime_ranking.svg",
        "figures/mechanism.svg",
        "figures/workload_map.svg",
    ):
        assert figure in readme
        assert (PUBLIC_ROOT / figure).is_file()
    for table in (
        "tables/primary_request_summary.csv",
        "tables/primary_request_effects.csv",
        "tables/anchor_request_summary.csv",
        "tables/eager_request_effects.csv",
        "tables/decode_segment_summary.csv",
        "tables/decode_trace_kernel_comparisons.csv",
        "tables/workload_latency_summary.csv",
        "tables/workload_effects.csv",
        "tables/workload_additive_breakdown.csv",
        "tables/capture_setup_summary.csv",
        "tables/warm_compute_costs.csv",
        "tables/boundary_validation.csv",
        "tables/quality_context.csv",
        "tables/predeclared_predictions.csv",
    ):
        assert table in readme or table in methods
        assert (PUBLIC_ROOT / table).is_file()
    for source in (
        PUBLIC_ROOT / "README.md",
        PUBLIC_ROOT / "methods.md",
        PUBLIC_SCRIPT,
        PUBLIC_MODULE,
        REPO_ROOT / "README.md",
    ):
        text = source.read_text(encoding="utf-8")
        if source == REPO_ROOT / "README.md":
            start = text.index("## Companion CUDA Graph study")
            end = text.index("## Project contents", start)
            text = text[start:end]
        for match in re.findall(r"\]\(([^)]+)\)", text):
            if match.startswith(("http://", "https://", "#")):
                continue
            target = (source.parent / match).resolve()
            assert target.exists(), f"missing link {match!r} in {source}"
    forbidden = [
        "/Users/",
        "andrestroiano",
        "internal/",
        "artifacts/",
        "202701",
        "ap-",
        "modal_",
        "M3A",
        "M2.",
        "M2 ",
        "M1 ",
        "wikitext2:",
        "history_sha256",
        "run_id",
        "remote_run",
        "client_elapsed",
        "function_duration",
        "billing",
    ]
    check_paths = (
        [
            PUBLIC_ROOT / "README.md",
            PUBLIC_ROOT / "methods.md",
            PUBLIC_SCRIPT,
            PUBLIC_MODULE,
            PUBLIC_ROOT / "verification.json",
        ]
        + list(PUBLIC_DATA.glob("*"))
        + list(PUBLIC_TABLES.glob("*"))
        + list(PUBLIC_FIGURES.glob("*"))
    )
    for path in check_paths:
        if path.is_file() and path.suffix in {".csv", ".json", ".md", ".py", ".svg"}:
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in text, f"forbidden token {token!r} in {path}"
    boundary = _rows(PUBLIC_TABLES / "boundary_validation.csv")
    assert len(boundary) == 14
    assert {r["units"] for r in boundary} == {"ms"}
    for field in boundary[0]:
        if field.startswith(("dense_", "aa_", "max_abs_")) and field != "aa_minus_dense":
            assert field.endswith("_ms") or field.endswith("_per_arm")
    warm = _rows(PUBLIC_TABLES / "warm_compute_costs.csv")
    assert len(warm) == 26
    assert {r["scope"] for r in warm} == {"full_request", "workload_map"}
    assert {
        round(float(r["combined_rate_usd_per_hour"]), 4) for r in warm
    } == {1.2126}
    assert {round(float(r["gpu_only_rate_usd_per_hour"]), 4) for r in warm} == {0.99}
    effects = _rows(PUBLIC_TABLES / "primary_request_effects.csv")
    assert any(r["effect"] == "R_aa1024_full" and r["unit"] == "ratio" for r in effects)
    assert any(r["effect"] == "aa1024_eager_dense_pct_latency_change" and r["unit"] == "percent" for r in effects)
    additive = _rows(PUBLIC_TABLES / "workload_additive_breakdown.csv")
    assert len(additive) == 70
    assert all(r["unit"] == "ms" for r in additive)
    blocks = _rows(PUBLIC_TABLES / "block_estimates.csv")
    assert len(blocks) > 700
    assert {r["scope"] for r in blocks} == {
        "eager_request",
        "decode_intervention",
        "full_request",
        "workload_map",
    }
