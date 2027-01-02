"""Offline tests for the self-contained public low-rank study."""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from efficient_deep_learning import low_rank_study as lrs

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_ROOT = REPO_ROOT / "results" / "low_rank_study"
PUBLIC_DATA = PUBLIC_ROOT / "data"
PUBLIC_TABLES = PUBLIC_ROOT / "tables"
PUBLIC_FIGURES = PUBLIC_ROOT / "figures"
PUBLIC_SCRIPT = REPO_ROOT / "experiments" / "low_rank_study.py"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_public_inputs_allowlisted_coverage_and_hygiene() -> None:
    files = sorted(path.name for path in PUBLIC_DATA.iterdir() if path.is_file())
    assert files == sorted(lrs.PUBLIC_DATA_FILES)
    assert len(files) == 34
    heldout = _rows(PUBLIC_DATA / "heldout_test_per_article.csv")
    assert len(heldout) == 372
    by_cond: dict[str, list[dict[str, str]]] = {}
    for row in heldout:
        by_cond.setdefault(row["condition_id"], []).append(row)
    assert list(by_cond) == lrs.CONDITION_ORDER
    for cid in lrs.CONDITION_ORDER:
        assert len(by_cond[cid]) == 62
        assert sum(int(r["target_count"]) for r in by_cond[cid]) == 287215
        assert [int(r["article_index"]) for r in by_cond[cid]] == list(range(62))
        assert [r["article_id"] for r in by_cond[cid]] == [r["article_id"] for r in by_cond["dense"]]

    validation = _rows(PUBLIC_DATA / "validation_per_article.csv")
    assert len(validation) == 936
    val_by_cond: dict[str, list[dict[str, str]]] = {}
    for row in validation:
        val_by_cond.setdefault(row["condition_id"], []).append(row)
    assert len(val_by_cond) == 18
    for cid, rows in val_by_cond.items():
        assert len(rows) == 52
        assert sum(int(r["target_count"]) for r in rows) == 185722

    requests = _rows(PUBLIC_DATA / "generation_requests.csv")
    assert len(requests) == 300
    keys = {(r["condition_id"], r["batch_size"], r["block_index"], r["request_set_id"]) for r in requests}
    assert len(keys) == 300
    counts: dict[tuple[str, str], int] = {}
    for r in requests:
        counts[(r["condition_id"], r["batch_size"])] = counts.get((r["condition_id"], r["batch_size"]), 0) + 1
    assert set(counts.values()) == {25}
    assert set(counts) == {(cid, b) for cid in lrs.CONDITION_ORDER for b in ("1", "8")}
    assert {r["attn_implementation"] for r in requests} == {"eager"}
    assert {r["cache_type"] for r in requests} == {"DynamicCache"}
    assert {r["final_cache_length"] for r in requests} == {"191"}

    assert len(_rows(PUBLIC_DATA / "generation_local_replay.csv")) == 3200
    assert len(_rows(PUBLIC_DATA / "generation_block_replay.csv")) == 800
    assert len(_rows(PUBLIC_DATA / "generation_text_path.csv")) == 30
    assert len(_rows(PUBLIC_DATA / "generation_warmup_requests.csv")) == 24
    assert len(_rows(PUBLIC_DATA / "generation_profile_runs.csv")) == 12
    assert len(_rows(PUBLIC_DATA / "generation_memory_probe.csv")) == 12
    assert len(_rows(PUBLIC_DATA / "generation_fp32_controls.csv")) == 6

    # Public data columns do not contain raw prompts, token IDs, weights, logits or hidden states.
    forbidden_columns = {"input_ids", "attention_mask", "token_ids", "text", "logits", "hidden_states", "weights", "decoded_text"}
    for path in PUBLIC_DATA.glob("*.csv"):
        headers = set(_rows(path)[0].keys()) if _rows(path) else set()
        assert not (headers & forbidden_columns), f"forbidden columns in {path.name}"


def test_public_analysis_matches_saved_references_and_headline_claims() -> None:
    analysis = lrs.analyze_public_study(PUBLIC_DATA)
    verification = analysis["verification"]
    assert verification["all_checks_passed"] is True
    assert verification["reference_checks_passed"] is True
    checks = verification["checks"]
    assert checks["heldout_coverage"]["articles_per_condition"] == 62
    assert checks["heldout_coverage"]["rows"] == 372
    assert checks["heldout_coverage"]["targets_per_condition"] == {
        cid: 287215 for cid in lrs.CONDITION_ORDER
    }
    assert checks["generation_request_coverage"]["rows"] == 300
    assert checks["generation_request_coverage"]["blocks"] == 5
    assert checks["generation_request_coverage"]["matched_requests_per_condition_per_batch"] == 25
    assert checks["generation_request_coverage"]["distinct_condition_order_permutations"] == 5
    assert checks["practical_target_decision"]["conditions_meeting_all_three_batch1"] == []
    assert checks["practical_target_decision"]["conditions_meeting_all_three_batch8"] == []
    assert checks["practical_target_decision"]["compressed_conditions_meeting_test_quality_target"] == [
        "activation_aware_svd_r1536_layers0_7"
    ]
    assert checks["diagnostics_summary"]["screen_exceedances_total"] == 9
    assert checks["diagnostics_summary"]["greedy_mismatches_total"] == 15
    assert checks["diagnostics_summary"]["large_margin_greedy_changes_total"] == 0
    assert checks["local_diagnostic"]["aa1024_lower_local_error_layers"] == 5
    assert checks["local_diagnostic"]["t1536_lower_local_error_layers"] == 11
    assert checks["profiling_vs_saved"]["passed"] is True
    assert checks["memory_probe_vs_saved"]["passed"] is True
    # H3 contrasts: both intervals entirely below zero.
    contrasts = {int(row["rank"]): row for row in analysis["h3_rows"]}
    assert set(contrasts) == {1024, 1536}
    for rank in (1024, 1536):
        assert contrasts[rank]["point_nll_delta_activation_minus_truncated"] < 0
        assert contrasts[rank]["ci95_high"] < 0
    assert contrasts[1024]["negative_favors_activation_aware"] is True
    # All compressed wall speedups below one at both batches; dense reference exactly one.
    for row in analysis["request_summary_rows"]:
        wall = row["wall_request_ratio_of_sums_speedup"]
        if row["condition_id"] == "dense":
            assert wall == 1.0
        else:
            assert wall < 1.0
            assert row["wall_request_ci95_high"] < 1.0
    # Compressed-only prediction errors and direction counts.
    errors = {row["timing_domain"]: row for row in analysis["compressed_error_rows"]}
    for domain in ("prefill", "decode", "wall_request", "cuda_request_crosscheck"):
        assert errors[domain]["n"] == 10
        assert errors[domain]["predicted_gain_gt1"] == 7
        assert errors[domain]["observed_gain_gt1"] in (0, 4)
        assert errors[domain]["both_not_gain"] == 3
    assert errors["wall_request"]["observed_gain_gt1"] == 0
    assert errors["prefill"]["observed_gain_gt1"] == 4
    # Deterministic recomputation.
    second = lrs.analyze_public_study(PUBLIC_DATA)
    assert second["heldout_analysis"]["contrasts"] == analysis["heldout_analysis"]["contrasts"]
    assert second["release_rows"] == analysis["release_rows"]


def test_public_build_cli_in_isolated_temp_tree_and_verify_detects_mismatch(tmp_path: Path) -> None:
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
    assert (results_dir / "tables" / "condition_release_table.csv").is_file()
    assert (results_dir / "tables" / "h3_contrasts.csv").is_file()
    assert (results_dir / "tables" / "h4_condition_summary.csv").is_file()
    assert (results_dir / "tables" / "h4_compressed_prediction_error_summary.csv").is_file()
    assert (results_dir / "verification.json").is_file()
    assert (results_dir / "figures" / "study_overview.svg").is_file()
    assert (results_dir / "figures" / "h3_contrasts.svg").is_file()
    assert (results_dir / "figures" / "gain_disappearance.svg").is_file()
    assert (results_dir / "figures" / "local_error_counterexample.svg").is_file()
    assert (png_dir / "low_rank_study_main_preview.png").is_file()
    assert (png_dir / "low_rank_study_main_preview.png").stat().st_size > 10000
    assert [path.name for path in png_dir.glob("*.png")] == ["low_rank_study_main_preview.png"]
    assert len(list((results_dir / "tables").iterdir())) == 23
    verification = json.loads((results_dir / "verification.json").read_text(encoding="utf-8"))
    assert verification["all_checks_passed"] is True

    verify = lrs.verify_public_study(data_copy, results_dir)
    assert verify["verified"] is True
    assert verify["tables_checked"] == 23
    assert verify["tables_matching_recomputed"] == 23
    assert verify["verification_json_matches_recomputed"] is True

    # Corrupting a generated table value is detected by verify without touching the originals.
    target = results_dir / "tables" / "h3_contrasts.csv"
    text = target.read_text(encoding="utf-8")
    corrupted = text.replace("-3.2881307936441186", "-3.0000000000000000", 1)
    assert corrupted != text
    target.write_text(corrupted, encoding="utf-8")
    bad = lrs.verify_public_study(data_copy, results_dir)
    assert bad["verified"] is False
    assert bad["tables_matching_recomputed"] < bad["tables_checked"]


def test_public_build_does_not_call_private_extractor(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("public build must not call private extraction")

    monkeypatch.setattr(lrs, "extract_public_inputs", fail)
    result = lrs.write_public_outputs(
        PUBLIC_DATA,
        tmp_path / "results",
        png_dir=tmp_path / "png",
    )
    assert result["tables_written"] == 23
    assert result["figures_written"] == 4


def test_public_links_and_hygiene() -> None:
    readme = (PUBLIC_ROOT / "README.md").read_text(encoding="utf-8")
    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "First study" in root_readme
    assert "results/low_rank_study/README.md" in root_readme
    assert "experiments/low_rank_study.py build" in root_readme
    methods = (PUBLIC_ROOT / "methods.md").read_text(encoding="utf-8")
    assert "results/low_rank_study/README.md" in root_readme
    assert "methods.md" in readme
    assert "figures/h3_contrasts.svg" in readme
    assert "Low_Rank_Study_README" not in readme
    assert "SVD-LLM" in readme and "SVD-LLM" in methods
    for source in (PUBLIC_ROOT / "README.md", PUBLIC_ROOT / "methods.md", REPO_ROOT / "README.md"):
        text = source.read_text(encoding="utf-8")
        for match in re.findall(r"\]\(([^)]+)\)", text):
            if match.startswith(("http://", "https://", "#")):
                continue
            target = (source.parent / match).resolve()
            assert target.exists(), f"missing link {match!r} in {source}"
    forbidden = ["/Users/", "andrestroiano", "internal/", "artifacts/", "202701", "ap-", "modal_", "M2.", "M2 ", "M1 "]
    check_paths = (
        [
            PUBLIC_ROOT / "README.md",
            PUBLIC_ROOT / "methods.md",
            PUBLIC_SCRIPT,
            REPO_ROOT / "src" / "efficient_deep_learning" / "low_rank_study.py",
        ]
        + list(PUBLIC_DATA.glob("*"))
        + list(PUBLIC_TABLES.glob("*"))
    )
    for path in check_paths:
        if path.is_file() and path.suffix in {".csv", ".json", ".md", ".py"}:
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in text, f"forbidden token {token!r} in {path}"
    # Study main figure values are present in the generated public tables, including extremes.
    release = {row["condition_id"]: row for row in _rows(PUBLIC_TABLES / "condition_release_table.csv")}
    assert float(release["activation_aware_svd_r1536_layers0_7"]["test_percent_ppl_change_vs_dense"]) == pytest.approx(2.46723924345, rel=1e-9)
    assert float(release["truncated_svd_r1024"]["test_percent_ppl_change_vs_dense"]) == pytest.approx(3776.62596599, rel=1e-9)
    assert float(release["dense"]["test_percent_ppl_change_vs_dense"]) == 0.0
    assert "tables/validation_summary.csv" in readme or "tables/condition_release_table.csv" in readme
