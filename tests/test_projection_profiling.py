"""Focused tests for pilot paired analysis and the profiling plan/trace parser."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from efficient_deep_learning import benchmark_results as results
from efficient_deep_learning import pilot_analysis as analysis
from efficient_deep_learning import projection_profiling as profiling
from efficient_deep_learning import synthetic_projection as plan

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYTICAL_DIR = REPO_ROOT / "results" / "analytical"
DRY_RUN_SCRIPT = REPO_ROOT / "experiments" / "profile_projection.py"
MODAL_PROFILE_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_profile.py"
EXISTING_PILOT_RUN = (
    REPO_ROOT
    / "artifacts"
    / "modal_pilot_runs"
    / "20270101T041603Z_modal_a10_pilot_baadb6f3"
)


def _load_script(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_profile_plan_bounds_targets_and_counts() -> None:
    payload = profiling.build_profile_plan()
    contexts = payload["profiled_contexts"]
    assert [ctx["label"] for ctx in contexts] == [
        "M128_r512_repeated_weights",
        "M128_r512_rotating_weights",
        "M128_r1024_repeated_weights",
    ]
    assert [(ctx["workload_rows"], ctx["rank"], ctx["reuse_mode"]) for ctx in contexts] == [
        (128, 512, "repeated_weights"),
        (128, 512, "rotating_weights"),
        (128, 1024, "repeated_weights"),
    ]
    assert payload["diagnostics_excluded"] is True
    assert payload["held_out_shapes_excluded"] is True
    assert payload["profile_pairs"] == [(128, 512), (128, 1024)]
    assert {(128, 512), (128, 1024)}.isdisjoint(set(payload["diagnostic_pairs_excluded"]))

    counts = payload["profile_counts"]
    assert counts["contexts"] == 3
    assert counts["paths_per_context"] == 4
    assert counts["labeled_capture_groups"] == 12
    assert counts["operator_executions"] == 192
    assert counts["matrix_multiplications"] == 240
    assert counts["warmup_operator_executions"] == 240
    for ctx in contexts:
        assert [row["path"] for row in ctx["paths"]] == list(plan.PATHS)
        assert all(row["label"].startswith("profile::") for row in ctx["paths"])
        assert ctx["warmup_executions_per_path"] == 20
        assert ctx["slot_cycle_cycles"] == 2.0
        if ctx["reuse_mode"] == "rotating_weights":
            assert ctx["pool_slot_cycle_preview"] == list(range(8)) * 2
        else:
            assert ctx["pool_slot_cycle_preview"] == [0] * 16
        assert ctx["memory_estimate"]["total_bytes"] > 0
        assert ctx["trace_file"] == f"traces/trace_{ctx['label']}.json"
    assert payload["unprofiled_target"]["counts"]["timed_groups"] == 800
    assert payload["unprofiled_target"]["counts"]["operator_executions"] == 8_000
    assert payload["unprofiled_target"]["counts"]["matrix_multiplications"] == 10_000
    assert payload["unprofiled_control"]["counts"]["timed_groups"] == 400
    assert payload["unprofiled_control"]["counts"]["operator_executions"] == 4_000
    assert payload["unprofiled_control"]["counts"]["matrix_multiplications"] == 5_000
    assert payload["trace_capture"]["activities"] == ["CPU", "CUDA"]
    assert payload["memory_estimate_peak"]["total_bytes"] > 0
    assert payload["memory_budget_bytes"] == profiling.PROFILE_MEMORY_BUDGET_BYTES


def test_profile_dry_run_cli_writes_unique_directories(tmp_path: Path) -> None:
    script = _load_script("profile_projection_dry_run", DRY_RUN_SCRIPT)
    assert script.main(["dry-run", "--output-root", str(tmp_path)]) == 0
    first = set(tmp_path.rglob("dry_run.json"))
    assert len(first) == 1
    first_path = next(iter(first))
    saved = json.loads(first_path.read_text(encoding="utf-8"))
    assert saved["run_id"] == first_path.parent.name
    assert saved["profile_counts"]["labeled_capture_groups"] == 12
    assert script.main(["dry-run", "--output-root", str(tmp_path)]) == 0
    second = set(tmp_path.rglob("dry_run.json"))
    assert len(second) == 2
    assert first < second


def test_profiling_module_imports_without_torch_or_modal() -> None:
    code = (
        "import sys; "
        "import efficient_deep_learning.projection_profiling; "
        "assert 'torch' not in sys.modules; "
        "assert 'modal' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def _synthetic_trace(*, with_kernels: bool = True, with_annotations: bool = True) -> dict:
    events: list[dict] = []
    if with_annotations:
        events.extend(
            [
                {
                    "name": "profile::M128_r512_repeated_weights::dense",
                    "cat": "user_annotation",
                    "ph": "X",
                    "ts": 0.0,
                    "dur": 100.0,
                    "pid": 1,
                    "tid": 1,
                },
                {
                    "name": "profile::M128_r512_repeated_weights::factored",
                    "cat": "user_annotation",
                    "ph": "X",
                    "ts": 105.0,
                    "dur": 120.0,
                    "pid": 1,
                    "tid": 1,
                },
            ]
        )
        events.extend(
            [
                {
                    "name": "cudaLaunchKernel",
                    "cat": "cuda_runtime",
                    "ph": "X",
                    "ts": 5.0,
                    "dur": 1.0,
                    "pid": 1,
                    "tid": 1,
                    "args": {"correlation": 101},
                },
                {
                    "name": "cudaLaunchKernel",
                    "cat": "cuda_runtime",
                    "ph": "X",
                    "ts": 35.0,
                    "dur": 1.0,
                    "pid": 1,
                    "tid": 1,
                    "args": {"correlation": 102},
                },
                {
                    "name": "cudaLaunchKernel",
                    "cat": "cuda_runtime",
                    "ph": "X",
                    "ts": 106.0,
                    "dur": 1.0,
                    "pid": 1,
                    "tid": 1,
                    "args": {"correlation": 103},
                },
                {
                    "name": "aten::mm",
                    "cat": "cpu_op",
                    "ph": "X",
                    "ts": 4.0,
                    "dur": 2.0,
                    "pid": 1,
                    "tid": 1,
                },
            ]
        )
    if with_kernels:
        events.extend(
            [
                {
                    "name": "gemm_kernel_a",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": 10.0,
                    "dur": 20.0,
                    "pid": 0,
                    "tid": 7,
                    "args": {
                        "grid": [1, 2, 1],
                        "block": [32, 1, 1],
                        "registers per thread": 64,
                        "shared memory": 1024,
                        "stream": 7,
                        "correlation": 101,
                    },
                },
                {
                    "name": "gemm_kernel_a",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": 40.0,
                    "dur": 25.0,
                    "pid": 0,
                    "tid": 7,
                    "args": {"grid": [1, 2, 1], "block": [32, 1, 1], "correlation": 102},
                },
                {
                    "name": "gemm_kernel_b",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": 110.0,
                    "dur": 15.0,
                    "pid": 0,
                    "tid": 7,
                    "args": {"grid": [2, 2, 1], "block": [64, 1, 1], "correlation": 103},
                },
            ]
        )
        events.append(
            {
                "name": "Memcpy DtoD",
                "cat": "gpu_memcpy",
                "ph": "X",
                "ts": 130.0,
                "dur": 3.0,
                "pid": 0,
                "tid": 7,
            }
        )
    return {"schemaVersion": 1, "traceEvents": events}


def test_chrome_trace_analysis_detects_kernels_and_attribution() -> None:
    summary = profiling.analyze_chrome_trace(_synthetic_trace())
    assert summary["kernel_event_count"] == 3
    assert summary["gpu_memcpy_event_count"] == 1
    assert summary["kernel_names_distinct"] == 2
    by_name = {row["name"]: row for row in summary["kernel_summary_by_name"]}
    assert by_name["gemm_kernel_a"]["count"] == 2
    assert by_name["gemm_kernel_a"]["total_duration_us"] == 45.0
    assert by_name["gemm_kernel_a"]["median_duration_us"] == 22.5
    assert by_name["gemm_kernel_a"]["grid_samples"] == ["1x2x1"]
    assert by_name["gemm_kernel_a"]["block_samples"] == ["32x1x1"]
    assert by_name["gemm_kernel_a"]["register_per_thread_samples"] == ["64"]
    assert by_name["gemm_kernel_b"]["total_duration_us"] == 15.0
    assert by_name["gemm_kernel_b"]["grid_samples"] == ["2x2x1"]

    annotations = {row["name"].split("::")[-1]: row for row in summary["annotations"]}
    assert set(annotations) == {"dense", "factored"}
    assert annotations["dense"]["kernel_event_count"] == 2
    assert annotations["dense"]["kernel_total_duration_us"] == 45.0
    assert annotations["dense"]["matched_runtime_correlations_inside"] == 2
    assert annotations["factored"]["kernel_event_count"] == 1
    assert annotations["factored"]["kernel_names"] == {"gemm_kernel_b": 1}

    correlation = summary["correlation"]
    assert correlation["unique_kernel_correlations"] == 3
    assert correlation["matched_kernel_correlations"] == 3
    assert correlation["kernel_correlation_coverage"] == 1.0

    diagnostics = summary["capability_diagnostics"]
    assert diagnostics["has_gpu_kernel_events"] is True
    assert diagnostics["all_kernel_durations_finite_positive"] is True
    assert diagnostics["all_annotations_contain_kernels"] is True
    assert diagnostics["has_gpu_correlation_links"] is True
    assert diagnostics["attribution_reliable"] is True
    assert diagnostics["warnings"] == []
    assert "Counters for DRAM traffic" in diagnostics["counters_note"]


def test_chrome_trace_analysis_flags_missing_kernels_or_ranges() -> None:
    no_kernels = profiling.analyze_chrome_trace(_synthetic_trace(with_kernels=False))
    assert no_kernels["kernel_event_count"] == 0
    diagnostics = no_kernels["capability_diagnostics"]
    assert diagnostics["has_gpu_kernel_events"] is False
    assert diagnostics["attribution_reliable"] is False
    assert any("no GPU kernel events" in warning for warning in diagnostics["warnings"])

    no_annotations = profiling.analyze_chrome_trace(
        _synthetic_trace(with_annotations=False)
    )
    assert no_annotations["kernel_event_count"] == 3
    assert no_annotations["annotations"] == []
    assert no_annotations["capability_diagnostics"]["has_labeled_annotations"] is False
    assert no_annotations["capability_diagnostics"]["attribution_reliable"] is False
    assert any(
        "no labeled user_annotation" in warning
        for warning in no_annotations["capability_diagnostics"]["warnings"]
    )

    with pytest.raises(ValueError, match="traceEvents"):
        profiling.analyze_chrome_trace({"schemaVersion": 1})


def _synthetic_pair_rows(
    dense_times_us: list[float], factored_times_us: list[float], mode: str = "repeated_weights"
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    ratios: list[float] = []
    for index, (dense_us, factored_us) in enumerate(
        zip(dense_times_us, factored_times_us, strict=True)
    ):
        block = index // 2
        pair_index = index % 2
        dense_case = f"M128_r512__{mode}__dense"
        factored_case = f"M128_r512__{mode}__factored"
        for path, case, paired, config, us, order in (
            ("dense", dense_case, factored_case, "M128_dense", dense_us, 0),
            ("factored", factored_case, dense_case, "M128_r512", factored_us, 1),
        ):
            rows.append(
                {
                    "reuse_mode": mode,
                    "comparison_id": "M128_r512",
                    "workload_rows": "128",
                    "rank": "512",
                    "case_id": case,
                    "analytical_configuration_id": config,
                    "path": path,
                    "block": str(block),
                    "pair_index": str(pair_index),
                    "paired_with": paired,
                    "order_in_block": str(order + 2 * pair_index),
                    "elapsed_s": str(us * 1e-6 * 2),
                    "repetitions": "2",
                    "seconds_per_rep": str(us * 1e-6),
                    "participation_note": "synthetic",
                }
            )
        ratios.append(dense_us / factored_us)
    summary_rows.append(
        {
            "reuse_mode": mode,
            "comparison_id": "M128_r512",
            "median_paired_speedup": str(results.median(ratios)),
        }
    )
    return rows, summary_rows


def test_paired_join_reproduces_medians_and_separates_marginals() -> None:
    predictions = results.load_analytical_predictions(ANALYTICAL_DIR)
    dense = [10.0, 20.0, 100.0]
    factored = [9.0, 19.0, 1.0]
    rows, summary_rows = _synthetic_pair_rows(dense, factored)
    pairs, reproduction = analysis.join_dense_factored_pairs(
        rows, predictions, summary_comparisons=summary_rows
    )
    assert len(pairs) == 3
    assert reproduction["reproduced"] is True
    assert reproduction["comparison_mode_rows"] == 1
    assert [pair["saving_us"] for pair in pairs] == pytest.approx([1.0, 1.0, 99.0])
    assert [pair["ratio"] for pair in pairs] == pytest.approx(
        [10.0 / 9.0, 20.0 / 19.0, 100.0]
    )
    first = pairs[0]
    assert first["nominal_dense_us"] == pytest.approx(60.29312, abs=1e-5)
    assert first["nominal_factored_us"] == pytest.approx(22.28224, abs=1e-5)
    assert first["dense_residual_us"] == pytest.approx(10.0 - 60.29312, abs=1e-5)
    assert first["factored_residual_us"] == pytest.approx(9.0 - 22.28224, abs=1e-5)
    assert first["saving_residual_us"] == pytest.approx(
        1.0 - (60.29312 - 22.28224), abs=1e-5
    )

    summaries = analysis.summarize_pairs(pairs)
    assert len(summaries) == 1
    summary = summaries[0]
    # Median of paired differences (1.0 us) differs from the difference of marginal medians (20 - 9 = 11 us).
    assert summary["median_paired_saving_us"] == pytest.approx(1.0)
    assert summary["difference_of_marginal_medians_us"] == pytest.approx(11.0)
    assert summary["saving_us"]["median"] == pytest.approx(1.0)
    assert summary["ratio"]["median"] == pytest.approx(
        results.median([10.0 / 9.0, 20.0 / 19.0, 100.0])
    )
    assert [block["block"] for block in summary["block_summaries"]] == [0, 1]

    # Wrong reported median must fail reproduction rather than silently pass.
    wrong_summary = [dict(summary_rows[0], median_paired_speedup="99.0")]
    with pytest.raises(ValueError, match="median paired speedup mismatch"):
        analysis.join_dense_factored_pairs(
            rows, predictions, summary_comparisons=wrong_summary
        )
    # Missing pair partner or duplicate key must raise.
    with pytest.raises(ValueError, match="ambiguous dense/factored pair keys"):
        analysis.join_dense_factored_pairs(rows[:-1], predictions)
    with pytest.raises(ValueError, match="duplicate dense row"):
        analysis.join_dense_factored_pairs(rows + [rows[0]], predictions)


def test_summarize_paths_reports_isolated_residuals_without_summing_as_full_path() -> None:
    predictions = results.load_analytical_predictions(ANALYTICAL_DIR)
    rows, _ = _synthetic_pair_rows([10.0, 20.0], [9.0, 19.0])
    # Add isolated first/second rows for one group each.
    for path, config, us in (
        ("first", "M128_r512", 5.0),
        ("second", "M128_r512", 17.0),
    ):
        rows.append(
            {
                "reuse_mode": "repeated_weights",
                "comparison_id": "M128_r512",
                "workload_rows": "128",
                "rank": "512",
                "case_id": f"M128_r512__repeated_weights__{path}",
                "analytical_configuration_id": config,
                "path": path,
                "block": "0",
                "pair_index": "0",
                "paired_with": "",
                "order_in_block": "4",
                "elapsed_s": str(us * 1e-6 * 2),
                "repetitions": "2",
                "seconds_per_rep": str(us * 1e-6),
            }
        )
    path_summaries = analysis.summarize_paths(rows, predictions)
    by_path = {row["path"]: row for row in path_summaries}
    assert set(by_path) == {"dense", "factored", "first", "second"}
    assert by_path["first"]["nominal_zero_overhead_roofline_us"] == pytest.approx(
        4.58752, abs=1e-5
    )
    assert by_path["second"]["nominal_zero_overhead_roofline_us"] == pytest.approx(
        17.69472, abs=1e-5
    )
    assert by_path["first"]["measured_us"]["median"] == pytest.approx(5.0)
    assert by_path["second"]["measured_us"]["median"] == pytest.approx(17.0)
    assert by_path["factored"]["measured_us"]["median"] == pytest.approx(14.0)


def test_existing_pilot_run_reproduces_reported_findings_if_present() -> None:
    if not EXISTING_PILOT_RUN.is_dir():
        pytest.skip("existing pilot artifacts are not present in this checkout")
    analysis_result = analysis.analyze_pilot_run(EXISTING_PILOT_RUN)
    assert analysis_result["validation"]["valid"] is True
    assert analysis_result["validation"]["timed_groups"] == 7_200
    assert analysis_result["validation"]["paired_dense_factored_pairs"] == 1_800
    assert analysis_result["n_pairs"] == 1_800
    reproduction = analysis_result["pair_reproduction"]
    assert reproduction["reproduced"] is True
    assert reproduction["comparison_mode_rows"] == 18
    assert reproduction["max_abs_difference"] < 1e-6
    summaries = {
        (row["reuse_mode"], row["workload_rows"], row["rank"]): row
        for row in analysis_result["pair_summaries"]
    }
    repeated = summaries[("repeated_weights", 128, 512)]
    rotating = summaries[("rotating_weights", 128, 512)]
    assert repeated["median_paired_ratio"] == pytest.approx(1.705826, abs=1e-5)
    assert rotating["median_paired_ratio"] == pytest.approx(1.688213, abs=1e-5)
    assert repeated["median_paired_saving_us"] == pytest.approx(37.1712, abs=1e-3)
    assert repeated["difference_of_marginal_medians_us"] == pytest.approx(
        37.0688, abs=1e-3
    )
    assert repeated["nominal_dense_us"] == pytest.approx(60.29312, abs=1e-5)
    assert repeated["nominal_factored_us"] == pytest.approx(22.28224, abs=1e-5)
    order = analysis_result["order_analysis"]
    assert order["schedule_digest_matches"] is True
    assert len(order["dense_by_comparison_order"]) == 18
    assert order["missing_evidence"]


def test_modal_profiling_script_is_bounded_and_scoped() -> None:
    modal = pytest.importorskip("modal")
    module = _load_script("modal_a10_profile_test", MODAL_PROFILE_SCRIPT)
    assert module.PROFILE_GPU == "A10"
    assert module.PROFILE_TIMEOUT_SECONDS == 600
    assert module.PROFILE_MAX_CONTAINERS == 1
    assert module.PROFILE_RETRIES == 0
    assert module.PROFILE_EXPECTED_GPU_CAPABILITY == "8.6"
    assert module.APP_NAME == "efficient-deep-learning-a10-profiling"
    assert isinstance(module.run_a10_profiling, modal.Function)
    assert module.run_a10_profiling._spec_.gpus == "A10"
    assert callable(module.main)
    source = MODAL_PROFILE_SCRIPT.read_text(encoding="utf-8")
    assert "timeout=PROFILE_TIMEOUT_SECONDS" in source
    assert "max_containers=PROFILE_MAX_CONTAINERS" in source
    assert "retries=PROFILE_RETRIES" in source
    assert "gpu=PROFILE_GPU" in source
    assert 'REPO_ROOT / "results" / "analytical" / "primary_predictions.csv"' in source
    assert "diagnostic_predictions.csv" not in source
    assert "modal.Secret" not in source
