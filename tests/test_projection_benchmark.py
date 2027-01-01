"""Tests for the optional PyTorch synthetic projection benchmark."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

from efficient_deep_learning import benchmark_results as results
from efficient_deep_learning import projection_benchmark as benchmark
from efficient_deep_learning import synthetic_projection as plan

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "experiments" / "synthetic_projection_benchmark.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("synthetic_projection_benchmark", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script() -> ModuleType:
    return _load_script()


@pytest.fixture(scope="module")
def cpu_smoke_outcome(script: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    benchmark.configure_threads(torch, 1)
    root = tmp_path_factory.mktemp("cpu_smoke")
    config = plan.BenchmarkConfig(
        blocks=1,
        groups_per_block=2,
        repetitions=2,
        warmup_executions=1,
        pool_size=2,
        seed=0,
        memory_budget_bytes=1024 * 1024**2,
    )
    return script.run_cpu_smoke(
        root,
        workloads=(1,),
        ranks=(512,),
        config=config,
        modes=("repeated_weights", "rotating_weights"),
        precision="bfloat16",
        threads=1,
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_bf16_sanity_check_cpu_reference_logic() -> None:
    check = benchmark.bf16_sanity_check(torch, device="cpu", seed=0)
    assert check["passed"] is True
    assert check["timed"] is False
    assert check["dtype"] == "bfloat16"
    assert check["device"] == "cpu"
    assert check["dimensions"] == {"M": 8, "K": 32, "N": 64, "r": 16}
    assert check["shapes_ok"] is True
    assert check["finite_ok"] is True
    assert all(check["outputs_finite"].values())
    assert check["tolerance_relative_frobenius"] == 0.02
    checked = check["relative_frobenius_errors"]
    assert set(checked) == {
        "dense_vs_fp64_rounded_reference",
        "prepared_iso_vs_fp64_rounded_reference",
        "isolated_first_vs_fp64_rounded_reference",
        "isolated_second_vs_fp64_rounded_reference",
        "complete_vs_fp64_rounded_intermediate_reference",
        "complete_vs_fp64_unrounded_chain_reference",
    }
    assert check["worst_checked_relative_error"] <= 0.02
    # Intermediate BF16 rounding is accounted for in the complete-path reference.
    assert checked["complete_vs_fp64_rounded_intermediate_reference"] <= 0.02
    assert checked["complete_vs_fp64_unrounded_chain_reference"] >= 0.0
    assert set(check["max_abs_errors"]) == set(checked) - {
        "complete_vs_fp64_unrounded_chain_reference"
    }
    assert check["operator_details"]["uses_prepared_operators"] is True
    assert check["operator_details"]["uses_transposed_views"] is True
    assert check["operator_details"]["uses_preallocated_buffers"] is True
    assert len(check["operator_details"]["prepared_case_ids"]) == 4


def test_cuda_device_gate_records_and_rejects_unexpected_devices() -> None:
    class _Properties:
        major = 8
        minor = 6
        total_memory = 24 * 1024**3
        multi_processor_count = 72

    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 1

        @staticmethod
        def get_device_properties(index: int) -> _Properties:
            assert index == 0
            return _Properties()

        name = "NVIDIA A10"

        @classmethod
        def get_device_name(cls, index: int) -> str:
            assert index == 0
            return cls.name

        @classmethod
        def is_bf16_supported(cls) -> bool:
            return cls.bf16

    _Cuda.bf16 = True

    class _FakeTorch:
        cuda = _Cuda

    diagnostics = benchmark.require_expected_cuda_device(
        _FakeTorch(), "cuda", expected_name_substring="A10", expected_capability="8.6"
    )
    assert diagnostics["passed"] is True
    assert diagnostics["device_name"] == "NVIDIA A10"
    assert diagnostics["device_capability"] == "8.6"
    assert diagnostics["native_bf16_supported"] is True
    assert diagnostics["checks"] == {
        "name_matches": True,
        "capability_matches": True,
        "native_bf16_supported": True,
    }

    _Cuda.name = "NVIDIA L4"
    with pytest.raises(benchmark.DeviceCompatibilityError, match="unexpected CUDA device") as excinfo:
        benchmark.require_expected_cuda_device(
            _FakeTorch(), "cuda", expected_name_substring="A10", expected_capability="8.6"
        )
    assert excinfo.value.diagnostics["checks"]["name_matches"] is False
    assert excinfo.value.diagnostics["checks"]["capability_matches"] is True

    _Cuda.name = "NVIDIA A10"
    _Properties.minor = 9
    with pytest.raises(benchmark.DeviceCompatibilityError, match="unexpected CUDA device") as excinfo:
        benchmark.require_expected_cuda_device(
            _FakeTorch(), "cuda", expected_name_substring="A10", expected_capability="8.6"
        )
    assert excinfo.value.diagnostics["checks"]["name_matches"] is True
    assert excinfo.value.diagnostics["checks"]["capability_matches"] is False
    _Properties.minor = 6

    _Cuda.name = "NVIDIA A10G"
    _Cuda.bf16 = False
    with pytest.raises(benchmark.DeviceCompatibilityError, match="native_bf16"):
        benchmark.require_expected_cuda_device(
            _FakeTorch(), "cuda", expected_name_substring="A10", expected_capability="8.6"
        )


def test_reconstruction_sanity_check_and_explicit_reconstructed_weight() -> None:
    sanity = benchmark.reconstruction_sanity_check(torch, device="cpu", seed=0)
    assert sanity["passed"] is True
    assert sanity["timed"] is False
    assert sanity["dtype"] == "float64"
    assert sanity["device"] == "cpu"
    assert sanity["dimensions"] == {"M": 3, "K": 5, "N": 7, "r": 3}
    assert sanity["max_abs_error"] <= sanity["tolerance"]
    assert set(sanity["errors"]) == {
        "dense_vs_matmul_reference",
        "isolated_first_vs_x_at",
        "isolated_second_vs_chain",
        "complete_vs_rectangular_chain",
        "complete_vs_reconstructed_dense",
    }
    assert all(error <= 1e-9 for error in sanity["errors"].values())

    # Explicit small CPU float64 example through the actual prepared operators.
    specification = plan.ComparisonSpec(
        3, 3, in_features=5, out_features=7, bytes_per_element=8
    )
    config = plan.BenchmarkConfig(
        blocks=1,
        groups_per_block=1,
        repetitions=1,
        warmup_executions=1,
        pool_size=1,
        seed=7,
    )
    with torch.inference_mode():
        prepared = benchmark.prepare_comparison(
            torch,
            specification,
            "repeated_weights",
            config,
            device="cpu",
            precision="float64",
        )
        x = prepared.x
        a = prepared.a_pool[0]
        b = prepared.b_pool[0]
        # Explicitly reconstructed weight W = B @ A in PyTorch layout [N, K].
        w_reconstructed = torch.mm(b, a)
        assert w_reconstructed.shape == (7, 5)
        # Put the reconstructed weight into the dense pool and its transposed view
        # so the actual dense dispatch is validated against X @ W.T as well.
        prepared.w_pool[0].copy_(w_reconstructed)
        torch.testing.assert_close(
            prepared.w_t_pool[0], w_reconstructed.T, rtol=0.0, atol=0.0
        )
        benchmark.warmup_comparison(torch, prepared, 1)

        y_reference = x @ w_reconstructed.T
        z_reference = x @ a.T
        complete_reference = (x @ a.T) @ b.T
        isolated_second_reference = z_reference @ b.T
        # Independently computed references must themselves agree.
        torch.testing.assert_close(y_reference, complete_reference, rtol=1e-12, atol=1e-12)
        # Dense path with W_reconstructed and both isolated products and complete path.
        torch.testing.assert_close(prepared.buffers["y_dense"], y_reference, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(prepared.buffers["z_first"], z_reference, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(prepared.buffers["z_iso"], z_reference, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            prepared.buffers["y_second"], isolated_second_reference, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            prepared.buffers["y_factored"], complete_reference, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            prepared.buffers["y_factored"], y_reference, rtol=1e-12, atol=1e-12
        )


def test_prepare_layout_views_buffers_scales_and_determinism() -> None:
    specification = plan.ComparisonSpec(
        16, 32, in_features=64, out_features=128, bytes_per_element=4
    )
    config = plan.BenchmarkConfig(
        blocks=1, groups_per_block=2, repetitions=3, warmup_executions=1, pool_size=4, seed=3
    )
    with torch.inference_mode():
        prepared = benchmark.prepare_comparison(
            torch,
            specification,
            "rotating_weights",
            config,
            device="cpu",
            precision="float32",
        )
        assert prepared.pool_sets == 4
        assert len(prepared.w_pool) == len(prepared.a_pool) == len(prepared.b_pool) == 4
        assert prepared.x.shape == (16, 64)
        assert prepared.w_pool[0].shape == (128, 64)  # W[N, K]
        assert prepared.a_pool[0].shape == (32, 64)  # A[r, K]
        assert prepared.b_pool[0].shape == (128, 32)  # B[N, r]
        assert prepared.w_t_pool[0].shape == (64, 128)
        assert prepared.a_t_pool[0].shape == (64, 32)
        assert prepared.b_t_pool[0].shape == (32, 128)
        # Transposed operands are views sharing storage with the stored weights.
        assert prepared.w_t_pool[0].untyped_storage().data_ptr() == prepared.w_pool[0].untyped_storage().data_ptr()
        assert prepared.a_t_pool[0].untyped_storage().data_ptr() == prepared.a_pool[0].untyped_storage().data_ptr()
        assert prepared.b_t_pool[0].untyped_storage().data_ptr() == prepared.b_pool[0].untyped_storage().data_ptr()
        assert prepared.buffers["y_dense"].shape == (16, 128)
        assert prepared.buffers["y_factored"].shape == (16, 128)
        assert prepared.buffers["z_factored"].shape == (16, 32)
        assert prepared.buffers["z_first"].shape == (16, 32)
        assert prepared.buffers["y_second"].shape == (16, 128)
        assert prepared.buffers["z_iso"].shape == (16, 32)
        torch.testing.assert_close(
            prepared.buffers["z_iso"],
            torch.mm(prepared.x, prepared.a_t_pool[0]),
            rtol=1e-5,
            atol=1e-5,
        )
        assert prepared.memory.total_bytes == plan.estimate_comparison_memory(
            specification, "rotating_weights", pool_size=4
        ).total_bytes
        assert prepared.cases["M16_r32__rotating_weights__factored"].groups[0][0].slot == 0
        assert prepared.cases["M16_r32__rotating_weights__factored"].groups[1][0].slot == 3
        assert len(prepared.cases["M16_r32__rotating_weights__dense"].groups) == 2
        assert len(prepared.cases["M16_r32__rotating_weights__dense"].groups[0]) == 3

        # Seeded scaling: approximate standard deviations match documented scales.
        assert prepared.x.std().item() == pytest.approx(1.0, abs=0.2)
        assert prepared.w_pool[0].std().item() == pytest.approx(1.0 / 8.0, rel=0.2)
        assert prepared.a_pool[0].std().item() == pytest.approx(1.0 / 8.0, rel=0.2)
        assert prepared.b_pool[0].std().item() == pytest.approx(1.0 / (32**0.5), rel=0.2)
        assert prepared.x.dtype == torch.float32
        assert prepared.a_pool[0].dtype == torch.float32

        repeated = benchmark.prepare_comparison(
            torch,
            specification,
            "repeated_weights",
            config,
            device="cpu",
            precision="float32",
        )
        assert repeated.pool_sets == 1
        assert len(repeated.w_pool) == len(repeated.a_pool) == len(repeated.b_pool) == 1
        # Same seed and labels: repeated mode uses the same tensors as rotating slot zero.
        assert torch.equal(repeated.x, prepared.x)
        assert torch.equal(repeated.w_pool[0], prepared.w_pool[0])
        assert torch.equal(repeated.a_pool[0], prepared.a_pool[0])
        assert torch.equal(repeated.b_pool[0], prepared.b_pool[0])
        assert all(
            operands.slot == 0
            for group in repeated.cases["M16_r32__repeated_weights__factored"].groups
            for operands in group
        )

        different_seed = benchmark.prepare_comparison(
            torch,
            specification,
            "rotating_weights",
            plan.BenchmarkConfig(
                blocks=1,
                groups_per_block=2,
                repetitions=3,
                warmup_executions=1,
                pool_size=4,
                seed=4,
            ),
            device="cpu",
            precision="float32",
        )
        assert not torch.equal(different_seed.x, prepared.x)


def test_prepare_validation_and_memory_budget_before_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    specification = plan.ComparisonSpec(
        2, 4, in_features=8, out_features=16, bytes_per_element=4
    )
    config = plan.BenchmarkConfig(
        blocks=1, groups_per_block=1, repetitions=1, warmup_executions=1, pool_size=1
    )
    with pytest.raises(ValueError, match="bytes per element"):
        benchmark.prepare_comparison(
            torch, specification, "repeated_weights", config, precision="bfloat16"
        )
    with pytest.raises(ValueError, match="unknown precision"):
        benchmark.prepare_comparison(
            torch, specification, "repeated_weights", config, precision="int8"
        )
    with pytest.raises(ValueError, match="unknown reuse mode"):
        benchmark.prepare_comparison(
            torch, specification, "other", config, precision="float32"  # type: ignore[arg-type]
        )

    estimate = plan.estimate_comparison_memory(specification, "repeated_weights", pool_size=1)
    tight = plan.BenchmarkConfig(
        blocks=1,
        groups_per_block=1,
        repetitions=1,
        warmup_executions=1,
        pool_size=1,
        memory_budget_bytes=estimate.total_bytes - 1,
    )

    def _forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("tensor allocation happened before memory budget enforcement")

    monkeypatch.setattr(torch, "empty", _forbidden)
    monkeypatch.setattr(torch, "randn", _forbidden)
    with pytest.raises(plan.MemoryBudgetExceeded, match="exceeding the configured budget"):
        benchmark.prepare_comparison(
            torch,
            specification,
            "repeated_weights",
            tight,
            device="cpu",
            precision="float32",
        )

    def _sanity_must_not_run(*args: object, **kwargs: object) -> object:
        raise AssertionError("sanity check ran before memory budget enforcement")

    monkeypatch.setattr(benchmark, "reconstruction_sanity_check", _sanity_must_not_run)
    with pytest.raises(plan.MemoryBudgetExceeded):
        benchmark.run_benchmark(
            torch,
            [specification],
            tight,
            device="cpu",
            reuse_modes=("repeated_weights",),
            precision="float32",
        )


def test_actual_operator_dispatch_sequence_with_pool8() -> None:
    specification = plan.ComparisonSpec(
        2, 4, in_features=8, out_features=16, bytes_per_element=4
    )
    config = plan.BenchmarkConfig(
        blocks=1,
        groups_per_block=2,
        repetitions=10,
        warmup_executions=1,
        pool_size=8,
        seed=0,
    )
    expected_rotating = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1] + [2, 3, 4, 5, 6, 7, 0, 1, 2, 3]

    for mode in ("rotating_weights", "repeated_weights"):
        with torch.inference_mode():
            prepared = benchmark.prepare_comparison(
                torch,
                specification,
                mode,
                config,
                device="cpu",
                precision="float32",
            )
            for path in plan.PATHS:
                case = prepared.cases[plan.case_id("M2_r4", mode, path)]
                assert len(case.groups) == 2
                slots: list[int] = []
                operands_seen: list[tuple[int, tuple[object, ...]]] = []
                for group in case.groups[:2]:
                    assert len(group) == 10
                    for operands in group:
                        slots.append(operands.slot)
                        operands_seen.append((operands.slot, operands.tensors))
                        # Actual operator dispatch through the prepared closure.
                        case.dispatch(operands)
                if mode == "rotating_weights":
                    assert slots == expected_rotating
                else:
                    assert slots == [0] * 20
                for slot, tensors in operands_seen:
                    if path == "dense":
                        assert len(tensors) == 1
                        assert tensors[0] is prepared.w_t_pool[slot]
                    elif path == "first":
                        assert len(tensors) == 1
                        assert tensors[0] is prepared.a_t_pool[slot]
                    elif path == "second":
                        assert len(tensors) == 1
                        assert tensors[0] is prepared.b_t_pool[slot]
                    else:
                        # Complete factorization uses A and B views from the same slot.
                        assert len(tensors) == 2
                        assert tensors[0] is prepared.a_t_pool[slot]
                        assert tensors[1] is prepared.b_t_pool[slot]
                if path == "factored":
                    last_slot = 3 if mode == "rotating_weights" else 0
                    w_reconstructed = torch.mm(
                        prepared.b_pool[last_slot], prepared.a_pool[last_slot]
                    )
                    reference = torch.matmul(prepared.x, w_reconstructed.T)
                    torch.testing.assert_close(
                        prepared.buffers["y_factored"], reference, rtol=1e-4, atol=1e-4
                    )


def test_cpu_thread_limit_and_cuda_unavailable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        assert benchmark.configure_threads(torch, 2) == 2
        with pytest.raises(ValueError, match="between 1 and 2"):
            benchmark.configure_threads(torch, 3)
    finally:
        benchmark.configure_threads(torch, 1)

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    class _FakeTorch:
        cuda = _FakeCuda()

    with pytest.raises(benchmark.CudaUnavailableError, match="cuda.is_available"):
        benchmark.resolve_device(_FakeTorch(), "cuda")
    with pytest.raises(ValueError, match="unsupported device"):
        benchmark.resolve_device(_FakeTorch(), "mps")
    with pytest.raises(ValueError, match="non-empty string"):
        benchmark.resolve_device(_FakeTorch(), "")
    if not torch.cuda.is_available():
        with pytest.raises(benchmark.CudaUnavailableError, match="CUDA device"):
            benchmark.resolve_device(torch, "cuda:0")


def test_cpu_smoke_end_to_end_artifacts_and_analytical_linkage(
    cpu_smoke_outcome: dict[str, object],
) -> None:
    run_dir: Path = cpu_smoke_outcome["run_dir"]  # type: ignore[assignment]
    paths: dict[str, Path] = cpu_smoke_outcome["paths"]  # type: ignore[assignment]
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "metadata.json",
        "raw_observations.csv",
        "summary_cases.csv",
        "summary_comparisons.csv",
    ]
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    for field in results.SUMMARY_METADATA_FIELDS:
        assert field in metadata, f"metadata missing {field}"
    assert metadata["run_id"] == run_dir.name
    assert metadata["timing_method"] == "cpu_perf_counter_smoke"
    assert metadata["evidence_scope"] == "cpu_smoke_only_not_gpu_evidence"
    assert "not GPU evidence" in metadata["timing_method_description"]
    assert metadata["device"] == "cpu"
    assert metadata["precision"] == "bfloat16"
    assert metadata["bytes_per_element"] == 2
    assert metadata["seed"] == 0
    assert metadata["warmup_executions"] == 1
    assert metadata["blocks"] == 1
    assert metadata["groups_per_block"] == 2
    assert metadata["repetitions"] == 2
    assert metadata["pool_size"] == 2
    assert metadata["weight_reuse_modes"] == ["repeated_weights", "rotating_weights"]
    assert metadata["pool_policy"] == "repeated_single_set + rotating_pool_2"
    assert metadata["sanity_check"]["passed"] is True
    assert metadata["sanity_check"]["timed"] is False
    assert metadata["sanity_check"]["device"] == "cpu"
    assert metadata["sanity_check"]["dtype"] == "float64"
    assert metadata["bf16_sanity_check"] is None
    assert metadata["cuda_memory"] is None
    assert metadata["native_bf16_supported"] is None
    assert metadata["cuda_driver_version"] is None
    assert metadata["environment"]["torch_version"] == torch.__version__
    assert metadata["layout"].startswith("row-major")
    assert metadata["working_set"]["peak_live_tensor_estimate"]["total_bytes"] == 88_136_704
    assert metadata["working_set"]["peak_live_tensor_estimate"]["total_mib"] == pytest.approx(
        88_136_704 / 1024**2
    )
    counts = metadata["counts"]
    assert counts["comparisons"] == 1
    assert counts["modes"] == 2
    assert counts["unique_projection_configurations"] == 2
    assert counts["timed_groups"] == 16
    assert counts["operator_executions"] == 32
    assert counts["matrix_multiplications"] == 40
    assert counts["warmup_operator_executions"] == 8
    assert counts["warmup_matrix_multiplications"] == 10
    assert len(metadata["schedule_sha256"]) == 64
    assert len(metadata["schedule_preview"]) == 8

    raw_rows = cpu_smoke_outcome["raw_rows"]
    assert len(raw_rows) == 16
    assert sum(row["matrix_multiplications"] * row["repetitions"] for row in raw_rows) == 40
    assert {row["timing_method"] for row in raw_rows} == {"cpu_perf_counter_smoke"}
    assert {row["device"] for row in raw_rows} == {"cpu"}
    assert {row["precision"] for row in raw_rows} == {"bfloat16"}
    assert {row["configuration_grid"] for row in raw_rows} == {"primary"}
    assert all(row["paired_with"] for row in raw_rows if row["path"] in ("dense", "factored"))
    assert all(row["paired_with"] is None for row in raw_rows if row["path"] in ("first", "second"))
    for row in raw_rows:
        assert row["seconds_per_rep"] == pytest.approx(
            row["elapsed_s"] / row["repetitions"], rel=1e-12
        )
        expected_config = "M1_dense" if row["path"] == "dense" else "M1_r512"
        assert row["analytical_configuration_id"] == expected_config
        if row["path"] == "dense":
            assert row["modeled_flops"] == 33_554_432
        elif row["path"] == "factored":
            assert row["modeled_flops"] == 10_485_760
        elif row["path"] == "first":
            assert row["modeled_flops"] == 2_097_152
        else:
            assert row["modeled_flops"] == 8_388_608

    raw_csv = _read_csv(paths["raw_observations"])
    assert len(raw_csv) == 16
    assert tuple(raw_csv[0].keys()) == results.RAW_FIELDS
    case_csv = _read_csv(paths["summary_cases"])
    comparison_csv = _read_csv(paths["summary_comparisons"])
    assert len(case_csv) == 8
    assert len(comparison_csv) == 2
    assert tuple(case_csv[0].keys()) == results.CASE_SUMMARY_FIELDS
    assert tuple(comparison_csv[0].keys()) == results.COMPARISON_SUMMARY_FIELDS
    assert {row["timing_method"] for row in case_csv} == {"cpu_perf_counter_smoke"}
    assert {row["timing_method"] for row in comparison_csv} == {"cpu_perf_counter_smoke"}
    assert {row["reuse_mode"] for row in comparison_csv} == {
        "repeated_weights",
        "rotating_weights",
    }
    for row in comparison_csv:
        assert row["comparison_id"] == "M1_r512"
        assert row["analytical_configuration_id"] == "M1_r512"
        assert row["configuration_grid"] == "primary"
        assert row["blocks"] == "1"
        assert row["pairs"] == "2"
        assert float(row["median_paired_speedup"]) > 0
        assert float(row["analytical_flop_only_speedup"]) == pytest.approx(3.2)
        assert float(row["analytical_nominal_roofline_speedup"]) == pytest.approx(3.19508868)
        assert float(row["analytical_overhead_margin_us"]) == pytest.approx(38.4443733)
    for row in case_csv:
        assert row["timing_method"] == "cpu_perf_counter_smoke"
        assert row["device"] == "cpu"
        assert float(row["median_s_per_rep"]) > 0
        assert float(row["effective_tflops"]) > 0
        assert float(row["modeled_logical_bandwidth_gbps"]) > 0
        assert int(row["modeled_logical_bytes"]) > 0
        if row["path"] == "dense":
            assert row["analytical_configuration_id"] == "M1_dense"
        else:
            assert row["analytical_configuration_id"] == "M1_r512"


def test_validate_raw_rows_for_cpu_smoke_and_reject_corruption(
    cpu_smoke_outcome: dict[str, object],
) -> None:
    raw_rows: list[dict[str, object]] = cpu_smoke_outcome["raw_rows"]  # type: ignore[assignment]
    predictions = results.load_analytical_predictions(REPO_ROOT / "results" / "analytical")
    config = plan.BenchmarkConfig(
        blocks=1,
        groups_per_block=2,
        repetitions=2,
        warmup_executions=1,
        pool_size=2,
        seed=0,
        memory_budget_bytes=1024 * 1024**2,
    )
    comparisons = [plan.ComparisonSpec(1, 512)]
    validation = results.validate_raw_rows(
        raw_rows,
        predictions,
        config=config,
        comparisons=comparisons,
        modes=("repeated_weights", "rotating_weights"),
        timing_method="cpu_perf_counter_smoke",
    )
    assert validation["valid"] is True
    assert validation["timed_groups"] == 16
    assert validation["operator_executions"] == 32
    assert validation["matrix_multiplications"] == 40
    assert validation["paired_dense_factored_pairs"] == 4
    assert validation["paired_rows"] == 8
    assert validation["cases"] == 8
    assert validation["all_times_finite_positive"] is True
    assert validation["analytical_links_checked"] == 16
    assert validation["pool_coverage_by_mode"]["repeated_weights"] == {"0": 16}
    assert validation["pool_coverage_by_mode"]["rotating_weights"] == {"0": 8, "1": 8}

    def copy_rows() -> list[dict[str, object]]:
        return [dict(row) for row in raw_rows]

    with pytest.raises(ValueError, match="expected 16 timed groups"):
        results.validate_raw_rows(
            copy_rows()[:-1],
            predictions,
            config=config,
            comparisons=comparisons,
            modes=("repeated_weights", "rotating_weights"),
        )
    duplicate = copy_rows()
    duplicate.append(dict(duplicate[0]))
    with pytest.raises(ValueError, match="duplicate timed group key"):
        results.validate_raw_rows(
            duplicate,
            predictions,
            config=config,
            comparisons=comparisons,
            modes=("repeated_weights", "rotating_weights"),
        )
    negative = copy_rows()
    negative[0]["elapsed_s"] = -1.0
    with pytest.raises(ValueError, match="non-finite or non-positive elapsed_s"):
        results.validate_raw_rows(
            negative,
            predictions,
            config=config,
            comparisons=comparisons,
            modes=("repeated_weights", "rotating_weights"),
        )
    bad_link = copy_rows()
    bad_link[0]["analytical_configuration_id"] = "M999_dense"
    with pytest.raises(ValueError, match="analytical_configuration_id mismatch"):
        results.validate_raw_rows(
            bad_link,
            predictions,
            config=config,
            comparisons=comparisons,
            modes=("repeated_weights", "rotating_weights"),
        )
    bad_slots = copy_rows()
    for row in bad_slots:
        if row["reuse_mode"] == "rotating_weights":
            row["pool_slots"] = "0 0"
    with pytest.raises(ValueError, match="pool slot coverage mismatch"):
        results.validate_raw_rows(
            bad_slots,
            predictions,
            config=config,
            comparisons=comparisons,
            modes=("repeated_weights", "rotating_weights"),
        )
    wrong_method = copy_rows()
    wrong_method[0]["timing_method"] = "cuda_event"
    with pytest.raises(ValueError, match="unexpected timing_method"):
        results.validate_raw_rows(
            wrong_method,
            predictions,
            config=config,
            comparisons=comparisons,
            modes=("repeated_weights", "rotating_weights"),
            timing_method="cpu_perf_counter_smoke",
        )


def test_cli_dry_run_and_cuda_unavailable_do_not_allocate(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dry_root = tmp_path / "dry"
    assert script.main(["dry-run", "--output-root", str(dry_root)]) == 0
    dry_files = list(dry_root.rglob("dry_run.json"))
    assert len(dry_files) == 1
    payload = json.loads(dry_files[0].read_text(encoding="utf-8"))
    assert payload["unique_projection_configuration_count"] == 12
    assert payload["paired_comparison_count"] == 9
    assert payload["counts"]["timed_groups"] == 7_200
    assert "Unique projection configurations: 12" in capsys.readouterr().out

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    class _FakeTorch:
        cuda = _FakeCuda()

    monkeypatch.setattr(script.benchmark, "import_torch", lambda: _FakeTorch())
    cuda_root = tmp_path / "cuda_out"
    assert script.main(["cuda-run", "--output-root", str(cuda_root)]) == 2
    assert not cuda_root.exists()
    captured = capsys.readouterr()
    assert "Cannot run CUDA benchmark" in captured.err
    assert "cuda.is_available" in captured.err or "CUDA device" in captured.err


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_genuine_cuda_event_measurement_smoke() -> None:
    specification = plan.ComparisonSpec(
        4, 8, in_features=16, out_features=32, bytes_per_element=2
    )
    config = plan.BenchmarkConfig(
        blocks=1,
        groups_per_block=1,
        repetitions=2,
        warmup_executions=1,
        pool_size=2,
        memory_budget_bytes=1024**2,
    )
    outcome = benchmark.run_benchmark(
        torch,
        [specification],
        config,
        device="cuda",
        reuse_modes=("repeated_weights", "rotating_weights"),
        precision="bfloat16",
        threads=1,
    )
    measurements = outcome["measurements"]
    assert len(measurements) == 2 * 1 * 1 * 4
    assert {row["timing_method"] for row in measurements} == {"cuda_event"}
    assert {row["device"] for row in measurements} == {"cuda"}
    assert outcome["run_info"]["timing_mode"] == "cuda_events"
    assert outcome["run_info"]["sanity_check"]["passed"] is True
    assert outcome["run_info"]["sanity_check"]["device"] == "cuda"
    assert all(row["elapsed_s"] > 0 for row in measurements)
