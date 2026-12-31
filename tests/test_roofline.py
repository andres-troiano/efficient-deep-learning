"""Tests for Roofline timing, speedup predictors and workload crossovers."""

import pytest

from efficient_deep_learning.projections import (
    compare_projection,
    dense_projection_counts,
    factored_projection_counts,
)
from efficient_deep_learning.roofline import (
    NOMINAL_A10_BF16,
    HardwareModel,
    arithmetic_intensity,
    attainable_throughput,
    compute_memory_workload_crossover,
    compute_time,
    estimated_time,
    flop_only_speedup,
    limiting_resource,
    memory_time,
    model_projection_timing,
    overhead_margin_s,
    predict_speedups,
    ridge_point,
    roofline_speedup,
    roofline_time,
)


def test_nominal_a10_bf16_description() -> None:
    hardware = NOMINAL_A10_BF16
    assert hardware.device == "NVIDIA A10"
    assert "BF16" in hardware.precision
    assert "dense" in hardware.precision.lower()
    assert hardware.peak_compute_flops_per_s == 125e12
    assert hardware.bandwidth_bytes_per_s == 600e9
    assert hardware.bytes_per_element == 2
    assert ridge_point(hardware) == pytest.approx(208.33333333333334)
    assert "NVIDIA A10" in hardware.label and "BF16" in hardware.label


def test_reference_bf16_timings_and_speedups() -> None:
    dense = dense_projection_counts(1024, 2048, 8192, 2)
    factored = factored_projection_counts(1024, 2048, 8192, 1536, 2)

    dense_timing = model_projection_timing(dense, NOMINAL_A10_BF16)
    factored_timing = model_projection_timing(factored, NOMINAL_A10_BF16)

    # Dense: FLOPs / 125 TFLOP/s = 274.877906944 us; bytes / 600 GB/s = 90.8766 us.
    dense_product = dense_timing.product_timings[0]
    assert dense_product.compute_time_s == pytest.approx(274.877906944e-6, rel=1e-12)
    assert dense_product.memory_time_s == pytest.approx(90.8765866667e-6, rel=1e-12)
    assert dense_product.roofline_time_s == pytest.approx(274.877906944e-6, rel=1e-12)
    assert dense_timing.limiting_resources == ("compute",)
    assert dense_timing.estimated_time_s == pytest.approx(274.877906944e-6, rel=1e-12)

    first, second = factored_timing.product_timings
    assert (first.counts.flops, first.counts.logical_bytes) == (6_442_450_944, 13_631_488)
    assert (second.counts.flops, second.counts.logical_bytes) == (
        25_769_803_776,
        45_088_768,
    )
    assert first.compute_time_s == pytest.approx(51.539607552e-6, rel=1e-12)
    assert first.memory_time_s == pytest.approx(22.7191466667e-6, rel=1e-12)
    assert second.compute_time_s == pytest.approx(206.158430208e-6, rel=1e-12)
    assert second.memory_time_s == pytest.approx(75.1479466667e-6, rel=1e-12)
    assert factored_timing.limiting_resources == ("compute", "compute")
    assert factored_timing.estimated_time_s == pytest.approx(
        51.539607552e-6 + 206.158430208e-6, rel=1e-12
    )
    assert factored_timing.estimated_time_s == pytest.approx(257.69803776e-6, rel=1e-12)

    predictions = predict_speedups(dense, factored, NOMINAL_A10_BF16)
    assert predictions.flop_only == pytest.approx(1.0666666666666667, rel=1e-12)
    assert predictions.roofline_zero_overhead == pytest.approx(
        1.0666666666666667, rel=1e-12
    )
    assert predictions.roofline_with_overhead == pytest.approx(
        predictions.roofline_zero_overhead, rel=1e-12
    )
    assert predictions.overhead_margin_s == pytest.approx(
        17.179869184e-6, rel=1e-9
    )
    assert predictions.factored_faster_at_zero_overhead
    assert predictions.factored_faster_with_overhead

    assert flop_only_speedup(dense, factored) == pytest.approx(1.0666666666666667)
    assert roofline_speedup(dense, factored, NOMINAL_A10_BF16) == pytest.approx(
        1.0666666666666667
    )
    assert overhead_margin_s(dense, factored, NOMINAL_A10_BF16) == pytest.approx(
        17.179869184e-6, rel=1e-9
    )


def test_mixed_regime_m256_requires_per_product_roofline_times() -> None:
    dense = dense_projection_counts(256, 2048, 8192, 2)
    factored = factored_projection_counts(256, 2048, 8192, 1536, 2)

    dense_timing = model_projection_timing(dense, NOMINAL_A10_BF16)
    factored_timing = model_projection_timing(factored, NOMINAL_A10_BF16)

    assert dense_timing.limiting_resources == ("compute",)
    assert factored_timing.limiting_resources == ("memory", "compute")

    first, second = factored_timing.product_timings
    assert first.compute_time_s == pytest.approx(12.884901888e-6, rel=1e-12)
    assert first.memory_time_s == pytest.approx(13.5441066667e-6, rel=1e-12)
    assert first.roofline_time_s == pytest.approx(13.5441066667e-6, rel=1e-12)
    assert second.compute_time_s == pytest.approx(51.539607552e-6, rel=1e-12)
    assert second.memory_time_s == pytest.approx(50.2442666667e-6, rel=1e-12)
    assert second.roofline_time_s == pytest.approx(51.539607552e-6, rel=1e-12)

    individual_sum = 13.5441066667e-6 + 51.539607552e-6
    assert factored_timing.estimated_time_s == pytest.approx(individual_sum, rel=1e-12)
    assert factored_timing.estimated_time_s == pytest.approx(65.0837142187e-6, rel=1e-9)

    # Applying one Roofline maximum to aggregate counts would understate the time.
    aggregate_roofline = roofline_time(factored.flops, factored.logical_bytes, NOMINAL_A10_BF16)
    assert aggregate_roofline == pytest.approx(64.42450944e-6, rel=1e-12)
    assert individual_sum > aggregate_roofline
    assert individual_sum - aggregate_roofline == pytest.approx(0.6592047787e-6, rel=1e-6)
    assert factored_timing.estimated_time_s != pytest.approx(aggregate_roofline, rel=1e-3)

    assert factored_timing.aggregate_arithmetic_intensity == pytest.approx(
        factored.arithmetic_intensity
    )
    # Aggregate arithmetic intensity is descriptive and not the timing basis.
    assert factored_timing.aggregate_arithmetic_intensity > ridge_point(NOMINAL_A10_BF16)

    dense_product = dense_timing.product_timings[0]
    assert dense_product.compute_time_s == pytest.approx(68.719476736e-6, rel=1e-12)
    assert dense_product.memory_time_s == pytest.approx(64.6621866667e-6, rel=1e-12)
    assert dense_product.compute_time_s > dense_product.memory_time_s
    assert dense_timing.estimated_time_s == pytest.approx(68.719476736e-6, rel=1e-12)
    assert dense_timing.estimated_time_s / factored_timing.estimated_time_s == pytest.approx(
        1.0558628616, rel=1e-8
    )


def test_illustrative_four_microsecond_overhead_reverses_m1_r1536() -> None:
    dense = dense_projection_counts(1, 2048, 8192, 2)
    factored = factored_projection_counts(1, 2048, 8192, 1536, 2)

    dense_nominal = model_projection_timing(dense, NOMINAL_A10_BF16).estimated_time_s
    factored_nominal = model_projection_timing(
        factored, NOMINAL_A10_BF16
    ).estimated_time_s
    assert dense_nominal == pytest.approx(55.9581866667e-6, rel=1e-12)
    assert factored_nominal == pytest.approx(52.4731733333e-6, rel=1e-12)

    predictions = predict_speedups(dense, factored, NOMINAL_A10_BF16, 0.0)
    assert predictions.roofline_zero_overhead == pytest.approx(1.0664151434, rel=1e-8)
    assert predictions.roofline_zero_overhead > 1.0
    assert predictions.overhead_margin_s == pytest.approx(3.4850133333e-6, rel=1e-9)

    reversed_predictions = predict_speedups(
        dense, factored, NOMINAL_A10_BF16, 4e-6
    )
    assert reversed_predictions.roofline_with_overhead == pytest.approx(
        0.9914840476, rel=1e-8
    )
    assert reversed_predictions.roofline_with_overhead < 1.0
    assert not reversed_predictions.factored_faster_with_overhead
    assert reversed_predictions.overhead_margin_s == pytest.approx(
        predictions.overhead_margin_s, rel=1e-12
    )

    # Every matrix product pays the overhead: dense once, factored twice.
    dense_with_overhead = model_projection_timing(dense, NOMINAL_A10_BF16, 4e-6)
    factored_with_overhead = model_projection_timing(factored, NOMINAL_A10_BF16, 4e-6)
    assert dense_with_overhead.estimated_time_s == pytest.approx(
        55.9581866667e-6 + 4e-6, rel=1e-12
    )
    assert factored_with_overhead.estimated_time_s == pytest.approx(
        52.4731733333e-6 + 8e-6, rel=1e-12
    )
    assert dense_with_overhead.estimated_time_s == pytest.approx(
        59.9581866667e-6, rel=1e-9
    )
    assert factored_with_overhead.estimated_time_s == pytest.approx(
        60.4731733333e-6, rel=1e-9
    )

    margin = predictions.overhead_margin_s
    assert roofline_speedup(dense, factored, NOMINAL_A10_BF16, margin * 0.95) > 1.0
    assert roofline_speedup(dense, factored, NOMINAL_A10_BF16, margin * 1.05) < 1.0
    assert roofline_speedup(dense, factored, NOMINAL_A10_BF16, margin) == pytest.approx(
        1.0, rel=1e-12
    )


def test_negative_margin_means_factored_is_already_slower() -> None:
    # K = N = 8, r = 6 exceeds the threshold: factored traffic is larger.
    dense = dense_projection_counts(1, 8, 8, 2)
    factored = factored_projection_counts(1, 8, 8, 6, 2)
    dense_time = 160 / 600e9
    factored_time = (124 + 124) / 600e9

    assert model_projection_timing(dense, NOMINAL_A10_BF16).estimated_time_s == pytest.approx(
        dense_time, rel=1e-12
    )
    assert model_projection_timing(
        factored, NOMINAL_A10_BF16
    ).estimated_time_s == pytest.approx(factored_time, rel=1e-12)
    margin = overhead_margin_s(dense, factored, NOMINAL_A10_BF16)
    assert margin == pytest.approx(dense_time - factored_time, rel=1e-12)
    assert margin < 0

    predictions = predict_speedups(dense, factored, NOMINAL_A10_BF16, 0.0)
    assert predictions.flop_only == pytest.approx(128 / 192)
    assert predictions.roofline_zero_overhead == pytest.approx(160 / 248)
    assert predictions.roofline_with_overhead < 1.0
    assert not predictions.factored_faster_at_zero_overhead
    assert not predictions.factored_faster_with_overhead
    # Adding per-product overhead makes the factored path even less attractive.
    assert roofline_speedup(dense, factored, NOMINAL_A10_BF16, 1e-6) < (
        predictions.roofline_with_overhead
    )


def test_strict_speedup_flag_is_false_at_exact_tie() -> None:
    # M=4 is the logical-traffic crossover for K=N=4, r=1, so both paths move
    # the same 96 bytes. With power-of-two bandwidth and a huge compute roof,
    # both nominal Roofline times are exactly equal.
    hardware = HardwareModel(
        device="Example",
        precision="Test",
        bytes_per_element=2,
        peak_compute_flops_per_s=1e30,
        bandwidth_bytes_per_s=2.0**40,
    )
    dense = dense_projection_counts(4, 4, 4, 2)
    factored = factored_projection_counts(4, 4, 4, 1, 2)
    assert dense.logical_bytes == factored.logical_bytes == 96
    predictions = predict_speedups(dense, factored, hardware, 0.0)
    assert predictions.flop_only == pytest.approx(2.0)
    assert predictions.roofline_zero_overhead == 1.0
    assert not predictions.factored_faster_at_zero_overhead
    assert not predictions.factored_faster_with_overhead
    assert predictions.overhead_margin_s == 0.0


def test_constituent_roofline_quantities_and_tie_convention() -> None:
    # Ridge point = 1000 / 100 = 10 FLOPs/byte.
    hardware = HardwareModel(
        device="Example",
        precision="FP32",
        bytes_per_element=4,
        peak_compute_flops_per_s=1000.0,
        bandwidth_bytes_per_s=100.0,
    )
    assert ridge_point(hardware) == 10.0
    assert arithmetic_intensity(1000.0, 100.0) == 10.0

    # Exactly at the ridge: compute time and memory time are equal.
    assert compute_time(1000.0, hardware) == 1.0
    assert memory_time(100.0, hardware) == 1.0
    assert roofline_time(1000.0, 100.0, hardware) == 1.0
    assert limiting_resource(1000.0, 100.0, hardware) == "compute"
    assert attainable_throughput(1000.0, 100.0, hardware) == 1000.0

    # Below the ridge: memory-bound, throughput = AI * bandwidth.
    assert compute_time(10.0, hardware) == 0.01
    assert memory_time(100.0, hardware) == 1.0
    assert roofline_time(10.0, 100.0, hardware) == 1.0
    assert limiting_resource(10.0, 100.0, hardware) == "memory"
    assert attainable_throughput(10.0, 100.0, hardware) == pytest.approx(10.0)
    assert attainable_throughput(10.0, 100.0, hardware) < hardware.peak_compute_flops_per_s

    # Above the ridge: compute-bound, throughput capped at peak compute.
    assert compute_time(1000.0, hardware) == 1.0
    assert memory_time(10.0, hardware) == 0.1
    assert limiting_resource(1000.0, 10.0, hardware) == "compute"
    assert attainable_throughput(1000.0, 10.0, hardware) == 1000.0

    assert estimated_time(1000.0, 100.0, hardware, 2.5) == 3.5
    assert estimated_time(10.0, 100.0, hardware, 2.5) == 3.5
    assert estimated_time(10.0, 100.0, hardware) == 1.0


def test_a10_attainable_throughput_for_decode_and_prefill() -> None:
    dense_decode = dense_projection_counts(1, 2048, 8192, 2)
    dense_prefill = dense_projection_counts(1024, 2048, 8192, 2)
    product_decode = dense_decode.products[0]
    product_prefill = dense_prefill.products[0]

    decode_throughput = attainable_throughput(
        product_decode.flops, product_decode.logical_bytes, NOMINAL_A10_BF16
    )
    prefill_throughput = attainable_throughput(
        product_prefill.flops, product_prefill.logical_bytes, NOMINAL_A10_BF16
    )
    assert decode_throughput == pytest.approx(
        product_decode.arithmetic_intensity * 600e9, rel=1e-12
    )
    assert decode_throughput < 125e12
    assert prefill_throughput == 125e12
    assert limiting_resource(
        product_decode.flops, product_decode.logical_bytes, NOMINAL_A10_BF16
    ) == "memory"
    assert limiting_resource(
        product_prefill.flops, product_prefill.logical_bytes, NOMINAL_A10_BF16
    ) == "compute"


def test_workload_crossover_matches_ridge_point_and_regime_switch() -> None:
    expected = (2 * 125e12 * 2048 * 8192) / (
        2 * 2048 * 8192 * 600e9 - 2 * 125e12 * (2048 + 8192)
    )
    crossover = compute_memory_workload_crossover(2048, 8192, NOMINAL_A10_BF16)
    assert crossover is not None
    assert crossover == pytest.approx(expected, rel=1e-12)
    assert crossover == pytest.approx(238.6835112582164, rel=1e-12)

    below = dense_projection_counts(int(crossover), 2048, 8192, 2).products[0]
    above = dense_projection_counts(int(crossover) + 1, 2048, 8192, 2).products[0]
    assert limiting_resource(below.flops, below.logical_bytes, NOMINAL_A10_BF16) == "memory"
    assert limiting_resource(above.flops, above.logical_bytes, NOMINAL_A10_BF16) == "compute"

    # At the continuous crossover, compute time equals memory time.
    m = crossover
    flops = 2.0 * m * 2048 * 8192
    logical_bytes = 2.0 * (m * 2048 + 2048 * 8192 + m * 8192)
    assert compute_time(flops, NOMINAL_A10_BF16) == pytest.approx(
        memory_time(logical_bytes, NOMINAL_A10_BF16), rel=1e-12
    )
    assert arithmetic_intensity(flops, logical_bytes) == pytest.approx(
        ridge_point(NOMINAL_A10_BF16), rel=1e-12
    )

    # Individual factored products cross at their own workloads.
    assert compute_memory_workload_crossover(2048, 1536, NOMINAL_A10_BF16) == pytest.approx(
        273.1735078608522, rel=1e-9
    )
    assert compute_memory_workload_crossover(1536, 8192, NOMINAL_A10_BF16) == pytest.approx(
        248.33071960939648, rel=1e-9
    )


@pytest.mark.parametrize(
    "bpe,expected",
    [
        (1, 111.23905533708475),
        (2, 238.6835112582164),
        (4, 558.7689621303067),
    ],
)
def test_workload_crossover_general_bytes_per_element(bpe: int, expected: float) -> None:
    hardware = HardwareModel(
        device="Example",
        precision=f"{bpe}-byte",
        bytes_per_element=bpe,
        peak_compute_flops_per_s=125e12,
        bandwidth_bytes_per_s=600e9,
    )
    crossover = compute_memory_workload_crossover(2048, 8192, hardware)
    assert crossover == pytest.approx(expected, rel=1e-12)
    assert crossover is not None

    below = dense_projection_counts(int(crossover), 2048, 8192, bpe).products[0]
    above = dense_projection_counts(int(crossover) + 1, 2048, 8192, bpe).products[0]
    assert limiting_resource(below.flops, below.logical_bytes, hardware) == "memory"
    assert limiting_resource(above.flops, above.logical_bytes, hardware) == "compute"


def test_workload_crossover_returns_none_when_denominator_not_positive() -> None:
    # K = N = 8, b = 2: asymptotic AI is 2*K*N/(b*(K+N)) = 4 FLOPs/byte.
    # Ridge = 4 exactly: denominator zero, AI approaches the ridge from below.
    hardware_at_asymptote = HardwareModel(
        device="Example",
        precision="Exact asymptote",
        bytes_per_element=2,
        peak_compute_flops_per_s=4e12,
        bandwidth_bytes_per_s=1e12,
    )
    assert ridge_point(hardware_at_asymptote) == 4.0
    assert compute_memory_workload_crossover(8, 8, hardware_at_asymptote) is None
    for m in (1.0, 10.0, 1e3, 1e9):
        flops = 2.0 * m * 8 * 8
        logical_bytes = 2.0 * (m * 8 + 64 + m * 8)
        assert limiting_resource(flops, logical_bytes, hardware_at_asymptote) == "memory"

    # Ridge above the asymptote: denominator negative, always memory-bound.
    hardware_high_ridge = HardwareModel(
        device="Example",
        precision="High ridge",
        bytes_per_element=2,
        peak_compute_flops_per_s=10e12,
        bandwidth_bytes_per_s=1e12,
    )
    assert compute_memory_workload_crossover(8, 8, hardware_high_ridge) is None
    for m in (1.0, 10.0, 1e6, 1e12):
        flops = 2.0 * m * 8 * 8
        logical_bytes = 2.0 * (m * 8 + 64 + m * 8)
        assert limiting_resource(flops, logical_bytes, hardware_high_ridge) == "memory"

    # A 64 x 64 product has asymptotic AI 32 FLOPs/byte, far below the A10 ridge.
    assert compute_memory_workload_crossover(64, 64, NOMINAL_A10_BF16) is None
    # A large enough product does have a finite positive crossover on the A10.
    assert compute_memory_workload_crossover(512, 512, NOMINAL_A10_BF16) == pytest.approx(
        (2 * 125e12 * 512 * 512) / (2 * 512 * 512 * 600e9 - 2 * 125e12 * 1024),
        rel=1e-12,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"peak_compute_flops_per_s": 0.0},
        {"peak_compute_flops_per_s": -1.0},
        {"peak_compute_flops_per_s": float("nan")},
        {"peak_compute_flops_per_s": float("inf")},
        {"bandwidth_bytes_per_s": 0.0},
        {"bandwidth_bytes_per_s": -2.0},
        {"bandwidth_bytes_per_s": float("nan")},
        {"bytes_per_element": 0.0},
        {"bytes_per_element": -2.0},
        {"bytes_per_element": float("inf")},
    ],
)
def test_invalid_hardware_rates_are_rejected(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "device": "Example",
        "precision": "Test",
        "bytes_per_element": 2,
        "peak_compute_flops_per_s": 100.0,
        "bandwidth_bytes_per_s": 10.0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        HardwareModel(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["device", "precision"])
@pytest.mark.parametrize("bad", ["", "   ", None, 3])
def test_invalid_hardware_labels_are_rejected(field: str, bad: object) -> None:
    base: dict[str, object] = {
        "device": "Example",
        "precision": "Test",
        "bytes_per_element": 2,
        "peak_compute_flops_per_s": 100.0,
        "bandwidth_bytes_per_s": 10.0,
    }
    base[field] = bad
    with pytest.raises(ValueError):
        HardwareModel(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [-1e-6, float("nan"), float("inf")])
def test_invalid_fixed_overhead_values_are_rejected(bad: float) -> None:
    dense = dense_projection_counts(1, 8, 8, 2)
    with pytest.raises(ValueError, match="fixed_overhead_s"):
        model_projection_timing(dense, NOMINAL_A10_BF16, bad)
    with pytest.raises(ValueError, match="fixed_overhead_s"):
        estimated_time(100.0, 10.0, NOMINAL_A10_BF16, bad)


@pytest.mark.parametrize("bad", [True, "0.001", None])
def test_invalid_fixed_overhead_types_are_rejected(bad: object) -> None:
    dense = dense_projection_counts(1, 8, 8, 2)
    with pytest.raises(TypeError, match="fixed_overhead_s"):
        model_projection_timing(dense, NOMINAL_A10_BF16, bad)  # type: ignore[arg-type]


def test_timing_validation_checks_types_and_precision() -> None:
    dense = dense_projection_counts(4, 8, 8, 2)
    fp32_hardware = HardwareModel(
        device="Example",
        precision="FP32",
        bytes_per_element=4,
        peak_compute_flops_per_s=100.0,
        bandwidth_bytes_per_s=10.0,
    )
    with pytest.raises(ValueError, match="bytes_per_element"):
        model_projection_timing(dense, fp32_hardware)
    with pytest.raises(TypeError, match="HardwareModel"):
        model_projection_timing(dense, "not hardware")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ProjectionCounts"):
        model_projection_timing("not counts", NOMINAL_A10_BF16)  # type: ignore[arg-type]


def test_speedup_pair_validation() -> None:
    dense = dense_projection_counts(4, 8, 8, 2)
    factored = factored_projection_counts(4, 8, 8, 4, 2)

    with pytest.raises(ValueError, match="dense counts"):
        flop_only_speedup(factored, factored)
    with pytest.raises(ValueError, match="factored counts"):
        flop_only_speedup(dense, dense)
    with pytest.raises(ValueError, match="share M, K and N"):
        flop_only_speedup(dense, factored_projection_counts(5, 8, 8, 4, 2))
    with pytest.raises(ValueError, match="share bytes_per_element"):
        flop_only_speedup(dense, factored_projection_counts(4, 8, 8, 4, 4))
    with pytest.raises(TypeError, match="ProjectionCounts"):
        roofline_speedup(dense, "not counts", NOMINAL_A10_BF16)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="bytes_per_element"):
        roofline_speedup(dense, factored, HardwareModel(
            device="Example",
            precision="FP32",
            bytes_per_element=4,
            peak_compute_flops_per_s=100.0,
            bandwidth_bytes_per_s=10.0,
        ))

    with pytest.raises(ValueError, match="in_features"):
        compute_memory_workload_crossover(0, 8, NOMINAL_A10_BF16)
    with pytest.raises(TypeError, match="HardwareModel"):
        compute_memory_workload_crossover(8, 8, "not hardware")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="flops"):
        arithmetic_intensity("1", 2)
    with pytest.raises(ValueError, match="logical_bytes"):
        arithmetic_intensity(1, 0)


def test_diagnostic_configurations_predict_opposite_directions_at_rank_1600() -> None:
    expected = {
        (224, 512): 2.45570,
        (256, 512): 2.53688,
        (224, 1600): 0.98332,
        (256, 1600): 1.01472,
    }
    for (rows, rank), reference in expected.items():
        dense = dense_projection_counts(rows, 2048, 8192, 2)
        factored = factored_projection_counts(rows, 2048, 8192, rank, 2)
        predictions = predict_speedups(dense, factored, NOMINAL_A10_BF16)
        assert predictions.roofline_zero_overhead == pytest.approx(reference, abs=1e-5)

    # FLOP-only speedups are rank-specific: 3.2 at r=512 and 1.024 at r=1600.
    for rows in (224, 256):
        dense = dense_projection_counts(rows, 2048, 8192, 2)
        assert flop_only_speedup(
            dense, factored_projection_counts(rows, 2048, 8192, 512, 2)
        ) == pytest.approx(3.2, rel=1e-12)
        assert flop_only_speedup(
            dense, factored_projection_counts(rows, 2048, 8192, 1600, 2)
        ) == pytest.approx(1.024, rel=1e-12)

    dense_224 = dense_projection_counts(224, 2048, 8192, 2)
    dense_256 = dense_projection_counts(256, 2048, 8192, 2)
    factored_224 = factored_projection_counts(224, 2048, 8192, 1600, 2)
    factored_256 = factored_projection_counts(256, 2048, 8192, 1600, 2)

    assert model_projection_timing(dense_224, NOMINAL_A10_BF16).limiting_resources == ("memory",)
    assert model_projection_timing(dense_256, NOMINAL_A10_BF16).limiting_resources == ("compute",)
    assert model_projection_timing(factored_224, NOMINAL_A10_BF16).limiting_resources == (
        "memory",
        "memory",
    )
    assert model_projection_timing(factored_256, NOMINAL_A10_BF16).limiting_resources == (
        "memory",
        "compute",
    )

    predictions_224 = predict_speedups(dense_224, factored_224, NOMINAL_A10_BF16)
    predictions_256 = predict_speedups(dense_256, factored_256, NOMINAL_A10_BF16)

    # M=224: FLOP-only predicts a gain (1.024 > 1) while the nominal Roofline
    # predicts a loss (0.98332 < 1) because logical traffic is 1.70% higher.
    assert predictions_224.flop_only == pytest.approx(1.024)
    assert predictions_224.roofline_zero_overhead == pytest.approx(0.98332, abs=1e-5)
    assert predictions_224.roofline_zero_overhead < 1.0 < predictions_224.flop_only
    assert not predictions_224.factored_faster_at_zero_overhead
    assert overhead_margin_s(dense_224, factored_224, NOMINAL_A10_BF16) < 0

    # M=256: the same rank is predicted to help (1.01472 > 1) but by much less
    # than FLOP-only claims, and its nominal margin is under one microsecond.
    assert predictions_256.roofline_zero_overhead == pytest.approx(1.01472, abs=1e-5)
    assert predictions_256.flop_only == pytest.approx(1.024)
    assert 1.0 < predictions_256.roofline_zero_overhead < predictions_256.flop_only
    assert predictions_256.factored_faster_at_zero_overhead
    assert overhead_margin_s(dense_256, factored_256, NOMINAL_A10_BF16) == pytest.approx(
        0.9968e-6, abs=1e-9
    )

    # Logical traffic is higher for r=1600 at both workloads (crossover is 122.88).
    assert compare_projection(224, 2048, 8192, 1600, 2).logical_traffic_reduction.relative < 0
    assert compare_projection(256, 2048, 8192, 1600, 2).logical_traffic_reduction.relative < 0
    assert compare_projection(1, 2048, 8192, 1600, 2).logical_traffic_workload_crossover == pytest.approx(
        122.88
    )

    dense_crossing = compute_memory_workload_crossover(2048, 8192, NOMINAL_A10_BF16)
    assert dense_crossing is not None and 224.0 < dense_crossing < 256.0
    second_crossing = compute_memory_workload_crossover(1600, 8192, NOMINAL_A10_BF16)
    first_crossing = compute_memory_workload_crossover(2048, 1600, NOMINAL_A10_BF16)
    assert second_crossing is not None and first_crossing is not None
    assert second_crossing < 256.0 < first_crossing


def test_rank_512_non_monotonic_speedup_and_four_nominal_regimes() -> None:
    k, n, rank, bpe = 2048, 8192, 512, 2
    dense_crossing = compute_memory_workload_crossover(k, n, NOMINAL_A10_BF16)
    first_crossing = compute_memory_workload_crossover(k, rank, NOMINAL_A10_BF16)
    second_crossing = compute_memory_workload_crossover(rank, n, NOMINAL_A10_BF16)
    assert dense_crossing is not None and first_crossing is not None and second_crossing is not None
    assert dense_crossing == pytest.approx(238.6835112582164, rel=1e-12)
    assert second_crossing == pytest.approx(366.9987814493585, rel=1e-9)
    assert first_crossing == pytest.approx(423.981450811527, rel=1e-9)
    assert dense_crossing < second_crossing < first_crossing

    # Four regimes, in order: all memory; dense compute / both factors memory;
    # dense and second factor compute / first factor memory; all compute.
    regimes = {
        1: (("memory",), ("memory", "memory")),
        300: (("compute",), ("memory", "memory")),
        400: (("compute",), ("memory", "compute")),
        424: (("compute",), ("compute", "compute")),
        2048: (("compute",), ("compute", "compute")),
    }
    for rows, (dense_resources, factored_resources) in regimes.items():
        dense_timing = model_projection_timing(
            dense_projection_counts(rows, k, n, bpe), NOMINAL_A10_BF16
        )
        factored_timing = model_projection_timing(
            factored_projection_counts(rows, k, n, rank, bpe), NOMINAL_A10_BF16
        )
        assert dense_timing.limiting_resources == dense_resources
        assert factored_timing.limiting_resources == factored_resources

    def speedup(rows: int) -> float:
        return predict_speedups(
            dense_projection_counts(rows, k, n, bpe),
            factored_projection_counts(rows, k, n, rank, bpe),
            NOMINAL_A10_BF16,
        ).roofline_zero_overhead

    # Decreasing while all products are memory-bound.
    decreasing = [speedup(rows) for rows in (1, 50, 100, 200, 238)]
    assert all(a > b for a, b in zip(decreasing, decreasing[1:]))

    # Minimum at the dense ridge crossing (continuous value and integer grid).
    assert speedup(238) < speedup(239)
    dense_time = roofline_time(
        2.0 * dense_crossing * k * n,
        bpe * (dense_crossing * k + k * n + dense_crossing * n),
        NOMINAL_A10_BF16,
    )
    first_time = roofline_time(
        2.0 * dense_crossing * k * rank,
        bpe * (dense_crossing * k + k * rank + dense_crossing * rank),
        NOMINAL_A10_BF16,
    )
    second_time = roofline_time(
        2.0 * dense_crossing * rank * n,
        bpe * (dense_crossing * rank + rank * n + dense_crossing * n),
        NOMINAL_A10_BF16,
    )
    assert dense_time / (first_time + second_time) == pytest.approx(
        2.423444577979107, rel=1e-9
    )

    # Increasing through the remaining mixed regimes up to the FLOP-only plateau.
    increasing = [speedup(rows) for rows in (239, 300, 367, 368, 400, 423, 424)]
    assert all(a < b for a, b in zip(increasing, increasing[1:]))
    flop_limit = k * n / (rank * (k + n))
    assert flop_limit == pytest.approx(3.2)
    for rows in (424, 512, 2048):
        assert speedup(rows) == pytest.approx(flop_limit, rel=1e-12)

    # Small-M limit approaches the same FLOP-only value for a different reason:
    # weight-dominated logical traffic has ratio KN / (r(K+N)).
    assert speedup(1) == pytest.approx(3.195089, abs=1e-6)
    assert speedup(1) < flop_limit
    assert k * n / (rank * (k + n)) == pytest.approx(flop_limit)
