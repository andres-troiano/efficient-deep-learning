"""Tests for exact projection counts, reductions and break-even thresholds."""

import math

import pytest

from efficient_deep_learning.projections import (
    arithmetic_break_even_rank,
    compare_projection,
    dense_projection_counts,
    factored_projection_counts,
    largest_strict_improvement_rank,
    logical_traffic_break_even_rank,
    logical_traffic_workload_crossover,
    matrix_product_counts,
    reduction,
    strictly_improves,
    weight_break_even_rank,
)

MIB = 1024 * 1024


def test_reference_bf16_configuration() -> None:
    comparison = compare_projection(1024, 2048, 8192, 1536, 2)
    dense = comparison.dense
    factored = comparison.factored

    assert dense.rank is None and not dense.is_factored
    assert factored.rank == 1536 and factored.is_factored
    assert len(dense.products) == 1
    assert len(factored.products) == 2

    assert dense.weight_elements == 16_777_216
    assert factored.weight_elements == 15_728_640
    assert dense.weight_bytes == 32 * MIB
    assert factored.weight_bytes == 30 * MIB

    assert dense.flops == 34_359_738_368
    assert factored.flops == 32_212_254_720
    assert dense.logical_bytes == 52 * MIB
    assert factored.logical_bytes == 56 * MIB
    assert comparison.intermediate_write_read_bytes == 6 * MIB

    assert comparison.weight_reduction.relative == pytest.approx(0.0625)
    assert comparison.weight_reduction.absolute == 1_048_576
    assert comparison.flop_reduction.relative == pytest.approx(0.0625)
    assert comparison.flop_reduction.absolute == 2_147_483_648
    assert comparison.logical_traffic_reduction.absolute == -4 * MIB
    assert comparison.logical_traffic_reduction.relative == pytest.approx(-4 / 52)

    assert comparison.weight_break_even_rank == pytest.approx(1638.4)
    assert comparison.arithmetic_break_even_rank == pytest.approx(1638.4)
    assert comparison.logical_traffic_break_even_rank == pytest.approx(4096 / 3)
    assert comparison.logical_traffic_workload_crossover == pytest.approx(1024 / 3)

    assert dense.arithmetic_intensity == pytest.approx(630.1538461538462)
    assert factored.arithmetic_intensity == pytest.approx(
        32_212_254_720 / 58_720_256
    )


def test_hand_calculated_small_fp32_example() -> None:
    # M=3, K=4, N=5, r=2, b=4 worked out by hand.
    comparison = compare_projection(3, 4, 5, 2, 4)
    dense = comparison.dense
    factored = comparison.factored

    assert (dense.weight_elements, dense.weight_bytes) == (20, 80)
    assert dense.flops == 120
    assert dense.logical_elements == 12 + 20 + 15 == 47
    assert dense.logical_bytes == 4 * 47 == 188

    assert (factored.weight_elements, factored.weight_bytes) == (18, 72)
    assert factored.flops == 108
    assert factored.logical_elements == 12 + 18 + 15 + 12 == 57
    assert factored.logical_bytes == 4 * 57 == 228

    first, second = factored.products
    assert (
        first.rows,
        first.inner,
        first.cols,
        first.input_elements,
        first.weight_elements,
        first.output_elements,
        first.logical_elements,
        first.logical_bytes,
        first.flops,
    ) == (3, 4, 2, 12, 8, 6, 26, 104, 48)
    assert (
        second.rows,
        second.inner,
        second.cols,
        second.input_elements,
        second.weight_elements,
        second.output_elements,
        second.logical_elements,
        second.logical_bytes,
        second.flops,
    ) == (3, 2, 5, 6, 10, 15, 31, 124, 60)

    assert comparison.weight_reduction.absolute == 2
    assert comparison.weight_reduction.relative == pytest.approx(0.1)
    assert comparison.flop_reduction.absolute == 12
    assert comparison.flop_reduction.relative == pytest.approx(0.1)
    assert comparison.logical_traffic_reduction.absolute == -40
    assert comparison.logical_traffic_reduction.relative == pytest.approx(-40 / 188)

    assert comparison.arithmetic_break_even_rank == pytest.approx(20 / 9)
    assert comparison.logical_traffic_break_even_rank == pytest.approx(20 / 15)
    assert comparison.logical_traffic_workload_crossover == pytest.approx(0.5)


def test_fp32_and_int8_configurations() -> None:
    fp32 = compare_projection(16, 64, 128, 32, 4)
    assert fp32.dense.weight_bytes == 4 * 64 * 128 == 32_768
    assert fp32.factored.weight_bytes == 4 * 32 * 192 == 24_576
    assert fp32.dense.logical_bytes == 4 * (1024 + 8192 + 2048) == 45_056
    assert fp32.factored.logical_bytes == 4 * (1024 + 6144 + 2048 + 1024) == 40_960
    assert fp32.flop_reduction.relative == pytest.approx(0.25)
    assert fp32.logical_traffic_reduction.absolute == 4096
    assert fp32.logical_traffic_reduction.relative == pytest.approx(4096 / 45_056)

    int8 = compare_projection(8, 32, 64, 16, 1)
    assert int8.dense.logical_bytes == int8.dense.logical_elements
    assert int8.factored.logical_bytes == int8.factored.logical_elements
    assert int8.dense.weight_bytes == 32 * 64
    assert int8.factored.weight_bytes == 16 * (32 + 64)


def test_sub_byte_element_size_produces_fractional_bytes() -> None:
    dense = dense_projection_counts(1, 8, 8, 0.5)
    assert dense.weight_elements == 64
    assert dense.weight_bytes == 32.0
    assert dense.logical_bytes == 0.5 * (8 + 64 + 8) == 40.0
    factored = factored_projection_counts(1, 8, 8, 4, 0.5)
    assert factored.weight_bytes == pytest.approx(0.5 * 4 * 16)
    assert factored.logical_bytes == pytest.approx(0.5 * (8 + 4 * 16 + 8 + 2 * 1 * 4))


@pytest.mark.parametrize(
    "rows,in_features,out_features,rank,bpe",
    [
        (1, 2048, 8192, 512, 2),
        (8, 2048, 8192, 1536, 2),
        (128, 2048, 8192, 1024, 2),
        (7, 13, 11, 5, 4),
        (3, 4, 5, 2, 4),
        (5, 16, 32, 16, 1),
        (4, 12, 10, 3, 0.5),
    ],
)
def test_factored_totals_equal_sum_of_products(
    rows: int, in_features: int, out_features: int, rank: int, bpe: int | float
) -> None:
    factored = factored_projection_counts(rows, in_features, out_features, rank, bpe)
    first, second = factored.products

    assert factored.flops == first.flops + second.flops
    assert factored.weight_elements == first.weight_elements + second.weight_elements
    assert factored.logical_elements == (
        first.logical_elements + second.logical_elements
    )
    assert factored.logical_bytes == first.logical_bytes + second.logical_bytes
    assert factored.weight_bytes == (first.weight_elements + second.weight_elements) * bpe

    assert factored.weight_elements == rank * (in_features + out_features)
    assert factored.flops == 2 * rows * rank * (in_features + out_features)
    assert factored.logical_bytes == bpe * (
        rows * in_features
        + rank * (in_features + out_features)
        + rows * out_features
        + 2 * rows * rank
    )

    assert first == matrix_product_counts(rows, in_features, rank, bpe)
    assert second == matrix_product_counts(rows, rank, out_features, bpe)
    assert first.input_elements == rows * in_features
    assert first.output_elements == second.input_elements == rows * rank
    assert second.output_elements == rows * out_features
    assert first.weight_elements == in_features * rank
    assert second.weight_elements == rank * out_features
    # Product 1 writes and product 2 reads the same M x r intermediate.
    assert first.output_elements + second.input_elements == 2 * rows * rank


def test_dense_counts_match_closed_forms() -> None:
    dense = dense_projection_counts(13, 17, 19, 4)
    assert dense.rank is None
    assert dense.weight_elements == 17 * 19
    assert dense.weight_bytes == 4 * 17 * 19
    assert dense.flops == 2 * 13 * 17 * 19
    assert dense.logical_bytes == 4 * (13 * 17 + 17 * 19 + 13 * 19)
    product = dense.products[0]
    assert product.rows == 13 and product.inner == 17 and product.cols == 19
    assert product.arithmetic_intensity == pytest.approx(dense.flops / dense.logical_bytes)


def test_negative_savings_are_preserved() -> None:
    # K = N = 8 has weight/FLOP threshold 4; r = 6 is larger than dense.
    comparison = compare_projection(10, 8, 8, 6, 2)
    assert comparison.dense.weight_elements == 64
    assert comparison.factored.weight_elements == 96
    assert comparison.weight_reduction.absolute == -32
    assert comparison.weight_reduction.relative == pytest.approx(-0.5)

    assert comparison.dense.flops == 1280
    assert comparison.factored.flops == 1920
    assert comparison.flop_reduction.absolute == -640
    assert comparison.flop_reduction.relative == pytest.approx(-0.5)

    assert comparison.dense.logical_elements == 80 + 64 + 80 == 224
    assert comparison.factored.logical_elements == 80 + 96 + 80 + 120 == 376
    assert comparison.logical_traffic_reduction.absolute == -304
    assert comparison.logical_traffic_reduction.relative == pytest.approx(-152 / 224)

    assert comparison.logical_traffic_workload_crossover is None
    assert not strictly_improves(6, comparison.arithmetic_break_even_rank)


def test_reduction_is_signed_and_checked() -> None:
    assert reduction(100, 80).absolute == 20
    assert reduction(100, 80).relative == pytest.approx(0.2)
    assert reduction(100, 125).absolute == -25
    assert reduction(100, 125).relative == pytest.approx(-0.25)
    assert reduction(100, 0).relative == pytest.approx(1.0)
    with pytest.raises(ValueError, match="dense"):
        reduction(0, 10)
    with pytest.raises(ValueError, match="factored"):
        reduction(10, -1)
    with pytest.raises(TypeError, match="dense"):
        reduction(True, 10)


def test_strict_improvement_uses_integer_ranks_below_threshold() -> None:
    threshold = 1638.4
    assert strictly_improves(1638, threshold)
    assert not strictly_improves(1639, threshold)
    assert largest_strict_improvement_rank(threshold) == 1638

    # At an integer threshold, equality gives zero reduction and is not strict.
    assert strictly_improves(1, 2.0)
    assert not strictly_improves(2, 2.0)
    assert largest_strict_improvement_rank(2.0) == 1
    assert largest_strict_improvement_rank(0.5) == 0

    with pytest.raises(ValueError, match="break_even_rank"):
        strictly_improves(1, 0.0)
    with pytest.raises(TypeError, match="rank"):
        strictly_improves(1.5, threshold)


def test_exact_weight_and_flop_break_even_has_zero_reduction() -> None:
    # K = N = 4 gives threshold 2; r = 2 sits exactly on it.
    comparison = compare_projection(5, 4, 4, 2, 2)
    assert comparison.weight_break_even_rank == 2.0
    assert comparison.arithmetic_break_even_rank == 2.0
    assert comparison.dense.weight_elements == comparison.factored.weight_elements == 16
    assert comparison.dense.flops == comparison.factored.flops == 160
    assert comparison.weight_reduction.absolute == 0
    assert comparison.weight_reduction.relative == 0.0
    assert comparison.flop_reduction.absolute == 0
    assert comparison.flop_reduction.relative == 0.0

    # Traffic still gets worse: r=2 exceeds K*N/(K+N+2M) = 16/18.
    assert comparison.logical_traffic_break_even_rank == pytest.approx(16 / 18)
    assert comparison.dense.logical_bytes == 2 * (20 + 16 + 20) == 112
    assert comparison.factored.logical_bytes == 2 * (20 + 16 + 20 + 20) == 152
    assert comparison.logical_traffic_reduction.relative < 0
    assert not strictly_improves(2, comparison.weight_break_even_rank)

    # K*N == r*(K+N) gives M* = 0, which is not a positive crossover.
    assert logical_traffic_workload_crossover(4, 4, 2) is None


def test_logical_traffic_threshold_separates_integer_ranks() -> None:
    rows, in_features, out_features, bpe = 1024, 2048, 8192, 2
    threshold = logical_traffic_break_even_rank(rows, in_features, out_features)
    assert threshold == pytest.approx(4096 / 3)

    below = compare_projection(rows, in_features, out_features, 1365, bpe)
    above = compare_projection(rows, in_features, out_features, 1366, bpe)

    assert below.factored.logical_bytes < below.dense.logical_bytes
    assert above.factored.logical_bytes > above.dense.logical_bytes
    assert below.logical_traffic_reduction.absolute > 0
    assert above.logical_traffic_reduction.absolute < 0
    assert largest_strict_improvement_rank(threshold) == 1365
    # Both ranks are below the weight/FLOP threshold of 1638.4.
    assert above.weight_reduction.absolute > 0
    assert above.flop_reduction.relative == pytest.approx(
        1 - 1366 * (2048 + 8192) / (2048 * 8192)
    )
    assert above.flop_reduction.relative > 0


def test_thresholds_are_independent_of_workload_or_dtype_where_expected() -> None:
    assert arithmetic_break_even_rank(2048, 8192) == pytest.approx(1638.4)
    assert weight_break_even_rank(2048, 8192) == pytest.approx(1638.4)
    assert logical_traffic_break_even_rank(1, 2048, 8192) > logical_traffic_break_even_rank(
        1024, 2048, 8192
    )
    # Bytes per element cancels from both logical-traffic thresholds.
    first = compare_projection(512, 2048, 8192, 1024, 1)
    second = compare_projection(512, 2048, 8192, 1024, 4)
    assert first.logical_traffic_break_even_rank == pytest.approx(
        second.logical_traffic_break_even_rank
    )
    assert first.logical_traffic_workload_crossover == pytest.approx(
        second.logical_traffic_workload_crossover
    )


def test_logical_traffic_workload_crossover_changes_sign() -> None:
    in_features, out_features, rank, bpe = 2048, 8192, 1536, 2
    crossover = logical_traffic_workload_crossover(in_features, out_features, rank)
    assert crossover == pytest.approx(1024 / 3)

    below = compare_projection(
        math.floor(crossover), in_features, out_features, rank, bpe
    )
    above = compare_projection(
        math.ceil(crossover), in_features, out_features, rank, bpe
    )
    assert below.factored.logical_bytes < below.dense.logical_bytes
    assert above.factored.logical_bytes > above.dense.logical_bytes
    assert above.logical_traffic_workload_crossover == pytest.approx(crossover)

    # Rank above the weight/FLOP threshold: no positive crossover.
    assert logical_traffic_workload_crossover(in_features, out_features, 2000) is None
    # A positive crossover can lie below one row.
    assert logical_traffic_workload_crossover(1000, 1001, 500) == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "4", None])
def test_invalid_dimensions_are_rejected(bad: object) -> None:
    functions = (
        lambda value: dense_projection_counts(value, 8, 8, 2),
        lambda value: dense_projection_counts(4, value, 8, 2),
        lambda value: dense_projection_counts(4, 8, value, 2),
        lambda value: factored_projection_counts(4, 8, 8, value, 2),
        lambda value: matrix_product_counts(4, value, 8, 2),
        lambda value: logical_traffic_break_even_rank(value, 8, 8),
        lambda value: logical_traffic_workload_crossover(8, 8, value),
        lambda value: weight_break_even_rank(value, 8),
        lambda value: arithmetic_break_even_rank(8, value),
    )
    for call in functions:
        with pytest.raises((TypeError, ValueError)):
            call(bad)


def test_error_messages_identify_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="rows must be an integer"):
        dense_projection_counts(2.5, 8, 8, 2)
    with pytest.raises(ValueError, match="rows must be at least 1"):
        dense_projection_counts(0, 8, 8, 2)
    with pytest.raises(TypeError, match="rank must be an integer"):
        factored_projection_counts(4, 8, 8, True, 2)
    with pytest.raises(ValueError, match="rank must be at least 1"):
        factored_projection_counts(4, 8, 8, 0, 2)
    with pytest.raises(ValueError, match=r"rank must satisfy 1 <= rank <= min"):
        factored_projection_counts(4, 8, 16, 9, 2)
    with pytest.raises(ValueError, match=r"rank must satisfy 1 <= rank <= min"):
        logical_traffic_workload_crossover(8, 16, 9)
    with pytest.raises(ValueError, match="in_features must be at least 1"):
        logical_traffic_break_even_rank(4, 0, 8)


def test_full_rank_and_maximum_valid_rank_are_accepted() -> None:
    square = factored_projection_counts(4, 8, 16, 8, 2)
    assert square.rank == 8
    assert square.weight_elements == 8 * (8 + 16)
    with pytest.raises(ValueError, match=r"rank must satisfy"):
        factored_projection_counts(4, 8, 16, 17, 2)


@pytest.mark.parametrize(
    "bad", [0, -1, -2.0, float("nan"), float("inf"), float("-inf")]
)
def test_invalid_bytes_per_element_values_are_rejected(bad: object) -> None:
    with pytest.raises(ValueError, match="bytes_per_element"):
        dense_projection_counts(4, 8, 8, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bytes_per_element"):
        factored_projection_counts(4, 8, 8, 4, bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, "2", None, 1 + 2j])
def test_invalid_bytes_per_element_types_are_rejected(bad: object) -> None:
    with pytest.raises(TypeError, match="bytes_per_element"):
        dense_projection_counts(4, 8, 8, bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bytes_per_element"):
        matrix_product_counts(4, 8, 8, bad)  # type: ignore[arg-type]
