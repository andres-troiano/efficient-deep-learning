"""Exact operation, weight and logical-traffic counts for dense and factored projections.

A projection maps ``X`` of shape ``(M, K)`` to ``Y`` of shape ``(M, N)`` through a
weight matrix ``W`` of shape ``(K, N)``:

* Dense: ``Y = XW``.
* Factored at rank ``r``: ``Z = XA`` with ``A`` of shape ``(K, r)``, followed by
  ``Y_hat = ZB`` with ``B`` of shape ``(r, N)``.

Conventions
-----------
* One multiply-add counts as two FLOPs, so ``(M, K) @ (K, N)`` performs
  ``2 * M * K * N`` FLOPs.
* Logical traffic counts one read of every input and weight element and one write
  of every output element of each matrix product, multiplied by bytes per element.
  It ignores cache reuse, fusion and repeated reads. It is a modeled quantity, not
  a measurement of physical device-memory traffic.
* Bias, residual connections and pointwise activations are excluded.
* Byte counts stay integers when ``bytes_per_element`` is an integer and become
  floats for non-integer element sizes such as sub-byte formats.
* Reductions are signed: a negative reduction means the factored form is larger
  than the dense baseline.

Continuous break-even ranks are thresholds, not ranks. Integer ranks are valid
when ``1 <= r <= min(K, N)``; a strict improvement requires ``r`` to be strictly
below the continuous threshold, because reductions are zero at equality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ._validation import (
    require_nonnegative_real,
    require_positive_int,
    require_positive_real,
)

__all__ = [
    "ProductCounts",
    "ProjectionCounts",
    "Reduction",
    "ProjectionComparison",
    "matrix_product_counts",
    "dense_projection_counts",
    "factored_projection_counts",
    "reduction",
    "weight_break_even_rank",
    "arithmetic_break_even_rank",
    "logical_traffic_break_even_rank",
    "logical_traffic_workload_crossover",
    "strictly_improves",
    "largest_strict_improvement_rank",
    "compare_projection",
]


@dataclass(frozen=True)
class ProductCounts:
    """Exact counts for one dense matrix product ``(rows, inner) @ (inner, cols)``.

    Attributes:
        rows: Number of rows of the left operand (workload size ``M``).
        inner: Shared contraction dimension of the two operands.
        cols: Number of columns of the right operand (output features).
        bytes_per_element: Element size in bytes used for logical traffic.
        flops: Exact FLOPs, counting two per multiply-add.
        input_elements: Elements of the left operand read (``rows * inner``).
        weight_elements: Elements of the right operand read (``inner * cols``).
        output_elements: Elements written to the result (``rows * cols``).
        logical_elements: Sum of input, weight and output elements.
        logical_bytes: ``logical_elements * bytes_per_element``.
    """

    rows: int
    inner: int
    cols: int
    bytes_per_element: int | float
    flops: int
    input_elements: int
    weight_elements: int
    output_elements: int
    logical_elements: int
    logical_bytes: int | float

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per logical byte for this product."""
        return self.flops / self.logical_bytes


@dataclass(frozen=True)
class ProjectionCounts:
    """Counts for a dense projection or a rank-``r`` factored projection.

    ``rank`` is ``None`` for a dense projection, which has exactly one product.
    A factored projection has ``rank >= 1`` and exactly two products: ``XA`` then
    ``ZB``. Dense baselines are never represented as rank-zero factorizations.
    Aggregate totals are the sums of the individual product counts.
    """

    rows: int
    in_features: int
    out_features: int
    bytes_per_element: int | float
    rank: int | None
    products: tuple[ProductCounts, ...]
    weight_elements: int
    weight_bytes: int | float
    flops: int
    logical_elements: int
    logical_bytes: int | float

    @property
    def is_factored(self) -> bool:
        """Whether this projection is a two-product factorization."""
        return self.rank is not None

    @property
    def arithmetic_intensity(self) -> float:
        """Aggregate FLOPs per logical byte over all products.

        This is descriptive only. It is not used to time a factored projection,
        because the two products execute sequentially.
        """
        return self.flops / self.logical_bytes


@dataclass(frozen=True)
class Reduction:
    """Signed reduction from a dense baseline to a factored variant.

    ``absolute = dense - factored`` uses the units of the inputs (elements, FLOPs
    or bytes). ``relative = absolute / dense`` is a signed fraction. Positive
    values are savings; negative values mean the factored form is larger.
    """

    dense: int | float
    factored: int | float
    absolute: int | float
    relative: float


@dataclass(frozen=True)
class ProjectionComparison:
    """Dense baseline, factored variant, signed reductions and break-even thresholds.

    The break-even thresholds are continuous quantities:

    * ``weight_break_even_rank`` and ``arithmetic_break_even_rank`` are
      ``K * N / (K + N)``.
    * ``logical_traffic_break_even_rank`` is ``K * N / (K + N + 2 * M)``.
    * ``logical_traffic_workload_crossover`` is the positive ``M`` at which dense
      and factored logical traffic are equal at the given rank, or ``None`` when
      no positive crossover exists.
    """

    dense: ProjectionCounts
    factored: ProjectionCounts
    weight_reduction: Reduction
    flop_reduction: Reduction
    logical_traffic_reduction: Reduction
    weight_break_even_rank: float
    arithmetic_break_even_rank: float
    logical_traffic_break_even_rank: float
    logical_traffic_workload_crossover: float | None

    @property
    def intermediate_write_read_bytes(self) -> int | float:
        """Logical bytes for writing and re-reading the ``M x r`` intermediate ``Z``."""
        return (
            2
            * self.factored.rows
            * self.factored.rank
            * self.factored.bytes_per_element
        )


def matrix_product_counts(
    rows: int,
    inner: int,
    cols: int,
    bytes_per_element: int | float,
) -> ProductCounts:
    """Return exact counts for one matrix product ``(rows, inner) @ (inner, cols)``.

    Args:
        rows: Positive integer number of output rows.
        inner: Positive integer contraction dimension.
        cols: Positive integer number of output columns.
        bytes_per_element: Finite positive element size in bytes.

    Raises:
        TypeError: If a dimension is not an integer or the element size is not real.
        ValueError: If a dimension is below one or the element size is not finite
            and positive.
    """
    rows = require_positive_int("rows", rows)
    inner = require_positive_int("inner", inner)
    cols = require_positive_int("cols", cols)
    bpe = require_positive_real("bytes_per_element", bytes_per_element)

    input_elements = rows * inner
    weight_elements = inner * cols
    output_elements = rows * cols
    logical_elements = input_elements + weight_elements + output_elements
    return ProductCounts(
        rows=rows,
        inner=inner,
        cols=cols,
        bytes_per_element=bpe,
        flops=2 * rows * inner * cols,
        input_elements=input_elements,
        weight_elements=weight_elements,
        output_elements=output_elements,
        logical_elements=logical_elements,
        logical_bytes=logical_elements * bpe,
    )


def dense_projection_counts(
    rows: int,
    in_features: int,
    out_features: int,
    bytes_per_element: int | float,
) -> ProjectionCounts:
    """Return counts for the dense projection ``X(M, K) @ W(K, N)``.

    ``weight_elements`` is ``K * N``, FLOPs are ``2 * M * K * N`` and logical
    traffic is ``b * (M * K + K * N + M * N)`` with ``b = bytes_per_element``.
    The returned projection has ``rank=None`` and a single product.
    """
    rows = require_positive_int("rows", rows)
    in_features = require_positive_int("in_features", in_features)
    out_features = require_positive_int("out_features", out_features)
    bpe = require_positive_real("bytes_per_element", bytes_per_element)

    product = matrix_product_counts(rows, in_features, out_features, bpe)
    return ProjectionCounts(
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        bytes_per_element=bpe,
        rank=None,
        products=(product,),
        weight_elements=product.weight_elements,
        weight_bytes=product.weight_elements * bpe,
        flops=product.flops,
        logical_elements=product.logical_elements,
        logical_bytes=product.logical_bytes,
    )


def factored_projection_counts(
    rows: int,
    in_features: int,
    out_features: int,
    rank: int,
    bytes_per_element: int | float,
) -> ProjectionCounts:
    """Return counts for the factored projection ``(XA)B`` of rank ``r``.

    ``A`` has shape ``(K, r)`` and ``B`` has shape ``(r, N)``. Weight elements are
    ``r * (K + N)``, FLOPs are ``2 * M * r * (K + N)`` and logical traffic is
    ``b * (M * K + r * (K + N) + M * N + 2 * M * r)``. The two products are
    returned separately in ``products`` as ``XA`` and ``ZB``.

    Raises:
        ValueError: If any dimension is below one or ``rank > min(K, N)``.
        TypeError: If a dimension is not an integer or the element size is not real.
    """
    rows = require_positive_int("rows", rows)
    in_features = require_positive_int("in_features", in_features)
    out_features = require_positive_int("out_features", out_features)
    rank = require_positive_int("rank", rank)
    if rank > min(in_features, out_features):
        raise ValueError(
            "rank must satisfy 1 <= rank <= min(in_features, out_features) "
            f"= {min(in_features, out_features)}, got {rank}"
        )
    bpe = require_positive_real("bytes_per_element", bytes_per_element)

    first = matrix_product_counts(rows, in_features, rank, bpe)
    second = matrix_product_counts(rows, rank, out_features, bpe)
    products = (first, second)
    weight_elements = sum(p.weight_elements for p in products)
    return ProjectionCounts(
        rows=rows,
        in_features=in_features,
        out_features=out_features,
        bytes_per_element=bpe,
        rank=rank,
        products=products,
        weight_elements=weight_elements,
        weight_bytes=weight_elements * bpe,
        flops=sum(p.flops for p in products),
        logical_elements=sum(p.logical_elements for p in products),
        logical_bytes=sum(p.logical_bytes for p in products),
    )


def reduction(dense: int | float, factored: int | float) -> Reduction:
    """Return the signed reduction from ``dense`` to ``factored``.

    Positive values are savings; negative values mean ``factored`` is larger.
    Both values must be finite and nonnegative and ``dense`` must be positive.
    """
    dense_value = require_positive_real("dense", dense)
    factored_value = require_nonnegative_real("factored", factored)
    absolute = dense_value - factored_value
    return Reduction(
        dense=dense_value,
        factored=factored_value,
        absolute=absolute,
        relative=absolute / dense_value,
    )


def weight_break_even_rank(in_features: int, out_features: int) -> float:
    """Continuous rank at which factored and dense weight elements are equal.

    Solving ``r * (K + N) = K * N`` gives ``r = K * N / (K + N)``, independent of
    workload size and dtype. Equal weight elements also mean equal FLOPs.
    """
    in_features = require_positive_int("in_features", in_features)
    out_features = require_positive_int("out_features", out_features)
    return (in_features * out_features) / (in_features + out_features)


def arithmetic_break_even_rank(in_features: int, out_features: int) -> float:
    """Continuous rank at which factored and dense FLOPs are equal.

    Solving ``2 * M * r * (K + N) = 2 * M * K * N`` gives
    ``r = K * N / (K + N)``. The workload size and ``bytes_per_element`` cancel.
    """
    in_features = require_positive_int("in_features", in_features)
    out_features = require_positive_int("out_features", out_features)
    return (in_features * out_features) / (in_features + out_features)


def logical_traffic_break_even_rank(
    rows: int, in_features: int, out_features: int
) -> float:
    """Continuous rank at which factored and dense logical traffic are equal.

    Solving ``M * K + r * (K + N) + M * N + 2 * M * r = M * K + K * N + M * N``
    gives ``r = K * N / (K + N + 2 * M)``. ``bytes_per_element`` cancels, so the
    threshold is independent of dtype.
    """
    rows = require_positive_int("rows", rows)
    in_features = require_positive_int("in_features", in_features)
    out_features = require_positive_int("out_features", out_features)
    return (in_features * out_features) / (in_features + out_features + 2 * rows)


def logical_traffic_workload_crossover(
    in_features: int, out_features: int, rank: int
) -> float | None:
    """Workload size ``M`` where dense and factored logical traffic are equal.

    For fixed ``K``, ``N``, ``r`` and ``dtype``, factored traffic is lower for
    ``M < M*`` and higher for ``M > M*``, where
    ``M* = (K * N - r * (K + N)) / (2 * r)``. The bytes per element cancel.

    Returns the positive continuous crossover when ``K * N > r * (K + N)``, and
    ``None`` when no positive crossover exists. In particular, ``M* = 0`` at
    equality is not a positive crossover.
    """
    in_features = require_positive_int("in_features", in_features)
    out_features = require_positive_int("out_features", out_features)
    rank = require_positive_int("rank", rank)
    if rank > min(in_features, out_features):
        raise ValueError(
            "rank must satisfy 1 <= rank <= min(in_features, out_features) "
            f"= {min(in_features, out_features)}, got {rank}"
        )
    numerator = in_features * out_features - rank * (in_features + out_features)
    if numerator <= 0:
        return None
    return numerator / (2 * rank)


def strictly_improves(rank: int, break_even_rank: float) -> bool:
    """Whether an integer rank is strictly below a continuous break-even threshold.

    At equality the corresponding reduction is zero, so it is not an improvement.
    """
    rank = require_positive_int("rank", rank)
    threshold = require_positive_real("break_even_rank", break_even_rank)
    return rank < threshold


def largest_strict_improvement_rank(break_even_rank: float) -> int:
    """Largest integer rank strictly below a continuous threshold, or ``0`` if none."""
    threshold = require_positive_real("break_even_rank", break_even_rank)
    return max(0, math.ceil(threshold) - 1)


def compare_projection(
    rows: int,
    in_features: int,
    out_features: int,
    rank: int,
    bytes_per_element: int | float,
) -> ProjectionComparison:
    """Compare a dense projection with its rank-``rank`` factorization.

    Returns both sets of counts, signed weight/FLOP/logical-traffic reductions
    and the continuous break-even thresholds for this configuration.
    """
    dense = dense_projection_counts(rows, in_features, out_features, bytes_per_element)
    factored = factored_projection_counts(
        rows, in_features, out_features, rank, bytes_per_element
    )
    return ProjectionComparison(
        dense=dense,
        factored=factored,
        weight_reduction=reduction(dense.weight_elements, factored.weight_elements),
        flop_reduction=reduction(dense.flops, factored.flops),
        logical_traffic_reduction=reduction(dense.logical_bytes, factored.logical_bytes),
        weight_break_even_rank=weight_break_even_rank(in_features, out_features),
        arithmetic_break_even_rank=arithmetic_break_even_rank(
            in_features, out_features
        ),
        logical_traffic_break_even_rank=logical_traffic_break_even_rank(
            rows, in_features, out_features
        ),
        logical_traffic_workload_crossover=logical_traffic_workload_crossover(
            in_features, out_features, rank
        ),
    )
