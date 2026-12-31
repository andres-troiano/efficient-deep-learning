"""Roofline timing and speedup predictions for dense and factored projections.

Each matrix product is estimated independently as::

    T = fixed_overhead + max(FLOPs / peak_compute, logical_bytes / bandwidth)

The two dependent products of a factored projection are timed separately and
summed. A single Roofline maximum over their aggregated FLOPs and bytes would
implicitly assume that the products overlap, so aggregate arithmetic intensity is
reported for description only and never used to replace the per-product sum.

Units: times are seconds, arithmetic throughput is FLOPs/s, bandwidth is bytes/s,
logical traffic is bytes and arithmetic intensity is FLOPs per byte. Hardware
rates taken from specifications are nominal, not measured sustained rates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ._validation import (
    require_nonnegative_real,
    require_positive_int,
    require_positive_real,
)
from .projections import ProductCounts, ProjectionCounts

__all__ = [
    "HardwareModel",
    "NOMINAL_A10_BF16",
    "Resource",
    "ProductTiming",
    "ProjectionTiming",
    "SpeedupPredictions",
    "arithmetic_intensity",
    "ridge_point",
    "compute_time",
    "memory_time",
    "limiting_resource",
    "roofline_time",
    "attainable_throughput",
    "estimated_time",
    "model_projection_timing",
    "flop_only_speedup",
    "roofline_speedup",
    "overhead_margin_s",
    "predict_speedups",
    "compute_memory_workload_crossover",
]

Resource = Literal["compute", "memory"]


@dataclass(frozen=True)
class HardwareModel:
    """Hardware parameters for a nominal or calibrated Roofline estimate.

    Attributes:
        device: Descriptive device label, for example ``"NVIDIA A10"``.
        precision: Descriptive precision and execution label, for example
            ``"BF16 dense"``.
        bytes_per_element: Element size in bytes for the modeled precision.
        peak_compute_flops_per_s: Peak arithmetic throughput in FLOPs/s.
        bandwidth_bytes_per_s: Memory bandwidth in bytes/s.
    """

    device: str
    precision: str
    bytes_per_element: int | float
    peak_compute_flops_per_s: float
    bandwidth_bytes_per_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        if not isinstance(self.precision, str) or not self.precision.strip():
            raise ValueError("precision must be a non-empty string")
        require_positive_real("bytes_per_element", self.bytes_per_element)
        require_positive_real(
            "peak_compute_flops_per_s", self.peak_compute_flops_per_s
        )
        require_positive_real("bandwidth_bytes_per_s", self.bandwidth_bytes_per_s)

    @property
    def label(self) -> str:
        """Human-readable device and precision label."""
        return f"{self.device} {self.precision}"


#: Nominal NVIDIA A10 dense BF16 configuration (specifications, not measurements).
#: The 125 TFLOP/s figure is the dense BF16 Tensor Core peak, not the sparse peak.
NOMINAL_A10_BF16 = HardwareModel(
    device="NVIDIA A10",
    precision="BF16 dense",
    bytes_per_element=2,
    peak_compute_flops_per_s=125e12,
    bandwidth_bytes_per_s=600e9,
)


@dataclass(frozen=True)
class ProductTiming:
    """Roofline estimate for one matrix product.

    ``limiting_resource`` is ``"compute"`` when ``compute_time_s`` is greater
    than or equal to ``memory_time_s`` and ``"memory"`` otherwise. Ties are
    therefore classified as compute-bound, matching the roof at and above the
    ridge point.
    """

    counts: ProductCounts
    compute_time_s: float
    memory_time_s: float
    roofline_time_s: float
    limiting_resource: Resource
    fixed_overhead_s: float
    estimated_time_s: float


@dataclass(frozen=True)
class ProjectionTiming:
    """Per-product Roofline estimates for a dense or factored projection.

    ``roofline_time_s`` and ``estimated_time_s`` are sums over the individual
    products. Each product includes ``fixed_overhead_s_per_product`` in its
    estimate, so a factored projection pays it twice and a dense projection once.
    ``aggregate_arithmetic_intensity`` combines all products for description only.
    """

    counts: ProjectionCounts
    product_timings: tuple[ProductTiming, ...]
    roofline_time_s: float
    estimated_time_s: float
    fixed_overhead_s_per_product: float

    @property
    def aggregate_arithmetic_intensity(self) -> float:
        """Aggregate FLOPs per logical byte over all products (descriptive only)."""
        return self.counts.arithmetic_intensity

    @property
    def limiting_resources(self) -> tuple[Resource, ...]:
        """Nominal limiting resource of each individual product, in order."""
        return tuple(t.limiting_resource for t in self.product_timings)


@dataclass(frozen=True)
class SpeedupPredictions:
    """Speedup predictions defined as ``dense_time / factored_time``.

    ``flop_only`` ignores memory traffic and overhead. ``roofline_zero_overhead``
    uses per-product Roofline times with zero fixed overhead.
    ``roofline_with_overhead`` applies ``fixed_overhead_s_per_product`` to every
    matrix product in both paths. ``overhead_margin_s`` is the nominal
    zero-overhead time saved by factorization, which is also the largest
    additional per-product fixed overhead before the nominal advantage vanishes.
    The two ``factored_faster_*`` flags are strict (speedup greater than one).
    """

    flop_only: float
    roofline_zero_overhead: float
    roofline_with_overhead: float
    fixed_overhead_s_per_product: float
    overhead_margin_s: float
    factored_faster_at_zero_overhead: bool
    factored_faster_with_overhead: bool


def _require_hardware(hardware: object) -> HardwareModel:
    if not isinstance(hardware, HardwareModel):
        raise TypeError(f"hardware must be a HardwareModel, got {type(hardware).__name__}")
    return hardware


def _require_nonnegative_counts(name: str, value: object) -> int | float:
    return require_nonnegative_real(name, value)


def arithmetic_intensity(flops: int | float, logical_bytes: int | float) -> float:
    """Return ``FLOPs / logical_bytes`` in FLOPs per byte."""
    flops = _require_nonnegative_counts("flops", flops)
    logical_bytes = require_positive_real("logical_bytes", logical_bytes)
    return flops / logical_bytes


def ridge_point(hardware: HardwareModel) -> float:
    """Return the Roofline ridge point ``peak_compute / bandwidth`` in FLOPs/byte."""
    hardware = _require_hardware(hardware)
    return hardware.peak_compute_flops_per_s / hardware.bandwidth_bytes_per_s


def compute_time(flops: int | float, hardware: HardwareModel) -> float:
    """Return the compute-bound time ``FLOPs / peak_compute`` in seconds."""
    hardware = _require_hardware(hardware)
    flops = _require_nonnegative_counts("flops", flops)
    return flops / hardware.peak_compute_flops_per_s


def memory_time(logical_bytes: int | float, hardware: HardwareModel) -> float:
    """Return the memory-bound time ``logical_bytes / bandwidth`` in seconds."""
    hardware = _require_hardware(hardware)
    logical_bytes = _require_nonnegative_counts("logical_bytes", logical_bytes)
    return logical_bytes / hardware.bandwidth_bytes_per_s


def limiting_resource(
    flops: int | float,
    logical_bytes: int | float,
    hardware: HardwareModel,
) -> Resource:
    """Return the nominal limiting resource of one matrix product.

    Ties are classified as ``"compute"``: the Roofline switches to the compute
    ceiling when ``arithmetic_intensity >= ridge_point``.
    """
    if compute_time(flops, hardware) >= memory_time(logical_bytes, hardware):
        return "compute"
    return "memory"


def roofline_time(
    flops: int | float,
    logical_bytes: int | float,
    hardware: HardwareModel,
) -> float:
    """Return ``max(compute_time, memory_time)`` in seconds (no fixed overhead)."""
    return max(compute_time(flops, hardware), memory_time(logical_bytes, hardware))


def attainable_throughput(
    flops: int | float,
    logical_bytes: int | float,
    hardware: HardwareModel,
) -> float:
    """Return ``min(peak_compute, arithmetic_intensity * bandwidth)`` in FLOPs/s."""
    hardware = _require_hardware(hardware)
    return min(
        hardware.peak_compute_flops_per_s,
        arithmetic_intensity(flops, logical_bytes) * hardware.bandwidth_bytes_per_s,
    )


def estimated_time(
    flops: int | float,
    logical_bytes: int | float,
    hardware: HardwareModel,
    fixed_overhead_s: int | float = 0.0,
) -> float:
    """Return ``fixed_overhead_s + roofline_time`` in seconds.

    ``fixed_overhead_s`` is a nonnegative per-product overhead. It is added once
    here, for one matrix product.
    """
    overhead = require_nonnegative_real("fixed_overhead_s", fixed_overhead_s)
    return overhead + roofline_time(flops, logical_bytes, hardware)


def model_projection_timing(
    counts: ProjectionCounts,
    hardware: HardwareModel,
    fixed_overhead_s: int | float = 0.0,
) -> ProjectionTiming:
    """Time a dense or factored projection as a sum of per-product estimates.

    Every product in ``counts.products`` contributes
    ``fixed_overhead_s + max(F_i / P, Q_i / BW)``. A dense projection has one
    product; a factored projection has two dependent products and therefore pays
    the overhead twice. The hardware element size must match ``counts``.
    """
    if not isinstance(counts, ProjectionCounts):
        raise TypeError(
            f"counts must be ProjectionCounts, got {type(counts).__name__}"
        )
    hardware = _require_hardware(hardware)
    overhead = require_nonnegative_real("fixed_overhead_s", fixed_overhead_s)
    if counts.bytes_per_element != hardware.bytes_per_element:
        raise ValueError(
            "counts.bytes_per_element "
            f"({counts.bytes_per_element}) does not match hardware.bytes_per_element "
            f"({hardware.bytes_per_element})"
        )

    product_timings: list[ProductTiming] = []
    for product in counts.products:
        compute_s = compute_time(product.flops, hardware)
        memory_s = memory_time(product.logical_bytes, hardware)
        roof_s = max(compute_s, memory_s)
        resource = "compute" if compute_s >= memory_s else "memory"
        product_timings.append(
            ProductTiming(
                counts=product,
                compute_time_s=compute_s,
                memory_time_s=memory_s,
                roofline_time_s=roof_s,
                limiting_resource=resource,
                fixed_overhead_s=overhead,
                estimated_time_s=overhead + roof_s,
            )
        )

    roofline_total = sum(t.roofline_time_s for t in product_timings)
    estimated_total = sum(t.estimated_time_s for t in product_timings)
    return ProjectionTiming(
        counts=counts,
        product_timings=tuple(product_timings),
        roofline_time_s=roofline_total,
        estimated_time_s=estimated_total,
        fixed_overhead_s_per_product=overhead,
    )


def _require_dense_factored_pair(
    dense: ProjectionCounts, factored: ProjectionCounts
) -> None:
    if not isinstance(dense, ProjectionCounts) or not isinstance(
        factored, ProjectionCounts
    ):
        raise TypeError("dense and factored must be ProjectionCounts")
    if dense.is_factored or dense.rank is not None:
        raise ValueError("dense counts must come from a dense projection (rank=None)")
    if not factored.is_factored:
        raise ValueError("factored counts must come from a factored projection")
    if (
        dense.rows != factored.rows
        or dense.in_features != factored.in_features
        or dense.out_features != factored.out_features
    ):
        raise ValueError("dense and factored projections must share M, K and N")
    if dense.bytes_per_element != factored.bytes_per_element:
        raise ValueError(
            "dense and factored projections must share bytes_per_element"
        )


def flop_only_speedup(dense: ProjectionCounts, factored: ProjectionCounts) -> float:
    """Return the FLOP-only speedup ``F_dense / F_factored``."""
    _require_dense_factored_pair(dense, factored)
    return dense.flops / factored.flops


def roofline_speedup(
    dense: ProjectionCounts,
    factored: ProjectionCounts,
    hardware: HardwareModel,
    fixed_overhead_s: int | float = 0.0,
) -> float:
    """Return the Roofline speedup ``dense_time / factored_time``.

    Both paths are timed with :func:`model_projection_timing` using the same
    per-product ``fixed_overhead_s``. Passing zero gives the nominal zero-overhead
    Roofline speedup; a positive value applies the overhead to every matrix product
    in both paths (once for dense, twice for factored).
    """
    _require_dense_factored_pair(dense, factored)
    overhead = require_nonnegative_real("fixed_overhead_s", fixed_overhead_s)
    dense_time = model_projection_timing(dense, hardware, overhead).estimated_time_s
    factored_time = model_projection_timing(factored, hardware, overhead).estimated_time_s
    return dense_time / factored_time


def overhead_margin_s(
    dense: ProjectionCounts,
    factored: ProjectionCounts,
    hardware: HardwareModel,
) -> float:
    """Maximum additional per-product fixed overhead tolerated before speedup <= 1.

    Defined as the dense zero-overhead Roofline time minus the factored
    zero-overhead Roofline time, in seconds. If positive, the factored path beats
    dense while the per-product overhead ``tau`` (paid by every product in both
    paths) satisfies ``tau < margin``; at equality the predicted speedup is one.
    If negative, the factored path is already slower at zero overhead.
    """
    _require_dense_factored_pair(dense, factored)
    dense_time = model_projection_timing(dense, hardware, 0.0).estimated_time_s
    factored_time = model_projection_timing(factored, hardware, 0.0).estimated_time_s
    return dense_time - factored_time


def predict_speedups(
    dense: ProjectionCounts,
    factored: ProjectionCounts,
    hardware: HardwareModel,
    fixed_overhead_s: int | float = 0.0,
) -> SpeedupPredictions:
    """Return FLOP-only, nominal Roofline and overhead-aware speedup predictions."""
    _require_dense_factored_pair(dense, factored)
    overhead = require_nonnegative_real("fixed_overhead_s", fixed_overhead_s)
    flop_speedup = flop_only_speedup(dense, factored)
    zero_overhead = roofline_speedup(dense, factored, hardware, 0.0)
    with_overhead = roofline_speedup(dense, factored, hardware, overhead)
    margin = overhead_margin_s(dense, factored, hardware)
    return SpeedupPredictions(
        flop_only=flop_speedup,
        roofline_zero_overhead=zero_overhead,
        roofline_with_overhead=with_overhead,
        fixed_overhead_s_per_product=overhead,
        overhead_margin_s=margin,
        factored_faster_at_zero_overhead=zero_overhead > 1.0,
        factored_faster_with_overhead=with_overhead > 1.0,
    )


def compute_memory_workload_crossover(
    in_features: int,
    out_features: int,
    hardware: HardwareModel,
) -> float | None:
    """Workload size ``M`` at which one dense product crosses the Roofline ridge.

    For ``(M, K) @ (K, N)`` and ``b`` bytes per element, arithmetic intensity is
    ``2 * M * K * N / (b * (M * K + K * N + M * N))``. Setting it equal to the
    ridge point ``P / BW`` gives::

        M* = b * (P / BW) * K * N / (2 * K * N - b * (P / BW) * (K + N))
           = b * P * K * N / (2 * K * N * BW - b * P * (K + N))

    Returns ``M*`` when the denominator is positive. Returns ``None`` when the
    denominator is zero or negative: arithmetic intensity then stays below the
    ridge point for every finite positive ``M`` (it approaches the ridge from
    below when the denominator is zero), so no finite positive crossover exists.
    """
    in_features = require_positive_int("in_features", in_features)
    out_features = require_positive_int("out_features", out_features)
    hardware = _require_hardware(hardware)
    bpe = hardware.bytes_per_element
    peak = hardware.peak_compute_flops_per_s
    bandwidth = hardware.bandwidth_bytes_per_s
    k = in_features
    n = out_features
    denominator = 2.0 * k * n * bandwidth - bpe * peak * (k + n)
    if denominator <= 0.0:
        return None
    return (bpe * peak * k * n) / denominator
