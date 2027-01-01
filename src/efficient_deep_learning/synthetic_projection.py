"""Planning, scheduling, rotation and memory estimates for synthetic projection benchmarks.

This module is pure Python and imports neither PyTorch nor Modal. It defines the
projection configurations reused from the analytical study, the four benchmark
paths, randomized paired scheduling, per-case weight-pool rotation and a
conservative estimate of live tensor bytes.

Layout convention (PyTorch linear layout, no bias or activation):

* ``X`` has shape ``(M, K)``;
* dense weight ``W`` has shape ``(N, K)`` and dense output is ``X @ W.T``;
* factors ``A`` and ``B`` have shapes ``(r, K)`` and ``(N, r)``;
* factored output is ``(X @ A.T) @ B.T``.

Timing counts exclude data generation, transfers, warm-up, validation,
allocation and serialization. The schedule always contains four paths per
workload/rank comparison and reuse mode: the dense product, the complete
factored path, the isolated first product and the isolated second product.
Dense and complete factored paths are randomized pairs; isolated first and
second products are separate unpaired observations.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Literal, Sequence

from ._validation import require_positive_int

ReuseMode = Literal["repeated_weights", "rotating_weights"]
PathName = Literal["dense", "factored", "first", "second"]

REUSE_MODES: tuple[ReuseMode, ...] = ("repeated_weights", "rotating_weights")
PATHS: tuple[PathName, ...] = ("dense", "factored", "first", "second")
PATH_MATRIX_MULTIPLICATIONS: dict[str, int] = {
    "dense": 1,
    "factored": 2,
    "first": 1,
    "second": 1,
}

# Shapes and identifiers reused from the analytical study (Pythia-1B MLP
# expansion projection, BF16).
IN_FEATURES = 2048
OUT_FEATURES = 8192
BYTES_PER_ELEMENT = 2

# Primary analytical grid and its diagnostic companion (kept separate).
PRIMARY_WORKLOADS: tuple[int, ...] = (1, 8, 128, 512, 1024, 2048)
PRIMARY_RANKS: tuple[int, ...] = (512, 768, 1024, 1280, 1536)
DIAGNOSTIC_WORKLOADS: tuple[int, ...] = (224, 256)
DIAGNOSTIC_RANKS: tuple[int, ...] = (512, 1600)

# Bounded A10 pilot: a subset of the primary grid only.
PILOT_WORKLOADS: tuple[int, ...] = (1, 128, 1024)
PILOT_RANKS: tuple[int, ...] = (512, 1024, 1536)

DEFAULT_WARMUP_EXECUTIONS = 20
DEFAULT_BLOCKS = 5
DEFAULT_GROUPS_PER_BLOCK = 20  # 5 x 20 = 100 timed groups per path per comparison
DEFAULT_REPETITIONS = 10
DEFAULT_POOL_SIZE = 8
DEFAULT_SEED = 0
DEFAULT_MEMORY_BUDGET_BYTES = 2 * 1024**3  # 2 GiB of live benchmark tensors

MEMORY_EXCLUSIONS: tuple[str, ...] = (
    "PyTorch caching allocator reservations and tensor object overhead",
    "CUDA context, cuBLAS/cuDNN kernel workspaces and driver state",
    "Python objects, CUDA events, metadata and CSV buffers",
    "One-time validation temporaries and random-generator state",
)


def configuration_id(workload_rows: int, rank: int | None) -> str:
    """Return the analytical configuration identifier ``M<M>_dense`` or ``M<M>_r<r>``."""
    workload_rows = require_positive_int("workload_rows", workload_rows)
    if rank is None:
        return f"M{workload_rows}_dense"
    rank = require_positive_int("rank", rank)
    return f"M{workload_rows}_r{rank}"


def comparison_id(workload_rows: int, rank: int) -> str:
    """Return the paired comparison identifier ``M<M>_r<r>``."""
    workload_rows = require_positive_int("workload_rows", workload_rows)
    rank = require_positive_int("rank", rank)
    return f"M{workload_rows}_r{rank}"


def case_id(comparison: str, mode: ReuseMode, path: PathName) -> str:
    """Return a unique case identifier for a comparison, reuse mode and path."""
    if mode not in REUSE_MODES:
        raise ValueError(f"unknown reuse mode {mode!r}; expected one of {REUSE_MODES}")
    if path not in PATHS:
        raise ValueError(f"unknown path {path!r}; expected one of {PATHS}")
    return f"{comparison}__{mode}__{path}"


@dataclass(frozen=True)
class ComparisonSpec:
    """One workload/rank comparison for the synthetic projection benchmark."""

    workload_rows: int
    rank: int
    in_features: int = IN_FEATURES
    out_features: int = OUT_FEATURES
    bytes_per_element: int = BYTES_PER_ELEMENT

    def __post_init__(self) -> None:
        require_positive_int("workload_rows", self.workload_rows)
        require_positive_int("rank", self.rank)
        require_positive_int("in_features", self.in_features)
        require_positive_int("out_features", self.out_features)
        require_positive_int("bytes_per_element", self.bytes_per_element)
        if self.rank > min(self.in_features, self.out_features):
            raise ValueError(
                "rank must satisfy 1 <= rank <= min(in_features, out_features) "
                f"= {min(self.in_features, self.out_features)}, got {self.rank}"
            )

    @property
    def comparison_id(self) -> str:
        return comparison_id(self.workload_rows, self.rank)

    @property
    def dense_configuration_id(self) -> str:
        return configuration_id(self.workload_rows, None)

    @property
    def factored_configuration_id(self) -> str:
        return configuration_id(self.workload_rows, self.rank)

    def analytical_configuration_id(self, path: PathName) -> str:
        """Analytical result row linked to a benchmark path."""
        if path not in PATHS:
            raise ValueError(f"unknown path {path!r}; expected one of {PATHS}")
        if path == "dense":
            return self.dense_configuration_id
        return self.factored_configuration_id

    @property
    def grid(self) -> str | None:
        """Return ``primary``, ``diagnostic`` or ``None`` for a custom shape."""
        pair = (self.workload_rows, self.rank)
        if (
            pair in {(m, r) for m in PRIMARY_WORKLOADS for r in PRIMARY_RANKS}
            and self.in_features == IN_FEATURES
            and self.out_features == OUT_FEATURES
        ):
            return "primary"
        if (
            pair in {(m, r) for m in DIAGNOSTIC_WORKLOADS for r in DIAGNOSTIC_RANKS}
            and self.in_features == IN_FEATURES
            and self.out_features == OUT_FEATURES
        ):
            return "diagnostic"
        return None


def build_comparisons(
    workloads: tuple[int, ...] | list[int],
    ranks: tuple[int, ...] | list[int],
    *,
    in_features: int = IN_FEATURES,
    out_features: int = OUT_FEATURES,
    bytes_per_element: int = BYTES_PER_ELEMENT,
) -> tuple[ComparisonSpec, ...]:
    """Build comparisons in workload-major order (workload, then rank)."""
    return tuple(
        ComparisonSpec(
            workload_rows=workload,
            rank=rank,
            in_features=in_features,
            out_features=out_features,
            bytes_per_element=bytes_per_element,
        )
        for workload in workloads
        for rank in ranks
    )


def pilot_comparisons() -> tuple[ComparisonSpec, ...]:
    """Return the nine bounded A10 pilot comparisons (subset of the primary grid)."""
    return build_comparisons(PILOT_WORKLOADS, PILOT_RANKS)


def primary_comparisons() -> tuple[ComparisonSpec, ...]:
    """Return all 30 primary workload/rank comparisons from the analytical study."""
    return build_comparisons(PRIMARY_WORKLOADS, PRIMARY_RANKS)


def diagnostic_comparisons() -> tuple[ComparisonSpec, ...]:
    """Return the four diagnostic comparisons near the dense ridge crossing.

    Diagnostic configurations are supported by planners but are intentionally
    excluded from pilot and calibration schedules.
    """
    return build_comparisons(DIAGNOSTIC_WORKLOADS, DIAGNOSTIC_RANKS)


@dataclass(frozen=True)
class ProjectionConfiguration:
    """A unique projection configuration (dense baseline or factored variant)."""

    configuration_id: str
    variant: Literal["dense", "factored"]
    workload_rows: int
    rank: int | None


def projection_configurations(
    comparisons: tuple[ComparisonSpec, ...] | list[ComparisonSpec],
) -> tuple[ProjectionConfiguration, ...]:
    """Unique analytical projection configurations in first-seen order.

    Dense baselines are shared across ranks for the same workload; each factored
    projection is unique per workload and rank. The 9 pilot comparisons therefore
    correspond to 12 unique projection configurations (3 dense + 9 factored),
    the 30 primary comparisons to 36, and the 4 diagnostic comparisons to 6.
    """
    ordered: list[ProjectionConfiguration] = []
    seen: set[str] = set()
    for comparison in comparisons:
        dense = ProjectionConfiguration(
            configuration_id=comparison.dense_configuration_id,
            variant="dense",
            workload_rows=comparison.workload_rows,
            rank=None,
        )
        if dense.configuration_id not in seen:
            seen.add(dense.configuration_id)
            ordered.append(dense)
        factored = ProjectionConfiguration(
            configuration_id=comparison.factored_configuration_id,
            variant="factored",
            workload_rows=comparison.workload_rows,
            rank=comparison.rank,
        )
        if factored.configuration_id not in seen:
            seen.add(factored.configuration_id)
            ordered.append(factored)
    return tuple(ordered)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Schedule and budget settings for a benchmark context.

    Defaults match the bounded pilot: 5 randomized paired blocks, 20 groups per
    path per block (100 groups per path per comparison), 10 repetitions per
    group, 20 warm-up executions per path/context and an 8-set weight pool.
    Smaller values are allowed for local fixtures and smoke tests.
    """

    blocks: int = DEFAULT_BLOCKS
    groups_per_block: int = DEFAULT_GROUPS_PER_BLOCK
    repetitions: int = DEFAULT_REPETITIONS
    warmup_executions: int = DEFAULT_WARMUP_EXECUTIONS
    pool_size: int = DEFAULT_POOL_SIZE
    seed: int = DEFAULT_SEED
    memory_budget_bytes: int = DEFAULT_MEMORY_BUDGET_BYTES

    def __post_init__(self) -> None:
        require_positive_int("blocks", self.blocks)
        require_positive_int("groups_per_block", self.groups_per_block)
        require_positive_int("repetitions", self.repetitions)
        require_positive_int("warmup_executions", self.warmup_executions)
        require_positive_int("pool_size", self.pool_size)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a nonnegative integer, got {self.seed!r}")
        require_positive_int("memory_budget_bytes", self.memory_budget_bytes)

    @property
    def timed_groups_per_path(self) -> int:
        return self.blocks * self.groups_per_block


@dataclass(frozen=True)
class ScheduleEntry:
    """One timed observation group in a comparison/mode execution schedule."""

    mode: ReuseMode
    comparison_id: str
    case_id: str
    analytical_configuration_id: str
    grid: str | None
    path: PathName
    workload_rows: int
    rank: int
    block: int
    pair_index: int
    order_in_block: int
    block_entry_index: int
    case_group_index: int
    paired_with: str | None
    repetitions: int
    matrix_multiplications: int


def _validate_paths(paths: Sequence[str]) -> tuple[PathName, ...]:
    selected = tuple(paths)
    if not selected:
        raise ValueError("paths must contain at least one benchmark path")
    for path in selected:
        if path not in PATHS:
            raise ValueError(f"unknown path {path!r}; expected one of {PATHS}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"paths must be unique, got {selected}")
    if ("dense" in selected) != ("factored" in selected):
        raise ValueError("dense and factored paths must be scheduled together as a pair")
    return selected  # type: ignore[return-value]


def build_comparison_schedule(
    comparison: ComparisonSpec,
    mode: ReuseMode,
    config: BenchmarkConfig,
    paths: Sequence[str] = PATHS,
) -> tuple[ScheduleEntry, ...]:
    """Build the randomized paired-block schedule for one comparison and mode.

    For each block and each of ``groups_per_block`` pair indices, the dense and
    complete factored paths are scheduled as a randomized pair, and the isolated
    first and second products are scheduled as separate randomized observations.
    Thus each path gets ``blocks * groups_per_block`` timed groups per comparison.
    Ordering within each block is recorded; the RNG stream is derived
    deterministically from the seed, comparison, mode and block.
    """
    if mode not in REUSE_MODES:
        raise ValueError(f"unknown reuse mode {mode!r}; expected one of {REUSE_MODES}")
    selected_paths = _validate_paths(paths)
    path_set = set(selected_paths)
    entries: list[ScheduleEntry] = []
    group_indices = {path: 0 for path in selected_paths}

    for block in range(config.blocks):
        rng = random.Random(
            f"{config.seed}:{comparison.comparison_id}:{mode}:{block}"
        )
        order_in_block = 0
        for pair_index in range(config.groups_per_block):
            pair_paths: list[PathName] = [
                path for path in ("dense", "factored") if path in path_set
            ]
            rng.shuffle(pair_paths)
            dense_case = case_id(comparison.comparison_id, mode, "dense")
            factored_case = case_id(comparison.comparison_id, mode, "factored")
            for path in pair_paths:
                paired_with = factored_case if path == "dense" else dense_case
                entries.append(
                    ScheduleEntry(
                        mode=mode,
                        comparison_id=comparison.comparison_id,
                        case_id=case_id(comparison.comparison_id, mode, path),
                        analytical_configuration_id=comparison.analytical_configuration_id(
                            path
                        ),
                        grid=comparison.grid,
                        path=path,
                        workload_rows=comparison.workload_rows,
                        rank=comparison.rank,
                        block=block,
                        pair_index=pair_index,
                        order_in_block=order_in_block,
                        block_entry_index=order_in_block,
                        case_group_index=group_indices[path],
                        paired_with=paired_with,
                        repetitions=config.repetitions,
                        matrix_multiplications=PATH_MATRIX_MULTIPLICATIONS[path],
                    )
                )
                group_indices[path] += 1
                order_in_block += 1

            isolated_paths: list[PathName] = [
                path for path in ("first", "second") if path in path_set
            ]
            if isolated_paths:
                rng.shuffle(isolated_paths)
            for path in isolated_paths:
                entries.append(
                    ScheduleEntry(
                        mode=mode,
                        comparison_id=comparison.comparison_id,
                        case_id=case_id(comparison.comparison_id, mode, path),
                        analytical_configuration_id=comparison.analytical_configuration_id(
                            path
                        ),
                        grid=comparison.grid,
                        path=path,
                        workload_rows=comparison.workload_rows,
                        rank=comparison.rank,
                        block=block,
                        pair_index=pair_index,
                        order_in_block=order_in_block,
                        block_entry_index=order_in_block,
                        case_group_index=group_indices[path],
                        paired_with=None,
                        repetitions=config.repetitions,
                        matrix_multiplications=PATH_MATRIX_MULTIPLICATIONS[path],
                    )
                )
                group_indices[path] += 1
                order_in_block += 1
    return tuple(entries)


def build_schedule(
    comparisons: tuple[ComparisonSpec, ...] | list[ComparisonSpec],
    config: BenchmarkConfig,
    modes: tuple[ReuseMode, ...] | list[ReuseMode] = REUSE_MODES,
    paths: Sequence[str] = PATHS,
) -> tuple[ScheduleEntry, ...]:
    """Build the full schedule, processing one comparison/mode context at a time."""
    selected_paths = _validate_paths(paths)
    entries: list[ScheduleEntry] = []
    for mode in modes:
        if mode not in REUSE_MODES:
            raise ValueError(f"unknown reuse mode {mode!r}; expected one of {REUSE_MODES}")
        for comparison in comparisons:
            entries.extend(
                build_comparison_schedule(comparison, mode, config, paths=selected_paths)
            )
    return tuple(entries)


_SCHEDULE_DIGEST_FIELDS = (
    "mode",
    "comparison_id",
    "case_id",
    "analytical_configuration_id",
    "path",
    "workload_rows",
    "rank",
    "block",
    "pair_index",
    "order_in_block",
    "block_entry_index",
    "case_group_index",
    "paired_with",
    "repetitions",
    "matrix_multiplications",
)


def schedule_digest(entries: tuple[ScheduleEntry, ...] | list[ScheduleEntry]) -> str:
    """Return a stable SHA-256 digest of the full schedule ordering and grouping."""
    hasher = hashlib.sha256()
    for entry in entries:
        values = [str(getattr(entry, field)) for field in _SCHEDULE_DIGEST_FIELDS]
        hasher.update("|".join(values).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def schedule_preview(
    entries: tuple[ScheduleEntry, ...] | list[ScheduleEntry], limit: int = 8
) -> list[dict[str, object]]:
    """Return the first schedule entries as plain dictionaries for metadata."""
    preview: list[dict[str, object]] = []
    for entry in list(entries)[:limit]:
        preview.append({field: getattr(entry, field) for field in _SCHEDULE_DIGEST_FIELDS})
    return preview


@dataclass(frozen=True)
class PlanCounts:
    """Counts derived from a comparison list, config and reuse modes."""

    comparisons: int
    modes: int
    projection_configurations: int
    path_comparisons: int
    timed_groups_per_path_per_comparison: int
    timed_groups: int
    operator_executions: int
    matrix_multiplications: int
    warmup_operator_executions: int
    warmup_matrix_multiplications: int
    optional_wall_timing_groups: int

    def as_dict(self) -> dict[str, int]:
        return {
            "comparisons": self.comparisons,
            "modes": self.modes,
            "unique_projection_configurations": self.projection_configurations,
            "path_comparisons": self.path_comparisons,
            "timed_groups_per_path_per_comparison": self.timed_groups_per_path_per_comparison,
            "timed_groups": self.timed_groups,
            "operator_executions": self.operator_executions,
            "matrix_multiplications": self.matrix_multiplications,
            "warmup_operator_executions": self.warmup_operator_executions,
            "warmup_matrix_multiplications": self.warmup_matrix_multiplications,
            "optional_wall_timing_groups": self.optional_wall_timing_groups,
        }


def derive_counts(
    comparisons: tuple[ComparisonSpec, ...] | list[ComparisonSpec],
    config: BenchmarkConfig,
    modes: tuple[ReuseMode, ...] | list[ReuseMode] = REUSE_MODES,
    paths: Sequence[str] = PATHS,
) -> PlanCounts:
    """Derive timed and warm-up counts from the schedule definition.

    ``matrix_multiplications`` counts one for dense/first/second paths and two
    for the complete factored path per operator execution. Warm-up and the
    optional synchronized wall timing pass are reported separately and excluded
    from the default timed totals. Actual CUDA kernel launch counts require a
    trace and may differ from matrix-multiplication counts.
    """
    selected_paths = _validate_paths(paths)
    n_comparisons = len(comparisons)
    n_modes = len(modes)
    n_configs = len(projection_configurations(comparisons))
    n_cases = n_comparisons * n_modes * len(selected_paths)
    groups_per_path = config.blocks * config.groups_per_block
    timed_groups = n_cases * groups_per_path
    operator_executions = timed_groups * config.repetitions
    mm_per_context = sum(PATH_MATRIX_MULTIPLICATIONS[path] for path in selected_paths)
    matrix_multiplications = (
        n_comparisons
        * n_modes
        * mm_per_context
        * groups_per_path
        * config.repetitions
    )
    warmup_operator_executions = n_cases * config.warmup_executions
    warmup_matrix_multiplications = (
        n_comparisons * n_modes * mm_per_context * config.warmup_executions
    )
    return PlanCounts(
        comparisons=n_comparisons,
        modes=n_modes,
        projection_configurations=n_configs,
        path_comparisons=n_cases,
        timed_groups_per_path_per_comparison=groups_per_path,
        timed_groups=timed_groups,
        operator_executions=operator_executions,
        matrix_multiplications=matrix_multiplications,
        warmup_operator_executions=warmup_operator_executions,
        warmup_matrix_multiplications=warmup_matrix_multiplications,
        optional_wall_timing_groups=timed_groups,
    )


def rotation_slots(
    num_groups: int,
    repetitions: int = DEFAULT_REPETITIONS,
    pool_size: int = DEFAULT_POOL_SIZE,
    initial_cursor: int = 0,
) -> tuple[tuple[int, ...], ...]:
    """Return pool slots for each group, rotating on every repetition.

    The cursor advances by one repetition for every operator execution, including
    across group boundaries. With ``pool_size=8``, ``repetitions=10`` and a fresh
    cursor at zero, the first two groups use
    ``(0,1,2,3,4,5,6,7,0,1)`` and ``(2,3,4,5,6,7,0,1,2,3)``.
    """
    num_groups = require_positive_int("num_groups", num_groups)
    repetitions = require_positive_int("repetitions", repetitions)
    pool_size = require_positive_int("pool_size", pool_size)
    if isinstance(initial_cursor, bool) or not isinstance(initial_cursor, int):
        raise TypeError(f"initial_cursor must be an integer, got {initial_cursor!r}")
    cursor = initial_cursor % pool_size
    groups: list[tuple[int, ...]] = []
    for _ in range(num_groups):
        groups.append(
            tuple((cursor + offset) % pool_size for offset in range(repetitions))
        )
        cursor = (cursor + repetitions) % pool_size
    return tuple(groups)


def case_slot_sequences(
    mode: ReuseMode,
    num_groups: int,
    repetitions: int = DEFAULT_REPETITIONS,
    pool_size: int = DEFAULT_POOL_SIZE,
    initial_cursor: int = 0,
) -> tuple[tuple[int, ...], ...]:
    """Return per-case pool slot sequences for repeated or rotating weights.

    A fresh cursor at zero is used for every case, including isolated first and
    second products. Repeated mode always uses slot zero; rotating mode advances
    the cursor on every operator repetition across group boundaries.
    """
    if mode == "repeated_weights":
        num_groups = require_positive_int("num_groups", num_groups)
        repetitions = require_positive_int("repetitions", repetitions)
        return tuple(tuple(0 for _ in range(repetitions)) for _ in range(num_groups))
    if mode == "rotating_weights":
        return rotation_slots(
            num_groups,
            repetitions=repetitions,
            pool_size=pool_size,
            initial_cursor=initial_cursor,
        )
    raise ValueError(f"unknown reuse mode {mode!r}; expected one of {REUSE_MODES}")


@dataclass(frozen=True)
class MemoryEstimate:
    """Conservative live tensor bytes for one comparison/mode context.

    The estimate includes the input, the dense and factored weight pools
    (one set for repeated weights, ``pool_size`` sets for rotating weights),
    three output buffers, two factored intermediates and the precomputed
    isolated second-product input. It excludes framework and CUDA workspaces as
    listed in :data:`MEMORY_EXCLUSIONS`.
    """

    comparison_id: str
    reuse_mode: ReuseMode
    pool_sets: int
    bytes_per_element: int
    input_bytes: int
    dense_weight_pool_bytes: int
    factored_weight_pool_bytes: int
    output_bytes: int
    intermediate_buffer_bytes: int
    total_bytes: int

    def as_dict(self) -> dict[str, object]:
        return {
            "comparison_id": self.comparison_id,
            "reuse_mode": self.reuse_mode,
            "pool_sets": self.pool_sets,
            "bytes_per_element": self.bytes_per_element,
            "input_bytes": self.input_bytes,
            "dense_weight_pool_bytes": self.dense_weight_pool_bytes,
            "factored_weight_pool_bytes": self.factored_weight_pool_bytes,
            "output_bytes": self.output_bytes,
            "intermediate_buffer_bytes": self.intermediate_buffer_bytes,
            "total_bytes": self.total_bytes,
            "total_mib": self.total_bytes / (1024**2),
            "exclusions": list(MEMORY_EXCLUSIONS),
        }


def estimate_comparison_memory(
    comparison: ComparisonSpec,
    mode: ReuseMode,
    *,
    pool_size: int = DEFAULT_POOL_SIZE,
) -> MemoryEstimate:
    """Estimate live tensor bytes for one comparison in one reuse mode."""
    if mode not in REUSE_MODES:
        raise ValueError(f"unknown reuse mode {mode!r}; expected one of {REUSE_MODES}")
    pool_size = require_positive_int("pool_size", pool_size)
    pool_sets = 1 if mode == "repeated_weights" else pool_size
    m, k, n, r = (
        comparison.workload_rows,
        comparison.in_features,
        comparison.out_features,
        comparison.rank,
    )
    b = comparison.bytes_per_element
    input_bytes = m * k * b
    dense_weight_pool_bytes = pool_sets * n * k * b
    factored_weight_pool_bytes = pool_sets * (r * k + n * r) * b
    # Dense output, factored output and isolated-second output.
    output_bytes = 3 * m * n * b
    # Complete-path intermediate, isolated-first output and prepared isolated-second input.
    intermediate_buffer_bytes = 3 * m * r * b
    total_bytes = (
        input_bytes
        + dense_weight_pool_bytes
        + factored_weight_pool_bytes
        + output_bytes
        + intermediate_buffer_bytes
    )
    return MemoryEstimate(
        comparison_id=comparison.comparison_id,
        reuse_mode=mode,
        pool_sets=pool_sets,
        bytes_per_element=b,
        input_bytes=input_bytes,
        dense_weight_pool_bytes=dense_weight_pool_bytes,
        factored_weight_pool_bytes=factored_weight_pool_bytes,
        output_bytes=output_bytes,
        intermediate_buffer_bytes=intermediate_buffer_bytes,
        total_bytes=total_bytes,
    )


class MemoryBudgetExceeded(RuntimeError):
    """Raised before allocation when the estimated live tensor bytes exceed budget."""

    def __init__(self, estimate: MemoryEstimate, budget_bytes: int) -> None:
        self.estimate = estimate
        self.budget_bytes = budget_bytes
        super().__init__(
            f"live tensor estimate for {estimate.comparison_id} "
            f"({estimate.reuse_mode}) is {estimate.total_bytes} bytes "
            f"({estimate.total_bytes / (1024**2):.1f} MiB), exceeding the "
            f"configured budget of {budget_bytes} bytes "
            f"({budget_bytes / (1024**2):.1f} MiB)"
        )


def enforce_memory_budget(estimate: MemoryEstimate, budget_bytes: int) -> None:
    """Raise :class:`MemoryBudgetExceeded` if an estimate exceeds the budget."""
    budget_bytes = require_positive_int("budget_bytes", budget_bytes)
    if estimate.total_bytes > budget_bytes:
        raise MemoryBudgetExceeded(estimate, budget_bytes)


def estimate_plan_memory(
    comparisons: tuple[ComparisonSpec, ...] | list[ComparisonSpec],
    config: BenchmarkConfig,
    modes: tuple[ReuseMode, ...] | list[ReuseMode] = REUSE_MODES,
) -> list[MemoryEstimate]:
    """Return memory estimates for every comparison/mode context in the plan."""
    estimates: list[MemoryEstimate] = []
    for mode in modes:
        for comparison in comparisons:
            estimates.append(
                estimate_comparison_memory(
                    comparison, mode, pool_size=config.pool_size
                )
            )
    return estimates


def peak_memory_estimate(
    comparisons: tuple[ComparisonSpec, ...] | list[ComparisonSpec],
    config: BenchmarkConfig,
    modes: tuple[ReuseMode, ...] | list[ReuseMode] = REUSE_MODES,
) -> MemoryEstimate:
    """Return the largest comparison/mode memory estimate in the plan."""
    estimates = estimate_plan_memory(comparisons, config, modes)
    if not estimates:
        raise ValueError("plan must contain at least one comparison and mode")
    return max(estimates, key=lambda estimate: estimate.total_bytes)


def tensor_scales(comparison: ComparisonSpec) -> dict[str, float]:
    """Return documented standard-deviation scales for synthetic tensors.

    Inputs are standard normal; dense and first-factor weights scale as
    ``1/sqrt(K)``; second-factor weights scale as ``1/sqrt(r)`` so that dense
    and factored outputs have comparable unit-scale magnitude.
    """
    return {
        "input": 1.0,
        "dense_weight": 1.0 / math.sqrt(comparison.in_features),
        "first_factor": 1.0 / math.sqrt(comparison.in_features),
        "second_factor": 1.0 / math.sqrt(comparison.rank),
    }
