"""PyTorch synthetic projection operators, paired measurement and device timing.

PyTorch is imported lazily inside functions so importing this module does not
require the optional benchmark extra. Numerical operations, preparation,
timing and dispatch are separated from scheduling (:mod:`synthetic_projection`)
and summaries/output (:mod:`benchmark_results`).

Layout convention (PyTorch linear layout, eager inference mode, no bias or
activation): ``X[M,K]``, ``W[N,K]``, ``A[r,K]``, ``B[N,r]``. The dense path
computes ``X @ W.T``; the complete factored path computes ``(X @ A.T) @ B.T``
with no synchronization between the two dependent products.

Timing uses CUDA events for CUDA device time (never synchronizing inside a
group of repetitions), and a clearly labelled ``perf_counter`` timer only for
local CPU smoke checks or the optional synchronized wall-time pass. Timed
regions exclude setup, transfers, random generation, allocation, warm-up,
validation, profiling and serialization.
"""

from __future__ import annotations

import hashlib
import math
import platform
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence

from ._validation import require_positive_int
from .synthetic_projection import (
    BenchmarkConfig,
    ComparisonSpec,
    PATHS,
    REUSE_MODES,
    ReuseMode,
    ScheduleEntry,
    build_schedule,
    case_id,
    case_slot_sequences,
    derive_counts,
    enforce_memory_budget,
    estimate_comparison_memory,
    estimate_plan_memory,
    peak_memory_estimate,
    schedule_digest,
    schedule_preview,
    tensor_scales,
)

PRECISION_ELEMENT_BYTES: dict[str, int] = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "float64": 8,
}
TIMING_METHOD_DESCRIPTIONS: dict[str, str] = {
    "cuda_event": "CUDA event elapsed time around a group of operator repetitions",
    "cuda_synchronized_wall": "Optional synchronized host wall time around a group",
    "cpu_perf_counter_smoke": "CPU smoke-only perf_counter timing; not GPU evidence",
}
EVIDENCE_SCOPES: dict[str, str] = {
    "cuda_event": "cuda_device_time",
    "cuda_synchronized_wall": "optional_cuda_wall_time",
    "cpu_perf_counter_smoke": "cpu_smoke_only_not_gpu_evidence",
}
SANITY_TOLERANCE = 1e-9
SANITY_DIMS = {"M": 3, "K": 5, "N": 7, "r": 3}
MAX_LOCAL_THREADS = 2


class CudaUnavailableError(RuntimeError):
    """Raised when a CUDA device is requested but PyTorch reports no CUDA."""


def import_torch() -> Any:
    """Import PyTorch lazily and raise a helpful error when it is not installed."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise RuntimeError(
            "PyTorch is required for the synthetic projection benchmark. "
            "Install the optional benchmark dependencies with `uv sync --extra benchmark`."
        ) from exc
    return torch


def resolve_device(torch_module: Any, requested: str) -> str:
    """Resolve ``cpu`` or ``cuda[:index]``; fail clearly when CUDA is unavailable."""
    if not isinstance(requested, str) or not requested:
        raise ValueError("device must be a non-empty string such as 'cpu' or 'cuda'")
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda"):
        if not bool(torch_module.cuda.is_available()):
            raise CudaUnavailableError(
                f"CUDA device {requested!r} was requested but torch.cuda.is_available() "
                "is False. Use --device cpu for the labelled CPU smoke test, or run on a "
                "CUDA-enabled machine for GPU timing."
            )
        if ":" in requested:
            index_text = requested.split(":", 1)[1]
            try:
                index = int(index_text)
            except ValueError as exc:
                raise ValueError(f"invalid CUDA device {requested!r}") from exc
            if index < 0 or index >= int(torch_module.cuda.device_count()):
                raise ValueError(
                    f"CUDA device index {index} is out of range for "
                    f"{int(torch_module.cuda.device_count())} visible device(s)"
                )
        return requested
    raise ValueError(f"unsupported device {requested!r}; expected 'cpu' or 'cuda[:index]'")


def configure_threads(torch_module: Any, threads: int) -> int:
    """Bound local CPU library threads; local runs allow at most two threads."""
    threads = require_positive_int("threads", threads)
    if threads > MAX_LOCAL_THREADS:
        raise ValueError(
            f"threads must be between 1 and {MAX_LOCAL_THREADS} for bounded local CPU runs, "
            f"got {threads}"
        )
    torch_module.set_num_threads(threads)
    return threads


def _resolve_dtype(torch_module: Any, precision: str) -> Any:
    if precision not in PRECISION_ELEMENT_BYTES:
        raise ValueError(
            f"unknown precision {precision!r}; expected one of {sorted(PRECISION_ELEMENT_BYTES)}"
        )
    return getattr(torch_module, precision)


def _derive_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _random_tensor(
    torch_module: Any,
    shape: tuple[int, ...],
    scale: float,
    *,
    device: str,
    dtype: Any,
    seed: int,
) -> Any:
    generator = torch_module.Generator(device=device)
    generator.manual_seed(seed)
    generation_dtype = (
        torch_module.float64 if dtype == torch_module.float64 else torch_module.float32
    )
    values = torch_module.randn(
        shape, generator=generator, device=device, dtype=generation_dtype
    )
    values = values * float(scale)
    if values.dtype != dtype:
        values = values.to(dtype=dtype)
    return values


@dataclass(frozen=True)
class OperandSet:
    """Precomputed operand references for one weight-pool slot and path.

    ``slot`` identifies the pool entry. For the complete factored path, both
    ``A`` and ``B`` views come from the same slot. Tensors are references to
    prepared views; no tensor is copied inside the timed loop.
    """

    slot: int
    tensors: tuple[Any, ...]


@dataclass(frozen=True)
class PreparedCase:
    """Precomputed operand groups and dispatch closure for one path case."""

    case_id: str
    path: str
    groups: tuple[tuple[OperandSet, ...], ...]
    dispatch: Callable[[OperandSet], None]
    warmup_operand: OperandSet


@dataclass(frozen=True)
class PreparedComparison:
    """All tensors, views, buffers and operand sequences for one comparison/mode."""

    comparison: ComparisonSpec
    reuse_mode: ReuseMode
    device: str
    precision: str
    pool_sets: int
    memory: Any
    x: Any
    w_pool: tuple[Any, ...]
    a_pool: tuple[Any, ...]
    b_pool: tuple[Any, ...]
    w_t_pool: tuple[Any, ...]
    a_t_pool: tuple[Any, ...]
    b_t_pool: tuple[Any, ...]
    buffers: Mapping[str, Any]
    operand_sets_by_path: Mapping[str, tuple[OperandSet, ...]]
    cases: Mapping[str, PreparedCase]
    seed: int


def _make_dispatch(
    torch_module: Any,
    path: str,
    x: Any,
    buffers: Mapping[str, Any],
) -> Callable[[OperandSet], None]:
    if path == "dense":
        output = buffers["y_dense"]

        def dispatch(operands: OperandSet) -> None:
            torch_module.mm(x, operands.tensors[0], out=output)

        return dispatch
    if path == "factored":
        intermediate = buffers["z_factored"]
        output = buffers["y_factored"]

        def dispatch(operands: OperandSet) -> None:
            a_t, b_t = operands.tensors
            torch_module.mm(x, a_t, out=intermediate)
            torch_module.mm(intermediate, b_t, out=output)

        return dispatch
    if path == "first":
        output_first = buffers["z_first"]

        def dispatch(operands: OperandSet) -> None:
            torch_module.mm(x, operands.tensors[0], out=output_first)

        return dispatch
    if path == "second":
        z_isolated = buffers["z_iso"]
        output_second = buffers["y_second"]

        def dispatch(operands: OperandSet) -> None:
            torch_module.mm(z_isolated, operands.tensors[0], out=output_second)

        return dispatch
    raise ValueError(f"unknown path {path!r}")


def prepare_comparison(
    torch_module: Any,
    comparison: ComparisonSpec,
    mode: ReuseMode,
    config: BenchmarkConfig,
    *,
    device: str = "cpu",
    precision: str = "bfloat16",
    enforce_budget: bool = True,
) -> PreparedComparison:
    """Allocate seeded tensors, views, output buffers and operand sequences.

    The live tensor budget is checked before any benchmark tensor allocation.
    All setup, random generation, view creation and precomputation of the
    isolated second-product input happen before warm-up and timing.
    """
    if mode not in REUSE_MODES:
        raise ValueError(f"unknown reuse mode {mode!r}; expected one of {REUSE_MODES}")
    if precision not in PRECISION_ELEMENT_BYTES:
        raise ValueError(
            f"unknown precision {precision!r}; expected one of {sorted(PRECISION_ELEMENT_BYTES)}"
        )
    if PRECISION_ELEMENT_BYTES[precision] != comparison.bytes_per_element:
        raise ValueError(
            f"precision {precision!r} uses {PRECISION_ELEMENT_BYTES[precision]} bytes per element, "
            f"but comparison declares {comparison.bytes_per_element}"
        )
    device = resolve_device(torch_module, device)
    estimate = estimate_comparison_memory(comparison, mode, pool_size=config.pool_size)
    if enforce_budget:
        enforce_memory_budget(estimate, config.memory_budget_bytes)

    dtype = _resolve_dtype(torch_module, precision)
    m = comparison.workload_rows
    k = comparison.in_features
    n = comparison.out_features
    r = comparison.rank
    pool_sets = 1 if mode == "repeated_weights" else config.pool_size
    scales = tensor_scales(comparison)

    with torch_module.inference_mode():
        x = _random_tensor(
            torch_module,
            (m, k),
            scales["input"],
            device=device,
            dtype=dtype,
            seed=_derive_seed(config.seed, f"{comparison.comparison_id}:X"),
        )
        w_pool = tuple(
            _random_tensor(
                torch_module,
                (n, k),
                scales["dense_weight"],
                device=device,
                dtype=dtype,
                seed=_derive_seed(config.seed, f"{comparison.comparison_id}:W:{slot}"),
            )
            for slot in range(pool_sets)
        )
        a_pool = tuple(
            _random_tensor(
                torch_module,
                (r, k),
                scales["first_factor"],
                device=device,
                dtype=dtype,
                seed=_derive_seed(config.seed, f"{comparison.comparison_id}:A:{slot}"),
            )
            for slot in range(pool_sets)
        )
        b_pool = tuple(
            _random_tensor(
                torch_module,
                (n, r),
                scales["second_factor"],
                device=device,
                dtype=dtype,
                seed=_derive_seed(config.seed, f"{comparison.comparison_id}:B:{slot}"),
            )
            for slot in range(pool_sets)
        )

        w_t_pool = tuple(weight.T for weight in w_pool)
        a_t_pool = tuple(weight.T for weight in a_pool)
        b_t_pool = tuple(weight.T for weight in b_pool)

        buffers = {
            "y_dense": torch_module.empty((m, n), device=device, dtype=dtype),
            "y_factored": torch_module.empty((m, n), device=device, dtype=dtype),
            "z_factored": torch_module.empty((m, r), device=device, dtype=dtype),
            "z_first": torch_module.empty((m, r), device=device, dtype=dtype),
            "y_second": torch_module.empty((m, n), device=device, dtype=dtype),
            "z_iso": torch_module.empty((m, r), device=device, dtype=dtype),
        }
        # Prepare the isolated second product's input in advance (outside timing).
        torch_module.mm(x, a_t_pool[0], out=buffers["z_iso"])

        dense_sets = tuple(
            OperandSet(slot, (w_t_pool[slot],)) for slot in range(pool_sets)
        )
        first_sets = tuple(
            OperandSet(slot, (a_t_pool[slot],)) for slot in range(pool_sets)
        )
        second_sets = tuple(
            OperandSet(slot, (b_t_pool[slot],)) for slot in range(pool_sets)
        )
        factored_sets = tuple(
            OperandSet(slot, (a_t_pool[slot], b_t_pool[slot]))
            for slot in range(pool_sets)
        )
        operand_sets_by_path: dict[str, tuple[OperandSet, ...]] = {
            "dense": dense_sets,
            "factored": factored_sets,
            "first": first_sets,
            "second": second_sets,
        }

        slot_sequences = case_slot_sequences(
            mode,
            config.timed_groups_per_path,
            repetitions=config.repetitions,
            pool_size=config.pool_size,
        )
        cases: dict[str, PreparedCase] = {}
        for path in PATHS:
            operand_sets = operand_sets_by_path[path]
            groups = tuple(
                tuple(operand_sets[slot] for slot in group_slots)
                for group_slots in slot_sequences
            )
            identifier = case_id(comparison.comparison_id, mode, path)
            cases[identifier] = PreparedCase(
                case_id=identifier,
                path=path,
                groups=groups,
                dispatch=_make_dispatch(torch_module, path, x, buffers),
                warmup_operand=operand_sets[0],
            )

    return PreparedComparison(
        comparison=comparison,
        reuse_mode=mode,
        device=device,
        precision=precision,
        pool_sets=pool_sets,
        memory=estimate,
        x=x,
        w_pool=w_pool,
        a_pool=a_pool,
        b_pool=b_pool,
        w_t_pool=w_t_pool,
        a_t_pool=a_t_pool,
        b_t_pool=b_t_pool,
        buffers=buffers,
        operand_sets_by_path=operand_sets_by_path,
        cases=cases,
        seed=config.seed,
    )


def execute_groups(
    groups: Sequence[Sequence[OperandSet]],
    dispatch: Callable[[OperandSet], None],
) -> None:
    """Execute precomputed operand groups with no allocation or synchronization."""
    for group in groups:
        for operands in group:
            dispatch(operands)


def warmup_comparison(torch_module: Any, prepared: PreparedComparison, warmup_executions: int) -> None:
    """Run the configured warm-up executions for every path in inference mode."""
    warmup_executions = require_positive_int("warmup_executions", warmup_executions)
    with torch_module.inference_mode():
        for path in PATHS:
            identifier = case_id(prepared.comparison.comparison_id, prepared.reuse_mode, path)
            case = prepared.cases[identifier]
            operand = case.warmup_operand
            for _ in range(warmup_executions):
                case.dispatch(operand)


def reconstruction_sanity_check(
    torch_module: Any,
    device: str = "cpu",
    seed: int = 0,
) -> dict[str, object]:
    """Untimed float64 reconstruction check against explicit ``W = B @ A``.

    Dense uses the reconstructed weight; the complete factored path computes
    ``(X @ A.T) @ B.T``; isolated first and second products are checked against
    the same reference. Run on the target device before any timing begins.
    """
    device = resolve_device(torch_module, device)
    m, k, n, r = (
        SANITY_DIMS["M"],
        SANITY_DIMS["K"],
        SANITY_DIMS["N"],
        SANITY_DIMS["r"],
    )
    dtype = torch_module.float64
    with torch_module.inference_mode():
        x = _random_tensor(
            torch_module,
            (m, k),
            1.0,
            device=device,
            dtype=dtype,
            seed=_derive_seed(seed, "sanity:X"),
        )
        a = _random_tensor(
            torch_module,
            (r, k),
            1.0 / math.sqrt(k),
            device=device,
            dtype=dtype,
            seed=_derive_seed(seed, "sanity:A"),
        )
        b = _random_tensor(
            torch_module,
            (n, r),
            1.0 / math.sqrt(r),
            device=device,
            dtype=dtype,
            seed=_derive_seed(seed, "sanity:B"),
        )
        # Explicitly reconstructed dense weight W = B @ A in PyTorch layout [N, K].
        w_reconstructed = torch_module.mm(b, a)
        x_w_t = torch_module.matmul(x, w_reconstructed.T)
        x_a_t = torch_module.matmul(x, a.T)
        reference_chain = torch_module.matmul(x_a_t, b.T)

        dense_out = torch_module.empty((m, n), device=device, dtype=dtype)
        torch_module.mm(x, w_reconstructed.T, out=dense_out)

        z_isolated = torch_module.empty((m, r), device=device, dtype=dtype)
        torch_module.mm(x, a.T, out=z_isolated)
        y_second = torch_module.empty((m, n), device=device, dtype=dtype)
        torch_module.mm(z_isolated, b.T, out=y_second)

        z_complete = torch_module.empty((m, r), device=device, dtype=dtype)
        y_complete = torch_module.empty((m, n), device=device, dtype=dtype)
        torch_module.mm(x, a.T, out=z_complete)
        torch_module.mm(z_complete, b.T, out=y_complete)

        errors = {
            "dense_vs_matmul_reference": float(
                (dense_out - x_w_t).abs().max().item()
            ),
            "isolated_first_vs_x_at": float(
                (z_isolated - x_a_t).abs().max().item()
            ),
            "isolated_second_vs_chain": float(
                (y_second - reference_chain).abs().max().item()
            ),
            "complete_vs_rectangular_chain": float(
                (y_complete - reference_chain).abs().max().item()
            ),
            "complete_vs_reconstructed_dense": float(
                (y_complete - dense_out).abs().max().item()
            ),
        }
    max_error = max(errors.values())
    passed = max_error <= SANITY_TOLERANCE
    return {
        "dtype": "float64",
        "device": device,
        "seed": seed,
        "dimensions": dict(SANITY_DIMS),
        "reconstruction": "W = B @ A; dense = X @ W.T; complete = (X @ A.T) @ B.T",
        "tolerance": SANITY_TOLERANCE,
        "max_abs_error": max_error,
        "errors": errors,
        "passed": passed,
        "timed": False,
    }


def _measurement_record(
    entry: ScheduleEntry,
    elapsed_s: float,
    timing_method: str,
    device: str,
    precision: str,
) -> dict[str, object]:
    return {
        "mode": entry.mode,
        "comparison_id": entry.comparison_id,
        "case_id": entry.case_id,
        "analytical_configuration_id": entry.analytical_configuration_id,
        "grid": entry.grid,
        "path": entry.path,
        "workload_rows": entry.workload_rows,
        "rank": entry.rank,
        "block": entry.block,
        "pair_index": entry.pair_index,
        "order_in_block": entry.order_in_block,
        "block_entry_index": entry.block_entry_index,
        "case_group_index": entry.case_group_index,
        "paired_with": entry.paired_with,
        "repetitions": entry.repetitions,
        "matrix_multiplications": entry.matrix_multiplications,
        "elapsed_s": elapsed_s,
        "seconds_per_rep": elapsed_s / entry.repetitions,
        "timing_method": timing_method,
        "device": device,
        "precision": precision,
    }


def _entries_by_block(
    entries: Sequence[ScheduleEntry],
) -> dict[int, list[ScheduleEntry]]:
    grouped: dict[int, list[ScheduleEntry]] = {}
    for entry in entries:
        grouped.setdefault(entry.block, []).append(entry)
    return grouped


def run_cuda_event_measurements(
    torch_module: Any,
    prepared: PreparedComparison,
    entries: Sequence[ScheduleEntry],
    *,
    timing_method: str = "cuda_event",
) -> list[dict[str, object]]:
    """Measure each group with CUDA events; synchronize only at block boundaries.

    Repetitions inside a group run back-to-back with no synchronization; the
    complete factored dispatch issues both ``mm`` calls on the same stream with
    no synchronization between them. Group elapsed time is divided by the
    group's repetitions to form one observation.
    """
    if not prepared.device.startswith("cuda"):
        raise ValueError("CUDA event measurements require a CUDA device")
    if not bool(torch_module.cuda.is_available()):
        raise CudaUnavailableError("CUDA event measurements requested without CUDA")
    measurements: list[dict[str, object]] = []
    blocks = _entries_by_block(entries)
    with torch_module.inference_mode():
        for block in sorted(blocks):
            pending: list[tuple[ScheduleEntry, Any, Any]] = []
            for entry in blocks[block]:
                case = prepared.cases[entry.case_id]
                group = case.groups[entry.case_group_index]
                start = torch_module.cuda.Event(enable_timing=True)
                end = torch_module.cuda.Event(enable_timing=True)
                start.record()
                for operands in group:
                    case.dispatch(operands)
                end.record()
                pending.append((entry, start, end))
            torch_module.cuda.synchronize()
            for entry, start, end in pending:
                elapsed_s = float(start.elapsed_time(end)) / 1000.0
                measurements.append(
                    _measurement_record(
                        entry,
                        elapsed_s,
                        timing_method,
                        prepared.device,
                        prepared.precision,
                    )
                )
    return measurements


def run_perf_counter_measurements(
    torch_module: Any,
    prepared: PreparedComparison,
    entries: Sequence[ScheduleEntry],
    *,
    timing_method: str,
    synchronize_cuda: bool = False,
) -> list[dict[str, object]]:
    """Measure groups with host ``perf_counter``; for CPU smoke or wall timing only."""
    measurements: list[dict[str, object]] = []
    with torch_module.inference_mode():
        for entry in entries:
            case = prepared.cases[entry.case_id]
            group = case.groups[entry.case_group_index]
            if synchronize_cuda:
                torch_module.cuda.synchronize()
            started = time.perf_counter()
            for operands in group:
                case.dispatch(operands)
            if synchronize_cuda:
                torch_module.cuda.synchronize()
            elapsed_s = time.perf_counter() - started
            measurements.append(
                _measurement_record(
                    entry,
                    elapsed_s,
                    timing_method,
                    prepared.device,
                    prepared.precision,
                )
            )
    return measurements


def measure_prepared_comparison(
    torch_module: Any,
    prepared: PreparedComparison,
    entries: Sequence[ScheduleEntry],
    config: BenchmarkConfig,
    *,
    timing_mode: Literal["cuda_events", "cpu_perf_counter"],
    include_wall_timing: bool = False,
) -> list[dict[str, object]]:
    """Warm up then measure one prepared comparison/mode in schedule order."""
    for entry in entries:
        if (
            entry.mode != prepared.reuse_mode
            or entry.comparison_id != prepared.comparison.comparison_id
        ):
            raise ValueError("schedule entries do not match the prepared comparison/mode")
    with torch_module.inference_mode():
        warmup_comparison(torch_module, prepared, config.warmup_executions)
        if timing_mode == "cuda_events":
            if not prepared.device.startswith("cuda"):
                raise ValueError("cuda_events timing requires a CUDA prepared comparison")
            torch_module.cuda.synchronize()
            measurements = run_cuda_event_measurements(torch_module, prepared, entries)
            if include_wall_timing:
                torch_module.cuda.synchronize()
                measurements.extend(
                    run_perf_counter_measurements(
                        torch_module,
                        prepared,
                        entries,
                        timing_method="cuda_synchronized_wall",
                        synchronize_cuda=True,
                    )
                )
            return measurements
        if timing_mode == "cpu_perf_counter":
            if prepared.device != "cpu":
                raise ValueError("cpu_perf_counter timing requires a CPU prepared comparison")
            return run_perf_counter_measurements(
                torch_module,
                prepared,
                entries,
                timing_method="cpu_perf_counter_smoke",
                synchronize_cuda=False,
            )
    raise ValueError(f"unknown timing_mode {timing_mode!r}")


def environment_info(torch_module: Any, device: str) -> dict[str, object]:
    """Collect software and device versions for run metadata."""
    info: dict[str, object] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(torch_module.__version__),
        "cuda_version": torch_module.version.cuda,
        "cudnn_version": torch_module.backends.cudnn.version(),
        "float32_matmul_precision": torch_module.get_float32_matmul_precision(),
        "num_threads": int(torch_module.get_num_threads()),
        "deterministic_algorithms": bool(
            torch_module.are_deterministic_algorithms_enabled()
        ),
        "cuda_available": bool(torch_module.cuda.is_available()),
        "device_count": int(torch_module.cuda.device_count()),
        "device_name": "cpu",
        "device_capability": None,
        "device_total_memory_bytes": None,
    }
    if device.startswith("cuda") and bool(torch_module.cuda.is_available()):
        torch_device = torch_module.device(device)
        index = 0 if torch_device.index is None else int(torch_device.index)
        properties = torch_module.cuda.get_device_properties(index)
        info.update(
            {
                "device_name": torch_module.cuda.get_device_name(index),
                "device_capability": f"{properties.major}.{properties.minor}",
                "device_total_memory_bytes": int(properties.total_memory),
                "matmul_allow_tf32": bool(torch_module.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch_module.backends.cudnn.allow_tf32),
            }
        )
    return info


def run_benchmark(
    torch_module: Any,
    comparisons: Sequence[ComparisonSpec],
    config: BenchmarkConfig,
    *,
    device: str = "cuda",
    reuse_modes: Sequence[ReuseMode] = REUSE_MODES,
    precision: str = "bfloat16",
    threads: int = 1,
    include_wall_timing: bool = False,
) -> dict[str, object]:
    """Run prepared paired measurements for every comparison and reuse mode.

    One comparison/mode context is prepared, measured and released at a time.
    Memory budgets are enforced before any benchmark tensor allocation, and an
    untimed float64 reconstruction check runs on the target device first.
    Returns raw timing measurements and a metadata dictionary; summaries and
    analytical linkage are performed separately by :mod:`benchmark_results`.
    """
    if not comparisons:
        raise ValueError("at least one comparison is required")
    modes = tuple(reuse_modes)
    if not modes:
        raise ValueError("at least one reuse mode is required")
    for mode in modes:
        if mode not in REUSE_MODES:
            raise ValueError(f"unknown reuse mode {mode!r}; expected one of {REUSE_MODES}")
    if precision not in PRECISION_ELEMENT_BYTES:
        raise ValueError(
            f"unknown precision {precision!r}; expected one of {sorted(PRECISION_ELEMENT_BYTES)}"
        )
    for comparison in comparisons:
        if PRECISION_ELEMENT_BYTES[precision] != comparison.bytes_per_element:
            raise ValueError(
                f"precision {precision!r} uses {PRECISION_ELEMENT_BYTES[precision]} bytes "
                f"per element, but comparison {comparison.comparison_id} declares "
                f"{comparison.bytes_per_element}"
            )
    device = resolve_device(torch_module, device)
    if device == "cpu":
        configure_threads(torch_module, threads)

    # Enforce the memory budget for every context before allocating any tensors.
    estimates = estimate_plan_memory(comparisons, config, modes)
    for estimate in estimates:
        enforce_memory_budget(estimate, config.memory_budget_bytes)

    sanity = reconstruction_sanity_check(torch_module, device=device, seed=config.seed)
    if not sanity["passed"]:
        raise RuntimeError(
            "untimed numerical reconstruction sanity check failed on device "
            f"{device}: {sanity['errors']}"
        )

    timing_mode: Literal["cuda_events", "cpu_perf_counter"] = (
        "cuda_events" if device.startswith("cuda") else "cpu_perf_counter"
    )
    timing_method = "cuda_event" if timing_mode == "cuda_events" else "cpu_perf_counter_smoke"
    full_schedule = build_schedule(comparisons, config, modes)
    grouped_entries: dict[tuple[str, str], list[ScheduleEntry]] = {}
    for entry in full_schedule:
        grouped_entries.setdefault((entry.mode, entry.comparison_id), []).append(entry)

    measurements: list[dict[str, object]] = []
    for mode in modes:
        for comparison in comparisons:
            prepared = prepare_comparison(
                torch_module,
                comparison,
                mode,
                config,
                device=device,
                precision=precision,
                enforce_budget=True,
            )
            entries = grouped_entries[(mode, comparison.comparison_id)]
            measurements.extend(
                measure_prepared_comparison(
                    torch_module,
                    prepared,
                    entries,
                    config,
                    timing_mode=timing_mode,
                    include_wall_timing=include_wall_timing,
                )
            )
            del prepared

    counts = derive_counts(comparisons, config, modes)
    peak = peak_memory_estimate(comparisons, config, modes)
    example_scales = tensor_scales(comparisons[0])
    run_info: dict[str, object] = {
        "timing_mode": timing_mode,
        "timing_method": timing_method,
        "timing_method_description": TIMING_METHOD_DESCRIPTIONS[timing_method],
        "evidence_scope": EVIDENCE_SCOPES[timing_method],
        "include_wall_timing": bool(include_wall_timing and timing_mode == "cuda_events"),
        "device": device,
        "precision": precision,
        "bytes_per_element": PRECISION_ELEMENT_BYTES[precision],
        "reuse_modes": list(modes),
        "seed": config.seed,
        "blocks": config.blocks,
        "groups_per_block": config.groups_per_block,
        "repetitions": config.repetitions,
        "warmup_executions": config.warmup_executions,
        "pool_size": config.pool_size,
        "timed_groups_per_path_per_comparison": config.timed_groups_per_path,
        "memory_budget_bytes": config.memory_budget_bytes,
        "memory_budget_estimate_mib": peak.total_bytes / (1024**2),
        "memory_estimates": [estimate.as_dict() for estimate in estimates],
        "peak_memory_estimate": peak.as_dict(),
        "counts": counts.as_dict(),
        "sanity_check": sanity,
        "environment": environment_info(torch_module, device),
        "schedule_sha256": schedule_digest(full_schedule),
        "schedule_preview": schedule_preview(full_schedule),
        "tensor_scales": {
            "input": example_scales["input"],
            "dense_weight": "N(0, 1/sqrt(K))",
            "first_factor": "N(0, 1/sqrt(K))",
            "second_factor": "N(0, 1/sqrt(r))",
            "example_comparison_id": comparisons[0].comparison_id,
            "example_values": example_scales,
        },
    }
    return {"measurements": measurements, "run_info": run_info}
