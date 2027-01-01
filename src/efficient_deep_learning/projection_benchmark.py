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
import subprocess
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
BF16_SANITY_DIMS = {"M": 8, "K": 32, "N": 64, "r": 16}
BF16_SANITY_TOLERANCE_RELATIVE_FROBENIUS = 0.02
EXPECTED_A10_NAME_SUBSTRING = "A10"
EXPECTED_A10_CAPABILITY = "8.6"
MAX_LOCAL_THREADS = 2


class CudaUnavailableError(RuntimeError):
    """Raised when a CUDA device is requested but PyTorch reports no CUDA."""


class DeviceCompatibilityError(RuntimeError):
    """Raised when the target device or precision is not supported or expected."""

    def __init__(self, message: str, diagnostics: Mapping[str, object]) -> None:
        self.diagnostics = dict(diagnostics)
        super().__init__(message)


class PreflightCheckError(RuntimeError):
    """Raised when an untimed numerical sanity check fails before timing."""

    def __init__(self, message: str, diagnostics: Mapping[str, object]) -> None:
        self.diagnostics = dict(diagnostics)
        super().__init__(message)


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
    """Precomputed operand groups, slot sequence and dispatch closure for one case."""

    case_id: str
    path: str
    groups: tuple[tuple[OperandSet, ...], ...]
    group_slots: tuple[tuple[int, ...], ...]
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
    shared_dense_input_seeds: bool = False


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
    shared_dense_input_seeds: bool = False,
) -> PreparedComparison:
    """Allocate seeded tensors, views, output buffers and operand sequences.

    The live tensor budget is checked before any benchmark tensor allocation.
    All setup, random generation, view creation and precomputation of the
    isolated second-product input happen before warm-up and timing. With
    ``shared_dense_input_seeds=True``, input ``X`` and dense pool weights ``W``
    are seeded by workload shape ``(M, K, N)`` rather than comparison ID, so the
    same M shares X and slot-0 W across rank comparisons and reuse modes; factor
    seeds remain comparison-ID based and therefore also match across modes.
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

    if shared_dense_input_seeds:
        x_seed_label = f"M{m}:K{k}:X"
        dense_weight_seed_prefix = f"M{m}:N{n}:W"
    else:
        x_seed_label = f"{comparison.comparison_id}:X"
        dense_weight_seed_prefix = f"{comparison.comparison_id}:W"

    with torch_module.inference_mode():
        x = _random_tensor(
            torch_module,
            (m, k),
            scales["input"],
            device=device,
            dtype=dtype,
            seed=_derive_seed(config.seed, x_seed_label),
        )
        w_pool = tuple(
            _random_tensor(
                torch_module,
                (n, k),
                scales["dense_weight"],
                device=device,
                dtype=dtype,
                seed=_derive_seed(config.seed, f"{dense_weight_seed_prefix}:{slot}"),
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
                group_slots=slot_sequences,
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
        shared_dense_input_seeds=shared_dense_input_seeds,
    )


def execute_groups(
    groups: Sequence[Sequence[OperandSet]],
    dispatch: Callable[[OperandSet], None],
) -> None:
    """Execute precomputed operand groups with no allocation or synchronization."""
    for group in groups:
        for operands in group:
            dispatch(operands)


def warmup_comparison(
    torch_module: Any,
    prepared: PreparedComparison,
    warmup_executions: int,
    paths: Sequence[str] = PATHS,
) -> None:
    """Run the configured warm-up executions for selected paths in inference mode."""
    warmup_executions = require_positive_int("warmup_executions", warmup_executions)
    selected_paths = tuple(paths)
    for path in selected_paths:
        if path not in PATHS:
            raise ValueError(f"unknown path {path!r}; expected one of {PATHS}")
    with torch_module.inference_mode():
        for path in selected_paths:
            identifier = case_id(prepared.comparison.comparison_id, prepared.reuse_mode, path)
            case = prepared.cases[identifier]
            operand = case.warmup_operand
            for _ in range(warmup_executions):
                case.dispatch(operand)


def cuda_device_diagnostics(
    torch_module: Any, device: str = "cuda"
) -> dict[str, object]:
    """Record GPU model, capability, BF16 support and driver when available."""
    device = resolve_device(torch_module, device)
    if not device.startswith("cuda"):
        raise ValueError("CUDA device diagnostics require a CUDA device")
    index = 0 if ":" not in device else int(device.split(":", 1)[1])
    properties = torch_module.cuda.get_device_properties(index)
    name = torch_module.cuda.get_device_name(index)
    capability = f"{properties.major}.{properties.minor}"
    if hasattr(torch_module.cuda, "is_bf16_supported"):
        bf16_supported = bool(torch_module.cuda.is_bf16_supported())
    else:  # pragma: no cover - older torch fallback
        bf16_supported = False
    driver_version = None
    nvidia_smi_lines: list[str] = []
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode == 0:
            nvidia_smi_lines = [
                line.strip() for line in completed.stdout.splitlines() if line.strip()
            ]
            if nvidia_smi_lines:
                parts = [part.strip() for part in nvidia_smi_lines[0].split(",")]
                if len(parts) >= 2:
                    driver_version = parts[1]
    except (OSError, subprocess.SubprocessError):
        nvidia_smi_lines = []
    return {
        "device": device,
        "device_index": index,
        "device_name": name,
        "device_capability": capability,
        "device_total_memory_bytes": int(getattr(properties, "total_memory", 0)),
        "multi_processor_count": int(getattr(properties, "multi_processor_count", 0)),
        "native_bf16_supported": bf16_supported,
        "cuda_available": bool(torch_module.cuda.is_available()),
        "device_count": int(torch_module.cuda.device_count()),
        "cuda_driver_version": driver_version,
        "nvidia_smi": nvidia_smi_lines,
    }


def require_expected_cuda_device(
    torch_module: Any,
    device: str = "cuda",
    *,
    expected_name_substring: str = EXPECTED_A10_NAME_SUBSTRING,
    expected_capability: str = EXPECTED_A10_CAPABILITY,
) -> dict[str, object]:
    """Fail clearly when the CUDA device or native BF16 support is unexpected."""
    diagnostics = cuda_device_diagnostics(torch_module, device)
    checks = {
        "name_matches": expected_name_substring.lower()
        in str(diagnostics["device_name"]).lower(),
        "capability_matches": diagnostics["device_capability"] == expected_capability,
        "native_bf16_supported": bool(diagnostics["native_bf16_supported"]),
    }
    diagnostics["expected_name_substring"] = expected_name_substring
    diagnostics["expected_capability"] = expected_capability
    diagnostics["checks"] = checks
    diagnostics["passed"] = all(checks.values())
    if not diagnostics["passed"]:
        raise DeviceCompatibilityError(
            "unexpected CUDA device or unsupported precision: "
            f"device_name={diagnostics['device_name']!r}, "
            f"capability={diagnostics['device_capability']!r}, "
            f"native_bf16_supported={diagnostics['native_bf16_supported']!r}; "
            f"expected name containing {expected_name_substring!r}, capability "
            f"{expected_capability!r} and native BF16 support. No fallback is used.",
            diagnostics,
        )
    return diagnostics


def bf16_sanity_check(
    torch_module: Any,
    device: str = "cuda",
    seed: int = 0,
) -> dict[str, object]:
    """Untimed BF16 operator check against higher-precision rounded-operand references.

    Uses the actual prepared operators, transposed views and preallocated
    buffers on a small fixed shape. Dense and isolated products are compared
    with CPU float64 references computed from the same BF16-rounded operands.
    The complete factored path is compared with a float64 reference that
    explicitly rounds the first-product intermediate to BF16 before the second
    product, so intermediate BF16 rounding is accounted for rather than
    requiring exact BF16 associativity. The unrounded float64 chain error is
    also reported for information. Dense and factored outputs use independent
    synthetic weights and are not required to be equal.
    """
    device = resolve_device(torch_module, device)
    if device.startswith("cuda") and not bool(torch_module.cuda.is_bf16_supported()):
        raise DeviceCompatibilityError(
            "native BF16 support is required for the CUDA BF16 sanity check",
            {"device": device, "native_bf16_supported": False},
        )
    m, k, n, r = (
        BF16_SANITY_DIMS["M"],
        BF16_SANITY_DIMS["K"],
        BF16_SANITY_DIMS["N"],
        BF16_SANITY_DIMS["r"],
    )
    specification = ComparisonSpec(
        m, r, in_features=k, out_features=n, bytes_per_element=2
    )
    micro_config = BenchmarkConfig(
        blocks=1,
        groups_per_block=1,
        repetitions=1,
        warmup_executions=1,
        pool_size=1,
        seed=seed,
        memory_budget_bytes=64 * 1024**2,
    )
    bf16 = torch_module.bfloat16
    fp64 = torch_module.float64
    cpu = "cpu"
    with torch_module.inference_mode():
        prepared = prepare_comparison(
            torch_module,
            specification,
            "repeated_weights",
            micro_config,
            device=device,
            precision="bfloat16",
        )
        # Execute the actual prepared closures and transposed views once each.
        for path in PATHS:
            case = prepared.cases[
                case_id(specification.comparison_id, "repeated_weights", path)
            ]
            case.dispatch(case.warmup_operand)

        buffers = prepared.buffers
        expected_shapes = {
            "y_dense": (m, n),
            "y_factored": (m, n),
            "z_first": (m, r),
            "y_second": (m, n),
            "z_iso": (m, r),
        }
        output_shapes = {
            name: list(tuple(buffers[name].shape)) for name in expected_shapes
        }
        shapes_ok = all(
            tuple(buffers[name].shape) == shape
            for name, shape in expected_shapes.items()
        )
        outputs_finite = {
            name: bool(torch_module.isfinite(buffers[name]).all().item())
            for name in expected_shapes
        }
        finite_ok = all(outputs_finite.values())

        # Move the BF16-rounded operands and outputs to CPU float64 (exact casts).
        x_hi = prepared.x.detach().to(device=cpu, dtype=fp64)
        w_hi = prepared.w_pool[0].detach().to(device=cpu, dtype=fp64)
        a_hi = prepared.a_pool[0].detach().to(device=cpu, dtype=fp64)
        b_hi = prepared.b_pool[0].detach().to(device=cpu, dtype=fp64)
        y_dense = buffers["y_dense"].detach().to(device=cpu, dtype=fp64)
        y_factored = buffers["y_factored"].detach().to(device=cpu, dtype=fp64)
        z_first = buffers["z_first"].detach().to(device=cpu, dtype=fp64)
        y_second = buffers["y_second"].detach().to(device=cpu, dtype=fp64)
        z_iso = buffers["z_iso"].detach().to(device=cpu, dtype=fp64)

        # Independent CPU float64 references using the same rounded BF16 operands.
        ref_z = torch_module.matmul(x_hi, a_hi.T)
        ref_y_dense = torch_module.matmul(x_hi, w_hi.T)
        ref_y_second = torch_module.matmul(z_iso, b_hi.T)
        ref_y_complete_unrounded = torch_module.matmul(ref_z, b_hi.T)
        ref_z_rounded = ref_z.to(dtype=bf16).to(dtype=fp64)
        ref_y_complete_rounded = torch_module.matmul(ref_z_rounded, b_hi.T)

        def relative_frobenius(actual: Any, reference: Any) -> float:
            denominator = max(float(reference.norm().item()), 1e-12)
            return float((actual - reference).norm().item()) / denominator

        def max_abs(actual: Any, reference: Any) -> float:
            return float((actual - reference).abs().max().item())

        relative_errors = {
            "dense_vs_fp64_rounded_reference": relative_frobenius(
                y_dense, ref_y_dense
            ),
            "prepared_iso_vs_fp64_rounded_reference": relative_frobenius(
                z_iso, ref_z
            ),
            "isolated_first_vs_fp64_rounded_reference": relative_frobenius(
                z_first, ref_z
            ),
            "isolated_second_vs_fp64_rounded_reference": relative_frobenius(
                y_second, ref_y_second
            ),
            "complete_vs_fp64_rounded_intermediate_reference": relative_frobenius(
                y_factored, ref_y_complete_rounded
            ),
            "complete_vs_fp64_unrounded_chain_reference": relative_frobenius(
                y_factored, ref_y_complete_unrounded
            ),
        }
        max_abs_errors = {
            "dense_vs_fp64_rounded_reference": max_abs(y_dense, ref_y_dense),
            "prepared_iso_vs_fp64_rounded_reference": max_abs(z_iso, ref_z),
            "isolated_first_vs_fp64_rounded_reference": max_abs(z_first, ref_z),
            "isolated_second_vs_fp64_rounded_reference": max_abs(y_second, ref_y_second),
            "complete_vs_fp64_rounded_intermediate_reference": max_abs(
                y_factored, ref_y_complete_rounded
            ),
        }

    checked_relative_errors = [
        relative_errors["dense_vs_fp64_rounded_reference"],
        relative_errors["prepared_iso_vs_fp64_rounded_reference"],
        relative_errors["isolated_first_vs_fp64_rounded_reference"],
        relative_errors["isolated_second_vs_fp64_rounded_reference"],
        relative_errors["complete_vs_fp64_rounded_intermediate_reference"],
    ]
    worst_relative_error = max(checked_relative_errors)
    passed = (
        shapes_ok
        and finite_ok
        and worst_relative_error <= BF16_SANITY_TOLERANCE_RELATIVE_FROBENIUS
    )
    return {
        "dtype": "bfloat16",
        "reference_dtype": "float64 on CPU",
        "device": device,
        "seed": seed,
        "dimensions": dict(BF16_SANITY_DIMS),
        "output_shapes": output_shapes,
        "shapes_ok": shapes_ok,
        "outputs_finite": outputs_finite,
        "finite_ok": finite_ok,
        "tolerance_relative_frobenius": BF16_SANITY_TOLERANCE_RELATIVE_FROBENIUS,
        "relative_frobenius_errors": relative_errors,
        "max_abs_errors": max_abs_errors,
        "worst_checked_relative_error": worst_relative_error,
        "passed": passed,
        "timed": False,
        "reference": (
            "CPU float64 references from the same BF16-rounded operands; "
            "complete-path pass criterion rounds the first-product intermediate "
            "to BF16 before the second product. Dense and factored weights are "
            "independent synthetic tensors."
        ),
        "operator_details": {
            "uses_prepared_operators": True,
            "uses_transposed_views": True,
            "uses_preallocated_buffers": True,
            "prepared_case_ids": sorted(prepared.cases),
        },
    }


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
    pool_slots: Sequence[int],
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
        "pool_slots": " ".join(str(int(slot)) for slot in pool_slots),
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
    preserve_block_order: bool = False,
) -> list[dict[str, object]]:
    """Measure each group with CUDA events; synchronize only at block boundaries.

    Repetitions inside a group run back-to-back with no synchronization; the
    complete factored dispatch issues both ``mm`` calls on the same stream with
    no synchronization between them. Group elapsed time is divided by the
    group's repetitions to form one observation. With
    ``preserve_block_order=True`` blocks execute in first-appearance order of
    ``entries``; otherwise blocks execute in sorted label order.
    """
    if not prepared.device.startswith("cuda"):
        raise ValueError("CUDA event measurements require a CUDA device")
    if not bool(torch_module.cuda.is_available()):
        raise CudaUnavailableError("CUDA event measurements requested without CUDA")
    measurements: list[dict[str, object]] = []
    blocks = _entries_by_block(entries)
    block_order = list(blocks) if preserve_block_order else sorted(blocks)
    with torch_module.inference_mode():
        for block in block_order:
            pending: list[tuple[ScheduleEntry, Any, Any]] = []
            for entry in blocks[block]:
                case = prepared.cases[entry.case_id]
                group = case.groups[entry.case_group_index]
                slots = case.group_slots[entry.case_group_index]
                start = torch_module.cuda.Event(enable_timing=True)
                end = torch_module.cuda.Event(enable_timing=True)
                start.record()
                for operands in group:
                    case.dispatch(operands)
                end.record()
                pending.append((entry, start, end, slots))
            torch_module.cuda.synchronize()
            for entry, start, end, slots in pending:
                elapsed_s = float(start.elapsed_time(end)) / 1000.0
                measurements.append(
                    _measurement_record(
                        entry,
                        elapsed_s,
                        timing_method,
                        prepared.device,
                        prepared.precision,
                        slots,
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
            slots = case.group_slots[entry.case_group_index]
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
                    slots,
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
    paths: Sequence[str] = PATHS,
    preserve_block_order: bool = False,
) -> list[dict[str, object]]:
    """Warm up then measure one prepared comparison/mode in schedule order."""
    selected_paths = tuple(paths)
    for path in selected_paths:
        if path not in PATHS:
            raise ValueError(f"unknown path {path!r}; expected one of {PATHS}")
    for entry in entries:
        if (
            entry.mode != prepared.reuse_mode
            or entry.comparison_id != prepared.comparison.comparison_id
        ):
            raise ValueError("schedule entries do not match the prepared comparison/mode")
        if entry.path not in selected_paths:
            raise ValueError(f"schedule entry path {entry.path!r} is not in selected paths")
    with torch_module.inference_mode():
        warmup_comparison(torch_module, prepared, config.warmup_executions, paths=selected_paths)
        if timing_mode == "cuda_events":
            if not prepared.device.startswith("cuda"):
                raise ValueError("cuda_events timing requires a CUDA prepared comparison")
            torch_module.cuda.synchronize()
            measurements = run_cuda_event_measurements(
                torch_module,
                prepared,
                entries,
                preserve_block_order=preserve_block_order,
            )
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
        "multi_processor_count": None,
        "native_bf16_supported": None,
        "cuda_driver_version": None,
        "nvidia_smi": None,
    }
    if device.startswith("cuda") and bool(torch_module.cuda.is_available()):
        diagnostics = cuda_device_diagnostics(torch_module, device)
        info.update(
            {
                "device_name": diagnostics["device_name"],
                "device_capability": diagnostics["device_capability"],
                "device_total_memory_bytes": diagnostics["device_total_memory_bytes"],
                "multi_processor_count": diagnostics["multi_processor_count"],
                "native_bf16_supported": diagnostics["native_bf16_supported"],
                "cuda_driver_version": diagnostics["cuda_driver_version"],
                "nvidia_smi": diagnostics["nvidia_smi"],
                "matmul_allow_tf32": bool(torch_module.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch_module.backends.cudnn.allow_tf32),
            }
        )
    return info


def cuda_memory_stats(torch_module: Any) -> dict[str, object] | None:
    """Return CUDA allocator peak/current memory statistics, or None on CPU."""
    if not bool(torch_module.cuda.is_available()):
        return None
    torch_module.cuda.synchronize()
    free_bytes, total_bytes = torch_module.cuda.mem_get_info()
    return {
        "allocated_bytes": int(torch_module.cuda.memory_allocated()),
        "reserved_bytes": int(torch_module.cuda.memory_reserved()),
        "max_allocated_bytes": int(torch_module.cuda.max_memory_allocated()),
        "max_reserved_bytes": int(torch_module.cuda.max_memory_reserved()),
        "device_free_bytes": int(free_bytes),
        "device_total_bytes": int(total_bytes),
    }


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
    paths: Sequence[str] = PATHS,
    shared_dense_input_seeds: bool = False,
) -> dict[str, object]:
    """Run prepared paired measurements for every comparison and reuse mode.

    One comparison/mode context is prepared, measured and released at a time.
    Memory budgets are enforced before any benchmark tensor allocation, and an
    untimed float64 reconstruction check runs on the target device first.
    Returns raw timing measurements and a metadata dictionary; summaries and
    analytical linkage are performed separately by :mod:`benchmark_results`.
    ``paths`` selects which scheduled paths are warmed and measured (dense and
    factored must be selected together); all four paths are the default.
    """
    if not comparisons:
        raise ValueError("at least one comparison is required")
    modes = tuple(reuse_modes)
    if not modes:
        raise ValueError("at least one reuse mode is required")
    for mode in modes:
        if mode not in REUSE_MODES:
            raise ValueError(f"unknown reuse mode {mode!r}; expected one of {REUSE_MODES}")
    selected_paths = tuple(paths)
    if not selected_paths or any(path not in PATHS for path in selected_paths):
        raise ValueError(f"unknown path in {selected_paths!r}; expected subset of {PATHS}")
    if len(set(selected_paths)) != len(selected_paths):
        raise ValueError(f"paths must be unique, got {selected_paths}")
    if ("dense" in selected_paths) != ("factored" in selected_paths):
        raise ValueError("dense and factored paths must be selected together as a pair")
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
    elif precision == "bfloat16" and not bool(torch_module.cuda.is_bf16_supported()):
        raise DeviceCompatibilityError(
            "native BF16 support is required for CUDA bfloat16 benchmarking; no fallback is used",
            {"device": device, "precision": precision, "native_bf16_supported": False},
        )

    # Enforce the memory budget for every context before allocating any tensors.
    estimates = estimate_plan_memory(comparisons, config, modes)
    for estimate in estimates:
        enforce_memory_budget(estimate, config.memory_budget_bytes)

    sanity = reconstruction_sanity_check(torch_module, device=device, seed=config.seed)
    if not sanity["passed"]:
        raise PreflightCheckError(
            "untimed float64 reconstruction sanity check failed on device "
            f"{device}: {sanity['errors']}",
            {"float64_sanity_check": sanity},
        )
    bf16_sanity: dict[str, object] | None = None
    if device.startswith("cuda") and precision == "bfloat16":
        bf16_sanity = bf16_sanity_check(torch_module, device=device, seed=config.seed)
        if not bf16_sanity["passed"]:
            raise PreflightCheckError(
                "untimed CUDA BF16 operator sanity check failed on device "
                f"{device}: worst relative error={bf16_sanity['worst_checked_relative_error']}",
                {
                    "float64_sanity_check": sanity,
                    "bf16_sanity_check": bf16_sanity,
                },
            )
    if device.startswith("cuda"):
        torch_module.cuda.reset_peak_memory_stats()

    timing_mode: Literal["cuda_events", "cpu_perf_counter"] = (
        "cuda_events" if device.startswith("cuda") else "cpu_perf_counter"
    )
    timing_method = "cuda_event" if timing_mode == "cuda_events" else "cpu_perf_counter_smoke"
    full_schedule = build_schedule(comparisons, config, modes, paths=selected_paths)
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
                shared_dense_input_seeds=shared_dense_input_seeds,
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
                    paths=selected_paths,
                )
            )
            del prepared

    counts = derive_counts(comparisons, config, modes, paths=selected_paths)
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
        "paths": list(selected_paths),
        "shared_dense_input_seeds": bool(shared_dense_input_seeds),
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
        "bf16_sanity_check": bf16_sanity,
        "cuda_memory": cuda_memory_stats(torch_module)
        if device.startswith("cuda")
        else None,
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
