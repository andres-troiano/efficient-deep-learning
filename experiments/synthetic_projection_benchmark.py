"""Command-line entry points for the synthetic projection benchmark.

Subcommands:

* ``dry-run``: build the bounded A10 pilot plan, schedule counts, rotation
  preview and memory estimate without importing PyTorch, touching a GPU or
  requiring credentials. Writes a unique directory under ``artifacts/dry_runs``.
* ``cpu-smoke``: tiny local CPU smoke test on a reduced schedule of one pilot
  comparison using PyTorch. Its ``cpu_perf_counter_smoke`` timings are clearly
  labelled CPU smoke observations, not GPU evidence.
* ``cuda-run``: local CUDA path for a future run; fails clearly when CUDA is
  unavailable. The future A10 pilot is submitted through the optional Modal
  entry point (``experiments/modal_a10_pilot.py``), which is not invoked here.

Examples::

    uv run python experiments/synthetic_projection_benchmark.py dry-run
    uv run --extra benchmark python experiments/synthetic_projection_benchmark.py cpu-smoke
    uv run --extra benchmark python experiments/synthetic_projection_benchmark.py cuda-run  # requires CUDA
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import benchmark_results as results
from efficient_deep_learning import projection_benchmark as benchmark
from efficient_deep_learning import synthetic_projection as plan

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYTICAL_DIR = REPO_ROOT / "results" / "analytical"
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "dry_runs"
DEFAULT_CPU_SMOKE_ROOT = REPO_ROOT / "artifacts" / "cpu_smoke"
DEFAULT_CUDA_RUN_ROOT = REPO_ROOT / "artifacts" / "benchmarks"


def _parse_int_list(value: str) -> tuple[int, ...]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected a comma-separated list of integers")
    try:
        parsed = tuple(int(item) for item in items)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {value!r}"
        ) from exc
    if any(item < 1 for item in parsed):
        raise argparse.ArgumentTypeError("all values must be positive integers")
    return parsed


def _parse_modes(value: str) -> tuple[str, ...]:
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    if not items:
        raise argparse.ArgumentTypeError("expected at least one reuse mode")
    for mode in items:
        if mode not in plan.REUSE_MODES:
            raise argparse.ArgumentTypeError(
                f"unknown reuse mode {mode!r}; expected one of {plan.REUSE_MODES}"
            )
    return items


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _add_schedule_arguments(
    parser: argparse.ArgumentParser,
    *,
    blocks: int,
    groups_per_block: int,
    repetitions: int,
    warm_up: int,
    pool_size: int,
    memory_budget_mib: int,
) -> None:
    parser.add_argument("--reuse-modes", type=_parse_modes, default=plan.REUSE_MODES)
    parser.add_argument("--blocks", type=int, default=blocks)
    parser.add_argument("--groups-per-block", type=int, default=groups_per_block)
    parser.add_argument("--repetitions", type=int, default=repetitions)
    parser.add_argument("--warm-up", type=int, default=warm_up)
    parser.add_argument("--pool-size", type=int, default=pool_size)
    parser.add_argument("--seed", type=int, default=plan.DEFAULT_SEED)
    parser.add_argument("--memory-budget-mib", type=int, default=memory_budget_mib)


def _config_from_args(args: argparse.Namespace) -> plan.BenchmarkConfig:
    if args.memory_budget_mib < 1:
        raise ValueError("--memory-budget-mib must be at least 1")
    return plan.BenchmarkConfig(
        blocks=args.blocks,
        groups_per_block=args.groups_per_block,
        repetitions=args.repetitions,
        warmup_executions=args.warm_up,
        pool_size=args.pool_size,
        seed=args.seed,
        memory_budget_bytes=args.memory_budget_mib * 1024**2,
    )


def run_dry_run(output_root: Path, config: plan.BenchmarkConfig | None = None) -> tuple[Path, dict[str, object]]:
    """Write the pilot dry-run plan under a new unique run directory."""
    return results.run_dry_run(
        output_root,
        comparisons=plan.pilot_comparisons(),
        config=config,
        modes=plan.REUSE_MODES,
        predictions_dir=ANALYTICAL_DIR,
    )


def run_cpu_smoke(
    output_root: Path,
    *,
    workloads: Sequence[int] = (1,),
    ranks: Sequence[int] = (512,),
    config: plan.BenchmarkConfig | None = None,
    modes: Sequence[str] = plan.REUSE_MODES,
    precision: str = "bfloat16",
    threads: int = 1,
) -> dict[str, object]:
    """Run a tiny labelled CPU smoke test and write raw/summary artifacts."""
    if len(workloads) * len(ranks) > 2:
        raise ValueError("CPU smoke runs are limited to at most two comparisons")
    config = config or plan.BenchmarkConfig(
        blocks=1,
        groups_per_block=2,
        repetitions=2,
        warmup_executions=1,
        pool_size=2,
        memory_budget_bytes=1024 * 1024**2,
    )
    torch_module = benchmark.import_torch()
    benchmark.resolve_device(torch_module, "cpu")
    comparisons = plan.build_comparisons(tuple(workloads), tuple(ranks))
    predictions = results.load_analytical_predictions(ANALYTICAL_DIR)
    run_dir = results.create_run_directory(output_root, "cpu_smoke")
    outcome = benchmark.run_benchmark(
        torch_module,
        comparisons,
        config,
        device="cpu",
        reuse_modes=tuple(modes),  # type: ignore[arg-type]
        precision=precision,
        threads=threads,
        include_wall_timing=False,
    )
    run_info = outcome["run_info"]
    measurements = outcome["measurements"]
    raw_rows = results.build_raw_rows(
        measurements,
        predictions,
        run_id=run_dir.name,
        pool_size=config.pool_size,
        seed=config.seed,
    )
    case_rows, comparison_rows = results.summarize_raw_rows(raw_rows, predictions)
    metadata = results.assemble_run_metadata(
        run_info,
        run_id=run_dir.name,
        created_utc=_utc_now_iso(),
    )
    paths = results.write_run_outputs(
        run_dir, metadata, raw_rows, case_rows, comparison_rows
    )
    return {
        "run_dir": run_dir,
        "paths": paths,
        "metadata": metadata,
        "raw_rows": raw_rows,
        "case_rows": case_rows,
        "comparison_rows": comparison_rows,
    }


def run_cuda_benchmark(
    output_root: Path,
    *,
    workloads: Sequence[int] | None = None,
    ranks: Sequence[int] | None = None,
    config: plan.BenchmarkConfig | None = None,
    modes: Sequence[str] = plan.REUSE_MODES,
    device: str = "cuda",
    precision: str = "bfloat16",
    threads: int = 1,
    include_wall_timing: bool = False,
) -> dict[str, object]:
    """Run the local CUDA timing path (requires an available CUDA device)."""
    config = config or plan.BenchmarkConfig()
    workloads = tuple(plan.PILOT_WORKLOADS if workloads is None else workloads)
    ranks = tuple(plan.PILOT_RANKS if ranks is None else ranks)
    comparisons = plan.build_comparisons(workloads, ranks)
    torch_module = benchmark.import_torch()
    benchmark.resolve_device(torch_module, device)
    predictions = results.load_analytical_predictions(ANALYTICAL_DIR)
    run_dir = results.create_run_directory(output_root, "cuda_benchmark")
    outcome = benchmark.run_benchmark(
        torch_module,
        comparisons,
        config,
        device=device,
        reuse_modes=tuple(modes),  # type: ignore[arg-type]
        precision=precision,
        threads=threads,
        include_wall_timing=include_wall_timing,
    )
    run_info = outcome["run_info"]
    measurements = outcome["measurements"]
    raw_rows = results.build_raw_rows(
        measurements,
        predictions,
        run_id=run_dir.name,
        pool_size=config.pool_size,
        seed=config.seed,
    )
    case_rows, comparison_rows = results.summarize_raw_rows(raw_rows, predictions)
    metadata = results.assemble_run_metadata(
        run_info,
        run_id=run_dir.name,
        created_utc=_utc_now_iso(),
    )
    paths = results.write_run_outputs(
        run_dir, metadata, raw_rows, case_rows, comparison_rows
    )
    return {
        "run_dir": run_dir,
        "paths": paths,
        "metadata": metadata,
        "raw_rows": raw_rows,
        "case_rows": case_rows,
        "comparison_rows": comparison_rows,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    dry_run = subparsers.add_parser(
        "dry-run", help="Write a local pilot plan without PyTorch or a GPU."
    )
    dry_run.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_DRY_RUN_ROOT,
        help="Root directory for the unique dry-run directory (default: artifacts/dry_runs).",
    )

    cpu_smoke = subparsers.add_parser(
        "cpu-smoke", help="Tiny CPU smoke test; timings are not GPU evidence."
    )
    cpu_smoke.add_argument("--workloads", type=_parse_int_list, default=(1,))
    cpu_smoke.add_argument("--ranks", type=_parse_int_list, default=(512,))
    _add_schedule_arguments(
        cpu_smoke,
        blocks=1,
        groups_per_block=2,
        repetitions=2,
        warm_up=1,
        pool_size=2,
        memory_budget_mib=1024,
    )
    cpu_smoke.add_argument("--precision", default="bfloat16")
    cpu_smoke.add_argument("--threads", type=int, choices=(1, 2), default=1)
    cpu_smoke.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_CPU_SMOKE_ROOT,
        help="Root directory for the unique smoke run (default: artifacts/cpu_smoke).",
    )

    cuda_run = subparsers.add_parser(
        "cuda-run", help="Local CUDA path for the future pilot; requires CUDA."
    )
    cuda_run.add_argument("--workloads", type=_parse_int_list, default=plan.PILOT_WORKLOADS)
    cuda_run.add_argument("--ranks", type=_parse_int_list, default=plan.PILOT_RANKS)
    _add_schedule_arguments(
        cuda_run,
        blocks=plan.DEFAULT_BLOCKS,
        groups_per_block=plan.DEFAULT_GROUPS_PER_BLOCK,
        repetitions=plan.DEFAULT_REPETITIONS,
        warm_up=plan.DEFAULT_WARMUP_EXECUTIONS,
        pool_size=plan.DEFAULT_POOL_SIZE,
        memory_budget_mib=plan.DEFAULT_MEMORY_BUDGET_BYTES // (1024**2),
    )
    cuda_run.add_argument("--device", default="cuda")
    cuda_run.add_argument("--precision", default="bfloat16")
    cuda_run.add_argument("--threads", type=int, choices=(1, 2), default=1)
    cuda_run.add_argument(
        "--wall-timing",
        action="store_true",
        help="Add a separate synchronized wall-time pass (excluded from default counts).",
    )
    cuda_run.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_CUDA_RUN_ROOT,
        help="Root directory for the unique run (default: artifacts/benchmarks).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "dry-run":
            run_dir, payload = run_dry_run(args.output_root)
            counts = payload["counts"]
            peak = payload["memory_estimate_peak"]
            print(
                "Dry run complete (no PyTorch, GPU, credentials or remote service used)."
            )
            print(f"Run directory: {run_dir}")
            print(
                f"Unique projection configurations: {payload['unique_projection_configuration_count']} "
                f"(dense baselines shared across ranks)"
            )
            print(
                f"Paired comparisons: {payload['paired_comparison_count']} "
                f"(dense remeasured in each comparison)"
            )
            print(
                f"Timed groups: {counts['timed_groups']}; operator executions: "
                f"{counts['operator_executions']}; matrix multiplications: "
                f"{counts['matrix_multiplications']}"
            )
            print(
                f"Peak live-tensor estimate: {peak['total_mib']:.1f} MiB "
                f"(budget {payload['config']['memory_budget_bytes'] / (1024**2):.0f} MiB, "
                f"ok={payload['memory_budget_ok']})"
            )
            if not payload["memory_budget_ok"]:
                return 3
            return 0

        if args.command == "cpu-smoke":
            config = _config_from_args(args)
            outcome = run_cpu_smoke(
                args.output_root,
                workloads=args.workloads,
                ranks=args.ranks,
                config=config,
                modes=args.reuse_modes,
                precision=args.precision,
                threads=args.threads,
            )
            print(
                "CPU smoke complete. Timing method is cpu_perf_counter_smoke: "
                "CPU smoke observations are not GPU evidence."
            )
            print(f"Run directory: {outcome['run_dir']}")
            print(f"Raw observations: {len(outcome['raw_rows'])}")
            print(f"Case summaries: {len(outcome['case_rows'])}")
            print(f"Comparison summaries: {len(outcome['comparison_rows'])}")
            return 0

        if args.command == "cuda-run":
            config = _config_from_args(args)
            outcome = run_cuda_benchmark(
                args.output_root,
                workloads=args.workloads,
                ranks=args.ranks,
                config=config,
                modes=args.reuse_modes,
                device=args.device,
                precision=args.precision,
                threads=args.threads,
                include_wall_timing=args.wall_timing,
            )
            print(f"CUDA benchmark complete. Run directory: {outcome['run_dir']}")
            print(f"Raw observations: {len(outcome['raw_rows'])}")
            return 0
    except benchmark.CudaUnavailableError as exc:
        print(f"Cannot run CUDA benchmark: {exc}", file=sys.stderr)
        return 2
    except plan.MemoryBudgetExceeded as exc:
        print(f"Memory budget check failed before allocation: {exc}", file=sys.stderr)
        return 4
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
