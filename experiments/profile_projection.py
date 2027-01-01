"""Local dry run for the focused projection profiling plan.

This entry point never imports PyTorch or Modal. It writes the profiling plan
under a new unique ignored directory (default ``artifacts/profiling_dry_runs``)
and prints the bounded targets, trace files, counts and memory estimate.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import projection_profiling as profiling

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts" / "profiling_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry_run = subparsers.add_parser(
        "dry-run", help="Write the bounded profiling plan without torch or a GPU."
    )
    dry_run.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory for the unique dry-run directory (default: artifacts/profiling_dry_runs).",
    )
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        run_dir, payload = profiling.write_profile_dry_run(args.output_root)
        counts = payload["profile_counts"]
        peak = payload["memory_estimate_peak"]
        print("Profiling dry run complete (no PyTorch, GPU, credentials or remote service used).")
        print(f"Run directory: {run_dir}")
        print(f"Profiled contexts: {counts['contexts']} (M=128 r=512 repeated/rotating; M=128 r=1024 repeated control)")
        print(
            f"Labeled capture groups: {counts['labeled_capture_groups']}; "
            f"operator executions: {counts['operator_executions']}; "
            f"matrix multiplications: {counts['matrix_multiplications']}"
        )
        print(
            "Unprofiled target (M128 r512 both modes): "
            f"{payload['unprofiled_target']['counts']['timed_groups']} timed groups; "
            "control (M128 r1024 repeated): "
            f"{payload['unprofiled_control']['counts']['timed_groups']} timed groups"
        )
        print(
            f"Profiling peak live-tensor estimate: {peak['total_mib']:.1f} MiB; "
            f"trace files: {', '.join(payload['trace_capture']['trace_files'])}"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
