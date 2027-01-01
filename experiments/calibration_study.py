"""Local dry run for the calibration/evaluation study plan (no torch or modal)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import calibration as cal

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "artifacts" / "calibration_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry_run = subparsers.add_parser(
        "dry-run", help="Write the split/phase/plan JSON without PyTorch or a GPU."
    )
    dry_run.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    dry_run.add_argument(
        "--artifacts-root",
        type=Path,
        default=REPO_ROOT / "artifacts",
        help="Existing ignored artifacts root to scan for prior held-out timings (optional).",
    )
    args = parser.parse_args(argv)
    if args.command != "dry-run":
        return 1
    artifacts_root = args.artifacts_root if args.artifacts_root.exists() else None
    run_dir, payload = cal.write_study_dry_run(
        args.output_root, artifacts_root=artifacts_root
    )
    split = payload["split"]
    totals = payload["totals"]
    overlap = payload["prior_timing_overlap"]
    print("Calibration study dry run complete (no PyTorch, GPU, credentials or remote service used).")
    print(f"Run directory: {run_dir}")
    print(
        "Split comparisons: calibration={calibration}, primary_heldout={primary_heldout}, "
        "diagnostic_heldout={diagnostic_heldout}, development={development}; disjoint={disjoint}".format(
            **split["comparison_counts"], disjoint=split["disjoint"]
        )
    )
    for phase in cal.PHASES:
        phase_plan = payload["phases"][phase]
        print(
            f"  {phase}: comparisons={phase_plan['comparisons']} contexts={phase_plan['contexts']} "
            f"paths={','.join(phase_plan['paths'])} timed_groups={phase_plan['counts']['timed_groups']} "
            f"operator_executions={phase_plan['counts']['operator_executions']} "
            f"matrix_multiplications={phase_plan['counts']['matrix_multiplications']} "
            f"peak_estimate_mib={phase_plan['peak_memory_estimate']['total_mib']:.1f}"
        )
    print(
        f"Totals: timed_groups={totals['timed_groups']} operator_executions={totals['operator_executions']} "
        f"matrix_multiplications={totals['matrix_multiplications']} "
        f"paired_pairs={totals['paired_dense_factored_pairs']}"
    )
    print(
        f"Prior held-out timing overlap: scanned={overlap['scanned']} files={overlap['files_scanned']} "
        f"has_prior_overlap={overlap.get('has_prior_overlap', False)} overlaps={overlap['overlaps']}"
    )
    print(
        f"Phase order: {' -> '.join(payload['phase_order'])}; "
        f"prediction_before_evaluation={payload['prediction_before_evaluation']}"
    )
    estimate = payload["expected_runtime_cost_estimate"]
    print(
        f"Expected runtime {estimate['expected_function_seconds_range']} s; "
        f"expected GPU cost USD {estimate['expected_gpu_cost_usd_range_before_linger']} before linger "
        f"(planning estimate; timeout {estimate['timeout_seconds']} s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
