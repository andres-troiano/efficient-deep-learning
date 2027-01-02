"""Offline CLI for the self-contained first low-rank study.

Commands
--------
``build``
    Rebuild public tables, verification JSON and figures from the allowlisted
    inputs under ``results/low_rank_study/data/``.  This command uses public
    files and repository code only; it never reads private working material or
    raw run directories.

``verify``
    Recompute the public analysis from the allowlisted inputs, verify agreement
    with the saved reference summaries, and (when present) check that the
    generated public tables and verification file match the recomputation.

``derive``
    Separate maintainer extraction utility: read saved compact run evidence
    from explicit local directories and write the allowlisted anonymized public
    inputs.  Not needed for public reproduction and never invoked by tests.

Run with ``OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`` for bounded CPU use.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import low_rank_study as lrs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "results" / "low_rank_study" / "data"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "low_rank_study"
DEFAULT_PNG_DIR = REPO_ROOT / "artifacts" / "figures"


def _command_build(args: argparse.Namespace) -> int:
    result = lrs.write_public_outputs(
        args.data_dir,
        args.results_dir,
        png_dir=args.png_dir,
    )
    print(f"Built public low-rank study from: {args.data_dir}")
    print(f"Tables written: {result['tables_written']} -> {Path(args.results_dir) / 'tables'}")
    print(f"Figures written: {result['figures_written']} -> {Path(args.results_dir) / 'figures'}")
    if result["png_preview_dir"]:
        print(f"PNG preview copies: {result['png_preview_dir']}")
    print(
        f"Verification: all_checks_passed={result['all_checks_passed']} "
        f"reference_checks_passed={result['reference_checks_passed']}"
    )
    return 0 if result["all_checks_passed"] else 1


def _command_verify(args: argparse.Namespace) -> int:
    result = lrs.verify_public_study(args.data_dir, args.results_dir)
    print(f"Verified public low-rank study inputs from: {args.data_dir}")
    print(f"Reference checks passed: {result['reference_checks_passed']}")
    print(f"All checks passed: {result['all_checks_passed']}")
    if result["tables_present"]:
        print(
            f"Existing tables checked: {result['tables_checked']}; "
            f"matching recomputation: {result['tables_matching_recomputed']}"
        )
        print(f"Verification JSON matches recomputation: {result['verification_json_matches_recomputed']}")
    else:
        print("No existing generated tables found; checked public inputs and saved references only.")
    checks = result["verification"]["checks"]
    for key, value in checks.items():
        if isinstance(value, dict) and "passed" in value:
            status = "PASS" if value["passed"] else "FAIL"
            extra = ""
            if "max_abs_diff" in value and value["max_abs_diff"] is not None:
                extra = f" max_abs_diff={value['max_abs_diff']:.3e}"
            print(f"  {status} {key}{extra}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if result["verified"] else 1


def _command_derive(args: argparse.Namespace) -> int:
    result = lrs.extract_public_inputs(
        output_data_dir=args.output_data_dir,
        m24_run_dir=args.m24_run_dir,
        m25_run_dir=args.m25_run_dir,
        m26_run_dir=args.m26_run_dir,
        m27_run_dir=args.m27_run_dir,
    )
    print(f"Extracted {result['file_count']} allowlisted public input files to: {result['output_data_dir']}")
    print("Row counts:")
    for name, count in result["row_counts"].items():
        print(f"  {name}: {count}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="rebuild public tables and figures offline from public inputs")
    build.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    build.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    build.add_argument("--png-dir", type=Path, default=DEFAULT_PNG_DIR)
    build.set_defaults(func=_command_build)

    verify = subparsers.add_parser("verify", help="verify public inputs and existing generated outputs")
    verify.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    verify.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    verify.add_argument("--output", type=Path, default=None)
    verify.set_defaults(func=_command_verify)

    derive = subparsers.add_parser(
        "derive",
        help="maintainer-only extraction of allowlisted public inputs from saved run evidence",
    )
    derive.add_argument("--output-data-dir", type=Path, default=DEFAULT_DATA_DIR)
    derive.add_argument("--m24-run-dir", type=Path, required=True)
    derive.add_argument("--m25-run-dir", type=Path, required=True)
    derive.add_argument("--m26-run-dir", type=Path, required=True)
    derive.add_argument("--m27-run-dir", type=Path, required=True)
    derive.set_defaults(func=_command_derive)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
