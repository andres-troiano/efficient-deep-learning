"""Offline CLI for the self-contained CUDA Graph companion study.

Commands
--------
``build``
    Rebuild public tables, verification JSON and SVG figures from allowlisted
    inputs under ``results/cuda_graph_study/data/``.  Uses public files and
    repository code only; never reads private working material or raw runs.

``verify``
    Recompute from the allowlisted inputs, verify agreement with saved
    reference summaries, and check existing tables/verification.

``derive``
    Maintainer-only extraction of allowlisted public inputs from explicit
    saved compact run directories.  Not needed for public reproduction and
    never invoked by ``build`` or ``verify``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import cuda_graph_study as cgs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "results" / "cuda_graph_study" / "data"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "cuda_graph_study"


def _command_build(args: argparse.Namespace) -> int:
    result = cgs.write_public_outputs(
        args.data_dir,
        args.results_dir,
        png_dir=args.png_dir,
    )
    print(f"Built public CUDA Graph study from: {args.data_dir}")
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
    result = cgs.verify_public_study(args.data_dir, args.results_dir)
    print(f"Verified public CUDA Graph study inputs from: {args.data_dir}")
    print(f"Reference checks passed: {result['reference_checks_passed']}")
    print(f"All checks passed: {result['all_checks_passed']}")
    if result["tables_present"]:
        print(
            f"Existing tables checked: {result['tables_checked']}; "
            f"matching recomputation: {result['tables_matching_recomputed']}"
        )
        print(f"Verification JSON matches recomputation: {result['verification_json_matches_recomputed']}")
        print(f"Figures present: {result['figures_present']}")
    else:
        print("No existing generated tables found; checked public inputs and saved references only.")
    checks = result["verification"]["checks"]
    for key, value in checks.items():
        if isinstance(value, dict) and "passed" in value:
            status = "PASS" if value["passed"] else "FAIL"
            extra = ""
            if "comparisons" in value:
                extra = f" comparisons={value['comparisons']}"
            if "max_abs_diff" in value and value["max_abs_diff"] is not None:
                extra += f" max_abs_diff={value['max_abs_diff']:.3e}"
            print(f"  {status} {key}{extra}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0 if result["verified"] else 1


def _command_derive(args: argparse.Namespace) -> int:
    result = cgs.extract_public_inputs(
        output_data_dir=args.output_data_dir,
        eager_run_dir=args.eager_run_dir,
        decode_run_dir=args.decode_run_dir,
        full_request_run_dir=args.full_request_run_dir,
        workload_run_dir=args.workload_run_dir,
        quality_table_path=args.quality_table_path,
    )
    print(f"Extracted {result['file_count']} allowlisted public input files to: {result['output_data_dir']}")
    for name, count in result["row_counts"].items():
        print(f"  {name}: {count}")
    print(f"Content verification: {result['content_verification']}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="rebuild public tables, verification and SVG figures offline")
    build.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    build.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    build.add_argument("--png-dir", type=Path, default=None)
    build.set_defaults(func=_command_build)

    verify = subparsers.add_parser("verify", help="verify public inputs and existing generated outputs")
    verify.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    verify.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    verify.add_argument("--output", type=Path, default=None)
    verify.set_defaults(func=_command_verify)

    derive = subparsers.add_parser(
        "derive",
        help="maintainer-only extraction of allowlisted public inputs from explicit saved run directories",
    )
    derive.add_argument("--output-data-dir", type=Path, default=DEFAULT_DATA_DIR)
    derive.add_argument("--eager-run-dir", type=Path, required=True)
    derive.add_argument("--decode-run-dir", type=Path, required=True)
    derive.add_argument("--full-request-run-dir", type=Path, required=True)
    derive.add_argument("--workload-run-dir", type=Path, required=True)
    derive.add_argument("--quality-table-path", type=Path, default=None)
    derive.set_defaults(func=_command_derive)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
