"""Offline CLI for the M2.5 Pythia validation sensitivity study.

Commands:
    dry-run  write a pure offline plan (no torch/transformers/datasets/Modal/network)
    analyze  verify an extracted compact run and recompute paired analysis locally
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import pythia_validation_sensitivity as sv

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "pythia_sensitivity_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry = subparsers.add_parser("dry-run", help="write pure offline plan JSON")
    dry.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    dry.add_argument("--m23-metadata", type=Path, default=None)
    analyze = subparsers.add_parser(
        "analyze", help="verify extracted M2.5 run and write local bootstrap analysis"
    )
    analyze.add_argument("--run-dir", type=Path, required=True)
    analyze.add_argument("--m24-run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        config = sv.default_sensitivity_config()
        if args.m23_metadata is not None:
            exclusions = sv.fm.load_validation_exclusions_from_m23_metadata(args.m23_metadata)
            config = sv.default_sensitivity_config(
                excluded_validation_article_ids=exclusions,
                expected_exclusions=len(exclusions),
            )
        run_dir, payload = sv.write_sensitivity_dry_run(
            args.output_root, config=config, m23_metadata_path=args.m23_metadata
        )
        print("Pythia validation sensitivity offline dry run complete (no torch/transformers/datasets/Modal/network).")
        print(f"Run directory: {run_dir}")
        print(
            f"Pinned revisions: model/tokenizer={payload['pinned_revisions']['model']} "
            f"dataset={payload['pinned_revisions']['dataset']}"
        )
        print(f"Conditions: {payload['condition_count']} (5 controls + 6 alpha + 6 half)")
        print(
            f"Alphas: {payload['grid']['alphas']} reference={payload['grid']['reference_alpha']} "
            f"ranks={payload['grid']['ranks']} half_layers={payload['grid']['half_layers']}"
        )
        print(
            f"Selected positions: {payload['validation_and_diagnostics']['selected_positions']} "
            f"across all validation articles; matched pair={payload['validation_and_diagnostics']['matched_diagnostic_pair']}"
        )
        ws = payload["workspace"]
        print(
            f"Workspace: factor cache={ws['bf16_factor_cache_total_mib']:.1f} MiB, "
            f"selected dense inputs={ws['selected_dense_inputs_mib']:.1f} MiB, "
            f"dense reference={ws['selected_dense_reference_mib']:.1f} MiB"
        )
        bounds = payload["proposed_remote_bounds"]
        print(
            f"Proposed bounds: {bounds['gpu']} timeout={bounds['timeout_seconds']} s "
            f"retries={bounds['retries']} estimated cost={bounds['estimated_direct_cost_usd_range']} USD"
        )
        return 0
    if args.command == "analyze":
        output = sv.analyze_sensitivity_run(
            args.run_dir,
            m24_run_dir=args.m24_run_dir,
            write_files=True,
        )
        print(f"Verified and analyzed M2.5 run: {args.run_dir}")
        print(
            f"conditions={output['verification']['condition_count']} "
            f"evaluated={len(output['verification']['evaluated_conditions'])} "
            f"skipped={output['verification']['skipped_conditions']}"
        )
        print(
            f"articles={output['verification']['article_count']} "
            f"tokens={output['verification']['total_tokens']} "
            f"selected_positions={output['verification']['selected_positions']}"
        )
        print(
            f"m24_control_material_deviation={output['m24_control_comparison']['material_deviation_detected']}"
        )
        print(f"Wrote local analysis files under: {args.run_dir}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
