"""Offline CLI for the M2.6 Pythia-1B H4 timing pilot.

Commands:
    dry-run  write a pure offline plan (no torch/transformers/datasets/Modal/network)
    analyze  verify an extracted run and recompute local raw-data analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import pythia_h4_timing as h4

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "pythia_h4_timing_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry = subparsers.add_parser("dry-run", help="write pure offline plan JSON")
    dry.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    dry.add_argument("--m23-metadata", type=Path, default=None)
    analyze = subparsers.add_parser("analyze", help="verify and analyze extracted M2.6 run")
    analyze.add_argument("--run-dir", type=Path, required=True)
    analyze.add_argument("--m24-run-dir", type=Path, default=None)
    analyze.add_argument("--m25-run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        config = h4.default_h4_timing_config()
        if args.m23_metadata is not None:
            exclusions = h4.fm.load_validation_exclusions_from_m23_metadata(args.m23_metadata)
            config = h4.default_h4_timing_config(
                excluded_validation_article_ids=exclusions,
                expected_exclusions=len(exclusions),
            )
        run_dir, payload = h4.write_h4_dry_run(
            args.output_root, config=config, m23_metadata_path=args.m23_metadata
        )
        print("Pythia H4 timing offline dry run complete (no torch/transformers/datasets/Modal/network).")
        print(f"Run directory: {run_dir}")
        print(
            f"Pinned revisions: model/tokenizer={payload['pinned_revisions']['model']} "
            f"dataset={payload['pinned_revisions']['dataset']}"
        )
        print(
            f"Conditions: {payload['condition_count']} "
            f"{[c['condition_id'] for c in payload['conditions']]}"
        )
        print(
            f"Batches: {payload['measurement_policy']['batches']} prompt={payload['measurement_policy']['prompt_length']} "
            f"generated={payload['measurement_policy']['generated_tokens']} decode_steps={payload['measurement_policy']['decode_steps_after_first_token']}"
        )
        ws = payload["workspace"]
        print(
            f"Workspace: factor cache={ws['bf16_factor_cache_mib']:.1f} MiB, "
            f"captured dense inputs={ws['captured_dense_projection_inputs_mib']:.1f} MiB"
        )
        bounds = payload["proposed_remote_bounds"]
        print(
            f"Proposed bounds: {bounds['gpu']} timeout={bounds['timeout_seconds']} s retries={bounds['retries']} "
            f"worst-case cost={bounds['worst_case_900s_direct_estimate_usd']} USD"
        )
        return 0
    if args.command == "analyze":
        output = h4.analyze_h4_timing_run(
            args.run_dir,
            write_files=True,
            m24_run_dir=args.m24_run_dir,
            m25_run_dir=args.m25_run_dir,
        )
        print(f"Verified and analyzed M2.6 run: {args.run_dir}")
        print(
            f"counts={output['raw_counts']} provisional_f={output['predictions_manifest'].get('predictions_provisional_due_to_f_attribution')}"
        )
        print(
            "prediction error overall:",
            output["prediction_error_summary"]["overall"],
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
