"""Offline CLI for the M2.4 Pythia-1B full-model validation study.

Commands:
    dry-run  write a pure offline plan (no torch/transformers/datasets/Modal/network)
    analyze  verify an extracted compact run directory and write analysis JSON

No model/corpus download is performed by this CLI. The bounded remote entry is
prepared in experiments/modal_a10_pythia_full_model.py and must not be invoked
without authorization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import pythia_full_model as fm

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "pythia_full_model_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry = subparsers.add_parser("dry-run", help="write pure offline plan JSON")
    dry.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    dry.add_argument(
        "--m23-metadata",
        type=Path,
        default=None,
        help="optional successful M2.3 metadata JSON used only to read the eight excluded validation article IDs",
    )
    analyze = subparsers.add_parser(
        "analyze",
        help="verify an extracted M2.4 run directory and write local analysis JSON",
    )
    analyze.add_argument("--run-dir", type=Path, required=True)
    analyze.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        config = fm.full_model_config()
        metadata_path = args.m23_metadata
        if metadata_path is not None:
            exclusions = fm.load_validation_exclusions_from_m23_metadata(metadata_path)
            payload = config.as_dict()
            payload["excluded_validation_article_ids"] = exclusions
            payload["expected_exclusions"] = len(exclusions)
            config = fm.full_model_config(**payload)
        run_dir, payload = fm.write_full_model_dry_run(
            args.output_root, config=config, m23_metadata_path=metadata_path
        )
        print("Pythia full-model study offline dry run complete (no torch/transformers/datasets/Modal/network).")
        print(f"Run directory: {run_dir}")
        print(
            f"Pinned revisions: model/tokenizer={payload['pinned_revisions']['model']} "
            f"dataset={payload['pinned_revisions']['dataset']}"
        )
        print(
            f"Variants: {payload['variant_count']} "
            f"{[item['name'] for item in payload['variants']]}"
        )
        policy = payload["validation_policy"]
        print(
            f"Validation: expected articles={policy['expected_validation_articles']}, "
            f"exclusions={policy['excluded_article_count']}, remaining={policy['remaining_articles']}"
        )
        workspace = payload["workspace"]
        print(
            f"Workspace: moments={workspace['shared_train_moments_mib']:.1f} MiB, "
            f"cached BF16 factors={workspace['bf16_factor_cache_total_mib']:.1f} MiB, "
            f"dense expansion total={workspace['dense_expansion_matrix_mib_all16']:.1f} MiB"
        )
        bounds = payload["proposed_remote_bounds"]
        print(
            f"Proposed bounds: {bounds['gpu']} timeout={bounds['timeout_seconds']} s "
            f"retries={bounds['retries']} estimated cost={bounds['estimated_direct_cost_usd_range']} USD"
        )
        return 0
    if args.command == "analyze":
        verification = fm.verify_extracted_run(args.run_dir)
        output_path = args.output or (args.run_dir / "analysis.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(verification, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"Verified extracted run and wrote local analysis: {output_path}")
        print(
            f"verified={verification['verified']} articles={verification['article_count']} "
            f"total_tokens={verification['total_tokens']} variants={verification['variants']}"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
