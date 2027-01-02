"""Offline CLI for the M3A.1 Pythia-1B decode-regression profiling experiment.

Commands:
    dry-run  write a pure offline plan (no torch/transformers/datasets/Modal/network)
    analyze  verify an extracted run and recompute/verify local clean analysis
    verify   verify an extracted run without rewriting derived outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import pythia_decode_profiling as dp

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "pythia_decode_profiling_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry = subparsers.add_parser("dry-run", help="write pure offline plan JSON")
    dry.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    dry.add_argument("--m26-run-dir", type=Path, default=None)
    for name in ("analyze", "verify"):
        cmd = subparsers.add_parser(name, help="verify and analyze extracted M3A.1 run")
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument("--resamples", type=int, default=dp.BOOTSTRAP_RESAMPLES)
        cmd.add_argument("--seed", type=int, default=dp.BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        reference = dp.load_reference_prompt_evidence(args.m26_run_dir)
        config = dp.default_decode_profiling_config()
        run_dir, payload = dp.write_decode_profiling_dry_run(
            args.output_root,
            config=config,
            reference_prompt_evidence_available=bool(reference.get("available")),
        )
        print("M3A.1 decode profiling offline dry run complete (no torch/transformers/datasets/Modal/network).")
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
            f"Clean plan: batches={payload['measurement_policy']['batches']} "
            f"blocks={payload['measurement_policy']['randomized_paired_blocks']} "
            f"sets={payload['measurement_policy']['matched_request_sets_per_block']} "
            f"expected_rows={payload['measurement_policy']['expected_scored_rows_if_complete']}"
        )
        print(
            f"Reference prompt evidence available: {payload['measurement_policy']['prompt_reference_evidence_available']}"
        )
        bounds = payload["proposed_remote_bounds"]
        print(
            f"Proposed bounds: {bounds['gpu']} timeout={bounds['timeout_seconds']} s "
            f"cpu={bounds['cpu_cores']} memory={bounds['memory_mib']} MiB "
            f"retries={bounds['retries']} worst_case={bounds['worst_case_full_timeout_direct_estimate_usd']} USD"
        )
        return 0
    if args.command in ("analyze", "verify"):
        output = dp.analyze_decode_profiling_run(
            args.run_dir,
            resamples=args.resamples,
            seed=args.seed,
            write_files=args.command == "analyze",
        )
        print(f"Verified M3A.1 run: {args.run_dir}")
        print(
            f"clean_rows={output['raw_clean_request_rows']} warmup_rows={output['warmup_rows']} "
            f"blocks={output['blocks']} sets={output['sets_per_block']} "
            f"trace_evidence_valid={output['trace_evidence_valid']} "
            f"profiling_status={output['profiling_status']}"
        )
        for key, value in output["prior_direction_comparison"].items():
            print(
                f"{key}: prior={value['prior_m2_6_speedup']:.4f} "
                f"new={value['new_speedup_ratio_of_sums']:.4f} "
                f"time_change_pct={value['new_percent_time_change']:+.3f} "
                f"recurred={value['prior_direction_recurred']}"
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
