"""Offline CLI for the M2.7 Pythia-1B held-out test evaluation.

Commands:
    dry-run  write a pure offline plan (no test access, torch/transformers/datasets/Modal/network)
    analyze  verify an extracted run and recompute weighted metrics/bootstrap locally
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import pythia_heldout as ho

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "pythia_heldout_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry = subparsers.add_parser("dry-run", help="write pure offline plan JSON")
    dry.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    analyze = subparsers.add_parser("analyze", help="verify and analyze extracted M2.7 run")
    analyze.add_argument("--run-dir", type=Path, required=True)
    analyze.add_argument("--m24-run-dir", type=Path, default=None)
    analyze.add_argument("--m25-run-dir", type=Path, default=None)
    analyze.add_argument("--m26-run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        config = ho.default_heldout_config(device="cuda")
        run_dir, payload = ho.write_heldout_dry_run(args.output_root, config=config)
        print("Pythia held-out offline dry run complete (no test access, no torch/transformers/datasets/Modal/network).")
        print(f"Run directory: {run_dir}")
        print(
            f"Pinned revisions: model/tokenizer={payload['pinned_revisions']['model']} "
            f"dataset={payload['pinned_revisions']['dataset']}"
        )
        print(f"Conditions: {payload['condition_count']} {[c['condition_id'] for c in payload['conditions']]}")
        print(
            f"Calibration: {payload['data_policy']['calibration_split']} rows={payload['data_policy']['calibration_positions']} "
            f"eval={payload['data_policy']['evaluation_split']} windows={payload['data_policy']['windows']}"
        )
        bounds = payload["proposed_remote_bounds"]
        print(
            f"Proposed bounds: {bounds['gpu']} timeout={bounds['timeout_seconds']} s retries={bounds['retries']} "
            f"worst-case cost={bounds['worst_case_900s_direct_estimate_usd']} USD"
        )
        return 0
    if args.command == "analyze":
        output = ho.analyze_heldout_run(
            args.run_dir,
            write_files=True,
            m24_run_dir=args.m24_run_dir,
            m25_run_dir=args.m25_run_dir,
            m26_run_dir=args.m26_run_dir,
        )
        print(f"Verified and analyzed M2.7 run: {args.run_dir}")
        print(f"test_coverage={output['test_coverage']['article_count']} articles, {output['test_coverage']['total_eligible_targets']} targets")
        for cid in output["recomputed_analysis"]["condition_order"]:
            point = output["recomputed_analysis"]["points"][cid]
            tol = output["recomputed_analysis"]["tolerance_table"][cid]
            print(
                f"  {cid:42s} mean_nll={point['mean_nll_nats']:.6f} PPL={point['perplexity']:.6f} "
                f"pct_ppl={point['percent_perplexity_change_vs_dense']:.4f} "
                f"CI=[{tol['ci95_low_percent']:.4f},{tol['ci95_high_percent']:.4f}] status={tol['interval_status']}"
            )
        for label, contrast in output["recomputed_analysis"]["contrasts"].items():
            print(
                f"  {label}: delta={contrast['point_nll_delta_activation_minus_truncated']:.6f} "
                f"CI=[{contrast['ci95_low']:.6f},{contrast['ci95_high']:.6f}] "
                f"negative_favors_AA={contrast['negative_favors_activation_aware']}"
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
