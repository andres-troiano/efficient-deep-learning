"""Offline CLI for the M3A.3a full greedy request CUDA Graph experiment.

Commands:
    dry-run  write a pure offline plan (no torch/transformers/datasets/Modal/network)
    analyze  verify an extracted run and recompute/verify local clean analysis
    verify   verify an extracted run without rewriting derived outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import pythia_cuda_graph_request as cr
from efficient_deep_learning import pythia_decode_profiling as dp

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "pythia_cuda_graph_request_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry = subparsers.add_parser("dry-run", help="write pure offline plan JSON")
    dry.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    dry.add_argument("--m26-run-dir", type=Path, default=None)
    for name in ("analyze", "verify"):
        cmd = subparsers.add_parser(name, help="verify and analyze extracted M3A.3a run")
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument("--resamples", type=int, default=cr.BOOTSTRAP_RESAMPLES)
        cmd.add_argument("--seed", type=int, default=cr.BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        reference = dp.load_reference_prompt_evidence(args.m26_run_dir)
        config = cr.default_full_request_config()
        run_dir, payload = cr.write_full_request_dry_run(
            args.output_root,
            config=config,
            reference_prompt_evidence_available=bool(reference.get("available")),
        )
        print("M3A.3a full-request CUDA Graph offline dry run complete (no torch/transformers/datasets/Modal/network).")
        print(f"Run directory: {run_dir}")
        print(
            f"Pinned revisions: model/tokenizer={payload['pinned_revisions']['model']} "
            f"dataset={payload['pinned_revisions']['dataset']}"
        )
        print(f"Cells: {payload['cell_count']} {[c['cell_id'] for c in payload['cells']]}")
        print(f"Primary prediction: {payload['prediction']['primary_prediction']}")
        rp = payload["request_protocol"]
        print(
            f"Protocol: prompt={rp['prompt_length']} generated={rp['generated_tokens']} "
            f"decode_steps={rp['decode_steps_after_prefill']} prompts={rp['matched_batch1_prompts']} "
            f"blocks={rp['target_blocks']} expected_rows={rp['expected_scored_rows']} "
            f"warmup_rows={rp['expected_warmup_rows']}"
        )
        print(
            f"Reference prompt evidence available: {payload['estimated_work']['reference_prompt_evidence_available']}"
        )
        bounds = payload["proposed_remote_bounds"]
        print(
            f"Proposed bounds: {bounds['gpu']} timeout={bounds['timeout_seconds']} s "
            f"cpu={bounds['cpu_cores']} memory={bounds['memory_mib']} MiB "
            f"retries={bounds['retries']} worst_case={bounds['worst_case_full_timeout_direct_estimate_usd']} USD "
            f"aggregate_budget={bounds['aggregate_budget_limit_usd']} USD authorized_submissions={bounds['authorized_submissions']}"
        )
        return 0
    if args.command in ("analyze", "verify"):
        output = cr.analyze_full_request_run(
            args.run_dir,
            resamples=args.resamples,
            seed=args.seed,
            write_files=args.command == "analyze",
        )
        print(f"Verified M3A.3a run: {args.run_dir}")
        print(
            f"rows={output['rows_verified']} warmup={output['warmup_rows']} "
            f"cells={output['cells']} prompts={output['prompts']} blocks={output['blocks']} "
            f"launch_check={output['lightweight_launch_check_status']} valid={output['lightweight_launch_check_valid']}"
        )
        wall = output["analysis"]["metrics"]["wall_request_seconds"]
        for name in (
            "aa1024_eager_dense_ratio",
            "aa1024_replay_dense_ratio",
            "dense_eager_replay_speedup",
            "aa1024_eager_replay_speedup",
            "aa1536_layers0_7_eager_replay_speedup",
            "R_aa1024_full",
            "R_aa1536_layers0_7_full",
            "aa1536_layers0_7_replay_dense_speedup",
        ):
            stats = wall["derived"][name]
            print(
                f"wall {name}: {stats['point_ratio_of_sums']:.4f} "
                f"[{stats['ci95_low']:.4f}, {stats['ci95_high']:.4f}]"
            )
        print(
            f"prediction supported={output['analysis']['prediction_checks']['opposite_ordering_prediction_supported']}; "
            f"practical AA1536 replay point>=1.05={output['analysis']['practical_comparison']['point_reaches_1_05']} "
            f"CI clears={output['analysis']['practical_comparison']['interval_clears_1_05']}"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
