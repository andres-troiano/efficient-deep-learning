"""Offline CLI for the M3A.2 CUDA Graph decode mechanism experiment.

Commands:
    dry-run  write a pure offline plan (no torch/transformers/datasets/Modal/network)
    analyze  verify an extracted run and recompute/verify local clean analysis
    verify   verify an extracted run without rewriting derived outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import pythia_cuda_graph_decode as cg
from efficient_deep_learning import pythia_decode_profiling as dp

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "pythia_cuda_graph_decode_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry = subparsers.add_parser("dry-run", help="write pure offline plan JSON")
    dry.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    dry.add_argument("--m26-run-dir", type=Path, default=None)
    for name in ("analyze", "verify"):
        cmd = subparsers.add_parser(name, help="verify and analyze extracted M3A.2 run")
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument("--resamples", type=int, default=cg.BOOTSTRAP_RESAMPLES)
        cmd.add_argument("--seed", type=int, default=cg.BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        reference = dp.load_reference_prompt_evidence(args.m26_run_dir)
        config = cg.default_graph_decode_config()
        run_dir, payload = cg.write_cuda_graph_dry_run(
            args.output_root,
            config=config,
            reference_prompt_evidence_available=bool(reference.get("available")),
        )
        print("M3A.2 CUDA Graph decode offline dry run complete (no torch/transformers/datasets/Modal/network).")
        print(f"Run directory: {run_dir}")
        print(
            f"Pinned revisions: model/tokenizer={payload['pinned_revisions']['model']} "
            f"dataset={payload['pinned_revisions']['dataset']}"
        )
        print(f"Cells: {payload['cell_count']} {[c['cell_id'] for c in payload['cells']]}")
        print(f"Prediction: {payload['prediction']['prediction']}")
        mp = payload["measurement_protocol"]
        print(
            f"Protocol: batch=1 prefix={mp['fixed_history_prefix_cache_length']} "
            f"forced_tokens={mp['fixed_history_forced_tokens']} histories={mp['history_count']} "
            f"blocks={mp['blocks']} expected_rows={mp['expected_scored_rows']} "
            f"warmup_rows={mp['expected_warmup_rows']}"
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
        output = cg.analyze_cuda_graph_run(
            args.run_dir,
            resamples=args.resamples,
            seed=args.seed,
            write_files=args.command == "analyze",
        )
        print(f"Verified M3A.2 run: {args.run_dir}")
        print(
            f"rows={output['rows_verified']} warmup={output['warmup_rows']} "
            f"cells={output['cells']} blocks={output['blocks']} histories={output['histories']} "
            f"trace_evidence_valid={output['trace_evidence_valid']} profiling_status={output['profiling_status']}"
        )
        for metric in ("wall_seconds", "event_seconds"):
            block = output["analysis"]["by_metric"][metric]
            derived = block["bootstrap_joint"]["derived"]
            print(
                f"{metric}: eager AA/dense={derived['aa_dense_eager_ratio']['point_ratio_of_sums']:.4f} "
                f"replay AA/dense={derived['aa_dense_replay_ratio']['point_ratio_of_sums']:.4f} "
                f"dense speedup={derived['dense_replay_speedup']['point_ratio_of_sums']:.4f} "
                f"AA speedup={derived['aa_replay_speedup']['point_ratio_of_sums']:.4f} "
                f"R={derived['R']['point_ratio_of_sums']:.4f} "
                f"R_CI=[{derived['R']['ci95_low']:.4f},{derived['R']['ci95_high']:.4f}]"
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
