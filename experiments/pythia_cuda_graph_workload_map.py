"""Offline CLI for the M3A.3b CUDA Graph workload-map experiment.

Commands:
    dry-run  write a pure offline plan (no torch/transformers/datasets/Modal/network)
    analyze  verify an extracted run and recompute/write local analysis
    verify   verify an extracted run without rewriting derived outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import pythia_cuda_graph_workload_map as wm
from efficient_deep_learning import pythia_decode_profiling as dp

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "pythia_cuda_graph_workload_map_dry_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry = subparsers.add_parser("dry-run", help="write pure offline plan JSON")
    dry.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    dry.add_argument("--m26-run-dir", type=Path, default=None)
    for name in ("analyze", "verify"):
        cmd = subparsers.add_parser(name, help="verify and analyze extracted M3A.3b run")
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument("--resamples", type=int, default=wm.BOOTSTRAP_RESAMPLES)
        cmd.add_argument("--seed", type=int, default=wm.BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        reference = dp.load_reference_prompt_evidence(args.m26_run_dir)
        config = wm.default_workload_map_config()
        run_dir, payload = wm.write_workload_map_dry_run(
            args.output_root,
            config=config,
            reference_prompt_evidence_available=bool(reference.get("available")),
        )
        print(
            "M3A.3b workload-map CUDA Graph offline dry run complete "
            "(no torch/transformers/datasets/Modal/network)."
        )
        print(f"Run directory: {run_dir}")
        print(
            f"Pinned revisions: model/tokenizer={payload['pinned_revisions']['model']} "
            f"dataset={payload['pinned_revisions']['dataset']}"
        )
        print(
            "Workloads: "
            + ", ".join(
                f"{w['workload_id']}(B={w['batch_size']},P={w['prompt_length']},G={w['generated_tokens']})"
                for w in payload["workloads"]
            )
        )
        print(f"Process priority order: {payload['process_priority_order']}")
        print(
            f"Expected scored rows: {payload['expected_total_scored_rows']} "
            f"warmup rows: {payload['expected_total_warmup_rows']} "
            f"captures: {payload['estimated_work']['expected_capture_count']}"
        )
        rp = payload["request_protocol"]
        print(
            f"Per workload: prompts={rp['prompt_sets_per_workload']} "
            f"blocks={rp['blocks_per_workload']} cells={rp['cells_per_workload']} "
            f"rows={rp['expected_rows_per_workload']} warmup={rp['expected_warmup_rows_per_workload']}"
        )
        print(
            f"Estimated runtime range: {payload['estimated_work']['estimated_runtime_seconds_range']} s "
            f"expected direct cost range: {payload['estimated_work']['estimated_expected_direct_cost_usd_range']} USD"
        )
        bounds = payload["proposed_remote_bounds"]
        print(
            f"Proposed bounds: {bounds['gpu']} timeout={bounds['timeout_seconds']} s "
            f"cpu={bounds['cpu_cores']} memory={bounds['memory_mib']} MiB "
            f"retries={bounds['retries']} worst_case={bounds['worst_case_full_timeout_direct_estimate_usd']} USD "
            f"aggregate_budget={bounds['aggregate_budget_limit_usd']} USD "
            f"authorized_submissions={bounds['authorized_submissions']}"
        )
        return 0
    if args.command in ("analyze", "verify"):
        output = wm.analyze_workload_map_run(
            args.run_dir,
            resamples=args.resamples,
            seed=args.seed,
            write_files=args.command == "analyze",
        )
        print(f"Verified M3A.3b workload-map run: {args.run_dir}")
        print(
            f"status={output['run_status']} available_workloads={output['available_workloads']} "
            f"missing_workloads={output['missing_workloads']} rows={output['rows_verified']} "
            f"warmup={output['warmup_rows']} launch_check_valid={output['lightweight_launch_check_valid']}"
        )
        for wid, analysis in output["analysis"]["workloads"].items():
            wall = analysis["metrics"]["wall_request_seconds"]["derived"]
            print(
                f"workload {wid}: R={wall['R_aa1024_full']['point_ratio_of_sums']:.4f} "
                f"[{wall['R_aa1024_full']['ci95_low']:.4f}, {wall['R_aa1024_full']['ci95_high']:.4f}] "
                f"AA/dense eager={wall['aa1024_eager_dense_ratio']['point_ratio_of_sums']:.4f} "
                f"replay={wall['aa1024_replay_dense_ratio']['point_ratio_of_sums']:.4f} "
                f"dense replay speedup={wall['dense_eager_replay_speedup']['point_ratio_of_sums']:.4f} "
                f"AA replay speedup={wall['aa1024_eager_replay_speedup']['point_ratio_of_sums']:.4f}"
            )
        for pair_id, contrast in output["analysis"]["contrasts"].items():
            key = "aa1024_replay_dense_ratio_w2_over_w1"
            stat = contrast["effect_ratios_w2_over_w1"][key]
            print(
                f"contrast {pair_id}: replay AA/dense w2/w1={stat['point_ratio']:.4f} "
                f"[{stat['ci95_low']:.4f}, {stat['ci95_high']:.4f}]"
            )
        checks = output["analysis"]["prediction_checks"]
        print(
            f"predictions: A_recurrence={checks['A_recurrence_prediction_supported']} "
            f"A_vs_B_advantage_reduced={checks['A_vs_B_absolute_replay_advantage_reduced']} "
            f"C_vs_A_dense_speedup_smaller={checks['C_vs_A_dense_eager_replay_speedup_smaller']}"
        )
        for wid, cost in output["analysis"]["normalized_warm_compute_costs"].items():
            print(
                f"normalized warm cost {wid}: {cost['usd_per_million_output_tokens']:.3f} USD/M output tokens "
                f"(wall_sum={cost['warm_scored_request_wall_seconds_sum']:.3f} s, tokens={cost['warm_scored_output_tokens_total']})"
            )
        job_cost = output.get("job_resource_and_cost_estimate", {})
        if job_cost.get("available"):
            print(
                f"job duration={job_cost['duration_seconds']:.3f} s "
                f"estimated direct cost={job_cost['total_direct_cost_estimate_usd']:.5f} USD"
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
