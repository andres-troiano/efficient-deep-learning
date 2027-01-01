"""Offline CLI for the Pythia-1B single-projection pilot.

Commands:
    dry-run           write a pure offline plan (no torch/transformers/datasets/Modal/network)
    synthetic-offline exercise the full numerical path on a tiny seeded CPU fixture

No real checkpoint or corpus download is available from this CLI. The bounded
remote pilot is prepared in experiments/modal_a10_pythia_projection.py and must
not be invoked without separate authorization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_ROOT = REPO_ROOT / "artifacts" / "pythia_projection_dry_runs"
DEFAULT_SYNTHETIC_ROOT = REPO_ROOT / "artifacts" / "pythia_projection_offline_runs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry_run = subparsers.add_parser("dry-run", help="write pure offline plan JSON")
    dry_run.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    synthetic = subparsers.add_parser(
        "synthetic-offline",
        help="run full hook/capture/numerical path on tiny synthetic CPU fixture",
    )
    synthetic.add_argument("--output-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    layer_dry = subparsers.add_parser(
        "layer-dry-run", help="write pure offline plan for the 16-layer Pythia layer study"
    )
    layer_dry.add_argument("--output-root", type=Path, default=DEFAULT_DRY_RUN_ROOT)
    args = parser.parse_args(argv)
    if args.command == "dry-run":
        run_dir, payload = pp.write_dry_run(args.output_root)
        print("Pythia projection offline dry run complete (no torch/transformers/datasets/Modal/network).")
        print(f"Run directory: {run_dir}")
        print(
            f"Target: block {payload['target_projection']['block_index_zero_based']} "
            f"{payload['target_projection']['module_suffix']} "
            f"weight={payload['target_projection']['mathematical_weight_shape']}"
        )
        print(
            f"Train rows: {payload['config']['train_rows']} | validation rows: "
            f"{payload['config']['validation_rows']} | window_tokens: "
            f"{payload['config']['window_tokens']} | seed: {payload['config']['seed']}"
        )
        print(
            f"Ranks: {payload['ranks']} | BF16 ranks: {payload['prespecified_bf16_ranks']} | "
            f"alpha: {payload['regularization']['alpha']}"
        )
        print(
            f"Estimated tensor sum: {payload['expected_tensor_sizes']['conservative_tensor_sum_mib']:.1f} MiB "
            f"(plus model/allocator/workspace overhead)"
        )
        print(
            f"Proposed remote timeout: {payload['proposed_remote_bounds']['proposed_timeout_seconds']} s; "
            f"runtime estimate {payload['proposed_remote_bounds']['estimated_runtime_seconds_range']} s; "
            f"GPU cost estimate {payload['proposed_remote_bounds']['estimated_gpu_cost_usd_range']} USD before credits"
        )
        return 0
    if args.command == "layer-dry-run":
        run_dir, payload = pl.write_layer_study_dry_run(args.output_root)
        print("Pythia 16-layer study offline dry run complete (no torch/transformers/datasets/Modal/network).")
        print(f"Run directory: {run_dir}")
        print(
            f"Layers: {payload['layer_count']} {payload['layer_indices']}; "
            f"operator rows expected={payload['expected_counts']['operator_rows_expected']}; "
            f"BF16 rows expected={payload['expected_counts']['bf16_rows_expected']}"
        )
        print(
            f"Pinned revisions: model/tokenizer={payload['pinned_revisions']['model']} "
            f"dataset={payload['pinned_revisions']['dataset']}"
        )
        print(
            f"Workspace: moments={payload['workspace']['shared_train_moments_mib']:.1f} MiB, "
            f"validation inputs={payload['workspace']['shared_validation_inputs_mib']:.1f} MiB, "
            f"per-layer analysis sum={payload['workspace']['per_layer_analysis_tensor_sum_mib']:.1f} MiB"
        )
        bounds = payload["proposed_remote_bounds"]
        print(
            f"Proposed bounds: {bounds['gpu']} timeout={bounds['timeout_seconds']} s "
            f"retries={bounds['retries']} estimated cost={bounds['estimated_direct_cost_usd_range']} USD"
        )
        return 0
    if args.command == "synthetic-offline":
        result = pp.run_offline_synthetic_fixture(args.output_root)
        metadata = result["metadata"]
        print("Pythia projection synthetic-offline synthetic fixture complete.")
        print(f"Run directory: {result['run_dir']}")
        print(
            f"Rows: train={metadata['counts']['train_rows']} validation={metadata['counts']['validation_rows']} | "
            f"methods/ranks: {len(metadata['checks'])} checks all passed="
            f"{all(check['passed'] for check in metadata['checks'])}"
        )
        print(f"Capture: {json.dumps(metadata['capture']['module_equivalence'])}")
        print(
            f"Preparation CPU backend status: "
            f"{metadata['preparation_comparison']['cpu_backend']['status']}; "
            f"GPU backend: {metadata['preparation_comparison']['gpu_backend']['status']}"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
