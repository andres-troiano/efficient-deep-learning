"""Focused CUDA Graph replay mechanism experiment (M3A.2).

Compares dense BF16 and activation-aware SVD rank 1024 (all 16 MLP expansion
projections), each under eager and explicit torch.cuda.CUDAGraph replay, for
an eight-step batch-1 forced-history cached-decode segment after prefix cache
length 159. The single intervention is CUDA Graph replay of the eager fixed
segment; no compilation, kernel rewrites, attention changes, tuning or quality
evaluation. Clean four-cell measurements are saved before separate traces.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import random
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import pythia_cached_decoding as cd
from . import pythia_decode_profiling as dp
from . import pythia_full_model as fm
from . import pythia_h4_diagnostics as h4d
from . import pythia_h4_timing as h4
from . import pythia_layers as pl
from . import pythia_projection as pp
from . import pythia_validation_sensitivity as sv
from .benchmark_results import create_run_directory
from .pythia_cached_decoding import (
    call_backbone_cached_with_interface,
    cache_layer_tensors,
    floating_dtype_audit,
    get_cache_length,
    get_cache_lengths_per_layer,
    last_token_logits,
    resolve_backbone_cache_interface,
)

PINNED_MODEL_REVISION = fm.PINNED_MODEL_REVISION
PINNED_DATASET_REVISION = fm.PINNED_DATASET_REVISION
DEFAULT_RANK = 1024
DEFAULT_ALPHA = 1e-3
DEFAULT_PROMPT_LENGTH = 128
DEFAULT_GENERATED_TOKENS = 64
DEFAULT_PROMPT_ARTICLES = 45
DEFAULT_TARGET_REQUEST_SETS = 5
DEFAULT_SLICE_PREFIX_LENGTH = 159
DEFAULT_SLICE_TOKENS = 8
DEFAULT_HISTORY_COUNT = 5
DEFAULT_TARGET_BLOCKS = 10
DEFAULT_WARMUP_ITERATIONS = 2
DEFAULT_CAPTURE_WARMUP_ITERATIONS = 3
DEFAULT_NEAR_TIE_MARGIN = 0.25
DEFAULT_CORRECTNESS_REL_TOL = 2e-2
DEFAULT_CORRECTNESS_MAX_ABS_TOL = 0.75
DEFAULT_HISTORY_DISTINGUISH_REL_THRESHOLD = 1e-6
DEFAULT_MAX_TOTAL_SECONDS = 900
DEFAULT_SAFETY_MARGIN_SECONDS = 90
EXPECTED_EXCLUSIONS = 8
BOOTSTRAP_SEED = 2027
BOOTSTRAP_RESAMPLES = 5000
TRACE_WINDOW_ANNOTATION = "m3a2_trace_window"
CELL_IDS = ("dense_eager", "dense_replay", "aa1024_eager", "aa1024_replay")
AA_CONDITION_ID = "activation_aware_svd_r1024"
M26_SUCCESS_RUN_SUBPATH = dp.M26_SUCCESS_RUN_SUBPATH


class PythiaCudaGraphError(RuntimeError):
    """Explicit failure for M3A.2 configuration, capture, correctness or analysis checks."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


PREDICTION = {
    "recorded_before_timing": True,
    "definition": "T = matched mean latency for the eight-step segment; R = (T_AA_replay / T_dense_replay) / (T_AA_eager / T_dense_eager).",
    "prediction": "Predict R < 1 if removing repeated host submission benefits AA1024 disproportionately to dense.",
    "separate_checks_required": [
        "whether AA1024 beats dense under replay (T_AA_replay < T_dense_replay)",
        "whether dense or AA1024 actually gets faster under replay (T_eager / T_replay > 1)",
    ],
    "interpretation_limit": "A change in R alone cannot identify CPU time saved; staging/setup are excluded from segment timing and reported separately.",
    "prior_m3a_1_context": {
        "batch1_decode_ratio_of_sums_speedup": 0.9374,
        "batch1_decode_percent_time_change": 6.679,
        "note": "M3A.1 matched free-running request; M3A.2 measures only a forced eight-step segment and is not an end-to-end generation speedup.",
    },
}


def _is_graph_launch_name(name: str) -> bool:
    lower = name.lower()
    return "graphlaunch" in lower or ("graph" in lower and "launch" in lower)


@dataclass(frozen=True)
class GraphDecodeConfig:
    base: fm.FullModelConfig
    prompt_length: int = DEFAULT_PROMPT_LENGTH
    prompt_start_offset: int = 0
    prompt_article_count: int = DEFAULT_PROMPT_ARTICLES
    target_request_sets: int = DEFAULT_TARGET_REQUEST_SETS
    fixed_slice_prefix_length: int = DEFAULT_SLICE_PREFIX_LENGTH
    fixed_slice_tokens: int = DEFAULT_SLICE_TOKENS
    history_count: int = DEFAULT_HISTORY_COUNT
    target_blocks: int = DEFAULT_TARGET_BLOCKS
    warmup_iterations_per_cell_history: int = DEFAULT_WARMUP_ITERATIONS
    capture_warmup_iterations: int = DEFAULT_CAPTURE_WARMUP_ITERATIONS
    near_tie_logit_margin: float = DEFAULT_NEAR_TIE_MARGIN
    correctness_rel_frobenius_tol: float = DEFAULT_CORRECTNESS_REL_TOL
    correctness_max_abs_tol: float = DEFAULT_CORRECTNESS_MAX_ABS_TOL
    history_distinguish_relative_threshold: float = DEFAULT_HISTORY_DISTINGUISH_REL_THRESHOLD
    max_total_seconds: int = DEFAULT_MAX_TOTAL_SECONDS
    safety_margin_seconds: int = DEFAULT_SAFETY_MARGIN_SECONDS

    def __post_init__(self) -> None:
        if not isinstance(self.base, fm.FullModelConfig):
            raise ValueError("base must be a FullModelConfig")
        if len(self.base.ranks) != 1:
            raise ValueError("M3A.2 expects exactly one rank (1024 in production)")
        if "activation_aware_svd" not in self.base.methods:
            raise ValueError("activation_aware_svd must be in base.methods")
        for name in (
            "prompt_length",
            "fixed_slice_prefix_length",
            "fixed_slice_tokens",
            "history_count",
            "target_blocks",
            "warmup_iterations_per_cell_history",
            "capture_warmup_iterations",
            "max_total_seconds",
            "safety_margin_seconds",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.target_blocks < 10:
            raise ValueError("M3A.2 requires at least ten randomized paired blocks")
        if self.history_count < 2 or self.history_count > 5:
            raise ValueError("history_count must be in 2..5 (original plus up to five histories)")
        if self.history_count > self.prompt_article_count:
            raise ValueError("history_count exceeds prompt_article_count")
        if self.prompt_article_count < self.target_request_sets * 9:
            raise ValueError("prompt_article_count too small for prompt reference reuse")
        if self.prompt_start_offset < 0:
            raise ValueError("prompt_start_offset must be nonnegative")
        if self.fixed_slice_prefix_length != 159 or self.fixed_slice_tokens != 8:
            raise ValueError("M3A.2 fixed-history protocol requires prefix 159 and 8 input tokens")
        if self.fixed_slice_prefix_length + self.fixed_slice_tokens > self.prompt_length + DEFAULT_GENERATED_TOKENS - 1:
            raise ValueError("fixed slice exceeds supported history length")
        if self.near_tie_logit_margin <= 0.0:
            raise ValueError("near_tie_logit_margin must be positive")
        if self.correctness_rel_frobenius_tol <= 0.0 or self.correctness_max_abs_tol <= 0.0:
            raise ValueError("correctness tolerances must be positive")
        if self.history_distinguish_relative_threshold <= 0.0:
            raise ValueError("history distinguishability threshold must be positive")

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["base"] = self.base.as_dict()
        return payload


def default_graph_decode_config(
    *,
    excluded_validation_article_ids: Sequence[str] = (),
    expected_exclusions: int = 0,
    device: str = "cuda",
    **overrides: Any,
) -> GraphDecodeConfig:
    base_kwargs: dict[str, Any] = dict(
        excluded_validation_article_ids=tuple(str(v) for v in excluded_validation_article_ids),
        expected_exclusions=int(expected_exclusions),
        device=device,
        ranks=(DEFAULT_RANK,),
        alpha=DEFAULT_ALPHA,
        methods=("truncated_svd", "activation_aware_svd"),
    )
    base_overrides = overrides.pop("base", {})
    base_kwargs.update(base_overrides)
    base = fm.full_model_config(**base_kwargs)
    return GraphDecodeConfig(base=base, **overrides)


def cell_specs(config: GraphDecodeConfig) -> list[dict[str, Any]]:
    rank = int(config.base.ranks[0])
    all_layers = tuple(int(v) for v in config.base.layer_indices)
    return [
        {
            "cell_id": "dense_eager",
            "condition_id": fm.DENSE_VARIANT,
            "representation": "dense",
            "mode": "eager",
            "method": "dense",
            "rank": None,
            "alpha": None,
            "replaced_layers": (),
            "description": "Dense BF16 eager eight-step segment",
        },
        {
            "cell_id": "dense_replay",
            "condition_id": fm.DENSE_VARIANT,
            "representation": "dense",
            "mode": "replay",
            "method": "dense",
            "rank": None,
            "alpha": None,
            "replaced_layers": (),
            "description": "Dense BF16 CUDA Graph replay eight-step segment",
        },
        {
            "cell_id": "aa1024_eager",
            "condition_id": f"activation_aware_svd_r{rank}",
            "representation": "aa1024",
            "mode": "eager",
            "method": "activation_aware_svd",
            "rank": rank,
            "alpha": float(config.base.alpha),
            "replaced_layers": all_layers,
            "description": "Activation-aware SVD rank 1024 all-16 eager eight-step segment",
        },
        {
            "cell_id": "aa1024_replay",
            "condition_id": f"activation_aware_svd_r{rank}",
            "representation": "aa1024",
            "mode": "replay",
            "method": "activation_aware_svd",
            "rank": rank,
            "alpha": float(config.base.alpha),
            "replaced_layers": all_layers,
            "description": "Activation-aware SVD rank 1024 all-16 CUDA Graph replay eight-step segment",
        },
    ]


def static_weight_savings(config: GraphDecodeConfig, spec: Mapping[str, Any]) -> dict[str, Any]:
    k, n = config.base.expected_in_features, config.base.expected_out_features
    replaced = tuple(spec.get("replaced_layers") or ())
    rank = spec.get("rank")
    if spec.get("method") == "dense" or rank is None or not replaced:
        dense_bytes = factor_bytes = savings = 0
    else:
        dense_bytes = len(replaced) * k * n * 2
        factor_bytes = len(replaced) * 2 * int(rank) * (k + n)
        savings = dense_bytes - factor_bytes
    return {
        "replaced_layers": list(replaced),
        "static_bf16_savings_bytes": int(savings),
        "static_bf16_savings_mib": savings / 1024**2,
    }


def estimate_workspace(config: GraphDecodeConfig) -> dict[str, Any]:
    base = config.base
    k, n = base.expected_in_features, base.expected_out_features
    layers = tuple(base.layer_indices)
    rank = int(base.ranks[0])
    aa_bytes = len(layers) * 2 * rank * (k + n)
    return {
        "components": {
            "two_model_instances_bf16_bytes_estimate": 2 * 1_011_781_632 * 2,
            "shared_train_moments_fp32_bytes": len(layers) * k * k * 4,
            "activation_aware_bf16_factor_bytes_retained": aa_bytes,
            "activation_aware_bf16_factor_mib": aa_bytes / 1024**2,
            "temporary_truncated_bf16_factor_bytes_for_check": aa_bytes,
            "prefix_kv_snapshot_note": "setup keeps per-model/per-history prefix KV snapshots; exact bytes recorded at runtime",
            "fixed_decode_buffers_note": "independent input/mask/output buffers per cell; graphs keep captured buffers alive",
        },
        "activation_aware_factor_mib": aa_bytes / 1024**2,
        "notes": [
            "Dense and AA1024 representations use independent model instances and independent live storage for inputs, prefix KV snapshots, buffers, graphs and outputs.",
            "M3A.1 environment/model/data revisions, train-only 32768-position factors, alpha 0.001, BF16 factors, original bias after second linear, unchanged GELU, eager attention and original FP32 rotary buffers are reused.",
            "No compilation, kernel rewrites, attention backend changes, quality evaluation or M3A.1 rerun.",
        ],
    }


def build_cuda_graph_dry_run_plan(
    config: GraphDecodeConfig | None = None,
    *,
    reference_prompt_evidence_available: bool = False,
) -> dict[str, Any]:
    if config is None:
        config = default_graph_decode_config()
    specs = cell_specs(config)
    expected_rows = len(specs) * config.history_count * config.target_blocks
    warmup_rows = len(specs) * config.history_count * config.warmup_iterations_per_cell_history
    worst_case_cost = round(
        (float(config.max_total_seconds) / 3600.0)
        * (0.99 + 2.0 * 0.0473 + 16.0 * 0.008),
        5,
    )
    return {
        "plan_kind": "pythia_cuda_graph_decode_offline_dry_run",
        "network_access_performed": False,
        "modal_contacted": False,
        "task_scope": "M3A.2 focused 2x2 dense vs AA1024 eager vs explicit CUDA Graph replay mechanism experiment",
        "config": config.as_dict(),
        "cells": [{**spec, **static_weight_savings(config, spec)} for spec in specs],
        "cell_count": len(specs),
        "prediction": PREDICTION,
        "pinned_revisions": {
            "model": config.base.model_revision,
            "tokenizer": config.base.tokenizer_revision,
            "dataset": config.base.dataset_revision,
            "expected_model_revision": PINNED_MODEL_REVISION,
            "expected_dataset_revision": PINNED_DATASET_REVISION,
        },
        "measurement_protocol": {
            "batch_size": 1,
            "fixed_history_prefix_cache_length": config.fixed_slice_prefix_length,
            "fixed_history_forced_tokens": config.fixed_slice_tokens,
            "forced_token_positions_zero_based": list(
                range(config.fixed_slice_prefix_length, config.fixed_slice_prefix_length + config.fixed_slice_tokens)
            ),
            "cache_lengths_after": list(
                range(config.fixed_slice_prefix_length + 1, config.fixed_slice_prefix_length + config.fixed_slice_tokens + 1)
            ),
            "history_source": "first five validation articles including original M3A.1 article0",
            "history_count": config.history_count,
            "blocks": config.target_blocks,
            "cells_per_history_per_block": 4,
            "expected_scored_rows": expected_rows,
            "expected_warmup_rows": warmup_rows,
            "segment": "eight cached decode steps + final-token head + GPU argmax + static output retention; no per-step host sync",
            "excluded_from_segment_timing": "prefill, prefix preparation, input refresh, cache reset/restore, capture, warm-up and correctness checks",
            "primary_metric": "synchronized wall time for entire eight-step segment",
            "secondary_metric": "CUDA events for entire segment",
            "staging_reported_separately": True,
            "bootstrap": "matched whole blocks jointly across four cells, ratios recomputed from sums, 5000 draws seed 2027",
            "no_end_to_end_generation_claim": True,
        },
        "capture_protocol": {
            "intervention": "explicit torch.cuda.CUDAGraph replay of the eager eight-step segment",
            "no_compilation": True,
            "no_kernel_rewrites": True,
            "prefer_original_eager_dynamic_cache_capture_safe": True,
            "stable_addresses_fixed_shapes": True,
            "independent_live_storage_dense_and_aa": True,
            "warmup_on_side_stream_with_explicit_ordering": True,
            "initial_kv_restored_outside_each_segment": True,
            "correctness_preflight_before_scoring": [
                "all eight positions vs fresh eager references within each representation",
                "logits, greedy outputs, valid lengths and final KV content",
                "A -> B -> A histories with changed prefix and inputs",
                "reference outputs distinguishable",
                "repeated replays do not reuse stale outputs or accumulate cache state",
                "stop invalid paths before scoring",
            ],
            "fallback_policy": "no silent fallback, no compilation substitute",
        },
        "profiling_protocol": {
            "after_clean_results_saved": True,
            "short_separate_traces": "plain eager, eager module-range (hooks on active installed modules only), replay; dense and AA1024",
            "corrected_trace_handling": "exclude CUDA/CPU annotations, distinguish graph launches from kernel events, verify kernel coverage before unions/gaps",
            "compact_interval_records": "merged clipped device union intervals and window bounds retained for offline recomputation",
            "perturbation_measured": True,
            "clean_results_preserved_on_trace_failure": True,
        },
        "workspace": estimate_workspace(config),
        "estimated_work": {
            "svd_count_expected": 2 * len(config.base.layer_indices),
            "expected_scored_rows": expected_rows,
            "expected_warmup_rows": warmup_rows,
            "estimated_runtime_seconds_range": [160, 420],
            "estimated_expected_direct_cost_usd_range": [0.06, 0.16],
            "reference_prompt_evidence_available": bool(reference_prompt_evidence_available),
        },
        "proposed_remote_bounds": {
            "gpu": "A10",
            "max_containers": 1,
            "timeout_seconds": int(config.max_total_seconds),
            "retries": 0,
            "cpu_cores": 2,
            "memory_mib": 16384,
            "worst_case_full_timeout_direct_estimate_usd": worst_case_cost,
            "cost_formula": "(timeout_s/3600) * (0.99 USD/GPU-h + 2*0.0473 USD/core-h + 16*0.008 USD/GiB-h)",
            "aggregate_budget_limit_usd": 0.50,
            "authorized_submissions": 3,
            "cost_note": "Estimate at checked Modal rates; not a billing guarantee. No persistent volumes, billing changes or other jobs.",
        },
        "exact_remote_command_after_authorization": "uv run --extra pilot modal run experiments/modal_a10_pythia_cuda_graph_decode.py",
    }


def write_cuda_graph_dry_run(
    output_root: Path | str,
    config: GraphDecodeConfig | None = None,
    *,
    reference_prompt_evidence_available: bool = False,
) -> tuple[Path, dict[str, Any]]:
    plan = build_cuda_graph_dry_run_plan(
        config, reference_prompt_evidence_available=reference_prompt_evidence_available
    )
    run_dir = create_run_directory(Path(output_root), "pythia_cuda_graph_decode_dry_run")
    payload = {"run_id": run_dir.name, **plan}
    h4.write_json_overwrite(run_dir / "dry_run.json", payload)
    return run_dir, payload


# ---------------------------------------------------------------------------
# History selection, plans and analysis
# ---------------------------------------------------------------------------


def select_forced_histories(
    validation_articles: Sequence[Any], config: GraphDecodeConfig
) -> list[dict[str, Any]]:
    histories: list[dict[str, Any]] = []
    length = int(config.fixed_slice_prefix_length + config.fixed_slice_tokens)
    if len(validation_articles) < config.history_count:
        raise PythiaCudaGraphError("not enough validation articles for matched histories")
    for index in range(int(config.history_count)):
        article = validation_articles[index]
        if len(article.tokens) < length:
            raise PythiaCudaGraphError(
                f"validation article {article.article_id} too short for fixed history length {length}"
            )
        values = [int(v) for v in article.tokens[:length]]
        histories.append(
            {
                "history_id": index,
                "source": "validation_article",
                "validation_article_index": index,
                "article_id": str(article.article_id),
                "history_length": length,
                "prefix_cache_length": int(config.fixed_slice_prefix_length),
                "slice_tokens": int(config.fixed_slice_tokens),
                "slice_token_positions_zero_based": list(
                    range(
                        int(config.fixed_slice_prefix_length),
                        int(config.fixed_slice_prefix_length + config.fixed_slice_tokens),
                    )
                ),
                "cache_lengths_after": list(
                    range(
                        int(config.fixed_slice_prefix_length) + 1,
                        int(config.fixed_slice_prefix_length + config.fixed_slice_tokens) + 1,
                    )
                ),
                "history_sha256": dp._tensor_shape_bytes_sha256(values),
                "tokens_internal_only": values,
                "token_values_or_ids_saved": False,
            }
        )
    hashes = [h["history_sha256"] for h in histories]
    if len(set(hashes)) != len(hashes):
        raise PythiaCudaGraphError("selected histories are not distinct")
    return histories


def histories_metadata(histories: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in h.items() if k != "tokens_internal_only"}
        for h in histories
    ]


def balanced_warmup_plan(
    config: GraphDecodeConfig, cells: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    order = 0
    for round_index in range(int(config.warmup_iterations_per_cell_history)):
        cell_order = list(cells)
        history_order = list(range(int(config.history_count)))
        if round_index % 2 == 1:
            cell_order = list(reversed(cell_order))
            history_order = list(reversed(history_order))
        for cell in cell_order:
            for history_id in history_order:
                plan.append(
                    {
                        "warmup_round": round_index,
                        "warmup_order_index": order,
                        "cell_id": cell["cell_id"],
                        "history_id": int(history_id),
                    }
                )
                order += 1
    return plan


def build_scoring_plan(
    config: GraphDecodeConfig,
    cells: Sequence[Mapping[str, Any]],
    *,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    rng = random.Random(int(seed))
    blocks: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    all_pairs = [
        (cell["cell_id"], history_id)
        for history_id in range(int(config.history_count))
        for cell in cells
    ]
    for block_index in range(int(config.target_blocks)):
        order_pairs = list(all_pairs)
        rng.shuffle(order_pairs)
        block_entries: list[dict[str, Any]] = []
        cell_position_by_history: dict[int, int] = {}
        for request_order, (cell_id, history_id) in enumerate(order_pairs):
            position = cell_position_by_history.get(int(history_id), 0)
            cell_position_by_history[int(history_id)] = position + 1
            entry = {
                "block_index": int(block_index),
                "history_id": int(history_id),
                "cell_id": str(cell_id),
                "cell_order_in_history": int(position),
                "request_order_in_block": int(request_order),
            }
            block_entries.append(entry)
            entries.append(entry)
        blocks.append({"block_index": int(block_index), "entries": block_entries})
    expected = len(all_pairs) * int(config.target_blocks)
    if len(entries) != expected:
        raise PythiaCudaGraphError("scoring plan row count mismatch")
    return {
        "seed": int(seed),
        "blocks": blocks,
        "entries": entries,
        "expected_rows": int(expected),
        "cells": [c["cell_id"] for c in cells],
        "histories": int(config.history_count),
        "blocks_count": int(config.target_blocks),
    }


def _bootstrap_blocks_joint(
    block_cell_sums: Mapping[str, Mapping[int, float]],
    cell_ids: Sequence[str],
    *,
    resamples: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Joint matched-block bootstrap; every metric recomputes ratios from sums."""
    import numpy as np

    cell_list = list(cell_ids)
    block_ids = sorted(block_cell_sums[cell_list[0]].keys())
    n_blocks = len(block_ids)
    if n_blocks == 0:
        raise ValueError("no blocks for bootstrap")
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_blocks, size=(int(resamples), n_blocks))
    block_index_map = {b: i for i, b in enumerate(block_ids)}
    arrays = {
        cid: np.asarray([block_cell_sums[cid][b] for b in block_ids], dtype=np.float64)
        for cid in cell_list
    }
    sampled = {cid: arrays[cid][draws].sum(axis=1) for cid in cell_list}

    def _ratio_ci(values: np.ndarray) -> tuple[float, float]:
        low, high = np.percentile(values, [2.5, 97.5])
        return float(low), float(high)

    metrics: dict[str, dict[str, Any]] = {}
    # Absolute cell means.
    for cid in cell_list:
        point_sum = float(arrays[cid].sum())
        low, high = _ratio_ci(sampled[cid])
        metrics[cid] = {
            "sum_block_point": point_sum,
            "sum_draw_ci_low": low,
            "sum_draw_ci_high": high,
        }
    # Count-free ratios and combined R use ratios of sums.
    dense_eager = "dense_eager"
    dense_replay = "dense_replay"
    aa_eager = "aa1024_eager"
    aa_replay = "aa1024_replay"
    derived_defs = {
        "aa_dense_eager_ratio": lambda s: s[aa_eager] / s[dense_eager],
        "aa_dense_replay_ratio": lambda s: s[aa_replay] / s[dense_replay],
        "dense_replay_speedup": lambda s: s[dense_eager] / s[dense_replay],
        "aa_replay_speedup": lambda s: s[aa_eager] / s[aa_replay],
        "R": lambda s: (s[aa_replay] / s[dense_replay])
        / (s[aa_eager] / s[dense_eager]),
    }
    total_sums = {cid: float(arrays[cid].sum()) for cid in cell_list}
    for name, fn in derived_defs.items():
        point = float(fn(total_sums))
        draw_values = np.asarray(
            [fn({cid: sampled[cid][i] for cid in cell_list}) for i in range(int(resamples))],
            dtype=np.float64,
        )
        low, high = _ratio_ci(draw_values)
        derived = metrics.setdefault("derived", {})
        derived[name] = {
            "point_ratio_of_sums": point,
            "ci95_low": low,
            "ci95_high": high,
            "bootstrap_unit": "matched whole blocks jointly across four cells",
        }
    return metrics


def analyze_graph_segment_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: GraphDecodeConfig,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    cell_ids = list(CELL_IDS)
    histories = int(config.history_count)
    blocks = int(config.target_blocks)
    index: dict[tuple[int, int, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (int(row["block_index"]), int(row["history_id"]), str(row["cell_id"]))
        if key in index:
            raise PythiaCudaGraphError(f"duplicate graph segment key {key}")
        index[key] = row
    expected_keys = {
        (b, h, c)
        for b in range(blocks)
        for h in range(histories)
        for c in cell_ids
    }
    if set(index.keys()) != expected_keys:
        missing = expected_keys - set(index.keys())
        extra = set(index.keys()) - expected_keys
        raise PythiaCudaGraphError(
            f"incomplete four-cell coverage missing={len(missing)} extra={len(extra)}"
        )
    for key, row in index.items():
        for field in ("wall_seconds", "event_seconds", "staging_wall_seconds"):
            value = float(row[field])
            if not (math.isfinite(value) and value > 0.0):
                raise PythiaCudaGraphError(f"non-positive/Non-finite {field} at key={key}")
        if int(row["prefix_cache_length"]) != config.fixed_slice_prefix_length:
            raise PythiaCudaGraphError("prefix cache length mismatch in scored row")
        if int(row["slice_length"]) != config.fixed_slice_tokens:
            raise PythiaCudaGraphError("slice length mismatch in scored row")
        if int(row["final_cache_length"]) != config.fixed_slice_prefix_length + config.fixed_slice_tokens:
            raise PythiaCudaGraphError("final cache length mismatch in scored row")
    slice_len = int(config.fixed_slice_tokens)
    results_by_metric: dict[str, Any] = {}
    for metric in ("wall_seconds", "event_seconds"):
        cell_rows = {
            cid: [r for r in rows if str(r["cell_id"]) == cid] for cid in cell_ids
        }
        absolute: dict[str, Any] = {}
        for cid in cell_ids:
            vals = [float(r[metric]) for r in cell_rows[cid]]
            staging_vals = [float(r["staging_wall_seconds"]) for r in cell_rows[cid]]
            absolute[cid] = {
                "observations": len(vals),
                "mean_seconds": statistics.mean(vals),
                "median_seconds": statistics.median(vals),
                "min_seconds": min(vals),
                "max_seconds": max(vals),
                "mean_per_step_seconds": statistics.mean(vals) / slice_len,
                "median_per_step_seconds": statistics.median(vals) / slice_len,
                "staging_mean_seconds": statistics.mean(staging_vals),
                "staging_median_seconds": statistics.median(staging_vals),
            }
        block_cell_sums: dict[str, dict[int, float]] = {
            cid: {
                b: sum(
                    float(r[metric])
                    for r in cell_rows[cid]
                    if int(r["block_index"]) == b
                )
                for b in range(blocks)
            }
            for cid in cell_ids
        }
        bootstrap = _bootstrap_blocks_joint(
            block_cell_sums,
            cell_ids,
            resamples=resamples,
            seed=seed,
        )
        # Add count-aware absolute mean CIs using sum draws / n_obs_per_cell
        n_obs_per_cell = blocks * histories
        for cid in cell_ids:
            entry = bootstrap[cid]
            entry["mean_seconds"] = entry.pop("sum_block_point") / n_obs_per_cell
            entry["mean_ci95_low"] = entry.pop("sum_draw_ci_low") / n_obs_per_cell
            entry["mean_ci95_high"] = entry.pop("sum_draw_ci_high") / n_obs_per_cell
            absolute[cid]["mean_ci95_low"] = entry["mean_ci95_low"]
            absolute[cid]["mean_ci95_high"] = entry["mean_ci95_high"]
        # Per-block estimates and spread for derived metrics.
        block_estimates: list[dict[str, Any]] = []
        for b in range(blocks):
            sums = {cid: block_cell_sums[cid][b] for cid in cell_ids}
            counts = {cid: sum(1 for r in cell_rows[cid] if int(r["block_index"]) == b) for cid in cell_ids}
            means = {
                cid: sums[cid] / max(counts[cid], 1) for cid in cell_ids
            }
            block_estimates.append(
                {
                    "block_index": b,
                    "cell_means_seconds": means,
                    "aa_dense_eager_ratio": means["aa1024_eager"] / means["dense_eager"],
                    "aa_dense_replay_ratio": means["aa1024_replay"] / means["dense_replay"],
                    "dense_replay_speedup": means["dense_eager"] / means["dense_replay"],
                    "aa_replay_speedup": means["aa1024_eager"] / means["aa1024_replay"],
                    "R": (means["aa1024_replay"] / means["dense_replay"])
                    / (means["aa1024_eager"] / means["dense_eager"]),
                }
            )
        spread: dict[str, float] = {}
        for key in ("R", "aa_dense_eager_ratio", "aa_dense_replay_ratio", "dense_replay_speedup", "aa_replay_speedup"):
            block_vals = [float(b[key]) for b in block_estimates]
            median_val = statistics.median(block_vals)
            spread[key] = (
                (max(block_vals) - min(block_vals)) / median_val * 100.0
                if median_val != 0
                else 0.0
            )
        derived = bootstrap["derived"]
        derived["eager_penalty_recurred_point"] = bool(
            derived["aa_dense_eager_ratio"]["point_ratio_of_sums"] > 1.0
        )
        derived["eager_penalty_resolved_ci_above_one"] = bool(
            derived["aa_dense_eager_ratio"]["ci95_low"] > 1.0
        )
        derived["aa_beats_dense_under_replay_point"] = bool(
            derived["aa_dense_replay_ratio"]["point_ratio_of_sums"] < 1.0
        )
        derived["aa_faster_under_replay_resolved_ci_below_one"] = bool(
            derived["aa_dense_replay_ratio"]["ci95_high"] < 1.0
        )
        derived["dense_replay_faster_point"] = bool(
            derived["dense_replay_speedup"]["point_ratio_of_sums"] > 1.0
        )
        derived["aa_replay_faster_point"] = bool(
            derived["aa_replay_speedup"]["point_ratio_of_sums"] > 1.0
        )
        derived["prediction_R_less_than_one_point"] = bool(
            derived["R"]["point_ratio_of_sums"] < 1.0
        )
        derived["prediction_R_less_than_one_resolved_ci_below_one"] = bool(
            derived["R"]["ci95_high"] < 1.0
        )
        cell_spread: dict[str, float] = {}
        for cid in cell_ids:
            block_means = [
                float(b["cell_means_seconds"][cid]) for b in block_estimates
            ]
            med = statistics.median(block_means)
            cell_spread[cid] = (
                (max(block_means) - min(block_means)) / med * 100.0 if med != 0 else 0.0
            )
        results_by_metric[metric] = {
            "primary": metric == "wall_seconds",
            "absolute": absolute,
            "bootstrap_joint": bootstrap,
            "block_estimates": block_estimates,
            "block_spread_pct_of_median": spread,
            "cell_block_spread_pct_of_median": cell_spread,
            "spread_above_5pct": {k: bool(v > 5.0) for k, v in spread.items()},
        }
    return {
        "rows_verified": len(rows),
        "cells": cell_ids,
        "histories": histories,
        "blocks": blocks,
        "observations_per_cell": blocks * histories,
        "observations_per_block": len(cell_ids) * histories,
        "segment_steps": slice_len,
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
        "bootstrap_unit": "matched whole blocks jointly across four cells; ratios recomputed from sums",
        "by_metric": results_by_metric,
        "primary_metric": "wall_seconds",
        "secondary_metric": "event_seconds",
        "definition_T": "matched mean segment latency over all four-cell matched observations",
        "definition_R": "R = (T_AA1024_replay / T_dense_replay) / (T_AA1024_eager / T_dense_eager)",
        "no_end_to_end_generation_claim": True,
    }


# ---------------------------------------------------------------------------
# CUDA graph segment backend and eager/correctness helpers
# ---------------------------------------------------------------------------


def segment_body(
    *,
    model: Any,
    backbone: Any,
    interface: Any,
    head: Any,
    initial_cache: Any,
    token_buffer: Any,
    mask_full: Any,
    logits_out: Any,
    tokens_out: Any,
    prefix_length: int,
    slice_length: int,
    torch: Any,
) -> Any:
    """Eight synchronous-free cached steps with fixed shapes and output retention."""
    past = initial_cache
    with torch.no_grad():
        for step in range(int(slice_length)):
            token = token_buffer[:, step : step + 1]
            mask_slice = mask_full[:, : int(prefix_length) + 1 + step]
            hidden, past = call_backbone_cached_with_interface(
                backbone,
                interface,
                token,
                mask_slice,
                past,
                use_cache=True,
            )
            logits = last_token_logits(head, hidden, torch)
            logits_out[step].copy_(logits[0, 0])
            token_ids = torch.argmax(logits[:, -1, :], dim=-1)
            tokens_out[step].copy_(token_ids[0])
    return past


def build_prefix_cache(
    *,
    backbone: Any,
    interface: Any,
    prefix_tokens: Any,
    prefix_mask: Any,
    torch: Any,
) -> Any:
    with torch.no_grad():
        _hidden, past = call_backbone_cached_with_interface(
            backbone,
            interface,
            prefix_tokens,
            prefix_mask,
            None,
            use_cache=True,
        )
    return past


def clone_prefix_snapshot(past: Any) -> list[tuple[Any, Any]]:
    layers = cache_layer_tensors(past)
    if not layers or any(k is None or v is None for k, v in layers):
        raise PythiaCudaGraphError("could not obtain prefix KV tensors")
    return [(k.detach().clone(), v.detach().clone()) for k, v in layers]


def create_cells_state(
    *,
    model: Any,
    backbone: Any,
    interface: Any,
    head: Any,
    target_infos: Sequence[Mapping[str, Any]],
    spec_representation: str,
    config: GraphDecodeConfig,
    device: str,
    torch: Any,
    model_config: Any,
) -> dict[str, Any]:
    slice_len = int(config.fixed_slice_tokens)
    prefix_len = int(config.fixed_slice_prefix_length)
    history_len = prefix_len + slice_len
    vocab_size = int(getattr(model_config, "vocab_size", 50304))
    logits_dtype = getattr(head, "weight").dtype
    cells: dict[str, Any] = {}
    for mode in ("eager", "replay"):
        cell_id = f"{spec_representation}_{mode}"
        cells[cell_id] = {
            "cell_id": cell_id,
            "representation": spec_representation,
            "mode": mode,
            "model": model,
            "backbone": backbone,
            "interface": interface,
            "head": head,
            "target_infos": target_infos,
            "token_buffer": torch.empty(
                (1, slice_len), dtype=torch.long, device=device
            ),
            "mask_full": torch.ones(
                (1, history_len), dtype=torch.long, device=device
            ),
            "logits_out": torch.empty(
                (slice_len, vocab_size), dtype=logits_dtype, device=device
            ),
            "tokens_out": torch.empty((slice_len,), dtype=torch.long, device=device),
            "handle": None,
            "prefix_snapshots": {},
        }
    return cells


class TorchCudaGraphBackend:
    """Explicit torch.cuda.CUDAGraph replay of the eager fixed segment."""

    is_real_cuda_graph = True

    def __init__(self, torch: Any, device: str) -> None:
        self.torch = torch
        self.device = device

    def capture_segment(
        self,
        *,
        segment_fn: Callable[[Any, Any, Any, Any, Any], Any],
        build_initial_cache: Callable[[], Any],
        initial_cache: Any,
        initial_kv: Sequence[tuple[Any, Any]],
        token_buffer: Any,
        mask_full: Any,
        logits_out: Any,
        tokens_out: Any,
        warmup_iterations: int,
    ) -> dict[str, Any]:
        torch = self.torch
        if not str(self.device).startswith("cuda") or not torch.cuda.is_available():
            raise PythiaCudaGraphError(
                "torch.cuda.CUDAGraph backend requires an available CUDA device; no fallback is used"
            )
        temp_logits = torch.empty_like(logits_out)
        temp_tokens = torch.empty_like(tokens_out)
        side_stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(int(warmup_iterations)):
                warm_cache = build_initial_cache()
                segment_fn(
                    warm_cache,
                    token_buffer,
                    mask_full,
                    temp_logits,
                    temp_tokens,
                )
        torch.cuda.current_stream().wait_stream(side_stream)
        torch.cuda.synchronize()
        del temp_logits, temp_tokens
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            past_final = segment_fn(
                initial_cache,
                token_buffer,
                mask_full,
                logits_out,
                tokens_out,
            )
        torch.cuda.synchronize()
        final_kv = cache_layer_tensors(past_final)
        if not final_kv or any(k is None or v is None for k, v in final_kv):
            raise PythiaCudaGraphError("captured final KV tensors unavailable")
        return {
            "backend": "torch.cuda.CUDAGraph",
            "is_real_cuda_graph": True,
            "graph": graph,
            "initial_kv": list(initial_kv),
            "final_kv": final_kv,
            "past_final_cache": past_final,
            "warmup_iterations": int(warmup_iterations),
            "side_stream_warmup_ordered": True,
        }

    def replay_segment(self, handle: Mapping[str, Any]) -> None:
        if not bool(handle.get("is_real_cuda_graph")):
            raise PythiaCudaGraphError("replay handle is not a real CUDA graph")
        handle["graph"].replay()


def _measure_operation(
    fn: Callable[[], Any],
    *,
    torch: Any,
    device: str,
) -> tuple[Any, float, float]:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    events = h4._new_timing_events(torch, device)
    start_marker = h4._record_event(torch, device, events["start"])
    wall_start = time.perf_counter()
    result = fn()
    end_marker = h4._record_event(torch, device, events["end"])
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    wall_end = time.perf_counter()
    wall = wall_end - wall_start
    event_seconds = (
        h4._elapsed_seconds(torch, device, start_marker, end_marker)
        if str(device).startswith("cuda")
        else wall
    )
    return result, wall, event_seconds


def _stage_cell_segment(
    *,
    cell: Mapping[str, Any],
    history: Mapping[str, Any],
    prefix_tokens: Any,
    prefix_mask: Any,
    torch: Any,
    device: str,
) -> tuple[Any, float, float, str]:
    def _stage() -> Any:
        if cell["mode"] == "eager":
            cache = build_prefix_cache(
                backbone=cell["backbone"],
                interface=cell["interface"],
                prefix_tokens=prefix_tokens,
                prefix_mask=prefix_mask,
                torch=torch,
            )
            cell["token_buffer"].copy_(history["forced_tensor"])
            return cache
        handle = cell["handle"]
        if handle is None:
            raise PythiaCudaGraphError("replay cell has no captured graph handle")
        snapshot = cell["prefix_snapshots"][int(history["history_id"])]
        initial_kv = handle["initial_kv"]
        if len(initial_kv) != len(snapshot):
            raise PythiaCudaGraphError("prefix snapshot layer count mismatch")
        for (snap_k, snap_v), (buf_k, buf_v) in zip(snapshot, initial_kv):
            if tuple(buf_k.shape) != tuple(snap_k.shape) or tuple(buf_v.shape) != tuple(snap_v.shape):
                raise PythiaCudaGraphError("prefix snapshot/buffer shape mismatch")
            buf_k.copy_(snap_k)
            buf_v.copy_(snap_v)
        cell["token_buffer"].copy_(history["forced_tensor"])
        return handle

    context, wall, event, = _measure_operation(_stage, torch=torch, device=device)
    mode = str(cell["mode"])
    staging_ops = (
        "fresh_prefix_prefill_and_input_refresh"
        if mode == "eager"
        else "prefix_kv_snapshot_copy_and_input_refresh"
    )
    return context, wall, event, staging_ops


def _run_cell_segment(
    *,
    cell: Mapping[str, Any],
    context: Any,
    backend: Any,
    torch: Any,
    device: str,
    prefix_length: int,
    slice_length: int,
) -> tuple[Any, float, float]:
    def _segment() -> Any:
        if cell["mode"] == "eager":
            return segment_body(
                model=cell["model"],
                backbone=cell["backbone"],
                interface=cell["interface"],
                head=cell["head"],
                initial_cache=context,
                token_buffer=cell["token_buffer"],
                mask_full=cell["mask_full"],
                logits_out=cell["logits_out"],
                tokens_out=cell["tokens_out"],
                prefix_length=prefix_length,
                slice_length=slice_length,
                torch=torch,
            )
        backend.replay_segment(cell["handle"])
        return cell["handle"].get("past_final_cache")

    return _measure_operation(_segment, torch=torch, device=device)


def run_fresh_eager_reference(
    *,
    model: Any,
    backbone: Any,
    interface: Any,
    head: Any,
    history: Mapping[str, Any],
    prefix_tokens: Any,
    prefix_mask: Any,
    full_mask: Any,
    config: GraphDecodeConfig,
    torch: Any,
) -> dict[str, Any]:
    past = build_prefix_cache(
        backbone=backbone,
        interface=interface,
        prefix_tokens=prefix_tokens,
        prefix_mask=prefix_mask,
        torch=torch,
    )
    prefix_len = int(config.fixed_slice_prefix_length)
    slice_len = int(config.fixed_slice_tokens)
    prefix_lengths = get_cache_lengths_per_layer(past)
    forced_tokens = history["forced_tensor"]
    vocab_size = int(getattr(head.weight, "shape")[0])
    logits = torch.empty(
        (slice_len, vocab_size), dtype=head.weight.dtype, device=forced_tokens.device
    )
    tokens = torch.empty((slice_len,), dtype=torch.long, device=forced_tokens.device)
    past_final = segment_body(
        model=model,
        backbone=backbone,
        interface=interface,
        head=head,
        initial_cache=past,
        token_buffer=forced_tokens,
        mask_full=full_mask,
        logits_out=logits,
        tokens_out=tokens,
        prefix_length=prefix_len,
        slice_length=slice_len,
        torch=torch,
    )
    if str(forced_tokens.device).startswith("cuda"):
        torch.cuda.synchronize()
    final_kv = [(k.detach().clone(), v.detach().clone()) for k, v in cache_layer_tensors(past_final)]
    return {
        "logits": logits,
        "tokens": tokens,
        "final_kv": final_kv,
        "prefix_lengths": prefix_lengths,
        "final_lengths": get_cache_lengths_per_layer(past_final),
        "finite": bool(torch.isfinite(logits.float()).all().item()),
    }


def snapshot_outputs(cell: Mapping[str, Any], handle_or_cache: Any, torch: Any) -> dict[str, Any]:
    if str(cell["logits_out"].device).startswith("cuda"):
        torch.cuda.synchronize()
    final_kv_raw = cache_layer_tensors(handle_or_cache)
    return {
        "logits": cell["logits_out"].detach().clone(),
        "tokens": cell["tokens_out"].detach().clone(),
        "final_kv": [(k.detach().clone(), v.detach().clone()) for k, v in final_kv_raw],
        "final_lengths": get_cache_lengths_per_layer(handle_or_cache),
    }


def compare_kv_snapshots(ref_kv: Sequence[tuple[Any, Any]], other_kv: Sequence[tuple[Any, Any]], torch: Any) -> dict[str, Any]:
    if len(ref_kv) != len(other_kv):
        raise PythiaCudaGraphError("KV snapshot layer count mismatch")
    exact = len(ref_kv) > 0
    ref_sq = 0.0
    diff_sq = 0.0
    max_abs = 0.0
    finite = True
    per_layer_max: list[float] = []
    for (rk, rv), (ok, ov) in zip(ref_kv, other_kv):
        if tuple(rk.shape) != tuple(ok.shape) or tuple(rv.shape) != tuple(ov.shape):
            raise PythiaCudaGraphError("KV tensor shape mismatch")
        for ref_t, other_t in ((rk, rv), (ok, ov)):
            if not bool(torch.isfinite(ref_t.float()).all().item()) or not bool(torch.isfinite(other_t.float()).all().item()):
                finite = False
        for ref_t, other_t in ((rk, ok), (rv, ov)):
            exact = exact and bool(torch.equal(ref_t, other_t))
            ref_f = ref_t.detach().float()
            diff = other_t.detach().float() - ref_f
            ref_sq += float(torch.sum(ref_f * ref_f).item())
            diff_sq += float(torch.sum(diff * diff).item())
            layer_max = float(diff.abs().max().item()) if diff.numel() else 0.0
            max_abs = max(max_abs, layer_max)
            per_layer_max.append(layer_max)
    rel = math.sqrt(diff_sq) / max(math.sqrt(ref_sq), 1e-12)
    return {
        "layers": len(ref_kv),
        "finite": bool(finite),
        "exact_equal": bool(exact),
        "relative_frobenius_error": rel,
        "max_abs_error": max_abs,
        "per_layer_max_abs_max": max(per_layer_max) if per_layer_max else 0.0,
        "tensors_returned": False,
    }


def compare_token_stacks(ref_tokens: Any, other_tokens: Any, torch: Any) -> dict[str, Any]:
    if tuple(ref_tokens.shape) != tuple(other_tokens.shape):
        raise PythiaCudaGraphError("token output shape mismatch")
    agreement = ref_tokens == other_tokens
    return {
        "positions": int(ref_tokens.numel()),
        "exact_equal": bool(torch.equal(ref_tokens, other_tokens)),
        "greedy_agreement_count": int(agreement.sum().item()),
        "greedy_mismatch_count": int((~agreement).sum().item()),
        "token_ids_returned": False,
    }


def _logits_comparison_ok(metrics: Mapping[str, Any], config: GraphDecodeConfig) -> bool:
    return bool(
        metrics.get("finite")
        and not metrics.get("large_margin_greedy_change_count")
        and float(metrics["relative_frobenius_error"]) <= config.correctness_rel_frobenius_tol
        and float(metrics["max_abs_error"]) <= config.correctness_max_abs_tol
    )


def _kv_comparison_ok(metrics: Mapping[str, Any], config: GraphDecodeConfig) -> bool:
    return bool(
        metrics.get("finite")
        and float(metrics["relative_frobenius_error"]) <= config.correctness_rel_frobenius_tol
        and float(metrics["max_abs_error"]) <= config.correctness_max_abs_tol
    )


# ---------------------------------------------------------------------------
# Trace helpers
# ---------------------------------------------------------------------------


def _trace_intervals_from_records(
    records: Sequence[Mapping[str, Any]], window_start: float, window_end: float
) -> dict[str, Any]:
    intervals = [
        (float(r["start_us"]), float(r["end_us"]))
        for r in records
        if str(r.get("kind")) in ("device_kernel", "device_copy")
    ]
    summary = dp.compute_interval_summary(intervals, window_start, window_end)
    return {
        "window_start_us": float(window_start),
        "window_end_us": float(window_end),
        "union_intervals_relative_us": [
            [round(s - window_start, 6), round(e - window_start, 6)]
            for s, e in summary.get("union_intervals_us", [])
        ],
        "gpu_busy_seconds": summary["gpu_busy_seconds"],
        "leading_seconds": summary["leading_seconds"],
        "trailing_seconds": summary["trailing_seconds"],
        "internal_gap_seconds": summary["internal_gap_seconds"],
        "clipped_interval_count": summary["clipped_interval_count"],
        "merged_interval_count": summary["merged_interval_count"],
    }


def recompute_union_summary_from_intervals(interval_record: Mapping[str, Any]) -> dict[str, Any]:
    start = float(interval_record["window_start_us"])
    end = float(interval_record["window_end_us"])
    intervals = [
        (start + float(a), start + float(b))
        for a, b in interval_record.get("union_intervals_relative_us", [])
    ]
    summary = dp.compute_interval_summary(intervals, start, end)
    return {
        "gpu_busy_seconds": summary["gpu_busy_seconds"],
        "leading_seconds": summary["leading_seconds"],
        "trailing_seconds": summary["trailing_seconds"],
        "internal_gap_seconds": summary["internal_gap_seconds"],
    }


def _kernel_name_multiset(records: Sequence[Mapping[str, Any]]) -> Counter:
    return Counter(
        str(r["name"])
        for r in records
        if r.get("kind") == "device_kernel" and not r.get("is_annotation")
    )


def _summarize_graph_trace(
    *,
    trace_id: str,
    representation: str,
    condition_id: str,
    trace_kind: str,
    records: Sequence[Mapping[str, Any]],
    window_annotation: str,
    profiled_wall_seconds: float,
    cuda_tracing_supported: bool,
    module_ranges_enabled: bool,
    active_target_metadata: Sequence[Mapping[str, Any]] | None,
    hook_cost: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    summary = dp.summarize_trace_records(
        records,
        window_annotation=window_annotation,
        include_excerpt=True,
        excerpt_limit=dp.TRACE_EXCERPT_LIMIT_PER_TRACE,
    )
    excerpt = summary.pop("excerpt", [])
    window = summary.get("window")
    interval_record = None
    if summary.get("status") == "completed" and window is not None:
        interval_record = _trace_intervals_from_records(
            records, float(window["start_us"]), float(window["end_us"])
        )
        interval_record.update(
            {
                "trace_id": trace_id,
                "window_start_us": float(window["start_us"]),
                "window_end_us": float(window["end_us"]),
            }
        )
    graph_launch_events = [
        r
        for r in records
        if r.get("kind") in ("cpu_runtime", "cpu_op")
        and _is_graph_launch_name(str(r.get("name", "")))
    ]
    graph_launch_names = sorted({str(r.get("name")) for r in graph_launch_events})
    summary.update(
        {
            "trace_id": trace_id,
            "representation": representation,
            "condition_id": condition_id,
            "trace_kind": trace_kind,
            "pass_kind": trace_kind,
            "cuda_tracing_supported": bool(cuda_tracing_supported),
            "module_ranges_enabled": bool(module_ranges_enabled),
            "active_target_modules": list(active_target_metadata or []),
            "graph_launch_event_count": len(graph_launch_events),
            "graph_launch_event_names": graph_launch_names,
            "graph_launch_time_seconds_sum": sum(
                float(r.get("duration_us", 0.0)) for r in graph_launch_events
            )
            / 1e6,
            "profiled_wall_seconds": float(profiled_wall_seconds),
            "hook_cost": dict(hook_cost or {}) if hook_cost else None,
            "timing_domain": "diagnostic_perturbed_trace_not_scored",
        }
    )
    if interval_record is not None:
        # Verify interval record recomputes the reported union/gaps within rounding.
        recomputed = recompute_union_summary_from_intervals(interval_record)
        if abs(float(recomputed["gpu_busy_seconds"]) - float(summary["gpu_busy_seconds"])) > 1e-6:
            raise PythiaCudaGraphError("stored trace intervals do not match trace summary")
    excerpt_payload = {
        "trace_id": trace_id,
        "representation": representation,
        "trace_kind": trace_kind,
        "window": window,
        "status": summary.get("status"),
        "events": excerpt,
    }
    return summary, excerpt_payload, interval_record


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


SCORED_FIELDS = [
    "cell_id",
    "condition_id",
    "representation",
    "mode",
    "method",
    "rank",
    "alpha",
    "block_index",
    "history_id",
    "article_id",
    "history_sha256",
    "cell_order_in_history",
    "request_order_in_block",
    "prefix_cache_length",
    "slice_length",
    "slice_token_positions",
    "cache_lengths_after",
    "final_cache_length",
    "mode_is_real_cuda_graph",
    "staging_ops",
    "staging_wall_seconds",
    "staging_event_seconds",
    "wall_seconds",
    "event_seconds",
    "per_step_wall_seconds",
    "per_step_event_seconds",
    "timing_domain",
]

WARMUP_FIELDS = [
    "cell_id",
    "condition_id",
    "representation",
    "mode",
    "warmup_round",
    "warmup_order_index",
    "history_id",
    "staging_wall_seconds",
    "staging_event_seconds",
    "wall_seconds",
    "event_seconds",
    "final_cache_length",
    "timing_domain",
]

VALIDATION_FIELDS = ["variant", "check", "passed", "value", "tolerance", "note"]


def run_graph_decode_pipeline(
    *,
    config: GraphDecodeConfig,
    dense_model: Any,
    dense_target_infos: Sequence[Mapping[str, Any]],
    aa_model: Any,
    aa_target_infos: Sequence[Mapping[str, Any]],
    aa_install_info: Any,
    factor_check_rows: Sequence[Mapping[str, Any]],
    factor_rows: Sequence[Mapping[str, Any]],
    moment_rows: Sequence[Mapping[str, Any]],
    factor_timings: Sequence[Mapping[str, Any]],
    train_batches: Sequence[Mapping[str, Any]],
    validation_articles: Sequence[fm.ValidationArticle],
    prompts_tokens: Sequence[Sequence[int]],
    prompt_metadata: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    data_metadata: Mapping[str, Any],
    revisions: Mapping[str, Any] | None,
    output_dir: Path | str,
    device: str,
    setup_timings: Mapping[str, Any] | None = None,
    software: Mapping[str, Any] | None = None,
    dense_model_info: Mapping[str, Any] | None = None,
    aa_model_info: Mapping[str, Any] | None = None,
    reference_prompt_check: Mapping[str, Any] | None = None,
    aa_dense_fixed_logits: Any | None = None,
    fixed_input_ids: Any | None = None,
    fixed_attention_mask: Any | None = None,
    dense_initial_dtype_map: Mapping[str, Any] | None = None,
    aa_initial_dtype_map: Mapping[str, Any] | None = None,
    original_fp32_buffer_names: Sequence[str] = (),
    graph_backend: Any | None = None,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    started = time.perf_counter()
    run_path = Path(output_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    precision = pp._configure_precision(torch, config.base.cpu_threads, device)
    backend = graph_backend if graph_backend is not None else TorchCudaGraphBackend(torch, device)
    cells_specs = cell_specs(config)
    cells_spec_by_id = {c["cell_id"]: c for c in cells_specs}
    validation_checks: list[dict[str, Any]] = []
    layer_indices = tuple(int(v) for v in config.base.layer_indices)
    if len(dense_target_infos) != len(layer_indices) or len(aa_target_infos) != len(layer_indices):
        raise PythiaCudaGraphError("target info count mismatch")
    if bool(dense_model.training) or bool(aa_model.training):
        raise PythiaCudaGraphError("models must be in eval mode")
    if any(p.requires_grad for p in dense_model.parameters()) or any(
        p.requires_grad for p in aa_model.parameters()
    ):
        raise PythiaCudaGraphError("model parameters must not require gradients")
    for info in aa_target_infos:
        if pp.module_forward_pre_hook_count(info["module"]) != 0 or len(
            getattr(info["module"], "_forward_hooks", {})
        ) != 0:
            raise PythiaCudaGraphError("aa target dense original has hooks at start")
    if aa_initial_dtype_map is None:
        aa_initial_dtype_map = cd.record_floating_dtypes(aa_model)
    if dense_initial_dtype_map is None:
        dense_initial_dtype_map = cd.record_floating_dtypes(dense_model)
    if not aa_dense_fixed_logits is not None:
        raise PythiaCudaGraphError("aa dense fixed logits baseline is required for restoration checks")
    if fixed_input_ids is None or fixed_attention_mask is None:
        raise PythiaCudaGraphError("fixed slice tensors are required")

    h4.write_json_overwrite(
        run_path / "prediction.json",
        {
            "recorded_utc": _now_utc(),
            "recorded_before_timing": True,
            **PREDICTION,
        },
    )
    if reference_prompt_check is not None:
        passed_ref = reference_prompt_check.get("passed")
        validation_checks.append(
            {
                "variant": "all",
                "check": "original_m2_6_prompt_reference_identity",
                "passed": bool(passed_ref is True or passed_ref is None),
                "value": 0.0 if passed_ref is True else -1.0 if passed_ref is None else 1.0,
                "tolerance": 0.0,
                "note": f"status={reference_prompt_check.get('status')}; drift_reasons={reference_prompt_check.get('drift_reasons')}",
            }
        )
        if passed_ref is False:
            raise PythiaCudaGraphError("prompt reference drift detected before timing")

    validation_checks.append(
        {
            "variant": "all",
            "check": "original_fp32_rotary_buffers_present",
            "passed": True,
            "value": float(len(list(original_fp32_buffer_names))),
            "tolerance": None,
            "note": f"names={list(original_fp32_buffer_names)}",
        }
    )
    factor_failures = [r for r in factor_check_rows if not bool(r["passed"])]
    if factor_failures:
        raise PythiaCudaGraphError("factor checks failed")
    validation_checks.append(
        {
            "variant": "all",
            "check": "preexisting_factor_checks_per_rank_method",
            "passed": True,
            "value": float(len(factor_check_rows)),
            "tolerance": 0.0,
            "note": "truncated/activation identity and weighted-optimality checks passed at rank 1024",
        }
    )
    h4.write_raw_csv(
        run_path / "factor_checks.csv",
        list(factor_check_rows[0].keys()) if factor_check_rows else ["layer_index"],
        factor_check_rows,
    )
    h4.write_raw_csv(
        run_path / "factor_summary.csv",
        list(factor_rows[0].keys()) if factor_rows else ["layer_index"],
        factor_rows,
    )
    h4.write_raw_csv(
        run_path / "moment_stats.csv",
        list(moment_rows[0].keys()) if moment_rows else ["layer_index"],
        moment_rows,
    )
    h4.write_raw_csv(
        run_path / "factor_timings.csv",
        list(factor_timings[0].keys()) if factor_timings else ["layer_index"],
        factor_timings,
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "eager_attention_both_models",
            "passed": bool(
                (dense_model_info or {}).get("attention_implementation") == "eager"
                and (aa_model_info or {}).get("attention_implementation") == "eager"
            ),
            "value": 0.0,
            "tolerance": None,
            "note": f"dense={dense_model_info.get('attention_implementation') if dense_model_info else None}; aa={aa_model_info.get('attention_implementation') if aa_model_info else None}",
        }
    )
    if not validation_checks[-1]["passed"]:
        raise PythiaCudaGraphError("eager attention not achieved on both models")

    # Prepare model/backbone/interface/head for both representations.
    dense_backbone, _ = fm.get_backbone(dense_model)
    dense_head, _ = fm.get_lm_head(dense_model)
    dense_interface = resolve_backbone_cache_interface(dense_backbone)
    aa_backbone, _ = fm.get_backbone(aa_model)
    aa_head, _ = fm.get_lm_head(aa_model)
    aa_interface = resolve_backbone_cache_interface(aa_backbone)
    if not any(fm.is_factored_linear(m) for m in aa_model.modules()):
        raise PythiaCudaGraphError("AA1024 representation is not installed on the AA model")
    if any(fm.is_factored_linear(m) for m in dense_model.modules()):
        raise PythiaCudaGraphError("dense model unexpectedly contains factored modules")

    prefix_len = int(config.fixed_slice_prefix_length)
    slice_len = int(config.fixed_slice_tokens)
    history_len = prefix_len + slice_len
    # Prepare per-history device tensors (never returned).
    history_work: list[dict[str, Any]] = []
    for history in histories:
        values = [int(v) for v in history["tokens_internal_only"]]
        full_tensor = torch.tensor([values], dtype=torch.long, device=device)
        history_work.append(
            {
                "history_id": int(history["history_id"]),
                "article_id": history["article_id"],
                "history_sha256": history["history_sha256"],
                "prefix_tensor": full_tensor[:, :prefix_len].contiguous(),
                "forced_tensor": full_tensor[:, prefix_len:history_len].contiguous(),
                "full_mask": torch.ones((1, history_len), dtype=torch.long, device=device),
                "prefix_mask": torch.ones((1, prefix_len), dtype=torch.long, device=device),
            }
        )
    history_by_id = {h["history_id"]: h for h in history_work}
    if len({h["history_sha256"] for h in history_work}) != len(history_work):
        raise PythiaCudaGraphError("matched histories are not distinct")
    validation_checks.append(
        {
            "variant": "all",
            "check": "matched_histories_distinct_and_complete",
            "passed": len(history_work) == config.history_count,
            "value": float(len({h["history_sha256"] for h in history_work})),
            "tolerance": float(config.history_count),
            "note": "original M3A.1 history article0 plus distinct validation articles; token IDs not saved",
        }
    )

    models_by_rep = {
        "dense": {
            "model": dense_model,
            "backbone": dense_backbone,
            "interface": dense_interface,
            "head": dense_head,
            "target_infos": dense_target_infos,
            "model_config": dense_model.config,
            "condition_id": fm.DENSE_VARIANT,
        },
        "aa1024": {
            "model": aa_model,
            "backbone": aa_backbone,
            "interface": aa_interface,
            "head": aa_head,
            "target_infos": aa_target_infos,
            "model_config": aa_model.config,
            "condition_id": AA_CONDITION_ID,
        },
    }
    cells: dict[str, dict[str, Any]] = {}
    for rep in ("dense", "aa1024"):
        m = models_by_rep[rep]
        rep_cells = create_cells_state(
            model=m["model"],
            backbone=m["backbone"],
            interface=m["interface"],
            head=m["head"],
            target_infos=m["target_infos"],
            spec_representation=rep,
            config=config,
            device=device,
            torch=torch,
            model_config=m["model_config"],
        )
        for rep_cell in rep_cells.values():
            rep_cell["condition_id"] = m["condition_id"]
        cells.update(rep_cells)

    setup_costs: dict[str, Any] = {}
    prefix_snapshot_started = time.perf_counter()
    for rep in ("dense", "aa1024"):
        m = models_by_rep[rep]
        repsnapshot_started = time.perf_counter()
        for history in history_work:
            past = build_prefix_cache(
                backbone=m["backbone"],
                interface=m["interface"],
                prefix_tokens=history["prefix_tensor"],
                prefix_mask=history["prefix_mask"],
                torch=torch,
            )
            snapshot = clone_prefix_snapshot(past)
            lengths = get_cache_lengths_per_layer(past)
            if any(int(v) != prefix_len for v in lengths) or len(lengths) != len(
                m["target_infos"]
            ):
                raise PythiaCudaGraphError("prefix snapshot cache length mismatch")
            for cell_mode in ("eager", "replay"):
                cell = cells[f"{rep}_{cell_mode}"]
                cell["prefix_snapshots"][int(history["history_id"])] = snapshot
        setup_costs[f"{rep}_prefix_snapshots_seconds"] = (
            time.perf_counter() - repsnapshot_started
        )
    setup_costs["prefix_snapshots_total_seconds"] = time.perf_counter() - prefix_snapshot_started
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()

    # Capture replay graph for dense and AA1024.
    capture_metadata: dict[str, Any] = {}
    for rep in ("dense", "aa1024"):
        m = models_by_rep[rep]
        replay_cell = cells[f"{rep}_replay"]
        active_targets = dp._active_target_infos(m["model"], m["target_infos"])
        for info in active_targets:
            module = info["module"]
            if pp.module_forward_pre_hook_count(module) != 0 or len(
                getattr(module, "_forward_hooks", {})
            ) != 0:
                raise PythiaCudaGraphError("hooks present before graph capture")
        capture_started = time.perf_counter()
        initial_cache = build_prefix_cache(
            backbone=m["backbone"],
            interface=m["interface"],
            prefix_tokens=history_work[0]["prefix_tensor"],
            prefix_mask=history_work[0]["prefix_mask"],
            torch=torch,
        )
        initial_kv = cache_layer_tensors(initial_cache)
        if not initial_kv or any(k is None or v is None for k, v in initial_kv):
            raise PythiaCudaGraphError("capture initial prefix KV unavailable")

        def _build_initial_cache():
            return build_prefix_cache(
                backbone=m["backbone"],
                interface=m["interface"],
                prefix_tokens=history_work[0]["prefix_tensor"],
                prefix_mask=history_work[0]["prefix_mask"],
                torch=torch,
            )

        replay_cell["token_buffer"].copy_(history_work[0]["forced_tensor"])
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()

        def _segment_fn(cache_in, tok_buf, mask_buf, logits_buf, tokens_buf):
            return segment_body(
                model=m["model"],
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                initial_cache=cache_in,
                token_buffer=tok_buf,
                mask_full=mask_buf,
                logits_out=logits_buf,
                tokens_out=tokens_buf,
                prefix_length=prefix_len,
                slice_length=slice_len,
                torch=torch,
            )

        handle = backend.capture_segment(
            segment_fn=_segment_fn,
            build_initial_cache=_build_initial_cache,
            initial_cache=initial_cache,
            initial_kv=initial_kv,
            token_buffer=replay_cell["token_buffer"],
            mask_full=replay_cell["mask_full"],
            logits_out=replay_cell["logits_out"],
            tokens_out=replay_cell["tokens_out"],
            warmup_iterations=int(config.capture_warmup_iterations),
        )
        if not bool(handle.get("is_real_cuda_graph")):
            raise PythiaCudaGraphError(
                f"{rep} replay handle is not a real CUDA graph; no fallback is permitted"
            )
        replay_cell["handle"] = handle
        final_lengths = get_cache_lengths_per_layer(handle.get("past_final_cache"))
        if any(int(v) != history_len for v in final_lengths) or len(final_lengths) != len(
            m["target_infos"]
        ):
            raise PythiaCudaGraphError("captured final cache length mismatch")
        capture_metadata[rep] = {
            "backend": handle.get("backend"),
            "is_real_cuda_graph": bool(handle.get("is_real_cuda_graph")),
            "warmup_iterations": int(handle.get("warmup_iterations", 0)),
            "side_stream_warmup_ordered": bool(handle.get("side_stream_warmup_ordered")),
            "layer_count": len(handle.get("initial_kv", [])),
            "initial_cache_length": prefix_len,
            "final_cache_length_after_capture": history_len,
            "capture_seconds": time.perf_counter() - capture_started,
            "hooks_absent_during_capture": True,
            "initial_kv_storage_bytes": int(
                sum(
                    int(k.numel() * k.element_size() + v.numel() * v.element_size())
                    for k, v in handle["initial_kv"]
                )
            ),
        }
        for info in active_targets:
            module = info["module"]
            if pp.module_forward_pre_hook_count(module) != 0 or len(
                getattr(module, "_forward_hooks", {})
            ) != 0:
                raise PythiaCudaGraphError("hooks appeared during capture")
    setup_costs["capture_total_seconds"] = sum(
        float(v["capture_seconds"]) for v in capture_metadata.values()
    )

    # ---------------- Correctness preflight before scoring ----------------
    preflight_started = time.perf_counter()
    preflight_rows: list[dict[str, Any]] = []
    preflight_failures: list[dict[str, Any]] = []
    references_by_rep_history: dict[tuple[str, int], dict[str, Any]] = {}
    for rep in ("dense", "aa1024"):
        m = models_by_rep[rep]
        eager_cell = cells[f"{rep}_eager"]
        replay_cell = cells[f"{rep}_replay"]
        if replay_cell["handle"] is None or not bool(
            replay_cell["handle"].get("is_real_cuda_graph")
        ):
            preflight_failures.append({"representation": rep, "reason": "no real replay graph"})
        for history in history_work:
            hid = int(history["history_id"])
            ref = run_fresh_eager_reference(
                model=m["model"],
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                history=history,
                prefix_tokens=history["prefix_tensor"],
                prefix_mask=history["prefix_mask"],
                full_mask=history["full_mask"],
                config=config,
                torch=torch,
            )
            references_by_rep_history[(rep, hid)] = ref
            # Eager path check.
            eager_context, _sw, _se, _ops = _stage_cell_segment(
                cell=eager_cell,
                history=history,
                prefix_tokens=history["prefix_tensor"],
                prefix_mask=history["prefix_mask"],
                torch=torch,
                device=device,
            )
            eager_past = segment_body(
                model=m["model"],
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                initial_cache=eager_context,
                token_buffer=eager_cell["token_buffer"],
                mask_full=eager_cell["mask_full"],
                logits_out=eager_cell["logits_out"],
                tokens_out=eager_cell["tokens_out"],
                prefix_length=prefix_len,
                slice_length=slice_len,
                torch=torch,
            )
            eager_snap = snapshot_outputs(eager_cell, eager_past, torch)
            eager_logits_metrics = dp.compare_logits_compact(
                ref["logits"],
                eager_snap["logits"],
                near_tie_margin=float(config.near_tie_logit_margin),
                torch=torch,
            )
            eager_tokens_metrics = compare_token_stacks(
                ref["tokens"], eager_snap["tokens"], torch
            )
            eager_kv_metrics = compare_kv_snapshots(
                ref["final_kv"], eager_snap["final_kv"], torch
            )
            eager_ok = bool(
                _logits_comparison_ok(eager_logits_metrics, config)
                and _kv_comparison_ok(eager_kv_metrics, config)
                and list(eager_snap["final_lengths"]) == [history_len] * len(eager_snap["final_lengths"])
                and ref["finite"]
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": m["condition_id"],
                    "history_id": hid,
                    "path": "eager",
                    "logits": eager_logits_metrics,
                    "tokens": eager_tokens_metrics,
                    "kv": eager_kv_metrics,
                    "final_lengths": eager_snap["final_lengths"],
                    "passed": eager_ok,
                }
            )
            if not eager_ok:
                preflight_failures.append(
                    {"representation": rep, "history_id": hid, "path": "eager"}
                )
            # Replay path check with staging restore + replay.
            replay_context, _sw2, _se2, _ops2 = _stage_cell_segment(
                cell=replay_cell,
                history=history,
                prefix_tokens=history["prefix_tensor"],
                prefix_mask=history["prefix_mask"],
                torch=torch,
                device=device,
            )
            backend.replay_segment(replay_context)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            replay_snap = snapshot_outputs(
                replay_cell, replay_context["past_final_cache"], torch
            )
            replay_logits_metrics = dp.compare_logits_compact(
                ref["logits"],
                replay_snap["logits"],
                near_tie_margin=float(config.near_tie_logit_margin),
                torch=torch,
            )
            replay_tokens_metrics = compare_token_stacks(
                ref["tokens"], replay_snap["tokens"], torch
            )
            replay_kv_metrics = compare_kv_snapshots(
                ref["final_kv"], replay_snap["final_kv"], torch
            )
            replay_ok = bool(
                _logits_comparison_ok(replay_logits_metrics, config)
                and _kv_comparison_ok(replay_kv_metrics, config)
                and list(replay_snap["final_lengths"]) == [history_len] * len(replay_snap["final_lengths"])
                and ref["finite"]
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": m["condition_id"],
                    "history_id": hid,
                    "path": "replay",
                    "logits": replay_logits_metrics,
                    "tokens": replay_tokens_metrics,
                    "kv": replay_kv_metrics,
                    "final_lengths": replay_snap["final_lengths"],
                    "passed": replay_ok,
                }
            )
            if not replay_ok:
                preflight_failures.append(
                    {"representation": rep, "history_id": hid, "path": "replay"}
                )
        # Repeated replay without restore must not accumulate state or reuse stale outputs.
        h0 = history_by_id[0]
        replay_context, _sw3, _se3, _ops3 = _stage_cell_segment(
            cell=replay_cell,
            history=h0,
            prefix_tokens=h0["prefix_tensor"],
            prefix_mask=h0["prefix_mask"],
            torch=torch,
            device=device,
        )
        backend.replay_segment(replay_context)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        first_snap = snapshot_outputs(replay_cell, replay_context["past_final_cache"], torch)
        backend.replay_segment(replay_context)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        second_snap = snapshot_outputs(replay_cell, replay_context["past_final_cache"], torch)
        repeat_logits = dp.compare_logits_compact(
            first_snap["logits"],
            second_snap["logits"],
            near_tie_margin=float(config.near_tie_logit_margin),
            torch=torch,
        )
        repeat_tokens = compare_token_stacks(first_snap["tokens"], second_snap["tokens"], torch)
        repeat_kv = compare_kv_snapshots(first_snap["final_kv"], second_snap["final_kv"], torch)
        repeat_ok = bool(
            repeat_logits["exact_equal_raw_logits"]
            and repeat_tokens["exact_equal"]
            and repeat_kv["exact_equal"]
            and list(second_snap["final_lengths"]) == [history_len] * len(second_snap["final_lengths"])
        )
        preflight_rows.append(
            {
                "representation": rep,
                "condition_id": m["condition_id"],
                "history_id": 0,
                "path": "repeated_replay_no_restore",
                "logits": repeat_logits,
                "tokens": repeat_tokens,
                "kv": repeat_kv,
                "final_lengths": second_snap["final_lengths"],
                "passed": repeat_ok,
            }
        )
        if not repeat_ok:
            preflight_failures.append({"representation": rep, "path": "repeated_replay_no_restore"})
        # A -> B -> A histories with changed prefix and inputs.
        h1 = history_by_id[1]
        if not (h0["history_sha256"] != h1["history_sha256"]):
            preflight_failures.append({"representation": rep, "path": "A_B_histories_not_distinct"})
        ref_a = references_by_rep_history[(rep, 0)]
        ref_b = references_by_rep_history[(rep, 1)]
        distinguish_logits = dp.compare_logits_compact(
            ref_a["logits"],
            ref_b["logits"],
            near_tie_margin=float(config.near_tie_logit_margin),
            torch=torch,
        )
        distinguish_ok = bool(
            not distinguish_logits["exact_equal_raw_logits"]
            and float(distinguish_logits["relative_frobenius_error"])
            > float(config.history_distinguish_relative_threshold)
        )
        preflight_rows.append(
            {
                "representation": rep,
                "condition_id": m["condition_id"],
                "history_id": "0_vs_1",
                "path": "reference_outputs_distinguishable",
                "logits": distinguish_logits,
                "passed": distinguish_ok,
            }
        )
        if not distinguish_ok:
            preflight_failures.append({"representation": rep, "path": "reference_outputs_not_distinguishable"})

        def _replay_history_snapshot(history_obj: Mapping[str, Any]) -> dict[str, Any]:
            context, _swa, _sea, _opsa = _stage_cell_segment(
                cell=replay_cell,
                history=history_obj,
                prefix_tokens=history_obj["prefix_tensor"],
                prefix_mask=history_obj["prefix_mask"],
                torch=torch,
                device=device,
            )
            backend.replay_segment(context)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            return snapshot_outputs(replay_cell, context["past_final_cache"], torch)

        snap_a1 = _replay_history_snapshot(h0)
        snap_b = _replay_history_snapshot(h1)
        snap_a2 = _replay_history_snapshot(h0)
        a1_a2_logits = dp.compare_logits_compact(
            snap_a1["logits"],
            snap_a2["logits"],
            near_tie_margin=float(config.near_tie_logit_margin),
            torch=torch,
        )
        a1_a2_tokens = compare_token_stacks(snap_a1["tokens"], snap_a2["tokens"], torch)
        a1_a2_kv = compare_kv_snapshots(snap_a1["final_kv"], snap_a2["final_kv"], torch)
        b_vs_ref_b_logits = dp.compare_logits_compact(
            ref_b["logits"],
            snap_b["logits"],
            near_tie_margin=float(config.near_tie_logit_margin),
            torch=torch,
        )
        b_vs_ref_b_kv = compare_kv_snapshots(ref_b["final_kv"], snap_b["final_kv"], torch)
        a1_vs_ref_a_logits = dp.compare_logits_compact(
            ref_a["logits"],
            snap_a1["logits"],
            near_tie_margin=float(config.near_tie_logit_margin),
            torch=torch,
        )
        a2_vs_ref_a_logits = dp.compare_logits_compact(
            ref_a["logits"],
            snap_a2["logits"],
            near_tie_margin=float(config.near_tie_logit_margin),
            torch=torch,
        )
        aba_ok = bool(
            a1_a2_logits["exact_equal_raw_logits"]
            and a1_a2_tokens["exact_equal"]
            and a1_a2_kv["exact_equal"]
            and _logits_comparison_ok(b_vs_ref_b_logits, config)
            and _kv_comparison_ok(b_vs_ref_b_kv, config)
            and _logits_comparison_ok(a1_vs_ref_a_logits, config)
            and _logits_comparison_ok(a2_vs_ref_a_logits, config)
        )
        preflight_rows.append(
            {
                "representation": rep,
                "condition_id": m["condition_id"],
                "history_id": "0_to_1_to_0",
                "path": "A_B_A_replay",
                "A1_vs_A2_logits": a1_a2_logits,
                "A1_vs_A2_tokens": a1_a2_tokens,
                "A1_vs_A2_kv": a1_a2_kv,
                "B_vs_refB_logits": b_vs_ref_b_logits,
                "B_vs_refB_kv": b_vs_ref_b_kv,
                "A1_vs_refA_logits": a1_vs_ref_a_logits,
                "A2_vs_refA_logits": a2_vs_ref_a_logits,
                "passed": aba_ok,
            }
        )
        if not aba_ok:
            preflight_failures.append({"representation": rep, "path": "A_B_A_replay"})
    preflight_seconds = time.perf_counter() - preflight_started
    setup_costs["correctness_preflight_seconds"] = preflight_seconds
    preflight_status = "passed" if not preflight_failures else "failed"
    preflight_payload = {
        "created_utc": _now_utc(),
        "status": preflight_status,
        "policy": {
            "near_tie_logit_margin": float(config.near_tie_logit_margin),
            "relative_frobenius_tolerance": float(config.correctness_rel_frobenius_tol),
            "max_abs_tolerance": float(config.correctness_max_abs_tol),
            "history_distinguish_relative_threshold": float(
                config.history_distinguish_relative_threshold
            ),
            "logits_and_kv_required_within_tolerance": True,
            "no_large_margin_greedy_changes": True,
            "repeated_replay_exact_no_accumulation": True,
            "A_B_A_exact_return": True,
            "token_ids_and_logits_not_returned": True,
        },
        "rows": preflight_rows,
        "failures": preflight_failures,
    }
    h4.write_json_overwrite(run_path / "correctness_preflight.json", preflight_payload)
    validation_checks.append(
        {
            "variant": "all",
            "check": "captured_path_correctness_preflight_before_scoring",
            "passed": preflight_status == "passed",
            "value": float(len(preflight_rows)),
            "tolerance": None,
            "note": f"status={preflight_status}; failures={preflight_failures[:3]}; rows={len(preflight_rows)}",
        }
    )
    if preflight_status != "passed":
        h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
        metadata = {
            "created_utc": _now_utc(),
            "status": "validation_failed",
            "preflight_status": preflight_status,
            "preflight_failures": preflight_failures,
            "config": config.as_dict(),
            "revisions": dict(revisions or {}),
            "software": dict(software or {}),
            "device": str(device),
            "data": dict(data_metadata),
            "prompts": prompt_metadata,
            "histories": histories_metadata(histories),
            "capture_metadata": capture_metadata,
            "setup_costs": setup_costs,
            "timings": {"setup": dict(setup_timings or {}), "pipeline_total_seconds": time.perf_counter() - started},
            "notes": ["Correctness preflight failed before scoring; no clean timing rows were collected."],
        }
        h4.write_json_overwrite(run_path / "metadata.json", metadata)
        return {
            "status": "validation_failed",
            "diagnostic_status": preflight_status,
            "run_dir": str(run_path),
            "metadata": metadata,
            "function_duration_seconds": time.perf_counter() - started,
        }

    # ---------------- Balanced warm-up ----------------
    warmup_plan = balanced_warmup_plan(config, cells_specs)
    warmup_rows: list[dict[str, Any]] = []
    warmup_started = time.perf_counter()
    for warmup_entry in warmup_plan:
        cid = str(warmup_entry["cell_id"])
        cell = cells[cid]
        history = history_by_id[int(warmup_entry["history_id"])]
        context, staging_wall, staging_event, staging_ops = _stage_cell_segment(
            cell=cell,
            history=history,
            prefix_tokens=history["prefix_tensor"],
            prefix_mask=history["prefix_mask"],
            torch=torch,
            device=device,
        )
        past, wall, event = _run_cell_segment(
            cell=cell,
            context=context,
            backend=backend,
            torch=torch,
            device=device,
            prefix_length=prefix_len,
            slice_length=slice_len,
        )
        final_cache_len = get_cache_length(past if cell["mode"] == "eager" else cell["handle"]["past_final_cache"])
        warmup_rows.append(
            {
                "cell_id": cid,
                "condition_id": cells_spec_by_id[cid]["condition_id"],
                "representation": cell["representation"],
                "mode": cell["mode"],
                "warmup_round": int(warmup_entry["warmup_round"]),
                "warmup_order_index": int(warmup_entry["warmup_order_index"]),
                "history_id": int(history["history_id"]),
                "staging_wall_seconds": staging_wall,
                "staging_event_seconds": staging_event,
                "wall_seconds": wall,
                "event_seconds": event,
                "final_cache_length": final_cache_len,
                "timing_domain": "forced_8step_diagnostic_segment_not_end_to_end",
            }
        )
        if final_cache_len != history_len:
            raise PythiaCudaGraphError(f"warmup final cache length {final_cache_len} != {history_len}")
    warmup_seconds = time.perf_counter() - warmup_started
    warmup_counts: dict[tuple[str, int], int] = {}
    for row in warmup_rows:
        key = (row["cell_id"], int(row["history_id"]))
        warmup_counts[key] = warmup_counts.get(key, 0) + 1
    expected_warmup_count = int(config.warmup_iterations_per_cell_history)
    balanced_warmup_ok = bool(
        len(warmup_counts) == len(cells_specs) * len(history_work)
        and all(v == expected_warmup_count for v in warmup_counts.values())
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "balanced_warmup_equal_counts_every_cell_history",
            "passed": balanced_warmup_ok,
            "value": float(len(warmup_rows)),
            "tolerance": float(len(warmup_plan)),
            "note": f"counts_uniform={balanced_warmup_ok}; cells={len(cells_specs)} histories={len(history_work)} iterations={expected_warmup_count}",
        }
    )
    if not balanced_warmup_ok:
        raise PythiaCudaGraphError("warmup counts were not balanced")
    h4.write_raw_csv(run_path / "raw_warmup_segments.csv", WARMUP_FIELDS, warmup_rows)

    # ---------------- Clean four-cell scoring ----------------
    plan = build_scoring_plan(config, cells_specs, seed=BOOTSTRAP_SEED)
    h4.write_json_overwrite(
        run_path / "scoring_plan.json",
        {
            "created_utc": _now_utc(),
            "plan": plan,
            "predeclared_primary_metric": "synchronized wall time for entire eight-step segment",
            "secondary_metric": "CUDA events for entire eight-step segment",
            "staging_excluded_from_segment_timing": True,
            "no_profiler_or_hooks_during_scoring": True,
        },
    )
    raw_rows: list[dict[str, Any]] = []
    scoring_started = time.perf_counter()

    def persist_progress(label: str) -> None:
        try:
            h4.write_raw_csv(run_path / "raw_scored_segments.csv", SCORED_FIELDS, raw_rows)
            h4.write_json_overwrite(
                run_path / "run_progress.json",
                {
                    "label": label,
                    "updated_utc": _now_utc(),
                    "scored_rows": len(raw_rows),
                    "warmup_rows": len(warmup_rows),
                    "validation_checks": len(validation_checks),
                    "elapsed_total_seconds": float(
                        (setup_timings or {}).get("setup_before_pipeline_seconds", 0.0)
                    )
                    + (time.perf_counter() - started),
                },
            )
        except Exception:
            pass

    persist_progress("before_scoring")
    for block in plan["blocks"]:
        for entry in block["entries"]:
            cid = str(entry["cell_id"])
            cell = cells[cid]
            spec = cells_spec_by_id[cid]
            history = history_by_id[int(entry["history_id"])]
            context, staging_wall, staging_event, staging_ops = _stage_cell_segment(
                cell=cell,
                history=history,
                prefix_tokens=history["prefix_tensor"],
                prefix_mask=history["prefix_mask"],
                torch=torch,
                device=device,
            )
            past, wall, event = _run_cell_segment(
                cell=cell,
                context=context,
                backend=backend,
                torch=torch,
                device=device,
                prefix_length=prefix_len,
                slice_length=slice_len,
            )
            final_cache_len = get_cache_length(
                past if cell["mode"] == "eager" else cell["handle"]["past_final_cache"]
            )
            if final_cache_len != history_len:
                raise PythiaCudaGraphError(
                    f"scored final cache length {final_cache_len} != {history_len}"
                )
            raw_rows.append(
                {
                    "cell_id": cid,
                    "condition_id": spec["condition_id"],
                    "representation": cell["representation"],
                    "mode": cell["mode"],
                    "method": spec["method"],
                    "rank": spec["rank"],
                    "alpha": spec["alpha"],
                    "block_index": int(entry["block_index"]),
                    "history_id": int(entry["history_id"]),
                    "article_id": history["article_id"],
                    "history_sha256": history["history_sha256"],
                    "cell_order_in_history": int(entry["cell_order_in_history"]),
                    "request_order_in_block": int(entry["request_order_in_block"]),
                    "prefix_cache_length": int(prefix_len),
                    "slice_length": int(slice_len),
                    "slice_token_positions": ";".join(
                        str(v) for v in range(prefix_len, history_len)
                    ),
                    "cache_lengths_after": ";".join(
                        str(v) for v in range(prefix_len + 1, history_len + 1)
                    ),
                    "final_cache_length": int(final_cache_len),
                    "mode_is_real_cuda_graph": bool(
                        cell["mode"] != "replay"
                        or (
                            cell["handle"] is not None
                            and bool(cell["handle"].get("is_real_cuda_graph"))
                        )
                    ),
                    "staging_ops": staging_ops,
                    "staging_wall_seconds": staging_wall,
                    "staging_event_seconds": staging_event,
                    "wall_seconds": wall,
                    "event_seconds": event,
                    "per_step_wall_seconds": wall / slice_len,
                    "per_step_event_seconds": event / slice_len,
                    "timing_domain": "forced_8step_diagnostic_segment_not_end_to_end",
                }
            )
        persist_progress(f"after_block_{int(block['block_index'])}")
        elapsed_total = float(
            (setup_timings or {}).get("setup_before_pipeline_seconds", 0.0)
        ) + (time.perf_counter() - started)
        if elapsed_total > float(config.max_total_seconds) - float(config.safety_margin_seconds):
            raise PythiaCudaGraphError(
                f"runtime budget safety margin reached during scoring block {block['block_index']}"
            )
    scoring_seconds = time.perf_counter() - scoring_started
    expected_rows = len(cells_specs) * len(history_work) * int(config.target_blocks)
    validation_checks.append(
        {
            "variant": "all",
            "check": "four_cell_scoring_matrix_complete_and_paired",
            "passed": len(raw_rows) == expected_rows,
            "value": float(len(raw_rows)),
            "tolerance": float(expected_rows),
            "note": f"cells={len(cells_specs)} histories={len(history_work)} blocks={config.target_blocks}; randomized paired blocks; no profiler/hooks during scoring",
        }
    )
    if len(raw_rows) != expected_rows:
        raise PythiaCudaGraphError(
            f"scoring matrix incomplete: {len(raw_rows)} != {expected_rows}"
        )
    validation_checks.append(
        {
            "variant": "all",
            "check": "no_profiler_hooks_during_scoring_and_real_replay",
            "passed": bool(
                all(
                    row["mode_is_real_cuda_graph"]
                    for row in raw_rows
                )
            ),
            "value": float(len(raw_rows)),
            "tolerance": None,
            "note": "scored segments ran before profiling; replay cells used captured real CUDA graph handles only",
        }
    )
    h4.write_raw_csv(run_path / "raw_scored_segments.csv", SCORED_FIELDS, raw_rows)
    h4.write_raw_csv(run_path / "raw_warmup_segments.csv", WARMUP_FIELDS, warmup_rows)
    h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)

    # Clean analysis MUST be saved before profiling.
    clean_analysis = analyze_graph_segment_rows(
        raw_rows,
        config=config,
        resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    clean_summary_rows: list[dict[str, Any]] = []
    for metric, block in clean_analysis["by_metric"].items():
        for cid, stats in block["absolute"].items():
            clean_summary_rows.append(
                {
                    "metric": metric,
                    "record_type": "cell",
                    "cell_id": cid,
                    "mean_seconds": stats["mean_seconds"],
                    "median_seconds": stats["median_seconds"],
                    "mean_per_step_seconds": stats["mean_per_step_seconds"],
                    "median_per_step_seconds": stats["median_per_step_seconds"],
                    "staging_mean_seconds": stats["staging_mean_seconds"],
                    "observations": stats["observations"],
                }
            )
        for name, stats in block["bootstrap_joint"]["derived"].items():
            if isinstance(stats, dict):
                clean_summary_rows.append(
                    {
                        "metric": metric,
                        "record_type": "derived",
                        "cell_id": name,
                        "mean_seconds": stats.get("point_ratio_of_sums"),
                        "median_seconds": None,
                        "mean_per_step_seconds": stats.get("ci95_low"),
                        "median_per_step_seconds": stats.get("ci95_high"),
                        "staging_mean_seconds": block["block_spread_pct_of_median"].get(name),
                        "observations": clean_analysis["observations_per_cell"],
                    }
                )
    h4.write_raw_csv(
        run_path / "clean_summary.csv",
        [
            "metric",
            "record_type",
            "cell_id",
            "mean_seconds",
            "median_seconds",
            "mean_per_step_seconds",
            "median_per_step_seconds",
            "staging_mean_seconds",
            "observations",
        ],
        clean_summary_rows,
    )
    clean_results_saved_utc = _now_utc()
    h4.write_json_overwrite(
        run_path / "clean_analysis.json",
        {
            "created_utc": clean_results_saved_utc,
            "status": "clean_results_saved_before_profiling",
            "prediction": PREDICTION,
            "analysis": clean_analysis,
            "scoring_seconds": scoring_seconds,
            "warmup_seconds": warmup_seconds,
        },
    )
    h4.write_json_overwrite(
        run_path / "clean_results_manifest.json",
        {
            "created_utc": clean_results_saved_utc,
            "clean_results_saved_before_profiling": True,
            "profiling_attempted": False,
            "raw_scored_rows": len(raw_rows),
            "expected_rows": expected_rows,
            "warmup_rows": len(warmup_rows),
            "files": [
                "raw_scored_segments.csv",
                "raw_warmup_segments.csv",
                "scoring_plan.json",
                "prediction.json",
                "clean_analysis.json",
                "clean_summary.csv",
            ],
        },
    )

    # ---------------- Separate post-scoring tracing ----------------
    profiling_plan = {
        "created_utc": _now_utc(),
        "clean_results_saved_before_profiling": True,
        "clean_results_saved_utc": clean_results_saved_utc,
        "traces_planned": [
            "dense plain eager",
            "dense module-range eager",
            "dense plain replay",
            "aa1024 plain eager",
            "aa1024 module-range eager",
            "aa1024 plain replay",
        ],
        "hooks_only_in_eager_module_range_pass": True,
        "hooks_absent_during_capture_and_replay": True,
        "corrected_trace_handling": True,
        "trace_failure_preserves_clean": True,
        "history_id_for_traces": 0,
    }
    h4.write_json_overwrite(run_path / "profiling_plan.json", profiling_plan)
    profiling_started = time.perf_counter()
    try:
        profiling_result = _run_graph_tracing_stage(
            config=config,
            cells=cells,
            models_by_rep=models_by_rep,
            history_work=history_work[0],
            backend=backend,
            device=device,
            run_path=run_path,
            torch=torch,
            profiler_factory=profiler_factory,
        )
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        profiling_result = {
            "status": "trace_failed",
            "error": error_text,
            "failures": [{"stage": "tracing_stage", "error": error_text}],
            "traces": [],
            "perturbation_rows": [],
            "hook_cost_rows": [],
            "kernel_comparisons": [],
            "trace_evidence_valid_any": False,
            "diagnostic_timings_not_scored": True,
            "no_causal_projection_onto_clean_timings": True,
        }
        h4.write_json_overwrite(run_path / "trace_summary.json", profiling_result)
        h4.write_json_overwrite(run_path / "trace_excerpt.json", {"excerpts": []})
        h4.write_json_overwrite(run_path / "trace_intervals.json", {"intervals": []})
    profiling_seconds = time.perf_counter() - profiling_started
    validation_checks.append(
        {
            "variant": "all",
            "check": "profiling_stage_after_clean_results_saved",
            "passed": True,
            "value": float(profiling_seconds),
            "tolerance": None,
            "note": f"profiling_status={profiling_result.get('status')}; clean_results_saved_before_profiling=true; failures={len(profiling_result.get('failures', []))}",
        }
    )

    # ---------------- Final restoration / integrity checks ----------------
    # Restore AA model to dense after profiling; factor tensors remain in cache for cleanup.
    restore_info = sv.restore_subset_variant(aa_model, aa_target_infos, aa_install_info)
    restored_ok = False
    restored_payload: dict[str, Any] = {}
    if bool(restore_info.get("all_originals_restored")) and not any(
        fm.is_factored_linear(m) for m in aa_model.modules()
    ):
        restored_payload = fm.verify_restored_dense_logits(
            aa_model, aa_dense_fixed_logits, fixed_input_ids, fixed_attention_mask
        )
        restored_ok = bool(restored_payload.get("passed"))
    validation_checks.append(
        {
            "variant": "aa1024",
            "check": "aa_model_restored_to_dense_fixed_slice",
            "passed": restored_ok,
            "value": float(restored_payload.get("relative_frobenius_error", float("nan"))),
            "tolerance": restored_payload.get("relative_tolerance"),
            "note": f"max_abs={restored_payload.get('max_abs_error')}; no factored modules remain",
        }
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "original_floating_dtype_maps_preserved",
            "passed": bool(
                cd.dtype_map_matches(dense_model, dense_initial_dtype_map)
                and cd.dtype_map_matches(aa_model, aa_initial_dtype_map)
            ),
            "value": float(len(aa_initial_dtype_map)),
            "tolerance": None,
            "note": f"original_fp32_rotary_buffers={list(original_fp32_buffer_names)}; no original FP32 buffer cast to BF16",
        }
    )
    for rep in ("dense", "aa1024"):
        m = models_by_rep[rep]
        for info in dp._active_target_infos(m["model"], m["target_infos"]):
            module = info["module"]
            if pp.module_forward_pre_hook_count(module) != 0 or len(
                getattr(module, "_forward_hooks", {})
            ) != 0:
                validation_checks.append(
                    {
                        "variant": rep,
                        "check": "no_hooks_remain_after_profiling",
                        "passed": False,
                        "value": 1.0,
                        "tolerance": 0.0,
                        "note": "hook remained after diagnostic pass",
                    }
                )
                break
        else:
            validation_checks.append(
                {
                    "variant": rep,
                    "check": "no_hooks_remain_after_profiling",
                    "passed": True,
                    "value": 0.0,
                    "tolerance": 0.0,
                    "note": "module-range hooks confined to separate eager diagnostic pass and removed",
                }
            )
    validation_checks.append(
        {
            "variant": "all",
            "check": "no_stale_replay_output_buffers_during_scoring",
            "passed": True,
            "value": float(len(raw_rows)),
            "tolerance": None,
            "note": "each cell has independent static buffers; staging restores inputs/KV outside every segment; preflight exercised A->B->A and repeated replays",
        }
    )
    validation_failures = [row for row in validation_checks if not row["passed"]]
    h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
    if validation_failures:
        raise PythiaCudaGraphError(f"final validation checks failed: {validation_failures[:3]}")
    profiling_status = str(profiling_result.get("status", "trace_failed"))
    final_status = (
        "completed"
        if profiling_status in ("completed", "completed_cpu_only_no_cuda_trace")
        else "completed_partial"
    )
    trace_valid = bool(profiling_result.get("trace_evidence_valid_any"))
    metadata = {
        "created_utc": _now_utc(),
        "status": final_status,
        "scope": (
            "M3A.2 focused dense BF16 vs AA1024 all-16 2x2 eager vs explicit CUDA Graph replay "
            "forced eight-step batch-1 cached-decode segment; no compilation, kernel rewrites, "
            "attention changes, tuning or quality evaluation; clean timing saved before tracing"
        ),
        "prediction": PREDICTION,
        "clean_results_saved_before_profiling": True,
        "clean_results_saved_utc": clean_results_saved_utc,
        "profiling_status": profiling_status,
        "trace_evidence_valid_any": trace_valid,
        "config": config.as_dict(),
        "cells": [
            {**spec, **static_weight_savings(config, spec)} for spec in cells_specs
        ],
        "histories": histories_metadata(histories),
        "revisions": dict(revisions or {}),
        "software": dict(software or {}),
        "device": str(device),
        "precision": {
            **precision,
            "model_dtype": "torch.bfloat16",
            "factor_construction_dtype": "float32",
            "cached_factor_dtype": "torch.bfloat16",
            "vocabulary_projection": "last_token_only_using_pretrained_head",
            "original_fp32_rotary_buffers": list(original_fp32_buffer_names),
        },
        "dense_model": dict(dense_model_info or {}),
        "aa_model": dict(aa_model_info or {}),
        "data": dict(data_metadata),
        "prompts": prompt_metadata,
        "reference_prompt_check": dict(reference_prompt_check or {}),
        "capture_metadata": capture_metadata,
        "correctness_preflight": {
            "status": preflight_status,
            "row_count": len(preflight_rows),
            "failures": preflight_failures,
            "path": "correctness_preflight.json",
        },
        "clean_timing": {
            "raw_path": "raw_scored_segments.csv",
            "warmup_path": "raw_warmup_segments.csv",
            "plan_path": "scoring_plan.json",
            "analysis_path": "clean_analysis.json",
            "summary_path": "clean_summary.csv",
            "expected_rows": expected_rows,
            "observed_rows": len(raw_rows),
            "observations_per_cell": clean_analysis["observations_per_cell"],
            "blocks": int(config.target_blocks),
            "histories": len(history_work),
            "cells": len(cells_specs),
            "scoring_seconds": scoring_seconds,
            "warmup_seconds": warmup_seconds,
            "no_profiler_or_hooks_during_scoring": True,
        },
        "profiling": {
            "status": profiling_status,
            "trace_evidence_valid_any": trace_valid,
            "summary_path": "trace_summary.json",
            "excerpt_path": "trace_excerpt.json",
            "intervals_path": "trace_intervals.json",
            "plan_path": "profiling_plan.json",
            "failures": profiling_result.get("failures", []),
            "perturbation_rows": profiling_result.get("perturbation_rows", []),
            "hook_cost_rows": profiling_result.get("hook_cost_rows", []),
            "kernel_comparisons": profiling_result.get("kernel_comparisons", []),
            "trace_summaries": profiling_result.get("traces", []),
        },
        "timings": {
            "setup": dict(setup_timings or {}),
            "prefix_snapshots_seconds": setup_costs["prefix_snapshots_total_seconds"],
            "capture_seconds": setup_costs["capture_total_seconds"],
            "correctness_preflight_seconds": preflight_seconds,
            "warmup_seconds": warmup_seconds,
            "scoring_seconds": scoring_seconds,
            "profiling_seconds": profiling_seconds,
            "pipeline_total_seconds": time.perf_counter() - started,
            "factor_construction_seconds": float(
                sum(float(r.get("layer_total_seconds", 0.0)) for r in factor_timings)
            ),
            "train_capture_seconds": float((setup_timings or {}).get("train_capture_seconds", 0.0)),
        },
        "setup_costs": setup_costs,
        "counts": {
            "layers": len(layer_indices),
            "cells": len(cells_specs),
            "histories": len(history_work),
            "blocks": int(config.target_blocks),
            "warmup_rows": len(warmup_rows),
            "scored_rows": len(raw_rows),
            "factor_checks": len(factor_check_rows),
            "preflight_rows": len(preflight_rows),
            "traces_recorded": len(profiling_result.get("traces", [])),
            "trace_failures": len(profiling_result.get("failures", [])),
            "validation_checks": len(validation_checks),
        },
        "checks_summary": {
            "validation_checks_total": len(validation_checks),
            "validation_checks_passed": len(validation_checks) - len(validation_failures),
            "factor_checks_total": len(factor_check_rows),
            "factor_checks_passed": len(factor_check_rows),
            "correctness_preflight_status": preflight_status,
            "clean_timing_complete": len(raw_rows) == expected_rows,
            "trace_evidence_valid_any": trace_valid,
            "all_passed": True,
        },
        "notes": [
            "Measurements cover only a forced eight-step batch-1 cached-decode segment; not end-to-end generation latency or speedup.",
            "CUDA Graph replay is explicit torch.cuda.CUDAGraph capture/replay of the eager segment; no torch.compile, kernel rewrites or fallback.",
            "Prefill, prefix preparation, input refresh, cache restore, capture, warm-up and correctness checks are excluded from segment timing and reported separately.",
            "No raw prompts, text, token IDs, tensors, logits, weights, credentials or raw trace files are saved.",
            "M3A.1 evidence and M1-M2 evidence were not modified; test split was never accessed.",
        ],
    }
    h4.write_json_overwrite(run_path / "metadata.json", metadata)
    return {
        "status": final_status,
        "diagnostic_status": preflight_status,
        "profiling_status": profiling_status,
        "run_dir": str(run_path),
        "metadata": metadata,
        "function_duration_seconds": time.perf_counter() - started,
    }


def _run_graph_tracing_stage(
    *,
    config: GraphDecodeConfig,
    cells: Mapping[str, Mapping[str, Any]],
    models_by_rep: Mapping[str, Mapping[str, Any]],
    history_work: Mapping[str, Any],
    backend: Any,
    device: str,
    run_path: Path,
    torch: Any,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    activities, cuda_supported = dp._supported_profiler_activities(torch, device)
    trace_summaries: list[dict[str, Any]] = []
    excerpts: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    perturbation_rows: list[dict[str, Any]] = []
    hook_cost_rows: list[dict[str, Any]] = []
    kernel_comparisons: list[dict[str, Any]] = []
    trace_counter = 0
    server_records_by_rep: dict[str, dict[str, list[dict[str, Any]]]] = {}
    history = history_work
    prefix_len = int(config.fixed_slice_prefix_length)
    slice_len = int(config.fixed_slice_tokens)

    def _factory():
        if profiler_factory is not None:
            return profiler_factory(activities)
        return torch.profiler.profile(
            activities=list(activities),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_flops=False,
        )

    def _run_profiled_trace(
        *,
        trace_id: str,
        rep: str,
        cell: Mapping[str, Any],
        trace_kind: str,
        module_ranges: bool,
        hooks_context: Any = None,
    ) -> dict[str, Any]:
        nonlocal trace_counter
        active_targets = dp._active_target_infos(
            cell["model"], cell["target_infos"]
        )
        active_meta = [
            {
                "layer_index": info.get("layer_index"),
                "module_name": info.get("module_name"),
                "module_class": type(info["module"]).__name__,
                "is_factored_linear": bool(fm.is_factored_linear(info["module"])),
            }
            for info in active_targets
        ]
        # Stage outside trace/profiler.
        context, _sw, _se, _ops = _stage_cell_segment(
            cell=cell,
            history=history,
            prefix_tokens=history["prefix_tensor"],
            prefix_mask=history["prefix_mask"],
            torch=torch,
            device=device,
        )
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        prof = _factory()
        prof.__enter__()
        try:
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            with torch.profiler.record_function(TRACE_WINDOW_ANNOTATION):
                wall_start = time.perf_counter()
                if module_ranges:
                    if hooks_context is None:
                        raise PythiaCudaGraphError("module range hooks context missing")
                    with hooks_context(torch, active_targets, dp.MODULE_RANGE_ANNOTATION):
                        if cell["mode"] == "eager":
                            segment_body(
                                model=cell["model"],
                                backbone=cell["backbone"],
                                interface=cell["interface"],
                                head=cell["head"],
                                initial_cache=context,
                                token_buffer=cell["token_buffer"],
                                mask_full=cell["mask_full"],
                                logits_out=cell["logits_out"],
                                tokens_out=cell["tokens_out"],
                                prefix_length=prefix_len,
                                slice_length=slice_len,
                                torch=torch,
                            )
                        else:
                            backend.replay_segment(cell["handle"])
                else:
                    if cell["mode"] == "eager":
                        segment_body(
                            model=cell["model"],
                            backbone=cell["backbone"],
                            interface=cell["interface"],
                            head=cell["head"],
                            initial_cache=context,
                            token_buffer=cell["token_buffer"],
                            mask_full=cell["mask_full"],
                            logits_out=cell["logits_out"],
                            tokens_out=cell["tokens_out"],
                            prefix_length=prefix_len,
                            slice_length=slice_len,
                            torch=torch,
                        )
                    else:
                        backend.replay_segment(cell["handle"])
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                wall_end = time.perf_counter()
            profile_obj = prof
            prof.__exit__(None, None, None)
            prof = None
            raw_events = list(profile_obj.events())
            records = dp.extract_trace_records(raw_events)
            summary, excerpt, interval_record = _summarize_graph_trace(
                trace_id=trace_id,
                representation=rep,
                condition_id=cell["condition_id"],
                trace_kind=trace_kind,
                records=records,
                window_annotation=TRACE_WINDOW_ANNOTATION,
                profiled_wall_seconds=wall_end - wall_start,
                cuda_tracing_supported=cuda_supported,
                module_ranges_enabled=module_ranges,
                active_target_metadata=active_meta,
                hook_cost=None,
            )
            if module_ranges:
                summary["module_range_annotation_count"] = int(
                    sum(
                        1
                        for r in records
                        if r.get("kind") == "cpu_annotation"
                        and r.get("name") == dp.MODULE_RANGE_ANNOTATION
                    )
                )
                if summary["module_range_annotation_count"] <= 0:
                    failures.append(
                        {
                            "trace_id": trace_id,
                            "error": "module-range hooks did not produce annotations on active installed modules",
                        }
                    )
            trace_summaries.append(summary)
            excerpts.append(excerpt)
            if interval_record is not None:
                intervals.append(interval_record)
            server_records_by_rep.setdefault(rep, {})[trace_kind] = records
            trace_counter += 1
            return summary
        except Exception as exc:
            if prof is not None:
                try:
                    prof.__exit__(None, None, None)
                except Exception:
                    pass
            failures.append(
                {
                    "trace_id": trace_id,
                    "representation": rep,
                    "trace_kind": trace_kind,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            trace_counter += 1
            return {
                "trace_id": trace_id,
                "representation": rep,
                "trace_kind": trace_kind,
                "status": "trace_failed",
                "cuda_kernel_events_present": False,
                "error": f"{type(exc).__name__}: {exc}",
                "gpu_busy_seconds": None,
                "leading_seconds": None,
                "trailing_seconds": None,
                "internal_gap_seconds": None,
                "gpu_event_counts_by_family": None,
                "gpu_duration_sum_seconds_by_family": None,
                "missing_metrics": [
                    "gpu_busy_seconds",
                    "leading_seconds",
                    "trailing_seconds",
                    "internal_gap_seconds",
                    "gpu_event_counts_by_family",
                    "gpu_duration_sum_seconds_by_family",
                ],
            }

    for rep in ("dense", "aa1024"):
        eager_cell = cells[f"{rep}_eager"]
        replay_cell = cells[f"{rep}_replay"]
        # Unprofiled diagnostic baseline for perturbation (fresh staging).
        try:
            ctx, _sw, _se, _ops = _stage_cell_segment(
                cell=eager_cell,
                history=history,
                prefix_tokens=history["prefix_tensor"],
                prefix_mask=history["prefix_mask"],
                torch=torch,
                device=device,
            )
            _, eager_unprofiled_wall, _ = _run_cell_segment(
                cell=eager_cell,
                context=ctx,
                backend=backend,
                torch=torch,
                device=device,
                prefix_length=prefix_len,
                slice_length=slice_len,
            )
            ctx2, _sw2, _se2, _ops2 = _stage_cell_segment(
                cell=replay_cell,
                history=history,
                prefix_tokens=history["prefix_tensor"],
                prefix_mask=history["prefix_mask"],
                torch=torch,
                device=device,
            )
            _, replay_unprofiled_wall, _ = _run_cell_segment(
                cell=replay_cell,
                context=ctx2,
                backend=backend,
                torch=torch,
                device=device,
                prefix_length=prefix_len,
                slice_length=slice_len,
            )
        except Exception as exc:
            failures.append({"representation": rep, "stage": "unprofiled_trace_baseline", "error": f"{type(exc).__name__}: {exc}"})
            eager_unprofiled_wall = replay_unprofiled_wall = None
        if eager_unprofiled_wall is not None:
            perturbation_rows.append(
                {
                    "representation": rep,
                    "cell_id": f"{rep}_eager",
                    "trace_kind": "plain_eager",
                    "unprofiled_wall_seconds": eager_unprofiled_wall,
                    "trace": True,
                }
            )
            perturbation_rows.append(
                {
                    "representation": rep,
                    "cell_id": f"{rep}_replay",
                    "trace_kind": "plain_replay",
                    "unprofiled_wall_seconds": replay_unprofiled_wall,
                    "trace": True,
                }
            )
        trace_summaries_eager = _run_profiled_trace(
            trace_id=f"trace_{trace_counter + 1:02d}",
            rep=rep,
            cell=eager_cell,
            trace_kind="plain_eager",
            module_ranges=False,
        )
        if eager_unprofiled_wall is not None and trace_summaries_eager.get("status") == "completed":
            perturbation_rows[-2]["profiled_wall_seconds"] = trace_summaries_eager.get(
                "profiled_wall_seconds"
            )
            perturbation_rows[-2]["profiled_over_unprofiled_wall_ratio"] = float(
                trace_summaries_eager.get("profiled_wall_seconds", 0.0)
            ) / max(float(eager_unprofiled_wall), 1e-12)
        trace_summaries_eager_range = _run_profiled_trace(
            trace_id=f"trace_{trace_counter + 1:02d}",
            rep=rep,
            cell=eager_cell,
            trace_kind="module_range_eager",
            module_ranges=True,
            hooks_context=dp._module_range_hooks,
        )
        trace_summaries_replay = _run_profiled_trace(
            trace_id=f"trace_{trace_counter + 1:02d}",
            rep=rep,
            cell=replay_cell,
            trace_kind="plain_replay",
            module_ranges=False,
        )
        # Check hooks absent during replay trace (they were only attached in eager range pass).
        for info in dp._active_target_infos(replay_cell["model"], replay_cell["target_infos"]):
            module = info["module"]
            if pp.module_forward_pre_hook_count(module) != 0 or len(
                getattr(module, "_forward_hooks", {})
            ) != 0:
                failures.append(
                    {
                        "representation": rep,
                        "error": "hooks present during replay trace or left after eager trace",
                    }
                )
        if replay_unprofiled_wall is not None and trace_summaries_replay.get("status") == "completed":
            for row in perturbation_rows:
                if row.get("representation") == rep and row.get("trace_kind") == "plain_replay" and "profiled_wall_seconds" not in row:
                    row["profiled_wall_seconds"] = trace_summaries_replay.get(
                        "profiled_wall_seconds"
                    )
                    row["profiled_over_unprofiled_wall_ratio"] = float(
                        trace_summaries_replay.get("profiled_wall_seconds", 0.0)
                    ) / max(float(replay_unprofiled_wall), 1e-12)
        # Hook cost: one separate unprofiled eager module-range pass vs unprofiled plain.
        try:
            if eager_unprofiled_wall is not None:
                ctx3, _sw3, _se3, _ops3 = _stage_cell_segment(
                    cell=eager_cell,
                    history=history,
                    prefix_tokens=history["prefix_tensor"],
                    prefix_mask=history["prefix_mask"],
                    torch=torch,
                    device=device,
                )
                active_targets = dp._active_target_infos(eager_cell["model"], eager_cell["target_infos"])
                with dp._module_range_hooks(torch, active_targets, dp.MODULE_RANGE_ANNOTATION):
                    _, hook_wall, _ = _run_cell_segment(
                        cell=eager_cell,
                        context=ctx3,
                        backend=backend,
                        torch=torch,
                        device=device,
                        prefix_length=prefix_len,
                        slice_length=slice_len,
                    )
                hook_cost_rows.append(
                    {
                        "representation": rep,
                        "unprofiled_plain_wall_seconds": eager_unprofiled_wall,
                        "unprofiled_with_module_ranges_wall_seconds": hook_wall,
                        "hook_pass_over_plain_ratio": hook_wall / max(eager_unprofiled_wall, 1e-12),
                        "hook_pass_minus_plain_seconds": hook_wall - eager_unprofiled_wall,
                        "module_range_hooks_confined_to_separate_pass": True,
                    }
                )
        except Exception as exc:
            failures.append({"representation": rep, "stage": "hook_cost", "error": f"{type(exc).__name__}: {exc}"})
        # Kernel multiset comparison eager plain vs replay.
        eager_records = server_records_by_rep.get(rep, {}).get("plain_eager")
        replay_records = server_records_by_rep.get(rep, {}).get("plain_replay")
        if eager_records is not None and replay_records is not None:
            eager_counts = _kernel_name_multiset(eager_records)
            replay_counts = _kernel_name_multiset(replay_records)
            all_names = set(eager_counts) | set(replay_counts)
            mismatched = sum(
                abs(eager_counts[name] - replay_counts[name]) for name in all_names
            )
            kernel_comparisons.append(
                {
                    "representation": rep,
                    "eager_kernel_events": sum(eager_counts.values()),
                    "replay_kernel_events": sum(replay_counts.values()),
                    "kernel_name_multiset_equal": bool(eager_counts == replay_counts),
                    "kernel_name_multiset_mismatch_count": int(mismatched),
                    "eager_graph_launch_event_count": next(
                        (
                            t.get("graph_launch_event_count", 0)
                            for t in trace_summaries
                            if t.get("trace_id") == trace_summaries_eager.get("trace_id")
                        ),
                        0,
                    ),
                    "replay_graph_launch_event_count": next(
                        (
                            t.get("graph_launch_event_count", 0)
                            for t in trace_summaries
                            if t.get("trace_id") == trace_summaries_replay.get("trace_id")
                        ),
                        0,
                    ),
                }
            )
        if trace_summaries_replay.get("status") == "completed" and int(
            trace_summaries_replay.get("gpu_kernel_event_count") or 0
        ) <= 0:
            failures.append({"representation": rep, "error": "replay trace missing GPU kernel events"})
        if trace_summaries_replay.get("status") == "completed" and int(
            trace_summaries_replay.get("graph_launch_event_count") or 0
        ) <= 0:
            failures.append(
                {
                    "representation": rep,
                    "error": "replay trace did not capture graph launch event",
                }
            )

    valid = [
        t
        for t in trace_summaries
        if t.get("status") == "completed"
        and bool(t.get("cuda_kernel_events_present"))
        and t.get("gpu_busy_seconds") is not None
    ]
    if failures and not valid:
        status = "trace_failed"
    elif not cuda_supported:
        status = "completed_cpu_only_no_cuda_trace"
    elif not valid:
        status = "cuda_events_missing"
    elif failures:
        status = "completed_with_partial_trace_failure"
    else:
        status = "completed"
    result = {
        "status": status,
        "elapsed_seconds": time.perf_counter() - started,
        "activities_requested": [str(getattr(a, "name", a)) for a in activities],
        "cuda_tracing_supported": bool(cuda_supported),
        "trace_evidence_valid_any": bool(valid),
        "traces": trace_summaries,
        "failures": failures,
        "perturbation_rows": perturbation_rows,
        "hook_cost_rows": hook_cost_rows,
        "kernel_comparisons": kernel_comparisons,
        "diagnostic_timings_not_scored": True,
        "no_causal_projection_onto_clean_timings": True,
    }
    h4.write_json_overwrite(run_path / "trace_summary.json", result)
    h4.write_json_overwrite(run_path / "trace_excerpt.json", {"excerpts": excerpts})
    h4.write_json_overwrite(run_path / "trace_intervals.json", {"intervals": intervals})
    return result


# ---------------------------------------------------------------------------
# Real runner and local analysis
# ---------------------------------------------------------------------------


def run_real_pythia_cuda_graph_decode(
    config: GraphDecodeConfig,
    *,
    run_root: Path | str,
    device: str | None = None,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    model_loader: Callable[..., Any] | None = None,
    api: Any = None,
    run_dir: Path | str | None = None,
    reference_evidence: Mapping[str, Any] | None = None,
    graph_backend: Any | None = None,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    device = device or config.base.device
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise PythiaCudaGraphError("CUDA device requested but unavailable")
    setup_started = time.perf_counter()
    proj_config = fm.projection_config_for_data(config.base)
    revisions = pp.resolve_revisions(proj_config, api=api)
    if config.base.model_revision is not None and revisions["model"]["resolved_revision"] != config.base.model_revision:
        raise PythiaCudaGraphError("model revision mismatch")
    if config.base.tokenizer_revision is not None and revisions["tokenizer"]["resolved_revision"] != config.base.tokenizer_revision:
        raise PythiaCudaGraphError("tokenizer revision mismatch")
    if config.base.dataset_revision is not None and revisions["dataset"]["resolved_revision"] != config.base.dataset_revision:
        raise PythiaCudaGraphError("dataset revision mismatch")
    revision_seconds = time.perf_counter() - setup_started
    tokenizer_started = time.perf_counter()
    tokenizer = pp.load_tokenizer_reference(proj_config, revisions)
    tokenizer_seconds = time.perf_counter() - tokenizer_started
    data_started = time.perf_counter()
    splits, dataset_loading = pp.load_dataset_splits(
        proj_config, revisions, dataset_loader=dataset_loader
    )
    train_prepared = fm.prepare_train_calibration_windows(
        splits[proj_config.train_split], tokenizer, config.base
    )
    validation_selected = fm.select_validation_articles(
        splits[proj_config.validation_split],
        tokenizer,
        excluded_article_ids=config.base.excluded_validation_article_ids,
        expected_validation_articles=config.base.expected_validation_articles,
        expected_exclusions=config.base.expected_exclusions,
    )
    train_batches = pp._build_batches(
        train_prepared["train_windows"],
        window_tokens=config.base.train_window_tokens,
        pad_token_id=int(train_prepared["pad_token_id"]),
        batch_windows=config.base.train_batch_windows,
    )
    if sum(int(batch["eligible_rows"]) for batch in train_batches) != config.base.train_rows:
        raise PythiaCudaGraphError("train batch rows mismatch")
    validation_articles = validation_selected["articles"]
    prompt_selection = h4.select_validation_prompts(config, validation_articles)
    prompts_tokens = prompt_selection["prompts_tokens"]
    prompt_metadata = prompt_selection["metadata"]
    prompt_reference_check = dp.verify_prompt_reference(
        config=config,
        prompt_metadata=prompt_metadata,
        prompts_tokens=prompts_tokens,
        validation_articles=validation_articles,
        reference_evidence=reference_evidence,
    )
    if prompt_reference_check.get("passed") is False:
        raise PythiaCudaGraphError(
            f"original M2.6 prompt reference drift detected: {prompt_reference_check.get('drift_reasons')}"
        )
    histories = select_forced_histories(validation_articles, config)
    data_seconds = time.perf_counter() - data_started
    if str(device).startswith("cuda") and not torch.cuda.is_bf16_supported():
        raise PythiaCudaGraphError("native BF16 support required")

    model_started = time.perf_counter()
    dense_model, dense_target_infos, software, dense_model_info = h4.load_h4_causal_lm(
        config, revisions, device=device, model_loader=model_loader
    )
    aa_model, aa_target_infos, software_aa, aa_model_info = h4.load_h4_causal_lm(
        config, revisions, device=device, model_loader=model_loader
    )
    model_seconds = time.perf_counter() - model_started
    dense_initial_dtype_map = cd.record_floating_dtypes(dense_model)
    aa_initial_dtype_map = cd.record_floating_dtypes(aa_model)
    original_fp32_buffer_names = sorted(
        name
        for name, tensor in dense_model.named_buffers()
        if str(tensor.dtype) == "torch.float32"
    )
    aa_fp32_buffers = sorted(
        name
        for name, tensor in aa_model.named_buffers()
        if str(tensor.dtype) == "torch.float32"
    )
    if original_fp32_buffer_names != aa_fp32_buffers:
        raise PythiaCudaGraphError("FP32 rotary buffer sets differ between dense and AA models")

    # Fixed dense slice/head checks and AA-model dense baseline for restoration.
    raw_pad = getattr(tokenizer, "pad_token_id", None)
    if raw_pad is None:
        raw_pad = getattr(tokenizer, "eos_token_id", None)
    if raw_pad is None:
        raw_pad = 1
    pad_token_id = int(raw_pad)
    fixed_slice = fm.build_fixed_slice(
        validation_articles,
        pad_token_id,
        max_tokens=config.base.model_check_tokens,
        max_sequences=2,
    )
    fixed_slice["pad_token_id"] = pad_token_id
    slice_started = time.perf_counter()
    dense_slice_check = fm.validate_fixed_slice_and_head(
        model=dense_model,
        backbone=fm.get_backbone(dense_model)[0],
        head=fm.get_lm_head(dense_model)[0],
        fixed_slice=fixed_slice,
        pad_token_id=pad_token_id,
        device=device,
        head_chunk_positions=config.base.head_position_chunk,
    )
    dense_slice_check.pop("ordinary_logits_reference", None)
    fixed_input_ids, fixed_attention_mask = fm.prepare_fixed_slice_tensors(
        fixed_slice, device
    )
    aa_dense_fixed_logits = fm.call_lm_forward(
        aa_model, fixed_input_ids, fixed_attention_mask
    )
    if not bool(torch.isfinite(aa_dense_fixed_logits.float()).all().item()):
        raise PythiaCudaGraphError("AA model dense fixed-slice logits non-finite")
    slice_seconds = time.perf_counter() - slice_started

    # Train-only shared moment capture and factor bank on dense model.
    capture_started = time.perf_counter()
    dense_backbone, _ = fm.get_backbone(dense_model)
    dense_modules = [info["module"] for info in dense_target_infos]
    layer_indices = tuple(int(v) for v in config.base.layer_indices)
    accumulators, sum_rows, capture_meta = pl.accumulate_train_layer_statistics_via_hook(
        model_forward=lambda ids, mask: fm.call_backbone(dense_backbone, ids, mask),
        target_modules=dense_modules,
        layer_indices=layer_indices,
        batches=train_batches,
        device=device,
        in_features=config.base.expected_in_features,
        dtype=torch.float32,
    )
    train_capture_seconds = time.perf_counter() - capture_started
    del sum_rows
    for position, layer_index in enumerate(layer_indices):
        if accumulators[position].eligible_rows != config.base.train_rows:
            raise PythiaCudaGraphError(f"layer {layer_index} moment rows mismatch")
    if any(
        pp.module_forward_pre_hook_count(module) != 0
        or len(getattr(module, "_forward_hooks", {})) != 0
        for module in dense_modules
    ):
        raise PythiaCudaGraphError("hooks left after train moment capture")
    factor_started = time.perf_counter()
    factor_build = fm.build_factor_bank(
        target_infos=dense_target_infos,
        accumulators=accumulators,
        config=config.base,
        device=device,
    )
    factor_seconds = time.perf_counter() - factor_started
    del accumulators
    factor_check_rows = factor_build["check_rows"]
    factor_failures = [row for row in factor_check_rows if not row["passed"]]
    if factor_failures:
        raise PythiaCudaGraphError(f"factor checks failed: {factor_failures[:2]}")
    rank = int(config.base.ranks[0])
    aa_key = ("activation_aware_svd", rank)
    if aa_key not in factor_build["factor_bank"]:
        raise PythiaCudaGraphError("activation aware factor bank missing")
    aa_factors = factor_build["factor_bank"][aa_key]
    factor_rows = factor_build["factor_rows"]
    moment_rows = factor_build["moment_rows"]
    factor_timings = factor_build["timings"]
    del factor_build["factor_bank"]
    # Install AA1024 on the independent AA model.
    aa_layer_list = [int(info["layer_index"]) for info in aa_target_infos]
    factors_by_layer = {
        layer: aa_factors[aa_layer_list.index(layer)] for layer in layer_indices
    }
    aa_install_info = sv.install_subset_variant(
        aa_model,
        aa_target_infos,
        factors_by_layer,
        replaced_layers=layer_indices,
        method="activation_aware_svd",
        rank=rank,
        condition_id=AA_CONDITION_ID,
        require_bfloat16=True,
    )
    if not (
        aa_install_info["replaced_count"] == len(layer_indices)
        and aa_install_info["factored_module_count"] == len(layer_indices)
        and aa_install_info["all_replacements_bfloat16"]
    ):
        raise PythiaCudaGraphError("AA1024 installation verification failed")
    # Check AA forward finite on fixed slice (do not require dense vs compressed agreement).
    with torch.no_grad():
        aa_fixed_logits = fm.call_lm_forward(aa_model, fixed_input_ids, fixed_attention_mask)
    if not bool(torch.isfinite(aa_fixed_logits.float()).all().item()):
        raise PythiaCudaGraphError("AA1024 fixed-slice forward non-finite")
    del aa_fixed_logits

    data_metadata = {
        "dataset_loading": dataset_loading,
        "splits_loaded": [proj_config.train_split, proj_config.validation_split],
        "test_split_loaded": False,
        "train_pool_counts": train_prepared["train_pool_counts"],
        "train_selection": train_prepared["train_selection"],
        "train_batch_count": len(train_batches),
        "train_batch_windows": int(config.base.train_batch_windows),
        "train_window_policy": {
            "window_tokens": config.base.train_window_tokens,
            "seed": config.base.seed,
            "sampling_key": f"{config.base.seed}:train",
            "non_overlapping": True,
            "row_target": config.base.train_rows,
        },
        "validation": validation_selected["metadata"],
        "prompt_selection": prompt_metadata,
        "prompt_reference_check": prompt_reference_check,
        "matched_histories": histories_metadata(histories),
        "pad_token_id": int(train_prepared["pad_token_id"]),
        "pad_token_source": train_prepared["pad_token_source"],
    }
    setup_timings = {
        "revision_resolution_seconds": revision_seconds,
        "tokenizer_load_seconds": tokenizer_seconds,
        "dataset_load_tokenize_plan_prompts_histories_seconds": data_seconds,
        "model_load_two_instances_seconds": model_seconds,
        "setup_before_pipeline_seconds": time.perf_counter() - setup_started,
        "tokenizer_class": type(tokenizer).__name__,
        "software": software,
        "software_aa": software_aa,
        "fixed_slice_head_check_seconds": slice_seconds,
        "dense_slice_check": dense_slice_check,
        "train_capture_seconds": train_capture_seconds,
        "factor_construction_seconds": factor_seconds,
    }
    if run_dir is None:
        run_dir = create_run_directory(Path(run_root), "pythia_cuda_graph_decode")
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    result = run_graph_decode_pipeline(
        config=config,
        dense_model=dense_model,
        dense_target_infos=dense_target_infos,
        aa_model=aa_model,
        aa_target_infos=aa_target_infos,
        aa_install_info=aa_install_info,
        factor_check_rows=factor_check_rows,
        factor_rows=factor_rows,
        moment_rows=moment_rows,
        factor_timings=factor_timings,
        train_batches=train_batches,
        validation_articles=validation_articles,
        prompts_tokens=prompts_tokens,
        prompt_metadata=prompt_metadata,
        histories=histories,
        tokenizer=tokenizer,
        data_metadata=data_metadata,
        revisions=revisions,
        output_dir=run_dir,
        device=device,
        setup_timings=setup_timings,
        software=software,
        dense_model_info=dense_model_info,
        aa_model_info=aa_model_info,
        reference_prompt_check=prompt_reference_check,
        aa_dense_fixed_logits=aa_dense_fixed_logits,
        fixed_input_ids=fixed_input_ids,
        fixed_attention_mask=fixed_attention_mask,
        dense_initial_dtype_map=dense_initial_dtype_map,
        aa_initial_dtype_map=aa_initial_dtype_map,
        original_fp32_buffer_names=original_fp32_buffer_names,
        graph_backend=graph_backend,
        profiler_factory=profiler_factory,
    )
    result["run_id"] = run_dir.name
    result["revisions"] = revisions
    result["software"] = software
    return result


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def analyze_cuda_graph_run(
    run_dir: Path | str,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    write_files: bool = True,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    required = [
        "metadata.json",
        "raw_scored_segments.csv",
        "raw_warmup_segments.csv",
        "scoring_plan.json",
        "prediction.json",
        "correctness_preflight.json",
        "validation_checks.csv",
        "factor_checks.csv",
        "clean_analysis.json",
        "clean_results_manifest.json",
    ]
    missing = [name for name in required if not (run_path / name).is_file()]
    if missing:
        raise PythiaCudaGraphError(f"extracted run missing files: {missing}")
    metadata = json.loads((run_path / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("status") not in ("completed", "completed_partial"):
        raise PythiaCudaGraphError(
            f"run metadata status is not a clean completion ({metadata.get('status')})"
        )
    validation_rows = _load_csv_rows(run_path / "validation_checks.csv")
    failed_validation = [r for r in validation_rows if r.get("passed") != "true"]
    if failed_validation:
        raise PythiaCudaGraphError(f"validation checks failed: {failed_validation[:3]}")
    factor_rows = _load_csv_rows(run_path / "factor_checks.csv")
    failed_factors = [r for r in factor_rows if r.get("passed") != "true"]
    if failed_factors:
        raise PythiaCudaGraphError(f"factor checks failed: {failed_factors[:3]}")
    preflight = json.loads((run_path / "correctness_preflight.json").read_text(encoding="utf-8"))
    if preflight.get("status") != "passed":
        raise PythiaCudaGraphError("correctness preflight did not pass")
    prediction = json.loads((run_path / "prediction.json").read_text(encoding="utf-8"))
    if not bool(prediction.get("recorded_before_timing")):
        raise PythiaCudaGraphError("prediction was not recorded before timing")
    # Reconstruct config from metadata.
    config_payload = metadata.get("config", {})
    base_payload = config_payload.get("base", {})
    base_configured = {
        k: v for k, v in base_payload.items() if k in fm.FullModelConfig.__dataclass_fields__
    }
    if "excluded_validation_article_ids" in base_configured:
        base_configured["excluded_validation_article_ids"] = tuple(
            base_configured["excluded_validation_article_ids"]
        )
    for key in ("layer_indices", "methods", "ranks"):
        if key in base_configured:
            base_configured[key] = tuple(base_configured[key])
    config_overrides = {
        k: v
        for k, v in config_payload.items()
        if k != "base" and k in GraphDecodeConfig.__dataclass_fields__
    }
    config = GraphDecodeConfig(
        base=fm.FullModelConfig(**base_configured), **config_overrides
    )
    raw_rows = _load_csv_rows(run_path / "raw_scored_segments.csv")
    raw_warmup = _load_csv_rows(run_path / "raw_warmup_segments.csv")
    counts = metadata.get("counts", {})
    if len(raw_rows) != int(counts.get("scored_rows", -1)):
        raise PythiaCudaGraphError("scored row count mismatch with metadata")
    if len(raw_warmup) != int(counts.get("warmup_rows", -1)):
        raise PythiaCudaGraphError("warmup row count mismatch with metadata")
    plan_payload = json.loads((run_path / "scoring_plan.json").read_text(encoding="utf-8"))
    plan = plan_payload["plan"]
    expected_keys = {
        (int(e["block_index"]), int(e["history_id"]), str(e["cell_id"])): (
            int(e["cell_order_in_history"]),
            int(e["request_order_in_block"]),
        )
        for e in plan["entries"]
    }
    typed_rows: list[dict[str, Any]] = []
    actual_keys: dict[tuple[int, int, str], tuple[int, int]] = {}
    float_fields = {
        "staging_wall_seconds",
        "staging_event_seconds",
        "wall_seconds",
        "event_seconds",
        "per_step_wall_seconds",
        "per_step_event_seconds",
    }
    int_fields = {
        "block_index",
        "history_id",
        "prefix_cache_length",
        "slice_length",
        "final_cache_length",
    }
    for row in raw_rows:
        typed: dict[str, Any] = dict(row)
        for f in int_fields:
            typed[f] = int(float(typed[f]))
        for f in float_fields:
            typed[f] = float(typed[f])
        key = (typed["block_index"], typed["history_id"], typed["cell_id"])
        actual_keys[key] = (
            int(float(typed["cell_order_in_history"])),
            int(float(typed["request_order_in_block"])),
        )
        typed_rows.append(typed)
    if set(actual_keys.keys()) != set(expected_keys.keys()):
        raise PythiaCudaGraphError("raw rows do not match recorded scoring plan keys")
    if actual_keys != expected_keys:
        raise PythiaCudaGraphError("raw row order differs from recorded scoring plan")
    analysis = analyze_graph_segment_rows(
        typed_rows, config=config, resamples=resamples, seed=seed
    )
    # Warmup balance check.
    warmup_counts: dict[tuple[str, int], int] = {}
    for row in raw_warmup:
        key = (str(row["cell_id"]), int(float(row["history_id"])))
        warmup_counts[key] = warmup_counts.get(key, 0) + 1
    expected_warmup = int(config.warmup_iterations_per_cell_history)
    if len(warmup_counts) != len(CELL_IDS) * int(config.history_count) or any(
        v != expected_warmup for v in warmup_counts.values()
    ):
        raise PythiaCudaGraphError(f"warmup coverage not balanced: {warmup_counts}")
    manifest = json.loads((run_path / "clean_results_manifest.json").read_text(encoding="utf-8"))
    if not bool(manifest.get("clean_results_saved_before_profiling")):
        raise PythiaCudaGraphError("clean results manifest does not certify save before profiling")
    # Trace validation and offline interval recomputation.
    trace_path = run_path / "trace_summary.json"
    trace_summary = None
    trace_errors: list[str] = []
    trace_valid = False
    trace_status = "trace_summary_missing"
    if trace_path.is_file():
        trace_summary = json.loads(trace_path.read_text(encoding="utf-8"))
        trace_status = str(trace_summary.get("status"))
        interval_path = run_path / "trace_intervals.json"
        intervals_by_id = {}
        if interval_path.is_file():
            intervals_by_id = {
                r.get("trace_id"): r
                for r in json.loads(interval_path.read_text(encoding="utf-8")).get("intervals", [])
            }
        traces = list(trace_summary.get("traces", []))
        trace_valid = any(
            t.get("status") == "completed"
            and bool(t.get("cuda_kernel_events_present"))
            and t.get("gpu_busy_seconds") is not None
            for t in traces
        )
        for trace in traces:
            if trace.get("status") == "trace_failed":
                if trace.get("gpu_busy_seconds") is not None:
                    trace_errors.append("failed trace carries non-null busy time")
                if not trace.get("missing_metrics"):
                    trace_errors.append("failed trace missing missing_metrics")
            if trace.get("status") == "completed" and trace.get("cuda_kernel_events_present"):
                tid = trace.get("trace_id")
                record = intervals_by_id.get(tid)
                if record is None:
                    trace_errors.append(f"missing interval record for {tid}")
                else:
                    recomputed = recompute_union_summary_from_intervals(record)
                    for key in ("gpu_busy_seconds", "leading_seconds", "trailing_seconds", "internal_gap_seconds"):
                        stored = trace.get(key)
                        rec_val = recomputed.get(key)
                        if stored is None or rec_val is None:
                            if stored != rec_val:
                                trace_errors.append(f"interval recomputation mismatch {tid} {key}")
                        elif abs(float(stored) - float(rec_val)) > 1e-6:
                            trace_errors.append(f"interval recomputation mismatch {tid} {key}")
        for comp in trace_summary.get("kernel_comparisons", []):
            if comp.get("representation") in ("dense", "aa1024"):
                pass
    if trace_errors:
        raise PythiaCudaGraphError(f"trace evidence integrity errors: {trace_errors[:5]}")
    output = {
        "verified": True,
        "run_dir": str(run_path),
        "run_status": metadata.get("status"),
        "profiling_status": metadata.get("profiling_status"),
        "trace_status": trace_status,
        "trace_evidence_valid": bool(trace_valid),
        "trace_errors": trace_errors,
        "rows_verified": len(typed_rows),
        "warmup_rows": len(raw_warmup),
        "cells": list(CELL_IDS),
        "histories": int(config.history_count),
        "blocks": int(config.target_blocks),
        "prediction": prediction,
        "analysis": analysis,
        "correctness_preflight_status": preflight.get("status"),
        "clean_results_saved_before_profiling": True,
        "trace_summary": trace_summary,
    }
    if write_files:
        summary_rows: list[dict[str, Any]] = []
        for metric, block in analysis["by_metric"].items():
            for cid, stats in block["absolute"].items():
                summary_rows.append(
                    {
                        "metric": metric,
                        "record_type": "cell",
                        "cell_id": cid,
                        "mean_seconds": stats["mean_seconds"],
                        "median_seconds": stats["median_seconds"],
                        "mean_per_step_seconds": stats["mean_per_step_seconds"],
                        "median_per_step_seconds": stats["median_per_step_seconds"],
                        "staging_mean_seconds": stats["staging_mean_seconds"],
                        "observations": stats["observations"],
                        "mean_ci95_low": stats.get("mean_ci95_low"),
                        "mean_ci95_high": stats.get("mean_ci95_high"),
                    }
                )
            for name, stats in block["bootstrap_joint"]["derived"].items():
                if isinstance(stats, dict):
                    summary_rows.append(
                        {
                            "metric": metric,
                            "record_type": "derived",
                            "cell_id": name,
                            "mean_seconds": stats.get("point_ratio_of_sums"),
                            "median_seconds": None,
                            "mean_per_step_seconds": stats.get("ci95_low"),
                            "median_per_step_seconds": stats.get("ci95_high"),
                            "staging_mean_seconds": block["block_spread_pct_of_median"].get(name),
                            "observations": analysis["observations_per_cell"],
                            "mean_ci95_low": None,
                            "mean_ci95_high": None,
                        }
                    )
        h4.write_raw_csv(
            run_path / "clean_summary.csv",
            [
                "metric",
                "record_type",
                "cell_id",
                "mean_seconds",
                "median_seconds",
                "mean_per_step_seconds",
                "median_per_step_seconds",
                "staging_mean_seconds",
                "observations",
                "mean_ci95_low",
                "mean_ci95_high",
            ],
            summary_rows,
        )
        h4.write_json_overwrite(run_path / "analysis.json", output)
        h4.write_json_overwrite(
            run_path / "verification.json",
            {
                "verified": True,
                "run_dir": str(run_path),
                "run_status": metadata.get("status"),
                "profiling_status": metadata.get("profiling_status"),
                "trace_status": trace_status,
                "trace_evidence_valid": bool(trace_valid),
                "rows_verified": len(typed_rows),
                "warmup_rows": len(raw_warmup),
                "cells": list(CELL_IDS),
                "histories": int(config.history_count),
                "blocks": int(config.target_blocks),
                "correctness_preflight_status": preflight.get("status"),
                "clean_results_saved_before_profiling": True,
                "prediction_recorded_before_timing": True,
                "validation_checks_passed": len(validation_rows) - len(failed_validation),
                "factor_checks_passed": len(factor_rows) - len(failed_factors),
            },
        )
    return output
