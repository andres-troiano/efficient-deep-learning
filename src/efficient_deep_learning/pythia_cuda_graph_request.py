"""M3A.3a full greedy request mechanism experiment with CUDA Graph decode replay.

Compares three representations (dense BF16, activation-aware SVD rank 1024 on
all 16 MLP expansions, and activation-aware SVD rank 1536 on blocks 0-7 only)
under eager and explicit torch.cuda.CUDAGraph replay for the 63 cached decode
steps of the original 128-input / 64-output batch-1 greedy request. Each
condition generates its own continuation; no forced histories or reusable
precomputed prompt KV are used during scoring.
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
from . import pythia_cuda_graph_decode as cg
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
DEFAULT_LOWER_RANK = 1024
DEFAULT_UPPER_RANK = 1536
DEFAULT_ALPHA = 1e-3
DEFAULT_PROMPT_LENGTH = 128
DEFAULT_GENERATED_TOKENS = 64
DEFAULT_DECODE_STEPS = 63
DEFAULT_PROMPT_ARTICLES = 45
DEFAULT_TARGET_REQUEST_SETS = 5
DEFAULT_MATCHED_PROMPTS = 5
DEFAULT_TARGET_BLOCKS = 10
DEFAULT_WARMUP_ITERATIONS = 2
DEFAULT_CAPTURE_WARMUP_ITERATIONS = 2
DEFAULT_NEAR_TIE_MARGIN = 0.25
DEFAULT_CORRECTNESS_REL_TOL = 2e-2
DEFAULT_CORRECTNESS_MAX_ABS_TOL = 0.75
DEFAULT_DISTINGUISH_REL_THRESHOLD = 1e-6
DEFAULT_MAX_TOTAL_SECONDS = 900
DEFAULT_SAFETY_MARGIN_SECONDS = 90
EXPECTED_EXCLUSIONS = 8
BOOTSTRAP_SEED = 2027
BOOTSTRAP_RESAMPLES = 5000
TRACE_WINDOW_ANNOTATION = "m3a3a_launch_check_window"
PROBE_DECODE_STEPS = {0: 1, 31: 2, 32: 3, 62: 4}
PROBE_LABELS = (
    "prefill_first_token",
    "early_decode_step0",
    "middle_decode_step31",
    "boundary_decode_step32",
    "final_decode_step62",
)
CELL_IDS = (
    "dense_eager",
    "dense_replay",
    "aa1024_eager",
    "aa1024_replay",
    "aa1536_layers0_7_eager",
    "aa1536_layers0_7_replay",
)
REPRESENTATIONS = ("dense", "aa1024", "aa1536_layers0_7")


class PythiaFullRequestError(RuntimeError):
    """Explicit failure for M3A.3a configuration, correctness or analysis checks."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


PREDICTION = {
    "recorded_before_timing": True,
    "primary_prediction": (
        "AA1024 has lower mean synchronized wall full-request latency than dense under "
        "CUDA Graph replay, with the opposite ordering under eager."
    ),
    "practical_comparison_separate": (
        "Whether partial AA1536 (blocks 0-7 only) meets the original 1.05x synchronized "
        "wall request-speedup target versus dense under the same replay path; no new "
        "selection or quality claim."
    ),
    "historical_quality_context_only": {
        "aa1024": "failed quality constraint; held-out test PPL +44.69% (M2.7 saved evidence)",
        "aa1536_layers0_7": "validation-selected exploratory candidate; validation +2.624% PPL (95% CI 2.415-2.828), held-out test +2.4672% (95% CI 2.3072-2.6221) from M2.5/M2.7 saved evidence",
        "note": "No new quality evaluation or selection; quality results are historical context only.",
    },
    "m3a_2_context": {
        "segment_R_aa1024": 0.8585,
        "segment_R_ci95": [0.8569, 0.8603],
        "note": "M3A.2 eight-step forced-history segment; M3A.3a tests whether the reversal survives a full greedy request with staging included.",
    },
}


@dataclass(frozen=True)
class FullRequestConfig:
    base: fm.FullModelConfig
    prompt_length: int = DEFAULT_PROMPT_LENGTH
    generated_tokens: int = DEFAULT_GENERATED_TOKENS
    prompt_start_offset: int = 0
    prompt_article_count: int = DEFAULT_PROMPT_ARTICLES
    target_request_sets: int = DEFAULT_TARGET_REQUEST_SETS
    matched_prompt_count: int = DEFAULT_MATCHED_PROMPTS
    target_blocks: int = DEFAULT_TARGET_BLOCKS
    warmup_iterations_per_cell_prompt: int = DEFAULT_WARMUP_ITERATIONS
    capture_warmup_iterations: int = DEFAULT_CAPTURE_WARMUP_ITERATIONS
    near_tie_logit_margin: float = DEFAULT_NEAR_TIE_MARGIN
    correctness_rel_frobenius_tol: float = DEFAULT_CORRECTNESS_REL_TOL
    correctness_max_abs_tol: float = DEFAULT_CORRECTNESS_MAX_ABS_TOL
    distinguish_relative_threshold: float = DEFAULT_DISTINGUISH_REL_THRESHOLD
    max_total_seconds: int = DEFAULT_MAX_TOTAL_SECONDS
    safety_margin_seconds: int = DEFAULT_SAFETY_MARGIN_SECONDS
    partial_layers: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.base, fm.FullModelConfig):
            raise ValueError("base must be a FullModelConfig")
        if len(self.base.ranks) != 2:
            raise ValueError("M3A.3a expects two ranks [lower, upper] (1024, 1536 in production)")
        ranks = tuple(int(v) for v in self.base.ranks)
        if ranks[0] >= ranks[1]:
            raise ValueError("ranks must be ascending [lower, upper]")
        if "activation_aware_svd" not in self.base.methods:
            raise ValueError("activation_aware_svd must be in base.methods")
        for name in (
            "prompt_length",
            "generated_tokens",
            "matched_prompt_count",
            "target_blocks",
            "warmup_iterations_per_cell_prompt",
            "capture_warmup_iterations",
            "max_total_seconds",
            "safety_margin_seconds",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.prompt_length != 128 or self.generated_tokens != 64:
            raise ValueError("M3A.3a fixed request requires 128 prompt and 64 generated tokens")
        if self.target_blocks < 10:
            raise ValueError("M3A.3a requires at least ten randomized paired blocks")
        if self.matched_prompt_count < 1 or self.matched_prompt_count > 5:
            raise ValueError("matched_prompt_count must be in 1..5")
        if self.prompt_article_count < self.target_request_sets * 9:
            raise ValueError("prompt_article_count too small for original prompt reference reuse")
        if self.prompt_start_offset < 0:
            raise ValueError("prompt_start_offset must be nonnegative")
        indices = tuple(int(v) for v in self.base.layer_indices)
        if self.partial_layers is None:
            if len(indices) < 2:
                raise ValueError("partial_layers default requires at least two layers")
            partial = indices[: len(indices) // 2]
        else:
            partial = tuple(int(v) for v in self.partial_layers)
        if not partial or len(set(partial)) != len(partial) or any(v not in indices for v in partial):
            raise ValueError("partial_layers must be a non-empty unique subset of layer_indices")
        object.__setattr__(
            self,
            "partial_layers",
            tuple(v for v in indices if v in set(partial)),
        )
        if self.near_tie_logit_margin <= 0.0:
            raise ValueError("near_tie_logit_margin must be positive")
        if self.correctness_rel_frobenius_tol <= 0.0 or self.correctness_max_abs_tol <= 0.0:
            raise ValueError("correctness tolerances must be positive")
        if self.distinguish_relative_threshold <= 0.0:
            raise ValueError("distinguishability threshold must be positive")

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["base"] = self.base.as_dict()
        payload["partial_layers"] = list(self.partial_layers)
        return payload


def default_full_request_config(
    *,
    excluded_validation_article_ids: Sequence[str] = (),
    expected_exclusions: int = 0,
    device: str = "cuda",
    **overrides: Any,
) -> FullRequestConfig:
    base_kwargs: dict[str, Any] = dict(
        excluded_validation_article_ids=tuple(str(v) for v in excluded_validation_article_ids),
        expected_exclusions=int(expected_exclusions),
        device=device,
        ranks=(DEFAULT_LOWER_RANK, DEFAULT_UPPER_RANK),
        alpha=DEFAULT_ALPHA,
        methods=("truncated_svd", "activation_aware_svd"),
    )
    base_overrides = overrides.pop("base", {})
    base_kwargs.update(base_overrides)
    base = fm.full_model_config(**base_kwargs)
    return FullRequestConfig(base=base, **overrides)


def cell_specs(config: FullRequestConfig) -> list[dict[str, Any]]:
    lower_rank, upper_rank = [int(r) for r in config.base.ranks]
    all_layers = tuple(int(v) for v in config.base.layer_indices)
    partial = tuple(int(v) for v in (config.partial_layers or ()))
    partial_tag = f"layers{partial[0]}_{partial[-1]}"
    aa1536_condition = f"activation_aware_svd_r{upper_rank}_{partial_tag}"
    specs: list[dict[str, Any]] = []
    for representation, condition_id, method, rank, replaced_layers, cell_prefix, label in (
        ("dense", fm.DENSE_VARIANT, "dense", None, (), "dense", "Dense BF16"),
        (
            "aa1024",
            f"activation_aware_svd_r{lower_rank}",
            "activation_aware_svd",
            lower_rank,
            all_layers,
            "aa1024",
            f"AA r={lower_rank} all {len(all_layers)}",
        ),
        (
            "aa1536_layers0_7",
            aa1536_condition,
            "activation_aware_svd",
            upper_rank,
            partial,
            "aa1536_layers0_7",
            f"AA r={upper_rank} blocks {partial[0]}-{partial[-1]} only (M2 quality-qualified candidate)",
        ),
    ):
        for mode in ("eager", "replay"):
            specs.append(
                {
                    "cell_id": f"{cell_prefix}_{mode}",
                    "representation": representation,
                    "condition_id": condition_id,
                    "mode": mode,
                    "method": method,
                    "rank": rank,
                    "alpha": float(config.base.alpha) if rank is not None else None,
                    "replaced_layers": tuple(replaced_layers),
                    "label": f"{label} ({mode})",
                }
            )
    return specs


def static_weight_savings(config: FullRequestConfig, spec: Mapping[str, Any]) -> dict[str, Any]:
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
        "replaced_layer_count": len(replaced),
        "replaced_layers": list(replaced),
        "dense_matrix_bf16_bytes_replaced": int(dense_bytes),
        "factor_bf16_bytes_replaced": int(factor_bytes),
        "static_bf16_savings_bytes": int(savings),
        "static_bf16_savings_mib": savings / 1024**2,
    }


def estimate_workspace(config: FullRequestConfig) -> dict[str, Any]:
    base = config.base
    k, n = base.expected_in_features, base.expected_out_features
    layers = tuple(base.layer_indices)
    lower_rank, upper_rank = [int(r) for r in base.ranks]
    aa1024_bytes = len(layers) * 2 * lower_rank * (k + n)
    aa1536_bytes = len(tuple(config.partial_layers or ())) * 2 * upper_rank * (k + n)
    return {
        "components": {
            "three_model_instances_bf16_bytes_estimate": 3 * 1_011_781_632 * 2,
            "shared_train_moments_fp32_bytes": len(layers) * k * k * 4,
            "retained_aa1024_factor_bytes": aa1024_bytes,
            "retained_aa1536_layers0_7_factor_bytes": aa1536_bytes,
            "factor_construction_temporary_cache_bytes_note": "full factor bank for checks built then discarded",
            "graph_initial_kv_bytes_estimate_per_graph": len(layers) * 2 * 16 * 128 * 128 * 2,
            "graph_count_note": "one scored reusable 63-step graph per representation; one temporary diagnostic probe graph per representation is deleted before scoring",
        },
        "aa1024_factor_mib": aa1024_bytes / 1024**2,
        "aa1536_layers0_7_factor_mib": aa1536_bytes / 1024**2,
        "notes": [
            "Three independent model instances (dense, AA1024, AA1536 blocks 0-7) with independent replay graphs and cell buffers.",
            "No prefix KV snapshots are held for scoring; each request performs fresh prefill and feeds its own prefix KV and first token.",
            "No compilation, tuning, backend sweep, quality evaluation or serving experiment.",
        ],
    }


def build_full_request_dry_run_plan(
    config: FullRequestConfig | None = None,
    *,
    reference_prompt_evidence_available: bool = False,
) -> dict[str, Any]:
    if config is None:
        config = default_full_request_config()
    specs = cell_specs(config)
    expected_rows = len(specs) * config.matched_prompt_count * config.target_blocks
    warmup_rows = (
        len(specs) * config.matched_prompt_count * config.warmup_iterations_per_cell_prompt
    )
    worst_case_cost = round(
        (float(config.max_total_seconds) / 3600.0)
        * (0.99 + 2.0 * 0.0473 + 16.0 * 0.008),
        5,
    )
    return {
        "plan_kind": "pythia_cuda_graph_request_offline_dry_run",
        "network_access_performed": False,
        "modal_contacted": False,
        "task_scope": "M3A.3a first M3A.3 workload: full batch-1 128-input/64-output greedy request; explicit CUDA Graph replay for 63 cached decode steps; dense, AA1024, AA1536 blocks0-7",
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
        "representations": {
            "dense": {"condition_id": fm.DENSE_VARIANT, "replaced_layers": []},
            "aa1024": {
                "condition_id": f"activation_aware_svd_r{config.base.ranks[0]}",
                "rank": int(config.base.ranks[0]),
                "alpha": float(config.base.alpha),
                "replaced_layers": [int(v) for v in config.base.layer_indices],
                "factor_dtype": "bfloat16",
                "factor_construction_dtype": "float32",
            },
            "aa1536_layers0_7": {
                "condition_id": f"activation_aware_svd_r{config.base.ranks[1]}_layers{config.partial_layers[0]}_{config.partial_layers[-1]}",
                "rank": int(config.base.ranks[1]),
                "alpha": float(config.base.alpha),
                "replaced_layers": [int(v) for v in config.partial_layers],
                "unreplaced_layers": [
                    int(v)
                    for v in config.base.layer_indices
                    if v not in set(config.partial_layers)
                ],
                "factor_dtype": "bfloat16",
                "factor_construction_dtype": "float32",
                "historical_status": PREDICTION["historical_quality_context_only"]["aa1536_layers0_7"],
            },
        },
        "request_protocol": {
            "batch_size": 1,
            "prompt_length": config.prompt_length,
            "generated_tokens": config.generated_tokens,
            "decode_steps_after_prefill": config.generated_tokens - 1,
            "matched_batch1_prompts": config.matched_prompt_count,
            "prompt_id_rule": "original matched batch-1 prompts prompt_id = set_id 0..4",
            "target_blocks": config.target_blocks,
            "expected_scored_rows": expected_rows,
            "expected_warmup_rows": warmup_rows,
            "each_condition_generates_own_continuation": True,
            "no_forced_histories": True,
            "no_reusable_precomputed_prompt_kv": True,
            "gpu_argmax_and_final_token_head": True,
            "no_early_stop_or_host_reads_between_steps": True,
            "preserve_all_64_output_ids_on_device": True,
            "timed_request_includes": [
                "request-specific reset/input copy",
                "fresh 128-token prefill and first token",
                "post-prefill staging including replay prefix-KV copy/token input",
                "63 cached decode steps with genuine token feedback",
                "any per-request allocation and graph launch",
                "outer synchronized wall boundary",
            ],
            "excluded_from_request_timing": "model loading, factor construction, correctness preflight, capture/warm-up, tokenization/network/queueing",
            "metrics": [
                "synchronized wall full request",
                "CUDA event full request",
                "first-token availability event (request start through first token)",
                "post-prefill staging event",
                "cached decode event",
                "output tokens/s",
                "event phase residual",
            ],
            "primary_metric": "ratio of summed synchronized wall full-request times",
            "bootstrap": "matched whole blocks jointly across six cells; ratios recomputed from sums; 5000 draws seed 2027",
            "no_pooling_with_prior_runs": True,
        },
        "graph_protocol": {
            "capture": "reusable explicit torch.cuda.CUDAGraph per representation for fixed 63-step decode sequence",
            "scratch_inputs_stable_live_buffers": True,
            "feed_fresh_prefix_kv_and_first_generated_token_per_request": True,
            "independent_state_per_representation": True,
            "warmup_on_side_stream_explicit_ordering": True,
            "no_host_sync_at_any_decode_step": True,
            "no_silent_fallback_or_cache_policy_change": True,
            "diagnostic_probe_graph_temporary_for_logits_and_deleted_before_scoring": True,
            "long_graph_first_no_chunking_in_initial_implementation": True,
            "capture_amortization": "incremental capture setup per representation / positive mean request savings vs own eager path, rounded up",
        },
        "validation_protocol": {
            "representations": ["dense", "aa1024", "aa1536_layers0_7"],
            "prompts": "all five matched prompts",
            "native_references": "fresh native eager cached model forward with its own cache per prompt",
            "tokens": "all 64 generated tokens",
            "logits_probes": list(PROBE_LABELS),
            "final_kv": "final KV contents and per-layer length 191",
            "positions_and_masks": "prefill 0-127 and decode 128-190 with masks 129-191",
            "stale_state": "A -> B -> A replay on distinguished prompts; repeated replay without restaging",
            "genuine_feedback": "all generated tokens matched to native reference and distinct prompts distinguished",
            "stop_invalid_paths_before_scoring": True,
        },
        "workspace": estimate_workspace(config),
        "estimated_work": {
            "svd_count_expected": 2 * len(config.base.layer_indices),
            "expected_scored_rows": expected_rows,
            "expected_warmup_rows": warmup_rows,
            "estimated_runtime_seconds_range": [180, 520],
            "estimated_expected_direct_cost_usd_range": [0.06, 0.18],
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
        "exact_remote_command_after_authorization": "uv run --extra pilot modal run experiments/modal_a10_pythia_cuda_graph_request.py",
    }


def write_full_request_dry_run(
    output_root: Path | str,
    config: FullRequestConfig | None = None,
    *,
    reference_prompt_evidence_available: bool = False,
) -> tuple[Path, dict[str, Any]]:
    plan = build_full_request_dry_run_plan(
        config, reference_prompt_evidence_available=reference_prompt_evidence_available
    )
    run_dir = create_run_directory(Path(output_root), "pythia_cuda_graph_request_dry_run")
    payload = {"run_id": run_dir.name, **plan}
    h4.write_json_overwrite(run_dir / "dry_run.json", payload)
    return run_dir, payload


# ---------------------------------------------------------------------------
# Plans and analysis
# ---------------------------------------------------------------------------


def balanced_warmup_plan(
    config: FullRequestConfig, cells: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    order = 0
    for round_index in range(int(config.warmup_iterations_per_cell_prompt)):
        cell_order = list(cells)
        prompt_order = list(range(int(config.matched_prompt_count)))
        if round_index % 2 == 1:
            cell_order = list(reversed(cell_order))
            prompt_order = list(reversed(prompt_order))
        for cell in cell_order:
            for prompt_id in prompt_order:
                plan.append(
                    {
                        "warmup_round": round_index,
                        "warmup_order_index": order,
                        "cell_id": cell["cell_id"],
                        "prompt_id": int(prompt_id),
                    }
                )
                order += 1
    return plan


def build_scoring_plan(
    config: FullRequestConfig,
    cells: Sequence[Mapping[str, Any]],
    *,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    rng = random.Random(int(seed))
    all_pairs = [
        (cell["cell_id"], prompt_id)
        for prompt_id in range(int(config.matched_prompt_count))
        for cell in cells
    ]
    blocks: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    for block_index in range(int(config.target_blocks)):
        order_pairs = list(all_pairs)
        rng.shuffle(order_pairs)
        block_entries: list[dict[str, Any]] = []
        cell_position: dict[int, int] = {}
        for request_order, (cell_id, prompt_id) in enumerate(order_pairs):
            pos = cell_position.get(int(prompt_id), 0)
            cell_position[int(prompt_id)] = pos + 1
            entry = {
                "block_index": int(block_index),
                "prompt_id": int(prompt_id),
                "cell_id": str(cell_id),
                "cell_order_in_prompt": int(pos),
                "request_order_in_block": int(request_order),
            }
            block_entries.append(entry)
            entries.append(entry)
        blocks.append({"block_index": int(block_index), "entries": block_entries})
    expected = len(all_pairs) * int(config.target_blocks)
    if len(entries) != expected:
        raise PythiaFullRequestError("scoring plan row count mismatch")
    return {
        "seed": int(seed),
        "blocks": blocks,
        "entries": entries,
        "expected_rows": int(expected),
        "cells": [c["cell_id"] for c in cells],
        "prompts": int(config.matched_prompt_count),
        "blocks_count": int(config.target_blocks),
    }


def _derive_metrics(sums: Mapping[str, float]) -> dict[str, float]:
    de = float(sums["dense_eager"])
    dr = float(sums["dense_replay"])
    ae = float(sums["aa1024_eager"])
    ar = float(sums["aa1024_replay"])
    pe = float(sums["aa1536_layers0_7_eager"])
    pr = float(sums["aa1536_layers0_7_replay"])
    return {
        # dense/variant speedups in each runtime (>1 means variant faster than dense)
        "aa1024_eager_dense_speedup": de / ae,
        "aa1024_replay_dense_speedup": dr / ar,
        "aa1536_layers0_7_eager_dense_speedup": de / pe,
        "aa1536_layers0_7_replay_dense_speedup": dr / pr,
        # variant/dense latency ratios (<1 means variant faster)
        "aa1024_eager_dense_ratio": ae / de,
        "aa1024_replay_dense_ratio": ar / dr,
        "aa1536_layers0_7_eager_dense_ratio": pe / de,
        "aa1536_layers0_7_replay_dense_ratio": pr / dr,
        # eager/replay speedups within each representation
        "dense_eager_replay_speedup": de / dr,
        "aa1024_eager_replay_speedup": ae / ar,
        "aa1536_layers0_7_eager_replay_speedup": pe / pr,
        # M3A.2-style ratio of ratios on full requests
        "R_aa1024_full": (ar / dr) / (ae / de),
        "R_aa1536_layers0_7_full": (pr / dr) / (pe / de),
    }


def analyze_full_request_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: FullRequestConfig,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    import numpy as np

    cells = list(CELL_IDS)
    prompts = int(config.matched_prompt_count)
    blocks = int(config.target_blocks)
    index: dict[tuple[int, int, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (int(row["block_index"]), int(row["prompt_id"]), str(row["cell_id"]))
        if key in index:
            raise PythiaFullRequestError(f"duplicate full-request key {key}")
        index[key] = row
    expected_keys = {
        (b, p, c)
        for b in range(blocks)
        for p in range(prompts)
        for c in cells
    }
    if set(index.keys()) != expected_keys:
        missing = expected_keys - set(index.keys())
        extra = set(index.keys()) - expected_keys
        raise PythiaFullRequestError(
            f"incomplete full-request coverage missing={len(missing)} extra={len(extra)}"
        )
    for key, row in index.items():
        for field in (
            "wall_request_seconds",
            "request_event_seconds",
            "first_token_availability_seconds",
            "post_prefill_staging_seconds",
            "decode_total_seconds",
        ):
            val = float(row[field])
            if not (math.isfinite(val) and val > 0.0):
                raise PythiaFullRequestError(f"invalid {field} at {key}")
        if int(row["prompt_tokens"]) != config.prompt_length or int(row["generated_tokens"]) != config.generated_tokens or int(row["decode_steps"]) != config.generated_tokens - 1:
            raise PythiaFullRequestError("request prompt/generated/decode count mismatch")
        if int(row["final_cache_length"]) != config.prompt_length + config.generated_tokens - 1:
            raise PythiaFullRequestError("final cache length mismatch")
    # Prompt identity must pair all six cells for each block/prompt.
    for b in range(blocks):
        for p in range(prompts):
            prompt_ids = {str(index[(b, p, c)]["prompt_ids"]) for c in cells}
            if len(prompt_ids) != 1:
                raise PythiaFullRequestError(f"prompt id mismatch at block={b} prompt={p}")

    block_ids = list(range(blocks))
    n_obs_per_cell = blocks * prompts
    metric_names = (
        "wall_request_seconds",
        "request_event_seconds",
        "first_token_availability_seconds",
        "post_prefill_staging_seconds",
        "decode_total_seconds",
    )
    metric_results: dict[str, Any] = {}
    for metric in metric_names:
        arrays = {
            cid: np.asarray(
                [
                    sum(
                        float(index[(b, p, cid)][metric])
                        for p in range(prompts)
                    )
                    for b in range(blocks)
                ],
                dtype=np.float64,
            )
            for cid in cells
        }
        total_sums = {cid: float(arrays[cid].sum()) for cid in cells}
        rng = np.random.default_rng(int(seed))
        draws = rng.integers(0, blocks, size=(int(resamples), blocks))
        sampled = {cid: arrays[cid][draws].sum(axis=1) for cid in cells}
        absolute: dict[str, Any] = {}
        for cid in cells:
            vals = [float(index[(b, p, cid)][metric]) for b in range(blocks) for p in range(prompts)]
            absolute[cid] = {
                "observations": len(vals),
                "mean_seconds": statistics.mean(vals),
                "median_seconds": statistics.median(vals),
                "min_seconds": min(vals),
                "max_seconds": max(vals),
                "per_decode_step_mean_seconds": statistics.mean(vals)
                / max(int(config.generated_tokens) - 1, 1)
                if metric == "decode_total_seconds"
                else None,
                "mean_ci95_low": float(np.percentile(sampled[cid] / n_obs_per_cell, 2.5)),
                "mean_ci95_high": float(np.percentile(sampled[cid] / n_obs_per_cell, 97.5)),
            }
        # Output tokens/s medians for wall clock.
        if metric == "wall_request_seconds":
            for cid in cells:
                vals = [
                    float(index[(b, p, cid)]["output_tokens_per_second_wall"])
                    for b in range(blocks)
                    for p in range(prompts)
                ]
                absolute[cid]["median_output_tokens_per_second_wall"] = statistics.median(vals)
                absolute[cid]["mean_output_tokens_per_second_wall"] = statistics.mean(vals)
        derived_point = _derive_metrics(total_sums)
        # Add practical target point from wall metric only.
        if metric == "wall_request_seconds":
            derived_point["aa1536_layers0_7_replay_practical_speedup"] = derived_point[
                "aa1536_layers0_7_replay_dense_speedup"
            ]
        # Decode-specific R metrics for decode_total_seconds metric.
        if metric == "decode_total_seconds":
            derived_point["R_aa1024_decode"] = derived_point["R_aa1024_full"]
            derived_point["R_aa1536_layers0_7_decode"] = derived_point["R_aa1536_layers0_7_full"]
        derived_ci: dict[str, dict[str, Any]] = {}
        for name, point in derived_point.items():
            draw_vals = []
            for i in range(int(resamples)):
                sums_i = {cid: float(sampled[cid][i]) for cid in cells}
                if name == "aa1536_layers0_7_replay_practical_speedup":
                    draw_vals.append(sums_i["dense_replay"] / sums_i["aa1536_layers0_7_replay"])
                elif name == "R_aa1024_decode":
                    draw_vals.append(_derive_metrics(sums_i)["R_aa1024_full"])
                elif name == "R_aa1536_layers0_7_decode":
                    draw_vals.append(_derive_metrics(sums_i)["R_aa1536_layers0_7_full"])
                else:
                    draw_vals.append(_derive_metrics(sums_i)[name])
            arr = np.asarray(draw_vals, dtype=np.float64)
            low, high = np.percentile(arr, [2.5, 97.5])
            derived_ci[name] = {
                "point_ratio_of_sums": float(point),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "bootstrap_unit": "matched whole blocks jointly across six cells; ratios recomputed from sums",
            }
        # Block estimates.
        block_estimates: list[dict[str, Any]] = []
        for b in range(blocks):
            block_means = {
                cid: sum(
                    float(index[(b, p, cid)][metric]) for p in range(prompts)
                )
                / prompts
                for cid in cells
            }
            block_derived = _derive_metrics(block_means)
            if metric == "wall_request_seconds":
                block_derived["aa1536_layers0_7_replay_practical_speedup"] = block_derived[
                    "aa1536_layers0_7_replay_dense_speedup"
                ]
            if metric == "decode_total_seconds":
                block_derived["R_aa1024_decode"] = block_derived["R_aa1024_full"]
                block_derived["R_aa1536_layers0_7_decode"] = block_derived[
                    "R_aa1536_layers0_7_full"
                ]
            block_estimates.append(
                {
                    "block_index": b,
                    "cell_means_seconds": block_means,
                    "derived": block_derived,
                }
            )
        spread: dict[str, float] = {}
        for name in derived_point:
            vals = [float(b["derived"][name]) for b in block_estimates]
            med = statistics.median(vals)
            spread[name] = (
                (max(vals) - min(vals)) / med * 100.0 if med != 0 else 0.0
            )
        cell_spread: dict[str, float] = {}
        for cid in cells:
            vals = [float(b["cell_means_seconds"][cid]) for b in block_estimates]
            med = statistics.median(vals)
            cell_spread[cid] = (
                (max(vals) - min(vals)) / med * 100.0 if med != 0 else 0.0
            )
        metric_results[metric] = {
            "primary": metric == "wall_request_seconds",
            "absolute": absolute,
            "derived": derived_ci,
            "block_estimates": block_estimates,
            "block_spread_pct_of_median": spread,
            "cell_block_spread_pct_of_median": cell_spread,
            "spread_above_5pct": {k: bool(v > 5.0) for k, v in spread.items()},
        }
    # Primary prediction checks on synchronized wall full requests.
    wall = metric_results["wall_request_seconds"]
    aa_eager_ratio = wall["derived"]["aa1024_eager_dense_ratio"]
    aa_replay_ratio = wall["derived"]["aa1024_replay_dense_ratio"]
    prediction_checks = {
        "prediction_text": PREDICTION["primary_prediction"],
        "aa1024_eager_slower_than_dense": bool(
            aa_eager_ratio["point_ratio_of_sums"] > 1.0
        ),
        "aa1024_replay_faster_than_dense": bool(
            aa_replay_ratio["point_ratio_of_sums"] < 1.0
        ),
        "opposite_ordering_prediction_supported": bool(
            aa_eager_ratio["point_ratio_of_sums"] > 1.0
            and aa_replay_ratio["point_ratio_of_sums"] < 1.0
        ),
        "aa1024_eager_vs_dense_ratio": aa_eager_ratio,
        "aa1024_replay_vs_dense_ratio": aa_replay_ratio,
        "note": "Point estimates evaluated as preregistered; intervals reported alongside; no pooling with earlier runs.",
    }
    practical = wall["derived"]["aa1536_layers0_7_replay_practical_speedup"]
    practical_checks = {
        "comparison": "AA1536 blocks 0-7 vs dense under identical replay path; synchronized wall full-request speedup",
        "target_speedup": 1.05,
        "speedup": practical,
        "point_reaches_1_05": bool(practical["point_ratio_of_sums"] >= 1.05),
        "interval_clears_1_05": bool(practical["ci95_low"] >= 1.05),
        "interval_crosses_1_05": bool(
            practical["ci95_low"] < 1.05 <= practical["ci95_high"]
        ),
        "interval_below_1_05": bool(practical["ci95_high"] < 1.05),
        "note": "Kept separate from the primary AA1024 mechanism prediction; historical quality context only.",
    }
    return {
        "rows_verified": len(rows),
        "cells": cells,
        "prompts": prompts,
        "blocks": blocks,
        "observations_per_cell": n_obs_per_cell,
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
        "primary_metric": "wall_request_seconds",
        "metrics": metric_results,
        "prediction_checks": prediction_checks,
        "practical_comparison": practical_checks,
        "ratio_of_ratios_definition": (
            "R = (variant_replay / dense_replay) / (variant_eager / dense_eager) using ratio of sums/"
            "matched means; computed on full requests (wall and event) and cached decode (event)."
        ),
        "time_change_definition": "100*(1/speedup - 1)",
    }


# ---------------------------------------------------------------------------
# Request execution helpers and graph backend
# ---------------------------------------------------------------------------


def _make_buffers(
    *,
    config: FullRequestConfig,
    device: str,
    torch: Any,
    vocab_size: int,
    logits_dtype: Any,
    with_probes: bool,
) -> dict[str, Any]:
    prefix_len = int(config.prompt_length)
    gen = int(config.generated_tokens)
    total_len = prefix_len + gen - 1
    buffers = {
        "prompt_buffer": torch.empty((1, prefix_len), dtype=torch.long, device=device),
        "token_buffer": torch.empty((1, 1), dtype=torch.long, device=device),
        "mask_full": torch.ones((1, total_len), dtype=torch.long, device=device),
        "tokens_out": torch.empty((gen,), dtype=torch.long, device=device),
        "probes_buffer": (
            torch.empty((len(PROBE_LABELS), vocab_size), dtype=logits_dtype, device=device)
            if with_probes
            else None
        ),
    }
    return buffers


def request_decode_segment(
    *,
    backbone: Any,
    interface: Any,
    head: Any,
    initial_cache: Any,
    token_buffer: Any,
    mask_full: Any,
    tokens_out: Any,
    probes_buffer: Any,
    probe_map: Mapping[int, int] | None,
    prefix_length: int,
    decode_steps: int,
    torch: Any,
) -> Any:
    """63 cached decode steps with genuine on-device token feedback and token retention."""
    past = initial_cache
    with torch.no_grad():
        for step in range(int(decode_steps)):
            mask_slice = mask_full[:, : int(prefix_length) + 1 + step]
            hidden, past = call_backbone_cached_with_interface(
                backbone,
                interface,
                token_buffer,
                mask_slice,
                past,
                use_cache=True,
            )
            logits = last_token_logits(head, hidden, torch)
            token_ids = torch.argmax(logits[:, -1, :], dim=-1)
            tokens_out[step + 1].copy_(token_ids[0])
            token_buffer.copy_(token_ids.view(1, 1))
            if probes_buffer is not None and probe_map is not None and step in probe_map:
                probes_buffer[int(probe_map[step])].copy_(logits[0, 0])
    return past


def prefill_request(
    *,
    backbone: Any,
    interface: Any,
    head: Any,
    prompt_buffer: Any,
    mask_full: Any,
    prompt_length: int,
    torch: Any,
) -> tuple[Any, Any, Any]:
    with torch.no_grad():
        hidden, past = call_backbone_cached_with_interface(
            backbone,
            interface,
            prompt_buffer,
            mask_full[:, : int(prompt_length)],
            None,
            use_cache=True,
        )
        logits = last_token_logits(head, hidden, torch)
        token1 = torch.argmax(logits[:, -1, :], dim=-1)
    return past, logits, token1


def execute_full_request(
    *,
    model: Any,
    backbone: Any,
    interface: Any,
    head: Any,
    buffers: Mapping[str, Any],
    prompt_tokens: Any,
    mode: str,
    handle: Mapping[str, Any] | None,
    config: FullRequestConfig,
    torch: Any,
    device: str,
    use_probes: bool = False,
) -> dict[str, Any]:
    """Execute one full warm request; timing includes input copy through final token."""
    prompt_length = int(config.prompt_length)
    decode_steps = int(config.generated_tokens) - 1
    probe_map = PROBE_DECODE_STEPS if use_probes and buffers.get("probes_buffer") is not None else None
    probes_buffer = buffers.get("probes_buffer") if probe_map is not None else None
    if mode == "replay":
        if handle is None or not bool(handle.get("is_real_cuda_graph")):
            raise PythiaFullRequestError("replay request requires a captured real CUDA graph handle")
        token_buffer = handle["token_buffer"]
        mask_full = handle["mask_full"]
        tokens_out = handle["tokens_out"]
        if token_buffer is not buffers["token_buffer"] or mask_full is not buffers["mask_full"] or tokens_out is not buffers["tokens_out"]:
            raise PythiaFullRequestError("replay handle buffers do not match request cell buffers")
    else:
        token_buffer = buffers["token_buffer"]
        mask_full = buffers["mask_full"]
        tokens_out = buffers["tokens_out"]

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    if str(device).startswith("cuda"):
        events = {
            "start": torch.cuda.Event(enable_timing=True),
            "first": torch.cuda.Event(enable_timing=True),
            "staging": torch.cuda.Event(enable_timing=True),
            "end": torch.cuda.Event(enable_timing=True),
        }
    else:
        events = {
            "start": None,
            "first": None,
            "staging": None,
            "end": None,
        }
    start_marker = h4._record_event(torch, device, events["start"])
    wall_start = time.perf_counter()
    buffers["prompt_buffer"].copy_(prompt_tokens)
    past, prefill_logits, token1 = prefill_request(
        backbone=backbone,
        interface=interface,
        head=head,
        prompt_buffer=buffers["prompt_buffer"],
        mask_full=mask_full,
        prompt_length=prompt_length,
        torch=torch,
    )
    if probes_buffer is not None:
        probes_buffer[0].copy_(prefill_logits[0, 0])
    first_marker = h4._record_event(torch, device, events["first"])
    # Post-prefill staging: first token retention/input and replay prefix KV copy.
    tokens_out[0].copy_(token1[0])
    token_buffer.copy_(token1.view(1, 1))
    if mode == "replay":
        prefix_kv = cache_layer_tensors(past)
        initial_kv = handle["initial_kv"]
        if len(prefix_kv) != len(initial_kv):
            raise PythiaFullRequestError("prefix KV layer count mismatch in replay staging")
        for (pk, pv), (bk, bv) in zip(prefix_kv, initial_kv):
            if pk is None or pv is None:
                raise PythiaFullRequestError("prefill prefix KV unavailable")
            if tuple(bk.shape) != tuple(pk.shape) or tuple(bv.shape) != tuple(pv.shape):
                raise PythiaFullRequestError("prefix KV shape mismatch in replay staging")
            bk.copy_(pk)
            bv.copy_(pv)
    staging_marker = h4._record_event(torch, device, events["staging"])
    if mode == "replay":
        handle["graph"].replay()
        past_final = handle["past_final_cache"]
    else:
        past_final = request_decode_segment(
            backbone=backbone,
            interface=interface,
            head=head,
            initial_cache=past,
            token_buffer=token_buffer,
            mask_full=mask_full,
            tokens_out=tokens_out,
            probes_buffer=probes_buffer,
            probe_map=probe_map,
            prefix_length=prompt_length,
            decode_steps=decode_steps,
            torch=torch,
        )
    end_marker = h4._record_event(torch, device, events["end"])
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    wall_end = time.perf_counter()
    first_s = h4._elapsed_seconds(torch, device, start_marker, first_marker)
    staging_s = h4._elapsed_seconds(torch, device, first_marker, staging_marker)
    decode_s = h4._elapsed_seconds(torch, device, staging_marker, end_marker)
    request_event_s = h4._elapsed_seconds(torch, device, start_marker, end_marker)
    wall_s = wall_end - wall_start
    return {
        "wall_request_seconds": wall_s,
        "request_event_seconds": request_event_s,
        "first_token_availability_seconds": first_s,
        "post_prefill_staging_seconds": staging_s,
        "decode_total_seconds": decode_s,
        "event_phase_residual_seconds": request_event_s - (first_s + staging_s + decode_s),
        "output_tokens_per_second_wall": float(config.generated_tokens) / max(wall_s, 1e-12),
        "output_tokens_per_second_event": float(config.generated_tokens)
        / max(request_event_s, 1e-12),
        "final_cache_length": get_cache_length(past_final),
        "tokens_out": tokens_out,
        "past_final": past_final,
        "probes_buffer": probes_buffer,
        "mode": mode,
        "event_clock": "cuda_event" if str(device).startswith("cuda") else "cpu_wall_fixture",
    }


def build_scratch_state(
    *,
    backbone: Any,
    interface: Any,
    head: Any,
    prompt_tokens: Any,
    mask_full: Any,
    prompt_length: int,
    torch: Any,
) -> tuple[Any, Any]:
    scratch_prompt = prompt_tokens.clone()
    past, _logits, token1 = prefill_request(
        backbone=backbone,
        interface=interface,
        head=head,
        prompt_buffer=scratch_prompt,
        mask_full=mask_full,
        prompt_length=prompt_length,
        torch=torch,
    )
    return past, token1


class TorchRequestGraphBackend:
    """Explicit torch.cuda.CUDAGraph capture/replay for the 63-step decode segment."""

    is_real_cuda_graph = True

    def __init__(self, torch: Any, device: str) -> None:
        self.torch = torch
        self.device = device

    def capture_request_graph(
        self,
        *,
        segment_fn: Callable[[Any, Any, Any, Any, Any], Any],
        build_scratch_state_fn: Callable[[], tuple[Any, Any]],
        token_buffer: Any,
        mask_full: Any,
        tokens_out: Any,
        probes_buffer: Any,
        probe_map: Mapping[int, int] | None,
        warmup_iterations: int,
    ) -> dict[str, Any]:
        torch = self.torch
        if not str(self.device).startswith("cuda") or not torch.cuda.is_available():
            raise PythiaFullRequestError(
                "torch.cuda.CUDAGraph backend requires CUDA; no fallback is used"
            )
        capture_started = time.perf_counter()
        warmup_started = time.perf_counter()
        torch.cuda.synchronize()
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(int(warmup_iterations)):
                warm_cache, warm_first = build_scratch_state_fn()
                token_buffer.copy_(warm_first.view(1, 1))
                tokens_out[0].copy_(warm_first[0])
                segment_fn(warm_cache, token_buffer, mask_full, tokens_out, probes_buffer)
        torch.cuda.current_stream().wait_stream(side_stream)
        torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - warmup_started
        # A fresh scratch state is used for capture so warm-up caches are not captured.
        initial_cache, scratch_first = build_scratch_state_fn()
        token_buffer.copy_(scratch_first.view(1, 1))
        tokens_out[0].copy_(scratch_first[0])
        torch.cuda.synchronize()
        initial_kv = cache_layer_tensors(initial_cache)
        if not initial_kv or any(k is None or v is None for k, v in initial_kv):
            raise PythiaFullRequestError("capture initial prefix KV unavailable")
        initial_lengths = get_cache_lengths_per_layer(initial_cache)
        graph = torch.cuda.CUDAGraph()
        capture_begin = time.perf_counter()
        with torch.cuda.graph(graph):
            past_final = segment_fn(
                initial_cache,
                token_buffer,
                mask_full,
                tokens_out,
                probes_buffer,
            )
        torch.cuda.synchronize()
        capture_seconds = time.perf_counter() - capture_begin
        final_kv = cache_layer_tensors(past_final)
        if not final_kv or any(k is None or v is None for k, v in final_kv):
            raise PythiaFullRequestError("captured final KV tensors unavailable")
        final_lengths = get_cache_lengths_per_layer(past_final)
        return {
            "backend": "torch.cuda.CUDAGraph",
            "is_real_cuda_graph": True,
            "graph": graph,
            "initial_kv": list(initial_kv),
            "final_kv": final_kv,
            "past_final_cache": past_final,
            "token_buffer": token_buffer,
            "mask_full": mask_full,
            "tokens_out": tokens_out,
            "probes_buffer": probes_buffer,
            "probe_map": dict(probe_map) if probe_map is not None else None,
            "initial_cache_lengths": initial_lengths,
            "captured_final_cache_lengths": final_lengths,
            "warmup_iterations": int(warmup_iterations),
            "warmup_seconds": warmup_seconds,
            "capture_seconds": capture_seconds,
            "total_capture_seconds": time.perf_counter() - capture_started,
            "side_stream_warmup_ordered": True,
        }

    def replay_request(self, handle: Mapping[str, Any]) -> None:
        if not bool(handle.get("is_real_cuda_graph")):
            raise PythiaFullRequestError("replay handle is not a real CUDA graph")
        handle["graph"].replay()


# ---------------------------------------------------------------------------
# Native reference and validation helpers
# ---------------------------------------------------------------------------


def native_eager_reference_request(
    *,
    model: Any,
    prompt_tokens: Any,
    config: FullRequestConfig,
    torch: Any,
    device: str,
    native_cache_factory: Callable[[Any], Any] | None = None,
    recorder: Any | None = None,
) -> dict[str, Any]:
    prompt_length = int(config.prompt_length)
    decode_steps = int(config.generated_tokens) - 1
    total_len = prompt_length + decode_steps
    mask_full = torch.ones((1, total_len), dtype=torch.long, device=device)
    forward_info = h4d._native_model_forward_info(model)
    cache = h4d._create_native_cache(model, native_cache_factory)
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 50304))
    head_dtype = torch.bfloat16
    try:
        head_dtype = fm.get_lm_head(model)[0].weight.dtype
    except Exception:
        pass
    probes = torch.empty((len(PROBE_LABELS), vocab_size), dtype=head_dtype, device=device)
    with torch.no_grad():
        result = h4d._native_lm_forward(
            model=model,
            forward_info=forward_info,
            input_ids=prompt_tokens,
            attention_mask=mask_full[:, :prompt_length],
            cache=cache,
            use_cache=True,
            logits_to_keep_one=True,
            torch=torch,
        )
        logits = result["last_logits"]
        cache = result["output_cache"] if result.get("output_cache") is not None else cache
        token = torch.argmax(logits, dim=-1)
        token_list = [token]
        probes[0].copy_(logits[0])
        for step in range(decode_steps):
            result = h4d._native_lm_forward(
                model=model,
                forward_info=forward_info,
                input_ids=token.view(1, 1),
                attention_mask=mask_full[:, : prompt_length + 1 + step],
                cache=cache,
                use_cache=True,
                logits_to_keep_one=True,
                torch=torch,
            )
            logits = result["last_logits"]
            cache = result["output_cache"] if result.get("output_cache") is not None else cache
            token = torch.argmax(logits, dim=-1)
            token_list.append(token)
            if step in PROBE_DECODE_STEPS:
                probes[PROBE_DECODE_STEPS[step]].copy_(logits[0])
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        tokens = torch.stack(token_list, dim=0).reshape(-1)
        final_kv = [(k.detach().clone(), v.detach().clone()) for k, v in cache_layer_tensors(cache)]
        final_lengths = get_cache_lengths_per_layer(cache)
        return {
            "tokens": tokens,
            "probes": probes,
            "final_kv": final_kv,
            "final_lengths": final_lengths,
            "finite": bool(torch.isfinite(probes.float()).all().item()),
            "logits_to_keep_used": bool(result.get("logits_to_keep_used")),
        }


def _compare_tokens(ref_tokens: Any, other_tokens: Any, torch: Any) -> dict[str, Any]:
    if tuple(ref_tokens.shape) != tuple(other_tokens.shape):
        raise PythiaFullRequestError("token stack shape mismatch")
    agreement = ref_tokens == other_tokens
    return {
        "length": int(ref_tokens.numel()),
        "exact_equal": bool(torch.equal(ref_tokens, other_tokens)),
        "greedy_agreement_count": int(agreement.sum().item()),
        "greedy_mismatch_count": int((~agreement).sum().item()),
        "token_ids_returned": False,
    }


def _compare_probes(
    ref_probes: Any,
    other_probes: Any,
    *,
    config: FullRequestConfig,
    torch: Any,
) -> dict[str, Any]:
    per_probe: dict[str, Any] = {}
    all_ok = True
    for index, label in enumerate(PROBE_LABELS):
        metrics = dp.compare_logits_compact(
            ref_probes[index : index + 1],
            other_probes[index : index + 1],
            near_tie_margin=float(config.near_tie_logit_margin),
            torch=torch,
        )
        ok = bool(
            metrics["finite"]
            and not metrics["large_margin_greedy_change_count"]
            and float(metrics["relative_frobenius_error"]) <= config.correctness_rel_frobenius_tol
            and float(metrics["max_abs_error"]) <= config.correctness_max_abs_tol
        )
        per_probe[label] = {**metrics, "passed_existing_policy": ok}
        all_ok = all_ok and ok
    return {"per_probe": per_probe, "all_passed_existing_policy": bool(all_ok)}


def _capture_position_records(
    *,
    model: Any,
    torch: Any,
    run_callable: Callable[[], Any],
    expected_prefill: bool,
    config: FullRequestConfig,
) -> dict[str, Any]:
    """Record positions/masks for an eager diagnostic schedule only (never during scoring)."""
    recorder = h4d._LayerStepRecorder(model, torch)
    recorder.attach()
    try:
        run_callable()
    finally:
        recorder.close()
    records = list(recorder.records)
    prompt_length = int(config.prompt_length)
    decode_steps = int(config.generated_tokens) - 1
    expected_count = (1 if expected_prefill else 0) + decode_steps
    rows = []
    ok = len(records) == expected_count
    idx = 0
    if expected_prefill:
        if idx < len(records):
            check = h4d._verify_position_and_mask(
                record=records[idx],
                expected_positions=list(range(prompt_length)),
                expected_q_len=prompt_length,
                expected_kv_len=prompt_length,
                expected_2d_mask_shape=(1, prompt_length),
                batch_size=1,
                torch=torch,
            )
            rows.append({"kind": "prefill", **check})
            ok = ok and check["positions_ok"] and check["mask_ok"] and check["mask_allowed_counts_ok"]
        idx += 1
    for step in range(decode_steps):
        if idx < len(records):
            check = h4d._verify_position_and_mask(
                record=records[idx],
                expected_positions=[prompt_length + step],
                expected_q_len=1,
                expected_kv_len=prompt_length + 1 + step,
                expected_2d_mask_shape=(1, prompt_length + 1 + step),
                batch_size=1,
                torch=torch,
            )
            rows.append({"kind": f"decode_step_{step}", **check})
            ok = ok and check["positions_ok"] and check["mask_ok"] and check["mask_allowed_counts_ok"]
        idx += 1
    return {
        "expected_layer_calls": expected_count,
        "observed_layer_calls": len(records),
        "all_positions_ok": bool(ok),
        "rows": rows,
    }


def verify_representation_storage(
    *,
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    config: FullRequestConfig,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    expected_replaced = tuple(int(v) for v in spec.get("replaced_layers", ()))
    all_layers = tuple(int(v) for v in config.base.layer_indices)
    factored_layers = []
    factor_bytes = 0
    factor_dtypes: set[str] = set()
    for info in target_infos:
        layer = int(info["layer_index"])
        module = model.get_submodule(str(info["module_name"]))
        if fm.is_factored_linear(module):
            factored_layers.append(layer)
            factor_bytes += int(module.weight_a.numel() * module.weight_a.element_size())
            factor_bytes += int(module.weight_b.numel() * module.weight_b.element_size())
            factor_dtypes.add(str(module.weight_a.dtype))
            factor_dtypes.add(str(module.weight_b.dtype))
            if module.rank != int(spec["rank"]) or module.method != str(spec["method"]):
                raise PythiaFullRequestError(f"layer {layer} factor metadata mismatch")
            if module.bias is None or module.bias is not info["module"].bias:
                raise PythiaFullRequestError(f"layer {layer} original bias object not preserved")
            if str(module.weight_a.dtype) != "torch.bfloat16" or str(module.weight_b.dtype) != "torch.bfloat16":
                raise PythiaFullRequestError(f"layer {layer} factor dtype not BF16")
        else:
            if layer in expected_replaced:
                raise PythiaFullRequestError(f"expected factored layer {layer} is dense")
    if tuple(factored_layers) != tuple(v for v in all_layers if v in set(expected_replaced)):
        raise PythiaFullRequestError(
            f"factored layers {factored_layers} do not match expected {expected_replaced}"
        )
    savings = static_weight_savings(config, spec)
    return {
        "representation": spec["representation"],
        "condition_id": spec["condition_id"],
        "method": spec["method"],
        "rank": spec["rank"],
        "alpha": spec["alpha"],
        "replaced_layers": list(expected_replaced),
        "unreplaced_layers": [v for v in all_layers if v not in set(expected_replaced)],
        "factored_layers_verified": factored_layers,
        "factored_module_count": len(factored_layers),
        "factor_dtypes": sorted(factor_dtypes),
        "measured_factor_bf16_bytes": int(factor_bytes),
        "expected_factor_bf16_bytes": int(savings["factor_bf16_bytes_replaced"]),
        "dense_matrix_bf16_bytes_replaced": int(savings["dense_matrix_bf16_bytes_replaced"]),
        "static_bf16_savings_bytes": int(savings["static_bf16_savings_bytes"]),
        "static_bf16_savings_mib": float(savings["static_bf16_savings_mib"]),
        "measured_bytes_match_expected": bool(
            factor_bytes == int(savings["factor_bf16_bytes_replaced"])
        ),
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


SCORED_FIELDS = [
    "cell_id",
    "representation",
    "condition_id",
    "mode",
    "method",
    "rank",
    "alpha",
    "replaced_layers",
    "block_index",
    "prompt_id",
    "prompt_ids",
    "prompt_article_id",
    "cell_order_in_prompt",
    "request_order_in_block",
    "prompt_tokens",
    "generated_tokens",
    "decode_steps",
    "output_tokens_total",
    "wall_request_seconds",
    "request_event_seconds",
    "first_token_availability_seconds",
    "post_prefill_staging_seconds",
    "decode_total_seconds",
    "event_phase_residual_seconds",
    "output_tokens_per_second_wall",
    "output_tokens_per_second_event",
    "final_cache_length",
    "mode_is_real_cuda_graph",
    "event_clock",
    "timing_domain",
]

WARMUP_FIELDS = [
    "cell_id",
    "representation",
    "condition_id",
    "mode",
    "warmup_round",
    "warmup_order_index",
    "prompt_id",
    "wall_request_seconds",
    "request_event_seconds",
    "first_token_availability_seconds",
    "post_prefill_staging_seconds",
    "decode_total_seconds",
    "final_cache_length",
    "timing_domain",
]

VALIDATION_FIELDS = ["variant", "check", "passed", "value", "tolerance", "note"]


def _lightweight_launch_check(
    *,
    cells: Mapping[str, Mapping[str, Any]],
    prompt_tokens_by_id: Mapping[int, Any],
    config: FullRequestConfig,
    device: str,
    run_path: Path,
    torch: Any,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
    """One short launch-level profiler check per replay representation; clean evidence preserved."""
    activities, cuda_supported = dp._supported_profiler_activities(torch, device)
    records_out: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for rep in REPRESENTATIONS:
        cell = cells[f"{rep}_replay"]
        handle = cell["handle"]
        try:
            if profiler_factory is not None:
                prof = profiler_factory(activities)
                prof.__enter__()
            else:
                prof = torch.profiler.profile(
                    activities=list(activities),
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                    with_flops=False,
                )
                prof.__enter__()
            try:
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                with torch.profiler.record_function(TRACE_WINDOW_ANNOTATION):
                    wall_start = time.perf_counter()
                    execute_full_request(
                        model=cell["model"],
                        backbone=cell["backbone"],
                        interface=cell["interface"],
                        head=cell["head"],
                        buffers=cell["buffers"],
                        prompt_tokens=prompt_tokens_by_id[0],
                        mode="replay",
                        handle=handle,
                        config=config,
                        torch=torch,
                        device=device,
                        use_probes=False,
                    )
                    if str(device).startswith("cuda"):
                        torch.cuda.synchronize()
                    wall_end = time.perf_counter()
                prof_obj = prof
                prof.__exit__(None, None, None)
                prof = None
                raw_events = list(prof_obj.events())
                records = dp.extract_trace_records(raw_events)
                graph_launches = [
                    r
                    for r in records
                    if r.get("kind") == "cpu_runtime"
                    and cg._is_graph_launch_name(str(r.get("name", "")))
                ]
                kernels = [
                    r for r in records if r.get("kind") == "device_kernel"
                ]
                copies = [r for r in records if r.get("kind") == "device_copy"]
                check_status = (
                    "completed"
                    if len(graph_launches) > 0
                    else "completed_missing_graph_launch_event"
                )
                records_out.append(
                    {
                        "representation": rep,
                        "status": check_status,
                        "cuda_tracing_supported": bool(cuda_supported),
                        "graph_launch_event_count": len(graph_launches),
                        "graph_launch_event_names": sorted({str(r["name"]) for r in graph_launches}),
                        "kernel_event_count": len(kernels),
                        "copy_event_count": len(copies),
                        "is_real_cuda_graph_handle": bool(
                            handle.get("is_real_cuda_graph")
                            and isinstance(handle.get("graph"), torch.cuda.CUDAGraph)
                        )
                        if str(device).startswith("cuda")
                        else bool(handle.get("is_real_cuda_graph")),
                        "profiled_wall_seconds": wall_end - wall_start,
                        "evidence_scope": "single warm replay request launch check outside scoring",
                    }
                )
                if len(graph_launches) <= 0:
                    failures.append(
                        {
                            "representation": rep,
                            "error": "lightweight launch check found no cudaGraphLaunch event",
                        }
                    )
            finally:
                if prof is not None:
                    try:
                        prof.__exit__(None, None, None)
                    except Exception:
                        pass
        except Exception as exc:
            failures.append(
                {
                    "representation": rep,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            records_out.append(
                {
                    "representation": rep,
                    "status": "launch_check_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "graph_launch_event_count": None,
                    "kernel_event_count": None,
                }
            )
    result = {
        "status": "completed" if not failures else "failed_or_partial",
        "tracing_supported_activities": [str(getattr(a, "name", a)) for a in activities],
        "cuda_tracing_supported": bool(cuda_supported),
        "checks": records_out,
        "failures": failures,
        "clean_results_not_affected": True,
    }
    h4.write_json_overwrite(run_path / "lightweight_launch_check.json", result)
    return result


def run_full_request_pipeline(
    *,
    config: FullRequestConfig,
    models_by_rep: Mapping[str, Mapping[str, Any]],
    install_infos: Mapping[str, Any],
    dense_fixed_logits_by_rep: Mapping[str, Any],
    fixed_input_ids: Any,
    fixed_attention_mask: Any,
    initial_dtype_maps: Mapping[str, Any],
    original_fp32_buffer_names: Sequence[str],
    factor_check_rows: Sequence[Mapping[str, Any]],
    factor_rows: Sequence[Mapping[str, Any]],
    moment_rows: Sequence[Mapping[str, Any]],
    factor_timings: Sequence[Mapping[str, Any]],
    validation_articles: Sequence[fm.ValidationArticle],
    prompts_tokens: Sequence[Sequence[int]],
    prompt_metadata: Mapping[str, Any],
    matched_prompt_ids: Sequence[int],
    tokenizer: Any,
    data_metadata: Mapping[str, Any],
    revisions: Mapping[str, Any] | None,
    output_dir: Path | str,
    device: str,
    setup_timings: Mapping[str, Any] | None = None,
    software: Mapping[str, Any] | None = None,
    model_infos: Mapping[str, Mapping[str, Any]] | None = None,
    reference_prompt_check: Mapping[str, Any] | None = None,
    graph_backend: Any | None = None,
    native_cache_factory: Callable[[Any], Any] | None = None,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    started = time.perf_counter()
    run_path = Path(output_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    precision = pp._configure_precision(torch, config.base.cpu_threads, device)
    backend = graph_backend if graph_backend is not None else TorchRequestGraphBackend(torch, device)
    specs = cell_specs(config)
    specs_by_id = {s["cell_id"]: s for s in specs}
    validation_checks: list[dict[str, Any]] = []
    layer_indices = tuple(int(v) for v in config.base.layer_indices)
    for rep, m in models_by_rep.items():
        if len(m["target_infos"]) != len(layer_indices):
            raise PythiaFullRequestError(f"{rep} target info count mismatch")
        if bool(m["model"].training):
            raise PythiaFullRequestError(f"{rep} model must be eval")
        if any(p.requires_grad for p in m["model"].parameters()):
            raise PythiaFullRequestError(f"{rep} parameters require grad")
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
            raise PythiaFullRequestError("prompt reference drift detected")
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
        raise PythiaFullRequestError("factor checks failed")
    validation_checks.append(
        {
            "variant": "all",
            "check": "preexisting_factor_checks_per_rank_method",
            "passed": True,
            "value": float(len(factor_check_rows)),
            "tolerance": 0.0,
            "note": "truncated/activation identity and weighted-optimality checks passed for ranks 1024 and 1536",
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
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        if (m.get("model_info") or {}).get("attention_implementation") != "eager":
            validation_checks.append(
                {
                    "variant": rep,
                    "check": "eager_attention_achieved",
                    "passed": False,
                    "value": 0.0,
                    "tolerance": None,
                    "note": f"actual={(m.get('model_info') or {}).get('attention_implementation')}",
                }
            )
            raise PythiaFullRequestError(f"eager attention not achieved for {rep}")
    validation_checks.append(
        {
            "variant": "all",
            "check": "eager_attention_all_representations",
            "passed": True,
            "value": 3.0,
            "tolerance": 3.0,
            "note": "dense, aa1024, aa1536_layers0_7 all eager",
        }
    )
    # Storage/placement verification.
    storage_audit: dict[str, Any] = {}
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        spec = next(s for s in specs if s["representation"] == rep and s["mode"] == "eager")
        audit = verify_representation_storage(
            model=m["model"],
            target_infos=m["target_infos"],
            config=config,
            spec=spec,
        )
        storage_audit[rep] = audit
        validation_checks.append(
            {
                "variant": rep,
                "check": "installed_layers_and_storage_bytes_verified",
                "passed": bool(audit["measured_bytes_match_expected"]),
                "value": float(audit["measured_factor_bf16_bytes"]),
                "tolerance": float(audit["expected_factor_bf16_bytes"]),
                "note": f"replaced={audit['replaced_layers']}; unreplaced={audit['unreplaced_layers']}; savings_mib={audit['static_bf16_savings_mib']}",
            }
        )
        if not audit["measured_bytes_match_expected"]:
            raise PythiaFullRequestError(f"{rep} storage bytes mismatch")
    matched_prompt_ids = [int(v) for v in matched_prompt_ids]
    if len(matched_prompt_ids) != int(config.matched_prompt_count):
        raise PythiaFullRequestError("matched prompt id count mismatch")
    prompt_tensors: dict[int, Any] = {}
    prompt_meta_by_id = {
        int(row["prompt_id"]): row for row in prompt_metadata.get("prompts", [])
    }
    for prompt_id in matched_prompt_ids:
        if prompt_id < 0 or prompt_id >= len(prompts_tokens):
            raise PythiaFullRequestError("matched prompt id out of range")
        prompt_tensors[prompt_id] = torch.tensor(
            [list(prompts_tokens[prompt_id])], dtype=torch.long, device=device
        )
    prompt_id_strings = {pid: str(pid) for pid in matched_prompt_ids}
    for pid in matched_prompt_ids:
        row = prompt_meta_by_id.get(pid)
        if row is None:
            raise PythiaFullRequestError("matched prompt metadata missing")
        if int(row["prompt_length"]) != config.prompt_length:
            raise PythiaFullRequestError("matched prompt length mismatch")
    validation_checks.append(
        {
            "variant": "all",
            "check": "original_matched_batch1_prompts_used",
            "passed": True,
            "value": float(len(matched_prompt_ids)),
            "tolerance": float(config.matched_prompt_count),
            "note": f"prompt_ids={matched_prompt_ids}; article_ids={[prompt_meta_by_id[p]['article_id'] for p in matched_prompt_ids]}; token text/ids not saved",
        }
    )
    # Build cell states and buffers per representation.
    cells: dict[str, dict[str, Any]] = {}
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        vocab_size = int(getattr(m["model"].config, "vocab_size", 50304))
        logits_dtype = m["head"].weight.dtype
        for mode in ("eager", "replay"):
            cell_id = f"{rep}_{mode}"
            spec = specs_by_id[cell_id]
            buffers = _make_buffers(
                config=config,
                device=device,
                torch=torch,
                vocab_size=vocab_size,
                logits_dtype=logits_dtype,
                with_probes=False,
            )
            cells[cell_id] = {
                "cell_id": cell_id,
                "representation": rep,
                "condition_id": spec["condition_id"],
                "mode": mode,
                "spec": spec,
                "model": m["model"],
                "backbone": m["backbone"],
                "interface": m["interface"],
                "head": m["head"],
                "target_infos": m["target_infos"],
                "buffers": buffers,
                "handle": None,
            }

    def _capture_graph_for(
        *,
        rep: str,
        cell_buffers: Mapping[str, Any],
        with_probes: bool,
        label: str,
    ) -> dict[str, Any]:
        m = models_by_rep[rep]
        probe_map = PROBE_DECODE_STEPS if with_probes else None
        probes_buffer = cell_buffers["probes_buffer"] if with_probes else None
        token_buffer = cell_buffers["token_buffer"]
        mask_full = cell_buffers["mask_full"]
        tokens_out = cell_buffers["tokens_out"]
        scratch_prompt = prompt_tensors[matched_prompt_ids[0]]

        def _build_scratch_state():
            return build_scratch_state(
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                prompt_tokens=scratch_prompt,
                mask_full=mask_full,
                prompt_length=int(config.prompt_length),
                torch=torch,
            )

        def _segment_fn(cache_in, tok_buf, mask_buf, tok_out, probe_buf):
            return request_decode_segment(
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                initial_cache=cache_in,
                token_buffer=tok_buf,
                mask_full=mask_buf,
                tokens_out=tok_out,
                probes_buffer=probe_buf,
                probe_map=probe_map,
                prefix_length=int(config.prompt_length),
                decode_steps=int(config.generated_tokens) - 1,
                torch=torch,
            )

        capture_memory_before = (
            torch.cuda.memory_allocated() if str(device).startswith("cuda") else None
        )
        handle = backend.capture_request_graph(
            segment_fn=_segment_fn,
            build_scratch_state_fn=_build_scratch_state,
            token_buffer=token_buffer,
            mask_full=mask_full,
            tokens_out=tokens_out,
            probes_buffer=probes_buffer,
            probe_map=probe_map,
            warmup_iterations=int(config.capture_warmup_iterations),
        )
        if not bool(handle.get("is_real_cuda_graph")):
            raise PythiaFullRequestError(f"{label} did not produce a real CUDA graph")
        if str(device).startswith("cuda") and not isinstance(
            handle.get("graph"), torch.cuda.CUDAGraph
        ):
            raise PythiaFullRequestError(f"{label} graph handle is not torch.cuda.CUDAGraph")
        initial_lengths = list(handle.get("initial_cache_lengths", []))
        final_lengths = list(handle.get("captured_final_cache_lengths", []))
        if any(int(v) != int(config.prompt_length) for v in initial_lengths) or len(initial_lengths) != len(layer_indices):
            raise PythiaFullRequestError(f"{label} captured initial cache length mismatch")
        if any(
            int(v) != int(config.prompt_length + config.generated_tokens - 1)
            for v in final_lengths
        ) or len(final_lengths) != len(layer_indices):
            raise PythiaFullRequestError(f"{label} captured final cache length mismatch")
        free_memory_bytes = total_memory_bytes = None
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
            capture_memory_after = torch.cuda.memory_allocated()
            capture_reserved_after = torch.cuda.memory_reserved()
            peak_allocated = torch.cuda.max_memory_allocated()
            try:
                free_memory_bytes, total_memory_bytes = torch.cuda.mem_get_info()
            except Exception:
                free_memory_bytes = total_memory_bytes = None
        else:
            capture_memory_after = capture_reserved_after = peak_allocated = None
        metadata = {
            "representation": rep,
            "graph_label": label,
            "backend": handle.get("backend"),
            "is_real_cuda_graph": bool(handle.get("is_real_cuda_graph")),
            "graph_count": 1,
            "decode_steps": int(config.generated_tokens) - 1,
            "initial_cache_length": int(config.prompt_length),
            "final_cache_length": int(config.prompt_length + config.generated_tokens - 1),
            "layer_count": len(initial_lengths),
            "initial_kv_storage_bytes": int(
                sum(
                    int(k.numel() * k.element_size() + v.numel() * v.element_size())
                    for k, v in handle["initial_kv"]
                )
            ),
            "warmup_iterations": int(handle.get("warmup_iterations", 0)),
            "warmup_seconds": float(handle.get("warmup_seconds", 0.0)),
            "capture_seconds": float(handle.get("capture_seconds", 0.0)),
            "total_capture_seconds": float(handle.get("total_capture_seconds", 0.0)),
            "side_stream_warmup_ordered": bool(handle.get("side_stream_warmup_ordered")),
            "available_memory_note": "joint residency of three representations, not single-model deployment memory",
            "memory_allocated_after_capture_bytes": capture_memory_after,
            "memory_reserved_after_capture_bytes": capture_reserved_after,
            "memory_peak_allocated_bytes": peak_allocated,
            "memory_allocated_before_capture_bytes": capture_memory_before,
            "device_memory_free_bytes_after_capture": free_memory_bytes,
            "device_memory_total_bytes_after_capture": total_memory_bytes,
            "graph_handle_type": type(handle.get("graph")).__name__,
            "probe_logits_captured": bool(with_probes),
        }
        return {"handle": handle, "metadata": metadata}

    # Capture temporary diagnostic probe graphs and main scored graphs per representation.
    preflight_started = time.perf_counter()
    preflight_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    main_capture_metadata: dict[str, Any] = {}
    diagnostic_capture_metadata: dict[str, Any] = {}
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        # 1) Temporary diagnostic probe graph: validate logits at representative steps.
        probe_buffers = _make_buffers(
            config=config,
            device=device,
            torch=torch,
            vocab_size=int(getattr(m["model"].config, "vocab_size", 50304)),
            logits_dtype=m["head"].weight.dtype,
            with_probes=True,
        )
        probe_handle_info = _capture_graph_for(
            rep=rep,
            cell_buffers=probe_buffers,
            with_probes=True,
            label="temporary_diagnostic_probe_graph",
        )
        diagnostic_capture_metadata[rep] = probe_handle_info["metadata"]
        probe_handle = probe_handle_info["handle"]
        # 2) Main scored graph: tokens/KV only, retained for scoring.
        main_cell = cells[f"{rep}_replay"]
        main_info = _capture_graph_for(
            rep=rep,
            cell_buffers=main_cell["buffers"],
            with_probes=False,
            label="scored_reusable_graph",
        )
        main_cell["handle"] = main_info["handle"]
        main_capture_metadata[rep] = main_info["metadata"]
        # 3) Native references for all matched prompts (fresh per request) and validation.
        references: dict[int, dict[str, Any]] = {}
        for prompt_id in matched_prompt_ids:
            prompt_tokens = prompt_tensors[prompt_id]
            native_recorder_payload: dict[str, Any] = {}

            def _native_run():
                result = native_eager_reference_request(
                    model=m["model"],
                    prompt_tokens=prompt_tokens,
                    config=config,
                    torch=torch,
                    device=device,
                    native_cache_factory=native_cache_factory,
                    recorder=None,
                )
                native_recorder_payload["result"] = result

            positions_native = _capture_position_records(
                model=m["model"],
                torch=torch,
                run_callable=_native_run,
                expected_prefill=True,
                config=config,
            )
            ref = native_recorder_payload["result"]
            references[prompt_id] = ref
            if list(ref["final_lengths"]) != [int(config.prompt_length + config.generated_tokens - 1)] * len(layer_indices):
                failures.append(
                    {"representation": rep, "prompt_id": prompt_id, "path": "native_reference", "reason": "final cache length mismatch"}
                )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "prompt_id": prompt_id,
                    "path": "native_reference_positions",
                    "passed": bool(positions_native["all_positions_ok"]),
                    "positions": positions_native,
                }
            )
            if not positions_native["all_positions_ok"]:
                failures.append({"representation": rep, "prompt_id": prompt_id, "path": "native_reference_positions"})
            # Eager production path with probes and position recording.
            eager_cell = cells[f"{rep}_eager"]
            eager_probes = torch.empty_like(probe_buffers["probes_buffer"])
            eager_probe_buffers = dict(eager_cell["buffers"])
            eager_probe_buffers["probes_buffer"] = eager_probes
            eager_payload: dict[str, Any] = {}

            def _eager_run():
                result = execute_full_request(
                    model=m["model"],
                    backbone=m["backbone"],
                    interface=m["interface"],
                    head=m["head"],
                    buffers=eager_probe_buffers,
                    prompt_tokens=prompt_tokens,
                    mode="eager",
                    handle=None,
                    config=config,
                    torch=torch,
                    device=device,
                    use_probes=True,
                )
                eager_payload["result"] = result

            positions_eager = _capture_position_records(
                model=m["model"],
                torch=torch,
                run_callable=_eager_run,
                expected_prefill=True,
                config=config,
            )
            eager_result = eager_payload["result"]
            eager_tokens = eager_result["tokens_out"].detach().clone()
            eager_kv = [
                (k.detach().clone(), v.detach().clone())
                for k, v in cache_layer_tensors(eager_result["past_final"])
            ]
            eager_probe_clone = eager_probes.detach().clone()
            eager_tokens_cmp = _compare_tokens(ref["tokens"], eager_tokens, torch)
            eager_kv_cmp = cg.compare_kv_snapshots(ref["final_kv"], eager_kv, torch)
            eager_probe_cmp = _compare_probes(
                ref["probes"], eager_probe_clone, config=config, torch=torch
            )
            eager_ok = bool(
                eager_tokens_cmp["exact_equal"]
                and eager_kv_cmp["finite"]
                and not bool(eager_result["final_cache_length"] != int(config.prompt_length + config.generated_tokens - 1))
                and float(eager_kv_cmp["relative_frobenius_error"]) <= config.correctness_rel_frobenius_tol
                and float(eager_kv_cmp["max_abs_error"]) <= config.correctness_max_abs_tol
                and eager_probe_cmp["all_passed_existing_policy"]
                and positions_eager["all_positions_ok"]
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "prompt_id": prompt_id,
                    "path": "eager_vs_native",
                    "tokens": eager_tokens_cmp,
                    "kv": eager_kv_cmp,
                    "probes": eager_probe_cmp,
                    "final_length": int(eager_result["final_cache_length"]),
                    "positions": positions_eager,
                    "passed": eager_ok,
                }
            )
            if not eager_ok:
                failures.append({"representation": rep, "prompt_id": prompt_id, "path": "eager_vs_native"})
            # Main scored replay graph: tokens/KV/positions, no probes.
            main_result = execute_full_request(
                model=m["model"],
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                buffers=main_cell["buffers"],
                prompt_tokens=prompt_tokens,
                mode="replay",
                handle=main_cell["handle"],
                config=config,
                torch=torch,
                device=device,
                use_probes=False,
            )
            main_tokens = main_result["tokens_out"].detach().clone()
            main_kv = [
                (k.detach().clone(), v.detach().clone())
                for k, v in cache_layer_tensors(main_result["past_final"])
            ]
            main_tokens_cmp = _compare_tokens(ref["tokens"], main_tokens, torch)
            main_kv_cmp = cg.compare_kv_snapshots(ref["final_kv"], main_kv, torch)
            main_ok = bool(
                main_tokens_cmp["exact_equal"]
                and main_kv_cmp["finite"]
                and int(main_result["final_cache_length"]) == int(config.prompt_length + config.generated_tokens - 1)
                and float(main_kv_cmp["relative_frobenius_error"]) <= config.correctness_rel_frobenius_tol
                and float(main_kv_cmp["max_abs_error"]) <= config.correctness_max_abs_tol
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "prompt_id": prompt_id,
                    "path": "scored_replay_graph_vs_native",
                    "tokens": main_tokens_cmp,
                    "kv": main_kv_cmp,
                    "final_length": int(main_result["final_cache_length"]),
                    "passed": main_ok,
                }
            )
            if not main_ok:
                failures.append(
                    {"representation": rep, "prompt_id": prompt_id, "path": "scored_replay_graph_vs_native"}
                )
            # Diagnostic probe replay graph: logits/tokens/KV vs native and vs main graph.
            probe_cell_like = {
                "buffers": probe_buffers,
            }
            probe_result = execute_full_request(
                model=m["model"],
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                buffers=probe_buffers,
                prompt_tokens=prompt_tokens,
                mode="replay",
                handle=probe_handle,
                config=config,
                torch=torch,
                device=device,
                use_probes=True,
            )
            probe_tokens = probe_result["tokens_out"].detach().clone()
            probe_kv = [
                (k.detach().clone(), v.detach().clone())
                for k, v in cache_layer_tensors(probe_result["past_final"])
            ]
            probe_probe_clone = probe_buffers["probes_buffer"].detach().clone()
            probe_tokens_cmp = _compare_tokens(ref["tokens"], probe_tokens, torch)
            probe_kv_cmp = cg.compare_kv_snapshots(ref["final_kv"], probe_kv, torch)
            probe_logits_cmp = _compare_probes(
                ref["probes"], probe_probe_clone, config=config, torch=torch
            )
            probe_vs_main_tokens = _compare_tokens(main_tokens, probe_tokens, torch)
            probe_vs_main_kv = cg.compare_kv_snapshots(main_kv, probe_kv, torch)
            probe_ok = bool(
                probe_tokens_cmp["exact_equal"]
                and probe_vs_main_tokens["exact_equal"]
                and probe_vs_main_kv["exact_equal"]
                and probe_kv_cmp["finite"]
                and float(probe_kv_cmp["relative_frobenius_error"]) <= config.correctness_rel_frobenius_tol
                and float(probe_kv_cmp["max_abs_error"]) <= config.correctness_max_abs_tol
                and probe_logits_cmp["all_passed_existing_policy"]
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "prompt_id": prompt_id,
                    "path": "diagnostic_probe_replay_vs_native_and_main_graph",
                    "tokens_vs_native": probe_tokens_cmp,
                    "tokens_vs_main_graph": probe_vs_main_tokens,
                    "kv_vs_native": probe_kv_cmp,
                    "kv_vs_main_graph": probe_vs_main_kv,
                    "probes_vs_native": probe_logits_cmp,
                    "passed": probe_ok,
                }
            )
            if not probe_ok:
                failures.append(
                    {
                        "representation": rep,
                        "prompt_id": prompt_id,
                        "path": "diagnostic_probe_replay_vs_native_and_main_graph",
                    }
                )
            # Release per-prompt copies promptly.
            del eager_tokens, eager_kv, eager_probe_clone, main_tokens, main_kv, probe_tokens, probe_kv, probe_probe_clone
            if str(device).startswith("cuda"):
                pass
        # Genuine generated-token feedback across all matched prompts.
        rep_rows_for_prompts = [
            r
            for r in preflight_rows
            if r["representation"] == rep
            and r["path"]
            in (
                "eager_vs_native",
                "scored_replay_graph_vs_native",
                "diagnostic_probe_replay_vs_native_and_main_graph",
            )
        ]
        token_exact_all = bool(rep_rows_for_prompts) and all(
            (
                r["tokens"]["exact_equal"]
                if "tokens" in r
                else r["tokens_vs_native"]["exact_equal"]
            )
            and (
                r.get("tokens_vs_main_graph", {}).get("exact_equal", True)
            )
            for r in rep_rows_for_prompts
        )
        preflight_rows.append(
            {
                "representation": rep,
                "condition_id": models_by_rep[rep]["condition_id"],
                "path": "genuine_generated_token_feedback_all_prompts",
                "prompt_count": len(matched_prompt_ids),
                "tokens_per_prompt": int(config.generated_tokens),
                "all_tokens_exact_vs_native": token_exact_all,
                "passed": bool(token_exact_all and len(rep_rows_for_prompts) == 3 * len(matched_prompt_ids)),
            }
        )
        if not bool(token_exact_all and len(rep_rows_for_prompts) == 3 * len(matched_prompt_ids)):
            failures.append(
                {"representation": rep, "path": "genuine_generated_token_feedback_all_prompts"}
            )
        # A -> B -> A stale-state check and repeated replay without restaging on main graph.
        prompt_a = matched_prompt_ids[0]
        prompt_b = matched_prompt_ids[1] if len(matched_prompt_ids) > 1 else matched_prompt_ids[0]
        if len(matched_prompt_ids) > 1:
            def _replay_snapshot(pid: int) -> dict[str, Any]:
                result = execute_full_request(
                    model=m["model"],
                    backbone=m["backbone"],
                    interface=m["interface"],
                    head=m["head"],
                    buffers=main_cell["buffers"],
                    prompt_tokens=prompt_tensors[pid],
                    mode="replay",
                    handle=main_cell["handle"],
                    config=config,
                    torch=torch,
                    device=device,
                    use_probes=False,
                )
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                return {
                    "tokens": result["tokens_out"].detach().clone(),
                    "kv": [
                        (k.detach().clone(), v.detach().clone())
                        for k, v in cache_layer_tensors(result["past_final"])
                    ],
                    "final_length": int(result["final_cache_length"]),
                }
            snap_a1 = _replay_snapshot(prompt_a)
            snap_b = _replay_snapshot(prompt_b)
            snap_a2 = _replay_snapshot(prompt_a)
            a_exact = _compare_tokens(snap_a1["tokens"], snap_a2["tokens"], torch)
            a_kv_exact = cg.compare_kv_snapshots(snap_a1["kv"], snap_a2["kv"], torch)
            b_vs_ref = _compare_tokens(references[prompt_b]["tokens"], snap_b["tokens"], torch)
            b_kv_vs_ref = cg.compare_kv_snapshots(
                references[prompt_b]["final_kv"], snap_b["kv"], torch
            )
            refs_dist = dp.compare_logits_compact(
                references[prompt_a]["probes"][0:1],
                references[prompt_b]["probes"][0:1],
                near_tie_margin=float(config.near_tie_logit_margin),
                torch=torch,
            )
            refs_distinguishable = bool(
                not refs_dist["exact_equal_raw_logits"]
                and float(refs_dist["relative_frobenius_error"])
                > config.distinguish_relative_threshold
            )
            aba_ok = bool(
                a_exact["exact_equal"]
                and a_kv_exact["exact_equal"]
                and b_vs_ref["exact_equal"]
                and b_kv_vs_ref["exact_equal"]
                and refs_distinguishable
                and snap_a1["final_length"]
                == int(config.prompt_length + config.generated_tokens - 1)
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "path": "A_B_A_stale_state_and_distinguishable_prompts",
                    "prompt_a": prompt_a,
                    "prompt_b": prompt_b,
                    "A1_vs_A2_tokens": a_exact,
                    "A1_vs_A2_kv": a_kv_exact,
                    "B_vs_native_tokens": b_vs_ref,
                    "B_vs_native_kv": b_kv_vs_ref,
                    "reference_distinguishability": refs_dist,
                    "reference_distinguishable": refs_distinguishable,
                    "passed": aba_ok,
                }
            )
            if not aba_ok:
                failures.append({"representation": rep, "path": "A_B_A_stale_state_and_distinguishable_prompts"})
            # Repeated replay without restaging must produce identical outputs and not accumulate.
            staged_result = execute_full_request(
                model=m["model"],
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                buffers=main_cell["buffers"],
                prompt_tokens=prompt_tensors[prompt_a],
                mode="replay",
                handle=main_cell["handle"],
                config=config,
                torch=torch,
                device=device,
                use_probes=False,
            )
            first_tokens = staged_result["tokens_out"].detach().clone()
            first_kv = [
                (k.detach().clone(), v.detach().clone())
                for k, v in cache_layer_tensors(staged_result["past_final"])
            ]
            # Feedback leaves token_buffer at the last generated token; restore only the
            # staged first token (prefix KV is already in captured initial buffers) to test
            # replay reuse without cache accumulation or stale outputs.
            main_cell["handle"]["token_buffer"].copy_(
                main_cell["handle"]["tokens_out"][0].view(1, 1)
            )
            main_cell["handle"]["graph"].replay()
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            second_tokens = main_cell["buffers"]["tokens_out"].detach().clone()
            second_kv = [
                (k.detach().clone(), v.detach().clone())
                for k, v in cache_layer_tensors(main_cell["handle"]["past_final_cache"])
            ]
            repeat_tokens = _compare_tokens(first_tokens, second_tokens, torch)
            repeat_kv = cg.compare_kv_snapshots(first_kv, second_kv, torch)
            repeat_ok = bool(
                repeat_tokens["exact_equal"]
                and repeat_kv["exact_equal"]
                and get_cache_length(main_cell["handle"]["past_final_cache"])
                == int(config.prompt_length + config.generated_tokens - 1)
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "path": "repeated_replay_no_restage_no_accumulation",
                    "token_input_restored_from_tokens_out0": True,
                    "prefix_kv_not_recopied": True,
                    "tokens": repeat_tokens,
                    "kv": repeat_kv,
                    "passed": repeat_ok,
                }
            )
            if not repeat_ok:
                failures.append({"representation": rep, "path": "repeated_replay_no_restage_no_accumulation"})
            del snap_a1, snap_b, snap_a2, staged_result, first_tokens, first_kv, second_tokens, second_kv
        else:
            # Tiny fixture with one prompt: check repeated replay only.
            staged_result = execute_full_request(
                model=m["model"],
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                buffers=main_cell["buffers"],
                prompt_tokens=prompt_tensors[prompt_a],
                mode="replay",
                handle=main_cell["handle"],
                config=config,
                torch=torch,
                device=device,
                use_probes=False,
            )
            first_tokens = staged_result["tokens_out"].detach().clone()
            first_kv = [
                (k.detach().clone(), v.detach().clone())
                for k, v in cache_layer_tensors(staged_result["past_final"])
            ]
            main_cell["handle"]["token_buffer"].copy_(
                main_cell["handle"]["tokens_out"][0].view(1, 1)
            )
            main_cell["handle"]["graph"].replay()
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            second_tokens = main_cell["buffers"]["tokens_out"].detach().clone()
            second_kv = [
                (k.detach().clone(), v.detach().clone())
                for k, v in cache_layer_tensors(main_cell["handle"]["past_final_cache"])
            ]
            repeat_tokens = _compare_tokens(first_tokens, second_tokens, torch)
            repeat_kv = cg.compare_kv_snapshots(first_kv, second_kv, torch)
            repeat_ok = bool(
                repeat_tokens["exact_equal"]
                and repeat_kv["exact_equal"]
                and get_cache_length(main_cell["handle"]["past_final_cache"])
                == int(config.prompt_length + config.generated_tokens - 1)
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "path": "repeated_replay_no_restage_no_accumulation",
                    "token_input_restored_from_tokens_out0": True,
                    "prefix_kv_not_recopied": True,
                    "tokens": repeat_tokens,
                    "kv": repeat_kv,
                    "passed": repeat_ok,
                }
            )
            if not repeat_ok:
                failures.append({"representation": rep, "path": "repeated_replay_no_restage_no_accumulation"})
        # Probe graph is temporary: delete it and free buffers before next representation.
        del probe_handle_info, probe_handle, probe_buffers
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        references.clear()
        del references
    preflight_seconds = time.perf_counter() - preflight_started
    preflight_status = "passed" if not failures else "failed"
    preflight_payload = {
        "created_utc": _now_utc(),
        "status": preflight_status,
        "policy": {
            "near_tie_logit_margin": float(config.near_tie_logit_margin),
            "relative_frobenius_tolerance": float(config.correctness_rel_frobenius_tol),
            "max_abs_tolerance": float(config.correctness_max_abs_tol),
            "token_exact_agreement_required": True,
            "final_cache_length": int(config.prompt_length + config.generated_tokens - 1),
            "probe_labels": list(PROBE_LABELS),
            "probe_decode_steps": {str(k): v for k, v in PROBE_DECODE_STEPS.items()},
            "diagnostic_copies_and_hooks_outside_scoring": True,
            "token_ids_logits_kv_not_returned": True,
        },
        "storage_audit": storage_audit,
        "rows": preflight_rows,
        "failures": failures,
    }
    h4.write_json_overwrite(run_path / "correctness_preflight.json", preflight_payload)
    validation_checks.append(
        {
            "variant": "all",
            "check": "actual_a10_path_correctness_preflight_before_scoring",
            "passed": preflight_status == "passed",
            "value": float(len(preflight_rows)),
            "tolerance": None,
            "note": f"status={preflight_status}; rows={len(preflight_rows)}; failures={failures[:3]}",
        }
    )
    # Verify no hooks remain after diagnostic validation.
    hooks_remaining = False
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        for info in m["target_infos"]:
            module = m["model"].get_submodule(str(info["module_name"]))
            if pp.module_forward_pre_hook_count(module) != 0 or len(getattr(module, "_forward_hooks", {})) != 0:
                hooks_remaining = True
    validation_checks.append(
        {
            "variant": "all",
            "check": "no_diagnostic_hooks_before_scoring",
            "passed": not hooks_remaining,
            "value": float(int(hooks_remaining)),
            "tolerance": 0.0,
            "note": "layer position recorder hooks removed after diagnostics; capture/scoring hook-free",
        }
    )
    if preflight_status != "passed" or hooks_remaining:
        h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
        metadata = {
            "created_utc": _now_utc(),
            "status": "validation_failed",
            "preflight_status": preflight_status,
            "preflight_failures": failures,
            "config": config.as_dict(),
            "revisions": dict(revisions or {}),
            "software": dict(software or {}),
            "device": str(device),
            "data": dict(data_metadata),
            "prompts": prompt_metadata,
            "matched_prompt_ids": matched_prompt_ids,
            "main_capture_metadata": main_capture_metadata,
            "diagnostic_capture_metadata": diagnostic_capture_metadata,
            "storage_audit": storage_audit,
            "timings": {"setup": dict(setup_timings or {}), "preflight_seconds": preflight_seconds, "pipeline_total_seconds": time.perf_counter() - started},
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
    warmup_plan = balanced_warmup_plan(config, specs)
    warmup_rows: list[dict[str, Any]] = []
    warmup_started = time.perf_counter()
    for warmup_entry in warmup_plan:
        cid = str(warmup_entry["cell_id"])
        cell = cells[cid]
        prompt_id = int(warmup_entry["prompt_id"])
        result = execute_full_request(
            model=cell["model"],
            backbone=cell["backbone"],
            interface=cell["interface"],
            head=cell["head"],
            buffers=cell["buffers"],
            prompt_tokens=prompt_tensors[prompt_id],
            mode=cell["mode"],
            handle=cell["handle"],
            config=config,
            torch=torch,
            device=device,
            use_probes=False,
        )
        expected_final = int(config.prompt_length + config.generated_tokens - 1)
        if int(result["final_cache_length"]) != expected_final:
            raise PythiaFullRequestError(
                f"warmup final cache length {result['final_cache_length']} != {expected_final}"
            )
        warmup_rows.append(
            {
                "cell_id": cid,
                "representation": cell["representation"],
                "condition_id": cell["condition_id"],
                "mode": cell["mode"],
                "warmup_round": int(warmup_entry["warmup_round"]),
                "warmup_order_index": int(warmup_entry["warmup_order_index"]),
                "prompt_id": prompt_id,
                "wall_request_seconds": result["wall_request_seconds"],
                "request_event_seconds": result["request_event_seconds"],
                "first_token_availability_seconds": result["first_token_availability_seconds"],
                "post_prefill_staging_seconds": result["post_prefill_staging_seconds"],
                "decode_total_seconds": result["decode_total_seconds"],
                "final_cache_length": int(result["final_cache_length"]),
                "timing_domain": "warm_full_greedy_request_128prompt_64output",
            }
        )
    warmup_seconds = time.perf_counter() - warmup_started
    warmup_counts: dict[tuple[str, int], int] = {}
    for row in warmup_rows:
        key = (row["cell_id"], int(row["prompt_id"]))
        warmup_counts[key] = warmup_counts.get(key, 0) + 1
    expected_warmup_count = int(config.warmup_iterations_per_cell_prompt)
    warmup_balanced = bool(
        len(warmup_counts) == len(specs) * len(matched_prompt_ids)
        and all(v == expected_warmup_count for v in warmup_counts.values())
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "balanced_warmup_equal_counts_every_cell_prompt",
            "passed": warmup_balanced,
            "value": float(len(warmup_rows)),
            "tolerance": float(len(warmup_plan)),
            "note": f"counts_uniform={warmup_balanced}; cells={len(specs)} prompts={len(matched_prompt_ids)} iterations={expected_warmup_count}",
        }
    )
    if not warmup_balanced:
        raise PythiaFullRequestError("warmup counts not balanced")
    h4.write_raw_csv(run_path / "raw_warmup_requests.csv", WARMUP_FIELDS, warmup_rows)

    # ---------------- Clean six-cell scoring ----------------
    plan = build_scoring_plan(config, specs, seed=BOOTSTRAP_SEED)
    h4.write_json_overwrite(
        run_path / "scoring_plan.json",
        {
            "created_utc": _now_utc(),
            "plan": plan,
            "primary_metric": "ratio of summed synchronized wall full-request times",
            "no_profiler_or_hooks_during_scoring": True,
        },
    )
    raw_rows: list[dict[str, Any]] = []
    scoring_started = time.perf_counter()

    def _persist_progress(label: str) -> None:
        try:
            h4.write_raw_csv(run_path / "raw_scored_requests.csv", SCORED_FIELDS, raw_rows)
            h4.write_json_overwrite(
                run_path / "run_progress.json",
                {
                    "label": label,
                    "updated_utc": _now_utc(),
                    "scored_rows": len(raw_rows),
                    "warmup_rows": len(warmup_rows),
                    "validation_checks": len(validation_checks),
                    "elapsed_total_seconds": float((setup_timings or {}).get("setup_before_pipeline_seconds", 0.0)) + (time.perf_counter() - started),
                },
            )
        except Exception:
            pass

    _persist_progress("before_scoring")
    for block in plan["blocks"]:
        for entry in block["entries"]:
            cid = str(entry["cell_id"])
            cell = cells[cid]
            spec = cell["spec"]
            prompt_id = int(entry["prompt_id"])
            prompt_tokens = prompt_tensors[prompt_id]
            result = execute_full_request(
                model=cell["model"],
                backbone=cell["backbone"],
                interface=cell["interface"],
                head=cell["head"],
                buffers=cell["buffers"],
                prompt_tokens=prompt_tokens,
                mode=cell["mode"],
                handle=cell["handle"],
                config=config,
                torch=torch,
                device=device,
                use_probes=False,
            )
            expected_final = int(config.prompt_length + config.generated_tokens - 1)
            if int(result["final_cache_length"]) != expected_final:
                raise PythiaFullRequestError(
                    f"scored final cache length {result['final_cache_length']} != {expected_final}"
                )
            raw_rows.append(
                {
                    "cell_id": cid,
                    "representation": cell["representation"],
                    "condition_id": cell["condition_id"],
                    "mode": cell["mode"],
                    "method": spec["method"],
                    "rank": spec["rank"],
                    "alpha": spec["alpha"],
                    "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
                    "block_index": int(entry["block_index"]),
                    "prompt_id": prompt_id,
                    "prompt_ids": prompt_id_strings[prompt_id],
                    "prompt_article_id": prompt_meta_by_id[prompt_id]["article_id"],
                    "cell_order_in_prompt": int(entry["cell_order_in_prompt"]),
                    "request_order_in_block": int(entry["request_order_in_block"]),
                    "prompt_tokens": int(config.prompt_length),
                    "generated_tokens": int(config.generated_tokens),
                    "decode_steps": int(config.generated_tokens - 1),
                    "output_tokens_total": int(config.generated_tokens),
                    **{
                        k: result[k]
                        for k in (
                            "wall_request_seconds",
                            "request_event_seconds",
                            "first_token_availability_seconds",
                            "post_prefill_staging_seconds",
                            "decode_total_seconds",
                            "event_phase_residual_seconds",
                            "output_tokens_per_second_wall",
                            "output_tokens_per_second_event",
                            "final_cache_length",
                            "event_clock",
                        )
                    },
                    "mode_is_real_cuda_graph": bool(
                        cell["mode"] != "replay"
                        or (
                            cell["handle"] is not None
                            and bool(cell["handle"].get("is_real_cuda_graph"))
                        )
                    ),
                    "timing_domain": "warm_full_greedy_request_128prompt_64output",
                }
            )
        _persist_progress(f"after_block_{int(block['block_index'])}")
        elapsed_total = float((setup_timings or {}).get("setup_before_pipeline_seconds", 0.0)) + (time.perf_counter() - started)
        if elapsed_total > float(config.max_total_seconds) - float(config.safety_margin_seconds):
            raise PythiaFullRequestError(
                f"runtime budget safety margin reached during scoring block {block['block_index']}"
            )
    scoring_seconds = time.perf_counter() - scoring_started
    expected_rows = len(specs) * len(matched_prompt_ids) * int(config.target_blocks)
    validation_checks.append(
        {
            "variant": "all",
            "check": "six_cell_full_request_matrix_complete_and_paired",
            "passed": len(raw_rows) == expected_rows,
            "value": float(len(raw_rows)),
            "tolerance": float(expected_rows),
            "note": f"cells={len(specs)} prompts={len(matched_prompt_ids)} blocks={config.target_blocks}; randomized paired blocks; no profiler/hooks/tokenization/network in scored calls",
        }
    )
    if len(raw_rows) != expected_rows:
        raise PythiaFullRequestError(f"scoring matrix incomplete {len(raw_rows)} != {expected_rows}")
    validation_checks.append(
        {
            "variant": "all",
            "check": "scored_replay_used_genuine_captured_graphs",
            "passed": all(bool(r["mode_is_real_cuda_graph"]) for r in raw_rows),
            "value": float(len(raw_rows)),
            "tolerance": None,
            "note": "all replay cells used captured real CUDA graph handles; no fallback",
        }
    )
    h4.write_raw_csv(run_path / "raw_scored_requests.csv", SCORED_FIELDS, raw_rows)
    h4.write_raw_csv(run_path / "raw_warmup_requests.csv", WARMUP_FIELDS, warmup_rows)
    h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)

    # Clean analysis MUST be saved before optional launch check.
    clean_analysis = analyze_full_request_rows(
        raw_rows,
        config=config,
        resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    clean_summary_rows: list[dict[str, Any]] = []
    for metric_name, metric_block in clean_analysis["metrics"].items():
        for cid, stats in metric_block["absolute"].items():
            clean_summary_rows.append(
                {
                    "metric": metric_name,
                    "record_type": "cell",
                    "cell_id": cid,
                    "mean_seconds": stats["mean_seconds"],
                    "median_seconds": stats["median_seconds"],
                    "mean_ci95_low": stats.get("mean_ci95_low"),
                    "mean_ci95_high": stats.get("mean_ci95_high"),
                    "median_output_tokens_per_second_wall": stats.get("median_output_tokens_per_second_wall"),
                    "observations": stats["observations"],
                }
            )
        for name, stats in metric_block["derived"].items():
            clean_summary_rows.append(
                {
                    "metric": metric_name,
                    "record_type": "derived",
                    "cell_id": name,
                    "mean_seconds": stats["point_ratio_of_sums"],
                    "median_seconds": None,
                    "mean_ci95_low": stats["ci95_low"],
                    "mean_ci95_high": stats["ci95_high"],
                    "median_output_tokens_per_second_wall": None,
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
            "mean_ci95_low",
            "mean_ci95_high",
            "median_output_tokens_per_second_wall",
            "observations",
        ],
        clean_summary_rows,
    )
    capture_amortization: dict[str, Any] = {}
    for rep in REPRESENTATIONS:
        eager_stats = clean_analysis["metrics"]["wall_request_seconds"]["absolute"][f"{rep}_eager"]
        replay_stats = clean_analysis["metrics"]["wall_request_seconds"]["absolute"][f"{rep}_replay"]
        savings = float(eager_stats["mean_seconds"]) - float(replay_stats["mean_seconds"])
        setup_capture = float(main_capture_metadata[rep]["total_capture_seconds"])
        capture_amortization[rep] = {
            "incremental_capture_setup_seconds": setup_capture,
            "mean_request_savings_seconds_vs_own_eager": savings,
            "positive_savings": bool(savings > 0.0),
            "requests_to_amortize_rounded_up": (
                int(math.ceil(setup_capture / savings)) if savings > 0.0 else None
            ),
            "note": "capture setup only; warm-up, correctness diagnostics, common model/data loading and one-time factor construction excluded; incremental setup per representation",
        }
    clean_results_saved_utc = _now_utc()
    h4.write_json_overwrite(
        run_path / "clean_analysis.json",
        {
            "created_utc": clean_results_saved_utc,
            "status": "clean_results_saved_before_optional_launch_check",
            "prediction": PREDICTION,
            "analysis": clean_analysis,
            "capture_amortization": capture_amortization,
            "scoring_seconds": scoring_seconds,
            "warmup_seconds": warmup_seconds,
        },
    )
    h4.write_json_overwrite(
        run_path / "clean_results_manifest.json",
        {
            "created_utc": clean_results_saved_utc,
            "clean_results_saved_before_optional_diagnostics": True,
            "optional_launch_check_attempted": False,
            "raw_scored_rows": len(raw_rows),
            "expected_rows": expected_rows,
            "warmup_rows": len(warmup_rows),
            "files": [
                "raw_scored_requests.csv",
                "raw_warmup_requests.csv",
                "scoring_plan.json",
                "prediction.json",
                "clean_analysis.json",
                "clean_summary.csv",
                "correctness_preflight.json",
            ],
        },
    )

    # ---------------- Optional lightweight launch check AFTER clean evidence ----------------
    launch_check_started = time.perf_counter()
    try:
        launch_check = _lightweight_launch_check(
            cells=cells,
            prompt_tokens_by_id=prompt_tensors,
            config=config,
            device=device,
            run_path=run_path,
            torch=torch,
            profiler_factory=profiler_factory,
        )
    except Exception as exc:
        launch_check = {
            "status": "failed_or_partial",
            "failures": [{"stage": "launch_check", "error": f"{type(exc).__name__}: {exc}"}],
            "checks": [],
            "clean_results_not_affected": True,
        }
        h4.write_json_overwrite(run_path / "lightweight_launch_check.json", launch_check)
    launch_check_seconds = time.perf_counter() - launch_check_started
    validation_checks.append(
        {
            "variant": "all",
            "check": "clean_results_saved_before_launch_check",
            "passed": True,
            "value": float(launch_check_seconds),
            "tolerance": None,
            "note": f"launch_check_status={launch_check.get('status')}; clean_results_saved_before_optional_diagnostics=true",
        }
    )

    # ---------------- Final restoration / integrity checks ----------------
    for rep in ("aa1024", "aa1536_layers0_7"):
        m = models_by_rep[rep]
        restore_info = sv.restore_subset_variant(
            m["model"], m["target_infos"], install_infos[rep]
        )
        restored_ok = False
        restored_payload: dict[str, Any] = {}
        if bool(restore_info.get("all_originals_restored")) and not any(
            fm.is_factored_linear(mm) for mm in m["model"].modules()
        ):
            restored_payload = fm.verify_restored_dense_logits(
                m["model"],
                dense_fixed_logits_by_rep[rep],
                fixed_input_ids,
                fixed_attention_mask,
            )
            restored_ok = bool(restored_payload.get("passed"))
        validation_checks.append(
            {
                "variant": rep,
                "check": "restored_to_dense_fixed_slice",
                "passed": restored_ok,
                "value": float(restored_payload.get("relative_frobenius_error", float("nan"))),
                "tolerance": restored_payload.get("relative_tolerance"),
                "note": f"max_abs={restored_payload.get('max_abs_error')}; no factored modules remain",
            }
        )
        if not restored_ok:
            raise PythiaFullRequestError(f"{rep} restoration check failed")
    dtype_ok = all(
        cd.dtype_map_matches(models_by_rep[rep]["model"], initial_dtype_maps[rep])
        for rep in REPRESENTATIONS
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "original_floating_dtype_maps_preserved",
            "passed": bool(dtype_ok),
            "value": float(len(initial_dtype_maps["dense"])),
            "tolerance": None,
            "note": f"original_fp32_rotary_buffers={list(original_fp32_buffer_names)}; no original FP32 buffer cast",
        }
    )
    if not dtype_ok:
        raise PythiaFullRequestError("dtype maps changed after restoration")
    hooks_final = False
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        for info in m["target_infos"]:
            module = m["model"].get_submodule(str(info["module_name"]))
            if pp.module_forward_pre_hook_count(module) != 0 or len(getattr(module, "_forward_hooks", {})) != 0:
                hooks_final = True
    validation_checks.append(
        {
            "variant": "all",
            "check": "no_hooks_remain_final",
            "passed": not hooks_final,
            "value": float(int(hooks_final)),
            "tolerance": 0.0,
            "note": "diagnostic hooks removed; no hooks in capture or scoring",
        }
    )
    validation_failures = [row for row in validation_checks if not row["passed"]]
    h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
    if validation_failures:
        raise PythiaFullRequestError(f"final validation checks failed: {validation_failures[:3]}")
    final_status = "completed"
    metadata = {
        "created_utc": _now_utc(),
        "status": final_status,
        "scope": (
            "M3A.3a full batch-1 128-input/64-output greedy request; dense BF16 vs AA1024 all-16 vs "
            "AA1536 blocks0-7 only; eager vs explicit CUDA Graph replay for 63 cached decode steps; "
            "historical M2 quality context only; no compilation, tuning, backend sweep or serving"
        ),
        "prediction": PREDICTION,
        "clean_results_saved_before_profiling": True,
        "clean_results_saved_before_optional_diagnostics": True,
        "clean_results_saved_utc": clean_results_saved_utc,
        "launch_check_status": launch_check.get("status"),
        "config": config.as_dict(),
        "cells": [{**s, **static_weight_savings(config, s)} for s in specs],
        "matched_prompt_ids": matched_prompt_ids,
        "prompts": prompt_metadata,
        "reference_prompt_check": dict(reference_prompt_check or {}),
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
        "model_infos": {rep: dict(models_by_rep[rep].get("model_info") or {}) for rep in REPRESENTATIONS},
        "data": dict(data_metadata),
        "storage_audit": storage_audit,
        "factor_construction": {
            "ranks": [int(r) for r in config.base.ranks],
            "alphas": [float(config.base.alpha)],
            "methods_built_for_checks": list(config.base.methods),
            "instantiated_method": "activation_aware_svd",
            "factor_checks_total": len(factor_check_rows),
            "factor_checks_passed": len(factor_check_rows) - len(factor_failures),
            "aa1024_installed_bytes": storage_audit["aa1024"]["measured_factor_bf16_bytes"],
            "aa1536_layers0_7_installed_bytes": storage_audit["aa1536_layers0_7"]["measured_factor_bf16_bytes"],
            "one_time_factor_construction_seconds": float(
                sum(float(r.get("layer_total_seconds", 0.0)) for r in factor_timings)
            ),
        },
        "graph_capture": {
            "main_scored_graphs": main_capture_metadata,
            "temporary_diagnostic_probe_graphs": diagnostic_capture_metadata,
            "scored_graph_count": len(main_capture_metadata),
            "diagnostic_probe_graphs_deleted_before_scoring": True,
            "capture_amortization": capture_amortization,
            "available_memory_note": "memory figures are joint residency of three representations, not single-model deployment memory",
        },
        "correctness_preflight": {
            "status": preflight_status,
            "row_count": len(preflight_rows),
            "failures": failures,
            "path": "correctness_preflight.json",
        },
        "clean_timing": {
            "raw_path": "raw_scored_requests.csv",
            "warmup_path": "raw_warmup_requests.csv",
            "plan_path": "scoring_plan.json",
            "analysis_path": "clean_analysis.json",
            "summary_path": "clean_summary.csv",
            "expected_rows": expected_rows,
            "observed_rows": len(raw_rows),
            "observations_per_cell": clean_analysis["observations_per_cell"],
            "blocks": int(config.target_blocks),
            "prompts": len(matched_prompt_ids),
            "cells": len(specs),
            "scoring_seconds": scoring_seconds,
            "warmup_seconds": warmup_seconds,
            "no_profiler_or_hooks_during_scoring": True,
        },
        "lightweight_launch_check": {
            "status": launch_check.get("status"),
            "path": "lightweight_launch_check.json",
            "seconds": launch_check_seconds,
            "clean_results_not_affected": True,
        },
        "timings": {
            "setup": dict(setup_timings or {}),
            "correctness_preflight_seconds": preflight_seconds,
            "warmup_seconds": warmup_seconds,
            "scoring_seconds": scoring_seconds,
            "launch_check_seconds": launch_check_seconds,
            "pipeline_total_seconds": time.perf_counter() - started,
            "factor_construction_seconds": float(
                sum(float(r.get("layer_total_seconds", 0.0)) for r in factor_timings)
            ),
        },
        "counts": {
            "layers": len(layer_indices),
            "cells": len(specs),
            "prompts": len(matched_prompt_ids),
            "blocks": int(config.target_blocks),
            "warmup_rows": len(warmup_rows),
            "scored_rows": len(raw_rows),
            "factor_checks": len(factor_check_rows),
            "preflight_rows": len(preflight_rows),
            "validation_checks": len(validation_checks),
            "scored_graph_count": len(main_capture_metadata),
        },
        "checks_summary": {
            "validation_checks_total": len(validation_checks),
            "validation_checks_passed": len(validation_checks) - len(validation_failures),
            "factor_checks_total": len(factor_check_rows),
            "factor_checks_passed": len(factor_check_rows) - len(factor_failures),
            "correctness_preflight_status": preflight_status,
            "clean_timing_complete": len(raw_rows) == expected_rows,
            "all_passed": True,
            "launch_check_status": launch_check.get("status"),
        },
        "notes": [
            "Original matched batch-1 prompts, 128 prompt tokens, 64 generated tokens, 63 cached decode steps, eager attention, original rotary precision, GPU argmax and final-token head.",
            "Each condition generates its own continuation; no forced histories, cached answers or reusable precomputed prompt KV during scoring.",
            "Scored replay uses real torch.cuda.CUDAGraph handles; no compilation, fallback or cache-policy change.",
            "Timed request includes input copy, fresh prefill, post-prefill staging, 63 decode steps and per-request work; setup/capture/warm-up/preflight separate.",
            "No raw tokens, text, logits, KV, weights or credentials are saved; historical M2 quality context only.",
        ],
    }
    h4.write_json_overwrite(run_path / "metadata.json", metadata)
    return {
        "status": final_status,
        "diagnostic_status": preflight_status,
        "run_dir": str(run_path),
        "metadata": metadata,
        "function_duration_seconds": time.perf_counter() - started,
    }


def run_real_pythia_full_request(
    config: FullRequestConfig,
    *,
    run_root: Path | str,
    device: str | None = None,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    model_loader: Callable[..., Any] | None = None,
    api: Any = None,
    run_dir: Path | str | None = None,
    reference_evidence: Mapping[str, Any] | None = None,
    graph_backend: Any | None = None,
    native_cache_factory: Callable[[Any], Any] | None = None,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    device = device or config.base.device
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise PythiaFullRequestError("CUDA device requested but unavailable")
    if str(device).startswith("cuda") and not torch.cuda.is_bf16_supported():
        raise PythiaFullRequestError("native BF16 support required")
    setup_started = time.perf_counter()
    proj_config = fm.projection_config_for_data(config.base)
    revisions = pp.resolve_revisions(proj_config, api=api)
    if config.base.model_revision is not None and revisions["model"]["resolved_revision"] != config.base.model_revision:
        raise PythiaFullRequestError("model revision mismatch")
    if config.base.tokenizer_revision is not None and revisions["tokenizer"]["resolved_revision"] != config.base.tokenizer_revision:
        raise PythiaFullRequestError("tokenizer revision mismatch")
    if config.base.dataset_revision is not None and revisions["dataset"]["resolved_revision"] != config.base.dataset_revision:
        raise PythiaFullRequestError("dataset revision mismatch")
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
        raise PythiaFullRequestError("train batch rows mismatch")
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
        raise PythiaFullRequestError(
            f"original M2.6 prompt reference drift detected: {prompt_reference_check.get('drift_reasons')}"
        )
    matched_prompt_ids = list(range(int(config.matched_prompt_count)))
    # Verify original matched batch-1 prompt identity against M2.6 metadata when available.
    if reference_evidence and bool(reference_evidence.get("available")):
        expected_rows = list(reference_evidence.get("prompt_rows", []))
        for pid in matched_prompt_ids:
            if pid >= len(expected_rows):
                raise PythiaFullRequestError("reference prompt metadata missing matched prompt")
            expected = expected_rows[pid]
            actual = next(
                row for row in prompt_metadata["prompts"] if int(row["prompt_id"]) == pid
            )
            if str(expected["article_id"]) != str(actual["article_id"]) or int(
                expected.get("token_start", 0)
            ) != int(actual.get("token_start", 0)):
                raise PythiaFullRequestError("matched batch-1 prompt identity drift")
    data_seconds = time.perf_counter() - data_started

    model_started = time.perf_counter()
    models_by_rep: dict[str, dict[str, Any]] = {}
    model_infos: dict[str, dict[str, Any]] = {}
    initial_dtype_maps: dict[str, Any] = {}
    original_fp32_buffer_names: list[str] | None = None
    for rep in REPRESENTATIONS:
        model, target_infos, software, model_info = h4.load_h4_causal_lm(
            config, revisions, device=device, model_loader=model_loader
        )
        backbone, _ = fm.get_backbone(model)
        head, _ = fm.get_lm_head(model)
        interface = resolve_backbone_cache_interface(backbone)
        models_by_rep[rep] = {
            "model": model,
            "backbone": backbone,
            "head": head,
            "interface": interface,
            "target_infos": target_infos,
            "condition_id": next(
                s["condition_id"] for s in cell_specs(config) if s["representation"] == rep
            ),
            "model_info": model_info,
        }
        model_infos[rep] = model_info
        initial_dtype_maps[rep] = cd.record_floating_dtypes(model)
        fp32_names = sorted(
            name
            for name, tensor in model.named_buffers()
            if str(tensor.dtype) == "torch.float32"
        )
        if original_fp32_buffer_names is None:
            original_fp32_buffer_names = fp32_names
        elif fp32_names != original_fp32_buffer_names:
            raise PythiaFullRequestError("FP32 rotary buffer sets differ across representations")
    model_seconds = time.perf_counter() - model_started
    if original_fp32_buffer_names is None:
        original_fp32_buffer_names = []

    # Fixed dense slice/head checks and dense fixed-slice baselines for restoration checks.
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
        model=models_by_rep["dense"]["model"],
        backbone=models_by_rep["dense"]["backbone"],
        head=models_by_rep["dense"]["head"],
        fixed_slice=fixed_slice,
        pad_token_id=pad_token_id,
        device=device,
        head_chunk_positions=config.base.head_position_chunk,
    )
    dense_slice_check.pop("ordinary_logits_reference", None)
    fixed_input_ids, fixed_attention_mask = fm.prepare_fixed_slice_tensors(fixed_slice, device)
    dense_fixed_logits_by_rep = {"dense": None}
    for rep in ("aa1024", "aa1536_layers0_7"):
        logits = fm.call_lm_forward(
            models_by_rep[rep]["model"], fixed_input_ids, fixed_attention_mask
        )
        if not bool(torch.isfinite(logits.float()).all().item()):
            raise PythiaFullRequestError(f"{rep} dense fixed logits non-finite")
        dense_fixed_logits_by_rep[rep] = logits
    slice_seconds = time.perf_counter() - slice_started

    # Train-only moments and factor bank on the dense model.
    capture_started = time.perf_counter()
    dense_m = models_by_rep["dense"]
    dense_modules = [info["module"] for info in dense_m["target_infos"]]
    layer_indices = tuple(int(v) for v in config.base.layer_indices)
    accumulators, sum_rows, capture_meta = pl.accumulate_train_layer_statistics_via_hook(
        model_forward=lambda ids, mask: fm.call_backbone(dense_m["backbone"], ids, mask),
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
            raise PythiaFullRequestError(f"layer {layer_index} moment rows mismatch")
    if any(
        pp.module_forward_pre_hook_count(m) != 0 or len(getattr(m, "_forward_hooks", {})) != 0
        for m in dense_modules
    ):
        raise PythiaFullRequestError("hooks left after train capture")
    factor_started = time.perf_counter()
    factor_build = fm.build_factor_bank(
        target_infos=dense_m["target_infos"],
        accumulators=accumulators,
        config=config.base,
        device=device,
    )
    factor_seconds = time.perf_counter() - factor_started
    del accumulators
    factor_check_rows = factor_build["check_rows"]
    factor_failures = [row for row in factor_check_rows if not row["passed"]]
    if factor_failures:
        raise PythiaFullRequestError(f"factor checks failed: {factor_failures[:2]}")
    lower_rank, upper_rank = [int(r) for r in config.base.ranks]
    aa1024_key = ("activation_aware_svd", lower_rank)
    aa1536_key = ("activation_aware_svd", upper_rank)
    aa1024_factors_all = factor_build["factor_bank"][aa1024_key]
    aa1536_factors_all = factor_build["factor_bank"][aa1536_key]
    factor_rows = factor_build["factor_rows"]
    moment_rows = factor_build["moment_rows"]
    factor_timings = factor_build["timings"]
    del factor_build["factor_bank"]
    # Install AA1024 all layers on its independent model.
    aa1024_m = models_by_rep["aa1024"]
    aa1024_layers = [int(info["layer_index"]) for info in aa1024_m["target_infos"]]
    aa1024_by_layer = {
        layer: aa1024_factors_all[aa1024_layers.index(layer)] for layer in layer_indices
    }
    aa1024_install = sv.install_subset_variant(
        aa1024_m["model"],
        aa1024_m["target_infos"],
        aa1024_by_layer,
        replaced_layers=layer_indices,
        method="activation_aware_svd",
        rank=lower_rank,
        condition_id=aa1024_m["condition_id"],
        require_bfloat16=True,
    )
    # Install AA1536 blocks 0-7 only on its independent model.
    aa1536_m = models_by_rep["aa1536_layers0_7"]
    partial_layers = tuple(int(v) for v in config.partial_layers)
    aa1536_layers = [int(info["layer_index"]) for info in aa1536_m["target_infos"]]
    aa1536_by_layer = {
        layer: aa1536_factors_all[aa1536_layers.index(layer)] for layer in partial_layers
    }
    aa1536_install = sv.install_subset_variant(
        aa1536_m["model"],
        aa1536_m["target_infos"],
        aa1536_by_layer,
        replaced_layers=partial_layers,
        method="activation_aware_svd",
        rank=upper_rank,
        condition_id=aa1536_m["condition_id"],
        require_bfloat16=True,
    )
    if not (
        aa1024_install["replaced_count"] == len(layer_indices)
        and aa1536_install["replaced_count"] == len(partial_layers)
        and aa1024_install["all_replacements_bfloat16"]
        and aa1536_install["all_replacements_bfloat16"]
    ):
        raise PythiaFullRequestError("AA installation verification failed")
    for rep in ("aa1024", "aa1536_layers0_7"):
        with torch.no_grad():
            logits = fm.call_lm_forward(
                models_by_rep[rep]["model"], fixed_input_ids, fixed_attention_mask
            )
        if not bool(torch.isfinite(logits.float()).all().item()):
            raise PythiaFullRequestError(f"{rep} fixed-slice forward non-finite")
        del logits
    del aa1024_factors_all, aa1536_factors_all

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
        "matched_prompt_ids": matched_prompt_ids,
        "pad_token_id": int(train_prepared["pad_token_id"]),
        "pad_token_source": train_prepared["pad_token_source"],
    }
    setup_timings = {
        "revision_resolution_seconds": revision_seconds,
        "tokenizer_load_seconds": tokenizer_seconds,
        "dataset_load_tokenize_plan_prompts_seconds": data_seconds,
        "model_load_three_instances_seconds": model_seconds,
        "setup_before_pipeline_seconds": time.perf_counter() - setup_started,
        "tokenizer_class": type(tokenizer).__name__,
        "software": software,
        "fixed_slice_head_check_seconds": slice_seconds,
        "dense_slice_check": dense_slice_check,
        "train_capture_seconds": train_capture_seconds,
        "factor_construction_seconds": factor_seconds,
    }
    if run_dir is None:
        run_dir = create_run_directory(Path(run_root), "pythia_cuda_graph_request")
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    result = run_full_request_pipeline(
        config=config,
        models_by_rep=models_by_rep,
        install_infos={"aa1024": aa1024_install, "aa1536_layers0_7": aa1536_install},
        dense_fixed_logits_by_rep=dense_fixed_logits_by_rep,
        fixed_input_ids=fixed_input_ids,
        fixed_attention_mask=fixed_attention_mask,
        initial_dtype_maps=initial_dtype_maps,
        original_fp32_buffer_names=original_fp32_buffer_names,
        factor_check_rows=factor_check_rows,
        factor_rows=factor_rows,
        moment_rows=moment_rows,
        factor_timings=factor_timings,
        validation_articles=validation_articles,
        prompts_tokens=prompts_tokens,
        prompt_metadata=prompt_metadata,
        matched_prompt_ids=matched_prompt_ids,
        tokenizer=tokenizer,
        data_metadata=data_metadata,
        revisions=revisions,
        output_dir=run_dir,
        device=device,
        setup_timings=setup_timings,
        software=software,
        model_infos=model_infos,
        reference_prompt_check=prompt_reference_check,
        graph_backend=graph_backend,
        native_cache_factory=native_cache_factory,
        profiler_factory=profiler_factory,
    )
    result["run_id"] = run_dir.name
    result["revisions"] = revisions
    result["software"] = software
    return result


# ---------------------------------------------------------------------------
# Local analysis / verification
# ---------------------------------------------------------------------------


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def analyze_full_request_run(
    run_dir: Path | str,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    write_files: bool = True,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    required = [
        "metadata.json",
        "raw_scored_requests.csv",
        "raw_warmup_requests.csv",
        "scoring_plan.json",
        "prediction.json",
        "correctness_preflight.json",
        "validation_checks.csv",
        "factor_checks.csv",
        "clean_analysis.json",
        "clean_results_manifest.json",
    ]
    missing = [n for n in required if not (run_path / n).is_file()]
    if missing:
        raise PythiaFullRequestError(f"extracted run missing files: {missing}")
    metadata = json.loads((run_path / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "completed":
        raise PythiaFullRequestError(f"run status not completed: {metadata.get('status')}")
    validation_rows = _load_csv_rows(run_path / "validation_checks.csv")
    failed_val = [r for r in validation_rows if r.get("passed") != "true"]
    if failed_val:
        raise PythiaFullRequestError(f"validation checks failed: {failed_val[:3]}")
    factor_rows = _load_csv_rows(run_path / "factor_checks.csv")
    failed_factors = [r for r in factor_rows if r.get("passed") != "true"]
    if failed_factors:
        raise PythiaFullRequestError(f"factor checks failed: {failed_factors[:3]}")
    preflight = json.loads((run_path / "correctness_preflight.json").read_text(encoding="utf-8"))
    if preflight.get("status") != "passed":
        raise PythiaFullRequestError("correctness preflight did not pass")
    prediction = json.loads((run_path / "prediction.json").read_text(encoding="utf-8"))
    if not bool(prediction.get("recorded_before_timing")):
        raise PythiaFullRequestError("prediction not recorded before timing")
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
        if k != "base" and k in FullRequestConfig.__dataclass_fields__
    }
    if "partial_layers" in config_overrides and config_overrides["partial_layers"] is not None:
        config_overrides["partial_layers"] = tuple(config_overrides["partial_layers"])
    config = FullRequestConfig(
        base=fm.FullModelConfig(**base_configured), **config_overrides
    )
    raw_rows = _load_csv_rows(run_path / "raw_scored_requests.csv")
    raw_warmup = _load_csv_rows(run_path / "raw_warmup_requests.csv")
    counts = metadata.get("counts", {})
    if len(raw_rows) != int(counts.get("scored_rows", -1)):
        raise PythiaFullRequestError("scored row count mismatch with metadata")
    if len(raw_warmup) != int(counts.get("warmup_rows", -1)):
        raise PythiaFullRequestError("warmup row count mismatch with metadata")
    plan = json.loads((run_path / "scoring_plan.json").read_text(encoding="utf-8"))["plan"]
    expected_keys = {
        (int(e["block_index"]), int(e["prompt_id"]), str(e["cell_id"])): (
            int(e["cell_order_in_prompt"]),
            int(e["request_order_in_block"]),
        )
        for e in plan["entries"]
    }
    float_fields = {
        "wall_request_seconds",
        "request_event_seconds",
        "first_token_availability_seconds",
        "post_prefill_staging_seconds",
        "decode_total_seconds",
        "event_phase_residual_seconds",
        "output_tokens_per_second_wall",
        "output_tokens_per_second_event",
    }
    int_fields = {
        "block_index",
        "prompt_id",
        "cell_order_in_prompt",
        "request_order_in_block",
        "prompt_tokens",
        "generated_tokens",
        "decode_steps",
        "output_tokens_total",
        "final_cache_length",
    }
    typed_rows: list[dict[str, Any]] = []
    actual_keys: dict[tuple[int, int, str], tuple[int, int]] = {}
    for row in raw_rows:
        typed: dict[str, Any] = dict(row)
        for f in int_fields:
            typed[f] = int(float(typed[f]))
        for f in float_fields:
            typed[f] = float(typed[f])
        typed["mode_is_real_cuda_graph"] = str(typed["mode_is_real_cuda_graph"]).lower() == "true"
        key = (typed["block_index"], typed["prompt_id"], typed["cell_id"])
        actual_keys[key] = (
            int(typed["cell_order_in_prompt"]),
            int(typed["request_order_in_block"]),
        )
        typed_rows.append(typed)
    if set(actual_keys.keys()) != set(expected_keys.keys()):
        raise PythiaFullRequestError("raw rows do not match scoring plan keys")
    if actual_keys != expected_keys:
        raise PythiaFullRequestError("raw row order differs from scoring plan")
    analysis = analyze_full_request_rows(
        typed_rows, config=config, resamples=resamples, seed=seed
    )
    warmup_counts: dict[tuple[str, int], int] = {}
    for row in raw_warmup:
        key = (str(row["cell_id"]), int(float(row["prompt_id"])))
        warmup_counts[key] = warmup_counts.get(key, 0) + 1
    expected_warmup = int(config.warmup_iterations_per_cell_prompt)
    if len(warmup_counts) != len(CELL_IDS) * int(config.matched_prompt_count) or any(
        v != expected_warmup for v in warmup_counts.values()
    ):
        raise PythiaFullRequestError(f"warmup coverage not balanced: {warmup_counts}")
    manifest = json.loads((run_path / "clean_results_manifest.json").read_text(encoding="utf-8"))
    if not bool(manifest.get("clean_results_saved_before_optional_diagnostics")):
        raise PythiaFullRequestError("clean manifest does not certify save before optional diagnostics")
    launch_check_path = run_path / "lightweight_launch_check.json"
    launch_check = None
    launch_check_valid = False
    if launch_check_path.is_file():
        launch_check = json.loads(launch_check_path.read_text(encoding="utf-8"))
        checks = launch_check.get("checks", []) or []
        launch_check_valid = any(
            c.get("status") == "completed"
            and int(c.get("graph_launch_event_count") or 0) > 0
            for c in checks
        )
    amortization = {}
    capture = metadata.get("graph_capture", {}).get("main_scored_graphs", {})
    for rep in REPRESENTATIONS:
        eager_stats = analysis["metrics"]["wall_request_seconds"]["absolute"][f"{rep}_eager"]
        replay_stats = analysis["metrics"]["wall_request_seconds"]["absolute"][f"{rep}_replay"]
        savings = float(eager_stats["mean_seconds"]) - float(replay_stats["mean_seconds"])
        setup = float(capture.get(rep, {}).get("total_capture_seconds", 0.0))
        amortization[rep] = {
            "incremental_capture_setup_seconds": setup,
            "mean_request_savings_seconds_vs_own_eager": savings,
            "positive_savings": bool(savings > 0.0),
            "requests_to_amortize_rounded_up": (
                int(math.ceil(setup / savings)) if savings > 0.0 else None
            ),
            "note": "capture setup only; common preparation and one-time factor construction separate",
        }
    output = {
        "verified": True,
        "run_dir": str(run_path),
        "run_status": metadata.get("status"),
        "rows_verified": len(typed_rows),
        "warmup_rows": len(raw_warmup),
        "cells": list(CELL_IDS),
        "prompts": int(config.matched_prompt_count),
        "blocks": int(config.target_blocks),
        "prediction": prediction,
        "analysis": analysis,
        "capture_amortization": amortization,
        "correctness_preflight_status": preflight.get("status"),
        "clean_results_saved_before_optional_diagnostics": True,
        "lightweight_launch_check_status": launch_check.get("status") if launch_check else "missing",
        "lightweight_launch_check_valid": bool(launch_check_valid),
        "validation_checks_passed": len(validation_rows),
        "factor_checks_passed": len(factor_rows),
    }
    if write_files:
        summary_rows: list[dict[str, Any]] = []
        for metric_name, metric_block in analysis["metrics"].items():
            for cid, stats in metric_block["absolute"].items():
                summary_rows.append(
                    {
                        "metric": metric_name,
                        "record_type": "cell",
                        "cell_id": cid,
                        "mean_seconds": stats["mean_seconds"],
                        "median_seconds": stats["median_seconds"],
                        "mean_ci95_low": stats.get("mean_ci95_low"),
                        "mean_ci95_high": stats.get("mean_ci95_high"),
                        "median_output_tokens_per_second_wall": stats.get("median_output_tokens_per_second_wall"),
                        "observations": stats["observations"],
                    }
                )
            for name, stats in metric_block["derived"].items():
                summary_rows.append(
                    {
                        "metric": metric_name,
                        "record_type": "derived",
                        "cell_id": name,
                        "mean_seconds": stats["point_ratio_of_sums"],
                        "median_seconds": None,
                        "mean_ci95_low": stats["ci95_low"],
                        "mean_ci95_high": stats["ci95_high"],
                        "median_output_tokens_per_second_wall": None,
                        "observations": analysis["observations_per_cell"],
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
                "mean_ci95_low",
                "mean_ci95_high",
                "median_output_tokens_per_second_wall",
                "observations",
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
                "rows_verified": len(typed_rows),
                "warmup_rows": len(raw_warmup),
                "cells": list(CELL_IDS),
                "prompts": int(config.matched_prompt_count),
                "blocks": int(config.target_blocks),
                "correctness_preflight_status": preflight.get("status"),
                "clean_results_saved_before_optional_diagnostics": True,
                "prediction_recorded_before_timing": True,
                "lightweight_launch_check_status": launch_check.get("status") if launch_check else "missing",
                "lightweight_launch_check_valid": bool(launch_check_valid),
                "validation_checks_passed": len(validation_rows),
                "factor_checks_passed": len(factor_rows),
            },
        )
    return output
