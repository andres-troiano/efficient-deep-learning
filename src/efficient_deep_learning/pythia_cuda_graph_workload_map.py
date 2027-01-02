"""M3A.3b workload map for the AA1024 CUDA Graph replay reversal.

Varies output length, prompt length and batch for dense BF16 and activation-aware
SVD rank 1024 on all 16 MLP expansions, each under eager and explicit CUDA Graph
decode replay. Workloads are processed one at a time with fresh prefill/token
feedback, corrected shape-specific checks, per-workload clean persistence and
release of obsolete graphs/buffers between workloads.
"""

from __future__ import annotations

import gc
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

from . import pythia_cached_decoding as cd
from . import pythia_cuda_graph_decode as cg
from . import pythia_cuda_graph_request as cr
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
    get_cache_length,
    get_cache_lengths_per_layer,
    last_token_logits,
    resolve_backbone_cache_interface,
)

PINNED_MODEL_REVISION = fm.PINNED_MODEL_REVISION
PINNED_DATASET_REVISION = fm.PINNED_DATASET_REVISION
DEFAULT_AA_RANK = 1024
DEFAULT_ALPHA = 1e-3
DEFAULT_PROMPT_ARTICLES = 45
DEFAULT_MATCHED_PROMPTS = 5
DEFAULT_TARGET_BLOCKS = 5
DEFAULT_WARMUP_ITERATIONS = 2
DEFAULT_CAPTURE_WARMUP_ITERATIONS = 2
DEFAULT_NEAR_TIE_MARGIN = 0.25
DEFAULT_CORRECTNESS_REL_TOL = 2e-2
DEFAULT_CORRECTNESS_MAX_ABS_TOL = 0.75
DEFAULT_DISTINGUISH_REL_THRESHOLD = 1e-6
DEFAULT_MAX_TOTAL_SECONDS = 900
DEFAULT_SAFETY_MARGIN_SECONDS = 90
BOOTSTRAP_SEED = 2027
BOOTSTRAP_RESAMPLES = 5000
EXPECTED_EXCLUSIONS = 8
TRACE_WINDOW_ANNOTATION = "m3a3b_launch_check_window"
MAX_LONG_PROMPT_LENGTH = 1024

A10_GPU_USD_PER_HOUR = 0.99
CPU_USD_PER_CORE_HOUR = 0.0473
MEMORY_USD_PER_GIB_HOUR = 0.008
REMOTE_CPU_CORES = 2
REMOTE_MEMORY_GIB = 16
COMBINED_USD_PER_HOUR = (
    A10_GPU_USD_PER_HOUR
    + REMOTE_CPU_CORES * CPU_USD_PER_CORE_HOUR
    + REMOTE_MEMORY_GIB * MEMORY_USD_PER_GIB_HOUR
)

WORKLOAD_IDS = ("A", "B", "C", "D", "E")
PROCESS_PRIORITY_ORDER = ("A", "B", "C", "E", "D")
WORKLOAD_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "workload_id": "A",
        "label": "A fresh batch-1 anchor (128 prompt, 64 output)",
        "batch_size": 1,
        "prompt_length": 128,
        "generated_tokens": 64,
        "prompt_domain": "short_batch1",
    },
    "B": {
        "workload_id": "B",
        "label": "B short output (128 prompt, 4 output)",
        "batch_size": 1,
        "prompt_length": 128,
        "generated_tokens": 4,
        "prompt_domain": "short_batch1",
    },
    "C": {
        "workload_id": "C",
        "label": "C longer prefill, short output (1024 prompt, 4 output)",
        "batch_size": 1,
        "prompt_length": 1024,
        "generated_tokens": 4,
        "prompt_domain": "long_batch1",
    },
    "D": {
        "workload_id": "D",
        "label": "D longer prefill, original output (1024 prompt, 64 output)",
        "batch_size": 1,
        "prompt_length": 1024,
        "generated_tokens": 64,
        "prompt_domain": "long_batch1",
    },
    "E": {
        "workload_id": "E",
        "label": "E batch-8 contrast (8x128 prompt, 64 output)",
        "batch_size": 8,
        "prompt_length": 128,
        "generated_tokens": 64,
        "prompt_domain": "short_batch8",
    },
}
CELL_IDS = ("dense_eager", "dense_replay", "aa1024_eager", "aa1024_replay")
REPRESENTATIONS = ("dense", "aa1024")
REQUIRED_COMPARISONS = (("A", "B"), ("B", "C"), ("A", "D"), ("C", "D"), ("A", "E"))

CONSERVATIVE_WORKLOAD_SECONDS = {
    "A": 150.0,
    "B": 45.0,
    "C": 60.0,
    "E": 150.0,
    "D": 170.0,
}


class PythiaWorkloadMapError(RuntimeError):
    """Explicit failure for M3A.3b configuration, correctness or analysis."""


class UnsupportedWorkloadError(PythiaWorkloadMapError):
    """A shape cannot be executed safely (for example context capacity or OOM)."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


PREDICTION = {
    "recorded_before_timing": True,
    "predictions": {
        "A_recurrence": (
            "The AA1024 eager loss and replay win recur at A: AA1024 has higher mean "
            "synchronized wall request latency than dense under eager and lower mean latency "
            "than dense under explicit CUDA Graph replay."
        ),
        "A_vs_B_short_output": (
            "Shortening the output from A (64) to B (4) reduces the absolute AA1024 replay "
            "advantage in milliseconds as fewer cached steps can repay its prefill cost."
        ),
        "C_vs_A_prefill_fraction": (
            "The dense eager-to-replay full-request speedup is smaller at C than A because "
            "prefill remains eager; the actual prefill fraction is measured."
        ),
        "exploratory_interactions": (
            "Batch and long-prompt interactions are exploratory; no crossover sign or linear "
            "per-token model is assumed as a measured result."
        ),
    },
    "prediction_check_definitions": {
        "A_recurrence": "Point signs: AA1024/dense wall latency ratio >1 eager and <1 replay at A; intervals reported separately.",
        "A_vs_B_short_output": "Absolute replay advantage (ms) = |mean dense_replay wall - mean AA1024_replay wall|; supported if A > B.",
        "C_vs_A_prefill_fraction": "Point comparison: dense_eager_replay_speedup(C) < dense_eager_replay_speedup(A); prefill fraction = mean(first_token_availability_seconds / wall_request_seconds).",
    },
    "historical_quality_context_only": {
        "aa1024": "Failed the M2 quality constraint (held-out test PPL +44.69%); diagnostic mechanism target only.",
        "note": "No quality tuning, rank selection, quality re-evaluation or new quality claim.",
    },
    "m3a_3a_context": {
        "anchor_workload": "A=(1,128,64) is a fresh run separate from M3A.3a and is not pooled with it.",
        "m3a_3a_observed_R_aa1024_full": 0.8597,
        "m3a_3a_R_ci95": [0.8551, 0.8645],
        "m3a_3a_duration_seconds": 290.627886705,
    },
}


@dataclass(frozen=True)
class WorkloadMapConfig:
    base: fm.FullModelConfig
    prompt_article_count: int = DEFAULT_PROMPT_ARTICLES
    prompt_start_offset: int = 0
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
    workload_ids: tuple[str, ...] = WORKLOAD_IDS

    def __post_init__(self) -> None:
        if not isinstance(self.base, fm.FullModelConfig):
            raise ValueError("base must be a FullModelConfig")
        if len(self.base.ranks) != 1:
            raise ValueError("M3A.3b expects exactly one AA rank (1024 in production)")
        if int(self.base.ranks[0]) <= 0:
            raise ValueError("AA rank must be positive")
        if "activation_aware_svd" not in self.base.methods:
            raise ValueError("activation_aware_svd must be in base.methods")
        for name in (
            "prompt_article_count",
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
        if self.matched_prompt_count < 1 or self.matched_prompt_count > 5:
            raise ValueError("matched_prompt_count must be in 1..5")
        if self.prompt_article_count < self.matched_prompt_count * 9:
            raise ValueError("prompt_article_count too small for batch-1 and batch-8 prompt sets")
        if self.prompt_start_offset < 0:
            raise ValueError("prompt_start_offset must be nonnegative")
        ordered_ids = tuple(str(v) for v in self.workload_ids)
        if not ordered_ids or len(set(ordered_ids)) != len(ordered_ids):
            raise ValueError("workload_ids must be non-empty unique")
        if any(v not in WORKLOAD_SPECS for v in ordered_ids):
            raise ValueError("unsupported workload id")
        object.__setattr__(self, "workload_ids", ordered_ids)
        if self.near_tie_logit_margin <= 0.0:
            raise ValueError("near_tie_logit_margin must be positive")
        if self.correctness_rel_frobenius_tol <= 0.0 or self.correctness_max_abs_tol <= 0.0:
            raise ValueError("correctness tolerances must be positive")
        if self.distinguish_relative_threshold <= 0.0:
            raise ValueError("distinguishability threshold must be positive")

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["base"] = self.base.as_dict()
        payload["workload_ids"] = list(self.workload_ids)
        return payload


def default_workload_map_config(
    *,
    excluded_validation_article_ids: Sequence[str] = (),
    expected_exclusions: int = 0,
    device: str = "cuda",
    **overrides: Any,
) -> WorkloadMapConfig:
    base_kwargs: dict[str, Any] = dict(
        excluded_validation_article_ids=tuple(str(v) for v in excluded_validation_article_ids),
        expected_exclusions=int(expected_exclusions),
        device=device,
        ranks=(DEFAULT_AA_RANK,),
        alpha=DEFAULT_ALPHA,
        methods=("truncated_svd", "activation_aware_svd"),
    )
    base_overrides = overrides.pop("base", {})
    base_kwargs.update(base_overrides)
    base = fm.full_model_config(**base_kwargs)
    return WorkloadMapConfig(base=base, **overrides)


def workload_specs(config: WorkloadMapConfig) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for wid in config.workload_ids:
        base = dict(WORKLOAD_SPECS[wid])
        batch = int(base["batch_size"])
        prompt = int(base["prompt_length"])
        generated = int(base["generated_tokens"])
        base.update(
            {
                "decode_steps": generated - 1,
                "sequences_per_request": batch,
                "output_tokens_per_request": batch * generated,
                "final_cache_length": prompt + generated - 1,
                "context_required_length": prompt + generated - 1,
            }
        )
        specs.append(base)
    return specs


def workload_spec_by_id(workload_id: str) -> dict[str, Any]:
    if workload_id not in WORKLOAD_SPECS:
        raise PythiaWorkloadMapError(f"unknown workload {workload_id!r}")
    base = dict(WORKLOAD_SPECS[workload_id])
    batch, prompt, generated = (
        int(base["batch_size"]),
        int(base["prompt_length"]),
        int(base["generated_tokens"]),
    )
    base.update(
        {
            "decode_steps": generated - 1,
            "sequences_per_request": batch,
            "output_tokens_per_request": batch * generated,
            "final_cache_length": prompt + generated - 1,
            "context_required_length": prompt + generated - 1,
        }
    )
    return base


def probe_schedule(generated_tokens: int) -> dict[str, Any]:
    decode_steps = int(generated_tokens) - 1
    if decode_steps <= 0:
        raise PythiaWorkloadMapError("generated_tokens must be at least 2")
    if decode_steps == 3:
        steps = {0: 1, 1: 2, 2: 3}
        labels = (
            "prefill_first_token",
            "early_decode_step0",
            "middle_decode_step1",
            "final_decode_step2",
        )
    else:
        mid = (decode_steps - 1) // 2
        boundary = mid + 1
        final = decode_steps - 1
        if decode_steps >= 4:
            steps = {0: 1, mid: 2, boundary: 3, final: 4}
            labels = (
                "prefill_first_token",
                f"early_decode_step0",
                f"middle_decode_step{mid}",
                f"boundary_decode_step{boundary}",
                f"final_decode_step{final}",
            )
        else:
            steps = {step: step + 1 for step in range(decode_steps)}
            labels = ("prefill_first_token",) + tuple(
                f"decode_step{step}" for step in range(decode_steps)
            )
    if len(labels) != len(steps) + 1:
        raise PythiaWorkloadMapError("probe schedule label/index mismatch")
    return {"steps": steps, "labels": tuple(labels), "probe_count": len(labels)}


def cell_specs(config: WorkloadMapConfig) -> list[dict[str, Any]]:
    rank = int(config.base.ranks[0])
    layers = tuple(int(v) for v in config.base.layer_indices)
    condition_id = f"activation_aware_svd_r{rank}"
    specs: list[dict[str, Any]] = []
    for representation, cond, method, cell_rank, replaced, prefix, label in (
        ("dense", fm.DENSE_VARIANT, "dense", None, (), "dense", "Dense BF16"),
        ("aa1024", condition_id, "activation_aware_svd", rank, layers, "aa1024", f"AA r={rank} all {len(layers)}"),
    ):
        for mode in ("eager", "replay"):
            specs.append(
                {
                    "cell_id": f"{prefix}_{mode}",
                    "representation": representation,
                    "condition_id": cond,
                    "mode": mode,
                    "method": method,
                    "rank": cell_rank,
                    "alpha": float(config.base.alpha) if cell_rank is not None else None,
                    "replaced_layers": tuple(replaced),
                    "label": f"{label} ({mode})",
                }
            )
    return specs


def static_weight_savings(config: WorkloadMapConfig, spec: Mapping[str, Any]) -> dict[str, Any]:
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


def estimate_graph_initial_kv_bytes(
    *, hidden_size: int, layers: int, batch_size: int, prompt_length: int
) -> int:
    # K and V per layer, BF16, GPT-NeoX attention dimensions sum to hidden_size.
    return int(layers) * 2 * int(hidden_size) * int(batch_size) * int(prompt_length) * 2


def estimate_workspace(config: WorkloadMapConfig) -> dict[str, Any]:
    base = config.base
    k, n = base.expected_in_features, base.expected_out_features
    layers = len(tuple(base.layer_indices))
    rank = int(base.ranks[0])
    aa_factor_bytes = layers * 2 * rank * (k + n)
    per_workload: dict[str, Any] = {}
    for spec in workload_specs(config):
        kv_bytes = estimate_graph_initial_kv_bytes(
            hidden_size=k,
            layers=layers,
            batch_size=int(spec["batch_size"]),
            prompt_length=int(spec["prompt_length"]),
        )
        per_workload[spec["workload_id"]] = {
            "graph_initial_kv_bytes_per_graph_estimate": kv_bytes,
            "main_two_representations_initial_kv_bytes_estimate": 2 * kv_bytes,
            "note": "one main graph per representation for the current workload; temporary probe graph deleted before scoring; graphs/buffers released between workloads",
        }
    return {
        "components": {
            "two_model_instances_bf16_bytes_estimate": 2 * 1_011_781_632 * 2,
            "shared_train_moments_fp32_bytes": layers * k * k * 4,
            "aa1024_installed_factor_bytes": aa_factor_bytes,
            "factor_bank_checks_temporary_note": "truncated and activation-aware factors built for checks then discarded; only AA1024 activation-aware installed",
            "graph_initial_kv_bytes_formula": "layers * 2(K,V) * hidden_size * batch * prompt_length * 2 bytes",
        },
        "aa1024_factor_mib": aa_factor_bytes / 1024**2,
        "per_workload_graph_storage_estimates": per_workload,
        "notes": [
            "Two independent persistent model instances (dense, AA1024 all-16) across workloads.",
            "One reusable main decode graph per representation per workload plus a temporary diagnostic probe graph deleted before scoring; no graph accumulation across workloads.",
            "No prefix KV snapshots are held for scoring; each request performs fresh prefill and feeds its own prefix KV and first token.",
            "Peak memory is jointly resident two models plus current-workload graphs for feasibility only, not single-model deployment memory.",
        ],
    }


def build_workload_map_dry_run_plan(
    config: WorkloadMapConfig | None = None,
    *,
    reference_prompt_evidence_available: bool = False,
) -> dict[str, Any]:
    if config is None:
        config = default_workload_map_config()
    specs = workload_specs(config)
    cells = cell_specs(config)
    cells_annotated = [{**s, **static_weight_savings(config, s)} for s in cells]
    expected_rows_per_workload = len(cells) * config.matched_prompt_count * config.target_blocks
    warmup_rows_per_workload = (
        len(cells) * config.matched_prompt_count * config.warmup_iterations_per_cell_prompt
    )
    worst_case_cost = round(
        (float(config.max_total_seconds) / 3600.0) * COMBINED_USD_PER_HOUR, 5
    )
    estimate_seconds_range = [360.0, 650.0]
    estimate_cost_range = [
        round(estimate_seconds_range[0] / 3600.0 * COMBINED_USD_PER_HOUR, 5),
        round(estimate_seconds_range[1] / 3600.0 * COMBINED_USD_PER_HOUR, 5),
    ]
    workload_plans = []
    for spec in specs:
        probes = probe_schedule(int(spec["generated_tokens"]))
        workload_plans.append(
            {
                **spec,
                "probe_steps": {str(k): v for k, v in probes["steps"].items()},
                "probe_labels": list(probes["labels"]),
                "probe_count": probes["probe_count"],
                "expected_scored_rows": expected_rows_per_workload,
                "expected_warmup_rows": warmup_rows_per_workload,
                "observations_per_cell": config.matched_prompt_count * config.target_blocks,
                "estimated_conservative_seconds_for_priority_guard": CONSERVATIVE_WORKLOAD_SECONDS[
                    spec["workload_id"]
                ],
            }
        )
    total_scored = expected_rows_per_workload * len(specs)
    total_warmup = warmup_rows_per_workload * len(specs)
    return {
        "plan_kind": "pythia_cuda_graph_workload_map_offline_dry_run",
        "network_access_performed": False,
        "modal_contacted": False,
        "task_scope": (
            "M3A.3b workload map: dense BF16 vs AA1024 all-16, eager vs explicit CUDA Graph "
            "decode replay, workloads A-E varying output length, prompt length and batch"
        ),
        "config": config.as_dict(),
        "workload_ids": list(config.workload_ids),
        "process_priority_order": [
            wid for wid in PROCESS_PRIORITY_ORDER if wid in set(config.workload_ids)
        ],
        "cell_count_per_workload": len(cells),
        "cells_common_specs": cells_annotated,
        "workloads": workload_plans,
        "workload_count": len(specs),
        "expected_total_scored_rows": int(total_scored),
        "expected_total_warmup_rows": int(total_warmup),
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
                "historical_status": PREDICTION["historical_quality_context_only"]["aa1024"],
            },
        },
        "prompt_protocol": {
            "short_prompts": "original 45 unpadded 128-token validation prompt rows (five batch-1 prompts and five batch-8 sets) authenticated against saved M2.6 metadata/hashes",
            "long_prompts": "five distinct 1024-token validation prompts aligned by article and token_start=0 with the five short prompts where the article length allows; deterministic fallback to unused validation articles otherwise; overlap recorded; no padding",
            "long_prompt_start_offset": 0,
            "same_prompts_across_output_lengths": "A/B share short batch-1 prompts; C/D share long batch-1 prompts; E uses original batch-8 prompt sets",
            "context_capacity_required_max": max(int(s["context_required_length"]) for s in specs),
            "context_capacity_checked_against_model_config_before_scoring": True,
            "prompt_leakage_test_split_or_padding": False,
            "raw_prompt_text_or_token_ids_saved": False,
        },
        "request_protocol": {
            "batch_prompt_output_cells": [
                {"workload_id": s["workload_id"], "batch": s["batch_size"], "prompt_tokens": s["prompt_length"], "generated_tokens": s["generated_tokens"]}
                for s in specs
            ],
            "fresh_prefill_every_request": True,
            "token1_from_prefill_and_remaining_from_genuine_on_device_feedback": True,
            "no_intermediate_host_reads_or_early_stop": True,
            "preserve_output_ids_on_device": True,
            "each_condition_generates_own_continuation": True,
            "no_forced_histories_or_reusable_precomputed_prompt_kv_in_scoring": True,
            "output_tokens_per_request_formula": "batch * generated_tokens",
            "decode_steps_after_prefill": "generated_tokens - 1",
            "timed_request_includes": [
                "request-specific reset/input copy",
                "fresh prompt-length prefill and first token",
                "post-prefill staging including replay prefix-KV copy and token input",
                "all generated_tokens-1 cached decode steps with genuine feedback",
                "any per-request allocation and graph launch",
                "outer synchronized wall boundary",
            ],
            "excluded_from_request_timing": "model loading, factor construction, correctness preflight, capture/warm-up, tokenization/network/queueing",
            "metrics": [
                "synchronized wall full request (primary)",
                "CUDA event full request",
                "first-token availability event",
                "post-prefill staging event",
                "cached decode event",
                "per cached batch step decode milliseconds",
                "aggregate output tokens/s (batch*generated_tokens per request)",
                "event phase residual",
                "prefill fraction of wall",
            ],
            "blocks_per_workload": config.target_blocks,
            "prompt_sets_per_workload": config.matched_prompt_count,
            "cells_per_workload": len(cells),
            "expected_rows_per_workload": int(expected_rows_per_workload),
            "warmup_iterations_per_cell_prompt_set": config.warmup_iterations_per_cell_prompt,
            "expected_warmup_rows_per_workload": int(warmup_rows_per_workload),
            "bootstrap": "matched whole blocks jointly across four cells within each workload; ratios recomputed from sums; 5000 draws seed 2027",
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "graph_protocol": {
            "capture": "one reusable explicit torch.cuda.CUDAGraph per representation and shape for the fixed (generated_tokens-1)-step decode segment",
            "scratch_inputs_stable_live_buffers": True,
            "feed_fresh_prefix_kv_and_first_generated_token_per_request": True,
            "independent_state_per_representation": True,
            "side_stream_warmup_ordered": True,
            "capture_warmup_iterations": config.capture_warmup_iterations,
            "no_host_sync_at_any_decode_step": True,
            "no_fallback_or_cache_policy_change": True,
            "temporary_diagnostic_probe_graph_deleted_before_scoring": True,
            "release_graphs_and_buffers_between_workloads": True,
            "avoid_graph_accumulation": True,
            "unsupported_shape_policy": "save diagnostics and continue safe independent shapes if feasible",
            "probe_schedules": {
                s["workload_id"]: {
                    "steps": {str(k): v for k, v in probe_schedule(int(s["generated_tokens"]))["steps"].items()},
                    "labels": list(probe_schedule(int(s["generated_tokens"]))["labels"]),
                }
                for s in specs
            },
        },
        "validation_protocol": {
            "representations": ["dense", "aa1024"],
            "prompt_sets": "all matched prompt sets for each workload",
            "native_references": "fresh native eager cached model forward with its own cache per prompt set",
            "tokens": "all generated tokens (batch * generated_tokens per prompt set)",
            "final_kv": "final KV contents and per-layer length prompt_length + generated_tokens - 1",
            "positions_and_masks": "prefill positions 0..P-1 and decode P..P+G-2; masks P..P+G-1",
            "selected_logits_probes": "adapted per decode length: G=4 probes all three decode steps plus prefill; G=64 probes prefill and decode steps 0/31/32/62",
            "stale_state": "A -> B -> A replay on distinguished prompt sets; repeated replay without restaging",
            "genuine_feedback": "all generated tokens matched to native references across all prompt sets",
            "actual_graph_use": "real CUDA graph handles verified in capture/preflight/scoring; lightweight launch check outside scoring after clean save",
            "correctness_outside_scoring": True,
            "no_profiler_or_hooks_in_scored_calls": True,
            "stop_invalid_paths_before_scoring": True,
            "numerical_policy": "same as M3A.3a: eager attention, BF16 model/factors, FP32 factor construction, original FP32 rotary buffers, DynamicCache, last-token head, GPU argmax; token exact agreement required; existing probe/KV tolerances",
        },
        "workspace": estimate_workspace(config),
        "estimated_work": {
            "m3a_3a_feasibility_anchor": {
                "function_duration_seconds": 290.627886705,
                "scored_rows": 300,
                "warmup_rows": 60,
                "representations": 3,
                "workloads": 1,
                "captures": 6,
                "preflight_rows": 69,
                "pipeline_seconds": 247.895752759,
                "scoring_seconds": 158.017743394,
                "correctness_preflight_seconds": 51.293761948,
                "warmup_seconds": 31.54201391,
            },
            "expected_scored_rows": int(total_scored),
            "expected_warmup_rows": int(total_warmup),
            "expected_capture_count": 4 * len(specs),
            "expected_main_graph_count_active_at_once": 2,
            "expected_preflight_row_count_estimate": 46 * len(specs),
            "expected_factor_check_count": 3 * len(tuple(config.base.layer_indices)) * len(config.base.ranks),
            "estimated_runtime_seconds_range": estimate_seconds_range,
            "estimated_expected_direct_cost_usd_range": estimate_cost_range,
            "estimate_basis": "M3A.3a feasibility anchor plus five sequential workloads with reuse of two models and one-time rank-1024 factor construction; full timeout worst case also checked",
            "reference_prompt_evidence_available": bool(reference_prompt_evidence_available),
        },
        "proposed_remote_bounds": {
            "gpu": "A10",
            "max_containers": 1,
            "timeout_seconds": int(config.max_total_seconds),
            "retries": 0,
            "cpu_cores": int(REMOTE_CPU_CORES),
            "memory_mib": int(REMOTE_MEMORY_GIB * 1024),
            "worst_case_full_timeout_direct_estimate_usd": worst_case_cost,
            "cost_formula": "(timeout_s/3600) * (0.99 USD/GPU-h + 2*0.0473 USD/core-h + 16*0.008 USD/GiB-h)",
            "aggregate_budget_limit_usd": 0.50,
            "authorized_submissions": 3,
            "cost_note": "Estimate at checked Modal rates; not a billing guarantee. No persistent volumes, billing changes or other jobs.",
        },
        "exact_remote_command_after_authorization": "uv run --extra pilot modal run experiments/modal_a10_pythia_cuda_graph_workload_map.py",
    }


def write_workload_map_dry_run(
    output_root: Path | str,
    config: WorkloadMapConfig | None = None,
    *,
    reference_prompt_evidence_available: bool = False,
) -> tuple[Path, dict[str, Any]]:
    plan = build_workload_map_dry_run_plan(
        config, reference_prompt_evidence_available=reference_prompt_evidence_available
    )
    run_dir = create_run_directory(Path(output_root), "pythia_cuda_graph_workload_map_dry_run")
    payload = {"run_id": run_dir.name, **plan}
    h4.write_json_overwrite(run_dir / "dry_run.json", payload)
    return run_dir, payload


# ---------------------------------------------------------------------------
# Prompt selection and workload pairing
# ---------------------------------------------------------------------------


def select_workload_prompts(
    config: WorkloadMapConfig,
    validation_articles: Sequence[fm.ValidationArticle],
    *,
    reference_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Select original short prompts, batch-8 sets and aligned long prompts."""
    short_prompts: list[tuple[int, ...]] = []
    short_rows: list[dict[str, Any]] = []
    start = int(config.prompt_start_offset)
    for article in validation_articles:
        if len(short_prompts) >= int(config.prompt_article_count):
            break
        if article.length < start + 128:
            continue
        tokens = tuple(article.tokens[start : start + 128])
        if len(tokens) != 128:
            continue
        prompt_id = len(short_prompts)
        short_prompts.append(tokens)
        short_rows.append(
            {
                "prompt_id": prompt_id,
                "article_id": article.article_id,
                "token_start": start,
                "prompt_length": 128,
                "padded": False,
            }
        )
    if len(short_prompts) < int(config.prompt_article_count):
        raise PythiaWorkloadMapError(
            f"only {len(short_prompts)} short validation prompts available, required {config.prompt_article_count}"
        )
    sets = []
    for set_id in range(int(config.matched_prompt_count)):
        sets.append(
            {
                "set_id": set_id,
                "batch1_prompt_ids": [set_id],
                "batch8_prompt_ids": [
                    int(config.matched_prompt_count) + 8 * set_id + j for j in range(8)
                ],
            }
        )
    short_metadata = {
        "prompt_source": "fresh 52-article M2.4/M2.5 validation articles; unpadded 128-token prefixes",
        "prompt_length": 128,
        "prompt_article_count": len(short_prompts),
        "prompt_start_offset": start,
        "padded": False,
        "token_text_returned": False,
        "prompts": short_rows,
        "request_sets": sets,
        "batch1_prompt_id_rule": "set_id -> prompt_id = set_id",
        "batch8_prompt_id_rule": "set_id -> prompt_ids = target_request_sets + 8*set_id + [0..7]",
    }
    prompt_reference_check = dp.verify_prompt_reference(
        config=SimpleNamespace(
            prompt_length=128,
            prompt_start_offset=start,
            base=SimpleNamespace(vocab_size=50304),
        ),
        prompt_metadata=short_metadata,
        prompts_tokens=short_prompts,
        validation_articles=validation_articles,
        reference_evidence=reference_evidence,
    )
    if prompt_reference_check.get("passed") is False:
        raise PythiaWorkloadMapError(
            f"original M2.6 prompt reference drift detected: {prompt_reference_check.get('drift_reasons')}"
        )
    # Long prompts: align with each short prompt's article/start when possible.
    article_by_id = {article.article_id: article for article in validation_articles}
    long_prompts: list[tuple[int, ...]] = []
    long_rows: list[dict[str, Any]] = []
    used_long_article_ids: set[str] = set()
    overlap_short_ids = {row["article_id"] for row in short_rows}
    fallback_mappings: list[dict[str, Any]] = []
    for short_row in short_rows[: int(config.matched_prompt_count)]:
        prompt_id = int(short_row["prompt_id"])
        requested_article_id = str(short_row["article_id"])
        requested_article = article_by_id.get(requested_article_id)
        chosen_article = None
        chosen_status = None
        requested_length = int(requested_article.length) if requested_article is not None else None
        if (
            requested_article is not None
            and requested_article.article_id not in used_long_article_ids
            and requested_article.length >= start + MAX_LONG_PROMPT_LENGTH
        ):
            chosen_article = requested_article
            chosen_status = "same_article_start"
        else:
            reason = (
                "article_missing"
                if requested_article is None
                else f"article_length_{requested_article.length}_below_{start + MAX_LONG_PROMPT_LENGTH}"
            )
            for article in validation_articles:
                if (
                    article.article_id not in used_long_article_ids
                    and article.length >= start + MAX_LONG_PROMPT_LENGTH
                ):
                    chosen_article = article
                    break
            if chosen_article is None:
                raise PythiaWorkloadMapError(
                    "not enough validation articles with at least 1024 tokens for long prompts"
                )
            chosen_status = "fallback_distinct_article"
            fallback_mappings.append(
                {
                    "long_prompt_id": prompt_id,
                    "requested_short_prompt_id": prompt_id,
                    "requested_short_article_id": requested_article_id,
                    "requested_article_length": requested_length,
                    "reason": reason,
                    "chosen_article_id": chosen_article.article_id,
                }
            )
        tokens = tuple(chosen_article.tokens[start : start + MAX_LONG_PROMPT_LENGTH])
        if len(tokens) != MAX_LONG_PROMPT_LENGTH:
            raise PythiaWorkloadMapError("long prompt construction length mismatch")
        used_long_article_ids.add(chosen_article.article_id)
        long_prompts.append(tokens)
        long_rows.append(
            {
                "long_prompt_id": prompt_id,
                "article_id": chosen_article.article_id,
                "token_start": start,
                "prompt_length": MAX_LONG_PROMPT_LENGTH,
                "padded": False,
                "aligned_short_prompt_id": prompt_id
                if chosen_status == "same_article_start"
                else None,
                "alignment_status": chosen_status,
                "overlaps_short_prompt_article_ids": bool(
                    chosen_article.article_id in overlap_short_ids
                ),
            }
        )
    if len({r["article_id"] for r in long_rows}) != len(long_rows):
        raise PythiaWorkloadMapError("long prompts are not distinct articles")
    aligned_count = sum(1 for r in long_rows if r["alignment_status"] == "same_article_start")
    long_metadata = {
        "prompt_source": "validation-only unpadded 1024-token prompts aligned by article/start with short prompts where possible",
        "prompt_length": MAX_LONG_PROMPT_LENGTH,
        "prompt_count": len(long_prompts),
        "prompt_start_offset": start,
        "padded": False,
        "token_text_returned": False,
        "prompts": long_rows,
        "overlap_summary": {
            "requested_short_prompt_count": len(long_rows),
            "same_article_same_start_count": aligned_count,
            "fallback_distinct_article_count": len(fallback_mappings),
            "overlap_with_short_prompt_pool_count": sum(
                1 for r in long_rows if r["overlaps_short_prompt_article_ids"]
            ),
            "all_long_prompts_distinct": True,
            "fallback_mappings": fallback_mappings,
            "unavoidable_change_note": (
                "Aligned by article/start whenever the validation article has at least 1024 tokens; "
                "otherwise deterministic replacement by an unused validation article with at least "
                "1024 tokens. No padding, shortening or test data was used."
            ),
        },
    }
    return {
        "short_prompts_tokens": short_prompts,
        "short_metadata": short_metadata,
        "long_prompts_tokens": long_prompts,
        "long_metadata": long_metadata,
        "prompt_reference_check": prompt_reference_check,
        "prompts_metadata": {
            "short": short_metadata,
            "long": long_metadata,
            "token_text_or_ids_returned": False,
        },
    }


def build_workload_prompt_sets(
    *,
    workload_id: str,
    config: WorkloadMapConfig,
    short_tokens: Sequence[Sequence[int]],
    long_tokens: Sequence[Sequence[int]],
    short_metadata: Mapping[str, Any],
    long_metadata: Mapping[str, Any],
) -> list[dict[str, Any]]:
    spec = workload_spec_by_id(workload_id)
    domain = str(spec["prompt_domain"])
    short_rows = {int(r["prompt_id"]): r for r in short_metadata["prompts"]}
    long_rows = {int(r["long_prompt_id"]): r for r in long_metadata["prompts"]}
    sets: list[dict[str, Any]] = []
    if domain == "short_batch8":
        for set_id in range(int(config.matched_prompt_count)):
            pids = [int(config.matched_prompt_count) + 8 * set_id + j for j in range(8)]
            tokens = [list(short_tokens[pid]) for pid in pids]
            if len(tokens) != 8 or any(len(t) != 128 for t in tokens):
                raise PythiaWorkloadMapError("batch-8 prompt set shape mismatch")
            sets.append(
                {
                    "set_id": set_id,
                    "prompt_id": set_id,
                    "prompt_ids": pids,
                    "article_ids": [short_rows[pid]["article_id"] for pid in pids],
                    "token_start": [int(short_rows[pid]["token_start"]) for pid in pids],
                    "prompt_length": 128,
                    "batch_size": 8,
                    "prompt_kind": "short_batch8",
                    "tokens": tokens,
                    "padded": False,
                }
            )
        return sets
    if domain == "short_batch1":
        for set_id in range(int(config.matched_prompt_count)):
            pid = set_id
            tokens = [list(short_tokens[pid])]
            if len(tokens) != 1 or len(tokens[0]) != 128:
                raise PythiaWorkloadMapError("short batch-1 prompt shape mismatch")
            sets.append(
                {
                    "set_id": set_id,
                    "prompt_id": set_id,
                    "prompt_ids": [pid],
                    "article_ids": [short_rows[pid]["article_id"]],
                    "token_start": [int(short_rows[pid]["token_start"])],
                    "prompt_length": 128,
                    "batch_size": 1,
                    "prompt_kind": "short_batch1",
                    "tokens": tokens,
                    "padded": False,
                }
            )
        return sets
    if domain == "long_batch1":
        for set_id in range(int(config.matched_prompt_count)):
            tokens = [list(long_tokens[set_id])]
            row = long_rows[set_id]
            if len(tokens) != 1 or len(tokens[0]) != 1024:
                raise PythiaWorkloadMapError("long batch-1 prompt shape mismatch")
            sets.append(
                {
                    "set_id": set_id,
                    "prompt_id": set_id,
                    "prompt_ids": [set_id],
                    "article_ids": [row["article_id"]],
                    "token_start": [int(row["token_start"])],
                    "prompt_length": 1024,
                    "batch_size": 1,
                    "prompt_kind": "long_batch1",
                    "tokens": tokens,
                    "padded": False,
                    "alignment_status": row["alignment_status"],
                    "aligned_short_prompt_id": row["aligned_short_prompt_id"],
                }
            )
        return sets
    raise PythiaWorkloadMapError(f"unsupported prompt domain {domain!r}")


# ---------------------------------------------------------------------------
# Plans and analysis
# ---------------------------------------------------------------------------


def balanced_warmup_plan_workload(
    config: WorkloadMapConfig,
    cells: Sequence[Mapping[str, Any]],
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


def build_scoring_plan_workload(
    config: WorkloadMapConfig,
    cells: Sequence[Mapping[str, Any]],
    *,
    workload_id: str,
    seed: int,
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
        raise PythiaWorkloadMapError("scoring plan row count mismatch")
    return {
        "workload_id": str(workload_id),
        "seed": int(seed),
        "blocks": blocks,
        "entries": entries,
        "expected_rows": int(expected),
        "cells": [c["cell_id"] for c in cells],
        "prompts": int(config.matched_prompt_count),
        "blocks_count": int(config.target_blocks),
    }


def _derive_workload_metrics(sums: Mapping[str, float]) -> dict[str, float]:
    de = float(sums["dense_eager"])
    dr = float(sums["dense_replay"])
    ae = float(sums["aa1024_eager"])
    ar = float(sums["aa1024_replay"])
    return {
        "aa1024_eager_dense_speedup": de / ae,
        "aa1024_replay_dense_speedup": dr / ar,
        "aa1024_eager_dense_ratio": ae / de,
        "aa1024_replay_dense_ratio": ar / dr,
        "dense_eager_replay_speedup": de / dr,
        "aa1024_eager_replay_speedup": ae / ar,
        "R_aa1024_full": (ar / dr) / (ae / de),
        "aa1024_eager_dense_pct_latency_change": 100.0 * (ae / de - 1.0),
        "aa1024_replay_dense_pct_latency_change": 100.0 * (ar / dr - 1.0),
    }


def _validate_workload_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: WorkloadMapConfig,
    workload_spec: Mapping[str, Any],
) -> dict[tuple[int, int, str], Mapping[str, Any]]:
    wid = str(workload_spec["workload_id"])
    cells = list(CELL_IDS)
    prompts = int(config.matched_prompt_count)
    blocks = int(config.target_blocks)
    batch = int(workload_spec["batch_size"])
    prompt_length = int(workload_spec["prompt_length"])
    generated = int(workload_spec["generated_tokens"])
    decode_steps = generated - 1
    index: dict[tuple[int, int, str], Mapping[str, Any]] = {}
    for row in rows:
        if "workload_id" in row and str(row["workload_id"]) != wid:
            raise PythiaWorkloadMapError(f"workload id mismatch in {wid} rows")
        key = (int(row["block_index"]), int(row["prompt_id"]), str(row["cell_id"]))
        if key in index:
            raise PythiaWorkloadMapError(f"duplicate workload key {wid} {key}")
        index[key] = row
    expected_keys = {
        (b, p, c) for b in range(blocks) for p in range(prompts) for c in cells
    }
    if set(index.keys()) != expected_keys:
        missing = expected_keys - set(index.keys())
        extra = set(index.keys()) - expected_keys
        raise PythiaWorkloadMapError(
            f"incomplete workload coverage {wid}: missing={len(missing)} extra={len(extra)}"
        )
    for key, row in index.items():
        for field in (
            "wall_request_seconds",
            "request_event_seconds",
            "first_token_availability_seconds",
            "post_prefill_staging_seconds",
            "decode_total_seconds",
            "event_phase_residual_seconds",
            "output_tokens_per_second_wall",
            "output_tokens_per_second_event",
        ):
            val = float(row[field])
            if not math.isfinite(val):
                raise PythiaWorkloadMapError(f"non-finite {field} at {wid} {key}")
        for field in (
            "wall_request_seconds",
            "request_event_seconds",
            "first_token_availability_seconds",
            "post_prefill_staging_seconds",
            "decode_total_seconds",
            "output_tokens_per_second_wall",
            "output_tokens_per_second_event",
        ):
            if float(row[field]) <= 0.0:
                raise PythiaWorkloadMapError(f"invalid {field} at {wid} {key}")
        if (
            int(row.get("prompt_tokens", prompt_length)) != prompt_length
            or int(row.get("generated_tokens", generated)) != generated
            or int(row.get("decode_steps", decode_steps)) != decode_steps
            or int(row.get("sequences_per_request", batch)) != batch
            or int(row.get("output_tokens_total", batch * generated)) != batch * generated
            or int(row["final_cache_length"]) != prompt_length + generated - 1
        ):
            raise PythiaWorkloadMapError(f"request shape count mismatch {wid} {key}")
        if str(row.get("mode", "")).endswith("replay"):
            if not bool(row.get("replay_used_real_cuda_graph", row.get("mode_is_real_cuda_graph", True))):
                raise PythiaWorkloadMapError(f"replay row lacks real graph {wid} {key}")
    for b in range(blocks):
        for p in range(prompts):
            prompt_ids = {str(index[(b, p, c)].get("prompt_ids", p)) for c in cells}
            if len(prompt_ids) != 1:
                raise PythiaWorkloadMapError(f"prompt id mismatch at {wid} block={b} prompt={p}")
            article_ids = {str(index[(b, p, c)].get("prompt_article_ids", "")) for c in cells}
            if len(article_ids) != 1:
                raise PythiaWorkloadMapError(f"prompt article mismatch at {wid} block={b} prompt={p}")
    return index


def analyze_workload_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: WorkloadMapConfig,
    workload_spec: Mapping[str, Any],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    import numpy as np

    wid = str(workload_spec["workload_id"])
    index = _validate_workload_rows(rows, config=config, workload_spec=workload_spec)
    cells = list(CELL_IDS)
    prompts = int(config.matched_prompt_count)
    blocks = int(config.target_blocks)
    batch = int(workload_spec["batch_size"])
    prompt_length = int(workload_spec["prompt_length"])
    generated = int(workload_spec["generated_tokens"])
    decode_steps = generated - 1
    n_obs_per_cell = blocks * prompts
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, blocks, size=(int(resamples), blocks))
    metric_names = (
        "wall_request_seconds",
        "request_event_seconds",
        "first_token_availability_seconds",
        "post_prefill_staging_seconds",
        "decode_total_seconds",
    )
    block_arrays: dict[str, dict[str, Any]] = {}
    for metric in metric_names:
        block_arrays[metric] = {
            cid: np.asarray(
                [sum(float(index[(b, p, cid)][metric]) for p in range(prompts)) for b in range(blocks)],
                dtype=np.float64,
            )
            for cid in cells
        }
    sampled_by_metric = {
        metric: {
            cid: block_arrays[metric][cid][draws].sum(axis=1) for cid in cells
        }
        for metric in metric_names
    }
    metric_results: dict[str, Any] = {}
    for metric in metric_names:
        arrays = block_arrays[metric]
        total_sums = {cid: float(arrays[cid].sum()) for cid in cells}
        sampled = sampled_by_metric[metric]
        absolute: dict[str, Any] = {}
        for cid in cells:
            vals = [
                float(index[(b, p, cid)][metric])
                for b in range(blocks)
                for p in range(prompts)
            ]
            mean_val = statistics.mean(vals)
            median_val = statistics.median(vals)
            entry: dict[str, Any] = {
                "observations": len(vals),
                "mean_seconds": mean_val,
                "median_seconds": median_val,
                "min_seconds": min(vals),
                "max_seconds": max(vals),
                "mean_ci95_low": float(np.percentile(sampled[cid] / n_obs_per_cell, 2.5)),
                "mean_ci95_high": float(np.percentile(sampled[cid] / n_obs_per_cell, 97.5)),
                "per_decode_step_mean_seconds": None,
                "per_decode_step_median_seconds": None,
            }
            if metric == "decode_total_seconds":
                entry["per_decode_step_mean_seconds"] = mean_val / max(decode_steps, 1)
                entry["per_decode_step_median_seconds"] = median_val / max(decode_steps, 1)
            if metric == "wall_request_seconds":
                tok_s = [
                    float(index[(b, p, cid)]["output_tokens_per_second_wall"])
                    for b in range(blocks)
                    for p in range(prompts)
                ]
                prefill_fractions = [
                    float(index[(b, p, cid)]["first_token_availability_seconds"])
                    / float(index[(b, p, cid)]["wall_request_seconds"])
                    for b in range(blocks)
                    for p in range(prompts)
                ]
                decode_fractions = [
                    float(index[(b, p, cid)]["decode_total_seconds"])
                    / float(index[(b, p, cid)]["wall_request_seconds"])
                    for b in range(blocks)
                    for p in range(prompts)
                ]
                entry.update(
                    {
                        "mean_output_tokens_per_second_wall": statistics.mean(tok_s),
                        "median_output_tokens_per_second_wall": statistics.median(tok_s),
                        "output_tokens_per_second_ratio_of_sums": float(batch * generated)
                        / mean_val,
                        "first_token_fraction_of_wall_mean": statistics.mean(prefill_fractions),
                        "first_token_fraction_of_wall_median": statistics.median(prefill_fractions),
                        "decode_fraction_of_wall_mean": statistics.mean(decode_fractions),
                        "decode_fraction_of_wall_median": statistics.median(decode_fractions),
                    }
                )
            absolute[cid] = entry
        derived_point = _derive_workload_metrics(total_sums)
        if metric == "decode_total_seconds":
            derived_point["R_aa1024_decode"] = derived_point["R_aa1024_full"]
        derived_ci: dict[str, dict[str, Any]] = {}
        for name, point in derived_point.items():
            draw_vals = []
            for i in range(int(resamples)):
                sums_i = {cid: float(sampled[cid][i]) for cid in cells}
                if name == "R_aa1024_decode":
                    draw_vals.append(_derive_workload_metrics(sums_i)["R_aa1024_full"])
                else:
                    draw_vals.append(_derive_workload_metrics(sums_i)[name])
            arr = np.asarray(draw_vals, dtype=np.float64)
            low, high = np.percentile(arr, [2.5, 97.5])
            derived_ci[name] = {
                "point_ratio_of_sums": float(point),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "bootstrap_unit": "matched whole blocks jointly across four cells; ratios recomputed from sums",
                "interval_excludes_one": bool(low > 1.0 or high < 1.0),
                "interval_direction": (
                    "above_one" if low > 1.0 else "below_one" if high < 1.0 else "crosses_one"
                ),
            }
        block_estimates: list[dict[str, Any]] = []
        for b in range(blocks):
            block_means = {
                cid: sum(float(index[(b, p, cid)][metric]) for p in range(prompts)) / prompts
                for cid in cells
            }
            block_derived = _derive_workload_metrics(block_means)
            if metric == "decode_total_seconds":
                block_derived["R_aa1024_decode"] = block_derived["R_aa1024_full"]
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
            spread[name] = ((max(vals) - min(vals)) / abs(med) * 100.0) if med != 0 else 0.0
        cell_spread: dict[str, float] = {}
        for cid in cells:
            vals = [float(b["cell_means_seconds"][cid]) for b in block_estimates]
            med = statistics.median(vals)
            cell_spread[cid] = ((max(vals) - min(vals)) / abs(med) * 100.0) if med != 0 else 0.0
        metric_results[metric] = {
            "primary": metric == "wall_request_seconds",
            "absolute": absolute,
            "derived": derived_ci,
            "block_estimates": block_estimates,
            "block_spread_pct_of_median": spread,
            "cell_block_spread_pct_of_median": cell_spread,
            "spread_above_5pct": {k: bool(v > 5.0) for k, v in spread.items()},
        }

    # Additive AA-minus-dense breakdown with boundaries reconciled.
    additive: dict[str, Any] = {}
    for mode in ("eager", "replay"):
        dense_cid = f"dense_{mode}"
        aa_cid = f"aa1024_{mode}"
        phases: dict[str, Any] = {}
        point_diffs_seconds: dict[str, float] = {}
        for metric_name in (
            "first_token_availability_seconds",
            "post_prefill_staging_seconds",
            "decode_total_seconds",
            "event_phase_residual_seconds",
            "wall_request_seconds",
            "request_event_seconds",
        ):
            mean_dense = statistics.mean(
                float(index[(b, p, dense_cid)][metric_name])
                for b in range(blocks)
                for p in range(prompts)
            )
            mean_aa = statistics.mean(
                float(index[(b, p, aa_cid)][metric_name])
                for b in range(blocks)
                for p in range(prompts)
            )
            diff_s = mean_aa - mean_dense
            point_diffs_seconds[metric_name] = diff_s
            if metric_name in metric_names:
                sampled_diff = (
                    sampled_by_metric[metric_name][aa_cid]
                    - sampled_by_metric[metric_name][dense_cid]
                ) / n_obs_per_cell
                low, high = np.percentile(sampled_diff, [2.5, 97.5])
            else:
                # Residual difference is deterministic from the four measured phase/event metrics.
                residual_arrays: dict[str, Any] = {}
                for cid in (dense_cid, aa_cid):
                    residual_arrays[cid] = np.asarray(
                        [
                            sum(
                                float(index[(b, p, cid)]["event_phase_residual_seconds"])
                                for p in range(prompts)
                            )
                            for b in range(blocks)
                        ],
                        dtype=np.float64,
                    )
                sampled_diff = (
                    residual_arrays[aa_cid][draws].sum(axis=1)
                    - residual_arrays[dense_cid][draws].sum(axis=1)
                ) / n_obs_per_cell
                low, high = np.percentile(sampled_diff, [2.5, 97.5])
            phases[metric_name] = {
                "aa_minus_dense_seconds": float(diff_s),
                "aa_minus_dense_ms": float(diff_s * 1000.0),
                "ci95_low_ms": float(low * 1000.0),
                "ci95_high_ms": float(high * 1000.0),
                "interval_excludes_zero": bool(low > 0.0 or high < 0.0),
                "direction": "positive_aa_slower" if low > 0.0 else "negative_aa_faster" if high < 0.0 else "crosses_zero",
            }
        phase_sum_s = sum(
            point_diffs_seconds[m]
            for m in (
                "first_token_availability_seconds",
                "post_prefill_staging_seconds",
                "decode_total_seconds",
                "event_phase_residual_seconds",
            )
        )
        additive[mode] = {
            "phases": phases,
            "phase_sum_aa_minus_dense_seconds": float(phase_sum_s),
            "phase_sum_aa_minus_dense_ms": float(phase_sum_s * 1000.0),
            "reconciliation_boundary": {
                "wall_minus_phase_sum_ms": float(
                    (point_diffs_seconds["wall_request_seconds"] - phase_sum_s) * 1000.0
                ),
                "event_minus_phase_sum_ms": float(
                    (point_diffs_seconds["request_event_seconds"] - phase_sum_s) * 1000.0
                ),
                "wall_minus_event_ms": float(
                    (
                        point_diffs_seconds["wall_request_seconds"]
                        - point_diffs_seconds["request_event_seconds"]
                    )
                    * 1000.0
                ),
                "note": (
                    "event = first token + staging + decode + residual; wall-event boundary "
                    "difference is retained explicitly and should be near zero on CUDA"
                ),
            },
        }

    wall = metric_results["wall_request_seconds"]
    prediction_checks: dict[str, Any] = {
        "workload_id": wid,
        "A_recurrence_applicable": wid == "A",
        "note": "Cross-workload predictions are evaluated at workload-map level.",
    }
    if wid == "A":
        eager_ratio = wall["derived"]["aa1024_eager_dense_ratio"]
        replay_ratio = wall["derived"]["aa1024_replay_dense_ratio"]
        prediction_checks.update(
            {
                "aa1024_eager_slower_than_dense": bool(
                    eager_ratio["point_ratio_of_sums"] > 1.0
                ),
                "aa1024_replay_faster_than_dense": bool(
                    replay_ratio["point_ratio_of_sums"] < 1.0
                ),
                "opposite_ordering_prediction_supported": bool(
                    eager_ratio["point_ratio_of_sums"] > 1.0
                    and replay_ratio["point_ratio_of_sums"] < 1.0
                ),
                "aa1024_eager_ratio_ci_above_one": bool(
                    eager_ratio["ci95_low"] > 1.0
                ),
                "aa1024_replay_ratio_ci_below_one": bool(
                    replay_ratio["ci95_high"] < 1.0
                ),
                "aa1024_eager_vs_dense_ratio": eager_ratio,
                "aa1024_replay_vs_dense_ratio": replay_ratio,
            }
        )
    event_wall_max_abs = 0.0
    phase_residual_max_abs = 0.0
    for row in index.values():
        event_wall_max_abs = max(
            event_wall_max_abs,
            abs(
                float(row["wall_request_seconds"])
                - float(row["request_event_seconds"])
            ),
        )
        phase_residual_max_abs = max(
            phase_residual_max_abs,
            abs(float(row["event_phase_residual_seconds"])),
        )
    return {
        "workload_id": wid,
        "workload_spec": dict(workload_spec),
        "rows_verified": len(rows),
        "cells": cells,
        "prompts": prompts,
        "prompt_sets": prompts,
        "blocks": blocks,
        "observations_per_cell": n_obs_per_cell,
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
        "primary_metric": "wall_request_seconds",
        "metrics": metric_results,
        "additive_breakdown": additive,
        "prediction_checks": prediction_checks,
        "event_wall_max_abs_seconds": event_wall_max_abs,
        "event_phase_residual_max_abs_seconds": phase_residual_max_abs,
        "ratio_of_ratios_definition": (
            "R = (AA1024_replay / dense_replay) / (AA1024_eager / dense_eager) using ratio "
            "of sums/matched means; computed on full requests and cached decode."
        ),
        "time_change_definition": "100*(ratio - 1); positive means AA1024 slower than dense",
        "output_tokens_per_request": int(batch * generated),
        "decode_steps": int(decode_steps),
        "final_cache_length": int(prompt_length + generated - 1),
    }


def _workload_block_wall_arrays(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: WorkloadMapConfig,
) -> dict[str, Any]:
    import numpy as np

    prompts = int(config.matched_prompt_count)
    blocks = int(config.target_blocks)
    arrays: dict[str, Any] = {}
    for cid in CELL_IDS:
        vals = []
        for b in range(blocks):
            block_rows = [
                float(r["wall_request_seconds"])
                for r in rows
                if int(r["block_index"]) == b and str(r["cell_id"]) == cid
            ]
            if len(block_rows) != prompts:
                raise PythiaWorkloadMapError("block wall row count mismatch")
            vals.append(sum(block_rows))
        arrays[cid] = np.asarray(vals, dtype=np.float64)
    return arrays


def _comparison_dimension_notes(
    w1: Mapping[str, Any], w2: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "batch_change": [int(w1["batch_size"]), int(w2["batch_size"])],
        "prompt_length_change": [int(w1["prompt_length"]), int(w2["prompt_length"])],
        "generated_tokens_change": [int(w1["generated_tokens"]), int(w2["generated_tokens"])],
        "prompt_domains": [w1["prompt_domain"], w2["prompt_domain"]],
        "intended_contrast": {
            ("A", "B"): "shortening output 64 -> 4 at batch 1 and 128-token prompts (same short prompts)",
            ("B", "C"): "increasing prompt 128 -> 1024 at batch 1 and 4 outputs (short vs long prompts; tokens not identical)",
            ("A", "D"): "increasing prompt 128 -> 1024 at batch 1 and 64 outputs (long prompts aligned where validation article length allows)",
            ("C", "D"): "increasing output 4 -> 64 at batch 1 and 1024-token prompts (same long prompts)",
            ("A", "E"): "increasing batch 1 -> 8 at 128 prompt and 64 outputs (different original batch-1 vs batch-8 prompt sets)",
        }.get((str(w1["workload_id"]), str(w2["workload_id"])), "exploratory workload contrast"),
    }


def analyze_workload_map_rows(
    rows_by_workload: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    config: WorkloadMapConfig,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    import numpy as np

    configured = list(config.workload_ids)
    unknown = set(rows_by_workload.keys()) - set(configured)
    if unknown:
        raise PythiaWorkloadMapError(f"rows supplied for unconfigured workloads {sorted(unknown)}")
    if not rows_by_workload:
        raise PythiaWorkloadMapError("no workload rows supplied")
    per_workload: dict[str, Any] = {}
    for wid in WORKLOAD_IDS:
        if wid not in rows_by_workload:
            continue
        spec = workload_spec_by_id(wid)
        per_workload[wid] = analyze_workload_rows(
            rows_by_workload[wid],
            config=config,
            workload_spec=spec,
            resamples=resamples,
            seed=seed,
        )
    missing_configured = [wid for wid in configured if wid not in per_workload]

    # Cross-workload contrasts: independent matched-block resampling per workload.
    contrasts: dict[str, Any] = {}
    missing_comparisons: list[dict[str, Any]] = []
    contrast_rng = np.random.default_rng(int(seed))
    for pair_index, (w1, w2) in enumerate(REQUIRED_COMPARISONS):
        pair_id = f"{w1}_vs_{w2}"
        if w1 not in per_workload or w2 not in per_workload:
            missing_comparisons.append(
                {
                    "comparison_id": pair_id,
                    "missing_workloads": [w for w in (w1, w2) if w not in per_workload],
                }
            )
            continue
        spec1 = workload_spec_by_id(w1)
        spec2 = workload_spec_by_id(w2)
        arrays1 = _workload_block_wall_arrays(rows_by_workload[w1], config=config)
        arrays2 = _workload_block_wall_arrays(rows_by_workload[w2], config=config)
        blocks = int(config.target_blocks)
        draws1 = contrast_rng.integers(0, blocks, size=(int(resamples), blocks))
        draws2 = contrast_rng.integers(0, blocks, size=(int(resamples), blocks))
        sampled1 = {cid: arrays1[cid][draws1].sum(axis=1) for cid in CELL_IDS}
        sampled2 = {cid: arrays2[cid][draws2].sum(axis=1) for cid in CELL_IDS}
        totals1 = {cid: float(arrays1[cid].sum()) for cid in CELL_IDS}
        totals2 = {cid: float(arrays2[cid].sum()) for cid in CELL_IDS}
        derived1 = _derive_workload_metrics(totals1)
        derived2 = _derive_workload_metrics(totals2)
        derived_names = (
            "aa1024_eager_dense_ratio",
            "aa1024_replay_dense_ratio",
            "dense_eager_replay_speedup",
            "aa1024_eager_replay_speedup",
            "R_aa1024_full",
        )
        effect_ratios: dict[str, Any] = {}
        for name in derived_names:
            point_ratio = float(derived2[name] / derived1[name])
            draw_vals = []
            for i in range(int(resamples)):
                d1 = _derive_workload_metrics({cid: float(sampled1[cid][i]) for cid in CELL_IDS})
                d2 = _derive_workload_metrics({cid: float(sampled2[cid][i]) for cid in CELL_IDS})
                draw_vals.append(d2[name] / d1[name])
            arr = np.asarray(draw_vals, dtype=np.float64)
            low, high = np.percentile(arr, [2.5, 97.5])
            effect_ratios[f"{name}_w2_over_w1"] = {
                "point_ratio": point_ratio,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "workload_1_value": float(derived1[name]),
                "workload_2_value": float(derived2[name]),
            }
        cell_contrasts: dict[str, Any] = {}
        n_obs = int(config.matched_prompt_count)
        n_obs_total = n_obs * blocks
        for cid in CELL_IDS:
            mean1 = float(totals1[cid] / n_obs_total)
            mean2 = float(totals2[cid] / n_obs_total)
            change_s = mean2 - mean1
            ratio = mean2 / mean1
            draw_change = (
                sampled2[cid] / n_obs_total - sampled1[cid] / n_obs_total
            )
            draw_ratio = (sampled2[cid] / n_obs_total) / (sampled1[cid] / n_obs_total)
            low_c, high_c = np.percentile(draw_change, [2.5, 97.5])
            low_r, high_r = np.percentile(draw_ratio, [2.5, 97.5])
            cell_contrasts[cid] = {
                "workload_1_mean_wall_seconds": mean1,
                "workload_2_mean_wall_seconds": mean2,
                "mean_wall_change_ms": float(change_s * 1000.0),
                "mean_wall_change_ci95_low_ms": float(low_c * 1000.0),
                "mean_wall_change_ci95_high_ms": float(high_c * 1000.0),
                "mean_wall_ratio_w2_over_w1": float(ratio),
                "mean_wall_ratio_ci95_low": float(low_r),
                "mean_wall_ratio_ci95_high": float(high_r),
            }
        contrasts[pair_id] = {
            "workload_1": w1,
            "workload_2": w2,
            "dimension_notes": _comparison_dimension_notes(spec1, spec2),
            "effect_ratios_w2_over_w1": effect_ratios,
            "cell_wall_contrasts": cell_contrasts,
            "bootstrap_unit": (
                "independent matched-whole-block resampling within each workload "
                "(workload random orders not paired across workloads); ratios recomputed from sums"
            ),
        }

    # Job-level prediction checks.
    prediction_checks: dict[str, Any] = {
        "A_recurrence_prediction_supported": None,
        "A_vs_B_absolute_replay_advantage_reduced": None,
        "C_vs_A_dense_eager_replay_speedup_smaller": None,
        "exploratory_interactions_not_asserted": True,
    }
    if "A" in per_workload:
        a_wall = per_workload["A"]["metrics"]["wall_request_seconds"]
        eager_ratio = a_wall["derived"]["aa1024_eager_dense_ratio"]
        replay_ratio = a_wall["derived"]["aa1024_replay_dense_ratio"]
        a_supported = bool(
            eager_ratio["point_ratio_of_sums"] > 1.0
            and replay_ratio["point_ratio_of_sums"] < 1.0
        )
        prediction_checks.update(
            {
                "A_recurrence_prediction_supported": a_supported,
                "A_eager_ratio_point": eager_ratio["point_ratio_of_sums"],
                "A_replay_ratio_point": replay_ratio["point_ratio_of_sums"],
                "A_eager_ratio_ci": [eager_ratio["ci95_low"], eager_ratio["ci95_high"]],
                "A_replay_ratio_ci": [replay_ratio["ci95_low"], replay_ratio["ci95_high"]],
            }
        )
        if "B" in per_workload:
            b_wall = per_workload["B"]["metrics"]["wall_request_seconds"]
            a_adv_ms = (
                float(a_wall["absolute"]["dense_replay"]["mean_seconds"])
                - float(a_wall["absolute"]["aa1024_replay"]["mean_seconds"])
            ) * 1000.0
            b_adv_ms = (
                float(b_wall["absolute"]["dense_replay"]["mean_seconds"])
                - float(b_wall["absolute"]["aa1024_replay"]["mean_seconds"])
            ) * 1000.0
            prediction_checks.update(
                {
                    "A_vs_B_absolute_replay_advantage_reduced": bool(
                        abs(b_adv_ms) < abs(a_adv_ms)
                    ),
                    "A_replay_advantage_ms": a_adv_ms,
                    "B_replay_advantage_ms": b_adv_ms,
                    "A_absolute_replay_advantage_ms": abs(a_adv_ms),
                    "B_absolute_replay_advantage_ms": abs(b_adv_ms),
                    "absolute_replay_advantage_reduction_ms": abs(a_adv_ms) - abs(b_adv_ms),
                    "A_replay_dense_ratio_point": a_wall["derived"][
                        "aa1024_replay_dense_ratio"
                    ]["point_ratio_of_sums"],
                    "B_replay_dense_ratio_point": b_wall["derived"][
                        "aa1024_replay_dense_ratio"
                    ]["point_ratio_of_sums"],
                }
            )
        if "C" in per_workload:
            c_wall = per_workload["C"]["metrics"]["wall_request_seconds"]
            a_speed = a_wall["derived"]["dense_eager_replay_speedup"]
            c_speed = c_wall["derived"]["dense_eager_replay_speedup"]
            prediction_checks.update(
                {
                    "C_vs_A_dense_eager_replay_speedup_smaller": bool(
                        c_speed["point_ratio_of_sums"] < a_speed["point_ratio_of_sums"]
                    ),
                    "A_dense_eager_replay_speedup": a_speed["point_ratio_of_sums"],
                    "A_dense_eager_replay_speedup_ci": [
                        a_speed["ci95_low"],
                        a_speed["ci95_high"],
                    ],
                    "C_dense_eager_replay_speedup": c_speed["point_ratio_of_sums"],
                    "C_dense_eager_replay_speedup_ci": [
                        c_speed["ci95_low"],
                        c_speed["ci95_high"],
                    ],
                    "A_prefill_fraction_of_wall_means": {
                        cid: a_wall["absolute"][cid]["first_token_fraction_of_wall_mean"]
                        for cid in CELL_IDS
                    },
                    "C_prefill_fraction_of_wall_means": {
                        cid: c_wall["absolute"][cid]["first_token_fraction_of_wall_mean"]
                        for cid in CELL_IDS
                    },
                }
            )

    # Normalized warm compute cost per million output tokens per workload.
    normalized_costs: dict[str, Any] = {}
    total_wall = 0.0
    total_tokens = 0
    for wid, rows in rows_by_workload.items():
        spec = workload_spec_by_id(wid)
        wall_sum = sum(float(r["wall_request_seconds"]) for r in rows)
        tokens_total = len(rows) * int(spec["batch_size"]) * int(spec["generated_tokens"])
        million_tokens = tokens_total / 1_000_000.0
        warm_cost = wall_sum / 3600.0 * COMBINED_USD_PER_HOUR
        gpu_only_cost = wall_sum / 3600.0 * A10_GPU_USD_PER_HOUR
        normalized_costs[wid] = {
            "warm_scored_request_wall_seconds_sum": float(wall_sum),
            "warm_scored_request_count": len(rows),
            "warm_scored_output_tokens_total": int(tokens_total),
            "combined_rate_usd_per_hour": COMBINED_USD_PER_HOUR,
            "warm_compute_cost_usd_excluding_setup": float(warm_cost),
            "usd_per_million_output_tokens": float(warm_cost / million_tokens),
            "gpu_only_usd_per_million_output_tokens": float(gpu_only_cost / million_tokens),
            "formula": (
                "sum of scored synchronized wall request seconds / 3600 * "
                "(0.99 + 2*0.0473 + 16*0.008) / (output tokens / 1e6); "
                "excludes capture, warm-up, preflight, setup, idle time and credits"
            ),
        }
        total_wall += wall_sum
        total_tokens += tokens_total
    overall_normalized = {
        "warm_scored_request_wall_seconds_sum": float(total_wall),
        "warm_scored_output_tokens_total": int(total_tokens),
        "warm_compute_cost_usd_excluding_setup": float(
            total_wall / 3600.0 * COMBINED_USD_PER_HOUR
        ),
        "usd_per_million_output_tokens": float(
            (total_wall / 3600.0 * COMBINED_USD_PER_HOUR) / (total_tokens / 1_000_000.0)
        ),
        "note": "pooled across available workloads for context only; per-workload costs reported separately",
    }
    return {
        "available_workloads": list(per_workload.keys()),
        "missing_configured_workloads": missing_configured,
        "complete_configured_set": not missing_configured,
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
        "workloads": per_workload,
        "contrasts": contrasts,
        "missing_comparisons": missing_comparisons,
        "prediction_checks": prediction_checks,
        "normalized_warm_compute_costs": normalized_costs,
        "overall_normalized_warm_compute_cost": overall_normalized,
        "primary_metric": "wall_request_seconds",
        "ratio_of_ratios_definition": (
            "R = (AA1024_replay / dense_replay) / (AA1024_eager / dense_eager) per workload; "
            "contrast effect ratios compare workload_2/workload_1."
        ),
        "scope_note": (
            "Cross-workload comparisons are within-job observational contrasts between "
            "matched workload measurements, not causal projections from isolated dimensions."
        ),
    }


# ---------------------------------------------------------------------------
# Generalized request execution helpers
# ---------------------------------------------------------------------------


def make_workload_buffers(
    *,
    workload_spec: Mapping[str, Any],
    device: str,
    torch: Any,
    vocab_size: int,
    logits_dtype: Any,
    with_probes: bool,
) -> dict[str, Any]:
    batch = int(workload_spec["batch_size"])
    prompt_length = int(workload_spec["prompt_length"])
    generated = int(workload_spec["generated_tokens"])
    total_len = prompt_length + generated - 1
    probes = probe_schedule(generated)
    buffers = {
        "prompt_buffer": torch.empty((batch, prompt_length), dtype=torch.long, device=device),
        "token_buffer": torch.empty((batch, 1), dtype=torch.long, device=device),
        "mask_full": torch.ones((batch, total_len), dtype=torch.long, device=device),
        "tokens_out": torch.empty((generated, batch), dtype=torch.long, device=device),
        "probes_buffer": (
            torch.empty(
                (probes["probe_count"], batch, vocab_size),
                dtype=logits_dtype,
                device=device,
            )
            if with_probes
            else None
        ),
    }
    return buffers


def workload_prefill_request(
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


def workload_decode_segment(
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
    batch_size: int,
    torch: Any,
) -> Any:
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
            tokens_out[step + 1].copy_(token_ids)
            token_buffer.copy_(token_ids.view(int(batch_size), 1))
            if probes_buffer is not None and probe_map is not None and step in probe_map:
                probes_buffer[int(probe_map[step])].copy_(logits[:, 0, :])
    return past


def execute_workload_request(
    *,
    model: Any,
    backbone: Any,
    interface: Any,
    head: Any,
    buffers: Mapping[str, Any],
    prompt_tokens: Any,
    mode: str,
    handle: Mapping[str, Any] | None,
    workload_spec: Mapping[str, Any],
    config: WorkloadMapConfig,
    torch: Any,
    device: str,
    use_probes: bool = False,
) -> dict[str, Any]:
    """Execute one complete warm request with synchronized wall/event boundaries."""
    batch = int(workload_spec["batch_size"])
    prompt_length = int(workload_spec["prompt_length"])
    generated = int(workload_spec["generated_tokens"])
    decode_steps = generated - 1
    total_len = prompt_length + generated - 1
    probes = probe_schedule(generated)
    probe_map = probes["steps"] if use_probes and buffers.get("probes_buffer") is not None else None
    probes_buffer = buffers.get("probes_buffer") if probe_map is not None else None
    if tuple(prompt_tokens.shape) != (batch, prompt_length):
        raise PythiaWorkloadMapError(
            f"prompt tensor shape {tuple(prompt_tokens.shape)} != {(batch, prompt_length)}"
        )
    if mode == "replay":
        if handle is None or not bool(handle.get("is_real_cuda_graph")):
            raise PythiaWorkloadMapError("replay request requires a captured real CUDA graph handle")
        token_buffer = handle["token_buffer"]
        mask_full = handle["mask_full"]
        tokens_out = handle["tokens_out"]
        if (
            token_buffer is not buffers["token_buffer"]
            or mask_full is not buffers["mask_full"]
            or tokens_out is not buffers["tokens_out"]
        ):
            raise PythiaWorkloadMapError("replay handle buffers do not match request cell buffers")
    else:
        token_buffer = buffers["token_buffer"]
        mask_full = buffers["mask_full"]
        tokens_out = buffers["tokens_out"]

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        events = {
            "start": torch.cuda.Event(enable_timing=True),
            "first": torch.cuda.Event(enable_timing=True),
            "staging": torch.cuda.Event(enable_timing=True),
            "end": torch.cuda.Event(enable_timing=True),
        }
    else:
        events = {"start": None, "first": None, "staging": None, "end": None}
    start_marker = h4._record_event(torch, device, events["start"])
    wall_start = time.perf_counter()
    buffers["prompt_buffer"].copy_(prompt_tokens)
    past, prefill_logits, token1 = workload_prefill_request(
        backbone=backbone,
        interface=interface,
        head=head,
        prompt_buffer=buffers["prompt_buffer"],
        mask_full=mask_full,
        prompt_length=prompt_length,
        torch=torch,
    )
    if probes_buffer is not None:
        probes_buffer[0].copy_(prefill_logits[:, 0, :])
    first_marker = h4._record_event(torch, device, events["first"])
    tokens_out[0].copy_(token1)
    token_buffer.copy_(token1.view(batch, 1))
    if mode == "replay":
        prefix_kv = cache_layer_tensors(past)
        initial_kv = handle["initial_kv"]
        if len(prefix_kv) != len(initial_kv):
            raise PythiaWorkloadMapError("prefix KV layer count mismatch in replay staging")
        for (pk, pv), (bk, bv) in zip(prefix_kv, initial_kv):
            if pk is None or pv is None:
                raise PythiaWorkloadMapError("prefill prefix KV unavailable")
            if tuple(bk.shape) != tuple(pk.shape) or tuple(bv.shape) != tuple(pv.shape):
                raise PythiaWorkloadMapError("prefix KV shape mismatch in replay staging")
            bk.copy_(pk)
            bv.copy_(pv)
    staging_marker = h4._record_event(torch, device, events["staging"])
    if mode == "replay":
        handle["graph"].replay()
        past_final = handle["past_final_cache"]
    else:
        past_final = workload_decode_segment(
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
            batch_size=batch,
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
    output_tokens = batch * generated
    return {
        "wall_request_seconds": wall_s,
        "request_event_seconds": request_event_s,
        "first_token_availability_seconds": first_s,
        "post_prefill_staging_seconds": staging_s,
        "decode_total_seconds": decode_s,
        "event_phase_residual_seconds": request_event_s - (first_s + staging_s + decode_s),
        "output_tokens_per_second_wall": float(output_tokens) / max(wall_s, 1e-12),
        "output_tokens_per_second_event": float(output_tokens)
        / max(request_event_s, 1e-12),
        "first_token_fraction_of_wall": first_s / max(wall_s, 1e-12),
        "decode_fraction_of_wall": decode_s / max(wall_s, 1e-12),
        "final_cache_length": get_cache_length(past_final),
        "expected_final_cache_length": int(total_len),
        "tokens_out": tokens_out,
        "past_final": past_final,
        "probes_buffer": probes_buffer,
        "mode": mode,
        "event_clock": "cuda_event" if str(device).startswith("cuda") else "cpu_wall_fixture",
    }


def build_workload_scratch_state(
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
    past, _logits, token1 = workload_prefill_request(
        backbone=backbone,
        interface=interface,
        head=head,
        prompt_buffer=scratch_prompt,
        mask_full=mask_full,
        prompt_length=prompt_length,
        torch=torch,
    )
    return past, token1


class TorchWorkloadGraphBackend:
    """Explicit torch.cuda.CUDAGraph capture/replay for a fixed workload decode segment."""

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
            raise PythiaWorkloadMapError(
                "torch.cuda.CUDAGraph backend requires CUDA; no fallback is used"
            )
        batch = int(token_buffer.shape[0])
        capture_started = time.perf_counter()
        warmup_started = time.perf_counter()
        torch.cuda.synchronize()
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(int(warmup_iterations)):
                warm_cache, warm_first = build_scratch_state_fn()
                first = warm_first.reshape(-1)
                token_buffer.copy_(first.view(batch, 1))
                tokens_out[0].copy_(first)
                segment_fn(warm_cache, token_buffer, mask_full, tokens_out, probes_buffer)
        torch.cuda.current_stream().wait_stream(side_stream)
        torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - warmup_started
        initial_cache, scratch_first = build_scratch_state_fn()
        first = scratch_first.reshape(-1)
        token_buffer.copy_(first.view(batch, 1))
        tokens_out[0].copy_(first)
        torch.cuda.synchronize()
        initial_kv = cache_layer_tensors(initial_cache)
        if not initial_kv or any(k is None or v is None for k, v in initial_kv):
            raise PythiaWorkloadMapError("capture initial prefix KV unavailable")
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
            raise PythiaWorkloadMapError("captured final KV tensors unavailable")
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
            raise PythiaWorkloadMapError("replay handle is not a real CUDA graph")
        handle["graph"].replay()


# ---------------------------------------------------------------------------
# Native references, validation helpers, launch check
# ---------------------------------------------------------------------------


def native_eager_reference_workload(
    *,
    model: Any,
    prompt_tokens: Any,
    workload_spec: Mapping[str, Any],
    config: WorkloadMapConfig,
    torch: Any,
    device: str,
    native_cache_factory: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    batch = int(workload_spec["batch_size"])
    prompt_length = int(workload_spec["prompt_length"])
    generated = int(workload_spec["generated_tokens"])
    decode_steps = generated - 1
    total_len = prompt_length + decode_steps
    probes = probe_schedule(generated)
    probe_steps = probes["steps"]
    if tuple(prompt_tokens.shape) != (batch, prompt_length):
        raise PythiaWorkloadMapError("native prompt tensor shape mismatch")
    mask_full = torch.ones((batch, total_len), dtype=torch.long, device=device)
    forward_info = h4d._native_model_forward_info(model)
    cache = h4d._create_native_cache(model, native_cache_factory)
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 50304))
    head_dtype = torch.bfloat16
    try:
        head_dtype = fm.get_lm_head(model)[0].weight.dtype
    except Exception:
        pass
    probe_tensor = torch.empty(
        (probes["probe_count"], batch, vocab_size), dtype=head_dtype, device=device
    )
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
        probe_tensor[0].copy_(logits)
        for step in range(decode_steps):
            result = h4d._native_lm_forward(
                model=model,
                forward_info=forward_info,
                input_ids=token.view(batch, 1),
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
            if step in probe_steps:
                probe_tensor[int(probe_steps[step])].copy_(logits)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        tokens = torch.stack(token_list, dim=0)
        final_kv = [(k.detach().clone(), v.detach().clone()) for k, v in cache_layer_tensors(cache)]
        final_lengths = get_cache_lengths_per_layer(cache)
        return {
            "tokens": tokens,
            "probes": probe_tensor,
            "final_kv": final_kv,
            "final_lengths": final_lengths,
            "finite": bool(torch.isfinite(probe_tensor.float()).all().item()),
            "logits_to_keep_used": bool(result.get("logits_to_keep_used")),
        }


def compare_workload_tokens(ref_tokens: Any, other_tokens: Any, torch: Any) -> dict[str, Any]:
    if tuple(ref_tokens.shape) != tuple(other_tokens.shape):
        raise PythiaWorkloadMapError("token stack shape mismatch")
    agreement = ref_tokens == other_tokens
    return {
        "length": int(ref_tokens.numel()),
        "shape": list(ref_tokens.shape),
        "exact_equal": bool(torch.equal(ref_tokens, other_tokens)),
        "greedy_agreement_count": int(agreement.sum().item()),
        "greedy_mismatch_count": int((~agreement).sum().item()),
        "token_ids_returned": False,
    }


def compare_workload_probes(
    ref_probes: Any,
    other_probes: Any,
    *,
    config: WorkloadMapConfig,
    workload_spec: Mapping[str, Any],
    torch: Any,
) -> dict[str, Any]:
    labels = probe_schedule(int(workload_spec["generated_tokens"]))["labels"]
    per_probe: dict[str, Any] = {}
    all_ok = True
    for index, label in enumerate(labels):
        metrics = dp.compare_logits_compact(
            ref_probes[index],
            other_probes[index],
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


def capture_workload_position_records(
    *,
    model: Any,
    torch: Any,
    run_callable: Callable[[], Any],
    expected_prefill: bool,
    workload_spec: Mapping[str, Any],
) -> dict[str, Any]:
    recorder = h4d._LayerStepRecorder(model, torch)
    recorder.attach()
    try:
        run_callable()
    finally:
        recorder.close()
    records = list(recorder.records)
    batch = int(workload_spec["batch_size"])
    prompt_length = int(workload_spec["prompt_length"])
    decode_steps = int(workload_spec["generated_tokens"]) - 1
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
                expected_2d_mask_shape=(batch, prompt_length),
                batch_size=batch,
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
                expected_2d_mask_shape=(batch, prompt_length + 1 + step),
                batch_size=batch,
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


def check_model_context_capacity(
    model: Any, workload_spec: Mapping[str, Any]
) -> dict[str, Any]:
    required = int(workload_spec["context_required_length"])
    config = getattr(model, "config", None)
    max_positions = getattr(config, "max_position_embeddings", None)
    if max_positions is None:
        return {
            "max_position_embeddings": None,
            "required_length": required,
            "supported": True,
            "note": "model config did not declare max_position_embeddings; not blocked by a declared limit",
        }
    return {
        "max_position_embeddings": int(max_positions),
        "required_length": required,
        "supported": bool(int(max_positions) >= required),
        "note": "prompt_length + generated_tokens - 1 must not exceed declared context capacity",
    }


def lightweight_launch_check_workload(
    *,
    cells: Mapping[str, Mapping[str, Any]],
    prompt_tokens_by_id: Mapping[int, Any],
    workload_spec: Mapping[str, Any],
    config: WorkloadMapConfig,
    device: str,
    run_path: Path,
    torch: Any,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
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
                    execute_workload_request(
                        model=cell["model"],
                        backbone=cell["backbone"],
                        interface=cell["interface"],
                        head=cell["head"],
                        buffers=cell["buffers"],
                        prompt_tokens=prompt_tokens_by_id[0],
                        mode="replay",
                        handle=handle,
                        workload_spec=workload_spec,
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
                kernels = [r for r in records if r.get("kind") == "device_kernel"]
                copies = [r for r in records if r.get("kind") == "device_copy"]
                check_status = (
                    "completed"
                    if len(graph_launches) > 0
                    else "completed_missing_graph_launch_event"
                )
                records_out.append(
                    {
                        "representation": rep,
                        "workload_id": str(workload_spec["workload_id"]),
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
                    "workload_id": str(workload_spec["workload_id"]),
                    "status": "launch_check_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "graph_launch_event_count": None,
                    "kernel_event_count": None,
                }
            )
    result = {
        "workload_id": str(workload_spec["workload_id"]),
        "status": "completed" if not failures else "failed_or_partial",
        "tracing_supported_activities": [str(getattr(a, "name", a)) for a in activities],
        "cuda_tracing_supported": bool(cuda_supported),
        "checks": records_out,
        "failures": failures,
        "clean_results_not_affected": True,
    }
    h4.write_json_overwrite(run_path / "lightweight_launch_check.json", result)
    return result


# ---------------------------------------------------------------------------
# Per-workload pipeline
# ---------------------------------------------------------------------------


SCORED_FIELDS = [
    "workload_id",
    "batch_size",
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
    "prompt_article_ids",
    "prompt_kind",
    "cell_order_in_prompt",
    "request_order_in_block",
    "prompt_tokens",
    "generated_tokens",
    "decode_steps",
    "sequences_per_request",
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
    "first_token_fraction_of_wall",
    "decode_fraction_of_wall",
    "replay_used_real_cuda_graph",
    "event_clock",
    "timing_domain",
]

WARMUP_FIELDS = [
    "workload_id",
    "batch_size",
    "cell_id",
    "representation",
    "condition_id",
    "mode",
    "warmup_round",
    "warmup_order_index",
    "prompt_id",
    "prompt_ids",
    "prompt_length",
    "generated_tokens",
    "sequences_per_request",
    "output_tokens_total",
    "wall_request_seconds",
    "request_event_seconds",
    "first_token_availability_seconds",
    "post_prefill_staging_seconds",
    "decode_total_seconds",
    "final_cache_length",
    "timing_domain",
]

VALIDATION_FIELDS = ["variant", "check", "passed", "value", "tolerance", "note"]


def _capture_amortization_workload(
    *,
    analysis: Mapping[str, Any],
    main_capture_metadata: Mapping[str, Mapping[str, Any]],
    workload_spec: Mapping[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    eager_abs = analysis["metrics"]["wall_request_seconds"]["absolute"]
    for rep in REPRESENTATIONS:
        savings = float(eager_abs[f"{rep}_eager"]["mean_seconds"]) - float(
            eager_abs[f"{rep}_replay"]["mean_seconds"]
        )
        setup = float(main_capture_metadata[rep]["total_capture_seconds"])
        warmup_seconds = float(main_capture_metadata[rep]["warmup_seconds"])
        capture_seconds = float(main_capture_metadata[rep]["capture_seconds"])
        out[rep] = {
            "incremental_capture_setup_seconds": setup,
            "side_stream_warmup_seconds": warmup_seconds,
            "pure_capture_seconds": capture_seconds,
            "capture_warmup_iterations": int(
                main_capture_metadata[rep]["warmup_iterations"]
            ),
            "initial_kv_storage_bytes": int(
                main_capture_metadata[rep]["initial_kv_storage_bytes"]
            ),
            "mean_request_savings_seconds_vs_own_eager": savings,
            "mean_request_savings_ms_vs_own_eager": savings * 1000.0,
            "positive_savings": bool(savings > 0.0),
            "requests_to_amortize_rounded_up": (
                int(math.ceil(setup / savings)) if savings > 0.0 else None
            ),
            "workload_id": str(workload_spec["workload_id"]),
            "note": (
                "Setup is the per-representation capture call including side-stream "
                f"warm-up iterations ({int(main_capture_metadata[rep]['warmup_iterations'])} x) "
                "plus pure graph capture. Recurring cost is the mean synchronized wall request "
                "saving vs this model's own eager path. Balanced warm-up requests, correctness "
                "preflight, common model/data loading, factor construction and launch checks are excluded."
            ),
        }
    return out


def run_workload_pipeline(
    *,
    config: WorkloadMapConfig,
    workload_spec: Mapping[str, Any],
    models_by_rep: Mapping[str, Mapping[str, Any]],
    prompts_metadata: Mapping[str, Any],
    short_prompts_tokens: Sequence[Sequence[int]],
    long_prompts_tokens: Sequence[Sequence[int]],
    output_dir: Path | str,
    device: str,
    graph_backend: Any | None = None,
    native_cache_factory: Callable[[Any], Any] | None = None,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
    job_started_perf: float | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    workload_started = time.perf_counter()
    wid = str(workload_spec["workload_id"])
    run_path = Path(output_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    precision = pp._configure_precision(torch, config.base.cpu_threads, device)
    backend = graph_backend if graph_backend is not None else TorchWorkloadGraphBackend(torch, device)
    cells_specs = cell_specs(config)
    specs_by_id = {s["cell_id"]: s for s in cells_specs}
    layer_indices = tuple(int(v) for v in config.base.layer_indices)
    batch = int(workload_spec["batch_size"])
    prompt_length = int(workload_spec["prompt_length"])
    generated = int(workload_spec["generated_tokens"])
    decode_steps = generated - 1
    expected_final = prompt_length + generated - 1
    probes = probe_schedule(generated)
    validation_checks: list[dict[str, Any]] = []
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        if len(m["target_infos"]) != len(layer_indices):
            raise PythiaWorkloadMapError(f"{rep} target info count mismatch")
        if bool(m["model"].training):
            raise PythiaWorkloadMapError(f"{rep} model must be eval")
        if any(p.requires_grad for p in m["model"].parameters()):
            raise PythiaWorkloadMapError(f"{rep} parameters require grad")
    capacity = check_model_context_capacity(
        models_by_rep["dense"]["model"], workload_spec
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "context_capacity_supports_prompt_plus_decode",
            "passed": bool(capacity["supported"]),
            "value": float(capacity["required_length"]),
            "tolerance": _optional_float(capacity["max_position_embeddings"]),
            "note": f"max_position_embeddings={capacity['max_position_embeddings']}; required={capacity['required_length']}; {capacity['note']}",
        }
    )
    if not capacity["supported"]:
        diagnostics = {
            "workload_id": wid,
            "status": "unsupported_shape",
            "reason": "context_capacity_exceeded",
            "context_capacity": capacity,
            "workload_spec": dict(workload_spec),
        }
        h4.write_json_overwrite(run_path / "workload_diagnostics.json", diagnostics)
        h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
        h4.write_json_overwrite(
            run_path / "metadata.json",
            {
                "created_utc": _now_utc(),
                "status": "unsupported_shape",
                "workload_id": wid,
                "workload_spec": dict(workload_spec),
                "diagnostics": diagnostics,
            },
        )
        raise UnsupportedWorkloadError(
            f"workload {wid} requires context {capacity['required_length']} > declared {capacity['max_position_embeddings']}"
        )

    prompt_sets_runtime = build_workload_prompt_sets(
        workload_id=wid,
        config=config,
        short_tokens=short_prompts_tokens,
        long_tokens=long_prompts_tokens,
        short_metadata=prompts_metadata["short"],
        long_metadata=prompts_metadata["long"],
    )
    if len(prompt_sets_runtime) != int(config.matched_prompt_count):
        raise PythiaWorkloadMapError("workload prompt set count mismatch")
    prompt_tensors: dict[int, Any] = {}
    prompt_set_metadata: dict[int, dict[str, Any]] = {}
    for pset in prompt_sets_runtime:
        pid = int(pset["set_id"])
        prompt_tensors[pid] = torch.tensor(
            pset["tokens"], dtype=torch.long, device=device
        )
        if tuple(prompt_tensors[pid].shape) != (batch, prompt_length):
            raise PythiaWorkloadMapError("workload prompt tensor shape mismatch")
        prompt_set_metadata[pid] = {
            key: value
            for key, value in pset.items()
            if key != "tokens"
        }
    validation_checks.append(
        {
            "variant": "all",
            "check": "workload_prompt_sets_selected_without_padding_or_leakage",
            "passed": True,
            "value": float(len(prompt_tensors)),
            "tolerance": float(config.matched_prompt_count),
            "note": f"workload={wid}; prompt_kind={workload_spec['prompt_domain']}; prompt_ids={[prompt_set_metadata[p]['prompt_ids'] for p in sorted(prompt_set_metadata)]}; no raw text/token IDs saved",
        }
    )

    cells: dict[str, dict[str, Any]] = {}
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        vocab_size = int(getattr(m["model"].config, "vocab_size", 50304))
        logits_dtype = m["head"].weight.dtype
        for mode in ("eager", "replay"):
            cell_id = f"{rep}_{mode}"
            spec = specs_by_id[cell_id]
            buffers = make_workload_buffers(
                workload_spec=workload_spec,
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
        probe_map = probes["steps"] if with_probes else None
        probes_buffer = cell_buffers["probes_buffer"] if with_probes else None
        token_buffer = cell_buffers["token_buffer"]
        mask_full = cell_buffers["mask_full"]
        tokens_out = cell_buffers["tokens_out"]
        scratch_prompt = prompt_tensors[0]

        def _build_scratch_state():
            return build_workload_scratch_state(
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                prompt_tokens=scratch_prompt,
                mask_full=mask_full,
                prompt_length=prompt_length,
                torch=torch,
            )

        def _segment_fn(cache_in, tok_buf, mask_buf, tok_out, probe_buf):
            return workload_decode_segment(
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                initial_cache=cache_in,
                token_buffer=tok_buf,
                mask_full=mask_buf,
                tokens_out=tok_out,
                probes_buffer=probe_buf,
                probe_map=probe_map,
                prefix_length=prompt_length,
                decode_steps=decode_steps,
                batch_size=batch,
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
            raise PythiaWorkloadMapError(f"{wid} {label} did not produce a real CUDA graph")
        if str(device).startswith("cuda") and not isinstance(
            handle.get("graph"), torch.cuda.CUDAGraph
        ):
            raise PythiaWorkloadMapError(f"{wid} {label} graph handle is not torch.cuda.CUDAGraph")
        initial_lengths = list(handle.get("initial_cache_lengths", []))
        final_lengths = list(handle.get("captured_final_cache_lengths", []))
        if len(initial_lengths) != len(layer_indices) or any(
            int(v) != prompt_length for v in initial_lengths
        ):
            raise PythiaWorkloadMapError(f"{wid} {label} captured initial cache length mismatch")
        if len(final_lengths) != len(layer_indices) or any(
            int(v) != expected_final for v in final_lengths
        ):
            raise PythiaWorkloadMapError(f"{wid} {label} captured final cache length mismatch")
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
            "workload_id": wid,
            "representation": rep,
            "graph_label": label,
            "backend": handle.get("backend"),
            "is_real_cuda_graph": bool(handle.get("is_real_cuda_graph")),
            "graph_count": 1,
            "batch_size": batch,
            "prompt_length": prompt_length,
            "generated_tokens": generated,
            "decode_steps": decode_steps,
            "initial_cache_length": prompt_length,
            "final_cache_length": expected_final,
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
            "available_memory_note": (
                "joint residency of two models plus current-workload graphs; not single-model deployment memory"
            ),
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

    # Correctness preflight outside scoring: capture probe + main graphs per representation.
    preflight_started = time.perf_counter()
    preflight_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    main_capture_metadata: dict[str, Any] = {}
    diagnostic_capture_metadata: dict[str, Any] = {}
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        probe_buffers = make_workload_buffers(
            workload_spec=workload_spec,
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
        main_cell = cells[f"{rep}_replay"]
        main_info = _capture_graph_for(
            rep=rep,
            cell_buffers=main_cell["buffers"],
            with_probes=False,
            label="scored_reusable_graph",
        )
        main_cell["handle"] = main_info["handle"]
        main_capture_metadata[rep] = main_info["metadata"]
        references: dict[int, dict[str, Any]] = {}
        for pid in sorted(prompt_set_metadata):
            prompt_tokens = prompt_tensors[pid]
            native_payload: dict[str, Any] = {}

            def _native_run():
                native_payload["result"] = native_eager_reference_workload(
                    model=m["model"],
                    prompt_tokens=prompt_tokens,
                    workload_spec=workload_spec,
                    config=config,
                    torch=torch,
                    device=device,
                    native_cache_factory=native_cache_factory,
                )

            positions_native = capture_workload_position_records(
                model=m["model"],
                torch=torch,
                run_callable=_native_run,
                expected_prefill=True,
                workload_spec=workload_spec,
            )
            ref = native_payload["result"]
            references[pid] = ref
            if list(ref["final_lengths"]) != [expected_final] * len(layer_indices):
                failures.append(
                    {
                        "representation": rep,
                        "prompt_id": pid,
                        "path": "native_reference",
                        "reason": "final cache length mismatch",
                    }
                )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "prompt_id": pid,
                    "path": "native_reference_positions",
                    "passed": bool(positions_native["all_positions_ok"]),
                    "positions": positions_native,
                }
            )
            if not positions_native["all_positions_ok"]:
                failures.append(
                    {"representation": rep, "prompt_id": pid, "path": "native_reference_positions"}
                )
            eager_cell = cells[f"{rep}_eager"]
            eager_probes = torch.empty_like(probe_buffers["probes_buffer"])
            eager_probe_buffers = dict(eager_cell["buffers"])
            eager_probe_buffers["probes_buffer"] = eager_probes
            eager_payload: dict[str, Any] = {}

            def _eager_run():
                eager_payload["result"] = execute_workload_request(
                    model=m["model"],
                    backbone=m["backbone"],
                    interface=m["interface"],
                    head=m["head"],
                    buffers=eager_probe_buffers,
                    prompt_tokens=prompt_tokens,
                    mode="eager",
                    handle=None,
                    workload_spec=workload_spec,
                    config=config,
                    torch=torch,
                    device=device,
                    use_probes=True,
                )

            positions_eager = capture_workload_position_records(
                model=m["model"],
                torch=torch,
                run_callable=_eager_run,
                expected_prefill=True,
                workload_spec=workload_spec,
            )
            eager_result = eager_payload["result"]
            eager_tokens = eager_result["tokens_out"].detach().clone()
            eager_kv = [
                (k.detach().clone(), v.detach().clone())
                for k, v in cache_layer_tensors(eager_result["past_final"])
            ]
            eager_probe_clone = eager_probes.detach().clone()
            eager_tokens_cmp = compare_workload_tokens(ref["tokens"], eager_tokens, torch)
            eager_kv_cmp = cg.compare_kv_snapshots(ref["final_kv"], eager_kv, torch)
            eager_probe_cmp = compare_workload_probes(
                ref["probes"],
                eager_probe_clone,
                config=config,
                workload_spec=workload_spec,
                torch=torch,
            )
            eager_ok = bool(
                eager_tokens_cmp["exact_equal"]
                and eager_kv_cmp["finite"]
                and int(eager_result["final_cache_length"]) == expected_final
                and float(eager_kv_cmp["relative_frobenius_error"])
                <= config.correctness_rel_frobenius_tol
                and float(eager_kv_cmp["max_abs_error"]) <= config.correctness_max_abs_tol
                and eager_probe_cmp["all_passed_existing_policy"]
                and positions_eager["all_positions_ok"]
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "prompt_id": pid,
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
                failures.append({"representation": rep, "prompt_id": pid, "path": "eager_vs_native"})
            main_result = execute_workload_request(
                model=m["model"],
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                buffers=main_cell["buffers"],
                prompt_tokens=prompt_tokens,
                mode="replay",
                handle=main_cell["handle"],
                workload_spec=workload_spec,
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
            main_tokens_cmp = compare_workload_tokens(ref["tokens"], main_tokens, torch)
            main_kv_cmp = cg.compare_kv_snapshots(ref["final_kv"], main_kv, torch)
            main_ok = bool(
                main_tokens_cmp["exact_equal"]
                and main_kv_cmp["finite"]
                and int(main_result["final_cache_length"]) == expected_final
                and float(main_kv_cmp["relative_frobenius_error"])
                <= config.correctness_rel_frobenius_tol
                and float(main_kv_cmp["max_abs_error"]) <= config.correctness_max_abs_tol
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "prompt_id": pid,
                    "path": "scored_replay_graph_vs_native",
                    "tokens": main_tokens_cmp,
                    "kv": main_kv_cmp,
                    "final_length": int(main_result["final_cache_length"]),
                    "passed": main_ok,
                }
            )
            if not main_ok:
                failures.append(
                    {"representation": rep, "prompt_id": pid, "path": "scored_replay_graph_vs_native"}
                )
            probe_result = execute_workload_request(
                model=m["model"],
                backbone=m["backbone"],
                interface=m["interface"],
                head=m["head"],
                buffers=probe_buffers,
                prompt_tokens=prompt_tokens,
                mode="replay",
                handle=probe_handle,
                workload_spec=workload_spec,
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
            probe_tokens_cmp = compare_workload_tokens(ref["tokens"], probe_tokens, torch)
            probe_kv_cmp = cg.compare_kv_snapshots(ref["final_kv"], probe_kv, torch)
            probe_logits_cmp = compare_workload_probes(
                ref["probes"],
                probe_probe_clone,
                config=config,
                workload_spec=workload_spec,
                torch=torch,
            )
            probe_vs_main_tokens = compare_workload_tokens(main_tokens, probe_tokens, torch)
            probe_vs_main_kv = cg.compare_kv_snapshots(main_kv, probe_kv, torch)
            probe_ok = bool(
                probe_tokens_cmp["exact_equal"]
                and probe_vs_main_tokens["exact_equal"]
                and probe_vs_main_kv["exact_equal"]
                and probe_kv_cmp["finite"]
                and int(probe_result["final_cache_length"]) == expected_final
                and float(probe_kv_cmp["relative_frobenius_error"])
                <= config.correctness_rel_frobenius_tol
                and float(probe_kv_cmp["max_abs_error"]) <= config.correctness_max_abs_tol
                and probe_logits_cmp["all_passed_existing_policy"]
            )
            preflight_rows.append(
                {
                    "representation": rep,
                    "condition_id": models_by_rep[rep]["condition_id"],
                    "prompt_id": pid,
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
                        "prompt_id": pid,
                        "path": "diagnostic_probe_replay_vs_native_and_main_graph",
                    }
                )
            del eager_tokens, eager_kv, eager_probe_clone, main_tokens, main_kv, probe_tokens, probe_kv, probe_probe_clone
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
            and r.get("tokens_vs_main_graph", {}).get("exact_equal", True)
            for r in rep_rows_for_prompts
        )
        feedback_ok = bool(
            token_exact_all
            and len(rep_rows_for_prompts) == 3 * len(prompt_set_metadata)
        )
        preflight_rows.append(
            {
                "representation": rep,
                "condition_id": models_by_rep[rep]["condition_id"],
                "path": "genuine_generated_token_feedback_all_prompts",
                "prompt_set_count": len(prompt_set_metadata),
                "sequences_per_prompt_set": batch,
                "generated_tokens_per_sequence": generated,
                "generated_tokens_total_per_prompt_set": batch * generated,
                "all_tokens_exact_vs_native": token_exact_all,
                "passed": feedback_ok,
            }
        )
        if not feedback_ok:
            failures.append(
                {"representation": rep, "path": "genuine_generated_token_feedback_all_prompts"}
            )
        prompt_a = min(prompt_set_metadata)
        if len(prompt_set_metadata) > 1:
            prompt_b = sorted(prompt_set_metadata)[1]

            def _replay_snapshot(pid: int) -> dict[str, Any]:
                result = execute_workload_request(
                    model=m["model"],
                    backbone=m["backbone"],
                    interface=m["interface"],
                    head=m["head"],
                    buffers=main_cell["buffers"],
                    prompt_tokens=prompt_tensors[pid],
                    mode="replay",
                    handle=main_cell["handle"],
                    workload_spec=workload_spec,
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
            a_exact = compare_workload_tokens(snap_a1["tokens"], snap_a2["tokens"], torch)
            a_kv_exact = cg.compare_kv_snapshots(snap_a1["kv"], snap_a2["kv"], torch)
            b_vs_ref = compare_workload_tokens(
                references[prompt_b]["tokens"], snap_b["tokens"], torch
            )
            b_kv_vs_ref = cg.compare_kv_snapshots(
                references[prompt_b]["final_kv"], snap_b["kv"], torch
            )
            refs_dist = dp.compare_logits_compact(
                references[prompt_a]["probes"][0],
                references[prompt_b]["probes"][0],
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
                and snap_a1["final_length"] == expected_final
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
                failures.append(
                    {"representation": rep, "path": "A_B_A_stale_state_and_distinguishable_prompts"}
                )
            del snap_a1, snap_b, snap_a2
        staged_result = execute_workload_request(
            model=m["model"],
            backbone=m["backbone"],
            interface=m["interface"],
            head=m["head"],
            buffers=main_cell["buffers"],
            prompt_tokens=prompt_tensors[prompt_a],
            mode="replay",
            handle=main_cell["handle"],
            workload_spec=workload_spec,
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
            main_cell["handle"]["tokens_out"][0].view(batch, 1)
        )
        main_cell["handle"]["graph"].replay()
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        second_tokens = main_cell["buffers"]["tokens_out"].detach().clone()
        second_kv = [
            (k.detach().clone(), v.detach().clone())
            for k, v in cache_layer_tensors(main_cell["handle"]["past_final_cache"])
        ]
        repeat_tokens = compare_workload_tokens(first_tokens, second_tokens, torch)
        repeat_kv = cg.compare_kv_snapshots(first_kv, second_kv, torch)
        repeat_ok = bool(
            repeat_tokens["exact_equal"]
            and repeat_kv["exact_equal"]
            and get_cache_length(main_cell["handle"]["past_final_cache"]) == expected_final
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
            failures.append(
                {"representation": rep, "path": "repeated_replay_no_restage_no_accumulation"}
            )
        del staged_result, first_tokens, first_kv, second_tokens, second_kv
        del probe_handle_info, probe_handle, probe_buffers
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        references.clear()
        del references

    preflight_seconds = time.perf_counter() - preflight_started
    preflight_status = "passed" if not failures else "failed"
    preflight_policy = {
        "workload_id": wid,
        "workload_spec": dict(workload_spec),
        "near_tie_logit_margin": float(config.near_tie_logit_margin),
        "relative_frobenius_tolerance": float(config.correctness_rel_frobenius_tol),
        "max_abs_tolerance": float(config.correctness_max_abs_tol),
        "token_exact_agreement_required": True,
        "final_cache_length": expected_final,
        "probe_labels": list(probes["labels"]),
        "probe_decode_steps": {str(k): v for k, v in probes["steps"].items()},
        "diagnostic_copies_and_hooks_outside_scoring": True,
        "token_ids_logits_kv_not_returned": True,
        "fresh_native_eager_reference_per_prompt_set": True,
        "position_and_mask_records_checked_for_native_and_eager_paths": True,
    }
    preflight_payload = {
        "created_utc": _now_utc(),
        "status": preflight_status,
        "policy": preflight_policy,
        "rows": preflight_rows,
        "failures": failures,
    }
    h4.write_json_overwrite(run_path / "correctness_preflight.json", preflight_payload)
    validation_checks.append(
        {
            "variant": "all",
            "check": "correctness_preflight_before_scoring",
            "passed": preflight_status == "passed",
            "value": float(len(preflight_rows)),
            "tolerance": None,
            "note": f"status={preflight_status}; rows={len(preflight_rows)}; failures={failures[:3]}",
        }
    )
    hooks_remaining = False
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        for info in m["target_infos"]:
            module = m["model"].get_submodule(str(info["module_name"]))
            if (
                pp.module_forward_pre_hook_count(module) != 0
                or len(getattr(module, "_forward_hooks", {})) != 0
            ):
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
            "workload_id": wid,
            "workload_spec": dict(workload_spec),
            "preflight_status": preflight_status,
            "preflight_failures": failures,
            "config": config.as_dict(),
            "correctness_preflight": {
                "status": preflight_status,
                "row_count": len(preflight_rows),
                "failures": failures,
                "path": "correctness_preflight.json",
            },
            "timings": {
                "correctness_preflight_seconds": preflight_seconds,
                "workload_total_seconds": time.perf_counter() - workload_started,
            },
            "notes": ["Correctness preflight failed before scoring; no clean timing rows collected."],
        }
        h4.write_json_overwrite(run_path / "metadata.json", metadata)
        return {
            "status": "validation_failed",
            "workload_id": wid,
            "run_dir": str(run_path),
            "metadata": metadata,
            "workload_total_seconds": time.perf_counter() - workload_started,
        }

    # Balanced warm-up per workload.
    warmup_plan = balanced_warmup_plan_workload(config, cells_specs)
    warmup_rows: list[dict[str, Any]] = []
    warmup_started = time.perf_counter()
    for warmup_entry in warmup_plan:
        cid = str(warmup_entry["cell_id"])
        cell = cells[cid]
        pid = int(warmup_entry["prompt_id"])
        result = execute_workload_request(
            model=cell["model"],
            backbone=cell["backbone"],
            interface=cell["interface"],
            head=cell["head"],
            buffers=cell["buffers"],
            prompt_tokens=prompt_tensors[pid],
            mode=cell["mode"],
            handle=cell["handle"],
            workload_spec=workload_spec,
            config=config,
            torch=torch,
            device=device,
            use_probes=False,
        )
        if int(result["final_cache_length"]) != expected_final:
            raise PythiaWorkloadMapError(
                f"warmup final cache length {result['final_cache_length']} != {expected_final}"
            )
        warmup_rows.append(
            {
                "workload_id": wid,
                "batch_size": batch,
                "cell_id": cid,
                "representation": cell["representation"],
                "condition_id": cell["condition_id"],
                "mode": cell["mode"],
                "warmup_round": int(warmup_entry["warmup_round"]),
                "warmup_order_index": int(warmup_entry["warmup_order_index"]),
                "prompt_id": pid,
                "prompt_ids": ";".join(str(v) for v in prompt_set_metadata[pid]["prompt_ids"]),
                "prompt_length": prompt_length,
                "generated_tokens": generated,
                "sequences_per_request": batch,
                "output_tokens_total": batch * generated,
                "wall_request_seconds": result["wall_request_seconds"],
                "request_event_seconds": result["request_event_seconds"],
                "first_token_availability_seconds": result["first_token_availability_seconds"],
                "post_prefill_staging_seconds": result["post_prefill_staging_seconds"],
                "decode_total_seconds": result["decode_total_seconds"],
                "final_cache_length": int(result["final_cache_length"]),
                "timing_domain": f"warm_full_greedy_request_b{batch}_p{prompt_length}_g{generated}",
            }
        )
    warmup_seconds = time.perf_counter() - warmup_started
    warmup_counts: dict[tuple[str, int], int] = {}
    for row in warmup_rows:
        key = (row["cell_id"], int(row["prompt_id"]))
        warmup_counts[key] = warmup_counts.get(key, 0) + 1
    expected_warmup_count = int(config.warmup_iterations_per_cell_prompt)
    warmup_balanced = bool(
        len(warmup_counts) == len(cells_specs) * len(prompt_set_metadata)
        and all(v == expected_warmup_count for v in warmup_counts.values())
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "balanced_warmup_equal_counts_every_cell_prompt",
            "passed": warmup_balanced,
            "value": float(len(warmup_rows)),
            "tolerance": float(len(warmup_plan)),
            "note": f"counts_uniform={warmup_balanced}; cells={len(cells_specs)} prompt_sets={len(prompt_set_metadata)} iterations={expected_warmup_count}",
        }
    )
    if not warmup_balanced:
        raise PythiaWorkloadMapError("warmup counts not balanced")
    h4.write_raw_csv(run_path / "raw_warmup_requests.csv", WARMUP_FIELDS, warmup_rows)

    scoring_seed = BOOTSTRAP_SEED + WORKLOAD_IDS.index(wid)
    plan = build_scoring_plan_workload(
        config, cells_specs, workload_id=wid, seed=scoring_seed
    )
    h4.write_json_overwrite(
        run_path / "scoring_plan.json",
        {
            "created_utc": _now_utc(),
            "workload_id": wid,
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
                    "workload_id": wid,
                    "label": label,
                    "updated_utc": _now_utc(),
                    "scored_rows": len(raw_rows),
                    "warmup_rows": len(warmup_rows),
                    "validation_checks": len(validation_checks),
                    "workload_elapsed_seconds": time.perf_counter() - workload_started,
                },
            )
        except Exception:
            pass

    _persist_progress("before_scoring")
    runtime_truncated = False
    for block in plan["blocks"]:
        for entry in block["entries"]:
            cid = str(entry["cell_id"])
            cell = cells[cid]
            spec = cell["spec"]
            pid = int(entry["prompt_id"])
            pmeta = prompt_set_metadata[pid]
            result = execute_workload_request(
                model=cell["model"],
                backbone=cell["backbone"],
                interface=cell["interface"],
                head=cell["head"],
                buffers=cell["buffers"],
                prompt_tokens=prompt_tensors[pid],
                mode=cell["mode"],
                handle=cell["handle"],
                workload_spec=workload_spec,
                config=config,
                torch=torch,
                device=device,
                use_probes=False,
            )
            if int(result["final_cache_length"]) != expected_final:
                raise PythiaWorkloadMapError(
                    f"scored final cache length {result['final_cache_length']} != {expected_final}"
                )
            raw_rows.append(
                {
                    "workload_id": wid,
                    "batch_size": batch,
                    "cell_id": cid,
                    "representation": cell["representation"],
                    "condition_id": cell["condition_id"],
                    "mode": cell["mode"],
                    "method": spec["method"],
                    "rank": spec["rank"],
                    "alpha": spec["alpha"],
                    "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
                    "block_index": int(entry["block_index"]),
                    "prompt_id": pid,
                    "prompt_ids": ";".join(str(v) for v in pmeta["prompt_ids"]),
                    "prompt_article_ids": ";".join(str(v) for v in pmeta["article_ids"]),
                    "prompt_kind": pmeta["prompt_kind"],
                    "cell_order_in_prompt": int(entry["cell_order_in_prompt"]),
                    "request_order_in_block": int(entry["request_order_in_block"]),
                    "prompt_tokens": prompt_length,
                    "generated_tokens": generated,
                    "decode_steps": decode_steps,
                    "sequences_per_request": batch,
                    "output_tokens_total": batch * generated,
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
                            "first_token_fraction_of_wall",
                            "decode_fraction_of_wall",
                            "event_clock",
                        )
                    },
                    "replay_used_real_cuda_graph": bool(
                        cell["mode"] == "replay"
                        and cell["handle"] is not None
                        and bool(cell["handle"].get("is_real_cuda_graph"))
                    ),
                    "timing_domain": f"warm_full_greedy_request_b{batch}_p{prompt_length}_g{generated}",
                }
            )
        _persist_progress(f"after_block_{int(block['block_index'])}")
        if job_started_perf is not None:
            elapsed_total = time.perf_counter() - job_started_perf
            if elapsed_total > float(config.max_total_seconds) - float(config.safety_margin_seconds):
                runtime_truncated = True
                break
    scoring_seconds = time.perf_counter() - scoring_started
    expected_rows = len(cells_specs) * len(prompt_set_metadata) * int(config.target_blocks)
    if runtime_truncated:
        validation_checks.append(
            {
                "variant": "all",
                "check": "workload_completed_before_runtime_margin",
                "passed": False,
                "value": float(len(raw_rows)),
                "tolerance": float(expected_rows),
                "note": "runtime safety margin reached mid-workload; partial rows preserved and not analyzed as clean",
            }
        )
        h4.write_raw_csv(run_path / "raw_scored_requests.csv", SCORED_FIELDS, raw_rows)
        h4.write_raw_csv(run_path / "raw_warmup_requests.csv", WARMUP_FIELDS, warmup_rows)
        h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
        metadata = {
            "created_utc": _now_utc(),
            "status": "runtime_truncated",
            "workload_id": wid,
            "workload_spec": dict(workload_spec),
            "counts": {
                "scored_rows": len(raw_rows),
                "expected_scored_rows": expected_rows,
                "warmup_rows": len(warmup_rows),
            },
            "timings": {
                "correctness_preflight_seconds": preflight_seconds,
                "warmup_seconds": warmup_seconds,
                "scoring_seconds": scoring_seconds,
                "workload_total_seconds": time.perf_counter() - workload_started,
            },
            "notes": [
                "Runtime safety margin reached mid-workload; partial rows were persisted and not analyzed as clean."
            ],
        }
        h4.write_json_overwrite(run_path / "metadata.json", metadata)
        return {
            "status": "runtime_truncated",
            "workload_id": wid,
            "run_dir": str(run_path),
            "metadata": metadata,
            "workload_total_seconds": time.perf_counter() - workload_started,
        }
    validation_checks.append(
        {
            "variant": "all",
            "check": "four_cell_workload_matrix_complete_and_paired",
            "passed": len(raw_rows) == expected_rows,
            "value": float(len(raw_rows)),
            "tolerance": float(expected_rows),
            "note": f"workload={wid}; batch={batch}; prompt={prompt_length}; generated={generated}; cells={len(cells_specs)} prompt_sets={len(prompt_set_metadata)} blocks={config.target_blocks}; randomized paired blocks",
        }
    )
    if len(raw_rows) != expected_rows:
        raise PythiaWorkloadMapError(f"scoring matrix incomplete {len(raw_rows)} != {expected_rows}")
    replay_rows = [r for r in raw_rows if r["mode"] == "replay"]
    replay_graphs_ok = bool(replay_rows) and all(
        bool(r["replay_used_real_cuda_graph"]) for r in replay_rows
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "scored_replay_used_genuine_captured_graphs",
            "passed": replay_graphs_ok,
            "value": float(len(replay_rows)),
            "tolerance": None,
            "note": "all replay cells in this workload used captured real CUDA graph handles; no fallback",
        }
    )
    h4.write_raw_csv(run_path / "raw_scored_requests.csv", SCORED_FIELDS, raw_rows)
    h4.write_raw_csv(run_path / "raw_warmup_requests.csv", WARMUP_FIELDS, warmup_rows)
    h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)

    clean_analysis = analyze_workload_rows(
        raw_rows,
        config=config,
        workload_spec=workload_spec,
        resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    clean_summary_rows: list[dict[str, Any]] = []
    for metric_name, metric_block in clean_analysis["metrics"].items():
        for cid, stats in metric_block["absolute"].items():
            clean_summary_rows.append(
                {
                    "workload_id": wid,
                    "metric": metric_name,
                    "record_type": "cell",
                    "cell_id": cid,
                    "mean_seconds": stats["mean_seconds"],
                    "median_seconds": stats["median_seconds"],
                    "mean_ci95_low": stats.get("mean_ci95_low"),
                    "mean_ci95_high": stats.get("mean_ci95_high"),
                    "median_output_tokens_per_second_wall": stats.get(
                        "median_output_tokens_per_second_wall"
                    ),
                    "observations": stats["observations"],
                }
            )
        for name, stats in metric_block["derived"].items():
            clean_summary_rows.append(
                {
                    "workload_id": wid,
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
            "workload_id",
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
    capture_amortization = _capture_amortization_workload(
        analysis=clean_analysis,
        main_capture_metadata=main_capture_metadata,
        workload_spec=workload_spec,
    )
    clean_results_saved_utc = _now_utc()
    h4.write_json_overwrite(
        run_path / "clean_analysis.json",
        {
            "created_utc": clean_results_saved_utc,
            "status": "clean_results_saved_before_optional_launch_check",
            "workload_id": wid,
            "workload_spec": dict(workload_spec),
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
            "workload_id": wid,
            "clean_results_saved_before_optional_diagnostics": True,
            "optional_launch_check_attempted": False,
            "raw_scored_rows": len(raw_rows),
            "expected_rows": expected_rows,
            "warmup_rows": len(warmup_rows),
            "files": [
                "raw_scored_requests.csv",
                "raw_warmup_requests.csv",
                "scoring_plan.json",
                "clean_analysis.json",
                "clean_summary.csv",
                "correctness_preflight.json",
                "validation_checks.csv",
            ],
        },
    )

    launch_check_started = time.perf_counter()
    try:
        launch_check = lightweight_launch_check_workload(
            cells=cells,
            prompt_tokens_by_id=prompt_tensors,
            workload_spec=workload_spec,
            config=config,
            device=device,
            run_path=run_path,
            torch=torch,
            profiler_factory=profiler_factory,
        )
    except Exception as exc:
        launch_check = {
            "workload_id": wid,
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
    validation_failures = [row for row in validation_checks if not row["passed"]]
    h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
    if validation_failures:
        raise PythiaWorkloadMapError(
            f"workload {wid} validation checks failed: {validation_failures[:3]}"
        )
    max_memory_allocated = max_memory_reserved = None
    device_free = device_total = None
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        max_memory_allocated = int(torch.cuda.max_memory_allocated())
        try:
            max_memory_reserved = int(torch.cuda.max_memory_reserved())
        except Exception:
            max_memory_reserved = int(torch.cuda.memory_reserved())
        try:
            device_free, device_total = torch.cuda.mem_get_info()
        except Exception:
            device_free = device_total = None
    launch_checks = launch_check.get("checks", []) or []
    launch_valid = bool(
        len(launch_checks) == len(REPRESENTATIONS)
        and all(
            c.get("status") == "completed"
            and int(c.get("graph_launch_event_count") or 0) > 0
            for c in launch_checks
        )
    )
    workload_total_seconds = time.perf_counter() - workload_started
    metadata = {
        "created_utc": _now_utc(),
        "status": "completed",
        "workload_id": wid,
        "scope": (
            f"M3A.3b workload {wid}: batch={batch}, prompt_tokens={prompt_length}, "
            f"generated_tokens={generated}; dense BF16 vs AA1024 all-16; eager vs explicit CUDA Graph replay"
        ),
        "workload_spec": {**dict(workload_spec), "prompt_sets": [prompt_set_metadata[p] for p in sorted(prompt_set_metadata)]},
        "prediction": PREDICTION,
        "clean_results_saved_before_optional_diagnostics": True,
        "clean_results_saved_before_profiling": True,
        "clean_results_saved_utc": clean_results_saved_utc,
        "launch_check_status": launch_check.get("status"),
        "config": config.as_dict(),
        "precision": {
            **precision,
            "model_dtype": "torch.bfloat16",
            "factor_construction_dtype": "float32",
            "cached_factor_dtype": "torch.bfloat16",
            "vocabulary_projection": "last_token_only_using_pretrained_head",
        },
        "storage_audit_pending_common_job_metadata": True,
        "graph_capture": {
            "main_scored_graphs": main_capture_metadata,
            "temporary_diagnostic_probe_graphs": diagnostic_capture_metadata,
            "scored_graph_count": len(main_capture_metadata),
            "diagnostic_probe_graphs_deleted_before_scoring": True,
            "capture_amortization": capture_amortization,
            "available_memory_note": "joint residency of two models plus current-workload graphs; not single-model deployment memory",
        },
        "memory": {
            "peak_allocated_bytes": max_memory_allocated,
            "peak_reserved_bytes": max_memory_reserved,
            "device_memory_free_bytes_at_end": device_free,
            "device_memory_total_bytes": device_total,
            "note": "peak joint memory for feasibility only; not deployment memory",
        },
        "correctness_preflight": {
            "status": preflight_status,
            "row_count": len(preflight_rows),
            "failures": failures,
            "path": "correctness_preflight.json",
            "probe_labels": list(probes["labels"]),
            "probe_decode_steps": {str(k): v for k, v in probes["steps"].items()},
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
            "prompt_sets": len(prompt_set_metadata),
            "cells": len(cells_specs),
            "scoring_seconds": scoring_seconds,
            "warmup_seconds": warmup_seconds,
            "no_profiler_or_hooks_during_scoring": True,
            "scoring_plan_seed": scoring_seed,
        },
        "lightweight_launch_check": {
            "status": launch_check.get("status"),
            "valid_all_representations": launch_valid,
            "path": "lightweight_launch_check.json",
            "seconds": launch_check_seconds,
            "clean_results_not_affected": True,
        },
        "timings": {
            "correctness_preflight_seconds": preflight_seconds,
            "warmup_seconds": warmup_seconds,
            "scoring_seconds": scoring_seconds,
            "launch_check_seconds": launch_check_seconds,
            "workload_total_seconds": workload_total_seconds,
        },
        "counts": {
            "layers": len(layer_indices),
            "cells": len(cells_specs),
            "prompt_sets": len(prompt_set_metadata),
            "blocks": int(config.target_blocks),
            "warmup_rows": len(warmup_rows),
            "scored_rows": len(raw_rows),
            "preflight_rows": len(preflight_rows),
            "validation_checks": len(validation_checks),
            "scored_graph_count": len(main_capture_metadata),
        },
        "resources_released_before_next_workload": True,
        "checks_summary": {
            "validation_checks_total": len(validation_checks),
            "validation_checks_passed": len(validation_checks) - len(validation_failures),
            "correctness_preflight_status": preflight_status,
            "clean_timing_complete": len(raw_rows) == expected_rows,
            "all_passed": True,
            "launch_check_status": launch_check.get("status"),
            "launch_check_valid_all_representations": launch_valid,
        },
        "notes": [
            f"Workload {wid}: batch={batch}, prompt={prompt_length}, generated={generated}, decode_steps={decode_steps}.",
            "Each condition generates its own continuation; fresh prefill every request; no forced histories or reusable precomputed prompt KV during scoring.",
            "Scored replay uses real torch.cuda.CUDAGraph handles; no compilation, fallback or cache-policy change.",
            "Timed request includes input copy, fresh prefill, post-prefill staging, all cached decode steps and per-request graph launch.",
            "No raw tokens, text, logits, KV, weights or credentials are saved; historical M2 quality context only.",
        ],
    }
    h4.write_json_overwrite(run_path / "metadata.json", metadata)
    # Explicitly drop graph handles and live buffers before returning so obsolete
    # graphs are released before the next workload starts.
    for c in list(cells.values()):
        handle = c.get("handle")
        if isinstance(handle, dict):
            handle.pop("graph", None)
            initial_kv = handle.get("initial_kv")
            if isinstance(initial_kv, list):
                initial_kv.clear()
            final_kv = handle.get("final_kv")
            if isinstance(final_kv, list):
                final_kv.clear()
            handle.clear()
        c["handle"] = None
        buffers = c.get("buffers")
        if isinstance(buffers, dict):
            buffers.clear()
    cells.clear()
    main_cell = None
    eager_cell = None
    main_info = None
    probe_handle_info = None
    probe_handle = None
    cell = None
    result = None
    main_result = None
    eager_result = None
    probe_result = None
    staged_result = None
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return {
        "status": "completed",
        "diagnostic_status": preflight_status,
        "workload_id": wid,
        "run_dir": str(run_path),
        "metadata": metadata,
        "workload_total_seconds": workload_total_seconds,
        "graphs_and_buffers_released_before_return": True,
    }


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


# ---------------------------------------------------------------------------
# Real-model workload-map runner
# ---------------------------------------------------------------------------


def run_real_pythia_workload_map(
    config: WorkloadMapConfig,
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
        raise PythiaWorkloadMapError("CUDA device requested but unavailable")
    if str(device).startswith("cuda") and not torch.cuda.is_bf16_supported():
        raise PythiaWorkloadMapError("native BF16 support required")
    job_started = time.perf_counter()
    setup_started = time.perf_counter()
    proj_config = fm.projection_config_for_data(config.base)
    revisions = pp.resolve_revisions(proj_config, api=api)
    if (
        config.base.model_revision is not None
        and revisions["model"]["resolved_revision"] != config.base.model_revision
    ):
        raise PythiaWorkloadMapError("model revision mismatch")
    if (
        config.base.tokenizer_revision is not None
        and revisions["tokenizer"]["resolved_revision"] != config.base.tokenizer_revision
    ):
        raise PythiaWorkloadMapError("tokenizer revision mismatch")
    if (
        config.base.dataset_revision is not None
        and revisions["dataset"]["resolved_revision"] != config.base.dataset_revision
    ):
        raise PythiaWorkloadMapError("dataset revision mismatch")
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
        raise PythiaWorkloadMapError("train batch rows mismatch")
    validation_articles = validation_selected["articles"]
    prompt_selection = select_workload_prompts(
        config, validation_articles, reference_evidence=reference_evidence
    )
    prompts_metadata = prompt_selection["prompts_metadata"]
    prompt_reference_check = prompt_selection["prompt_reference_check"]
    if prompt_reference_check.get("passed") is False:
        raise PythiaWorkloadMapError("original prompt reference drift detected")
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
            raise PythiaWorkloadMapError("FP32 rotary buffer sets differ across representations")
    model_seconds = time.perf_counter() - model_started
    if original_fp32_buffer_names is None:
        original_fp32_buffer_names = []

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
    dense_fixed_logits_by_rep: dict[str, Any] = {"dense": None}
    logits = fm.call_lm_forward(
        models_by_rep["aa1024"]["model"], fixed_input_ids, fixed_attention_mask
    )
    if not bool(torch.isfinite(logits.float()).all().item()):
        raise PythiaWorkloadMapError("aa1024 dense fixed logits non-finite")
    dense_fixed_logits_by_rep["aa1024"] = logits
    slice_seconds = time.perf_counter() - slice_started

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
            raise PythiaWorkloadMapError(f"layer {layer_index} moment rows mismatch")
    if any(
        pp.module_forward_pre_hook_count(m) != 0 or len(getattr(m, "_forward_hooks", {})) != 0
        for m in dense_modules
    ):
        raise PythiaWorkloadMapError("hooks left after train capture")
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
        raise PythiaWorkloadMapError(f"factor checks failed: {factor_failures[:2]}")
    rank = int(config.base.ranks[0])
    aa1024_factors_all = factor_build["factor_bank"][("activation_aware_svd", rank)]
    factor_rows = factor_build["factor_rows"]
    moment_rows = factor_build["moment_rows"]
    factor_timings = factor_build["timings"]
    del factor_build["factor_bank"]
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
        rank=rank,
        condition_id=aa1024_m["condition_id"],
        require_bfloat16=True,
    )
    if not (
        aa1024_install["replaced_count"] == len(layer_indices)
        and aa1024_install["all_replacements_bfloat16"]
    ):
        raise PythiaWorkloadMapError("AA installation verification failed")
    with torch.no_grad():
        logits = fm.call_lm_forward(
            models_by_rep["aa1024"]["model"], fixed_input_ids, fixed_attention_mask
        )
    if not bool(torch.isfinite(logits.float()).all().item()):
        raise PythiaWorkloadMapError("aa1024 fixed-slice forward non-finite")
    del logits, aa1024_factors_all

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
        "prompt_reference_check": prompt_reference_check,
        "pad_token_id": int(train_prepared["pad_token_id"]),
        "pad_token_source": train_prepared["pad_token_source"],
    }
    setup_timings = {
        "revision_resolution_seconds": revision_seconds,
        "tokenizer_load_seconds": tokenizer_seconds,
        "dataset_load_tokenize_plan_prompts_seconds": data_seconds,
        "model_load_two_instances_seconds": model_seconds,
        "setup_before_pipeline_seconds": time.perf_counter() - setup_started,
        "tokenizer_class": type(tokenizer).__name__,
        "software": software,
        "fixed_slice_head_check_seconds": slice_seconds,
        "dense_slice_check": dense_slice_check,
        "train_capture_seconds": train_capture_seconds,
        "factor_construction_seconds": factor_seconds,
    }
    if run_dir is None:
        run_dir = create_run_directory(Path(run_root), "pythia_cuda_graph_workload_map")
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

    validation_checks: list[dict[str, Any]] = []
    h4.write_json_overwrite(
        run_dir / "prediction.json",
        {"recorded_utc": _now_utc(), "recorded_before_timing": True, **PREDICTION},
    )
    h4.write_json_overwrite(
        run_dir / "prompts.json",
        {
            "created_utc": _now_utc(),
            **prompts_metadata,
            "prompt_reference_check": prompt_reference_check,
        },
    )
    passed_ref = prompt_reference_check.get("passed")
    validation_checks.append(
        {
            "variant": "all",
            "check": "original_m2_6_prompt_reference_identity",
            "passed": bool(passed_ref is True or passed_ref is None),
            "value": 0.0 if passed_ref is True else -1.0 if passed_ref is None else 1.0,
            "tolerance": 0.0,
            "note": (
                f"status={prompt_reference_check.get('status')}; drift_reasons={prompt_reference_check.get('drift_reasons')}; "
                f"short prompt rows {prompt_reference_check.get('prompt_rows_actual', 'n/a')}/{prompt_reference_check.get('prompt_rows_expected', 'n/a')}; "
                f"history hashes {prompt_reference_check.get('history_hashes_matched', 'n/a')}/{prompt_reference_check.get('history_hashes_expected', 'n/a')}"
            ),
        }
    )
    if passed_ref is False:
        raise PythiaWorkloadMapError("prompt reference drift detected")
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
    validation_checks.append(
        {
            "variant": "all",
            "check": "preexisting_factor_checks_per_rank_method",
            "passed": True,
            "value": float(len(factor_check_rows)),
            "tolerance": 0.0,
            "note": f"truncated/activation identity and weighted-optimality checks passed for rank {rank} and configured methods",
        }
    )
    h4.write_raw_csv(
        run_dir / "factor_checks.csv",
        list(factor_check_rows[0].keys()) if factor_check_rows else ["layer_index"],
        factor_check_rows,
    )
    h4.write_raw_csv(
        run_dir / "factor_summary.csv",
        list(factor_rows[0].keys()) if factor_rows else ["layer_index"],
        factor_rows,
    )
    h4.write_raw_csv(
        run_dir / "moment_stats.csv",
        list(moment_rows[0].keys()) if moment_rows else ["layer_index"],
        moment_rows,
    )
    h4.write_raw_csv(
        run_dir / "factor_timings.csv",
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
            raise PythiaWorkloadMapError(f"eager attention not achieved for {rep}")
    validation_checks.append(
        {
            "variant": "all",
            "check": "eager_attention_all_representations",
            "passed": True,
            "value": 2.0,
            "tolerance": 2.0,
            "note": "dense and aa1024 eager",
        }
    )
    storage_audit: dict[str, Any] = {}
    for rep in REPRESENTATIONS:
        m = models_by_rep[rep]
        spec = next(s for s in cell_specs(config) if s["representation"] == rep and s["mode"] == "eager")
        audit = cr.verify_representation_storage(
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
            raise PythiaWorkloadMapError(f"{rep} storage bytes mismatch")

    workloads_root = run_dir / "workloads"
    workloads_root.mkdir(parents=True, exist_ok=True)
    workloads_metadata: dict[str, Any] = {}
    validity_failure = False
    runtime_truncated = False
    scope_reduction_applied = False
    process_order = [wid for wid in PROCESS_PRIORITY_ORDER if wid in set(config.workload_ids)]
    for wid in process_order:
        spec = workload_spec_by_id(wid)
        workload_dir = workloads_root / wid
        elapsed_now = time.perf_counter() - job_started
        available_limit = float(config.max_total_seconds) - float(config.safety_margin_seconds)
        conservative = CONSERVATIVE_WORKLOAD_SECONDS[wid]
        if elapsed_now + conservative > available_limit:
            scope_reduction_applied = True
            skip_payload = {
                "workload_id": wid,
                "status": "skipped_resource_budget",
                "reason": "scope reduced before scoring on resource grounds",
                "elapsed_seconds_before_workload": elapsed_now,
                "conservative_estimated_seconds": conservative,
                "effective_limit_seconds": available_limit,
                "workload_spec": spec,
            }
            workload_dir.mkdir(parents=True, exist_ok=True)
            h4.write_json_overwrite(workload_dir / "workload_diagnostics.json", skip_payload)
            workloads_metadata[wid] = skip_payload
            h4.write_json_overwrite(
                run_dir / "run_progress.json",
                {
                    "updated_utc": _now_utc(),
                    "completed_workloads": [k for k, v in workloads_metadata.items() if v.get("status") == "completed"],
                    "skipped_or_failed": {k: v.get("status") for k, v in workloads_metadata.items() if v.get("status") != "completed"},
                    "elapsed_seconds": time.perf_counter() - job_started,
                },
            )
            continue
        print(f"M3A.3b workload {wid}: starting shape batch={spec['batch_size']} prompt={spec['prompt_length']} generated={spec['generated_tokens']}")
        try:
            result = run_workload_pipeline(
                config=config,
                workload_spec=spec,
                models_by_rep=models_by_rep,
                prompts_metadata=prompts_metadata,
                short_prompts_tokens=prompt_selection["short_prompts_tokens"],
                long_prompts_tokens=prompt_selection["long_prompts_tokens"],
                output_dir=workload_dir,
                device=device,
                graph_backend=graph_backend,
                native_cache_factory=native_cache_factory,
                profiler_factory=profiler_factory,
                job_started_perf=job_started,
            )
        except UnsupportedWorkloadError as exc:
            spec_dir = workload_dir
            spec_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "workload_id": wid,
                "status": "unsupported_shape",
                "error": str(exc),
                "workload_spec": spec,
            }
            h4.write_json_overwrite(spec_dir / "workload_diagnostics.json", payload)
            workloads_metadata[wid] = payload
            continue
        except Exception as exc:
            oom = False
            try:
                oom = isinstance(exc, torch.cuda.OutOfMemoryError)
            except Exception:
                oom = False
            if oom:
                payload = {
                    "workload_id": wid,
                    "status": "unsupported_resource_out_of_memory",
                    "error": f"{type(exc).__name__}: {exc}",
                    "workload_spec": spec,
                }
                workload_dir.mkdir(parents=True, exist_ok=True)
                h4.write_json_overwrite(workload_dir / "workload_diagnostics.json", payload)
                workloads_metadata[wid] = payload
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
                continue
            raise
        status = str(result.get("status"))
        workloads_metadata[wid] = {
            "status": status,
            "workload_id": wid,
            "workload_spec": spec,
            "run_dir": str(workload_dir),
            "workload_total_seconds": result.get("workload_total_seconds"),
            "diagnostic_status": result.get("diagnostic_status"),
            "metadata_path": str(workload_dir / "metadata.json"),
            "metadata": result.get("metadata"),
        }
        h4.write_json_overwrite(
            run_dir / "run_progress.json",
            {
                "updated_utc": _now_utc(),
                "current_workload": wid,
                "last_status": status,
                "completed_workloads": [k for k, v in workloads_metadata.items() if v.get("status") == "completed"],
                "skipped_or_failed": {k: v.get("status") for k, v in workloads_metadata.items() if v.get("status") != "completed"},
                "elapsed_seconds": time.perf_counter() - job_started,
            },
        )
        if status == "validation_failed":
            validity_failure = True
            break
        if status == "runtime_truncated":
            runtime_truncated = True
            break
        if status != "completed":
            raise PythiaWorkloadMapError(f"unexpected workload status {status!r} for {wid}")

    # Restore AA1024 and run final integrity checks.
    m = models_by_rep["aa1024"]
    restore_info = sv.restore_subset_variant(m["model"], m["target_infos"], aa1024_install)
    restored_ok = False
    restored_payload: dict[str, Any] = {}
    if bool(restore_info.get("all_originals_restored")) and not any(
        fm.is_factored_linear(mm) for mm in m["model"].modules()
    ):
        restored_payload = fm.verify_restored_dense_logits(
            m["model"],
            dense_fixed_logits_by_rep["aa1024"],
            fixed_input_ids,
            fixed_attention_mask,
        )
        restored_ok = bool(restored_payload.get("passed"))
    validation_checks.append(
        {
            "variant": "aa1024",
            "check": "restored_to_dense_fixed_slice",
            "passed": restored_ok,
            "value": float(restored_payload.get("relative_frobenius_error", float("nan"))),
            "tolerance": restored_payload.get("relative_tolerance"),
            "note": f"max_abs={restored_payload.get('max_abs_error')}; no factored modules remain",
        }
    )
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
    hooks_final = False
    for rep in REPRESENTATIONS:
        mm = models_by_rep[rep]
        for info in mm["target_infos"]:
            module = mm["model"].get_submodule(str(info["module_name"]))
            if (
                pp.module_forward_pre_hook_count(module) != 0
                or len(getattr(module, "_forward_hooks", {})) != 0
            ):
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
    h4.write_raw_csv(run_dir / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
    completed_ids = [
        wid for wid in config.workload_ids if workloads_metadata.get(wid, {}).get("status") == "completed"
    ]
    if validation_failures or validity_failure:
        final_status = "validation_failed"
    elif len(completed_ids) == len(config.workload_ids):
        final_status = "completed"
    elif completed_ids:
        final_status = "completed_partial"
    else:
        final_status = "failed"
    pipeline_total_seconds = time.perf_counter() - job_started
    completed_metadata = [
        workloads_metadata[wid] for wid in completed_ids if workloads_metadata[wid].get("metadata")
    ]

    def _sum_count(key: str) -> int:
        return int(
            sum(
                int((entry.get("metadata") or {}).get("counts", {}).get(key, 0))
                for entry in completed_metadata
            )
        )

    peak_allocated = None
    peak_reserved = None
    per_workload_memory: dict[str, Any] = {}
    for wid in WORKLOAD_IDS:
        entry = workloads_metadata.get(wid) or {}
        mem = ((entry.get("metadata") or {}).get("memory") or {})
        if mem:
            per_workload_memory[wid] = mem
            if mem.get("peak_allocated_bytes") is not None:
                peak_allocated = max(
                    int(peak_allocated or 0), int(mem["peak_allocated_bytes"])
                )
            if mem.get("peak_reserved_bytes") is not None:
                peak_reserved = max(
                    int(peak_reserved or 0), int(mem["peak_reserved_bytes"])
                )
    device_name = device_capability = device_total = None
    if str(device).startswith("cuda"):
        try:
            device_name = torch.cuda.get_device_name(0)
            device_capability = ".".join(str(v) for v in torch.cuda.get_device_capability(0))
            device_total = int(torch.cuda.get_device_properties(0).total_memory)
        except Exception:
            pass
    compact_workload_summaries: dict[str, Any] = {}
    for wid in WORKLOAD_IDS:
        if wid not in workloads_metadata:
            continue
        entry = workloads_metadata[wid]
        wm = entry.get("metadata") or {}
        compact_workload_summaries[wid] = {
            "status": entry.get("status"),
            "workload_id": wid,
            "workload_spec": workload_spec_by_id(wid),
            "error": entry.get("error"),
            "reason": entry.get("reason"),
            "timings": wm.get("timings"),
            "counts": wm.get("counts"),
            "checks_summary": wm.get("checks_summary"),
            "capture_amortization": (wm.get("graph_capture") or {}).get("capture_amortization"),
            "memory": wm.get("memory"),
            "launch_check_status": wm.get("launch_check_status"),
            "lightweight_launch_check": wm.get("lightweight_launch_check"),
            "clean_timing": wm.get("clean_timing"),
            "preflight_status": (wm.get("correctness_preflight") or {}).get("status"),
            "paths": {
                "metadata": f"workloads/{wid}/metadata.json",
                "clean_analysis": f"workloads/{wid}/clean_analysis.json",
                "correctness_preflight": f"workloads/{wid}/correctness_preflight.json",
                "raw_scored_requests": f"workloads/{wid}/raw_scored_requests.csv",
            },
        }
    metadata = {
        "created_utc": _now_utc(),
        "status": final_status,
        "scope": (
            "M3A.3b batch-1/8 workload map for dense BF16 vs AA1024 all-16 under eager "
            "vs explicit CUDA Graph decode replay; workloads A-E varying output length, prompt length and batch; "
            "mechanism study only; no quality evaluation, tuning or serving"
        ),
        "prediction": PREDICTION,
        "config": config.as_dict(),
        "workloads_configured": list(config.workload_ids),
        "process_priority_order": [wid for wid in PROCESS_PRIORITY_ORDER if wid in set(config.workload_ids)],
        "completed_workloads": completed_ids,
        "missing_workloads": [wid for wid in config.workload_ids if wid not in completed_ids],
        "scope_reduction": {
            "applied": bool(scope_reduction_applied or runtime_truncated),
            "decided_before_scoring_on_resource_grounds": True,
            "reason": "resource safety margin / conservative priority guard" if scope_reduction_applied or runtime_truncated else None,
            "priority_order": [wid for wid in PROCESS_PRIORITY_ORDER if wid in set(config.workload_ids)],
            "runtime_truncated_mid_workload": bool(runtime_truncated),
            "validity_failure": bool(validity_failure),
        },
        "prompts": prompts_metadata,
        "prompt_reference_check": prompt_reference_check,
        "revisions": revisions,
        "software": software,
        "device": str(device),
        "precision": {
            **pp._configure_precision(torch, config.base.cpu_threads, device),
            "model_dtype": "torch.bfloat16",
            "factor_construction_dtype": "float32",
            "cached_factor_dtype": "torch.bfloat16",
            "vocabulary_projection": "last_token_only_using_pretrained_head",
            "original_fp32_rotary_buffers": list(original_fp32_buffer_names),
        },
        "model_infos": {rep: dict(models_by_rep[rep].get("model_info") or {}) for rep in REPRESENTATIONS},
        "data": data_metadata,
        "storage_audit": storage_audit,
        "factor_construction": {
            "ranks": [int(r) for r in config.base.ranks],
            "alphas": [float(config.base.alpha)],
            "methods_built_for_checks": list(config.base.methods),
            "instantiated_method": "activation_aware_svd",
            "factor_checks_total": len(factor_check_rows),
            "factor_checks_passed": len(factor_check_rows) - len(factor_failures),
            "aa1024_installed_bytes": storage_audit["aa1024"]["measured_factor_bf16_bytes"],
            "one_time_factor_construction_seconds": float(
                sum(float(r.get("layer_total_seconds", 0.0)) for r in factor_timings)
            ),
        },
        "workloads": compact_workload_summaries,
        "resources": {
            "device_name": device_name,
            "device_capability": device_capability,
            "device_memory_total_bytes": device_total,
            "peak_joint_gpu_memory_allocated_bytes_for_feasibility_only": peak_allocated,
            "peak_joint_gpu_reserved_bytes_for_feasibility_only": peak_reserved,
            "per_workload_memory": per_workload_memory,
            "note": "joint residency of dense and AA1024 models plus current-workload graphs; not single-model deployment memory",
        },
        "counts": {
            "workloads_configured": len(config.workload_ids),
            "workloads_completed": len(completed_ids),
            "layers": len(layer_indices),
            "cells_per_workload": len(CELL_IDS),
            "prompts": int(config.matched_prompt_count),
            "blocks_per_workload": int(config.target_blocks),
            "factor_checks": len(factor_check_rows),
            "scored_rows_completed": _sum_count("scored_rows"),
            "warmup_rows_completed": _sum_count("warmup_rows"),
            "preflight_rows_completed": _sum_count("preflight_rows"),
            "validation_checks_common": len(validation_checks),
        },
        "checks_summary": {
            "common_validation_checks_total": len(validation_checks),
            "common_validation_checks_passed": len(validation_checks) - len(validation_failures),
            "factor_checks_total": len(factor_check_rows),
            "factor_checks_passed": len(factor_check_rows) - len(factor_failures),
            "completed_workloads_all_core_checks_passed": all(
                bool(((entry.get("metadata") or {}).get("checks_summary") or {}).get("all_passed"))
                for entry in completed_metadata
            ),
            "all_completed_clean": bool(not validation_failures and not validity_failure and completed_ids),
            "missing_workloads": [wid for wid in config.workload_ids if wid not in completed_ids],
        },
        "timings": {
            "setup": setup_timings,
            "pipeline_total_seconds": pipeline_total_seconds,
            "workload_total_seconds": {
                wid: (workloads_metadata[wid].get("workload_total_seconds"))
                for wid in workloads_metadata
                if workloads_metadata[wid].get("status") == "completed"
            },
            "factor_construction_seconds": float(
                sum(float(r.get("layer_total_seconds", 0.0)) for r in factor_timings)
            ),
        },
        "notes": [
            "Workloads processed sequentially one at a time; graphs and buffers released between workloads; model weights and train-only factors reused.",
            "Fresh prefill and genuine token feedback per request; no forced histories or reusable precomputed prompt KV during scoring.",
            "Scored replay uses real torch.cuda.CUDAGraph handles; no compilation, fallback or cache-policy change.",
            "No raw prompts, text, tokens, logits, KV, weights or credentials are saved; historical M2 quality context only.",
            "Peak joint GPU memory is for feasibility only and is not deployment memory.",
        ],
    }
    h4.write_json_overwrite(run_dir / "metadata.json", metadata)
    function_duration = time.perf_counter() - job_started
    return {
        "status": final_status,
        "diagnostic_status": "passed" if not validation_failures and not validity_failure else "failed",
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "metadata": metadata,
        "function_duration_seconds": function_duration,
        "revisions": revisions,
        "software": software,
    }


# ---------------------------------------------------------------------------
# Local analysis / verification
# ---------------------------------------------------------------------------


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _reconstruct_config(metadata: Mapping[str, Any]) -> WorkloadMapConfig:
    config_payload = dict(metadata.get("config", {}))
    base_payload = dict(config_payload.get("base", {}))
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
    overrides = {
        k: v for k, v in config_payload.items() if k != "base" and k in WorkloadMapConfig.__dataclass_fields__
    }
    if "workload_ids" in overrides:
        overrides["workload_ids"] = tuple(overrides["workload_ids"])
    return WorkloadMapConfig(base=fm.FullModelConfig(**base_configured), **overrides)


def _typed_workload_rows(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    workload_spec: Mapping[str, Any],
) -> list[dict[str, Any]]:
    int_fields = {
        "batch_size",
        "block_index",
        "prompt_id",
        "cell_order_in_prompt",
        "request_order_in_block",
        "prompt_tokens",
        "generated_tokens",
        "decode_steps",
        "sequences_per_request",
        "output_tokens_total",
        "final_cache_length",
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
        "first_token_fraction_of_wall",
        "decode_fraction_of_wall",
    }
    typed_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        typed: dict[str, Any] = dict(row)
        for field in int_fields:
            if field in typed:
                typed[field] = int(float(typed[field]))
        for field in float_fields:
            if field in typed:
                typed[field] = float(typed[field])
        if "replay_used_real_cuda_graph" in typed:
            typed["replay_used_real_cuda_graph"] = (
                str(typed["replay_used_real_cuda_graph"]).lower() == "true"
            )
        elif "mode_is_real_cuda_graph" in typed:
            typed["replay_used_real_cuda_graph"] = (
                str(typed["mode_is_real_cuda_graph"]).lower() == "true"
            )
        typed_rows.append(typed)
    return typed_rows


def _job_cost_from_metadata(
    metadata: Mapping[str, Any], run_path: Path
) -> dict[str, Any]:
    duration = None
    source = None
    summary_path = run_path / "summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("function_duration_seconds") is not None:
                duration = float(summary["function_duration_seconds"])
                source = "local summary.json function_duration_seconds"
        except Exception:
            pass
    if duration is None:
        timings = metadata.get("timings", {}) or {}
        setup = (timings.get("setup") or {}).get("setup_before_pipeline_seconds", 0.0)
        pipeline = timings.get("pipeline_total_seconds", 0.0)
        if setup or pipeline:
            duration = float(setup) + float(pipeline)
            source = "metadata setup_before_pipeline_seconds + pipeline_total_seconds"
    if duration is None:
        return {"available": False}
    return {
        "available": True,
        "duration_seconds": duration,
        "duration_source": source,
        "gpu_cost_usd": round(duration / 3600.0 * A10_GPU_USD_PER_HOUR, 8),
        "cpu_cost_usd": round(
            duration / 3600.0 * REMOTE_CPU_CORES * CPU_USD_PER_CORE_HOUR, 8
        ),
        "memory_cost_usd": round(
            duration / 3600.0 * REMOTE_MEMORY_GIB * MEMORY_USD_PER_GIB_HOUR, 8
        ),
        "total_direct_cost_estimate_usd": round(
            duration / 3600.0 * COMBINED_USD_PER_HOUR, 8
        ),
        "note": "estimate before credits at stated rates; excludes image build overhead, not a bill",
    }


def analyze_workload_map_run(
    run_dir: Path | str,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    write_files: bool = True,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    required_root = [
        "metadata.json",
        "prediction.json",
        "prompts.json",
        "validation_checks.csv",
        "factor_checks.csv",
    ]
    missing_root = [name for name in required_root if not (run_path / name).is_file()]
    if missing_root:
        raise PythiaWorkloadMapError(f"extracted run missing root files: {missing_root}")
    metadata = json.loads((run_path / "metadata.json").read_text(encoding="utf-8"))
    status = str(metadata.get("status"))
    if status not in ("completed", "completed_partial"):
        raise PythiaWorkloadMapError(f"run status not analyzable: {status}")
    prediction = json.loads((run_path / "prediction.json").read_text(encoding="utf-8"))
    if not bool(prediction.get("recorded_before_timing")):
        raise PythiaWorkloadMapError("prediction not recorded before timing")
    validation_rows = _load_csv_rows(run_path / "validation_checks.csv")
    failed_validation = [r for r in validation_rows if r.get("passed") != "true"]
    if failed_validation:
        raise PythiaWorkloadMapError(f"common validation checks failed: {failed_validation[:3]}")
    factor_rows = _load_csv_rows(run_path / "factor_checks.csv")
    failed_factor = [r for r in factor_rows if r.get("passed") != "true"]
    if failed_factor:
        raise PythiaWorkloadMapError(f"factor checks failed: {failed_factor[:3]}")
    config = _reconstruct_config(metadata)
    workloads_meta = metadata.get("workloads", {}) or {}
    rows_by_workload: dict[str, list[dict[str, Any]]] = {}
    warmup_counts: dict[str, int] = {}
    preflight_statuses: dict[str, Any] = {}
    launch_statuses: dict[str, Any] = {}
    launch_validity: dict[str, Any] = {}
    capture_amortization: dict[str, Any] = {}
    workload_counts: dict[str, Any] = {}
    missing_workloads: list[str] = []
    completed_from_metadata: list[str] = []
    for wid in WORKLOAD_IDS:
        entry = workloads_meta.get(wid)
        if not entry:
            if wid in config.workload_ids:
                missing_workloads.append(wid)
            continue
        wstatus = str(entry.get("status"))
        if wstatus != "completed":
            if wid in config.workload_ids:
                missing_workloads.append(wid)
            continue
        completed_from_metadata.append(wid)
        wdir = run_path / "workloads" / wid
        required = [
            "metadata.json",
            "raw_scored_requests.csv",
            "raw_warmup_requests.csv",
            "scoring_plan.json",
            "correctness_preflight.json",
            "validation_checks.csv",
            "clean_analysis.json",
            "clean_results_manifest.json",
        ]
        missing = [name for name in required if not (wdir / name).is_file()]
        if missing:
            raise PythiaWorkloadMapError(f"workload {wid} missing files: {missing}")
        wmeta = json.loads((wdir / "metadata.json").read_text(encoding="utf-8"))
        if wmeta.get("status") != "completed":
            raise PythiaWorkloadMapError(f"workload {wid} status not completed: {wmeta.get('status')}")
        preflight = json.loads((wdir / "correctness_preflight.json").read_text(encoding="utf-8"))
        if preflight.get("status") != "passed":
            raise PythiaWorkloadMapError(f"workload {wid} correctness preflight did not pass")
        if preflight.get("failures"):
            raise PythiaWorkloadMapError(f"workload {wid} correctness preflight failures present")
        preflight_statuses[wid] = preflight.get("status")
        wval = _load_csv_rows(wdir / "validation_checks.csv")
        failed_wval = [r for r in wval if r.get("passed") != "true"]
        if failed_wval:
            raise PythiaWorkloadMapError(f"workload {wid} validation checks failed: {failed_wval[:3]}")
        manifest = json.loads(
            (wdir / "clean_results_manifest.json").read_text(encoding="utf-8")
        )
        if not bool(manifest.get("clean_results_saved_before_optional_diagnostics")):
            raise PythiaWorkloadMapError(
                f"workload {wid} manifest does not certify clean save before optional diagnostics"
            )
        raw_scored = _load_csv_rows(wdir / "raw_scored_requests.csv")
        raw_warmup = _load_csv_rows(wdir / "raw_warmup_requests.csv")
        counts = wmeta.get("counts", {}) or {}
        if len(raw_scored) != int(counts.get("scored_rows", -1)):
            raise PythiaWorkloadMapError(f"workload {wid} scored row count mismatch with metadata")
        if len(raw_warmup) != int(counts.get("warmup_rows", -1)):
            raise PythiaWorkloadMapError(f"workload {wid} warmup row count mismatch with metadata")
        plan_payload = json.loads((wdir / "scoring_plan.json").read_text(encoding="utf-8"))
        plan = plan_payload["plan"]
        expected_order = [
            (
                int(e["block_index"]),
                int(e["prompt_id"]),
                str(e["cell_id"]),
                int(e["cell_order_in_prompt"]),
                int(e["request_order_in_block"]),
            )
            for e in plan["entries"]
        ]
        actual_order = [
            (
                int(float(r["block_index"])),
                int(float(r["prompt_id"])),
                str(r["cell_id"]),
                int(float(r["cell_order_in_prompt"])),
                int(float(r["request_order_in_block"])),
            )
            for r in raw_scored
        ]
        if actual_order != expected_order:
            raise PythiaWorkloadMapError(f"workload {wid} raw row order differs from scoring plan")
        typed_rows = _typed_workload_rows(raw_scored, workload_spec=workload_spec_by_id(wid))
        rows_by_workload[wid] = typed_rows
        # Warm-up balance and prompt-set coverage.
        wcounts: dict[tuple[str, int], int] = {}
        for row in raw_warmup:
            key = (str(row["cell_id"]), int(float(row["prompt_id"])))
            wcounts[key] = wcounts.get(key, 0) + 1
        expected_warm = int(config.warmup_iterations_per_cell_prompt)
        if len(wcounts) != len(CELL_IDS) * int(config.matched_prompt_count) or any(
            v != expected_warm for v in wcounts.values()
        ):
            raise PythiaWorkloadMapError(f"workload {wid} warmup coverage not balanced")
        warmup_counts[wid] = len(raw_warmup)
        spec = workload_spec_by_id(wid)
        analysis = analyze_workload_rows(
            typed_rows,
            config=config,
            workload_spec=spec,
            resamples=resamples,
            seed=seed,
        )
        main_capture = (wmeta.get("graph_capture") or {}).get("main_scored_graphs", {}) or {}
        capture_amortization[wid] = _capture_amortization_workload(
            analysis=analysis,
            main_capture_metadata=main_capture,
            workload_spec=spec,
        )
        lc_path = wdir / "lightweight_launch_check.json"
        if lc_path.is_file():
            lc = json.loads(lc_path.read_text(encoding="utf-8"))
            checks = lc.get("checks", []) or []
            valid = bool(
                len(checks) == len(REPRESENTATIONS)
                and all(
                    c.get("status") == "completed"
                    and int(c.get("graph_launch_event_count") or 0) > 0
                    for c in checks
                )
            )
            launch_statuses[wid] = lc.get("status")
            launch_validity[wid] = valid
        else:
            launch_statuses[wid] = "missing"
            launch_validity[wid] = False
        workload_counts[wid] = {
            "scored_rows": len(typed_rows),
            "warmup_rows": len(raw_warmup),
            "preflight_rows": len(preflight.get("rows", [])),
            "validation_checks": len(wval),
            "observations_per_cell": analysis["observations_per_cell"],
        }
    expected_ids = list(config.workload_ids)
    if status == "completed":
        missing = [wid for wid in expected_ids if wid not in rows_by_workload]
        if missing:
            raise PythiaWorkloadMapError(f"completed run missing workload data: {missing}")
    if not rows_by_workload:
        raise PythiaWorkloadMapError("no completed workload evidence available to analyze")
    map_analysis = analyze_workload_map_rows(
        rows_by_workload,
        config=config,
        resamples=resamples,
        seed=seed,
    )
    missing_all = [wid for wid in expected_ids if wid not in rows_by_workload]
    output = {
        "verified": True,
        "run_dir": str(run_path),
        "run_status": status,
        "available_workloads": list(rows_by_workload.keys()),
        "missing_workloads": missing_all,
        "complete_configured_set": not missing_all,
        "rows_verified": int(sum(len(v) for v in rows_by_workload.values())),
        "warmup_rows": int(sum(warmup_counts.values())),
        "workload_rows": workload_counts,
        "prediction": prediction,
        "analysis": map_analysis,
        "capture_amortization": capture_amortization,
        "correctness_preflight_status": preflight_statuses,
        "clean_results_saved_before_optional_diagnostics": True,
        "lightweight_launch_check_status": launch_statuses,
        "lightweight_launch_check_valid": bool(
            all(launch_validity.get(wid, False) for wid in rows_by_workload)
        ),
        "lightweight_launch_check_valid_by_workload": launch_validity,
        "validation_checks_passed": len(validation_rows),
        "factor_checks_passed": len(factor_rows),
        "job_resource_and_cost_estimate": _job_cost_from_metadata(metadata, run_path),
        "config": config.as_dict(),
        "prompt_reference_check": metadata.get("prompt_reference_check"),
        "scope_reduction": metadata.get("scope_reduction"),
    }
    if write_files:
        summary_rows: list[dict[str, Any]] = []
        for wid, wresult in map_analysis["workloads"].items():
            for metric_name, metric_block in wresult["metrics"].items():
                for cid, stats in metric_block["absolute"].items():
                    summary_rows.append(
                        {
                            "workload_id": wid,
                            "record_type": "cell",
                            "metric": metric_name,
                            "effect": cid,
                            "point_or_mean": stats["mean_seconds"],
                            "median_or_none": stats["median_seconds"],
                            "ci95_low": stats.get("mean_ci95_low"),
                            "ci95_high": stats.get("mean_ci95_high"),
                            "extra": (
                                f"median_output_tokens_per_second_wall={stats.get('median_output_tokens_per_second_wall')}; "
                                f"per_decode_step_mean_ms={stats.get('per_decode_step_mean_seconds')}; "
                                f"first_token_fraction_of_wall_mean={stats.get('first_token_fraction_of_wall_mean')}"
                            ),
                        }
                    )
                for name, stats in metric_block["derived"].items():
                    summary_rows.append(
                        {
                            "workload_id": wid,
                            "record_type": "derived",
                            "metric": metric_name,
                            "effect": name,
                            "point_or_mean": stats["point_ratio_of_sums"],
                            "median_or_none": None,
                            "ci95_low": stats["ci95_low"],
                            "ci95_high": stats["ci95_high"],
                            "extra": stats.get("interval_direction"),
                        }
                    )
        for pair_id, contrast in map_analysis["contrasts"].items():
            for name, stats in contrast["effect_ratios_w2_over_w1"].items():
                summary_rows.append(
                    {
                        "workload_id": pair_id,
                        "record_type": "contrast_effect_ratio",
                        "metric": "wall_request_seconds",
                        "effect": name,
                        "point_or_mean": stats["point_ratio"],
                        "median_or_none": None,
                        "ci95_low": stats["ci95_low"],
                        "ci95_high": stats["ci95_high"],
                        "extra": f"w1={stats['workload_1_value']}; w2={stats['workload_2_value']}",
                    }
                )
            for cid, stats in contrast["cell_wall_contrasts"].items():
                summary_rows.append(
                    {
                        "workload_id": pair_id,
                        "record_type": "contrast_cell_wall_change",
                        "metric": "wall_request_seconds",
                        "effect": cid,
                        "point_or_mean": stats["mean_wall_change_ms"],
                        "median_or_none": None,
                        "ci95_low": stats["mean_wall_change_ci95_low_ms"],
                        "ci95_high": stats["mean_wall_change_ci95_high_ms"],
                        "extra": f"mean_wall_ratio={stats['mean_wall_ratio_w2_over_w1']}",
                    }
                )
        h4.write_raw_csv(
            run_path / "workload_map_summary.csv",
            [
                "workload_id",
                "record_type",
                "metric",
                "effect",
                "point_or_mean",
                "median_or_none",
                "ci95_low",
                "ci95_high",
                "extra",
            ],
            summary_rows,
        )
        h4.write_json_overwrite(run_path / "analysis.json", output)
        h4.write_json_overwrite(
            run_path / "verification.json",
            {
                "verified": True,
                "run_dir": str(run_path),
                "run_status": status,
                "available_workloads": list(rows_by_workload.keys()),
                "missing_workloads": missing_all,
                "rows_verified": output["rows_verified"],
                "warmup_rows": output["warmup_rows"],
                "correctness_preflight_status": preflight_statuses,
                "clean_results_saved_before_optional_diagnostics": True,
                "prediction_recorded_before_timing": True,
                "lightweight_launch_check_status": launch_statuses,
                "lightweight_launch_check_valid": output["lightweight_launch_check_valid"],
                "validation_checks_passed": len(validation_rows),
                "factor_checks_passed": len(factor_rows),
                "job_resource_and_cost_estimate": output["job_resource_and_cost_estimate"],
            },
        )
    return output
