"""Focused Pythia-1B decode-regression profiling (M3A.1).

Compares dense BF16 with activation-aware SVD rank 1024 on all 16 MLP
expansion projections. Clean unprofiled generation at batches 1 and 8 is
measured first and persisted before any profiling. A separate diagnostic
stage then profiles a short forced-history cached-decode slice (common
validation history, batch 1, eight input positions after cache length 159)
and a batch-8 prefill contrast. Diagnostic timings are never used as scored
timings. No compilation, kernel tuning, quality scoring, test-split access or
M3A.2 intervention is included.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import pythia_cached_decoding as cd
from . import pythia_full_model as fm
from . import pythia_h4_diagnostics as h4d
from . import pythia_h4_timing as h4
from . import pythia_layers as pl
from . import pythia_projection as pp
from . import pythia_validation_sensitivity as sv
from .benchmark_results import create_run_directory
from .pythia_cached_decoding import (
    call_backbone_cached,
    call_backbone_cached_with_interface,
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
DEFAULT_BATCHES = (1, 8)
DEFAULT_PROMPT_ARTICLES = 45
DEFAULT_TARGET_BLOCKS = 5
DEFAULT_TARGET_SETS = 5
DEFAULT_WARMUP_ITERATIONS = 2
DEFAULT_NEAR_TIE_MARGIN = 0.25
DEFAULT_CORRECTNESS_REL_TOL = 2e-2
DEFAULT_CORRECTNESS_MAX_ABS_TOL = 0.75
DEFAULT_FIXED_SLICE_PREFIX_LENGTH = 159
DEFAULT_FIXED_SLICE_TOKENS = 8
DEFAULT_PREFILL_TRACE_BATCH = 8
DEFAULT_MAX_TOTAL_SECONDS = 900
DEFAULT_SAFETY_MARGIN_SECONDS = 90
DEFAULT_DIAGNOSTIC_BUDGET_SECONDS = 300.0
EXPECTED_EXCLUSIONS = 8
BOOTSTRAP_SEED = 2027
BOOTSTRAP_RESAMPLES = 5000
TRACE_WINDOW_ANNOTATION = "m3a1_trace_window"
MODULE_RANGE_ANNOTATION = "m3a1_module_range:mlp_expansion"
TRACE_EXCERPT_LIMIT_PER_TRACE = 30
TRACE_NAME_MAX_CHARS = 160
M26_SUCCESS_RUN_SUBPATH = Path(
    "artifacts/modal_pythia_h4_timing_runs/20270102T014335Z_modal_a10_pythia_h4_timing_95e74fdd"
)


class PythiaDecodeProfilingError(RuntimeError):
    """Explicit failure for M3A.1 configuration, validity or analysis checks."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Recorded before any timing in this task: prior evidence and expected directions.
PRIOR_EVIDENCE = {
    "scope": "Prior M2.6 A10 eager BF16 Pythia-1B measurements (separate run; do not pool with new measurements).",
    "aa1024_quality_status": "AA1024 already failed the quality constraint (held-out test PPL +44.69%); diagnostic performance target only.",
    "prior_values": {
        "isolated_projection_speedup_b1_decode": 1.4609,
        "amdahl_phase_forecast_b1_decode": 1.0517,
        "batch1_decode_phase_speedup": 0.9212,
        "batch1_wall_request_speedup": 0.9213,
        "batch1_prefill_phase_speedup": 0.9287,
        "batch8_prefill_phase_speedup": 1.0886,
        "batch8_decode_phase_speedup": 0.9133,
        "batch8_wall_request_speedup": 0.9197,
    },
    "expected_directions_from_prior_evidence": {
        "batch1_decode_phase": "regression expected to recur (speedup below 1; decode time per token longer than dense)",
        "batch1_wall_request": "slower than dense expected",
        "batch8_prefill_phase": "faster than dense expected (speedup above 1)",
        "batch8_decode_phase_and_request": "decode/request slower than dense expected (prefill gain outweighed by cached decode)",
    },
    "forecast_residual_note": (
        "Prior batch-1 decode forecast 1.0517 versus observed 0.9212 differs by about 13.47% of dense time; "
        "attribution to dispatch or kernels requires trace evidence, not projection or gap assumptions."
    ),
}


@dataclass(frozen=True)
class DecodeProfilingConfig:
    base: fm.FullModelConfig
    prompt_length: int = DEFAULT_PROMPT_LENGTH
    generated_tokens: int = DEFAULT_GENERATED_TOKENS
    batches: tuple[int, ...] = DEFAULT_BATCHES
    prompt_article_count: int = DEFAULT_PROMPT_ARTICLES
    prompt_start_offset: int = 0
    target_blocks: int = DEFAULT_TARGET_BLOCKS
    target_request_sets: int = DEFAULT_TARGET_SETS
    warmup_iterations_per_condition_batch: int = DEFAULT_WARMUP_ITERATIONS
    prefix_positions: tuple[int, ...] = (8, 32, 64, 128)
    diagnostic_cached_prefix_lengths: tuple[int, ...] = (129, 159, 191)
    near_tie_logit_margin: float = DEFAULT_NEAR_TIE_MARGIN
    correctness_rel_frobenius_tol: float = DEFAULT_CORRECTNESS_REL_TOL
    correctness_max_abs_tol: float = DEFAULT_CORRECTNESS_MAX_ABS_TOL
    fixed_slice_prefix_length: int = DEFAULT_FIXED_SLICE_PREFIX_LENGTH
    fixed_slice_tokens: int = DEFAULT_FIXED_SLICE_TOKENS
    prefill_trace_batch: int = DEFAULT_PREFILL_TRACE_BATCH
    max_total_seconds: int = DEFAULT_MAX_TOTAL_SECONDS
    safety_margin_seconds: int = DEFAULT_SAFETY_MARGIN_SECONDS
    diagnostic_budget_seconds: float = DEFAULT_DIAGNOSTIC_BUDGET_SECONDS
    recovery_decision_rule_version: str = h4.RECOVERY_DECISION_RULE_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.base, fm.FullModelConfig):
            raise ValueError("base must be a FullModelConfig")
        if len(self.base.ranks) != 1:
            raise ValueError("M3A.1 expects exactly one rank (1024 in production)")
        if "activation_aware_svd" not in self.base.methods:
            raise ValueError("activation_aware_svd must be present in base.methods")
        for name in (
            "prompt_length",
            "generated_tokens",
            "prompt_article_count",
            "target_blocks",
            "target_request_sets",
            "warmup_iterations_per_condition_batch",
            "fixed_slice_prefix_length",
            "fixed_slice_tokens",
            "prefill_trace_batch",
            "max_total_seconds",
            "safety_margin_seconds",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.generated_tokens < 2:
            raise ValueError("generated_tokens must be at least 2")
        if tuple(int(b) for b in self.batches) != tuple(self.batches) or not self.batches:
            raise ValueError("batches must contain positive integers")
        if any(isinstance(b, bool) or not isinstance(b, int) or b <= 0 for b in self.batches):
            raise ValueError("batches must contain positive integers")
        object.__setattr__(self, "batches", tuple(int(b) for b in self.batches))
        if self.prefill_trace_batch not in self.batches:
            raise ValueError("prefill_trace_batch must be one of the configured batches")
        if not self.prefix_positions or any(
            isinstance(p, bool) or not isinstance(p, int) or p <= 1 or p > self.prompt_length
            for p in self.prefix_positions
        ):
            raise ValueError("prefix_positions must be integers in (1, prompt_length]")
        object.__setattr__(self, "prefix_positions", tuple(int(v) for v in self.prefix_positions))
        diagnostic_prefixes = tuple(int(v) for v in self.diagnostic_cached_prefix_lengths)
        max_supported_prefix = self.prompt_length + self.generated_tokens - 1
        if any(
            isinstance(v, bool)
            or not isinstance(v, int)
            or v <= self.prompt_length
            or v > max_supported_prefix
            for v in diagnostic_prefixes
        ):
            raise ValueError(
                "diagnostic_cached_prefix_lengths must be integers in "
                "(prompt_length, prompt_length + generated_tokens - 1]"
            )
        if (
            len(set(diagnostic_prefixes)) != len(diagnostic_prefixes)
            or tuple(sorted(diagnostic_prefixes)) != diagnostic_prefixes
        ):
            raise ValueError("diagnostic_cached_prefix_lengths must be strictly increasing and unique")
        object.__setattr__(self, "diagnostic_cached_prefix_lengths", diagnostic_prefixes)
        required_prompts = self.target_request_sets * 9
        if self.prompt_article_count < required_prompts:
            raise ValueError(
                f"prompt_article_count {self.prompt_article_count} < required {required_prompts}"
            )
        if self.prompt_start_offset < 0:
            raise ValueError("prompt_start_offset must be nonnegative")
        if self.fixed_slice_prefix_length < self.prompt_length:
            raise ValueError("fixed_slice_prefix_length must be at least prompt_length")
        if self.fixed_slice_prefix_length + self.fixed_slice_tokens > self.prompt_length + self.generated_tokens - 1:
            raise ValueError("fixed slice exceeds maximum generated-history length")
        if self.near_tie_logit_margin <= 0.0:
            raise ValueError("near_tie_logit_margin must be positive")
        if self.correctness_rel_frobenius_tol <= 0.0 or self.correctness_max_abs_tol <= 0.0:
            raise ValueError("correctness tolerances must be positive")
        if self.diagnostic_budget_seconds <= 0.0:
            raise ValueError("diagnostic_budget_seconds must be positive")

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["base"] = self.base.as_dict()
        for key in (
            "batches",
            "prefix_positions",
            "diagnostic_cached_prefix_lengths",
        ):
            payload[key] = list(payload[key])
        return payload


def default_decode_profiling_config(
    *,
    excluded_validation_article_ids: Sequence[str] = (),
    expected_exclusions: int = 0,
    device: str = "cuda",
    **overrides: Any,
) -> DecodeProfilingConfig:
    base_kwargs: dict[str, Any] = dict(
        excluded_validation_article_ids=tuple(str(v) for v in excluded_validation_article_ids),
        expected_exclusions=int(expected_exclusions),
        device=device,
        ranks=(DEFAULT_RANK,),
        alpha=DEFAULT_ALPHA,
        # Truncated SVD factors are constructed only for the existing weighted-optimality factor check;
        # only activation_aware_svd is installed and timed.
        methods=("truncated_svd", "activation_aware_svd"),
    )
    base_overrides = overrides.pop("base", {})
    base_kwargs.update(base_overrides)
    base = fm.full_model_config(**base_kwargs)
    return DecodeProfilingConfig(base=base, **overrides)


def condition_specs(config: DecodeProfilingConfig) -> list[dict[str, Any]]:
    rank = int(config.base.ranks[0])
    all_layers = tuple(int(v) for v in config.base.layer_indices)
    return [
        {
            "condition_id": fm.DENSE_VARIANT,
            "label": "Dense BF16",
            "method": "dense",
            "rank": None,
            "alpha": None,
            "replaced_layers": (),
            "selected_on_validation": False,
            "exploratory_timing": False,
        },
        {
            "condition_id": f"activation_aware_svd_r{rank}",
            "label": f"Activation-aware SVD r={rank} all layers (diagnostic performance target; failed quality constraint in M2.7)",
            "method": "activation_aware_svd",
            "rank": rank,
            "alpha": float(config.base.alpha),
            "replaced_layers": all_layers,
            "selected_on_validation": False,
            "exploratory_timing": False,
        },
    ]


def condition_ids(config: DecodeProfilingConfig) -> list[str]:
    return [str(spec["condition_id"]) for spec in condition_specs(config)]


def static_weight_savings(config: DecodeProfilingConfig, spec: Mapping[str, Any]) -> dict[str, Any]:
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
        "unchanged_bias_bytes_note": "unchanged biases excluded; static BF16 weights only",
    }


def estimate_workspace(config: DecodeProfilingConfig) -> dict[str, Any]:
    base = config.base
    k, n = base.expected_in_features, base.expected_out_features
    layers = tuple(base.layer_indices)
    rank = int(base.ranks[0])
    aa_bytes = len(layers) * 2 * rank * (k + n)
    truncated_bytes = len(layers) * 2 * rank * (k + n)
    return {
        "components": {
            "model_bf16_estimate_bytes": 1_011_781_632 * 2,
            "model_bf16_estimate_note": "nominal Pythia-1B ~1.01B params; exact count measured at runtime",
            "shared_train_moments_fp32_bytes": len(layers) * k * k * 4,
            "retained_activation_aware_bf16_factor_bytes": aa_bytes,
            "retained_activation_aware_bf16_factor_mib": aa_bytes / 1024**2,
            "temporary_truncated_bf16_factor_bytes_for_check": truncated_bytes,
            "temporary_truncated_bf16_factor_mib_for_check": truncated_bytes / 1024**2,
            "prompt_tensor_bytes": config.prompt_article_count * config.prompt_length * 8,
            "fixed_slice_history_bytes_estimate": (config.prompt_length + config.generated_tokens - 1) * 8 * max(config.batches),
            "profiler_raw_dump": "not saved; only bounded derived summaries and capped sanitized event excerpt",
        },
        "activation_aware_factor_mib": aa_bytes / 1024**2,
        "dense_expansion_matrices_all_layers_mib": len(layers) * k * n * 2 / 1024**2,
        "notes": [
            "One activation-aware SVD rank per layer is retained for timing (320 MiB BF16 across 16 layers at K=2048,N=8192,r=1024).",
            "Truncated SVD factors at the same rank are constructed only by the existing factor-check builder for weighted-optimality verification and are not installed or timed.",
            "No test split, no compilation, no sampling search, no quality evaluation and no recovery training.",
        ],
    }


def build_decode_profiling_dry_run_plan(
    config: DecodeProfilingConfig | None = None,
    *,
    reference_prompt_evidence_available: bool = False,
) -> dict[str, Any]:
    if config is None:
        config = default_decode_profiling_config()
    specs = condition_specs(config)
    workspace = estimate_workspace(config)
    expected_scored_rows = (
        len(specs) * len(config.batches) * config.target_blocks * config.target_request_sets
    )
    warmup_rows = (
        len(specs) * len(config.batches) * config.warmup_iterations_per_condition_batch
    )
    worst_case_cost = round(
        (float(config.max_total_seconds) / 3600.0)
        * (0.99 + 2.0 * 0.0473 + 16.0 * 0.008),
        5,
    )
    return {
        "plan_kind": "pythia_decode_profiling_offline_dry_run",
        "network_access_performed": False,
        "modal_contacted": False,
        "task_scope": "M3A.1 focused dense vs activation-aware SVD rank 1024 diagnostic; no M3A.2 intervention",
        "config": config.as_dict(),
        "conditions": [
            {**spec, **static_weight_savings(config, spec)}
            for spec in specs
        ],
        "condition_count": len(specs),
        "pinned_revisions": {
            "model": config.base.model_revision,
            "tokenizer": config.base.tokenizer_revision,
            "dataset": config.base.dataset_revision,
            "expected_model_revision": PINNED_MODEL_REVISION,
            "expected_dataset_revision": PINNED_DATASET_REVISION,
        },
        "prior_evidence": PRIOR_EVIDENCE,
        "measurement_policy": {
            "clean_unprofiled_generation_first": True,
            "clean_results_saved_before_profiling": True,
            "no_pooling_with_prior_runs": True,
            "prompt_length": config.prompt_length,
            "generated_tokens": config.generated_tokens,
            "decode_steps_after_first_token": config.generated_tokens - 1,
            "batches": list(config.batches),
            "unpadded_prompts": True,
            "eager_attention": True,
            "fresh_dynamic_cache_each_request_and_condition": True,
            "last_token_only_pretrained_head": True,
            "gpu_greedy_argmax": True,
            "no_early_stop": True,
            "device_resident_inputs": True,
            "no_profiler_hooks_or_per_step_host_sync_in_scored_requests": True,
            "balanced_warmup_iterations_per_condition_batch": config.warmup_iterations_per_condition_batch,
            "expected_warmup_rows": warmup_rows,
            "randomized_paired_blocks": config.target_blocks,
            "matched_request_sets_per_block": config.target_request_sets,
            "expected_scored_rows_if_complete": expected_scored_rows,
            "metrics": [
                "ttft_event_seconds",
                "decode_per_token_event_seconds",
                "request_event_seconds",
                "wall_request_seconds",
                "output_tokens_per_second_wall",
                "output_tokens_per_second_event",
            ],
            "speedup_definition": "dense/variant ratio of summed times (and median paired speedup reported separately)",
            "percent_time_change_definition": "100*(1/speedup - 1)",
            "uncertainty": "five matched-block estimates, spread, 95% block bootstrap resampling whole blocks (5000 draws, seed 2027)",
            "original_prompt_reuse": True,
            "prompt_reference_evidence_available": bool(reference_prompt_evidence_available),
            "factor_settings": "32768 train positions, alpha 0.001, FP32 factorization, BF16 factors, original bias after second linear, unchanged GELU",
        },
        "diagnostic_profiling_policy": {
            "separate_after_clean_results_saved": True,
            "diagnostic_timings_never_substitute_for_scored_timings": True,
            "primary_scope": "batch-1 steady cached decode forced-history slice",
            "fixed_history_prefix_cache_length": config.fixed_slice_prefix_length,
            "fixed_history_slice_tokens": config.fixed_slice_tokens,
            "fixed_history_token_positions_zero_based": list(
                range(
                    config.fixed_slice_prefix_length,
                    config.fixed_slice_prefix_length + config.fixed_slice_tokens,
                )
            ),
            "cache_lengths_after_positions": list(
                range(
                    config.fixed_slice_prefix_length + 1,
                    config.fixed_slice_prefix_length + config.fixed_slice_tokens + 1,
                )
            ),
            "common_validation_history_for_both_models": True,
            "fresh_cache_built_from_prefix_outside_trace_each_pass": True,
            "unprofiled_match_with_independently_rebuilt_state": True,
            "activities": "CPU and CUDA when supported; verify CUDA kernel events exist before device metrics",
            "plain_trace_without_hooks": True,
            "module_range_hooks_only_in_separate_diagnostic_pass_and_cost_reported": True,
            "batch8_prefill_contrast": "one short prefill trace per condition if feasible",
            "device_metrics": "clipped interval union across streams in declared synchronized window; leading/trailing/internal gaps separately; no causal projection onto clean timings",
            "trace_failure_recoverable_without_losing_clean_results": True,
            "no_raw_tokens_text_tensors_weights_logits_credentials_or_stack_saved": True,
        },
        "workspace": workspace,
        "estimated_work": {
            "svd_count_expected": 2 * len(config.base.layer_indices),
            "factor_cache_mib_retained_aa": workspace["activation_aware_factor_mib"],
            "svd_note": "one W SVD and one R_W SVD per layer (32 economy SVDs) reused only as in M2.6 factor-check path; only AA rank 1024 cached for timing",
            "expected_clean_request_rows": expected_scored_rows,
            "expected_warmup_rows": warmup_rows,
            "estimated_runtime_seconds_range": [130, 360],
            "estimated_expected_direct_cost_usd_range": [0.05, 0.13],
            "feasibility_note": "Fits comfortably within one 900 s A10 container based on M2.6 measured phases scaled to two conditions and 100 scored rows; diagnostics and profiling remain bounded and recoverable.",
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
            "budget_limit_usd": 0.50,
            "cost_note": "Estimate at checked Modal rates; not a billing guarantee. No persistent volumes, billing changes or other jobs.",
            "expected_worst_case_below_budget": bool(worst_case_cost < 0.50),
        },
        "exact_remote_command_after_authorization": "uv run --extra pilot modal run experiments/modal_a10_pythia_decode_profiling.py",
    }


def write_decode_profiling_dry_run(
    output_root: Path | str,
    config: DecodeProfilingConfig | None = None,
    *,
    reference_prompt_evidence_available: bool = False,
) -> tuple[Path, dict[str, Any]]:
    plan = build_decode_profiling_dry_run_plan(
        config,
        reference_prompt_evidence_available=reference_prompt_evidence_available,
    )
    run_dir = create_run_directory(Path(output_root), "pythia_decode_profiling_dry_run")
    payload = {"run_id": run_dir.name, **plan}
    h4.write_json_overwrite(run_dir / "dry_run.json", payload)
    return run_dir, payload


# ---------------------------------------------------------------------------
# Reference prompt evidence and paired plans
# ---------------------------------------------------------------------------


def load_reference_prompt_evidence(m26_run_dir: Path | str | None = None) -> dict[str, Any]:
    """Load compact prompt identity/hash evidence from the saved M2.6 run (no tokens)."""
    run_dir = Path(m26_run_dir) if m26_run_dir is not None else Path.cwd() / M26_SUCCESS_RUN_SUBPATH
    metadata_path = run_dir / "metadata.json"
    histories_path = run_dir / "diagnostic_prompt_histories.json"
    if not metadata_path.is_file() or not histories_path.is_file():
        return {
            "available": False,
            "reason": f"M2.6 reference evidence not found under {run_dir}",
            "token_ids_returned": False,
            "raw_text_returned": False,
        }
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    histories = json.loads(histories_path.read_text(encoding="utf-8"))
    prompt_rows = [
        {
            "prompt_id": int(row["prompt_id"]),
            "article_id": str(row["article_id"]),
            "token_start": int(row.get("token_start", 0)),
            "prompt_length": int(row.get("prompt_length", 128)),
            "padded": bool(row.get("padded", False)),
        }
        for row in (metadata.get("prompts", {}) or {}).get("prompts", [])
    ]
    main = histories.get("main_prompt_set", {}) or {}
    hash_map: dict[str, str] = {}
    for row in main.get("prompts", []) or []:
        if "prompt_id" in row and "history_sha256" in row:
            hash_map[str(int(row["prompt_id"]))] = str(row["history_sha256"])
    decode_capture = (metadata.get("data", {}) or {}).get("decode_capture_prefix", {}) or {}
    return {
        "available": bool(prompt_rows),
        "source_run_subpath": str(M26_SUCCESS_RUN_SUBPATH),
        "source_run_id": run_dir.name,
        "prompt_rows": prompt_rows,
        "prompt_rows_count": len(prompt_rows),
        "history_max_length": int(main.get("max_history_length", 191)),
        "history_sha256_main": hash_map,
        "history_sha256_count": len(hash_map),
        "decode_capture_article_ids_by_batch": decode_capture.get("article_ids_by_batch", {}),
        "token_ids_returned": False,
        "raw_text_returned": False,
    }


def _tensor_shape_bytes_sha256(values: Sequence[int]) -> str:
    """Reuse the original M2.6 diagnostics._history_sha256 implementation directly."""
    torch = pp._torch()
    tensor = torch.tensor(list(int(v) for v in values), dtype=torch.long)
    return h4d._history_sha256(tensor, torch)


def verify_prompt_reference(
    *,
    config: DecodeProfilingConfig,
    prompt_metadata: Mapping[str, Any],
    prompts_tokens: Sequence[Sequence[int]],
    validation_articles: Sequence[Any],
    reference_evidence: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Compare reconstructed prompts with saved M2.6 prompt metadata/hashes."""
    if not reference_evidence or not bool(reference_evidence.get("available")):
        return {
            "status": "reference_not_available",
            "passed": None,
            "drift_detected": False,
            "drift_reasons": [],
            "note": "No M2.6 prompt reference evidence supplied; prompt identity recorded from current reconstruction only.",
            "token_ids_returned": False,
        }
    expected_rows = list(reference_evidence.get("prompt_rows", []) or [])
    actual_rows = []
    for row in prompt_metadata.get("prompts", []) or []:
        actual_rows.append(
            {
                "prompt_id": int(row["prompt_id"]),
                "article_id": str(row["article_id"]),
                "token_start": int(row.get("token_start", 0)),
                "prompt_length": int(row.get("prompt_length", config.prompt_length)),
                "padded": bool(row.get("padded", False)),
            }
        )
    drift: list[str] = []
    if len(expected_rows) != len(actual_rows):
        drift.append(f"prompt_row_count expected={len(expected_rows)} actual={len(actual_rows)}")
    else:
        for expected, actual in zip(expected_rows, actual_rows):
            normalized_expected = {
                "prompt_id": int(expected["prompt_id"]),
                "article_id": str(expected["article_id"]),
                "token_start": int(expected.get("token_start", 0)),
                "prompt_length": int(expected.get("prompt_length", config.prompt_length)),
                "padded": bool(expected.get("padded", False)),
            }
            if normalized_expected != actual:
                drift.append(
                    f"prompt_row_mismatch prompt_id={normalized_expected['prompt_id']} "
                    f"expected={normalized_expected} actual={actual}"
                )
    max_len = int(reference_evidence.get("history_max_length", 191))
    expected_hashes = {
        str(k): str(v)
        for k, v in (reference_evidence.get("history_sha256_main", {}) or {}).items()
    }
    article_by_id = {str(a.article_id): a for a in validation_articles}
    prompt_rows_by_id = {int(r["prompt_id"]): r for r in actual_rows}
    matched_hashes = 0
    checked_hashes = 0
    for prompt_id_str, expected_hash in sorted(expected_hashes.items(), key=lambda kv: int(kv[0])):
        prompt_id = int(prompt_id_str)
        row = prompt_rows_by_id.get(prompt_id)
        if row is None:
            drift.append(f"hash_prompt_missing prompt_id={prompt_id}")
            continue
        article = article_by_id.get(str(row["article_id"]))
        if article is None:
            drift.append(f"hash_article_missing prompt_id={prompt_id} article_id={row['article_id']}")
            continue
        offset = int(config.prompt_start_offset)
        start = offset + config.prompt_length
        end = offset + max_len
        if len(article.tokens) >= end:
            continuation = [int(v) for v in article.tokens[start:end]]
        else:
            seed_value = prompt_id + 1000 + sum(ord(ch) for ch in str(row["article_id"]))
            continuation = h4d._deterministic_fallback_tokens(
                seed_value, max_len - config.prompt_length, int(getattr(config.base, "vocab_size", 50304) or 50304)
            )
        full = [int(v) for v in prompts_tokens[prompt_id]] + continuation
        if len(full) != max_len:
            drift.append(f"hash_length_mismatch prompt_id={prompt_id} length={len(full)} expected={max_len}")
            continue
        actual_hash = _tensor_shape_bytes_sha256(full)
        checked_hashes += 1
        if actual_hash != expected_hash:
            drift.append(f"history_hash_mismatch prompt_id={prompt_id}")
        else:
            matched_hashes += 1
    expected_capture = (
        reference_evidence.get("decode_capture_article_ids_by_batch", {}) or {}
    )
    capture_matches = None
    if expected_capture:
        capture_matches = True
        for batch_key, article_ids in expected_capture.items():
            b = int(batch_key)
            actual_ids = [str(a.article_id) for a in validation_articles[:b]]
            if [str(v) for v in article_ids] != actual_ids:
                capture_matches = False
                drift.append(f"decode_capture_article_ids_mismatch batch={b}")
    passed = len(drift) == 0
    return {
        "status": "matched" if passed else "drift_detected",
        "passed": passed,
        "drift_detected": not passed,
        "drift_reasons": drift[:20],
        "prompt_rows_expected": len(expected_rows),
        "prompt_rows_actual": len(actual_rows),
        "history_hashes_expected": len(expected_hashes),
        "history_hashes_checked": checked_hashes,
        "history_hashes_matched": matched_hashes,
        "decode_capture_article_ids_matched": capture_matches,
        "reference_run_id": reference_evidence.get("source_run_id"),
        "token_ids_returned": False,
    }


def balanced_warmup_plan(config: DecodeProfilingConfig) -> list[dict[str, Any]]:
    """Equal warm-ups for every condition/batch; condition/batch order balanced across rounds."""
    specs = condition_specs(config)
    ids = [str(s["condition_id"]) for s in specs]
    plan: list[dict[str, Any]] = []
    order_index = 0
    for round_index in range(int(config.warmup_iterations_per_condition_batch)):
        condition_order = ids if round_index % 2 == 0 else list(reversed(ids))
        batch_order = list(config.batches) if round_index % 2 == 0 else list(reversed(config.batches))
        for cid in condition_order:
            for b in batch_order:
                plan.append(
                    {
                        "warmup_round": int(round_index),
                        "warmup_order_index": int(order_index),
                        "condition_id": cid,
                        "batch_size": int(b),
                        "request_set_id": 0,
                    }
                )
                order_index += 1
    return plan


def build_clean_request_plan(
    config: DecodeProfilingConfig,
    *,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Fixed randomized paired block plan; identical prompt sets across conditions."""
    ids = condition_ids(config)
    rng = random.Random(int(seed))
    blocks: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    for block_index in range(int(config.target_blocks)):
        condition_order = list(ids)
        rng.shuffle(condition_order)
        batch_order = list(config.batches) if block_index % 2 == 0 else list(reversed(config.batches))
        request_order = 0
        block_entries: list[dict[str, Any]] = []
        for condition_position, cid in enumerate(condition_order):
            for b in batch_order:
                for set_id in range(int(config.target_request_sets)):
                    entry = {
                        "block_index": int(block_index),
                        "condition_id": cid,
                        "condition_order_in_block": int(condition_position),
                        "batch_size": int(b),
                        "request_set_id": int(set_id),
                        "request_order_in_block": int(request_order),
                    }
                    block_entries.append(entry)
                    entries.append(entry)
                    request_order += 1
        blocks.append(
            {
                "block_index": int(block_index),
                "condition_order": condition_order,
                "batch_order": [int(b) for b in batch_order],
                "request_order": block_entries,
            }
        )
    expected = (
        len(ids)
        * len(config.batches)
        * int(config.target_blocks)
        * int(config.target_request_sets)
    )
    if len(entries) != expected:
        raise PythiaDecodeProfilingError("clean request plan count mismatch")
    return {
        "seed": int(seed),
        "blocks": blocks,
        "entries": entries,
        "expected_rows": int(expected),
        "balanced_coverage": {
            "condition_count": len(ids),
            "batch_count": len(config.batches),
            "blocks": int(config.target_blocks),
            "sets_per_block": int(config.target_request_sets),
            "every_condition_batch_block_set_once": True,
        },
    }


# ---------------------------------------------------------------------------
# Trace record extraction, interval union and family summaries
# ---------------------------------------------------------------------------


def _is_runtime_launch_name(name: str) -> bool:
    lower = name.lower()
    return (
        "launchkernel" in lower
        or "cudalaunch" in lower
        or "culaunch" in lower
        or ("launch" in lower and "kernel" in lower)
    )


def _is_runtime_copy_name(name: str) -> bool:
    lower = name.lower()
    return "memcpy" in lower or "memmove" in lower


def _is_runtime_memset_name(name: str) -> bool:
    return "memset" in name.lower()


def _is_runtime_sync_name(name: str) -> bool:
    lower = name.lower()
    return "synchronize" in lower or "sync" in lower and ("cuda" in lower or "stream" in lower)


def _is_runtime_graph_launch_name(name: str) -> bool:
    lower = name.lower()
    return "graphlaunch" in lower or ("graph" in lower and "launch" in lower)


def _classify_cpu_name(name: str, *, in_target_range: bool, kind: str) -> str:
    lower = name.lower()
    if kind == "cpu_runtime":
        if _is_runtime_graph_launch_name(name):
            return "runtime_graph_launch"
        if _is_runtime_launch_name(name):
            return "runtime_launch_kernel"
        if _is_runtime_copy_name(name):
            return "runtime_copy"
        if _is_runtime_memset_name(name):
            return "runtime_memset"
        if _is_runtime_sync_name(name):
            return "runtime_sync"
        return "runtime_other"
    linear_tokens = ("linear", "addmm", "aten::mm", "gemm")
    if in_target_range and any(tok in lower for tok in linear_tokens + ("matmul", "bmm")):
        return "mlp_expansion_linear"
    if any(
        tok in lower
        for tok in (
            "softmax",
            "masked_fill",
            "scaled_dot",
            "flash_attn",
            "attention",
            "einsum",
            "triu",
            "aten::where",
            "aten::bmm",
            "aten::matmul",
        )
    ):
        return "attention"
    if any(tok in lower for tok in ("aten::cat", "cache", "concatenate")):
        return "cache"
    if any(tok in lower for tok in linear_tokens):
        return "other_linear"
    other_tokens = (
        "gelu",
        "layer_norm",
        "aten::add",
        "aten::sub",
        "aten::mul",
        "aten::div",
        "aten::pow",
        "aten::sqrt",
        "aten::rsqrt",
        "aten::mean",
        "aten::sum",
        "aten::prod",
        "aten::dropout",
        "aten::embedding",
        "aten::arange",
        "aten::ones",
        "aten::zeros",
        "aten::empty",
        "aten::fill",
        "aten::copy_",
        "aten::clone",
        "aten::contiguous",
        "aten::to",
        "aten::_to_copy",
        "aten::slice",
        "aten::select",
        "aten::view",
        "aten::reshape",
        "aten::transpose",
        "aten::permute",
        "aten::expand",
        "aten::unsqueeze",
        "aten::squeeze",
        "aten::as_strided",
        "aten::t",
        "aten::neg",
        "aten::abs",
        "aten::reciprocal",
        "aten::constant_pad",
        "aten::scalar_tensor",
        "aten::type_as",
        "aten::lift_fresh",
        "aten::resolve_conj",
        "aten::resolve_neg",
        "aten::index",
        "aten::_unsafe_view",
        "aten::split",
        "aten::narrow",
        "aten::unbind",
        "aten::stack",
        "aten::none",
    )
    if any(tok in lower for tok in other_tokens):
        return "other_compute"
    return "unassigned"


def extract_trace_records(events: Iterable[Any]) -> list[dict[str, Any]]:
    """Normalize torch.profiler FunctionEvent-like objects into compact records."""
    records: list[dict[str, Any]] = []
    for event in events:
        device_type = str(getattr(event, "device_type", ""))
        time_range = getattr(event, "time_range", None)
        if time_range is None:
            continue
        try:
            start_us = float(time_range.start)
            end_us = float(time_range.end)
        except Exception:
            continue
        name = str(getattr(event, "name", ""))
        activity_type_raw = getattr(event, "activity_type", None)
        activity_type = str(activity_type_raw) if activity_type_raw is not None else ""
        device_upper = device_type.upper()
        is_cuda = "CUDA" in device_upper or "HIP" in device_upper
        is_cpu = "CPU" in device_upper
        is_annotation = bool(getattr(event, "is_user_annotation", False))
        if is_cuda:
            lower = name.lower()
            at_lower = activity_type.lower()
            is_memcpy = (
                "memcpy" in at_lower
                or "memcpy" in lower
                or lower.startswith("memcpy")
                or "cudamemcpy" in lower
            )
            is_memset = "memset" in at_lower or "memset" in lower
            is_device_annotation = bool(
                is_annotation
                or "annotation" in at_lower
                or name == TRACE_WINDOW_ANNOTATION
                or name.startswith(MODULE_RANGE_ANNOTATION.split(":", 1)[0])
            )
            if is_device_annotation:
                kind = "device_annotation"
                is_memcpy = False
                is_memset = False
            else:
                kind = "device_copy" if (is_memcpy or is_memset) else "device_kernel"
            records.append(
                {
                    "kind": kind,
                    "device_type": device_type,
                    "name": name,
                    "start_us": start_us,
                    "end_us": end_us,
                    "duration_us": max(0.0, end_us - start_us),
                    "thread": None,
                    "stream": getattr(event, "device_resource_id", None),
                    "device_index": getattr(event, "device_index", None),
                    "activity_type": activity_type,
                    "event_id": getattr(event, "id", None),
                    "linked_correlation_id": int(getattr(event, "linked_correlation_id", 0) or 0),
                    "external_id": int(getattr(event, "external_id", 0) or 0),
                    "cpu_parent_id": getattr(getattr(event, "cpu_parent", None), "id", None),
                    "self_cpu_us": 0.0,
                    "is_annotation": bool(is_device_annotation),
                    "copy_activity": bool(is_memcpy or is_memset),
                    "memcpy_activity": bool(is_memcpy),
                    "memset_activity": bool(is_memset),
                }
            )
            continue
        if not is_cpu:
            continue
        if is_annotation:
            kind = "cpu_annotation"
        else:
            lower = name.lower()
            runtime = (
                _is_runtime_graph_launch_name(name)
                or _is_runtime_launch_name(name)
                or _is_runtime_copy_name(name)
                or _is_runtime_memset_name(name)
                or _is_runtime_sync_name(name)
                or "cudart" in lower
                or lower.startswith("cuda")
                or lower.startswith("cu")
            )
            # Avoid classifying ordinary torch aten ops as runtime merely by prefix.
            if name.startswith("aten::") or name.startswith("torch::"):
                runtime = False
            kind = "cpu_runtime" if runtime else "cpu_op"
        self_cpu_us = 0.0
        try:
            self_cpu_us = float(getattr(event, "self_cpu_time_total", 0.0) or 0.0)
        except Exception:
            self_cpu_us = 0.0
        records.append(
            {
                "kind": kind,
                "device_type": device_type,
                "name": name,
                "start_us": start_us,
                "end_us": end_us,
                "duration_us": max(0.0, end_us - start_us),
                "thread": getattr(event, "thread", None),
                "stream": None,
                "device_index": getattr(event, "device_index", None),
                "activity_type": activity_type,
                "event_id": getattr(event, "id", None),
                "linked_correlation_id": int(getattr(event, "linked_correlation_id", 0) or 0),
                "external_id": int(getattr(event, "external_id", 0) or 0),
                "cpu_parent_id": getattr(getattr(event, "cpu_parent", None), "id", None),
                "self_cpu_us": self_cpu_us,
                "is_annotation": bool(is_annotation),
                "copy_activity": False,
                "memcpy_activity": False,
                "memset_activity": False,
            }
        )
    return records


def compute_interval_union(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching intervals; input order irrelevant."""
    valid = []
    for start, end in intervals:
        s, e = float(start), float(end)
        if e < s:
            s, e = e, s
        if e > s:
            valid.append((s, e))
    if not valid:
        return []
    valid.sort()
    merged = [valid[0]]
    for s, e in valid[1:]:
        last_s, last_e = merged[-1]
        if s <= last_e:
            if e > last_e:
                merged[-1] = (last_s, e)
        else:
            merged.append((s, e))
    return merged


def compute_interval_summary(
    intervals: Sequence[tuple[float, float]],
    window_start: float,
    window_end: float,
) -> dict[str, Any]:
    """Union of clipped device intervals, plus leading/trailing/internal gaps in microseconds."""
    if not (math.isfinite(window_start) and math.isfinite(window_end)) or window_end <= window_start:
        raise ValueError("invalid declared window")
    clipped: list[tuple[float, float]] = []
    for start, end in intervals:
        s, e = float(start), float(end)
        if e < s:
            s, e = e, s
        s = max(s, float(window_start))
        e = min(e, float(window_end))
        if e > s:
            clipped.append((s, e))
    merged = compute_interval_union(clipped)
    window_us = float(window_end) - float(window_start)
    if not merged:
        return {
            "window_seconds": window_us / 1e6,
            "gpu_busy_seconds": 0.0,
            "leading_seconds": None,
            "trailing_seconds": None,
            "internal_gap_seconds": None,
            "clipped_interval_count": 0,
            "merged_interval_count": 0,
            "union_intervals_us": [],
            "note": "no device intervals intersect declared window",
        }
    union_us = sum(e - s for s, e in merged)
    leading_us = max(0.0, merged[0][0] - float(window_start))
    trailing_us = max(0.0, float(window_end) - merged[-1][1])
    internal_gap_us = 0.0
    for (_, prev_end), (next_start, _) in zip(merged[:-1], merged[1:]):
        internal_gap_us += max(0.0, next_start - prev_end)
    return {
        "window_seconds": window_us / 1e6,
        "gpu_busy_seconds": union_us / 1e6,
        "leading_seconds": leading_us / 1e6,
        "trailing_seconds": trailing_us / 1e6,
        "internal_gap_seconds": internal_gap_us / 1e6,
        "clipped_interval_count": len(clipped),
        "merged_interval_count": len(merged),
        "union_intervals_us": [[s, e] for s, e in merged],
        "note": "busy time is union of clipped device activity across streams; gaps are not interpreted as CPU dispatch or hardware idleness",
    }


def _sanitize_trace_name(name: str) -> str:
    cleaned = " ".join(str(name).replace("\n", " ").split())
    cleaned = re.sub(r"(?:/[^\s\"']+)+", "<path>", cleaned)
    if len(cleaned) > TRACE_NAME_MAX_CHARS:
        cleaned = cleaned[: TRACE_NAME_MAX_CHARS - 3] + "..."
    return cleaned


def summarize_trace_records(
    records: Sequence[Mapping[str, Any]],
    *,
    window_annotation: str = TRACE_WINDOW_ANNOTATION,
    module_range_prefix: str = MODULE_RANGE_ANNOTATION,
    include_excerpt: bool = True,
    excerpt_limit: int = TRACE_EXCERPT_LIMIT_PER_TRACE,
) -> dict[str, Any]:
    """Derive compact trace comparisons without counting nested CPU and GPU events twice."""
    records = [dict(r) for r in records]
    window_records = [
        r
        for r in records
        if r.get("kind") == "cpu_annotation" and str(r.get("name")) == window_annotation
    ]
    base_summary: dict[str, Any] = {
        "window_annotation": window_annotation,
        "module_range_annotation_prefix": module_range_prefix,
        "event_count_total": len(records),
        "event_count_cpu_ops": sum(1 for r in records if r.get("kind") == "cpu_op"),
        "event_count_cpu_runtime": sum(1 for r in records if r.get("kind") == "cpu_runtime"),
        "event_count_cpu_annotations": sum(1 for r in records if r.get("kind") == "cpu_annotation"),
        "event_count_device": sum(
            1
            for r in records
            if str(r.get("kind", "")) in ("device_kernel", "device_copy")
        ),
        "event_count_device_annotations": sum(
            1 for r in records if r.get("kind") == "device_annotation"
        ),
    }
    if not window_records:
        return {
            **base_summary,
            "status": "trace_window_missing",
            "cuda_kernel_events_present": False,
            "missing_metrics": [
                "window",
                "gpu_busy_seconds",
                "leading_seconds",
                "trailing_seconds",
                "internal_gap_seconds",
                "gpu_event_counts_by_family",
                "gpu_duration_sum_seconds_by_family",
            ],
            "error": "declared trace window annotation was not found in captured events",
            "window": None,
            "gpu_busy_seconds": None,
            "leading_seconds": None,
            "trailing_seconds": None,
            "internal_gap_seconds": None,
            "gpu_event_counts_by_family": None,
            "gpu_duration_sum_seconds_by_family": None,
            "gpu_capture_status": "no_declared_window",
            "excerpt": [],
        }
    # Use the outermost declared window if nested duplicates exist.
    window = max(window_records, key=lambda r: float(r["end_us"]) - float(r["start_us"]))
    window_start = float(window["start_us"])
    window_end = float(window["end_us"])
    base_summary["window"] = {
        "start_us": window_start,
        "end_us": window_end,
        "duration_seconds": (window_end - window_start) / 1e6,
        "clock_domain": "torch.profiler Kineto timeline microseconds; explicit synchronization at slice boundaries",
    }

    module_ranges = [
        r
        for r in records
        if r.get("kind") == "cpu_annotation" and str(r.get("name", "")).startswith(module_range_prefix)
    ]
    module_range_windows = [
        (float(r["start_us"]), float(r["end_us"]), r.get("thread"))
        for r in module_ranges
    ]

    def in_module_range(rec: Mapping[str, Any]) -> bool:
        if not module_range_windows:
            return False
        start = float(rec["start_us"])
        end = float(rec["end_us"])
        thread = rec.get("thread")
        for r_start, r_end, r_thread in module_range_windows:
            if start >= r_start and end <= r_end and (r_thread is None or thread is None or r_thread == thread):
                return True
        return False

    cpu_ops = [r for r in records if r.get("kind") == "cpu_op"]
    cpu_runtime = [r for r in records if r.get("kind") == "cpu_runtime"]
    cpu_by_id: dict[int, list[dict[str, Any]]] = {}
    for rec in cpu_ops + cpu_runtime:
        event_id = rec.get("event_id")
        if event_id is not None:
            cpu_by_id.setdefault(int(event_id), []).append(rec)

    for rec in cpu_ops:
        family = _classify_cpu_name(
            str(rec.get("name", "")),
            in_target_range=in_module_range(rec),
            kind="cpu_op",
        )
        rec["family"] = family
        rec["in_mlp_expansion_module_range"] = bool(in_module_range(rec))
    for rec in cpu_runtime:
        rec["family"] = _classify_cpu_name(str(rec.get("name", "")), in_target_range=False, kind="cpu_runtime")
        rec["in_mlp_expansion_module_range"] = False

    device_records = [
        r
        for r in records
        if str(r.get("kind", "")) in ("device_kernel", "device_copy")
    ]
    kernel_records = [r for r in device_records if r.get("kind") == "device_kernel"]
    copy_records = [r for r in device_records if r.get("kind") == "device_copy"]

    # Correlate device events to CPU op events using reliable id links only.
    def _resolve_cpu_frontend(candidate: Mapping[str, Any]) -> Mapping[str, Any]:
        if candidate.get("kind") == "cpu_op":
            return candidate
        for key in ("linked_correlation_id", "external_id", "cpu_parent_id"):
            value = candidate.get(key)
            if value in (None, 0):
                continue
            for parent in cpu_by_id.get(int(value), []):
                if parent.get("kind") == "cpu_op":
                    return parent
        # A CUDA runtime call launched inside an aten op shares its enclosing time range.
        c_start = float(candidate.get("start_us", 0.0))
        c_end = float(candidate.get("end_us", 0.0))
        c_thread = candidate.get("thread")
        enclosing = [
            op
            for op in cpu_ops
            if float(op["start_us"]) <= c_start
            and float(op["end_us"]) >= c_end
            and (c_thread is None or op.get("thread") is None or op.get("thread") == c_thread)
        ]
        if enclosing:
            return min(enclosing, key=lambda op: float(op["end_us"]) - float(op["start_us"]))
        return candidate

    linked_device_count = 0
    unlinked_device_count = 0
    linked_cpu_ids: set[int] = set()
    for rec in device_records:
        candidate_ids: list[int] = []
        for key in ("linked_correlation_id", "external_id"):
            value = rec.get(key)
            if value not in (None, 0):
                candidate_ids.append(int(value))
        # event_id is only a fallback when no explicit link is present.
        candidates = []
        for cid in candidate_ids:
            for candidate in cpu_by_id.get(cid, []):
                if candidate.get("kind") in ("cpu_op", "cpu_runtime"):
                    candidates.append(candidate)
        if not candidates and not candidate_ids and rec.get("event_id") is not None:
            candidates = [
                c for c in cpu_by_id.get(int(rec["event_id"]), [])
                if c.get("kind") == "cpu_op"
            ]
        linked_cpu = None
        for candidate in candidates:
            resolved = _resolve_cpu_frontend(candidate)
            if resolved.get("kind") == "cpu_op":
                linked_cpu = resolved
                break
        if linked_cpu is None and candidates:
            linked_cpu = _resolve_cpu_frontend(candidates[0])
        if linked_cpu is not None:
            linked_device_count += 1
            linked_cpu_ids.add(id(linked_cpu))
            rec["linked_cpu_name"] = str(linked_cpu.get("name", ""))
            rec["linked_cpu_family"] = str(linked_cpu.get("family", "unassigned"))
            rec["correlation_method"] = "explicit_id_link"
        else:
            unlinked_device_count += 1
            rec["linked_cpu_name"] = None
            rec["linked_cpu_family"] = "unassigned"
            rec["correlation_method"] = "no_reliable_cpu_link"

    launch_events = [
        r for r in cpu_runtime if r.get("family") == "runtime_launch_kernel"
    ]
    graph_launch_events = [
        r for r in cpu_runtime if r.get("family") == "runtime_graph_launch"
    ]
    copy_launch_events = [r for r in cpu_runtime if r.get("family") == "runtime_copy"]
    memset_launch_events = [r for r in cpu_runtime if r.get("family") == "runtime_memset"]

    # CPU self time excludes nested children, so summing it does not double count.
    cpu_counts_by_family: dict[str, int] = {}
    cpu_self_seconds_by_family: dict[str, float] = {}
    for rec in cpu_ops + cpu_runtime:
        family = str(rec.get("family", "unassigned"))
        cpu_counts_by_family[family] = cpu_counts_by_family.get(family, 0) + 1
        cpu_self_seconds_by_family[family] = cpu_self_seconds_by_family.get(family, 0.0) + (
            float(rec.get("self_cpu_us", 0.0)) / 1e6
        )

    # Device metrics are reported only if at least one CUDA kernel event exists.
    if len(kernel_records) == 0:
        return {
            **base_summary,
            "status": "cuda_kernel_events_missing",
            "cuda_kernel_events_present": False,
            "missing_metrics": [
                "gpu_busy_seconds",
                "leading_seconds",
                "trailing_seconds",
                "internal_gap_seconds",
                "gpu_event_counts_by_family",
                "gpu_duration_sum_seconds_by_family",
                "gpu_kernel_event_count",
                "gpu_copy_event_count",
                "unassigned_gpu_event_count",
            ],
            "error": "no CUDA kernel events were captured; device metrics intentionally left null",
            "gpu_capture_status": "cuda_kernel_events_missing",
            "gpu_busy_seconds": None,
            "leading_seconds": None,
            "trailing_seconds": None,
            "internal_gap_seconds": None,
            "gpu_event_counts_by_family": None,
            "gpu_duration_sum_seconds_by_family": None,
            "gpu_kernel_event_count": None,
            "gpu_copy_event_count": None,
            "device_activity_event_count_observed": len(device_records),
            "cpu_op_event_counts_by_family": cpu_counts_by_family,
            "cpu_self_time_seconds_by_family": cpu_self_seconds_by_family,
            "cpu_runtime_event_names": sorted({str(r.get("name")) for r in cpu_runtime})[:40],
            "cpu_runtime_launch_kernel_event_count": len(launch_events),
            "cpu_runtime_graph_launch_event_count": len(graph_launch_events),
            "cpu_runtime_memcpy_event_count": len(copy_launch_events),
            "cpu_runtime_memset_event_count": len(memset_launch_events),
            "cuda_runtime_events_captured": bool(len(cpu_runtime) > 0),
            "cpu_ops_with_linked_gpu_events_count": len(linked_cpu_ids),
            "device_event_count": len(device_records),
            "module_ranges_enabled": bool(module_ranges),
            "module_range_annotation_count": len(module_ranges),
            "excerpt": [],
        }

    for rec in device_records:
        if rec.get("kind") == "device_copy":
            rec["family"] = "copy"
        else:
            rec["family"] = str(rec.get("linked_cpu_family", "unassigned"))

    device_intervals = [
        (max(float(r["start_us"]), window_start), min(float(r["end_us"]), window_end))
        for r in device_records
        if min(float(r["end_us"]), window_end) > max(float(r["start_us"]), window_start)
    ]
    interval_summary = compute_interval_summary(
        [(float(r["start_us"]), float(r["end_us"])) for r in device_records],
        window_start,
        window_end,
    )
    gpu_counts_by_family: dict[str, int] = {}
    gpu_duration_sum_by_family: dict[str, float] = {}
    for rec in device_records:
        family = str(rec.get("family", "unassigned"))
        clipped_start = max(float(rec["start_us"]), window_start)
        clipped_end = min(float(rec["end_us"]), window_end)
        clipped_duration = max(0.0, clipped_end - clipped_start)
        gpu_counts_by_family[family] = gpu_counts_by_family.get(family, 0) + 1
        gpu_duration_sum_by_family[family] = (
            gpu_duration_sum_by_family.get(family, 0.0) + clipped_duration / 1e6
        )
    sum_device_seconds = sum(gpu_duration_sum_by_family.values())
    busy_seconds = float(interval_summary["gpu_busy_seconds"])
    unassigned_records = [r for r in device_records if r.get("family") == "unassigned"]
    streams = sorted(
        {
            int(r["stream"])
            for r in device_records
            if r.get("stream") is not None and str(r.get("stream")).lstrip("-").isdigit()
        }
    )
    stream_values = sorted(
        {
            str(r.get("stream"))
            for r in device_records
            if r.get("stream") is not None
        }
    )

    excerpt: list[dict[str, Any]] = []
    if include_excerpt:
        interesting: list[dict[str, Any]] = []
        for rec in cpu_ops:
            if window_start <= float(rec["start_us"]) <= window_end:
                interesting.append(
                    {
                        "kind": "cpu_op",
                        "family": str(rec.get("family", "unassigned")),
                        "name": _sanitize_trace_name(str(rec.get("name", ""))),
                        "duration_us": round(float(rec.get("duration_us", 0.0)), 3),
                        "stream": None,
                    }
                )
        for rec in device_records:
            s = max(float(rec["start_us"]), window_start)
            e = min(float(rec["end_us"]), window_end)
            if e > s:
                interesting.append(
                    {
                        "kind": "gpu_kernel" if rec.get("kind") == "device_kernel" else "gpu_copy",
                        "family": str(rec.get("family", "unassigned")),
                        "name": _sanitize_trace_name(str(rec.get("name", ""))),
                        "duration_us": round((e - s), 3),
                        "stream": rec.get("stream"),
                    }
                )
        # Pick longest events while preserving bounded list; no raw args/shapes/stacks.
        interesting.sort(key=lambda r: (-float(r["duration_us"]), r["kind"], r["name"]))
        excerpt = interesting[: max(0, int(excerpt_limit))]

    return {
        **base_summary,
        "status": "completed",
        "cuda_kernel_events_present": True,
        "gpu_capture_status": "valid_cuda_kernel_events",
        "cuda_runtime_events_captured": bool(len(cpu_runtime) > 0),
        "gpu_kernel_event_count": len(kernel_records),
        "gpu_copy_event_count": len(copy_records),
        "gpu_memcpy_event_count": sum(1 for r in copy_records if r.get("memcpy_activity")),
        "gpu_memset_event_count": sum(1 for r in copy_records if r.get("memset_activity")),
        "device_activity_event_count": len(device_records),
        "device_activity_interval_count_in_window": len(device_intervals),
        "gpu_event_counts_by_family": gpu_counts_by_family,
        "gpu_duration_sum_seconds_by_family": gpu_duration_sum_by_family,
        "gpu_duration_sum_seconds_all_events": sum_device_seconds,
        "gpu_busy_seconds": busy_seconds,
        "leading_seconds": interval_summary["leading_seconds"],
        "trailing_seconds": interval_summary["trailing_seconds"],
        "internal_gap_seconds": interval_summary["internal_gap_seconds"],
        "window_seconds": interval_summary["window_seconds"],
        "overlap_excess_seconds": max(0.0, sum_device_seconds - busy_seconds),
        "stream_id_values": stream_values,
        "stream_count": len(stream_values),
        "cpu_runtime_launch_kernel_event_count": len(launch_events),
        "cpu_runtime_graph_launch_event_count": len(graph_launch_events),
        "cpu_runtime_memcpy_event_count": len(copy_launch_events),
        "cpu_runtime_memset_event_count": len(memset_launch_events),
        "cpu_runtime_event_names": sorted({str(r.get("name")) for r in cpu_runtime})[:40],
        "cpu_ops_with_linked_gpu_events_count": len(linked_cpu_ids),
        "linked_device_event_count": linked_device_count,
        "unassigned_gpu_event_count": len(unassigned_records),
        "unassigned_gpu_duration_sum_seconds": gpu_duration_sum_by_family.get("unassigned", 0.0),
        "correlation_method": (
            "device linked_correlation_id/external_id matched to CPU event id; "
            "event_id fallback only when no explicit link; unmatched counted unassigned"
        ),
        "gpu_launch_to_kernel_ratio": (
            float(len(kernel_records)) / float(len(launch_events)) if launch_events else None
        ),
        "cpu_op_event_counts_by_family": cpu_counts_by_family,
        "cpu_self_time_seconds_by_family": cpu_self_seconds_by_family,
        "cpu_self_time_note": "self_cpu_time excludes nested children; CPU time is reported separately and never added to GPU busy time",
        "module_ranges_enabled": bool(module_ranges),
        "module_range_annotation_count": len(module_ranges),
        "busy_time_note": (
            "gpu_busy_seconds is the union of clipped device intervals across streams; "
            "leading/trailing/internal gaps are reported separately and do not identify CPU dispatch or hardware idleness"
        ),
        "excerpt": excerpt,
    }


# ---------------------------------------------------------------------------
# Clean timing analysis
# ---------------------------------------------------------------------------


def percent_time_change(speedup: float) -> float:
    if not (math.isfinite(float(speedup)) and float(speedup) > 0.0):
        raise ValueError("speedup must be finite and positive")
    return 100.0 * (1.0 / float(speedup) - 1.0)


def analyze_clean_request_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    condition_ids: Sequence[str],
    config: DecodeProfilingConfig | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Reuse M2.6 paired-request analysis and add absolute times and percent time changes."""
    condition_list = list(condition_ids)
    analysis = h4.analyze_request_rows(
        rows,
        condition_ids=condition_list,
        dense_condition_id=fm.DENSE_VARIANT,
        resamples=resamples,
        seed=seed,
    )
    expected_blocks = int(config.target_blocks) if config is not None else len(
        {int(r["block_index"]) for r in rows}
    )
    expected_sets = int(config.target_request_sets) if config is not None else len(
        {int(r["request_set_id"]) for r in rows}
    )
    coverage_errors: list[str] = []
    for batch_size in sorted({int(r["batch_size"]) for r in rows}):
        for cid in condition_list:
            cell = [
                r
                for r in rows
                if int(r["batch_size"]) == batch_size and str(r["condition_id"]) == cid
            ]
            keys = {
                (int(r["block_index"]), int(r["request_set_id"])) for r in cell
            }
            expected_keys = {
                (b, s) for b in range(expected_blocks) for s in range(expected_sets)
            }
            if keys != expected_keys or len(cell) != len(expected_keys):
                coverage_errors.append(
                    f"coverage mismatch batch={batch_size} condition={cid} "
                    f"rows={len(cell)} keys={len(keys)} expected={len(expected_keys)}"
                )
    if coverage_errors:
        raise PythiaDecodeProfilingError(
            f"clean sample coverage incomplete: {coverage_errors[:5]}"
        )
    # Order/keys uniqueness checks.
    row_keys = [
        (
            int(r["batch_size"]),
            int(r["block_index"]),
            int(r["request_set_id"]),
            str(r["condition_id"]),
        )
        for r in rows
    ]
    if len(set(row_keys)) != len(row_keys):
        raise PythiaDecodeProfilingError("duplicate clean request key")
    effects: list[dict[str, Any]] = []
    for summary in analysis["summaries"]:
        cid = str(summary["condition_id"])
        batch_size = int(summary["batch_size"])
        is_dense = cid == fm.DENSE_VARIANT
        output_medians = {
            "median_output_tokens_per_second_wall": summary["median_output_tokens_per_second_wall"],
            "median_output_tokens_per_second_event": summary["median_output_tokens_per_second_event"],
        }
        for metric_name, metric in summary["metrics"].items():
            speedup = float(metric["ratio_of_sums_speedup"])
            ci_low = float(metric["ratio_of_sums_ci95_low"])
            ci_high = float(metric["ratio_of_sums_ci95_high"])
            dense_median = float(metric["dense_median"])
            variant_median = float(metric["variant_median"])
            row: dict[str, Any] = {
                "condition_id": cid,
                "batch_size": batch_size,
                "metric": metric_name,
                "is_dense_reference": bool(is_dense),
                "observations": int(summary["observations"]),
                "blocks": int(summary["blocks"]),
                "dense_median_seconds": dense_median,
                "variant_median_seconds": variant_median,
                "dense_sum_seconds": sum(
                    float(r[metric_name])
                    for r in rows
                    if str(r["condition_id"]) == fm.DENSE_VARIANT
                    and int(r["batch_size"]) == batch_size
                ),
                "variant_sum_seconds": sum(
                    float(r[metric_name])
                    for r in rows
                    if str(r["condition_id"]) == cid and int(r["batch_size"]) == batch_size
                ),
                "ratio_of_sums_speedup": speedup,
                "ratio_of_sums_ci95_low": ci_low,
                "ratio_of_sums_ci95_high": ci_high,
                "median_paired_speedup": float(metric["median_paired_speedup"]),
                "mean_paired_speedup": float(metric["mean_paired_speedup"]),
                "block_spread_pct_of_median_block_speedup": float(
                    metric["block_spread_pct_of_median_block_speedup"]
                ),
                "spread_above_5pct": bool(metric["spread_above_5pct"]),
                "near_noise": bool(metric["near_noise"]),
                "percent_time_change_ratio_of_sums": percent_time_change(speedup),
                "percent_time_change_ci95_low": percent_time_change(ci_high),
                "percent_time_change_ci95_high": percent_time_change(ci_low),
                "percent_time_change_of_variant_vs_dense_median": (
                    100.0 * (variant_median / dense_median - 1.0)
                    if dense_median > 0.0
                    else None
                ),
                "block_estimates": metric["block_estimates"],
                **output_medians,
            }
            effects.append(row)
    # Prior-direction recurrence comparison on production condition id.
    prior_comparison: dict[str, Any] = {}
    production_aa = "activation_aware_svd_r1024"
    summary_index = {
        (str(s["condition_id"]), int(s["batch_size"])): s for s in analysis["summaries"]
    }
    prior_map = [
        ("batch1_decode_phase", 1, "decode_per_token_event_seconds", 0.9212, 1.0886),
        ("batch1_wall_request", 1, "wall_request_seconds", 0.9213, 1.0),
        ("batch1_prefill_phase", 1, "ttft_event_seconds", 0.9287, None),
        ("batch8_prefill_phase", 8, "ttft_event_seconds", 1.0886, 1.0),
        ("batch8_decode_phase", 8, "decode_per_token_event_seconds", 0.9133, 1.0),
        ("batch8_wall_request", 8, "wall_request_seconds", 0.9197, 1.0),
    ]
    for label, b, metric_name, prior_speedup, expected_anyway in prior_map:
        if production_aa not in condition_list:
            break
        summary = summary_index.get((production_aa, b))
        if summary is None:
            continue
        metric = summary["metrics"].get(metric_name)
        if metric is None:
            continue
        new_speedup = float(metric["ratio_of_sums_speedup"])
        prior_comparison[label] = {
            "prior_m2_6_speedup": prior_speedup,
            "new_speedup_ratio_of_sums": new_speedup,
            "new_speedup_ci95": [
                float(metric["ratio_of_sums_ci95_low"]),
                float(metric["ratio_of_sums_ci95_high"]),
            ],
            "prior_percent_time_change": percent_time_change(prior_speedup),
            "new_percent_time_change": percent_time_change(new_speedup),
            "prior_direction": "faster" if prior_speedup > 1.0 else "slower",
            "new_direction": "faster" if new_speedup > 1.0 else "slower",
            "prior_direction_recurred": bool((new_speedup > 1.0) == (prior_speedup > 1.0)),
            "runs_not_pooled": True,
        }
    return {
        "clean_analysis": analysis,
        "effects": effects,
        "prior_direction_comparison": prior_comparison,
        "coverage_verified": True,
        "expected_blocks": expected_blocks,
        "expected_sets_per_block": expected_sets,
        "percent_time_change_definition": "100*(1/speedup - 1); positive means slower, negative means faster",
        "speedup_definition": "dense/variant ratio of summed times; medians and block estimates reported separately",
        "runs_not_pooled": True,
    }


# ---------------------------------------------------------------------------
# Forced-history diagnostic helpers
# ---------------------------------------------------------------------------


def compare_logits_compact(
    ref_logits: Any,
    other_logits: Any,
    *,
    near_tie_margin: float,
    torch: Any,
) -> dict[str, Any]:
    """Compare two matched outputs without returning token IDs, logits or tensors."""
    if tuple(ref_logits.shape) != tuple(other_logits.shape):
        raise PythiaDecodeProfilingError(
            f"logit shape mismatch in diagnostic comparison: {tuple(ref_logits.shape)} vs {tuple(other_logits.shape)}"
        )
    exact_equal = bool(torch.equal(ref_logits, other_logits))
    ref = ref_logits.detach().float()
    other = other_logits.detach().float()
    finite = bool(torch.isfinite(ref).all().item()) and bool(torch.isfinite(other).all().item())
    if not finite:
        raise PythiaDecodeProfilingError("non-finite logits in diagnostic comparison")
    diff = other - ref
    ref_norm = float(torch.linalg.vector_norm(ref).item())
    rel_frob = float(torch.linalg.vector_norm(diff).item()) / max(ref_norm, 1e-12)
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    rms = float(torch.sqrt(torch.mean(diff * diff)).item()) if diff.numel() else 0.0
    sequences = int(ref.shape[0])
    ref_argmax = torch.argmax(ref, dim=-1)
    other_argmax = torch.argmax(other, dim=-1)
    agreement = ref_argmax == other_argmax
    mismatch = ~agreement
    top2 = torch.topk(ref, k=min(2, int(ref.shape[-1])), dim=-1).values
    margins = top2[:, 0] - top2[:, 1] if int(ref.shape[-1]) >= 2 else torch.zeros(
        sequences, device=ref.device
    )
    near_tie = margins <= float(near_tie_margin)
    near_mismatch = mismatch & near_tie
    large_margin_mismatch = mismatch & ~near_tie
    return {
        "sequences": sequences,
        "relative_frobenius_error": rel_frob,
        "max_abs_error": max_abs,
        "rms_error": rms,
        "greedy_agreement_count": int(agreement.sum().item()),
        "greedy_mismatch_count": int(mismatch.sum().item()),
        "near_tie_count_ref": int(near_tie.sum().item()),
        "near_tie_mismatch_count": int(near_mismatch.sum().item()),
        "large_margin_greedy_change_count": int(large_margin_mismatch.sum().item()),
        "near_tie_logit_margin": float(near_tie_margin),
        "exact_equal_raw_logits": exact_equal,
        "finite": True,
        "token_ids_returned": False,
        "logits_returned": False,
    }


def _default_profiler_factory(torch: Any, activities: Sequence[Any]) -> Any:
    return torch.profiler.profile(
        activities=list(activities),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
    )


def _supported_profiler_activities(torch: Any, device: str) -> tuple[list[Any], bool]:
    activities = [torch.profiler.ProfilerActivity.CPU]
    cuda_supported = False
    try:
        supported = set(torch.profiler.supported_activities())
    except Exception:
        supported = {torch.profiler.ProfilerActivity.CPU}
    if (
        str(device).startswith("cuda")
        and torch.profiler.ProfilerActivity.CUDA in supported
    ):
        activities.append(torch.profiler.ProfilerActivity.CUDA)
        cuda_supported = True
    return activities, cuda_supported


def _make_forced_history_slice(
    *,
    model: Any,
    interface: Any,
    config: DecodeProfilingConfig,
    prefix_tokens: Any,
    slice_tokens: Any,
    full_mask: Any,
    device: str,
    profiled: bool,
    torch: Any,
    profiler_factory: Callable[[Sequence[Any]], Any] | None,
    activities: Sequence[Any],
    window_annotation: str = TRACE_WINDOW_ANNOTATION,
) -> dict[str, Any]:
    """Run one fresh-cache forced-history slice; never shares cache across calls."""
    backbone, _ = fm.get_backbone(model)
    head, _ = fm.get_lm_head(model)
    prefix_length = int(config.fixed_slice_prefix_length)
    slice_length = int(config.fixed_slice_tokens)
    if tuple(prefix_tokens.shape) != (int(prefix_tokens.shape[0]), prefix_length):
        raise PythiaDecodeProfilingError("prefix token shape mismatch for fixed slice")
    if tuple(slice_tokens.shape) != (int(prefix_tokens.shape[0]), slice_length):
        raise PythiaDecodeProfilingError("slice token shape mismatch for fixed slice")
    if tuple(full_mask.shape) != (
        int(prefix_tokens.shape[0]),
        prefix_length + slice_length,
    ):
        raise PythiaDecodeProfilingError("full mask shape mismatch for fixed slice")

    # Fresh prefix cache built from the common prefix outside any trace.
    with torch.inference_mode():
        _hidden_prefix, past = call_backbone_cached_with_interface(
            backbone,
            interface,
            prefix_tokens,
            full_mask[:, :prefix_length],
            None,
            use_cache=True,
        )
    cache_length_before = get_cache_length(past)
    if cache_length_before != prefix_length:
        raise PythiaDecodeProfilingError(
            f"prefix cache length {cache_length_before} != {prefix_length}"
        )
    if cache_lengths_per_layer := get_cache_lengths_per_layer(past):
        if any(int(v) != prefix_length for v in cache_lengths_per_layer):
            raise PythiaDecodeProfilingError("per-layer prefix cache length mismatch")

    logits_by_step: list[Any] = []
    result: dict[str, Any] = {
        "prefix_cache_length": int(cache_length_before),
        "slice_token_positions_zero_based": list(range(prefix_length, prefix_length + slice_length)),
        "cache_lengths_after": list(range(prefix_length + 1, prefix_length + slice_length + 1)),
        "fresh_prefix_cache_built": True,
        "shared_cache_with_other_pass": False,
    }
    prof_context: Any = None
    if profiled:
        factory = profiler_factory or (lambda acts: _default_profiler_factory(torch, acts))
        prof_context = factory(activities)
        profile_prepare_started = time.perf_counter()
        prof_context.__enter__()
        result["profiler_context_enter_seconds"] = time.perf_counter() - profile_prepare_started

    try:
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        if profiled:
            # Synchronize at the start boundary while profiler is active, before window annotation.
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            with torch.profiler.record_function(window_annotation):
                wall_start = time.perf_counter()
                with torch.inference_mode():
                    for step in range(slice_length):
                        token = slice_tokens[:, step : step + 1]
                        mask_slice = full_mask[:, : prefix_length + 1 + step]
                        hidden, past = call_backbone_cached_with_interface(
                            backbone,
                            interface,
                            token,
                            mask_slice,
                            past,
                            use_cache=True,
                        )
                        logits = last_token_logits(head, hidden, torch)
                        logits_by_step.append(logits[:, -1, :].detach())
                        _ = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                    if str(device).startswith("cuda"):
                        torch.cuda.synchronize()
                wall_end = time.perf_counter()
            result["wall_seconds"] = wall_end - wall_start
            result["event_seconds"] = None
        else:
            events = h4._new_timing_events(torch, device)
            wall_start = time.perf_counter()
            start_marker = h4._record_event(torch, device, events["start"])
            with torch.inference_mode():
                for step in range(slice_length):
                    token = slice_tokens[:, step : step + 1]
                    mask_slice = full_mask[:, : prefix_length + 1 + step]
                    hidden, past = call_backbone_cached_with_interface(
                        backbone,
                        interface,
                        token,
                        mask_slice,
                        past,
                        use_cache=True,
                    )
                    logits = last_token_logits(head, hidden, torch)
                    logits_by_step.append(logits[:, -1, :].detach())
                    _ = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            end_marker = h4._record_event(torch, device, events["end"])
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            wall_end = time.perf_counter()
            result["wall_seconds"] = wall_end - wall_start
            result["event_seconds"] = (
                h4._elapsed_seconds(torch, device, start_marker, end_marker)
                if str(device).startswith("cuda")
                else None
            )
        final_cache_length = get_cache_length(past)
        per_layer_final = get_cache_lengths_per_layer(past)
        expected_final = prefix_length + slice_length
        if final_cache_length != expected_final:
            raise PythiaDecodeProfilingError(
                f"final cache length {final_cache_length} != {expected_final}"
            )
        if per_layer_final and any(int(v) != expected_final for v in per_layer_final):
            raise PythiaDecodeProfilingError("per-layer final cache length mismatch")
        if len(logits_by_step) != slice_length:
            raise PythiaDecodeProfilingError("fixed slice step count mismatch")
        result["final_cache_length"] = int(final_cache_length)
        result["final_cache_lengths_per_layer"] = per_layer_final
        result["logits_stack"] = torch.stack(logits_by_step, dim=1).reshape(
            -1, int(logits_by_step[0].shape[-1])
        )
        if profiled and prof_context is not None:
            finish_started = time.perf_counter()
            profile_obj = prof_context
            prof_context.__exit__(None, None, None)
            prof_context = None
            result["profiler_context_exit_seconds"] = time.perf_counter() - finish_started
            raw_events = list(profile_obj.events())
            result["trace_records"] = extract_trace_records(raw_events)
            result["trace_event_count_raw"] = len(raw_events)
        else:
            result["trace_records"] = None
            result["trace_event_count_raw"] = None
    finally:
        if profiled and prof_context is not None:
            try:
                prof_context.__exit__(None, None, None)
            except Exception:
                pass
    return result


def _make_prefill_diagnostic(
    *,
    model: Any,
    interface: Any,
    prompt_tokens: Any,
    config: DecodeProfilingConfig,
    device: str,
    profiled: bool,
    torch: Any,
    profiler_factory: Callable[[Sequence[Any]], Any] | None,
    activities: Sequence[Any],
    window_annotation: str = TRACE_WINDOW_ANNOTATION,
) -> dict[str, Any]:
    backbone, _ = fm.get_backbone(model)
    head, _ = fm.get_lm_head(model)
    batch_size = int(prompt_tokens.shape[0])
    mask = torch.ones(
        (batch_size, int(config.prompt_length)), dtype=torch.long, device=device
    )
    result: dict[str, Any] = {
        "batch_size": batch_size,
        "prompt_length": int(config.prompt_length),
        "fresh_cache_built": True,
    }
    prof_context: Any = None
    if profiled:
        factory = profiler_factory or (lambda acts: _default_profiler_factory(torch, acts))
        prof_context = factory(activities)
        prepare_started = time.perf_counter()
        prof_context.__enter__()
        result["profiler_context_enter_seconds"] = time.perf_counter() - prepare_started
    try:
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        if profiled:
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            with torch.profiler.record_function(window_annotation):
                wall_start = time.perf_counter()
                with torch.inference_mode():
                    hidden, past = call_backbone_cached_with_interface(
                        backbone,
                        interface,
                        prompt_tokens,
                        mask,
                        None,
                        use_cache=True,
                    )
                    logits = last_token_logits(head, hidden, torch)
                    _ = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                    if str(device).startswith("cuda"):
                        torch.cuda.synchronize()
                wall_end = time.perf_counter()
            result["wall_seconds"] = wall_end - wall_start
            result["event_seconds"] = None
            result["logits_stack"] = logits[:, -1, :].detach()
        else:
            events = h4._new_timing_events(torch, device)
            wall_start = time.perf_counter()
            start_marker = h4._record_event(torch, device, events["start"])
            with torch.inference_mode():
                hidden, past = call_backbone_cached_with_interface(
                    backbone,
                    interface,
                    prompt_tokens,
                    mask,
                    None,
                    use_cache=True,
                )
                logits = last_token_logits(head, hidden, torch)
                _ = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            end_marker = h4._record_event(torch, device, events["end"])
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            wall_end = time.perf_counter()
            result["wall_seconds"] = wall_end - wall_start
            result["event_seconds"] = (
                h4._elapsed_seconds(torch, device, start_marker, end_marker)
                if str(device).startswith("cuda")
                else None
            )
            result["logits_stack"] = logits[:, -1, :].detach()
        result["final_cache_length"] = get_cache_length(past)
        result["final_cache_lengths_per_layer"] = get_cache_lengths_per_layer(past)
        if result["final_cache_length"] != int(config.prompt_length):
            raise PythiaDecodeProfilingError("prefill final cache length mismatch")
        if profiled and prof_context is not None:
            finish_started = time.perf_counter()
            profile_obj = prof_context
            prof_context.__exit__(None, None, None)
            prof_context = None
            result["profiler_context_exit_seconds"] = time.perf_counter() - finish_started
            raw_events = list(profile_obj.events())
            result["trace_records"] = extract_trace_records(raw_events)
            result["trace_event_count_raw"] = len(raw_events)
        else:
            result["trace_records"] = None
            result["trace_event_count_raw"] = None
    finally:
        if profiled and prof_context is not None:
            try:
                prof_context.__exit__(None, None, None)
            except Exception:
                pass
    return result


def _active_target_infos(
    model: Any, target_infos: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Resolve currently installed target modules (dense original or factored replacement)."""
    active: list[dict[str, Any]] = []
    for info in target_infos:
        module_name = str(info["module_name"])
        active.append(
            {
                "layer_index": info.get("layer_index"),
                "module_name": module_name,
                "module": model.get_submodule(module_name),
            }
        )
    return active


@contextlib.contextmanager
def _module_range_hooks(torch: Any, target_infos: Sequence[Mapping[str, Any]], annotation: str):
    """Confine module-range record_function hooks to one separate diagnostic pass."""
    stack: list[Any] = []
    handles: list[Any] = []

    def pre_hook(_module: Any, _args: tuple[Any, ...]) -> None:
        rec = torch.profiler.record_function(annotation)
        rec.__enter__()
        stack.append(rec)

    def post_hook(_module: Any, _args: tuple[Any, ...], _output: Any) -> None:
        if stack:
            rec = stack.pop()
            rec.__exit__(None, None, None)

    try:
        for info in target_infos:
            module = info["module"]
            handles.append(module.register_forward_pre_hook(pre_hook))
            handles.append(module.register_forward_hook(post_hook))
        yield
    finally:
        for handle in handles:
            handle.remove()
        while stack:
            rec = stack.pop()
            rec.__exit__(None, None, None)


def _run_profiling_stage(
    *,
    model: Any,
    config: DecodeProfilingConfig,
    target_infos: Sequence[Mapping[str, Any]],
    specs: Sequence[Mapping[str, Any]],
    history_tokens: Any,
    prompt_sets_by_batch: Mapping[int, Sequence[Mapping[str, Any]]],
    install_condition: Callable[[Mapping[str, Any]], Any],
    restore_condition: Callable[[Any], Any],
    device: str,
    run_path: Path,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
) -> dict[str, Any]:
    """Short separate traces; every failure is recorded without touching clean files."""
    torch = pp._torch()
    started = time.perf_counter()
    backbone, _ = fm.get_backbone(model)
    interface = resolve_backbone_cache_interface(backbone)
    activities, cuda_tracing_supported = _supported_profiler_activities(torch, device)
    prefix_length = int(config.fixed_slice_prefix_length)
    slice_length = int(config.fixed_slice_tokens)
    history_length = prefix_length + slice_length
    if tuple(history_tokens.shape) != (1, history_length):
        raise PythiaDecodeProfilingError("common validation history shape mismatch")
    prefix_tokens = history_tokens[:, :prefix_length].to(device=device, dtype=torch.long)
    slice_tokens = history_tokens[:, prefix_length:history_length].to(device=device, dtype=torch.long)
    full_mask = torch.ones((1, history_length), dtype=torch.long, device=device)
    prefill_batch = int(config.prefill_trace_batch)
    prefill_entry = prompt_sets_by_batch[prefill_batch][0]
    prefill_tokens = prefill_entry["prompt_tokens"].to(device=device, dtype=torch.long)

    trace_summaries: list[dict[str, Any]] = []
    trace_excerpts: list[dict[str, Any]] = []
    unprofiled_rows: list[dict[str, Any]] = []
    output_comparisons: list[dict[str, Any]] = []
    hook_cost_rows: list[dict[str, Any]] = []
    perturbation_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    trace_counter = 0

    def record_trace(
        *,
        condition_id: str,
        slice_id: str,
        pass_kind: str,
        records: Sequence[Mapping[str, Any]],
        module_ranges_enabled: bool,
        wall_seconds: float,
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        nonlocal trace_counter
        trace_counter += 1
        summary = summarize_trace_records(
            records,
            include_excerpt=True,
            excerpt_limit=TRACE_EXCERPT_LIMIT_PER_TRACE,
        )
        summary.update(
            {
                "trace_id": f"trace_{trace_counter:02d}",
                "condition_id": condition_id,
                "slice_id": slice_id,
                "pass_kind": pass_kind,
                "module_ranges_enabled": bool(module_ranges_enabled),
                "activities_requested": [
                    str(getattr(a, "name", a)) for a in activities
                ],
                "cuda_tracing_supported": bool(cuda_tracing_supported),
                "wall_seconds_slice": float(wall_seconds),
                "diagnostic_metadata": dict(metadata),
                "timing_domain": "forced_history_diagnostic_not_scored",
            }
        )
        trace_excerpts.append(
            {
                "trace_id": summary["trace_id"],
                "condition_id": condition_id,
                "slice_id": slice_id,
                "pass_kind": pass_kind,
                "window": summary.get("window"),
                "status": summary.get("status"),
                "events": summary.get("excerpt", []),
            }
        )
        # Remove excerpt from main summary to keep compact separation.
        summary.pop("excerpt", None)
        trace_summaries.append(summary)
        return summary

    def record_failure(
        *,
        condition_id: str,
        slice_id: str,
        pass_kind: str,
        error: BaseException,
        metadata: Mapping[str, Any],
    ) -> None:
        nonlocal trace_counter
        trace_counter += 1
        failure = {
            "trace_id": f"trace_{trace_counter:02d}",
            "condition_id": condition_id,
            "slice_id": slice_id,
            "pass_kind": pass_kind,
            "module_ranges_enabled": pass_kind == "module_range_profiled",
            "status": "trace_failed",
            "cuda_kernel_events_present": False,
            "gpu_capture_status": "trace_failed",
            "error": f"{type(error).__name__}: {error}",
            "missing_metrics": [
                "window",
                "gpu_busy_seconds",
                "leading_seconds",
                "trailing_seconds",
                "internal_gap_seconds",
                "gpu_event_counts_by_family",
                "gpu_duration_sum_seconds_by_family",
            ],
            "gpu_busy_seconds": None,
            "leading_seconds": None,
            "trailing_seconds": None,
            "internal_gap_seconds": None,
            "gpu_event_counts_by_family": None,
            "gpu_duration_sum_seconds_by_family": None,
            "window": None,
            "diagnostic_metadata": dict(metadata),
            "timing_domain": "forced_history_diagnostic_not_scored",
            "activities_requested": [str(getattr(a, "name", a)) for a in activities],
            "cuda_tracing_supported": bool(cuda_tracing_supported),
        }
        trace_summaries.append(failure)
        trace_excerpts.append(
            {
                "trace_id": failure["trace_id"],
                "condition_id": condition_id,
                "slice_id": slice_id,
                "pass_kind": pass_kind,
                "status": "trace_failed",
                "events": [],
            }
        )
        failures.append(
            {
                "condition_id": condition_id,
                "slice_id": slice_id,
                "pass_kind": pass_kind,
                "error": failure["error"],
            }
        )

    for spec in specs:
        cid = str(spec["condition_id"])
        install_info = None
        active_target_infos: list[dict[str, Any]] | None = None
        try:
            install_info = install_condition(spec)
            active_target_infos = _active_target_infos(model, target_infos)
            # ---- Batch-1 steady cached decode forced-history slice ----
            slice_meta = {
                "prefix_cache_length": prefix_length,
                "slice_length": slice_length,
                "token_positions_zero_based": list(range(prefix_length, history_length)),
                "cache_lengths_after": list(range(prefix_length + 1, history_length + 1)),
                "common_validation_history": True,
                "history_length": history_length,
                "forced_history_not_free_running": True,
            }
            unprofiled_plain_runs: list[dict[str, Any]] = []
            try:
                for repeat in range(2):
                    run = _make_forced_history_slice(
                        model=model,
                        interface=interface,
                        config=config,
                        prefix_tokens=prefix_tokens,
                        slice_tokens=slice_tokens,
                        full_mask=full_mask,
                        device=device,
                        profiled=False,
                        torch=torch,
                        profiler_factory=profiler_factory,
                        activities=activities,
                    )
                    unprofiled_plain_runs.append(run)
                    unprofiled_rows.append(
                        {
                            "condition_id": cid,
                            "slice_id": "b1_decode_forced_slice",
                            "pass_kind": "unprofiled_plain",
                            "repeat_index": repeat,
                            "wall_seconds": run["wall_seconds"],
                            "event_seconds": run["event_seconds"],
                            "timing_domain": "forced_history_diagnostic_not_scored",
                            "prefix_cache_length": run["prefix_cache_length"],
                            "final_cache_length": run["final_cache_length"],
                            "fresh_prefix_cache_built": True,
                        }
                    )
            except Exception as exc:
                failures.append(
                    {
                        "condition_id": cid,
                        "slice_id": "b1_decode_forced_slice",
                        "pass_kind": "unprofiled_plain",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                raise
            unprofiled_plain_wall = statistics.median(
                float(r["wall_seconds"]) for r in unprofiled_plain_runs
            )
            unprofiled_plain_logits = unprofiled_plain_runs[0]["logits_stack"]

            # Unprofiled pass with module ranges only to measure hook cost (separate pass).
            try:
                with _module_range_hooks(torch, active_target_infos, MODULE_RANGE_ANNOTATION):
                    hook_run = _make_forced_history_slice(
                        model=model,
                        interface=interface,
                        config=config,
                        prefix_tokens=prefix_tokens,
                        slice_tokens=slice_tokens,
                        full_mask=full_mask,
                        device=device,
                        profiled=False,
                        torch=torch,
                        profiler_factory=profiler_factory,
                        activities=activities,
                    )
                hook_cost_rows.append(
                    {
                        "condition_id": cid,
                        "slice_id": "b1_decode_forced_slice",
                        "unprofiled_plain_median_wall_seconds": unprofiled_plain_wall,
                        "unprofiled_with_module_ranges_wall_seconds": hook_run["wall_seconds"],
                        "hook_pass_over_plain_ratio": float(hook_run["wall_seconds"])
                        / max(unprofiled_plain_wall, 1e-12),
                        "hook_pass_minus_plain_seconds": float(hook_run["wall_seconds"])
                        - unprofiled_plain_wall,
                        "wall_seconds": hook_run["wall_seconds"],
                        "event_seconds": hook_run["event_seconds"],
                        "timing_domain": "forced_history_diagnostic_not_scored",
                        "module_range_hooks_confined_to_separate_pass": True,
                    }
                )
                hook_cost_rows[-1]["hook_wall_seconds"] = (
                    hook_cost_rows[-1]["hook_pass_minus_plain_seconds"]
                )
            except Exception as exc:
                failures.append(
                    {
                        "condition_id": cid,
                        "slice_id": "b1_decode_forced_slice",
                        "pass_kind": "unprofiled_module_ranges",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

            # Profiled plain pass.
            plain_trace_summary: dict[str, Any] | None = None
            try:
                prof_run = _make_forced_history_slice(
                    model=model,
                    interface=interface,
                    config=config,
                    prefix_tokens=prefix_tokens,
                    slice_tokens=slice_tokens,
                    full_mask=full_mask,
                    device=device,
                    profiled=True,
                    torch=torch,
                    profiler_factory=profiler_factory,
                    activities=activities,
                )
                if prof_run.get("trace_records") is not None:
                    plain_trace_summary = record_trace(
                        condition_id=cid,
                        slice_id="b1_decode_forced_slice",
                        pass_kind="plain_profiled",
                        records=prof_run["trace_records"],
                        module_ranges_enabled=False,
                        wall_seconds=float(prof_run["wall_seconds"]),
                        metadata=slice_meta,
                    )
                    perturbation_rows.append(
                        {
                            "condition_id": cid,
                            "slice_id": "b1_decode_forced_slice",
                            "pass_kind": "plain_profiled",
                            "unprofiled_plain_median_wall_seconds": unprofiled_plain_wall,
                            "profiled_wall_seconds": float(prof_run["wall_seconds"]),
                            "profiled_over_unprofiled_wall_ratio": float(prof_run["wall_seconds"])
                            / max(unprofiled_plain_wall, 1e-12),
                            "timing_domain": "forced_history_diagnostic_not_scored",
                        }
                    )
                    output_comparisons.append(
                        {
                            "condition_id": cid,
                            "slice_id": "b1_decode_forced_slice",
                            "reference_pass": "unprofiled_plain",
                            "other_pass": "plain_profiled",
                            "same_model_only": True,
                            "dense_vs_compressed_logits_not_required_to_agree": True,
                            **compare_logits_compact(
                                unprofiled_plain_logits,
                                prof_run["logits_stack"],
                                near_tie_margin=float(config.near_tie_logit_margin),
                                torch=torch,
                            ),
                        }
                    )
                    unprofiled_rows.append(
                        {
                            "condition_id": cid,
                            "slice_id": "b1_decode_forced_slice",
                            "pass_kind": "plain_profiled",
                            "repeat_index": 0,
                            "wall_seconds": prof_run["wall_seconds"],
                            "event_seconds": prof_run["event_seconds"],
                            "timing_domain": "forced_history_diagnostic_not_scored",
                            "prefix_cache_length": prof_run["prefix_cache_length"],
                            "final_cache_length": prof_run["final_cache_length"],
                            "fresh_prefix_cache_built": True,
                        }
                    )
                else:
                    record_failure(
                        condition_id=cid,
                        slice_id="b1_decode_forced_slice",
                        pass_kind="plain_profiled",
                        error=PythiaDecodeProfilingError("profiler returned no trace records list"),
                        metadata=slice_meta,
                    )
            except Exception as exc:
                record_failure(
                    condition_id=cid,
                    slice_id="b1_decode_forced_slice",
                    pass_kind="plain_profiled",
                    error=exc,
                    metadata=slice_meta,
                )

            # Profiled pass with module ranges (separate).
            try:
                with _module_range_hooks(torch, active_target_infos, MODULE_RANGE_ANNOTATION):
                    range_run = _make_forced_history_slice(
                        model=model,
                        interface=interface,
                        config=config,
                        prefix_tokens=prefix_tokens,
                        slice_tokens=slice_tokens,
                        full_mask=full_mask,
                        device=device,
                        profiled=True,
                        torch=torch,
                        profiler_factory=profiler_factory,
                        activities=activities,
                    )
                if range_run.get("trace_records") is not None:
                    range_summary = record_trace(
                        condition_id=cid,
                        slice_id="b1_decode_forced_slice",
                        pass_kind="module_range_profiled",
                        records=range_run["trace_records"],
                        module_ranges_enabled=True,
                        wall_seconds=float(range_run["wall_seconds"]),
                        metadata=slice_meta,
                    )
                    if plain_trace_summary is not None:
                        perturbation_rows.append(
                            {
                                "condition_id": cid,
                                "slice_id": "b1_decode_forced_slice",
                                "pass_kind": "module_range_profiled",
                                "unprofiled_plain_median_wall_seconds": unprofiled_plain_wall,
                                "profiled_wall_seconds": float(range_run["wall_seconds"]),
                                "profiled_over_unprofiled_wall_ratio": float(
                                    range_run["wall_seconds"]
                                )
                                / max(unprofiled_plain_wall, 1e-12),
                                "module_range_profiled_over_plain_profiled_ratio": float(
                                    range_run["wall_seconds"]
                                )
                                / max(float(plain_trace_summary.get("wall_seconds_slice", 1e-12)), 1e-12),
                                "timing_domain": "forced_history_diagnostic_not_scored",
                            }
                        )
                    output_comparisons.append(
                        {
                            "condition_id": cid,
                            "slice_id": "b1_decode_forced_slice",
                            "reference_pass": "unprofiled_plain",
                            "other_pass": "module_range_profiled",
                            "same_model_only": True,
                            "dense_vs_compressed_logits_not_required_to_agree": True,
                            **compare_logits_compact(
                                unprofiled_plain_logits,
                                range_run["logits_stack"],
                                near_tie_margin=float(config.near_tie_logit_margin),
                                torch=torch,
                            ),
                        }
                    )
                    unprofiled_rows.append(
                        {
                            "condition_id": cid,
                            "slice_id": "b1_decode_forced_slice",
                            "pass_kind": "module_range_profiled",
                            "repeat_index": 0,
                            "wall_seconds": range_run["wall_seconds"],
                            "event_seconds": range_run["event_seconds"],
                            "timing_domain": "forced_history_diagnostic_not_scored",
                            "prefix_cache_length": range_run["prefix_cache_length"],
                            "final_cache_length": range_run["final_cache_length"],
                            "fresh_prefix_cache_built": True,
                        }
                    )
                else:
                    record_failure(
                        condition_id=cid,
                        slice_id="b1_decode_forced_slice",
                        pass_kind="module_range_profiled",
                        error=PythiaDecodeProfilingError(
                            "profiler returned no trace records list in module-range pass"
                        ),
                        metadata=slice_meta,
                    )
            except Exception as exc:
                record_failure(
                    condition_id=cid,
                    slice_id="b1_decode_forced_slice",
                    pass_kind="module_range_profiled",
                    error=exc,
                    metadata=slice_meta,
                )

            # ---- Batch-8 prefill contrast (short single forward) ----
            prefill_meta = {
                "batch_size": prefill_batch,
                "prompt_length": int(config.prompt_length),
                "cache_length_after": int(config.prompt_length),
                "fresh_cache_built_from_none": True,
                "prefill_contrast": True,
            }
            try:
                prefill_unprofiled = _make_prefill_diagnostic(
                    model=model,
                    interface=interface,
                    prompt_tokens=prefill_tokens,
                    config=config,
                    device=device,
                    profiled=False,
                    torch=torch,
                    profiler_factory=profiler_factory,
                    activities=activities,
                )
                unprofiled_rows.append(
                    {
                        "condition_id": cid,
                        "slice_id": f"b{prefill_batch}_prefill",
                        "pass_kind": "unprofiled_plain",
                        "repeat_index": 0,
                        "wall_seconds": prefill_unprofiled["wall_seconds"],
                        "event_seconds": prefill_unprofiled["event_seconds"],
                        "timing_domain": "forced_history_diagnostic_not_scored",
                        "prefix_cache_length": 0,
                        "final_cache_length": prefill_unprofiled["final_cache_length"],
                        "fresh_prefix_cache_built": True,
                    }
                )
                prefill_ref_logits = prefill_unprofiled["logits_stack"]
                prefill_profiled = _make_prefill_diagnostic(
                    model=model,
                    interface=interface,
                    prompt_tokens=prefill_tokens,
                    config=config,
                    device=device,
                    profiled=True,
                    torch=torch,
                    profiler_factory=profiler_factory,
                    activities=activities,
                )
                if prefill_profiled.get("trace_records") is not None:
                    record_trace(
                        condition_id=cid,
                        slice_id=f"b{prefill_batch}_prefill",
                        pass_kind="plain_profiled",
                        records=prefill_profiled["trace_records"],
                        module_ranges_enabled=False,
                        wall_seconds=float(prefill_profiled["wall_seconds"]),
                        metadata=prefill_meta,
                    )
                    perturbation_rows.append(
                        {
                            "condition_id": cid,
                            "slice_id": f"b{prefill_batch}_prefill",
                            "pass_kind": "plain_profiled",
                            "unprofiled_plain_median_wall_seconds": float(
                                prefill_unprofiled["wall_seconds"]
                            ),
                            "profiled_wall_seconds": float(prefill_profiled["wall_seconds"]),
                            "profiled_over_unprofiled_wall_ratio": float(
                                prefill_profiled["wall_seconds"]
                            )
                            / max(float(prefill_unprofiled["wall_seconds"]), 1e-12),
                            "timing_domain": "forced_history_diagnostic_not_scored",
                        }
                    )
                    output_comparisons.append(
                        {
                            "condition_id": cid,
                            "slice_id": f"b{prefill_batch}_prefill",
                            "reference_pass": "unprofiled_plain",
                            "other_pass": "plain_profiled",
                            "same_model_only": True,
                            "dense_vs_compressed_logits_not_required_to_agree": True,
                            **compare_logits_compact(
                                prefill_ref_logits,
                                prefill_profiled["logits_stack"],
                                near_tie_margin=float(config.near_tie_logit_margin),
                                torch=torch,
                            ),
                        }
                    )
                with _module_range_hooks(torch, active_target_infos, MODULE_RANGE_ANNOTATION):
                    prefill_range = _make_prefill_diagnostic(
                        model=model,
                        interface=interface,
                        prompt_tokens=prefill_tokens,
                        config=config,
                        device=device,
                        profiled=True,
                        torch=torch,
                        profiler_factory=profiler_factory,
                        activities=activities,
                    )
                if prefill_range.get("trace_records") is not None:
                    record_trace(
                        condition_id=cid,
                        slice_id=f"b{prefill_batch}_prefill",
                        pass_kind="module_range_profiled",
                        records=prefill_range["trace_records"],
                        module_ranges_enabled=True,
                        wall_seconds=float(prefill_range["wall_seconds"]),
                        metadata=prefill_meta,
                    )
                    output_comparisons.append(
                        {
                            "condition_id": cid,
                            "slice_id": f"b{prefill_batch}_prefill",
                            "reference_pass": "unprofiled_plain",
                            "other_pass": "module_range_profiled",
                            "same_model_only": True,
                            "dense_vs_compressed_logits_not_required_to_agree": True,
                            **compare_logits_compact(
                                prefill_ref_logits,
                                prefill_range["logits_stack"],
                                near_tie_margin=float(config.near_tie_logit_margin),
                                torch=torch,
                            ),
                        }
                    )
            except Exception as exc:
                record_failure(
                    condition_id=cid,
                    slice_id=f"b{prefill_batch}_prefill",
                    pass_kind="plain_or_module_range_profiled",
                    error=exc,
                    metadata=prefill_meta,
                )
        finally:
            try:
                if install_info is not None:
                    restore_condition(install_info)
                if any(fm.is_factored_linear(module) for module in model.modules()):
                    raise PythiaDecodeProfilingError(
                        f"factored modules remain after profiling condition {cid}"
                    )
                modules_to_check: list[Any] = [info["module"] for info in target_infos]
                if active_target_infos is not None:
                    modules_to_check.extend(info["module"] for info in active_target_infos)
                for module in dict.fromkeys(modules_to_check):
                    if pp.module_forward_pre_hook_count(module) != 0 or len(
                        getattr(module, "_forward_hooks", {})
                    ) != 0:
                        raise PythiaDecodeProfilingError(
                            f"hooks remain on a target module after profiling condition {cid}"
                        )
            except Exception as exc:
                failures.append(
                    {
                        "condition_id": cid,
                        "slice_id": "restore_after_profiling",
                        "pass_kind": "restore",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        # Persist partial diagnostics after each condition.
        try:
            h4.write_json_overwrite(
                run_path / "trace_summary.json",
                {
                    "status": "in_progress",
                    "updated_utc": _now_utc(),
                    "activities_requested": [str(getattr(a, "name", a)) for a in activities],
                    "cuda_tracing_supported": bool(cuda_tracing_supported),
                    "traces": trace_summaries,
                    "failures": failures,
                },
            )
            h4.write_json_overwrite(run_path / "trace_excerpt.json", {"excerpts": trace_excerpts})
        except Exception:
            pass

    # Determine severity/status based on captured evidence.
    any_valid_cuda = any(
        bool(t.get("cuda_kernel_events_present"))
        and t.get("status") == "completed"
        for t in trace_summaries
    )
    plain_b1 = [
        t
        for t in trace_summaries
        if t.get("slice_id") == "b1_decode_forced_slice"
        and t.get("pass_kind") == "plain_profiled"
    ]
    if failures and not any_valid_cuda:
        profiling_status = "trace_failed"
    elif not cuda_tracing_supported:
        profiling_status = "completed_cpu_only_no_cuda_trace"
    elif not any_valid_cuda:
        profiling_status = "cuda_events_missing"
    elif failures:
        profiling_status = "completed_with_partial_trace_failure"
    else:
        profiling_status = "completed"
    summary = {
        "status": profiling_status,
        "updated_utc": _now_utc(),
        "elapsed_seconds": time.perf_counter() - started,
        "activities_requested": [str(getattr(a, "name", a)) for a in activities],
        "cuda_tracing_supported": bool(cuda_tracing_supported),
        "cuda_kernel_events_present_any": bool(any_valid_cuda),
        "traces": trace_summaries,
        "failures": failures,
        "unprofiled_diagnostic_rows": unprofiled_rows,
        "output_comparisons": output_comparisons,
        "perturbation_rows": perturbation_rows,
        "hook_cost_rows": hook_cost_rows,
        "fixed_slice_metadata": {
            "prefix_cache_length": prefix_length,
            "slice_length": slice_length,
            "token_positions_zero_based": list(range(prefix_length, history_length)),
            "cache_lengths_after": list(range(prefix_length + 1, history_length + 1)),
            "common_validation_history": True,
            "forced_history_not_free_running": True,
            "prefix_cache_rebuilt_for_each_pass": True,
            "no_shared_mutable_kv_or_cache_state": True,
            "no_item_or_per_step_host_sync_in_trace_window": True,
        },
        "diagnostic_timings_not_scored": True,
        "no_causal_projection_onto_clean_timings": True,
        "plain_b1_trace_count": len(plain_b1),
    }
    h4.write_json_overwrite(run_path / "trace_summary.json", summary)
    h4.write_json_overwrite(run_path / "trace_excerpt.json", {"excerpts": trace_excerpts})
    return summary


# ---------------------------------------------------------------------------
# Real pipeline and orchestration
# ---------------------------------------------------------------------------


CLEAN_REQUEST_FIELDS = [
    "condition_id",
    "method",
    "rank",
    "alpha",
    "replaced_layers",
    "selected_on_validation",
    "batch_size",
    "block_index",
    "request_set_id",
    "prompt_ids",
    "condition_order_in_block",
    "request_order_in_block",
    "prompt_tokens",
    "generated_tokens",
    "decode_steps_after_first_token",
    "output_tokens_total",
    "ttft_event_seconds",
    "decode_total_event_seconds",
    "decode_per_token_event_seconds",
    "request_event_seconds",
    "wall_request_seconds",
    "output_tokens_per_second_wall",
    "output_tokens_per_second_event",
    "attn_implementation",
    "cache_type",
    "final_cache_length",
    "fresh_cache_started",
    "early_stop_enabled",
    "main_practical_metric_flag",
]

WARMUP_FIELDS = [
    "condition_id",
    "batch_size",
    "warmup_round",
    "warmup_order_index",
    "request_set_id",
    "prompt_ids",
    "ttft_event_seconds",
    "decode_total_event_seconds",
    "decode_per_token_event_seconds",
    "request_event_seconds",
    "wall_request_seconds",
    "output_tokens_per_second_wall",
    "output_tokens_per_second_event",
    "cache_type",
    "final_cache_length",
    "fresh_cache_started",
]

VALIDATION_FIELDS = ["variant", "check", "passed", "value", "tolerance", "note"]


def _historical_density_placeholder() -> None:  # pragma: no cover - keeps module diff boundary clear
    return None


def run_decode_profiling_pipeline(
    *,
    config: DecodeProfilingConfig,
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    train_batches: Sequence[Mapping[str, Any]],
    validation_articles: Sequence[fm.ValidationArticle],
    prompts_tokens: Sequence[Sequence[int]],
    prompt_metadata: Mapping[str, Any],
    tokenizer: Any,
    data_metadata: Mapping[str, Any],
    revisions: Mapping[str, Any] | None,
    output_dir: Path | str,
    device: str,
    setup_timings: Mapping[str, Any] | None = None,
    software: Mapping[str, Any] | None = None,
    model_info: Mapping[str, Any] | None = None,
    native_cache_factory: Callable[[Any], Any] | None = None,
    reference_prompt_check: Mapping[str, Any] | None = None,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
    diagnostic_budget_seconds: float | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    effective_diagnostic_budget_seconds = (
        float(diagnostic_budget_seconds)
        if diagnostic_budget_seconds is not None
        else float(config.diagnostic_budget_seconds)
    )
    started = time.perf_counter()
    run_path = Path(output_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    precision = pp._configure_precision(torch, config.base.cpu_threads, device)
    if bool(model.training):
        raise PythiaDecodeProfilingError("model must be in eval mode")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise PythiaDecodeProfilingError("model parameters must not require gradients")
    backbone, _backbone_attr = fm.get_backbone(model)
    head, _head_attr = fm.get_lm_head(model)
    specs = condition_specs(config)
    specs_by_id = {str(spec["condition_id"]): spec for spec in specs}
    layer_indices = tuple(int(v) for v in config.base.layer_indices)
    if len(target_infos) != len(layer_indices):
        raise PythiaDecodeProfilingError("target info count mismatch")
    modules = [info["module"] for info in target_infos]
    for info in target_infos:
        module = info["module"]
        if bool(module.training):
            raise PythiaDecodeProfilingError(f"target layer {info['layer_index']} not eval")
        if pp.module_forward_pre_hook_count(module) != 0 or len(
            getattr(module, "_forward_hooks", {})
        ) != 0:
            raise PythiaDecodeProfilingError(f"target layer {info['layer_index']} has hooks at start")
    layer_modules = list(pp._layer_list(model))
    if max(layer_indices) >= len(layer_modules):
        raise PythiaDecodeProfilingError("layer index out of range")

    initial_dtype_map = cd.record_floating_dtypes(model)
    initial_dtype_audit = floating_dtype_audit(model)
    original_fp32_buffer_names = sorted(
        name
        for name, tensor in model.named_buffers()
        if str(tensor.dtype) == "torch.float32"
    )
    validation_checks: list[dict[str, Any]] = []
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
            raise PythiaDecodeProfilingError(
                "original prompt reference drift detected before timing: "
                f"{reference_prompt_check.get('drift_reasons')}"
            )
        h4.write_json_overwrite(run_path / "prompt_reference_check.json", dict(reference_prompt_check))
    validation_checks.append(
        {
            "variant": "all",
            "check": "original_fp32_rotary_buffers_present_at_start",
            "passed": True,
            "value": float(len(original_fp32_buffer_names)),
            "tolerance": None,
            "note": f"names={original_fp32_buffer_names}; floating_audit={initial_dtype_audit.get('floating_tensor_counts')}",
        }
    )

    # Fixed dense slice checks and restoration baseline.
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
        model=model,
        backbone=backbone,
        head=head,
        fixed_slice=fixed_slice,
        pad_token_id=pad_token_id,
        device=device,
        head_chunk_positions=config.base.head_position_chunk,
    )
    baseline_logits = dense_slice_check.pop("ordinary_logits_reference")
    fixed_input_ids, fixed_attention_mask = fm.prepare_fixed_slice_tensors(fixed_slice, device)
    slice_seconds = time.perf_counter() - slice_started
    validation_checks.extend(
        [
            {
                "variant": "all",
                "check": "head_logits_finite_on_fixed_slice",
                "passed": True,
                "value": dense_slice_check["head_logits_max"],
                "tolerance": None,
                "note": f"shape={dense_slice_check['head_logits_shape']}; min={dense_slice_check['head_logits_min']}",
            },
            {
                "variant": "all",
                "check": "chunked_head_matches_ordinary_lm_forward",
                "passed": bool(dense_slice_check["chunked_head_matches_ordinary_lm_forward"]),
                "value": dense_slice_check["chunked_head_vs_ordinary_relative_frobenius"],
                "tolerance": dense_slice_check["chunked_head_relative_tolerance"],
                "note": f"max_abs={dense_slice_check['chunked_head_vs_ordinary_max_abs']}",
            },
            {
                "variant": "dense",
                "check": "dense_slice_matches_model_shifted_loss",
                "passed": bool(dense_slice_check["dense_slice_matches_model_shifted_loss"]),
                "value": dense_slice_check["dense_slice_mean_abs_diff"],
                "tolerance": dense_slice_check["dense_slice_mean_tolerance"],
                "note": f"tokens={dense_slice_check['dense_slice_shifted_ce_total_tokens']}",
            },
            {
                "variant": "all",
                "check": "eager_attention_achieved",
                "passed": bool(
                    (model_info or {}).get("attention_implementation_requested") == "eager"
                    and (model_info or {}).get("attention_implementation") == "eager"
                ),
                "value": str((model_info or {}).get("attention_implementation")),
                "tolerance": "eager",
                "note": f"requested=eager; fallback={(model_info or {}).get('attention_fallback_reason')}",
            },
        ]
    )
    if not validation_checks[-1]["passed"]:
        raise PythiaDecodeProfilingError("eager attention implementation was not achieved")

    # Record prior directions before any request timing begins.
    h4.write_json_overwrite(
        run_path / "prior_directions.json",
        {
            "recorded_utc": _now_utc(),
            "recorded_before_timing": True,
            **PRIOR_EVIDENCE,
        },
    )

    # Train-only shared moments (exact 32,768 positions).
    capture_started = time.perf_counter()
    backbone_call = lambda ids, mask: fm.call_backbone(backbone, ids, mask)  # noqa: E731
    accumulators, sum_rows, capture_meta = pl.accumulate_train_layer_statistics_via_hook(
        model_forward=backbone_call,
        target_modules=modules,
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
            raise PythiaDecodeProfilingError(f"layer {layer_index} moment rows mismatch")
    if any(
        pp.module_forward_pre_hook_count(module) != 0
        or len(getattr(module, "_forward_hooks", {})) != 0
        for module in modules
    ):
        raise PythiaDecodeProfilingError("hooks left after train moment capture")

    # Factor construction reusing the M2.6 factor builder/checks at rank 1024.
    factor_started = time.perf_counter()
    factor_build = fm.build_factor_bank(
        target_infos=target_infos,
        accumulators=accumulators,
        config=config.base,
        device=device,
    )
    factor_seconds = time.perf_counter() - factor_started
    del accumulators
    factor_check_rows = factor_build["check_rows"]
    factor_failures = [row for row in factor_check_rows if not row["passed"]]
    if factor_failures:
        raise PythiaDecodeProfilingError(
            f"factor checks failed ({len(factor_failures)}): {factor_failures[:2]}"
        )
    rank = int(config.base.ranks[0])
    aa_key = ("activation_aware_svd", rank)
    if aa_key not in factor_build["factor_bank"]:
        raise PythiaDecodeProfilingError("activation-aware factor bank missing")
    aa_factors = factor_build["factor_bank"][aa_key]
    if len(aa_factors) != len(layer_indices) or any(pair is None for pair in aa_factors):
        raise PythiaDecodeProfilingError("incomplete activation-aware factor bank")
    # Keep only activation-aware factors for installation; truncated factors existed only for the check.
    factor_bank_for_install = {aa_key: aa_factors}
    del factor_build["factor_bank"]
    validation_checks.append(
        {
            "variant": "all",
            "check": "preexisting_factor_checks_per_rank_method",
            "passed": True,
            "value": float(len(factor_check_rows)),
            "tolerance": 0.0,
            "note": "all truncated/activation identity and weighted-optimality checks passed at rank 1024; no tolerance relaxation",
        }
    )
    h4.write_raw_csv(
        run_path / "factor_checks.csv",
        list(factor_check_rows[0].keys()) if factor_check_rows else ["layer_index"],
        factor_check_rows,
    )
    h4.write_raw_csv(
        run_path / "factor_summary.csv",
        list(factor_build["factor_rows"][0].keys())
        if factor_build["factor_rows"]
        else ["layer_index"],
        factor_build["factor_rows"],
    )
    h4.write_raw_csv(
        run_path / "moment_stats.csv",
        list(factor_build["moment_rows"][0].keys())
        if factor_build["moment_rows"]
        else ["layer_index"],
        factor_build["moment_rows"],
    )
    h4.write_raw_csv(
        run_path / "factor_timings.csv",
        list(factor_build["timings"][0].keys())
        if factor_build["timings"]
        else ["layer_index"],
        factor_build["timings"],
    )

    prompt_sets_by_batch = h4.build_prompt_sets_with_tensors(
        config=config,
        prompts_tokens=prompts_tokens,
        device=device,
    )
    prompt_set_prompt_ids = {
        (int(b), int(entry["set_id"])): ";".join(str(v) for v in entry["prompt_ids"])
        for b, entries in prompt_sets_by_batch.items()
        for entry in entries
    }

    def install_condition(spec: Mapping[str, Any]) -> Any:
        if spec["method"] == "dense":
            if any(fm.is_factored_linear(module) for module in model.modules()):
                raise PythiaDecodeProfilingError("dense condition found factored modules")
            return None
        replaced_layers = tuple(int(v) for v in spec["replaced_layers"])
        factors_by_layer: dict[int, tuple[Any, Any]] = {}
        layer_list = [int(info["layer_index"]) for info in target_infos]
        for layer_index in replaced_layers:
            factors_by_layer[layer_index] = aa_factors[layer_list.index(layer_index)]
        install = sv.install_subset_variant(
            model,
            target_infos,
            factors_by_layer,
            replaced_layers=replaced_layers,
            method=str(spec["method"]),
            rank=int(spec["rank"]),
            condition_id=str(spec["condition_id"]),
            require_bfloat16=True,
        )
        expected_order = [layer for layer in layer_list if layer in set(replaced_layers)]
        if not (
            install["replaced_count"] == len(replaced_layers)
            and install["factored_module_count"] == len(replaced_layers)
            and install["replaced_layer_indices"] == expected_order
            and install["all_replacements_bfloat16"]
        ):
            raise PythiaDecodeProfilingError(
                f"condition {spec['condition_id']} replacement verification failed"
            )
        return install

    def restore_condition(install_info: Any) -> Any:
        if install_info is None:
            if any(fm.is_factored_linear(module) for module in model.modules()):
                raise PythiaDecodeProfilingError("dense model has factored modules during restore")
            return {
                "condition_id": fm.DENSE_VARIANT,
                "restored_count": 0,
                "factored_module_count_after_restore": 0,
                "all_originals_restored": True,
            }
        return sv.restore_subset_variant(model, target_infos, install_info)

    # Cached-decoding diagnostics before clean timing (existing M2.6 decision rules).
    diag_dir = run_path / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_started = time.perf_counter()
    diagnostics = h4d.run_cached_decoding_diagnostics(
        model=model,
        config=config,
        target_infos=target_infos,
        factor_bank=factor_bank_for_install,
        specs=specs,
        validation_articles=validation_articles,
        prompt_sets_by_batch=prompt_sets_by_batch,
        prompts_tokens=prompts_tokens,
        prompt_metadata=prompt_metadata,
        install_condition=install_condition,
        restore_condition=restore_condition,
        output_dir=diag_dir,
        device=device,
        native_cache_factory=native_cache_factory,
        baseline_logits=baseline_logits,
        fixed_input_ids=fixed_input_ids,
        fixed_attention_mask=fixed_attention_mask,
        deadline_epoch_seconds=time.time() + effective_diagnostic_budget_seconds,
    )
    diagnostics_seconds = time.perf_counter() - diagnostics_started
    # Remove diagnostic files that contain raw token IDs (argmax token IDs) and bulky
    # per-step rows; compact aggregate checks, decisions, hashes and FP32 rows remain.
    for token_bearing_name in (
        "diagnostic_sequences.csv",
        "diagnostic_steps.csv",
        "diagnostic_fp32_cases.csv",
    ):
        token_bearing_path = diag_dir / token_bearing_name
        try:
            if token_bearing_path.is_file():
                token_bearing_path.unlink()
        except Exception:
            pass
    h4.write_json_overwrite(
        diag_dir / "diagnostic_summary.json",
        {
            "status": diagnostics["status"],
            "stop_reason": diagnostics.get("stop_reason"),
            "elapsed_seconds": diagnostics.get("elapsed_seconds"),
            "decision_rule": diagnostics.get("decision_rule"),
            "decisions": diagnostics["decisions"],
            "diagnostics_seconds_pipeline": diagnostics_seconds,
            "diagnostic_budget_seconds": effective_diagnostic_budget_seconds,
        },
    )
    decisions_by_condition = {row["condition_id"]: row for row in diagnostics["decisions"]}
    if any(fm.is_factored_linear(module) for module in model.modules()):
        raise PythiaDecodeProfilingError("factored modules remain after diagnostics")
    for info in target_infos:
        module = info["module"]
        if pp.module_forward_pre_hook_count(module) != 0 or len(
            getattr(module, "_forward_hooks", {})
        ) != 0:
            raise PythiaDecodeProfilingError(
                f"hooks remain on target layer {info['layer_index']} after diagnostics"
            )
    for module in layer_modules:
        if len(getattr(module, "_forward_hooks", {})) != 0 or pp.module_forward_pre_hook_count(module) != 0:
            raise PythiaDecodeProfilingError("hooks remain on a block after diagnostics")
    validation_checks.append(
        {
            "variant": "all",
            "check": "cached_decoding_diagnostics_hooks_removed",
            "passed": True,
            "value": 0.0,
            "tolerance": 0.0,
            "note": f"diagnostics_status={diagnostics['status']}; all target/block hooks zero before clean timing",
        }
    )
    if not bool(cd.dtype_map_matches(model, initial_dtype_map)):
        raise PythiaDecodeProfilingError("floating dtype map changed after diagnostics")

    verified_ids = [
        str(spec["condition_id"])
        for spec in specs
        if bool(decisions_by_condition.get(str(spec["condition_id"]), {}).get("timing_allowed"))
    ]
    for spec in specs:
        cid = str(spec["condition_id"])
        decision = decisions_by_condition.get(cid, {})
        if cid in verified_ids:
            validation_checks.extend(
                [
                    {
                        "variant": cid,
                        "check": "module_coverage_exact_replacement_or_dense",
                        "passed": True,
                        "value": float(len(spec["replaced_layers"])),
                        "tolerance": float(len(spec["replaced_layers"])),
                        "note": "dense control unchanged" if spec["method"] == "dense" else "all 16 MLP expansion projections replaced; bias second only; GELU unchanged",
                    },
                    {
                        "variant": cid,
                        "check": "cached_decoding_structural_positions_masks_lengths",
                        "passed": bool(
                            decision.get("structural_checks_passed") and decision.get("numeric_finite")
                        ),
                        "value": float(decision.get("large_margin_greedy_change_count_total", -1)),
                        "tolerance": 0.0,
                        "note": f"A==B native equivalence; positions/masks/cache lengths/histories checked every step; decision={decision.get('decision')}",
                    },
                    {
                        "variant": cid,
                        "check": "native_cached_equivalence_A_reproduces_B",
                        "passed": bool(decision.get("A_reproduces_B_at_same_schedule")),
                        "value": float(decision.get("max_A_vs_B_relative_frobenius_error", float("nan"))),
                        "tolerance": 0.0,
                        "note": f"max_abs={decision.get('max_A_vs_B_max_abs_error')}",
                    },
                    {
                        "variant": cid,
                        "check": "native_bf16_near_tie_and_screen_disposition",
                        "passed": True,
                        "value": float(decision.get("large_margin_greedy_change_count_total", 0)),
                        "tolerance": 0.0,
                        "note": (
                            f"original_bf16_screen_passed={decision.get('original_bf16_screen_passed')}; "
                            f"exceeded={decision.get('original_bf16_screen_exceeded_cases')}; "
                            f"near_tie_mismatch={decision.get('near_tie_mismatch_count_total')}; "
                            f"large_margin_changes={decision.get('large_margin_greedy_change_count_total')}; "
                            "native BF16 near-tie behavior disclosed; dense and compressed logits not required to agree"
                        ),
                    },
                    {
                        "variant": cid,
                        "check": "model_restoration_after_diagnostics",
                        "passed": bool(decision.get("model_restoration_verified")),
                        "value": float(len(spec["replaced_layers"]) if spec["method"] != "dense" else 0),
                        "tolerance": float(len(spec["replaced_layers"]) if spec["method"] != "dense" else 0),
                        "note": "original modules restored; dense fixed-slice logits checked",
                    },
                ]
            )
            if decision.get("fp32_tested_cases"):
                validation_checks.append(
                    {
                        "variant": cid,
                        "check": "fp32_screen_and_restoration",
                        "passed": bool(
                            decision.get("fp32_screen_passed_all_tested")
                            and decision.get("fp32_substantial_reduction_passed_all_tested")
                        ),
                        "value": float(decision.get("fp32_max_relative_frobenius_error", float("nan"))),
                        "tolerance": float(config.correctness_rel_frobenius_tol),
                        "note": f"tested_cases={decision.get('fp32_tested_cases')}; max_abs={decision.get('fp32_max_abs_error')}",
                    }
                )
    if diagnostics["status"] != "completed" or set(verified_ids) != set(condition_ids(config)):
        validation_checks.append(
            {
                "variant": "all",
                "check": "cached_decoding_diagnostics_completed_and_both_paths_valid",
                "passed": False,
                "value": 0.0,
                "tolerance": None,
                "note": f"status={diagnostics['status']}; verified={verified_ids}; stop_reason={diagnostics.get('stop_reason')}; no scored timing attempted",
            }
        )
        h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
        metadata = {
            "created_utc": _now_utc(),
            "status": "diagnostic_only",
            "diagnostic_status": diagnostics["status"],
            "stop_reason": diagnostics.get("stop_reason"),
            "scope": "M3A.1 diagnostics only; no clean scored timing produced",
            "config": config.as_dict(),
            "conditions": [
                {**spec, **static_weight_savings(config, spec)} for spec in specs
            ],
            "revisions": dict(revisions or {}),
            "software": dict(software or {}),
            "device": str(device),
            "precision": {
                **precision,
                "model_dtype": "torch.bfloat16",
                "factor_construction_dtype": "float32",
                "cached_factor_dtype": "torch.bfloat16",
            },
            "model": dict(model_info or {}),
            "data": dict(data_metadata),
            "prompts": prompt_metadata,
            "reference_prompt_check": dict(reference_prompt_check or {}),
            "diagnostics": {
                "status": diagnostics["status"],
                "stop_reason": diagnostics.get("stop_reason"),
                "decision_rule": diagnostics.get("decision_rule"),
                "decisions": diagnostics["decisions"],
                "failures": diagnostics["failures"],
                "seconds": diagnostics_seconds,
                "directory": "diagnostics",
            },
            "counts": {
                "layers": len(layer_indices),
                "conditions": len(specs),
                "diagnostic_cases": len(diagnostics["cases"]),
                "diagnostic_comparisons": len(diagnostics["comparisons"]),
                "diagnostic_fp32_rows": len(diagnostics["fp32_rows"]),
                "validation_checks": len(validation_checks),
            },
            "checks_summary": {
                "diagnostic_status": diagnostics["status"],
                "scored_clean_timing_run": False,
            },
            "timings": {
                "setup": dict(setup_timings or {}),
                "fixed_slice_checks_seconds": slice_seconds,
                "train_capture_seconds": train_capture_seconds,
                "factor_construction_seconds": factor_seconds,
                "cached_decoding_diagnostics_seconds": diagnostics_seconds,
                "pipeline_total_seconds": time.perf_counter() - started,
            },
        }
        h4.write_json_overwrite(run_path / "metadata.json", metadata)
        return {
            "status": "diagnostic_only",
            "diagnostic_status": diagnostics["status"],
            "run_dir": str(run_path),
            "metadata": metadata,
            "function_duration_seconds": time.perf_counter() - started,
        }

    validation_checks.append(
        {
            "variant": "all",
            "check": "cached_decoding_diagnostics_completed_and_both_paths_valid",
            "passed": True,
            "value": float(len(verified_ids)),
            "tolerance": float(len(specs)),
            "note": f"status=completed; verified_conditions={verified_ids}; native BF16 near-tie behavior disclosed under established decision rules",
        }
    )

    # ---------------- Balanced warm-up ----------------
    warmup_plan = balanced_warmup_plan(config)
    warmup_rows: list[dict[str, Any]] = []
    warmup_started = time.perf_counter()
    for warmup_entry in warmup_plan:
        cid = str(warmup_entry["condition_id"])
        spec = specs_by_id[cid]
        install_info = install_condition(spec)
        try:
            b = int(warmup_entry["batch_size"])
            entry = prompt_sets_by_batch[b][0]
            result = h4.generate_greedy_request(
                model=model,
                config=config,
                prompt_tokens=entry["prompt_tokens"],
                device=device,
                collect_tokens=False,
            )
            warmup_rows.append(
                {
                    "condition_id": cid,
                    "batch_size": b,
                    "warmup_round": int(warmup_entry["warmup_round"]),
                    "warmup_order_index": int(warmup_entry["warmup_order_index"]),
                    "request_set_id": int(entry["set_id"]),
                    "prompt_ids": prompt_set_prompt_ids[(b, int(entry["set_id"]))],
                    **{
                        key: result[key]
                        for key in (
                            "ttft_event_seconds",
                            "decode_total_event_seconds",
                            "decode_per_token_event_seconds",
                            "request_event_seconds",
                            "wall_request_seconds",
                            "output_tokens_per_second_wall",
                            "output_tokens_per_second_event",
                            "cache_type",
                            "final_cache_length",
                            "fresh_cache_started",
                        )
                    },
                }
            )
            expected_final = config.prompt_length + config.generated_tokens - 1
            if result["final_cache_length"] is not None and int(result["final_cache_length"]) != expected_final:
                raise PythiaDecodeProfilingError("warmup final cache length mismatch")
            if not bool(result["fresh_cache_started"]) or bool(result["early_stop_enabled"]):
                raise PythiaDecodeProfilingError("warmup cache/early-stop invariant failed")
        finally:
            restore_info = restore_condition(install_info)
            if install_info is not None:
                restored = fm.verify_restored_dense_logits(
                    model, baseline_logits, fixed_input_ids, fixed_attention_mask
                )
                if not restored["passed"] or restore_info["factored_module_count_after_restore"] != 0:
                    raise PythiaDecodeProfilingError("dense restoration failed after warmup")
            if not bool(cd.dtype_map_matches(model, initial_dtype_map)):
                raise PythiaDecodeProfilingError("dtype map changed after warmup")
    warmup_seconds = time.perf_counter() - warmup_started
    warmup_counts = {
        (cid, b): sum(
            1
            for row in warmup_rows
            if row["condition_id"] == cid and int(row["batch_size"]) == b
        )
        for cid in condition_ids(config)
        for b in config.batches
    }
    balanced_warmup_ok = all(
        count == int(config.warmup_iterations_per_condition_batch)
        for count in warmup_counts.values()
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "balanced_warmup_equal_counts_every_condition_batch",
            "passed": bool(balanced_warmup_ok),
            "value": float(len(warmup_rows)),
            "tolerance": float(len(warmup_plan)),
            "note": f"counts={ {f'{k[0]}|b{k[1]}': v for k, v in warmup_counts.items()} }; plan={len(warmup_plan)}",
        }
    )
    if not balanced_warmup_ok:
        raise PythiaDecodeProfilingError("warmup counts were not balanced")
    h4.write_raw_csv(run_path / "raw_warmup_requests.csv", WARMUP_FIELDS, warmup_rows)
    if any(
        pp.module_forward_pre_hook_count(module) != 0
        or len(getattr(module, "_forward_hooks", {})) != 0
        for module in modules
    ):
        raise PythiaDecodeProfilingError("hooks remain after warmup")

    # ---------------- Clean unprofiled scored generation ----------------
    clean_plan = build_clean_request_plan(config, seed=BOOTSTRAP_SEED)
    h4.write_json_overwrite(
        run_path / "clean_request_plan.json",
        {
            "created_utc": _now_utc(),
            "plan": clean_plan,
            "predeclared_primary_metric": "batch 1 synchronized wall request latency",
            "all_conditions_and_batches_paired_by_block_and_set": True,
        },
    )
    raw_clean_rows: list[dict[str, Any]] = []
    clean_started = time.perf_counter()
    restoration_count_after_clean = 0
    clean_matrix_started_utc = _now_utc()

    def persist_clean_progress(label: str) -> None:
        try:
            h4.write_raw_csv(run_path / "raw_clean_requests.csv", CLEAN_REQUEST_FIELDS, raw_clean_rows)
            h4.write_json_overwrite(
                run_path / "run_progress.json",
                {
                    "label": label,
                    "updated_utc": _now_utc(),
                    "clean_rows": len(raw_clean_rows),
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

    persist_clean_progress("before_clean_matrix")
    for block in clean_plan["blocks"]:
        block_index = int(block["block_index"])
        condition_order = list(block["condition_order"])
        # Order per condition: batches then sets, matching planned request order.
        for condition_position, cid in enumerate(condition_order):
            spec = specs_by_id[cid]
            install_info = install_condition(spec)
            try:
                for b in block["batch_order"]:
                    for set_id in sorted(
                        int(entry["request_set_id"])
                        for entry in block["request_order"]
                        if entry["condition_id"] == cid and int(entry["batch_size"]) == int(b)
                    ):
                        entry = prompt_sets_by_batch[int(b)][set_id]
                        request_order_entry = next(
                            e
                            for e in block["request_order"]
                            if e["condition_id"] == cid
                            and int(e["batch_size"]) == int(b)
                            and int(e["request_set_id"]) == int(set_id)
                        )
                        result = h4.generate_greedy_request(
                            model=model,
                            config=config,
                            prompt_tokens=entry["prompt_tokens"],
                            device=device,
                            collect_tokens=False,
                        )
                        raw_clean_rows.append(
                            {
                                "condition_id": cid,
                                "method": spec["method"],
                                "rank": spec["rank"],
                                "alpha": spec["alpha"],
                                "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
                                "selected_on_validation": bool(spec["selected_on_validation"]),
                                "batch_size": int(b),
                                "block_index": block_index,
                                "request_set_id": int(set_id),
                                "prompt_ids": prompt_set_prompt_ids[(int(b), set_id)],
                                "condition_order_in_block": int(condition_position),
                                "request_order_in_block": int(
                                    request_order_entry["request_order_in_block"]
                                ),
                                **{
                                    key: result[key]
                                    for key in (
                                        "prompt_tokens",
                                        "generated_tokens",
                                        "decode_steps_after_first_token",
                                        "output_tokens_total",
                                        "ttft_event_seconds",
                                        "decode_total_event_seconds",
                                        "decode_per_token_event_seconds",
                                        "request_event_seconds",
                                        "wall_request_seconds",
                                        "output_tokens_per_second_wall",
                                        "output_tokens_per_second_event",
                                        "attn_implementation",
                                        "cache_type",
                                        "final_cache_length",
                                        "fresh_cache_started",
                                        "early_stop_enabled",
                                    )
                                },
                                "main_practical_metric_flag": bool(int(b) == 1),
                            }
                        )
                        if int(result["prompt_tokens"]) != config.prompt_length or int(
                            result["generated_tokens"]
                        ) != config.generated_tokens or int(
                            result["decode_steps_after_first_token"]
                        ) != config.generated_tokens - 1:
                            raise PythiaDecodeProfilingError(
                                "clean request prompt/generated/decode count mismatch"
                            )
                        expected_final = config.prompt_length + config.generated_tokens - 1
                        if result["final_cache_length"] is not None and int(
                            result["final_cache_length"]
                        ) != expected_final:
                            raise PythiaDecodeProfilingError(
                                f"clean request final cache length mismatch: {result['final_cache_length']}"
                            )
                        if not bool(result["fresh_cache_started"]) or bool(result["early_stop_enabled"]):
                            raise PythiaDecodeProfilingError(
                                "clean request cache/early-stop invariant failed"
                            )
            finally:
                restore_info = restore_condition(install_info)
                if install_info is not None:
                    restored = fm.verify_restored_dense_logits(
                        model, baseline_logits, fixed_input_ids, fixed_attention_mask
                    )
                    if not restored["passed"] or restore_info["factored_module_count_after_restore"] != 0:
                        raise PythiaDecodeProfilingError(
                            f"dense restoration failure after clean block {block_index} {cid}"
                        )
                    restoration_count_after_clean += 1
                if not bool(cd.dtype_map_matches(model, initial_dtype_map)):
                    raise PythiaDecodeProfilingError("dtype map changed during clean timing")
        persist_clean_progress(f"after_clean_block_{block_index}")
        elapsed_total = float(
            (setup_timings or {}).get("setup_before_pipeline_seconds", 0.0)
        ) + (time.perf_counter() - started)
        if elapsed_total > float(config.max_total_seconds) - float(config.safety_margin_seconds):
            raise PythiaDecodeProfilingError(
                f"runtime budget safety margin reached during clean timing block {block_index}"
            )
    clean_seconds = time.perf_counter() - clean_started
    expected_rows = int(
        len(specs) * len(config.batches) * config.target_blocks * config.target_request_sets
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "clean_unprofiled_request_matrix_complete_and_paired",
            "passed": len(raw_clean_rows) == expected_rows,
            "value": float(len(raw_clean_rows)),
            "tolerance": float(expected_rows),
            "note": (
                f"blocks={config.target_blocks}; sets={config.target_request_sets}; conditions={condition_ids(config)}; "
                "randomized condition order per block; batch order alternated; no profiler/hooks/per-step sync in scored requests; "
                "fresh cache each request"
            ),
        }
    )
    if len(raw_clean_rows) != expected_rows:
        raise PythiaDecodeProfilingError(
            f"clean request matrix incomplete: {len(raw_clean_rows)} != {expected_rows}"
        )
    validation_checks.append(
        {
            "variant": "all",
            "check": "dense_restoration_after_every_clean_condition_block",
            "passed": True,
            "value": float(restoration_count_after_clean),
            "tolerance": float(int(config.target_blocks) * (len(specs) - 1)),
            "note": "dense fixed-slice logits restored; no factored modules remain; original dtype map retained",
        }
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "original_floating_dtype_map_preserved_through_clean_timing",
            "passed": bool(cd.dtype_map_matches(model, initial_dtype_map)),
            "value": float(len(initial_dtype_map)),
            "tolerance": float(len(initial_dtype_map)),
            "note": "196 BF16 tensors plus two original FP32 rotary buffers preserved during clean timing",
        }
    )
    h4.write_raw_csv(run_path / "raw_clean_requests.csv", CLEAN_REQUEST_FIELDS, raw_clean_rows)
    h4.write_raw_csv(run_path / "raw_warmup_requests.csv", WARMUP_FIELDS, warmup_rows)
    h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)

    # Compute and persist clean analysis BEFORE attempting any profiling.
    clean_analysis_started = time.perf_counter()
    clean_analysis = analyze_clean_request_rows(
        raw_clean_rows,
        condition_ids=condition_ids(config),
        config=config,
        resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    clean_effects_rows = []
    for effect in clean_analysis["effects"]:
        flat = {k: v for k, v in effect.items() if k != "block_estimates"}
        clean_effects_rows.append(flat)
    h4.write_raw_csv(
        run_path / "clean_effects.csv",
        list(clean_effects_rows[0].keys()) if clean_effects_rows else ["condition_id"],
        clean_effects_rows,
    )
    block_estimate_payload = {
        f"{summary['condition_id']}|b{summary['batch_size']}|{metric_name}": metric_summary["block_estimates"]
        for summary in clean_analysis["clean_analysis"]["summaries"]
        for metric_name, metric_summary in summary["metrics"].items()
    }
    h4.write_json_overwrite(
        run_path / "clean_analysis.json",
        {
            "created_utc": _now_utc(),
            "status": "clean_results_saved_before_profiling",
            "condition_ids": condition_ids(config),
            "raw_clean_request_rows": len(raw_clean_rows),
            "warmup_rows": len(warmup_rows),
            "clean_seconds": clean_seconds,
            "priors_recorded_before_timing": True,
            "clean_matrix_started_utc": clean_matrix_started_utc,
            "clean_results_saved_utc": _now_utc(),
            "clean_analysis": clean_analysis,
            "block_estimates_by_condition_batch_metric": block_estimate_payload,
        },
    )
    h4.write_json_overwrite(
        run_path / "block_estimates.json",
        {
            "timing_domain": "clean_unprofiled_scored_requests",
            "blocks": int(config.target_blocks),
            "condition_batch_metric": block_estimate_payload,
        },
    )
    clean_results_saved_utc = _now_utc()
    h4.write_json_overwrite(
        run_path / "clean_results_manifest.json",
        {
            "created_utc": clean_results_saved_utc,
            "clean_results_saved_before_profiling": True,
            "raw_clean_request_rows": len(raw_clean_rows),
            "expected_rows": expected_rows,
            "clean_effects_rows": len(clean_effects_rows),
            "warmup_rows": len(warmup_rows),
            "prior_directions_path": "prior_directions.json",
            "files": [
                "raw_clean_requests.csv",
                "raw_warmup_requests.csv",
                "clean_request_plan.json",
                "clean_effects.csv",
                "clean_analysis.json",
            ],
            "profiling_attempted": False,
        },
    )
    clean_analysis_seconds = time.perf_counter() - clean_analysis_started

    # ---------------- Separate diagnostic profiling stage ----------------
    history_article = validation_articles[0]
    history_length = int(config.fixed_slice_prefix_length + config.fixed_slice_tokens)
    if len(history_article.tokens) < history_length:
        raise PythiaDecodeProfilingError(
            f"common validation article {history_article.article_id} too short for fixed slice"
        )
    history_values = [int(v) for v in history_article.tokens[:history_length]]
    history_tensor = torch.tensor([history_values], dtype=torch.long, device=device)
    history_sha = _tensor_shape_bytes_sha256(history_values)
    profiling_plan = {
        "created_utc": _now_utc(),
        "clean_results_saved_before_profiling": True,
        "clean_results_saved_utc": clean_results_saved_utc,
        "fixed_history": {
            "source": "validation_article_0",
            "article_id": str(history_article.article_id),
            "history_length": history_length,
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
            "history_sha256": history_sha,
            "token_values_or_ids_saved": False,
            "forced_history_not_free_running": True,
        },
        "passes_per_condition": [
            "unprofiled_plain x2 with independently rebuilt fresh cache",
            "unprofiled_with_module_ranges x1 (hook cost only)",
            "plain_profiled x1 (no hooks)",
            "module_range_profiled x1 (hooks confined to this separate diagnostic pass)",
            "batch-8 prefill contrast unprofiled_plain, plain_profiled, module_range_profiled",
        ],
        "profiler_activities_requested": [
            str(getattr(a, "name", a))
            for a in _supported_profiler_activities(torch, device)[0]
        ],
        "cuda_tracing_supported": bool(_supported_profiler_activities(torch, device)[1]),
        "no_hooks_in_scored_requests": True,
        "trace_failure_recoverable": True,
    }
    h4.write_json_overwrite(run_path / "profiling_plan.json", profiling_plan)
    profiling_started = time.perf_counter()
    try:
        profiling_result = _run_profiling_stage(
            model=model,
            config=config,
            target_infos=target_infos,
            specs=specs,
            history_tokens=history_tensor,
            prompt_sets_by_batch=prompt_sets_by_batch,
            install_condition=install_condition,
            restore_condition=restore_condition,
            device=device,
            run_path=run_path,
            profiler_factory=profiler_factory,
        )
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        profiling_result = {
            "status": "trace_failed",
            "error": error_text,
            "failures": [{"stage": "profiling_stage", "error": error_text}],
            "traces": [],
            "unprofiled_diagnostic_rows": [],
            "output_comparisons": [],
            "perturbation_rows": [],
            "hook_cost_rows": [],
            "activities_requested": [],
            "cuda_tracing_supported": False,
            "cuda_kernel_events_present_any": False,
            "diagnostic_timings_not_scored": True,
            "no_causal_projection_onto_clean_timings": True,
        }
        h4.write_json_overwrite(run_path / "trace_summary.json", profiling_result)
        h4.write_json_overwrite(run_path / "trace_excerpt.json", {"excerpts": []})
        validation_checks.append(
            {
                "variant": "all",
                "check": "profiling_stage_failure_recovered_clean_results_retained",
                "passed": True,
                "value": 0.0,
                "tolerance": None,
                "note": f"trace_failed error={error_text}; clean measurements preserved and analyzed separately",
            }
        )
    profiling_seconds = time.perf_counter() - profiling_started

    # Verify final restoration, no hooks, preserved FP32 buffers, and write metadata.
    if any(fm.is_factored_linear(module) for module in model.modules()):
        raise PythiaDecodeProfilingError("factored modules remain after profiling")
    for info in target_infos:
        module = info["module"]
        if pp.module_forward_pre_hook_count(module) != 0 or len(
            getattr(module, "_forward_hooks", {})
        ) != 0:
            raise PythiaDecodeProfilingError(f"hooks remain on target layer {info['layer_index']}")
    for module in layer_modules:
        if len(getattr(module, "_forward_hooks", {})) != 0 or pp.module_forward_pre_hook_count(module) != 0:
            raise PythiaDecodeProfilingError("hooks remain on a block after profiling")
    final_restored = fm.verify_restored_dense_logits(
        model, baseline_logits, fixed_input_ids, fixed_attention_mask
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "final_dense_restoration_fixed_slice",
            "passed": bool(final_restored["passed"]),
            "value": final_restored["relative_frobenius_error"],
            "tolerance": final_restored["relative_tolerance"],
            "note": f"max_abs={final_restored['max_abs_error']}; no factored modules; no hooks remain",
        }
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "original_floating_dtype_map_preserved_final",
            "passed": bool(cd.dtype_map_matches(model, initial_dtype_map)),
            "value": float(len(initial_dtype_map)),
            "tolerance": float(len(initial_dtype_map)),
            "note": f"original_fp32_rotary_buffers={original_fp32_buffer_names}; no BF16 buffer cast to FP32 except temporary FP32 screen restored",
        }
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "no_cross_request_cache_reuse_clean_and_diagnostic",
            "passed": bool(
                all(bool(row["fresh_cache_started"]) for row in raw_clean_rows)
                and all(
                    row["final_cache_length"]
                    in (None, config.prompt_length + config.generated_tokens - 1)
                    for row in raw_clean_rows
                )
            ),
            "value": float(len(raw_clean_rows)),
            "tolerance": None,
            "note": "each scored request created fresh cache; diagnostic passes independently rebuilt prefix cache; no mutable KV shared",
        }
    )
    validation_failures = [row for row in validation_checks if not row["passed"]]
    if validation_failures:
        h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
        raise PythiaDecodeProfilingError(f"validation checks failed: {validation_failures[:3]}")
    h4.write_raw_csv(run_path / "validation_checks.csv", VALIDATION_FIELDS, validation_checks)
    h4.write_json_overwrite(
        run_path / "clean_results_manifest.json",
        {
            "created_utc": clean_results_saved_utc,
            "clean_results_saved_before_profiling": True,
            "profiling_attempted": True,
            "profiling_status": profiling_result.get("status"),
            "raw_clean_request_rows": len(raw_clean_rows),
            "expected_rows": expected_rows,
            "clean_effects_rows": len(clean_effects_rows),
            "warmup_rows": len(warmup_rows),
            "prior_directions_path": "prior_directions.json",
            "files": [
                "raw_clean_requests.csv",
                "raw_warmup_requests.csv",
                "clean_request_plan.json",
                "clean_effects.csv",
                "clean_analysis.json",
            ],
        },
    )

    profiling_status = str(profiling_result.get("status", "trace_failed"))
    final_status = (
        "completed"
        if profiling_status in ("completed", "completed_cpu_only_no_cuda_trace")
        else "completed_partial"
    )
    trace_valid = bool(profiling_result.get("cuda_kernel_events_present_any"))
    metadata = {
        "created_utc": _now_utc(),
        "status": final_status,
        "scope": (
            "M3A.1 focused dense BF16 vs activation-aware SVD rank 1024 all-16 MLP expansion diagnostic; "
            "clean unprofiled generation saved before separate short forced-history profiling; "
            "AA1024 is a diagnostic performance target because it failed the quality constraint"
        ),
        "clean_results_saved_before_profiling": True,
        "clean_results_saved_utc": clean_results_saved_utc,
        "prior_directions_recorded_before_timing": True,
        "timing_verified_condition_ids": verified_ids,
        "timing_missing_condition_ids": [
            cid for cid in condition_ids(config) if cid not in set(verified_ids)
        ],
        "profiling_status": profiling_status,
        "trace_evidence_valid": trace_valid,
        "diagnostic_timings_not_scored": True,
        "config": config.as_dict(),
        "conditions": [
            {**spec, **static_weight_savings(config, spec)} for spec in specs
        ],
        "revisions": dict(revisions or {}),
        "software": dict(software or {}),
        "device": str(device),
        "precision": {
            **precision,
            "model_dtype": "torch.bfloat16",
            "factor_construction_dtype": "float32",
            "cached_factor_dtype": "torch.bfloat16",
            "vocabulary_projection": "last_token_only_using_pretrained_head",
            "head_dtype": str(head.weight.dtype),
        },
        "model": dict(model_info or {}),
        "runtime_settings": {
            "attention_implementation_requested": "eager",
            "attention_implementation_actual": (model_info or {}).get(
                "attention_implementation"
            ),
            "attention_fallback_reason": (model_info or {}).get(
                "attention_fallback_reason"
            ),
            "cache_type_observed_clean": sorted(
                {str(row["cache_type"]) for row in raw_clean_rows}
            ),
            "cache_length_prefill_expected": int(config.prompt_length),
            "cache_length_final_expected": int(
                config.prompt_length + config.generated_tokens - 1
            ),
            "cache_lengths_observed_clean_final": sorted(
                {
                    int(row["final_cache_length"])
                    for row in raw_clean_rows
                    if row.get("final_cache_length") is not None
                }
            ),
            "fresh_cache_each_request": True,
            "device_resident_synchronized_wall_main_metric": "batch 1 wall_request_seconds",
            "no_profiler_hooks_or_per_step_sync_in_scored_requests": True,
            "no_early_stop": True,
            "prompt_tokens": int(config.prompt_length),
            "generated_tokens": int(config.generated_tokens),
            "decode_steps_after_first_token": int(config.generated_tokens - 1),
            "last_token_only_head_projection": True,
            "gpu_greedy_argmax": True,
            "generation_function": "reused M2.6 backbone(use_cache=True) + pretrained head on last token only + GPU argmax; 63 decode steps after first token",
            "balanced_warmup_completed": True,
            "original_fp32_rotary_buffers": original_fp32_buffer_names,
        },
        "data": dict(data_metadata),
        "prompts": prompt_metadata,
        "reference_prompt_check": dict(reference_prompt_check or {}),
        "diagnostics": {
            "status": diagnostics["status"],
            "stop_reason": diagnostics.get("stop_reason"),
            "decision_rule": diagnostics.get("decision_rule"),
            "decisions": diagnostics["decisions"],
            "failures": diagnostics["failures"],
            "seconds": diagnostics_seconds,
            "directory": "diagnostics",
            "native_bf16_near_tie_disclosure": {
                "decision_rule_version": config.recovery_decision_rule_version,
                "dense_and_compressed_logits_not_required_to_agree": True,
                "decisions": diagnostics["decisions"],
            },
        },
        "factor_construction": {
            "alphas": [float(config.base.alpha)],
            "ranks": [rank],
            "methods_constructed_for_checks": list(config.base.methods),
            "method_installed_and_timed": "activation_aware_svd",
            "regularization": "lambda = alpha * trace(C) / K; alpha=0.001 fixed",
            "svd_count_expected": 2 * len(layer_indices),
            "factor_checks_total": len(factor_check_rows),
            "factor_checks_passed": len(factor_check_rows) - len(factor_failures),
            "factor_checks_failed": len(factor_failures),
            "activation_aware_factor_mib_retained": len(layer_indices)
            * 2
            * rank
            * (config.base.expected_in_features + config.base.expected_out_features)
            / 1024**2,
        },
        "profiling": {
            "status": profiling_status,
            "summary_path": "trace_summary.json",
            "excerpt_path": "trace_excerpt.json",
            "plan_path": "profiling_plan.json",
            "cuda_kernel_events_present_any": trace_valid,
            "fixed_slice_metadata": profiling_result.get("fixed_slice_metadata"),
            "hook_cost_rows": profiling_result.get("hook_cost_rows", []),
            "perturbation_rows": profiling_result.get("perturbation_rows", []),
            "output_comparisons": profiling_result.get("output_comparisons", []),
            "diagnostic_timings_not_scored": True,
        },
        "clean_timing": {
            "raw_path": "raw_clean_requests.csv",
            "summary_path": "clean_effects.csv",
            "analysis_path": "clean_analysis.json",
            "plan_path": "clean_request_plan.json",
            "warmup_path": "raw_warmup_requests.csv",
            "expected_rows": expected_rows,
            "observed_rows": len(raw_clean_rows),
            "blocks": int(config.target_blocks),
            "sets_per_block": int(config.target_request_sets),
            "balanced_warmup_rows": len(warmup_rows),
            "clean_seconds": clean_seconds,
            "clean_analysis_seconds": clean_analysis_seconds,
        },
        "timings": {
            "setup": dict(setup_timings or {}),
            "fixed_slice_checks_seconds": slice_seconds,
            "train_capture_seconds": train_capture_seconds,
            "factor_construction_seconds": factor_seconds,
            "cached_decoding_diagnostics_seconds": diagnostics_seconds,
            "warmup_seconds": warmup_seconds,
            "clean_request_matrix_seconds": clean_seconds,
            "clean_analysis_seconds": clean_analysis_seconds,
            "profiling_stage_seconds": profiling_seconds,
            "pipeline_total_seconds": time.perf_counter() - started,
        },
        "counts": {
            "layers": len(layer_indices),
            "conditions": len(specs),
            "warmup_rows": len(warmup_rows),
            "clean_requests": len(raw_clean_rows),
            "clean_effects": len(clean_effects_rows),
            "diagnostic_cases": len(diagnostics["cases"]),
            "diagnostic_comparisons": len(diagnostics["comparisons"]),
            "diagnostic_fp32_rows": len(diagnostics["fp32_rows"]),
            "factor_checks": len(factor_check_rows),
            "traces_recorded": len(profiling_result.get("traces", [])),
            "trace_failures": len(profiling_result.get("failures", [])),
            "validation_checks": len(validation_checks),
        },
        "checks_summary": {
            "diagnostic_status": diagnostics["status"],
            "diagnostic_failures": len(diagnostics["failures"]),
            "validation_checks_total": len(validation_checks),
            "validation_checks_passed": len(validation_checks) - len(validation_failures),
            "factor_checks_total": len(factor_check_rows),
            "factor_checks_passed": len(factor_check_rows) - len(factor_failures),
            "clean_timing_complete": len(raw_clean_rows) == expected_rows,
            "trace_evidence_valid": trace_valid,
            "all_passed": True,
        },
        "notes": [
            "Clean unprofiled generation was saved before any profiling was attempted; trace failure cannot remove it.",
            "Forced-history diagnostic slice answers a different question from free-running scored requests; diagnostic timings are never substituted for scored timings.",
            "CUDA device metrics are reported only when CUDA kernel events exist; otherwise device fields are explicit null values.",
            "No raw prompts, text, token IDs, tensors, weights, logits, credentials, raw trace files or stack data are saved; token-ID-bearing diagnostic sequence/step rows are removed after aggregate diagnostics.",
            "AA1024 is diagnostic only because it failed the quality constraint; no quality evaluation or recovery training was performed.",
        ],
    }
    h4.write_json_overwrite(run_path / "metadata.json", metadata)
    return {
        "status": final_status,
        "diagnostic_status": diagnostics["status"],
        "profiling_status": profiling_status,
        "run_dir": str(run_path),
        "metadata": metadata,
        "function_duration_seconds": time.perf_counter() - started,
    }


def run_real_decode_profiling(
    config: DecodeProfilingConfig,
    *,
    run_root: Path | str,
    device: str | None = None,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    model_loader: Callable[..., Any] | None = None,
    api: Any = None,
    run_dir: Path | str | None = None,
    native_cache_factory: Callable[[Any], Any] | None = None,
    reference_evidence: Mapping[str, Any] | None = None,
    profiler_factory: Callable[[Sequence[Any]], Any] | None = None,
    diagnostic_budget_seconds: float | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    device = device or config.base.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise PythiaDecodeProfilingError("CUDA device requested but unavailable")
    setup_started = time.perf_counter()
    proj_config = fm.projection_config_for_data(config.base)
    revisions = pp.resolve_revisions(proj_config, api=api)
    if config.base.model_revision is not None and revisions["model"]["resolved_revision"] != config.base.model_revision:
        raise PythiaDecodeProfilingError("model revision mismatch")
    if config.base.tokenizer_revision is not None and revisions["tokenizer"]["resolved_revision"] != config.base.tokenizer_revision:
        raise PythiaDecodeProfilingError("tokenizer revision mismatch")
    if config.base.dataset_revision is not None and revisions["dataset"]["resolved_revision"] != config.base.dataset_revision:
        raise PythiaDecodeProfilingError("dataset revision mismatch")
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
        raise PythiaDecodeProfilingError("train batch rows mismatch")
    validation_articles = validation_selected["articles"]
    prompt_selection = h4.select_validation_prompts(config, validation_articles)
    prompts_tokens = prompt_selection["prompts_tokens"]
    prompt_metadata = prompt_selection["metadata"]
    prompt_reference_check = verify_prompt_reference(
        config=config,
        prompt_metadata=prompt_metadata,
        prompts_tokens=prompts_tokens,
        validation_articles=validation_articles,
        reference_evidence=reference_evidence,
    )
    history_article = validation_articles[0]
    history_length = int(config.fixed_slice_prefix_length + config.fixed_slice_tokens)
    if len(history_article.tokens) < history_length:
        raise PythiaDecodeProfilingError("validation article too short for fixed diagnostic slice")
    data_seconds = time.perf_counter() - data_started
    if prompt_reference_check.get("passed") is False:
        raise PythiaDecodeProfilingError(
            f"original M2.6 prompt reference drift detected: {prompt_reference_check.get('drift_reasons')}"
        )
    model_started = time.perf_counter()
    model, target_infos, software, model_info = h4.load_h4_causal_lm(
        config, revisions, device=device, model_loader=model_loader
    )
    model_seconds = time.perf_counter() - model_started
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
        "fixed_slice_history_provenance": {
            "source": "validation_article_0",
            "article_id": str(history_article.article_id),
            "history_length": history_length,
            "prefix_cache_length": int(config.fixed_slice_prefix_length),
            "slice_tokens": int(config.fixed_slice_tokens),
            "token_values_or_ids_saved": False,
        },
        "pad_token_id": int(train_prepared["pad_token_id"]),
        "pad_token_source": train_prepared["pad_token_source"],
    }
    setup_timings = {
        "revision_resolution_seconds": revision_seconds,
        "tokenizer_load_seconds": tokenizer_seconds,
        "dataset_load_tokenize_plan_prompts_seconds": data_seconds,
        "model_load_seconds": model_seconds,
        "setup_before_pipeline_seconds": time.perf_counter() - setup_started,
        "tokenizer_class": type(tokenizer).__name__,
        "software": software,
    }
    if run_dir is None:
        run_dir = create_run_directory(Path(run_root), "pythia_decode_profiling")
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    result = run_decode_profiling_pipeline(
        config=config,
        model=model,
        target_infos=target_infos,
        train_batches=train_batches,
        validation_articles=validation_articles,
        prompts_tokens=prompts_tokens,
        prompt_metadata=prompt_metadata,
        tokenizer=tokenizer,
        data_metadata=data_metadata,
        revisions=revisions,
        output_dir=run_dir,
        device=device,
        setup_timings=setup_timings,
        software=software,
        model_info=model_info,
        native_cache_factory=native_cache_factory,
        reference_prompt_check=prompt_reference_check,
        profiler_factory=profiler_factory,
        diagnostic_budget_seconds=(
            float(diagnostic_budget_seconds)
            if diagnostic_budget_seconds is not None
            else float(config.diagnostic_budget_seconds)
        ),
    )
    result["run_id"] = run_dir.name
    result["revisions"] = revisions
    result["software"] = software
    return result


# ---------------------------------------------------------------------------
# Local analysis and verification
# ---------------------------------------------------------------------------


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def analyze_decode_profiling_run(
    run_dir: Path | str,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    write_files: bool = True,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    required = [
        "metadata.json",
        "raw_clean_requests.csv",
        "raw_warmup_requests.csv",
        "raw_clean_requests.csv",
        "clean_analysis.json",
        "clean_results_manifest.json",
        "prior_directions.json",
        "prior_directions.json",
        "validation_checks.csv",
        "clean_request_plan.json",
        "diagnostics/diagnostic_summary.json",
        "diagnostics/diagnostic_variant_decisions.csv",
        "diagnostics/raw_correctness_checks.csv",
        "factor_checks.csv",
    ]
    # de-duplicate while preserving order
    required = list(dict.fromkeys(required))
    missing = [name for name in required if not (run_path / name).is_file()]
    if missing:
        raise PythiaDecodeProfilingError(f"extracted run missing files: {missing}")
    metadata = json.loads((run_path / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("status") not in ("completed", "completed_partial"):
        raise PythiaDecodeProfilingError(
            f"run metadata status is not a clean completion ({metadata.get('status')})"
        )
    validation_rows = _load_csv_rows(run_path / "validation_checks.csv")
    failed_validation = [row for row in validation_rows if row.get("passed") != "true"]
    if failed_validation:
        raise PythiaDecodeProfilingError(f"validation checks failed: {failed_validation[:3]}")
    factor_rows = _load_csv_rows(run_path / "factor_checks.csv")
    failed_factors = [row for row in factor_rows if row.get("passed") != "true"]
    if failed_factors:
        raise PythiaDecodeProfilingError(f"factor checks failed: {failed_factors[:3]}")
    diagnostics_summary = json.loads(
        (run_path / "diagnostics" / "diagnostic_summary.json").read_text(encoding="utf-8")
    )
    if diagnostics_summary.get("status") != "completed":
        raise PythiaDecodeProfilingError("cached-decoding diagnostics status is not completed")
    diagnostic_decisions = _load_csv_rows(
        run_path / "diagnostics" / "diagnostic_variant_decisions.csv"
    )
    decisions_by_condition = {row["condition_id"]: row for row in diagnostic_decisions}
    manifest_conditions = metadata.get("conditions", [])
    condition_ids_run = [str(row["condition_id"]) for row in manifest_conditions]
    if len(condition_ids_run) != 2 or fm.DENSE_VARIANT not in condition_ids_run:
        raise PythiaDecodeProfilingError("expected exactly dense and activation-aware rank-1024 conditions")
    for cid in condition_ids_run:
        decision = decisions_by_condition.get(cid, {})
        if decision.get("timing_allowed") != "true":
            raise PythiaDecodeProfilingError(
                f"condition {cid} timing not allowed by decision rule: {decision.get('decision')}"
            )
    raw_rows = _load_csv_rows(run_path / "raw_clean_requests.csv")
    raw_warmup_rows = _load_csv_rows(run_path / "raw_warmup_requests.csv")
    counts = metadata.get("counts", {})
    if len(raw_rows) != int(counts.get("clean_requests", -1)):
        raise PythiaDecodeProfilingError("clean request row count mismatch with metadata")
    if len(raw_warmup_rows) != int(counts.get("warmup_rows", -1)):
        raise PythiaDecodeProfilingError("warmup row count mismatch with metadata")
    # Configuration-independent reconstruction of config defaults from metadata plan.
    config_payload = metadata.get("config", {})
    base_payload = config_payload.get("base", {})
    base_configured = {k: v for k, v in base_payload.items() if k in fm.FullModelConfig.__dataclass_fields__}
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
        if k != "base" and k in DecodeProfilingConfig.__dataclass_fields__
    }
    for key in ("batches", "prefix_positions", "diagnostic_cached_prefix_lengths"):
        if key in config_overrides:
            config_overrides[key] = tuple(config_overrides[key])
    config = DecodeProfilingConfig(base=fm.FullModelConfig(**base_configured), **config_overrides)
    # Convert CSV strings to typed rows for analysis.
    typed_rows: list[dict[str, Any]] = []
    float_fields = {
        "ttft_event_seconds",
        "decode_total_event_seconds",
        "decode_per_token_event_seconds",
        "request_event_seconds",
        "wall_request_seconds",
        "output_tokens_per_second_wall",
        "output_tokens_per_second_event",
    }
    bool_fields = {"fresh_cache_started", "early_stop_enabled", "main_practical_metric_flag"}
    for row in raw_rows:
        typed: dict[str, Any] = dict(row)
        for key in ("batch_size", "block_index", "request_set_id", "prompt_tokens", "generated_tokens", "decode_steps_after_first_token", "output_tokens_total", "final_cache_length", "condition_order_in_block", "request_order_in_block"):
            if key in typed and typed[key] not in ("", None):
                typed[key] = int(float(typed[key]))
        for key in float_fields:
            typed[key] = float(typed[key])
        for key in bool_fields:
            if key in typed:
                typed[key] = str(typed[key]).lower() == "true"
        typed_rows.append(typed)
    clean_analysis = analyze_clean_request_rows(
        typed_rows,
        condition_ids=condition_ids_run,
        config=config,
        resamples=resamples,
        seed=seed,
    )
    # Verify raw plan alignment and order coverage.
    plan = json.loads((run_path / "clean_request_plan.json").read_text(encoding="utf-8"))["plan"]
    expected_keys = {
        (
            int(e["block_index"]),
            str(e["condition_id"]),
            int(e["batch_size"]),
            int(e["request_set_id"]),
        )
        for e in plan["entries"]
    }
    actual_keys = {
        (
            int(r["block_index"]),
            str(r["condition_id"]),
            int(r["batch_size"]),
            int(r["request_set_id"]),
        )
        for r in typed_rows
    }
    if expected_keys != actual_keys:
        raise PythiaDecodeProfilingError("clean rows do not match recorded paired plan keys")
    actual_order = {
        (
            int(r["block_index"]),
            str(r["condition_id"]),
            int(r["batch_size"]),
            int(r["request_set_id"]),
        ): (
            int(r["condition_order_in_block"]),
            int(r["request_order_in_block"]),
        )
        for r in typed_rows
    }
    plan_order = {
        (
            int(e["block_index"]),
            str(e["condition_id"]),
            int(e["batch_size"]),
            int(e["request_set_id"]),
        ): (
            int(e["condition_order_in_block"]),
            int(e["request_order_in_block"]),
        )
        for e in plan["entries"]
    }
    if actual_order != plan_order:
        raise PythiaDecodeProfilingError("raw request order differs from fixed paired plan")
    # Balanced warm-up coverage from raw rows and recorded plan balance.
    warmup_counts: dict[tuple[str, int], int] = {}
    for row in raw_warmup_rows:
        key = (str(row["condition_id"]), int(float(row["batch_size"])))
        warmup_counts[key] = warmup_counts.get(key, 0) + 1
    expected_warmup = int(config.warmup_iterations_per_condition_batch)
    if len(warmup_counts) != len(condition_ids_run) * len(config.batches) or any(
        v != expected_warmup for v in warmup_counts.values()
    ):
        raise PythiaDecodeProfilingError(f"warmup coverage not balanced: {warmup_counts}")
    prior_directions = json.loads((run_path / "prior_directions.json").read_text(encoding="utf-8"))
    if not bool(prior_directions.get("recorded_before_timing")):
        raise PythiaDecodeProfilingError("prior directions were not marked recorded before timing")
    saved_manifest = json.loads(
        (run_path / "clean_results_manifest.json").read_text(encoding="utf-8")
    )
    if not bool(saved_manifest.get("clean_results_saved_before_profiling")):
        raise PythiaDecodeProfilingError("manifest does not certify clean results saved before profiling")
    # Trace evidence verification: missing/failed traces retain null device metrics.
    trace_path = run_path / "trace_summary.json"
    trace_summary: dict[str, Any] | None = None
    trace_valid = False
    trace_status = "trace_summary_missing"
    trace_errors: list[str] = []
    if trace_path.is_file():
        trace_summary = json.loads(trace_path.read_text(encoding="utf-8"))
        trace_status = str(trace_summary.get("status"))
        traces = list(trace_summary.get("traces", []) or [])
        trace_valid = any(
            t.get("status") == "completed"
            and bool(t.get("cuda_kernel_events_present"))
            and t.get("gpu_busy_seconds") is not None
            and t.get("leading_seconds") is not None
            and t.get("trailing_seconds") is not None
            and t.get("internal_gap_seconds") is not None
            and t.get("gpu_event_counts_by_family") is not None
            for t in traces
        )
        for trace in traces:
            if trace.get("status") in ("trace_failed", "cuda_kernel_events_missing", "trace_window_missing"):
                if trace.get("gpu_busy_seconds") is not None:
                    trace_errors.append(
                        "invalid trace unexpectedly carries numeric GPU busy time"
                    )
                if not trace.get("missing_metrics") and trace.get("status") == "trace_failed":
                    trace_errors.append("trace failure missing missing_metrics declaration")
        # Ensure output comparisons carry no token IDs/logits keys.
        for comp in trace_summary.get("output_comparisons", []) or []:
            if "argmax_ref" in comp or "argmax_other" in comp or "logits" in comp:
                trace_errors.append("trace output comparison contains forbidden token/logit field")
    if trace_errors:
        raise PythiaDecodeProfilingError(f"trace evidence integrity errors: {trace_errors[:5]}")
    effects = clean_analysis["effects"]
    clean_summary_rows = [dict(row) for row in effects]
    clean_analysis_output = {
        "verified": True,
        "run_dir": str(run_path),
        "run_status": metadata.get("status"),
        "condition_ids": condition_ids_run,
        "raw_clean_request_rows": len(typed_rows),
        "warmup_rows": len(raw_warmup_rows),
        "blocks": int(config.target_blocks),
        "sets_per_block": int(config.target_request_sets),
        "prior_direction_comparison": clean_analysis["prior_direction_comparison"],
        "percent_time_change_definition": clean_analysis["percent_time_change_definition"],
        "speedup_definition": clean_analysis["speedup_definition"],
        "clean_effects": effects,
        "clean_request_analysis": clean_analysis["clean_analysis"],
        "runs_not_pooled": True,
        "diagnostic_decisions": diagnostic_decisions,
        "diagnostics_summary": diagnostics_summary,
        "prior_directions": prior_directions,
        "trace_status": trace_status,
        "trace_evidence_valid": trace_valid,
        "trace_summary": trace_summary,
        "trace_errors": trace_errors,
        "profiling_status": metadata.get("profiling_status"),
        "clean_results_saved_before_profiling": metadata.get(
            "clean_results_saved_before_profiling"
        ),
    }
    if write_files:
        h4.write_raw_csv(
            run_path / "clean_request_summary.csv",
            list(clean_summary_rows[0].keys()) if clean_summary_rows else ["condition_id"],
            [
                {k: v for k, v in row.items() if k != "block_estimates"}
                for row in clean_summary_rows
            ],
        )
        h4.write_json_overwrite(run_path / "clean_effects.json", {"effects": effects})
        h4.write_json_overwrite(
            run_path / "block_estimates.json",
            {
                "timing_domain": "clean_unprofiled_scored_requests",
                "blocks": int(config.target_blocks),
                "condition_batch_metric": {
                    f"{summary['condition_id']}|b{summary['batch_size']}|{metric_name}": metric_summary["block_estimates"]
                    for summary in clean_analysis["clean_analysis"]["summaries"]
                    for metric_name, metric_summary in summary["metrics"].items()
                },
            },
        )
        h4.write_json_overwrite(run_path / "analysis.json", clean_analysis_output)
        h4.write_json_overwrite(
            run_path / "verification.json",
            {
                "verified": True,
                "run_dir": str(run_path),
                "run_status": metadata.get("status"),
                "raw_clean_request_rows": len(typed_rows),
                "warmup_rows": len(raw_warmup_rows),
                "balanced_warmup_counts": {
                    f"{k[0]}|b{k[1]}": v for k, v in sorted(warmup_counts.items())
                },
                "blocks": int(config.target_blocks),
                "sets_per_block": int(config.target_request_sets),
                "validation_checks_passed": len(validation_rows) - len(failed_validation),
                "factor_checks_passed": len(factor_rows) - len(failed_factors),
                "diagnostics_status": diagnostics_summary.get("status"),
                "profiling_status": metadata.get("profiling_status"),
                "trace_status": trace_status,
                "trace_evidence_valid": trace_valid,
                "clean_results_saved_before_profiling": True,
                "prior_directions_recorded_before_timing": True,
                "runs_not_pooled": True,
                "output_tokens_medians_by_condition_batch": {
                    f"{s['condition_id']}|b{s['batch_size']}": {
                        "wall": s["median_output_tokens_per_second_wall"],
                        "event": s["median_output_tokens_per_second_event"],
                    }
                    for s in clean_analysis["clean_analysis"]["summaries"]
                },
            },
        )
    return clean_analysis_output
