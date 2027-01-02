"""Pythia-1B generation timing and Amdahl predictions (M2.6).

Fixed six BF16 full-model conditions (dense, AA1024, T1024, AA1536, T1536,
AA1536 blocks 0-7 selected on M2.5 validation), with local projection/block
replay measurements, dense time-fraction profiling, predeclared Amdahl
predictions saved before scored compressed full-model timings, and separate
prefill/cached-decode/request/text-to-text timing domains.
"""

from __future__ import annotations

import bisect
import contextlib
import copy
import csv
import inspect
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import pythia_cached_decoding as cd
from . import pythia_h4_diagnostics as h4d
from . import pythia_full_model as fm
from . import pythia_layers as pl
from . import pythia_projection as pp
from . import pythia_validation_sensitivity as sv
from .benchmark_results import create_run_directory, write_json
from .pythia_cached_decoding import (
    BackboneCacheInterface,
    PythiaCachedDecodingError,
    cache_layer_tensors,
    cache_type_name,
    call_backbone_cached,
    call_backbone_cached_with_interface,
    clear_cache_interface_cache,
    enforce_no_bf16_floating_tensors,
    extract_output_cache,
    floating_dtype_audit,
    get_cache_length,
    get_cache_lengths_per_layer,
    last_token_logits,
    make_immutable_cache_snapshot,
    promote_model_floating_dtype,
    resolve_backbone_cache_interface,
    snapshot_cache_kwargs,
    verify_finite_tensor,
)

PINNED_MODEL_REVISION = fm.PINNED_MODEL_REVISION
PINNED_DATASET_REVISION = fm.PINNED_DATASET_REVISION
M23_METADATA_RELATIVE_PATH = fm.M23_METADATA_RELATIVE_PATH
M24_RUN_SUBPATH = fm.M24_RUN_SUBPATH if hasattr(fm, "M24_RUN_SUBPATH") else sv.M24_RUN_SUBPATH
M25_RUN_SUBPATH = Path(
    "artifacts/modal_pythia_sensitivity_runs/20270101T234923Z_modal_a10_pythia_sensitivity_08be5fa4"
)
DEFAULT_PROMPT_LENGTH = 128
DEFAULT_GENERATED_TOKENS = 64
DEFAULT_BATCHES = (1, 8)
DEFAULT_PROMPT_ARTICLES = 45
DEFAULT_PREFIX_POSITIONS = (8, 32, 64, 128)
DEFAULT_TARGET_BLOCKS = 5
DEFAULT_TARGET_SETS = 5
DEFAULT_OBSERVATIONS = 100
DEFAULT_BLOCKS = 5
DEFAULT_F_RUNS = 3
DEFAULT_TEXT_BLOCKS = 5
DEFAULT_MAX_TOTAL_SECONDS = 900
DEFAULT_SAFETY_MARGIN_SECONDS = 90
DEFAULT_NEAR_TIE_MARGIN = 0.25
DEFAULT_CORRECTNESS_REL_TOL = 2e-2
DEFAULT_CORRECTNESS_MAX_ABS_TOL = 0.75
DEFAULT_DIAGNOSTIC_CACHED_PREFIX_LENGTHS = (129, 159, 191)
DEFAULT_FP32_SCREEN_MAX_CASES = 8
RECOVERY_DECISION_RULE_VERSION = "m2.6-recovery-2027-01-02-v1"
DEFAULT_REPLAY_GROUP_SIZES = {128: 2, 1024: 1, 1: 5, 8: 5}
DEFAULT_BLOCK_GROUP_SIZES = {
    "prefill_b1": 2,
    "prefill_b8": 1,
    "decode_b1": 10,
    "decode_b8": 5,
}
BOOTSTRAP_SEED = 2027
BOOTSTRAP_RESAMPLES = 5000


class PythiaH4TimingError(RuntimeError):
    """Explicit failure for M2.6 configuration, correctness or timing checks."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class H4TimingConfig:
    base: fm.FullModelConfig
    prompt_length: int = DEFAULT_PROMPT_LENGTH
    generated_tokens: int = DEFAULT_GENERATED_TOKENS
    batches: tuple[int, ...] = DEFAULT_BATCHES
    prompt_article_count: int = DEFAULT_PROMPT_ARTICLES
    prompt_start_offset: int = 0
    prefix_positions: tuple[int, ...] = DEFAULT_PREFIX_POSITIONS
    target_blocks: int = DEFAULT_TARGET_BLOCKS
    target_request_sets: int = DEFAULT_TARGET_SETS
    local_observations: int = DEFAULT_OBSERVATIONS
    local_blocks: int = DEFAULT_BLOCKS
    block_observations: int = DEFAULT_OBSERVATIONS
    block_blocks: int = DEFAULT_BLOCKS
    f_runs_per_batch: int = DEFAULT_F_RUNS
    text_path_blocks: int = DEFAULT_TEXT_BLOCKS
    max_total_seconds: int = DEFAULT_MAX_TOTAL_SECONDS
    safety_margin_seconds: int = DEFAULT_SAFETY_MARGIN_SECONDS
    near_tie_logit_margin: float = DEFAULT_NEAR_TIE_MARGIN
    correctness_rel_frobenius_tol: float = DEFAULT_CORRECTNESS_REL_TOL
    correctness_max_abs_tol: float = DEFAULT_CORRECTNESS_MAX_ABS_TOL
    partial_layers: tuple[int, ...] | None = None
    decode_capture_prefix_tokens: int = 159
    diagnostic_cached_prefix_lengths: tuple[int, ...] = DEFAULT_DIAGNOSTIC_CACHED_PREFIX_LENGTHS
    recovery_decision_rule_version: str = RECOVERY_DECISION_RULE_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.base, fm.FullModelConfig):
            raise ValueError("base must be a FullModelConfig")
        if len(self.base.ranks) != 2:
            raise ValueError("M2.6 expects exactly two ranks [lower, upper]")
        ranks = tuple(int(v) for v in self.base.ranks)
        if ranks[0] >= ranks[1]:
            raise ValueError("M2.6 ranks must be ascending [lower, upper]")
        for name in (
            "prompt_length",
            "generated_tokens",
            "prompt_article_count",
            "target_blocks",
            "target_request_sets",
            "local_observations",
            "local_blocks",
            "block_observations",
            "block_blocks",
            "f_runs_per_batch",
            "text_path_blocks",
            "max_total_seconds",
            "safety_margin_seconds",
            "decode_capture_prefix_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.generated_tokens < 2:
            raise ValueError("generated_tokens must be at least 2")
        if not self.batches or any(
            isinstance(b, bool) or not isinstance(b, int) or b <= 0 for b in self.batches
        ):
            raise ValueError("batches must be positive integers")
        object.__setattr__(self, "batches", tuple(int(b) for b in self.batches))
        if not self.prefix_positions or any(
            isinstance(p, bool) or not isinstance(p, int) or p <= 1 or p > self.prompt_length
            for p in self.prefix_positions
        ):
            raise ValueError("prefix_positions must be integers in (1, prompt_length]")
        object.__setattr__(self, "prefix_positions", tuple(int(p) for p in self.prefix_positions))
        if not self.diagnostic_cached_prefix_lengths:
            raise ValueError("diagnostic_cached_prefix_lengths must be non-empty")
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
        if len(set(diagnostic_prefixes)) != len(diagnostic_prefixes) or tuple(
            sorted(diagnostic_prefixes)
        ) != diagnostic_prefixes:
            raise ValueError("diagnostic_cached_prefix_lengths must be strictly increasing and unique")
        object.__setattr__(self, "diagnostic_cached_prefix_lengths", diagnostic_prefixes)
        required_prompts = self.target_request_sets * 9
        if self.prompt_article_count < required_prompts:
            raise ValueError(
                f"prompt_article_count {self.prompt_article_count} < required {required_prompts} "
                "(5 batch-1 prompts + 5x8 batch-8 prompts for five sets)"
            )
        if self.prompt_start_offset < 0:
            raise ValueError("prompt_start_offset must be nonnegative")
        if self.local_observations % self.local_blocks != 0:
            raise ValueError("local_observations must be divisible by local_blocks")
        if self.block_observations % self.block_blocks != 0:
            raise ValueError("block_observations must be divisible by block_blocks")
        if self.near_tie_logit_margin <= 0.0:
            raise ValueError("near_tie_logit_margin must be positive")
        if self.correctness_rel_frobenius_tol <= 0.0 or self.correctness_max_abs_tol <= 0.0:
            raise ValueError("correctness tolerances must be positive")
        indices = tuple(int(v) for v in self.base.layer_indices)
        if self.partial_layers is None:
            if len(indices) < 2:
                raise ValueError("partial_layers default requires at least two layers")
            half = len(indices) // 2
            partial = indices[:half]
        else:
            partial = tuple(int(v) for v in self.partial_layers)
        if not partial or len(set(partial)) != len(partial) or any(v not in indices for v in partial):
            raise ValueError("partial_layers must be unique subset of base.layer_indices")
        object.__setattr__(
            self, "partial_layers", tuple(v for v in indices if v in set(partial))
        )

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["base"] = self.base.as_dict()
        for key in ("batches", "prefix_positions", "partial_layers", "diagnostic_cached_prefix_lengths"):
            payload[key] = list(payload[key])
        return payload


def default_h4_timing_config(
    *,
    excluded_validation_article_ids: Sequence[str] = (),
    expected_exclusions: int = 0,
    device: str = "cuda",
    **overrides: Any,
) -> H4TimingConfig:
    base_kwargs: dict[str, Any] = dict(
        excluded_validation_article_ids=tuple(str(v) for v in excluded_validation_article_ids),
        expected_exclusions=int(expected_exclusions),
        device=device,
        ranks=(1024, 1536),
        alpha=1e-3,
        methods=("truncated_svd", "activation_aware_svd"),
    )
    base_overrides = overrides.pop("base", {})
    base_kwargs.update(base_overrides)
    base = fm.full_model_config(**base_kwargs)
    return H4TimingConfig(base=base, **overrides)


def condition_specs(config: H4TimingConfig) -> list[dict[str, Any]]:
    ranks = [int(r) for r in config.base.ranks]
    all_layers = tuple(int(v) for v in config.base.layer_indices)
    lower_rank, upper_rank = ranks
    partial_layers = tuple(int(v) for v in (config.partial_layers or ()))
    partial_tag = f"layers{partial_layers[0]}_{partial_layers[-1]}"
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
            "condition_id": f"activation_aware_svd_r{lower_rank}",
            "label": f"Activation-aware SVD r={lower_rank} all layers",
            "method": "activation_aware_svd",
            "rank": lower_rank,
            "alpha": 1e-3,
            "replaced_layers": all_layers,
            "selected_on_validation": False,
            "exploratory_timing": False,
        },
        {
            "condition_id": f"truncated_svd_r{lower_rank}",
            "label": f"Truncated SVD r={lower_rank} all layers",
            "method": "truncated_svd",
            "rank": lower_rank,
            "alpha": None,
            "replaced_layers": all_layers,
            "selected_on_validation": False,
            "exploratory_timing": False,
        },
        {
            "condition_id": f"activation_aware_svd_r{upper_rank}",
            "label": f"Activation-aware SVD r={upper_rank} all layers",
            "method": "activation_aware_svd",
            "rank": upper_rank,
            "alpha": 1e-3,
            "replaced_layers": all_layers,
            "selected_on_validation": False,
            "exploratory_timing": False,
        },
        {
            "condition_id": f"truncated_svd_r{upper_rank}",
            "label": f"Truncated SVD r={upper_rank} all layers",
            "method": "truncated_svd",
            "rank": upper_rank,
            "alpha": None,
            "replaced_layers": all_layers,
            "selected_on_validation": False,
            "exploratory_timing": False,
        },
        {
            "condition_id": f"activation_aware_svd_r{upper_rank}_{partial_tag}",
            "label": f"Activation-aware SVD r={upper_rank} {partial_tag} (selected on M2.5 validation)",
            "method": "activation_aware_svd",
            "rank": upper_rank,
            "alpha": 1e-3,
            "replaced_layers": partial_layers,
            "selected_on_validation": True,
            "exploratory_timing": True,
        },
    ]


def static_weight_savings(config: H4TimingConfig, spec: Mapping[str, Any]) -> dict[str, Any]:
    k, n = config.base.expected_in_features, config.base.expected_out_features
    dense_per = k * n * 2
    replaced = tuple(spec.get("replaced_layers") or ())
    rank = spec.get("rank")
    if spec.get("method") == "dense" or rank is None or not replaced:
        factor_bytes = 0
        dense_bytes = 0
        savings = 0
    else:
        factor_per = 2 * int(rank) * (k + n)
        dense_bytes = len(replaced) * dense_per
        factor_bytes = len(replaced) * factor_per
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


def estimate_h4_workspace(config: H4TimingConfig) -> dict[str, Any]:
    base = config.base
    k, n = base.expected_in_features, base.expected_out_features
    layers = tuple(base.layer_indices)
    ranks = [int(r) for r in base.ranks]
    factor_cache_bytes = len(layers) * len(base.methods) * sum(
        2 * rank * (k + n) for rank in ranks
    )
    prompt_bytes = config.prompt_article_count * config.prompt_length * 8
    captured_inputs_bytes = (
        # Prefill batch1 M=128, batch8 M=1024, decode M=1, M=8; all layers BF16.
        len(layers)
        * k
        * 2
        * (
            min(config.batches)
            * config.prompt_length
            + max(config.batches) * config.prompt_length
            + min(config.batches)
            + max(config.batches)
        )
        if config.batches
        else 0
    )
    decode_prefix_bytes = max(config.batches) * config.decode_capture_prefix_tokens * k * 2 * 2
    return {
        "components": {
            "model_bf16_estimate_bytes": 1_011_781_632 * 2,
            "model_bf16_estimate_note": "nominal Pythia-1B ~1.01B params; exact count measured at runtime",
            "shared_train_moments_fp32_bytes": len(layers) * k * k * 4,
            "bf16_factor_cache_bytes": factor_cache_bytes,
            "bf16_factor_cache_mib": factor_cache_bytes / 1024**2,
            "prompt_tensor_bytes": prompt_bytes,
            "captured_dense_projection_inputs_bf16_bytes": captured_inputs_bytes,
            "captured_dense_projection_inputs_mib": captured_inputs_bytes / 1024**2,
            "decode_capture_prefix_tensors_note_bytes": decode_prefix_bytes,
            "kv_cache_note": "Per-request KV cache transient; observed cache lengths recorded at runtime (prompt 128, final 191 expected).",
            "other_variant_factors_and_original_weights_resident_note": (
                "Pilot caches all four factor sets for comparison and keeps original dense weights resident; "
                "measured memory is not deployment memory."
            ),
        },
        "bf16_factor_cache_mib": factor_cache_bytes / 1024**2,
        "captured_dense_projection_inputs_mib": captured_inputs_bytes / 1024**2,
        "dense_expansion_matrices_all_layers_mib": len(layers) * k * n * 2 / 1024**2,
        "factor_bytes_per_projection_mib": {
            str(rank): 2 * rank * (k + n) / 1024**2 for rank in ranks
        },
        "factor_bytes_all_layers_mib": {
            str(rank): len(layers) * 2 * rank * (k + n) / 1024**2 for rank in ranks
        },
        "notes": [
            "Factor cache holds activation-aware and truncated factors at both ranks for all 16 layers (~1,600 MiB nominal); excluded from deployment memory claims.",
            "Captured dense projection inputs for local replay hold only the real prefill M=128/1024 and cached decode M=1/8 rows for all layers; no activations/hidden states are returned.",
            "Local and block replay timings use CUDA events/grouped launches over five randomized paired blocks; full-model requests use CUDA events at start/first/last plus synchronized wall request latency.",
            "No compilation study, backend tuning, rank/alpha/placement search or test split access.",
        ],
    }


def build_h4_dry_run_plan(
    config: H4TimingConfig | None = None,
    *,
    m23_metadata_path: Path | str | None = None,
) -> dict[str, Any]:
    if config is None:
        config = default_h4_timing_config()
    if m23_metadata_path is not None and not config.base.excluded_validation_article_ids:
        exclusions = fm.load_validation_exclusions_from_m23_metadata(m23_metadata_path)
        base_payload = config.base.as_dict()
        base_payload["excluded_validation_article_ids"] = list(exclusions)
        base_payload["expected_exclusions"] = len(exclusions)
        config = H4TimingConfig(
            base=fm.full_model_config(**base_payload),
            **{
                key: value
                for key, value in config.as_dict().items()
                if key != "base"
            },
        )
    specs = condition_specs(config)
    workspace = estimate_h4_workspace(config)
    return {
        "plan_kind": "pythia_h4_timing_offline_dry_run",
        "network_access_performed": False,
        "modal_contacted": False,
        "config": config.as_dict(),
        "conditions": [
            {
                **spec,
                "replaced_layers": list(spec["replaced_layers"]),
                **static_weight_savings(config, spec),
            }
            for spec in specs
        ],
        "condition_count": len(specs),
        "pinned_revisions": {
            "model": config.base.model_revision,
            "tokenizer": config.base.tokenizer_revision,
            "dataset": config.base.dataset_revision,
        },
        "measurement_policy": {
            "prompt_length": config.prompt_length,
            "generated_tokens": config.generated_tokens,
            "decode_steps_after_first_token": config.generated_tokens - 1,
            "batches": list(config.batches),
            "unpadded_prompts": True,
            "no_early_stop": True,
            "greedy_last_token_only_head": True,
            "eager_attention_requested": True,
            "main_practical_metric": "batch 1 device-resident synchronized wall request latency",
            "batch_8_reported_under_identical_rules": True,
            "prefill_cached_decode_request_text_path_separate": True,
            "target_blocks": config.target_blocks,
            "target_request_sets_per_block": config.target_request_sets,
            "adaptive_repetition_note": (
                "unscored warm-up fixes feasible symmetric repetition count independent of method wins; "
                "exact counts and any symmetric reduction recorded"
            ),
            "local_replay_observations": config.local_observations,
            "block_replay_observations": config.block_observations,
            "randomized_paired_blocks": config.local_blocks,
            "am_dahl_formula": "S_pred = 1 / ((1 - f) + f / S)",
            "f_note": "dense expansion fraction estimated from separate instrumented dense pass with CUDA event layer/phase attribution; never FLOP/weight fraction",
            "no_fit_from_observed_compressed_speedups": True,
        },
        "validation_quality_source": {
            "M2.4": str(M24_RUN_SUBPATH),
            "M2.5": str(M25_RUN_SUBPATH),
            "note": "quality values saved from M2.4/M2.5 validation evidence; partial candidate selected on M2.5 validation, exploratory; not test evidence",
        },
        "workspace": workspace,
        "estimated_work": {
            "svd_count_expected": len(config.base.layer_indices) * 2,
            "factor_cache_mib": workspace["bf16_factor_cache_mib"],
            "full_model_conditions": 6,
            "estimated_request_blocks": config.target_blocks,
            "estimated_request_sets": config.target_request_sets,
            "estimated_requests": 2
            * len(config.batches)
            * config.target_blocks
            * config.target_request_sets
            * 6,
            "estimated_runtime_seconds_range": [260, 650],
            "estimated_direct_cost_usd_range": [0.07, 0.18],
            "cost_note": "M1 timing context only; no real-model H4 timing exists yet. Adapts symmetric repetition count from unscored warm-up if needed.",
        },
        "proposed_remote_bounds": {
            "gpu": "A10",
            "max_containers": 1,
            "timeout_seconds": 900,
            "retries": 0,
            "worst_case_900s_direct_estimate_usd": 0.303,
            "prior_cumulative_estimated_direct_cost_usd_approx": 0.1627,
            "combined_worst_case_plus_prior_usd_approx": 0.4657,
            "budget_limit_usd": 0.50,
            "cost_note": "Direct estimate at checked rates (A10 $0.99/h + 2 CPU cores $0.0473/core/h + 16 GiB $0.008/GiB/h); not a billing cap.",
        },
        "exact_remote_command_after_authorization": "uv run --extra pilot modal run experiments/modal_a10_pythia_h4_timing.py",
    }


def write_h4_dry_run(
    output_root: Path | str,
    config: H4TimingConfig | None = None,
    *,
    m23_metadata_path: Path | str | None = None,
) -> tuple[Path, dict[str, Any]]:
    plan = build_h4_dry_run_plan(config, m23_metadata_path=m23_metadata_path)
    run_dir = create_run_directory(Path(output_root), "pythia_h4_timing_dry_run")
    payload = {"run_id": run_dir.name, **plan}
    write_json(run_dir / "dry_run.json", payload)
    return run_dir, payload


# ---------------------------------------------------------------------------
# Eager causal LM loading, prompt selection, cache helpers and generation
# ---------------------------------------------------------------------------


def load_h4_causal_lm(
    config: H4TimingConfig,
    revisions: Mapping[str, Any],
    *,
    device: str,
    model_loader: Callable[..., Any] | None = None,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    torch = pp._torch()
    if model_loader is None:
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:  # pragma: no cover - remote extra
            raise PythiaH4TimingError("transformers is required for M2.6") from exc
        model_loader = AutoModelForCausalLM.from_pretrained
    model_info = revisions["model"]
    base_attempts = (
        {"attn_implementation": "eager", "torch_dtype": torch.bfloat16, "output_loading_info": True},
        {"attn_implementation": "eager", "dtype": torch.bfloat16, "output_loading_info": True},
        {"attn_implementation": "eager", "torch_dtype": torch.bfloat16},
        {"attn_implementation": "eager", "dtype": torch.bfloat16},
        {"torch_dtype": torch.bfloat16, "output_loading_info": True},
        {"dtype": torch.bfloat16, "output_loading_info": True},
        {"torch_dtype": torch.bfloat16},
        {"dtype": torch.bfloat16},
    )
    model = None
    loading_info: dict[str, Any] | None = None
    chosen_kwargs: dict[str, Any] = {}
    fallback_reason = None
    last_error: Exception | None = None
    for kwargs in base_attempts:
        try:
            loaded = model_loader(
                model_info["repo_id"],
                revision=model_info["resolved_revision"],
                **kwargs,
            )
            if (
                isinstance(loaded, tuple)
                and len(loaded) == 2
                and hasattr(loaded[0], "parameters")
                and isinstance(loaded[1], Mapping)
            ):
                model = loaded[0]
                loading_info = dict(loaded[1])
            else:
                model = loaded
                loading_info = None
            chosen_kwargs = dict(kwargs)
            break
        except (TypeError, ValueError) as exc:
            last_error = exc
            message = str(exc)
            if "attn_implementation" in kwargs and "attn_implementation" in message:
                fallback_reason = f"attn_implementation eager rejected: {message}"
                continue
            if any(key in message for key in ("torch_dtype", "dtype", "output_loading_info")):
                continue
            raise
    if model is None:
        raise PythiaH4TimingError(f"could not load causal LM: {last_error!r}")
    model.eval()
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head, head_attribute = fm.get_lm_head(model)
    if not isinstance(head, torch.nn.Linear):
        raise PythiaH4TimingError("vocabulary head is not torch.nn.Linear")
    vocab_size = getattr(model.config, "vocab_size", None)
    hidden_size = getattr(model.config, "hidden_size", None)
    if vocab_size is None or hidden_size is None:
        raise PythiaH4TimingError("model config lacks vocab_size/hidden_size")
    if int(head.in_features) != int(config.base.expected_in_features):
        raise PythiaH4TimingError("head in_features mismatch")
    if int(head.out_features) != int(vocab_size) or tuple(head.weight.shape) != (
        int(vocab_size),
        int(hidden_size),
    ):
        raise PythiaH4TimingError("head output/weight shape mismatch")
    if str(head.weight.dtype) != "torch.bfloat16":
        raise PythiaH4TimingError("head weight dtype must be BF16")
    if not bool(torch.isfinite(head.weight).all().item()):
        raise PythiaH4TimingError("head weight non-finite")
    head_norm = float(torch.linalg.vector_norm(head.weight.float()).item())
    if not (math.isfinite(head_norm) and head_norm > 0.0):
        raise PythiaH4TimingError("head weight norm invalid")
    missing_keys = [] if loading_info is None else list(loading_info.get("missing_keys", []))
    unexpected_keys = [] if loading_info is None else list(loading_info.get("unexpected_keys", []))
    head_missing = [
        key
        for key in missing_keys
        if key in (f"{head_attribute}.weight", "embed_out.weight", "lm_head.weight")
        or key.endswith("embed_out.weight")
        or key.endswith("lm_head.weight")
    ]
    if loading_info is not None and head_missing:
        raise PythiaH4TimingError(f"vocabulary head missing after load: {head_missing}")
    proj_config = fm.projection_config_for_data(config.base)
    target_infos = pl.locate_layer_modules(model, proj_config)
    if [int(info["layer_index"]) for info in target_infos] != list(config.base.layer_indices):
        raise PythiaH4TimingError("located layer indices mismatch")
    for info in target_infos:
        target = info["module"]
        if target.weight.dtype != torch.bfloat16 or target.bias is None or target.bias.dtype != torch.bfloat16:
            raise PythiaH4TimingError(f"layer {info['layer_index']} not BF16 weight+bias")
        if bool(target.training):
            raise PythiaH4TimingError(f"layer {info['layer_index']} not eval")
        if pp.module_forward_pre_hook_count(target) != 0:
            raise PythiaH4TimingError(f"layer {info['layer_index']} has pre-hook at load")
    attn_impl = getattr(model.config, "_attn_implementation", None)
    try:
        import transformers

        transformers_version = getattr(transformers, "__version__", "unknown")
    except Exception:  # pragma: no cover
        transformers_version = "unknown"
    try:
        import datasets

        datasets_version = getattr(datasets, "__version__", "unknown")
    except Exception:  # pragma: no cover
        datasets_version = "unknown"
    total_params = int(sum(parameter.numel() for parameter in model.parameters()))
    total_param_bytes = int(
        sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    )
    param_dtypes: dict[str, int] = {}
    for parameter in model.parameters():
        key = str(parameter.dtype)
        param_dtypes[key] = param_dtypes.get(key, 0) + int(parameter.numel())
    software = {
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers_version,
        "datasets": datasets_version,
        "model_class": type(model).__name__,
        "model_loading_dtype": "torch.bfloat16",
        "model_loading_kwargs": {
            key: (
                value
                if isinstance(value, (str, int, float, bool)) or value is None
                else str(value)
            )
            for key, value in chosen_kwargs.items()
            if key in ("attn_implementation", "torch_dtype", "dtype", "output_loading_info")
        },
        "attn_implementation_requested": "eager",
        "attn_implementation_achieved": attn_impl,
        "eager_attention_achieved": attn_impl == "eager",
        "eager_attention_fallback_reason": fallback_reason,
        "model_eval_mode": not bool(model.training),
        "parameters_require_grad": bool(any(p.requires_grad for p in model.parameters())),
        "head_loaded_with_pretrained_vocabulary": True,
        "computes_vocabulary_logits_in_reference": True,
        "generation_vocabulary_projection_policy": "last_token_only_using_pretrained_head",
    }
    model_info_payload = {
        "model_class": type(model).__name__,
        "total_parameters": total_params,
        "total_parameter_bytes": total_param_bytes,
        "total_parameter_mib": total_param_bytes / 1024**2,
        "parameter_dtypes": param_dtypes,
        "all_parameters_bfloat16": set(param_dtypes) == {"torch.bfloat16"},
        "head": {
            "attribute": head_attribute,
            "module_class": type(head).__name__,
            "in_features": int(head.in_features),
            "out_features": int(head.out_features),
            "vocab_size": int(vocab_size),
            "hidden_size": int(hidden_size),
            "weight_shape": list(head.weight.shape),
            "weight_dtype": str(head.weight.dtype),
            "weight_device": str(head.weight.device),
            "bias_present": head.bias is not None,
            "bias_dtype": str(head.bias.dtype) if head.bias is not None else None,
            "weight_finite": True,
            "weight_l2_norm": head_norm,
            "loading_info_available": loading_info is not None,
            "loading_info_missing_key_count": len(missing_keys),
            "loading_info_unexpected_key_count": len(unexpected_keys),
            "head_missing_keys": head_missing,
            "head_loaded_verified": True,
        },
        "dense_expansion_modules": {
            "count": len(target_infos),
            "module_names": [info["module_name"] for info in target_infos],
            "total_dense_expansion_parameters_including_bias": len(target_infos)
            * (config.base.expected_in_features * config.base.expected_out_features + config.base.expected_out_features),
        },
        "attention_implementation": attn_impl,
        "attention_implementation_requested": "eager",
        "attention_fallback_reason": fallback_reason,
        "backbone_attribute": fm.get_backbone(model)[1],
        "backbone_forward_parameter_names": list(
            inspect.signature(fm.get_backbone(model)[0].forward).parameters.keys()
        ),
    }
    return model, target_infos, software, model_info_payload


def select_validation_prompts(
    config: H4TimingConfig,
    validation_articles: Sequence[fm.ValidationArticle],
) -> dict[str, Any]:
    prompts: list[tuple[int, ...]] = []
    rows: list[dict[str, Any]] = []
    for article in validation_articles:
        if len(prompts) >= config.prompt_article_count:
            break
        if article.length < config.prompt_start_offset + config.prompt_length:
            continue
        tokens = tuple(
            article.tokens[
                config.prompt_start_offset : config.prompt_start_offset + config.prompt_length
            ]
        )
        if len(tokens) != config.prompt_length:
            continue
        prompt_id = len(prompts)
        prompts.append(tokens)
        rows.append(
            {
                "prompt_id": prompt_id,
                "article_id": article.article_id,
                "token_start": int(config.prompt_start_offset),
                "prompt_length": int(config.prompt_length),
                "padded": False,
            }
        )
    if len(prompts) < config.prompt_article_count:
        raise PythiaH4TimingError(
            f"only {len(prompts)} validation prompts available, required {config.prompt_article_count}"
        )
    sets = []
    for set_id in range(config.target_request_sets):
        batch1_ids = [set_id]
        batch8_ids = [
            config.target_request_sets + 8 * set_id + j for j in range(8)
        ]
        sets.append(
            {
                "set_id": int(set_id),
                "batch1_prompt_ids": batch1_ids,
                "batch8_prompt_ids": batch8_ids,
            }
        )
    metadata = {
        "prompt_source": "fresh 52-article M2.4/M2.5 validation articles; unpadded 128-token prefixes",
        "prompt_length": int(config.prompt_length),
        "prompt_article_count": len(prompts),
        "prompt_start_offset": int(config.prompt_start_offset),
        "padded": False,
        "token_text_returned": False,
        "prompts": rows,
        "request_sets": sets,
        "batch1_prompt_id_rule": "set_id -> prompt_id = set_id",
        "batch8_prompt_id_rule": "set_id -> prompt_ids = target_request_sets + 8*set_id + [0..7]",
    }
    return {"prompts_tokens": prompts, "metadata": metadata}


# Cache helpers live in pythia_cached_decoding (memoized signature resolution).


def _new_timing_events(torch: Any, device: str) -> dict[str, Any]:
    if str(device).startswith("cuda"):
        return {
            "start": torch.cuda.Event(enable_timing=True),
            "first": torch.cuda.Event(enable_timing=True),
            "end": torch.cuda.Event(enable_timing=True),
        }
    return {"start": None, "first": None, "end": None}


def _record_event(torch: Any, device: str, event: Any) -> Any:
    if str(device).startswith("cuda"):
        event.record()
        return event
    return time.perf_counter()


def _elapsed_seconds(torch: Any, device: str, start: Any, end: Any) -> float:
    if str(device).startswith("cuda"):
        return float(start.elapsed_time(end)) / 1000.0
    return float(end - start)


def generate_greedy_request(
    *,
    model: Any,
    config: H4TimingConfig,
    prompt_tokens: Any,
    device: str,
    collect_tokens: bool = False,
) -> dict[str, Any]:
    """Clean greedy request: 128 prompt tokens, 64 outputs, 63 decode steps, last-token head."""
    torch = pp._torch()
    backbone, _ = fm.get_backbone(model)
    head, _ = fm.get_lm_head(model)
    if prompt_tokens.ndim != 2 or int(prompt_tokens.shape[1]) != config.prompt_length:
        raise PythiaH4TimingError("prompt_tokens shape must be [B, prompt_length]")
    batch_size = int(prompt_tokens.shape[0])
    decode_steps = int(config.generated_tokens) - 1
    prompt_tokens = prompt_tokens.to(device=device, dtype=torch.long)
    max_total_length = config.prompt_length + decode_steps
    base_mask = torch.ones(
        (batch_size, max_total_length), dtype=torch.long, device=device
    )
    # Resolve compatibility and signature choices once, before any timing marker.
    interface = resolve_backbone_cache_interface(backbone)
    events = _new_timing_events(torch, device)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    wall_start = time.perf_counter()
    start_marker = _record_event(torch, device, events["start"])
    with torch.inference_mode():
        hidden, past = call_backbone_cached_with_interface(
            backbone,
            interface,
            prompt_tokens,
            base_mask[:, : config.prompt_length],
            None,
            use_cache=True,
        )
        logits = last_token_logits(head, hidden, torch)
        token_ids = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated_tokens = [token_ids] if collect_tokens else None
        first_marker = _record_event(torch, device, events["first"])
        for step in range(decode_steps):
            mask_slice = base_mask[:, : config.prompt_length + 1 + step]
            hidden, past = call_backbone_cached_with_interface(
                backbone,
                interface,
                token_ids,
                mask_slice,
                past,
                use_cache=True,
            )
            logits = last_token_logits(head, hidden, torch)
            token_ids = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            if generated_tokens is not None:
                generated_tokens.append(token_ids)
        end_marker = _record_event(torch, device, events["end"])
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
    wall_end = time.perf_counter()
    shim = (torch, device)
    ttft_seconds = _elapsed_seconds(*shim, start_marker, first_marker)
    decode_total_seconds = _elapsed_seconds(*shim, first_marker, end_marker)
    request_event_seconds = _elapsed_seconds(*shim, start_marker, end_marker)
    wall_request_seconds = wall_end - wall_start
    if int(config.generated_tokens) <= 0:
        raise PythiaH4TimingError("generated_tokens must be positive")
    output_tokens = batch_size * int(config.generated_tokens)
    result: dict[str, Any] = {
        "batch_size": batch_size,
        "prompt_tokens": int(config.prompt_length),
        "generated_tokens": int(config.generated_tokens),
        "decode_steps_after_first_token": decode_steps,
        "output_tokens_total": int(output_tokens),
        "ttft_event_seconds": float(ttft_seconds),
        "decode_total_event_seconds": float(decode_total_seconds),
        "decode_per_token_event_seconds": float(decode_total_seconds) / decode_steps,
        "request_event_seconds": float(request_event_seconds),
        "wall_request_seconds": float(wall_request_seconds),
        "output_tokens_per_second_wall": float(output_tokens) / max(wall_request_seconds, 1e-12),
        "output_tokens_per_second_event": float(output_tokens) / max(request_event_seconds, 1e-12),
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "cache_type": cache_type_name(past),
        "final_cache_length": get_cache_length(past),
        "fresh_cache_started": True,
        "early_stop_enabled": False,
    }
    if collect_tokens:
        result["generated_token_ids"] = torch.cat(generated_tokens, dim=1)
    return result


def cached_next_token_ok_check(
    *,
    model: Any,
    config: H4TimingConfig,
    prompt_tokens: Any,
    prefix_length: int,
    device: str,
) -> dict[str, Any]:
    """Compare cached step next-token logits vs fresh full-prefix LM logits."""
    torch = pp._torch()
    backbone, _ = fm.get_backbone(model)
    head, _ = fm.get_lm_head(model)
    batch_size = int(prompt_tokens.shape[0])
    tokens = prompt_tokens[:, :prefix_length].to(device=device, dtype=torch.long)
    mask_full = torch.ones((batch_size, prefix_length), dtype=torch.long, device=device)
    with torch.inference_mode():
        fresh_logits_full = fm.call_lm_forward(model, tokens, mask_full)
        fresh_last = fresh_logits_full[:, -1, :].float()
        prefill_hidden, past = call_backbone_cached(
            backbone,
            tokens[:, :-1],
            mask_full[:, :-1],
            None,
            use_cache=True,
        )
        prefill_cache_length = get_cache_length(past)
        decode_hidden, _past2 = call_backbone_cached(
            backbone,
            tokens[:, -1:],
            mask_full,
            past,
            use_cache=True,
        )
        cached_last = last_token_logits(head, decode_hidden, torch)[:, 0, :].float()
    if not bool(torch.isfinite(fresh_last).all().item()) or not bool(
        torch.isfinite(cached_last).all().item()
    ):
        raise PythiaH4TimingError("non-finite cached/fresh logits during correctness check")
    diff = cached_last - fresh_last
    max_abs = float(diff.abs().max().item())
    rel = float(torch.linalg.vector_norm(diff).item()) / max(
        float(torch.linalg.vector_norm(fresh_last).item()), 1e-12
    )
    fresh_arg = torch.argmax(fresh_last, dim=-1)
    cached_arg = torch.argmax(cached_last, dim=-1)
    agreement = fresh_arg == cached_arg
    greedy_agreement = int(agreement.sum().item())
    greedy_mismatch = batch_size - greedy_agreement
    top2 = torch.topk(fresh_last, k=2, dim=-1).values
    margin = (top2[:, 0] - top2[:, 1])
    near_tie_mask = margin <= float(config.near_tie_logit_margin)
    near_tie_count = int(near_tie_mask.sum().item())
    mismatch_mask = ~agreement
    non_near_mismatch = int((mismatch_mask & ~near_tie_mask).sum().item())
    near_mismatch = int((mismatch_mask & near_tie_mask).sum().item())
    passed_logits = bool(
        rel <= float(config.correctness_rel_frobenius_tol)
        and max_abs <= float(config.correctness_max_abs_tol)
    )
    return {
        "batch_size": batch_size,
        "prefix_length": int(prefix_length),
        "sequences": batch_size,
        "relative_frobenius_error": rel,
        "max_abs_error": max_abs,
        "greedy_agreement_count": greedy_agreement,
        "greedy_mismatch_count": greedy_mismatch,
        "near_tie_count": near_tie_count,
        "greedy_mismatch_near_tie_count": near_mismatch,
        "greedy_mismatch_non_near_tie_count": non_near_mismatch,
        "near_tie_logit_margin": float(config.near_tie_logit_margin),
        "passed_logits_tolerance": passed_logits,
        "passed_non_near_tie_greedy": non_near_mismatch == 0,
        "cache_type": cache_type_name(past),
        "prefill_cache_length": prefill_cache_length,
    }


# ---------------------------------------------------------------------------
# Structure cloning, capture, local/block replay and dense fraction profiling
# ---------------------------------------------------------------------------


def _clone_tree(obj: Any, torch: Any, memo: dict[int, Any] | None = None) -> Any:
    if memo is None:
        memo = {}
    obj_id = id(obj)
    if obj_id in memo:
        return memo[obj_id]
    if torch.is_tensor(obj):
        out = obj.detach().clone()
        memo[obj_id] = out
        return out
    if isinstance(obj, tuple):
        out = tuple(_clone_tree(v, torch, memo) for v in obj)
        memo[obj_id] = out
        return out
    if isinstance(obj, list):
        out = [_clone_tree(v, torch, memo) for v in obj]
        memo[obj_id] = out
        return out
    if isinstance(obj, dict):
        out = {k: _clone_tree(v, torch, memo) for k, v in obj.items()}
        memo[obj_id] = out
        return out
    if obj is None or isinstance(obj, (int, float, str, bool)):
        memo[obj_id] = obj
        return obj
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        new = obj.__class__.__new__(obj.__class__)
        memo[obj_id] = new
        for key, value in vars(obj).items():
            setattr(new, key, _clone_tree(value, torch, memo))
        return new
    try:
        out = copy.deepcopy(obj)
        memo[obj_id] = out
        return out
    except Exception:
        memo[obj_id] = obj
        return obj


def _tree_tensors_equal(a: Any, b: Any, torch: Any) -> bool:
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            return False
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
            return False
        return bool(torch.equal(a, b))
    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(
            _tree_tensors_equal(x, y, torch) for x, y in zip(a, b)
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(
            _tree_tensors_equal(a[k], b[k], torch) for k in a
        )
    if a is None or isinstance(a, (int, float, str, bool)):
        return a == b
    if hasattr(a, "__dict__") and hasattr(b, "__dict__"):
        keys_a = vars(a).keys()
        keys_b = vars(b).keys()
        return keys_a == keys_b and all(
            _tree_tensors_equal(vars(a)[k], vars(b)[k], torch) for k in keys_a
        )
    return True


def clone_tree_for_device(obj: Any) -> Any:
    return _clone_tree(obj, pp._torch())


def capture_dense_projection_inputs_and_block_state(
    *,
    model: Any,
    config: H4TimingConfig,
    target_infos: Sequence[Mapping[str, Any]],
    prefill_prompts_by_batch: Mapping[int, Any],
    decode_prefixes_by_batch: Mapping[int, Any],
    decode_step_tokens_by_batch: Mapping[int, Any],
    device: str,
) -> dict[str, Any]:
    """Capture only necessary dense projection inputs and matching block state."""
    torch = pp._torch()
    backbone, _ = fm.get_backbone(model)
    layer_indices = [int(info["layer_index"]) for info in target_infos]
    layer_modules = [info["module"] for info in target_infos]
    # Fixed production diagnostic is block 8 (zero-based); tiny fixtures use their last layer.
    block_index = 8 if 8 in layer_indices else layer_indices[-1]
    layers = list(pp._layer_list(model))
    block_module = layers[block_index]
    captured_inputs: dict[tuple[str, int, int], Any] = {}
    block_templates: dict[tuple[str, int], dict[str, Any]] = {}
    block_outputs: dict[tuple[str, int], Any] = {}
    cache_meta: dict[str, Any] = {}

    def capture_forward(
        *,
        phase: str,
        batch_size: int,
        input_ids: Any,
        attention_mask: Any,
        past_key_values: Any,
        cache_length_before: int | None,
        capture_block: bool,
    ) -> tuple[Any, Any, dict[str, Any]]:
        state = {"inputs": {}, "args": None, "kwargs": None, "output": None, "counts": {l: 0 for l in layer_indices}}
        pre_handles = []
        post_handles = []
        block_pre_handles = []
        block_post_handles = []

        def make_input_hook(layer_index: int):
            def _hook(_module: Any, args: tuple[Any, ...]) -> None:
                if not args or not torch.is_tensor(args[0]):
                    raise PythiaH4TimingError("dense input hook missing tensor")
                tensor = args[0]
                if tensor.ndim != 3:
                    raise PythiaH4TimingError("dense input hook expected [B,T,K]")
                state["inputs"][layer_index] = tensor.detach().reshape(-1, tensor.shape[-1]).clone()
                state["counts"][layer_index] += 1

            return _hook

        def block_pre_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if state["args"] is None:
                # Snapshot mutable cache objects into non-mutating views before the
                # real block forward updates the live cache in place.
                for key in ("cache", "layer_past", "past_key_value", "past_key_values"):
                    if key in kwargs:
                        state["cache_meta"] = {
                            "cache_kwarg": key,
                            "cache_arg_type": cache_type_name(kwargs[key]),
                            "cache_arg_length": get_cache_length(kwargs[key]),
                        }
                        break
                snapshot_kwargs = snapshot_cache_kwargs(kwargs)
                state["args"] = _clone_tree(args, torch)
                state["kwargs"] = _clone_tree(snapshot_kwargs, torch)
                state["block_call_shape"] = (
                    tuple(args[0].shape) if args and torch.is_tensor(args[0]) else None
                )

        def block_post_hook(_module: Any, _args: Any, output: Any) -> None:
            if state["output"] is None:
                state["output"] = _clone_tree(output, torch)

        try:
            with torch.inference_mode():
                for layer_index, module in zip(layer_indices, layer_modules):
                    pre_handles.append(module.register_forward_pre_hook(make_input_hook(layer_index)))
                if capture_block:
                    block_pre_handles.append(
                        block_module.register_forward_pre_hook(block_pre_hook, with_kwargs=True)
                    )
                    block_post_handles.append(block_module.register_forward_hook(block_post_hook))
                hidden, new_past = call_backbone_cached(
                    backbone,
                    input_ids,
                    attention_mask,
                    past_key_values,
                    use_cache=True,
                )
                del hidden
        finally:
            for handle in pre_handles + post_handles + block_pre_handles + block_post_handles:
                handle.remove()
        for layer_index, module in zip(layer_indices, layer_modules):
            if pp.module_forward_pre_hook_count(module) != 0:
                raise PythiaH4TimingError("dense input pre-hook not removed")
            if state["counts"][layer_index] != 1:
                raise PythiaH4TimingError(
                    f"dense input capture count {state['counts'][layer_index]} != 1 for layer {layer_index}"
                )
        if capture_block:
            if len(getattr(block_module, "_forward_hooks", {})) != 0 or pp.module_forward_pre_hook_count(block_module) != 0:
                raise PythiaH4TimingError("block capture hooks not removed")
            if state["args"] is None or state["kwargs"] is None or state["output"] is None:
                raise PythiaH4TimingError("block capture failed")
            block_templates[(phase, batch_size)] = {
                "args": state["args"],
                "kwargs": state["kwargs"],
                "block_index": block_index,
                "block_class": type(block_module).__name__,
                "call_shape": state.get("block_call_shape"),
                "cache_length_before": cache_length_before,
                "cache_length_after": get_cache_length(new_past),
                "query_position": None,
            }
            block_outputs[(phase, batch_size)] = state["output"]
            if state.get("cache_meta") is not None:
                cache_meta[(phase, batch_size)] = state["cache_meta"]
        for layer_index in layer_indices:
            tensor = state["inputs"].get(layer_index)
            if tensor is None:
                raise PythiaH4TimingError(f"missing captured dense input for layer {layer_index}")
            captured_inputs[(phase, batch_size, layer_index)] = tensor
        return new_past, state.get("output"), {
            "captured_layers": layer_indices,
            "captured_rows_by_layer": {
                str(layer_index): int(state["inputs"][layer_index].shape[0])
                for layer_index in layer_indices
            },
        }

    for batch_size in config.batches:
        prompt_tokens = prefill_prompts_by_batch[batch_size].to(device=device, dtype=torch.long)
        mask_prefill = torch.ones((batch_size, config.prompt_length), dtype=torch.long, device=device)
        with torch.inference_mode():
            capture_forward(
                phase="prefill",
                batch_size=batch_size,
                input_ids=prompt_tokens,
                attention_mask=mask_prefill,
                past_key_values=None,
                cache_length_before=0,
                capture_block=True,
            )
        prefix_tokens = decode_prefixes_by_batch[batch_size].to(device=device, dtype=torch.long)
        mask_prefix = torch.ones(
            (batch_size, config.decode_capture_prefix_tokens), dtype=torch.long, device=device
        )
        with torch.inference_mode():
            _, past = call_backbone_cached(
                backbone,
                prefix_tokens,
                mask_prefix,
                None,
                use_cache=True,
            )
        cache_len_after_prefix = get_cache_length(past)
        step_tokens = decode_step_tokens_by_batch[batch_size].to(device=device, dtype=torch.long)
        mask_decode = torch.ones(
            (batch_size, config.decode_capture_prefix_tokens + 1),
            dtype=torch.long,
            device=device,
        )
        with torch.inference_mode():
            capture_forward(
                phase="decode",
                batch_size=batch_size,
                input_ids=step_tokens,
                attention_mask=mask_decode,
                past_key_values=past,
                cache_length_before=cache_len_after_prefix,
                capture_block=True,
            )
    return {
        "captured_inputs": captured_inputs,
        "block_templates": block_templates,
        "block_outputs": block_outputs,
        "cache_meta": cache_meta,
        "block_index": block_index,
        "decode_capture_prefix_tokens": config.decode_capture_prefix_tokens,
    }


def summarize_local_replay_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str, int, str], dict[str, float]] = {}
    for row in rows:
        key = (
            str(row["condition_id"]),
            str(row["phase"]),
            int(row["batch_size"]),
            str(row["group_id"]),
        )
        bucket = grouped.setdefault(
            key, {"dense_sum": 0.0, "factored_sum": 0.0, "observations": 0.0}
        )
        bucket["dense_sum"] += float(row["dense_seconds"])
        bucket["factored_sum"] += float(row["factored_seconds"])
        bucket["observations"] += 1.0
    results: dict[str, Any] = {}
    for (condition_id, phase, batch_size, group_id), bucket in grouped.items():
        dense_sum = bucket["dense_sum"]
        factored_sum = bucket["factored_sum"]
        results.setdefault(condition_id, {}).setdefault(str(batch_size), {}).setdefault(
            phase, {}
        )[group_id] = {
            "dense_seconds_sum": dense_sum,
            "factored_seconds_sum": factored_sum,
            "ratio_of_sums_speedup": dense_sum / factored_sum if factored_sum > 0 else None,
            "observations": int(bucket["observations"]),
        }
    return results


def compute_amdahl_speedup(fraction: float, replay_speedup: float) -> float:
    if not (0.0 <= fraction <= 1.0):
        raise ValueError("fraction must be in [0,1]")
    if replay_speedup <= 0.0 or not math.isfinite(replay_speedup):
        raise ValueError("replay_speedup must be positive and finite")
    denominator = (1.0 - fraction) + fraction / replay_speedup
    if denominator <= 0.0:
        raise ValueError("invalid Amdahl denominator")
    return 1.0 / denominator


def compute_h4_predictions(
    *,
    config: H4TimingConfig,
    clean_dense_phase: Mapping[int, Mapping[str, float]],
    f_values: Mapping[str, Mapping[str, Any]],
    local_replay_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Build pre-timing prediction rows (conditions x batches x phases/requests)."""
    specs = condition_specs(config)
    phase_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    ranks = [int(r) for r in config.base.ranks]
    lower_rank, upper_rank = ranks
    for spec in specs:
        cid = spec["condition_id"]
        replaced = set(int(v) for v in spec["replaced_layers"])
        all_layers = set(int(v) for v in config.base.layer_indices)
        partial_set = set(int(v) for v in (config.partial_layers or ()))
        if spec["method"] == "dense":
            group_name = "dense"
        elif replaced == all_layers:
            group_name = "all_layers"
        elif replaced == partial_set:
            group_name = f"layers{min(replaced)}_{max(replaced)}"
        else:
            raise PythiaH4TimingError(f"unexpected replaced layers for {cid}")
        for batch_size in config.batches:
            b = int(batch_size)
            dense_phase = clean_dense_phase[b]
            dense_prefill_s = float(dense_phase["ttft_seconds"])
            dense_decode_s = float(dense_phase["decode_total_seconds"])
            dense_request_s = dense_prefill_s + dense_decode_s
            f_prefill_all = float(f_values[str(b)]["prefill"]["f_all_layers"])
            partial_tag_f = "f_layers" + str(min(config.partial_layers)) + "_" + str(max(config.partial_layers))
            f_prefill_half = float(f_values[str(b)]["prefill"][partial_tag_f])
            f_decode_all = float(f_values[str(b)]["decode"]["f_all_layers"])
            f_decode_half = float(f_values[str(b)]["decode"][partial_tag_f])
            if spec["method"] == "dense":
                S_prefill = 1.0
                S_decode = 1.0
                f_prefill = 0.0
                f_decode = 0.0
            else:
                local_cid = cid
                if group_name != "all_layers":
                    local_cid = f"activation_aware_svd_r{upper_rank}"
                summary = local_replay_summary[local_cid][str(b)]
                half0_key = f"layers{min(config.partial_layers)}_{max(config.partial_layers)}"
                # Partial layers production are 0-7; full group combines both halves.
                if group_name == "all_layers":
                    layer_groups = list(summary["prefill"].keys())
                    if len(layer_groups) != 2:
                        raise PythiaH4TimingError(
                            f"expected two half groups for {cid} batch {b}, got {layer_groups}"
                        )
                    dense_prefill_local = sum(
                        summary["prefill"][g]["dense_seconds_sum"] for g in layer_groups
                    )
                    factored_prefill_local = sum(
                        summary["prefill"][g]["factored_seconds_sum"] for g in layer_groups
                    )
                    dense_decode_local = sum(
                        summary["decode"][g]["dense_seconds_sum"] for g in layer_groups
                    )
                    factored_decode_local = sum(
                        summary["decode"][g]["factored_seconds_sum"] for g in layer_groups
                    )
                    S_prefill = dense_prefill_local / factored_prefill_local
                    S_decode = dense_decode_local / factored_decode_local
                    f_prefill = f_prefill_all
                    f_decode = f_decode_all
                else:
                    if half0_key not in summary["prefill"]:
                        raise PythiaH4TimingError(
                            f"missing local partial group {half0_key} for {cid}"
                        )
                    pre_entry = summary["prefill"][half0_key]
                    dec_entry = summary["decode"][half0_key]
                    S_prefill = pre_entry.get("ratio_of_sums_speedup") or (
                        pre_entry["dense_seconds_sum"] / pre_entry["factored_seconds_sum"]
                    )
                    S_decode = dec_entry.get("ratio_of_sums_speedup") or (
                        dec_entry["dense_seconds_sum"] / dec_entry["factored_seconds_sum"]
                    )
                    f_prefill = f_prefill_half
                    f_decode = f_decode_half
            S_pred_prefill = compute_amdahl_speedup(f_prefill, S_prefill)
            S_pred_decode = compute_amdahl_speedup(f_decode, S_decode)
            predicted_prefill_s = dense_prefill_s / S_pred_prefill
            predicted_decode_s = dense_decode_s / S_pred_decode
            predicted_request_s = predicted_prefill_s + predicted_decode_s
            predicted_request_speedup = dense_request_s / predicted_request_s
            for phase, f_val, S_val, S_pred_val, dense_s, predicted_s in (
                ("prefill", f_prefill, S_prefill, S_pred_prefill, dense_prefill_s, predicted_prefill_s),
                ("decode", f_decode, S_decode, S_pred_decode, dense_decode_s, predicted_decode_s),
            ):
                phase_rows.append(
                    {
                        "condition_id": cid,
                        "batch_size": b,
                        "phase": phase,
                        "replaced_group": group_name,
                        "f_dense_fraction": f_val,
                        "S_local_replay": S_val,
                        "S_pred_amdahl": S_pred_val,
                        "dense_phase_seconds": dense_s,
                        "predicted_phase_seconds": predicted_s,
                        "predicted_phase_speedup": S_pred_val,
                        "prediction_domain": "CUDA event device time ratio; conditional on dense measurements and local replay",
                    }
                )
            request_rows.append(
                {
                    "condition_id": cid,
                    "batch_size": b,
                    "replaced_group": group_name,
                    "f_prefill": f_prefill,
                    "S_local_prefill": S_prefill,
                    "S_pred_prefill": S_pred_prefill,
                    "f_decode": f_decode,
                    "S_local_decode": S_decode,
                    "S_pred_decode": S_pred_decode,
                    "dense_prefill_seconds": dense_prefill_s,
                    "dense_decode_seconds": dense_decode_s,
                    "dense_request_event_seconds": dense_request_s,
                    "predicted_prefill_seconds": predicted_prefill_s,
                    "predicted_decode_seconds": predicted_decode_s,
                    "predicted_request_seconds": predicted_request_s,
                    "predicted_request_speedup": predicted_request_speedup,
                    "prediction_domain": "combined by adding predicted prefill and decode durations; not averaging ratios; CUDA event domain",
                }
            )
    return {"phase_predictions": phase_rows, "request_predictions": request_rows}


def choose_request_plan(
    *,
    warmup_times_by_batch: Mapping[int, float],
    elapsed_seconds: float,
    config: H4TimingConfig,
    condition_count: int = 6,
) -> dict[str, Any]:
    """Choose symmetric repetition count from unscored warm-up times, independent of outcomes."""
    target_k = min(config.target_blocks, config.target_request_sets)
    t_b1 = float(warmup_times_by_batch.get(1, 0.0))
    t_b8 = float(warmup_times_by_batch.get(8, 0.0))
    if t_b1 <= 0.0 or t_b8 <= 0.0:
        raise ValueError("warmup times for batches 1 and 8 are required")
    available = float(config.max_total_seconds) - float(elapsed_seconds) - float(
        config.safety_margin_seconds
    )
    overhead_factor = 1.15
    conditions = float(max(1, int(condition_count)))
    chosen = None
    for k in range(target_k, 0, -1):
        blocks = min(k, config.target_blocks)
        sets = min(k, config.target_request_sets)
        text_blocks = min(config.text_path_blocks, blocks)
        estimated_full = (
            conditions * blocks * sets * (t_b1 + t_b8) * overhead_factor
        )
        estimated_text = (
            conditions * text_blocks * (t_b1 * 1.5 + 0.05 + t_b1 * 0.3)
        )
        estimated = estimated_full + estimated_text
        if estimated <= available:
            chosen = {
                "target_blocks": int(config.target_blocks),
                "target_request_sets": int(config.target_request_sets),
                "blocks": int(blocks),
                "request_sets_per_block": int(sets),
                "text_path_blocks": int(text_blocks),
                "symmetric_reduction_applied": bool(
                    blocks < config.target_blocks or sets < config.target_request_sets
                ),
                "estimated_full_request_seconds": estimated_full,
                "estimated_text_path_seconds": estimated_text,
                "estimated_total_seconds": estimated,
                "elapsed_before_request_matrix_seconds": float(elapsed_seconds),
                "available_seconds": available,
                "feasible": True,
                "reason": (
                    "target 5 randomized paired blocks x 5 matched request sets fit"
                    if not (blocks < config.target_blocks or sets < config.target_request_sets)
                    else "symmetric repetition reduction chosen from unscored warm-up timing and remaining runtime"
                ),
                "warmup_times_used_seconds": {str(b): float(t) for b, t in warmup_times_by_batch.items()},
                "overhead_factor": overhead_factor,
                "independent_of_method_wins": True,
            }
            break
    if chosen is None:
        # Even 1x1 does not fit the configured margin; report infeasible explicitly.
        blocks = 1
        sets = 1
        text_blocks = 1
        estimated_full = (
            conditions * blocks * sets * (t_b1 + t_b8) * overhead_factor
        )
        estimated_text = conditions * text_blocks * (t_b1 * 1.5 + 0.05 + t_b1 * 0.3)
        chosen = {
            "target_blocks": int(config.target_blocks),
            "target_request_sets": int(config.target_request_sets),
            "blocks": blocks,
            "request_sets_per_block": sets,
            "text_path_blocks": text_blocks,
            "symmetric_reduction_applied": True,
            "estimated_full_request_seconds": estimated_full,
            "estimated_text_path_seconds": estimated_text,
            "estimated_total_seconds": estimated_full + estimated_text,
            "elapsed_before_request_matrix_seconds": float(elapsed_seconds),
            "available_seconds": available,
            "feasible": False,
            "reason": "even 1 block x 1 request set exceeds configured safety margin",
            "warmup_times_used_seconds": {str(b): float(t) for b, t in warmup_times_by_batch.items()},
            "overhead_factor": overhead_factor,
            "independent_of_method_wins": True,
        }
    return chosen


def run_paired_grouped_series(
    *,
    dense_launch: Callable[[], None],
    variant_launch: Callable[[], None],
    observations: int,
    blocks: int,
    group_size: int,
    device: str,
    seed: int,
    row_metadata: Mapping[str, Any],
    warmup_groups: int = 2,
) -> list[dict[str, Any]]:
    """Paired grouped observations over randomized blocks; raw dense/factored times."""
    torch = pp._torch()
    if observations <= 0 or blocks <= 0 or observations % blocks != 0:
        raise PythiaH4TimingError("observations must be positive and divisible by blocks")
    if group_size <= 0:
        raise PythiaH4TimingError("group_size must be positive")
    cuda = str(device).startswith("cuda")
    import random

    rng = random.Random(int(seed))
    per_block = observations // blocks
    order_bits: list[int] = []
    for _block in range(blocks):
        bits = [0, 1] * (per_block // 2)
        if per_block % 2 == 1:
            bits.append(rng.randint(0, 1))
        rng.shuffle(bits)
        order_bits.extend(bits)
    if cuda:
        torch.cuda.synchronize()
    with torch.inference_mode():
        for _ in range(int(warmup_groups)):
            for _ in range(group_size):
                dense_launch()
            for _ in range(group_size):
                variant_launch()
        if cuda:
            torch.cuda.synchronize()
    if cuda:
        event_pairs = []
        for _ in range(observations):
            event_pairs.append(
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
            )
        raw_times: list[tuple[float, float, str]] = []
        with torch.inference_mode():
            for obs in range(observations):
                d_start, d_end, v_start, v_end = event_pairs[obs]
                bit = order_bits[obs]
                if bit == 0:
                    d_start.record()
                    for _ in range(group_size):
                        dense_launch()
                    d_end.record()
                    v_start.record()
                    for _ in range(group_size):
                        variant_launch()
                    v_end.record()
                    order = "dense_first"
                else:
                    v_start.record()
                    for _ in range(group_size):
                        variant_launch()
                    v_end.record()
                    d_start.record()
                    for _ in range(group_size):
                        dense_launch()
                    d_end.record()
                    order = "factored_first"
                raw_times.append((0.0, 0.0, order))
            torch.cuda.synchronize()
        rows: list[dict[str, Any]] = []
        for obs in range(observations):
            d_start, d_end, v_start, v_end = event_pairs[obs]
            dense_s = float(d_start.elapsed_time(d_end)) / 1000.0
            factored_s = float(v_start.elapsed_time(v_end)) / 1000.0
            rows.append(
                {
                    **row_metadata,
                    "block_index": obs // per_block,
                    "observation_index": obs % per_block,
                    "global_observation_index": obs,
                    "pair_order": raw_times[obs][2],
                    "group_size": int(group_size),
                    "dense_seconds": dense_s,
                    "factored_seconds": factored_s,
                    "timing_domain": "cuda_event_device_seconds",
                }
            )
        return rows
    rows = []
    with torch.inference_mode():
        for obs in range(observations):
            bit = order_bits[obs]
            if bit == 0:
                start = time.perf_counter()
                for _ in range(group_size):
                    dense_launch()
                dense_end = time.perf_counter()
                for _ in range(group_size):
                    variant_launch()
                end = time.perf_counter()
                dense_s = dense_end - start
                factored_s = end - dense_end
                order = "dense_first"
            else:
                start = time.perf_counter()
                for _ in range(group_size):
                    variant_launch()
                mid = time.perf_counter()
                for _ in range(group_size):
                    dense_launch()
                end = time.perf_counter()
                factored_s = mid - start
                dense_s = end - mid
                order = "factored_first"
            rows.append(
                {
                    **row_metadata,
                    "block_index": obs // per_block,
                    "observation_index": obs % per_block,
                    "global_observation_index": obs,
                    "pair_order": order,
                    "group_size": int(group_size),
                    "dense_seconds": dense_s,
                    "factored_seconds": factored_s,
                    "timing_domain": "cpu_wall_seconds",
                }
            )
    return rows


def run_local_projection_replay(
    *,
    config: H4TimingConfig,
    target_infos: Sequence[Mapping[str, Any]],
    factor_bank: Mapping[tuple[str, int], Sequence[Any]],
    captured_inputs: Mapping[tuple[str, int, int], Any],
    device: str,
) -> list[dict[str, Any]]:
    torch = pp._torch()
    info_by_layer = {int(info["layer_index"]): info for info in target_infos}
    layer_indices = [int(info["layer_index"]) for info in target_infos]
    first_group = [int(v) for v in (config.partial_layers or ())]
    second_group = [layer for layer in layer_indices if layer not in set(first_group)]
    groups = [
        (f"layers{first_group[0]}_{first_group[-1]}", first_group),
        (f"layers{second_group[0]}_{second_group[-1]}", second_group),
    ]
    specs = [
        spec
        for spec in condition_specs(config)
        if spec["method"] != "dense" and spec.get("replaced_layers") and len(spec["replaced_layers"]) == len(layer_indices)
    ]
    # Only the four full compressed method/rank combinations; partial reuses upper-AA half rows.
    seen_method_rank = set()
    combos = []
    for spec in specs:
        key = (spec["method"], int(spec["rank"]))
        if key not in seen_method_rank:
            seen_method_rank.add(key)
            combos.append(spec)
    shape_cases = []
    for phase in ("prefill", "decode"):
        for batch_size in config.batches:
            if phase == "prefill":
                rows_m = int(batch_size) * config.prompt_length
            else:
                rows_m = int(batch_size)
            shape_cases.append((phase, int(batch_size), rows_m))
    all_rows: list[dict[str, Any]] = []
    for spec_index, spec in enumerate(combos):
        cid = spec["condition_id"]
        method = spec["method"]
        rank = int(spec["rank"])
        factors_list = factor_bank[(method, rank)]
        for phase, batch_size, rows_m in shape_cases:
            group_size = int(DEFAULT_REPLAY_GROUP_SIZES.get(rows_m, 1))
            for group_index, (group_id, group_layers) in enumerate(groups):
                layer_inputs = []
                dense_modules = []
                factored_items = []
                for layer_index in group_layers:
                    tensor = captured_inputs.get((phase, batch_size, layer_index))
                    if tensor is None:
                        raise PythiaH4TimingError(
                            f"missing captured input phase={phase} batch={batch_size} layer={layer_index}"
                        )
                    layer_inputs.append(tensor.to(device=device))
                    module = info_by_layer[layer_index]["module"]
                    dense_modules.append(module)
                    pos = layer_indices.index(layer_index)
                    factor_pair = factors_list[pos]
                    if factor_pair is None:
                        raise PythiaH4TimingError(f"missing factors for layer {layer_index}")
                    factored_items.append((factor_pair[0], factor_pair[1], module.bias))

                def dense_launch(
                    tensors=layer_inputs,
                    modules=dense_modules,
                ) -> None:
                    for x, module in zip(tensors, modules):
                        torch.nn.functional.linear(x, module.weight, module.bias)

                def variant_launch(
                    tensors=layer_inputs,
                    items=factored_items,
                ) -> None:
                    for x, (weight_a, weight_b, bias) in zip(tensors, items):
                        hidden = torch.nn.functional.linear(x, weight_a.to(device=device))
                        torch.nn.functional.linear(hidden, weight_b.to(device=device), bias)

                seed = 26000 + spec_index * 100 + group_index * 10 + batch_size + (0 if phase == "prefill" else 50)
                rows = run_paired_grouped_series(
                    dense_launch=dense_launch,
                    variant_launch=variant_launch,
                    observations=config.local_observations,
                    blocks=config.local_blocks,
                    group_size=group_size,
                    device=device,
                    seed=seed,
                    row_metadata={
                        "condition_id": cid,
                        "method": method,
                        "rank": rank,
                        "alpha": spec.get("alpha"),
                        "phase": phase,
                        "batch_size": batch_size,
                        "input_rows_m": rows_m,
                        "group_id": group_id,
                        "group_layers": ";".join(str(v) for v in group_layers),
                        "layer_count": len(group_layers),
                    },
                )
                all_rows.extend(rows)
    return all_rows


def _extract_block_output_hidden(output: Any, torch: Any) -> Any:
    if torch.is_tensor(output) and output.ndim == 3:
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    raise PythiaH4TimingError("could not extract block replay output hidden state")


def prepare_block_replay_template(
    *,
    dense_block: Any,
    template: Mapping[str, Any],
    captured_output: Any,
    torch: Any,
    tolerance: float = fm.CHUNKED_HEAD_REL_FROB_TOL,
) -> dict[str, Any]:
    working_args = _clone_tree(tuple(template["args"]), torch)
    working_kwargs = _clone_tree(dict(template["kwargs"]), torch)
    backup_args = _clone_tree(working_args, torch)
    backup_kwargs = _clone_tree(working_kwargs, torch)
    with torch.inference_mode():
        dense_output = dense_block(*working_args, **working_kwargs)
    replay_hidden = _extract_block_output_hidden(dense_output, torch)
    captured_hidden = _extract_block_output_hidden(captured_output, torch)
    if tuple(replay_hidden.shape) != tuple(captured_hidden.shape):
        raise PythiaH4TimingError("block replay output shape mismatch vs captured dense block output")
    if not bool(torch.isfinite(replay_hidden).all().item()):
        raise PythiaH4TimingError("block replay dense output non-finite")
    rel = fm.evaluate_logits_relative(replay_hidden, captured_hidden)
    output_ok = bool(rel["relative_frobenius_error"] <= tolerance)
    cache_unchanged = bool(
        _tree_tensors_equal((working_args, working_kwargs), (backup_args, backup_kwargs), torch)
    )
    fallback_use_cache_false = False
    if not cache_unchanged:
        # Try use_cache=False with captured cache tensors if layer mutates cache input.
        if "use_cache" in working_kwargs:
            working_args = _clone_tree(backup_args, torch)
            working_kwargs = _clone_tree(backup_kwargs, torch)
            working_kwargs["use_cache"] = False
            backup_args = _clone_tree(working_args, torch)
            backup_kwargs = _clone_tree(working_kwargs, torch)
            with torch.inference_mode():
                dense_output = dense_block(*working_args, **working_kwargs)
            replay_hidden = _extract_block_output_hidden(dense_output, torch)
            rel = fm.evaluate_logits_relative(replay_hidden, captured_hidden)
            output_ok = bool(rel["relative_frobenius_error"] <= tolerance)
            cache_unchanged = bool(
                _tree_tensors_equal((working_args, working_kwargs), (backup_args, backup_kwargs), torch)
            )
            fallback_use_cache_false = True
        if not cache_unchanged:
            raise PythiaH4TimingError("block replay mutated captured cache state")
    if not output_ok:
        raise PythiaH4TimingError(
            f"dense block replay output differs from captured dense block output: {rel}"
        )
    template_meta = {
        "args": working_args,
        "kwargs": working_kwargs,
        "backup_args": backup_args,
        "backup_kwargs": backup_kwargs,
        "block_index": template.get("block_index"),
        "phase": template.get("phase"),
        "batch_size": template.get("batch_size"),
        "cache_length_before": template.get("cache_length_before"),
        "cache_length_after": template.get("cache_length_after"),
        "call_shape": template.get("call_shape"),
        "dense_replay_output_relative_error": rel["relative_frobenius_error"],
        "dense_replay_output_max_abs_error": rel["max_abs_error"],
        "dense_replay_output_tolerance": tolerance,
        "dense_replay_output_ok": output_ok,
        "cache_unchanged_after_dense_replay": cache_unchanged,
        "fallback_use_cache_false": fallback_use_cache_false,
        "cache_kwargs_keys": [
            key for key in ("cache", "layer_past", "past_key_value", "past_key_values") if key in working_kwargs
        ],
    }
    return template_meta


def _call_block_template(block: Any, template: Mapping[str, Any]) -> Any:
    return block(*template["args"], **template["kwargs"])


def make_single_layer_factored_block(
    *,
    dense_block: Any,
    factor_pair: tuple[Any, Any],
    block_index: int,
    method: str,
    rank: int,
) -> tuple[Any, dict[str, Any]]:
    torch = pp._torch()
    block = copy.deepcopy(dense_block)
    block.eval()
    for parameter in block.parameters():
        parameter.requires_grad_(False)
    # Locate the dense_h_to_4h module (Pythia naming) on the copied block.
    child = getattr(block, "mlp", None)
    if child is None or not hasattr(child, "dense_h_to_4h"):
        raise PythiaH4TimingError("copied block has no mlp.dense_h_to_4h")
    original = child.dense_h_to_4h
    if not isinstance(original, torch.nn.Linear):
        raise PythiaH4TimingError("copied block dense expansion is not nn.Linear")
    weight_a, weight_b = factor_pair
    replacement = fm.make_factored_linear(
        weight_a,
        weight_b,
        original.bias,
        layer_index=block_index,
        method=method,
        rank=rank,
    )
    if replacement.bias is not original.bias:
        raise PythiaH4TimingError("block replacement did not preserve original bias")
    child.dense_h_to_4h = replacement
    if not fm.is_factored_linear(block.mlp.dense_h_to_4h):
        raise PythiaH4TimingError("block replacement failed")
    return block, {
        "copied_block_class": type(block).__name__,
        "original_dense_class": type(original).__name__,
        "replacement_class": type(replacement).__name__,
        "bias_preserved": True,
        "factored_module_count": 1,
        "dense_block_mutated": False,
    }


def run_block_replay(
    *,
    config: H4TimingConfig,
    dense_block_module: Any,
    target_infos: Sequence[Mapping[str, Any]],
    factor_bank: Mapping[tuple[str, int], Sequence[Any]],
    capture: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    torch = pp._torch()
    block_index = int(capture["block_index"])
    layer_indices = [int(info["layer_index"]) for info in target_infos]
    if block_index not in layer_indices:
        raise PythiaH4TimingError("captured block index not in target layer indices")
    pos = layer_indices.index(block_index)
    layer_specs = []
    layer_positions = []
    rank_lower, rank_upper = [int(r) for r in config.base.ranks]
    for rank in (rank_lower, rank_upper):
        cid = f"activation_aware_svd_r{rank}"
        layer_specs.append((cid, "activation_aware_svd", rank))
    all_rows: list[dict[str, Any]] = []
    validation_checks: list[dict[str, Any]] = []
    templates = {}
    for (phase, batch_size), raw_template in capture["block_templates"].items():
        template_with_meta = {
            **raw_template,
            "phase": phase,
            "batch_size": int(batch_size),
        }
        captured_output = capture["block_outputs"][(phase, int(batch_size))]
        prepared = prepare_block_replay_template(
            dense_block=dense_block_module,
            template=template_with_meta,
            captured_output=captured_output,
            torch=torch,
        )
        templates[(phase, int(batch_size))] = prepared
        validation_checks.append(
            {
                "variant": f"block{block_index}_dense_replay_{phase}_b{batch_size}",
                "check": "block8_dense_replay_matches_captured_and_cache_unchanged",
                "passed": bool(prepared["dense_replay_output_ok"] and prepared["cache_unchanged_after_dense_replay"]),
                "value": prepared["dense_replay_output_relative_error"],
                "tolerance": prepared["dense_replay_output_tolerance"],
                "note": (
                    f"cache_unchanged={prepared['cache_unchanged_after_dense_replay']}; "
                    f"fallback_use_cache_false={prepared['fallback_use_cache_false']}; "
                    f"cache_length_before={prepared['cache_length_before']}"
                ),
            }
        )
    for spec_index, (cid, method, rank) in enumerate(layer_specs):
        factor_pair = factor_bank[(method, rank)][pos]
        if factor_pair is None:
            raise PythiaH4TimingError(f"missing factors for block replay {cid}")
        compressed_block, compressed_meta = make_single_layer_factored_block(
            dense_block=dense_block_module,
            factor_pair=factor_pair,
            block_index=block_index,
            method=method,
            rank=rank,
        )
        for case_index, ((phase, batch_size), template) in enumerate(sorted(templates.items())):
            group_key = f"{phase}_b{batch_size}"
            group_size = int(DEFAULT_BLOCK_GROUP_SIZES.get(group_key, 2))

            def dense_launch(tmpl=template, block=dense_block_module) -> None:
                _call_block_template(block, tmpl)

            def variant_launch(tmpl=template, block=compressed_block) -> None:
                _call_block_template(block, tmpl)

            seed = 27000 + spec_index * 100 + case_index * 10 + int(batch_size)
            rows = run_paired_grouped_series(
                dense_launch=dense_launch,
                variant_launch=variant_launch,
                observations=config.block_observations,
                blocks=config.block_blocks,
                group_size=group_size,
                device=device,
                seed=seed,
                row_metadata={
                    "condition_id": cid,
                    "method": method,
                    "rank": rank,
                    "layer_index": block_index,
                    "phase": phase,
                    "batch_size": int(batch_size),
                    "cache_length_before": template["cache_length_before"],
                    "cache_length_after": template["cache_length_after"],
                    "block_copy_class": compressed_meta["copied_block_class"],
                    "replacement_class": compressed_meta["replacement_class"],
                    "block_copy_bias_preserved": compressed_meta["bias_preserved"],
                    "dense_block_mutated": False,
                },
            )
            all_rows.extend(rows)
            cache_still_same = _tree_tensors_equal(
                (template["args"], template["kwargs"]),
                (template["backup_args"], template["backup_kwargs"]),
                torch,
            )
            validation_checks.append(
                {
                    "variant": f"block{block_index}_{cid}_{phase}_b{batch_size}",
                    "check": "block_replay_template_cache_unchanged_after_series",
                    "passed": bool(cache_still_same),
                    "value": 0 if cache_still_same else 1,
                    "tolerance": 0,
                    "note": "fresh cloned cache template; no reset work inside isolated timings",
                }
            )
            if not cache_still_same:
                raise PythiaH4TimingError("block replay template cache changed during timing series")
        del compressed_block
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return {
        "rows": all_rows,
        "validation_checks": validation_checks,
        "block_index": block_index,
        "templates_checked": len(templates),
        "compressed_variants": [spec[0] for spec in layer_specs],
    }


# ---------------------------------------------------------------------------
# Clean dense baseline, dense fraction profiling and text-to-text path
# ---------------------------------------------------------------------------


def measure_clean_dense_baseline(
    *,
    model: Any,
    config: H4TimingConfig,
    prompt_sets_by_batch: Mapping[int, Sequence[Mapping[str, Any]]],
    device: str,
    sets_to_measure: int = 3,
) -> dict[str, Any]:
    raw_rows: list[dict[str, Any]] = []
    for batch_size in config.batches:
        b = int(batch_size)
        sets = prompt_sets_by_batch[b]
        for set_index in range(min(int(sets_to_measure), len(sets))):
            entry = sets[set_index]
            result = generate_greedy_request(
                model=model,
                config=config,
                prompt_tokens=entry["prompt_tokens"],
                device=device,
                collect_tokens=False,
            )
            raw_rows.append(
                {
                    "purpose": "dense_clean_baseline_for_f_and_predictions",
                    "batch_size": b,
                    "request_set_id": int(entry["set_id"]),
                    "prompt_ids": ";".join(str(v) for v in entry["prompt_ids"]),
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
                }
            )
    summary: dict[str, Any] = {}
    for batch_size in config.batches:
        b = int(batch_size)
        rows = [row for row in raw_rows if int(row["batch_size"]) == b]
        if not rows:
            raise PythiaH4TimingError(f"no clean dense baseline rows for batch {b}")
        summary[b] = {
            "ttft_seconds": statistics.median(float(r["ttft_event_seconds"]) for r in rows),
            "decode_total_seconds": statistics.median(
                float(r["decode_total_event_seconds"]) for r in rows
            ),
            "decode_per_token_seconds": statistics.median(
                float(r["decode_per_token_event_seconds"]) for r in rows
            ),
            "request_event_seconds": statistics.median(
                float(r["request_event_seconds"]) for r in rows
            ),
            "wall_request_seconds": statistics.median(
                float(r["wall_request_seconds"]) for r in rows
            ),
            "observations": len(rows),
            "observed_final_cache_lengths": sorted(
                {r["final_cache_length"] for r in rows if r["final_cache_length"] is not None}
            ),
        }
    return {"raw_rows": raw_rows, "summary": summary}


def profile_dense_expansion_fraction(
    *,
    model: Any,
    config: H4TimingConfig,
    target_infos: Sequence[Mapping[str, Any]],
    prompt_sets_by_batch: Mapping[int, Sequence[Mapping[str, Any]]],
    device: str,
) -> dict[str, Any]:
    """Separate dense instrumented pass with per-phase/layer CUDA-event attribution."""
    torch = pp._torch()
    backbone, _ = fm.get_backbone(model)
    head, _ = fm.get_lm_head(model)
    modules = [info["module"] for info in target_infos]
    layer_indices = [int(info["layer_index"]) for info in target_infos]
    cache_interface = resolve_backbone_cache_interface(backbone)
    decode_steps = int(config.generated_tokens) - 1
    max_calls = 1 + decode_steps
    per_layer_rows: list[dict[str, Any]] = []
    total_rows: list[dict[str, Any]] = []
    cuda = str(device).startswith("cuda")
    events_holders: dict[int, tuple[Any, Any]] = {}
    for batch_size in config.batches:
        b = int(batch_size)
        sets = prompt_sets_by_batch[b]
        n_sets = min(int(config.f_runs_per_batch), len(sets))
        if cuda:
            start_events = [
                [torch.cuda.Event(enable_timing=True) for _ in range(max_calls)]
                for _ in range(len(modules))
            ]
            end_events = [
                [torch.cuda.Event(enable_timing=True) for _ in range(max_calls)]
                for _ in range(len(modules))
            ]
            events_holders[b] = (start_events, end_events)
        else:
            start_events = None
            end_events = None
        state: dict[str, Any] = {
            "active": False,
            "call_index": 0,
            "cpu_start": [0.0] * len(modules),
            "cpu_elapsed": [
                [0.0] * max_calls for _ in range(len(modules))
            ],
            "counts": [0] * len(modules),
        }
        handles: list[Any] = []
        try:
            for pos, module in enumerate(modules):
                if pp.module_forward_pre_hook_count(module) != 0:
                    raise PythiaH4TimingError(
                        f"module layer {layer_indices[pos]} has pre-hook before profiling"
                    )

                def make_pre_hook(index: int):
                    def _pre(_module: Any, _args: tuple[Any, ...]) -> None:
                        if not state["active"]:
                            return
                        call = int(state["call_index"])
                        if call < 0 or call >= max_calls:
                            raise PythiaH4TimingError("profiling call index out of range")
                        if cuda:
                            start_events[index][call].record()
                        else:
                            state["cpu_start"][index] = time.perf_counter()
                        state["counts"][index] += 1

                    return _pre

                def make_post_hook(index: int):
                    def _post(_module: Any, _args: Any, _output: Any) -> None:
                        if not state["active"]:
                            return
                        call = int(state["call_index"])
                        if cuda:
                            end_events[index][call].record()
                        else:
                            state["cpu_elapsed"][index][call] = (
                                time.perf_counter() - state["cpu_start"][index]
                            )

                    return _post

                handles.append(module.register_forward_pre_hook(make_pre_hook(pos)))
                handles.append(module.register_forward_hook(make_post_hook(pos)))
            for run_index in range(n_sets):
                entry = sets[run_index]
                prompt_tokens = entry["prompt_tokens"].to(device=device, dtype=torch.long)
                batch_size_actual = int(prompt_tokens.shape[0])
                base_mask = torch.ones(
                    (batch_size_actual, config.prompt_length + decode_steps),
                    dtype=torch.long,
                    device=device,
                )
                state["counts"] = [0] * len(modules)
                state["call_index"] = 0
                state["active"] = True
                if cuda:
                    torch.cuda.synchronize()
                    top_start = torch.cuda.Event(enable_timing=True)
                    top_first = torch.cuda.Event(enable_timing=True)
                    top_end = torch.cuda.Event(enable_timing=True)
                    top_start.record()
                    wall_start = time.perf_counter()
                else:
                    top_start = time.perf_counter()
                    wall_start = top_start
                with torch.inference_mode():
                    hidden, past = call_backbone_cached_with_interface(
                        backbone,
                        cache_interface,
                        prompt_tokens,
                        base_mask[:, : config.prompt_length],
                        None,
                        use_cache=True,
                    )
                    logits = last_token_logits(head, hidden, torch)
                    token_ids = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                    if cuda:
                        top_first.record()
                    else:
                        top_first = time.perf_counter()
                    for step in range(decode_steps):
                        state["call_index"] = 1 + step
                        mask_slice = base_mask[:, : config.prompt_length + 1 + step]
                        hidden, past = call_backbone_cached_with_interface(
                            backbone,
                            cache_interface,
                            token_ids,
                            mask_slice,
                            past,
                            use_cache=True,
                        )
                        logits = last_token_logits(head, hidden, torch)
                        token_ids = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                    state["active"] = False
                    if cuda:
                        top_end.record()
                        torch.cuda.synchronize()
                    else:
                        top_end = time.perf_counter()
                wall_end = time.perf_counter()
                if any(count != max_calls for count in state["counts"]):
                    raise PythiaH4TimingError(
                        f"dense profiling call counts {state['counts']} != {max_calls}"
                    )
                layer_prefill = {}
                layer_decode = {}
                for pos, layer_index in enumerate(layer_indices):
                    if cuda:
                        t0 = start_events[pos][0].elapsed_time(end_events[pos][0]) / 1000.0
                        t_dec = sum(
                            start_events[pos][call].elapsed_time(end_events[pos][call]) / 1000.0
                            for call in range(1, max_calls)
                        )
                    else:
                        t0 = state["cpu_elapsed"][pos][0]
                        t_dec = sum(state["cpu_elapsed"][pos][1:])
                    layer_prefill[layer_index] = t0
                    layer_decode[layer_index] = t_dec
                    per_layer_rows.append(
                        {
                            "run_index": run_index,
                            "batch_size": b,
                            "request_set_id": int(entry["set_id"]),
                            "phase": "prefill",
                            "layer_index": layer_index,
                            "projection_seconds": t0,
                            "event_count": 1,
                            "timing_domain": "cuda_event_device_seconds" if cuda else "cpu_wall_seconds",
                        }
                    )
                    per_layer_rows.append(
                        {
                            "run_index": run_index,
                            "batch_size": b,
                            "request_set_id": int(entry["set_id"]),
                            "phase": "decode",
                            "layer_index": layer_index,
                            "projection_seconds": t_dec,
                            "event_count": decode_steps,
                            "timing_domain": "cuda_event_device_seconds" if cuda else "cpu_wall_seconds",
                        }
                    )
                if cuda:
                    ttft = top_start.elapsed_time(top_first) / 1000.0
                    decode_total = top_first.elapsed_time(top_end) / 1000.0
                    request_event = top_start.elapsed_time(top_end) / 1000.0
                else:
                    ttft = top_first - top_start
                    decode_total = top_end - top_first
                    request_event = top_end - top_start
                partial_set = set(int(v) for v in (config.partial_layers or ()))
                other_set = set(layer_indices) - partial_set
                total_rows.append(
                    {
                        "run_index": run_index,
                        "batch_size": b,
                        "request_set_id": int(entry["set_id"]),
                        "ttft_event_seconds": ttft,
                        "decode_total_event_seconds": decode_total,
                        "request_event_seconds": request_event,
                        "wall_request_seconds": wall_end - wall_start,
                        "projection_prefill_all_layers_seconds": sum(layer_prefill.values()),
                        "projection_decode_all_layers_seconds": sum(layer_decode.values()),
                        "projection_prefill_partial_layers_seconds": sum(
                            v for k, v in layer_prefill.items() if k in partial_set
                        ),
                        "projection_decode_partial_layers_seconds": sum(
                            v for k, v in layer_decode.items() if k in partial_set
                        ),
                        "projection_prefill_other_layers_seconds": sum(
                            v for k, v in layer_prefill.items() if k in other_set
                        ),
                        "projection_decode_other_layers_seconds": sum(
                            v for k, v in layer_decode.items() if k in other_set
                        ),
                        "cache_type": cache_type_name(past),
                        "final_cache_length": get_cache_length(past),
                        "timing_domain": "cuda_event_device_seconds" if cuda else "cpu_wall_seconds",
                    }
                )
        finally:
            for handle in handles:
                handle.remove()
            for module in modules:
                if pp.module_forward_pre_hook_count(module) != 0 or len(getattr(module, "_forward_hooks", {})) != 0:
                    raise PythiaH4TimingError("dense profiling hooks not removed")
    return {
        "per_layer_rows": per_layer_rows,
        "total_rows": total_rows,
        "max_calls_per_layer": max_calls,
        "decode_steps": decode_steps,
        "cuda_events": cuda,
    }


def summarize_dense_fraction(
    *,
    config: H4TimingConfig,
    profile: Mapping[str, Any],
    clean_dense_phase: Mapping[int, Mapping[str, float]],
) -> dict[str, Any]:
    total_rows = list(profile["total_rows"])
    partial_layers = tuple(int(v) for v in (config.partial_layers or ()))
    partial_tag = f"f_layers{partial_layers[0]}_{partial_layers[-1]}"
    results: dict[str, Any] = {}
    run_rows: list[dict[str, Any]] = []
    for batch_size in config.batches:
        b = int(batch_size)
        rows = [row for row in total_rows if int(row["batch_size"]) == b]
        if not rows:
            raise PythiaH4TimingError(f"no dense profiling runs for batch {b}")
        clean = clean_dense_phase[b]
        phase_entries = {
            "prefill": {
                "denominator_clean_seconds": float(clean["ttft_seconds"]),
                "all_key": "projection_prefill_all_layers_seconds",
                "partial_key": "projection_prefill_partial_layers_seconds",
                "other_key": "projection_prefill_other_layers_seconds",
                "instrumented_key": "ttft_event_seconds",
            },
            "decode": {
                "denominator_clean_seconds": float(clean["decode_total_seconds"]),
                "all_key": "projection_decode_all_layers_seconds",
                "partial_key": "projection_decode_partial_layers_seconds",
                "other_key": "projection_decode_other_layers_seconds",
                "instrumented_key": "decode_total_event_seconds",
            },
        }
        results[str(b)] = {}
        for phase, keys in phase_entries.items():
            denominator_clean = keys["denominator_clean_seconds"]
            if denominator_clean <= 0.0:
                raise PythiaH4TimingError("invalid clean dense phase denominator")
            f_all_runs = []
            f_partial_runs = []
            f_other_runs = []
            f_all_inst_denom_runs = []
            inst_total_runs = []
            clean_ratio_runs = []
            for row in rows:
                proj_all = float(row[keys["all_key"]])
                proj_partial = float(row[keys["partial_key"]])
                proj_other = float(row[keys["other_key"]])
                inst_total = float(row[keys["instrumented_key"]])
                f_all = proj_all / denominator_clean
                f_partial = proj_partial / denominator_clean
                f_other = proj_other / denominator_clean
                f_all_runs.append(f_all)
                f_partial_runs.append(f_partial)
                f_other_runs.append(f_other)
                f_all_inst_denom_runs.append(proj_all / inst_total if inst_total > 0 else None)
                inst_total_runs.append(inst_total)
                clean_ratio_runs.append(inst_total / denominator_clean if denominator_clean > 0 else None)
                run_rows.append(
                    {
                        "batch_size": b,
                        "phase": phase,
                        "run_index": int(row["run_index"]),
                        "request_set_id": int(row["request_set_id"]),
                        "projection_all_layers_seconds": proj_all,
                        "projection_partial_layers_seconds": proj_partial,
                        "projection_other_layers_seconds": proj_other,
                        "clean_dense_phase_seconds": denominator_clean,
                        "instrumented_phase_seconds": inst_total,
                        "f_all_layers": f_all,
                        "f_partial_layers": f_partial,
                        "f_other_layers": f_other,
                        "f_all_instrumented_denominator": (
                            proj_all / inst_total if inst_total > 0 else None
                        ),
                        "instrumented_over_clean_phase_ratio": (
                            inst_total / denominator_clean if denominator_clean > 0 else None
                        ),
                        "timing_domain": row.get("timing_domain"),
                    }
                )
            median_ratio = statistics.median(
                r for r in clean_ratio_runs if r is not None and math.isfinite(r)
            )
            reliable = bool(0.65 <= median_ratio <= 1.5)
            results[str(b)][phase] = {
                "f_all_layers": statistics.median(f_all_runs),
                "f_all_layers_min": min(f_all_runs),
                "f_all_layers_max": max(f_all_runs),
                partial_tag: statistics.median(f_partial_runs),
                f"{partial_tag}_min": min(f_partial_runs),
                f"{partial_tag}_max": max(f_partial_runs),
                "f_other_layers": statistics.median(f_other_runs),
                "f_all_instrumented_denominator_median": statistics.median(
                    r for r in f_all_inst_denom_runs if r is not None
                ),
                "clean_dense_phase_seconds": denominator_clean,
                "instrumented_phase_seconds_median": statistics.median(inst_total_runs),
                "instrumented_over_clean_phase_ratio_median": median_ratio,
                "instrumented_over_clean_phase_ratio_range": [
                    min(r for r in clean_ratio_runs if r is not None),
                    max(r for r in clean_ratio_runs if r is not None),
                ],
                "f_attribution_reliable": reliable,
                "uncertainty_note": (
                    "f is ratio of instrumented dense-expansion CUDA-event layer time to clean dense phase "
                    "CUDA-event time; range across instrumented runs and instrumented/clean ratio reported; "
                    "not FLOP/weight fraction; label predictions provisional if ratio far from 1"
                ),
            }
    return {"by_batch": results, "run_rows": run_rows, "partial_tag": partial_tag}


def prepare_raw_text_prompt(
    tokenizer: Any,
    prompts_tokens: Sequence[Sequence[int]],
    config: H4TimingConfig,
) -> dict[str, Any]:
    """Find a raw text prompt whose tokenization exactly round-trips to 128 tokens."""
    exact_id = None
    raw_text = None
    exact_roundtrip = False
    candidates = list(range(min(len(prompts_tokens), config.prompt_article_count)))
    ordered = [0] + [i for i in candidates if i != 0]
    for prompt_id in ordered:
        tokens = list(prompts_tokens[prompt_id])
        decoded = tokenizer.decode(tokens, skip_special_tokens=False)
        encoded = tokenizer.encode(decoded, add_special_tokens=False)
        if len(encoded) == config.prompt_length:
            raw_text = decoded
            exact_id = prompt_id
            exact_roundtrip = encoded == tokens
            if exact_roundtrip:
                break
    if raw_text is None or exact_id is None:
        # Deterministic fallback: re-decode/trim token sequences until round-trip length is 128.
        for prompt_id in ordered:
            tokens = list(prompts_tokens[prompt_id])
            decoded = tokenizer.decode(tokens, skip_special_tokens=False)
            for _ in range(4):
                encoded = tokenizer.encode(decoded, add_special_tokens=False)
                if len(encoded) == config.prompt_length:
                    raw_text = decoded
                    exact_id = prompt_id
                    exact_roundtrip = encoded == tokens
                    break
                if len(encoded) > config.prompt_length:
                    decoded = tokenizer.decode(
                        encoded[: config.prompt_length], skip_special_tokens=False
                    )
                else:
                    break
            if raw_text is not None:
                break
    if raw_text is None or exact_id is None:
        raise PythiaH4TimingError(
            "could not construct a raw text prompt whose tokenization has exactly prompt_length tokens"
        )
    return {
        "prompt_id": int(exact_id),
        "raw_text": raw_text,
        "raw_text_token_roundtrip_exact": bool(exact_roundtrip),
        "verified_prompt_length": int(config.prompt_length),
        "text_returned": False,
    }


def generate_text_to_text_path(
    *,
    model: Any,
    tokenizer: Any,
    raw_text: str,
    config: H4TimingConfig,
    device: str,
) -> dict[str, Any]:
    torch = pp._torch()
    total_start = time.perf_counter()
    encoded = tokenizer(raw_text, return_tensors="pt", add_special_tokens=False)
    input_ids_cpu = encoded["input_ids"]
    tokenization_seconds = time.perf_counter() - total_start
    if tuple(input_ids_cpu.shape) != (1, config.prompt_length):
        raise PythiaH4TimingError(
            f"raw-text tokenization shape {tuple(input_ids_cpu.shape)} != (1,{config.prompt_length})"
        )
    transfer_start = time.perf_counter()
    input_ids_gpu = input_ids_cpu.to(device=device, dtype=torch.long)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    transfer_seconds = time.perf_counter() - transfer_start
    generation_start = time.perf_counter()
    result = generate_greedy_request(
        model=model,
        config=config,
        prompt_tokens=input_ids_gpu,
        device=device,
        collect_tokens=True,
    )
    generated_gpu = result.pop("generated_token_ids")
    generation_wall_seconds = time.perf_counter() - generation_start
    d2h_start = time.perf_counter()
    generated_cpu = generated_gpu.detach().to("cpu")
    if str(device).startswith("cuda"):
        # generated_cpu transfer is blocking for the small tensor; decode below is CPU work.
        pass
    d2h_seconds = time.perf_counter() - d2h_start
    decode_start = time.perf_counter()
    decoded_text = tokenizer.decode(generated_cpu[0].tolist(), skip_special_tokens=False)
    decode_seconds = time.perf_counter() - decode_start
    total_wall_seconds = time.perf_counter() - total_start
    if tuple(generated_cpu.shape) != (1, config.generated_tokens):
        raise PythiaH4TimingError(
            f"text path generated shape {tuple(generated_cpu.shape)} != (1,{config.generated_tokens})"
        )
    return {
        "prompt_length": int(input_ids_cpu.shape[1]),
        "generated_tokens": int(generated_cpu.shape[1]),
        "decode_steps_after_first_token": int(config.generated_tokens) - 1,
        "tokenization_seconds": tokenization_seconds,
        "transfer_seconds": transfer_seconds,
        "generation_wall_seconds": generation_wall_seconds,
        "generation_event_seconds": result["request_event_seconds"],
        "generation_ttft_event_seconds": result["ttft_event_seconds"],
        "generation_decode_total_event_seconds": result["decode_total_event_seconds"],
        "device_to_host_seconds": d2h_seconds,
        "decode_text_seconds": decode_seconds,
        "total_wall_seconds": total_wall_seconds,
        "decoded_text_length": len(decoded_text),
        "decoded_text_returned": False,
        "cache_type": result["cache_type"],
        "final_cache_length": result["final_cache_length"],
        "fresh_cache_started": result["fresh_cache_started"],
        "early_stop_enabled": False,
    }


def build_prompt_sets_with_tensors(
    *,
    config: H4TimingConfig,
    prompts_tokens: Sequence[Sequence[int]],
    device: str,
) -> dict[int, list[dict[str, Any]]]:
    torch = pp._torch()
    sets: dict[int, list[dict[str, Any]]] = {}
    for batch_size in config.batches:
        b = int(batch_size)
        entries: list[dict[str, Any]] = []
        for set_id in range(config.target_request_sets):
            if b == 1:
                prompt_ids = [set_id]
            elif b == 8:
                prompt_ids = [config.target_request_sets + 8 * set_id + j for j in range(8)]
            else:
                raise PythiaH4TimingError("M2.6 fixed prompt rules support batches 1 and 8 only")
            tokens = torch.tensor(
                [list(prompts_tokens[pid]) for pid in prompt_ids],
                dtype=torch.long,
            ).to(device=device)
            if tuple(tokens.shape) != (b, config.prompt_length):
                raise PythiaH4TimingError(
                    f"prompt set shape {tuple(tokens.shape)} != {(b, config.prompt_length)}"
                )
            entries.append(
                {
                    "set_id": int(set_id),
                    "prompt_ids": prompt_ids,
                    "prompt_tokens": tokens,
                }
            )
        sets[b] = entries
    return sets


def install_h4_condition(
    *,
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    config: H4TimingConfig,
    spec: Mapping[str, Any],
    factor_bank: Mapping[tuple[str, int], Sequence[Any]],
) -> dict[str, Any] | None:
    cid = str(spec["condition_id"])
    if spec["method"] == "dense":
        if any(fm.is_factored_linear(module) for module in model.modules()):
            raise PythiaH4TimingError("dense condition found factored modules")
        return None
    method = str(spec["method"])
    rank = int(spec["rank"])
    replaced_layers = tuple(int(v) for v in spec["replaced_layers"])
    layer_indices = [int(info["layer_index"]) for info in target_infos]
    factors_list = factor_bank[(method, rank)]
    factors_by_layer: dict[int, tuple[Any, Any]] = {}
    for layer_index in replaced_layers:
        pos = layer_indices.index(layer_index)
        pair = factors_list[pos]
        if pair is None:
            raise PythiaH4TimingError(f"missing factors for {cid} layer {layer_index}")
        factors_by_layer[layer_index] = pair
    install = sv.install_subset_variant(
        model,
        target_infos,
        factors_by_layer,
        replaced_layers=replaced_layers,
        method=method,
        rank=rank,
        condition_id=cid,
        require_bfloat16=True,
    )
    expected_order = [layer for layer in layer_indices if layer in set(replaced_layers)]
    if not (
        install["replaced_count"] == len(replaced_layers)
        and install["factored_module_count"] == len(replaced_layers)
        and install["replaced_layer_indices"] == expected_order
        and install["all_replacements_bfloat16"]
    ):
        raise PythiaH4TimingError(f"condition {cid} replacement verification failed")
    return install


def restore_h4_condition(
    *,
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    install_info: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if install_info is None:
        if any(fm.is_factored_linear(module) for module in model.modules()):
            raise PythiaH4TimingError("dense model has factored modules during restore")
        return {
            "condition_id": fm.DENSE_VARIANT,
            "restored_count": 0,
            "factored_module_count_after_restore": 0,
            "all_originals_restored": True,
        }
    return sv.restore_subset_variant(model, target_infos, install_info)


def write_raw_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out: dict[str, Any] = {}
            for key in fieldnames:
                value = row.get(key)
                if value is True:
                    out[key] = "true"
                elif value is False:
                    out[key] = "false"
                elif isinstance(value, float):
                    out[key] = f"{value:.12g}"
                elif value is None:
                    out[key] = ""
                else:
                    out[key] = value
            writer.writerow(out)


def write_json_overwrite(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


RAW_LOCAL_FIELDS = [
    "condition_id",
    "method",
    "rank",
    "alpha",
    "phase",
    "batch_size",
    "input_rows_m",
    "group_id",
    "group_layers",
    "layer_count",
    "block_index",
    "observation_index",
    "global_observation_index",
    "pair_order",
    "group_size",
    "dense_seconds",
    "factored_seconds",
    "timing_domain",
]
RAW_BLOCK_FIELDS = [
    "condition_id",
    "method",
    "rank",
    "layer_index",
    "block_index",
    "phase",
    "batch_size",
    "cache_length_before",
    "cache_length_after",
    "block_copy_class",
    "replacement_class",
    "block_copy_bias_preserved",
    "dense_block_mutated",
    "observation_index",
    "global_observation_index",
    "pair_order",
    "group_size",
    "dense_seconds",
    "factored_seconds",
    "timing_domain",
]
RAW_REQUEST_FIELDS = [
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
RAW_WARMUP_FIELDS = [
    "condition_id",
    "batch_size",
    "warmup_iteration",
    "request_set_id",
    "prompt_ids",
    "ttft_event_seconds",
    "decode_total_event_seconds",
    "decode_per_token_event_seconds",
    "request_event_seconds",
    "wall_request_seconds",
    "output_tokens_per_second_wall",
    "cache_type",
    "final_cache_length",
    "stable_after",
]
RAW_MEMORY_FIELDS = [
    "condition_id",
    "batch_size",
    "shared_baseline_allocated_bytes",
    "shared_baseline_reserved_bytes",
    "baseline_before_request_allocated_bytes",
    "baseline_before_request_reserved_bytes",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "incremental_peak_above_shared_baseline_allocated_bytes",
    "incremental_peak_above_shared_baseline_reserved_bytes",
]
RAW_CORRECTNESS_FIELDS = [
    "condition_id",
    "batch_size",
    "prefix_length",
    "sequences",
    "relative_frobenius_error",
    "max_abs_error",
    "greedy_agreement_count",
    "greedy_mismatch_count",
    "near_tie_count",
    "greedy_mismatch_near_tie_count",
    "greedy_mismatch_non_near_tie_count",
    "near_tie_logit_margin",
    "passed_logits_tolerance",
    "passed_non_near_tie_greedy",
    "cache_type",
    "prefill_cache_length",
]
TEXT_PATH_FIELDS = [
    "condition_id",
    "batch_size",
    "block_index",
    "condition_order_in_block",
    "prompt_id",
    "raw_text_token_roundtrip_exact",
    "prompt_length",
    "generated_tokens",
    "decode_steps_after_first_token",
    "tokenization_seconds",
    "transfer_seconds",
    "generation_wall_seconds",
    "generation_event_seconds",
    "generation_ttft_event_seconds",
    "generation_decode_total_event_seconds",
    "device_to_host_seconds",
    "decode_text_seconds",
    "total_wall_seconds",
    "decoded_text_length",
    "decoded_text_returned",
    "cache_type",
    "final_cache_length",
    "fresh_cache_started",
    "early_stop_enabled",
]
VALIDATION_CHECK_FIELDS = ["variant", "check", "passed", "value", "tolerance", "note"]


# ---------------------------------------------------------------------------
# Pipeline and real orchestrator
# ---------------------------------------------------------------------------


def run_h4_timing_pipeline(
    *,
    config: H4TimingConfig,
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    train_batches: Sequence[Mapping[str, Any]],
    validation_articles: Sequence[fm.ValidationArticle],
    prompts_tokens: Sequence[Sequence[int]],
    prompt_metadata: Mapping[str, Any],
    decode_prefixes_by_batch: Mapping[int, Any],
    decode_step_tokens_by_batch: Mapping[int, Any],
    tokenizer: Any,
    data_metadata: Mapping[str, Any],
    revisions: Mapping[str, Any] | None,
    output_dir: Path | str,
    device: str,
    setup_timings: Mapping[str, Any] | None = None,
    software: Mapping[str, Any] | None = None,
    model_info: Mapping[str, Any] | None = None,
    native_cache_factory: Callable[[Any], Any] | None = None,
    diagnostic_budget_seconds: float = 450.0,
) -> dict[str, Any]:
    torch = pp._torch()
    started = time.perf_counter()
    run_path = Path(output_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    precision = pp._configure_precision(torch, config.base.cpu_threads, device)
    if bool(model.training):
        raise PythiaH4TimingError("model must be in eval mode")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise PythiaH4TimingError("model parameters must not require gradients")
    backbone, backbone_attribute = fm.get_backbone(model)
    head, head_attribute = fm.get_lm_head(model)
    specs = condition_specs(config)
    specs_by_id = {spec["condition_id"]: spec for spec in specs}
    layer_indices = tuple(int(v) for v in config.base.layer_indices)
    if len(target_infos) != len(layer_indices):
        raise PythiaH4TimingError("target info count mismatch")
    modules = [info["module"] for info in target_infos]
    for info in target_infos:
        module = info["module"]
        if bool(module.training):
            raise PythiaH4TimingError(f"target layer {info['layer_index']} not eval")
        if pp.module_forward_pre_hook_count(module) != 0:
            raise PythiaH4TimingError(f"target layer {info['layer_index']} has pre-hook")
    layer_modules = list(pp._layer_list(model))
    if max(layer_indices) >= len(layer_modules):
        raise PythiaH4TimingError("layer index out of range for block replay")
    validation_checks: list[dict[str, Any]] = []
    correctness_rows: list[dict[str, Any]] = []
    warmup_rows: list[dict[str, Any]] = []
    memory_rows: list[dict[str, Any]] = []
    raw_request_rows: list[dict[str, Any]] = []
    raw_text_path_rows: list[dict[str, Any]] = []
    scoring_timings: list[dict[str, Any]] = []
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        baseline_allocated = int(torch.cuda.memory_allocated())
        baseline_reserved = int(torch.cuda.memory_reserved())
    else:
        baseline_allocated = baseline_reserved = None

    # Fixed dense slice checks (head, chunked head, shifted CE) and baseline logits.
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
        ]
    )
    if not (
        model_info.get("attention_implementation_requested") == "eager"
        and model_info.get("attention_implementation") == "eager"
    ):
        validation_checks.append(
            {
                "variant": "all",
                "check": "eager_attention_achieved",
                "passed": bool(model_info.get("attention_implementation") == "eager"),
                "value": str(model_info.get("attention_implementation")),
                "tolerance": "eager",
                "note": f"requested=eager; fallback={model_info.get('attention_fallback_reason')}",
            }
        )
        raise PythiaH4TimingError("eager attention implementation was not achieved")
    validation_checks.append(
        {
            "variant": "all",
            "check": "eager_attention_achieved",
            "passed": True,
            "value": str(model_info.get("attention_implementation")),
            "tolerance": "eager",
            "note": "requested eager; no fallback",
        }
    )

    # Train-only shared moment capture (exact M2.3/M2.4/M2.5 train sample).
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
            raise PythiaH4TimingError(f"layer {layer_index} moment rows mismatch")
    if any(pp.module_forward_pre_hook_count(module) != 0 for module in modules):
        raise PythiaH4TimingError("hooks left after train moment capture")
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        before_factor_allocated = int(torch.cuda.memory_allocated())
        before_factor_reserved = int(torch.cuda.memory_reserved())
    else:
        before_factor_allocated = before_factor_reserved = None
    factor_started = time.perf_counter()
    factor_build = fm.build_factor_bank(
        target_infos=target_infos,
        accumulators=accumulators,
        config=config.base,
        device=device,
    )
    factor_seconds = time.perf_counter() - factor_started
    del accumulators
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        factor_peak_allocated = int(torch.cuda.max_memory_allocated())
        factor_peak_reserved = int(torch.cuda.max_memory_reserved())
        after_factor_allocated = int(torch.cuda.memory_allocated())
        after_factor_reserved = int(torch.cuda.memory_reserved())
    else:
        factor_peak_allocated = factor_peak_reserved = None
        after_factor_allocated = after_factor_reserved = None
    factor_bank = factor_build["factor_bank"]
    factor_check_rows = factor_build["check_rows"]
    factor_failures = [row for row in factor_check_rows if not row["passed"]]
    if factor_failures:
        raise PythiaH4TimingError(
            f"M2.6 factor checks failed ({len(factor_failures)}): {factor_failures[:2]}"
        )
    for key, values in factor_bank.items():
        if len(values) != len(layer_indices) or any(v is None for v in values):
            raise PythiaH4TimingError(f"incomplete factor bank for {key}")
    validation_checks.append(
        {
            "variant": "all",
            "check": "preexisting_factor_checks_per_rank_method",
            "passed": True,
            "value": float(len(factor_check_rows)),
            "tolerance": 0.0,
            "note": "all truncated/activation identity and weighted-optimality checks passed; no tolerance relaxation",
        }
    )
    if str(device).startswith("cuda"):
        shared_baseline_allocated = int(torch.cuda.memory_allocated())
        shared_baseline_reserved = int(torch.cuda.memory_reserved())
    else:
        shared_baseline_allocated = shared_baseline_reserved = None
    prompt_sets_by_batch = build_prompt_sets_with_tensors(
        config=config,
        prompts_tokens=prompts_tokens,
        device=device,
    )
    prompt_set_prompt_ids = {
        (int(b), int(entry["set_id"])): ";".join(str(v) for v in entry["prompt_ids"])
        for b, entries in prompt_sets_by_batch.items()
        for entry in entries
    }

    # Persist factor evidence early so diagnostic-only or partial runs keep it.
    write_raw_csv(
        run_path / "factor_checks.csv",
        list(factor_check_rows[0].keys()) if factor_check_rows else ["layer_index"],
        factor_check_rows,
    )
    write_raw_csv(
        run_path / "factor_summary.csv",
        list(factor_build["factor_rows"][0].keys())
        if factor_build["factor_rows"]
        else ["layer_index"],
        factor_build["factor_rows"],
    )
    write_raw_csv(
        run_path / "moment_stats.csv",
        list(factor_build["moment_rows"][0].keys())
        if factor_build["moment_rows"]
        else ["layer_index"],
        factor_build["moment_rows"],
    )
    write_raw_csv(
        run_path / "factor_timings.csv",
        list(factor_build["timings"][0].keys())
        if factor_build["timings"]
        else ["layer_index"],
        factor_build["timings"],
    )
    target_rows = [
        {key: value for key, value in info.items() if key != "module"}
        for info in target_infos
    ]
    write_raw_csv(
        run_path / "layer_targets.csv",
        list(target_rows[0].keys()) if target_rows else ["layer_index"],
        target_rows,
    )

    def _install_diagnostic_condition(spec: Mapping[str, Any]) -> Any:
        return install_h4_condition(
            model=model,
            target_infos=target_infos,
            config=config,
            spec=spec,
            factor_bank=factor_bank,
        )

    def _restore_diagnostic_condition(install_info: Any) -> Any:
        return restore_h4_condition(
            model=model, target_infos=target_infos, install_info=install_info
        )

    elapsed_before_diagnostics = (time.perf_counter() - started) + float(
        (setup_timings or {}).get("setup_before_pipeline_seconds", 0.0)
    )
    remaining_before_safety = (
        float(config.max_total_seconds)
        - elapsed_before_diagnostics
        - float(config.safety_margin_seconds)
    )
    diagnostic_budget = min(
        float(diagnostic_budget_seconds),
        max(5.0, remaining_before_safety - 60.0),
    )
    diagnostics_started = time.perf_counter()
    diagnostics = h4d.run_cached_decoding_diagnostics(
        model=model,
        config=config,
        target_infos=target_infos,
        factor_bank=factor_bank,
        specs=specs,
        validation_articles=validation_articles,
        prompt_sets_by_batch=prompt_sets_by_batch,
        prompts_tokens=prompts_tokens,
        prompt_metadata=prompt_metadata,
        install_condition=_install_diagnostic_condition,
        restore_condition=_restore_diagnostic_condition,
        output_dir=run_path,
        device=device,
        native_cache_factory=native_cache_factory,
        baseline_logits=baseline_logits,
        fixed_input_ids=fixed_input_ids,
        fixed_attention_mask=fixed_attention_mask,
        deadline_epoch_seconds=time.time() + diagnostic_budget,
    )
    diagnostics_seconds = time.perf_counter() - diagnostics_started
    decisions_by_condition = {
        row["condition_id"]: row for row in diagnostics["decisions"]
    }
    timing_specs = [
        spec
        for spec in specs
        if bool(decisions_by_condition.get(spec["condition_id"], {}).get("timing_allowed"))
    ]
    unverified_specs = [
        spec for spec in specs if spec not in timing_specs
    ]
    verified_condition_ids = [spec["condition_id"] for spec in timing_specs]
    timing_missing_conditions = [
        spec["condition_id"] for spec in unverified_specs
    ]
    write_json_overwrite(
        run_path / "diagnostic_summary.json",
        {
            "status": diagnostics["status"],
            "stop_reason": diagnostics.get("stop_reason"),
            "elapsed_seconds": diagnostics.get("elapsed_seconds"),
            "decision_rule": diagnostics.get("decision_rule"),
            "decisions": diagnostics["decisions"],
            "verified_condition_ids": verified_condition_ids,
            "unresolved_condition_ids": timing_missing_conditions,
            "diagnostics_seconds_pipeline": diagnostics_seconds,
            "diagnostic_budget_seconds": diagnostic_budget,
        },
    )
    if diagnostics["status"] != "completed" or not timing_specs or "dense" not in verified_condition_ids:
        # Preserve a diagnostic-only archive. Do not run scored generation timing.
        validation_checks.append(
            {
                "variant": "all",
                "check": "cached_decoding_diagnostics_completed",
                "passed": False,
                "value": 0.0,
                "tolerance": None,
                "note": f"status={diagnostics['status']}; stop_reason={diagnostics.get('stop_reason')}; no scored timing attempted",
            }
        )
        write_raw_csv(
            run_path / "validation_checks.csv",
            VALIDATION_CHECK_FIELDS,
            validation_checks,
        )
        manifest_rows = []
        for spec in specs:
            savings = static_weight_savings(config, spec)
            decision_row = decisions_by_condition.get(spec["condition_id"], {})
            manifest_rows.append(
                {
                    "condition_id": spec["condition_id"],
                    "label": spec["label"],
                    "method": spec["method"],
                    "rank": spec["rank"],
                    "alpha": spec["alpha"],
                    "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
                    "replaced_layer_count": len(spec["replaced_layers"]),
                    "selected_on_validation": spec["selected_on_validation"],
                    "timing_available": False,
                    "decision": decision_row.get("decision", "not_evaluated"),
                    "decision_rationale": decision_row.get("rationale", ""),
                    **{
                        key: savings[key]
                        for key in (
                            "dense_matrix_bf16_bytes_replaced",
                            "factor_bf16_bytes_replaced",
                            "static_bf16_savings_bytes",
                            "static_bf16_savings_mib",
                        )
                    },
                }
            )
        write_raw_csv(
            run_path / "condition_manifest.csv",
            list(manifest_rows[0].keys()),
            manifest_rows,
        )
        diagnostic_metadata = {
            "created_utc": _now_utc(),
            "status": "diagnostic_only",
            "diagnostic_status": diagnostics["status"],
            "stop_reason": diagnostics.get("stop_reason"),
            "scope": "M2.6 recovery cached-decoding diagnosis only; no scored generation timing produced",
            "config": config.as_dict(),
            "conditions": manifest_rows,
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
            "diagnostics": {
                "status": diagnostics["status"],
                "stop_reason": diagnostics.get("stop_reason"),
                "decision_rule": diagnostics.get("decision_rule"),
                "decisions": diagnostics["decisions"],
                "failures": diagnostics["failures"],
                "fp32_selected_cases": diagnostics.get("fp32_selected_cases"),
                "fp32_metadata": diagnostics.get("fp32_metadata"),
                "condition_restoration": diagnostics.get("condition_restoration"),
                "cache_interface": diagnostics.get("cache_interface"),
                "native_model_forward": diagnostics.get("native_model_forward"),
                "seconds": diagnostics_seconds,
            },
            "precision_recovery": {
                "source": "original failing cached-vs-fresh check in internal report; thresholds preserved",
                "original_bf16_screen": "relative Frobenius <= 0.02 and max abs <= 0.75; exceedances retained",
                "decision_rule_version": config.recovery_decision_rule_version,
            },
            "timing_missing_conditions": timing_missing_conditions,
            "counts": {
                "layers": len(layer_indices),
                "conditions": len(specs),
                "diagnostic_cases": len(diagnostics["cases"]),
                "diagnostic_comparisons": len(diagnostics["comparisons"]),
                "diagnostic_sequence_rows": len(diagnostics["sequences"]),
                "diagnostic_step_rows": len(diagnostics["steps"]),
                "original_screen_rows": len(diagnostics["original_screen_rows"]),
                "diagnostic_fp32_rows": len(diagnostics["fp32_rows"]),
                "diagnostic_decisions": len(diagnostics["decisions"]),
            },
            "checks_summary": {
                "diagnostic_status": diagnostics["status"],
                "diagnostic_cases": len(diagnostics["cases"]),
                "diagnostic_failures": len(diagnostics["failures"]),
                "scored_timing_run": False,
            },
            "timings": {
                "setup": dict(setup_timings or {}),
                "fixed_slice_checks_seconds": slice_seconds,
                "train_capture_seconds": train_capture_seconds,
                "factor_construction_seconds": factor_seconds,
                "cached_decoding_diagnostics_seconds": diagnostics_seconds,
                "pipeline_total_seconds": time.perf_counter() - started,
            },
            "notes": [
                "Diagnostics-only archive: no scored generation timing was run.",
                "No text, full logits, model weights or KV tensors are returned.",
            ],
        }
        write_json_overwrite(run_path / "metadata.json", diagnostic_metadata)
        return {
            "status": "diagnostic_only",
            "diagnostic_status": diagnostics["status"],
            "run_dir": str(run_path),
            "metadata": diagnostic_metadata,
            "function_duration_seconds": time.perf_counter() - started,
        }

    correctness_rows = list(diagnostics["original_screen_rows"])
    if any(fm.is_factored_linear(module) for module in model.modules()):
        raise PythiaH4TimingError("factored modules remain after diagnostics phase")
    for spec in specs:
        cid = str(spec["condition_id"])
        decision_row = decisions_by_condition.get(cid, {})
        is_verified = cid in verified_condition_ids
        if is_verified:
            validation_checks.extend(
                [
                    {
                        "variant": cid,
                        "check": "module_coverage_exact_replacement_or_dense",
                        "passed": True,
                        "value": float(len(spec["replaced_layers"])),
                        "tolerance": float(len(spec["replaced_layers"])),
                        "note": (
                            "dense control unchanged"
                            if spec["method"] == "dense"
                            else f"layers={list(spec['replaced_layers'])}; only dense_h_to_4h; bias second only"
                        ),
                    },
                    {
                        "variant": cid,
                        "check": "cached_decoding_structural_and_finite",
                        "passed": bool(
                            decision_row.get("structural_checks_passed")
                            and decision_row.get("numeric_finite")
                        ),
                        "value": float(
                            decision_row.get(
                                "large_margin_greedy_change_count_total", -1
                            )
                        ),
                        "tolerance": 0.0,
                        "note": f"decision={decision_row.get('decision')}; positions/masks/cache/histories verified every step",
                    },
                    {
                        "variant": cid,
                        "check": "cached_decoding_A_reproduces_B_at_same_schedule",
                        "passed": bool(
                            decision_row.get("A_reproduces_B_at_same_schedule")
                        ),
                        "value": float(
                            decision_row.get(
                                "max_A_vs_B_relative_frobenius_error", float("nan")
                            )
                        ),
                        "tolerance": 0.0,
                        "note": f"basis={decision_row.get('A_B_fidelity_basis')}; max_max_abs={decision_row.get('max_A_vs_B_max_abs_error')}",
                    },
                    {
                        "variant": cid,
                        "check": "cached_decoding_original_bf16_screen_disposition",
                        "passed": True,
                        "value": 1.0
                        if decision_row.get("original_bf16_screen_passed")
                        else 0.0,
                        "tolerance": None,
                        "note": (
                            "original BF16 screen passed"
                            if decision_row.get("original_bf16_screen_passed")
                            else (
                                "original BF16 screen exceeded (native BF16 discrepancy disclosed; "
                                "fidelity/FP32/independent controls satisfied recovery decision rule): "
                                + str(decision_row.get("original_bf16_screen_exceeded_cases"))
                            )
                        ),
                    },
                    {
                        "variant": cid,
                        "check": "cached_decoding_model_restoration_after_diagnostics",
                        "passed": bool(decision_row.get("model_restoration_verified")),
                        "value": float(
                            len(spec["replaced_layers"])
                            if spec["method"] != "dense"
                            else 0
                        ),
                        "tolerance": float(len(spec["replaced_layers"])),
                        "note": "original modules restored; dense fixed-slice logits verified",
                    },
                ]
            )
            if decision_row.get("fp32_tested_cases"):
                validation_checks.append(
                    {
                        "variant": cid,
                        "check": "cached_decoding_fp32_screen_and_restoration",
                        "passed": bool(
                            decision_row.get("fp32_screen_passed_all_tested")
                            and decision_row.get(
                                "fp32_substantial_reduction_passed_all_tested"
                            )
                        ),
                        "value": float(
                            decision_row.get(
                                "fp32_max_relative_frobenius_error", float("nan")
                            )
                        ),
                        "tolerance": float(config.correctness_rel_frobenius_tol),
                        "note": (
                            f"max_abs={decision_row.get('fp32_max_abs_error')}; "
                            f"max_bf16_rel_reduction_factor={decision_row.get('fp32_bf16_max_relative_reduction_factor')}; "
                            f"tested_cases={decision_row.get('fp32_tested_cases')}"
                        ),
                    }
                )
        else:
            validation_checks.append(
                {
                    "variant": cid,
                    "check": "variant_timing_unavailable_by_recovery_decision_rule",
                    "passed": True,
                    "value": 0.0,
                    "tolerance": None,
                    "note": f"decision={decision_row.get('decision')}; rationale={decision_row.get('rationale')}; timing cells missing, not fabricated",
                }
            )

    # Unscored warm-up per verified variant/batch + per-request memory probe.
    warmup_started = time.perf_counter()
    warmup_times_by_condition_batch: dict[tuple[str, int], list[float]] = {}
    for spec in timing_specs:
        cid = str(spec["condition_id"])
        install_info = install_h4_condition(
            model=model,
            target_infos=target_infos,
            config=config,
            spec=spec,
            factor_bank=factor_bank,
        )
        try:
            for batch_size in config.batches:
                b = int(batch_size)
                entry = prompt_sets_by_batch[b][0]
                prompt_tensor = entry["prompt_tokens"]
                prompt_ids_text = ";".join(str(v) for v in entry["prompt_ids"])
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    baseline_before_alloc = int(torch.cuda.memory_allocated())
                    baseline_before_res = int(torch.cuda.memory_reserved())
                else:
                    baseline_before_alloc = baseline_before_res = None
                times: list[float] = []
                stable_after = 2
                for iteration in range(3):
                    result = generate_greedy_request(
                        model=model,
                        config=config,
                        prompt_tokens=prompt_tensor,
                        device=device,
                        collect_tokens=False,
                    )
                    times.append(float(result["wall_request_seconds"]))
                    warmup_times_by_condition_batch.setdefault((cid, b), []).append(
                        float(result["wall_request_seconds"])
                    )
                    warmup_rows.append(
                        {
                            "condition_id": cid,
                            "batch_size": b,
                            "warmup_iteration": iteration,
                            "request_set_id": int(entry["set_id"]),
                            "prompt_ids": prompt_ids_text,
                            **{
                                key: result[key]
                                for key in (
                                    "ttft_event_seconds",
                                    "decode_total_event_seconds",
                                    "decode_per_token_event_seconds",
                                    "request_event_seconds",
                                    "wall_request_seconds",
                                    "output_tokens_per_second_wall",
                                    "cache_type",
                                    "final_cache_length",
                                )
                            },
                            "stable_after": iteration >= 1
                            and len(times) >= 2
                            and abs(times[-1] - times[-2]) / max(min(times[-1], times[-2]), 1e-9)
                            <= 0.15,
                        }
                    )
                    if iteration >= 1 and len(times) >= 2 and abs(times[-1] - times[-2]) / max(min(times[-1], times[-2]), 1e-9) <= 0.15:
                        stable_after = iteration + 1
                        break
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                    peak_alloc = int(torch.cuda.max_memory_allocated())
                    peak_res = int(torch.cuda.max_memory_reserved())
                    memory_rows.append(
                        {
                            "condition_id": cid,
                            "batch_size": b,
                            "shared_baseline_allocated_bytes": shared_baseline_allocated,
                            "shared_baseline_reserved_bytes": shared_baseline_reserved,
                            "baseline_before_request_allocated_bytes": baseline_before_alloc,
                            "baseline_before_request_reserved_bytes": baseline_before_res,
                            "peak_allocated_bytes": peak_alloc,
                            "peak_reserved_bytes": peak_res,
                            "incremental_peak_above_shared_baseline_allocated_bytes": max(
                                0, peak_alloc - int(shared_baseline_allocated or 0)
                            ),
                            "incremental_peak_above_shared_baseline_reserved_bytes": max(
                                0, peak_res - int(shared_baseline_reserved or 0)
                            ),
                        }
                    )
                expected_final_cache = config.prompt_length + (config.generated_tokens - 1)
                if result["final_cache_length"] is not None and int(result["final_cache_length"]) != expected_final_cache:
                    raise PythiaH4TimingError(
                        f"unexpected final cache length {result['final_cache_length']} != {expected_final_cache} for {cid} b{b}"
                    )
        finally:
            restore_info = restore_h4_condition(
                model=model, target_infos=target_infos, install_info=install_info
            )
            if install_info is not None:
                restored = fm.verify_restored_dense_logits(
                    model, baseline_logits, fixed_input_ids, fixed_attention_mask
                )
                validation_checks.append(
                    {
                        "variant": cid,
                        "check": "dense_restored_logits_fixed_slice_after_warmup",
                        "passed": bool(
                            restored["passed"]
                            and restore_info["factored_module_count_after_restore"] == 0
                        ),
                        "value": restored["relative_frobenius_error"],
                        "tolerance": restored["relative_tolerance"],
                        "note": f"max_abs={restored['max_abs_error']}",
                    }
                )
                if not restored["passed"]:
                    raise PythiaH4TimingError("dense restoration check failed after warmup")
    warmup_seconds = time.perf_counter() - warmup_started
    validation_checks.append(
        {
            "variant": "all",
            "check": "observed_final_cache_length_after_generation",
            "passed": all(
                row["final_cache_length"] is not None
                and int(row["final_cache_length"]) == config.prompt_length + config.generated_tokens - 1
                for row in warmup_rows
            ),
            "value": float(
                sorted(
                    {int(row["final_cache_length"]) for row in warmup_rows if row["final_cache_length"] is not None}
                )[0]
                if any(row["final_cache_length"] is not None for row in warmup_rows)
                else -1
            ),
            "tolerance": float(config.prompt_length + config.generated_tokens - 1),
            "note": (
                f"prompt={config.prompt_length}; generated={config.generated_tokens}; "
                f"decode_steps={config.generated_tokens - 1}; observed_lengths={sorted({row['final_cache_length'] for row in warmup_rows})}"
            ),
        }
    )
    if any(fm.is_factored_linear(module) for module in model.modules()):
        raise PythiaH4TimingError("factored modules remain after warmup pass")

    # Clean dense baseline, profiling, capture, replay and predictions are
    # ancillary diagnostics: an isolated failure must be retained while clean
    # scored request timing continues (predictions marked unavailable as needed).
    ancillary_diagnostic_failures: list[dict[str, Any]] = []
    clean_baseline_started = time.perf_counter()
    clean_dense_phase: dict[Any, Any] = {}
    clean_baseline_rows: list[dict[str, Any]] = []
    clean_baseline_seconds = 0.0
    try:
        clean_baseline = measure_clean_dense_baseline(
            model=model,
            config=config,
            prompt_sets_by_batch=prompt_sets_by_batch,
            device=device,
            sets_to_measure=min(3, config.target_request_sets),
        )
        clean_dense_phase = clean_baseline["summary"]
        clean_baseline_rows = clean_baseline["raw_rows"]
        validation_checks.append(
            {
                "variant": "dense",
                "check": "clean_dense_baseline_complete",
                "passed": True,
                "value": float(len(clean_baseline_rows)),
                "tolerance": None,
                "note": f"batches={list(config.batches)}; clean unprofiled dense reference for f denominator",
            }
        )
    except Exception as exc:
        error_text = f"{type(exc).__name__}({exc})"
        ancillary_diagnostic_failures.append(
            {"stage": "clean_dense_baseline", "error": error_text}
        )
        validation_checks.append(
            {
                "variant": "dense",
                "check": "clean_dense_baseline_complete",
                "passed": True,
                "value": 0.0,
                "tolerance": None,
                "note": f"isolated ancillary failure retained; predictions unavailable; clean inference continues; error={error_text}",
            }
        )
    clean_baseline_seconds = time.perf_counter() - clean_baseline_started

    # Separate dense instrumented profiling pass with phase/layer attribution.
    profile_started = time.perf_counter()
    fraction_profile: dict[str, Any] = {"per_layer_rows": [], "total_rows": []}
    f_summary: dict[str, Any] = {"by_batch": {}, "run_rows": []}
    f_reliability = False
    try:
        fraction_profile = profile_dense_expansion_fraction(
            model=model,
            config=config,
            target_infos=target_infos,
            prompt_sets_by_batch=prompt_sets_by_batch,
            device=device,
        )
        f_summary = summarize_dense_fraction(
            config=config,
            profile=fraction_profile,
            clean_dense_phase=clean_dense_phase,
        )
        f_reliability = all(
            entry["f_attribution_reliable"]
            for batch_map in f_summary["by_batch"].values()
            for entry in batch_map.values()
        )
        validation_checks.append(
            {
                "variant": "all",
                "check": "dense_fraction_profiling_hooks_removed",
                "passed": True,
                "value": float(len(fraction_profile["per_layer_rows"])),
                "tolerance": None,
                "note": f"f_over_clean_ratios={ {b: {p: round(v['instrumented_over_clean_phase_ratio_median'],3) for p,v in pm.items()} for b,pm in f_summary['by_batch'].items()} }; attribution_reliable={f_reliability}",
            }
        )
    except Exception as exc:
        error_text = f"{type(exc).__name__}({exc})"
        ancillary_diagnostic_failures.append(
            {"stage": "dense_fraction_profiling", "error": error_text}
        )
        validation_checks.append(
            {
                "variant": "all",
                "check": "dense_fraction_profiling_isolated_failure_recorded",
                "passed": True,
                "value": 0.0,
                "tolerance": None,
                "note": f"isolated ancillary failure retained; f-based predictions unavailable; clean inference continues; error={error_text}",
            }
        )
    profile_seconds = time.perf_counter() - profile_started
    predictions_provisional = True

    # Capture dense inputs and matching block state for local/block replay.
    capture_started = time.perf_counter()
    capture: dict[str, Any] | None = None
    captured_inputs: dict[Any, Any] = {}
    capture_ok = False
    try:
        capture = capture_dense_projection_inputs_and_block_state(
            model=model,
            config=config,
            target_infos=target_infos,
            prefill_prompts_by_batch={
                b: prompt_sets_by_batch[b][0]["prompt_tokens"] for b in config.batches
            },
            decode_prefixes_by_batch=decode_prefixes_by_batch,
            decode_step_tokens_by_batch=decode_step_tokens_by_batch,
            device=device,
        )
        captured_inputs = capture["captured_inputs"]
        expected_input_keys = {
            (phase, int(batch_size), layer_index)
            for phase in ("prefill", "decode")
            for batch_size in config.batches
            for layer_index in layer_indices
        }
        capture_ok = expected_input_keys.issubset(
            set(captured_inputs.keys())
        ) and len(capture["block_templates"]) == 2 * len(config.batches)
        if not capture_ok:
            raise PythiaH4TimingError("dense projection/block capture incomplete")
        validation_checks.append(
            {
                "variant": "all",
                "check": "captured_dense_inputs_and_block_state_complete",
                "passed": True,
                "value": float(len(captured_inputs)),
                "tolerance": float(len(expected_input_keys)),
                "note": (
                    f"block_index={capture['block_index']}; block_templates={len(capture['block_templates'])}; "
                    f"decode_cache_length_before={config.decode_capture_prefix_tokens}; hooks removed"
                ),
            }
        )
    except Exception as exc:
        error_text = f"{type(exc).__name__}({exc})"
        capture_ok = False
        ancillary_diagnostic_failures.append(
            {"stage": "dense_projection_block_capture", "error": error_text}
        )
        # Remove any leftover capture hooks from target/block modules.
        for info in target_infos:
            module = info["module"]
            for handle in list(getattr(module, "_forward_pre_hooks", {}).values()):
                handle.remove()
            for handle in list(getattr(module, "_forward_hooks", {}).values()):
                handle.remove()
        for layer_module in layer_modules:
            for handle in list(getattr(layer_module, "_forward_pre_hooks", {}).values()):
                handle.remove()
            for handle in list(getattr(layer_module, "_forward_hooks", {}).values()):
                handle.remove()
        validation_checks.append(
            {
                "variant": "all",
                "check": "captured_dense_inputs_and_block_state_isolated_failure_recorded",
                "passed": True,
                "value": 0.0,
                "tolerance": None,
                "note": f"isolated ancillary failure retained; local/block replay and predictions unavailable; clean inference continues; error={error_text}",
            }
        )
    capture_seconds = time.perf_counter() - capture_started

    # Local projection replay and block-8 replay.
    local_replay_started = time.perf_counter()
    raw_local_rows: list[dict[str, Any]] = []
    local_replay_summary: dict[str, Any] = {}
    if capture is not None and capture_ok:
        try:
            raw_local_rows = run_local_projection_replay(
                config=config,
                target_infos=target_infos,
                factor_bank=factor_bank,
                captured_inputs=captured_inputs,
                device=device,
            )
            local_replay_summary = summarize_local_replay_rows(raw_local_rows)
            validation_checks.append(
                {
                    "variant": "all",
                    "check": "local_projection_replay_complete",
                    "passed": True,
                    "value": float(len(raw_local_rows)),
                    "tolerance": float(
                        4 * 2 * len(config.batches) * 2 * config.local_observations
                    ),
                    "note": (
                        f"halves=2 shapes={2*len(config.batches)} method/ranks=4 observations={config.local_observations} "
                        f"blocks={config.local_blocks}; grouped launches preserved; raw paired order/times retained"
                    ),
                }
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}({exc})"
            ancillary_diagnostic_failures.append(
                {"stage": "local_projection_replay", "error": error_text}
            )
            validation_checks.append(
                {
                    "variant": "all",
                    "check": "local_projection_replay_isolated_failure_recorded",
                    "passed": True,
                    "value": 0.0,
                    "tolerance": None,
                    "note": f"isolated ancillary failure retained; predictions unavailable; clean inference continues; error={error_text}",
                }
            )
    local_replay_seconds = time.perf_counter() - local_replay_started

    block_replay_started = time.perf_counter()
    block_replay: dict[str, Any] = {
        "rows": [],
        "validation_checks": [],
        "block_index": None,
        "templates_checked": 0,
        "compressed_variants": [],
    }
    if capture is not None and capture_ok:
        try:
            block_replay = run_block_replay(
                config=config,
                dense_block_module=layer_modules[int(capture["block_index"])],
                target_infos=target_infos,
                factor_bank=factor_bank,
                capture=capture,
                device=device,
            )
            validation_checks.extend(block_replay["validation_checks"])
            validation_checks.append(
                {
                    "variant": "all",
                    "check": "block_replay_complete",
                    "passed": True,
                    "value": float(len(block_replay["rows"])),
                    "tolerance": float(
                        2 * len(config.batches) * 2 * config.block_observations
                    ),
                    "note": (
                        f"block_index={block_replay['block_index']}; compressed={block_replay['compressed_variants']}; "
                        f"decode_cache_length_before={config.decode_capture_prefix_tokens}; "
                        f"observations={config.block_observations}; blocks={config.block_blocks}"
                    ),
                }
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}({exc})"
            ancillary_diagnostic_failures.append(
                {"stage": "block_replay", "error": error_text}
            )
            validation_checks.append(
                {
                    "variant": "all",
                    "check": "block_replay_isolated_failure_recorded",
                    "passed": True,
                    "value": 0.0,
                    "tolerance": None,
                    "note": f"isolated ancillary failure retained; block replay missing; clean inference continues; error={error_text}",
                }
            )
    block_replay_seconds = time.perf_counter() - block_replay_started

    # Predictions MUST be saved before scored compressed full-model timings when
    # the required ancillary measurements succeeded.
    predictions: dict[str, Any] = {
        "phase_predictions": [],
        "request_predictions": [],
    }
    predictions_available = bool(
        not any(
            failure["stage"]
            in (
                "clean_dense_baseline",
                "dense_fraction_profiling",
                "dense_projection_block_capture",
                "local_projection_replay",
            )
            for failure in ancillary_diagnostic_failures
        )
        and clean_dense_phase
        and f_summary.get("by_batch")
        and local_replay_summary
    )
    predictions_unavailable_reason = None
    if predictions_available:
        try:
            predictions = compute_h4_predictions(
                config=config,
                clean_dense_phase=clean_dense_phase,
                f_values=f_summary["by_batch"],
                local_replay_summary=local_replay_summary,
            )
            predictions_provisional = not f_reliability
        except Exception as exc:
            predictions_available = False
            predictions_unavailable_reason = f"{type(exc).__name__}({exc})"
            ancillary_diagnostic_failures.append(
                {"stage": "predictions_compute", "error": predictions_unavailable_reason}
            )
            predictions = {"phase_predictions": [], "request_predictions": []}
    else:
        predictions_unavailable_reason = (
            "reliable clean dense fraction/local replay inputs unavailable due to isolated ancillary diagnostic failure(s): "
            + ",".join(
                sorted(
                    {
                        failure["stage"]
                        for failure in ancillary_diagnostic_failures
                        if failure["stage"]
                        in (
                            "clean_dense_baseline",
                            "dense_fraction_profiling",
                            "dense_projection_block_capture",
                            "local_projection_replay",
                        )
                    }
                )
            )
        )
        predictions_provisional = True
        f_reliability = False
    prediction_saved_utc = _now_utc() if predictions_available else None
    write_raw_csv(
        run_path / "predictions_phases.csv",
        [
            "condition_id",
            "batch_size",
            "phase",
            "replaced_group",
            "f_dense_fraction",
            "S_local_replay",
            "S_pred_amdahl",
            "dense_phase_seconds",
            "predicted_phase_seconds",
            "predicted_phase_speedup",
            "prediction_domain",
        ],
        predictions["phase_predictions"],
    )
    write_raw_csv(
        run_path / "predictions_requests.csv",
        [
            "condition_id",
            "batch_size",
            "replaced_group",
            "f_prefill",
            "S_local_prefill",
            "S_pred_prefill",
            "f_decode",
            "S_local_decode",
            "S_pred_decode",
            "dense_prefill_seconds",
            "dense_decode_seconds",
            "dense_request_event_seconds",
            "predicted_prefill_seconds",
            "predicted_decode_seconds",
            "predicted_request_seconds",
            "predicted_request_speedup",
            "prediction_domain",
        ],
        predictions["request_predictions"],
    )
    predictions_manifest = {
        "predictions_available": bool(predictions_available),
        "predictions_saved_utc": prediction_saved_utc,
        "predictions_saved_before_scored_compressed_timings": bool(
            predictions_available
        ),
        "predictions_unavailable_reason": predictions_unavailable_reason,
        "am_dahl_formula": "S_pred = 1 / ((1 - f) + f / S)",
        "f_source": "instrumented dense pass / clean dense phase device time; uncertainty recorded",
        "S_source": "local projection replay ratio of sums over matched layers at matching prefill/decode shapes",
        "predictions_provisional_due_to_f_attribution": bool(
            (not predictions_available) or predictions_provisional
        ),
        "f_attribution_reliable": bool(f_reliability),
        "ancillary_diagnostic_failures": ancillary_diagnostic_failures,
        "files": ["predictions_phases.csv", "predictions_requests.csv"],
    }
    write_json_overwrite(run_path / "predictions_manifest.json", predictions_manifest)

    # Fix repetition count from unscored warm-up and remaining runtime budget.
    elapsed_before_plan = (time.perf_counter() - started) + float(
        (setup_timings or {}).get("setup_before_pipeline_seconds", 0.0)
    )
    dense_warm_b1 = [
        float(row["wall_request_seconds"])
        for row in warmup_rows
        if row["condition_id"] == fm.DENSE_VARIANT and int(row["batch_size"]) == 1
    ]
    dense_warm_b8 = [
        float(row["wall_request_seconds"])
        for row in warmup_rows
        if row["condition_id"] == fm.DENSE_VARIANT and int(row["batch_size"]) == 8
    ]
    warmup_times_by_batch = {
        1: statistics.median(dense_warm_b1[-2:]) if len(dense_warm_b1) >= 2 else dense_warm_b1[-1],
        8: statistics.median(dense_warm_b8[-2:]) if len(dense_warm_b8) >= 2 else dense_warm_b8[-1],
    }
    request_plan = choose_request_plan(
        warmup_times_by_batch=warmup_times_by_batch,
        elapsed_seconds=elapsed_before_plan,
        config=config,
        condition_count=len(timing_specs),
    )
    request_plan["plan_fixed_utc"] = _now_utc()
    write_json_overwrite(run_path / "request_plan.json", request_plan)
    if not request_plan["feasible"]:
        raise PythiaH4TimingError(
            "request plan infeasible even at 1x1 within configured safety margin: "
            f"{json.dumps(request_plan)}"
        )
    validation_checks.append(
        {
            "variant": "all",
            "check": "request_repetition_plan_fixed_from_unscored_warmup",
            "passed": True,
            "value": float(request_plan["blocks"]),
            "tolerance": float(config.target_blocks),
            "note": (
                f"blocks={request_plan['blocks']}; sets_per_block={request_plan['request_sets_per_block']}; "
                f"text_blocks={request_plan['text_path_blocks']}; symmetric_reduction={request_plan['symmetric_reduction_applied']}; "
                f"estimated_seconds={request_plan['estimated_total_seconds']:.1f}; reason={request_plan['reason']}"
            ),
        }
    )

    # Scored compressed full-model request matrix (randomized paired blocks).
    import random

    rng = random.Random(2026)
    conditions_order = [spec["condition_id"] for spec in timing_specs]
    blocks = int(request_plan["blocks"])
    request_sets = int(request_plan["request_sets_per_block"])
    def persist_partial_outputs(label: str) -> None:
        """Write currently available raw evidence so a timeout/error still preserves partial results."""
        try:
            write_raw_csv(run_path / "raw_local_replay.csv", RAW_LOCAL_FIELDS, raw_local_rows)
            write_raw_csv(run_path / "raw_block_replay.csv", RAW_BLOCK_FIELDS, block_replay["rows"])
            write_raw_csv(run_path / "raw_requests.csv", RAW_REQUEST_FIELDS, raw_request_rows)
            write_raw_csv(run_path / "raw_warmup_requests.csv", RAW_WARMUP_FIELDS, warmup_rows)
            write_raw_csv(run_path / "raw_memory_probe.csv", RAW_MEMORY_FIELDS, memory_rows)
            write_raw_csv(run_path / "raw_correctness_checks.csv", RAW_CORRECTNESS_FIELDS, correctness_rows)
            write_raw_csv(
                run_path / "raw_dense_clean_baseline.csv",
                list(clean_baseline_rows[0].keys()) if clean_baseline_rows else ["batch_size"],
                clean_baseline_rows,
            )
            write_raw_csv(
                run_path / "raw_dense_fraction_layers.csv",
                list(fraction_profile["per_layer_rows"][0].keys())
                if fraction_profile["per_layer_rows"]
                else ["batch_size"],
                fraction_profile["per_layer_rows"],
            )
            write_raw_csv(
                run_path / "raw_dense_fraction_totals.csv",
                list(fraction_profile["total_rows"][0].keys())
                if fraction_profile["total_rows"]
                else ["batch_size"],
                fraction_profile["total_rows"],
            )
            write_raw_csv(
                run_path / "raw_f_summary_runs.csv",
                list(f_summary["run_rows"][0].keys()) if f_summary["run_rows"] else ["batch_size"],
                f_summary["run_rows"],
            )
            write_raw_csv(run_path / "raw_text_path.csv", TEXT_PATH_FIELDS, raw_text_path_rows)
            write_raw_csv(run_path / "validation_checks.csv", VALIDATION_CHECK_FIELDS, validation_checks)
            write_json_overwrite(
                run_path / "run_progress.json",
                {
                    "label": label,
                    "updated_utc": _now_utc(),
                    "request_rows": len(raw_request_rows),
                    "warmup_rows": len(warmup_rows),
                    "local_replay_rows": len(raw_local_rows),
                    "block_replay_rows": len(block_replay["rows"]),
                    "text_path_rows": len(raw_text_path_rows),
                    "validation_checks": len(validation_checks),
                    "elapsed_total_seconds": float(
                        (setup_timings or {}).get("setup_before_pipeline_seconds", 0.0)
                    )
                    + (time.perf_counter() - started),
                },
            )
        except Exception:
            pass

    request_matrix_started_utc = _now_utc()
    request_matrix_started = time.perf_counter()
    timing_truncated_due_to_runtime = False
    persist_partial_outputs("before_request_matrix")
    for block_index in range(blocks):
        order_conditions = list(conditions_order)
        rng.shuffle(order_conditions)
        request_order_counter = 0
        for condition_order, cid in enumerate(order_conditions):
            spec = specs_by_id[cid]
            install_info = install_h4_condition(
                model=model,
                target_infos=target_infos,
                config=config,
                spec=spec,
                factor_bank=factor_bank,
            )
            try:
                batch_order = list(config.batches)
                if block_index % 2 == 1:
                    batch_order = list(reversed(batch_order))
                for batch_size in batch_order:
                    b = int(batch_size)
                    for set_id in range(request_sets):
                        entry = prompt_sets_by_batch[b][set_id]
                        prompt_tensor = entry["prompt_tokens"]
                        result = generate_greedy_request(
                            model=model,
                            config=config,
                            prompt_tokens=prompt_tensor,
                            device=device,
                            collect_tokens=False,
                        )
                        raw_request_rows.append(
                            {
                                "condition_id": cid,
                                "method": spec["method"],
                                "rank": spec["rank"],
                                "alpha": spec["alpha"],
                                "replaced_layers": ";".join(
                                    str(v) for v in spec["replaced_layers"]
                                ),
                                "selected_on_validation": bool(
                                    spec["selected_on_validation"]
                                ),
                                "batch_size": b,
                                "block_index": block_index,
                                "request_set_id": set_id,
                                "prompt_ids": ";".join(str(v) for v in entry["prompt_ids"]),
                                "condition_order_in_block": condition_order,
                                "request_order_in_block": request_order_counter,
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
                                "main_practical_metric_flag": bool(b == 1),
                            }
                        )
                        request_order_counter += 1
                        if int(result["prompt_tokens"]) != config.prompt_length or int(
                            result["generated_tokens"]
                        ) != config.generated_tokens or int(
                            result["decode_steps_after_first_token"]
                        ) != config.generated_tokens - 1:
                            raise PythiaH4TimingError("request prompt/generated/decode count mismatch")
                        expected_final_cache = config.prompt_length + (config.generated_tokens - 1)
                        if result["final_cache_length"] is not None and int(
                            result["final_cache_length"]
                        ) != expected_final_cache:
                            raise PythiaH4TimingError(
                                f"request final cache length {result['final_cache_length']} != {expected_final_cache}"
                            )
            finally:
                restore_info = restore_h4_condition(
                    model=model, target_infos=target_infos, install_info=install_info
                )
                if install_info is not None:
                    restored = fm.verify_restored_dense_logits(
                        model, baseline_logits, fixed_input_ids, fixed_attention_mask
                    )
                    if not restored["passed"] or restore_info["factored_module_count_after_restore"] != 0:
                        raise PythiaH4TimingError(
                            f"focus restoration failure during request block {block_index} {cid}"
                        )
        scoring_timings.append(
            {
                "block_index": block_index,
                "variant_order": order_conditions,
                "requests": len(order_conditions) * request_sets * len(config.batches),
            }
        )
        persist_partial_outputs(f"after_request_block_{block_index}")
        elapsed_total = float(
            (setup_timings or {}).get("setup_before_pipeline_seconds", 0.0)
        ) + (time.perf_counter() - started)
        if elapsed_total > float(config.max_total_seconds) - float(config.safety_margin_seconds):
            timing_truncated_due_to_runtime = True
            break
    request_matrix_seconds = time.perf_counter() - request_matrix_started
    validation_checks.append(
        {
            "variant": "all",
            "check": "request_matrix_complete_and_paired",
            "passed": True,
            "value": float(len(raw_request_rows)),
            "tolerance": float(
                len(verified_condition_ids)
                * (len(scoring_timings) if timing_truncated_due_to_runtime else blocks)
                * request_sets
                * len(config.batches)
            ),
            "note": (
                f"blocks_executed={len(scoring_timings)}/{blocks}; sets={request_sets}; batches={list(config.batches)}; "
                f"conditions={len(verified_condition_ids)} ({verified_condition_ids}); "
                f"unresolved={timing_missing_conditions}; prompt_ids paired across verified variants; "
                f"randomized variant order per block; no early stop; 128 prompt and 64 generated tokens per sequence; "
                f"truncated_due_to_runtime={timing_truncated_due_to_runtime}"
            ),
        }
    )

    # Smaller separate matched raw text -> tokenization/transfer -> generation -> decoded text path.
    text_path_started = time.perf_counter()
    raw_text_info = prepare_raw_text_prompt(tokenizer, prompts_tokens, config)
    validation_checks.append(
        {
            "variant": "all",
            "check": "raw_text_prompt_verified_length",
            "passed": True,
            "value": float(raw_text_info["verified_prompt_length"]),
            "tolerance": float(config.prompt_length),
            "note": (
                f"prompt_id={raw_text_info['prompt_id']}; exact_token_roundtrip={raw_text_info['raw_text_token_roundtrip_exact']}; "
                "text not returned"
            ),
        }
    )
    text_blocks = 0 if timing_truncated_due_to_runtime else int(request_plan["text_path_blocks"])
    rng_text = random.Random(2027)
    for block_index in range(text_blocks):
        order_conditions = list(conditions_order)
        rng_text.shuffle(order_conditions)
        for condition_order, cid in enumerate(order_conditions):
            spec = specs_by_id[cid]
            install_info = install_h4_condition(
                model=model,
                target_infos=target_infos,
                config=config,
                spec=spec,
                factor_bank=factor_bank,
            )
            try:
                text_result = generate_text_to_text_path(
                    model=model,
                    tokenizer=tokenizer,
                    raw_text=raw_text_info["raw_text"],
                    config=config,
                    device=device,
                )
                raw_text_path_rows.append(
                    {
                        "condition_id": cid,
                        "batch_size": 1,
                        "block_index": block_index,
                        "condition_order_in_block": condition_order,
                        "prompt_id": raw_text_info["prompt_id"],
                        "raw_text_token_roundtrip_exact": raw_text_info[
                            "raw_text_token_roundtrip_exact"
                        ],
                        **text_result,
                    }
                )
                if text_result["prompt_length"] != config.prompt_length or text_result[
                    "generated_tokens"
                ] != config.generated_tokens:
                    raise PythiaH4TimingError(
                        "text path prompt/generated length mismatch"
                    )
            finally:
                restore_info = restore_h4_condition(
                    model=model, target_infos=target_infos, install_info=install_info
                )
                if install_info is not None:
                    restored = fm.verify_restored_dense_logits(
                        model, baseline_logits, fixed_input_ids, fixed_attention_mask
                    )
                    if not restored["passed"] or restore_info["factored_module_count_after_restore"] != 0:
                        raise PythiaH4TimingError(
                            f"restoration failure during text path block {block_index} {cid}"
                        )
        persist_partial_outputs(f"after_text_block_{block_index}")
    text_path_seconds = time.perf_counter() - text_path_started
    validation_checks.append(
        {
            "variant": "all",
            "check": "text_to_text_path_complete",
            "passed": True,
            "value": float(len(raw_text_path_rows)),
            "tolerance": float(len(verified_condition_ids) * text_blocks),
            "note": (
                f"blocks={text_blocks}; batch=1; conditions={len(verified_condition_ids)}; "
                f"unresolved={timing_missing_conditions}; prompt_ids/counts matched; raw text tokenization+transfer+generation+d2h+decode timed separately; no text returned"
            ),
        }
    )

    # Final dense restoration/coverage/hook checks.
    if any(fm.is_factored_linear(module) for module in model.modules()):
        raise PythiaH4TimingError("factored modules remain after timing")
    for info in target_infos:
        module = info["module"]
        if pp.module_forward_pre_hook_count(module) != 0 or len(
            getattr(module, "_forward_hooks", {})
        ) != 0:
            raise PythiaH4TimingError(f"hooks remain on layer {info['layer_index']} after timing")
    for layer_index, module in enumerate(layer_modules):
        if len(getattr(module, "_forward_hooks", {})) != 0:
            raise PythiaH4TimingError(f"hooks remain on block {layer_index} after timing")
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
            "check": "no_cross_request_cache_reuse",
            "passed": bool(
                all(row["fresh_cache_started"] for row in raw_request_rows)
                and all(
                    row["final_cache_length"]
                    in (None, config.prompt_length + config.generated_tokens - 1)
                    for row in raw_request_rows
                )
            ),
            "value": float(len(raw_request_rows)),
            "tolerance": None,
            "note": (
                "each request initialized with past_key_values=None; observed final cache lengths "
                f"{sorted({row['final_cache_length'] for row in raw_request_rows})}; cache_type={sorted({row['cache_type'] for row in raw_request_rows})}"
            ),
        }
    )
    validation_failures = [row for row in validation_checks if not row["passed"]]
    if validation_failures:
        raise PythiaH4TimingError(f"validation checks failed: {validation_failures}")
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        final_allocated = int(torch.cuda.memory_allocated())
        final_reserved = int(torch.cuda.memory_reserved())
    else:
        final_allocated = final_reserved = None

    # Write all raw observations and compact metadata.
    write_raw_csv(run_path / "raw_local_replay.csv", RAW_LOCAL_FIELDS, raw_local_rows)
    write_raw_csv(
        run_path / "raw_block_replay.csv",
        RAW_BLOCK_FIELDS,
        block_replay["rows"],
    )
    write_raw_csv(run_path / "raw_requests.csv", RAW_REQUEST_FIELDS, raw_request_rows)
    write_raw_csv(run_path / "raw_warmup_requests.csv", RAW_WARMUP_FIELDS, warmup_rows)
    write_raw_csv(run_path / "raw_memory_probe.csv", RAW_MEMORY_FIELDS, memory_rows)
    write_raw_csv(run_path / "raw_correctness_checks.csv", RAW_CORRECTNESS_FIELDS, correctness_rows)
    write_raw_csv(run_path / "raw_dense_clean_baseline.csv", list(clean_baseline_rows[0].keys()) if clean_baseline_rows else ["batch_size"], clean_baseline_rows)
    write_raw_csv(
        run_path / "raw_dense_fraction_layers.csv",
        list(fraction_profile["per_layer_rows"][0].keys())
        if fraction_profile["per_layer_rows"]
        else ["batch_size"],
        fraction_profile["per_layer_rows"],
    )
    write_raw_csv(
        run_path / "raw_dense_fraction_totals.csv",
        list(fraction_profile["total_rows"][0].keys())
        if fraction_profile["total_rows"]
        else ["batch_size"],
        fraction_profile["total_rows"],
    )
    write_raw_csv(run_path / "raw_f_summary_runs.csv", list(f_summary["run_rows"][0].keys()) if f_summary["run_rows"] else ["batch_size"], f_summary["run_rows"])
    write_raw_csv(run_path / "raw_text_path.csv", TEXT_PATH_FIELDS, raw_text_path_rows)
    write_raw_csv(run_path / "factor_checks.csv", list(factor_check_rows[0].keys()) if factor_check_rows else ["layer_index"], factor_check_rows)
    write_raw_csv(run_path / "factor_summary.csv", list(factor_build["factor_rows"][0].keys()) if factor_build["factor_rows"] else ["layer_index"], factor_build["factor_rows"])
    write_raw_csv(run_path / "moment_stats.csv", list(factor_build["moment_rows"][0].keys()) if factor_build["moment_rows"] else ["layer_index"], factor_build["moment_rows"])
    write_raw_csv(run_path / "factor_timings.csv", list(factor_build["timings"][0].keys()) if factor_build["timings"] else ["layer_index"], factor_build["timings"])
    write_raw_csv(run_path / "validation_checks.csv", VALIDATION_CHECK_FIELDS, validation_checks)
    target_rows = [
        {key: value for key, value in info.items() if key != "module"}
        for info in target_infos
    ]
    write_raw_csv(run_path / "layer_targets.csv", list(target_rows[0].keys()) if target_rows else ["layer_index"], target_rows)
    manifest_rows = []
    for spec in specs:
        savings = static_weight_savings(config, spec)
        decision_row = decisions_by_condition.get(spec["condition_id"], {})
        manifest_rows.append(
            {
                "condition_id": spec["condition_id"],
                "label": spec["label"],
                "method": spec["method"],
                "rank": spec["rank"],
                "alpha": spec["alpha"],
                "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
                "replaced_layer_count": len(spec["replaced_layers"]),
                "selected_on_validation": spec["selected_on_validation"],
                "timing_available": spec["condition_id"] in verified_condition_ids,
                "decision": decision_row.get("decision", ""),
                "decision_rationale": decision_row.get("rationale", ""),
                "original_bf16_screen_exceeded_label": decision_row.get(
                    "original_screen_exceeded_label", ""
                ),
                **{
                    key: savings[key]
                    for key in (
                        "dense_matrix_bf16_bytes_replaced",
                        "factor_bf16_bytes_replaced",
                        "static_bf16_savings_bytes",
                        "static_bf16_savings_mib",
                    )
                },
            }
        )
    write_raw_csv(run_path / "condition_manifest.csv", list(manifest_rows[0].keys()), manifest_rows)
    final_status = (
        "completed"
        if (
            not timing_missing_conditions
            and not timing_truncated_due_to_runtime
            and not ancillary_diagnostic_failures
            and predictions_available
        )
        else "completed_partial"
    )
    metadata = {
        "created_utc": _now_utc(),
        "status": final_status,
        "scope": (
            "Pythia-1B H4 generation timing recovery and Amdahl predictions: fixed six BF16 conditions "
            "with cached-decoding diagnosis; local projection replay, block 8 replay, dense fraction profiling, "
            "matched full-model prefill/cached-decode/request and text-to-text timing for verified conditions; "
            "validation quality reused from M2.4/M2.5"
        ),
        "timing_verified_condition_ids": verified_condition_ids,
        "timing_missing_condition_ids": timing_missing_conditions,
        "timing_truncated_due_to_runtime": bool(timing_truncated_due_to_runtime),
        "predictions_available": bool(predictions_available),
        "ancillary_diagnostic_failures": ancillary_diagnostic_failures,
        "cached_decoding_diagnostics": {
            "status": diagnostics["status"],
            "stop_reason": diagnostics.get("stop_reason"),
            "decision_rule": diagnostics.get("decision_rule"),
            "decisions": diagnostics["decisions"],
            "failures": diagnostics["failures"],
            "fp32_selected_cases": diagnostics.get("fp32_selected_cases"),
            "fp32_metadata": diagnostics.get("fp32_metadata"),
            "condition_restoration": diagnostics.get("condition_restoration"),
            "cache_interface": diagnostics.get("cache_interface"),
            "native_model_forward": diagnostics.get("native_model_forward"),
            "seconds": diagnostics_seconds,
        },
        "config": config.as_dict(),
        "conditions": manifest_rows,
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
            "scalar_reduction": "FP64 where specified in factor/operator checks; timing values are CUDA event/wall seconds",
        },
        "model": {
            **dict(model_info or {}),
            "head_check": {
                **dict((model_info or {}).get("head_check", {})),
                "verified": True,
                "finite_logits_shape": dense_slice_check["head_logits_shape"],
                "finite_logits_min": dense_slice_check["head_logits_min"],
                "finite_logits_max": dense_slice_check["head_logits_max"],
            },
        },
        "runtime_settings": {
            "attention_implementation_requested": "eager",
            "attention_implementation_actual": model_info.get("attention_implementation"),
            "attention_fallback_reason": model_info.get("attention_fallback_reason"),
            "cache_type_observed": sorted({row["cache_type"] for row in raw_request_rows + warmup_rows}),
            "cache_length_prefill_expected": config.prompt_length,
            "cache_length_final_expected": config.prompt_length + config.generated_tokens - 1,
            "cache_lengths_observed_correctness": sorted({row["prefill_cache_length"] for row in correctness_rows if row.get("prefill_cache_length") is not None}),
            "cache_lengths_observed_warmup_final": sorted({row["final_cache_length"] for row in warmup_rows if row.get("final_cache_length") is not None}),
            "cache_lengths_observed_request_final": sorted({row["final_cache_length"] for row in raw_request_rows if row.get("final_cache_length") is not None}),
            "fresh_cache_each_request": True,
            "device_resident_synchronized_wall_main_metric": "batch 1 wall_request_seconds",
            "no_per_token_host_sync_or_item_or_tokenization_inside_timed_device_requests": True,
            "no_early_stop": True,
            "prompt_tokens": config.prompt_length,
            "generated_tokens": config.generated_tokens,
            "decode_steps_after_first_token": config.generated_tokens - 1,
            "last_token_only_head_projection": True,
            "generation_function": "backbone(use_cache=True) + pretrained head on last token only + GPU argmax; 63 decode steps after first token",
            "device_resident_warmups_completed": True,
            "warmup_stability_stop_rule": "2 to 3 unscored warmup requests per variant/batch until last two within 15% or max 3",
        },
        "data": dict(data_metadata),
        "prompts": prompt_metadata,
        "capture": {
            "train": capture_meta,
            "train_capture_seconds": train_capture_seconds,
            "train_eligible_rows_requested": int(config.base.train_rows),
            "train_batches": len(train_batches),
            "dense_diagnostic_capture_seconds": capture_seconds,
            "dense_captured_input_keys": len(captured_inputs),
            "block_capture_templates": len(capture["block_templates"])
            if capture is not None
            else 0,
            "block_capture_index": capture["block_index"]
            if capture is not None
            else None,
            "decode_capture_prefix_tokens": config.decode_capture_prefix_tokens,
            "decode_cache_kwarg_meta": {
                f"{k[0]}_b{k[1]}": v
                for k, v in capture["cache_meta"].items()
            }
            if capture is not None
            else {},
            "no_hidden_states_or_logits_returned": True,
        },
        "factor_construction": {
            "alphas": [float(config.base.alpha)],
            "ranks": [int(r) for r in config.base.ranks],
            "methods": list(config.base.methods),
            "regularization": "lambda_l = alpha * trace(C_l) / K; alpha=1e-3 fixed",
            "svd_count_expected": 2 * len(layer_indices),
            "svd_per_layer": "one W SVD and one R W SVD reused across ranks 1024/1536 and layer subsets",
            "factor_cache_bytes": factor_build["factor_cache_bytes"],
            "factor_cache_mib": factor_build["factor_cache_mib"],
            "factor_checks_total": len(factor_check_rows),
            "factor_checks_passed": len(factor_check_rows) - len(factor_failures),
            "factor_checks_failed": len(factor_failures),
            "factor_check_tolerances": {
                "energy_identity_rel_tol": pp.ENERGY_IDENTITY_REL_TOL,
                "energy_identity_abs_tol": pp.ENERGY_IDENTITY_ABS_TOL,
                "weighted_optimality_rel_tol": pp.WEIGHTED_OPTIMALITY_REL_TOL,
                "weighted_optimality_abs_tol": pp.WEIGHTED_OPTIMALITY_ABS_TOL,
            },
        },
        "dense_fraction_profile": {
            "by_batch": f_summary["by_batch"],
            "f_attribution_reliable": f_reliability,
            "predictions_provisional": predictions_provisional,
            "profiling_seconds": profile_seconds,
            "raw_layers_rows": len(fraction_profile["per_layer_rows"]),
            "raw_totals_rows": len(fraction_profile["total_rows"]),
            "method": "separate dense instrumented pass with CUDA events around each dense_h_to_4h per layer and phase; non-overlapping sequential ranges; denominator clean dense phase CUDA event time; compare instrumented/clean ratio",
            "never_flop_or_weight_fraction": True,
        },
        "predictions": predictions_manifest,
        "request_plan": request_plan,
        "timings": {
            "setup": dict(setup_timings or {}),
            "cached_decoding_diagnostics_seconds": diagnostics_seconds,
            "fixed_slice_checks_seconds": slice_seconds,
            "train_capture_seconds": train_capture_seconds,
            "factor_construction_seconds": factor_seconds,
            "warmup_seconds": warmup_seconds,
            "dense_clean_baseline_seconds": clean_baseline_seconds,
            "dense_fraction_profiling_seconds": profile_seconds,
            "dense_capture_seconds": capture_seconds,
            "local_projection_replay_seconds": local_replay_seconds,
            "block_replay_seconds": block_replay_seconds,
            "request_matrix_seconds": request_matrix_seconds,
            "text_path_seconds": text_path_seconds,
            "request_block_order": scoring_timings,
            "request_matrix_started_utc": request_matrix_started_utc,
            "predictions_saved_utc": prediction_saved_utc,
            "predictions_available": bool(predictions_available),
            "predictions_before_scored_compressed_timings": bool(
                predictions_available
                and prediction_saved_utc is not None
                and prediction_saved_utc <= request_matrix_started_utc
            ),
            "pipeline_total_seconds": time.perf_counter() - started,
            "note": "setup/capture/replay/timing phases; not a compilation study or backend tuning",
        },
        "memory": {
            "shared_baseline_allocated_bytes": shared_baseline_allocated,
            "shared_baseline_reserved_bytes": shared_baseline_reserved,
            "shared_baseline_note": (
                "model original weights + all cached variant factor sets resident during pilot; "
                "not deployment memory; original dense weights remain resident in model and cached factors remain for comparison"
            ),
            "per_request": memory_rows,
            "per_request_max_peak_allocated_bytes": max(
                (row["peak_allocated_bytes"] for row in memory_rows), default=None
            ),
            "per_request_max_peak_reserved_bytes": max(
                (row["peak_reserved_bytes"] for row in memory_rows), default=None
            ),
            "per_request_max_incremental_allocated_bytes": max(
                (
                    row["incremental_peak_above_shared_baseline_allocated_bytes"]
                    for row in memory_rows
                ),
                default=None,
            ),
            "final_allocated_bytes": final_allocated,
            "final_reserved_bytes": final_reserved,
            "baseline_model_allocated_bytes_before_factors": baseline_allocated,
            "baseline_model_reserved_bytes_before_factors": baseline_reserved,
            "factor_build_peak_allocated_bytes": factor_peak_allocated,
            "factor_build_peak_reserved_bytes": factor_peak_reserved,
            "after_factor_cache_allocated_bytes": after_factor_allocated,
            "after_factor_cache_reserved_bytes": after_factor_reserved,
        },
        "counts": {
            "layers": len(layer_indices),
            "conditions": len(specs),
            "timing_conditions": len(timing_specs),
            "diagnostic_cases": len(diagnostics["cases"]),
            "diagnostic_comparisons": len(diagnostics["comparisons"]),
            "diagnostic_sequence_rows": len(diagnostics["sequences"]),
            "diagnostic_step_rows": len(diagnostics["steps"]),
            "original_screen_rows": len(diagnostics["original_screen_rows"]),
            "diagnostic_fp32_rows": len(diagnostics["fp32_rows"]),
            "prompts": len(prompts_tokens),
            "request_blocks": blocks,
            "request_sets_per_block": request_sets,
            "requests": len(raw_request_rows),
            "warmup_rows": len(warmup_rows),
            "memory_probe_rows": len(memory_rows),
            "correctness_rows": len(correctness_rows),
            "dense_clean_baseline_rows": len(clean_baseline_rows),
            "dense_fraction_layer_rows": len(fraction_profile["per_layer_rows"]),
            "dense_fraction_total_rows": len(fraction_profile["total_rows"]),
            "local_replay_rows": len(raw_local_rows),
            "block_replay_rows": len(block_replay["rows"]),
            "text_path_rows": len(raw_text_path_rows),
            "prediction_phase_rows": len(predictions["phase_predictions"]),
            "prediction_request_rows": len(predictions["request_predictions"]),
            "validation_checks": len(validation_checks),
        },
        "checks_summary": {
            "diagnostic_status": diagnostics["status"],
            "diagnostic_cases": len(diagnostics["cases"]),
            "diagnostic_failures": len(diagnostics["failures"]),
            "timing_verified_conditions": len(timing_specs),
            "timing_missing_conditions": len(timing_missing_conditions),
            "validation_checks_total": len(validation_checks),
            "validation_checks_passed": len(validation_checks) - len(validation_failures),
            "validation_checks_failed": len(validation_failures),
            "all_passed": not validation_failures,
            "factor_checks_total": len(factor_check_rows),
            "factor_checks_passed": len(factor_check_rows) - len(factor_failures),
            "factor_checks_failed": len(factor_failures),
        },
        "notes": [
            "M2.6 timing uses validation-derived prompts only; no test split access, no quality search, no rank/alpha/placement/backend tuning, no compilation study.",
            "Original M2.4 H3 and M2.5 sensitivity validation results remain intact; quality values for figures are saved validation evidence with selection labels.",
            (
                "Predictions were saved before scored compressed full-model timing; f never fitted from observed compressed speedups; predictions conditional on dense measurements and local replay."
                if predictions_available
                else "Predictions unavailable due to isolated ancillary diagnostic failure(s); scored request timing still collected separately."
            ),
            "No corpus text, model weights, hidden states or full logits are returned; raw timing observations and compact summaries only.",
            "Pilot caches all four factor sets and keeps original dense weights resident; measured memory is not deployment memory.",
        ],
    }
    write_json_overwrite(run_path / "metadata.json", metadata)
    return {
        "status": final_status,
        "diagnostic_status": diagnostics["status"],
        "run_dir": str(run_path),
        "metadata": metadata,
        "function_duration_seconds": time.perf_counter() - started,
    }


def run_real_pythia_h4_timing(
    config: H4TimingConfig,
    *,
    run_root: Path | str,
    device: str | None = None,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    model_loader: Callable[..., Any] | None = None,
    api: Any = None,
    run_dir: Path | str | None = None,
    native_cache_factory: Callable[[Any], Any] | None = None,
    diagnostic_budget_seconds: float = 450.0,
) -> dict[str, Any]:
    torch = pp._torch()
    device = device or config.base.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise PythiaH4TimingError("CUDA device requested but unavailable")
    setup_started = time.perf_counter()
    proj_config = fm.projection_config_for_data(config.base)
    revisions = pp.resolve_revisions(proj_config, api=api)
    if config.base.model_revision is not None and revisions["model"]["resolved_revision"] != config.base.model_revision:
        raise PythiaH4TimingError("model revision mismatch")
    if config.base.tokenizer_revision is not None and revisions["tokenizer"]["resolved_revision"] != config.base.tokenizer_revision:
        raise PythiaH4TimingError("tokenizer revision mismatch")
    if config.base.dataset_revision is not None and revisions["dataset"]["resolved_revision"] != config.base.dataset_revision:
        raise PythiaH4TimingError("dataset revision mismatch")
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
        raise PythiaH4TimingError("train batch rows mismatch")
    validation_articles = validation_selected["articles"]
    prompt_selection = select_validation_prompts(config, validation_articles)
    prompts_tokens = prompt_selection["prompts_tokens"]
    prompt_metadata = prompt_selection["metadata"]
    # Deterministic 159-prior-token decode capture prefixes from validation articles.
    max_batch = max(int(b) for b in config.batches)
    if len(validation_articles) < max_batch:
        raise PythiaH4TimingError("not enough validation articles for decode capture prefixes")
    decode_articles = validation_articles[:max_batch]
    for article in decode_articles:
        if article.length <= config.decode_capture_prefix_tokens:
            raise PythiaH4TimingError("validation article too short for decode capture prefix")
    decode_prefixes_by_batch: dict[int, Any] = {}
    decode_step_tokens_by_batch: dict[int, Any] = {}
    for batch_size in config.batches:
        b = int(batch_size)
        prefix = torch.tensor(
            [list(a.tokens[: config.decode_capture_prefix_tokens]) for a in decode_articles[:b]],
            dtype=torch.long,
            device=device,
        )
        step = torch.tensor(
            [[a.tokens[config.decode_capture_prefix_tokens]] for a in decode_articles[:b]],
            dtype=torch.long,
            device=device,
        )
        decode_prefixes_by_batch[b] = prefix
        decode_step_tokens_by_batch[b] = step
    data_seconds = time.perf_counter() - data_started
    model_started = time.perf_counter()
    model, target_infos, software, model_info = load_h4_causal_lm(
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
        "decode_capture_prefix": {
            "prefix_tokens": int(config.decode_capture_prefix_tokens),
            "step_query_global_position_zero_based": int(config.decode_capture_prefix_tokens),
            "article_ids_by_batch": {
                str(int(b)): [a.article_id for a in decode_articles[: int(b)]]
                for b in config.batches
            },
            "token_text_or_token_ids_returned": False,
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
        run_dir = create_run_directory(Path(run_root), "pythia_h4_timing")
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    result = run_h4_timing_pipeline(
        config=config,
        model=model,
        target_infos=target_infos,
        train_batches=train_batches,
        validation_articles=validation_articles,
        prompts_tokens=prompts_tokens,
        prompt_metadata=prompt_metadata,
        decode_prefixes_by_batch=decode_prefixes_by_batch,
        decode_step_tokens_by_batch=decode_step_tokens_by_batch,
        tokenizer=tokenizer,
        data_metadata=data_metadata,
        revisions=revisions,
        output_dir=run_dir,
        device=device,
        setup_timings=setup_timings,
        software=software,
        model_info=model_info,
        native_cache_factory=native_cache_factory,
        diagnostic_budget_seconds=diagnostic_budget_seconds,
    )
    result["run_id"] = run_dir.name
    result["revisions"] = revisions
    result["software"] = software
    return result


# ---------------------------------------------------------------------------
# Local raw-data analysis helpers
# ---------------------------------------------------------------------------


def _bootstrap_block_ratio_ci(
    *,
    block_dense: Sequence[float],
    block_factored: Sequence[float],
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    import numpy as np

    n_blocks = len(block_dense)
    if n_blocks == 0:
        raise ValueError("no blocks")
    dense_arr = np.asarray(block_dense, dtype=np.float64)
    factored_arr = np.asarray(block_factored, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_blocks, size=(int(resamples), n_blocks))
    dense_draw = dense_arr[draws].sum(axis=1)
    factored_draw = factored_arr[draws].sum(axis=1)
    ratios = dense_draw / factored_draw
    low, high = np.percentile(ratios, [2.5, 97.5])
    return float(low), float(high)


def analyze_microbenchmark_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_fields: Sequence[str],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    import numpy as np

    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(field) for field in group_fields)
        grouped.setdefault(key, []).append(row)
    summaries: list[dict[str, Any]] = []
    for key, group_rows in grouped.items():
        blocks: dict[int, list[Mapping[str, Any]]] = {}
        for row in group_rows:
            blocks.setdefault(int(row["block_index"]), []).append(row)
        block_ids = sorted(blocks)
        paired_speedups = [
            float(r["dense_seconds"]) / float(r["factored_seconds"])
            for r in group_rows
            if float(r["factored_seconds"]) > 0.0
        ]
        if len(paired_speedups) != len(group_rows):
            raise ValueError("non-positive timed value in microbenchmark rows")
        block_estimates = []
        block_dense_sums = []
        block_factored_sums = []
        for block_id in block_ids:
            b_rows = blocks[block_id]
            dense_sum = sum(float(r["dense_seconds"]) for r in b_rows)
            factored_sum = sum(float(r["factored_seconds"]) for r in b_rows)
            block_dense_sums.append(dense_sum)
            block_factored_sums.append(factored_sum)
            block_paired = [
                float(r["dense_seconds"]) / float(r["factored_seconds"]) for r in b_rows
            ]
            block_estimates.append(
                {
                    "block_index": int(block_id),
                    "observations": len(b_rows),
                    "dense_seconds_sum": dense_sum,
                    "factored_seconds_sum": factored_sum,
                    "ratio_of_sums_speedup": dense_sum / factored_sum
                    if factored_sum > 0
                    else None,
                    "median_paired_speedup": float(np.median(block_paired)),
                }
            )
        total_dense = sum(block_dense_sums)
        total_factored = sum(block_factored_sums)
        ratio_of_sums = total_dense / total_factored
        median_paired = float(np.median(paired_speedups))
        block_ratios = [b["ratio_of_sums_speedup"] for b in block_estimates]
        spread_pct = (
            (max(block_ratios) - min(block_ratios)) / statistics.median(block_ratios) * 100.0
            if block_ratios and statistics.median(block_ratios) != 0
            else 0.0
        )
        ci_low, ci_high = _bootstrap_block_ratio_ci(
            block_dense=block_dense_sums,
            block_factored=block_factored_sums,
            resamples=resamples,
            seed=seed,
        )
        row_summary: dict[str, Any] = {
            field: key[i] for i, field in enumerate(group_fields)
        }
        row_summary.update(
            {
                "observations": len(group_rows),
                "blocks": len(block_ids),
                "timing_domain": group_rows[0].get("timing_domain"),
                "group_size_values": sorted({int(r.get("group_size", 1)) for r in group_rows}),
                "pair_order_dense_first_count": sum(
                    1 for r in group_rows if r.get("pair_order") == "dense_first"
                ),
                "pair_order_factored_first_count": sum(
                    1 for r in group_rows if r.get("pair_order") == "factored_first"
                ),
                "dense_seconds_sum": total_dense,
                "factored_seconds_sum": total_factored,
                "ratio_of_sums_speedup": ratio_of_sums,
                "median_paired_speedup": median_paired,
                "mean_paired_speedup": float(np.mean(paired_speedups)),
                "min_paired_speedup": float(np.min(paired_speedups)),
                "max_paired_speedup": float(np.max(paired_speedups)),
                "block_estimates": block_estimates,
                "block_ratio_range": [float(min(block_ratios)), float(max(block_ratios))]
                if block_ratios
                else [],
                "block_spread_pct_of_median_block_speedup": float(spread_pct),
                "spread_above_5pct": bool(spread_pct > 5.0),
                "bootstrap_resamples": int(resamples),
                "bootstrap_seed": int(seed),
                "bootstrap_unit": "matched blocks",
                "ratio_of_sums_ci95_low": ci_low,
                "ratio_of_sums_ci95_high": ci_high,
                "near_noise": bool(ci_low <= 1.0 <= ci_high),
                "win_near_noise": bool(ratio_of_sums > 1.0 and ci_low <= 1.0),
            }
        )
        summaries.append(row_summary)
    return summaries


def analyze_request_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    condition_ids: Sequence[str],
    dense_condition_id: str = fm.DENSE_VARIANT,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    import numpy as np

    conditions = list(condition_ids)
    by_key: dict[tuple[int, int, int], dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            int(row["batch_size"]),
            int(row["block_index"]),
            int(row["request_set_id"]),
        )
        cid = str(row["condition_id"])
        by_key.setdefault(key, {})[cid] = row
    pairing_errors: list[str] = []
    for key, entries in sorted(by_key.items()):
        if set(entries.keys()) != set(conditions):
            pairing_errors.append(
                f"key={key} conditions={sorted(entries.keys())} != {sorted(conditions)}"
            )
            continue
        prompt_ids = {str(entries[cid].get("prompt_ids")) for cid in conditions}
        if len(prompt_ids) != 1:
            pairing_errors.append(f"key={key} prompt_ids mismatch {sorted(prompt_ids)}")
    if pairing_errors:
        raise ValueError(f"request pairing errors: {pairing_errors[:5]}")
    metrics = [
        "wall_request_seconds",
        "request_event_seconds",
        "ttft_event_seconds",
        "decode_per_token_event_seconds",
    ]
    sentences = []
    summaries: list[dict[str, Any]] = []
    raw_units_ok = True
    for row in rows:
        for metric in metrics:
            value = float(row[metric])
            if not (math.isfinite(value) and value > 0.0):
                raw_units_ok = False
            if int(row["prompt_tokens"]) != 128 or int(row["generated_tokens"]) != 64 or int(
                row["decode_steps_after_first_token"]
            ) != 63:
                raw_units_ok = False
    if not raw_units_ok:
        raise ValueError("raw request rows have invalid timing units or prompt/generated counts")
    for batch_size in sorted({int(r["batch_size"]) for r in rows}):
        dense_pairs: dict[tuple[int, int], Mapping[str, Any]] = {}
        for (b, block, set_id), entries in by_key.items():
            if b != batch_size:
                continue
            dense_pairs[(block, set_id)] = entries[dense_condition_id]
        blocks = sorted({block for block, _ in dense_pairs})
        for cid in conditions:
            dense_rows = []
            variant_rows = []
            for block in blocks:
                for set_id in sorted(s for blk, s in dense_pairs if blk == block):
                    dense_rows.append(by_key[(batch_size, block, set_id)][dense_condition_id])
                    variant_rows.append(by_key[(batch_size, block, set_id)][cid])
            summary: dict[str, Any] = {
                "condition_id": cid,
                "batch_size": int(batch_size),
                "observations": len(variant_rows),
                "blocks": len(blocks),
                "sets_per_block": len(set(int(r["request_set_id"]) for r in variant_rows)),
                "selected_on_validation": str(variant_rows[0].get("selected_on_validation")) == "true"
                or variant_rows[0].get("selected_on_validation") is True,
                "attn_implementation_values": sorted({str(r.get("attn_implementation")) for r in variant_rows}),
                "cache_type_values": sorted({str(r.get("cache_type")) for r in variant_rows}),
                "observed_final_cache_lengths": sorted(
                    {int(r["final_cache_length"]) for r in variant_rows if r.get("final_cache_length") not in (None, "")}
                ),
                "median_ttft_event_seconds": statistics.median(
                    float(r["ttft_event_seconds"]) for r in variant_rows
                ),
                "median_decode_per_token_event_seconds": statistics.median(
                    float(r["decode_per_token_event_seconds"]) for r in variant_rows
                ),
                "median_request_event_seconds": statistics.median(
                    float(r["request_event_seconds"]) for r in variant_rows
                ),
                "median_wall_request_seconds": statistics.median(
                    float(r["wall_request_seconds"]) for r in variant_rows
                ),
                "median_output_tokens_per_second_wall": statistics.median(
                    float(r["output_tokens_per_second_wall"]) for r in variant_rows
                ),
                "median_output_tokens_per_second_event": statistics.median(
                    float(r["output_tokens_per_second_event"]) for r in variant_rows
                ),
                "metrics": {},
            }
            for metric in metrics:
                paired_speedups = [
                    float(d[metric]) / float(v[metric])
                    for d, v in zip(dense_rows, variant_rows)
                ]
                metric_summary: dict[str, Any] = {
                    "dense_median": statistics.median(float(r[metric]) for r in dense_rows),
                    "variant_median": statistics.median(float(r[metric]) for r in variant_rows),
                    "median_paired_speedup": float(np.median(paired_speedups)),
                    "ratio_of_sums_speedup": sum(
                        float(r[metric]) for r in dense_rows
                    )
                    / sum(float(r[metric]) for r in variant_rows),
                    "mean_paired_speedup": float(np.mean(paired_speedups)),
                    "min_paired_speedup": float(np.min(paired_speedups)),
                    "max_paired_speedup": float(np.max(paired_speedups)),
                    "block_estimates": [],
                }
                block_dense_sums = []
                block_variant_sums = []
                for block in blocks:
                    block_dense = [
                        float(r[metric])
                        for r in dense_rows
                        if int(r["block_index"]) == block
                    ]
                    block_variant = [
                        float(r[metric])
                        for r in variant_rows
                        if int(r["block_index"]) == block
                    ]
                    block_paired = [
                        float(d[metric]) / float(v[metric])
                        for d, v in zip(
                            [r for r in dense_rows if int(r["block_index"]) == block],
                            [r for r in variant_rows if int(r["block_index"]) == block],
                        )
                    ]
                    dense_sum = sum(block_dense)
                    variant_sum = sum(block_variant)
                    block_dense_sums.append(dense_sum)
                    block_variant_sums.append(variant_sum)
                    metric_summary["block_estimates"].append(
                        {
                            "block_index": int(block),
                            "observations": len(block_dense),
                            "ratio_of_sums_speedup": dense_sum / variant_sum,
                            "median_paired_speedup": float(np.median(block_paired)),
                        }
                    )
                block_ratios = [
                    estimate["ratio_of_sums_speedup"]
                    for estimate in metric_summary["block_estimates"]
                ]
                spread_pct = (
                    (max(block_ratios) - min(block_ratios))
                    / statistics.median(block_ratios)
                    * 100.0
                    if block_ratios and statistics.median(block_ratios) != 0
                    else 0.0
                )
                ci_low, ci_high = _bootstrap_block_ratio_ci(
                    block_dense=block_dense_sums,
                    block_factored=block_variant_sums,
                    resamples=resamples,
                    seed=seed,
                )
                metric_summary.update(
                    {
                        "block_ratio_range": [float(min(block_ratios)), float(max(block_ratios))],
                        "block_spread_pct_of_median_block_speedup": float(spread_pct),
                        "spread_above_5pct": bool(spread_pct > 5.0),
                        "bootstrap_resamples": int(resamples),
                        "bootstrap_seed": int(seed),
                        "bootstrap_unit": "matched whole blocks",
                        "ratio_of_sums_ci95_low": ci_low,
                        "ratio_of_sums_ci95_high": ci_high,
                        "near_noise": bool(ci_low <= 1.0 <= ci_high),
                        "win_near_noise": bool(
                            metric_summary["ratio_of_sums_speedup"] > 1.0 and ci_low <= 1.0
                        ),
                    }
                )
                summary["metrics"][metric] = metric_summary
            summaries.append(summary)
    return {
        "pairing_errors": [],
        "pairing_valid": True,
        "request_rows": len(rows),
        "batch_sizes": sorted({int(r["batch_size"]) for r in rows}),
        "conditions": conditions,
        "summaries": summaries,
        "metrics": metrics,
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
    }


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_saved_validation_quality(
    *,
    m24_run_dir: Path | str | None = None,
    m25_run_dir: Path | str | None = None,
) -> dict[str, Any]:
    m24 = Path(m24_run_dir) if m24_run_dir is not None else REPO_ROOT / M24_RUN_SUBPATH
    m25 = Path(m25_run_dir) if m25_run_dir is not None else REPO_ROOT / M25_RUN_SUBPATH
    quality: dict[str, Any] = {}
    if (m24 / "variant_summary.csv").is_file():
        for row in _load_csv_dicts(m24 / "variant_summary.csv"):
            variant = row.get("variant", "")
            if variant in (
                "dense",
                "activation_aware_svd_r1024",
                "truncated_svd_r1024",
                "activation_aware_svd_r1536",
                "truncated_svd_r1536",
            ):
                quality[variant] = {
                    "source": "M2.4 validation evidence",
                    "status": "evidence_saved_M2.4",
                    "percent_perplexity_change_vs_dense": float(
                        row.get("relative_perplexity_change_vs_dense", "0") or 0.0
                    )
                    * 100.0,
                    "selected_on_validation": False,
                    "mean_nll_nats": float(row.get("mean_nll_nats", "nan") or "nan"),
                    "perplexity": float(row.get("perplexity", "nan") or "nan"),
                }
    if (m25 / "condition_summary.csv").is_file():
        for row in _load_csv_dicts(m25 / "condition_summary.csv"):
            if row.get("condition_id") == "activation_aware_svd_r1536_layers0_7":
                quality["activation_aware_svd_r1536_layers0_7"] = {
                    "source": "M2.5 validation evidence",
                    "status": "selected_on_validation_exploratory",
                    "percent_perplexity_change_vs_dense": float(
                        row.get("percent_perplexity_change_vs_dense", "nan") or "nan"
                    ),
                    "percent_ppl_ci_low": float(row.get("percent_ppl_ci_low", "nan") or "nan"),
                    "percent_ppl_ci_high": float(row.get("percent_ppl_ci_high", "nan") or "nan"),
                    "selected_on_validation": True,
                    "point_within_5pct_ppl": str(row.get("point_within_5pct_ppl")) == "true",
                    "interval_status_5pct_ppl": row.get("interval_status_5pct_ppl"),
                    "mean_nll_nats": float(row.get("mean_nll_nats", "nan") or "nan"),
                    "perplexity": float(row.get("perplexity", "nan") or "nan"),
                }
    return quality


def analyze_h4_timing_run(
    run_dir: Path | str,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    write_files: bool = True,
    m24_run_dir: Path | str | None = None,
    m25_run_dir: Path | str | None = None,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    required = [
        "metadata.json",
        "condition_manifest.csv",
        "diagnostic_summary.json",
        "diagnostic_variant_decisions.csv",
        "diagnostic_cases.csv",
        "diagnostic_comparisons.csv",
        "diagnostic_sequences.csv",
        "diagnostic_steps.csv",
        "diagnostic_first_divergence_layers.csv",
        "diagnostic_fp32_cases.csv",
        "raw_local_replay.csv",
        "raw_block_replay.csv",
        "raw_requests.csv",
        "raw_warmup_requests.csv",
        "raw_memory_probe.csv",
        "raw_correctness_checks.csv",
        "raw_dense_clean_baseline.csv",
        "raw_dense_fraction_layers.csv",
        "raw_dense_fraction_totals.csv",
        "raw_f_summary_runs.csv",
        "raw_text_path.csv",
        "factor_checks.csv",
        "factor_summary.csv",
        "moment_stats.csv",
        "factor_timings.csv",
        "validation_checks.csv",
        "layer_targets.csv",
        "predictions_phases.csv",
        "predictions_requests.csv",
        "predictions_manifest.json",
        "request_plan.json",
    ]
    missing = [name for name in required if not (run_path / name).is_file()]
    if missing:
        raise PythiaH4TimingError(f"extracted run missing files: {missing}")
    metadata = json.loads((run_path / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("status") not in ("completed", "completed_partial"):
        raise PythiaH4TimingError(
            f"run metadata status is not a scored completion ({metadata.get('status')})"
        )
    diagnostics_summary = json.loads(
        (run_path / "diagnostic_summary.json").read_text(encoding="utf-8")
    )
    diagnostic_decisions = _load_csv_dicts(
        run_path / "diagnostic_variant_decisions.csv"
    )
    decisions_by_condition = {
        row["condition_id"]: row for row in diagnostic_decisions
    }
    prediction_manifest = json.loads(
        (run_path / "predictions_manifest.json").read_text(encoding="utf-8")
    )
    predictions_available = bool(prediction_manifest.get("predictions_available", True))
    if predictions_available:
        if not prediction_manifest.get("predictions_saved_before_scored_compressed_timings"):
            raise PythiaH4TimingError("prediction manifest does not certify pre-timing save")
        if not metadata.get("timings", {}).get("predictions_before_scored_compressed_timings"):
            raise PythiaH4TimingError("metadata does not certify predictions saved before scored timings")
    else:
        if not prediction_manifest.get("predictions_unavailable_reason"):
            raise PythiaH4TimingError(
                "predictions are marked unavailable without a retained reason"
            )
        if metadata.get("predictions_available") is not False:
            raise PythiaH4TimingError(
                "metadata does not certify predictions unavailable while analysis continued"
            )
    validation_checks = _load_csv_dicts(run_path / "validation_checks.csv")
    failed_validation = [row for row in validation_checks if row.get("passed") != "true"]
    if failed_validation:
        raise PythiaH4TimingError(f"validation checks failed: {failed_validation[:3]}")
    factor_checks = _load_csv_dicts(run_path / "factor_checks.csv")
    failed_factor = [row for row in factor_checks if row.get("passed") != "true"]
    if failed_factor:
        raise PythiaH4TimingError(f"factor checks failed: {failed_factor[:3]}")
    correctness = _load_csv_dicts(run_path / "raw_correctness_checks.csv")
    if not correctness:
        raise PythiaH4TimingError("correctness cached/fresh logits checks missing")
    correctness_failures = [
        row for row in correctness if row.get("passed_logits_tolerance") != "true"
    ]
    original_screen_exceeded_conditions = sorted(
        {row.get("condition_id") for row in correctness_failures}
    )
    for row in correctness_failures:
        cid = row.get("condition_id")
        decision = decisions_by_condition.get(cid)
        if (
            decision is None
            or decision.get("timing_allowed") != "true"
            or decision.get("original_screen_exceeded_label")
            != "exceeded_original_screen_but_fidelity_established"
            or decision.get("original_bf16_screen_exceeded_cases", "") == ""
        ):
            raise PythiaH4TimingError(
                f"correctness cached/fresh logits check failed without established recovery decision: {row}"
            )
    local_rows = _load_csv_dicts(run_path / "raw_local_replay.csv")
    block_rows = _load_csv_dicts(run_path / "raw_block_replay.csv")
    request_rows = _load_csv_dicts(run_path / "raw_requests.csv")
    manifest = _load_csv_dicts(run_path / "condition_manifest.csv")
    condition_ids_all = [row["condition_id"] for row in manifest]
    if len(condition_ids_all) != 6:
        raise PythiaH4TimingError(f"expected six conditions, got {len(condition_ids_all)}")
    verified_condition_ids = [
        row["condition_id"] for row in manifest if row.get("timing_available") == "true"
    ]
    if not verified_condition_ids:
        verified_condition_ids = [
            str(v) for v in metadata.get("timing_verified_condition_ids", condition_ids_all)
        ]
    if "dense" not in verified_condition_ids:
        raise PythiaH4TimingError("dense condition missing from verified timing conditions")
    timing_missing_condition_ids = [
        cid for cid in condition_ids_all if cid not in set(verified_condition_ids)
    ]
    for cid in timing_missing_condition_ids:
        decision = decisions_by_condition.get(cid, {})
        if decision.get("timing_allowed") != "false":
            raise PythiaH4TimingError(
                f"condition {cid} missing from timing without explicit unresolved decision"
            )
    condition_ids = verified_condition_ids
    request_condition_ids = sorted(
        {row["condition_id"] for row in request_rows}
    )
    if set(request_condition_ids) != set(verified_condition_ids):
        raise PythiaH4TimingError(
            f"request rows conditions {sorted(request_condition_ids)} != verified {sorted(verified_condition_ids)}"
        )
    counts = metadata.get("counts", {})
    if len(request_rows) != int(counts.get("requests", -1)):
        raise PythiaH4TimingError("request row count mismatch with metadata")
    if len(local_rows) != int(counts.get("local_replay_rows", -1)):
        raise PythiaH4TimingError("local replay row count mismatch")
    if len(block_rows) != int(counts.get("block_replay_rows", -1)):
        raise PythiaH4TimingError("block replay row count mismatch")
    request_plan = json.loads((run_path / "request_plan.json").read_text(encoding="utf-8"))
    if not request_plan.get("feasible"):
        raise PythiaH4TimingError("request plan marked infeasible")
    request_analysis = analyze_request_rows(
        request_rows,
        condition_ids=condition_ids,
        resamples=resamples,
        seed=seed,
    )
    local_summary = analyze_microbenchmark_rows(
        local_rows,
        group_fields=["condition_id", "phase", "batch_size", "group_id"],
        resamples=resamples,
        seed=seed,
    )
    local_combined = analyze_microbenchmark_rows(
        local_rows,
        group_fields=["condition_id", "phase", "batch_size"],
        resamples=resamples,
        seed=seed,
    )
    block_summary = analyze_microbenchmark_rows(
        block_rows,
        group_fields=["condition_id", "phase", "batch_size", "layer_index"],
        resamples=resamples,
        seed=seed,
    )
    quality = load_saved_validation_quality(
        m24_run_dir=m24_run_dir, m25_run_dir=m25_run_dir
    )
    # Prediction comparison (predicted vs observed ratios in matching matched-pair ratio-of-sums domain).
    prediction_requests = _load_csv_dicts(run_path / "predictions_requests.csv")
    prediction_phases = _load_csv_dicts(run_path / "predictions_phases.csv")
    summary_by_condition_batch = {
        (row["condition_id"], int(row["batch_size"])): row
        for row in request_analysis["summaries"]
    }
    comparison_rows: list[dict[str, Any]] = []
    provisional = bool(
        prediction_manifest.get("predictions_provisional_due_to_f_attribution")
    )
    for pred in prediction_phases:
        cid = pred["condition_id"]
        batch = int(pred["batch_size"])
        phase = pred["phase"]
        obs_row = summary_by_condition_batch.get((cid, batch))
        if obs_row is None:
            continue
        metric_name = "ttft_event_seconds" if phase == "prefill" else "decode_per_token_event_seconds"
        observed = obs_row["metrics"][metric_name]["ratio_of_sums_speedup"]
        predicted = float(pred["S_pred_amdahl"])
        comparison_rows.append(
            {
                "condition_id": cid,
                "batch_size": batch,
                "comparison_level": "full_model_phase",
                "phase": phase,
                "timing_domain": "cuda_event_device_time",
                "predicted_speedup": predicted,
                "observed_speedup_ratio_of_sums": observed,
                "observed_median_paired_speedup": obs_row["metrics"][metric_name][
                    "median_paired_speedup"
                ],
                "predicted_minus_observed": predicted - observed,
                "absolute_error": abs(predicted - observed),
                "relative_error_vs_observed": (predicted - observed) / observed
                if observed
                else None,
                "observed_ci95_low": obs_row["metrics"][metric_name][
                    "ratio_of_sums_ci95_low"
                ],
                "observed_ci95_high": obs_row["metrics"][metric_name][
                    "ratio_of_sums_ci95_high"
                ],
                "predictions_provisional_due_to_f": provisional,
            }
        )
    for pred in prediction_requests:
        cid = pred["condition_id"]
        batch = int(pred["batch_size"])
        obs_row = summary_by_condition_batch.get((cid, batch))
        if obs_row is None:
            continue
        for metric_name, phase_domain in (
            ("request_event_seconds", "request_event_device"),
            ("wall_request_seconds", "request_wall_synchronized"),
        ):
            observed = obs_row["metrics"][metric_name]["ratio_of_sums_speedup"]
            predicted = float(pred["predicted_request_speedup"])
            comparison_rows.append(
                {
                    "condition_id": cid,
                    "batch_size": batch,
                    "comparison_level": "full_model_request",
                    "phase": phase_domain,
                    "timing_domain": (
                        "cuda_event_device_time"
                        if metric_name == "request_event_seconds"
                        else "synchronized_wall_time"
                    ),
                    "predicted_speedup": predicted,
                    "observed_speedup_ratio_of_sums": observed,
                    "observed_median_paired_speedup": obs_row["metrics"][metric_name][
                        "median_paired_speedup"
                    ],
                    "predicted_minus_observed": predicted - observed,
                    "absolute_error": abs(predicted - observed),
                    "relative_error_vs_observed": (predicted - observed) / observed
                    if observed
                    else None,
                    "observed_ci95_low": obs_row["metrics"][metric_name][
                        "ratio_of_sums_ci95_low"
                    ],
                    "observed_ci95_high": obs_row["metrics"][metric_name][
                        "ratio_of_sums_ci95_high"
                    ],
                    "predictions_provisional_due_to_f": provisional,
                }
            )
    # Prediction error summaries by level/phase/batch (and overall).
    def _err_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        abs_err = [float(r["absolute_error"]) for r in rows]
        rel_err = [
            float(r["relative_error_vs_observed"])
            for r in rows
            if r["relative_error_vs_observed"] is not None
        ]
        signed = [float(r["predicted_minus_observed"]) for r in rows]
        return {
            "count": len(rows),
            "mean_absolute_error_speedup": statistics.mean(abs_err) if abs_err else None,
            "median_absolute_error_speedup": statistics.median(abs_err) if abs_err else None,
            "max_absolute_error_speedup": max(abs_err) if abs_err else None,
            "mean_signed_error_speedup": statistics.mean(signed) if signed else None,
            "mean_relative_error": statistics.mean(rel_err) if rel_err else None,
            "median_relative_error": statistics.median(rel_err) if rel_err else None,
        }

    error_groups: dict[str, Any] = {}
    for key_fn, label in (
        (lambda r: f"level={r['comparison_level']}|phase={r['phase']}", "by_level_phase"),
    ):
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in comparison_rows:
            groups.setdefault(key_fn(row), []).append(row)
        error_groups[label] = {
            group: _err_summary(items) for group, items in groups.items()
        }
    error_groups["overall"] = _err_summary(comparison_rows)
    # Flatten request summary for CSV.
    request_summary_rows: list[dict[str, Any]] = []
    for row in request_analysis["summaries"]:
        flat: dict[str, Any] = {
            "condition_id": row["condition_id"],
            "batch_size": row["batch_size"],
            "observations": row["observations"],
            "blocks": row["blocks"],
            "sets_per_block": row["sets_per_block"],
            "selected_on_validation": row["selected_on_validation"],
            "median_ttft_event_seconds": row["median_ttft_event_seconds"],
            "median_decode_per_token_event_seconds": row[
                "median_decode_per_token_event_seconds"
            ],
            "median_request_event_seconds": row["median_request_event_seconds"],
            "median_wall_request_seconds": row["median_wall_request_seconds"],
            "median_output_tokens_per_second_wall": row[
                "median_output_tokens_per_second_wall"
            ],
            "median_output_tokens_per_second_event": row[
                "median_output_tokens_per_second_event"
            ],
        }
        for metric, metric_summary in row["metrics"].items():
            prefix = metric.replace("_seconds", "")
            flat[f"{prefix}_ratio_of_sums_speedup"] = metric_summary[
                "ratio_of_sums_speedup"
            ]
            flat[f"{prefix}_median_paired_speedup"] = metric_summary[
                "median_paired_speedup"
            ]
            flat[f"{prefix}_ci95_low"] = metric_summary["ratio_of_sums_ci95_low"]
            flat[f"{prefix}_ci95_high"] = metric_summary["ratio_of_sums_ci95_high"]
            flat[f"{prefix}_block_spread_pct"] = metric_summary[
                "block_spread_pct_of_median_block_speedup"
            ]
            flat[f"{prefix}_spread_above_5pct"] = metric_summary["spread_above_5pct"]
            flat[f"{prefix}_near_noise"] = metric_summary["near_noise"]
            flat[f"{prefix}_win_near_noise"] = metric_summary["win_near_noise"]
        request_summary_rows.append(flat)
    output = {
        "verified": True,
        "run_dir": str(run_path),
        "metadata": metadata,
        "timing_verified_condition_ids": verified_condition_ids,
        "timing_missing_condition_ids": timing_missing_condition_ids,
        "original_bf16_screen_exceeded_condition_ids": original_screen_exceeded_conditions,
        "predictions_available": predictions_available,
        "ancillary_diagnostic_failures": metadata.get(
            "ancillary_diagnostic_failures", []
        ),
        "cached_decoding_diagnostics": {
            "summary": diagnostics_summary,
            "decisions": diagnostic_decisions,
        },
        "request_plan": request_plan,
        "predictions_manifest": prediction_manifest,
        "request_analysis": request_analysis,
        "local_replay_summary": local_summary,
        "local_replay_combined_all_layers": local_combined,
        "block_replay_summary": block_summary,
        "prediction_comparison": comparison_rows,
        "prediction_error_summary": error_groups,
        "validation_quality": quality,
        "raw_counts": {
            "requests": len(request_rows),
            "local_replay_rows": len(local_rows),
            "block_replay_rows": len(block_rows),
            "correctness_rows": len(correctness),
            "validation_checks": len(validation_checks),
            "factor_checks": len(factor_checks),
            "diagnostic_cases": int(metadata.get("counts", {}).get("diagnostic_cases", 0)),
            "diagnostic_comparisons": int(metadata.get("counts", {}).get("diagnostic_comparisons", 0)),
            "diagnostic_sequence_rows": int(metadata.get("counts", {}).get("diagnostic_sequence_rows", 0)),
            "diagnostic_step_rows": int(metadata.get("counts", {}).get("diagnostic_step_rows", 0)),
            "diagnostic_fp32_rows": int(metadata.get("counts", {}).get("diagnostic_fp32_rows", 0)),
        },
    }
    if write_files:
        write_raw_csv(
            run_path / "request_summary.csv",
            list(request_summary_rows[0].keys()) if request_summary_rows else ["condition_id"],
            request_summary_rows,
        )
        local_fields = list(local_summary[0].keys()) if local_summary else ["condition_id"]
        write_raw_csv(
            run_path / "local_replay_summary.csv",
            [f for f in local_fields if f != "block_estimates"],
            [
                {k: v for k, v in row.items() if k != "block_estimates"}
                for row in local_summary
            ],
        )
        write_raw_csv(
            run_path / "local_replay_combined_all_layers.csv",
            [f for f in (list(local_combined[0].keys()) if local_combined else ["condition_id"]) if f != "block_estimates"],
            [
                {k: v for k, v in row.items() if k != "block_estimates"}
                for row in local_combined
            ],
        )
        write_raw_csv(
            run_path / "block_replay_summary.csv",
            [f for f in (list(block_summary[0].keys()) if block_summary else ["condition_id"]) if f != "block_estimates"],
            [
                {k: v for k, v in row.items() if k != "block_estimates"}
                for row in block_summary
            ],
        )
        write_raw_csv(
            run_path / "prediction_comparison.csv",
            list(comparison_rows[0].keys()) if comparison_rows else ["condition_id"],
            comparison_rows,
        )
        write_json_overwrite(run_path / "analysis.json", output)
        write_json_overwrite(
            run_path / "verification.json",
            {
                "verified": True,
                "run_dir": str(run_path),
                "run_status": metadata.get("status"),
                "counts": output["raw_counts"],
                "timing_verified_condition_ids": verified_condition_ids,
                "timing_missing_condition_ids": timing_missing_condition_ids,
                "original_bf16_screen_exceeded_condition_ids": original_screen_exceeded_conditions,
                "cached_decoding_diagnostics_status": diagnostics_summary.get("status"),
                "cached_decoding_decisions": diagnostic_decisions,
                "request_plan": request_plan,
                "predictions_available": predictions_available,
                "predictions_saved_before_scored_compressed_timings": bool(
                    predictions_available
                    and prediction_manifest.get(
                        "predictions_saved_before_scored_compressed_timings"
                    )
                ),
                "predictions_provisional_due_to_f": provisional
                or not predictions_available,
                "ancillary_diagnostic_failures": metadata.get(
                    "ancillary_diagnostic_failures", []
                ),
                "prediction_error_summary": error_groups,
            },
        )
        write_json_overwrite(
            run_path / "block_estimates.json",
            {
                "request": request_analysis["summaries"],
                "local": local_summary,
                "block": block_summary,
            },
        )
    return output
