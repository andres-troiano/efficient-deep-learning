"""Pythia-1B full-model validation of low-rank MLP expansion projections (M2.4).

Seven variants (dense BF16 causal LM; truncated and activation-aware SVD at
uniform ranks 1024/1280/1536 across all 16 expansion projections) are scored
on the 52 validation articles not touched by M2.2/M2.3. Factors are calibrated
on the exact M2.3 train sample with train-only uncentered moments. Only compact
per-article sums/counts, KL summaries, numerical checks and metadata are saved;
no corpus text, activations, weights or full-corpus logits are returned.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import pythia_layers as pl
from . import pythia_projection as pp
from .benchmark_results import create_run_directory, write_json

PINNED_MODEL_REVISION = pl.PINNED_MODEL_REVISION
PINNED_DATASET_REVISION = pl.PINNED_DATASET_REVISION
DEFAULT_LAYER_INDICES = tuple(range(16))
DEFAULT_METHODS = ("truncated_svd", "activation_aware_svd")
DEFAULT_RANKS = (1024, 1280, 1536)
DEFAULT_TRAIN_ROWS = pp.DEFAULT_TRAIN_ROWS
DEFAULT_TRAIN_WINDOW_TOKENS = pp.DEFAULT_WINDOW_TOKENS
DEFAULT_SEED = pp.DEFAULT_SEED
DEFAULT_TRAIN_BATCH_WINDOWS = pp.DEFAULT_BATCH_WINDOWS
DEFAULT_EVAL_WINDOW_TOKENS = 1024
DEFAULT_EVAL_STRIDE_TOKENS = 512
DEFAULT_EVAL_BATCH_WINDOWS = 4
DEFAULT_HEAD_POSITION_CHUNK = 256
DEFAULT_KL_MAX_POSITIONS = 1024
DEFAULT_MODEL_CHECK_TOKENS = 64
DEFAULT_EXPECTED_VALIDATION_ARTICLES = 60
DEFAULT_EXPECTED_EXCLUSIONS = 0
DEFAULT_ALPHA = pp.DEFAULT_ALPHA
DEFAULT_CPU_THREADS = pp.DEFAULT_CPU_THREADS
DEFAULT_LOAD_DTYPE = pp.DEFAULT_LOAD_DTYPE
DEFAULT_DEVICE = "cuda"
RELATIVE_PPL_TOLERANCE = 0.05
BOOTSTRAP_SEED = 2027
BOOTSTRAP_RESAMPLES = 5000
DENSE_VARIANT = "dense"
METHOD_LABELS = {
    "truncated_svd": "Truncated SVD",
    "activation_aware_svd": "Activation-aware SVD",
    "dense": "Dense BF16",
}
LIKELY_HEAD_NAMES = ("embed_out", "lm_head", "output")
CHUNKED_HEAD_REL_FROB_TOL = 2e-2
CHUNKED_HEAD_SHIFTED_MEAN_NLL_TOL = 1e-3
CHUNKED_HEAD_SHIFTED_MAX_NLL_TOL = 5e-3
DENSE_SELF_KL_TOL = 1e-6
RESTORED_LOGITS_REL_TOL = 1e-3
RESTORED_LOGITS_MAX_ABS_TOL = 1e-2
M23_METADATA_RELATIVE_PATH = (
    Path("artifacts")
    / "modal_pythia_layer_runs"
    / "20270101T151610Z_modal_a10_pythia_layers_900b80d7"
    / "metadata.json"
)


class PythiaFullModelError(RuntimeError):
    """Explicit failure for M2.4 configuration, scoring or numerical checks."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class FullModelConfig:
    model_id: str = pp.MODEL_ID
    tokenizer_id: str = pp.TOKENIZER_ID
    dataset_id: str = pp.DATASET_ID
    dataset_config_name: str = pp.DATASET_CONFIG_NAME
    model_revision: str | None = PINNED_MODEL_REVISION
    tokenizer_revision: str | None = PINNED_MODEL_REVISION
    dataset_revision: str | None = PINNED_DATASET_REVISION
    layer_indices: tuple[int, ...] = DEFAULT_LAYER_INDICES
    expected_in_features: int = pp.DEFAULT_IN_FEATURES
    expected_out_features: int = pp.DEFAULT_OUT_FEATURES
    train_rows: int = DEFAULT_TRAIN_ROWS
    train_window_tokens: int = DEFAULT_TRAIN_WINDOW_TOKENS
    seed: int = DEFAULT_SEED
    alpha: float = DEFAULT_ALPHA
    methods: tuple[str, ...] = DEFAULT_METHODS
    ranks: tuple[int, ...] = DEFAULT_RANKS
    expected_validation_articles: int = DEFAULT_EXPECTED_VALIDATION_ARTICLES
    expected_exclusions: int = DEFAULT_EXPECTED_EXCLUSIONS
    excluded_validation_article_ids: tuple[str, ...] = ()
    eval_window_tokens: int = DEFAULT_EVAL_WINDOW_TOKENS
    eval_stride_tokens: int = DEFAULT_EVAL_STRIDE_TOKENS
    eval_batch_windows: int = DEFAULT_EVAL_BATCH_WINDOWS
    head_position_chunk: int = DEFAULT_HEAD_POSITION_CHUNK
    kl_max_positions: int = DEFAULT_KL_MAX_POSITIONS
    model_check_tokens: int = DEFAULT_MODEL_CHECK_TOKENS
    train_batch_windows: int = DEFAULT_TRAIN_BATCH_WINDOWS
    cpu_threads: int = DEFAULT_CPU_THREADS
    load_dtype: str = DEFAULT_LOAD_DTYPE
    device: str = DEFAULT_DEVICE

    def __post_init__(self) -> None:
        for name in (
            "expected_in_features",
            "expected_out_features",
            "train_rows",
            "train_window_tokens",
            "seed",
            "expected_validation_articles",
            "expected_exclusions",
            "eval_window_tokens",
            "eval_stride_tokens",
            "eval_batch_windows",
            "head_position_chunk",
            "kl_max_positions",
            "model_check_tokens",
            "train_batch_windows",
            "cpu_threads",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
            if name == "seed":
                continue
            if name == "expected_exclusions":
                if value < 0:
                    raise ValueError("expected_exclusions must be nonnegative")
                continue
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if not self.layer_indices:
            raise ValueError("layer_indices must be non-empty")
        seen: set[int] = set()
        for index in self.layer_indices:
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError("layer index must be a nonnegative integer")
            if index in seen:
                raise ValueError(f"duplicate layer index {index}")
            seen.add(index)
        object.__setattr__(self, "layer_indices", tuple(self.layer_indices))
        if not self.methods:
            raise ValueError("methods must be non-empty")
        normalized_methods: list[str] = []
        for method in self.methods:
            if method not in ("truncated_svd", "activation_aware_svd"):
                raise ValueError(f"unsupported method {method!r}")
            if method in normalized_methods:
                raise ValueError(f"duplicate method {method!r}")
            normalized_methods.append(method)
        object.__setattr__(self, "methods", tuple(normalized_methods))
        if not self.ranks:
            raise ValueError("ranks must be non-empty")
        normalized_ranks: list[int] = []
        max_rank = min(self.expected_in_features, self.expected_out_features)
        for rank in self.ranks:
            if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
                raise ValueError("ranks must be positive integers")
            if rank > max_rank:
                raise ValueError(f"rank {rank} exceeds min(K,N)={max_rank}")
            if rank in normalized_ranks:
                raise ValueError(f"duplicate rank {rank}")
            normalized_ranks.append(rank)
        object.__setattr__(self, "ranks", tuple(self.ranks))
        object.__setattr__(self, "ranks", tuple(normalized_ranks))
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
            raise ValueError("alpha must be a finite nonnegative number")
        if not math.isfinite(float(self.alpha)) or float(self.alpha) < 0.0:
            raise ValueError("alpha must be a finite nonnegative number")
        if self.eval_stride_tokens > self.eval_window_tokens:
            raise ValueError("eval_stride_tokens must not exceed eval_window_tokens")
        if self.cpu_threads < 1 or self.cpu_threads > 2:
            raise ValueError("cpu_threads must be 1 or 2 to bound local CPU work")
        if self.load_dtype != "bfloat16":
            raise ValueError("load_dtype must be 'bfloat16'")
        if not (
            self.model_id
            and self.tokenizer_id
            and self.dataset_id
            and self.dataset_config_name
        ):
            raise ValueError("model/tokenizer/dataset identifiers must be non-empty")
        exclusions = tuple(str(value) for value in self.excluded_validation_article_ids)
        if len(set(exclusions)) != len(exclusions):
            raise ValueError("excluded_validation_article_ids must be unique")
        if len(exclusions) != self.expected_exclusions:
            raise ValueError(
                f"expected {self.expected_exclusions} exclusions, got {len(exclusions)}"
            )
        object.__setattr__(self, "excluded_validation_article_ids", exclusions)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in (
            "layer_indices",
            "methods",
            "ranks",
            "excluded_validation_article_ids",
        ):
            payload[key] = list(payload[key])
        return payload


def full_model_config(**overrides: Any) -> FullModelConfig:
    defaults: dict[str, Any] = {}
    defaults.update(overrides)
    return FullModelConfig(**defaults)


def variant_name(method: str, rank: int | None) -> str:
    if method == "dense" or rank is None:
        return DENSE_VARIANT
    return f"{method}_r{int(rank)}"


def variant_specs(config: FullModelConfig) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {"name": DENSE_VARIANT, "method": "dense", "rank": None}
    ]
    for rank in config.ranks:
        for method in config.methods:
            specs.append(
                {
                    "name": variant_name(method, rank),
                    "method": method,
                    "rank": int(rank),
                }
            )
    return specs


def projection_config_for_data(config: FullModelConfig) -> pp.PythiaProjectionConfig:
    """Build the M2.2/M2.3 projection config for data loading and train sampling."""
    return pp.PythiaProjectionConfig(
        model_id=config.model_id,
        tokenizer_id=config.tokenizer_id,
        dataset_id=config.dataset_id,
        dataset_config_name=config.dataset_config_name,
        model_revision=config.model_revision,
        tokenizer_revision=config.tokenizer_revision,
        dataset_revision=config.dataset_revision,
        block_index=int(config.layer_indices[0]),
        layer_indices=tuple(config.layer_indices),
        expected_in_features=config.expected_in_features,
        expected_out_features=config.expected_out_features,
        train_rows=config.train_rows,
        validation_rows=pp.DEFAULT_VALIDATION_ROWS,
        window_tokens=config.train_window_tokens,
        seed=config.seed,
        ranks=tuple(config.ranks),
        bf16_ranks=(config.ranks[0],),
        alpha=config.alpha,
        batch_windows=config.train_batch_windows,
        capture_slice_rows=pp.DEFAULT_CAPTURE_SLICE_ROWS,
        cpu_threads=config.cpu_threads,
        cpu_svd_time_bound_seconds=pp.DEFAULT_CPU_SVD_TIME_BOUND_SECONDS,
        load_dtype=config.load_dtype,
        device=config.device,
    )


def load_validation_exclusions_from_m23_metadata(
    metadata_path: Path | str = M23_METADATA_RELATIVE_PATH,
) -> tuple[str, ...]:
    """Read the eight validation article IDs touched by the successful M2.2/M2.3 run."""
    path = Path(metadata_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    selection = payload.get("data", {}).get("validation_selection", {})
    article_ids = selection.get("sampled_article_ids")
    if not isinstance(article_ids, list):
        raise PythiaFullModelError(
            f"M2.3 metadata {path} has no validation_selection.sampled_article_ids list"
        )
    normalized = tuple(str(value) for value in article_ids)
    if len(normalized) != 8 or len(set(normalized)) != 8:
        raise PythiaFullModelError(
            f"expected exactly 8 unique validation article IDs in M2.3 metadata, got {len(normalized)}"
        )
    return normalized


# ---------------------------------------------------------------------------
# Pure workspace, dry-run and data planning
# ---------------------------------------------------------------------------


def estimate_full_model_workspace(config: FullModelConfig) -> dict[str, Any]:
    k, n = config.expected_in_features, config.expected_out_features
    n_layers = len(config.layer_indices)
    model_params_estimate = 1_011_781_632  # Pythia-1B nominal; exact count measured at runtime
    model_bf16_bytes_estimate = model_params_estimate * 2
    moments_bytes = n_layers * k * k * 4
    factor_bytes_by_rank = {
        str(rank): n_layers * 2 * rank * (k + n) * len(config.methods)
        for rank in config.ranks
    }
    factor_bytes_total = sum(factor_bytes_by_rank.values())
    dense_reference_bytes = config.kl_max_positions * 50_304 * 4
    per_layer_workspace = {
        "weight_bf16_reference_bytes": k * n * 2,
        "weight_fp32_bytes": k * n * 4,
        "metric_factor_R_bytes": k * k * 4,
        "transformed_RW_bytes": k * n * 4,
        "economy_U_bytes": k * min(k, n) * 4,
        "economy_Vh_bytes": min(k, n) * n * 4,
        "reconstructed_residual_fp32_bytes": k * n * 4,
    }
    return {
        "components": {
            "model_bf16_estimate_bytes": model_bf16_bytes_estimate,
            "model_bf16_estimate_note": "nominal Pythia-1B ~1.01B params (including LM head); exact count measured at runtime",
            "shared_train_moments_fp32_bytes": moments_bytes,
            "bf16_factor_cache_bytes_by_rank_all_methods": factor_bytes_by_rank,
            "bf16_factor_cache_total_bytes": factor_bytes_total,
            "dense_reference_kl_subset_fp32_bytes": dense_reference_bytes,
            "per_layer_factor_workspace_bytes": per_layer_workspace,
        },
        "shared_train_moments_mib": moments_bytes / 1024**2,
        "bf16_factor_cache_total_mib": factor_bytes_total / 1024**2,
        "dense_reference_kl_subset_mib": dense_reference_bytes / 1024**2,
        "dense_expansion_matrix_bytes_all16": n_layers * k * n * 2,
        "dense_expansion_matrix_mib_all16": n_layers * k * n * 2 / 1024**2,
        "factor_bytes_per_projection_mib": {
            str(rank): 2 * rank * (k + n) / 1024**2 for rank in config.ranks
        },
        "factor_bytes_all16_mib": {
            str(rank): n_layers * 2 * rank * (k + n) / 1024**2 for rank in config.ranks
        },
        "parameter_bytes_estimate_note": "model weight bytes measured at runtime; cached factors kept on GPU for all six compressed variants",
        "notes": [
            "Shared train moments hold 16 FP32 KxK matrices (~256 MiB) transiently; per-layer SVD/residual workspaces released after each layer.",
            "Compact BF16 factors for all six variants are cached in memory (~2,400 MiB for default ranks/methods) and counted in measured peak memory; not written to disk or returned.",
            "Dense reference log-probabilities for the fixed KL subset (up to 1024 positions x 50304 vocabulary, FP32) are held transiently in memory only, never saved or returned.",
            "A10 24 GiB nominal capacity; peak CUDA allocation measured at runtime including model, cached variants, dense reference and scoring chunks.",
        ],
    }


def build_full_model_dry_run_plan(
    config: FullModelConfig | None = None,
    *,
    m23_metadata_path: Path | str | None = None,
) -> dict[str, Any]:
    config = config or full_model_config()
    if m23_metadata_path is not None and not config.excluded_validation_article_ids:
        exclusions = load_validation_exclusions_from_m23_metadata(m23_metadata_path)
        payload = config.as_dict()
        payload["excluded_validation_article_ids"] = exclusions
        payload["expected_exclusions"] = len(exclusions)
        config = full_model_config(**payload)
    workspace = estimate_full_model_workspace(config)
    specs = variant_specs(config)
    return {
        "plan_kind": "pythia_full_model_offline_dry_run",
        "network_access_performed": False,
        "modal_contacted": False,
        "config": config.as_dict(),
        "pinned_revisions": {
            "model": config.model_revision,
            "tokenizer": config.tokenizer_revision,
            "dataset": config.dataset_revision,
        },
        "variants": specs,
        "variant_count": len(specs),
        "comparison_structure": {
            "primary_h3_equal_ranks": [1024, 1536],
            "exploratory": [1280],
            "cross_rank": ["activation_aware_svd_r1280", "truncated_svd_r1536"],
            "dense_variant": DENSE_VARIANT,
            "bootstrap": {
                "unit": "whole article paired across all seven variants",
                "resamples": BOOTSTRAP_RESAMPLES,
                "seed": BOOTSTRAP_SEED,
                "interval": "95% percentile",
            },
        },
        "validation_policy": {
            "excluded_article_count": config.expected_exclusions,
            "excluded_article_ids": list(config.excluded_validation_article_ids),
            "expected_validation_articles": config.expected_validation_articles,
            "remaining_articles": config.expected_validation_articles - config.expected_exclusions,
            "window_tokens": config.eval_window_tokens,
            "stride_tokens": config.eval_stride_tokens,
            "teacher_forcing": "whole article separately; no cross-article context; first window targets 1..end-1; later windows only unseen targets from previous exclusive end through new end-1; stop at article end; padding masked by position",
            "kl_subset": f"first up to {config.kl_max_positions} eligible scored positions in deterministic article/token order, selected before scoring",
            "tolerance_relative_perplexity": RELATIVE_PPL_TOLERANCE,
        },
        "workspace": workspace,
        "estimated_work": {
            "model_parameter_estimate": 1_011_781_632,
            "train_positions": config.train_rows,
            "svd_count_expected": len(config.layer_indices) * 2,
            "validation_passes": len(specs),
            "validation_tokens_upper_bound_from_validation_pool": 251_245,
            "estimated_window_tokens_forwarded_per_variant_upper_bound": 2 * 251_245 + 52 * config.eval_window_tokens,
            "estimated_vocab_logits_rows_total_upper_bound": len(specs) * (251_245 - 52),
            "notes": [
                "Estimated setup includes model/tokenizer/dataset load and train-only shared 16-layer moment capture.",
                "Factor construction: 32 economy SVDs on A10 (one W and one R W per layer).",
                "Seven validation passes include vocabulary head/log-softmax costs; chunked over positions to bound memory.",
                "No inference timing/speed benchmark is run.",
            ],
        },
        "timing_estimate_seconds_range": [180, 600],
        "proposed_remote_bounds": {
            "gpu": "A10",
            "max_containers": 1,
            "timeout_seconds": 900,
            "retries": 0,
            "estimated_direct_cost_usd_range": [0.05, 0.17],
            "worst_case_900s_direct_estimate_usd": 0.303,
            "cost_note": "Direct estimate using checked rates: A10 $0.99/h + 2 CPU cores $0.0473/core/h + 16 GiB $0.008/GiB/h; not a billing cap.",
        },
        "exact_remote_command_after_authorization": "uv run --extra pilot modal run experiments/modal_a10_pythia_full_model.py",
    }


def write_full_model_dry_run(
    output_root: Path | str,
    config: FullModelConfig | None = None,
    *,
    m23_metadata_path: Path | str | None = None,
) -> tuple[Path, dict[str, Any]]:
    plan = build_full_model_dry_run_plan(config, m23_metadata_path=m23_metadata_path)
    run_dir = create_run_directory(Path(output_root), "pythia_full_model_dry_run")
    payload = {"run_id": run_dir.name, **plan}
    write_json(run_dir / "dry_run.json", payload)
    return run_dir, payload


@dataclass(frozen=True)
class ValidationArticle:
    article_index: int
    article_id: str
    tokens: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.tokens)


def select_validation_articles(
    validation_rows: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    excluded_article_ids: Sequence[str],
    expected_validation_articles: int = DEFAULT_EXPECTED_VALIDATION_ARTICLES,
    expected_exclusions: int = DEFAULT_EXPECTED_EXCLUSIONS,
) -> dict[str, Any]:
    """Parse/tokenize all validation articles and exclude only the fixed ID list."""
    articles = list(pp.iter_wikitext_articles(validation_rows))
    tokenized: list[ValidationArticle] = []
    empty_articles = 0
    for article in articles:
        encoded = tokenizer.encode(article.text, add_special_tokens=False)
        if not encoded:
            empty_articles += 1
            continue
        tokenized.append(
            ValidationArticle(
                article_index=len(tokenized),
                article_id=article.article_id,
                tokens=tuple(int(token) for token in encoded),
            )
        )
    if len(articles) != expected_validation_articles:
        raise PythiaFullModelError(
            f"validation article count {len(articles)} != expected {expected_validation_articles}"
        )
    if empty_articles != 0 or len(tokenized) != expected_validation_articles:
        raise PythiaFullModelError(
            f"validation tokenization mismatch: tokenized={len(tokenized)} empty={empty_articles}"
        )
    exclusions = tuple(str(value) for value in excluded_article_ids)
    if len(exclusions) != expected_exclusions:
        raise PythiaFullModelError(
            f"expected {expected_exclusions} exclusions, got {len(exclusions)}"
        )
    if len(set(exclusions)) != len(exclusions):
        raise PythiaFullModelError("excluded article IDs are not unique")
    all_ids = [article.article_id for article in tokenized]
    if len(set(all_ids)) != len(all_ids):
        raise PythiaFullModelError("validation article IDs are not unique")
    exclusion_set = set(exclusions)
    missing = sorted(exclusion_set - set(all_ids))
    if missing:
        raise PythiaFullModelError(f"excluded validation article IDs not found: {missing}")
    remaining = [article for article in tokenized if article.article_id not in exclusion_set]
    remaining_ids = [article.article_id for article in remaining]
    expected_remaining = expected_validation_articles - expected_exclusions
    if len(remaining) != expected_remaining:
        raise PythiaFullModelError(
            f"remaining article count {len(remaining)} != expected {expected_remaining}"
        )
    overlap = sorted(set(remaining_ids) & exclusion_set)
    if overlap:
        raise PythiaFullModelError(f"excluded IDs overlap remaining articles: {overlap}")
    excluded_articles = [article for article in tokenized if article.article_id in exclusion_set]
    remaining_token_count = sum(article.length for article in remaining)
    excluded_token_count = sum(article.length for article in excluded_articles)
    total_targets = sum(max(article.length - 1, 0) for article in remaining)
    lengths = [article.length for article in remaining]
    metadata = {
        "validation_pool_counts": {
            "articles": len(articles),
            "tokenized_articles": len(tokenized),
            "empty_tokenized_articles": empty_articles,
            "token_count": sum(article.length for article in tokenized),
        },
        "expected_validation_articles": int(expected_validation_articles),
        "excluded_validation_article_ids": list(exclusions),
        "excluded_count": len(exclusions),
        "excluded_unique_count": len(set(exclusions)),
        "excluded_articles_found": len(excluded_articles),
        "excluded_token_count": excluded_token_count,
        "remaining_article_count": len(remaining),
        "remaining_token_count": remaining_token_count,
        "remaining_article_ids": remaining_ids,
        "zero_overlap": len(overlap) == 0,
        "remaining_length_min": min(lengths) if lengths else 0,
        "remaining_length_max": max(lengths) if lengths else 0,
        "remaining_length_mean": (sum(lengths) / len(lengths)) if lengths else 0.0,
        "total_eligible_targets": int(total_targets),
        "no_model_output_filtering": True,
        "splits_note": "only validation split rows were passed here; excluded articles include all their passages",
    }
    return {"articles": remaining, "metadata": metadata}


def prepare_train_calibration_windows(
    train_rows: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    config: FullModelConfig,
) -> dict[str, Any]:
    """Reproduce M2.2/M2.3 train sample (seed/window/sampling order) exactly."""
    train_pool, train_counts = pp.tokenize_and_window_split(
        train_rows, tokenizer, window_tokens=config.train_window_tokens
    )
    train_windows = pp.sample_windows(
        train_pool,
        target_rows=config.train_rows,
        seed=config.seed,
        role="train",
    )
    train_selection = pp.validate_window_selection(
        train_windows, target_rows=config.train_rows
    )
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is None:
        raise PythiaFullModelError("tokenizer has neither pad_token_id nor eos_token_id")
    return {
        "train_windows": train_windows,
        "train_pool_counts": train_counts,
        "train_selection": train_selection,
        "pad_token_id": int(pad_token_id),
        "pad_token_source": "pad_token_id"
        if getattr(tokenizer, "pad_token_id", None) is not None
        else "eos_token_id",
    }


@dataclass(frozen=True)
class ScoringWindow:
    article_index: int
    article_id: str
    article_start: int
    article_end: int
    token_ids: tuple[int, ...]
    logit_local_positions: tuple[int, ...]
    target_token_ids: tuple[int, ...]
    target_positions: tuple[int, ...]
    scored_indices: tuple[int, ...]


@dataclass(frozen=True)
class ArticlePlanSummary:
    article_index: int
    article_id: str
    token_count: int
    eligible_target_count: int


@dataclass(frozen=True)
class ScoringPlan:
    windows: tuple[ScoringWindow, ...]
    articles: tuple[ArticlePlanSummary, ...]
    total_targets: int
    kl_max_positions: int
    window_tokens: int
    stride_tokens: int

    def kl_positions(self) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        limit = min(self.kl_max_positions, self.total_targets)
        for window in self.windows:
            for local_logit, target_pos, target_id, scored_index in zip(
                window.logit_local_positions,
                window.target_positions,
                window.target_token_ids,
                window.scored_indices,
            ):
                if scored_index >= limit:
                    return selected
                selected.append(
                    {
                        "scored_index": int(scored_index),
                        "article_index": int(window.article_index),
                        "article_id": window.article_id,
                        "token_position": int(target_pos),
                        "logit_local_position": int(local_logit),
                        "target_token_id": int(target_id),
                    }
                )
        if len(selected) != limit:
            raise PythiaFullModelError("KL position selection did not reach expected limit")
        return selected


def build_scoring_plan(
    articles: Sequence[ValidationArticle],
    *,
    window_tokens: int = DEFAULT_EVAL_WINDOW_TOKENS,
    stride_tokens: int = DEFAULT_EVAL_STRIDE_TOKENS,
    kl_max_positions: int = DEFAULT_KL_MAX_POSITIONS,
) -> ScoringPlan:
    """Build deterministic whole-article teacher-forcing windows and target coverage."""
    if window_tokens <= 0 or stride_tokens <= 0:
        raise PythiaFullModelError("window/stride tokens must be positive")
    if stride_tokens > window_tokens:
        raise PythiaFullModelError("stride_tokens must not exceed window_tokens")
    if kl_max_positions <= 0:
        raise PythiaFullModelError("kl_max_positions must be positive")
    windows: list[ScoringWindow] = []
    summaries: list[ArticlePlanSummary] = []
    cursor = 0
    for article_index, article in enumerate(articles):
        tokens = tuple(article.tokens)
        length = len(tokens)
        expected_count = max(length - 1, 0)
        covered_positions: list[int] = []
        if length >= 2:
            start = 0
            next_target = 1
            while True:
                end = min(start + window_tokens, length)
                target_positions: list[int] = []
                logit_positions: list[int] = []
                target_token_ids: list[int] = []
                scored_indices: list[int] = []
                for target_position in range(max(next_target, 1), end):
                    local_logit = target_position - 1 - start
                    if local_logit < 0 or local_logit > (end - start) - 2:
                        raise PythiaFullModelError(
                            f"invalid logit local position {local_logit} for article {article.article_id}"
                        )
                    target_positions.append(int(target_position))
                    logit_positions.append(int(local_logit))
                    target_token_ids.append(int(tokens[target_position]))
                    scored_indices.append(int(cursor))
                    cursor += 1
                if target_positions:
                    covered_positions.extend(target_positions)
                    windows.append(
                        ScoringWindow(
                            article_index=int(article_index),
                            article_id=article.article_id,
                            article_start=int(start),
                            article_end=int(end),
                            token_ids=tokens[start:end],
                            logit_local_positions=tuple(logit_positions),
                            target_token_ids=tuple(target_token_ids),
                            target_positions=tuple(target_positions),
                            scored_indices=tuple(scored_indices),
                        )
                    )
                next_target = end
                if end >= length:
                    break
                start += stride_tokens
                if start >= length:
                    raise PythiaFullModelError("window loop did not terminate at article end")
        if covered_positions != list(range(1, length)):
            raise PythiaFullModelError(
                f"article {article.article_id} target coverage mismatch: "
                f"{len(covered_positions)} != {expected_count}"
            )
        summaries.append(
            ArticlePlanSummary(
                article_index=int(article_index),
                article_id=article.article_id,
                token_count=length,
                eligible_target_count=expected_count,
            )
        )
    total_targets = sum(summary.eligible_target_count for summary in summaries)
    if cursor != total_targets:
        raise PythiaFullModelError("scored index count mismatch")
    plan = ScoringPlan(
        windows=tuple(windows),
        articles=tuple(summaries),
        total_targets=int(total_targets),
        kl_max_positions=int(kl_max_positions),
        window_tokens=int(window_tokens),
        stride_tokens=int(stride_tokens),
    )
    # Verify scored indices are contiguous 0..total_targets-1 in plan order.
    observed_indices = [
        index for window in plan.windows for index in window.scored_indices
    ]
    if observed_indices != list(range(total_targets)):
        raise PythiaFullModelError("scored indices are not contiguous")
    return plan


# ---------------------------------------------------------------------------
# Model/head loading and verification
# ---------------------------------------------------------------------------


def get_backbone(model: Any) -> tuple[Any, str]:
    for attr in ("gpt_neox", "transformer"):
        if hasattr(model, attr):
            module = getattr(model, attr)
            if module is not None:
                return module, attr
    if hasattr(model, "model"):
        module = getattr(model, "model")
        if module is not None:
            return module, "model"
    base = getattr(model, "base_model", None)
    if base is not None:
        return base, "base_model"
    raise PythiaFullModelError("could not locate causal LM backbone")


def get_lm_head(model: Any) -> tuple[Any, str]:
    head = None
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        candidate = getter()
        if candidate is not None:
            head = candidate
    if head is None:
        for attr in LIKELY_HEAD_NAMES:
            if hasattr(model, attr):
                candidate = getattr(model, attr)
                if candidate is not None:
                    head = candidate
                    break
    if head is None:
        raise PythiaFullModelError("could not locate pretrained vocabulary head")
    for name, module in model.named_modules():
        if module is head:
            return head, name
    return head, "get_output_embeddings()"


def _extract_hidden_states(output: Any) -> Any:
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)):
        if not output:
            raise PythiaFullModelError("empty backbone output")
        return output[0]
    if isinstance(output, Mapping) and "last_hidden_state" in output:
        return output["last_hidden_state"]
    raise PythiaFullModelError("could not extract last_hidden_state from backbone output")


def _extract_logits(output: Any) -> Any:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, Mapping) and "logits" in output:
        return output["logits"]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise PythiaFullModelError("could not extract logits from causal LM output")


def call_backbone(backbone: Any, input_ids: Any, attention_mask: Any) -> Any:
    output = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    return _extract_hidden_states(output)


def call_lm_forward(model: Any, input_ids: Any, attention_mask: Any) -> Any:
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    return _extract_logits(output)


def _try_loader(model_loader: Callable[..., Any], repo_id: str, revision: str, kwargs: dict[str, Any]) -> Any:
    return model_loader(repo_id, revision=revision, **kwargs)


def load_causal_lm(
    config: FullModelConfig,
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
            raise PythiaFullModelError("transformers is required for the full-model study") from exc
        model_loader = AutoModelForCausalLM.from_pretrained
    model_info = revisions["model"]
    attempts = (
        {"torch_dtype": torch.bfloat16, "output_loading_info": True},
        {"dtype": torch.bfloat16, "output_loading_info": True},
        {"torch_dtype": torch.bfloat16},
        {"dtype": torch.bfloat16},
    )
    model = None
    chosen_kwargs: dict[str, Any] = {}
    loading_info: dict[str, Any] | None = None
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            loaded = _try_loader(
                model_loader, model_info["repo_id"], model_info["resolved_revision"], kwargs
            )
            if (
                isinstance(loaded, tuple)
                and len(loaded) == 2
                and hasattr(loaded[0], "parameters")
                and isinstance(loaded[1], Mapping)
            ):
                model, loading_info_raw = loaded
                loading_info = dict(loading_info_raw)
            else:
                model = loaded
                loading_info = None
            chosen_kwargs = dict(kwargs)
            break
        except TypeError as exc:
            last_error = exc
            message = str(exc)
            if any(key in message for key in ("torch_dtype", "dtype", "output_loading_info")):
                continue
            raise
    if model is None:
        raise PythiaFullModelError(f"could not load causal LM: {last_error!r}")
    model.eval()
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    loaded_model_class = type(model).__name__
    if not hasattr(model, "config"):
        raise PythiaFullModelError("loaded causal LM has no config")
    head, head_attribute = get_lm_head(model)
    if not isinstance(head, torch.nn.Linear):
        raise PythiaFullModelError(
            f"vocabulary head is not torch.nn.Linear: {type(head).__name__}"
        )
    vocab_size = getattr(model.config, "vocab_size", None)
    hidden_size = getattr(model.config, "hidden_size", None)
    if vocab_size is None or hidden_size is None:
        raise PythiaFullModelError("model config lacks vocab_size/hidden_size")
    if int(head.in_features) != int(config.expected_in_features):
        raise PythiaFullModelError(
            f"head in_features {head.in_features} != {config.expected_in_features}"
        )
    if int(head.out_features) != int(vocab_size):
        raise PythiaFullModelError(
            f"head out_features {head.out_features} != config vocab_size {vocab_size}"
        )
    if tuple(head.weight.shape) != (int(vocab_size), int(hidden_size)):
        raise PythiaFullModelError(
            f"head weight shape {tuple(head.weight.shape)} != {(int(vocab_size), int(hidden_size))}"
        )
    if str(head.weight.dtype) != "torch.bfloat16":
        raise PythiaFullModelError(f"head weight dtype {head.weight.dtype} != BF16")
    if not bool(torch.isfinite(head.weight).all().item()):
        raise PythiaFullModelError("head weight contains non-finite values")
    head_norm = float(torch.linalg.vector_norm(head.weight.float()).item())
    if not (math.isfinite(head_norm) and head_norm > 0.0):
        raise PythiaFullModelError("head weight norm is zero/non-finite")
    missing_keys = [] if loading_info is None else list(loading_info.get("missing_keys", []))
    unexpected_keys = [] if loading_info is None else list(loading_info.get("unexpected_keys", []))
    head_key_candidates = [f"{head_attribute}.weight", "embed_out.weight", "lm_head.weight"]
    head_missing = [
        key for key in missing_keys if key in head_key_candidates or key.endswith("embed_out.weight") or key.endswith("lm_head.weight")
    ]
    if loading_info is not None and head_missing:
        raise PythiaFullModelError(
            f"pretrained vocabulary head appears missing after load: {head_missing}"
        )
    proj_config = projection_config_for_data(config)
    target_infos = pl.locate_layer_modules(model, proj_config)
    if [int(info["layer_index"]) for info in target_infos] != list(config.layer_indices):
        raise PythiaFullModelError("located layer indices do not match config.layer_indices")
    for info in target_infos:
        target = info["module"]
        if target.weight.dtype != torch.bfloat16 or target.bias is None or target.bias.dtype != torch.bfloat16:
            raise PythiaFullModelError(
                f"layer {info['layer_index']} dense expansion is not BF16 weighted/biased"
            )
        if bool(target.training):
            raise PythiaFullModelError(f"layer {info['layer_index']} dense module is not in eval mode")
        if pp.module_forward_pre_hook_count(target) != 0:
            raise PythiaFullModelError(f"layer {info['layer_index']} already has a pre-hook")
    total_params = int(sum(parameter.numel() for parameter in model.parameters()))
    total_param_bytes = int(
        sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    )
    param_dtypes: dict[str, int] = {}
    for parameter in model.parameters():
        key = str(parameter.dtype)
        param_dtypes[key] = param_dtypes.get(key, 0) + int(parameter.numel())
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
    software = {
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers_version,
        "datasets": datasets_version,
        "model_class": loaded_model_class,
        "model_loading_dtype": "torch.bfloat16",
        "model_loading_kwargs": {
            "torch_dtype" if "torch_dtype" in chosen_kwargs else "dtype": "torch.bfloat16",
            "output_loading_info": bool("output_loading_info" in chosen_kwargs),
        },
        "model_eval_mode": not bool(model.training),
        "parameters_require_grad": bool(
            any(parameter.requires_grad for parameter in model.parameters())
        ),
        "head_loaded_with_pretrained_vocabulary": True,
        "computes_vocabulary_logits": True,
    }
    model_info_payload = {
        "model_class": loaded_model_class,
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
            * (config.expected_in_features * config.expected_out_features + config.expected_out_features),
            "dense_expansion_matrix_bf16_bytes_excluding_bias": len(target_infos)
            * config.expected_in_features
            * config.expected_out_features
            * 2,
            "dense_expansion_bias_bf16_bytes": len(target_infos)
            * config.expected_out_features
            * 2,
        },
        "head_check": {
            "verified": True,
            "finite_logits_checked_on_fixed_slice": False,
            "note": "finite logits are checked on the fixed validation slice before variants",
        },
        "backbone_attribute": get_backbone(model)[1],
    }
    return model, target_infos, software, model_info_payload


# ---------------------------------------------------------------------------
# Factorized replacement module and replacement/restoration management
# ---------------------------------------------------------------------------


class FactoredLinear:
    """Two linear maps with no intermediate activation and bias only on the second."""

    # NOTE: created via make_factored_linear so torch is imported lazily.
    pass


def _factored_linear_class() -> Any:
    torch = pp._torch()

    class _FactoredLinear(torch.nn.Module):
        def __init__(
            self,
            weight_a: Any,
            weight_b: Any,
            bias: Any = None,
            *,
            layer_index: int,
            method: str,
            rank: int,
        ) -> None:
            super().__init__()
            if not torch.is_tensor(weight_a) or weight_a.ndim != 2:
                raise ValueError("weight_a must be a 2D tensor [r,K]")
            if not torch.is_tensor(weight_b) or weight_b.ndim != 2:
                raise ValueError("weight_b must be a 2D tensor [N,r]")
            if weight_a.dtype != weight_b.dtype:
                raise ValueError("weight_a and weight_b must have the same dtype")
            if int(weight_a.shape[0]) != int(weight_b.shape[1]):
                raise ValueError("factor rank dimensions do not match")
            if bias is not None:
                if not torch.is_tensor(bias):
                    raise ValueError("bias must be a tensor or None")
                if tuple(bias.shape) != (int(weight_b.shape[0]),):
                    raise ValueError("bias shape does not match output features")
                if bias.dtype != weight_a.dtype:
                    raise ValueError("bias dtype must match factor dtype")
            self.register_buffer("weight_a", weight_a, persistent=False)
            self.register_buffer("weight_b", weight_b, persistent=False)
            self.bias = bias
            self.layer_index = int(layer_index)
            self.method = str(method)
            self.rank = int(rank)
            self.in_features = int(weight_a.shape[1])
            self.out_features = int(weight_b.shape[0])
            self.forward_calls = 0

        def forward(self, inputs: Any) -> Any:
            self.forward_calls += 1
            hidden = torch.nn.functional.linear(inputs, self.weight_a)
            return torch.nn.functional.linear(hidden, self.weight_b, self.bias)

    return _FactoredLinear


def make_factored_linear(
    weight_a: Any,
    weight_b: Any,
    bias: Any = None,
    *,
    layer_index: int,
    method: str,
    rank: int,
) -> Any:
    return _factored_linear_class()(
        weight_a,
        weight_b,
        bias,
        layer_index=layer_index,
        method=method,
        rank=rank,
    )


def is_factored_linear(module: Any) -> bool:
    return type(module).__name__ == "_FactoredLinear"


def _target_parent_and_child(model: Any, info: Mapping[str, Any]) -> tuple[Any, str]:
    module_name = str(info["module_name"])
    if "." not in module_name:
        raise PythiaFullModelError(f"invalid module name {module_name!r}")
    parent_path, child = module_name.rsplit(".", 1)
    parent = model.get_submodule(parent_path)
    if getattr(parent, child) is not info["module"]:
        raise PythiaFullModelError(
            f"target module path {module_name!r} no longer points to original module"
        )
    return parent, child


def install_variant(
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    factors_by_layer: Sequence[tuple[Any, Any]],
    *,
    method: str,
    rank: int,
    require_bfloat16: bool = True,
) -> dict[str, Any]:
    torch = pp._torch()
    if len(factors_by_layer) != len(target_infos):
        raise PythiaFullModelError("factor layer count does not match target modules")
    if any(is_factored_linear(module) for module in model.modules()):
        raise PythiaFullModelError("model already contains a factored replacement before install")
    originals: list[tuple[Any, str, Any]] = []
    replacements: list[Any] = []
    for info, (weight_a, weight_b) in zip(target_infos, factors_by_layer):
        parent, child = _target_parent_and_child(model, info)
        original = info["module"]
        if require_bfloat16:
            if str(weight_a.dtype) != "torch.bfloat16" or str(weight_b.dtype) != "torch.bfloat16":
                raise PythiaFullModelError("production replacement factors must be BF16")
            if original.bias is None or str(original.bias.dtype) != "torch.bfloat16":
                raise PythiaFullModelError("original dense bias must be BF16")
        replacement = make_factored_linear(
            weight_a,
            weight_b,
            original.bias,
            layer_index=int(info["layer_index"]),
            method=method,
            rank=int(rank),
        )
        if replacement.bias is not original.bias:
            raise PythiaFullModelError("replacement did not preserve original bias object")
        setattr(parent, child, replacement)
        originals.append((parent, child, original))
        replacements.append(replacement)
    factored_modules = [module for module in model.modules() if is_factored_linear(module)]
    if len(factored_modules) != len(target_infos):
        raise PythiaFullModelError(
            f"expected {len(target_infos)} replacements, found {len(factored_modules)}"
        )
    replaced_names: list[str] = []
    for info in target_infos:
        parent_path, child = str(info["module_name"]).rsplit(".", 1)
        current = getattr(model.get_submodule(parent_path), child)
        if not is_factored_linear(current):
            raise PythiaFullModelError(f"target {info['module_name']} is not factored after install")
        replaced_names.append(str(info["module_name"]))
    if len(replaced_names) != len(target_infos):
        raise PythiaFullModelError("replacement name count mismatch")
    return {
        "originals": originals,
        "replacements": replacements,
        "replaced_count": len(replacements),
        "factored_module_count": len(factored_modules),
        "replaced_module_names": replaced_names,
        "all_replacements_bfloat16": all(
            module.weight_a.dtype == torch.bfloat16
            and module.weight_b.dtype == torch.bfloat16
            and module.bias is not None
            and module.bias.dtype == torch.bfloat16
            for module in replacements
        ),
        "intermediate_activation": "none (two torch.nn.functional.linear calls)",
        "bias_position": "second linear map only",
    }


def restore_variant(
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    originals: Sequence[tuple[Any, str, Any]],
) -> dict[str, Any]:
    if len(originals) != len(target_infos):
        raise PythiaFullModelError("restore originals count mismatch")
    restored_names: list[str] = []
    for info, (parent, child, original) in zip(target_infos, originals):
        setattr(parent, child, original)
        current = getattr(parent, child)
        if current is not info["module"] or current is not original:
            raise PythiaFullModelError(
                f"restored module {info['module_name']} is not the original module object"
            )
        restored_names.append(str(info["module_name"]))
    remaining = [module for module in model.modules() if is_factored_linear(module)]
    if remaining:
        raise PythiaFullModelError(f"{len(remaining)} factored replacements remain after restore")
    return {
        "restored_count": len(restored_names),
        "factored_module_count_after_restore": 0,
        "restored_module_names": restored_names,
        "all_originals_restored": True,
    }


def apply_head_chunked(hidden_states: Any, head: Any, chunk_positions: int) -> Any:
    """Apply the pretrained vocabulary head chunked over positions (custom path)."""
    torch = pp._torch()
    if hidden_states.ndim != 3:
        raise PythiaFullModelError("hidden_states must be [batch, positions, hidden]")
    batch, positions, hidden_size = (
        int(hidden_states.shape[0]),
        int(hidden_states.shape[1]),
        int(hidden_states.shape[2]),
    )
    if hidden_size != int(head.in_features):
        raise PythiaFullModelError("hidden size does not match head in_features")
    flat = hidden_states.reshape(batch * positions, hidden_size)
    chunks: list[Any] = []
    torch_mod = torch
    with torch_mod.inference_mode():
        for start in range(0, batch * positions, int(chunk_positions)):
            end = min(batch * positions, start + int(chunk_positions))
            logits_chunk = torch_mod.nn.functional.linear(flat[start:end], head.weight, head.bias)
            chunks.append(logits_chunk)
    return torch.cat(chunks, dim=0).reshape(batch, positions, int(head.out_features))


def evaluate_logits_relative(
    candidate: Any, reference: Any
) -> dict[str, Any]:
    torch = pp._torch()
    if tuple(candidate.shape) != tuple(reference.shape):
        raise PythiaFullModelError("logits shape mismatch")
    if not bool(torch.isfinite(candidate).all().item()):
        raise PythiaFullModelError("candidate logits contain non-finite values")
    if not bool(torch.isfinite(reference).all().item()):
        raise PythiaFullModelError("reference logits contain non-finite values")
    diff = candidate.float() - reference.float()
    max_abs = float(diff.abs().max().item())
    denom = max(float(torch.linalg.vector_norm(reference.float()).item()), 1e-12)
    rel = float(torch.linalg.vector_norm(diff).item()) / denom
    return {
        "max_abs_error": max_abs,
        "relative_frobenius_error": rel,
        "finite": True,
        "shape": list(candidate.shape),
    }


def verify_restored_dense_logits(
    model: Any,
    baseline_logits: Any,
    input_ids: Any,
    attention_mask: Any,
    *,
    relative_tolerance: float = RESTORED_LOGITS_REL_TOL,
    max_abs_tolerance: float = RESTORED_LOGITS_MAX_ABS_TOL,
) -> dict[str, Any]:
    with_ctx = pp._torch().inference_mode()
    with with_ctx:
        logits = call_lm_forward(model, input_ids, attention_mask)
    relative = evaluate_logits_relative(logits, baseline_logits)
    passed = bool(
        relative["relative_frobenius_error"] <= relative_tolerance
        and relative["max_abs_error"] <= max_abs_tolerance
    )
    result = {
        **relative,
        "relative_tolerance": relative_tolerance,
        "max_abs_tolerance": max_abs_tolerance,
        "passed": passed,
    }
    if not passed:
        raise PythiaFullModelError(
            "restored dense logits differ from baseline beyond tolerance: "
            f"rel={relative['relative_frobenius_error']}, max_abs={relative['max_abs_error']}"
        )
    return result


# ---------------------------------------------------------------------------
# Scoring implementation (whole-article teacher forcing, chunked head)
# ---------------------------------------------------------------------------


def build_fixed_slice(
    articles: Sequence[ValidationArticle],
    pad_token_id: int,
    *,
    max_tokens: int = DEFAULT_MODEL_CHECK_TOKENS,
    max_sequences: int = 2,
) -> dict[str, Any]:
    selected = [article for article in articles if article.length >= 2][:max_sequences]
    if not selected:
        raise PythiaFullModelError("no validation articles with at least two tokens for fixed slice")
    sequences = [list(article.tokens[: min(max_tokens, article.length)]) for article in selected]
    max_length = max(len(seq) for seq in sequences)
    input_ids = [[pad_token_id] * max_length for _ in sequences]
    attention_mask = [[0] * max_length for _ in sequences]
    for row, seq in enumerate(sequences):
        input_ids[row][: len(seq)] = seq
        attention_mask[row][: len(seq)] = [1] * len(seq)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "article_ids": [article.article_id for article in selected],
        "sequence_lengths": [len(seq) for seq in sequences],
        "max_length": max_length,
    }


def prepare_fixed_slice_tensors(
    fixed_slice: Mapping[str, Any], device: str
) -> tuple[Any, Any]:
    torch = pp._torch()
    input_ids = torch.tensor(fixed_slice["input_ids"], dtype=torch.long, device=device)
    attention_mask = torch.tensor(fixed_slice["attention_mask"], dtype=torch.long, device=device)
    return input_ids, attention_mask


def validate_fixed_slice_and_head(
    *,
    model: Any,
    backbone: Any,
    head: Any,
    fixed_slice: Mapping[str, Any],
    pad_token_id: int,
    device: str,
    head_chunk_positions: int,
) -> dict[str, Any]:
    """Validate finite head logits, chunked head path and dense shifted CE slice."""
    torch = pp._torch()
    input_ids, attention_mask = prepare_fixed_slice_tensors(fixed_slice, device)
    with torch.inference_mode():
        ordinary_logits = call_lm_forward(model, input_ids, attention_mask)
        hidden = call_backbone(backbone, input_ids, attention_mask)
    if ordinary_logits.ndim != 3 or int(ordinary_logits.shape[2]) != int(head.out_features):
        raise PythiaFullModelError("ordinary causal LM logits have unexpected shape")
    if not bool(torch.isfinite(ordinary_logits).all().item()):
        raise PythiaFullModelError("ordinary causal LM logits contain non-finite values")
    chunked_logits = apply_head_chunked(hidden, head, head_chunk_positions)
    logits_rel = evaluate_logits_relative(chunked_logits, ordinary_logits)
    logits_ok = bool(logits_rel["relative_frobenius_error"] <= CHUNKED_HEAD_REL_FROB_TOL)
    labels = input_ids[:, 1:]
    valid = attention_mask[:, 1:].bool() & attention_mask[:, :-1].bool()
    log_probs_ordinary = torch.log_softmax(ordinary_logits[:, :-1, :].float(), dim=-1)
    gathered = log_probs_ordinary.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    per_position_nll = -gathered
    explicit_ce = torch.nn.functional.cross_entropy(
        ordinary_logits[:, :-1, :].float().reshape(-1, int(head.out_features)),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(per_position_nll)
    explicit_ce_max_diff = float(
        (per_position_nll[valid] - explicit_ce[valid]).abs().max().item()
    )
    # Build scoring-plan article lists from the same fixed tokens (without padding).
    slice_articles: list[ValidationArticle] = []
    ordinary_per_article_sums: list[float] = []
    ordinary_counts: list[int] = []
    for row in range(int(input_ids.shape[0])):
        length = int(attention_mask[row].sum().item())
        tokens = tuple(int(value) for value in input_ids[row, :length].cpu().tolist())
        slice_articles.append(
            ValidationArticle(
                article_index=row,
                article_id=str(fixed_slice["article_ids"][row]),
                tokens=tokens,
            )
        )
        row_nll = per_position_nll[row, : length - 1]
        row_valid = valid[row, : length - 1]
        ordinary_per_article_sums.append(float(row_nll[row_valid].double().sum().item()))
        ordinary_counts.append(int(row_valid.sum().item()))
    max_len = max(article.length for article in slice_articles)
    slice_plan = build_scoring_plan(
        slice_articles,
        window_tokens=max_len,
        stride_tokens=max_len,
        kl_max_positions=1,
    )
    custom_slice = score_validation_variant(
        backbone=backbone,
        head=head,
        plan=slice_plan,
        pad_token_id=int(pad_token_id),
        device=device,
        batch_windows=len(slice_articles),
        head_chunk_positions=head_chunk_positions,
        variant_name="dense_slice_check",
        kl_position_count=0,
    )
    differences = []
    for observed, expected in zip(custom_slice["article_nll_sums"], ordinary_per_article_sums):
        differences.append(abs(float(observed) - float(expected)))
    total_tokens = sum(ordinary_counts)
    mean_abs_nll_diff = (
        sum(differences) / max(1, len(differences))
        if total_tokens > 0
        else 0.0
    )
    ordinary_mean_nll = sum(ordinary_per_article_sums) / max(1, total_tokens)
    custom_mean_nll = custom_slice["nll_sum_total"] / max(1, total_tokens)
    mean_abs_mean_diff = abs(ordinary_mean_nll - custom_mean_nll)
    max_abs_article_diff = max(differences) if differences else 0.0
    # Compare per-position sums/max via explicit custom chunked head path too.
    shifted_ok = bool(
        custom_slice["total_token_count"] == total_tokens
        and custom_slice["finite"]
        and explicit_ce_max_diff <= 1e-4
        and mean_abs_mean_diff <= CHUNKED_HEAD_SHIFTED_MEAN_NLL_TOL
        and max_abs_article_diff / max(1, max(ordinary_counts))
        <= CHUNKED_HEAD_SHIFTED_MAX_NLL_TOL
    )
    result = {
        "head_logits_finite": True,
        "head_logits_shape": list(ordinary_logits.shape),
        "head_logits_min": float(ordinary_logits.float().min().item()),
        "head_logits_max": float(ordinary_logits.float().max().item()),
        "chunked_head_vs_ordinary_relative_frobenius": logits_rel[
            "relative_frobenius_error"
        ],
        "chunked_head_vs_ordinary_max_abs": logits_rel["max_abs_error"],
        "chunked_head_relative_tolerance": CHUNKED_HEAD_REL_FROB_TOL,
        "chunked_head_matches_ordinary_lm_forward": logits_ok,
        "dense_slice_explicit_cross_entropy_max_abs_diff": explicit_ce_max_diff,
        "dense_slice_explicit_cross_entropy_tolerance": 1e-4,
        "dense_slice_shifted_ce_total_tokens": int(total_tokens),
        "dense_slice_ordinary_mean_nll": ordinary_mean_nll,
        "dense_slice_custom_mean_nll": custom_mean_nll,
        "dense_slice_mean_abs_diff": mean_abs_mean_diff,
        "dense_slice_max_per_article_abs_diff": max_abs_article_diff,
        "dense_slice_mean_tolerance": CHUNKED_HEAD_SHIFTED_MEAN_NLL_TOL,
        "dense_slice_max_per_token_tolerance": CHUNKED_HEAD_SHIFTED_MAX_NLL_TOL,
        "dense_slice_matches_model_shifted_loss": shifted_ok,
        "fixed_slice_sequence_lengths": list(fixed_slice["sequence_lengths"]),
        "fixed_slice_article_ids": list(fixed_slice["article_ids"]),
        "ordinary_logits_reference": ordinary_logits.detach(),
    }
    if not logits_ok:
        raise PythiaFullModelError(
            "chunked head path differs from ordinary causal LM forward beyond tolerance: "
            f"rel={logits_rel['relative_frobenius_error']}"
        )
    if not shifted_ok:
        raise PythiaFullModelError(
            "custom dense slice scoring differs from model shifted cross-entropy beyond tolerance: "
            f"mean_diff={mean_abs_mean_diff}, max_article_diff={max_abs_article_diff}"
        )
    return result


def score_validation_variant(
    *,
    backbone: Any,
    head: Any,
    plan: ScoringPlan,
    pad_token_id: int,
    device: str,
    batch_windows: int = DEFAULT_EVAL_BATCH_WINDOWS,
    head_chunk_positions: int = DEFAULT_HEAD_POSITION_CHUNK,
    variant_name: str = DENSE_VARIANT,
    dense_reference: Any | None = None,
    collect_dense_reference: bool = False,
    kl_position_count: int = 0,
    dense_self_kl_tolerance: float = DENSE_SELF_KL_TOL,
) -> dict[str, Any]:
    """Score all plan windows once with the current (dense or replaced) model."""
    torch = pp._torch()
    if batch_windows <= 0 or head_chunk_positions <= 0:
        raise PythiaFullModelError("batch/head chunk sizes must be positive")
    n_articles = len(plan.articles)
    vocab_size = int(head.out_features)
    k_positions = int(kl_position_count)
    if k_positions > plan.total_targets:
        raise PythiaFullModelError("KL position count exceeds total targets")
    if collect_dense_reference:
        dense_reference = torch.empty(
            (k_positions, vocab_size), dtype=torch.float32, device=device
        )
        dense_filled = 0
    elif dense_reference is not None:
        if tuple(dense_reference.shape) != (k_positions, vocab_size):
            raise PythiaFullModelError("dense reference log-prob shape mismatch")
        dense_filled = k_positions
    else:
        dense_filled = 0
    started = time.perf_counter()
    article_sums = torch.zeros(n_articles, dtype=torch.float64, device=device)
    article_counts = [0] * n_articles
    kl_sum = torch.zeros((), dtype=torch.float64, device=device)
    kl_count = 0
    kl_min_row = None
    cursor = 0
    batches = 0
    window_count = len(plan.windows)
    max_batch_targets = 0
    with torch.inference_mode():
        for batch_start in range(0, len(plan.windows), batch_windows):
            batch = plan.windows[batch_start : batch_start + batch_windows]
            max_length = max(len(window.token_ids) for window in batch)
            batch_size = len(batch)
            input_ids = torch.full(
                (batch_size, max_length), int(pad_token_id), dtype=torch.long
            )
            attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
            for row, window in enumerate(batch):
                values = list(window.token_ids)
                input_ids[row, : len(values)] = torch.tensor(values, dtype=torch.long)
                attention_mask[row, : len(values)] = 1
            input_ids = input_ids.to(device=device)
            attention_mask = attention_mask.to(device=device)
            hidden = call_backbone(backbone, input_ids, attention_mask)
            if hidden.ndim != 3 or int(hidden.shape[0]) != batch_size:
                raise PythiaFullModelError("backbone hidden shape mismatch during scoring")
            if int(hidden.shape[1]) < max_length:
                raise PythiaFullModelError("backbone hidden sequence shorter than input")
            if int(hidden.shape[2]) != int(head.in_features):
                raise PythiaFullModelError("backbone hidden width does not match head")
            hidden_chunks: list[Any] = []
            target_ids_list: list[Any] = []
            article_indices_rows: list[int] = []
            for row, window in enumerate(batch):
                if not window.logit_local_positions:
                    continue
                local_idx = torch.tensor(
                    window.logit_local_positions, dtype=torch.long, device=device
                )
                hidden_chunks.append(hidden[row].index_select(0, local_idx))
                target_ids_list.append(
                    torch.tensor(
                        window.target_token_ids, dtype=torch.long, device=device
                    )
                )
                article_indices_rows.extend(
                    [int(window.article_index)] * len(window.logit_local_positions)
                )
                expected_indices = (cursor, cursor + len(window.logit_local_positions))
                if window.scored_indices[0] != expected_indices[0] or window.scored_indices[-1] != expected_indices[1] - 1:
                    raise PythiaFullModelError("window scored index order mismatch")
                cursor += len(window.logit_local_positions)
                article_counts[int(window.article_index)] += len(window.logit_local_positions)
            del hidden
            if not hidden_chunks:
                raise PythiaFullModelError("batch produced no scoring targets")
            flat_hidden = torch.cat(hidden_chunks, dim=0)
            target_ids = torch.cat(target_ids_list, dim=0)
            n_targets = int(flat_hidden.shape[0])
            if len(article_indices_rows) != n_targets:
                raise PythiaFullModelError("article row mapping mismatch")
            if n_targets > max_batch_targets:
                max_batch_targets = n_targets
            row_article_index = torch.tensor(
                article_indices_rows, dtype=torch.long, device=device
            )
            batch_num_targets = n_targets
            batch_cursor = cursor - n_targets
            for chunk_start in range(0, n_targets, head_chunk_positions):
                chunk_end = min(n_targets, chunk_start + head_chunk_positions)
                chunk_len = chunk_end - chunk_start
                logits_chunk = torch.nn.functional.linear(
                    flat_hidden[chunk_start:chunk_end], head.weight, head.bias
                )
                log_probs = torch.log_softmax(logits_chunk.float(), dim=-1)
                chunk_targets = target_ids[chunk_start:chunk_end]
                row_positions = torch.arange(chunk_len, dtype=torch.long, device=device)
                target_log_probs = log_probs[row_positions, chunk_targets]
                if not bool(torch.isfinite(target_log_probs).all().item()):
                    raise PythiaFullModelError(
                        f"non-finite target log-probabilities in variant {variant_name}"
                    )
                target_nll = -target_log_probs.double()
                article_sums.index_add_(
                    0,
                    row_article_index[chunk_start:chunk_end],
                    target_nll,
                )
                if k_positions > 0:
                    g_start = batch_cursor + chunk_start
                    if g_start < k_positions:
                        n_selected = min(chunk_len, k_positions - g_start)
                        selected_logp = log_probs[:n_selected]
                        if collect_dense_reference:
                            dense_reference[g_start : g_start + n_selected] = (
                                selected_logp.detach()
                            )
                            dense_filled += n_selected
                        if dense_reference is not None:
                            dense_rows = dense_reference[g_start : g_start + n_selected]
                            if not bool(torch.isfinite(dense_rows).all().item()):
                                raise PythiaFullModelError("non-finite dense reference log-probs")
                            probs = torch.exp(dense_rows)
                            diff = dense_rows - selected_logp
                            kl_rows = torch.sum(probs * diff, dim=1, dtype=torch.float64)
                            if not bool(torch.isfinite(kl_rows).all().item()):
                                raise PythiaFullModelError("non-finite forward KL row")
                            if kl_min_row is None:
                                kl_min_row = float(kl_rows.min().item())
                            else:
                                kl_min_row = min(kl_min_row, float(kl_rows.min().item()))
                            kl_sum = kl_sum + kl_rows.sum()
                            kl_count += n_selected
                del logits_chunk, log_probs
            del flat_hidden, target_ids, hidden_chunks, target_ids_list
            batches += 1
    if cursor != plan.total_targets:
        raise PythiaFullModelError(
            f"scored target count {cursor} != plan total {plan.total_targets}"
        )
    expected_counts = [int(article.eligible_target_count) for article in plan.articles]
    if article_counts != expected_counts:
        raise PythiaFullModelError(
            f"per-article scored counts mismatch for variant {variant_name}"
        )
    if collect_dense_reference and dense_filled != k_positions:
        raise PythiaFullModelError(
            f"dense reference filled {dense_filled} rows, expected {k_positions}"
        )
    if k_positions > 0 and kl_count != k_positions:
        raise PythiaFullModelError(
            f"KL scored positions {kl_count} != expected {k_positions}"
        )
    sums_cpu = article_sums.detach().to(device="cpu", dtype=torch.float64).tolist()
    if not all(math.isfinite(float(value)) for value in sums_cpu):
        raise PythiaFullModelError(f"non-finite article NLL sums in variant {variant_name}")
    total_nll = float(sum(float(value) for value in sums_cpu))
    total_tokens = int(sum(article_counts))
    if total_tokens != plan.total_targets:
        raise PythiaFullModelError("scored token total mismatch")
    mean_kl = (
        float(kl_sum.item()) / kl_count if kl_count > 0 else None
    )
    if mean_kl is not None and not math.isfinite(mean_kl):
        raise PythiaFullModelError("non-finite mean forward KL")
    result = {
        "variant_name": variant_name,
        "article_ids": [article.article_id for article in plan.articles],
        "article_nll_sums": [float(value) for value in sums_cpu],
        "article_token_counts": [int(value) for value in article_counts],
        "nll_sum_total": total_nll,
        "total_token_count": total_tokens,
        "mean_nll": total_nll / max(1, total_tokens),
        "kl_sum_nats": float(kl_sum.item()) if kl_count > 0 else None,
        "kl_count": int(kl_count),
        "mean_forward_kl_nats": mean_kl,
        "kl_min_row": kl_min_row,
        "kl_positions_expected": k_positions,
        "dense_reference_filled": int(dense_filled) if collect_dense_reference else None,
        "dense_reference": dense_reference if collect_dense_reference else None,
        "batches": batches,
        "windows": window_count,
        "max_batch_targets": max_batch_targets,
        "finite": True,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if collect_dense_reference:
        if dense_reference is None or float(mean_kl or 0.0) > dense_self_kl_tolerance:
            raise PythiaFullModelError(
                f"dense self-KL check failed: mean_kl={mean_kl} > {dense_self_kl_tolerance}"
            )
        result["dense_self_kl_abs"] = abs(float(mean_kl or 0.0))
        result["dense_self_kl_tolerance"] = dense_self_kl_tolerance
    return result


# ---------------------------------------------------------------------------
# Factor construction on the GPU
# ---------------------------------------------------------------------------


MOMENT_FIELDS = [
    "layer_index",
    "train_rows",
    "eligible_rows",
    "trace",
    "trace_over_k",
    "alpha",
    "lambda_reg",
    "finite",
    "symmetric",
    "symmetry_max_abs_error",
    "symmetry_tolerance",
    "positive_semidefinite_within_tolerance",
    "min_eigenvalue",
    "max_eigenvalue",
    "condition_number",
    "singular_or_zero_eigenvalue",
    "regularized_min_eigenvalue",
    "regularized_condition_number",
    "frobenius_norm_squared",
    "eigenvalue_tolerance",
]

FACTOR_CHECK_FIELDS = [
    "layer_index",
    "check",
    "rank",
    "passed",
    "computed_value",
    "diagnostic_value",
    "abs_difference",
    "tolerance",
    "activation_minus_truncated",
]

FACTOR_SUMMARY_FIELDS = [
    "layer_index",
    "method",
    "rank",
    "matrix",
    "weight_squared_error",
    "weight_relative_squared_error",
    "train_regularized_objective_squared",
    "train_regularized_objective_fraction_of_weight_energy",
    "direct_weight_energy_squared",
    "spectral_total_energy_squared",
    "discarded_energy",
    "retained_energy_fraction",
]


def build_factor_bank(
    *,
    target_infos: Sequence[Mapping[str, Any]],
    accumulators: Sequence[Any],
    config: FullModelConfig,
    device: str,
) -> dict[str, Any]:
    """Construct one W SVD and one R W SVD per layer; cache BF16 factors for variants."""
    torch = pp._torch()
    from .low_rank import ActivationAwareSVD, TruncatedSVD

    layer_indices = tuple(config.layer_indices)
    if len(target_infos) != len(layer_indices) or len(accumulators) != len(layer_indices):
        raise PythiaFullModelError("factor construction layer count mismatch")
    k, n = config.expected_in_features, config.expected_out_features
    factor_bank: dict[tuple[str, int], list[tuple[Any, Any]]] = {
        (method, rank): [] for method in config.methods for rank in config.ranks
    }
    moment_rows: list[dict[str, Any]] = []
    factor_rows: list[dict[str, Any]] = []
    check_rows: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    factor_cache_bytes = 0
    started = time.perf_counter()
    for position, (layer_index, info) in enumerate(zip(layer_indices, target_infos)):
        layer_started = time.perf_counter()
        module = info["module"]
        if module.weight.dtype != torch.bfloat16 or module.bias is None or module.bias.dtype != torch.bfloat16:
            raise PythiaFullModelError(f"layer {layer_index} dense reference is not BF16")
        weight_math_bf16 = module.weight.detach().T.contiguous()
        weight_fp32 = weight_math_bf16.float().contiguous()
        if tuple(weight_fp32.shape) != (k, n):
            raise PythiaFullModelError(f"layer {layer_index} math weight shape mismatch")
        accumulator = accumulators[position]
        if accumulator.eligible_rows != config.train_rows:
            raise PythiaFullModelError(
                f"layer {layer_index} train moment rows {accumulator.eligible_rows} != {config.train_rows}"
            )
        moment_fp32 = accumulator.covariance().to(device=device, dtype=torch.float32).contiguous()
        if tuple(moment_fp32.shape) != (k, k):
            raise PythiaFullModelError(f"layer {layer_index} moment shape mismatch")
        if not bool(torch.isfinite(moment_fp32).all().item()):
            raise PythiaFullModelError(f"layer {layer_index} moment non-finite")
        trace = float(torch.trace(moment_fp32).item())
        trace_over_k = trace / float(k)
        if not (math.isfinite(trace_over_k) and trace_over_k > 0.0):
            raise PythiaFullModelError(f"layer {layer_index} degenerate trace/K={trace_over_k}")
        lambda_reg = float(config.alpha) * trace_over_k
        if not math.isfinite(lambda_reg):
            raise PythiaFullModelError(f"layer {layer_index} non-finite lambda")
        conditioning = pp._validate_moment_conditioning(
            moment_fp32, trace_over_k=trace_over_k, regularization=lambda_reg
        )
        moment_symmetric = (0.5 * (moment_fp32 + moment_fp32.T)).contiguous()
        weight_energy_squared = float(torch.sum(weight_fp32.double().square()).item())
        if not (math.isfinite(weight_energy_squared) and weight_energy_squared > 0.0):
            raise PythiaFullModelError(f"layer {layer_index} zero/non-finite weight energy")
        conditioning_seconds = time.perf_counter() - layer_started
        svd_started = time.perf_counter()
        truncated_state = TruncatedSVD(weight_fp32)
        w_svd_seconds = time.perf_counter() - svd_started
        rw_svd_started = time.perf_counter()
        activation_state = ActivationAwareSVD(
            weight_fp32, moment_symmetric, regularization=lambda_reg
        )
        rw_svd_seconds = time.perf_counter() - rw_svd_started
        weight_squared_spectrum = truncated_state.singular_spectrum.square()
        transformed_squared_spectrum = activation_state.transformed_singular_spectrum.square()
        weight_spectral_total = float(weight_squared_spectrum.sum().item())
        transformed_spectral_total = float(transformed_squared_spectrum.sum().item())
        objective_by_rank: dict[int, float] = {}
        for rank in config.ranks:
            rank_metrics: dict[str, dict[str, Any]] = {}
            for method, state, factors in (
                ("truncated_svd", truncated_state, truncated_state.factors(rank)),
                ("activation_aware_svd", activation_state, activation_state.factors(rank)),
            ):
                approximation = factors.reconstruct()
                residual = weight_fp32 - approximation
                weight_error_squared = float(torch.sum(residual.double().square()).item())
                weight_rel = weight_error_squared / weight_energy_squared
                objective = float(activation_state.weighted_error(approximation))
                if method == "truncated_svd":
                    discarded = float(weight_squared_spectrum[rank:].sum().item())
                    spectral_total = weight_spectral_total
                    matrix_name = "W"
                    check_name = "truncated_svd_discarded_energy_identity"
                    computed = weight_error_squared
                    diagnostic = discarded
                    diff = abs(computed - diagnostic)
                    tolerance = pp.ENERGY_IDENTITY_ABS_TOL + pp.ENERGY_IDENTITY_REL_TOL * max(
                        1.0, abs(diagnostic)
                    )
                    check_rows.append(
                        {
                            "layer_index": int(layer_index),
                            "check": check_name,
                            "rank": int(rank),
                            "passed": bool(diff <= tolerance),
                            "computed_value": computed,
                            "diagnostic_value": diagnostic,
                            "abs_difference": diff,
                            "tolerance": tolerance,
                            "activation_minus_truncated": None,
                        }
                    )
                    retained_fraction = (
                        float(weight_squared_spectrum[:rank].sum().item()) / spectral_total
                        if spectral_total > 0.0
                        else 1.0
                    )
                else:
                    discarded = float(transformed_squared_spectrum[rank:].sum().item())
                    spectral_total = transformed_spectral_total
                    matrix_name = "R_W"
                    check_name = "activation_aware_weighted_objective_identity"
                    computed = objective
                    diagnostic = discarded
                    diff = abs(computed - diagnostic)
                    tolerance = pp.ENERGY_IDENTITY_ABS_TOL + pp.ENERGY_IDENTITY_REL_TOL * max(
                        1.0, abs(diagnostic)
                    )
                    check_rows.append(
                        {
                            "layer_index": int(layer_index),
                            "check": check_name,
                            "rank": int(rank),
                            "passed": bool(diff <= tolerance),
                            "computed_value": computed,
                            "diagnostic_value": diagnostic,
                            "abs_difference": diff,
                            "tolerance": tolerance,
                            "activation_minus_truncated": None,
                        }
                    )
                    retained_fraction = (
                        float(transformed_squared_spectrum[:rank].sum().item()) / spectral_total
                        if spectral_total > 0.0
                        else 1.0
                    )
                factor_rows.append(
                    {
                        "layer_index": int(layer_index),
                        "method": method,
                        "rank": int(rank),
                        "matrix": matrix_name,
                        "weight_squared_error": weight_error_squared,
                        "weight_relative_squared_error": weight_rel,
                        "train_regularized_objective_squared": objective,
                        "train_regularized_objective_fraction_of_weight_energy": objective
                        / weight_energy_squared,
                        "direct_weight_energy_squared": weight_energy_squared,
                        "spectral_total_energy_squared": spectral_total,
                        "discarded_energy": discarded,
                        "retained_energy_fraction": retained_fraction,
                    }
                )
                weight_a = factors.A.T.contiguous().to(dtype=torch.bfloat16)
                weight_b = factors.B.T.contiguous().to(dtype=torch.bfloat16)
                if tuple(weight_a.shape) != (rank, k) or tuple(weight_b.shape) != (n, rank):
                    raise PythiaFullModelError("BF16 factor shape mismatch")
                expected_bytes = 2 * rank * (k + n)
                actual_bytes = int(
                    weight_a.numel() * weight_a.element_size()
                    + weight_b.numel() * weight_b.element_size()
                )
                if actual_bytes != expected_bytes:
                    raise PythiaFullModelError("BF16 factor byte count mismatch")
                factor_bank[(method, int(rank))].append((weight_a, weight_b))
                factor_cache_bytes += actual_bytes
                rank_metrics[method] = {"objective": objective}
                objective_by_rank[rank] = objective_by_rank.get(rank, 0.0)
                if method == "truncated_svd":
                    objective_by_rank[rank] = objective
                else:
                    # weighted optimality check: activation objective vs truncated objective
                    truncated_objective = objective_by_rank[rank]
                    opt_diff = objective - truncated_objective
                    opt_tol = pp.WEIGHTED_OPTIMALITY_ABS_TOL + pp.WEIGHTED_OPTIMALITY_REL_TOL * max(
                        1.0, abs(truncated_objective)
                    )
                    check_rows.append(
                        {
                            "layer_index": int(layer_index),
                            "check": "weighted_optimality_vs_truncated_svd",
                            "rank": int(rank),
                            "passed": bool(opt_diff <= opt_tol),
                            "computed_value": objective,
                            "diagnostic_value": truncated_objective,
                            "abs_difference": None,
                            "tolerance": opt_tol,
                            "activation_minus_truncated": opt_diff,
                        }
                    )
                del approximation, residual, factors
            del rank_metrics
        moment_rows.append(
            {
                "layer_index": int(layer_index),
                "train_rows": int(config.train_rows),
                "eligible_rows": int(accumulator.eligible_rows),
                "trace": trace,
                "trace_over_k": trace_over_k,
                "alpha": float(config.alpha),
                "lambda_reg": lambda_reg,
                **{
                    key: conditioning[key]
                    for key in (
                        "finite",
                        "symmetric",
                        "symmetry_max_abs_error",
                        "symmetry_tolerance",
                        "positive_semidefinite_within_tolerance",
                        "min_eigenvalue",
                        "max_eigenvalue",
                        "condition_number",
                        "singular_or_zero_eigenvalue",
                        "regularized_min_eigenvalue",
                        "regularized_condition_number",
                        "frobenius_norm_squared",
                        "eigenvalue_tolerance",
                    )
                },
            }
        )
        timings.append(
            {
                "layer_index": int(layer_index),
                "conditioning_seconds": conditioning_seconds,
                "w_svd_seconds": w_svd_seconds,
                "rw_svd_seconds": rw_svd_seconds,
                "layer_total_seconds": time.perf_counter() - layer_started,
            }
        )
        del truncated_state, activation_state, moment_symmetric, moment_fp32, weight_fp32
        del weight_squared_spectrum, transformed_squared_spectrum
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    for key, factors_list in factor_bank.items():
        if len(factors_list) != len(layer_indices):
            raise PythiaFullModelError(
                f"factor bank for {key} has {len(factors_list)} layers, expected {len(layer_indices)}"
            )
    expected_cache_bytes = sum(
        2 * rank * (k + n) * len(layer_indices) for rank in config.ranks
    ) * len(config.methods)
    if factor_cache_bytes != expected_cache_bytes:
        raise PythiaFullModelError(
            f"factor cache bytes {factor_cache_bytes} != expected {expected_cache_bytes}"
        )
    return {
        "factor_bank": factor_bank,
        "moment_rows": moment_rows,
        "factor_rows": factor_rows,
        "check_rows": check_rows,
        "timings": timings,
        "factor_cache_bytes": factor_cache_bytes,
        "factor_cache_mib": factor_cache_bytes / 1024**2,
        "elapsed_seconds": time.perf_counter() - started,
        "svd_count_expected": 2 * len(layer_indices),
        "factor_ranks": list(config.ranks),
        "factor_methods": list(config.methods),
    }


# ---------------------------------------------------------------------------
# Output writing and local analysis
# ---------------------------------------------------------------------------


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            rendered: dict[str, Any] = {}
            for key in fieldnames:
                value = row.get(key)
                if value is True:
                    rendered[key] = "true"
                elif value is False:
                    rendered[key] = "false"
                elif isinstance(value, float):
                    rendered[key] = f"{value:.12g}"
                elif value is None:
                    rendered[key] = ""
                else:
                    rendered[key] = value
            writer.writerow(rendered)


ARTICLE_SUMMARY_FIELDS = [
    "article_index",
    "article_id",
    "token_count",
    "eligible_target_count",
]
PER_ARTICLE_FIELDS = ["article_id", "variant", "nll_sum", "token_count"]
VARIANT_SUMMARY_FIELDS = [
    "variant",
    "method",
    "rank",
    "nll_sum",
    "token_count",
    "mean_nll_nats",
    "perplexity",
    "delta_bits_per_token_vs_dense",
    "relative_perplexity_change_vs_dense",
    "mean_forward_kl_nats",
    "kl_positions",
    "within_5pct_relative_perplexity_point",
]
KL_SUMMARY_FIELDS = [
    "variant",
    "method",
    "rank",
    "kl_positions",
    "kl_sum_nats",
    "mean_forward_kl_nats",
    "dense_self_kl_abs",
    "dense_self_kl_tolerance",
]
KL_POSITION_FIELDS = [
    "scored_index",
    "article_index",
    "article_id",
    "token_position",
    "logit_local_position",
    "target_token_id",
]
VALIDATION_CHECK_FIELDS = [
    "variant",
    "check",
    "passed",
    "value",
    "tolerance",
    "note",
]


def compute_variant_summaries(
    *,
    plan: ScoringPlan,
    variant_results: Mapping[str, Mapping[str, Any]],
    specs: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dense = variant_results[DENSE_VARIANT]
    dense_mean = float(dense["mean_nll"])
    summaries: list[dict[str, Any]] = []
    kl_rows: list[dict[str, Any]] = []
    for spec in specs:
        name = str(spec["name"])
        result = variant_results[name]
        nll_sum = float(result["nll_sum_total"])
        token_count = int(result["total_token_count"])
        mean_nll = nll_sum / token_count if token_count > 0 else math.nan
        delta_bits = (mean_nll - dense_mean) / math.log(2.0)
        rel_ppl = math.exp(mean_nll - dense_mean) - 1.0 if math.isfinite(mean_nll) else math.nan
        mean_kl = result.get("mean_forward_kl_nats")
        kl_positions = int(result.get("kl_count", 0))
        summaries.append(
            {
                "variant": name,
                "method": spec["method"],
                "rank": spec["rank"],
                "nll_sum": nll_sum,
                "token_count": token_count,
                "mean_nll_nats": mean_nll,
                "perplexity": math.exp(mean_nll),
                "delta_bits_per_token_vs_dense": delta_bits,
                "relative_perplexity_change_vs_dense": rel_ppl,
                "mean_forward_kl_nats": mean_kl,
                "kl_positions": kl_positions,
                "within_5pct_relative_perplexity_point": bool(
                    math.isfinite(rel_ppl) and rel_ppl <= RELATIVE_PPL_TOLERANCE
                ),
            }
        )
        kl_rows.append(
            {
                "variant": name,
                "method": spec["method"],
                "rank": spec["rank"],
                "kl_positions": kl_positions,
                "kl_sum_nats": result.get("kl_sum_nats"),
                "mean_forward_kl_nats": mean_kl,
                "dense_self_kl_abs": result.get("dense_self_kl_abs"),
                "dense_self_kl_tolerance": result.get("dense_self_kl_tolerance"),
            }
        )
    return summaries, kl_rows


def write_full_model_outputs(
    run_dir: Path | str,
    *,
    metadata: Mapping[str, Any],
    plan: ScoringPlan,
    variant_results: Mapping[str, Mapping[str, Any]],
    variant_summaries: Sequence[Mapping[str, Any]],
    kl_rows: Sequence[Mapping[str, Any]],
    factor_check_rows: Sequence[Mapping[str, Any]],
    factor_rows: Sequence[Mapping[str, Any]],
    moment_rows: Sequence[Mapping[str, Any]],
    moment_timings: Sequence[Mapping[str, Any]],
    validation_checks: Sequence[Mapping[str, Any]],
    target_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    article_rows = [
        {
            "article_index": article.article_index,
            "article_id": article.article_id,
            "token_count": article.token_count,
            "eligible_target_count": article.eligible_target_count,
        }
        for article in plan.articles
    ]
    per_article_rows: list[dict[str, Any]] = []
    specs_order = list(variant_results.keys())
    for variant in specs_order:
        result = variant_results[variant]
        for article_id, nll_sum, token_count in zip(
            result["article_ids"],
            result["article_nll_sums"],
            result["article_token_counts"],
        ):
            per_article_rows.append(
                {
                    "article_id": article_id,
                    "variant": variant,
                    "nll_sum": float(nll_sum),
                    "token_count": int(token_count),
                }
            )
    kl_positions = plan.kl_positions()
    _write_csv(run_path / "article_summary.csv", ARTICLE_SUMMARY_FIELDS, article_rows)
    _write_csv(run_path / "per_article_nll.csv", PER_ARTICLE_FIELDS, per_article_rows)
    _write_csv(run_path / "variant_summary.csv", VARIANT_SUMMARY_FIELDS, variant_summaries)
    _write_csv(run_path / "kl_summary.csv", KL_SUMMARY_FIELDS, kl_rows)
    _write_csv(run_path / "kl_positions.csv", KL_POSITION_FIELDS, kl_positions)
    _write_csv(run_path / "factor_checks.csv", FACTOR_CHECK_FIELDS, factor_check_rows)
    _write_csv(run_path / "factor_summary.csv", FACTOR_SUMMARY_FIELDS, factor_rows)
    _write_csv(run_path / "moment_stats.csv", MOMENT_FIELDS, moment_rows)
    _write_csv(
        run_path / "factor_timings.csv",
        [
            "layer_index",
            "conditioning_seconds",
            "w_svd_seconds",
            "rw_svd_seconds",
            "layer_total_seconds",
        ],
        moment_timings,
    )
    _write_csv(run_path / "validation_checks.csv", VALIDATION_CHECK_FIELDS, validation_checks)
    target_fields = [
        "layer_index",
        "module_name",
        "layer_class",
        "mlp_class",
        "module_class",
        "in_features",
        "out_features",
        "stored_weight_shape",
        "math_weight_shape",
        "bias_present",
        "bias_shape",
        "weight_dtype",
        "bias_dtype",
        "weight_device",
        "parameters_trainable",
    ]
    _write_csv(run_path / "layer_targets.csv", target_fields, target_rows)
    payload = dict(metadata)
    payload["files"] = {
        "metadata": "metadata.json",
        "article_summary": "article_summary.csv",
        "per_article_nll": "per_article_nll.csv",
        "variant_summary": "variant_summary.csv",
        "kl_summary": "kl_summary.csv",
        "kl_positions": "kl_positions.csv",
        "factor_checks": "factor_checks.csv",
        "factor_summary": "factor_summary.csv",
        "moment_stats": "moment_stats.csv",
        "factor_timings": "factor_timings.csv",
        "validation_checks": "validation_checks.csv",
        "layer_targets": "layer_targets.csv",
    }
    write_json(run_path / "metadata.json", payload)
    return payload


def run_full_model_pipeline(
    *,
    config: FullModelConfig,
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    train_batches: Sequence[Mapping[str, Any]],
    validation_articles: Sequence[ValidationArticle],
    plan: ScoringPlan,
    pad_token_id: int,
    data_metadata: Mapping[str, Any],
    revisions: Mapping[str, Any] | None,
    output_dir: Path | str,
    device: str,
    setup_timings: Mapping[str, Any] | None = None,
    software: Mapping[str, Any] | None = None,
    model_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    started = time.perf_counter()
    precision = pp._configure_precision(torch, config.cpu_threads, device)
    if bool(model.training):
        raise PythiaFullModelError("model must be in eval mode")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise PythiaFullModelError("model parameters must not require gradients")
    backbone, backbone_attribute = get_backbone(model)
    head, head_attribute = get_lm_head(model)
    specs = variant_specs(config)
    layer_indices = tuple(config.layer_indices)
    if len(target_infos) != len(layer_indices):
        raise PythiaFullModelError("target count mismatch")
    modules = [info["module"] for info in target_infos]
    for info in target_infos:
        module = info["module"]
        if bool(module.training):
            raise PythiaFullModelError(f"target layer {info['layer_index']} not eval")
        if pp.module_forward_pre_hook_count(module) != 0:
            raise PythiaFullModelError(f"target layer {info['layer_index']} has a pre-hook")
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        baseline_allocated = int(torch.cuda.memory_allocated())
        baseline_reserved = int(torch.cuda.memory_reserved())
    else:
        baseline_allocated = None
        baseline_reserved = None

    # Fixed dense slice checks before any replacement.
    fixed_slice = build_fixed_slice(
        validation_articles,
        pad_token_id,
        max_tokens=config.model_check_tokens,
        max_sequences=2,
    )
    fixed_slice["pad_token_id"] = int(pad_token_id)
    slice_started = time.perf_counter()
    dense_slice_check = validate_fixed_slice_and_head(
        model=model,
        backbone=backbone,
        head=head,
        fixed_slice=fixed_slice,
        pad_token_id=pad_token_id,
        device=device,
        head_chunk_positions=config.head_position_chunk,
    )
    baseline_logits = dense_slice_check.pop("ordinary_logits_reference")
    fixed_input_ids, fixed_attention_mask = prepare_fixed_slice_tensors(fixed_slice, device)
    slice_seconds = time.perf_counter() - slice_started
    validation_checks: list[dict[str, Any]] = [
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
            "note": (
                f"tokens={dense_slice_check['dense_slice_shifted_ce_total_tokens']}; "
                f"max_article_abs_diff={dense_slice_check['dense_slice_max_per_article_abs_diff']}"
            ),
        },
    ]

    # Shared dense backbone capture for train-only moments (M2.3 hooks).
    capture_started = time.perf_counter()
    backbone_call = lambda input_ids, attention_mask: call_backbone(  # noqa: E731
        backbone, input_ids, attention_mask
    )
    accumulators, sum_rows, capture_meta = pl.accumulate_train_layer_statistics_via_hook(
        model_forward=backbone_call,
        target_modules=modules,
        layer_indices=layer_indices,
        batches=train_batches,
        device=device,
        in_features=config.expected_in_features,
        dtype=torch.float32,
    )
    train_capture_seconds = time.perf_counter() - capture_started
    del sum_rows
    for position, layer_index in enumerate(layer_indices):
        if accumulators[position].eligible_rows != config.train_rows:
            raise PythiaFullModelError(
                f"layer {layer_index} moment rows {accumulators[position].eligible_rows} != {config.train_rows}"
            )
    if any(pp.module_forward_pre_hook_count(module) != 0 for module in modules):
        raise PythiaFullModelError("train moment hooks remain after capture")

    # Factor construction on GPU sequentially, caching compact BF16 factors.
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        before_factor_allocated = int(torch.cuda.memory_allocated())
        before_factor_reserved = int(torch.cuda.memory_reserved())
    else:
        before_factor_allocated = None
        before_factor_reserved = None
    factor_build = build_factor_bank(
        target_infos=target_infos,
        accumulators=accumulators,
        config=config,
        device=device,
    )
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        peak_factor_allocated = int(torch.cuda.max_memory_allocated())
        peak_factor_reserved = int(torch.cuda.max_memory_reserved())
        after_factor_allocated = int(torch.cuda.memory_allocated())
        after_factor_reserved = int(torch.cuda.memory_reserved())
    else:
        peak_factor_allocated = None
        peak_factor_reserved = None
        after_factor_allocated = None
        after_factor_reserved = None
    del accumulators
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # Score variants in fixed order; dense reference KL subset binds all variants.
    factor_bank = factor_build["factor_bank"]
    k_positions = min(config.kl_max_positions, plan.total_targets)
    dense_reference = None
    variant_results: dict[str, dict[str, Any]] = {}
    scoring_timings: list[dict[str, Any]] = []
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    variant_started = time.perf_counter()
    for spec in specs:
        name = str(spec["name"])
        method = str(spec["method"])
        rank = spec["rank"]
        install_info: dict[str, Any] | None = None
        originals: list[tuple[Any, str, Any]] | None = None
        scoring_started = time.perf_counter()
        try:
            if method == "dense":
                if any(is_factored_linear(module) for module in model.modules()):
                    raise PythiaFullModelError("dense variant found factored modules in model")
                result = score_validation_variant(
                    backbone=backbone,
                    head=head,
                    plan=plan,
                    pad_token_id=pad_token_id,
                    device=device,
                    batch_windows=config.eval_batch_windows,
                    head_chunk_positions=config.head_position_chunk,
                    variant_name=name,
                    dense_reference=None,
                    collect_dense_reference=True,
                    kl_position_count=k_positions,
                )
                dense_reference = result["dense_reference"]
                dense_self_kl = float(result["dense_self_kl_abs"])
                validation_checks.append(
                    {
                        "variant": name,
                        "check": "dense_self_kl_near_zero",
                        "passed": bool(dense_self_kl <= DENSE_SELF_KL_TOL),
                        "value": dense_self_kl,
                        "tolerance": DENSE_SELF_KL_TOL,
                        "note": f"kl_positions={result['kl_count']}",
                    }
                )
                if dense_self_kl > DENSE_SELF_KL_TOL:
                    raise PythiaFullModelError(
                        f"dense self-KL {dense_self_kl} exceeds tolerance {DENSE_SELF_KL_TOL}"
                    )
            else:
                factors_by_layer = factor_bank[(method, int(rank))]
                install_info = install_variant(
                    model,
                    target_infos,
                    factors_by_layer,
                    method=method,
                    rank=int(rank),
                    require_bfloat16=True,
                )
                originals = install_info["originals"]
                validation_checks.append(
                    {
                        "variant": name,
                        "check": "exactly_16_replacements",
                        "passed": bool(install_info["replaced_count"] == len(layer_indices)),
                        "value": install_info["replaced_count"],
                        "tolerance": len(layer_indices),
                        "note": "only dense_h_to_4h modules replaced; biased second linear map",
                    }
                )
                if install_info["replaced_count"] != len(layer_indices):
                    raise PythiaFullModelError("replacement count mismatch")
                result = score_validation_variant(
                    backbone=backbone,
                    head=head,
                    plan=plan,
                    pad_token_id=pad_token_id,
                    device=device,
                    batch_windows=config.eval_batch_windows,
                    head_chunk_positions=config.head_position_chunk,
                    variant_name=name,
                    dense_reference=dense_reference,
                    collect_dense_reference=False,
                    kl_position_count=k_positions,
                )
                call_counts = [int(module.forward_calls) for module in install_info["replacements"]]
                expected_calls = int(result["batches"])
                calls_ok = all(count == expected_calls for count in call_counts)
                validation_checks.append(
                    {
                        "variant": name,
                        "check": "all_replacements_called_each_batch",
                        "passed": bool(calls_ok),
                        "value": min(call_counts) if call_counts else 0,
                        "tolerance": expected_calls,
                        "note": f"forward_calls_per_layer={call_counts}",
                    }
                )
                if not calls_ok:
                    raise PythiaFullModelError(
                        f"replacement forward call counts {call_counts} != batches {expected_calls}"
                    )
        finally:
            if originals is not None:
                restore_info = restore_variant(model, target_infos, originals)
                validation_checks.append(
                    {
                        "variant": name,
                        "check": "exactly_16_originals_restored",
                        "passed": bool(
                            restore_info["restored_count"] == len(layer_indices)
                            and restore_info["factored_module_count_after_restore"] == 0
                        ),
                        "value": restore_info["restored_count"],
                        "tolerance": len(layer_indices),
                        "note": "factored replacements removed; original module objects restored",
                    }
                )
                if restore_info["restored_count"] != len(layer_indices):
                    raise PythiaFullModelError("restore count mismatch")
                restored_check = verify_restored_dense_logits(
                    model,
                    baseline_logits,
                    fixed_input_ids,
                    fixed_attention_mask,
                )
                validation_checks.append(
                    {
                        "variant": name,
                        "check": "restored_dense_logits_match_baseline",
                        "passed": bool(restored_check["passed"]),
                        "value": restored_check["relative_frobenius_error"],
                        "tolerance": restored_check["relative_tolerance"],
                        "note": f"max_abs={restored_check['max_abs_error']}; fixed dense slice",
                    }
                )
        result.pop("dense_reference", None)
        variant_results[name] = result
        scoring_elapsed = time.perf_counter() - scoring_started
        scoring_timings.append(
            {
                "variant": name,
                "elapsed_seconds": scoring_elapsed,
                "scoring_seconds": result["elapsed_seconds"],
                "batches": result["batches"],
                "windows": result["windows"],
                "tokens": result["total_token_count"],
                "mean_forward_kl_nats": result.get("mean_forward_kl_nats"),
                "replacements_installed": 0
                if install_info is None
                else int(install_info["replaced_count"]),
            }
        )
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    scoring_phase_seconds = time.perf_counter() - variant_started
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        peak_scoring_allocated = int(torch.cuda.max_memory_allocated())
        peak_scoring_reserved = int(torch.cuda.max_memory_reserved())
    else:
        peak_scoring_allocated = None
        peak_scoring_reserved = None
    if DENSE_VARIANT not in variant_results:
        raise PythiaFullModelError("dense variant missing")
    expected_article_counts = [article.eligible_target_count for article in plan.articles]
    reference_counts = variant_results[DENSE_VARIANT]["article_token_counts"]
    for name, result in variant_results.items():
        if result["article_ids"] != [article.article_id for article in plan.articles]:
            raise PythiaFullModelError(f"variant {name} article ID order mismatch")
        if result["article_token_counts"] != expected_article_counts:
            raise PythiaFullModelError(f"variant {name} per-article target coverage mismatch")
        if result["article_token_counts"] != reference_counts:
            raise PythiaFullModelError(f"variant {name} paired token counting mismatch")
    validation_checks.append(
        {
            "variant": "all",
            "check": "identical_target_coverage_all_variants",
            "passed": True,
            "value": float(plan.total_targets),
            "tolerance": None,
            "note": f"articles={len(plan.articles)}; per-article counts match max(article_length-1,0)",
        }
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "kl_positions_identical_all_variants",
            "passed": bool(all(result["kl_count"] == k_positions for result in variant_results.values())),
            "value": float(k_positions),
            "tolerance": None,
            "note": "selected before scoring from deterministic eligible target order",
        }
    )
    # Remove cached factors and reference buffer before final memory; preserve measured peaks.
    del factor_bank, factor_build["factor_bank"]
    dense_reference = None
    del baseline_logits, fixed_input_ids, fixed_attention_mask
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        final_allocated = int(torch.cuda.memory_allocated())
        final_reserved = int(torch.cuda.memory_reserved())
        peak_overall_allocated = max(
            int(baseline_allocated or 0),
            int(peak_factor_allocated or 0),
            int(peak_scoring_allocated or 0),
        )
        peak_overall_reserved = max(
            int(baseline_reserved or 0),
            int(peak_factor_reserved or 0),
            int(peak_scoring_reserved or 0),
        )
    else:
        final_allocated = None
        final_reserved = None
        peak_overall_allocated = None
        peak_overall_reserved = None

    variant_summaries, kl_rows = compute_variant_summaries(
        plan=plan, variant_results=variant_results, specs=specs
    )
    factor_failures = [row for row in factor_build["check_rows"] if not row["passed"]]
    validation_failures = [row for row in validation_checks if not row["passed"]]
    if validation_failures:
        raise PythiaFullModelError(
            f"validation checks failed: {validation_failures}"
        )
    moment_timings = factor_build["timings"]
    target_rows = []
    for info in target_infos:
        row = {key: value for key, value in info.items() if key != "module"}
        target_rows.append(row)
    memory = {
        "baseline_model_allocated_bytes": baseline_allocated,
        "baseline_model_reserved_bytes": baseline_reserved,
        "before_factor_build_allocated_bytes": before_factor_allocated,
        "before_factor_build_reserved_bytes": before_factor_reserved,
        "peak_factor_build_allocated_bytes": peak_factor_allocated,
        "peak_factor_build_reserved_bytes": peak_factor_reserved,
        "after_factor_cache_allocated_bytes": after_factor_allocated,
        "after_factor_cache_reserved_bytes": after_factor_reserved,
        "peak_validation_scoring_allocated_bytes": peak_scoring_allocated,
        "peak_validation_scoring_reserved_bytes": peak_scoring_reserved,
        "peak_overall_allocated_bytes": peak_overall_allocated,
        "peak_overall_reserved_bytes": peak_overall_reserved,
        "final_allocated_bytes": final_allocated,
        "final_reserved_bytes": final_reserved,
        "factor_cache_bytes": factor_build["factor_cache_bytes"],
        "factor_cache_mib": factor_build["factor_cache_mib"],
        "dense_reference_kl_subset_bytes": k_positions
        * int(head.out_features)
        * 4,
        "note": (
            "CUDA allocator peaks measured separately for factor construction and validation scoring; "
            "validation scoring includes model, all six cached variant factor sets and transient dense KL reference; "
            "not a full-process profiler peak"
        ),
    }
    metadata = {
        "created_utc": _now_utc(),
        "status": "completed",
        "scope": (
            "Pythia-1B full-model validation of uniform low-rank MLP expansion projections "
            "on 52 fresh validation articles; descriptive validation diagnostic"
        ),
        "config": config.as_dict(),
        "revisions": dict(revisions or {}),
        "software": dict(software or {}),
        "device": str(device),
        "precision": {
            **precision,
            "model_dtype": "torch.bfloat16",
            "factor_construction_dtype": "float32",
            "cached_factor_dtype": "torch.bfloat16",
            "validation_logits_head_dtype": "torch.bfloat16",
            "log_probability_dtype": "float32",
            "nll_and_kl_accumulation_dtype": "float64",
            "lm_head_vocab_size": int(head.out_features),
        },
        "model": {
            **dict(model_info or {}),
            "head_check": {
                **dict((model_info or {}).get("head_check", {})),
                "verified": True,
                "finite_logits_checked_on_fixed_slice": True,
                "finite_logits_shape": dense_slice_check["head_logits_shape"],
                "finite_logits_min": dense_slice_check["head_logits_min"],
                "finite_logits_max": dense_slice_check["head_logits_max"],
                "fixed_slice_article_ids": dense_slice_check["fixed_slice_article_ids"],
                "fixed_slice_sequence_lengths": dense_slice_check["fixed_slice_sequence_lengths"],
            },
        },
        "forward_mode": {
            "model_eval_mode": not bool(model.training),
            "inference_mode": True,
            "cache_disabled": True,
            "use_cache": False,
            "backbone_attribute": backbone_attribute,
            "head_attribute": head_attribute,
            "full_model_parameters_counted_before_replacement": True,
            "dense_reference_kl_transient_in_memory_only": True,
        },
        "data": dict(data_metadata),
        "capture": {
            "train": capture_meta,
            "train_capture_seconds": train_capture_seconds,
            "train_eligible_rows_requested": int(config.train_rows),
            "train_batches": len(train_batches),
            "no_validation_inputs_for_fitting": True,
        },
        "factor_construction": {
            "ranks": list(config.ranks),
            "methods": list(config.methods),
            "alpha": float(config.alpha),
            "regularization": "lambda_l = alpha * trace(C_l) / K",
            "factor_cache_bytes": factor_build["factor_cache_bytes"],
            "factor_cache_mib": factor_build["factor_cache_mib"],
            "factor_bytes_per_projection_mib": {
                str(rank): 2 * rank * (config.expected_in_features + config.expected_out_features)
                / 1024**2
                for rank in config.ranks
            },
            "factor_bytes_all16_mib": {
                str(rank): len(layer_indices)
                * 2
                * rank
                * (config.expected_in_features + config.expected_out_features)
                / 1024**2
                for rank in config.ranks
            },
            "dense_expansion_matrices_all16_bf16_bytes_excluding_bias": len(layer_indices)
            * config.expected_in_features
            * config.expected_out_features
            * 2,
            "dense_expansion_matrices_all16_mib": len(layer_indices)
            * config.expected_in_features
            * config.expected_out_features
            * 2
            / 1024**2,
            "dense_expansion_biases_all16_bf16_bytes": len(layer_indices)
            * config.expected_out_features
            * 2,
            "svd_count_expected": factor_build["svd_count_expected"],
            "svd_count_per_layer": 2,
            "factor_cache_construction_seconds": factor_build["elapsed_seconds"],
            "factor_cache_kept_in_memory_only": True,
            "no_dense_weight_reconstruction_during_compressed_inference": True,
        },
        "scoring": {
            "teacher_forcing_whole_articles_separately": True,
            "no_cross_article_context": True,
            "window_tokens": int(config.eval_window_tokens),
            "stride_tokens": int(config.eval_stride_tokens),
            "first_window_target_positions": "1..end-1",
            "later_window_target_positions": "unseen targets from previous exclusive end through new end-1",
            "stop_at_article_end": True,
            "padding_masked_by_position": True,
            "exact_target_count_per_article": "max(article_length-1,0)",
            "batch_windows": int(config.eval_batch_windows),
            "head_position_chunk": int(config.head_position_chunk),
            "full_vocabulary_log_probabilities": "FP32 log_softmax over full vocabulary",
            "nll_accumulation": "FP64 sums of per-article NLL and token counts; ratios of summed NLLs to summed token counts",
            "never_average_window_perplexities_or_unweighted_article_nlls": True,
            "variants": specs,
            "kl_subset": {
                "max_positions": int(config.kl_max_positions),
                "selected_positions": int(k_positions),
                "selection_policy": (
                    "first min(kl_max_positions, total_targets) eligible scored positions in deterministic "
                    "article/token order, selected before scoring"
                ),
                "metric": "mean forward KL(dense || variant) over full vocabulary",
                "dense_reference_transient_in_memory_only": True,
                "dense_self_kl_tolerance": DENSE_SELF_KL_TOL,
                "log_probability_dtype": "float32",
                "kl_accumulation_dtype": "float64",
            },
            "fixed_slice_check": {
                key: value
                for key, value in dense_slice_check.items()
                if key not in ("ordinary_logits_reference",)
            },
            "variant_summaries": variant_summaries,
            "kl_summaries": kl_rows,
        },
        "counts": {
            "layers": len(layer_indices),
            "layer_indices": list(layer_indices),
            "validation_articles": len(plan.articles),
            "validation_windows": len(plan.windows),
            "total_scored_targets": int(plan.total_targets),
            "variants": len(specs),
            "per_article_rows": len(plan.articles) * len(specs),
            "factor_check_rows": len(factor_build["check_rows"]),
            "factor_summary_rows": len(factor_build["factor_rows"]),
            "moment_rows": len(factor_build["moment_rows"]),
            "validation_check_rows": len(validation_checks),
            "factor_svd_expected": factor_build["svd_count_expected"],
        },
        "checks_summary": {
            "factor_checks_total": len(factor_build["check_rows"]),
            "factor_checks_passed": len(factor_build["check_rows"]) - len(factor_failures),
            "factor_checks_failed": len(factor_failures),
            "factor_tolerances": {
                "energy_identity_rel_tol": pp.ENERGY_IDENTITY_REL_TOL,
                "energy_identity_abs_tol": pp.ENERGY_IDENTITY_ABS_TOL,
                "weighted_optimality_rel_tol": pp.WEIGHTED_OPTIMALITY_REL_TOL,
                "weighted_optimality_abs_tol": pp.WEIGHTED_OPTIMALITY_ABS_TOL,
            },
            "validation_checks_total": len(validation_checks),
            "validation_checks_passed": len(validation_checks) - len(validation_failures),
            "validation_checks_failed": len(validation_failures),
            "all_validation_checks_passed": not validation_failures,
            "factor_failures": factor_failures,
            "validation_failures": validation_failures,
        },
        "memory": memory,
        "timings": {
            "setup": dict(setup_timings or {}),
            "fixed_slice_checks_seconds": slice_seconds,
            "train_capture_seconds": train_capture_seconds,
            "factor_construction_seconds": factor_build["elapsed_seconds"],
            "scoring_phase_seconds": scoring_phase_seconds,
            "per_variant_scoring": scoring_timings,
            "pipeline_total_seconds": time.perf_counter() - started,
            "note": "setup/capture/factor/scoring timings; not inference latency or speed benchmark",
        },
        "notes": [
            "These are validation results on two disjoint validation sets: factor calibration uses the M2.3 train sample; scoring uses the 52 validation articles untouched by M2.2/M2.3.",
            "No test split access, test selection, hyperparameter search, recovery training, generation benchmark or speed claim.",
            "Only compact per-article sums/counts, KL summaries, factor checks and metadata are saved; no corpus text, activations, model weights or full-corpus logits.",
            "alpha=1e-3 fixed; lambda_l=alpha*trace(C_l)/2048; uniform rank/method across all 16 expansion projections per compressed variant.",
        ],
    }
    write_full_model_outputs(
        Path(output_dir),
        metadata=metadata,
        plan=plan,
        variant_results=variant_results,
        variant_summaries=variant_summaries,
        kl_rows=kl_rows,
        factor_check_rows=factor_build["check_rows"],
        factor_rows=factor_build["factor_rows"],
        moment_rows=factor_build["moment_rows"],
        moment_timings=moment_timings,
        validation_checks=validation_checks,
        target_rows=target_rows,
    )
    return {
        "status": "completed",
        "run_dir": str(output_dir),
        "metadata": metadata,
        "variant_summaries": variant_summaries,
        "kl_rows": kl_rows,
        "factor_check_rows": factor_build["check_rows"],
        "validation_checks": validation_checks,
        "per_article_rows": [
            {
                "article_id": article_id,
                "variant": variant,
                "nll_sum": float(nll_sum),
                "token_count": int(token_count),
            }
            for variant, result in variant_results.items()
            for article_id, nll_sum, token_count in zip(
                result["article_ids"],
                result["article_nll_sums"],
                result["article_token_counts"],
            )
        ],
        "function_duration_seconds": time.perf_counter() - started,
    }


def run_real_pythia_full_model(
    config: FullModelConfig,
    *,
    run_root: Path | str,
    device: str | None = None,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    model_loader: Callable[..., Any] | None = None,
    api: Any = None,
) -> dict[str, Any]:
    torch = pp._torch()
    device = device or config.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise PythiaFullModelError("CUDA device requested but unavailable")
    setup_started = time.perf_counter()
    proj_config = projection_config_for_data(config)
    revisions = pp.resolve_revisions(proj_config, api=api)
    if config.model_revision is not None and revisions["model"]["resolved_revision"] != config.model_revision:
        raise PythiaFullModelError("model resolved revision does not match pinned revision")
    if config.tokenizer_revision is not None and revisions["tokenizer"]["resolved_revision"] != config.tokenizer_revision:
        raise PythiaFullModelError("tokenizer resolved revision does not match pinned revision")
    if config.dataset_revision is not None and revisions["dataset"]["resolved_revision"] != config.dataset_revision:
        raise PythiaFullModelError("dataset resolved revision does not match pinned revision")
    revision_seconds = time.perf_counter() - setup_started
    tokenizer_started = time.perf_counter()
    tokenizer = pp.load_tokenizer_reference(proj_config, revisions)
    tokenizer_seconds = time.perf_counter() - tokenizer_started
    data_started = time.perf_counter()
    splits, dataset_loading = pp.load_dataset_splits(
        proj_config, revisions, dataset_loader=dataset_loader
    )
    train_prepared = prepare_train_calibration_windows(
        splits[proj_config.train_split],
        tokenizer,
        config,
    )
    validation_selected = select_validation_articles(
        splits[proj_config.validation_split],
        tokenizer,
        excluded_article_ids=config.excluded_validation_article_ids,
        expected_validation_articles=config.expected_validation_articles,
        expected_exclusions=config.expected_exclusions,
    )
    train_batches = pp._build_batches(
        train_prepared["train_windows"],
        window_tokens=config.train_window_tokens,
        pad_token_id=int(train_prepared["pad_token_id"]),
        batch_windows=config.train_batch_windows,
    )
    if sum(int(batch["eligible_rows"]) for batch in train_batches) != config.train_rows:
        raise PythiaFullModelError("train batch eligible rows mismatch")
    plan = build_scoring_plan(
        validation_selected["articles"],
        window_tokens=config.eval_window_tokens,
        stride_tokens=config.eval_stride_tokens,
        kl_max_positions=config.kl_max_positions,
    )
    data_seconds = time.perf_counter() - data_started
    model_started = time.perf_counter()
    model, target_infos, software, model_info = load_causal_lm(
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
        "train_batch_windows": int(config.train_batch_windows),
        "train_window_policy": {
            "window_tokens": config.train_window_tokens,
            "seed": config.seed,
            "sampling_key": f"{config.seed}:train",
            "non_overlapping": True,
            "row_target": config.train_rows,
            "note": "matches M2.2/M2.3 train calibration sample settings; verified locally against M2.3 metadata",
        },
        "validation": validation_selected["metadata"],
        "validation_scoring_plan": {
            "window_tokens": config.eval_window_tokens,
            "stride_tokens": config.eval_stride_tokens,
            "window_count": len(plan.windows),
            "total_targets": plan.total_targets,
            "kl_positions_selected": min(config.kl_max_positions, plan.total_targets),
            "kl_selection_policy": "first min(kl_max_positions,total_targets) eligible targets in deterministic article/token order selected before scoring",
            "per_article_rule": "max(article_length-1,0); first window targets 1..end-1; later windows only unseen targets from previous exclusive end through new end-1; stop at article end",
            "padding_masked": True,
            "whole_article_separate": True,
        },
        "pad_token_id": int(train_prepared["pad_token_id"]),
        "pad_token_source": train_prepared["pad_token_source"],
    }
    setup_timings = {
        "revision_resolution_seconds": revision_seconds,
        "tokenizer_load_seconds": tokenizer_seconds,
        "dataset_load_tokenize_plan_seconds": data_seconds,
        "model_load_seconds": model_seconds,
        "setup_before_pipeline_seconds": time.perf_counter() - setup_started,
        "tokenizer_class": type(tokenizer).__name__,
        "software": software,
    }
    run_dir = create_run_directory(Path(run_root), "pythia_full_model_validation")
    result = run_full_model_pipeline(
        config=config,
        model=model,
        target_infos=target_infos,
        train_batches=train_batches,
        validation_articles=validation_selected["articles"],
        plan=plan,
        pad_token_id=int(train_prepared["pad_token_id"]),
        data_metadata=data_metadata,
        revisions=revisions,
        output_dir=run_dir,
        device=device,
        setup_timings=setup_timings,
        software=software,
        model_info=model_info,
    )
    result["run_id"] = run_dir.name
    result["revisions"] = revisions
    result["software"] = software
    return result


# ---------------------------------------------------------------------------
# Local analysis: paired whole-article bootstrap and run verification
# ---------------------------------------------------------------------------


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def analyze_per_article_rows(
    per_article_rows: Sequence[Mapping[str, Any]],
    *,
    variant_order: Sequence[str],
    dense_variant: str = DENSE_VARIANT,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    tolerance: float = RELATIVE_PPL_TOLERANCE,
) -> dict[str, Any]:
    """Recompute token-weighted metrics, paired bootstrap intervals and contrasts."""
    import numpy as np  # lazy optional dependency for local analysis

    if dense_variant not in variant_order:
        raise ValueError("dense variant must be in variant order")
    by_article: dict[str, dict[str, tuple[float, int]]] = {}
    article_order: list[str] = []
    for row in per_article_rows:
        article_id = str(row["article_id"])
        variant = str(row["variant"])
        nll_sum = float(row["nll_sum"])
        token_count = int(row["token_count"])
        if not math.isfinite(nll_sum) or token_count < 0:
            raise ValueError("non-finite or negative per-article entry")
        if article_id not in by_article:
            by_article[article_id] = {}
            article_order.append(article_id)
        if variant in by_article[article_id]:
            raise ValueError(f"duplicate article/variant {article_id}/{variant}")
        by_article[article_id][variant] = (nll_sum, token_count)
    n_articles = len(article_order)
    if n_articles == 0:
        raise ValueError("no articles in per_article_rows")
    sums = np.zeros((n_articles, len(variant_order)), dtype=np.float64)
    counts = np.zeros((n_articles, len(variant_order)), dtype=np.float64)
    for i, article_id in enumerate(article_order):
        for j, variant in enumerate(variant_order):
            if variant not in by_article[article_id]:
                raise ValueError(f"missing variant {variant} for article {article_id}")
            nll_sum, token_count = by_article[article_id][variant]
            sums[i, j] = nll_sum
            counts[i, j] = token_count
    for j in range(1, len(variant_order)):
        if not np.array_equal(counts[:, 0], counts[:, j]):
            raise ValueError("paired token counts differ across variants")
    article_counts = counts[:, 0]
    total_tokens = float(article_counts.sum())
    total_sums = sums.sum(axis=0)
    mean_nll = total_sums / max(1.0, total_tokens)
    dense_index = list(variant_order).index(dense_variant)
    dense_mean = float(mean_nll[dense_index])
    point: dict[str, Any] = {}
    for j, variant in enumerate(variant_order):
        m = float(mean_nll[j])
        rel = math.exp(m - dense_mean) - 1.0
        point[variant] = {
            "nll_sum": float(total_sums[j]),
            "token_count": int(total_tokens),
            "mean_nll_nats": m,
            "perplexity": math.exp(m),
            "delta_bits_per_token_vs_dense": (m - dense_mean) / math.log(2.0),
            "relative_perplexity_change_vs_dense": rel,
            "within_5pct_relative_perplexity_point": bool(rel <= tolerance),
        }
    rng = np.random.default_rng(int(seed))
    draw_indices = rng.integers(0, n_articles, size=(int(resamples), n_articles))
    draw_weights = np.zeros((int(resamples), n_articles), dtype=np.float64)
    rows_rep = np.repeat(np.arange(int(resamples)), n_articles)
    np.add.at(draw_weights, (rows_rep, draw_indices.ravel()), 1.0)
    draw_tokens = draw_weights @ article_counts
    if np.any(draw_tokens <= 0):
        raise ValueError("bootstrap draw has zero tokens")
    draw_sums = draw_weights @ sums
    draw_means = draw_sums / draw_tokens[:, None]
    intervals: dict[str, Any] = {}
    for j, variant in enumerate(variant_order):
        rel_draw = np.exp(draw_means[:, j] - draw_means[:, dense_index]) - 1.0
        low, high = np.percentile(rel_draw, [2.5, 97.5])
        intervals[variant] = {
            "relative_perplexity_change_vs_dense": {
                "point": point[variant]["relative_perplexity_change_vs_dense"],
                "ci95_low": float(low),
                "ci95_high": float(high),
                "within_5pct_point": point[variant][
                    "within_5pct_relative_perplexity_point"
                ],
                "within_5pct_interval": bool(float(high) <= tolerance),
                "tolerance": tolerance,
            }
        }
    # Main paired NLL contrasts (activation-aware minus truncated).
    contrast_pairs = []
    for rank in (1024, 1280, 1536):
        act = f"activation_aware_svd_r{rank}"
        trunc = f"truncated_svd_r{rank}"
        if act in variant_order and trunc in variant_order:
            contrast_pairs.append((act, trunc, f"activation_aware_minus_truncated_r{rank}"))
    if "activation_aware_svd_r1280" in variant_order and "truncated_svd_r1536" in variant_order:
        contrast_pairs.append(
            (
                "activation_aware_svd_r1280",
                "truncated_svd_r1536",
                "activation_aware_r1280_minus_truncated_r1536",
            )
        )
    contrasts: dict[str, Any] = {}
    for act, base, name in contrast_pairs:
        ai = list(variant_order).index(act)
        bi = list(variant_order).index(base)
        point_delta = float(mean_nll[ai] - mean_nll[bi])
        draw_delta = draw_means[:, ai] - draw_means[:, bi]
        low, high = np.percentile(draw_delta, [2.5, 97.5])
        contrasts[name] = {
            "activation_variant": act,
            "truncated_variant": base,
            "point_nll_delta_activation_minus_truncated": point_delta,
            "ci95_low": float(low),
            "ci95_high": float(high),
            "negative_favors_activation_aware": bool(float(high) < 0.0),
            "interval_crosses_zero": bool(float(low) <= 0.0 <= float(high)),
            "activation_relative_perplexity_vs_truncated_point": math.exp(point_delta) - 1.0,
        }
    return {
        "n_articles": n_articles,
        "article_ids": article_order,
        "article_token_counts": [int(value) for value in article_counts.tolist()],
        "total_tokens": int(total_tokens),
        "variant_order": list(variant_order),
        "dense_variant": dense_variant,
        "bootstrap": {
            "unit": "article",
            "paired_across_all_variants": True,
            "resamples": int(resamples),
            "seed": int(seed),
            "interval": "95% percentile",
            "ratio_recomputed_within_each_draw": True,
        },
        "points": point,
        "intervals": intervals,
        "contrasts": contrasts,
        "tolerance_relative_perplexity": float(tolerance),
    }


def verify_extracted_run(run_dir: Path | str) -> dict[str, Any]:
    """Verify compact archive contents, counts and local aggregate recomputation."""
    run_path = Path(run_dir)
    required = [
        "metadata.json",
        "article_summary.csv",
        "per_article_nll.csv",
        "variant_summary.csv",
        "kl_summary.csv",
        "kl_positions.csv",
        "factor_checks.csv",
        "factor_summary.csv",
        "moment_stats.csv",
        "factor_timings.csv",
        "validation_checks.csv",
        "layer_targets.csv",
    ]
    missing = [name for name in required if not (run_path / name).is_file()]
    if missing:
        raise PythiaFullModelError(f"extracted run is missing files: {missing}")
    metadata = json.loads((run_path / "metadata.json").read_text(encoding="utf-8"))
    articles = _load_csv_rows(run_path / "article_summary.csv")
    per_article = _load_csv_rows(run_path / "per_article_nll.csv")
    variant_rows = _load_csv_rows(run_path / "variant_summary.csv")
    kl_rows = _load_csv_rows(run_path / "kl_summary.csv")
    factor_checks = _load_csv_rows(run_path / "factor_checks.csv")
    moment_rows = _load_csv_rows(run_path / "moment_stats.csv")
    validation_checks = _load_csv_rows(run_path / "validation_checks.csv")
    variants = [row["variant"] for row in variant_rows]
    expected_variants = [
        spec["name"] for spec in metadata.get("scoring", {}).get("variants", [])
    ]
    if expected_variants and variants != expected_variants:
        raise PythiaFullModelError("variant order in variant_summary does not match metadata")
    expected_articles = int(metadata.get("counts", {}).get("validation_articles", 0))
    if expected_articles <= 0 or len(articles) != expected_articles:
        raise PythiaFullModelError("article summary count mismatch")
    if len(per_article) != expected_articles * len(variants):
        raise PythiaFullModelError("per-article row count mismatch")
    expected_factor_checks = int(metadata.get("counts", {}).get("factor_check_rows", 0))
    if len(factor_checks) != expected_factor_checks:
        raise PythiaFullModelError("factor check row count mismatch")
    if len(moment_rows) != int(metadata.get("counts", {}).get("layers", 0)):
        raise PythiaFullModelError("moment row count mismatch")
    for row in factor_checks:
        if row["passed"] not in ("true", "false"):
            raise PythiaFullModelError("factor check passed field invalid")
        for key in ("computed_value", "diagnostic_value", "tolerance"):
            if row[key] != "" and not math.isfinite(float(row[key])):
                raise PythiaFullModelError(f"non-finite factor check field {key}")
    for row in per_article:
        if not math.isfinite(float(row["nll_sum"])) or int(row["token_count"]) < 0:
            raise PythiaFullModelError("non-finite per-article NLL/count")
    analysis = analyze_per_article_rows(
        per_article,
        variant_order=variants,
        dense_variant=DENSE_VARIANT,
        resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    remote_by_variant = {row["variant"]: row for row in variant_rows}
    recomputed_mismatches: list[str] = []
    for variant in variants:
        remote = remote_by_variant[variant]
        local = analysis["points"][variant]
        for remote_key, local_key in (
            ("nll_sum", "nll_sum"),
            ("token_count", "token_count"),
            ("mean_nll_nats", "mean_nll_nats"),
            ("perplexity", "perplexity"),
            ("delta_bits_per_token_vs_dense", "delta_bits_per_token_vs_dense"),
            ("relative_perplexity_change_vs_dense", "relative_perplexity_change_vs_dense"),
        ):
            if abs(float(remote[remote_key]) - float(local[local_key])) > 1e-8 * max(
                1.0, abs(float(remote[remote_key]))
            ):
                recomputed_mismatches.append(f"{variant}/{remote_key}")
    if recomputed_mismatches:
        raise PythiaFullModelError(
            f"remote variant summary differs from local recomputation: {recomputed_mismatches}"
        )
    dense_self_kl = next(
        (row for row in kl_rows if row["variant"] == DENSE_VARIANT), None
    )
    if dense_self_kl is None:
        raise PythiaFullModelError("dense KL row missing")
    if float(dense_self_kl["mean_forward_kl_nats"]) > DENSE_SELF_KL_TOL:
        raise PythiaFullModelError("dense self-KL exceeds tolerance in extracted run")
    failed_validation = [row for row in validation_checks if row["passed"] != "true"]
    if failed_validation:
        raise PythiaFullModelError(f"validation checks failed: {failed_validation}")
    return {
        "verified": True,
        "run_dir": str(run_path),
        "variants": variants,
        "article_count": len(articles),
        "total_tokens": analysis["total_tokens"],
        "factor_checks_total": len(factor_checks),
        "factor_checks_passed": sum(1 for row in factor_checks if row["passed"] == "true"),
        "validation_checks_total": len(validation_checks),
        "validation_checks_passed": sum(
            1 for row in validation_checks if row["passed"] == "true"
        ),
        "analysis": analysis,
    }
