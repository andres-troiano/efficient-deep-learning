"""M2.7 final held-out WikiText-2 Raw test evaluation for Pythia-1B.

Prespecified six-condition teacher-forced evaluation matching the M2.4 quality
path (train-only calibration/factors, top-level article parser, 1024/512
windows, pretrained head, FP32 log-probabilities, FP64 NLL accumulation,
paired whole-article bootstrap). Test rows are loaded only after calibration,
factor construction and train-only preflight checks are recorded.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import pythia_full_model as fm
from . import pythia_layers as pl
from . import pythia_projection as pp
from . import pythia_validation_sensitivity as sv
from .benchmark_results import create_run_directory, write_json

PINNED_MODEL_REVISION = fm.PINNED_MODEL_REVISION
PINNED_DATASET_REVISION = fm.PINNED_DATASET_REVISION
DEFAULT_TEST_SPLIT = "test"
DEFAULT_PARTIAL_LAYERS = tuple(range(8))
DEFAULT_BOOTSTRAP_RESAMPLES = 5000
DEFAULT_BOOTSTRAP_SEED = 2027
DEFAULT_RELATIVE_PPL_TOLERANCE = 0.05
DEFAULT_EXPECTED_EXCLUSIONS = 0
M23_METADATA_RELATIVE_PATH = fm.M23_METADATA_RELATIVE_PATH
M24_RUN_SUBPATH = sv.M24_RUN_SUBPATH
M25_RUN_SUBPATH = Path(
    "artifacts/modal_pythia_sensitivity_runs/20270101T234923Z_modal_a10_pythia_sensitivity_08be5fa4"
)
M26_RUN_SUBPATH = Path(
    "artifacts/modal_pythia_h4_timing_runs/"
    "20270102T014335Z_modal_a10_pythia_h4_timing_95e74fdd"
)
RELEASE_TABLE_FIELDS = [
    "condition_id",
    "method",
    "rank",
    "alpha",
    "replaced_layer_count",
    "replaced_layers",
    "selected_on_validation",
    "static_bf16_savings_mib",
    "test_total_nll",
    "test_total_targets",
    "test_mean_nll_nats",
    "test_perplexity",
    "test_extra_bits_per_token_vs_dense",
    "test_percent_ppl_change_vs_dense",
    "test_percent_ppl_ci95_low",
    "test_percent_ppl_ci95_high",
    "test_point_within_5pct_ppl",
    "test_interval_status_5pct_ppl",
    "validation_source",
    "validation_percent_ppl_change_vs_dense",
    "validation_percent_ppl_ci95_low",
    "validation_percent_ppl_ci95_high",
    "m26_validation_prompt_wall_speedup_batch1",
    "m26_validation_prompt_wall_speedup_batch1_ci95_low",
    "m26_validation_prompt_wall_speedup_batch1_ci95_high",
    "m26_validation_prompt_wall_speedup_batch8",
    "m26_validation_prompt_wall_speedup_batch8_ci95_low",
    "m26_validation_prompt_wall_speedup_batch8_ci95_high",
    "timing_evidence_label",
]

PER_ARTICLE_FIELDS = [
    "condition_id",
    "article_index",
    "article_id",
    "target_count",
    "nll_sum",
]


class PythiaHeldoutError(RuntimeError):
    """Explicit failure for M2.7 held-out configuration, data or scoring."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class HeldoutConfig:
    base: fm.FullModelConfig
    partial_layers: tuple[int, ...] = DEFAULT_PARTIAL_LAYERS
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED
    relative_ppl_tolerance: float = DEFAULT_RELATIVE_PPL_TOLERANCE
    test_split: str = DEFAULT_TEST_SPLIT
    expected_test_articles: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.base, fm.FullModelConfig):
            raise ValueError("base must be a FullModelConfig")
        ranks = tuple(int(r) for r in self.base.ranks)
        if len(ranks) != 2 or ranks[0] >= ranks[1]:
            raise ValueError("M2.7 requires two ascending ranks [lower, upper]")
        if tuple(self.base.methods) != ("truncated_svd", "activation_aware_svd"):
            raise ValueError("M2.7 fixed grid requires truncated_svd and activation_aware_svd")
        if not math.isfinite(float(self.base.alpha)) or float(self.base.alpha) <= 0.0:
            raise ValueError("alpha must be positive")
        if self.test_split != "test":
            raise ValueError("M2.7 must evaluate the explicit test split")
        for name in ("bootstrap_resamples", "bootstrap_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.bootstrap_resamples <= 0:
            raise ValueError("bootstrap_resamples must be positive")
        partial = tuple(int(v) for v in self.partial_layers)
        if not partial or len(set(partial)) != len(partial):
            raise ValueError("partial_layers must be non-empty unique")
        indices = tuple(int(v) for v in self.base.layer_indices)
        if any(v not in indices for v in partial):
            raise ValueError("partial_layers must be a subset of base.layer_indices")
        normalized = tuple(v for v in indices if v in set(partial))
        object.__setattr__(self, "partial_layers", normalized)
        if not math.isfinite(float(self.relative_ppl_tolerance)) or self.relative_ppl_tolerance <= 0:
            raise ValueError("relative_ppl_tolerance must be positive")
        if self.expected_test_articles is not None:
            if isinstance(self.expected_test_articles, bool) or not isinstance(
                self.expected_test_articles, int
            ) or self.expected_test_articles < 0:
                raise ValueError("expected_test_articles must be a nonnegative integer or None")

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["base"] = self.base.as_dict()
        payload["partial_layers"] = list(self.partial_layers)
        return payload


def default_heldout_config(
    *,
    device: str = "cuda",
    base_overrides: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> HeldoutConfig:
    kwargs: dict[str, Any] = dict(
        device=device,
        ranks=(1024, 1536),
        methods=("truncated_svd", "activation_aware_svd"),
        alpha=1e-3,
        seed=2027,
        train_rows=32768,
        train_window_tokens=512,
        expected_validation_articles=60,
        expected_exclusions=DEFAULT_EXPECTED_EXCLUSIONS,
        excluded_validation_article_ids=(),
        eval_window_tokens=1024,
        eval_stride_tokens=512,
        eval_batch_windows=4,
        head_position_chunk=256,
        model_check_tokens=64,
        train_batch_windows=4,
        cpu_threads=2,
        load_dtype="bfloat16",
    )
    if base_overrides:
        kwargs.update(dict(base_overrides))
    base = fm.full_model_config(**kwargs)
    return HeldoutConfig(base=base, **overrides)


def condition_specs(config: HeldoutConfig) -> list[dict[str, Any]]:
    lower_rank, upper_rank = [int(r) for r in config.base.ranks]
    all_layers = tuple(int(v) for v in config.base.layer_indices)
    partial = tuple(int(v) for v in config.partial_layers)
    partial_tag = f"layers{partial[0]}_{partial[-1]}"
    return [
        {
            "condition_id": fm.DENSE_VARIANT,
            "method": "dense",
            "rank": None,
            "alpha": None,
            "replaced_layers": (),
            "selected_on_validation": False,
            "label": "Dense BF16",
        },
        {
            "condition_id": f"activation_aware_svd_r{lower_rank}",
            "method": "activation_aware_svd",
            "rank": lower_rank,
            "alpha": float(config.base.alpha),
            "replaced_layers": all_layers,
            "selected_on_validation": False,
            "label": f"Activation-aware SVD r={lower_rank} all 16",
        },
        {
            "condition_id": f"truncated_svd_r{lower_rank}",
            "method": "truncated_svd",
            "rank": lower_rank,
            "alpha": None,
            "replaced_layers": all_layers,
            "selected_on_validation": False,
            "label": f"Truncated SVD r={lower_rank} all 16",
        },
        {
            "condition_id": f"activation_aware_svd_r{upper_rank}",
            "method": "activation_aware_svd",
            "rank": upper_rank,
            "alpha": float(config.base.alpha),
            "replaced_layers": all_layers,
            "selected_on_validation": False,
            "label": f"Activation-aware SVD r={upper_rank} all 16",
        },
        {
            "condition_id": f"truncated_svd_r{upper_rank}",
            "method": "truncated_svd",
            "rank": upper_rank,
            "alpha": None,
            "replaced_layers": all_layers,
            "selected_on_validation": False,
            "label": f"Truncated SVD r={upper_rank} all 16",
        },
        {
            "condition_id": f"activation_aware_svd_r{upper_rank}_{partial_tag}",
            "method": "activation_aware_svd",
            "rank": upper_rank,
            "alpha": float(config.base.alpha),
            "replaced_layers": partial,
            "selected_on_validation": True,
            "label": f"Activation-aware SVD r={upper_rank} {partial_tag} (selected on M2.5 validation; exploratory)",
        },
    ]


def static_weight_savings(config: HeldoutConfig, spec: Mapping[str, Any]) -> dict[str, Any]:
    k = config.base.expected_in_features
    n = config.base.expected_out_features
    replaced = tuple(spec.get("replaced_layers") or ())
    rank = spec.get("rank")
    if spec.get("method") == "dense" or rank is None or not replaced:
        dense_bytes = factor_bytes = savings = 0
    else:
        dense_per = k * n * 2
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
        "note": "static BF16 weight matrices only; unchanged biases excluded; not allocator peaks",
    }


def build_analysis_plan(
    config: HeldoutConfig,
    *,
    revisions: Mapping[str, Any] | None = None,
    software: Mapping[str, Any] | None = None,
    model_info: Mapping[str, Any] | None = None,
    validation_evidence_paths: Mapping[str, str] | None = None,
    timing_evidence_paths: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    specs = condition_specs(config)
    lower_rank, upper_rank = [int(r) for r in config.base.ranks]
    return {
        "plan_kind": "m2_7_pythia_heldout_fixed_analysis_plan",
        "recorded_utc": _now_utc(),
        "recorded_before_test_download": True,
        "test_values_unseen_at_recording": True,
        "conditions": [
            {
                **spec,
                "replaced_layers": list(spec["replaced_layers"]),
                **static_weight_savings(config, spec),
            }
            for spec in specs
        ],
        "condition_count": len(specs),
        "definitions": {
            "mean_nll": "L_variant = total_nll_variant / total_eligible_targets (weighted; no averaging of window/article perplexities)",
            "perplexity": "exp(L_variant)",
            "extra_bits_per_token_vs_dense": "(L_variant - L_dense) / ln(2)",
            "percent_perplexity_change_vs_dense": "100 * expm1(L_variant - L_dense)",
            "h3_primary_contrast": "L_activation_aware - L_truncated in nats/token; negative favors activation-aware; reported separately for each prespecified rank without pooling",
            "candidate_threshold": "+5% relative PPL vs dense; point and 95% interval status (completely_below / crossing / completely_above)",
        },
        "h3_primary_contrasts": [
            {
                "rank": lower_rank,
                "activation_aware": f"activation_aware_svd_r{lower_rank}",
                "truncated": f"truncated_svd_r{lower_rank}",
                "contrast": f"activation_aware_minus_truncated_r{lower_rank}",
            },
            {
                "rank": upper_rank,
                "activation_aware": f"activation_aware_svd_r{upper_rank}",
                "truncated": f"truncated_svd_r{upper_rank}",
                "contrast": f"activation_aware_minus_truncated_r{upper_rank}",
            },
        ],
        "secondary_candidate": {
            "condition_id": f"activation_aware_svd_r{upper_rank}_layers{config.partial_layers[0]}_{config.partial_layers[-1]}",
            "selected_on": "M2.5 validation screening (exploratory selection on reused validation, not test)",
            "threshold": "+5% relative perplexity vs dense",
            "blocks_8_15": "dense unchanged",
        },
        "precision": {
            "model_dtype": "torch.bfloat16",
            "factor_construction_dtype": "float32",
            "cached_factor_dtype": "torch.bfloat16",
            "teacher_forcing_use_cache": False,
            "head": "pretrained causal LM vocabulary head",
            "log_probability_dtype": "FP32 full-vocabulary log_softmax",
            "nll_accumulation_dtype": "FP64 sums",
            "bias_placement": "original bias only after the second linear map; no intermediate activation; GELU unchanged",
            "attention_backend_policy": "M2.4 loader call reused without overriding attention implementation; actual backend recorded at runtime and any difference from M2.6 eager generation documented",
        },
        "scoring": {
            "test_split": config.test_split,
            "explicit_parquet_test_only_after_pretest_checks": True,
            "all_test_articles_included": True,
            "no_exclusion_by_outcome_or_length": True,
            "parser": "existing M2.4 top-level article parser pp.iter_wikitext_articles and tokenizer add_special_tokens=False",
            "no_cross_article_context": True,
            "window_tokens": int(config.base.eval_window_tokens),
            "stride_tokens": int(config.base.eval_stride_tokens),
            "padding_masked_by_position": True,
            "target_alignment": "each eligible next token scored once; first target token position 1; exact max(article_length-1,0) targets per article",
            "identical_target_sets_all_conditions": True,
            "no_kl_study": True,
            "batch_windows": int(config.base.eval_batch_windows),
            "head_position_chunk": int(config.base.head_position_chunk),
        },
        "calibration": {
            "split": "train",
            "train_rows": int(config.base.train_rows),
            "seed": int(config.base.seed),
            "train_window_tokens": int(config.base.train_window_tokens),
            "train_batch_windows": int(config.base.train_batch_windows),
            "one_shared_dense_pass_per_batch": True,
            "uncentered_train_moments": True,
            "fp32_decomposition": True,
            "svd_count": 2 * len(config.base.layer_indices),
            "reused_across_conditions": True,
            "no_test_inputs_in_calibration_or_fitting": True,
        },
        "bootstrap": {
            "resamples": int(config.bootstrap_resamples),
            "seed": int(config.bootstrap_seed),
            "unit": "whole articles",
            "paired_across_all_six_conditions": True,
            "same_article_draws_all_conditions": True,
            "recompute_ratios_of_sums_per_draw": True,
            "interval": "95% percentile marginal intervals",
            "not_independent_model_or_hardware_runs": True,
        },
        "validation_quality_source": dict(
            validation_evidence_paths
            or {
                "M2.4": str(M24_RUN_SUBPATH),
                "M2.5": str(M25_RUN_SUBPATH),
                "note": "saved validation evidence; kept distinct from test columns",
            }
        ),
        "timing_evidence_source": dict(
            timing_evidence_paths
            or {
                "M2.6": str(M26_RUN_SUBPATH),
                "label": "M2.6 validation-prompt timing (not test timing)",
                "note": "paired generated-request wall speedups reused as separate column only",
            }
        ),
        "revisions": dict(revisions or {}),
        "software": dict(software or {}),
        "model": dict(model_info or {}),
    }


def load_explicit_parquet_split(
    config: fm.FullModelConfig,
    revisions: Mapping[str, Any],
    split_name: str,
    *,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    hub_api: Any = None,
    download_fn: Callable[..., Any] | None = None,
    parquet_loader: Callable[[Mapping[str, Sequence[str]]], Any] | None = None,
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Load exactly one configured split (train or test) from explicit Parquet files."""
    if split_name not in ("train", "test"):
        raise PythiaHeldoutError(f"M2.7 only permits explicit train/test splits, got {split_name!r}")
    dataset_info = revisions["dataset"]
    requested_revision = str(dataset_info["resolved_revision"])
    if dataset_loader is not None:
        rows = list(
            dataset_loader(
                dataset_info["repo_id"],
                dataset_info["config_name"],
                split=split_name,
                revision=requested_revision,
            )
        )
        metadata = {
            "mode": "injected_dataset_loader",
            "split_name": split_name,
            "dataset_repo_id": dataset_info["repo_id"],
            "config_name": dataset_info["config_name"],
            "revision": requested_revision,
            "splits_loaded": [split_name],
            "test_split_loaded": split_name == "test",
            "validation_split_loaded": split_name == "validation",
            "selected_relative_files": {},
            "row_count": len(rows),
        }
        return rows, metadata
    huggingface_hub = None
    datasets_module = None
    if hub_api is None or download_fn is None:
        try:
            import huggingface_hub as _hf
        except ImportError as exc:  # pragma: no cover - remote extra
            raise PythiaHeldoutError("huggingface_hub is required") from exc
        huggingface_hub = _hf
    if parquet_loader is None:
        try:
            import datasets as _datasets
        except ImportError as exc:  # pragma: no cover - remote extra
            raise PythiaHeldoutError("datasets is required") from exc
        datasets_module = _datasets
    api = hub_api if hub_api is not None else huggingface_hub.HfApi()
    download = download_fn if download_fn is not None else huggingface_hub.hf_hub_download
    repo_files = list(
        api.list_repo_files(
            dataset_info["repo_id"],
            repo_type="dataset",
            revision=requested_revision,
        )
    )
    selected_files = pp._select_split_parquet_files(
        repo_files, config.dataset_config_name, split_name
    )
    expected_prefix = f"{config.dataset_config_name}/{split_name}"
    for filename in selected_files:
        if not filename.startswith(expected_prefix):
            raise PythiaHeldoutError(f"selected file {filename!r} outside split prefix {expected_prefix!r}")
    downloaded_paths = [
        str(
            download(
                repo_id=dataset_info["repo_id"],
                filename=filename,
                repo_type="dataset",
                revision=requested_revision,
            )
        )
        for filename in selected_files
    ]
    if parquet_loader is None:
        loaded = datasets_module.load_dataset(
            "parquet", data_files={split_name: downloaded_paths}
        )
        rows = list(loaded[split_name])
    else:
        rows = list(parquet_loader({split_name: downloaded_paths})[split_name])
    metadata = {
        "mode": "explicit_parquet",
        "split_name": split_name,
        "dataset_repo_id": dataset_info["repo_id"],
        "config_name": dataset_info["config_name"],
        "revision": requested_revision,
        "splits_loaded": [split_name],
        "test_split_loaded": split_name == "test",
        "validation_split_loaded": split_name == "validation",
        "selected_relative_files": {split_name: list(selected_files)},
        "row_count": len(rows),
    }
    return rows, metadata


def tokenize_train_fixed_articles(
    train_rows: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_sequences: int = 2,
) -> list[fm.ValidationArticle]:
    """Tokenize fixed train-only preflight articles (never test rows)."""
    selected: list[fm.ValidationArticle] = []
    for article in pp.iter_wikitext_articles(train_rows):
        encoded = tokenizer.encode(article.text, add_special_tokens=False)
        if len(encoded) < 2:
            continue
        selected.append(
            fm.ValidationArticle(
                article_index=len(selected),
                article_id=article.article_id,
                tokens=tuple(int(token) for token in encoded),
            )
        )
        if len(selected) >= max_sequences:
            break
    if not selected:
        raise PythiaHeldoutError("no usable train-only preflight articles")
    return selected


def tokenize_all_test_articles(
    test_rows: Iterable[Mapping[str, Any]],
    tokenizer: Any,
) -> tuple[list[fm.ValidationArticle], dict[str, Any]]:
    """Parse and tokenize every top-level test article without outcome/length exclusion."""
    parsed = list(pp.iter_wikitext_articles(test_rows))
    articles: list[fm.ValidationArticle] = []
    for article in parsed:
        encoded = tokenizer.encode(article.text, add_special_tokens=False)
        articles.append(
            fm.ValidationArticle(
                article_index=len(articles),
                article_id=article.article_id,
                tokens=tuple(int(token) for token in encoded),
            )
        )
    if not articles:
        raise PythiaHeldoutError("test split produced no top-level articles")
    ids = [article.article_id for article in articles]
    if len(set(ids)) != len(ids):
        raise PythiaHeldoutError("test article IDs are not unique")
    lengths = [article.length for article in articles]
    total_targets = sum(max(length - 1, 0) for length in lengths)
    metadata = {
        "article_count": len(articles),
        "token_count": int(sum(lengths)),
        "total_eligible_targets": int(total_targets),
        "length_min": int(min(lengths)),
        "length_max": int(max(lengths)),
        "length_mean": float(sum(lengths) / len(lengths)),
        "zero_length_articles": int(sum(1 for length in lengths if length == 0)),
        "one_token_articles": int(sum(1 for length in lengths if length == 1)),
        "length_lt_2_articles": int(sum(1 for length in lengths if length < 2)),
        "per_article_target_counts": [
            {"article_index": article.article_index, "article_id": article.article_id, "target_count": max(article.length - 1, 0)}
            for article in articles
        ],
        "excluded_by_outcome_or_length": False,
        "parser": "pp.iter_wikitext_articles top-level articles",
        "tokenizer_add_special_tokens": False,
        "text_returned": False,
    }
    return articles, metadata


def _write_csv_rows(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out: dict[str, Any] = {}
            for key in fieldnames:
                value = row.get(key)
                if key == "nll_sum" and isinstance(value, (int, float)):
                    out[key] = f"{float(value):.17g}"
                elif isinstance(value, bool):
                    out[key] = "true" if value else "false"
                elif isinstance(value, float):
                    out[key] = f"{value:.12g}"
                elif value is None:
                    out[key] = ""
                else:
                    out[key] = value
            writer.writerow(out)


def _append_per_article_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_ARTICLE_FIELDS, lineterminator="\n")
        if write_header:
            writer.writeheader()
        for row in rows:
            out = {
                "condition_id": row["condition_id"],
                "article_index": int(row["article_index"]),
                "article_id": row["article_id"],
                "target_count": int(row["target_count"]),
                "nll_sum": f"{float(row['nll_sum']):.17g}",
            }
            writer.writerow(out)
        handle.flush()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def analyze_heldout_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    condition_ids: Sequence[str],
    dense_id: str = fm.DENSE_VARIANT,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    tolerance: float = DEFAULT_RELATIVE_PPL_TOLERANCE,
) -> dict[str, Any]:
    """Recompute weighted NLL/PPL, paired bootstrap intervals and H3 contrasts."""
    import numpy as np

    conditions = list(condition_ids)
    if dense_id not in conditions:
        raise PythiaHeldoutError("dense condition missing")
    by_article: dict[str, dict[str, tuple[float, int]]] = {}
    article_order: list[str] = []
    article_indices: dict[str, int] = {}
    for row in rows:
        cid = str(row.get("condition_id", row.get("variant")))
        if cid not in conditions:
            raise PythiaHeldoutError(f"unexpected condition {cid!r}")
        aid = str(row["article_id"])
        nll = float(row["nll_sum"])
        count = int(row.get("target_count", row.get("token_count")))
        if not math.isfinite(nll) or count < 0:
            raise PythiaHeldoutError("invalid per-article NLL/count")
        if aid not in by_article:
            by_article[aid] = {}
            article_order.append(aid)
            article_indices[aid] = int(row["article_index"])
        if cid in by_article[aid]:
            raise PythiaHeldoutError(f"duplicate article/condition {aid}/{cid}")
        by_article[aid][cid] = (nll, count)
    n_articles = len(article_order)
    if n_articles == 0:
        raise PythiaHeldoutError("no articles")
    sums = np.zeros((n_articles, len(conditions)), dtype=np.float64)
    counts = np.zeros((n_articles, len(conditions)), dtype=np.float64)
    for i, aid in enumerate(article_order):
        for j, cid in enumerate(conditions):
            if cid not in by_article[aid]:
                raise PythiaHeldoutError(f"missing condition {cid} for article {aid}")
            sums[i, j], counts[i, j] = by_article[aid][cid]
    for j in range(1, len(conditions)):
        if not np.array_equal(counts[:, 0], counts[:, j]):
            raise PythiaHeldoutError("paired target counts differ across conditions")
    article_counts = counts[:, 0]
    total_tokens = float(article_counts.sum())
    if total_tokens <= 0:
        raise PythiaHeldoutError("zero total tokens")
    total_sums = sums.sum(axis=0)
    mean_nll = total_sums / total_tokens
    dense_index = conditions.index(dense_id)
    dense_mean = float(mean_nll[dense_index])
    rng = np.random.default_rng(int(seed))
    draw_indices = rng.integers(0, n_articles, size=(int(resamples), n_articles))
    draw_weights = np.zeros((int(resamples), n_articles), dtype=np.float64)
    rows_rep = np.repeat(np.arange(int(resamples)), n_articles)
    np.add.at(draw_weights, (rows_rep, draw_indices.ravel()), 1.0)
    draw_tokens = draw_weights @ article_counts
    if np.any(draw_tokens <= 0):
        raise PythiaHeldoutError("bootstrap draw has zero tokens")
    draw_means = (draw_weights @ sums) / draw_tokens[:, None]
    draw_dense = draw_means[:, dense_index]
    draw_percent = 100.0 * np.expm1(draw_means - draw_dense[:, None])
    draw_extra_bits = (draw_means - draw_dense[:, None]) / math.log(2.0)
    threshold_percent = 100.0 * float(tolerance)
    points: dict[str, Any] = {}
    intervals: dict[str, Any] = {}
    tolerance_table: dict[str, Any] = {}
    for j, cid in enumerate(conditions):
        m = float(mean_nll[j])
        relative = math.expm1(m - dense_mean)
        percent = 100.0 * relative
        bits = (m - dense_mean) / math.log(2.0)
        points[cid] = {
            "nll_sum": float(total_sums[j]),
            "token_count": int(total_tokens),
            "mean_nll_nats": m,
            "perplexity": math.exp(m),
            "extra_bits_per_token_vs_dense": bits,
            "relative_perplexity_change_vs_dense": relative,
            "percent_perplexity_change_vs_dense": percent,
            "point_within_5pct_ppl": bool(percent <= threshold_percent),
        }
        nll_low, nll_high = np.percentile(draw_means[:, j], [2.5, 97.5])
        bits_low, bits_high = np.percentile(draw_extra_bits[:, j], [2.5, 97.5])
        pct_low, pct_high = np.percentile(draw_percent[:, j], [2.5, 97.5])
        intervals[cid] = {
            "mean_nll_nats": {"ci95_low": float(nll_low), "ci95_high": float(nll_high)},
            "extra_bits_per_token_vs_dense": {"ci95_low": float(bits_low), "ci95_high": float(bits_high)},
            "percent_perplexity_change_vs_dense": {
                "ci95_low": float(pct_low),
                "ci95_high": float(pct_high),
            },
        }
        if float(pct_high) <= threshold_percent:
            status = "completely_below"
        elif float(pct_low) > threshold_percent:
            status = "completely_above"
        else:
            status = "crossing"
        tolerance_table[cid] = {
            "point_percent_ppl_vs_dense": percent,
            "ci95_low_percent": float(pct_low),
            "ci95_high_percent": float(pct_high),
            "tolerance_percent": threshold_percent,
            "point_within_tolerance": bool(percent <= threshold_percent),
            "interval_status": status,
            "interval_completely_below_tolerance": status == "completely_below",
        }
    contrasts: dict[str, Any] = {}
    import re

    rank_candidates = sorted(
        {
            int(match.group(1))
            for cid in conditions
            for pattern in (r"^activation_aware_svd_r(\d+)$", r"^truncated_svd_r(\d+)$")
            for match in [re.match(pattern, cid)]
            if match is not None
        }
    )
    ranks = [
        rank
        for rank in rank_candidates
        if f"activation_aware_svd_r{rank}" in conditions
        and f"truncated_svd_r{rank}" in conditions
    ]
    for rank in ranks:
        act = f"activation_aware_svd_r{rank}"
        trunc = f"truncated_svd_r{rank}"
        ai = conditions.index(act)
        ti = conditions.index(trunc)
        point_delta = float(mean_nll[ai] - mean_nll[ti])
        draw_delta = draw_means[:, ai] - draw_means[:, ti]
        low, high = np.percentile(draw_delta, [2.5, 97.5])
        contrasts[f"activation_aware_minus_truncated_r{rank}"] = {
            "rank": rank,
            "activation_variant": act,
            "truncated_variant": trunc,
            "point_nll_delta_activation_minus_truncated": point_delta,
            "ci95_low": float(low),
            "ci95_high": float(high),
            "negative_favors_activation_aware": bool(float(high) < 0.0),
            "interval_crosses_zero": bool(float(low) <= 0.0 <= float(high)),
            "relative_perplexity_activation_vs_truncated_point": math.expm1(point_delta),
            "percent_perplexity_activation_vs_truncated_point": 100.0 * math.expm1(point_delta),
        }
    return {
        "n_articles": n_articles,
        "article_ids": article_order,
        "article_indices": [article_indices[aid] for aid in article_order],
        "article_token_counts": [int(value) for value in article_counts.tolist()],
        "total_tokens": int(total_tokens),
        "condition_order": conditions,
        "dense_condition": dense_id,
        "bootstrap": {
            "unit": "whole articles",
            "paired_across_all_equal_conditions": True,
            "resamples": int(resamples),
            "seed": int(seed),
            "interval": "95% percentile",
            "ratio_recomputed_within_each_draw": True,
        },
        "points": points,
        "intervals": intervals,
        "tolerance_table": tolerance_table,
        "contrasts": contrasts,
        "relative_ppl_tolerance": float(tolerance),
    }


def run_heldout_pipeline(
    *,
    config: HeldoutConfig,
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    test_articles: Sequence[fm.ValidationArticle],
    plan: fm.ScoringPlan,
    factor_bank: Mapping[tuple[str, int], Sequence[tuple[Any, Any]]],
    baseline_logits: Any,
    fixed_input_ids: Any,
    fixed_attention_mask: Any,
    pad_token_id: int,
    output_dir: Path | str,
    device: str,
    revisions: Mapping[str, Any] | None = None,
    software: Mapping[str, Any] | None = None,
    model_info: Mapping[str, Any] | None = None,
    data_metadata: Mapping[str, Any] | None = None,
    setup_timings: Mapping[str, Any] | None = None,
    analysis_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    started = time.perf_counter()
    run_path = Path(output_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    precision = pp._configure_precision(torch, config.base.cpu_threads, device)
    if bool(model.training):
        raise PythiaHeldoutError("model must be eval")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise PythiaHeldoutError("model parameters must not require gradients")
    backbone, backbone_attribute = fm.get_backbone(model)
    head, head_attribute = fm.get_lm_head(model)
    specs = condition_specs(config)
    specs_by_id = {spec["condition_id"]: spec for spec in specs}
    layer_indices = tuple(int(v) for v in config.base.layer_indices)
    if len(target_infos) != len(layer_indices):
        raise PythiaHeldoutError("target info count mismatch")
    expected_counts = [int(article.eligible_target_count) for article in plan.articles]
    article_ids = [article.article_id for article in plan.articles]
    if article_ids != [a.article_id for a in test_articles]:
        raise PythiaHeldoutError("plan articles do not match test articles")
    expected_total_targets = sum(expected_counts)
    if plan.total_targets != expected_total_targets:
        raise PythiaHeldoutError("plan total targets mismatch")
    for article, count in zip(test_articles, expected_counts):
        if count != max(article.length - 1, 0):
            raise PythiaHeldoutError(f"article {article.article_id} target count mismatch")
    plan_metadata = {
        "article_count": len(plan.articles),
        "window_count": len(plan.windows),
        "total_targets": int(plan.total_targets),
        "window_tokens": int(plan.window_tokens),
        "stride_tokens": int(plan.stride_tokens),
        "article_target_counts": [
            {"article_index": article.article_index, "article_id": article.article_id, "target_count": int(article.eligible_target_count)}
            for article in plan.articles
        ],
        "exact_max_length_minus_1_per_article": True,
        "no_cross_article_context": True,
        "padding_masked_by_position": True,
    }
    condition_manifest_rows = []
    for spec in specs:
        savings = static_weight_savings(config, spec)
        condition_manifest_rows.append(
            {
                "condition_id": spec["condition_id"],
                "method": spec["method"],
                "rank": spec["rank"],
                "alpha": spec["alpha"],
                "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
                "replaced_layer_count": len(spec["replaced_layers"]),
                "selected_on_validation": spec["selected_on_validation"],
                "label": spec["label"],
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
    _write_csv_rows(
        run_path / "condition_manifest.csv",
        list(condition_manifest_rows[0].keys()),
        condition_manifest_rows,
    )
    _write_json(
        run_path / "analysis_plan.json",
        dict(analysis_plan)
        if analysis_plan is not None
        else build_analysis_plan(config, revisions=revisions, software=software, model_info=model_info),
    )
    validation_checks: list[dict[str, Any]] = []
    per_article_rows: list[dict[str, Any]] = []
    condition_results: dict[str, dict[str, Any]] = {}
    condition_checks: dict[str, Any] = {}
    per_article_path = run_path / "per_article_results.csv"
    if per_article_path.exists():
        per_article_path.unlink()

    def write_progress(completed: list[str], stage: str) -> None:
        _write_json(
            run_path / "run_progress.json",
            {
                "stage": stage,
                "status": "in_progress",
                "updated_utc": _now_utc(),
                "completed_conditions": completed,
                "per_article_rows": len(per_article_rows),
                "test_scoring_started": True,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
    write_progress([], "test_scoring_started")
    for spec in specs:
        cid = str(spec["condition_id"])
        method = str(spec["method"])
        rank = spec.get("rank")
        replaced_layers = tuple(int(v) for v in spec["replaced_layers"])
        install_info = None
        install_checks: dict[str, Any] = {}
        restore_checks: dict[str, Any] = {}
        hook_handles: list[Any] = []
        call_counts: list[int] = [0] * len(layer_indices)
        try:
            if method == "dense":
                if any(fm.is_factored_linear(module) for module in model.modules()):
                    raise PythiaHeldoutError("dense condition found factored modules")
                install_checks = {
                    "replaced_count": 0,
                    "expected_replaced_count": 0,
                    "factored_module_count": 0,
                    "replaced_layer_indices": [],
                    "all_replacements_bfloat16": True,
                    "bias_preserved_after_second_linear_only": True,
                }
            else:
                factors_list = factor_bank[(method, int(rank))]
                factors_by_layer: dict[int, tuple[Any, Any]] = {}
                for layer_index in replaced_layers:
                    pos = layer_indices.index(layer_index)
                    pair = factors_list[pos]
                    if pair is None:
                        raise PythiaHeldoutError(f"missing factors {cid} layer {layer_index}")
                    factors_by_layer[layer_index] = pair
                install_info = sv.install_subset_variant(
                    model,
                    target_infos,
                    factors_by_layer,
                    replaced_layers=replaced_layers,
                    method=method,
                    rank=int(rank),
                    condition_id=cid,
                    require_bfloat16=True,
                )
                expected_order = [l for l in layer_indices if l in set(replaced_layers)]
                if install_info["replaced_layer_indices"] != expected_order:
                    raise PythiaHeldoutError(f"replacement ordering mismatch for {cid}")
                info_by_layer = {int(info["layer_index"]): info for info in target_infos}
                bias_ok = True
                attr_ok = True
                for replacement_index, (replacement, original_tuple) in enumerate(
                    zip(install_info["replacements"], install_info["originals"])
                ):
                    original = original_tuple[2]
                    if replacement.bias is not original.bias:
                        bias_ok = False
                    if int(replacement.layer_index) != int(expected_order[replacement_index]):
                        attr_ok = False
                    if str(replacement.method) != method or int(replacement.rank) != int(rank):
                        attr_ok = False
                install_checks = {
                    "replaced_count": int(install_info["replaced_count"]),
                    "expected_replaced_count": len(replaced_layers),
                    "factored_module_count": int(install_info["factored_module_count"]),
                    "replaced_layer_indices": list(install_info["replaced_layer_indices"]),
                    "all_replacements_bfloat16": bool(install_info["all_replacements_bfloat16"]),
                    "bias_preserved_after_second_linear_only": bool(bias_ok),
                    "method_rank_attributes_ok": bool(attr_ok),
                }
                if not (
                    install_info["replaced_count"] == len(replaced_layers)
                    and install_info["factored_module_count"] == len(replaced_layers)
                    and install_info["all_replacements_bfloat16"]
                    and bias_ok
                    and attr_ok
                ):
                    raise PythiaHeldoutError(f"replacement verification failed for {cid}: {install_checks}")
            # Count forward calls on every target layer module for this condition.
            for pos, info in enumerate(target_infos):
                parent_path, child = str(info["module_name"]).rsplit(".", 1)
                current = getattr(model.get_submodule(parent_path), child)
                def make_counter(index: int):
                    def _hook(_module: Any, _args: tuple[Any, ...]) -> None:
                        call_counts[index] += 1
                    return _hook
                hook_handles.append(current.register_forward_pre_hook(make_counter(pos)))
            score_started = time.perf_counter()
            result = fm.score_validation_variant(
                backbone=backbone,
                head=head,
                plan=plan,
                pad_token_id=int(pad_token_id),
                device=device,
                batch_windows=int(config.base.eval_batch_windows),
                head_chunk_positions=int(config.base.head_position_chunk),
                variant_name=cid,
                dense_reference=None,
                collect_dense_reference=False,
                kl_position_count=0,
            )
            score_seconds = time.perf_counter() - score_started
            if result["article_ids"] != article_ids:
                raise PythiaHeldoutError(f"article ID order mismatch for {cid}")
            if result["article_token_counts"] != expected_counts:
                raise PythiaHeldoutError(f"per-article target coverage mismatch for {cid}")
            if result["total_token_count"] != plan.total_targets:
                raise PythiaHeldoutError(f"total target mismatch for {cid}")
            if len(result["article_nll_sums"]) != len(article_ids):
                raise PythiaHeldoutError(f"article NLL sum length mismatch for {cid}")
            if not all(math.isfinite(float(v)) for v in result["article_nll_sums"]):
                raise PythiaHeldoutError(f"non-finite article NLL sums for {cid}")
            batches = int(result["batches"])
            calls_ok = all(int(v) == batches for v in call_counts)
            if not calls_ok:
                raise PythiaHeldoutError(
                    f"forward call counts mismatch for {cid}: counts={call_counts}, batches={batches}"
                )
            if install_info is not None:
                replacement_calls = [int(m.forward_calls) for m in install_info["replacements"]]
                if not all(v == batches for v in replacement_calls):
                    raise PythiaHeldoutError(
                        f"FactoredLinear forward_calls mismatch for {cid}: {replacement_calls} vs {batches}"
                    )
            else:
                replacement_calls = []
            result.pop("dense_reference", None)
            condition_results[cid] = result
            condition_checks[cid] = {
                "condition_id": cid,
                "method": method,
                "rank": rank,
                "alpha": spec.get("alpha"),
                "replaced_layers": list(replaced_layers),
                "selected_on_validation": bool(spec["selected_on_validation"]),
                "install": install_checks,
                "batches": batches,
                "windows": int(result["windows"]),
                "total_targets": int(result["total_token_count"]),
                "all_16_layer_forward_calls": call_counts,
                "all_layers_called_once_per_batch": calls_ok,
                "replacement_forward_calls": replacement_calls,
                "scoring_seconds": score_seconds,
            }
            validation_checks.extend(
                [
                    {
                        "condition_id": cid,
                        "check": "replacement_or_dense_verified",
                        "passed": True,
                        "value": float(len(replaced_layers)),
                        "tolerance": float(len(replaced_layers)),
                        "note": str(install_checks),
                    },
                    {
                        "condition_id": cid,
                        "check": "all_layers_and_replacements_called_once_per_batch",
                        "passed": True,
                        "value": float(min(call_counts) if call_counts else 0),
                        "tolerance": float(batches),
                        "note": f"forward_calls_all_layers={call_counts}; replacement_forward_calls={replacement_calls}; batches={batches}",
                    },
                    {
                        "condition_id": cid,
                        "check": "identical_article_ids_and_target_counts",
                        "passed": True,
                        "value": float(len(article_ids)),
                        "tolerance": float(len(plan.articles)),
                        "note": f"total_targets={plan.total_targets}; exact max(length-1,0) per article",
                    },
                ]
            )
        finally:
            for handle in hook_handles:
                handle.remove()
            if install_info is not None:
                restore_info = sv.restore_subset_variant(model, target_infos, install_info)
                if (
                    restore_info["restored_count"] != len(replaced_layers)
                    or restore_info["factored_module_count_after_restore"] != 0
                ):
                    raise PythiaHeldoutError(f"restore verification failed for {cid}: {restore_info}")
                restored = fm.verify_restored_dense_logits(
                    model,
                    baseline_logits,
                    fixed_input_ids,
                    fixed_attention_mask,
                )
                restore_checks = {
                    "restored_count": int(restore_info["restored_count"]),
                    "factored_module_count_after_restore": int(restore_info["factored_module_count_after_restore"]),
                    "dense_fixed_train_slice_restored": restored,
                }
                condition_checks[cid]["restoration"] = restore_checks
                validation_checks.append(
                    {
                        "condition_id": cid,
                        "check": "exact_restoration_and_train_fixed_slice_dense_logits",
                        "passed": True,
                        "value": float(restored["relative_frobenius_error"]),
                        "tolerance": float(restored["relative_tolerance"]),
                        "note": f"max_abs={restored['max_abs_error']}; factored_remaining=0; fixed slice is train-only",
                    }
                )
            else:
                restore_checks = {
                    "restored_count": 0,
                    "factored_module_count_after_restore": 0,
                    "dense_fixed_train_slice_restored": None,
                }
                condition_checks[cid]["restoration"] = restore_checks
            if any(fm.is_factored_linear(module) for module in model.modules()):
                raise PythiaHeldoutError(f"factored modules remain after {cid}")
            for info in target_infos:
                if pp.module_forward_pre_hook_count(info["module"]) != 0:
                    raise PythiaHeldoutError(f"hook remains on target layer {info['layer_index']} after {cid}")
        # Persist completed condition rows immediately.
        new_rows = []
        for article, nll, count in zip(
            plan.articles,
            condition_results[cid]["article_nll_sums"],
            condition_results[cid]["article_token_counts"],
        ):
            new_rows.append(
                {
                    "condition_id": cid,
                    "article_index": int(article.article_index),
                    "article_id": article.article_id,
                    "target_count": int(count),
                    "nll_sum": float(nll),
                }
            )
        per_article_rows.extend(new_rows)
        _append_per_article_rows(per_article_path, new_rows)
        _write_csv_rows(
            run_path / "condition_progress.csv",
            ["condition_id", "method", "rank", "replaced_layers", "selected_on_validation", "batches", "windows", "total_nll", "total_targets", "mean_nll", "scoring_seconds"],
            [
                {
                    "condition_id": cid2,
                    "method": specs_by_id[cid2]["method"],
                    "rank": specs_by_id[cid2]["rank"],
                    "replaced_layers": ";".join(str(v) for v in specs_by_id[cid2]["replaced_layers"]),
                    "selected_on_validation": specs_by_id[cid2]["selected_on_validation"],
                    "batches": condition_results[cid2]["batches"],
                    "windows": condition_results[cid2]["windows"],
                    "total_nll": condition_results[cid2]["nll_sum_total"],
                    "total_targets": condition_results[cid2]["total_token_count"],
                    "mean_nll": condition_results[cid2]["mean_nll"],
                    "scoring_seconds": condition_checks[cid2]["scoring_seconds"],
                }
                for cid2 in [s["condition_id"] for s in specs if s["condition_id"] in condition_results]
            ],
        )
        _write_json(
            run_path / "partial_metadata.json",
            {
                "created_utc": _now_utc(),
                "status": "in_progress",
                "completed_conditions": list(condition_results.keys()),
                "condition_checks": condition_checks,
                "validation_checks": validation_checks,
                "test_plan": plan_metadata,
                "data": dict(data_metadata or {}),
                "config": config.as_dict(),
            },
        )
        write_progress(list(condition_results.keys()), f"completed_condition_{cid}")
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    if set(condition_results.keys()) != set(specs_by_id.keys()):
        raise PythiaHeldoutError("not all six conditions scored")
    condition_ids = [spec["condition_id"] for spec in specs]
    analysis = analyze_heldout_rows(
        per_article_rows,
        condition_ids=condition_ids,
        dense_id=fm.DENSE_VARIANT,
        resamples=config.bootstrap_resamples,
        seed=config.bootstrap_seed,
        tolerance=config.relative_ppl_tolerance,
    )
    if analysis["n_articles"] != len(plan.articles) or analysis["total_tokens"] != plan.total_targets:
        raise PythiaHeldoutError("analysis article/token count mismatch")
    # Write complete per-article data (already present) and condition summaries.
    summary_rows = []
    for spec in specs:
        cid = str(spec["condition_id"])
        point = analysis["points"][cid]
        interval = analysis["intervals"][cid]
        tol = analysis["tolerance_table"][cid]
        savings = static_weight_savings(config, spec)
        pct_ci = interval["percent_perplexity_change_vs_dense"]
        summary_rows.append(
            {
                "condition_id": cid,
                "method": spec["method"],
                "rank": spec["rank"],
                "alpha": spec["alpha"],
                "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
                "replaced_layer_count": len(spec["replaced_layers"]),
                "selected_on_validation": spec["selected_on_validation"],
                "static_bf16_savings_mib": savings["static_bf16_savings_mib"],
                "total_nll": point["nll_sum"],
                "total_targets": point["token_count"],
                "mean_nll_nats": point["mean_nll_nats"],
                "perplexity": point["perplexity"],
                "extra_bits_per_token_vs_dense": point["extra_bits_per_token_vs_dense"],
                "percent_perplexity_change_vs_dense": point["percent_perplexity_change_vs_dense"],
                "percent_ppl_ci_low": pct_ci["ci95_low"],
                "percent_ppl_ci_high": pct_ci["ci95_high"],
                "point_within_5pct_ppl": tol["point_within_tolerance"],
                "interval_status_5pct_ppl": tol["interval_status"],
                "interval_completely_below_5pct_ppl": tol["interval_completely_below_tolerance"],
            }
        )
    _write_csv_rows(
        run_path / "heldout_condition_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )
    contrast_rows = []
    for label, contrast in analysis["contrasts"].items():
        contrast_rows.append(
            {
                "contrast_id": label,
                "rank": contrast["rank"],
                "activation_variant": contrast["activation_variant"],
                "truncated_variant": contrast["truncated_variant"],
                "point_nll_delta_activation_minus_truncated": contrast["point_nll_delta_activation_minus_truncated"],
                "ci95_low": contrast["ci95_low"],
                "ci95_high": contrast["ci95_high"],
                "negative_favors_activation_aware": contrast["negative_favors_activation_aware"],
                "interval_crosses_zero": contrast["interval_crosses_zero"],
                "percent_perplexity_activation_vs_truncated_point": contrast["percent_perplexity_activation_vs_truncated_point"],
            }
        )
    _write_csv_rows(
        run_path / "heldout_contrasts.csv",
        list(contrast_rows[0].keys()),
        contrast_rows,
    )
    full_analysis = {
        **analysis,
        "condition_summaries": summary_rows,
        "contrast_rows": contrast_rows,
    }
    _write_json(run_path / "heldout_analysis.json", full_analysis)
    _write_csv_rows(
        run_path / "validation_checks.csv",
        ["condition_id", "check", "passed", "value", "tolerance", "note"],
        validation_checks,
    )
    validation_failures = [row for row in validation_checks if not row["passed"]]
    if validation_failures:
        raise PythiaHeldoutError(f"validation checks failed: {validation_failures}")
    metadata = {
        "created_utc": _now_utc(),
        "status": "completed",
        "scope": (
            "M2.7 final held-out WikiText-2 Raw test evaluation of six prespecified Pythia-1B BF16 conditions; "
            "train-only calibration/factors, no test inputs in fitting; saved validation quality and M2.6 "
            "validation-prompt timing are separate context columns, not test evidence/timing"
        ),
        "config": config.as_dict(),
        "conditions": condition_manifest_rows,
        "revisions": dict(revisions or {}),
        "software": dict(software or {}),
        "device": str(device),
        "precision": {
            **precision,
            "model_dtype": "torch.bfloat16",
            "factor_construction_dtype": "float32",
            "cached_factor_dtype": "torch.bfloat16",
            "teacher_forcing_logits_head_dtype": "torch.bfloat16",
            "log_probability_dtype": "float32",
            "nll_accumulation_dtype": "float64",
            "lm_head_vocab_size": int(head.out_features),
            "attention_backend_actual": getattr(model.config, "_attn_implementation", None),
            "attention_backend_policy": "M2.4 loader path reused (no attention override); M2.6 generation used eager",
        },
        "model": {
            **dict(model_info or {}),
            "attention_implementation": getattr(model.config, "_attn_implementation", None),
            "backbone_attribute": backbone_attribute,
            "head_attribute": head_attribute,
        },
        "forward_mode": {
            "model_eval_mode": not bool(model.training),
            "inference_mode": True,
            "cache_disabled": True,
            "use_cache": False,
            "teacher_forcing_whole_articles_separately": True,
            "no_cross_article_context": True,
        },
        "data": dict(data_metadata or {}),
        "test_plan": plan_metadata,
        "condition_checks": condition_checks,
        "validation_checks": validation_checks,
        "checks_summary": {
            "validation_checks_total": len(validation_checks),
            "validation_checks_passed": len(validation_checks) - len(validation_failures),
            "validation_checks_failed": len(validation_failures),
            "all_passed": not validation_failures,
        },
        "counts": {
            "conditions": len(specs),
            "test_articles": len(plan.articles),
            "test_tokens": int(sum(max(a.length - 1, 0) for a in test_articles)),
            "test_windows": len(plan.windows),
            "test_eligible_targets": int(plan.total_targets),
            "per_article_rows": len(per_article_rows),
            "layer_indices": len(layer_indices),
        },
        "timings": {
            "setup": dict(setup_timings or {}),
            "pipeline_total_seconds": time.perf_counter() - started,
            "condition_scoring_seconds": {
                cid: condition_checks[cid]["scoring_seconds"] for cid in condition_ids
            },
        },
        "notes": [
            "Test split opened only after train-only calibration, factor construction and replacement preflight; no test inputs used for fitting or choices.",
            "Per-article data contain anonymized IDs, target counts and FP64 NLL sums only; no text, logits, hidden states or weights returned.",
            "Validation columns are saved M2.4/M2.5 evidence and timing columns are M2.6 validation-prompt timing; neither is test evidence or test timing.",
            "Bootstrap resamples whole articles with common draws across all six conditions; intervals describe article-level uncertainty, not hardware/model-run variation.",
        ],
    }
    _write_json(run_path / "metadata.json", metadata)
    _write_json(
        run_path / "run_progress.json",
        {
            "stage": "completed",
            "status": "completed",
            "updated_utc": _now_utc(),
            "completed_conditions": condition_ids,
            "per_article_rows": len(per_article_rows),
            "test_scoring_started": True,
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    return {
        "status": "completed",
        "run_dir": str(run_path),
        "metadata": metadata,
        "analysis": full_analysis,
        "per_article_rows": per_article_rows,
        "function_duration_seconds": time.perf_counter() - started,
    }


# ---------------------------------------------------------------------------
# Local analysis, verification and release-table/figure inputs
# ---------------------------------------------------------------------------


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_saved_validation_quality(
    *,
    m24_run_dir: Path | str | None = None,
    m25_run_dir: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    m24 = Path(m24_run_dir) if m24_run_dir is not None else Path(m24_run_dir or M24_RUN_SUBPATH)
    m25 = Path(m25_run_dir) if m25_run_dir is not None else Path(m25_run_dir or M25_RUN_SUBPATH)
    quality: dict[str, dict[str, Any]] = {}
    if (m24 / "analysis.json").is_file():
        analysis = json.loads((m24 / "analysis.json").read_text())["analysis"]
        for variant in (
            "dense",
            "activation_aware_svd_r1024",
            "truncated_svd_r1024",
            "activation_aware_svd_r1536",
            "truncated_svd_r1536",
        ):
            interval = analysis["intervals"][variant]["relative_perplexity_change_vs_dense"]
            point = analysis["points"][variant]
            quality[variant] = {
                "source": "M2.4 validation evidence",
                "percent_ppl": float(interval["point"]) * 100.0,
                "ci_low": float(interval["ci95_low"]) * 100.0,
                "ci_high": float(interval["ci95_high"]) * 100.0,
                "mean_nll_nats": float(point["mean_nll_nats"]),
                "perplexity": float(point["perplexity"]),
            }
    if (m25 / "condition_summary.csv").is_file():
        for row in _load_csv_rows(m25 / "condition_summary.csv"):
            if row["condition_id"] == "activation_aware_svd_r1536_layers0_7":
                quality["activation_aware_svd_r1536_layers0_7"] = {
                    "source": "M2.5 validation evidence (exploratory validation-selected)",
                    "percent_ppl": float(row["percent_perplexity_change_vs_dense"]),
                    "ci_low": float(row["percent_ppl_ci_low"]),
                    "ci_high": float(row["percent_ppl_ci_high"]),
                    "mean_nll_nats": float(row["mean_nll_nats"]),
                    "perplexity": float(row["perplexity"]),
                }
    return quality


def load_saved_m26_request_speedups(
    m26_run_dir: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    run = Path(m26_run_dir) if m26_run_dir is not None else M26_RUN_SUBPATH
    summary_path = run / "request_summary.csv"
    out: dict[str, dict[str, Any]] = {}
    if not summary_path.is_file():
        return out
    for row in _load_csv_rows(summary_path):
        cid = row["condition_id"]
        batch = int(row["batch_size"])
        out.setdefault(cid, {})
        out[cid][str(batch)] = {
            "wall_ratio_of_sums_speedup": float(row["wall_request_ratio_of_sums_speedup"]),
            "ci95_low": float(row["wall_request_ci95_low"]),
            "ci95_high": float(row["wall_request_ci95_high"]),
            "median_wall_request_seconds": float(row["median_wall_request_seconds"]),
            "source": "M2.6 validation-prompt timing (not test timing)",
        }
    return out


def build_release_table_rows(
    analysis: Mapping[str, Any],
    config: HeldoutConfig,
    *,
    validation_quality: Mapping[str, Mapping[str, Any]],
    m26_speedups: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    manifest_by_id = {
        spec["condition_id"]: spec for spec in condition_specs(config)
    }
    for cid in analysis["condition_order"]:
        spec = manifest_by_id[cid]
        point = analysis["points"][cid]
        interval = analysis["intervals"][cid]
        tol = analysis["tolerance_table"][cid]
        savings = static_weight_savings(config, spec)
        val = validation_quality.get(cid, {})
        speed1 = m26_speedups.get(cid, {}).get("1", {})
        speed8 = m26_speedups.get(cid, {}).get("8", {})
        rows.append(
            {
                "condition_id": cid,
                "method": spec["method"],
                "rank": spec["rank"],
                "alpha": spec["alpha"],
                "replaced_layer_count": len(spec["replaced_layers"]),
                "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
                "selected_on_validation": spec["selected_on_validation"],
                "static_bf16_savings_mib": savings["static_bf16_savings_mib"],
                "test_total_nll": point["nll_sum"],
                "test_total_targets": point["token_count"],
                "test_mean_nll_nats": point["mean_nll_nats"],
                "test_perplexity": point["perplexity"],
                "test_extra_bits_per_token_vs_dense": point["extra_bits_per_token_vs_dense"],
                "test_percent_ppl_change_vs_dense": point["percent_perplexity_change_vs_dense"],
                "test_percent_ppl_ci95_low": interval["percent_perplexity_change_vs_dense"]["ci95_low"],
                "test_percent_ppl_ci95_high": interval["percent_perplexity_change_vs_dense"]["ci95_high"],
                "test_point_within_5pct_ppl": tol["point_within_tolerance"],
                "test_interval_status_5pct_ppl": tol["interval_status"],
                "validation_source": val.get("source", ""),
                "validation_percent_ppl_change_vs_dense": val.get("percent_ppl"),
                "validation_percent_ppl_ci95_low": val.get("ci_low"),
                "validation_percent_ppl_ci95_high": val.get("ci_high"),
                "m26_validation_prompt_wall_speedup_batch1": speed1.get("wall_ratio_of_sums_speedup"),
                "m26_validation_prompt_wall_speedup_batch1_ci95_low": speed1.get("ci95_low"),
                "m26_validation_prompt_wall_speedup_batch1_ci95_high": speed1.get("ci95_high"),
                "m26_validation_prompt_wall_speedup_batch8": speed8.get("wall_ratio_of_sums_speedup"),
                "m26_validation_prompt_wall_speedup_batch8_ci95_low": speed8.get("ci95_low"),
                "m26_validation_prompt_wall_speedup_batch8_ci95_high": speed8.get("ci95_high"),
                "timing_evidence_label": "M2.6 validation-prompt timing (not test timing)",
            }
        )
    return rows


def analyze_heldout_run(
    run_dir: Path | str,
    *,
    resamples: int | None = None,
    seed: int | None = None,
    write_files: bool = True,
    m24_run_dir: Path | str | None = None,
    m25_run_dir: Path | str | None = None,
    m26_run_dir: Path | str | None = None,
) -> dict[str, Any]:
    run = Path(run_dir)
    required = [
        "metadata.json",
        "analysis_plan.json",
        "condition_manifest.csv",
        "per_article_results.csv",
        "heldout_analysis.json",
        "heldout_condition_summary.csv",
        "heldout_contrasts.csv",
        "validation_checks.csv",
    ]
    missing = [name for name in required if not (run / name).is_file()]
    if missing:
        raise PythiaHeldoutError(f"extracted run missing files: {missing}")
    metadata = json.loads((run / "metadata.json").read_text())
    if metadata.get("status") != "completed":
        raise PythiaHeldoutError(f"metadata status is not completed: {metadata.get('status')}")
    analysis_plan = json.loads((run / "analysis_plan.json").read_text())
    if not analysis_plan.get("recorded_before_test_download") or not analysis_plan.get(
        "test_values_unseen_at_recording"
    ):
        raise PythiaHeldoutError("analysis plan does not certify pre-test recording")
    config = json.loads(json.dumps(metadata["config"]))
    # Rebuild config from stored dict without relying on private worker state.
    base_payload = dict(config["base"])
    base_payload["layer_indices"] = tuple(base_payload["layer_indices"])
    base_payload["methods"] = tuple(base_payload["methods"])
    base_payload["ranks"] = tuple(base_payload["ranks"])
    base_payload["excluded_validation_article_ids"] = tuple(
        base_payload.get("excluded_validation_article_ids", ())
    )
    base = fm.full_model_config(**base_payload)
    config_obj = HeldoutConfig(
        base=base,
        partial_layers=tuple(config["partial_layers"]),
        bootstrap_resamples=int(config["bootstrap_resamples"]),
        bootstrap_seed=int(config["bootstrap_seed"]),
        relative_ppl_tolerance=float(config["relative_ppl_tolerance"]),
        test_split=str(config["test_split"]),
        expected_test_articles=config.get("expected_test_articles"),
    )
    per_article = _load_csv_rows(run / "per_article_results.csv")
    if len(per_article) != int(metadata["counts"]["per_article_rows"]):
        raise PythiaHeldoutError("per-article row count mismatch")
    specs = condition_specs(config_obj)
    condition_ids = [spec["condition_id"] for spec in specs]
    observed_conditions = {row["condition_id"] for row in per_article}
    if observed_conditions != set(condition_ids):
        raise PythiaHeldoutError("observed conditions do not match fixed six")
    recomputed = analyze_heldout_rows(
        per_article,
        condition_ids=condition_ids,
        dense_id=fm.DENSE_VARIANT,
        resamples=int(resamples if resamples is not None else config_obj.bootstrap_resamples),
        seed=int(seed if seed is not None else config_obj.bootstrap_seed),
        tolerance=config_obj.relative_ppl_tolerance,
    )
    remote = json.loads((run / "heldout_analysis.json").read_text())
    max_abs_diff = 0.0
    for cid in condition_ids:
        for key in (
            "nll_sum",
            "mean_nll_nats",
            "perplexity",
            "extra_bits_per_token_vs_dense",
            "percent_perplexity_change_vs_dense",
        ):
            max_abs_diff = max(
                max_abs_diff,
                abs(float(recomputed["points"][cid][key]) - float(remote["points"][cid][key])),
            )
        for key in ("ci95_low", "ci95_high"):
            max_abs_diff = max(
                max_abs_diff,
                abs(
                    float(recomputed["intervals"][cid]["percent_perplexity_change_vs_dense"][key])
                    - float(remote["intervals"][cid]["percent_perplexity_change_vs_dense"][key])
                ),
            )
    for label in recomputed["contrasts"]:
        max_abs_diff = max(
            max_abs_diff,
            abs(
                float(recomputed["contrasts"][label]["point_nll_delta_activation_minus_truncated"])
                - float(remote["contrasts"][label]["point_nll_delta_activation_minus_truncated"])
            ),
        )
        for key in ("ci95_low", "ci95_high"):
            max_abs_diff = max(
                max_abs_diff,
                abs(float(recomputed["contrasts"][label][key]) - float(remote["contrasts"][label][key])),
            )
    if max_abs_diff > 1e-9:
        raise PythiaHeldoutError(f"remote/local analysis mismatch max_abs_diff={max_abs_diff}")
    validation_checks = _load_csv_rows(run / "validation_checks.csv") if (run / "validation_checks.csv").is_file() else []
    failed_checks = [row for row in validation_checks if row.get("passed") != "true"]
    if failed_checks:
        raise PythiaHeldoutError(f"validation checks failed: {failed_checks[:3]}")
    article_ids = recomputed["article_ids"]
    article_indices = recomputed["article_indices"]
    expected_counts = recomputed["article_token_counts"]
    per_article_sets = {}
    for row in per_article:
        cid = row["condition_id"]
        per_article_sets.setdefault(cid, []).append(
            (row["article_id"], int(row["article_index"]), int(row["target_count"]))
        )
    for cid in condition_ids:
        pairs = per_article_sets[cid]
        if [p[0] for p in pairs] != article_ids:
            raise PythiaHeldoutError(f"article ID order mismatch {cid}")
        if [p[1] for p in pairs] != article_indices:
            raise PythiaHeldoutError(f"article index mismatch {cid}")
        if [p[2] for p in pairs] != expected_counts:
            raise PythiaHeldoutError(f"article target count mismatch {cid}")
    test_plan = metadata.get("test_plan", {})
    plan_counts = [
        int(row["target_count"]) for row in test_plan.get("article_target_counts", [])
    ]
    if plan_counts and plan_counts != expected_counts:
        raise PythiaHeldoutError("per-article target counts do not match recorded test plan")
    validation_quality = load_saved_validation_quality(
        m24_run_dir=m24_run_dir, m25_run_dir=m25_run_dir
    )
    m26_speedups = load_saved_m26_request_speedups(m26_run_dir=m26_run_dir)
    release_rows = build_release_table_rows(
        recomputed,
        config_obj,
        validation_quality=validation_quality,
        m26_speedups=m26_speedups,
    )
    output = {
        "verified": True,
        "run_dir": str(run),
        "metadata": metadata,
        "analysis_plan": analysis_plan,
        "recomputed_analysis": recomputed,
        "max_abs_diff_vs_remote": max_abs_diff,
        "validation_quality_source": validation_quality,
        "m26_timing_source": m26_speedups,
        "release_table_rows": release_rows,
        "test_coverage": {
            "article_count": recomputed["n_articles"],
            "total_eligible_targets": recomputed["total_tokens"],
            "article_target_counts": expected_counts,
        },
    }
    if write_files:
        _write_json(run / "local_analysis.json", output)
        _write_json(
            run / "verification.json",
            {
                "verified": True,
                "run_dir": str(run),
                "max_abs_diff_remote_vs_local": max_abs_diff,
                "validation_checks_total": len(validation_checks),
                "validation_checks_failed": 0,
                "test_articles": recomputed["n_articles"],
                "test_eligible_targets": recomputed["total_tokens"],
                "test_total_nll_by_condition": {
                    cid: recomputed["points"][cid]["nll_sum"] for cid in condition_ids
                },
                "contrasts": recomputed["contrasts"],
                "tolerance_table": recomputed["tolerance_table"],
            },
        )
        _write_csv_rows(
            run / "release_table.csv", RELEASE_TABLE_FIELDS, release_rows
        )
    return output


def run_real_pythia_heldout(
    config: HeldoutConfig,
    *,
    run_root: Path | str,
    device: str | None = None,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    model_loader: Callable[..., Any] | None = None,
    tokenizer_loader: Callable[..., Any] | None = None,
    api: Any = None,
    run_dir: Path | str | None = None,
    enforce_production_grid: bool = True,
) -> dict[str, Any]:
    if enforce_production_grid:
        expected_ranks = (1024, 1536)
        expected_methods = ("truncated_svd", "activation_aware_svd")
        if (
            tuple(int(r) for r in config.base.ranks) != expected_ranks
            or tuple(config.base.methods) != expected_methods
            or not math.isclose(float(config.base.alpha), 1e-3, rel_tol=0.0, abs_tol=1e-12)
            or tuple(int(v) for v in config.base.layer_indices) != tuple(range(16))
            or tuple(int(v) for v in config.partial_layers) != tuple(range(8))
            or int(config.base.train_rows) != 32768
            or int(config.base.seed) != 2027
            or int(config.base.train_window_tokens) != 512
            or int(config.base.eval_window_tokens) != 1024
            or int(config.base.eval_stride_tokens) != 512
            or int(config.base.eval_batch_windows) != 4
            or int(config.base.head_position_chunk) != 256
            or config.bootstrap_resamples != 5000
            or config.bootstrap_seed != 2027
            or config.test_split != "test"
        ):
            raise PythiaHeldoutError("M2.7 production run must use the fixed prespecified grid and settings")
    torch = pp._torch()
    device = device or config.base.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise PythiaHeldoutError("CUDA device requested but unavailable")
    setup_started = time.perf_counter()
    proj_config = fm.projection_config_for_data(config.base)
    revision_started = time.perf_counter()
    revisions = pp.resolve_revisions(proj_config, api=api)
    revision_seconds = time.perf_counter() - revision_started
    if revisions["model"]["resolved_revision"] != PINNED_MODEL_REVISION:
        raise PythiaHeldoutError("model revision mismatch")
    if revisions["tokenizer"]["resolved_revision"] != PINNED_MODEL_REVISION:
        raise PythiaHeldoutError("tokenizer revision mismatch")
    if revisions["dataset"]["resolved_revision"] != PINNED_DATASET_REVISION:
        raise PythiaHeldoutError("dataset revision mismatch")
    if run_dir is None:
        run_dir = create_run_directory(Path(run_root), "pythia_heldout")
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    # Record fixed choices before any train/test download.
    plan_payload = build_analysis_plan(config, revisions=revisions)
    _write_json(run_dir / "analysis_plan.json", plan_payload)
    _write_json(
        run_dir / "run_progress.json",
        {
            "stage": "pretest_setup_started",
            "status": "in_progress",
            "updated_utc": _now_utc(),
            "test_split_loaded": False,
            "test_scoring_started": False,
        },
    )
    tokenizer_started = time.perf_counter()
    tokenizer = (
        tokenizer_loader(proj_config, revisions)
        if tokenizer_loader is not None
        else pp.load_tokenizer_reference(proj_config, revisions)
    )
    tokenizer_seconds = time.perf_counter() - tokenizer_started
    train_started = time.perf_counter()
    train_rows, train_loading = load_explicit_parquet_split(
        config.base, revisions, "train", dataset_loader=dataset_loader
    )
    train_prepared = fm.prepare_train_calibration_windows(
        train_rows, tokenizer, config.base
    )
    train_batches = pp._build_batches(
        train_prepared["train_windows"],
        window_tokens=config.base.train_window_tokens,
        pad_token_id=int(train_prepared["pad_token_id"]),
        batch_windows=config.base.train_batch_windows,
    )
    if sum(int(batch["eligible_rows"]) for batch in train_batches) != config.base.train_rows:
        raise PythiaHeldoutError("train calibration row count mismatch")
    train_seconds = time.perf_counter() - train_started
    model_started = time.perf_counter()
    model, target_infos, software, model_info = fm.load_causal_lm(
        config.base, revisions, device=device, model_loader=model_loader
    )
    model_seconds = time.perf_counter() - model_started
    backbone, backbone_attribute = fm.get_backbone(model)
    head, head_attribute = fm.get_lm_head(model)
    # Fixed train-only preflight slice and reference logits.
    pad_token_id = int(train_prepared["pad_token_id"])
    fixed_articles = tokenize_train_fixed_articles(train_rows, tokenizer, max_sequences=2)
    fixed_slice = fm.build_fixed_slice(
        fixed_articles,
        pad_token_id,
        max_tokens=config.base.model_check_tokens,
        max_sequences=2,
    )
    fixed_slice["pad_token_id"] = pad_token_id
    fixed_slice_check = fm.validate_fixed_slice_and_head(
        model=model,
        backbone=backbone,
        head=head,
        fixed_slice=fixed_slice,
        pad_token_id=pad_token_id,
        device=device,
        head_chunk_positions=config.base.head_position_chunk,
    )
    baseline_logits = fixed_slice_check.pop("ordinary_logits_reference")
    fixed_input_ids, fixed_attention_mask = fm.prepare_fixed_slice_tensors(
        fixed_slice, device
    )
    # Shared dense train pass -> uncentered moments -> 32 economy SVDs -> BF16 factor bank.
    capture_started = time.perf_counter()
    target_modules = [info["module"] for info in target_infos]
    layer_indices = tuple(int(v) for v in config.base.layer_indices)
    backbone_call = lambda ids, mask: fm.call_backbone(backbone, ids, mask)  # noqa: E731
    accumulators, sum_rows, capture_meta = pl.accumulate_train_layer_statistics_via_hook(
        model_forward=backbone_call,
        target_modules=target_modules,
        layer_indices=layer_indices,
        batches=train_batches,
        device=device,
        in_features=config.base.expected_in_features,
        dtype=torch.float32,
    )
    train_capture_seconds = time.perf_counter() - capture_started
    del sum_rows
    for pos, layer_index in enumerate(layer_indices):
        if accumulators[pos].eligible_rows != config.base.train_rows:
            raise PythiaHeldoutError(f"layer {layer_index} moment rows mismatch")
    factor_started = time.perf_counter()
    factor_build = fm.build_factor_bank(
        target_infos=target_infos,
        accumulators=accumulators,
        config=config.base,
        device=device,
    )
    factor_seconds = time.perf_counter() - factor_started
    del accumulators
    factor_bank = factor_build["factor_bank"]
    factor_check_rows = factor_build["check_rows"]
    factor_failures = [row for row in factor_check_rows if not row["passed"]]
    if factor_failures:
        raise PythiaHeldoutError(f"factor checks failed: {factor_failures[:2]}")
    if factor_build["svd_count_expected"] != 2 * len(layer_indices):
        raise PythiaHeldoutError("factor SVD count mismatch")
    # Write factor evidence and pre-test checks before loading test.
    _write_csv_rows(
        run_dir / "factor_checks.csv",
        list(factor_check_rows[0].keys()) if factor_check_rows else ["layer_index"],
        factor_check_rows,
    )
    _write_csv_rows(
        run_dir / "factor_summary.csv",
        list(factor_build["factor_rows"][0].keys()) if factor_build["factor_rows"] else ["layer_index"],
        factor_build["factor_rows"],
    )
    _write_csv_rows(
        run_dir / "moment_stats.csv",
        list(factor_build["moment_rows"][0].keys()) if factor_build["moment_rows"] else ["layer_index"],
        factor_build["moment_rows"],
    )
    _write_csv_rows(
        run_dir / "factor_timings.csv",
        list(factor_build["timings"][0].keys()) if factor_build["timings"] else ["layer_index"],
        factor_build["timings"],
    )
    target_rows = [
        {key: value for key, value in info.items() if key != "module"}
        for info in target_infos
    ]
    _write_csv_rows(
        run_dir / "layer_targets.csv",
        list(target_rows[0].keys()) if target_rows else ["layer_index"],
        target_rows,
    )
    # Pre-test replacement preflight on train-only fixed slice for all six conditions.
    pre_test_checks: list[dict[str, Any]] = [
        {
            "check": "fixed_train_slice_head_and_loss",
            "passed": True,
            "value": float(fixed_slice_check["head_logits_max"]),
            "note": (
                f"shape={fixed_slice_check['head_logits_shape']}; min={fixed_slice_check['head_logits_min']}; "
                f"max={fixed_slice_check['head_logits_max']}; train_article_ids={fixed_slice_check['fixed_slice_article_ids']}; "
                f"chunked_head_rel={fixed_slice_check['chunked_head_vs_ordinary_relative_frobenius']}; "
                f"dense_slice_mean_abs_diff={fixed_slice_check['dense_slice_mean_abs_diff']}"
            ),
        },
        {
            "check": "train_calibration_rows_and_svds",
            "passed": bool(
                sum(int(b["eligible_rows"]) for b in train_batches) == config.base.train_rows
                and factor_build["svd_count_expected"] == 2 * len(layer_indices)
            ),
            "value": float(config.base.train_rows),
            "note": f"train_batches={len(train_batches)}; svd_count={factor_build['svd_count_expected']}; factor_cache_mib={factor_build['factor_cache_mib']}",
        },
    ]
    specs = condition_specs(config)
    for spec in specs:
        cid = spec["condition_id"]
        if spec["method"] == "dense":
            if any(fm.is_factored_linear(module) for module in model.modules()):
                raise PythiaHeldoutError("dense preflight found factored modules")
            pre_test_checks.append(
                {"check": "pretest_dense_no_factored_modules", "passed": True, "value": 0.0, "note": cid}
            )
            continue
        method = str(spec["method"])
        rank = int(spec["rank"])
        replaced_layers = tuple(int(v) for v in spec["replaced_layers"])
        factors_list = factor_bank[(method, rank)]
        factors_by_layer = {
            layer_index: factors_list[layer_indices.index(layer_index)]
            for layer_index in replaced_layers
        }
        install_info = sv.install_subset_variant(
            model,
            target_infos,
            factors_by_layer,
            replaced_layers=replaced_layers,
            method=method,
            rank=rank,
            condition_id=cid,
            require_bfloat16=True,
        )
        try:
            if install_info["factored_module_count"] != len(replaced_layers):
                raise PythiaHeldoutError(f"preflight replacement count mismatch {cid}")
            with torch.inference_mode():
                logits_probe = fm.call_lm_forward(
                    model, fixed_input_ids, fixed_attention_mask
                )
            finite_probe = bool(torch.isfinite(logits_probe).all().item())
            if not finite_probe:
                raise PythiaHeldoutError(f"non-finite preflight logits for {cid}")
            pre_test_checks.append(
                {
                    "check": "pretest_compressed_replacement_train_slice",
                    "passed": True,
                    "value": float(install_info["replaced_count"]),
                    "note": f"{cid}; layers={list(replaced_layers)}; finite_fixed_train_slice=True",
                }
            )
        finally:
            restore_info = sv.restore_subset_variant(model, target_infos, install_info)
            if restore_info["factored_module_count_after_restore"] != 0:
                raise PythiaHeldoutError(f"preflight restore failed {cid}")
            restored_probe = fm.verify_restored_dense_logits(
                model, baseline_logits, fixed_input_ids, fixed_attention_mask
            )
            pre_test_checks.append(
                {
                    "check": "pretest_restore_dense_fixed_train_slice",
                    "passed": bool(restored_probe["passed"]),
                    "value": float(restored_probe["relative_frobenius_error"]),
                    "note": f"{cid}; max_abs={restored_probe['max_abs_error']}",
                }
            )
    if any(not row["passed"] for row in pre_test_checks):
        raise PythiaHeldoutError(f"pre-test checks failed: {pre_test_checks}")
    _write_json(
        run_dir / "pre_test_checks.json",
        {
            "created_utc": _now_utc(),
            "checks": pre_test_checks,
            "fixed_train_slice": {
                key: value
                for key, value in fixed_slice_check.items()
                if key not in ("ordinary_logits_reference",)
            },
            "model_head": {
                "head_attribute": head_attribute,
                "backbone_attribute": backbone_attribute,
                "weight_dtype": str(head.weight.dtype),
                "attention_implementation": getattr(model.config, "_attn_implementation", None),
            },
        },
    )
    # Update analysis plan with resolved metadata before test load.
    plan_after_pretest = build_analysis_plan(
        config,
        revisions=revisions,
        software=software,
        model_info={
            **model_info,
            "attention_implementation": getattr(model.config, "_attn_implementation", None),
        },
    )
    plan_after_pretest["pretest_completed_utc"] = _now_utc()
    plan_after_pretest["pretest_checks_passed"] = True
    _write_json(run_dir / "analysis_plan.json", plan_after_pretest)
    _write_json(
        run_dir / "run_progress.json",
        {
            "stage": "pretest_completed_before_test_download",
            "status": "in_progress",
            "updated_utc": _now_utc(),
            "test_split_loaded": False,
            "test_scoring_started": False,
            "pretest_checks": pre_test_checks,
        },
    )
    # Only now open the reserved test split.
    test_started = time.perf_counter()
    test_rows, test_loading = load_explicit_parquet_split(
        config.base, revisions, "test", dataset_loader=dataset_loader
    )
    test_articles, test_article_metadata = tokenize_all_test_articles(
        test_rows, tokenizer
    )
    if config.expected_test_articles is not None and len(test_articles) != config.expected_test_articles:
        raise PythiaHeldoutError(
            f"test article count {len(test_articles)} != expected {config.expected_test_articles}"
        )
    plan = fm.build_scoring_plan(
        test_articles,
        window_tokens=config.base.eval_window_tokens,
        stride_tokens=config.base.eval_stride_tokens,
        kl_max_positions=1,
    )
    if plan.total_targets <= 0:
        raise PythiaHeldoutError("test split has zero eligible targets")
    test_seconds = time.perf_counter() - test_started
    test_scoring_started_utc = _now_utc()
    _write_json(
        run_dir / "run_progress.json",
        {
            "stage": "test_split_loaded_scoring_starting",
            "status": "in_progress",
            "updated_utc": test_scoring_started_utc,
            "test_split_loaded": True,
            "test_scoring_started": True,
            "test_loading": test_loading,
            "test_articles": {
                key: value
                for key, value in test_article_metadata.items()
                if key != "per_article_target_counts"
            },
        },
    )
    data_metadata = {
        "train_loading": train_loading,
        "test_loading": test_loading,
        "splits_loaded": ["train", "test"],
        "validation_split_loaded": False,
        "test_split_loaded": True,
        "test_split_opened_after_pretest_checks": True,
        "train_pool_counts": train_prepared["train_pool_counts"],
        "train_selection": train_prepared["train_selection"],
        "train_batch_count": len(train_batches),
        "train_batch_windows": int(config.base.train_batch_windows),
        "train_window_policy": {
            "window_tokens": int(config.base.train_window_tokens),
            "seed": int(config.base.seed),
            "sampling_key": f"{config.base.seed}:train",
            "non_overlapping": True,
            "row_target": int(config.base.train_rows),
        },
        "test_articles": test_article_metadata,
        "pad_token_id": pad_token_id,
        "pad_token_source": train_prepared["pad_token_source"],
    }
    setup_timings = {
        "revision_resolution_seconds": revision_seconds,
        "tokenizer_load_seconds": tokenizer_seconds,
        "train_load_tokenize_plan_seconds": train_seconds,
        "model_load_seconds": model_seconds,
        "train_capture_seconds": train_capture_seconds,
        "factor_construction_seconds": factor_seconds,
        "test_load_tokenize_plan_seconds": test_seconds,
        "setup_before_pipeline_seconds": time.perf_counter() - setup_started,
        "test_scoring_started_utc": test_scoring_started_utc,
        "tokenizer_class": type(tokenizer).__name__,
    }
    metadata_model_info = {
        **model_info,
        "attention_implementation": getattr(model.config, "_attn_implementation", None),
        "attention_implementation_note": (
            "M2.4 loader path reused without attention override; backend recorded at runtime; "
            "M2.6 generation timing used eager attention"
        ),
        "head": {
            **dict(model_info.get("head", {})),
            "verified": True,
            "finite_logits_shape": fixed_slice_check["head_logits_shape"],
            "finite_logits_min": fixed_slice_check["head_logits_min"],
            "finite_logits_max": fixed_slice_check["head_logits_max"],
        },
    }
    result = run_heldout_pipeline(
        config=config,
        model=model,
        target_infos=target_infos,
        test_articles=test_articles,
        plan=plan,
        factor_bank=factor_bank,
        baseline_logits=baseline_logits,
        fixed_input_ids=fixed_input_ids,
        fixed_attention_mask=fixed_attention_mask,
        pad_token_id=pad_token_id,
        output_dir=run_dir,
        device=device,
        revisions=revisions,
        software=software,
        model_info=metadata_model_info,
        data_metadata=data_metadata,
        setup_timings=setup_timings,
        analysis_plan=plan_after_pretest,
    )
    # Add factor/pre-test evidence rows to the completed metadata.
    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["factor_construction"] = {
        "ranks": [int(r) for r in config.base.ranks],
        "methods": list(config.base.methods),
        "alpha": float(config.base.alpha),
        "svd_count_expected": int(factor_build["svd_count_expected"]),
        "svd_count_per_layer": 2,
        "factor_cache_bytes": int(factor_build["factor_cache_bytes"]),
        "factor_cache_mib": float(factor_build["factor_cache_mib"]),
        "factor_checks_total": len(factor_check_rows),
        "factor_checks_passed": len(factor_check_rows) - len(factor_failures),
        "factor_checks_failed": len(factor_failures),
        "factor_checks_all_passed": True,
        "train_rows": int(config.base.train_rows),
        "train_batch_windows": int(config.base.train_batch_windows),
        "train_window_tokens": int(config.base.train_window_tokens),
        "seed": int(config.base.seed),
        "one_w_and_one_rw_svd_per_layer_reused": True,
        "no_test_inputs_in_calibration_or_fitting": True,
    }
    metadata["pretest_checks"] = pre_test_checks
    metadata["pretest_fixed_train_slice"] = {
        key: value
        for key, value in fixed_slice_check.items()
        if key not in ("ordinary_logits_reference",)
    }
    metadata["test_split_started_utc"] = test_scoring_started_utc
    _write_json(metadata_path, metadata)
    result["metadata"] = metadata
    result["revisions"] = revisions
    result["software"] = software
    result["run_id"] = run_dir.name
    return result


def build_heldout_dry_run_plan(
    config: HeldoutConfig | None = None,
) -> dict[str, Any]:
    if config is None:
        config = default_heldout_config(device="cuda")
    specs = condition_specs(config)
    base = config.base
    k, n = base.expected_in_features, base.expected_out_features
    return {
        "plan_kind": "m2_7_pythia_heldout_offline_dry_run",
        "network_access_performed": False,
        "test_split_accessed": False,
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
        "h3_primary_contrasts": [
            {"rank": 1024, "contrast": "L(activation_aware_svd_r1024) - L(truncated_svd_r1024) in nats/token; negative favors activation-aware"},
            {"rank": 1536, "contrast": "L(activation_aware_svd_r1536) - L(truncated_svd_r1536) in nats/token; negative favors activation-aware"},
        ],
        "secondary_candidate": {
            "condition_id": "activation_aware_svd_r1536_layers0_7",
            "selected_on_validation_exploratory": True,
            "threshold": "+5% relative perplexity vs dense",
        },
        "pinned_revisions": {
            "model": PINNED_MODEL_REVISION,
            "tokenizer": PINNED_MODEL_REVISION,
            "dataset": PINNED_DATASET_REVISION,
            "model_id": base.model_id,
            "dataset_id": base.dataset_id,
            "dataset_config_name": base.dataset_config_name,
        },
        "data_policy": {
            "calibration_split": "train",
            "evaluation_split": "test",
            "explicit_train_and_test_parquet_files": True,
            "test_opened_after_pretest_checks": True,
            "validation_split_loaded": False,
            "no_test_inputs_in_calibration_or_fitting": True,
            "test_articles_all_included_no_outcome_or_length_exclusion": True,
            "parser": "existing M2.4 top-level article parser pp.iter_wikitext_articles plus tokenizer add_special_tokens=False",
            "windows": f"{base.eval_window_tokens}/{base.eval_stride_tokens} tokens stride, no cross-article context",
            "targets": "exactly max(article_length-1,0) eligible targets per article; each scored once; padding masked by position",
            "calibration_positions": int(base.train_rows),
            "calibration_seed": int(base.seed),
        },
        "precision_and_scoring": {
            "model_dtype": "BF16",
            "attention_backend_policy": "M2.4 loader path reused; actual backend recorded at runtime; no attention override",
            "teacher_forcing": "eval/inference, use_cache=False, pretrained head",
            "log_probability": "FP32 full-vocabulary log_softmax",
            "nll_accumulation": "FP64 per-article sums and ratios of sums",
            "bootstrap": {
                "resamples": int(config.bootstrap_resamples),
                "seed": int(config.bootstrap_seed),
                "unit": "whole articles paired across all six conditions",
            },
            "no_kl_study": True,
        },
        "estimated_work": {
            "model_parameter_estimate": 1_011_781_632,
            "train_positions": int(base.train_rows),
            "svd_count_expected": 2 * len(base.layer_indices),
            "factor_cache_mib": len(base.layer_indices)
            * len(base.methods)
            * sum(2 * int(r) * (k + n) for r in base.ranks)
            / 1024**2,
            "conditions_to_score": len(specs),
            "timing_estimate_seconds_range": [120, 450],
        },
        "proposed_remote_bounds": {
            "gpu": "A10",
            "max_containers": 1,
            "timeout_seconds": 900,
            "retries": 0,
            "worst_case_900s_direct_estimate_usd": 0.30315,
            "budget_rule": "M2.7 additional direct compute already incurred + estimated full timeout under USD 0.50 before credits at dispatch",
            "cost_note": "Direct estimate at checked rates (A10 $0.99/h + 2 CPU cores $0.0473/core/h + 16 GiB $0.008/GiB/h); not a billing cap; historical cumulative accounting separate",
        },
        "exact_remote_command": "uv run --extra pilot modal run experiments/modal_a10_pythia_heldout.py",
    }


def write_heldout_dry_run(
    output_root: Path | str,
    config: HeldoutConfig | None = None,
) -> tuple[Path, dict[str, Any]]:
    plan = build_heldout_dry_run_plan(config)
    run_dir = create_run_directory(Path(output_root), "pythia_heldout_dry_run")
    _write_json(run_dir / "dry_run.json", {"run_id": run_dir.name, **plan})
    return run_dir, plan
