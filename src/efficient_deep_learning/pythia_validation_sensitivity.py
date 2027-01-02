"""Pythia-1B validation sensitivity and error-propagation study (M2.5).

Reuses the M2.4 causal LM, data, replacement and scoring machinery. Fixed
17-condition grid: five controls (dense, activation-aware 1024/1280/1536 at
alpha=1e-3, truncated 1536), all-16 activation-aware at alpha=1e-4 and 1e-2 at
ranks 1024/1280/1536, and half-model (blocks 0-7 or 8-15) activation-aware
interventions at ranks 1024/1280/1536. Validation is reused; every new
comparison is exploratory. Original M2.4 H3 comparisons remain intact.
"""

from __future__ import annotations

import bisect
import contextlib
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import pythia_full_model as fm
from . import pythia_layers as pl
from . import pythia_projection as pp
from .benchmark_results import create_run_directory, write_json

PINNED_MODEL_REVISION = fm.PINNED_MODEL_REVISION
PINNED_DATASET_REVISION = fm.PINNED_DATASET_REVISION
DEFAULT_ALPHAS = (1e-4, 1e-3, 1e-2)
DEFAULT_REFERENCE_ALPHA = 1e-3
DEFAULT_SELECTED_POSITIONS = 1024
DEFAULT_EXPECTED_EXCLUSIONS = 8
M23_METADATA_RELATIVE_PATH = fm.M23_METADATA_RELATIVE_PATH
M24_RUN_SUBPATH = Path(
    "artifacts/modal_pythia_full_model_runs/20270101T153744Z_modal_a10_pythia_full_model_4dfb0532"
)
DENSE_SELF_KL_TOL = fm.DENSE_SELF_KL_TOL
BOOTSTRAP_SEED = 2027
BOOTSTRAP_RESAMPLES = 5000
RELATIVE_PPL_TOLERANCE = 0.05


class PythiaSensitivityError(RuntimeError):
    """Explicit failure for M2.5 configuration, scoring or diagnostics."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_alpha(alpha: float) -> str:
    text = f"{float(alpha):.0e}"
    mantissa, exponent = text.split("e")
    return f"{mantissa}e{int(exponent)}"


@dataclass(frozen=True)
class SensitivityConfig:
    base: fm.FullModelConfig
    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    reference_alpha: float = DEFAULT_REFERENCE_ALPHA
    half_layers: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    selected_positions: int = DEFAULT_SELECTED_POSITIONS

    def __post_init__(self) -> None:
        if not isinstance(self.base, fm.FullModelConfig):
            raise ValueError("base must be a FullModelConfig")
        if len(self.base.ranks) != 3:
            raise ValueError("M2.5 expects exactly three ranks")
        if any(
            isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            for alpha in self.alphas
        ):
            raise ValueError("alphas must be finite positive numbers")
        alphas = tuple(float(alpha) for alpha in self.alphas)
        if any(not math.isfinite(alpha) or alpha <= 0.0 for alpha in alphas):
            raise ValueError("alphas must be finite positive numbers")
        if len(set(alphas)) != len(alphas):
            raise ValueError("alphas must be unique")
        if len(alphas) != 3:
            raise ValueError("M2.5 fixed grid expects exactly three alpha values")
        if not any(math.isclose(alpha, float(self.reference_alpha), rel_tol=0.0, abs_tol=1e-12) for alpha in alphas):
            raise ValueError("reference_alpha must be included in alphas")
        object.__setattr__(self, "alphas", alphas)
        if isinstance(self.selected_positions, bool) or not isinstance(self.selected_positions, int) or self.selected_positions <= 0:
            raise ValueError("selected_positions must be a positive integer")
        indices = tuple(self.base.layer_indices)
        if self.half_layers is None:
            midpoint = len(indices) // 2
            if midpoint == 0 or midpoint == len(indices):
                raise ValueError("cannot split layer_indices into two non-empty halves")
            halves = (indices[:midpoint], indices[midpoint:])
        else:
            if len(self.half_layers) != 2:
                raise ValueError("half_layers must contain two layer tuples")
            halves = tuple(tuple(int(v) for v in half) for half in self.half_layers)
        flat = [layer for half in halves for layer in half]
        if len(flat) != len(indices) or set(flat) != set(indices) or len(set(flat)) != len(flat):
            raise ValueError("half_layers must be a disjoint partition of base.layer_indices")
        if any(len(half) == 0 for half in halves):
            raise ValueError("half_layers halves must be non-empty")
        normalized = tuple(
            tuple(layer for layer in indices if layer in set(half)) for half in halves
        )
        object.__setattr__(self, "half_layers", normalized)

    def as_dict(self) -> dict[str, Any]:
        return {
            "base": self.base.as_dict(),
            "alphas": list(self.alphas),
            "reference_alpha": float(self.reference_alpha),
            "half_layers": [list(half) for half in (self.half_layers or ())],
            "selected_positions": int(self.selected_positions),
        }


def default_sensitivity_config(
    *,
    excluded_validation_article_ids: Sequence[str] = (),
    expected_exclusions: int = 0,
    device: str = "cuda",
    **base_overrides: Any,
) -> SensitivityConfig:
    payload = dict(
        excluded_validation_article_ids=tuple(str(v) for v in excluded_validation_article_ids),
        expected_exclusions=int(expected_exclusions),
        device=device,
    )
    payload.update(base_overrides)
    base = fm.full_model_config(**payload)
    return SensitivityConfig(base=base)


def condition_specs(config: SensitivityConfig) -> list[dict[str, Any]]:
    ranks = [int(rank) for rank in config.base.ranks]
    layers = tuple(int(layer) for layer in config.base.layer_indices)
    reference = float(config.reference_alpha)
    other_alphas = sorted(
        alpha
        for alpha in config.alphas
        if not math.isclose(alpha, reference, rel_tol=0.0, abs_tol=1e-12)
    )
    max_rank = max(ranks)
    specs: list[dict[str, Any]] = [
        {
            "condition_id": fm.DENSE_VARIANT,
            "label": "Dense BF16",
            "kind": "control",
            "method": "dense",
            "rank": None,
            "alpha": None,
            "replaced_layers": (),
            "replaces_all_layers": False,
            "exploratory": False,
        }
    ]
    for rank in ranks:
        specs.append(
            {
                "condition_id": f"activation_aware_svd_r{rank}",
                "label": f"Activation-aware SVD r={rank} alpha={reference:g}",
                "kind": "control",
                "method": "activation_aware_svd",
                "rank": rank,
                "alpha": reference,
                "replaced_layers": layers,
                "replaces_all_layers": True,
                "exploratory": False,
            }
        )
    specs.append(
        {
            "condition_id": f"truncated_svd_r{max_rank}",
            "label": f"Truncated SVD r={max_rank}",
            "kind": "control",
            "method": "truncated_svd",
            "rank": max_rank,
            "alpha": None,
            "replaced_layers": layers,
            "replaces_all_layers": True,
            "exploratory": False,
        }
    )
    for alpha in other_alphas:
        for rank in ranks:
            specs.append(
                {
                    "condition_id": f"activation_aware_svd_r{rank}_alpha{format_alpha(alpha)}",
                    "label": f"Activation-aware SVD r={rank} alpha={format_alpha(alpha)}",
                    "kind": "alpha_sensitivity",
                    "method": "activation_aware_svd",
                    "rank": rank,
                    "alpha": float(alpha),
                    "replaced_layers": layers,
                    "replaces_all_layers": True,
                    "exploratory": True,
                }
            )
    for half in config.half_layers or ():
        half_tag = f"layers{half[0]}_{half[-1]}"
        for rank in ranks:
            specs.append(
                {
                    "condition_id": f"activation_aware_svd_r{rank}_{half_tag}",
                    "label": f"Activation-aware SVD r={rank} alpha={reference:g} {half_tag}",
                    "kind": "half_intervention",
                    "method": "activation_aware_svd",
                    "rank": rank,
                    "alpha": reference,
                    "replaced_layers": tuple(half),
                    "replaces_all_layers": False,
                    "exploratory": True,
                }
            )
    ids = [spec["condition_id"] for spec in specs]
    if len(ids) != len(set(ids)):
        raise PythiaSensitivityError("duplicate condition identifiers")
    return specs


def static_weight_savings(config: SensitivityConfig, condition: Mapping[str, Any]) -> dict[str, Any]:
    k, n = config.base.expected_in_features, config.base.expected_out_features
    dense_per_module = k * n * 2
    replaced = tuple(condition.get("replaced_layers") or ())
    rank = condition.get("rank")
    if condition.get("method") == "dense" or rank is None or not replaced:
        factor_per_module = 0
        factor_bytes = 0
        dense_bytes = 0
        savings = 0
    else:
        factor_per_module = 2 * int(rank) * (k + n)
        dense_bytes = len(replaced) * dense_per_module
        factor_bytes = len(replaced) * factor_per_module
        savings = dense_bytes - factor_bytes
    return {
        "replaced_layer_count": len(replaced),
        "dense_matrix_bf16_bytes_replaced": int(dense_bytes),
        "factor_bf16_bytes_replaced": int(factor_bytes),
        "static_bf16_savings_bytes": int(savings),
        "static_bf16_savings_mib": savings / 1024**2,
        "unchanged_bias_bytes_note": "unchanged biases excluded; static BF16 weights only",
    }


def estimate_sensitivity_workspace(config: SensitivityConfig) -> dict[str, Any]:
    base = config.base
    k, n = base.expected_in_features, base.expected_out_features
    layers = tuple(base.layer_indices)
    ranks = [int(r) for r in base.ranks]
    max_rank = max(ranks)
    activation_factor_bytes = len(config.alphas) * len(layers) * sum(
        2 * rank * (k + n) for rank in ranks
    )
    truncated_factor_bytes = len(layers) * 2 * max_rank * (k + n)
    factor_cache_bytes = activation_factor_bytes + truncated_factor_bytes
    model_params_estimate = 1_011_781_632
    selected = min(int(config.selected_positions), 251_245 - 52)
    dense_input_bytes = selected * len(layers) * k * 2
    dense_hidden_bytes = selected * len(layers) * k * 2  # hidden size equals K for Pythia-1B
    dense_reference_bytes = selected * 50_304 * 4
    per_layer_workspace = {
        "weight_bf16_reference_bytes": k * n * 2,
        "weight_fp32_bytes": k * n * 4,
        "metric_factor_R_bytes": k * k * 4,
        "transformed_RW_bytes": k * n * 4,
        "reconstructed_residual_fp32_bytes": k * n * 4,
        "truncated_residuals_all_ranks_fp32_bytes": len(ranks) * k * n * 4,
    }
    return {
        "components": {
            "model_bf16_estimate_bytes": model_params_estimate * 2,
            "model_bf16_estimate_note": "nominal Pythia-1B ~1.01B params including LM head; exact count in returned metadata",
            "shared_train_moments_fp32_bytes": len(layers) * k * k * 4,
            "activation_aware_factor_cache_bytes_all_alphas_ranks_layers": activation_factor_bytes,
            "truncated_factor_cache_bytes_max_rank_layers": truncated_factor_bytes,
            "bf16_factor_cache_total_bytes": factor_cache_bytes,
            "selected_dense_inputs_bf16_bytes": dense_input_bytes,
            "selected_dense_post_block_hidden_bf16_bytes": dense_hidden_bytes,
            "selected_dense_reference_logprob_fp32_bytes": dense_reference_bytes,
            "per_layer_factor_workspace_bytes": per_layer_workspace,
        },
        "bf16_factor_cache_total_mib": factor_cache_bytes / 1024**2,
        "selected_dense_inputs_mib": dense_input_bytes / 1024**2,
        "selected_dense_hidden_mib": dense_hidden_bytes / 1024**2,
        "selected_dense_reference_mib": dense_reference_bytes / 1024**2,
        "dense_expansion_matrices_all_layers_mib": len(layers) * k * n * 2 / 1024**2,
        "factor_bytes_per_projection_mib": {
            str(rank): 2 * rank * (k + n) / 1024**2 for rank in ranks
        },
        "factor_bytes_all_layers_mib": {
            str(rank): len(layers) * 2 * rank * (k + n) / 1024**2 for rank in ranks
        },
        "notes": [
            "All activation-aware BF16 factors for three alphas and three ranks plus truncated max-rank factors are cached (~4,080 MiB nominal) and counted in measured peak memory; never written or returned.",
            "Dense selected-position diagnostics capture only 1,024 rows per layer (inputs and post-block hidden states, BF16 ~64 MiB each) and dense reference log-probabilities (~196.5 MiB); released after use; no hidden states/logits returned.",
            "Factor construction streams one layer at a time with one W SVD and three transformed-matrix SVDs per layer (64 SVDs total nominal).",
        ],
    }


def build_sensitivity_dry_run_plan(
    config: SensitivityConfig | None = None,
    *,
    m23_metadata_path: Path | str | None = None,
) -> dict[str, Any]:
    if config is None:
        config = default_sensitivity_config()
    if m23_metadata_path is not None and not config.base.excluded_validation_article_ids:
        exclusions = fm.load_validation_exclusions_from_m23_metadata(m23_metadata_path)
        base_payload = config.base.as_dict()
        base_payload["excluded_validation_article_ids"] = list(exclusions)
        base_payload["expected_exclusions"] = len(exclusions)
        config = SensitivityConfig(
            base=fm.full_model_config(**base_payload),
            alphas=config.alphas,
            reference_alpha=config.reference_alpha,
            half_layers=config.half_layers,
            selected_positions=config.selected_positions,
        )
    specs = condition_specs(config)
    workspace = estimate_sensitivity_workspace(config)
    ranks = [int(r) for r in config.base.ranks]
    return {
        "plan_kind": "pythia_validation_sensitivity_offline_dry_run",
        "network_access_performed": False,
        "modal_contacted": False,
        "config": config.as_dict(),
        "condition_count": len(specs),
        "conditions": specs,
        "pinned_revisions": {
            "model": config.base.model_revision,
            "tokenizer": config.base.tokenizer_revision,
            "dataset": config.base.dataset_revision,
        },
        "grid": {
            "controls": [
                spec["condition_id"] for spec in specs if spec["kind"] == "control"
            ],
            "alpha_sensitivity": [
                spec["condition_id"]
                for spec in specs
                if spec["kind"] == "alpha_sensitivity"
            ],
            "half_interventions": [
                spec["condition_id"]
                for spec in specs
                if spec["kind"] == "half_intervention"
            ],
            "alphas": list(config.alphas),
            "reference_alpha": float(config.reference_alpha),
            "ranks": ranks,
            "half_layers": [list(h) for h in (config.half_layers or ())],
        },
        "validation_and_diagnostics": {
            "validation_reuse": "same 52 fresh M2.4 validation articles and 185,722 targets; all new comparisons exploratory",
            "selected_positions": int(config.selected_positions),
            "selection_policy": "deterministic proportional allocation across all 52 articles with at least one each, then centered-quantile target positions within each article; preselected before inspecting scores",
            "matched_diagnostic_pair": [
                f"activation_aware_svd_r{ranks[0]}",
                f"truncated_svd_r{ranks[-1]}",
            ],
            "matched_local_error_convention": "M2.3 FP32 per-layer pre-bias/pre-GELU relative squared output error using original FP32 factors before BF16 rounding on identical dense input rows at predicting position t-1 within assigned window",
            "propagated_deviation_metric": "relative squared post-block hidden-state deviation from dense at same selected rows by depth; accumulated deviation, not causal attribution",
            "bootstrap": {
                "unit": "whole article paired across variants",
                "resamples": BOOTSTRAP_RESAMPLES,
                "seed": BOOTSTRAP_SEED,
                "interval": "95% percentile; ratios recomputed in each draw",
            },
        },
        "workspace": workspace,
        "estimated_work": {
            "svd_count_expected": len(config.base.layer_indices) * (1 + len(config.alphas)),
            "validation_passes": len(specs),
            "estimated_setup_seconds": 16,
            "estimated_factor_construction_seconds": 40,
            "estimated_scoring_seconds_per_pass_range": [11, 13],
            "estimated_diagnostic_overhead_seconds_range": [10, 30],
            "estimated_runtime_seconds_range": [250, 520],
            "estimated_vocabulary_logits_rows_total_upper_bound": len(specs) * 185_722,
        },
        "proposed_remote_bounds": {
            "gpu": "A10",
            "max_containers": 1,
            "timeout_seconds": 900,
            "retries": 0,
            "estimated_direct_cost_usd_range": [0.07, 0.17],
            "worst_case_900s_direct_estimate_usd": 0.303,
            "cumulative_prior_estimated_direct_cost_usd_approx": 0.0721,
            "cost_note": "Direct estimate at checked rates (A10 $0.99/h + 2 CPU cores $0.0473/core/h + 16 GiB $0.008/GiB/h); not a billing cap.",
        },
        "exact_remote_command_after_authorization": "uv run --extra pilot modal run experiments/modal_a10_pythia_sensitivity.py",
    }


def write_sensitivity_dry_run(
    output_root: Path | str,
    config: SensitivityConfig | None = None,
    *,
    m23_metadata_path: Path | str | None = None,
) -> tuple[Path, dict[str, Any]]:
    plan = build_sensitivity_dry_run_plan(config, m23_metadata_path=m23_metadata_path)
    run_dir = create_run_directory(Path(output_root), "pythia_validation_sensitivity_dry_run")
    payload = {"run_id": run_dir.name, **plan}
    write_json(run_dir / "dry_run.json", payload)
    return run_dir, payload


# ---------------------------------------------------------------------------
# Spread selected positions (preselected before inspecting scores)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectedPosition:
    selected_row: int
    scored_index: int
    article_index: int
    article_id: str
    token_position: int
    predicting_position: int
    window_index: int
    window_start: int
    window_end: int
    logit_local_position: int
    target_token_id: int


@dataclass(frozen=True)
class SelectedPositions:
    records: tuple[SelectedPosition, ...]
    allocation_by_article: tuple[tuple[str, int, int, int], ...]
    metadata: Mapping[str, Any]

    @property
    def count(self) -> int:
        return len(self.records)

    @property
    def scored_indices(self) -> tuple[int, ...]:
        return tuple(record.scored_index for record in self.records)

    @property
    def target_token_ids(self) -> tuple[int, ...]:
        return tuple(record.target_token_id for record in self.records)

    def by_window(self) -> dict[int, list[tuple[int, int, int]]]:
        mapping: dict[int, list[tuple[int, int, int]]] = {}
        for record in self.records:
            mapping.setdefault(record.window_index, []).append(
                (
                    record.selected_row,
                    record.logit_local_position,
                    record.scored_index,
                )
            )
        for rows in mapping.values():
            rows.sort()
        return mapping


def allocate_proportional_counts(counts: Sequence[int], total: int) -> list[int]:
    """Hamilton largest-remainder allocation with at least one per article."""
    if not counts:
        raise PythiaSensitivityError("empty counts")
    if any(count <= 0 for count in counts):
        raise PythiaSensitivityError("each article must have at least one eligible target")
    n = len(counts)
    if total < n:
        raise PythiaSensitivityError(
            f"cannot allocate at least one position per article: total={total} < articles={n}"
        )
    population = float(sum(counts))
    raw = [total * count / population for count in counts]
    alloc = [max(1, int(math.floor(value))) for value in raw]
    current = sum(alloc)
    if current > total:
        while current > total:
            candidates = [i for i in range(n) if alloc[i] > 1]
            if not candidates:
                raise PythiaSensitivityError("unable to reduce allocation to total")
            # remove from the article with the smallest fractional remainder (tie: larger allocation, lower index)
            index = min(
                candidates,
                key=lambda i: (raw[i] - math.floor(raw[i]), -alloc[i], i),
            )
            alloc[index] -= 1
            current -= 1
    elif current < total:
        remainders = [(raw[i] - math.floor(raw[i]), i) for i in range(n)]
        remainders.sort(key=lambda item: (-item[0], item[1]))
        pointer = 0
        while current < total:
            index = remainders[pointer % n][1]
            alloc[index] += 1
            current += 1
            pointer += 1
    if sum(alloc) != total or any(value < 1 for value in alloc):
        raise PythiaSensitivityError("proportional allocation failed invariants")
    return alloc


def select_spread_positions(
    plan: fm.ScoringPlan,
    articles: Sequence[fm.ValidationArticle],
    *,
    max_positions: int = DEFAULT_SELECTED_POSITIONS,
) -> SelectedPositions:
    """Preselect deterministic spread target positions across every article."""
    if len(articles) != len(plan.articles):
        raise PythiaSensitivityError("articles and scoring plan length mismatch")
    for article, summary in zip(articles, plan.articles):
        if article.article_id != summary.article_id or article.length != summary.token_count:
            raise PythiaSensitivityError("article/plan identity mismatch")
        if summary.eligible_target_count != max(article.length - 1, 0):
            raise PythiaSensitivityError("article target count mismatch")
    counts = [summary.eligible_target_count for summary in plan.articles]
    total_targets = sum(counts)
    selected_total = min(int(max_positions), int(total_targets))
    allocation = allocate_proportional_counts(counts, selected_total)
    windows_by_article: dict[int, list[tuple[int, fm.ScoringWindow]]] = {}
    for window_index, window in enumerate(plan.windows):
        windows_by_article.setdefault(int(window.article_index), []).append(
            (window_index, window)
        )
    records: list[SelectedPosition] = []
    allocation_rows: list[tuple[str, int, int, int]] = []
    for article_index, (article, summary, alloc) in enumerate(
        zip(articles, plan.articles, allocation)
    ):
        target_count = max(article.length - 1, 0)
        chosen_targets: list[int] = []
        for offset in range(alloc):
            # Centered quantiles over target positions 1..L-1; unique since N >= alloc.
            idx = ((2 * offset + 1) * target_count) // (2 * alloc)
            chosen_targets.append(1 + idx)
        if len(set(chosen_targets)) != alloc or sorted(chosen_targets) != chosen_targets:
            raise PythiaSensitivityError("within-article target selection not unique/sorted")
        allocation_rows.append(
            (article.article_id, target_count, alloc, int(chosen_targets[0]))
        )
        article_windows = windows_by_article.get(article_index, [])
        for target_position in chosen_targets:
            assignment = None
            for window_index, window in article_windows:
                if not window.target_positions:
                    continue
                first = window.target_positions[0]
                last = window.target_positions[-1]
                if first <= target_position <= last:
                    offset = target_position - first
                    if window.target_positions[offset] != target_position:
                        raise PythiaSensitivityError("window target positions not contiguous")
                    assignment = (window_index, window, offset)
                    break
            if assignment is None:
                raise PythiaSensitivityError(
                    f"selected target {target_position} not assigned to any window for {article.article_id}"
                )
            window_index, window, offset = assignment
            scored_index = int(window.scored_indices[offset])
            local_logit = int(window.logit_local_positions[offset])
            target_token_id = int(window.target_token_ids[offset])
            predicting_position = target_position - 1
            if window.article_start + local_logit != predicting_position:
                raise PythiaSensitivityError("predicting position/window start mismatch")
            if local_logit < 0 or local_logit > len(window.token_ids) - 2:
                raise PythiaSensitivityError("local predicting position out of range")
            if window.token_ids[local_logit] != article.tokens[predicting_position]:
                raise PythiaSensitivityError(
                    f"token/window prefix mismatch at {article.article_id}:{predicting_position}"
                )
            if window.token_ids[local_logit + 1] != article.tokens[target_position]:
                raise PythiaSensitivityError(
                    f"target token/window mismatch at {article.article_id}:{target_position}"
                )
            if target_token_id != article.tokens[target_position]:
                raise PythiaSensitivityError("target token id mismatch")
            if window.article_index != article_index:
                raise PythiaSensitivityError("window article index mismatch")
            records.append(
                SelectedPosition(
                    selected_row=-1,
                    scored_index=scored_index,
                    article_index=article_index,
                    article_id=article.article_id,
                    token_position=int(target_position),
                    predicting_position=int(predicting_position),
                    window_index=int(window_index),
                    window_start=int(window.article_start),
                    window_end=int(window.article_end),
                    logit_local_position=local_logit,
                    target_token_id=target_token_id,
                )
            )
    records.sort(key=lambda record: record.scored_index)
    if len(records) != selected_total:
        raise PythiaSensitivityError("selected record count mismatch")
    scored_indices = [record.scored_index for record in records]
    if len(set(scored_indices)) != len(scored_indices):
        raise PythiaSensitivityError("duplicate selected scored index")
    rows = [
        SelectedPosition(
            selected_row=row,
            scored_index=record.scored_index,
            article_index=record.article_index,
            article_id=record.article_id,
            token_position=record.token_position,
            predicting_position=record.predicting_position,
            window_index=record.window_index,
            window_start=record.window_start,
            window_end=record.window_end,
            logit_local_position=record.logit_local_position,
            target_token_id=record.target_token_id,
        )
        for row, record in enumerate(records)
    ]
    covered_articles = {record.article_index for record in rows}
    if covered_articles != set(range(len(articles))):
        raise PythiaSensitivityError("selected positions did not cover every article")
    if sum(allocation) != selected_total or any(value < 1 for value in allocation):
        raise PythiaSensitivityError("allocation invariants failed")
    metadata = {
        "max_positions": int(max_positions),
        "total_targets": int(total_targets),
        "selected_count": int(selected_total),
        "article_count": len(articles),
        "articles_covered": len(covered_articles),
        "at_least_one_per_article": True,
        "all_selected_unique": True,
        "selection_policy": (
            "deterministic Hamilton proportional allocation of up to selected_positions "
            "across all articles with at least one per article, then centered-quantile target "
            "positions over each article's eligible targets 1..L-1; preselected before inspecting scores"
        ),
        "target_positions_rule": "target t uses input row at predicting position t-1 in its assigned window",
        "matching_verifications": {
            "all_articles_covered": True,
            "window_start_plus_local_logit_equals_t_minus_1": True,
            "window_prefix_and_target_tokens_match": True,
            "unique_scored_indices": True,
        },
        "allocation": [
            {
                "article_id": article_id,
                "eligible_target_count": int(count),
                "allocated": int(alloc),
            }
            for article_id, count, alloc, _ in allocation_rows
        ],
    }
    return SelectedPositions(
        records=tuple(rows),
        allocation_by_article=tuple(allocation_rows),
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Scoring with preselected spread positions and scoped diagnostic hooks
# ---------------------------------------------------------------------------


def _extract_block_hidden(
    output: Any,
    *,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    torch: Any,
) -> Any:
    candidates: list[Any] = []

    def collect(item: Any) -> None:
        if torch.is_tensor(item) and item.ndim == 3:
            candidates.append(item)
        elif isinstance(item, (tuple, list)):
            for sub in item:
                collect(sub)

    collect(output)
    for tensor in candidates:
        if tuple(tensor.shape) == (batch_size, seq_len, hidden_size):
            return tensor
    shapes = [tuple(t.shape) for t in candidates]
    raise PythiaSensitivityError(
        f"could not extract post-block hidden tensor with shape "
        f"{(batch_size, seq_len, hidden_size)}; candidates={shapes}"
    )


def score_sensitivity_variant(
    *,
    backbone: Any,
    head: Any,
    plan: fm.ScoringPlan,
    pad_token_id: int,
    device: str,
    batch_windows: int,
    head_chunk_positions: int,
    variant_name: str,
    selected: SelectedPositions | None = None,
    dense_reference: Any | None = None,
    collect_dense_reference: bool = False,
    compute_kl: bool = False,
    compute_selected_nll: bool = False,
    dense_self_kl_tolerance: float = DENSE_SELF_KL_TOL,
    capture_dense_inputs: bool = False,
    dense_input_specs: Sequence[tuple[int, Any]] | None = None,
    capture_post_block_hidden: bool = False,
    post_block_specs: Sequence[tuple[int, Any]] | None = None,
    hidden_size: int | None = None,
) -> dict[str, Any]:
    """Score whole-article plan with optional selected-subset NLL/KL and hooks."""
    torch = pp._torch()
    if batch_windows <= 0 or head_chunk_positions <= 0:
        raise PythiaSensitivityError("batch/head chunk sizes must be positive")
    if (collect_dense_reference or compute_kl or compute_selected_nll or capture_dense_inputs or capture_post_block_hidden) and selected is None:
        raise PythiaSensitivityError("selected positions are required for subset/KL/capture options")
    if capture_dense_inputs and not dense_input_specs:
        raise PythiaSensitivityError("dense_input_specs are required when capturing dense inputs")
    if capture_post_block_hidden and (not post_block_specs or hidden_size is None):
        raise PythiaSensitivityError("post_block_specs/hidden_size are required for hidden capture")
    k_selected = selected.count if selected is not None else 0
    selected_scored_indices = list(selected.scored_indices) if selected is not None else []
    selected_target_token_ids = list(selected.target_token_ids) if selected is not None else []
    selected_by_window = selected.by_window() if selected is not None else {}
    vocab_size = int(head.out_features)
    if k_selected > 0:
        if len(selected_scored_indices) != k_selected or len(set(selected_scored_indices)) != k_selected:
            raise PythiaSensitivityError("selected scored indices invalid")
    if collect_dense_reference:
        dense_reference = torch.empty(
            (k_selected, vocab_size), dtype=torch.float32, device=device
        )
    elif compute_kl:
        if dense_reference is None or tuple(dense_reference.shape) != (k_selected, vocab_size):
            raise PythiaSensitivityError("dense reference log-prob shape mismatch")
    if not collect_dense_reference and dense_reference is None and compute_kl:
        raise PythiaSensitivityError("compute_kl requires a dense reference")

    # Precompute selected rows per batch (batch_row, local_token_index, selected_row).
    batch_selected_rows: list[list[tuple[int, int, int]]] = []
    for batch_start in range(0, len(plan.windows), batch_windows):
        batch = plan.windows[batch_start : batch_start + batch_windows]
        rows: list[tuple[int, int, int]] = []
        for batch_row in range(len(batch)):
            window_index = batch_start + batch_row
            for sel_row, local_j, _scored in selected_by_window.get(window_index, []):
                rows.append((batch_row, int(local_j), int(sel_row)))
        batch_selected_rows.append(rows)
    state: dict[str, Any] = {
        "rows": [],
        "mask": None,
        "batch_size": 0,
        "seq_len": 0,
    }
    dense_input_buffers: dict[int, Any] = {}
    dense_input_counts: dict[int, int] = {}
    post_hidden_buffers: dict[int, Any] = {}
    post_hidden_counts: dict[int, int] = {}
    handles: list[Any] = []
    dense_input_specs = list(dense_input_specs or [])
    post_block_specs = list(post_block_specs or [])

    def input_pre_hook(layer_index: int) -> Callable[[Any, tuple[Any, ...]], None]:
        def _hook(_module: Any, args: tuple[Any, ...]) -> None:
            if not args or not torch.is_tensor(args[0]):
                raise PythiaSensitivityError("dense input hook did not receive tensor")
            tensor = args[0]
            if tensor.ndim != 3:
                raise PythiaSensitivityError("dense input hook expected [B,T,K] tensor")
            rows = state["rows"]
            if not rows:
                return
            buffer = dense_input_buffers.get(layer_index)
            if buffer is None:
                buffer = torch.empty(
                    (k_selected, int(tensor.shape[-1])),
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                dense_input_buffers[layer_index] = buffer
                dense_input_counts[layer_index] = 0
            mask = state["mask"]
            for batch_row, local_j, sel_row in rows:
                if int(mask[batch_row, local_j].item()) != 1:
                    raise PythiaSensitivityError("selected dense input row is padded")
                buffer[sel_row].copy_(tensor[batch_row, local_j].detach())
                dense_input_counts[layer_index] += 1

        return _hook

    def output_hook(layer_index: int) -> Callable[[Any, Any, Any], None]:
        def _hook(_module: Any, _args: Any, output: Any) -> None:
            rows = state["rows"]
            if not rows:
                return
            hidden = _extract_block_hidden(
                output,
                batch_size=int(state["batch_size"]),
                seq_len=int(state["seq_len"]),
                hidden_size=int(hidden_size),
                torch=torch,
            )
            buffer = post_hidden_buffers.get(layer_index)
            if buffer is None:
                buffer = torch.empty(
                    (k_selected, int(hidden_size)),
                    dtype=hidden.dtype,
                    device=hidden.device,
                )
                post_hidden_buffers[layer_index] = buffer
                post_hidden_counts[layer_index] = 0
            mask = state["mask"]
            for batch_row, local_j, sel_row in rows:
                if int(mask[batch_row, local_j].item()) != 1:
                    raise PythiaSensitivityError("selected post-block hidden row is padded")
                buffer[sel_row].copy_(hidden[batch_row, local_j].detach())
                post_hidden_counts[layer_index] += 1

        return _hook

    try:
        if capture_dense_inputs:
            for layer_index, module in dense_input_specs:
                if pp.module_forward_pre_hook_count(module) != 0:
                    raise PythiaSensitivityError(
                        f"dense input module layer {layer_index} already has pre-hook"
                    )
                handles.append(module.register_forward_pre_hook(input_pre_hook(int(layer_index))))
        if capture_post_block_hidden:
            for layer_index, module in post_block_specs:
                if len(getattr(module, "_forward_hooks", {})) != 0:
                    raise PythiaSensitivityError(
                        f"post-block module layer {layer_index} already has forward hook"
                    )
                handles.append(module.register_forward_hook(output_hook(int(layer_index))))

        started = time.perf_counter()
        article_sums = torch.zeros(len(plan.articles), dtype=torch.float64, device=device)
        article_counts = [0] * len(plan.articles)
        kl_sum = torch.zeros((), dtype=torch.float64, device=device)
        kl_count = 0
        selected_nll_sum = torch.zeros((), dtype=torch.float64, device=device)
        selected_count = 0
        kl_min_row = None
        cursor = 0
        batches = 0
        max_batch_targets = 0
        with torch.inference_mode():
            for batch_index, batch_start in enumerate(
                range(0, len(plan.windows), batch_windows)
            ):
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
                state["rows"] = batch_selected_rows[batch_index]
                state["mask"] = attention_mask
                state["batch_size"] = batch_size
                state["seq_len"] = max_length
                try:
                    hidden = fm.call_backbone(backbone, input_ids, attention_mask)
                finally:
                    state["rows"] = []
                    state["mask"] = None
                    state["batch_size"] = 0
                    state["seq_len"] = 0
                if hidden.ndim != 3 or int(hidden.shape[0]) != batch_size:
                    raise PythiaSensitivityError("backbone hidden shape mismatch")
                if int(hidden.shape[1]) < max_length:
                    raise PythiaSensitivityError("backbone hidden shorter than input")
                if int(hidden.shape[2]) != int(head.in_features):
                    raise PythiaSensitivityError("backbone hidden width mismatch")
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
                        torch.tensor(window.target_token_ids, dtype=torch.long, device=device)
                    )
                    article_indices_rows.extend(
                        [int(window.article_index)] * len(window.logit_local_positions)
                    )
                    expected_start = cursor
                    expected_end = cursor + len(window.logit_local_positions)
                    if window.scored_indices[0] != expected_start or window.scored_indices[-1] != expected_end - 1:
                        raise PythiaSensitivityError("window scored index order mismatch")
                    cursor += len(window.logit_local_positions)
                    article_counts[int(window.article_index)] += len(window.logit_local_positions)
                del hidden
                if not hidden_chunks:
                    raise PythiaSensitivityError("batch produced no scoring targets")
                flat_hidden = torch.cat(hidden_chunks, dim=0)
                target_ids = torch.cat(target_ids_list, dim=0)
                n_targets = int(flat_hidden.shape[0])
                if len(article_indices_rows) != n_targets:
                    raise PythiaSensitivityError("article row mapping mismatch")
                max_batch_targets = max(max_batch_targets, n_targets)
                row_article_index = torch.tensor(
                    article_indices_rows, dtype=torch.long, device=device
                )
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
                        raise PythiaSensitivityError(
                            f"non-finite target log-probabilities in {variant_name}"
                        )
                    target_nll = -target_log_probs.double()
                    article_sums.index_add_(
                        0, row_article_index[chunk_start:chunk_end], target_nll
                    )
                    if k_selected > 0:
                        g_start = batch_cursor + chunk_start
                        g_end = g_start + chunk_len
                        left = bisect.bisect_left(selected_scored_indices, g_start)
                        right = bisect.bisect_left(selected_scored_indices, g_end)
                        if right > left:
                            local_row_values = [
                                selected_scored_indices[pos] - g_start
                                for pos in range(left, right)
                            ]
                            local_rows = torch.tensor(
                                local_row_values, dtype=torch.long, device=device
                            )
                            sel_log_probs = log_probs.index_select(0, local_rows)
                            sel_targets = torch.tensor(
                                selected_target_token_ids[left:right],
                                dtype=torch.long,
                                device=device,
                            )
                            sel_target_logp = sel_log_probs[
                                torch.arange(right - left, dtype=torch.long, device=device),
                                sel_targets,
                            ]
                            if compute_selected_nll:
                                if not bool(torch.isfinite(sel_target_logp).all().item()):
                                    raise PythiaSensitivityError(
                                        f"non-finite selected log-probabilities in {variant_name}"
                                    )
                                selected_nll_sum = selected_nll_sum + (-sel_target_logp.double()).sum()
                                selected_count += right - left
                            if collect_dense_reference:
                                dense_reference[left:right] = sel_log_probs.detach()
                            if compute_kl:
                                dense_rows = dense_reference[left:right]
                                if not bool(torch.isfinite(dense_rows).all().item()):
                                    raise PythiaSensitivityError("non-finite dense reference log-probs")
                                probs = torch.exp(dense_rows)
                                diff = dense_rows - sel_log_probs
                                kl_rows = torch.sum(probs * diff, dim=1, dtype=torch.float64)
                                if not bool(torch.isfinite(kl_rows).all().item()):
                                    raise PythiaSensitivityError("non-finite KL row")
                                row_min = float(kl_rows.min().item())
                                kl_min_row = row_min if kl_min_row is None else min(kl_min_row, row_min)
                                kl_sum = kl_sum + kl_rows.sum()
                                kl_count += right - left
                    del logits_chunk, log_probs
                del flat_hidden, target_ids, hidden_chunks, target_ids_list
                batches += 1
    finally:
        for handle in handles:
            handle.remove()
    if capture_dense_inputs:
        for layer_index, module in dense_input_specs:
            if pp.module_forward_pre_hook_count(module) != 0:
                raise PythiaSensitivityError(
                    f"dense input hook not removed on layer {layer_index}"
                )
            if dense_input_counts.get(int(layer_index), 0) != k_selected:
                raise PythiaSensitivityError(
                    f"dense input hook layer {layer_index} captured "
                    f"{dense_input_counts.get(int(layer_index), 0)} != {k_selected}"
                )
            if int(layer_index) not in dense_input_buffers:
                raise PythiaSensitivityError("dense input buffer missing")
    if capture_post_block_hidden:
        for layer_index, module in post_block_specs:
            if len(getattr(module, "_forward_hooks", {})) != 0:
                raise PythiaSensitivityError(
                    f"post-block hook not removed on layer {layer_index}"
                )
            if post_hidden_counts.get(int(layer_index), 0) != k_selected:
                raise PythiaSensitivityError(
                    f"post-block hook layer {layer_index} captured "
                    f"{post_hidden_counts.get(int(layer_index), 0)} != {k_selected}"
                )
            if int(layer_index) not in post_hidden_buffers:
                raise PythiaSensitivityError("post-block hidden buffer missing")
    if cursor != plan.total_targets:
        raise PythiaSensitivityError(
            f"scored target count {cursor} != plan total {plan.total_targets}"
        )
    expected_counts = [int(a.eligible_target_count) for a in plan.articles]
    if article_counts != expected_counts:
        raise PythiaSensitivityError(f"per-article scored counts mismatch in {variant_name}")
    if compute_selected_nll and selected_count != k_selected:
        raise PythiaSensitivityError(
            f"selected NLL count {selected_count} != {k_selected} in {variant_name}"
        )
    if compute_kl and kl_count != k_selected:
        raise PythiaSensitivityError(
            f"KL selected count {kl_count} != {k_selected} in {variant_name}"
        )
    sums_cpu = article_sums.detach().to(device="cpu", dtype=torch.float64).tolist()
    if not all(math.isfinite(float(v)) for v in sums_cpu):
        raise PythiaSensitivityError(f"non-finite article NLL sums in {variant_name}")
    total_nll = float(sum(float(v) for v in sums_cpu))
    total_tokens = int(sum(article_counts))
    if total_tokens != plan.total_targets:
        raise PythiaSensitivityError("scored total token mismatch")
    selected_nll_value = float(selected_nll_sum.item()) if compute_selected_nll else None
    mean_kl = float(kl_sum.item()) / kl_count if kl_count > 0 else None
    if mean_kl is not None and not math.isfinite(mean_kl):
        raise PythiaSensitivityError("non-finite mean forward KL")
    result: dict[str, Any] = {
        "variant_name": variant_name,
        "article_ids": [summary.article_id for summary in plan.articles],
        "article_nll_sums": [float(v) for v in sums_cpu],
        "article_token_counts": [int(v) for v in article_counts],
        "nll_sum_total": total_nll,
        "total_token_count": total_tokens,
        "mean_nll": total_nll / max(1, total_tokens),
        "kl_sum_nats": float(kl_sum.item()) if compute_kl else None,
        "kl_count": int(kl_count) if compute_kl else 0,
        "mean_forward_kl_nats": mean_kl,
        "kl_min_row": kl_min_row,
        "dense_reference_filled": int(k_selected) if collect_dense_reference else None,
        "dense_reference": dense_reference if collect_dense_reference else None,
        "selected_nll_sum": selected_nll_value,
        "selected_count": int(selected_count) if compute_selected_nll else 0,
        "selected_mean_nll": (
            selected_nll_value / selected_count
            if compute_selected_nll and selected_count > 0 and selected_nll_value is not None
            else None
        ),
        "batches": batches,
        "windows": len(plan.windows),
        "max_batch_targets": max_batch_targets,
        "finite": True,
        "elapsed_seconds": time.perf_counter() - started,
        "captured_dense_inputs": dense_input_buffers if capture_dense_inputs else None,
        "captured_post_block_hidden": post_hidden_buffers if capture_post_block_hidden else None,
        "capture_meta": {
            "dense_input_counts": dict(dense_input_counts),
            "post_block_hidden_counts": dict(post_hidden_counts),
            "dense_input_hook_counts_after": {
                int(layer): pp.module_forward_pre_hook_count(module)
                for layer, module in dense_input_specs
            },
            "post_block_hook_counts_after": {
                int(layer): len(getattr(module, "_forward_hooks", {}))
                for layer, module in post_block_specs
            },
        },
    }
    if collect_dense_reference:
        if dense_reference is None or not bool(torch.isfinite(dense_reference).all().item()):
            raise PythiaSensitivityError("non-finite dense reference log-probs")
        if compute_selected_nll:
            target_ids = torch.tensor(
                selected_target_token_ids, dtype=torch.long, device=device
            )
            row_idx = torch.arange(k_selected, dtype=torch.long, device=device)
            ref_nll = float(-dense_reference[row_idx, target_ids].double().sum().item())
            if abs(ref_nll - float(selected_nll_value or 0.0)) > 1e-3 * max(1.0, abs(ref_nll)):
                raise PythiaSensitivityError(
                    "dense reference gathered NLL differs from selected NLL sum"
                )
            result["dense_reference_nll_check_abs_diff"] = abs(
                ref_nll - float(selected_nll_value or 0.0)
            )
        if compute_kl:
            if mean_kl is None or abs(float(mean_kl)) > dense_self_kl_tolerance:
                raise PythiaSensitivityError(
                    f"dense self-KL check failed: {mean_kl} > {dense_self_kl_tolerance}"
                )
            result["dense_self_kl_abs"] = abs(float(mean_kl))
            result["dense_self_kl_tolerance"] = dense_self_kl_tolerance
    return result


# ---------------------------------------------------------------------------
# Factor construction across alphas with per-layer streaming workspace
# ---------------------------------------------------------------------------


MOMENT_FIELDS = [
    "layer_index",
    "alpha",
    "train_rows",
    "eligible_rows",
    "trace",
    "trace_over_k",
    "lambda_reg",
    "alpha_value",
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
    "alpha",
    "rank",
    "method",
    "check",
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
    "alpha",
    "rank",
    "matrix",
    "weight_squared_error",
    "weight_relative_squared_error",
    "train_regularized_objective_squared",
    "direct_weight_energy_squared",
    "spectral_total_energy_squared",
    "discarded_energy",
    "retained_energy_fraction",
]

FACTOR_DIAGNOSTIC_FIELDS = [
    "layer_index",
    "alpha",
    "rank",
    "stage",
    "status",
    "error",
]


def _chunked_forward_squared_norm(
    inputs_fp32: Any, module_weight_fp32: Any, *, chunk_rows: int = 256
) -> float:
    torch = pp._torch()
    rows = int(inputs_fp32.shape[0])
    total = 0.0
    for start in range(0, rows, int(chunk_rows)):
        end = min(rows, start + int(chunk_rows))
        output = inputs_fp32[start:end] @ module_weight_fp32
        total += float(torch.sum(output.double().square()).item())
    return total


def factor_bank_key(method: str, alpha: float | None, rank: int) -> tuple[str, float | None, int]:
    return (
        str(method),
        None if alpha is None else float(alpha),
        int(rank),
    )


def build_sensitivity_factor_bank(
    *,
    config: SensitivityConfig,
    target_infos: Sequence[Mapping[str, Any]],
    accumulators: Sequence[Any],
    device: str,
    selected_dense_inputs_by_layer: Mapping[int, Any] | None = None,
) -> dict[str, Any]:
    """Construct factors for T1536 and AA alphas/ranks with alpha-dependent checks."""
    torch = pp._torch()
    from .low_rank import ActivationAwareSVD, TruncatedSVD

    base = config.base
    layer_indices = tuple(base.layer_indices)
    ranks = [int(r) for r in base.ranks]
    alphas = [float(a) for a in config.alphas]
    reference_alpha = float(config.reference_alpha)
    max_rank = max(ranks)
    first_rank = min(ranks)  # production 1024; tests min rank
    if len(target_infos) != len(layer_indices) or len(accumulators) != len(layer_indices):
        raise PythiaSensitivityError("factor construction layer count mismatch")
    k, n = base.expected_in_features, base.expected_out_features
    if max_rank > min(k, n):
        raise PythiaSensitivityError("configured rank exceeds min(K,N)")
    factor_bank: dict[tuple[str, float | None, int], list[Any]] = {}
    for alpha in alphas:
        for rank in ranks:
            factor_bank[factor_bank_key("activation_aware_svd", alpha, rank)] = []
    trunc_key = factor_bank_key("truncated_svd", None, max_rank)
    factor_bank[trunc_key] = []
    moment_rows: list[dict[str, Any]] = []
    check_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    local_error_rows: list[dict[str, Any]] = []
    factor_cache_bytes = 0
    layer_positions = {int(layer): pos for pos, layer in enumerate(layer_indices)}
    local_pair_aa_id = f"activation_aware_svd_r{first_rank}"
    local_pair_t_id = f"truncated_svd_r{max_rank}"
    started = time.perf_counter()
    for position, (layer_index, info) in enumerate(zip(layer_indices, target_infos)):
        layer_started = time.perf_counter()
        layer_key_values: dict[tuple[str, float | None, int], Any] = {
            key: None for key in factor_bank
        }
        module = info["module"]
        if module.weight.dtype != torch.bfloat16 or module.bias is None or module.bias.dtype != torch.bfloat16:
            raise PythiaSensitivityError(f"layer {layer_index} dense reference is not BF16")
        weight_math_bf16 = module.weight.detach().T.contiguous()
        weight_fp32 = weight_math_bf16.float().contiguous()
        if tuple(weight_fp32.shape) != (k, n):
            raise PythiaSensitivityError(f"layer {layer_index} weight shape mismatch")
        accumulator = accumulators[position]
        if accumulator.eligible_rows != base.train_rows:
            raise PythiaSensitivityError(
                f"layer {layer_index} moment rows {accumulator.eligible_rows} != {base.train_rows}"
            )
        moment_fp32 = accumulator.covariance().to(device=device, dtype=torch.float32).contiguous()
        if tuple(moment_fp32.shape) != (k, k):
            raise PythiaSensitivityError(f"layer {layer_index} moment shape mismatch")
        if not bool(torch.isfinite(moment_fp32).all().item()):
            raise PythiaSensitivityError(f"layer {layer_index} non-finite moment")
        trace = float(torch.trace(moment_fp32).item())
        trace_over_k = trace / float(k)
        if not (math.isfinite(trace_over_k) and trace_over_k > 0.0):
            raise PythiaSensitivityError(f"layer {layer_index} degenerate trace/K")
        moment_symmetric = (0.5 * (moment_fp32 + moment_fp32.T)).contiguous()
        weight_energy_squared = float(torch.sum(weight_fp32.double().square()).item())
        if not (math.isfinite(weight_energy_squared) and weight_energy_squared > 0.0):
            raise PythiaSensitivityError(f"layer {layer_index} invalid weight energy")
        alpha_lambdas: dict[float, float] = {}
        for alpha in alphas:
            lambda_reg = alpha * trace_over_k
            alpha_lambdas[alpha] = lambda_reg
            try:
                conditioning = pp._validate_moment_conditioning(
                    moment_fp32, trace_over_k=trace_over_k, regularization=lambda_reg
                )
            except Exception as exc:
                diagnostic_rows.append(
                    {
                        "layer_index": int(layer_index),
                        "alpha": alpha,
                        "rank": None,
                        "stage": "moment_conditioning",
                        "status": "failed",
                        "error": repr(exc),
                    }
                )
                continue
            moment_rows.append(
                {
                    "layer_index": int(layer_index),
                    "alpha": format_alpha(alpha),
                    "train_rows": int(base.train_rows),
                    "eligible_rows": int(accumulator.eligible_rows),
                    "trace": trace,
                    "trace_over_k": trace_over_k,
                    "lambda_reg": lambda_reg,
                    "alpha_value": float(alpha),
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
        conditioning_seconds = time.perf_counter() - layer_started

        # One W SVD per layer, reused for T max-rank factors and truncated checks all ranks.
        truncated_state = None
        truncated_residuals: dict[int, Any] = {}
        try:
            w_started = time.perf_counter()
            truncated_state = TruncatedSVD(weight_fp32)
            w_svd_seconds = time.perf_counter() - w_started
            weight_squared_spectrum = truncated_state.singular_spectrum.square()
            weight_spectral_total = float(weight_squared_spectrum.sum().item())
        except Exception as exc:
            w_svd_seconds = time.perf_counter() - w_started if "w_started" in locals() else 0.0
            diagnostic_rows.append(
                {
                    "layer_index": int(layer_index),
                    "alpha": None,
                    "rank": max_rank,
                    "stage": "truncated_svd",
                    "status": "failed",
                    "error": repr(exc),
                }
            )
            truncated_state = None
        if truncated_state is not None:
            try:
                for rank in ranks:
                    factors_t = truncated_state.factors(rank)
                    approximation = factors_t.reconstruct()
                    residual = weight_fp32 - approximation
                    weight_error_squared = float(torch.sum(residual.double().square()).item())
                    discarded = float(weight_squared_spectrum[rank:].sum().item())
                    tolerance = pp.ENERGY_IDENTITY_ABS_TOL + pp.ENERGY_IDENTITY_REL_TOL * max(
                        1.0, abs(discarded)
                    )
                    diff = abs(weight_error_squared - discarded)
                    check_rows.append(
                        {
                            "layer_index": int(layer_index),
                            "alpha": None,
                            "rank": int(rank),
                            "method": "truncated_svd",
                            "check": "truncated_svd_discarded_energy_identity",
                            "passed": bool(diff <= tolerance),
                            "computed_value": weight_error_squared,
                            "diagnostic_value": discarded,
                            "abs_difference": diff,
                            "tolerance": tolerance,
                            "activation_minus_truncated": None,
                        }
                    )
                    truncated_residuals[rank] = residual
                    summary_rows.append(
                        {
                            "layer_index": int(layer_index),
                            "method": "truncated_svd",
                            "alpha": None,
                            "rank": int(rank),
                            "matrix": "W",
                            "weight_squared_error": weight_error_squared,
                            "weight_relative_squared_error": weight_error_squared
                            / weight_energy_squared,
                            "train_regularized_objective_squared": None,
                            "direct_weight_energy_squared": weight_energy_squared,
                            "spectral_total_energy_squared": weight_spectral_total,
                            "discarded_energy": discarded,
                            "retained_energy_fraction": float(
                                weight_squared_spectrum[:rank].sum().item()
                            )
                            / weight_spectral_total
                            if weight_spectral_total > 0.0
                            else 1.0,
                        }
                    )
                    if rank == max_rank:
                        weight_a = factors_t.A.T.contiguous().to(dtype=torch.bfloat16)
                        weight_b = factors_t.B.T.contiguous().to(dtype=torch.bfloat16)
                        if tuple(weight_a.shape) != (rank, k) or tuple(weight_b.shape) != (n, rank):
                            raise PythiaSensitivityError("truncated BF16 factor shape mismatch")
                        layer_key_values[trunc_key] = (weight_a, weight_b)
                        factor_cache_bytes += int(
                            weight_a.numel() * weight_a.element_size()
                            + weight_b.numel() * weight_b.element_size()
                        )
                    del factors_t, approximation
            except Exception as exc:
                diagnostic_rows.append(
                    {
                        "layer_index": int(layer_index),
                        "alpha": None,
                        "rank": None,
                        "stage": "truncated_checks",
                        "status": "failed",
                        "error": repr(exc),
                    }
                )

        local_denominator = None
        selected_x = None
        if selected_dense_inputs_by_layer is not None and int(layer_index) in selected_dense_inputs_by_layer:
            selected_x = selected_dense_inputs_by_layer[int(layer_index)].to(
                device=device, dtype=torch.float32
            )
            local_denominator = _chunked_forward_squared_norm(selected_x, weight_fp32)
            if not (math.isfinite(local_denominator) and local_denominator > 0.0):
                diagnostic_rows.append(
                    {
                        "layer_index": int(layer_index),
                        "alpha": None,
                        "rank": None,
                        "stage": "local_projection_denominator",
                        "status": "failed",
                        "error": f"invalid denominator {local_denominator}",
                    }
                )
                selected_x = None

        # Activation-aware SVD per alpha; reuse across ranks and half subsets.
        activation_states: dict[float, Any] = {}
        for alpha in alphas:
            if alpha not in alpha_lambdas:
                continue
            lambda_reg = alpha_lambdas[alpha]
            state = None
            try:
                rw_started = time.perf_counter()
                state = ActivationAwareSVD(
                    weight_fp32, moment_symmetric, regularization=lambda_reg
                )
                rw_svd_seconds = time.perf_counter() - rw_started
                activation_states[alpha] = state
                transformed_squared = state.transformed_singular_spectrum.square()
                transformed_total = float(transformed_squared.sum().item())
            except Exception as exc:
                rw_svd_seconds = time.perf_counter() - rw_started if "rw_started" in locals() else 0.0
                diagnostic_rows.append(
                    {
                        "layer_index": int(layer_index),
                        "alpha": alpha,
                        "rank": None,
                        "stage": "activation_aware_svd",
                        "status": "failed",
                        "error": repr(exc),
                    }
                )
                state = None
            if state is None:
                continue
            try:
                metric_factor = state.metric_factor
                for rank in ranks:
                    try:
                        factors = state.factors(rank)
                        approximation = factors.reconstruct()
                        residual = weight_fp32 - approximation
                        weight_error_squared = float(torch.sum(residual.double().square()).item())
                        objective = float(state.weighted_error(approximation))
                        discarded = float(transformed_squared[rank:].sum().item())
                        obj_tol = pp.ENERGY_IDENTITY_ABS_TOL + pp.ENERGY_IDENTITY_REL_TOL * max(
                            1.0, abs(discarded)
                        )
                        obj_diff = abs(objective - discarded)
                        check_rows.append(
                            {
                                "layer_index": int(layer_index),
                                "alpha": alpha,
                                "rank": int(rank),
                                "method": "activation_aware_svd",
                                "check": "activation_aware_weighted_objective_identity",
                                "passed": bool(obj_diff <= obj_tol),
                                "computed_value": objective,
                                "diagnostic_value": discarded,
                                "abs_difference": obj_diff,
                                "tolerance": obj_tol,
                                "activation_minus_truncated": None,
                            }
                        )
                        truncated_residual = truncated_residuals.get(rank)
                        if truncated_residual is not None:
                            transformed_trunc = metric_factor @ truncated_residual
                            objective_trunc = float(
                                torch.sum(transformed_trunc.double().square()).item()
                            )
                            opt_tol = pp.WEIGHTED_OPTIMALITY_ABS_TOL + pp.WEIGHTED_OPTIMALITY_REL_TOL * max(
                                1.0, abs(objective_trunc)
                            )
                            opt_diff = objective - objective_trunc
                            check_rows.append(
                                {
                                    "layer_index": int(layer_index),
                                    "alpha": alpha,
                                    "rank": int(rank),
                                    "method": "activation_aware_svd",
                                    "check": "weighted_optimality_vs_truncated_svd",
                                    "passed": bool(opt_diff <= opt_tol),
                                    "computed_value": objective,
                                    "diagnostic_value": objective_trunc,
                                    "abs_difference": None,
                                    "tolerance": opt_tol,
                                    "activation_minus_truncated": opt_diff,
                                }
                            )
                            if math.isclose(alpha, reference_alpha, rel_tol=0.0, abs_tol=1e-12):
                                for row in summary_rows:
                                    if (
                                        row["layer_index"] == int(layer_index)
                                        and row["method"] == "truncated_svd"
                                        and row["rank"] == int(rank)
                                    ):
                                        row["train_regularized_objective_squared"] = objective_trunc
                            del transformed_trunc
                        summary_rows.append(
                            {
                                "layer_index": int(layer_index),
                                "method": "activation_aware_svd",
                                "alpha": alpha,
                                "rank": int(rank),
                                "matrix": "R_W",
                                "weight_squared_error": weight_error_squared,
                                "weight_relative_squared_error": weight_error_squared
                                / weight_energy_squared,
                                "train_regularized_objective_squared": objective,
                                "direct_weight_energy_squared": weight_energy_squared,
                                "spectral_total_energy_squared": transformed_total,
                                "discarded_energy": discarded,
                                "retained_energy_fraction": float(
                                    transformed_squared[:rank].sum().item()
                                )
                                / transformed_total
                                if transformed_total > 0.0
                                else 1.0,
                            }
                        )
                        # Local M2.3-style FP32 projection error on identical dense inputs for AA first-rank reference alpha.
                        if (
                            selected_x is not None
                            and local_denominator is not None
                            and math.isclose(alpha, reference_alpha, rel_tol=0.0, abs_tol=1e-12)
                            and rank == first_rank
                        ):
                            numerator = _chunked_forward_squared_norm(selected_x, -residual)
                            local_error_rows.append(
                                {
                                    "layer_index": int(layer_index),
                                    "variant_id": local_pair_aa_id,
                                    "method": "activation_aware_svd",
                                    "rank": int(rank),
                                    "alpha": alpha,
                                    "selected_rows": int(selected_x.shape[0]),
                                    "numerator_squared": numerator,
                                    "denominator_squared": local_denominator,
                                    "relative_squared_error": numerator / local_denominator,
                                    "convention": (
                                        "M2.3 pre-bias/pre-GELU relative squared output error: "
                                        "sum||X(W-W_hat)||^2 / sum||XW||^2; original FP32 factors before BF16 rounding; "
                                        "BF16 dense inputs at predicting position t-1 promoted to FP32"
                                    ),
                                }
                            )
                            del numerator
                        # Local projection error for truncated max rank at reference alpha (only once).
                        if (
                            selected_x is not None
                            and local_denominator is not None
                            and math.isclose(alpha, reference_alpha, rel_tol=0.0, abs_tol=1e-12)
                            and rank == max_rank
                        ):
                            truncated_residual = truncated_residuals.get(rank)
                            if truncated_residual is not None:
                                numerator = _chunked_forward_squared_norm(
                                    selected_x, -truncated_residual
                                )
                                local_error_rows.append(
                                    {
                                        "layer_index": int(layer_index),
                                        "variant_id": local_pair_t_id,
                                        "method": "truncated_svd",
                                        "rank": int(rank),
                                        "alpha": None,
                                        "selected_rows": int(selected_x.shape[0]),
                                        "numerator_squared": numerator,
                                        "denominator_squared": local_denominator,
                                        "relative_squared_error": numerator / local_denominator,
                                        "convention": (
                                            "M2.3 pre-bias/pre-GELU relative squared output error: "
                                            "sum||X(W-W_hat)||^2 / sum||XW||^2; original FP32 factors before BF16 rounding; "
                                            "BF16 dense inputs at predicting position t-1 promoted to FP32"
                                        ),
                                    }
                                )
                                del numerator
                        weight_a = factors.A.T.contiguous().to(dtype=torch.bfloat16)
                        weight_b = factors.B.T.contiguous().to(dtype=torch.bfloat16)
                        if tuple(weight_a.shape) != (rank, k) or tuple(weight_b.shape) != (n, rank):
                            raise PythiaSensitivityError("activation BF16 factor shape mismatch")
                        layer_key_values[
                            factor_bank_key("activation_aware_svd", alpha, rank)
                        ] = (weight_a, weight_b)
                        factor_cache_bytes += int(
                            weight_a.numel() * weight_a.element_size()
                            + weight_b.numel() * weight_b.element_size()
                        )
                        del factors, approximation, residual
                    except Exception as exc:
                        diagnostic_rows.append(
                            {
                                "layer_index": int(layer_index),
                                "alpha": alpha,
                                "rank": int(rank),
                                "stage": "activation_aware_factors_checks",
                                "status": "failed",
                                "error": repr(exc),
                            }
                        )
            except Exception as exc:
                diagnostic_rows.append(
                    {
                        "layer_index": int(layer_index),
                        "alpha": alpha,
                        "rank": None,
                        "stage": "activation_aware_checks",
                        "status": "failed",
                        "error": repr(exc),
                    }
                )
            finally:
                # keep state only until all ranks done for this alpha
                pass
        # Release per-layer workspace.
        for state in activation_states.values():
            del state
        activation_states.clear()
        for residual in truncated_residuals.values():
            del residual
        truncated_residuals.clear()
        del truncated_state, moment_symmetric, moment_fp32, weight_fp32
        if selected_x is not None:
            del selected_x
        for key in factor_bank:
            factor_bank[key].append(layer_key_values[key])
        timing_rows.append(
            {
                "layer_index": int(layer_index),
                "conditioning_seconds": conditioning_seconds,
                "layer_total_seconds": time.perf_counter() - layer_started,
            }
        )
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    for key, values in factor_bank.items():
        if len(values) != len(layer_indices):
            raise PythiaSensitivityError(f"factor bank {key} has wrong layer count")
    return {
        "factor_bank": factor_bank,
        "moment_rows": moment_rows,
        "check_rows": check_rows,
        "summary_rows": summary_rows,
        "diagnostic_rows": diagnostic_rows,
        "timing_rows": timing_rows,
        "local_error_rows": local_error_rows,
        "factor_cache_bytes": factor_cache_bytes,
        "factor_cache_mib": factor_cache_bytes / 1024**2,
        "svd_count_expected": len(layer_indices) * (1 + len(alphas)),
        "elapsed_seconds": time.perf_counter() - started,
        "layer_positions": layer_positions,
        "local_pair_ids": [local_pair_aa_id, local_pair_t_id],
        "alphar_lambdas_note": "lambda_l=alpha*trace(C_l)/K per layer and alpha",
    }


# ---------------------------------------------------------------------------
# Subset replacement/restoration and condition validity
# ---------------------------------------------------------------------------


def install_subset_variant(
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    factors_by_layer: Mapping[int, tuple[Any, Any]],
    *,
    replaced_layers: Sequence[int],
    method: str,
    rank: int,
    condition_id: str,
    require_bfloat16: bool = True,
) -> dict[str, Any]:
    torch = pp._torch()
    replaced = tuple(int(layer) for layer in replaced_layers)
    if len(set(replaced)) != len(replaced) or not replaced:
        raise PythiaSensitivityError("replaced_layers must be non-empty unique")
    info_by_layer = {int(info["layer_index"]): info for info in target_infos}
    if any(layer not in info_by_layer for layer in replaced):
        raise PythiaSensitivityError("replaced layer not in target_infos")
    if any(fm.is_factored_linear(module) for module in model.modules()):
        raise PythiaSensitivityError("model already contains factored modules")
    originals: list[tuple[Any, str, Any]] = []
    replacements: list[Any] = []
    infos_subset: list[Mapping[str, Any]] = []
    replaced_names: list[str] = []
    ordered_layers = [
        int(info["layer_index"])
        for info in target_infos
        if int(info["layer_index"]) in set(replaced)
    ]
    for layer_index in ordered_layers:
        info = info_by_layer[layer_index]
        if layer_index not in factors_by_layer or factors_by_layer[layer_index] is None:
            raise PythiaSensitivityError(f"missing factors for layer {layer_index}")
        weight_a, weight_b = factors_by_layer[layer_index]
        if require_bfloat16:
            if str(weight_a.dtype) != "torch.bfloat16" or str(weight_b.dtype) != "torch.bfloat16":
                raise PythiaSensitivityError("production replacement factors must be BF16")
        parent, child = fm._target_parent_and_child(model, info)
        original = info["module"]
        if require_bfloat16 and (
            original.bias is None or str(original.bias.dtype) != "torch.bfloat16"
        ):
            raise PythiaSensitivityError("original dense bias must be BF16")
        replacement = fm.make_factored_linear(
            weight_a,
            weight_b,
            original.bias,
            layer_index=layer_index,
            method=method,
            rank=int(rank),
        )
        if replacement.bias is not original.bias:
            raise PythiaSensitivityError("replacement did not preserve original bias object")
        setattr(parent, child, replacement)
        originals.append((parent, child, original))
        replacements.append(replacement)
        infos_subset.append(info)
        replaced_names.append(str(info["module_name"]))
    factored_modules = [module for module in model.modules() if fm.is_factored_linear(module)]
    if len(factored_modules) != len(ordered_layers):
        raise PythiaSensitivityError(
            f"expected {len(ordered_layers)} replacements, found {len(factored_modules)}"
        )
    # Verify unreplaced target modules remain the original dense modules.
    for info in target_infos:
        layer_index = int(info["layer_index"])
        parent_path, child = str(info["module_name"]).rsplit(".", 1)
        current = getattr(model.get_submodule(parent_path), child)
        if layer_index in set(replaced):
            if not fm.is_factored_linear(current):
                raise PythiaSensitivityError(f"layer {layer_index} not factored after install")
        else:
            if current is not info["module"] or fm.is_factored_linear(current):
                raise PythiaSensitivityError(f"unreplaced layer {layer_index} was changed")
    if [int(info["layer_index"]) for info in infos_subset] != ordered_layers:
        raise PythiaSensitivityError("replaced index ordering mismatch")
    return {
        "condition_id": condition_id,
        "originals": originals,
        "replacements": replacements,
        "infos_subset": infos_subset,
        "replaced_count": len(replacements),
        "factored_module_count": len(factored_modules),
        "replaced_layer_indices": ordered_layers,
        "expected_layer_indices": ordered_layers,
        "replaced_module_names": replaced_names,
        "all_replacements_bfloat16": all(
            str(module.weight_a.dtype) == "torch.bfloat16"
            and str(module.weight_b.dtype) == "torch.bfloat16"
            and module.bias is not None
            and str(module.bias.dtype) == "torch.bfloat16"
            for module in replacements
        ),
        "intermediate_activation": "none (two torch.nn.functional.linear calls)",
        "bias_position": "second linear map only",
    }


def restore_subset_variant(
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    install_info: Mapping[str, Any],
) -> dict[str, Any]:
    originals = install_info["originals"]
    infos_subset = install_info["infos_subset"]
    if len(originals) != len(infos_subset):
        raise PythiaSensitivityError("restore subset count mismatch")
    restore_payload = fm.restore_variant(model, infos_subset, originals)
    for info in target_infos:
        parent_path, child = str(info["module_name"]).rsplit(".", 1)
        current = getattr(model.get_submodule(parent_path), child)
        if current is not info["module"] or fm.is_factored_linear(current):
            raise PythiaSensitivityError(
                f"target layer {info['layer_index']} not restored to original dense module"
            )
    return {
        "condition_id": install_info.get("condition_id"),
        "restored_count": restore_payload["restored_count"],
        "restored_layer_indices": list(install_info["replaced_layer_indices"]),
        "factored_module_count_after_restore": restore_payload[
            "factored_module_count_after_restore"
        ],
        "all_originals_restored": True,
    }


def evaluate_condition_validity(
    config: SensitivityConfig,
    specs: Sequence[Mapping[str, Any]],
    *,
    factor_bank: Mapping[tuple[str, float | None, int], Sequence[Any]],
    check_rows: Sequence[Mapping[str, Any]],
    diagnostic_rows: Sequence[Mapping[str, Any]],
    layer_positions: Mapping[int, int],
) -> dict[str, dict[str, Any]]:
    def alpha_matches(left: Any, right: Any) -> bool:
        if left is None or right is None:
            return left is None and right is None
        try:
            return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False

    results: dict[str, dict[str, Any]] = {}
    for spec in specs:
        condition_id = str(spec["condition_id"])
        if spec["method"] == "dense":
            results[condition_id] = {"valid": True, "skip_reason": None}
            continue
        required_layers = tuple(int(layer) for layer in spec["replaced_layers"])
        rank = int(spec["rank"])
        method = str(spec["method"])
        alpha = spec.get("alpha")
        reasons: list[str] = []
        # Diagnostics relevant to any used layer/alpha/rank invalidate the involving conditions.
        for diag in diagnostic_rows:
            diag_layer = diag.get("layer_index")
            diag_alpha = diag.get("alpha")
            diag_rank = diag.get("rank")
            layer_relevant = diag_layer is None or int(diag_layer) in required_layers
            alpha_relevant = (
                diag_alpha is None
                or (method == "activation_aware_svd" and alpha_matches(diag_alpha, alpha))
                or (method == "truncated_svd" and diag_alpha is None)
            )
            rank_relevant = diag_rank is None or int(diag_rank) == rank
            if layer_relevant and alpha_relevant and rank_relevant:
                reasons.append(
                    f"diagnostic layer={diag_layer} alpha={diag_alpha} rank={diag_rank} "
                    f"stage={diag.get('stage')} error={diag.get('error')}"
                )
        key = (
            factor_bank_key("truncated_svd", None, max(int(r) for r in config.base.ranks))
            if method == "truncated_svd"
            else factor_bank_key("activation_aware_svd", float(alpha), rank)
        )
        factors_list = factor_bank.get(key)
        if factors_list is None:
            reasons.append(f"missing factor bank key {key}")
        else:
            for layer in required_layers:
                pos = layer_positions.get(layer)
                if pos is None or pos >= len(factors_list) or factors_list[pos] is None:
                    reasons.append(f"missing factors for layer {layer} key {key}")
        # Existing numerical checks.
        def find_passed(layer: int, check_name: str, check_alpha: Any) -> bool:
            found = False
            for row in check_rows:
                if (
                    row.get("layer_index") == layer
                    and row.get("rank") == rank
                    and row.get("check") == check_name
                    and alpha_matches(row.get("alpha"), check_alpha)
                ):
                    found = True
                    if not bool(row.get("passed")):
                        return False
            return found

        for layer in required_layers:
            if not find_passed(layer, "truncated_svd_discarded_energy_identity", None):
                reasons.append(
                    f"truncated_svd_discarded_energy_identity missing/failed layer={layer} rank={rank}"
                )
            if method == "activation_aware_svd":
                if not find_passed(
                    layer, "activation_aware_weighted_objective_identity", float(alpha)
                ):
                    reasons.append(
                        f"activation_aware_weighted_objective_identity missing/failed "
                        f"layer={layer} alpha={alpha} rank={rank}"
                    )
                if not find_passed(
                    layer, "weighted_optimality_vs_truncated_svd", float(alpha)
                ):
                    reasons.append(
                        f"weighted_optimality_vs_truncated_svd missing/failed "
                        f"layer={layer} alpha={alpha} rank={rank}"
                    )
        results[condition_id] = {
            "valid": len(reasons) == 0,
            "skip_reason": "; ".join(reasons[:6]) if reasons else None,
        }
    return results


# ---------------------------------------------------------------------------
# Output fields, summaries and pipeline
# ---------------------------------------------------------------------------


ARTICLE_SUMMARY_FIELDS = [
    "article_index",
    "article_id",
    "token_count",
    "eligible_target_count",
]
PER_ARTICLE_FIELDS = ["article_id", "variant", "nll_sum", "token_count"]
CONDITION_MANIFEST_FIELDS = [
    "condition_id",
    "label",
    "kind",
    "method",
    "rank",
    "alpha",
    "replaced_layers",
    "replaced_layer_count",
    "replaces_all_layers",
    "exploratory",
    "status",
    "skip_reason",
    "dense_matrix_bf16_bytes_replaced",
    "factor_bf16_bytes_replaced",
    "static_bf16_savings_bytes",
    "static_bf16_savings_mib",
]
SELECTED_POSITION_FIELDS = [
    "selected_row",
    "scored_index",
    "article_index",
    "article_id",
    "token_position",
    "predicting_position",
    "window_index",
    "window_start",
    "window_end",
    "logit_local_position",
    "target_token_id",
]
MATCHED_CONTROL_FIELDS = [
    "variant",
    "kind",
    "selected_positions",
    "subset_nll_sum",
    "subset_mean_nll",
    "subset_kl_sum_nats",
    "subset_mean_forward_kl_nats",
    "dense_self_kl_abs",
    "dense_self_kl_tolerance",
]
LOCAL_PROJECTION_ERROR_FIELDS = [
    "layer_index",
    "variant_id",
    "method",
    "rank",
    "alpha",
    "selected_rows",
    "numerator_squared",
    "denominator_squared",
    "relative_squared_error",
    "convention",
]
PROPAGATED_DEVIATION_FIELDS = [
    "variant_id",
    "layer_index",
    "depth",
    "selected_rows",
    "numerator_squared",
    "denominator_squared",
    "relative_squared_deviation",
    "convention",
]
VARIANT_SUMMARY_FIELDS = [
    "condition_id",
    "kind",
    "method",
    "rank",
    "alpha",
    "replaced_layers",
    "status",
    "nll_sum",
    "token_count",
    "mean_nll_nats",
    "perplexity",
    "extra_bits_per_token_vs_dense",
    "relative_perplexity_change_vs_dense",
    "percent_perplexity_change_vs_dense",
    "mean_forward_kl_nats",
    "selected_positions_kl",
    "static_bf16_savings_mib",
]
VALIDATION_CHECK_FIELDS = ["variant", "check", "passed", "value", "tolerance", "note"]


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    fm._write_csv(path, fieldnames, rows)


def compute_propagated_deviation_rows(
    *,
    own_hidden_by_layer: Mapping[int, Any],
    dense_hidden_by_layer: Mapping[int, Any],
    layer_indices: Sequence[int],
    variant_id: str,
) -> list[dict[str, Any]]:
    torch = pp._torch()
    rows: list[dict[str, Any]] = []
    for layer_index in layer_indices:
        if layer_index not in own_hidden_by_layer or layer_index not in dense_hidden_by_layer:
            raise PythiaSensitivityError(
                f"missing post-block hidden state for layer {layer_index} ({variant_id})"
            )
        own = own_hidden_by_layer[layer_index].float()
        dense = dense_hidden_by_layer[layer_index].float()
        if tuple(own.shape) != tuple(dense.shape) or own.ndim != 2:
            raise PythiaSensitivityError("post-block hidden shape mismatch")
        numerator = float(torch.sum((own - dense).double().square()).item())
        denominator = float(torch.sum(dense.double().square()).item())
        if not (math.isfinite(numerator) and math.isfinite(denominator) and denominator > 0.0):
            raise PythiaSensitivityError("invalid propagated deviation statistics")
        rows.append(
            {
                "variant_id": variant_id,
                "layer_index": int(layer_index),
                "depth": int(layer_index) + 1,
                "selected_rows": int(own.shape[0]),
                "numerator_squared": numerator,
                "denominator_squared": denominator,
                "relative_squared_deviation": numerator / denominator,
                "convention": (
                    "relative squared post-block hidden-state deviation from dense at identical selected rows "
                    "after block depth; accumulated deviation, not causal attribution"
                ),
            }
        )
    return rows


def matched_control_row(spec: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "variant": spec["condition_id"],
        "kind": spec["kind"],
        "selected_positions": int(result.get("selected_count", 0)),
        "subset_nll_sum": result.get("selected_nll_sum"),
        "subset_mean_nll": result.get("selected_mean_nll"),
        "subset_kl_sum_nats": result.get("kl_sum_nats"),
        "subset_mean_forward_kl_nats": result.get("mean_forward_kl_nats"),
        "dense_self_kl_abs": result.get("dense_self_kl_abs"),
        "dense_self_kl_tolerance": result.get("dense_self_kl_tolerance"),
    }


def compute_basic_variant_summary(
    *,
    config: SensitivityConfig,
    manifest_rows: Sequence[Mapping[str, Any]],
    variant_results: Mapping[str, Mapping[str, Any]],
    specs_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    dense = variant_results.get(fm.DENSE_VARIANT)
    dense_mean = float(dense["mean_nll"]) if dense is not None else None
    rows: list[dict[str, Any]] = []
    for manifest in manifest_rows:
        condition_id = str(manifest["condition_id"])
        spec = specs_by_id[condition_id]
        savings = static_weight_savings(config, spec)
        row: dict[str, Any] = {
            "condition_id": condition_id,
            "kind": spec["kind"],
            "method": spec["method"],
            "rank": spec["rank"],
            "alpha": spec["alpha"],
            "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
            "status": manifest["status"],
            "static_bf16_savings_mib": savings["static_bf16_savings_mib"],
        }
        if condition_id in variant_results and dense_mean is not None:
            result = variant_results[condition_id]
            nll_sum = float(result["nll_sum_total"])
            token_count = int(result["total_token_count"])
            mean_nll = nll_sum / token_count if token_count > 0 else math.nan
            extra_bits = (mean_nll - dense_mean) / math.log(2.0)
            relative = math.exp(mean_nll - dense_mean) - 1.0
            percent = 100.0 * math.expm1(mean_nll - dense_mean)
            row.update(
                {
                    "nll_sum": nll_sum,
                    "token_count": token_count,
                    "mean_nll_nats": mean_nll,
                    "perplexity": math.exp(mean_nll),
                    "extra_bits_per_token_vs_dense": extra_bits,
                    "relative_perplexity_change_vs_dense": relative,
                    "percent_perplexity_change_vs_dense": percent,
                    "mean_forward_kl_nats": result.get("mean_forward_kl_nats"),
                    "selected_positions_kl": result.get("kl_count", 0)
                    if result.get("mean_forward_kl_nats") is not None
                    else None,
                }
            )
        rows.append(row)
    return rows


def write_sensitivity_outputs(
    run_dir: Path | str,
    *,
    metadata: Mapping[str, Any],
    plan: fm.ScoringPlan,
    selected: SelectedPositions,
    manifest_rows: Sequence[Mapping[str, Any]],
    variant_results: Mapping[str, Mapping[str, Any]],
    variant_summary_rows: Sequence[Mapping[str, Any]],
    matched_controls_rows: Sequence[Mapping[str, Any]],
    local_error_rows: Sequence[Mapping[str, Any]],
    propagated_rows: Sequence[Mapping[str, Any]],
    factor_check_rows: Sequence[Mapping[str, Any]],
    factor_summary_rows: Sequence[Mapping[str, Any]],
    moment_rows: Sequence[Mapping[str, Any]],
    factor_diagnostic_rows: Sequence[Mapping[str, Any]],
    factor_timing_rows: Sequence[Mapping[str, Any]],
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
    for manifest in manifest_rows:
        condition_id = str(manifest["condition_id"])
        if manifest["status"] != "evaluated" or condition_id not in variant_results:
            continue
        result = variant_results[condition_id]
        for article_id, nll_sum, token_count in zip(
            result["article_ids"],
            result["article_nll_sums"],
            result["article_token_counts"],
        ):
            per_article_rows.append(
                {
                    "article_id": article_id,
                    "variant": condition_id,
                    "nll_sum": float(nll_sum),
                    "token_count": int(token_count),
                }
            )
    selected_rows = [
        {
            "selected_row": record.selected_row,
            "scored_index": record.scored_index,
            "article_index": record.article_index,
            "article_id": record.article_id,
            "token_position": record.token_position,
            "predicting_position": record.predicting_position,
            "window_index": record.window_index,
            "window_start": record.window_start,
            "window_end": record.window_end,
            "logit_local_position": record.logit_local_position,
            "target_token_id": record.target_token_id,
        }
        for record in selected.records
    ]
    _write_csv(run_path / "article_summary.csv", ARTICLE_SUMMARY_FIELDS, article_rows)
    _write_csv(run_path / "per_article_nll.csv", PER_ARTICLE_FIELDS, per_article_rows)
    _write_csv(run_path / "condition_manifest.csv", CONDITION_MANIFEST_FIELDS, manifest_rows)
    _write_csv(run_path / "variant_summary.csv", VARIANT_SUMMARY_FIELDS, variant_summary_rows)
    _write_csv(run_path / "selected_positions.csv", SELECTED_POSITION_FIELDS, selected_rows)
    _write_csv(run_path / "matched_controls.csv", MATCHED_CONTROL_FIELDS, matched_controls_rows)
    _write_csv(
        run_path / "local_projection_errors.csv",
        LOCAL_PROJECTION_ERROR_FIELDS,
        local_error_rows,
    )
    _write_csv(
        run_path / "propagated_deviation.csv",
        PROPAGATED_DEVIATION_FIELDS,
        propagated_rows,
    )
    _write_csv(run_path / "factor_checks.csv", FACTOR_CHECK_FIELDS, factor_check_rows)
    _write_csv(run_path / "factor_summary.csv", FACTOR_SUMMARY_FIELDS, factor_summary_rows)
    _write_csv(run_path / "moment_stats.csv", MOMENT_FIELDS, moment_rows)
    _write_csv(run_path / "factor_timings.csv", ["layer_index", "conditioning_seconds", "layer_total_seconds"], factor_timing_rows)
    _write_csv(run_path / "factor_diagnostics.csv", FACTOR_DIAGNOSTIC_FIELDS, factor_diagnostic_rows)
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
        "condition_manifest": "condition_manifest.csv",
        "variant_summary": "variant_summary.csv",
        "selected_positions": "selected_positions.csv",
        "matched_controls": "matched_controls.csv",
        "local_projection_errors": "local_projection_errors.csv",
        "propagated_deviation": "propagated_deviation.csv",
        "factor_checks": "factor_checks.csv",
        "factor_summary": "factor_summary.csv",
        "moment_stats": "moment_stats.csv",
        "factor_timings": "factor_timings.csv",
        "factor_diagnostics": "factor_diagnostics.csv",
        "validation_checks": "validation_checks.csv",
        "layer_targets": "layer_targets.csv",
    }
    write_json(run_path / "metadata.json", payload)
    return payload


def run_sensitivity_pipeline(
    *,
    config: SensitivityConfig,
    model: Any,
    target_infos: Sequence[Mapping[str, Any]],
    train_batches: Sequence[Mapping[str, Any]],
    validation_articles: Sequence[fm.ValidationArticle],
    plan: fm.ScoringPlan,
    selected_positions: SelectedPositions,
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
    precision = pp._configure_precision(torch, config.base.cpu_threads, device)
    if bool(model.training):
        raise PythiaSensitivityError("model must be in eval mode")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise PythiaSensitivityError("model parameters must not require gradients")
    backbone, backbone_attribute = fm.get_backbone(model)
    head, head_attribute = fm.get_lm_head(model)
    specs = condition_specs(config)
    specs_by_id = {spec["condition_id"]: spec for spec in specs}
    layer_indices = tuple(int(layer) for layer in config.base.layer_indices)
    if len(target_infos) != len(layer_indices):
        raise PythiaSensitivityError("target count mismatch")
    modules = [info["module"] for info in target_infos]
    for info in target_infos:
        module = info["module"]
        if bool(module.training):
            raise PythiaSensitivityError(f"target layer {info['layer_index']} not eval")
        if pp.module_forward_pre_hook_count(module) != 0:
            raise PythiaSensitivityError(f"target layer {info['layer_index']} already has pre-hook")
    layers = list(pp._layer_list(model))
    if max(layer_indices) >= len(layers):
        raise PythiaSensitivityError("layer index out of range for post-block hooks")
    layer_specs = [(layer_index, layers[layer_index]) for layer_index in layer_indices]
    for layer_index, module in layer_specs:
        if len(getattr(module, "_forward_hooks", {})) != 0:
            raise PythiaSensitivityError(f"layer module {layer_index} already has forward hook")
    dense_input_specs = [
        (int(info["layer_index"]), module)
        for info, module in zip(target_infos, modules)
    ]
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        baseline_allocated = int(torch.cuda.memory_allocated())
        baseline_reserved = int(torch.cuda.memory_reserved())
        torch.cuda.reset_peak_memory_stats()
        baseline_peak_allocated = int(torch.cuda.max_memory_allocated())
    else:
        baseline_allocated = baseline_reserved = baseline_peak_allocated = None

    # Fixed dense slice control checks (head, chunked head, shifted CE).
    fixed_slice = fm.build_fixed_slice(
        validation_articles,
        pad_token_id,
        max_tokens=config.base.model_check_tokens,
        max_sequences=2,
    )
    fixed_slice["pad_token_id"] = int(pad_token_id)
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
                f"explicit_ce_max_abs_diff={dense_slice_check['dense_slice_explicit_cross_entropy_max_abs_diff']}"
            ),
        },
    ]
    # Selected-position verification (preselected before inspecting scores).
    selection_meta = dict(selected_positions.metadata)
    validation_checks.append(
        {
            "variant": "all",
            "check": "spread_selected_positions_preselected",
            "passed": bool(
                selected_positions.count == selection_meta["selected_count"]
                and selected_positions.count <= config.selected_positions
                and selection_meta["articles_covered"] == len(plan.articles)
                and selection_meta["at_least_one_per_article"]
                and selection_meta["all_selected_unique"]
            ),
            "value": selected_positions.count,
            "tolerance": config.selected_positions,
            "note": (
                f"articles={selection_meta['articles_covered']}/{len(plan.articles)}; "
                "all selected unique; deterministic proportional allocation"
            ),
        }
    )
    validation_checks.append(
        {
            "variant": "all",
            "check": "selected_prefix_match_t_minus_1_in_assigned_window",
            "passed": bool(
                all(
                    selection_meta["matching_verifications"].values()
                )
            ),
            "value": float(selected_positions.count),
            "tolerance": None,
            "note": "window_start+logit_local_position=t-1; window token/target match; padding checked in hook",
        }
    )

    # Capture train-only moments once with shared hooks.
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
            raise PythiaSensitivityError(f"layer {layer_index} moment rows mismatch")
    if any(pp.module_forward_pre_hook_count(module) != 0 for module in modules):
        raise PythiaSensitivityError("hooks remain after train moment capture")

    # Dense control pass first: full NLL, selected subset NLL/KL, dense inputs/hidden capture.
    dense_started = time.perf_counter()
    dense_result = score_sensitivity_variant(
        backbone=backbone,
        head=head,
        plan=plan,
        pad_token_id=pad_token_id,
        device=device,
        batch_windows=config.base.eval_batch_windows,
        head_chunk_positions=config.base.head_position_chunk,
        variant_name=fm.DENSE_VARIANT,
        selected=selected_positions,
        collect_dense_reference=True,
        compute_kl=True,
        compute_selected_nll=True,
        capture_dense_inputs=True,
        dense_input_specs=dense_input_specs,
        capture_post_block_hidden=True,
        post_block_specs=layer_specs,
        hidden_size=int(head.in_features),
    )
    dense_pass_seconds = time.perf_counter() - dense_started
    dense_reference = dense_result.pop("dense_reference")
    dense_inputs_by_layer = dense_result.pop("captured_dense_inputs")
    dense_hidden_by_layer = dense_result.pop("captured_post_block_hidden")
    dense_capture_meta = dense_result.pop("capture_meta")
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        dense_peak_allocated = int(torch.cuda.max_memory_allocated())
        dense_peak_reserved = int(torch.cuda.max_memory_reserved())
    else:
        dense_peak_allocated = dense_peak_reserved = None
    dense_capture_ok = all(
        dense_capture_meta["dense_input_counts"].get(layer_index) == selected_positions.count
        for layer_index in layer_indices
    ) and all(
        dense_capture_meta["post_block_hidden_counts"].get(layer_index) == selected_positions.count
        for layer_index in layer_indices
    ) and all(
        value == 0 for value in dense_capture_meta["dense_input_hook_counts_after"].values()
    ) and all(
        value == 0 for value in dense_capture_meta["post_block_hook_counts_after"].values()
    )
    validation_checks.append(
        {
            "variant": fm.DENSE_VARIANT,
            "check": "dense_selected_inputs_and_post_block_hidden_captured",
            "passed": bool(dense_capture_ok),
            "value": float(selected_positions.count),
            "tolerance": None,
            "note": (
                f"dense_input_counts_all={selected_positions.count}; "
                f"post_block_counts_all={selected_positions.count}; hooks_removed=true"
            ),
        }
    )
    validation_checks.append(
        {
            "variant": fm.DENSE_VARIANT,
            "check": "dense_self_kl_near_zero",
            "passed": bool(
                abs(float(dense_result.get("dense_self_kl_abs", 1.0))) <= DENSE_SELF_KL_TOL
            ),
            "value": float(dense_result.get("dense_self_kl_abs", 1.0)),
            "tolerance": DENSE_SELF_KL_TOL,
            "note": f"selected_positions={dense_result['selected_count']}",
        }
    )
    validation_checks.append(
        {
            "variant": fm.DENSE_VARIANT,
            "check": "matched_selected_positions_count",
            "passed": bool(
                dense_result["selected_count"] == selected_positions.count
                and dense_result["kl_count"] == selected_positions.count
            ),
            "value": float(dense_result["selected_count"]),
            "tolerance": selected_positions.count,
            "note": f"kl_count={dense_result['kl_count']}",
        }
    )
    variant_results: dict[str, dict[str, Any]] = {fm.DENSE_VARIANT: dense_result}
    matched_controls_rows: list[dict[str, Any]] = [
        matched_control_row(specs_by_id[fm.DENSE_VARIANT], dense_result)
    ]
    scoring_timings: list[dict[str, Any]] = [
        {
            "condition_id": fm.DENSE_VARIANT,
            "kind": "control",
            "elapsed_seconds": dense_pass_seconds,
            "batches": dense_result["batches"],
            "windows": dense_result["windows"],
            "tokens": dense_result["total_token_count"],
            "replacements_installed": 0,
            "captured_post_block_hidden": True,
        }
    ]

    # Factor construction (one W SVD + three transformed SVDs per layer; 64 total nominal).
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        before_factor_allocated = int(torch.cuda.memory_allocated())
        before_factor_reserved = int(torch.cuda.memory_reserved())
    else:
        before_factor_allocated = before_factor_reserved = None
    factor_build = build_sensitivity_factor_bank(
        config=config,
        target_infos=target_infos,
        accumulators=accumulators,
        device=device,
        selected_dense_inputs_by_layer=dense_inputs_by_layer,
    )
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        factor_peak_allocated = int(torch.cuda.max_memory_allocated())
        factor_peak_reserved = int(torch.cuda.max_memory_reserved())
        after_factor_allocated = int(torch.cuda.memory_allocated())
        after_factor_reserved = int(torch.cuda.memory_reserved())
    else:
        factor_peak_allocated = factor_peak_reserved = None
        after_factor_allocated = after_factor_reserved = None
    dense_input_buffer_bytes = {
        str(layer): int(tensor.numel() * tensor.element_size())
        for layer, tensor in dense_inputs_by_layer.items()
    }
    del accumulators
    del dense_inputs_by_layer
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    factor_checks = factor_build["check_rows"]
    factor_diagnostics = factor_build["diagnostic_rows"]
    factor_failures = [row for row in factor_checks if not row["passed"]]
    validity = evaluate_condition_validity(
        config,
        specs,
        factor_bank=factor_build["factor_bank"],
        check_rows=factor_checks,
        diagnostic_rows=factor_diagnostics,
        layer_positions=factor_build["layer_positions"],
    )
    manifest_rows: list[dict[str, Any]] = []
    for spec in specs:
        savings = static_weight_savings(config, spec)
        status = "evaluated" if spec["condition_id"] == fm.DENSE_VARIANT else (
            "evaluated" if validity[spec["condition_id"]]["valid"] else "skipped"
        )
        manifest_rows.append(
            {
                "condition_id": spec["condition_id"],
                "label": spec["label"],
                "kind": spec["kind"],
                "method": spec["method"],
                "rank": spec["rank"],
                "alpha": spec["alpha"],
                "replaced_layers": ";".join(str(v) for v in spec["replaced_layers"]),
                "replaced_layer_count": len(spec["replaced_layers"]),
                "replaces_all_layers": spec["replaces_all_layers"],
                "exploratory": spec["exploratory"],
                "status": status,
                "skip_reason": None
                if status == "evaluated"
                else validity[spec["condition_id"]]["skip_reason"],
                **{
                    "dense_matrix_bf16_bytes_replaced": savings[
                        "dense_matrix_bf16_bytes_replaced"
                    ],
                    "factor_bf16_bytes_replaced": savings["factor_bf16_bytes_replaced"],
                    "static_bf16_savings_bytes": savings["static_bf16_savings_bytes"],
                    "static_bf16_savings_mib": savings["static_bf16_savings_mib"],
                },
            }
        )
    manifest_by_id = {row["condition_id"]: row for row in manifest_rows}
    local_error_rows = list(factor_build["local_error_rows"])
    propagated_rows: list[dict[str, Any]] = []
    matched_pair_ids = set(factor_build["local_pair_ids"])
    factor_bank = factor_build["factor_bank"]
    layer_positions = factor_build["layer_positions"]

    # Score remaining conditions.
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    scoring_started = time.perf_counter()
    dense_hidden_available = True
    for spec in specs:
        condition_id = str(spec["condition_id"])
        if condition_id == fm.DENSE_VARIANT:
            continue
        if manifest_by_id[condition_id]["status"] == "skipped":
            validation_checks.append(
                {
                    "variant": condition_id,
                    "check": "condition_skipped_invalid",
                    "passed": True,
                    "value": None,
                    "tolerance": None,
                    "note": manifest_by_id[condition_id]["skip_reason"],
                }
            )
            continue
        kind = str(spec["kind"])
        is_control = kind == "control"
        capture_hidden = is_control and condition_id in matched_pair_ids
        method = str(spec["method"])
        rank = int(spec["rank"])
        alpha = spec.get("alpha")
        key = (
            factor_bank_key("truncated_svd", None, rank)
            if method == "truncated_svd"
            else factor_bank_key("activation_aware_svd", float(alpha), rank)
        )
        factors_by_layer: dict[int, tuple[Any, Any]] = {}
        for layer_index in spec["replaced_layers"]:
            pos = layer_positions[int(layer_index)]
            factor = factor_bank[key][pos]
            if factor is None:
                raise PythiaSensitivityError(
                    f"condition {condition_id} missing factor for layer {layer_index}"
                )
            factors_by_layer[int(layer_index)] = factor
        condition_started = time.perf_counter()
        install_info = None
        try:
            install_info = install_subset_variant(
                model,
                target_infos,
                factors_by_layer,
                replaced_layers=tuple(spec["replaced_layers"]),
                method=method,
                rank=rank,
                condition_id=condition_id,
                require_bfloat16=True,
            )
            expected_layers = sorted(int(v) for v in spec["replaced_layers"])
            replaced_ok = bool(
                install_info["replaced_count"] == len(expected_layers)
                and install_info["factored_module_count"] == len(expected_layers)
                and install_info["replaced_layer_indices"] == expected_layers
                and install_info["all_replacements_bfloat16"]
            )
            validation_checks.append(
                {
                    "variant": condition_id,
                    "check": "exact_subset_replacements",
                    "passed": replaced_ok,
                    "value": float(install_info["replaced_count"]),
                    "tolerance": float(len(expected_layers)),
                    "note": f"layers={install_info['replaced_layer_indices']}; only dense_h_to_4h; bias second only",
                }
            )
            if not replaced_ok:
                raise PythiaSensitivityError("subset replacement verification failed")
            score_kwargs: dict[str, Any] = {
                "backbone": backbone,
                "head": head,
                "plan": plan,
                "pad_token_id": pad_token_id,
                "device": device,
                "batch_windows": config.base.eval_batch_windows,
                "head_chunk_positions": config.base.head_position_chunk,
                "variant_name": condition_id,
            }
            if is_control:
                score_kwargs.update(
                    {
                        "selected": selected_positions,
                        "dense_reference": dense_reference,
                        "collect_dense_reference": False,
                        "compute_kl": True,
                        "compute_selected_nll": True,
                    }
                )
            else:
                score_kwargs.update(
                    {
                        "selected": None,
                        "compute_kl": False,
                        "compute_selected_nll": False,
                    }
                )
            if capture_hidden:
                score_kwargs.update(
                    {
                        "capture_post_block_hidden": True,
                        "post_block_specs": layer_specs,
                        "hidden_size": int(head.in_features),
                    }
                )
            result = score_sensitivity_variant(**score_kwargs)
            call_counts = [int(module.forward_calls) for module in install_info["replacements"]]
            calls_ok = all(count == int(result["batches"]) for count in call_counts)
            validation_checks.append(
                {
                    "variant": condition_id,
                    "check": "all_subset_replacements_called_each_batch",
                    "passed": bool(calls_ok),
                    "value": float(min(call_counts) if call_counts else 0),
                    "tolerance": float(result["batches"]),
                    "note": f"forward_calls_per_layer={call_counts}",
                }
            )
            if not calls_ok:
                raise PythiaSensitivityError(
                    f"{condition_id} replacement call counts {call_counts} != {result['batches']}"
                )
            if capture_hidden:
                own_hidden = result.pop("captured_post_block_hidden")
                capture_meta = result.pop("capture_meta")
                capture_ok = all(
                    capture_meta["post_block_hidden_counts"].get(layer_index)
                    == selected_positions.count
                    for layer_index in layer_indices
                ) and all(
                    value == 0
                    for value in capture_meta["post_block_hook_counts_after"].values()
                )
                validation_checks.append(
                    {
                        "variant": condition_id,
                        "check": "own_post_block_hidden_captured_and_hooks_removed",
                        "passed": bool(capture_ok),
                        "value": float(selected_positions.count),
                        "tolerance": None,
                        "note": "own compressed hidden states at identical selected rows; no dense states fed",
                    }
                )
                if not capture_ok:
                    raise PythiaSensitivityError("post-block hidden capture check failed")
                if not dense_hidden_available:
                    raise PythiaSensitivityError("dense hidden reference unavailable")
                propagated_rows.extend(
                    compute_propagated_deviation_rows(
                        own_hidden_by_layer=own_hidden,
                        dense_hidden_by_layer=dense_hidden_by_layer,
                        layer_indices=layer_indices,
                        variant_id=condition_id,
                    )
                )
                del own_hidden
            else:
                result.pop("capture_meta", None)
            if is_control:
                matched_controls_rows.append(matched_control_row(spec, result))
                validation_checks.append(
                    {
                        "variant": condition_id,
                        "check": "matched_subset_nll_and_kl_count",
                        "passed": bool(
                            result["selected_count"] == selected_positions.count
                            and result["kl_count"] == selected_positions.count
                        ),
                        "value": float(result["selected_count"]),
                        "tolerance": selected_positions.count,
                        "note": (
                            f"subset_mean_nll={result['selected_mean_nll']}; "
                            f"subset_mean_kl={result['mean_forward_kl_nats']}"
                        ),
                    }
                )
            else:
                result["selected_count"] = 0
                result["kl_count"] = 0
            result.pop("dense_reference", None)
            variant_results[condition_id] = result
        finally:
            if install_info is not None:
                restore_info = restore_subset_variant(model, target_infos, install_info)
                restored_ok = bool(
                    restore_info["restored_count"] == len(spec["replaced_layers"])
                    and restore_info["factored_module_count_after_restore"] == 0
                )
                validation_checks.append(
                    {
                        "variant": condition_id,
                        "check": "subset_originals_restored",
                        "passed": restored_ok,
                        "value": float(restore_info["restored_count"]),
                        "tolerance": float(len(spec["replaced_layers"])),
                        "note": f"layers={restore_info['restored_layer_indices']}; original module objects restored",
                    }
                )
                if not restored_ok:
                    raise PythiaSensitivityError(f"{condition_id} restoration count mismatch")
                restored_check = fm.verify_restored_dense_logits(
                    model, baseline_logits, fixed_input_ids, fixed_attention_mask
                )
                validation_checks.append(
                    {
                        "variant": condition_id,
                        "check": "restored_dense_logits_match_baseline",
                        "passed": bool(restored_check["passed"]),
                        "value": restored_check["relative_frobenius_error"],
                        "tolerance": restored_check["relative_tolerance"],
                        "note": f"max_abs={restored_check['max_abs_error']}; fixed dense slice",
                    }
                )
        elapsed = time.perf_counter() - condition_started
        scoring_timings.append(
            {
                "condition_id": condition_id,
                "kind": kind,
                "elapsed_seconds": elapsed,
                "scoring_seconds": result.get("elapsed_seconds"),
                "batches": result["batches"],
                "windows": result["windows"],
                "tokens": result["total_token_count"],
                "replacements_installed": len(spec["replaced_layers"]),
                "captured_post_block_hidden": bool(capture_hidden),
            }
        )
        if not is_control and dense_reference is not None:
            # Controls have all been scored; free shared dense diagnostic buffers.
            dense_reference = None
            dense_hidden_by_layer = {}
            dense_hidden_available = False
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    scoring_phase_seconds = time.perf_counter() - scoring_started
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        scoring_peak_allocated = int(torch.cuda.max_memory_allocated())
        scoring_peak_reserved = int(torch.cuda.max_memory_reserved())
    else:
        scoring_peak_allocated = scoring_peak_reserved = None
    if fm.DENSE_VARIANT not in variant_results:
        raise PythiaSensitivityError("dense result missing")
    # Coverage checks across all evaluated conditions.
    expected_counts = [article.eligible_target_count for article in plan.articles]
    expected_ids = [article.article_id for article in plan.articles]
    for condition_id, result in variant_results.items():
        if result["article_ids"] != expected_ids:
            raise PythiaSensitivityError(f"article ID order mismatch in {condition_id}")
        if result["article_token_counts"] != expected_counts:
            raise PythiaSensitivityError(f"per-article target coverage mismatch in {condition_id}")
    validation_checks.append(
        {
            "variant": "all",
            "check": "identical_target_coverage_all_evaluated_conditions",
            "passed": True,
            "value": float(plan.total_targets),
            "tolerance": None,
            "note": f"articles={len(plan.articles)}; evaluated_conditions={len(variant_results)}",
        }
    )
    local_error_complete = bool(
        len(local_error_rows) == 2 * len(layer_indices)
        and len({row["variant_id"] for row in local_error_rows}) == 2
        and all(
            math.isfinite(float(row["relative_squared_error"]))
            and math.isfinite(float(row["denominator_squared"]))
            and float(row["denominator_squared"]) > 0.0
            for row in local_error_rows
        )
    )
    propagated_complete = bool(
        len(propagated_rows) == 2 * len(layer_indices)
        and len({row["variant_id"] for row in propagated_rows}) == 2
        and all(
            math.isfinite(float(row["relative_squared_deviation"]))
            for row in propagated_rows
        )
    )
    matched_pair_expected = set(factor_build["local_pair_ids"])
    if matched_pair_expected.issubset(set(variant_results.keys())):
        validation_checks.append(
            {
                "variant": "all",
                "check": "local_projection_diagnostic_complete",
                "passed": bool(local_error_complete),
                "value": float(len(local_error_rows)),
                "tolerance": float(2 * len(layer_indices)),
                "note": "identical dense inputs; FP32 original factors before BF16 rounding; pre-bias/pre-GELU",
            }
        )
        validation_checks.append(
            {
                "variant": "all",
                "check": "propagated_deviation_diagnostic_complete",
                "passed": bool(propagated_complete),
                "value": float(len(propagated_rows)),
                "tolerance": float(2 * len(layer_indices)),
                "note": "own compressed post-block hidden states vs dense at identical selected rows by depth",
            }
        )
    validation_checks.append(
        {
            "variant": "all",
            "check": "all_hooks_removed_after_scoring",
            "passed": bool(
                all(pp.module_forward_pre_hook_count(module) == 0 for module in modules)
                and all(len(getattr(module, "_forward_hooks", {})) == 0 for _l, module in layer_specs)
            ),
            "value": 0,
            "tolerance": 0,
            "note": "dense input pre-hooks and post-block forward hooks removed",
        }
    )
    # Final memory after releasing factors/diagnostic buffers.
    del factor_bank
    factor_build["factor_bank"] = {}
    dense_reference = None
    dense_hidden_by_layer = {}
    del baseline_logits, fixed_input_ids, fixed_attention_mask
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        final_allocated = int(torch.cuda.memory_allocated())
        final_reserved = int(torch.cuda.memory_reserved())
        peak_overall_allocated = max(
            int(baseline_peak_allocated or 0),
            int(dense_peak_allocated or 0),
            int(factor_peak_allocated or 0),
            int(scoring_peak_allocated or 0),
        )
        peak_overall_reserved = max(
            int(baseline_reserved or 0),
            int(dense_peak_reserved or 0),
            int(factor_peak_reserved or 0),
            int(scoring_peak_reserved or 0),
        )
    else:
        final_allocated = final_reserved = None
        peak_overall_allocated = peak_overall_reserved = None
    variant_summary_rows = compute_basic_variant_summary(
        config=config,
        manifest_rows=manifest_rows,
        variant_results=variant_results,
        specs_by_id=specs_by_id,
    )
    validation_failures = [row for row in validation_checks if not row["passed"]]
    if validation_failures:
        raise PythiaSensitivityError(f"validation checks failed: {validation_failures}")
    factor_check_failures = [row for row in factor_checks if not row["passed"]]
    skipped_conditions = [row for row in manifest_rows if row["status"] == "skipped"]
    memory = {
        "baseline_model_allocated_bytes": baseline_allocated,
        "baseline_model_reserved_bytes": baseline_reserved,
        "dense_pass_peak_allocated_bytes": dense_peak_allocated,
        "dense_pass_peak_reserved_bytes": dense_peak_reserved,
        "before_factor_build_allocated_bytes": before_factor_allocated,
        "before_factor_build_reserved_bytes": before_factor_reserved,
        "factor_build_peak_allocated_bytes": factor_peak_allocated,
        "factor_build_peak_reserved_bytes": factor_peak_reserved,
        "after_factor_cache_allocated_bytes": after_factor_allocated,
        "after_factor_cache_reserved_bytes": after_factor_reserved,
        "validation_scoring_peak_allocated_bytes": scoring_peak_allocated,
        "validation_scoring_peak_reserved_bytes": scoring_peak_reserved,
        "peak_overall_allocated_bytes": peak_overall_allocated,
        "peak_overall_reserved_bytes": peak_overall_reserved,
        "final_allocated_bytes": final_allocated,
        "final_reserved_bytes": final_reserved,
        "factor_cache_bytes": factor_build["factor_cache_bytes"],
        "factor_cache_mib": factor_build["factor_cache_mib"],
        "selected_dense_inputs_mib": selected_positions.count
        * len(layer_indices)
        * config.base.expected_in_features
        * 2
        / 1024**2,
        "selected_dense_reference_bytes": selected_positions.count * int(head.out_features) * 4,
        "note": (
            "CUDA allocator peaks measured separately for dense pass, factor construction and remaining validation scoring; "
            "scoring includes model, all cached variant factor sets and transient diagnostics; not a full-process profiler peak"
        ),
    }
    timings = {
        "setup": dict(setup_timings or {}),
        "fixed_slice_checks_seconds": slice_seconds,
        "train_capture_seconds": train_capture_seconds,
        "dense_pass_seconds": dense_pass_seconds,
        "factor_construction_seconds": factor_build["elapsed_seconds"],
        "remaining_scoring_phase_seconds": scoring_phase_seconds,
        "per_condition_scoring": scoring_timings,
        "pipeline_total_seconds": time.perf_counter() - started,
        "note": "validation scoring/setup diagnostics; not inference latency or speed benchmark",
    }
    target_rows = [
        {key: value for key, value in info.items() if key != "module"}
        for info in target_infos
    ]
    metadata = {
        "created_utc": _now_utc(),
        "status": "completed",
        "scope": (
            "Pythia-1B validation sensitivity and error-propagation study; M2.4 validation reused; "
            "all new comparisons exploratory; original M2.4 H3 results intact"
        ),
        "config": config.as_dict(),
        "condition_specs": [
            {
                **{
                    key: value
                    for key, value in spec.items()
                    if key not in ("replaced_layers",)
                },
                "replaced_layers": list(spec["replaced_layers"]),
            }
            for spec in specs
        ],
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
            "all_evaluations_propagate_own_hidden_states": True,
            "dense_states_never_fed_to_compressed_models": True,
        },
        "data": dict(data_metadata),
        "selected_positions": {
            **selection_meta,
            "matched_diagnostic_pair": factor_build["local_pair_ids"],
        },
        "capture": {
            "train": capture_meta,
            "train_capture_seconds": train_capture_seconds,
            "train_eligible_rows_requested": int(config.base.train_rows),
            "train_batches": len(train_batches),
            "no_validation_inputs_for_fitting": True,
            "dense_diagnostic_capture": dense_capture_meta,
            "dense_input_buffers_by_layer_bytes": dense_input_buffer_bytes,
        },
        "factor_construction": {
            "alphas": list(config.alphas),
            "reference_alpha": float(config.reference_alpha),
            "ranks": [int(r) for r in config.base.ranks],
            "regularization": "lambda_l=alpha*trace(C_l)/K per layer and alpha",
            "svd_count_expected": factor_build["svd_count_expected"],
            "factor_cache_bytes": factor_build["factor_cache_bytes"],
            "factor_cache_mib": factor_build["factor_cache_mib"],
            "factor_bytes_per_projection_mib": {
                str(rank): 2 * rank
                * (config.base.expected_in_features + config.base.expected_out_features)
                / 1024**2
                for rank in config.base.ranks
            },
            "factor_bytes_all_layers_mib": {
                str(rank): len(layer_indices)
                * 2
                * rank
                * (config.base.expected_in_features + config.base.expected_out_features)
                / 1024**2
                for rank in config.base.ranks
            },
            "dense_expansion_matrices_all_layers_mib": len(layer_indices)
            * config.base.expected_in_features
            * config.base.expected_out_features
            * 2
            / 1024**2,
            "factor_cache_kept_in_memory_only": True,
            "no_dense_weight_reconstruction_during_compressed_inference": True,
            "condition_validity": validity,
            "factor_checks_total": len(factor_checks),
            "factor_checks_passed": len(factor_checks) - len(factor_check_failures),
            "factor_checks_failed": len(factor_check_failures),
            "factor_check_tolerances": {
                "energy_identity_rel_tol": pp.ENERGY_IDENTITY_REL_TOL,
                "energy_identity_abs_tol": pp.ENERGY_IDENTITY_ABS_TOL,
                "weighted_optimality_rel_tol": pp.WEIGHTED_OPTIMALITY_REL_TOL,
                "weighted_optimality_abs_tol": pp.WEIGHTED_OPTIMALITY_ABS_TOL,
            },
            "factor_failures": factor_check_failures,
            "factor_diagnostics": factor_diagnostics,
            "skipped_conditions": skipped_conditions,
            "local_error_rows": len(local_error_rows),
            "propagated_deviation_rows": len(propagated_rows),
            "local_diagnostic_complete": local_error_complete,
            "propagated_diagnostic_complete": propagated_complete,
        },
        "scoring": {
            "validation_reuse_note": "same 52 M2.4 validation articles and 185,722 targets; all new comparisons exploratory",
            "teacher_forcing_whole_articles_separately": True,
            "window_tokens": int(config.base.eval_window_tokens),
            "stride_tokens": int(config.base.eval_stride_tokens),
            "first_window_target_positions": "1..end-1",
            "later_window_target_positions": "unseen targets from previous exclusive end through new end-1",
            "padding_masked_by_position": True,
            "exact_target_count_per_article": "max(article_length-1,0)",
            "batch_windows": int(config.base.eval_batch_windows),
            "head_position_chunk": int(config.base.head_position_chunk),
            "full_vocabulary_log_probabilities": "FP32 log_softmax; FP64 accumulation",
            "matched_controls_subset": {
                "selected_positions": selected_positions.count,
                "selection_policy": selection_meta["selection_policy"],
                "prefix_note": "M2.4 KL was a 1-article prefix; M2.5 matched subset is spread across all 52 articles",
                "metric": "matched mean target NLL and mean forward KL(dense || variant) over full vocabulary",
                "dense_reference_transient_in_memory_only": True,
                "dense_self_kl_tolerance": DENSE_SELF_KL_TOL,
            },
            "local_projection_diagnostic": {
                "matched_pair": factor_build["local_pair_ids"],
                "convention": "M2.3 FP32 pre-bias/pre-GELU relative squared approximation error on identical dense inputs at predicting position t-1; original FP32 factors before BF16 rounding",
                "selected_rows": selected_positions.count,
                "no_hidden_states_returned": True,
            },
            "propagated_deviation_diagnostic": {
                "matched_pair": factor_build["local_pair_ids"],
                "metric": "relative squared post-block hidden-state deviation from dense at same selected rows by depth",
                "interpretation_note": "accumulated deviation; does not identify which block caused it",
                "no_hidden_states_returned": True,
            },
            "fixed_slice_check": {
                key: value
                for key, value in dense_slice_check.items()
                if key != "ordinary_logits_reference"
            },
        },
        "counts": {
            "layers": len(layer_indices),
            "layer_indices": list(layer_indices),
            "conditions_planned": len(specs),
            "conditions_evaluated": len(variant_results),
            "conditions_skipped": len(skipped_conditions),
            "validation_articles": len(plan.articles),
            "validation_windows": len(plan.windows),
            "total_targets": int(plan.total_targets),
            "selected_positions": selected_positions.count,
            "per_article_rows": sum(
                len(result["article_ids"]) for result in variant_results.values()
            ),
            "factor_checks_rows": len(factor_checks),
            "factor_summary_rows": len(factor_build["summary_rows"]),
            "moment_rows": len(factor_build["moment_rows"]),
            "factor_timing_rows": len(factor_build["timing_rows"]),
            "factor_diagnostic_rows": len(factor_diagnostics),
            "local_projection_error_rows": len(local_error_rows),
            "propagated_deviation_rows": len(propagated_rows),
            "validation_check_rows": len(validation_checks),
        },
        "checks_summary": {
            "validation_checks_total": len(validation_checks),
            "validation_checks_passed": len(validation_checks) - len(validation_failures),
            "validation_checks_failed": len(validation_failures),
            "all_validation_checks_passed": not validation_failures,
            "factor_checks_total": len(factor_checks),
            "factor_checks_passed": len(factor_checks) - len(factor_check_failures),
            "factor_checks_failed": len(factor_check_failures),
            "conditions_skipped_invalid": len(skipped_conditions),
            "validation_failures": validation_failures,
        },
        "memory": memory,
        "timings": timings,
        "notes": [
            "Original M2.4 H3 results at alpha=1e-3 and ranks 1024/1536 remain intact; M2.5 reuses validation and all new comparisons are exploratory.",
            "No test split access, recovery training, per-layer rank optimization, open-ended search or speed benchmark.",
            "Compact per-article sums/counts, matched diagnostics and numerical summaries only; no corpus text, activations, weights, hidden states or logits returned.",
            "Selected positions were preselected deterministically before inspecting scores; matched local/model comparisons use identical dense prefixes at predicting position t-1 in assigned windows.",
        ],
    }
    write_sensitivity_outputs(
        Path(output_dir),
        metadata=metadata,
        plan=plan,
        selected=selected_positions,
        manifest_rows=manifest_rows,
        variant_results=variant_results,
        variant_summary_rows=variant_summary_rows,
        matched_controls_rows=matched_controls_rows,
        local_error_rows=local_error_rows,
        propagated_rows=propagated_rows,
        factor_check_rows=factor_checks,
        factor_summary_rows=factor_build["summary_rows"],
        moment_rows=factor_build["moment_rows"],
        factor_diagnostic_rows=factor_diagnostics,
        factor_timing_rows=factor_build["timing_rows"],
        validation_checks=validation_checks,
        target_rows=target_rows,
    )
    return {
        "status": "completed",
        "run_dir": str(output_dir),
        "metadata": metadata,
        "variant_results": variant_results,
        "manifest_rows": manifest_rows,
        "variant_summary_rows": variant_summary_rows,
        "matched_controls_rows": matched_controls_rows,
        "local_error_rows": local_error_rows,
        "propagated_rows": propagated_rows,
        "factor_check_rows": factor_checks,
        "validation_checks": validation_checks,
        "function_duration_seconds": time.perf_counter() - started,
    }


def run_real_pythia_sensitivity(
    config: SensitivityConfig,
    *,
    run_root: Path | str,
    device: str | None = None,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    model_loader: Callable[..., Any] | None = None,
    api: Any = None,
) -> dict[str, Any]:
    torch = pp._torch()
    device = device or config.base.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise PythiaSensitivityError("CUDA device requested but unavailable")
    setup_started = time.perf_counter()
    proj_config = fm.projection_config_for_data(config.base)
    revisions = pp.resolve_revisions(proj_config, api=api)
    if config.base.model_revision is not None and revisions["model"]["resolved_revision"] != config.base.model_revision:
        raise PythiaSensitivityError("model resolved revision does not match pinned revision")
    if config.base.tokenizer_revision is not None and revisions["tokenizer"]["resolved_revision"] != config.base.tokenizer_revision:
        raise PythiaSensitivityError("tokenizer resolved revision does not match pinned revision")
    if config.base.dataset_revision is not None and revisions["dataset"]["resolved_revision"] != config.base.dataset_revision:
        raise PythiaSensitivityError("dataset resolved revision does not match pinned revision")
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
        raise PythiaSensitivityError("train batch eligible rows mismatch")
    plan = fm.build_scoring_plan(
        validation_selected["articles"],
        window_tokens=config.base.eval_window_tokens,
        stride_tokens=config.base.eval_stride_tokens,
        kl_max_positions=config.base.kl_max_positions,
    )
    selected_positions = select_spread_positions(
        plan,
        validation_selected["articles"],
        max_positions=config.selected_positions,
    )
    data_seconds = time.perf_counter() - data_started
    model_started = time.perf_counter()
    model, target_infos, software, model_info = fm.load_causal_lm(
        config.base, revisions, device=device, model_loader=model_loader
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
            "note": "matches M2.3/M2.4 train calibration sample settings; verified locally against saved metadata",
        },
        "validation": validation_selected["metadata"],
        "validation_scoring_plan": {
            "window_tokens": config.base.eval_window_tokens,
            "stride_tokens": config.base.eval_stride_tokens,
            "window_count": len(plan.windows),
            "total_targets": plan.total_targets,
            "per_article_rule": "max(article_length-1,0); first window targets 1..end-1; later windows unseen targets from previous exclusive end through new end-1; stop at article end",
            "padding_masked": True,
            "whole_article_separate": True,
        },
        "selected_positions": selected_positions.metadata,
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
    run_dir = create_run_directory(Path(run_root), "pythia_validation_sensitivity")
    result = run_sensitivity_pipeline(
        config=config,
        model=model,
        target_infos=target_infos,
        train_batches=train_batches,
        validation_articles=validation_selected["articles"],
        plan=plan,
        selected_positions=selected_positions,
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
# Local analysis: token-weighted metrics, pairwise bootstrap, interactions
# ---------------------------------------------------------------------------


def _parse_alpha_field(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _parse_layers_field(value: Any) -> tuple[int, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, (tuple, list)):
        return tuple(int(v) for v in value)
    return tuple(int(v) for v in str(value).split(";") if v != "")


def analyze_sensitivity_per_article_rows(
    per_article_rows: Sequence[Mapping[str, Any]],
    manifest_rows: Sequence[Mapping[str, Any]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    tolerance: float = RELATIVE_PPL_TOLERANCE,
) -> dict[str, Any]:
    """Recompute weighted NLL/PPL/percent changes, paired bootstrap, contrasts."""
    import numpy as np

    manifest_by_id: dict[str, dict[str, Any]] = {}
    manifest_order: list[str] = []
    for raw in manifest_rows:
        condition_id = str(raw["condition_id"])
        if condition_id in manifest_by_id:
            raise ValueError(f"duplicate manifest condition {condition_id}")
        row = dict(raw)
        row["alpha_value"] = _parse_alpha_field(raw.get("alpha"))
        rank_raw = raw.get("rank")
        row["rank"] = None if rank_raw in (None, "") else int(rank_raw)
        row["replaced_layers_tuple"] = _parse_layers_field(raw.get("replaced_layers"))
        row["static_bf16_savings_mib"] = float(raw.get("static_bf16_savings_mib") or 0.0)
        row["status"] = str(raw.get("status", "evaluated"))
        manifest_by_id[condition_id] = row
        manifest_order.append(condition_id)
    if fm.DENSE_VARIANT not in manifest_by_id:
        raise ValueError("dense condition missing from manifest")
    if manifest_by_id[fm.DENSE_VARIANT]["status"] != "evaluated":
        raise ValueError("dense condition must be evaluated")
    by_article: dict[str, dict[str, tuple[float, int]]] = {}
    article_order: list[str] = []
    observed_variants: list[str] = []
    for raw in per_article_rows:
        article_id = str(raw["article_id"])
        variant = str(raw["variant"])
        nll_sum = float(raw["nll_sum"])
        token_count = int(raw["token_count"])
        if variant not in manifest_by_id:
            raise ValueError(f"per-article variant {variant} not in manifest")
        if manifest_by_id[variant]["status"] != "evaluated":
            raise ValueError(f"per-article variant {variant} not marked evaluated")
        if not math.isfinite(nll_sum) or token_count < 0:
            raise ValueError("invalid per-article NLL/count")
        if article_id not in by_article:
            by_article[article_id] = {}
            article_order.append(article_id)
        if variant in by_article[article_id]:
            raise ValueError(f"duplicate article/variant {article_id}/{variant}")
        by_article[article_id][variant] = (nll_sum, token_count)
        if variant not in observed_variants:
            observed_variants.append(variant)
    evaluated_ids = [
        condition_id
        for condition_id in manifest_order
        if manifest_by_id[condition_id]["status"] == "evaluated"
    ]
    if set(observed_variants) != set(evaluated_ids):
        raise ValueError("observed per-article variants do not match evaluated manifest conditions")
    variant_order = [dense_id for dense_id in [fm.DENSE_VARIANT] if dense_id in evaluated_ids] + [
        cid for cid in evaluated_ids if cid != fm.DENSE_VARIANT
    ]
    n_articles = len(article_order)
    if n_articles == 0:
        raise ValueError("no articles in per-article rows")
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
    if total_tokens <= 0:
        raise ValueError("zero total tokens")
    total_sums = sums.sum(axis=0)
    mean_nll = total_sums / total_tokens
    dense_index = variant_order.index(fm.DENSE_VARIANT)
    dense_mean = float(mean_nll[dense_index])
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
    draw_dense = draw_means[:, dense_index]
    draw_extra_bits = (draw_means - draw_dense[:, None]) / math.log(2.0)
    draw_relative = np.expm1(draw_means - draw_dense[:, None])
    draw_percent = 100.0 * draw_relative
    points: dict[str, Any] = {}
    intervals: dict[str, Any] = {}
    tolerance_table: dict[str, Any] = {}
    threshold_percent = 100.0 * float(tolerance)
    for j, variant in enumerate(variant_order):
        meta = manifest_by_id[variant]
        m = float(mean_nll[j])
        relative = math.expm1(m - dense_mean)
        percent = 100.0 * relative
        extra_bits = (m - dense_mean) / math.log(2.0)
        point = {
            "condition_id": variant,
            "kind": meta.get("kind"),
            "method": meta.get("method"),
            "rank": meta.get("rank"),
            "alpha": meta.get("alpha_value"),
            "replaced_layers": list(meta["replaced_layers_tuple"]),
            "replaced_layer_count": len(meta["replaced_layers_tuple"]),
            "exploratory": bool(meta.get("exploratory")),
            "static_bf16_savings_mib": float(meta["static_bf16_savings_mib"]),
            "nll_sum": float(total_sums[j]),
            "token_count": int(total_tokens),
            "mean_nll_nats": m,
            "perplexity": math.exp(m),
            "extra_bits_per_token_vs_dense": extra_bits,
            "relative_perplexity_change_vs_dense": relative,
            "percent_perplexity_change_vs_dense": percent,
            "point_within_5pct_ppl": bool(percent <= threshold_percent),
        }
        points[variant] = point
        nll_low, nll_high = np.percentile(draw_means[:, j], [2.5, 97.5])
        bits_low, bits_high = np.percentile(draw_extra_bits[:, j], [2.5, 97.5])
        pct_low, pct_high = np.percentile(draw_percent[:, j], [2.5, 97.5])
        intervals[variant] = {
            "mean_nll_nats": {
                "point": m,
                "ci95_low": float(nll_low),
                "ci95_high": float(nll_high),
            },
            "extra_bits_per_token_vs_dense": {
                "point": extra_bits,
                "ci95_low": float(bits_low),
                "ci95_high": float(bits_high),
            },
            "percent_perplexity_change_vs_dense": {
                "point": percent,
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
        tolerance_table[variant] = {
            "point_percent_ppl_vs_dense": percent,
            "ci95_low_percent": float(pct_low),
            "ci95_high_percent": float(pct_high),
            "tolerance_percent": threshold_percent,
            "point_within_tolerance": bool(percent <= threshold_percent),
            "interval_status": status,
            "interval_completely_below_tolerance": status == "completely_below",
        }

    def draw_mean(condition_id: str):
        if condition_id not in points:
            raise KeyError(condition_id)
        return draw_means[:, variant_order.index(condition_id)]

    def point_mean(condition_id: str) -> float:
        return float(points[condition_id]["mean_nll_nats"])

    def add_nll_contrast(
        left_id: str, right_id: str, label: str
    ) -> dict[str, Any] | None:
        if left_id not in points or right_id not in points:
            return None
        delta_point = point_mean(left_id) - point_mean(right_id)
        draw_delta = draw_mean(left_id) - draw_mean(right_id)
        low, high = np.percentile(draw_delta, [2.5, 97.5])
        return {
            "label": label,
            "left": left_id,
            "right": right_id,
            "nll_delta_left_minus_right": delta_point,
            "ci95_low": float(low),
            "ci95_high": float(high),
            "negative_favors_left": bool(float(high) < 0.0),
            "interval_crosses_zero": bool(float(low) <= 0.0 <= float(high)),
            "relative_perplexity_vs_right_point": math.expm1(delta_point),
            "percent_perplexity_vs_right_point": 100.0 * math.expm1(delta_point),
        }

    # Identify reference alpha from activation-aware control conditions.
    reference_alpha_values = [
        manifest_by_id[cid]["alpha_value"]
        for cid in evaluated_ids
        if manifest_by_id[cid]["kind"] == "control"
        and manifest_by_id[cid]["method"] == "activation_aware_svd"
        and manifest_by_id[cid]["alpha_value"] is not None
    ]
    reference_alpha = float(reference_alpha_values[0]) if reference_alpha_values else None
    ranks = sorted(
        {
            int(manifest_by_id[cid]["rank"])
            for cid in evaluated_ids
            if manifest_by_id[cid]["rank"] is not None
        }
    )
    all_layers = sorted(
        {
            layer
            for cid in evaluated_ids
            for layer in manifest_by_id[cid]["replaced_layers_tuple"]
        }
    )

    def find_condition(
        *,
        kind: str | None = None,
        method: str | None = None,
        rank: int | None = None,
        alpha: float | None | object = "__any__",
        layers: tuple[int, ...] | None = None,
    ) -> str | None:
        for cid in evaluated_ids:
            meta = manifest_by_id[cid]
            if kind is not None and meta["kind"] != kind:
                continue
            if method is not None and meta["method"] != method:
                continue
            if rank is not None and meta["rank"] != rank:
                continue
            if alpha != "__any__":
                if alpha is None:
                    if meta["alpha_value"] is not None:
                        continue
                elif meta["alpha_value"] is None or not math.isclose(
                    float(meta["alpha_value"]), float(alpha), rel_tol=0.0, abs_tol=1e-12
                ):
                    continue
            if layers is not None and tuple(meta["replaced_layers_tuple"]) != tuple(layers):
                continue
            return cid
        return None

    # Alpha contrasts: each non-reference alpha minus reference at same rank.
    alpha_contrasts: dict[str, Any] = {}
    alpha_values = sorted(
        {
            manifest_by_id[cid]["alpha_value"]
            for cid in evaluated_ids
            if manifest_by_id[cid]["kind"] == "alpha_sensitivity"
            and manifest_by_id[cid]["alpha_value"] is not None
        }
    )
    for rank in ranks:
        reference_id = find_condition(
            kind="control",
            method="activation_aware_svd",
            rank=rank,
            alpha=reference_alpha,
            layers=tuple(all_layers),
        )
        if reference_id is None:
            continue
        for alpha in alpha_values:
            alpha_id = find_condition(
                kind="alpha_sensitivity",
                method="activation_aware_svd",
                rank=rank,
                alpha=float(alpha),
                layers=tuple(all_layers),
            )
            if alpha_id is None:
                continue
            key = f"alpha{format_alpha(alpha)}_minus_alpha{format_alpha(reference_alpha)}_r{rank}"
            contrast = add_nll_contrast(
                alpha_id,
                reference_id,
                f"activation-aware alpha={format_alpha(alpha)} minus alpha={format_alpha(reference_alpha)} at rank {rank}",
            )
            if contrast is not None:
                alpha_contrasts[key] = contrast
    # Half-model interactions by rank: L_all - L_first - L_second + L_dense.
    half_interactions: dict[str, Any] = {}
    half_sets_by_rank: dict[int, list[tuple[int, ...]]] = {}
    for rank in ranks:
        sets = sorted(
            {
                tuple(manifest_by_id[cid]["replaced_layers_tuple"])
                for cid in evaluated_ids
                if manifest_by_id[cid]["kind"] == "half_intervention"
                and manifest_by_id[cid]["rank"] == rank
            }
        )
        if len(sets) == 2:
            half_sets_by_rank[rank] = sets
    for rank in ranks:
        all_id = find_condition(
            kind="control",
            method="activation_aware_svd",
            rank=rank,
            alpha=reference_alpha,
            layers=tuple(all_layers),
        )
        if all_id is None or rank not in half_sets_by_rank:
            continue
        first_layers, second_layers = half_sets_by_rank[rank]
        first_id = find_condition(
            kind="half_intervention",
            method="activation_aware_svd",
            rank=rank,
            alpha=reference_alpha,
            layers=first_layers,
        )
        second_id = find_condition(
            kind="half_intervention",
            method="activation_aware_svd",
            rank=rank,
            alpha=reference_alpha,
            layers=second_layers,
        )
        if first_id is None or second_id is None:
            continue
        point_interaction = (
            point_mean(all_id)
            - point_mean(first_id)
            - point_mean(second_id)
            + point_mean(fm.DENSE_VARIANT)
        )
        draw_interaction = (
            draw_mean(all_id)
            - draw_mean(first_id)
            - draw_mean(second_id)
            + draw_mean(fm.DENSE_VARIANT)
        )
        low, high = np.percentile(draw_interaction, [2.5, 97.5])
        key = f"interaction_r{rank}"
        half_interactions[key] = {
            "rank": rank,
            "all_condition": all_id,
            "first_half_condition": first_id,
            "second_half_condition": second_id,
            "dense_condition": fm.DENSE_VARIANT,
            "first_half_layers": list(first_layers),
            "second_half_layers": list(second_layers),
            "interaction_nll_nats_per_token": point_interaction,
            "ci95_low": float(low),
            "ci95_high": float(high),
            "positive_means_combined_penalty_exceeds_sum_separate": bool(point_interaction > 0.0),
            "formula": "L_all - L_first_half - L_second_half + L_dense",
            "interpretation_note": "descriptive interaction; not a causal claim",
        }
    # Cross-rank contrast(s): activation-aware first rank vs truncated max rank; plus other AA vs T max.
    truncated_id = find_condition(
        kind="control", method="truncated_svd", layers=tuple(all_layers)
    )
    cross_rank_contrasts: dict[str, Any] = {}
    if truncated_id is not None:
        for rank in ranks:
            aa_id = find_condition(
                kind="control",
                method="activation_aware_svd",
                rank=rank,
                alpha=reference_alpha,
                layers=tuple(all_layers),
            )
            if aa_id is None:
                continue
            key = f"{aa_id}_minus_{truncated_id}"
            contrast = add_nll_contrast(
                aa_id,
                truncated_id,
                f"{aa_id} minus {truncated_id}",
            )
            if contrast is not None:
                cross_rank_contrasts[key] = contrast
    primary_cross_rank_key = None
    if truncated_id is not None and ranks:
        primary_key = f"activation_aware_svd_r{ranks[0]}_minus_{truncated_id}"
        if primary_key in cross_rank_contrasts:
            primary_cross_rank_key = primary_key
    # Candidate selection on validation.
    point_candidates: list[dict[str, Any]] = []
    point_and_interval_candidates: list[dict[str, Any]] = []
    for cid in evaluated_ids:
        meta = manifest_by_id[cid]
        if meta["method"] == "dense":
            continue
        point_candidates.append(
            {
                "condition_id": cid,
                "kind": meta["kind"],
                "method": meta["method"],
                "rank": meta["rank"],
                "alpha": meta["alpha_value"],
                "replaced_layers": list(meta["replaced_layers_tuple"]),
                "percent_ppl_vs_dense": points[cid]["percent_perplexity_change_vs_dense"],
                "ci95_low_percent": tolerance_table[cid]["ci95_low_percent"],
                "ci95_high_percent": tolerance_table[cid]["ci95_high_percent"],
                "static_bf16_savings_mib": points[cid]["static_bf16_savings_mib"],
                "point_within_tolerance": tolerance_table[cid]["point_within_tolerance"],
                "interval_status": tolerance_table[cid]["interval_status"],
                "selection_label": "selected on validation (exploratory; not test evidence)",
            }
        )
        if (
            tolerance_table[cid]["point_within_tolerance"]
            and tolerance_table[cid]["interval_completely_below_tolerance"]
        ):
            point_and_interval_candidates.append(point_candidates[-1])
    meeting_point = [
        row for row in point_candidates if row["point_within_tolerance"]
    ]
    return {
        "n_articles": n_articles,
        "article_ids": article_order,
        "article_token_counts": [int(v) for v in article_counts.tolist()],
        "total_tokens": int(total_tokens),
        "variant_order": variant_order,
        "dense_variant": fm.DENSE_VARIANT,
        "reference_alpha": reference_alpha,
        "ranks": ranks,
        "bootstrap": {
            "unit": "whole article",
            "paired_across_variants": True,
            "resamples": int(resamples),
            "seed": int(seed),
            "interval": "95% percentile",
            "ratio_recomputed_within_each_draw": True,
        },
        "points": points,
        "intervals": intervals,
        "tolerance": {
            "tolerance_percent": threshold_percent,
            "conditions": tolerance_table,
        },
        "alpha_contrasts": alpha_contrasts,
        "half_interactions": half_interactions,
        "cross_rank_contrasts": cross_rank_contrasts,
        "primary_cross_rank_key": primary_cross_rank_key,
        "selection_on_validation": {
            "note": "exploratory candidate selection on reused validation; not test evidence",
            "meeting_point_estimate": meeting_point,
            "meeting_point_and_interval_completely_below": point_and_interval_candidates,
        },
    }


def summarize_matched_controls(
    matched_control_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = {str(row["variant"]): dict(row) for row in matched_control_rows}
    if fm.DENSE_VARIANT not in rows:
        raise ValueError("dense matched-control row missing")
    dense = rows[fm.DENSE_VARIANT]
    dense_mean = float(dense["subset_mean_nll"])
    dense_kl = float(dense["subset_mean_forward_kl_nats"])
    controls: dict[str, Any] = {}
    for variant, row in rows.items():
        mean_nll = float(row["subset_mean_nll"])
        mean_kl = float(row["subset_mean_forward_kl_nats"])
        controls[variant] = {
            "selected_positions": int(row["selected_positions"]),
            "subset_nll_sum": float(row["subset_nll_sum"]),
            "subset_mean_nll": mean_nll,
            "subset_mean_forward_kl_nats": mean_kl,
            "subset_nll_delta_vs_dense": mean_nll - dense_mean,
            "subset_percent_ppl_vs_dense": 100.0 * math.expm1(mean_nll - dense_mean),
            "subset_kl_delta_vs_dense": mean_kl - dense_kl,
            "dense_self_kl_abs": row.get("dense_self_kl_abs"),
            "dense_self_kl_tolerance": row.get("dense_self_kl_tolerance"),
        }
    return {
        "selected_positions": int(dense["selected_positions"]),
        "dense_subset_mean_nll": dense_mean,
        "dense_subset_mean_kl": dense_kl,
        "controls": controls,
    }


def summarize_local_and_propagated_errors(
    local_error_rows: Sequence[Mapping[str, Any]],
    propagated_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    local_by_variant: dict[str, dict[int, float]] = {}
    for row in local_error_rows:
        variant_id = str(row["variant_id"])
        local_by_variant.setdefault(variant_id, {})[int(row["layer_index"])] = float(
            row["relative_squared_error"]
        )
    propagated_by_variant: dict[str, dict[int, float]] = {}
    for row in propagated_rows:
        variant_id = str(row["variant_id"])
        propagated_by_variant.setdefault(variant_id, {})[int(row["layer_index"])] = float(
            row["relative_squared_deviation"]
        )
    local_ids = sorted(local_by_variant)
    propagated_ids = sorted(propagated_by_variant)
    local_summary: dict[str, Any] = {
        "variants": local_ids,
        "by_variant": {
            variant: {
                "layers": sorted(values),
                "relative_squared_error_by_layer": {
                    str(layer): value for layer, value in sorted(values.items())
                },
                "min": min(values.values()) if values else None,
                "max": max(values.values()) if values else None,
                "median": (
                    sorted(values.values())[len(values) // 2]
                    if values and len(values) % 2 == 1
                    else (
                        (sorted(values.values())[len(values) // 2 - 1] + sorted(values.values())[len(values) // 2]) / 2
                        if values
                        else None
                    )
                ),
            }
            for variant, values in local_by_variant.items()
        },
    }
    if len(local_ids) == 2:
        aa_id = next((v for v in local_ids if v.startswith("activation_aware_svd")), local_ids[0])
        t_id = next((v for v in local_ids if v.startswith("truncated_svd")), local_ids[1])
        layers = sorted(set(local_by_variant[aa_id]) & set(local_by_variant[t_id]))
        aa_lower = [
            layer
            for layer in layers
            if local_by_variant[aa_id][layer] < local_by_variant[t_id][layer]
        ]
        t_lower = [layer for layer in layers if local_by_variant[t_id][layer] < local_by_variant[aa_id][layer]]
        differences = {
            str(layer): local_by_variant[aa_id][layer] - local_by_variant[t_id][layer]
            for layer in layers
        }
        local_summary["comparison"] = {
            "aa_variant": aa_id,
            "truncated_variant": t_id,
            "layers_aa_lower": aa_lower,
            "layers_truncated_lower": t_lower,
            "ties": [layer for layer in layers if layer not in aa_lower and layer not in t_lower],
            "aa_minus_truncated_relative_squared_error_by_layer": differences,
            "aa_relative_to_truncated_ratio_by_layer": {
                str(layer): (
                    local_by_variant[aa_id][layer] / local_by_variant[t_id][layer]
                    if local_by_variant[t_id][layer] != 0.0
                    else None
                )
                for layer in layers
            },
        }
    propagated_summary: dict[str, Any] = {
        "variants": propagated_ids,
        "by_variant": {
            variant: {
                "layers": sorted(values),
                "relative_squared_deviation_by_layer": {
                    str(layer): value for layer, value in sorted(values.items())
                },
                "max_depth_relative_squared_deviation": values[max(values)]
                if values
                else None,
                "max_relative_squared_deviation": max(values.values()) if values else None,
                "min_relative_squared_deviation": min(values.values()) if values else None,
            }
            for variant, values in propagated_by_variant.items()
        },
        "note": "relative squared post-block hidden-state deviation from dense at identical selected rows by depth; accumulated deviation, not causal attribution",
    }
    return {"local_projection": local_summary, "propagated_deviation": propagated_summary}


def compare_sensitivity_controls_to_m24(
    m25_run_dir: Path | str, m24_run_dir: Path | str | None = None
) -> dict[str, Any]:
    m25_path = Path(m25_run_dir)
    m24_path = Path(m24_run_dir) if m24_run_dir is not None else M24_RUN_SUBPATH
    article_rows = list(csv.DictReader((m25_path / "article_summary.csv").open(newline="", encoding="utf-8")))
    m25_rows = list(csv.DictReader((m25_path / "per_article_nll.csv").open(newline="", encoding="utf-8")))
    m24_articles = list(csv.DictReader((Path(m24_path) / "article_summary.csv").open(newline="", encoding="utf-8")))
    m24_rows = list(csv.DictReader((Path(m24_path) / "per_article_nll.csv").open(newline="", encoding="utf-8")))
    m25_article_ids = [row["article_id"] for row in article_rows]
    m24_article_ids = [row["article_id"] for row in m24_articles]
    article_ids_match = m25_article_ids == m24_article_ids
    counts_match = all(
        (r25["article_id"], int(r25["token_count"])) == (r24["article_id"], int(r24["token_count"]))
        for r25, r24 in zip(article_rows, m24_articles)
    ) and len(article_rows) == len(m24_articles)
    m25 = {
        (row["article_id"], row["variant"]): (float(row["nll_sum"]), int(row["token_count"]))
        for row in m25_rows
    }
    m24 = {
        (row["article_id"], row["variant"]): (float(row["nll_sum"]), int(row["token_count"]))
        for row in m24_rows
    }
    control_ids = [
        fm.DENSE_VARIANT,
        "activation_aware_svd_r1024",
        "activation_aware_svd_r1280",
        "activation_aware_svd_r1536",
        "truncated_svd_r1536",
    ]
    comparisons: dict[str, Any] = {}
    material = not (article_ids_match and counts_match)
    for condition_id in control_ids:
        if condition_id not in {row["variant"] for row in m25_rows}:
            comparisons[condition_id] = {
                "present_in_m25": False,
                "present_in_m24": condition_id in {row["variant"] for row in m24_rows},
            }
            material = True
            continue
        diffs = []
        rels = []
        total25 = 0.0
        total24 = 0.0
        count_pairs = 0
        for article_id in m25_article_ids:
            key = (article_id, condition_id)
            if key not in m25 or key not in m24:
                raise ValueError(f"missing M2.4/M2.5 control row {key}")
            nll25, count25 = m25[key]
            nll24, count24 = m24[key]
            if count25 != count24:
                raise ValueError(f"token count mismatch for {key}")
            diff = abs(nll25 - nll24)
            rel = diff / max(1.0, abs(nll24))
            diffs.append(diff)
            rels.append(rel)
            total25 += nll25
            total24 += nll24
            count_pairs += 1
        max_abs = max(diffs) if diffs else 0.0
        max_rel = max(rels) if rels else 0.0
        total_diff = abs(total25 - total24)
        total_rel = total_diff / max(1.0, abs(total24))
        condition_material = bool(max_rel > 1e-5 or total_rel > 1e-6)
        if condition_material:
            material = True
        comparisons[condition_id] = {
            "present_in_m25": True,
            "present_in_m24": True,
            "articles_compared": count_pairs,
            "total_nll_m25": total25,
            "total_nll_m24": total24,
            "total_nll_abs_diff": total_diff,
            "total_nll_relative_diff": total_rel,
            "max_per_article_abs_diff": max_abs,
            "max_per_article_relative_diff": max_rel,
            "material_deviation": condition_material,
            "material_threshold_note": "material flagged if max relative per-article diff > 1e-5 or total relative diff > 1e-6",
        }
    return {
        "m25_run_dir": str(m25_path),
        "m24_run_dir": str(m24_path),
        "article_ids_match": article_ids_match,
        "article_token_counts_match": counts_match,
        "m25_article_count": len(article_rows),
        "m24_article_count": len(m24_articles),
        "control_comparisons": comparisons,
        "material_deviation_detected": material,
    }


def verify_extracted_sensitivity_run(
    run_dir: Path | str,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    required = [
        "metadata.json",
        "article_summary.csv",
        "per_article_nll.csv",
        "condition_manifest.csv",
        "variant_summary.csv",
        "selected_positions.csv",
        "matched_controls.csv",
        "local_projection_errors.csv",
        "propagated_deviation.csv",
        "factor_checks.csv",
        "factor_summary.csv",
        "moment_stats.csv",
        "factor_timings.csv",
        "factor_diagnostics.csv",
        "validation_checks.csv",
        "layer_targets.csv",
    ]
    missing = [name for name in required if not (run_path / name).is_file()]
    if missing:
        raise PythiaSensitivityError(f"extracted run missing files: {missing}")
    metadata = json.loads((run_path / "metadata.json").read_text(encoding="utf-8"))
    manifest = list(csv.DictReader((run_path / "condition_manifest.csv").open(newline="", encoding="utf-8")))
    articles = list(csv.DictReader((run_path / "article_summary.csv").open(newline="", encoding="utf-8")))
    per_article = list(csv.DictReader((run_path / "per_article_nll.csv").open(newline="", encoding="utf-8")))
    variant_rows = list(csv.DictReader((run_path / "variant_summary.csv").open(newline="", encoding="utf-8")))
    selected_rows = list(csv.DictReader((run_path / "selected_positions.csv").open(newline="", encoding="utf-8")))
    matched_rows = list(csv.DictReader((run_path / "matched_controls.csv").open(newline="", encoding="utf-8")))
    local_rows = list(csv.DictReader((run_path / "local_projection_errors.csv").open(newline="", encoding="utf-8")))
    prop_rows = list(csv.DictReader((run_path / "propagated_deviation.csv").open(newline="", encoding="utf-8")))
    factor_checks = list(csv.DictReader((run_path / "factor_checks.csv").open(newline="", encoding="utf-8")))
    validation_checks = list(csv.DictReader((run_path / "validation_checks.csv").open(newline="", encoding="utf-8")))
    factor_diagnostics = list(csv.DictReader((run_path / "factor_diagnostics.csv").open(newline="", encoding="utf-8")))
    if metadata.get("status") != "completed":
        raise PythiaSensitivityError("run metadata status is not completed")
    expected_conditions = len(metadata.get("condition_specs", []))
    if len(manifest) != expected_conditions:
        raise PythiaSensitivityError("condition manifest count mismatch")
    expected_articles = int(metadata.get("counts", {}).get("validation_articles", 0))
    if len(articles) != expected_articles or expected_articles <= 0:
        raise PythiaSensitivityError("article summary count mismatch")
    selected_expected = int(metadata.get("counts", {}).get("selected_positions", 0))
    if len(selected_rows) != selected_expected:
        raise PythiaSensitivityError("selected positions row count mismatch")
    evaluated_ids = [row["condition_id"] for row in manifest if row["status"] == "evaluated"]
    if len(per_article) != expected_articles * len(evaluated_ids):
        raise PythiaSensitivityError("per-article row count mismatch")
    for row in per_article:
        if not math.isfinite(float(row["nll_sum"])) or int(row["token_count"]) < 0:
            raise PythiaSensitivityError("invalid per-article NLL/count")
    failed_validation = [row for row in validation_checks if row["passed"] != "true"]
    if failed_validation:
        raise PythiaSensitivityError(f"validation checks failed: {failed_validation}")
    analysis = analyze_sensitivity_per_article_rows(
        per_article,
        manifest,
        resamples=resamples,
        seed=seed,
    )
    # Compare remote basic summary with local recomputation for evaluated conditions.
    remote = {
        row["condition_id"]: row
        for row in variant_rows
        if row["status"] == "evaluated"
    }
    mismatches: list[str] = []
    for condition_id in evaluated_ids:
        if condition_id not in remote:
            mismatches.append(f"{condition_id}/missing")
            continue
        local_point = analysis["points"][condition_id]
        for remote_key, local_key in (
            ("nll_sum", "nll_sum"),
            ("token_count", "token_count"),
            ("mean_nll_nats", "mean_nll_nats"),
            ("perplexity", "perplexity"),
            ("extra_bits_per_token_vs_dense", "extra_bits_per_token_vs_dense"),
            ("relative_perplexity_change_vs_dense", "relative_perplexity_change_vs_dense"),
            ("percent_perplexity_change_vs_dense", "percent_perplexity_change_vs_dense"),
        ):
            if abs(float(remote[condition_id][remote_key]) - float(local_point[local_key])) > 1e-8 * max(
                1.0, abs(float(remote[condition_id][remote_key]))
            ):
                mismatches.append(f"{condition_id}/{remote_key}")
    if mismatches:
        raise PythiaSensitivityError(f"remote variant summary differs from local recomputation: {mismatches}")
    matched_summary = summarize_matched_controls(matched_rows)
    if abs(matched_summary["controls"][fm.DENSE_VARIANT]["subset_mean_forward_kl_nats"]) > DENSE_SELF_KL_TOL:
        raise PythiaSensitivityError("dense self KL exceeds tolerance")
    diagnostics_summary = summarize_local_and_propagated_errors(local_rows, prop_rows)
    return {
        "verified": True,
        "run_dir": str(run_path),
        "condition_count": len(manifest),
        "evaluated_conditions": evaluated_ids,
        "skipped_conditions": [
            row["condition_id"] for row in manifest if row["status"] == "skipped"
        ],
        "article_count": len(articles),
        "total_tokens": analysis["total_tokens"],
        "selected_positions": len(selected_rows),
        "factor_checks_total": len(factor_checks),
        "factor_checks_passed": sum(1 for row in factor_checks if row["passed"] == "true"),
        "factor_checks_failed": sum(1 for row in factor_checks if row["passed"] == "false"),
        "factor_diagnostics_rows": len(factor_diagnostics),
        "validation_checks_total": len(validation_checks),
        "validation_checks_passed": sum(1 for row in validation_checks if row["passed"] == "true"),
        "analysis": analysis,
        "matched_controls_summary": matched_summary,
        "local_propagated_summary": diagnostics_summary,
    }


LOCAL_CONDITION_SUMMARY_FIELDS = [
    "condition_id",
    "kind",
    "method",
    "rank",
    "alpha",
    "replaced_layers",
    "replaced_layer_count",
    "exploratory",
    "status",
    "static_bf16_savings_mib",
    "nll_sum",
    "token_count",
    "mean_nll_nats",
    "mean_nll_ci_low",
    "mean_nll_ci_high",
    "perplexity",
    "extra_bits_per_token_vs_dense",
    "extra_bits_ci_low",
    "extra_bits_ci_high",
    "percent_perplexity_change_vs_dense",
    "percent_ppl_ci_low",
    "percent_ppl_ci_high",
    "point_within_5pct_ppl",
    "interval_status_5pct_ppl",
    "interval_completely_below_5pct",
]


def analyze_sensitivity_run(
    run_dir: Path | str,
    *,
    m24_run_dir: Path | str | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    write_files: bool = True,
) -> dict[str, Any]:
    verification = verify_extracted_sensitivity_run(
        run_dir, resamples=resamples, seed=seed
    )
    run_path = Path(run_dir)
    m24_comparison = compare_sensitivity_controls_to_m24(run_path, m24_run_dir)
    manifest = list(csv.DictReader((run_path / "condition_manifest.csv").open(newline="", encoding="utf-8")))
    analysis = verification["analysis"]
    points = analysis["points"]
    intervals = analysis["intervals"]
    condition_summary_rows: list[dict[str, Any]] = []
    for manifest_row in manifest:
        condition_id = str(manifest_row["condition_id"])
        row = {
            "condition_id": condition_id,
            "kind": manifest_row["kind"],
            "method": manifest_row["method"],
            "rank": manifest_row["rank"],
            "alpha": manifest_row["alpha"],
            "replaced_layers": manifest_row["replaced_layers"],
            "replaced_layer_count": manifest_row["replaced_layer_count"],
            "exploratory": manifest_row["exploratory"],
            "status": manifest_row["status"],
            "static_bf16_savings_mib": manifest_row["static_bf16_savings_mib"],
        }
        if condition_id in points:
            p = points[condition_id]
            iv = intervals[condition_id]
            tol = analysis["tolerance"]["conditions"][condition_id]
            row.update(
                {
                    "nll_sum": p["nll_sum"],
                    "token_count": p["token_count"],
                    "mean_nll_nats": p["mean_nll_nats"],
                    "mean_nll_ci_low": iv["mean_nll_nats"]["ci95_low"],
                    "mean_nll_ci_high": iv["mean_nll_nats"]["ci95_high"],
                    "perplexity": p["perplexity"],
                    "extra_bits_per_token_vs_dense": p["extra_bits_per_token_vs_dense"],
                    "extra_bits_ci_low": iv["extra_bits_per_token_vs_dense"]["ci95_low"],
                    "extra_bits_ci_high": iv["extra_bits_per_token_vs_dense"]["ci95_high"],
                    "percent_perplexity_change_vs_dense": p[
                        "percent_perplexity_change_vs_dense"
                    ],
                    "percent_ppl_ci_low": tol["ci95_low_percent"],
                    "percent_ppl_ci_high": tol["ci95_high_percent"],
                    "point_within_5pct_ppl": tol["point_within_tolerance"],
                    "interval_status_5pct_ppl": tol["interval_status"],
                    "interval_completely_below_5pct": tol[
                        "interval_completely_below_tolerance"
                    ],
                }
            )
        condition_summary_rows.append(row)
    contrast_rows: list[dict[str, Any]] = []
    for category, collection in (
        ("alpha_contrast", analysis["alpha_contrasts"]),
        ("cross_rank_contrast", analysis["cross_rank_contrasts"]),
    ):
        for name, contrast in collection.items():
            contrast_rows.append(
                {
                    "category": category,
                    "name": name,
                    "left": contrast["left"],
                    "right": contrast["right"],
                    "nll_delta_left_minus_right": contrast[
                        "nll_delta_left_minus_right"
                    ],
                    "ci95_low": contrast["ci95_low"],
                    "ci95_high": contrast["ci95_high"],
                    "negative_favors_left": contrast["negative_favors_left"],
                    "relative_perplexity_vs_right_point": contrast[
                        "relative_perplexity_vs_right_point"
                    ],
                    "percent_perplexity_vs_right_point": contrast[
                        "percent_perplexity_vs_right_point"
                    ],
                }
            )
    interaction_rows = [
        {
            "name": name,
            "rank": interaction["rank"],
            "all_condition": interaction["all_condition"],
            "first_half_condition": interaction["first_half_condition"],
            "second_half_condition": interaction["second_half_condition"],
            "dense_condition": interaction["dense_condition"],
            "interaction_nll_nats_per_token": interaction["interaction_nll_nats_per_token"],
            "ci95_low": interaction["ci95_low"],
            "ci95_high": interaction["ci95_high"],
            "positive_means_combined_penalty_exceeds_sum_separate": interaction[
                "positive_means_combined_penalty_exceeds_sum_separate"
            ],
        }
        for name, interaction in analysis["half_interactions"].items()
    ]
    output = {
        "verification": verification,
        "m24_control_comparison": m24_comparison,
        "analysis": analysis,
        "matched_controls_summary": verification["matched_controls_summary"],
        "local_propagated_summary": verification["local_propagated_summary"],
    }
    if write_files:
        _write_csv(
            run_path / "condition_summary.csv",
            LOCAL_CONDITION_SUMMARY_FIELDS,
            condition_summary_rows,
        )
        _write_csv(
            run_path / "contrasts.csv",
            [
                "category",
                "name",
                "left",
                "right",
                "nll_delta_left_minus_right",
                "ci95_low",
                "ci95_high",
                "negative_favors_left",
                "relative_perplexity_vs_right_point",
                "percent_perplexity_vs_right_point",
            ],
            contrast_rows,
        )
        _write_csv(
            run_path / "interactions.csv",
            [
                "name",
                "rank",
                "all_condition",
                "first_half_condition",
                "second_half_condition",
                "dense_condition",
                "interaction_nll_nats_per_token",
                "ci95_low",
                "ci95_high",
                "positive_means_combined_penalty_exceeds_sum_separate",
            ],
            interaction_rows,
        )
        for filename, payload in (
            ("analysis.json", output),
            ("m24_control_comparison.json", m24_comparison),
            ("verification.json", verification),
        ):
            (run_path / filename).write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    return output
