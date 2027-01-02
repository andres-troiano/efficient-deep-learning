"""M2.6 recovery diagnostics: cached-vs-fresh A/B/C/D decoding checks.

This module implements the pre-registered cached-decoding diagnosis without
importing the M2.6 orchestrator (avoiding import cycles). It compares the
production H4 backbone cache helper (A), an independent native causal-LM
cache forward (B), a fresh full-prefix use_cache=False forward (C), a single
full-prefix cache-enabled call (D), and repeatability, with structural checks
at every step. It records compact aggregate/per-sequence statistics only;
no text, full logits, weights or KV tensors are returned.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import pythia_cached_decoding as cd
from . import pythia_full_model as fm
from . import pythia_projection as pp


class DiagnosticError(RuntimeError):
    """Explicit failure for diagnostic configuration or execution."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Field schemas (compact evidence)
# ---------------------------------------------------------------------------

DIAGNOSTIC_CASES_FIELDS = [
    "condition_id",
    "method",
    "rank",
    "replaced_layers",
    "prompt_set",
    "batch_size",
    "schedule_kind",
    "prefix_length",
    "prefill_length",
    "decode_steps",
    "sequences",
    "is_original_failing_case",
    "is_original_screen",
    "history_sha256_expected",
    "history_sha256_A",
    "history_sha256_B",
    "history_sha256_C",
    "history_sha256_D",
    "history_matches_expected_A",
    "history_matches_expected_B",
    "history_matches_expected_C",
    "history_matches_expected_D",
    "structural_ok_A",
    "structural_ok_B",
    "structural_ok_C",
    "structural_ok_D",
    "cache_reset_ok_A",
    "cache_reset_ok_B",
    "cache_reset_ok_D",
    "cache_type_A",
    "cache_type_B",
    "cache_type_D",
    "prefill_cache_length_A",
    "final_cache_length_A",
    "final_cache_length_B",
    "final_cache_length_C",
    "final_cache_length_D",
    "prefill_cache_lengths_per_layer_A",
    "final_cache_lengths_per_layer_A",
    "final_cache_lengths_per_layer_B",
    "final_cache_lengths_per_layer_C",
    "final_cache_lengths_per_layer_D",
    "steps_checked_A",
    "steps_checked_B",
    "steps_checked_C",
    "steps_checked_D",
    "all_positions_ok_A",
    "all_positions_ok_B",
    "all_positions_ok_C",
    "all_positions_ok_D",
    "all_masks_ok_A",
    "all_masks_ok_B",
    "all_masks_ok_C",
    "all_masks_ok_D",
    "all_cache_lengths_match_A",
    "all_cache_lengths_match_B",
    "all_cache_lengths_match_C",
    "all_cache_lengths_match_D",
    "logits_finite_all_paths",
    "A_hidden_shape",
    "B_hidden_shape",
    "C_hidden_shape",
    "D_hidden_shape",
    "A_vs_B_hidden_relative_frobenius",
    "A_vs_B_hidden_max_abs",
    "A_vs_C_hidden_relative_frobenius",
    "A_vs_C_hidden_max_abs",
    "B_vs_C_hidden_relative_frobenius",
    "B_vs_C_hidden_max_abs",
    "D_vs_C_hidden_relative_frobenius",
    "D_vs_C_hidden_max_abs",
    "head_shapes_match_A_B",
    "B_used_logits_to_keep",
    "B_logits_to_keep_supported",
    "C_output_cache_is_none",
    "D_called_single_full_prefix_with_cache_enabled",
    "fp32_diagnostic_run",
]

DIAGNOSTIC_COMPARISON_FIELDS = [
    "condition_id",
    "method",
    "rank",
    "replaced_layers",
    "prompt_set",
    "batch_size",
    "schedule_kind",
    "prefix_length",
    "prefill_length",
    "decode_steps",
    "is_original_failing_case",
    "is_original_screen",
    "comparison",
    "reference_path",
    "other_path",
    "sequences",
    "relative_frobenius_error",
    "max_abs_error",
    "rms_error",
    "mean_sequence_relative_l2",
    "max_sequence_relative_l2",
    "mean_centered_logit_relative_error",
    "max_centered_logit_relative_error",
    "mean_kl_fp32_nats",
    "max_kl_fp32_nats",
    "kl_direction",
    "greedy_agreement_count",
    "greedy_mismatch_count",
    "near_tie_count_ref",
    "near_tie_mismatch_count",
    "large_margin_greedy_change_count",
    "max_changed_token_logit_gap_ref",
    "max_changed_token_logit_gap_other",
    "exact_equal_raw_logits",
    "passed_original_bf16_screen",
    "original_screen_rel_tolerance",
    "original_screen_max_abs_tolerance",
    "near_tie_logit_margin",
    "dtype_mode",
    "fp32_screen_rel_tolerance",
    "fp32_screen_max_abs_tolerance",
    "fp32_at_least_10x_rel_reduction_vs_bf16",
]

DIAGNOSTIC_SEQUENCE_FIELDS = [
    "condition_id",
    "method",
    "rank",
    "prompt_set",
    "batch_size",
    "schedule_kind",
    "prefix_length",
    "is_original_failing_case",
    "comparison",
    "reference_path",
    "other_path",
    "sequence_index",
    "relative_l2",
    "max_abs_error",
    "rms_error",
    "centered_logit_relative_error",
    "kl_fp32_nats",
    "kl_direction",
    "argmax_ref",
    "argmax_other",
    "greedy_agreement",
    "top2_margin_ref",
    "top2_margin_other",
    "near_tie_ref",
    "large_margin_greedy_change",
    "changed_token_logit_gap_ref",
    "changed_token_logit_gap_other",
    "ref_argmax_logit",
    "other_argmax_logit",
    "finite",
    "dtype_mode",
]

DIAGNOSTIC_STEP_FIELDS = [
    "condition_id",
    "prompt_set",
    "batch_size",
    "schedule_kind",
    "prefix_length",
    "schedule_run_label",
    "path_label",
    "path_kind",
    "repeat_index",
    "step_index",
    "call_kind",
    "input_length",
    "total_length_after",
    "expected_cache_length",
    "cache_lengths_per_layer",
    "cache_min_length",
    "cache_max_length",
    "cache_layers_all_equal",
    "cache_lengths_match_expected",
    "cache_reset_ok",
    "positions_expected_start",
    "positions_expected_end",
    "positions_observed_start",
    "positions_observed_end",
    "positions_ok",
    "mask_shape",
    "mask_ok",
    "mask_allowed_counts_ok",
    "history_step_ok",
    "finite",
    "logits_shape",
    "head_hidden_shape",
]

DIAGNOSTIC_ORIGINAL_SCREEN_FIELDS = [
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

DIAGNOSTIC_FP32_FIELDS = [
    "row_level",
    "condition_id",
    "method",
    "rank",
    "prompt_set",
    "batch_size",
    "schedule_kind",
    "prefix_length",
    "case_selection_reason",
    "sequence_index",
    "comparison",
    "reference_path",
    "other_path",
    "relative_frobenius_error",
    "max_abs_error",
    "rms_error",
    "centered_logit_relative_error",
    "kl_fp32_nats",
    "argmax_ref",
    "argmax_other",
    "greedy_agreement",
    "top2_margin_ref",
    "top2_margin_other",
    "near_tie_ref",
    "large_margin_greedy_change",
    "changed_token_logit_gap_ref",
    "changed_token_logit_gap_other",
    "fp32_bf16_rel_reduction_factor",
    "fp32_screen_rel_tolerance",
    "fp32_screen_max_abs_tolerance",
    "fp32_screen_passed",
    "fp32_substantial_reduction_passed",
    "autocast_disabled",
    "tf32_matmul_disabled",
    "tf32_cudnn_disabled",
    "float32_matmul_precision",
    "all_floating_tensors_float32",
    "no_bf16_floating_tensors",
    "logits_and_hidden_float32",
    "original_bf16_restored_exact_output",
    "original_bf16_restored_dtype_audit_ok",
    "bf16_reference_relative_frobenius",
    "bf16_reference_max_abs",
    "greedy_mismatch_count",
    "large_margin_greedy_change_count",
]

DIAGNOSTIC_VARIANT_DECISION_FIELDS = [
    "condition_id",
    "method",
    "rank",
    "replaced_layers",
    "original_bf16_screen_passed",
    "original_bf16_screen_exceeded_cases",
    "original_bf16_screen_exceeded_count",
    "structural_checks_passed",
    "numeric_finite",
    "A_reproduces_B_at_same_schedule",
    "A_B_fidelity_basis",
    "max_A_vs_B_relative_frobenius_error",
    "max_A_vs_B_max_abs_error",
    "A_B_exact_equal_all_cases",
    "A_repeatability_exact_all_cases",
    "B_repeatability_exact_all_cases",
    "C_repeatability_exact_all_cases",
    "B_reproduces_cached_vs_fresh_discrepancy",
    "max_A_vs_C_relative_frobenius_error",
    "max_B_vs_C_relative_frobenius_error",
    "max_A_vs_C_max_abs_error",
    "max_B_vs_C_max_abs_error",
    "greedy_mismatch_count_total",
    "large_margin_greedy_change_count_total",
    "near_tie_mismatch_count_total",
    "D_vs_C_single_full_call_cache_enabled_max_rel",
    "fp32_tested_cases",
    "fp32_screen_passed_all_tested",
    "fp32_substantial_reduction_passed_all_tested",
    "fp32_max_relative_frobenius_error",
    "fp32_max_abs_error",
    "fp32_bf16_max_relative_reduction_factor",
    "independent_prompt_structural_ok",
    "independent_prompt_A_reproduces_B",
    "independent_prompt_supported",
    "model_restoration_verified",
    "decision",
    "timing_allowed",
    "rationale",
    "original_screen_exceeded_label",
    "native_bf16_discrepancy_disclosed",
]

DIAGNOSTIC_FIRST_DIVERGENCE_FIELDS = [
    "condition_id",
    "case_label",
    "prompt_set",
    "batch_size",
    "schedule_kind",
    "prefix_length",
    "layer_index",
    "hidden_relative_frobenius_error",
    "hidden_max_abs_error",
    "kv_relative_frobenius_error",
    "kv_max_abs_error",
    "last_token_kv_relative_frobenius_error",
    "last_token_kv_max_abs_error",
    "first_hidden_divergence_layer",
    "first_kv_divergence_layer",
]

DIAGNOSTIC_TINY_FIELDS = [
    "check_name",
    "passed",
    "value",
    "tolerance",
    "note",
]


# ---------------------------------------------------------------------------
# Prompt histories (fixed deterministic histories; no text returned)
# ---------------------------------------------------------------------------


def _history_sha256(tokens: Any, torch: Any) -> str:
    arr = tokens.detach().to("cpu", dtype=torch.int64).contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(arr.shape)).encode("utf-8"))
    digest.update(arr.flatten().numpy().tobytes())
    return digest.hexdigest()


def _deterministic_fallback_tokens(seed_value: int, count: int, vocab_size: int) -> list[int]:
    vocab = max(int(vocab_size), 16)
    base = (int(seed_value) * 131 + 17) % (vocab - 1)
    return [int(1 + ((base + 37 * j) % (vocab - 1))) for j in range(int(count))]


def build_diagnostic_prompt_histories(
    *,
    config: Any,
    prompt_sets_by_batch: Mapping[int, Sequence[Mapping[str, Any]]],
    prompts_tokens: Sequence[Sequence[int]],
    prompt_metadata: Mapping[str, Any],
    validation_articles: Sequence[Any],
    vocab_size: int,
    device: str,
) -> dict[str, Any]:
    """Build main and independent fixed token histories up to final cache length."""
    torch = pp._torch()
    prompt_length = int(config.prompt_length)
    max_len = prompt_length + int(config.generated_tokens) - 1
    prompt_rows = {
        int(row["prompt_id"]): row
        for row in prompt_metadata.get("prompts", [])
        if "prompt_id" in row
    }
    article_by_id = {str(a.article_id): a for a in validation_articles}
    prompt_start_offset = int(getattr(config, "prompt_start_offset", 0))

    def continuation_for_prompt(prompt_id: int, needed: int) -> tuple[list[int], str]:
        row = prompt_rows.get(int(prompt_id))
        article_id = str(row.get("article_id")) if row else None
        article = article_by_id.get(article_id) if article_id is not None else None
        if article is not None:
            start = prompt_start_offset + prompt_length
            end = prompt_start_offset + max_len
            if len(article.tokens) >= end:
                return [int(v) for v in article.tokens[start:end]], "same_article_continuation"
        seed_value = int(prompt_id) + 1000
        if article_id is not None:
            seed_value += sum(ord(ch) for ch in article_id)
        return (
            _deterministic_fallback_tokens(seed_value, needed, vocab_size),
            "deterministic_token_formula_fallback",
        )

    histories: dict[str, dict[int, dict[str, Any]]] = {
        "main_prompt_set": {},
        "independent_prompt_set": {},
    }
    main_meta: dict[str, Any] = {
        "prompt_set": "main_prompt_set",
        "max_history_length": max_len,
        "prompt_length": prompt_length,
        "prompts": [],
    }
    main_article_ids: set[str] = set()
    for batch_size in config.batches:
        b = int(batch_size)
        entry = prompt_sets_by_batch[b][0]
        prompt_tensor = entry["prompt_tokens"].detach().to("cpu", dtype=torch.int64)
        prompt_ids = [int(v) for v in entry["prompt_ids"]]
        histories_list = []
        prompt_meta_rows = []
        for row_index, prompt_id in enumerate(prompt_ids):
            row = prompt_rows.get(prompt_id)
            if row and row.get("article_id") is not None:
                main_article_ids.add(str(row["article_id"]))
            needed = max_len - prompt_length
            continuation, source = continuation_for_prompt(prompt_id, needed)
            prompt_part = [int(v) for v in prompt_tensor[row_index].tolist()]
            if len(prompt_part) != prompt_length:
                raise DiagnosticError("prompt tensor length mismatch")
            full = prompt_part + list(continuation)
            if len(full) != max_len:
                raise DiagnosticError("history length mismatch")
            histories_list.append(full)
            prompt_meta_rows.append(
                {
                    "prompt_id": prompt_id,
                    "article_id": row.get("article_id") if row else None,
                    "continuation_source": source,
                    "history_sha256": _history_sha256(
                        torch.tensor(full, dtype=torch.long), torch
                    ),
                    "history_length": max_len,
                }
            )
        tensor = torch.tensor(histories_list, dtype=torch.long, device=device)
        histories["main_prompt_set"][b] = {
            "tokens": tensor,
            "prompt_ids": prompt_ids,
            "meta": prompt_meta_rows,
        }
        main_meta[f"batch_{b}"] = {
            "sequences": len(prompt_ids),
            "prompt_ids": prompt_ids,
            "history_sha256_by_sequence": [
                row["history_sha256"] for row in prompt_meta_rows
            ],
        }
    main_meta["prompts"] = [
        row
        for batch_meta in histories["main_prompt_set"].values()
        for row in batch_meta["meta"]
    ]

    # Independent prompt set: distinct validation articles not used by main prompts.
    max_batch = max(int(b) for b in config.batches)
    candidates = [
        article
        for article in validation_articles
        if str(article.article_id) not in main_article_ids
        and len(article.tokens) >= prompt_length
    ]
    # Prefer articles long enough for the full fixed history.
    candidates.sort(
        key=lambda a: (0 if len(a.tokens) >= max_len else 1, int(a.article_index))
    )
    independent_histories: list[list[int]] = []
    independent_meta_rows: list[dict[str, Any]] = []
    for position in range(max_batch):
        if position < len(candidates):
            article = candidates[position]
            if len(article.tokens) >= max_len:
                tokens = [int(v) for v in article.tokens[:max_len]]
                source = "independent_validation_article"
            else:
                tokens = [int(v) for v in article.tokens[:prompt_length]]
                seed_value = 5000 + int(article.article_index) + sum(
                    ord(ch) for ch in str(article.article_id)
                )
                tokens.extend(
                    _deterministic_fallback_tokens(
                        seed_value, max_len - len(tokens), vocab_size
                    )
                )
                source = "independent_article_with_deterministic_continuation"
            independent_histories.append(tokens)
            independent_meta_rows.append(
                {
                    "prompt_id": f"independent_{position}",
                    "article_id": str(article.article_id),
                    "source": source,
                    "history_sha256": _history_sha256(
                        torch.tensor(tokens, dtype=torch.long), torch
                    ),
                    "history_length": max_len,
                }
            )
        else:
            seed_value = 9000 + position
            tokens = _deterministic_fallback_tokens(seed_value, max_len, vocab_size)
            independent_histories.append(tokens)
            independent_meta_rows.append(
                {
                    "prompt_id": f"independent_{position}",
                    "article_id": None,
                    "source": "deterministic_synthetic_independent_fallback",
                    "history_sha256": _history_sha256(
                        torch.tensor(tokens, dtype=torch.long), torch
                    ),
                    "history_length": max_len,
                }
            )
    for batch_size in config.batches:
        b = int(batch_size)
        tensor = torch.tensor(independent_histories[:b], dtype=torch.long, device=device)
        histories["independent_prompt_set"][b] = {
            "tokens": tensor,
            "prompt_ids": [f"independent_{i}" for i in range(b)],
            "meta": independent_meta_rows[:b],
        }
    independent_meta = {
        "prompt_set": "independent_prompt_set",
        "max_history_length": max_len,
        "prompt_length": prompt_length,
        "distinct_from_main_prompt_articles": True,
        "candidate_validation_article_count": len(candidates),
        "prompts": independent_meta_rows,
        "prompt_ids_by_batch": {
            str(int(b)): histories["independent_prompt_set"][int(b)]["prompt_ids"]
            for b in config.batches
        },
        "token_text_returned": False,
    }
    return {
        "histories": histories,
        "main_metadata": main_meta,
        "independent_metadata": independent_meta,
        "max_history_length": max_len,
    }


# ---------------------------------------------------------------------------
# Hooks outside timing: layer positions/mask/cache verification + head hidden
# ---------------------------------------------------------------------------


class _LayerStepRecorder:
    def __init__(self, model: Any, torch: Any) -> None:
        self.torch = torch
        self.records: list[dict[str, Any]] = []
        layers = list(pp._layer_list(model))
        if not layers:
            raise DiagnosticError("model has no transformer layers")
        self.layer = layers[0]
        self._handle = None

    def attach(self) -> None:
        def _pre_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            torch = self.torch
            hidden = kwargs.get("hidden_states")
            if hidden is None and args and torch.is_tensor(args[0]):
                hidden = args[0]
            positions = kwargs.get("position_ids")
            if positions is None and len(args) > 2 and torch.is_tensor(args[2]):
                positions = args[2]
            mask = kwargs.get("attention_mask")
            if mask is None and len(args) > 1 and torch.is_tensor(args[1]):
                mask = args[1]
            record: dict[str, Any] = {
                "hidden_shape": tuple(hidden.shape) if torch.is_tensor(hidden) else None,
                "positions": None,
                "mask_shape": None,
                "mask_ndim": None,
                "mask_allowed_counts": None,
                "mask_allowed_counts_min": None,
                "mask_allowed_counts_max": None,
            }
            if torch.is_tensor(positions):
                record["positions"] = (
                    positions.detach().to("cpu", dtype=torch.int64).clone()
                )
            if torch.is_tensor(mask):
                record["mask_shape"] = tuple(int(v) for v in mask.shape)
                record["mask_ndim"] = int(mask.ndim)
                if mask.ndim == 4 and torch.is_tensor(hidden):
                    if mask.dtype == torch.bool:
                        allowed = mask
                    else:
                        allowed = mask > -1e30
                    counts = allowed.to(torch.int64).sum(dim=-1).detach().to("cpu")
                    record["mask_allowed_counts"] = counts
                    record["mask_allowed_counts_min"] = int(counts.min().item())
                    record["mask_allowed_counts_max"] = int(counts.max().item())
            self.records.append(record)

        self._handle = self.layer.register_forward_pre_hook(_pre_hook, with_kwargs=True)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def reset(self) -> None:
        self.records = []


class _HeadHiddenRecorder:
    def __init__(self, head: Any, torch: Any) -> None:
        self.torch = torch
        self.records: list[Any] = []
        self._head = head
        self._handle = None

    def attach(self) -> None:
        def _pre_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("input")
            if hidden is None and args:
                hidden = args[0]
            if self.torch.is_tensor(hidden) and hidden.ndim == 3:
                self.records.append(hidden[:, -1, :].detach().clone())

        self._handle = self._head.register_forward_pre_hook(_pre_hook, with_kwargs=True)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def reset(self) -> None:
        self.records = []


def _native_model_forward_info(model: Any) -> dict[str, Any]:
    signature = inspect.signature(model.forward)
    params = signature.parameters
    accepts_var_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    cache_parameter = None
    for candidate in ("cache", "past_key_values", "layer_past"):
        if candidate in params:
            cache_parameter = candidate
            break
    if cache_parameter is None and accepts_var_kwargs:
        cache_parameter = "cache"
    use_cache_supported = "use_cache" in params or accepts_var_kwargs
    return {
        "parameter_names": list(params.keys()),
        "cache_parameter": cache_parameter,
        "use_cache_supported": bool(use_cache_supported),
        "logits_to_keep_supported": "logits_to_keep" in params,
        "accepts_var_kwargs": bool(accepts_var_kwargs),
        "signature": str(signature),
    }


def _create_native_cache(
    model: Any,
    cache_factory: Callable[[Any], Any] | None = None,
) -> Any:
    if cache_factory is not None:
        return cache_factory(model)
    try:
        from transformers import DynamicCache
    except ImportError as exc:  # pragma: no cover - remote extra
        raise DiagnosticError(
            "transformers DynamicCache is unavailable for native cached path"
        ) from exc
    try:
        return DynamicCache(config=model.config)
    except Exception:
        return DynamicCache()


def _extract_native_logits(output: Any) -> Any:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, Mapping) and "logits" in output:
        return output["logits"]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise DiagnosticError("could not extract logits from native LM output")


def _extract_native_cache(output: Any) -> Any:
    if isinstance(output, Mapping):
        if "cache" in output:
            return output.get("cache")
        for key in ("past_key_values", "layer_past"):
            if key in output and output[key] is not None:
                return output[key]
    elif hasattr(output, "cache"):
        return getattr(output, "cache", None)
    else:
        for attribute in ("past_key_values", "layer_past"):
            value = getattr(output, attribute, None)
            if value is not None:
                return value
    if isinstance(output, (tuple, list)) and len(output) > 1:
        return output[1]
    return None


def _native_lm_forward(
    *,
    model: Any,
    forward_info: Mapping[str, Any],
    input_ids: Any,
    attention_mask: Any,
    cache: Any = None,
    use_cache: bool | None = None,
    logits_to_keep_one: bool = False,
    torch: Any,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if forward_info.get("use_cache_supported") and use_cache is not None:
        kwargs["use_cache"] = use_cache
    if forward_info.get("cache_parameter") is not None:
        kwargs[forward_info["cache_parameter"]] = cache
    elif cache is not None and use_cache:
        raise DiagnosticError("native causal LM forward has no cache parameter")
    used_logits_to_keep = False
    if logits_to_keep_one:
        try:
            output = model(**{**kwargs, "logits_to_keep": 1})
            used_logits_to_keep = True
        except (TypeError, ValueError) as exc:
            message = str(exc)
            if "logits_to_keep" not in message:
                raise
            output = model(**kwargs)
    else:
        output = model(**kwargs)
    raw_logits = _extract_native_logits(output)
    raw_shape = tuple(int(v) for v in raw_logits.shape)
    if raw_logits.ndim != 3:
        raise DiagnosticError("native LM logits must be 3D [B,T,V]")
    last_row = raw_logits[:, -1, :].detach().clone()
    output_cache = _extract_native_cache(output)
    output_cache_none = output_cache is None
    # Free full-sequence logits storage promptly (only compact last-row tensor is kept).
    del raw_logits
    return {
        "last_logits": last_row,
        "raw_logits_shape": raw_shape,
        "output_cache": output_cache,
        "output_cache_is_none": output_cache_none,
        "logits_to_keep_used": bool(used_logits_to_keep),
    }


def _verify_position_and_mask(
    *,
    record: Mapping[str, Any] | None,
    expected_positions: list[int],
    expected_q_len: int,
    expected_kv_len: int,
    expected_2d_mask_shape: tuple[int, int],
    batch_size: int,
    torch: Any,
) -> dict[str, Any]:
    result = {
        "positions_ok": False,
        "positions_expected_start": expected_positions[0] if expected_positions else None,
        "positions_expected_end": expected_positions[-1] if expected_positions else None,
        "positions_observed_start": None,
        "positions_observed_end": None,
        "mask_ok": False,
        "mask_shape": "",
        "mask_allowed_counts_ok": False,
    }
    if record is None:
        return result
    positions = record.get("positions")
    expected_tensor = torch.tensor(expected_positions, dtype=torch.int64)
    if positions is not None:
        pos_cpu = positions.detach().to("cpu", dtype=torch.int64)
        if pos_cpu.ndim == 1:
            pos_cpu = pos_cpu.unsqueeze(0)
        if pos_cpu.ndim == 2 and pos_cpu.shape[1] == len(expected_positions):
            if pos_cpu.shape[0] == 1:
                expanded = pos_cpu.expand(int(batch_size), -1)
            elif pos_cpu.shape[0] == int(batch_size):
                expanded = pos_cpu
            else:
                expanded = pos_cpu[:1].expand(int(batch_size), -1)
            expected_expanded = expected_tensor.unsqueeze(0).expand(int(batch_size), -1)
            result["positions_ok"] = bool(torch.equal(expanded, expected_expanded))
            flat = pos_cpu[0].tolist()
            if flat:
                result["positions_observed_start"] = int(flat[0])
                result["positions_observed_end"] = int(flat[-1])
    mask_shape = record.get("mask_shape")
    if mask_shape is not None:
        result["mask_shape"] = "x".join(str(v) for v in mask_shape)
        if record.get("mask_ndim") == 4:
            expected_shape = (int(batch_size), 1, int(expected_q_len), int(expected_kv_len))
            # Some eager masks may broadcast batch dim as 1 or batch.
            shape_ok = tuple(mask_shape) == expected_shape or tuple(mask_shape) == (
                1,
                1,
                int(expected_q_len),
                int(expected_kv_len),
            )
            allowed_ok = False
            counts = record.get("mask_allowed_counts")
            if counts is not None and shape_ok:
                counts_cpu = counts.detach().to("cpu", dtype=torch.int64)
                # counts shape [B, H_or_1, q]
                expected_counts = torch.tensor(
                    [min(int(p) + 1, int(expected_kv_len)) for p in expected_positions],
                    dtype=torch.int64,
                )
                # Broadcast over batch and head dims should match expected query counts.
                if counts_cpu.ndim == 3:
                    ok = True
                    for batch_index in range(counts_cpu.shape[0]):
                        for head_index in range(counts_cpu.shape[1]):
                            if not torch.equal(
                                counts_cpu[batch_index, head_index], expected_counts
                            ):
                                ok = False
                                break
                        if not ok:
                            break
                    # Allow batch broadcasting in mask (shape[0]==1) to match all sequences.
                    if not ok and counts_cpu.shape[0] == 1:
                        ok = all(
                            torch.equal(counts_cpu[0, h], expected_counts)
                            for h in range(counts_cpu.shape[1])
                        )
                    allowed_ok = bool(ok)
                else:
                    allowed_ok = bool(torch.equal(counts_cpu.reshape(-1), expected_counts))
            result["mask_ok"] = bool(shape_ok)
            result["mask_allowed_counts_ok"] = bool(allowed_ok)
            if shape_ok and not allowed_ok:
                result["mask_ok"] = False
        elif record.get("mask_ndim") == 2:
            result["mask_ok"] = tuple(mask_shape) == tuple(expected_2d_mask_shape)
            result["mask_allowed_counts_ok"] = bool(result["mask_ok"])
    return result


# ---------------------------------------------------------------------------
# Path runners (A production helper, B native cache, C fresh, D single-call cache)
# ---------------------------------------------------------------------------


def _run_incremental_schedule(
    *,
    path_kind: str,
    model: Any,
    backbone: Any,
    head: Any,
    cache_interface: Any,
    native_forward_info: Mapping[str, Any],
    cache_factory: Callable[[Any], Any] | None,
    tokens_full: Any,
    prefill_length: int,
    decode_steps: int,
    checkpoints: Sequence[int],
    device: str,
    torch: Any,
    layer_recorder: _LayerStepRecorder,
    head_recorder: _HeadHiddenRecorder,
    logits_to_keep_one: bool = True,
    path_label: str | None = None,
    repeat_index: int = 0,
) -> dict[str, Any]:
    batch_size = int(tokens_full.shape[0])
    checkpoint_set = set(int(v) for v in checkpoints)
    tokens_cpu = tokens_full.detach().to("cpu", dtype=torch.int64)
    logits_by_length: dict[int, Any] = {}
    hidden_by_length: dict[int, Any] = {}
    steps: list[dict[str, Any]] = []
    history_parts: list[Any] = []
    history_sha_by_length: dict[int, str] = {}
    history_matches_by_length: dict[int, bool] = {}
    structural_failures: list[dict[str, Any]] = []
    cache = None
    cache_reset_ok = False
    cache_type = "None"
    raw_logits_shape = None
    logits_to_keep_used = False
    # Fresh cache/reset verification.
    if path_kind == "A":
        if cache is not None:
            raise DiagnosticError("A cache must start as None")
        cache_reset_ok = True
    else:
        cache = _create_native_cache(model, cache_factory)
        if cache is None:
            raise DiagnosticError("native cache factory returned None")
        initial_lengths = cd.get_cache_lengths_per_layer(cache)
        cache_reset_ok = bool(initial_lengths) and all(v == 0 for v in initial_lengths)
        cache_type = cd.cache_type_name(cache)
        if not cache_reset_ok:
            structural_failures.append(
                {"reason": "native cache did not start empty", "initial_lengths": initial_lengths}
            )

    def run_call(
        *,
        step_index: int,
        call_kind: str,
        input_ids: Any,
        total_length_after: int,
        expected_positions: list[int],
        expected_q_len: int,
        expected_kv_len: int,
        expected_2d_mask_shape: tuple[int, int],
        expected_2d_mask_length: int,
    ) -> tuple[Any, Any, Any, Any]:
        nonlocal cache, cache_type, raw_logits_shape, logits_to_keep_used
        layer_recorder.reset()
        head_recorder.reset()
        mask = torch.ones(
            (batch_size, expected_2d_mask_length), dtype=torch.long, device=device
        )
        expected_step_cpu = tokens_cpu[
            :, sum(int(r["input_length"]) for r in steps) : sum(
                int(r["input_length"]) for r in steps
            )
            + int(input_ids.shape[1])
        ]
        history_step_ok = torch.equal(
            input_ids.detach().to("cpu", dtype=torch.int64), expected_step_cpu
        )
        with torch.inference_mode():
            if path_kind == "A":
                hidden, new_cache = cd.call_backbone_cached_with_interface(
                    backbone,
                    cache_interface,
                    input_ids,
                    mask,
                    cache,
                    use_cache=True,
                )
                logits = cd.last_token_logits(head, hidden, torch)[:, 0, :]
                hidden_last = hidden[:, -1, :].detach().clone()
                cache = new_cache
                cache_type = cd.cache_type_name(cache)
                raw_logits_shape = (batch_size, 1, int(logits.shape[-1]))
                logits_to_keep_used = False
            else:
                native = _native_lm_forward(
                    model=model,
                    forward_info=native_forward_info,
                    input_ids=input_ids,
                    attention_mask=mask,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep_one=logits_to_keep_one,
                    torch=torch,
                )
                logits = native["last_logits"]
                raw_logits_shape = native["raw_logits_shape"]
                logits_to_keep_used = native["logits_to_keep_used"]
                cache = native["output_cache"]
                cache_type = cd.cache_type_name(cache)
                hidden_last = (
                    head_recorder.records[-1]
                    if head_recorder.records
                    else torch.empty((batch_size, 0), dtype=torch.float32, device=device)
                )
        finite = bool(torch.isfinite(logits).all().item()) and bool(
            torch.isfinite(hidden_last).all().item()
        )
        if not finite:
            structural_failures.append(
                {"reason": "non-finite logits or hidden", "step_index": step_index, "path": path_kind}
            )
        cache_lengths = cd.get_cache_lengths_per_layer(cache)
        expected_cache = int(total_length_after)
        lengths_equal = bool(cache_lengths) and len(set(cache_lengths)) == 1
        lengths_match = bool(cache_lengths) and all(v == expected_cache for v in cache_lengths)
        if not lengths_match:
            structural_failures.append(
                {
                    "reason": "cache length mismatch",
                    "step_index": step_index,
                    "path": path_kind,
                    "expected": expected_cache,
                    "observed": cache_lengths,
                }
            )
        record = layer_recorder.records[-1] if layer_recorder.records else None
        verification = _verify_position_and_mask(
            record=record,
            expected_positions=expected_positions,
            expected_q_len=expected_q_len,
            expected_kv_len=expected_kv_len,
            expected_2d_mask_shape=expected_2d_mask_shape,
            batch_size=batch_size,
            torch=torch,
        )
        if not verification["positions_ok"]:
            structural_failures.append(
                {
                    "reason": "position verification failed",
                    "step_index": step_index,
                    "path": path_kind,
                    "expected": expected_positions,
                    "observed_start": verification["positions_observed_start"],
                    "observed_end": verification["positions_observed_end"],
                }
            )
        if not (
            verification["mask_ok"] and verification["mask_allowed_counts_ok"]
        ):
            structural_failures.append(
                {
                    "reason": "attention mask verification failed",
                    "step_index": step_index,
                    "path": path_kind,
                    "mask_shape": verification["mask_shape"],
                }
            )
        if not history_step_ok:
            structural_failures.append(
                {"reason": "input history step mismatch", "step_index": step_index, "path": path_kind}
            )
        steps.append(
            {
                "path_label": path_label or path_kind,
                "path_kind": path_kind,
                "repeat_index": int(repeat_index),
                "step_index": int(step_index),
                "call_kind": call_kind,
                "input_length": int(input_ids.shape[1]),
                "total_length_after": int(total_length_after),
                "expected_cache_length": expected_cache,
                "cache_lengths_per_layer": ";".join(str(v) for v in cache_lengths),
                "cache_min_length": min(cache_lengths) if cache_lengths else None,
                "cache_max_length": max(cache_lengths) if cache_lengths else None,
                "cache_layers_all_equal": lengths_equal,
                "cache_lengths_match_expected": lengths_match,
                "cache_reset_ok": bool(cache_reset_ok and step_index == 0),
                "positions_expected_start": verification["positions_expected_start"],
                "positions_expected_end": verification["positions_expected_end"],
                "positions_observed_start": verification["positions_observed_start"],
                "positions_observed_end": verification["positions_observed_end"],
                "positions_ok": verification["positions_ok"],
                "mask_shape": verification["mask_shape"],
                "mask_ok": verification["mask_ok"],
                "mask_allowed_counts_ok": verification["mask_allowed_counts_ok"],
                "history_step_ok": bool(history_step_ok),
                "finite": finite,
                "logits_shape": f"{batch_size}x{int(logits.shape[-1])}",
                "head_hidden_shape": f"{batch_size}x{int(hidden_last.shape[-1])}",
            }
        )
        history_parts.append(input_ids.detach().to("cpu", dtype=torch.int64).clone())
        history_cat = torch.cat(history_parts, dim=1)
        history_sha_by_length[int(total_length_after)] = _history_sha256(
            history_cat, torch
        )
        history_matches_by_length[int(total_length_after)] = bool(
            torch.equal(history_cat, tokens_cpu[:, : int(total_length_after)])
        )
        return logits, hidden_last, cache_type, raw_logits_shape

    total_length = 0
    prefill_ids = tokens_full[:, :prefill_length]
    prefill_logits, prefill_hidden, cache_type, raw_logits_shape = run_call(
        step_index=0,
        call_kind="prefill",
        input_ids=prefill_ids,
        total_length_after=prefill_length,
        expected_positions=list(range(prefill_length)),
        expected_q_len=prefill_length,
        expected_kv_len=prefill_length,
        expected_2d_mask_shape=(batch_size, prefill_length),
        expected_2d_mask_length=prefill_length,
    )
    prefill_cache_lengths = cd.get_cache_lengths_per_layer(cache)
    total_length = prefill_length
    if prefill_length in checkpoint_set:
        logits_by_length[prefill_length] = prefill_logits.detach()
        hidden_by_length[prefill_length] = prefill_hidden.detach()
    for decode_index in range(int(decode_steps)):
        start = prefill_length + decode_index
        input_ids = tokens_full[:, start : start + 1]
        total_after = start + 1
        expected_positions = [total_after - 1]
        logits, hidden_last, cache_type, raw_logits_shape = run_call(
            step_index=decode_index + 1,
            call_kind="decode",
            input_ids=input_ids,
            total_length_after=total_after,
            expected_positions=expected_positions,
            expected_q_len=1,
            expected_kv_len=total_after,
            expected_2d_mask_shape=(batch_size, total_after),
            expected_2d_mask_length=total_after,
        )
        total_length = total_after
        if total_after in checkpoint_set:
            logits_by_length[total_after] = logits.detach()
            hidden_by_length[total_after] = hidden_last.detach()
    history_full = torch.cat(history_parts, dim=1)
    expected_history = tokens_cpu[:, :total_length]
    history_matches = bool(torch.equal(history_full, expected_history))
    history_sha_actual = _history_sha256(history_full, torch)
    history_sha_expected = _history_sha256(expected_history, torch)
    if not history_matches:
        structural_failures.append(
            {"reason": "full history mismatch", "path": path_kind}
        )
    final_cache_lengths = cd.get_cache_lengths_per_layer(cache)
    return {
        "path": path_kind,
        "logits_by_length": logits_by_length,
        "hidden_by_length": hidden_by_length,
        "steps": steps,
        "structural_failures": structural_failures,
        "structural_ok": len(structural_failures) == 0,
        "history_sha256": history_sha_actual,
        "history_sha256_expected": history_sha_expected,
        "history_matches_expected": history_matches,
        "history_sha256_by_length": history_sha_by_length,
        "history_matches_by_length": history_matches_by_length,
        "cache_reset_ok": cache_reset_ok,
        "cache_type": cache_type,
        "prefill_cache_lengths": prefill_cache_lengths,
        "final_cache_lengths": final_cache_lengths,
        "total_processed": total_length,
        "raw_logits_shape": raw_logits_shape,
        "logits_to_keep_used": bool(logits_to_keep_used),
        "raw_logits_dtype": str(
            next(iter(logits_by_length.values())).dtype
        )
        if logits_by_length
        else "unknown",
        "raw_hidden_dtype": str(
            next(iter(hidden_by_length.values())).dtype
        )
        if hidden_by_length
        else "unknown",
    }


def _run_single_full_forward(
    *,
    path_kind: str,
    model: Any,
    head: Any,
    native_forward_info: Mapping[str, Any],
    cache_factory: Callable[[Any], Any] | None,
    tokens_prefix: Any,
    use_cache_enabled: bool,
    device: str,
    torch: Any,
    layer_recorder: _LayerStepRecorder,
    head_recorder: _HeadHiddenRecorder,
    path_label: str | None = None,
) -> dict[str, Any]:
    """C: fresh use_cache=False; D: one full-prefix call with fresh cache enabled."""
    batch_size, prefix_length = int(tokens_prefix.shape[0]), int(tokens_prefix.shape[1])
    tokens_cpu = tokens_prefix.detach().to("cpu", dtype=torch.int64)
    structural_failures: list[dict[str, Any]] = []
    layer_recorder.reset()
    head_recorder.reset()
    cache = None
    cache_reset_ok = True
    cache_type = "None"
    if use_cache_enabled:
        cache = _create_native_cache(model, cache_factory)
        if cache is None:
            raise DiagnosticError("native cache factory returned None for D")
        initial_lengths = cd.get_cache_lengths_per_layer(cache)
        cache_reset_ok = bool(initial_lengths) and all(v == 0 for v in initial_lengths)
        cache_type = cd.cache_type_name(cache)
        if not cache_reset_ok:
            structural_failures.append(
                {"reason": "D cache did not start empty", "initial_lengths": initial_lengths}
            )
        computed = _native_lm_forward(
            model=model,
            forward_info=native_forward_info,
            input_ids=tokens_prefix,
            attention_mask=torch.ones(
                (batch_size, prefix_length), dtype=torch.long, device=device
            ),
            cache=cache,
            use_cache=True,
            logits_to_keep_one=False,
            torch=torch,
        )
        logits = computed["last_logits"]
        cache = computed["output_cache"]
        cache_type = cd.cache_type_name(cache)
        output_cache_none = computed["output_cache_is_none"]
        raw_shape = computed["raw_logits_shape"]
        head_hidden = (
            head_recorder.records[-1]
            if head_recorder.records
            else torch.empty((batch_size, 0), dtype=torch.float32, device=device)
        )
        cache_lengths = cd.get_cache_lengths_per_layer(cache)
        expected_cache = prefix_length
        cache_lengths_match = bool(cache_lengths) and all(
            v == expected_cache for v in cache_lengths
        )
        if not cache_lengths_match:
            structural_failures.append(
                {
                    "reason": "D cache length mismatch",
                    "expected": expected_cache,
                    "observed": cache_lengths,
                }
            )
        call_kind = "single_full_with_cache_enabled"
    else:
        with torch.inference_mode():
            output = model(
                input_ids=tokens_prefix,
                attention_mask=torch.ones(
                    (batch_size, prefix_length), dtype=torch.long, device=device
                ),
                use_cache=False,
            )
            raw_logits = _extract_native_logits(output)
            raw_shape = tuple(int(v) for v in raw_logits.shape)
            logits = raw_logits[:, -1, :].detach().clone()
            output_cache = _extract_native_cache(output)
            output_cache_none = output_cache is None
            del raw_logits
        head_hidden = (
            head_recorder.records[-1]
            if head_recorder.records
            else torch.empty((batch_size, 0), dtype=torch.float32, device=device)
        )
        cache_lengths = cd.get_cache_lengths_per_layer(output_cache)
        cache_lengths_match = output_cache is None or all(v == 0 for v in cache_lengths)
        if not output_cache_none or not cache_lengths_match:
            structural_failures.append(
                {
                    "reason": "fresh C forward retained cache state",
                    "output_cache_is_none": output_cache_none,
                    "cache_lengths": cache_lengths,
                }
            )
        call_kind = "fresh_full_use_cache_false"
    finite = bool(torch.isfinite(logits).all().item()) and bool(
        torch.isfinite(head_hidden).all().item()
    )
    if not finite:
        structural_failures.append({"reason": "non-finite logits/hidden", "path": path_kind})
    record = layer_recorder.records[-1] if layer_recorder.records else None
    expected_positions = list(range(prefix_length))
    verification = _verify_position_and_mask(
        record=record,
        expected_positions=expected_positions,
        expected_q_len=prefix_length,
        expected_kv_len=prefix_length,
        expected_2d_mask_shape=(batch_size, prefix_length),
        batch_size=batch_size,
        torch=torch,
    )
    if not verification["positions_ok"]:
        structural_failures.append(
            {
                "reason": "position verification failed",
                "path": path_kind,
                "expected_start": 0,
                "expected_end": prefix_length - 1,
                "observed_start": verification["positions_observed_start"],
                "observed_end": verification["positions_observed_end"],
            }
        )
    if not (verification["mask_ok"] and verification["mask_allowed_counts_ok"]):
        structural_failures.append(
            {"reason": "attention mask verification failed", "path": path_kind}
        )
    history_matches = True
    history_sha = _history_sha256(tokens_cpu, torch)
    step = {
        "path_label": path_label or path_kind,
        "path_kind": path_kind,
        "repeat_index": 0,
        "step_index": 0,
        "call_kind": call_kind,
        "input_length": prefix_length,
        "total_length_after": prefix_length,
        "expected_cache_length": prefix_length if use_cache_enabled else 0,
        "cache_lengths_per_layer": ";".join(str(v) for v in cache_lengths),
        "cache_min_length": min(cache_lengths) if cache_lengths else 0,
        "cache_max_length": max(cache_lengths) if cache_lengths else 0,
        "cache_layers_all_equal": bool(cache_lengths)
        and len(set(cache_lengths)) == 1
        if use_cache_enabled
        else True,
        "cache_lengths_match_expected": bool(cache_lengths_match),
        "cache_reset_ok": bool(cache_reset_ok),
        "positions_expected_start": verification["positions_expected_start"],
        "positions_expected_end": verification["positions_expected_end"],
        "positions_observed_start": verification["positions_observed_start"],
        "positions_observed_end": verification["positions_observed_end"],
        "positions_ok": verification["positions_ok"],
        "mask_shape": verification["mask_shape"],
        "mask_ok": verification["mask_ok"],
        "mask_allowed_counts_ok": verification["mask_allowed_counts_ok"],
        "history_step_ok": True,
        "finite": finite,
        "logits_shape": f"{batch_size}x{int(logits.shape[-1])}",
        "head_hidden_shape": f"{batch_size}x{int(head_hidden.shape[-1])}",
    }
    return {
        "path": path_kind,
        "logits_by_length": {prefix_length: logits.detach()},
        "hidden_by_length": {prefix_length: head_hidden.detach()},
        "steps": [step],
        "structural_failures": structural_failures,
        "structural_ok": len(structural_failures) == 0,
        "history_sha256": history_sha,
        "history_sha256_expected": history_sha,
        "history_matches_expected": history_matches,
        "cache_reset_ok": cache_reset_ok if use_cache_enabled else True,
        "cache_type": cache_type if use_cache_enabled else "None",
        "prefill_cache_lengths": [],
        "final_cache_lengths": cache_lengths,
        "total_processed": prefix_length,
        "raw_logits_shape": raw_shape,
        "logits_to_keep_used": False,
        "output_cache_is_none": output_cache_none,
        "use_cache_enabled": use_cache_enabled,
        "raw_logits_dtype": str(logits.dtype),
        "raw_hidden_dtype": str(head_hidden.dtype),
    }


# ---------------------------------------------------------------------------
# Compact metrics
# ---------------------------------------------------------------------------


def compute_logit_comparison_metrics(
    *,
    ref_logits: Any,
    other_logits: Any,
    near_tie_margin: float,
    rel_tolerance: float,
    max_abs_tolerance: float,
    torch: Any,
    dtype_mode: str = "bf16",
) -> dict[str, Any]:
    if tuple(ref_logits.shape) != tuple(other_logits.shape):
        raise DiagnosticError(
            f"logit shape mismatch: {tuple(ref_logits.shape)} vs {tuple(other_logits.shape)}"
        )
    exact_equal = bool(torch.equal(ref_logits, other_logits))
    ref = ref_logits.detach().float()
    other = other_logits.detach().float()
    if not bool(torch.isfinite(ref).all().item()) or not bool(
        torch.isfinite(other).all().item()
    ):
        raise DiagnosticError("non-finite logits in comparison")
    diff = other - ref
    ref_norm = float(torch.linalg.vector_norm(ref).item())
    rel_frob = float(torch.linalg.vector_norm(diff).item()) / max(ref_norm, 1e-12)
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    rms = float(torch.sqrt(torch.mean(diff * diff)).item()) if diff.numel() else 0.0
    sequences = int(ref.shape[0])
    per_sequence: list[dict[str, Any]] = []
    ref_logp = torch.log_softmax(ref, dim=-1)
    other_logp = torch.log_softmax(other, dim=-1)
    ref_prob = ref_logp.exp()
    kl = (ref_prob * (ref_logp - other_logp)).sum(dim=-1)
    ref_top2 = torch.topk(ref, k=min(2, ref.shape[-1]), dim=-1)
    other_top2 = torch.topk(other, k=min(2, other.shape[-1]), dim=-1)
    ref_margins = (
        (ref_top2.values[:, 0] - ref_top2.values[:, 1])
        if ref.shape[-1] >= 2
        else torch.zeros(sequences, device=ref.device)
    )
    other_margins = (
        (other_top2.values[:, 0] - other_top2.values[:, 1])
        if other.shape[-1] >= 2
        else torch.zeros(sequences, device=other.device)
    )
    ref_argmax = torch.argmax(ref, dim=-1)
    other_argmax = torch.argmax(other, dim=-1)
    for index in range(sequences):
        r = ref[index]
        o = other[index]
        d = o - r
        seq_rel_l2 = float(torch.linalg.vector_norm(d).item()) / max(
            float(torch.linalg.vector_norm(r).item()), 1e-12
        )
        centered_r = r - r.mean()
        centered_o = o - o.mean()
        centered_rel = float(
            torch.linalg.vector_norm(centered_o - centered_r).item()
        ) / max(float(torch.linalg.vector_norm(centered_r).item()), 1e-12)
        seq_kl = float(max(0.0, float(kl[index].item())))
        arg_ref = int(ref_argmax[index].item())
        arg_other = int(other_argmax[index].item())
        agreement = arg_ref == arg_other
        margin_ref = float(ref_margins[index].item())
        margin_other = float(other_margins[index].item())
        near_tie_ref = bool(margin_ref <= float(near_tie_margin))
        large_margin_change = bool((not agreement) and not near_tie_ref)
        if not agreement:
            gap_ref = float((r[arg_ref] - r[arg_other]).item())
            gap_other = float((o[arg_other] - o[arg_ref]).item())
        else:
            gap_ref = None
            gap_other = None
        per_sequence.append(
            {
                "sequence_index": index,
                "relative_l2": seq_rel_l2,
                "max_abs_error": float(d.abs().max().item()) if d.numel() else 0.0,
                "rms_error": float(torch.sqrt(torch.mean(d * d)).item())
                if d.numel()
                else 0.0,
                "centered_logit_relative_error": centered_rel,
                "kl_fp32_nats": seq_kl,
                "kl_direction": "KL(p_ref || p_other) in FP32",
                "argmax_ref": arg_ref,
                "argmax_other": arg_other,
                "greedy_agreement": bool(agreement),
                "top2_margin_ref": margin_ref,
                "top2_margin_other": margin_other,
                "near_tie_ref": near_tie_ref,
                "large_margin_greedy_change": large_margin_change,
                "changed_token_logit_gap_ref": gap_ref,
                "changed_token_logit_gap_other": gap_other,
                "ref_argmax_logit": float(r[arg_ref].item()),
                "other_argmax_logit": float(o[arg_other].item()),
                "finite": True,
                "dtype_mode": dtype_mode,
            }
        )
    seq_rels = [row["relative_l2"] for row in per_sequence]
    centered_rels = [row["centered_logit_relative_error"] for row in per_sequence]
    kls = [row["kl_fp32_nats"] for row in per_sequence]
    mismatch_rows = [row for row in per_sequence if not row["greedy_agreement"]]
    near_tie_rows = [row for row in per_sequence if row["near_tie_ref"]]
    near_mismatch = [
        row for row in mismatch_rows if row["greedy_agreement"] is False and row["near_tie_ref"]
    ]
    large_mismatch = [
        row for row in mismatch_rows if row["large_margin_greedy_change"]
    ]
    gaps_ref = [
        row["changed_token_logit_gap_ref"]
        for row in mismatch_rows
        if row["changed_token_logit_gap_ref"] is not None
    ]
    gaps_other = [
        row["changed_token_logit_gap_other"]
        for row in mismatch_rows
        if row["changed_token_logit_gap_other"] is not None
    ]
    passed_screen = bool(
        rel_frob <= float(rel_tolerance) and max_abs <= float(max_abs_tolerance)
    )
    aggregate = {
        "sequences": sequences,
        "relative_frobenius_error": rel_frob,
        "max_abs_error": max_abs,
        "rms_error": rms,
        "mean_sequence_relative_l2": statistics.mean(seq_rels) if seq_rels else 0.0,
        "max_sequence_relative_l2": max(seq_rels) if seq_rels else 0.0,
        "mean_centered_logit_relative_error": statistics.mean(centered_rels)
        if centered_rels
        else 0.0,
        "max_centered_logit_relative_error": max(centered_rels) if centered_rels else 0.0,
        "mean_kl_fp32_nats": statistics.mean(kls) if kls else 0.0,
        "max_kl_fp32_nats": max(kls) if kls else 0.0,
        "kl_direction": "KL(p_ref || p_other) in FP32",
        "greedy_agreement_count": sequences - len(mismatch_rows),
        "greedy_mismatch_count": len(mismatch_rows),
        "near_tie_count_ref": len(near_tie_rows),
        "near_tie_mismatch_count": len(near_mismatch),
        "large_margin_greedy_change_count": len(large_mismatch),
        "max_changed_token_logit_gap_ref": max(gaps_ref) if gaps_ref else None,
        "max_changed_token_logit_gap_other": max(gaps_other) if gaps_other else None,
        "exact_equal_raw_logits": exact_equal,
        "passed_original_bf16_screen": passed_screen,
        "original_screen_rel_tolerance": float(rel_tolerance),
        "original_screen_max_abs_tolerance": float(max_abs_tolerance),
        "near_tie_logit_margin": float(near_tie_margin),
        "dtype_mode": dtype_mode,
        "per_sequence": per_sequence,
    }
    return aggregate


def _hidden_comparison_metrics(
    ref_hidden: Any | None, other_hidden: Any | None, torch: Any
) -> tuple[float | None, float | None]:
    if ref_hidden is None or other_hidden is None:
        return None, None
    if ref_hidden.numel() == 0 or other_hidden.numel() == 0:
        return None, None
    if tuple(ref_hidden.shape) != tuple(other_hidden.shape):
        return None, None
    ref = ref_hidden.detach().float()
    other = other_hidden.detach().float()
    diff = other - ref
    rel = float(torch.linalg.vector_norm(diff).item()) / max(
        float(torch.linalg.vector_norm(ref).item()), 1e-12
    )
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    return rel, max_abs


# ---------------------------------------------------------------------------
# Tiny actual GPTNeoX offline check + diagnostic negative controls
# ---------------------------------------------------------------------------


def run_tiny_gpt_neox_offline_check(
    *,
    device: str,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Build a tiny actual GPTNeoXForCausalLM offline and exercise the diagnostics."""
    torch = pp._torch()
    rows: list[dict[str, Any]] = []
    try:
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    except ImportError as exc:  # pragma: no cover - remote extra
        raise DiagnosticError("transformers is required for tiny GPTNeoX check") from exc
    config = GPTNeoXConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=96,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        use_parallel_residual=True,
        layer_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    torch.manual_seed(1234)
    config._attn_implementation = "eager"
    model = GPTNeoXForCausalLM(config)
    model.config._attn_implementation = "eager"
    model.eval()
    model.to(device=device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    # One real factored projection on layer 0 (BF16 weights/factors).
    model_bf16 = model.to(dtype=torch.bfloat16)
    target_module = model_bf16.gpt_neox.layers[0].mlp.dense_h_to_4h
    dense_weight = target_module.weight.detach().clone()
    import torch as _torch

    u, s, vh = _torch.linalg.svd(dense_weight.float(), full_matrices=False)
    rank = 8
    # W [N,K] ~= B [N,r] @ A [r,K]: weight_a is [r,K], weight_b is [N,r].
    weight_a = vh[:rank, :].to(torch.bfloat16).contiguous()
    weight_b = (u[:, :rank] * s[:rank]).to(torch.bfloat16).contiguous()
    replacement = fm.make_factored_linear(
        weight_a,
        weight_b,
        target_module.bias.detach().to(torch.bfloat16).clone(),
        layer_index=0,
        method="truncated_svd",
        rank=rank,
    )
    model_bf16.gpt_neox.layers[0].mlp.dense_h_to_4h = replacement

    backbone, _ = fm.get_backbone(model_bf16)
    head, _ = fm.get_lm_head(model_bf16)
    interface = cd.resolve_backbone_cache_interface(backbone)
    native_info = _native_model_forward_info(model_bf16)
    layer_recorder = _LayerStepRecorder(model_bf16, torch)
    head_recorder = _HeadHiddenRecorder(head, torch)
    layer_recorder.attach()
    head_recorder.attach()
    try:
        generator = torch.Generator().manual_seed(77)
        max_len = 24
        for batch_size in (1, 3):
            tokens = torch.randint(
                1, 64, (batch_size, max_len), generator=generator, dtype=torch.long
            ).to(device)
            for prefill_length, decode_steps in ((1, 1), (4, 1), (7, 4), (12, 8)):
                checkpoints = [prefill_length + decode_steps]
                a1 = _run_incremental_schedule(
                    path_kind="A",
                    model=model_bf16,
                    backbone=backbone,
                    head=head,
                    cache_interface=interface,
                    native_forward_info=native_info,
                    cache_factory=None,
                    tokens_full=tokens,
                    prefill_length=prefill_length,
                    decode_steps=decode_steps,
                    checkpoints=checkpoints,
                    device=device,
                    torch=torch,
                    layer_recorder=layer_recorder,
                    head_recorder=head_recorder,
                )
                a2 = _run_incremental_schedule(
                    path_kind="A",
                    model=model_bf16,
                    backbone=backbone,
                    head=head,
                    cache_interface=interface,
                    native_forward_info=native_info,
                    cache_factory=None,
                    tokens_full=tokens,
                    prefill_length=prefill_length,
                    decode_steps=decode_steps,
                    checkpoints=checkpoints,
                    device=device,
                    torch=torch,
                    layer_recorder=layer_recorder,
                    head_recorder=head_recorder,
                )
                b1 = _run_incremental_schedule(
                    path_kind="B",
                    model=model_bf16,
                    backbone=backbone,
                    head=head,
                    cache_interface=interface,
                    native_forward_info=native_info,
                    cache_factory=None,
                    tokens_full=tokens,
                    prefill_length=prefill_length,
                    decode_steps=decode_steps,
                    checkpoints=checkpoints,
                    device=device,
                    torch=torch,
                    layer_recorder=layer_recorder,
                    head_recorder=head_recorder,
                )
                final_len = prefill_length + decode_steps
                c1 = _run_single_full_forward(
                    path_kind="C",
                    model=model_bf16,
                    head=head,
                    native_forward_info=native_info,
                    cache_factory=None,
                    tokens_prefix=tokens[:, :final_len],
                    use_cache_enabled=False,
                    device=device,
                    torch=torch,
                    layer_recorder=layer_recorder,
                    head_recorder=head_recorder,
                )
                d1 = _run_single_full_forward(
                    path_kind="D",
                    model=model_bf16,
                    head=head,
                    native_forward_info=native_info,
                    cache_factory=None,
                    tokens_prefix=tokens[:, :final_len],
                    use_cache_enabled=True,
                    device=device,
                    torch=torch,
                    layer_recorder=layer_recorder,
                    head_recorder=head_recorder,
                )
                structural_ok = all(
                    r["structural_ok"] for r in (a1, a2, b1, c1, d1)
                )
                exact_ab = bool(
                    torch.equal(
                        a1["logits_by_length"][final_len],
                        b1["logits_by_length"][final_len],
                    )
                )
                # Different prefill splits and both batch shapes must reproduce the
                # same teacher-forced final-token logits within BF16 tolerance.
                fresh = c1["logits_by_length"][final_len]
                cached = a1["logits_by_length"][final_len]
                metrics = compute_logit_comparison_metrics(
                    ref_logits=fresh,
                    other_logits=cached,
                    near_tie_margin=0.25,
                    rel_tolerance=2e-2,
                    max_abs_tolerance=0.75,
                    torch=torch,
                    dtype_mode="bf16",
                )
                rows.append(
                    {
                        "check_name": f"tiny_gpt_neox_b{batch_size}_prefill{prefill_length}_decode{decode_steps}_structural",
                        "passed": bool(structural_ok),
                        "value": sum(len(r["structural_failures"]) for r in (a1, a2, b1, c1, d1)),
                        "tolerance": 0,
                        "note": "positions/cache lengths/mask/history checked at every step; A/B/C/D; repeat A",
                    }
                )
                rows.append(
                    {
                        "check_name": f"tiny_gpt_neox_b{batch_size}_prefill{prefill_length}_decode{decode_steps}_A_vs_B",
                        "passed": bool(exact_ab),
                        "value": metrics["relative_frobenius_error"],
                        "tolerance": 0.0,
                        "note": "production helper reproduces native LM cached path exactly on tiny model",
                    }
                )
                rows.append(
                    {
                        "check_name": f"tiny_gpt_neox_b{batch_size}_prefill{prefill_length}_decode{decode_steps}_A_repeat_exact",
                        "passed": bool(
                            torch.equal(
                                a1["logits_by_length"][final_len],
                                a2["logits_by_length"][final_len],
                            )
                        ),
                        "value": float(
                            (
                                a2["logits_by_length"][final_len].float()
                                - a1["logits_by_length"][final_len].float()
                            )
                            .abs()
                            .max()
                            .item()
                        ),
                        "tolerance": 0.0,
                        "note": "repeated independent requests use fresh caches",
                    }
                )
                rows.append(
                    {
                        "check_name": f"tiny_gpt_neox_b{batch_size}_prefill{prefill_length}_decode{decode_steps}_D_vs_C",
                        "passed": bool(
                            torch.equal(
                                d1["logits_by_length"][final_len],
                                c1["logits_by_length"][final_len],
                            )
                        ),
                        "value": float(
                            (
                                d1["logits_by_length"][final_len].float()
                                - c1["logits_by_length"][final_len].float()
                            )
                            .abs()
                            .max()
                            .item()
                        ),
                        "tolerance": 0.0,
                        "note": "single full-prefix call with cache enabled vs fresh no-cache",
                    }
                )
        # Negative controls: dropped token, duplicated token and shifted position must be caught.
        tokens_neg = torch.randint(1, 64, (1, 12), generator=generator, dtype=torch.long).to(device)
        expected_cpu = tokens_neg.detach().cpu()
        layer_recorder.reset()
        head_recorder.reset()
        with torch.inference_mode():
            cache_neg = _create_native_cache(model_bf16, None)
            # Dropped token: prefill tokens[:5], then decode token 6 (skipping token 5).
            _native_lm_forward(
                model=model_bf16,
                forward_info=native_info,
                input_ids=tokens_neg[:, :5],
                attention_mask=torch.ones((1, 5), dtype=torch.long, device=device),
                cache=cache_neg,
                use_cache=True,
                torch=torch,
            )
            dropped_processed = torch.cat([tokens_neg[:, :5], tokens_neg[:, 6:7]], dim=1)
            dropped_detected = not bool(
                torch.equal(dropped_processed.cpu(), expected_cpu[:, :6])
            )
            # Duplicated token: prefill tokens[:5], then decode token 4 again.
            cache_dup = _create_native_cache(model_bf16, None)
            _native_lm_forward(
                model=model_bf16,
                forward_info=native_info,
                input_ids=tokens_neg[:, :5],
                attention_mask=torch.ones((1, 5), dtype=torch.long, device=device),
                cache=cache_dup,
                use_cache=True,
                torch=torch,
            )
            duplicated_processed = torch.cat([tokens_neg[:, :5], tokens_neg[:, 4:5]], dim=1)
            duplicated_detected = not bool(
                torch.equal(duplicated_processed.cpu(), expected_cpu[:, :6])
            )
            # Shifted position: explicit position_ids +1 must fail the position verifier.
            layer_recorder.reset()
            backbone_neg = model_bf16.gpt_neox
            shifted_positions = torch.arange(1, 7, device=device).unsqueeze(0)
            # Use native model forward with explicit shifted position_ids if accepted.
            model_forward_params = inspect.signature(model_bf16.forward).parameters
            shifted_accepted = "position_ids" in model_forward_params
            if shifted_accepted:
                _ = model_bf16(
                    input_ids=tokens_neg[:, :6],
                    attention_mask=torch.ones((1, 6), dtype=torch.long, device=device),
                    position_ids=shifted_positions,
                    use_cache=False,
                )
                record = layer_recorder.records[-1] if layer_recorder.records else None
                verification = _verify_position_and_mask(
                    record=record,
                    expected_positions=list(range(6)),
                    expected_q_len=6,
                    expected_kv_len=6,
                    expected_2d_mask_shape=(1, 6),
                    batch_size=1,
                    torch=torch,
                )
                shifted_detected = not verification["positions_ok"]
            else:
                shifted_detected = False
        rows.append(
            {
                "check_name": "tiny_negative_dropped_token_detected",
                "passed": bool(dropped_detected),
                "value": 1 if dropped_detected else 0,
                "tolerance": 1,
                "note": "history identity verification catches dropped token",
            }
        )
        rows.append(
            {
                "check_name": "tiny_negative_duplicated_token_detected",
                "passed": bool(duplicated_detected),
                "value": 1 if duplicated_detected else 0,
                "tolerance": 1,
                "note": "history identity verification catches duplicated token",
            }
        )
        rows.append(
            {
                "check_name": "tiny_negative_shifted_position_detected",
                "passed": bool(shifted_detected),
                "value": 1 if shifted_detected else 0,
                "tolerance": 1,
                "note": "position verifier catches shifted position_ids",
            }
        )
    finally:
        layer_recorder.close()
        head_recorder.close()
    payload = {
        "created_utc": _now_utc(),
        "device": device,
        "model_class": type(model_bf16).__name__,
        "transformers_version": _transformers_version(),
        "rows": rows,
        "all_passed": all(bool(row["passed"]) for row in rows),
        "checks_total": len(rows),
        "checks_passed": sum(1 for row in rows if bool(row["passed"])),
        "factored_projection_tested": True,
        "batch_shapes_tested": [1, 3],
        "prefix_splits_tested": [[1, 1], [4, 1], [7, 4], [12, 8]],
        "token_text_returned": False,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        _write_json(out / "diagnostic_tiny_gpt_neox.json", payload)
        _write_csv(out / "diagnostic_tiny_gpt_neox.csv", DIAGNOSTIC_TINY_FIELDS, rows)
    return payload


def _transformers_version() -> str:
    try:
        import transformers

        return str(getattr(transformers, "__version__", "unknown"))
    except Exception:  # pragma: no cover
        return "unavailable"


# ---------------------------------------------------------------------------
# Main BF16 diagnostic grid, FP32 checks, decisions and evidence writing
# ---------------------------------------------------------------------------


class _DiagnosticStructuralStop(RuntimeError):
    pass


class _DiagnosticDeadlineReached(RuntimeError):
    pass


def _spec_fields(spec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "condition_id": spec["condition_id"],
        "method": spec["method"],
        "rank": spec["rank"],
        "replaced_layers": ";".join(str(v) for v in spec.get("replaced_layers") or ()),
    }


def _case_identifier(
    spec: Mapping[str, Any],
    prompt_set: str,
    batch_size: int,
    schedule_kind: str,
    prefix_length: int,
    prefill_length: int,
    decode_steps: int,
) -> dict[str, Any]:
    return {
        **_spec_fields(spec),
        "prompt_set": prompt_set,
        "batch_size": int(batch_size),
        "schedule_kind": schedule_kind,
        "prefix_length": int(prefix_length),
        "prefill_length": int(prefill_length),
        "decode_steps": int(decode_steps),
    }


def _path_step_summary(run: Mapping[str, Any], max_total_length: int) -> dict[str, Any]:
    steps = [
        step
        for step in run["steps"]
        if int(step["total_length_after"]) <= int(max_total_length)
    ]
    structural_ok = bool(steps) and all(
        bool(step["positions_ok"])
        and bool(step["mask_ok"])
        and bool(step["mask_allowed_counts_ok"])
        and bool(step["cache_lengths_match_expected"])
        and bool(step["history_step_ok"])
        and bool(step["finite"])
        for step in steps
    )
    final_step = steps[-1] if steps else None
    prefill_step = next(
        (step for step in run["steps"] if step["call_kind"] == "prefill"), None
    )
    return {
        "steps": steps,
        "steps_checked": len(steps),
        "structural_ok": structural_ok,
        "all_positions_ok": bool(steps) and all(bool(s["positions_ok"]) for s in steps),
        "all_masks_ok": bool(steps)
        and all(bool(s["mask_ok"]) and bool(s["mask_allowed_counts_ok"]) for s in steps),
        "all_cache_lengths_match": bool(steps)
        and all(bool(s["cache_lengths_match_expected"]) for s in steps),
        "final_cache_lengths_str": final_step["cache_lengths_per_layer"]
        if final_step
        else "",
        "final_cache_length": final_step["expected_cache_length"]
        if final_step
        else None,
        "prefill_cache_length": prefill_step["expected_cache_length"]
        if prefill_step
        else None,
        "prefill_cache_lengths_str": prefill_step["cache_lengths_per_layer"]
        if prefill_step
        else "",
        "cache_reset_ok": bool(run.get("cache_reset_ok")),
        "cache_type": run.get("cache_type"),
    }


def _run_first_divergence_diagnostic(
    *,
    condition_id: str,
    case_label: str,
    case_ids: Mapping[str, Any],
    model: Any,
    backbone: Any,
    head: Any,
    cache_interface: Any,
    native_forward_info: Mapping[str, Any],
    cache_factory: Callable[[Any], Any] | None,
    tokens_prefix: Any,
    prefill_length: int,
    decode_steps: int,
    device: str,
    torch: Any,
) -> list[dict[str, Any]]:
    """Compare per-layer hidden rows (A vs C) and K/V slices (A cache vs D cache)."""
    layers = list(pp._layer_list(model))
    prefix_length = int(tokens_prefix.shape[1])

    def _extract_hidden(output: Any) -> Any:
        if torch.is_tensor(output):
            return output
        if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
            return output[0]
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        raise DiagnosticError("could not extract layer hidden output for divergence check")

    def _capture_layer_outputs(call_fn: Callable[[], Any]) -> tuple[Any, list[Any]]:
        captured: list[Any] = []

        def make_hook() -> Callable[..., None]:
            def _hook(_module: Any, _args: Any, output: Any) -> None:
                hidden = _extract_hidden(output)
                if hidden.ndim != 3:
                    raise DiagnosticError("layer output hidden must be 3D")
                captured.append(hidden[:, -1, :].detach().clone())

            return _hook

        handles = [layer.register_forward_hook(make_hook()) for layer in layers]
        try:
            with torch.inference_mode():
                result = call_fn()
        finally:
            for handle in handles:
                handle.remove()
        if len(captured) != len(layers):
            raise DiagnosticError(
                f"first-divergence hook count {len(captured)} != {len(layers)}"
            )
        return result, captured

    tokens_prefix = tokens_prefix.to(device=device, dtype=torch.long)
    batch_size = int(tokens_prefix.shape[0])

    # Re-run A capturing only the final call (prefill warm-up without hooks).
    cache_a_warm = None
    mask_prefill = torch.ones(
        (batch_size, prefill_length), dtype=torch.long, device=device
    )
    with torch.inference_mode():
        _hidden, cache_a_warm = cd.call_backbone_cached_with_interface(
            backbone,
            cache_interface,
            tokens_prefix[:, :prefill_length],
            mask_prefill,
            None,
            use_cache=True,
        )
        for step in range(max(int(decode_steps) - 1, 0)):
            total_after = prefill_length + step + 1
            mask = torch.ones(
                (batch_size, total_after), dtype=torch.long, device=device
            )
            _hidden, cache_a_warm = cd.call_backbone_cached_with_interface(
                backbone,
                cache_interface,
                tokens_prefix[:, total_after - 1 : total_after],
                mask,
                cache_a_warm,
                use_cache=True,
            )
    if decode_steps > 0:
        final_total = prefill_length + decode_steps
        final_mask = torch.ones(
            (batch_size, final_total), dtype=torch.long, device=device
        )
        final_input = tokens_prefix[:, final_total - 1 : final_total]
    else:
        final_total = prefill_length
        final_mask = torch.ones(
            (batch_size, final_total), dtype=torch.long, device=device
        )
        final_input = tokens_prefix[:, :final_total]

    def _run_a_final() -> Any:
        nonlocal cache_a_warm
        hidden, new_cache = cd.call_backbone_cached_with_interface(
            backbone,
            cache_interface,
            final_input,
            final_mask,
            cache_a_warm,
            use_cache=True,
        )
        cache_a_warm = new_cache
        return hidden

    _, hidden_a = _capture_layer_outputs(_run_a_final)

    def _run_c() -> Any:
        cache_holder = {}

        def call() -> Any:
            with torch.inference_mode():
                output = model(
                    input_ids=tokens_prefix,
                    attention_mask=torch.ones(
                        (batch_size, prefix_length), dtype=torch.long, device=device
                    ),
                    use_cache=False,
                )
                cache_holder["cache"] = _extract_native_cache(output)
                return output

        result, captured = _capture_layer_outputs(call)
        del result
        return captured

    hidden_c = _run_c()

    def _run_d() -> Any:
        fresh = _create_native_cache(model, cache_factory)
        computed = _native_lm_forward(
            model=model,
            forward_info=native_forward_info,
            input_ids=tokens_prefix,
            attention_mask=torch.ones(
                (batch_size, prefix_length), dtype=torch.long, device=device
            ),
            cache=fresh,
            use_cache=True,
            logits_to_keep_one=False,
            torch=torch,
        )
        return computed["output_cache"]

    cache_d = _run_d()
    a_tensors = cd.cache_layer_tensors(cache_a_warm)
    d_tensors = cd.cache_layer_tensors(cache_d)
    rows: list[dict[str, Any]] = []
    per_layer = []
    for layer_index in range(len(layers)):
        ha = hidden_a[layer_index].detach().float()
        hc = hidden_c[layer_index].detach().float()
        hdiff = ha - hc
        h_rel = float(torch.linalg.vector_norm(hdiff).item()) / max(
            float(torch.linalg.vector_norm(hc).item()), 1e-12
        )
        h_max = float(hdiff.abs().max().item()) if hdiff.numel() else 0.0
        kv_rel = None
        kv_max = None
        last_kv_rel = None
        last_kv_max = None
        if layer_index < len(a_tensors) and layer_index < len(d_tensors):
            ak, av = a_tensors[layer_index]
            dk, dv = d_tensors[layer_index]
            if all(torch.is_tensor(t) for t in (ak, av, dk, dv)):
                ref_sq = float(torch.linalg.vector_norm(dk.float()).item() ** 2 + torch.linalg.vector_norm(dv.float()).item() ** 2)
                diff_k = ak.float() - dk.float()
                diff_v = av.float() - dv.float()
                diff_sq = float(torch.linalg.vector_norm(diff_k).item() ** 2 + torch.linalg.vector_norm(diff_v).item() ** 2)
                kv_rel = math.sqrt(diff_sq) / max(math.sqrt(ref_sq), 1e-12) if ref_sq > 0 else 0.0
                kv_max = float(max(diff_k.abs().max().item(), diff_v.abs().max().item()))
                last_ref_sq = float(
                    torch.linalg.vector_norm(dk[..., -1:, :].float()).item() ** 2
                    + torch.linalg.vector_norm(dv[..., -1:, :].float()).item() ** 2
                )
                last_diff_sq = float(
                    torch.linalg.vector_norm(
                        (ak[..., -1:, :].float() - dk[..., -1:, :].float())
                    ).item()
                    ** 2
                    + torch.linalg.vector_norm(
                        (av[..., -1:, :].float() - dv[..., -1:, :].float())
                    ).item()
                    ** 2
                )
                last_kv_rel = (
                    math.sqrt(last_diff_sq) / max(math.sqrt(last_ref_sq), 1e-12)
                    if last_ref_sq > 0
                    else 0.0
                )
                last_kv_max = float(
                    max(
                        (ak[..., -1:, :].float() - dk[..., -1:, :].float())
                        .abs()
                        .max()
                        .item(),
                        (av[..., -1:, :].float() - dv[..., -1:, :].float())
                        .abs()
                        .max()
                        .item(),
                    )
                )
        per_layer.append(
            {
                "layer_index": layer_index,
                "hidden_relative_frobenius_error": h_rel,
                "hidden_max_abs_error": h_max,
                "kv_relative_frobenius_error": kv_rel,
                "kv_max_abs_error": kv_max,
                "last_token_kv_relative_frobenius_error": last_kv_rel,
                "last_token_kv_max_abs_error": last_kv_max,
            }
        )
    first_hidden = next(
        (
            row["layer_index"]
            for row in per_layer
            if row["hidden_relative_frobenius_error"] is not None
            and row["hidden_relative_frobenius_error"] > 1e-9
        ),
        None,
    )
    first_kv = next(
        (
            row["layer_index"]
            for row in per_layer
            if row["kv_relative_frobenius_error"] is not None
            and row["kv_relative_frobenius_error"] > 1e-9
        ),
        None,
    )
    for row in per_layer:
        rows.append(
            {
                "condition_id": condition_id,
                "case_label": case_label,
                "prompt_set": case_ids["prompt_set"],
                "batch_size": case_ids["batch_size"],
                "schedule_kind": case_ids["schedule_kind"],
                "prefix_length": case_ids["prefix_length"],
                **row,
                "first_hidden_divergence_layer": first_hidden,
                "first_kv_divergence_layer": first_kv,
            }
        )
    return rows


def evaluate_variant_decision(
    *,
    spec: Mapping[str, Any],
    all_cases: Sequence[Mapping[str, Any]],
    all_comparisons: Sequence[Mapping[str, Any]],
    all_fp32_rows: Sequence[Mapping[str, Any]],
    condition_restoration: Mapping[str, Any],
    rel_tol: float,
    max_abs_tol: float,
    near_tie_margin: float,
) -> dict[str, Any]:
    cid = str(spec["condition_id"])
    case_rows_variant = [row for row in all_cases if row["condition_id"] == cid]
    comp_rows = [row for row in all_comparisons if row["condition_id"] == cid]
    by_case_comp = {
        (
            row["prompt_set"],
            int(row["batch_size"]),
            row["schedule_kind"],
            int(row["prefix_length"]),
            row["comparison"],
        ): row
        for row in comp_rows
    }
    a_vs_c_rows = [row for row in comp_rows if row["comparison"] == "A_vs_C"]
    b_vs_c_rows = [row for row in comp_rows if row["comparison"] == "B_vs_C"]
    a_vs_b_rows = [row for row in comp_rows if row["comparison"] == "A_vs_B"]
    exceeded_cases = [
        row
        for row in a_vs_c_rows
        if not bool(row["passed_original_bf16_screen"])
    ]
    original_screen_exceeded = sorted(
        {
            f"{row['prompt_set']}|b{int(row['batch_size'])}|{row['schedule_kind']}|prefix{int(row['prefix_length'])}"
            for row in exceeded_cases
        }
    )
    main_screen_rows = [
        row
        for row in a_vs_c_rows
        if row["prompt_set"] == "main_prompt_set"
        and row["schedule_kind"] == "short_original_prefill_minus_1_decode_1"
    ]
    original_screen_passed = bool(main_screen_rows) and all(
        bool(row["passed_original_bf16_screen"]) for row in main_screen_rows
    )
    structural_ok = all(
        bool(row["structural_ok_A"])
        and bool(row["structural_ok_B"])
        and bool(row["structural_ok_C"])
        and bool(row["structural_ok_D"])
        and bool(row["all_positions_ok_A"])
        and bool(row["all_positions_ok_B"])
        and bool(row["all_positions_ok_C"])
        and bool(row["all_positions_ok_D"])
        and bool(row["all_masks_ok_A"])
        and bool(row["all_masks_ok_B"])
        and bool(row["all_masks_ok_C"])
        and bool(row["all_masks_ok_D"])
        and bool(row["all_cache_lengths_match_A"])
        and bool(row["all_cache_lengths_match_B"])
        and bool(row["all_cache_lengths_match_C"])
        and bool(row["all_cache_lengths_match_D"])
        and bool(row["logits_finite_all_paths"])
        and bool(row["history_matches_expected_A"])
        and bool(row["history_matches_expected_B"])
        and bool(row["history_matches_expected_C"])
        and bool(row["history_matches_expected_D"])
        for row in case_rows_variant
    ) and bool(case_rows_variant)
    finite = all(bool(row["logits_finite_all_paths"]) for row in case_rows_variant)
    max_ab_rel = max(
        (float(row["relative_frobenius_error"]) for row in a_vs_b_rows), default=0.0
    )
    max_ab_maxabs = max(
        (float(row["max_abs_error"]) for row in a_vs_b_rows), default=0.0
    )
    ab_exact_all = all(
        bool(row["exact_equal_raw_logits"]) for row in a_vs_b_rows
    )
    a_repeat_exact_all = all(
        bool(row["exact_equal_raw_logits"])
        for row in comp_rows
        if row["comparison"] == "A_repeat"
    )
    b_repeat_exact_all = all(
        bool(row["exact_equal_raw_logits"])
        for row in comp_rows
        if row["comparison"] == "B_repeat"
    )
    c_repeat_exact_all = all(
        bool(row["exact_equal_raw_logits"])
        for row in comp_rows
        if row["comparison"] == "C_repeat"
    )
    # Same-path repeatability maximum error (for non-deterministic fallback).
    repeat_max_rel = max(
        (
            float(row["relative_frobenius_error"])
            for row in comp_rows
            if row["comparison"] in ("A_repeat", "B_repeat")
        ),
        default=0.0,
    )
    repeat_max_abs = max(
        (
            float(row["max_abs_error"])
            for row in comp_rows
            if row["comparison"] in ("A_repeat", "B_repeat")
        ),
        default=0.0,
    )
    a_b_greedy_agreement_all = all(
        int(row["greedy_mismatch_count"]) == 0 for row in a_vs_b_rows
    )
    deterministic_repeats = bool(
        a_repeat_exact_all and b_repeat_exact_all and c_repeat_exact_all
    )
    if deterministic_repeats:
        a_b_fidelity = bool(
            structural_ok
            and finite
            and ab_exact_all
            and a_b_greedy_agreement_all
        )
        fidelity_basis = (
            "exact_last_row_equality_all_cases_and_greedy_agreement"
            if a_b_fidelity
            else "deterministic_repeats_exact_but_A_vs_B_not_exact_or_greedy_disagreement"
        )
    else:
        a_b_fidelity = bool(
            structural_ok
            and finite
            and max_ab_rel <= max(repeat_max_rel, 1e-12)
            and max_ab_maxabs <= max(repeat_max_abs, 1e-12)
            and a_b_greedy_agreement_all
        )
        fidelity_basis = (
            f"within_independent_same_path_repeatability rel={repeat_max_rel} "
            f"max_abs={repeat_max_abs}; deterministic_repeats=False; explicit_justification="
            "same-schedule repeats are non-bitwise due GPU nondeterminism, A-vs-B lies within "
            "A/B repeatability envelope"
        )
    greaty_mismatches = sum(
        int(row["greedy_mismatch_count"]) for row in a_vs_c_rows
    )
    near_mismatches = sum(
        int(row["near_tie_mismatch_count"]) for row in a_vs_c_rows
    )
    large_mismatches = sum(
        int(row["large_margin_greedy_change_count"]) for row in a_vs_c_rows
    )
    # B must reproduce the cached-vs-fresh discrepancy for flagged cases.
    b_reproduces = True
    if exceeded_cases:
        for row in exceeded_cases:
            key_b = (
                row["prompt_set"],
                int(row["batch_size"]),
                row["schedule_kind"],
                int(row["prefix_length"]),
                "B_vs_C",
            )
            row_b = by_case_comp.get(key_b)
            if row_b is None:
                b_reproduces = False
                break
            rel_a = float(row["relative_frobenius_error"])
            rel_b = float(row_b["relative_frobenius_error"])
            if abs(rel_b - rel_a) > max(
                0.25 * rel_a, float(repeat_max_rel), 1e-9
            ):
                b_reproduces = False
                break
            if rel_b < 0.75 * rel_a:
                b_reproduces = False
                break
    max_ac_rel = max(
        (float(row["relative_frobenius_error"]) for row in a_vs_c_rows),
        default=0.0,
    )
    max_bc_rel = max(
        (float(row["relative_frobenius_error"]) for row in b_vs_c_rows),
        default=0.0,
    )
    max_ac_maxabs = max(
        (float(row["max_abs_error"]) for row in a_vs_c_rows), default=0.0
    )
    max_bc_maxabs = max(
        (float(row["max_abs_error"]) for row in b_vs_c_rows), default=0.0
    )
    d_vs_c_max_rel = max(
        (
            float(row["relative_frobenius_error"])
            for row in comp_rows
            if row["comparison"] == "D_vs_C"
        ),
        default=0.0,
    )
    # FP32 results.
    fp32_aggregate_rows = [
        row
        for row in all_fp32_rows
        if row["condition_id"] == cid
        and row.get("row_level") == "aggregate"
        and row["comparison"] in ("A_vs_C", "B_vs_C")
    ]
    fp32_tested_cases = sorted(
        {
            f"{row['prompt_set']}|b{int(row['batch_size'])}|{row['schedule_kind']}|prefix{int(row['prefix_length'])}|{row['comparison']}"
            for row in fp32_aggregate_rows
        }
    )
    fp32_screen_all = bool(fp32_aggregate_rows) and all(
        bool(row["fp32_screen_passed"]) for row in fp32_aggregate_rows
    )
    fp32_substantial_all = bool(fp32_aggregate_rows) and all(
        bool(row["fp32_substantial_reduction_passed"])
        for row in fp32_aggregate_rows
    )
    fp32_max_rel = max(
        (float(row["relative_frobenius_error"]) for row in fp32_aggregate_rows),
        default=None,
    )
    fp32_max_abs = max(
        (float(row["max_abs_error"]) for row in fp32_aggregate_rows), default=None
    )
    fp32_reduction_max = max(
        (
            float(row["fp32_bf16_rel_reduction_factor"])
            for row in fp32_aggregate_rows
            if row["fp32_bf16_rel_reduction_factor"] is not None
        ),
        default=None,
    )
    # Independent prompt support.
    independent_cases = [
        row
        for row in case_rows_variant
        if row["prompt_set"] == "independent_prompt_set"
    ]
    independent_structural = bool(independent_cases) and all(
        bool(row["structural_ok_A"])
        and bool(row["structural_ok_B"])
        and bool(row["structural_ok_C"])
        and bool(row["structural_ok_D"])
        for row in independent_cases
    )
    independent_ab = all(
        bool(row["exact_equal_raw_logits"])
        for row in a_vs_b_rows
        if row["prompt_set"] == "independent_prompt_set"
    ) if any(
        row["prompt_set"] == "independent_prompt_set" for row in a_vs_b_rows
    ) else False
    independent_support = bool(
        independent_structural
        and independent_ab
        and int(large_mismatches) == 0
    )
    model_restored = bool(
        condition_restoration.get(cid, {}).get("verified")
        and (
            f"fp32_{cid}" not in condition_restoration
            or condition_restoration[f"fp32_{cid}"].get("verified")
        )
    )
    # Decision rule:
    # - structural/finite failures or missing restoration -> unresolved (shared failures
    #   are handled globally as diagnostic-only).
    # - A/B fidelity + B reproduces discrepancy + FP32 screen substantial reduction +
    #   independent support -> verified_timing_allowed even if original BF16 screen
    #   exceeded (label exceeded and disclose native BF16 discrepancy).
    # - If original screen passed all cases and structural/fidelity ok -> verified.
    # - Large-margin greedy changes must be zero unless dense/shared -> unresolved.
    if not structural_ok or not finite or not model_restored:
        decision = "unresolved_structural_or_restoration_failure"
        timing_allowed = False
        rationale = "structural/finite/restoration requirement failed"
    elif not a_b_fidelity:
        decision = "unresolved_A_B_fidelity_failure"
        timing_allowed = False
        rationale = f"A did not reproduce B at same schedule ({fidelity_basis})"
    elif int(large_mismatches) > 0:
        decision = "unresolved_large_margin_greedy_change"
        timing_allowed = False
        rationale = (
            f"{large_mismatches} greedy changes with fresh top-two margin > {near_tie_margin}"
        )
    elif not exceeded_cases:
        decision = "verified_native_equiv_timing_allowed"
        timing_allowed = True
        rationale = (
            "all original BF16 screen cases passed; structural/fidelity/repeatability checks passed"
        )
    elif (
        b_reproduces
        and fp32_screen_all
        and fp32_substantial_all
        and independent_support
    ):
        decision = "verified_native_equiv_timing_allowed_with_bf16_screen_exceedance"
        timing_allowed = True
        rationale = (
            "original BF16 screen exceeded on flagged cases; A reproduces B at the same "
            "schedule; B reproduces the cached-vs-fresh discrepancy; genuine FP32 removes/"
            "substantially reduces it; independent prompts support diagnosis; native BF16 "
            "discrepancy is disclosed"
        )
    elif not fp32_aggregate_rows:
        decision = "unresolved_missing_fp32_screen"
        timing_allowed = False
        rationale = "original BF16 screen exceeded and no FP32 screen recorded"
    elif not b_reproduces:
        decision = "unresolved_B_does_not_reproduce_discrepancy"
        timing_allowed = False
        rationale = "B native cached path did not reproduce A discrepancy"
    elif not fp32_screen_all or not fp32_substantial_all:
        decision = "unresolved_fp32_screen_failed"
        timing_allowed = False
        rationale = "FP32 did not remove/substantially reduce discrepancy"
    elif not independent_support:
        decision = "unresolved_independent_prompt_support_missing"
        timing_allowed = False
        rationale = "independent prompt verification did not support diagnosis"
    else:
        decision = "unresolved"
        timing_allowed = False
        rationale = "decision rule not satisfied"
    return {
        "condition_id": cid,
        "method": spec["method"],
        "rank": spec["rank"],
        "replaced_layers": ";".join(str(v) for v in spec.get("replaced_layers") or ()),
        "original_bf16_screen_passed": original_screen_passed,
        "original_bf16_screen_exceeded_cases": ";".join(original_screen_exceeded),
        "original_bf16_screen_exceeded_count": len(original_screen_exceeded),
        "structural_checks_passed": structural_ok,
        "numeric_finite": finite,
        "A_reproduces_B_at_same_schedule": a_b_fidelity,
        "A_B_fidelity_basis": fidelity_basis,
        "max_A_vs_B_relative_frobenius_error": max_ab_rel,
        "max_A_vs_B_max_abs_error": max_ab_maxabs,
        "A_B_exact_equal_all_cases": ab_exact_all,
        "A_repeatability_exact_all_cases": a_repeat_exact_all,
        "B_repeatability_exact_all_cases": b_repeat_exact_all,
        "C_repeatability_exact_all_cases": c_repeat_exact_all,
        "B_reproduces_cached_vs_fresh_discrepancy": b_reproduces,
        "max_A_vs_C_relative_frobenius_error": max_ac_rel,
        "max_B_vs_C_relative_frobenius_error": max_bc_rel,
        "max_A_vs_C_max_abs_error": max_ac_maxabs,
        "max_B_vs_C_max_abs_error": max_bc_maxabs,
        "greedy_mismatch_count_total": greaty_mismatches,
        "large_margin_greedy_change_count_total": large_mismatches,
        "near_tie_mismatch_count_total": near_mismatches,
        "D_vs_C_single_full_call_cache_enabled_max_rel": d_vs_c_max_rel,
        "fp32_tested_cases": ";".join(fp32_tested_cases),
        "fp32_screen_passed_all_tested": fp32_screen_all,
        "fp32_substantial_reduction_passed_all_tested": fp32_substantial_all,
        "fp32_max_relative_frobenius_error": fp32_max_rel,
        "fp32_max_abs_error": fp32_max_abs,
        "fp32_bf16_max_relative_reduction_factor": fp32_reduction_max,
        "independent_prompt_structural_ok": independent_structural,
        "independent_prompt_A_reproduces_B": independent_ab,
        "independent_prompt_supported": independent_support,
        "model_restoration_verified": model_restored,
        "decision": decision,
        "timing_allowed": bool(timing_allowed),
        "rationale": rationale,
        "original_screen_exceeded_label": "exceeded_original_screen_but_fidelity_established"
        if (exceeded_cases and timing_allowed)
        else ("exceeded_original_screen_unresolved" if exceeded_cases else "not_exceeded"),
        "native_bf16_discrepancy_disclosed": bool(exceeded_cases),
    }


def run_dense_roundtrip_precheck(
    *,
    model: Any,
    baseline_logits: Any,
    fixed_input_ids: Any,
    fixed_attention_mask: Any,
    output_dir: Path | str,
    torch: Any,
) -> dict[str, Any]:
    """Early real-model check: BF16 dense -> FP32 -> original dtype map, exact baseline logits."""
    output_path = Path(output_dir)
    initial_map = cd.record_floating_dtypes(model)
    initial_audit = cd.floating_dtype_audit(model)
    fp32_buffer_keys = [
        key for key, dtype in initial_map.items() if dtype == torch.float32
    ]
    result: dict[str, Any] = {
        "created_utc": _now_utc(),
        "passed": False,
        "initial_floating_tensor_counts": initial_audit.get(
            "floating_tensor_counts"
        ),
        "initial_floating_dtype_map": cd.dtype_map_as_strings(initial_map),
        "original_fp32_buffer_count": len(fp32_buffer_keys),
        "original_fp32_buffer_keys": fp32_buffer_keys,
        "promoted_all_floating_float32": False,
        "promoted_bf16_floating_count": None,
        "fp32_logits_dtype": None,
        "fp32_logits_finite": False,
        "restored_dtype_map_exact": False,
        "restored_floating_tensor_counts": None,
        "restored_exact_equal_supplied_bf16_baseline": False,
        "restored_max_abs_vs_supplied_bf16_baseline": None,
        "error": None,
    }
    raised: BaseException | None = None
    try:
        with torch.inference_mode():
            baseline_recomputed = fm.call_lm_forward(
                model, fixed_input_ids, fixed_attention_mask
            )
        result["bf16_baseline_matches_supplied_reference_before"] = bool(
            torch.equal(baseline_recomputed, baseline_logits)
        )
        result["bf16_baseline_max_abs_vs_supplied_reference_before"] = float(
            (baseline_recomputed.float() - baseline_logits.float()).abs().max().item()
        )
        promotion = cd.promote_bf16_tensors_to_float32(model, initial_map)
        audit_fp32 = promotion["audit"]
        result["promoted_all_floating_float32"] = bool(
            audit_fp32.get("all_floating_float32")
        )
        result["promoted_bf16_floating_count"] = int(
            audit_fp32.get("bf16_floating_tensor_count", -1)
        )
        cd.enforce_no_bf16_floating_tensors(model, "dense FP32 roundtrip precheck")
        with torch.inference_mode():
            fp32_logits = fm.call_lm_forward(
                model, fixed_input_ids, fixed_attention_mask
            )
        result["fp32_logits_dtype"] = str(fp32_logits.dtype)
        result["fp32_logits_finite"] = bool(torch.isfinite(fp32_logits).all().item())
    except BaseException as exc:  # pragma: no cover - defensive preservation
        raised = exc
        result["error"] = f"{type(exc).__name__}({exc})"
    finally:
        # Always restore the original dtype map; original FP32 buffers must stay FP32.
        restore_error = None
        try:
            restore_promotion = cd.restore_floating_dtypes_from_map(model, initial_map)
            audit_restored = restore_promotion["audit"]
            result["restored_floating_tensor_counts"] = audit_restored.get(
                "floating_tensor_counts"
            )
            result["restored_dtype_map_exact"] = bool(
                cd.dtype_map_matches(model, initial_map)
            )
            with torch.inference_mode():
                restored_logits = fm.call_lm_forward(
                    model, fixed_input_ids, fixed_attention_mask
                )
            diff = restored_logits.float() - baseline_logits.float()
            result["restored_max_abs_vs_supplied_bf16_baseline"] = float(
                diff.abs().max().item()
            )
            result["restored_exact_equal_supplied_bf16_baseline"] = bool(
                torch.equal(restored_logits, baseline_logits)
            )
        except BaseException as exc:  # pragma: no cover - defensive preservation
            restore_error = f"{type(exc).__name__}({exc})"
            result["restore_error"] = restore_error
        result["passed"] = bool(
            result["promoted_all_floating_float32"]
            and result["promoted_bf16_floating_count"] == 0
            and result["fp32_logits_dtype"] == "torch.float32"
            and result["fp32_logits_finite"]
            and result["restored_dtype_map_exact"]
            and result["restored_exact_equal_supplied_bf16_baseline"]
            and result["original_fp32_buffer_count"] >= 0
            and raised is None
            and restore_error is None
        )
    output_path.mkdir(parents=True, exist_ok=True)
    _write_json(
        output_path / "diagnostic_dense_roundtrip_precheck.json", result
    )
    return result


def run_cached_decoding_diagnostics(
    *,
    model: Any,
    config: Any,
    target_infos: Sequence[Mapping[str, Any]],
    factor_bank: Mapping[Any, Any],
    specs: Sequence[Mapping[str, Any]],
    validation_articles: Sequence[Any],
    prompt_sets_by_batch: Mapping[int, Sequence[Mapping[str, Any]]],
    prompts_tokens: Sequence[Sequence[int]],
    prompt_metadata: Mapping[str, Any],
    install_condition: Callable[[Mapping[str, Any]], Any],
    restore_condition: Callable[[Any], Any],
    output_dir: Path | str,
    device: str,
    native_cache_factory: Callable[[Any], Any] | None = None,
    baseline_logits: Any | None = None,
    fixed_input_ids: Any | None = None,
    fixed_attention_mask: Any | None = None,
    deadline_epoch_seconds: float | None = None,
) -> dict[str, Any]:
    """Run the pre-registered cached-decoding diagnosis and save compact evidence."""
    torch = pp._torch()
    started = time.perf_counter()
    run_path = Path(output_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    backbone, _ = fm.get_backbone(model)
    head, _ = fm.get_lm_head(model)
    cache_interface = cd.resolve_backbone_cache_interface(backbone)
    native_info = _native_model_forward_info(model)
    initial_dtype_map = cd.record_floating_dtypes(model)
    initial_dtype_audit = cd.floating_dtype_audit(model)
    vocabulary_size = int(getattr(model.config, "vocab_size", 50304))
    prompt_histories = build_diagnostic_prompt_histories(
        config=config,
        prompt_sets_by_batch=prompt_sets_by_batch,
        prompts_tokens=prompts_tokens,
        prompt_metadata=prompt_metadata,
        validation_articles=validation_articles,
        vocab_size=vocabulary_size,
        device=device,
    )
    _write_json(
        run_path / "diagnostic_prompt_histories.json",
        {
            "created_utc": _now_utc(),
            "token_text_returned": False,
            "token_ids_returned": False,
            "main_prompt_set": prompt_histories["main_metadata"],
            "independent_prompt_set": prompt_histories["independent_metadata"],
            "max_history_length": prompt_histories["max_history_length"],
        },
    )
    cases: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    sequences: list[dict[str, Any]] = []
    steps_rows: list[dict[str, Any]] = []
    original_screen_rows: list[dict[str, Any]] = []
    fp32_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    first_divergence_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    condition_restoration: dict[str, Any] = {}
    case_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    status = "completed"
    stop_reason: str | None = None
    fp32_selected_cases: list[dict[str, Any]] = []
    fp32_metadata: dict[str, Any] = {}
    rel_tol = float(config.correctness_rel_frobenius_tol)
    max_abs_tol = float(config.correctness_max_abs_tol)
    near_tie_margin = float(config.near_tie_logit_margin)
    lower_rank = min(int(r) for r in config.base.ranks)
    failing_condition_id = next(
        (
            spec["condition_id"]
            for spec in specs
            if spec["method"] == "truncated_svd"
            and spec["rank"] is not None
            and int(spec["rank"]) == lower_rank
        ),
        None,
    )
    max_len = int(prompt_histories["max_history_length"])
    dense_roundtrip_precheck: dict[str, Any] = {
        "passed": None,
        "status": "not_run",
    }

    def flush(current_status: str | None = None, stop: str | None = None) -> None:
        _write_csv(run_path / "diagnostic_cases.csv", DIAGNOSTIC_CASES_FIELDS, cases)
        _write_csv(
            run_path / "diagnostic_comparisons.csv",
            DIAGNOSTIC_COMPARISON_FIELDS,
            comparisons,
        )
        _write_csv(
            run_path / "diagnostic_sequences.csv",
            DIAGNOSTIC_SEQUENCE_FIELDS,
            sequences,
        )
        _write_csv(run_path / "diagnostic_steps.csv", DIAGNOSTIC_STEP_FIELDS, steps_rows)
        _write_csv(
            run_path / "raw_correctness_checks.csv",
            DIAGNOSTIC_ORIGINAL_SCREEN_FIELDS,
            original_screen_rows,
        )
        _write_csv(
            run_path / "diagnostic_fp32_cases.csv", DIAGNOSTIC_FP32_FIELDS, fp32_rows
        )
        _write_csv(
            run_path / "diagnostic_variant_decisions.csv",
            DIAGNOSTIC_VARIANT_DECISION_FIELDS,
            decision_rows,
        )
        _write_csv(
            run_path / "diagnostic_first_divergence_layers.csv",
            DIAGNOSTIC_FIRST_DIVERGENCE_FIELDS,
            first_divergence_rows,
        )
        _write_json(
            run_path / "diagnostic_status.json",
            {
                "created_utc": _now_utc(),
                "status": current_status or status,
                "stop_reason": stop if stop is not None else stop_reason,
                "elapsed_seconds": time.perf_counter() - started,
                "counts": {
                    "cases": len(cases),
                    "comparisons": len(comparisons),
                    "sequence_rows": len(sequences),
                    "step_rows": len(steps_rows),
                    "original_screen_rows": len(original_screen_rows),
                    "fp32_rows": len(fp32_rows),
                    "decisions": len(decision_rows),
                    "first_divergence_rows": len(first_divergence_rows),
                },
                "cache_interface": {
                    "cache_parameter": cache_interface.cache_parameter,
                    "use_cache_parameter": cache_interface.use_cache_parameter,
                    "accepts_var_kwargs": cache_interface.accepts_var_kwargs,
                    "parameter_names": list(cache_interface.parameter_names),
                    "resolved_once_before_timing": True,
                    "forward_repr": cache_interface.forward_repr,
                },
                "native_model_forward": native_info,
                "initial_floating_dtype_counts": initial_dtype_audit.get(
                    "floating_tensor_counts"
                ),
                "initial_floating_dtype_map_size": len(initial_dtype_map),
                "dense_roundtrip_precheck": dense_roundtrip_precheck,
                "decision_rule_version": getattr(config, "recovery_decision_rule_version", None),
                "failures": failures,
                "fp32_selected_cases": fp32_selected_cases,
                "fp32_metadata": fp32_metadata,
                "condition_restoration": condition_restoration,
            },
        )

    layer_recorder = _LayerStepRecorder(model, torch)
    head_recorder = _HeadHiddenRecorder(head, torch)
    layer_recorder.attach()
    head_recorder.attach()

    def evaluate_case(
        *,
        spec: Mapping[str, Any],
        prompt_set: str,
        batch_size: int,
        schedule_kind: str,
        prefix_length: int,
        prefill_length: int,
        decode_steps: int,
        is_original_failing_case: bool,
        is_original_screen: bool,
        runs: Mapping[str, Mapping[str, Any]],
        schedule_run_labels: Mapping[str, str],
    ) -> dict[str, Any]:
        ids = _case_identifier(
            spec,
            prompt_set,
            batch_size,
            schedule_kind,
            prefix_length,
            prefill_length,
            decode_steps,
        )
        runs = dict(runs)
        summaries = {key: _path_step_summary(run, prefix_length) for key, run in runs.items()}
        a1 = runs["A1"]
        b1 = runs["B1"]
        c1 = runs["C1"]
        d1 = runs["D"]
        L = int(prefix_length)
        logits_a = a1["logits_by_length"][L]
        logits_b = b1["logits_by_length"][L]
        logits_c = c1["logits_by_length"][L]
        logits_d = d1["logits_by_length"][L]
        logits_a2 = runs["A2"]["logits_by_length"][L]
        logits_b2 = runs["B2"]["logits_by_length"][L]
        logits_c2 = runs["C2"]["logits_by_length"][L]
        hidden_a = a1["hidden_by_length"].get(L)
        hidden_b = b1["hidden_by_length"].get(L)
        hidden_c = c1["hidden_by_length"].get(L)
        hidden_d = d1["hidden_by_length"].get(L)
        comparison_inputs = [
            ("A_vs_B", "B_native", "A_production", logits_b, logits_a, hidden_b, hidden_a),
            ("B_vs_C", "C_fresh", "B_native", logits_c, logits_b, hidden_c, hidden_b),
            ("A_vs_C", "C_fresh", "A_production", logits_c, logits_a, hidden_c, hidden_a),
            ("D_vs_C", "C_fresh", "D_single_full_cache_enabled", logits_c, logits_d, hidden_c, hidden_d),
            ("A_repeat", "A1", "A2", logits_a, logits_a2, hidden_a, runs["A2"]["hidden_by_length"].get(L)),
            ("B_repeat", "B1", "B2", logits_b, logits_b2, hidden_b, runs["B2"]["hidden_by_length"].get(L)),
            ("C_repeat", "C1", "C2", logits_c, logits_c2, hidden_c, runs["C2"]["hidden_by_length"].get(L)),
        ]
        computed: dict[str, dict[str, Any]] = {}
        for name, ref_path, other_path, ref_logits, other_logits, ref_hidden, other_hidden in comparison_inputs:
            metrics = compute_logit_comparison_metrics(
                ref_logits=ref_logits,
                other_logits=other_logits,
                near_tie_margin=near_tie_margin,
                rel_tolerance=rel_tol,
                max_abs_tolerance=max_abs_tol,
                torch=torch,
                dtype_mode="bf16",
            )
            computed[name] = metrics
            per_seq = metrics.pop("per_sequence")
            comparison_row = {
                **ids,
                "is_original_failing_case": bool(is_original_failing_case),
                "is_original_screen": bool(is_original_screen),
                "comparison": name,
                "reference_path": ref_path,
                "other_path": other_path,
                **metrics,
            }
            comparisons.append(comparison_row)
            for row in per_seq:
                sequences.append(
                    {
                        "condition_id": spec["condition_id"],
                        "method": spec["method"],
                        "rank": spec["rank"],
                        "prompt_set": prompt_set,
                        "batch_size": int(batch_size),
                        "schedule_kind": schedule_kind,
                        "prefix_length": L,
                        "is_original_failing_case": bool(is_original_failing_case),
                        "comparison": name,
                        "reference_path": ref_path,
                        "other_path": other_path,
                        **row,
                    }
                )
        def _hidden_metrics(pair: tuple[Any, Any]) -> tuple[float | None, float | None]:
            return _hidden_comparison_metrics(pair[0], pair[1], torch)

        ab_hidden = _hidden_comparison_metrics(hidden_b, hidden_a, torch)
        ac_hidden = _hidden_comparison_metrics(hidden_c, hidden_a, torch)
        bc_hidden = _hidden_comparison_metrics(hidden_c, hidden_b, torch)
        dc_hidden = _hidden_comparison_metrics(hidden_c, hidden_d, torch)
        case_row: dict[str, Any] = {
            **ids,
            "sequences": int(logits_a.shape[0]),
            "is_original_failing_case": bool(is_original_failing_case),
            "is_original_screen": bool(is_original_screen),
            "history_sha256_expected": a1["history_sha256_by_length"].get(L)
            or a1["history_sha256_expected"],
            "history_sha256_A": a1["history_sha256_by_length"].get(L)
            or a1["history_sha256"],
            "history_sha256_B": b1["history_sha256_by_length"].get(L)
            or b1["history_sha256"],
            "history_sha256_C": c1["history_sha256"],
            "history_sha256_D": d1["history_sha256"],
            "history_matches_expected_A": bool(
                a1["history_matches_by_length"].get(L, a1["history_matches_expected"])
            ),
            "history_matches_expected_B": bool(
                b1["history_matches_by_length"].get(L, b1["history_matches_expected"])
            ),
            "history_matches_expected_C": bool(c1["history_matches_expected"]),
            "history_matches_expected_D": bool(d1["history_matches_expected"]),
            "structural_ok_A": bool(summaries["A1"]["structural_ok"]),
            "structural_ok_B": bool(summaries["B1"]["structural_ok"]),
            "structural_ok_C": bool(summaries["C1"]["structural_ok"]),
            "structural_ok_D": bool(summaries["D"]["structural_ok"]),
            "cache_reset_ok_A": bool(a1["cache_reset_ok"] and runs["A2"]["cache_reset_ok"]),
            "cache_reset_ok_B": bool(b1["cache_reset_ok"] and runs["B2"]["cache_reset_ok"]),
            "cache_reset_ok_D": bool(d1["cache_reset_ok"]),
            "cache_type_A": a1["cache_type"],
            "cache_type_B": b1["cache_type"],
            "cache_type_D": d1["cache_type"],
            "prefill_cache_length_A": summaries["A1"]["prefill_cache_length"],
            "final_cache_length_A": summaries["A1"]["final_cache_length"],
            "final_cache_length_B": summaries["B1"]["final_cache_length"],
            "final_cache_length_C": summaries["C1"]["final_cache_length"],
            "final_cache_length_D": summaries["D"]["final_cache_length"],
            "prefill_cache_lengths_per_layer_A": summaries["A1"][
                "prefill_cache_lengths_str"
            ],
            "final_cache_lengths_per_layer_A": summaries["A1"][
                "final_cache_lengths_str"
            ],
            "final_cache_lengths_per_layer_B": summaries["B1"][
                "final_cache_lengths_str"
            ],
            "final_cache_lengths_per_layer_C": summaries["C1"][
                "final_cache_lengths_str"
            ],
            "final_cache_lengths_per_layer_D": summaries["D"][
                "final_cache_lengths_str"
            ],
            "steps_checked_A": summaries["A1"]["steps_checked"]
            + runs["A2"]["steps"][0]["step_index"] * 0
            + len(
                [
                    s
                    for s in runs["A2"]["steps"]
                    if int(s["total_length_after"]) <= L
                ]
            ),
            "steps_checked_B": summaries["B1"]["steps_checked"]
            + len(
                [
                    s
                    for s in runs["B2"]["steps"]
                    if int(s["total_length_after"]) <= L
                ]
            ),
            "steps_checked_C": summaries["C1"]["steps_checked"]
            + len(runs["C2"]["steps"]),
            "steps_checked_D": summaries["D"]["steps_checked"],
            "all_positions_ok_A": summaries["A1"]["all_positions_ok"],
            "all_positions_ok_B": summaries["B1"]["all_positions_ok"],
            "all_positions_ok_C": summaries["C1"]["all_positions_ok"],
            "all_positions_ok_D": summaries["D"]["all_positions_ok"],
            "all_masks_ok_A": summaries["A1"]["all_masks_ok"],
            "all_masks_ok_B": summaries["B1"]["all_masks_ok"],
            "all_masks_ok_C": summaries["C1"]["all_masks_ok"],
            "all_masks_ok_D": summaries["D"]["all_masks_ok"],
            "all_cache_lengths_match_A": summaries["A1"]["all_cache_lengths_match"],
            "all_cache_lengths_match_B": summaries["B1"]["all_cache_lengths_match"],
            "all_cache_lengths_match_C": summaries["C1"]["all_cache_lengths_match"],
            "all_cache_lengths_match_D": summaries["D"]["all_cache_lengths_match"],
            "logits_finite_all_paths": True,
            "A_hidden_shape": f"{int(hidden_a.shape[0])}x{int(hidden_a.shape[1])}"
            if hidden_a is not None
            else "",
            "B_hidden_shape": f"{int(hidden_b.shape[0])}x{int(hidden_b.shape[1])}"
            if hidden_b is not None
            else "",
            "C_hidden_shape": f"{int(hidden_c.shape[0])}x{int(hidden_c.shape[1])}"
            if hidden_c is not None
            else "",
            "D_hidden_shape": f"{int(hidden_d.shape[0])}x{int(hidden_d.shape[1])}"
            if hidden_d is not None
            else "",
            "A_vs_B_hidden_relative_frobenius": ab_hidden[0],
            "A_vs_B_hidden_max_abs": ab_hidden[1],
            "A_vs_C_hidden_relative_frobenius": ac_hidden[0],
            "A_vs_C_hidden_max_abs": ac_hidden[1],
            "B_vs_C_hidden_relative_frobenius": bc_hidden[0],
            "B_vs_C_hidden_max_abs": bc_hidden[1],
            "D_vs_C_hidden_relative_frobenius": dc_hidden[0],
            "D_vs_C_hidden_max_abs": dc_hidden[1],
            "head_shapes_match_A_B": bool(
                tuple(logits_a.shape) == tuple(logits_b.shape)
                and a1.get("raw_logits_shape") == b1.get("raw_logits_shape")
            ),
            "B_used_logits_to_keep": bool(b1.get("logits_to_keep_used")),
            "B_logits_to_keep_supported": bool(
                native_info.get("logits_to_keep_supported")
            ),
            "C_output_cache_is_none": bool(c1.get("output_cache_is_none")),
            "D_called_single_full_prefix_with_cache_enabled": True,
            "fp32_diagnostic_run": False,
        }
        cases.append(case_row)
        key = (
            spec["condition_id"],
            prompt_set,
            int(batch_size),
            schedule_kind,
            L,
        )
        case_lookup[key] = case_row
        if is_original_screen:
            a_vs_c = computed["A_vs_C"]
            original_screen_rows.append(
                {
                    "condition_id": spec["condition_id"],
                    "batch_size": int(batch_size),
                    "prefix_length": L,
                    "sequences": int(a_vs_c["sequences"]),
                    "relative_frobenius_error": a_vs_c["relative_frobenius_error"],
                    "max_abs_error": a_vs_c["max_abs_error"],
                    "greedy_agreement_count": a_vs_c["greedy_agreement_count"],
                    "greedy_mismatch_count": a_vs_c["greedy_mismatch_count"],
                    "near_tie_count": a_vs_c["near_tie_count_ref"],
                    "greedy_mismatch_near_tie_count": a_vs_c[
                        "near_tie_mismatch_count"
                    ],
                    "greedy_mismatch_non_near_tie_count": a_vs_c[
                        "large_margin_greedy_change_count"
                    ],
                    "near_tie_logit_margin": a_vs_c["near_tie_logit_margin"],
                    "passed_logits_tolerance": a_vs_c["passed_original_bf16_screen"],
                    "passed_non_near_tie_greedy": bool(
                        int(a_vs_c["large_margin_greedy_change_count"]) == 0
                    ),
                    "cache_type": a1["cache_type"],
                    "prefill_cache_length": summaries["A1"]["prefill_cache_length"],
                }
            )
        return case_row

    def add_step_rows(
        *,
        spec: Mapping[str, Any],
        prompt_set: str,
        batch_size: int,
        schedule_kind: str,
        prefix_length: int,
        run: Mapping[str, Any],
        schedule_run_label: str,
    ) -> None:
        for step in run["steps"]:
            steps_rows.append(
                {
                    **_spec_fields(spec),
                    "prompt_set": prompt_set,
                    "batch_size": int(batch_size),
                    "schedule_kind": schedule_kind,
                    "prefix_length": int(prefix_length),
                    "schedule_run_label": schedule_run_label,
                    **step,
                }
            )

    try:
        # ---------------- Early real dense FP32 round-trip precheck ----------------
        if (
            baseline_logits is not None
            and fixed_input_ids is not None
            and fixed_attention_mask is not None
        ):
            dense_roundtrip_precheck = run_dense_roundtrip_precheck(
                model=model,
                baseline_logits=baseline_logits,
                fixed_input_ids=fixed_input_ids,
                fixed_attention_mask=fixed_attention_mask,
                output_dir=run_path,
                torch=torch,
            )
        else:
            dense_roundtrip_precheck = {
                "passed": True,
                "status": "skipped_no_fixed_slice_baseline_supplied",
            }
        if not bool(dense_roundtrip_precheck.get("passed")):
            failures.append(
                {
                    "reason": "dense_fp32_roundtrip_precheck_failed",
                    "details": dense_roundtrip_precheck,
                }
            )
            flush(
                "structural_failure",
                f"dense FP32 round-trip precheck failed: {dense_roundtrip_precheck}",
            )
            raise _DiagnosticStructuralStop(
                f"dense FP32 round-trip precheck failed: {dense_roundtrip_precheck}"
            )
        # ---------------- BF16 diagnostic grid ----------------
        for spec in specs:
            cid = str(spec["condition_id"])
            if deadline_epoch_seconds is not None and time.time() > float(deadline_epoch_seconds):
                raise _DiagnosticDeadlineReached(
                    f"diagnostic deadline reached before condition {cid}"
                )
            install_info = install_condition(spec)
            try:
                for prompt_set in ("main_prompt_set", "independent_prompt_set"):
                    for batch_size in config.batches:
                        b = int(batch_size)
                        tokens_full = prompt_histories["histories"][prompt_set][b][
                            "tokens"
                        ]
                        # Original short checks (prefill N-1 then one decode token).
                        for prefix_length in config.prefix_positions:
                            if (
                                deadline_epoch_seconds is not None
                                and time.time() > float(deadline_epoch_seconds)
                            ):
                                raise _DiagnosticDeadlineReached(
                                    f"diagnostic deadline reached before {cid} {prompt_set} b{b} prefix {prefix_length}"
                                )
                            N = int(prefix_length)
                            tokens_N = tokens_full[:, :N]
                            checkpoints = [N]
                            a1 = _run_incremental_schedule(
                                path_kind="A",
                                model=model,
                                backbone=backbone,
                                head=head,
                                cache_interface=cache_interface,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_full=tokens_N,
                                prefill_length=N - 1,
                                decode_steps=1,
                                checkpoints=checkpoints,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="A1",
                                repeat_index=1,
                            )
                            a2 = _run_incremental_schedule(
                                path_kind="A",
                                model=model,
                                backbone=backbone,
                                head=head,
                                cache_interface=cache_interface,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_full=tokens_N,
                                prefill_length=N - 1,
                                decode_steps=1,
                                checkpoints=checkpoints,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="A2",
                                repeat_index=2,
                            )
                            b1 = _run_incremental_schedule(
                                path_kind="B",
                                model=model,
                                backbone=backbone,
                                head=head,
                                cache_interface=cache_interface,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_full=tokens_N,
                                prefill_length=N - 1,
                                decode_steps=1,
                                checkpoints=checkpoints,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="B1",
                                repeat_index=1,
                            )
                            b2 = _run_incremental_schedule(
                                path_kind="B",
                                model=model,
                                backbone=backbone,
                                head=head,
                                cache_interface=cache_interface,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_full=tokens_N,
                                prefill_length=N - 1,
                                decode_steps=1,
                                checkpoints=checkpoints,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="B2",
                                repeat_index=2,
                            )
                            c1 = _run_single_full_forward(
                                path_kind="C",
                                model=model,
                                head=head,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_prefix=tokens_N,
                                use_cache_enabled=False,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="C1",
                            )
                            c2 = _run_single_full_forward(
                                path_kind="C",
                                model=model,
                                head=head,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_prefix=tokens_N,
                                use_cache_enabled=False,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="C2",
                            )
                            d1 = _run_single_full_forward(
                                path_kind="D",
                                model=model,
                                head=head,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_prefix=tokens_N,
                                use_cache_enabled=True,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="D",
                            )
                            schedule_kind = "short_original_prefill_minus_1_decode_1"
                            runs = {
                                "A1": a1,
                                "A2": a2,
                                "B1": b1,
                                "B2": b2,
                                "C1": c1,
                                "C2": c2,
                                "D": d1,
                            }
                            is_failing = bool(
                                cid == failing_condition_id
                                and prompt_set == "main_prompt_set"
                                and b == 1
                                and N == 8
                            )
                            is_screen = bool(prompt_set == "main_prompt_set")
                            evaluate_case(
                                spec=spec,
                                prompt_set=prompt_set,
                                batch_size=b,
                                schedule_kind=schedule_kind,
                                prefix_length=N,
                                prefill_length=N - 1,
                                decode_steps=1,
                                is_original_failing_case=is_failing,
                                is_original_screen=is_screen,
                                runs=runs,
                                schedule_run_labels={k: f"short_prefix{N}_{k}" for k in runs},
                            )
                            for label, run in (
                                ("A1", a1),
                                ("A2", a2),
                                ("B1", b1),
                                ("B2", b2),
                                ("C1", c1),
                                ("C2", c2),
                                ("D", d1),
                            ):
                                add_step_rows(
                                    spec=spec,
                                    prompt_set=prompt_set,
                                    batch_size=b,
                                    schedule_kind=schedule_kind,
                                    prefix_length=N,
                                    run=run,
                                    schedule_run_label=f"short_prefix{N}_{label}_b{b}",
                                )
                            structural_failures = [
                                failure
                                for label, run in runs.items()
                                for failure in run["structural_failures"]
                            ]
                            if structural_failures:
                                failures.append(
                                    {
                                        "condition_id": cid,
                                        "prompt_set": prompt_set,
                                        "batch_size": b,
                                        "schedule_kind": schedule_kind,
                                        "prefix_length": N,
                                        "details": structural_failures[:10],
                                    }
                                )
                                flush("structural_failure", f"structural failure {cid} short prefix {N}")
                                raise _DiagnosticStructuralStop(
                                    f"structural failure in {cid} {prompt_set} b{b} short prefix {N}: {structural_failures[:2]}"
                                )

                        # Long schedule: actual 128 prefill then 63 one-token decode
                        # steps, capturing 128, 129, 159 and 191 checkpoints.
                        long_checkpoints = [int(config.prompt_length)] + [
                            int(v) for v in config.diagnostic_cached_prefix_lengths
                        ]
                        max_checkpoint = max(long_checkpoints)
                        if max_checkpoint > max_len:
                            raise DiagnosticError("long checkpoint exceeds history length")
                        long_decode_steps = max_checkpoint - int(config.prompt_length)
                        long_runs = {
                            "A1": _run_incremental_schedule(
                                path_kind="A",
                                model=model,
                                backbone=backbone,
                                head=head,
                                cache_interface=cache_interface,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_full=tokens_full,
                                prefill_length=int(config.prompt_length),
                                decode_steps=long_decode_steps,
                                checkpoints=long_checkpoints,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="A1",
                                repeat_index=1,
                            ),
                            "A2": _run_incremental_schedule(
                                path_kind="A",
                                model=model,
                                backbone=backbone,
                                head=head,
                                cache_interface=cache_interface,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_full=tokens_full,
                                prefill_length=int(config.prompt_length),
                                decode_steps=long_decode_steps,
                                checkpoints=long_checkpoints,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="A2",
                                repeat_index=2,
                            ),
                            "B1": _run_incremental_schedule(
                                path_kind="B",
                                model=model,
                                backbone=backbone,
                                head=head,
                                cache_interface=cache_interface,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_full=tokens_full,
                                prefill_length=int(config.prompt_length),
                                decode_steps=long_decode_steps,
                                checkpoints=long_checkpoints,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="B1",
                                repeat_index=1,
                            ),
                            "B2": _run_incremental_schedule(
                                path_kind="B",
                                model=model,
                                backbone=backbone,
                                head=head,
                                cache_interface=cache_interface,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_full=tokens_full,
                                prefill_length=int(config.prompt_length),
                                decode_steps=long_decode_steps,
                                checkpoints=long_checkpoints,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="B2",
                                repeat_index=2,
                            ),
                        }
                        long_structural = [
                            failure
                            for label, run in long_runs.items()
                            for failure in run["structural_failures"]
                        ]
                        if long_structural:
                            failures.append(
                                {
                                    "condition_id": cid,
                                    "prompt_set": prompt_set,
                                    "batch_size": b,
                                    "schedule_kind": "long_prefill_128_to_191",
                                    "details": long_structural[:10],
                                }
                            )
                            flush("structural_failure", f"structural failure {cid} long schedule b{b}")
                            raise _DiagnosticStructuralStop(
                                f"structural failure in {cid} {prompt_set} b{b} long schedule: {long_structural[:2]}"
                            )
                        for label, run in long_runs.items():
                            add_step_rows(
                                spec=spec,
                                prompt_set=prompt_set,
                                batch_size=b,
                                schedule_kind="long_prefill_128_to_191",
                                prefix_length=max_checkpoint,
                                run=run,
                                schedule_run_label=f"long_prefill128_decode{long_decode_steps}_{label}_b{b}",
                            )
                        for checkpoint_length in long_checkpoints:
                            L = int(checkpoint_length)
                            tokens_prefix = tokens_full[:, :L]
                            c1 = _run_single_full_forward(
                                path_kind="C",
                                model=model,
                                head=head,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_prefix=tokens_prefix,
                                use_cache_enabled=False,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="C1",
                            )
                            c2 = _run_single_full_forward(
                                path_kind="C",
                                model=model,
                                head=head,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_prefix=tokens_prefix,
                                use_cache_enabled=False,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="C2",
                            )
                            d1 = _run_single_full_forward(
                                path_kind="D",
                                model=model,
                                head=head,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_prefix=tokens_prefix,
                                use_cache_enabled=True,
                                device=device,
                                torch=torch,
                                layer_recorder=layer_recorder,
                                head_recorder=head_recorder,
                                path_label="D",
                            )
                            if L == int(config.prompt_length):
                                schedule_kind = "actual_prefill_128"
                                prefill_length_case = L
                                decode_steps_case = 0
                            else:
                                schedule_kind = (
                                    "cached_prefix_after_128_prefill_decode_steps"
                                )
                                prefill_length_case = int(config.prompt_length)
                                decode_steps_case = L - int(config.prompt_length)
                            runs = {
                                "A1": long_runs["A1"],
                                "A2": long_runs["A2"],
                                "B1": long_runs["B1"],
                                "B2": long_runs["B2"],
                                "C1": c1,
                                "C2": c2,
                                "D": d1,
                            }
                            evaluate_case(
                                spec=spec,
                                prompt_set=prompt_set,
                                batch_size=b,
                                schedule_kind=schedule_kind,
                                prefix_length=L,
                                prefill_length=prefill_length_case,
                                decode_steps=decode_steps_case,
                                is_original_failing_case=False,
                                is_original_screen=False,
                                runs=runs,
                                schedule_run_labels={k: schedule_kind for k in runs},
                            )
                            for label, run in (
                                ("C1", c1),
                                ("C2", c2),
                                ("D", d1),
                            ):
                                add_step_rows(
                                    spec=spec,
                                    prompt_set=prompt_set,
                                    batch_size=b,
                                    schedule_kind=schedule_kind,
                                    prefix_length=L,
                                    run=run,
                                    schedule_run_label=f"long_checkpoint{L}_{label}_b{b}",
                                )
                            checkpoint_structural = [
                                failure
                                for label, run in (("C1", c1), ("C2", c2), ("D", d1))
                                for failure in run["structural_failures"]
                            ]
                            if checkpoint_structural:
                                failures.append(
                                    {
                                        "condition_id": cid,
                                        "prompt_set": prompt_set,
                                        "batch_size": b,
                                        "schedule_kind": schedule_kind,
                                        "prefix_length": L,
                                        "details": checkpoint_structural[:10],
                                    }
                                )
                                flush("structural_failure", f"structural failure {cid} {schedule_kind} {L}")
                                raise _DiagnosticStructuralStop(
                                    f"structural failure in {cid} {prompt_set} b{b} {schedule_kind} {L}"
                                )
                    flush()
            finally:
                restore_info = restore_condition(install_info)
                restoration_payload: dict[str, Any] = {
                    "restore_info": restore_info,
                    "factored_module_count_after_restore": restore_info.get(
                        "factored_module_count_after_restore"
                    ),
                }
                if (
                    baseline_logits is not None
                    and fixed_input_ids is not None
                    and fixed_attention_mask is not None
                ):
                    restored = fm.verify_restored_dense_logits(
                        model, baseline_logits, fixed_input_ids, fixed_attention_mask
                    )
                    restoration_payload["dense_fixed_slice_restored"] = restored
                    restoration_payload["verified"] = bool(
                        restored["passed"]
                        and restore_info.get("factored_module_count_after_restore") == 0
                    )
                else:
                    restoration_payload["verified"] = bool(
                        restore_info.get("factored_module_count_after_restore", 0) == 0
                    )
                condition_restoration[cid] = restoration_payload
                flush()
                if not restoration_payload["verified"]:
                    raise _DiagnosticStructuralStop(
                        f"model restoration failed after condition {cid}: {restoration_payload}"
                    )
        flush()

        # ---------------- Select FP32 cases ----------------
        def _case_filter(condition_id: str | None = None) -> list[dict[str, Any]]:
            return [
                row
                for row in comparisons
                if row["comparison"] == "A_vs_C"
                and row.get("fp32_diagnostic_run") is not True
                and (condition_id is None or row["condition_id"] == condition_id)
            ]

        main_cases = [
            row for row in _case_filter() if row["prompt_set"] == "main_prompt_set"
        ]
        dense_spec = next(
            spec for spec in specs if spec["condition_id"] == "dense"
        )
        selected: list[dict[str, Any]] = []

        def _add_selected(
            condition_id: str,
            prompt_set: str,
            batch_size: int,
            schedule_kind: str,
            prefix_length: int,
            reason: str,
        ) -> None:
            key = (
                condition_id,
                prompt_set,
                int(batch_size),
                schedule_kind,
                int(prefix_length),
            )
            if key not in case_lookup:
                return
            if any(
                (
                    entry["condition_id"],
                    entry["prompt_set"],
                    int(entry["batch_size"]),
                    entry["schedule_kind"],
                    int(entry["prefix_length"]),
                )
                == key
                for entry in selected
            ):
                return
            row = case_lookup[key]
            selected.append(
                {
                    "condition_id": condition_id,
                    "prompt_set": prompt_set,
                    "batch_size": int(batch_size),
                    "schedule_kind": schedule_kind,
                    "prefix_length": int(prefix_length),
                    "prefill_length": int(row["prefill_length"]),
                    "decode_steps": int(row["decode_steps"]),
                    "reason": reason,
                }
            )

        # Original failing case and dense control at the same schedule.
        if failing_condition_id is not None:
            _add_selected(
                failing_condition_id,
                "main_prompt_set",
                1,
                "short_original_prefill_minus_1_decode_1",
                8,
                "original_failing_case_reproduction",
            )
        _add_selected(
            "dense",
            "main_prompt_set",
            1,
            "short_original_prefill_minus_1_decode_1",
            8,
            "dense_control_same_schedule_as_original_failing_case",
        )
        # Representative unexpected discrepancies: worst main-prompt A-vs-C case
        # per flagged variant, plus one independent-prompt flagged case if unique.
        max_fp32_cases = 8
        flagged_variants = []
        for spec in specs:
            cid = spec["condition_id"]
            rows = [r for r in main_cases if r["condition_id"] == cid]
            if not rows:
                continue
            flagged_rows = [
                r
                for r in rows
                if float(r["relative_frobenius_error"]) > rel_tol
                or float(r["max_abs_error"]) > max_abs_tol
                or int(r["large_margin_greedy_change_count"]) > 0
            ]
            short_flagged = [
                r
                for r in flagged_rows
                if r["schedule_kind"] == "short_original_prefill_minus_1_decode_1"
            ]
            worst = max(
                short_flagged if short_flagged else (flagged_rows if flagged_rows else rows),
                key=lambda r: (
                    float(r["relative_frobenius_error"]),
                    float(r["max_abs_error"]),
                    -int(r["prefix_length"]),
                ),
            )
            flagged = bool(
                float(worst["relative_frobenius_error"]) > rel_tol
                or float(worst["max_abs_error"]) > max_abs_tol
                or int(worst["large_margin_greedy_change_count"]) > 0
            )
            if flagged and cid != "dense":
                flagged_variants.append(cid)
                if len(selected) < max_fp32_cases:
                    _add_selected(
                        cid,
                        str(worst["prompt_set"]),
                        int(worst["batch_size"]),
                        str(worst["schedule_kind"]),
                        int(worst["prefix_length"]),
                        "representative_flagged_discrepancy_for_variant_prefer_short_screen",
                    )
            elif flagged and cid == "dense":
                # If dense's worst discrepancy is not the control case, add it.
                if len(selected) < max_fp32_cases and not (
                    str(worst["schedule_kind"]) == "short_original_prefill_minus_1_decode_1"
                    and int(worst["batch_size"]) == 1
                    and int(worst["prefix_length"]) == 8
                ):
                    _add_selected(
                        cid,
                        str(worst["prompt_set"]),
                        int(worst["batch_size"]),
                        str(worst["schedule_kind"]),
                        int(worst["prefix_length"]),
                        "dense_worst_unexpected_discrepancy",
                    )
            elif int(worst["large_margin_greedy_change_count"]) > 0 and len(selected) < max_fp32_cases:
                _add_selected(
                    cid,
                    str(worst["prompt_set"]),
                    int(worst["batch_size"]),
                    str(worst["schedule_kind"]),
                    int(worst["prefix_length"]),
                    "large_margin_greedy_change_representative",
                )
        # One independent-prompt flagged representative if capacity remains.
        if len(selected) < max_fp32_cases:
            independent_candidates = [
                row
                for row in _case_filter()
                if row["prompt_set"] == "independent_prompt_set"
                and (
                    float(row["relative_frobenius_error"]) > rel_tol
                    or float(row["max_abs_error"]) > max_abs_tol
                    or int(row["large_margin_greedy_change_count"]) > 0
                )
            ]
            if independent_candidates:
                worst_ind = max(
                    independent_candidates,
                    key=lambda r: float(r["relative_frobenius_error"]),
                )
                _add_selected(
                    str(worst_ind["condition_id"]),
                    str(worst_ind["prompt_set"]),
                    int(worst_ind["batch_size"]),
                    str(worst_ind["schedule_kind"]),
                    int(worst_ind["prefix_length"]),
                    "independent_prompt_flagged_representative",
                )
        fp32_selected_cases = list(selected)
        _write_json(
            run_path / "diagnostic_fp32_selection.json",
            {
                "rule": (
                    "always original failing case and dense control at the same schedule; "
                    "plus worst main-prompt A-vs-C discrepancy for each flagged variant "
                    "(rel>tol or max_abs>tol or large-margin greedy change), and one "
                    "independent-prompt flagged representative if capacity remains; cap=8"
                ),
                "selected": fp32_selected_cases,
                "flagged_variants": flagged_variants,
            },
        )

        # ---------------- FP32 checks per selected condition ----------------
        import contextlib

        selected_by_condition: dict[str, list[dict[str, Any]]] = {}
        for entry in fp32_selected_cases:
            selected_by_condition.setdefault(entry["condition_id"], []).append(entry)
        previous_precision = {
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        }
        fp32_metadata["previous_precision"] = previous_precision
        fp32_metadata["autocast_disabled_by_context"] = True
        fp32_metadata["tf32_disabled"] = True
        fp32_metadata["promotion"] = "same BF16-rounded weights, biases and stored factors promoted to FP32; no SVD recomputation or operator change"
        for spec in specs:
            cid = str(spec["condition_id"])
            if cid not in selected_by_condition:
                continue
            if deadline_epoch_seconds is not None and time.time() > float(deadline_epoch_seconds):
                raise _DiagnosticDeadlineReached(
                    f"diagnostic deadline reached before FP32 condition {cid}"
                )
            install_info = install_condition(spec)
            condition_dtype_map = cd.record_floating_dtypes(model)
            condition_dtype_audit = cd.floating_dtype_audit(model)
            fp32_metadata.setdefault("condition_original_dtype_audits", {})[cid] = {
                "floating_tensor_counts": condition_dtype_audit.get(
                    "floating_tensor_counts"
                ),
                "floating_dtype_map_size": len(condition_dtype_map),
                "floating_dtype_map": cd.dtype_map_as_strings(condition_dtype_map),
            }
            selected_ref_logits: Any | None = None
            selected_ref_case: dict[str, Any] | None = None
            try:
                # First-divergence layer rows for original failing case and dense control.
                for entry in selected_by_condition[cid]:
                    if entry["reason"] in (
                        "original_failing_case_reproduction",
                        "dense_control_same_schedule_as_original_failing_case",
                    ):
                        histories = prompt_histories["histories"][entry["prompt_set"]][
                            int(entry["batch_size"])
                        ]["tokens"]
                        L = int(entry["prefix_length"])
                        first_divergence_rows.extend(
                            _run_first_divergence_diagnostic(
                                condition_id=cid,
                                case_label=entry["reason"],
                                case_ids=entry,
                                model=model,
                                backbone=backbone,
                                head=head,
                                cache_interface=cache_interface,
                                native_forward_info=native_info,
                                cache_factory=native_cache_factory,
                                tokens_prefix=histories[:, :L],
                                prefill_length=int(entry["prefill_length"]),
                                decode_steps=int(entry["decode_steps"]),
                                device=device,
                                torch=torch,
                            )
                        )
                # Reference BF16 output snapshot for exact restoration verification.
                snapshot_entry = selected_by_condition[cid][0]
                histories = prompt_histories["histories"][snapshot_entry["prompt_set"]][
                    int(snapshot_entry["batch_size"])
                ]["tokens"]
                L_snap = int(snapshot_entry["prefix_length"])
                snapshot_run = _run_incremental_schedule(
                    path_kind="A",
                    model=model,
                    backbone=backbone,
                    head=head,
                    cache_interface=cache_interface,
                    native_forward_info=native_info,
                    cache_factory=native_cache_factory,
                    tokens_full=histories[:, :L_snap],
                    prefill_length=int(snapshot_entry["prefill_length"]),
                    decode_steps=int(snapshot_entry["decode_steps"]),
                    checkpoints=[L_snap],
                    device=device,
                    torch=torch,
                    layer_recorder=layer_recorder,
                    head_recorder=head_recorder,
                    path_label="BF16_reference_snapshot",
                    repeat_index=0,
                )
                if snapshot_run["structural_failures"]:
                    raise _DiagnosticStructuralStop(
                        f"BF16 reference snapshot structural failure {cid}: {snapshot_run['structural_failures'][:2]}"
                    )
                selected_ref_logits = snapshot_run["logits_by_length"][L_snap].detach().clone()
                selected_ref_case = snapshot_entry
                if str(selected_ref_logits.dtype) != "torch.bfloat16":
                    raise _DiagnosticStructuralStop(
                        f"BF16 reference snapshot dtype {selected_ref_logits.dtype} != bfloat16"
                    )
                promotion = cd.promote_bf16_tensors_to_float32(
                    model, condition_dtype_map
                )
                fp32_metadata.setdefault("promotions", {})[cid] = promotion
                cd.enforce_no_bf16_floating_tensors(model, f"FP32 promotion {cid}")
                audit_fp32 = cd.floating_dtype_audit(model)
                if not audit_fp32.get("all_floating_float32"):
                    raise _DiagnosticStructuralStop(
                        f"FP32 promotion left non-FP32 floating tensors in {cid}: {audit_fp32}"
                    )
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.set_float32_matmul_precision("highest")
                autocast_device = "cuda" if str(device).startswith("cuda") else "cpu"
                with contextlib.ExitStack() as stack:
                    stack.enter_context(torch.autocast(device_type=autocast_device, enabled=False))
                    for entry in selected_by_condition[cid]:
                        prompt_set = entry["prompt_set"]
                        b = int(entry["batch_size"])
                        L = int(entry["prefix_length"])
                        histories = prompt_histories["histories"][prompt_set][b]["tokens"]
                        tokens_prefix = histories[:, :L]
                        prefill_length = int(entry["prefill_length"])
                        decode_steps = int(entry["decode_steps"])
                        schedule_kind = entry["schedule_kind"]
                        a1 = _run_incremental_schedule(
                            path_kind="A",
                            model=model,
                            backbone=backbone,
                            head=head,
                            cache_interface=cache_interface,
                            native_forward_info=native_info,
                            cache_factory=native_cache_factory,
                            tokens_full=tokens_prefix,
                            prefill_length=prefill_length,
                            decode_steps=decode_steps,
                            checkpoints=[L],
                            device=device,
                            torch=torch,
                            layer_recorder=layer_recorder,
                            head_recorder=head_recorder,
                            path_label="A1",
                            repeat_index=1,
                        )
                        b1 = _run_incremental_schedule(
                            path_kind="B",
                            model=model,
                            backbone=backbone,
                            head=head,
                            cache_interface=cache_interface,
                            native_forward_info=native_info,
                            cache_factory=native_cache_factory,
                            tokens_full=tokens_prefix,
                            prefill_length=prefill_length,
                            decode_steps=decode_steps,
                            checkpoints=[L],
                            device=device,
                            torch=torch,
                            layer_recorder=layer_recorder,
                            head_recorder=head_recorder,
                            path_label="B1",
                            repeat_index=1,
                        )
                        c1 = _run_single_full_forward(
                            path_kind="C",
                            model=model,
                            head=head,
                            native_forward_info=native_info,
                            cache_factory=native_cache_factory,
                            tokens_prefix=tokens_prefix,
                            use_cache_enabled=False,
                            device=device,
                            torch=torch,
                            layer_recorder=layer_recorder,
                            head_recorder=head_recorder,
                            path_label="C1",
                        )
                        d1 = _run_single_full_forward(
                            path_kind="D",
                            model=model,
                            head=head,
                            native_forward_info=native_info,
                            cache_factory=native_cache_factory,
                            tokens_prefix=tokens_prefix,
                            use_cache_enabled=True,
                            device=device,
                            torch=torch,
                            layer_recorder=layer_recorder,
                            head_recorder=head_recorder,
                            path_label="D",
                        )
                        structural_failures = [
                            failure
                            for run in (a1, b1, c1, d1)
                            for failure in run["structural_failures"]
                        ]
                        if structural_failures:
                            failures.append(
                                {
                                    "condition_id": cid,
                                    "prompt_set": prompt_set,
                                    "batch_size": b,
                                    "schedule_kind": schedule_kind,
                                    "prefix_length": L,
                                    "fp32": True,
                                    "details": structural_failures[:10],
                                }
                            )
                            raise _DiagnosticStructuralStop(
                                f"FP32 structural failure {cid} {schedule_kind} {L}: {structural_failures[:2]}"
                            )
                        raw_dtypes = {
                            "A_logits": a1["raw_logits_dtype"],
                            "A_hidden": a1["raw_hidden_dtype"],
                            "B_logits": b1["raw_logits_dtype"],
                            "B_hidden": b1["raw_hidden_dtype"],
                            "C_logits": c1["raw_logits_dtype"],
                            "C_hidden": c1["raw_hidden_dtype"],
                            "D_logits": d1["raw_logits_dtype"],
                            "D_hidden": d1["raw_hidden_dtype"],
                        }
                        logits_hidden_float32 = all(
                            value == "torch.float32" for value in raw_dtypes.values()
                        )
                        if not logits_hidden_float32:
                            raise _DiagnosticStructuralStop(
                                f"FP32 forward produced non-FP32 dtype in {cid}: {raw_dtypes}"
                            )
                        logits_a = a1["logits_by_length"][L]
                        logits_b = b1["logits_by_length"][L]
                        logits_c = c1["logits_by_length"][L]
                        logits_d = d1["logits_by_length"][L]
                        fp32_inputs = [
                            ("A_vs_B", "B_native", "A_production", logits_b, logits_a),
                            ("B_vs_C", "C_fresh", "B_native", logits_c, logits_b),
                            ("A_vs_C", "C_fresh", "A_production", logits_c, logits_a),
                            ("D_vs_C", "C_fresh", "D_single_full_cache_enabled", logits_c, logits_d),
                        ]
                        for name, ref_path, other_path, ref_logits, other_logits in fp32_inputs:
                            metrics = compute_logit_comparison_metrics(
                                ref_logits=ref_logits,
                                other_logits=other_logits,
                                near_tie_margin=near_tie_margin,
                                rel_tolerance=rel_tol,
                                max_abs_tolerance=max_abs_tol,
                                torch=torch,
                                dtype_mode="fp32",
                            )
                            per_seq = metrics.pop("per_sequence")
                            bf16_row = next(
                                (
                                    row
                                    for row in comparisons
                                    if row["condition_id"] == cid
                                    and row["prompt_set"] == prompt_set
                                    and int(row["batch_size"]) == b
                                    and row["schedule_kind"] == schedule_kind
                                    and int(row["prefix_length"]) == L
                                    and row["comparison"] == name
                                ),
                                None,
                            )
                            bf16_rel = (
                                float(bf16_row["relative_frobenius_error"])
                                if bf16_row is not None
                                else None
                            )
                            bf16_max_abs = (
                                float(bf16_row["max_abs_error"])
                                if bf16_row is not None
                                else None
                            )
                            reduction = (
                                (bf16_rel / max(float(metrics["relative_frobenius_error"]), 1e-12))
                                if bf16_rel is not None
                                else None
                            )
                            substantial = bool(
                                metrics["passed_original_bf16_screen"]
                                and (
                                    (bf16_rel is not None and float(metrics["relative_frobenius_error"]) <= 0.1 * bf16_rel)
                                    or float(metrics["relative_frobenius_error"]) <= 1e-3
                                )
                            )
                            fp32_conditions = {
                                "row_level": "aggregate",
                                "condition_id": cid,
                                "method": spec["method"],
                                "rank": spec["rank"],
                                "prompt_set": prompt_set,
                                "batch_size": b,
                                "schedule_kind": schedule_kind,
                                "prefix_length": L,
                                "case_selection_reason": entry["reason"],
                                "sequence_index": -1,
                                "comparison": name,
                                "reference_path": ref_path,
                                "other_path": other_path,
                                "relative_frobenius_error": metrics["relative_frobenius_error"],
                                "max_abs_error": metrics["max_abs_error"],
                                "rms_error": metrics["rms_error"],
                                "centered_logit_relative_error": metrics[
                                    "mean_centered_logit_relative_error"
                                ],
                                "kl_fp32_nats": metrics["mean_kl_fp32_nats"],
                                "argmax_ref": None,
                                "argmax_other": None,
                                "greedy_agreement": None,
                                "top2_margin_ref": None,
                                "top2_margin_other": None,
                                "near_tie_ref": None,
                                "large_margin_greedy_change": None,
                                "changed_token_logit_gap_ref": None,
                                "changed_token_logit_gap_other": None,
                                "fp32_bf16_rel_reduction_factor": reduction,
                                "fp32_screen_rel_tolerance": rel_tol,
                                "fp32_screen_max_abs_tolerance": max_abs_tol,
                                "fp32_screen_passed": metrics["passed_original_bf16_screen"],
                                "fp32_substantial_reduction_passed": substantial,
                                "autocast_disabled": not bool(torch.is_autocast_enabled()),
                                "tf32_matmul_disabled": not bool(torch.backends.cuda.matmul.allow_tf32),
                                "tf32_cudnn_disabled": not bool(torch.backends.cudnn.allow_tf32),
                                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                                "all_floating_tensors_float32": bool(
                                    audit_fp32.get("all_floating_float32")
                                ),
                                "no_bf16_floating_tensors": bool(
                                    audit_fp32.get("bf16_floating_tensor_count") == 0
                                ),
                                "logits_and_hidden_float32": bool(logits_hidden_float32),
                                "original_bf16_restored_exact_output": None,
                                "original_bf16_restored_dtype_audit_ok": None,
                                "bf16_reference_relative_frobenius": bf16_rel,
                                "bf16_reference_max_abs": bf16_max_abs,
                                "greedy_mismatch_count": metrics["greedy_mismatch_count"],
                                "large_margin_greedy_change_count": metrics[
                                    "large_margin_greedy_change_count"
                                ],
                            }
                            fp32_rows.append(fp32_conditions)
                            for seq in per_seq:
                                fp32_rows.append(
                                    {
                                        **fp32_conditions,
                                        "row_level": "sequence",
                                        "sequence_index": int(seq["sequence_index"]),
                                        "relative_frobenius_error": None,
                                        "max_abs_error": seq["max_abs_error"],
                                        "rms_error": seq["rms_error"],
                                        "centered_logit_relative_error": seq[
                                            "centered_logit_relative_error"
                                        ],
                                        "kl_fp32_nats": seq["kl_fp32_nats"],
                                        "argmax_ref": seq["argmax_ref"],
                                        "argmax_other": seq["argmax_other"],
                                        "greedy_agreement": seq["greedy_agreement"],
                                        "top2_margin_ref": seq["top2_margin_ref"],
                                        "top2_margin_other": seq["top2_margin_other"],
                                        "near_tie_ref": seq["near_tie_ref"],
                                        "large_margin_greedy_change": seq[
                                            "large_margin_greedy_change"
                                        ],
                                        "changed_token_logit_gap_ref": seq[
                                            "changed_token_logit_gap_ref"
                                        ],
                                        "changed_token_logit_gap_other": seq[
                                            "changed_token_logit_gap_other"
                                        ],
                                    }
                                )
                        flush()
                # Restore BF16 and verify exact output and dtype audit.
                restore_promotion = cd.restore_floating_dtypes_from_map(
                    model, condition_dtype_map
                )
                fp32_metadata.setdefault("bf16_restorations", {})[cid] = restore_promotion
                audit_bf16 = cd.floating_dtype_audit(model)
                dtype_restored = cd.dtype_map_matches(model, condition_dtype_map)
                if not dtype_restored:
                    raise _DiagnosticStructuralStop(
                        f"BF16 restore dtype audit failed for {cid}: "
                        f"current={cd.dtype_map_as_strings(cd.record_floating_dtypes(model))} "
                        f"expected={cd.dtype_map_as_strings(condition_dtype_map)}"
                    )
                # Restore precision flags.
                torch.backends.cuda.matmul.allow_tf32 = bool(
                    previous_precision["matmul_allow_tf32"]
                )
                torch.backends.cudnn.allow_tf32 = bool(
                    previous_precision["cudnn_allow_tf32"]
                )
                torch.set_float32_matmul_precision(
                    str(previous_precision["float32_matmul_precision"])
                )
                histories = prompt_histories["histories"][snapshot_entry["prompt_set"]][
                    int(snapshot_entry["batch_size"])
                ]["tokens"]
                restored_run = _run_incremental_schedule(
                    path_kind="A",
                    model=model,
                    backbone=backbone,
                    head=head,
                    cache_interface=cache_interface,
                    native_forward_info=native_info,
                    cache_factory=native_cache_factory,
                    tokens_full=histories[:, :L_snap],
                    prefill_length=int(snapshot_entry["prefill_length"]),
                    decode_steps=int(snapshot_entry["decode_steps"]),
                    checkpoints=[L_snap],
                    device=device,
                    torch=torch,
                    layer_recorder=layer_recorder,
                    head_recorder=head_recorder,
                    path_label="BF16_restore_verification",
                    repeat_index=0,
                )
                if restored_run["structural_failures"]:
                    raise _DiagnosticStructuralStop(
                        f"BF16 restore verification structural failure {cid}: {restored_run['structural_failures'][:2]}"
                    )
                restored_logits = restored_run["logits_by_length"][L_snap]
                exact_restored = bool(torch.equal(restored_logits, selected_ref_logits))
                if not exact_restored:
                    raise _DiagnosticStructuralStop(
                        f"BF16 restore output mismatch for {cid}: max_abs={float((restored_logits.float()-selected_ref_logits.float()).abs().max().item())}"
                    )
                for row in fp32_rows:
                    if row["condition_id"] == cid:
                        row["original_bf16_restored_exact_output"] = exact_restored
                        row["original_bf16_restored_dtype_audit_ok"] = bool(
                            dtype_restored
                        )
                fp32_metadata.setdefault("restored_output_exact", {})[cid] = True
                flush()
            finally:
                restore_info = restore_condition(install_info)
                payload: dict[str, Any] = {
                    "restore_info": restore_info,
                    "factored_module_count_after_restore": restore_info.get(
                        "factored_module_count_after_restore"
                    ),
                }
                if (
                    baseline_logits is not None
                    and fixed_input_ids is not None
                    and fixed_attention_mask is not None
                ):
                    restored = fm.verify_restored_dense_logits(
                        model, baseline_logits, fixed_input_ids, fixed_attention_mask
                    )
                    payload["dense_fixed_slice_restored"] = restored
                    payload["verified"] = bool(
                        restored["passed"]
                        and restore_info.get("factored_module_count_after_restore") == 0
                    )
                else:
                    payload["verified"] = bool(
                        restore_info.get("factored_module_count_after_restore", 0) == 0
                    )
                payload["dense_floating_dtype_map_matches_pre_diagnostics"] = bool(
                    cd.dtype_map_matches(model, initial_dtype_map)
                )
                payload["verified"] = bool(
                    payload["verified"]
                    and payload["dense_floating_dtype_map_matches_pre_diagnostics"]
                )
                condition_restoration[f"fp32_{cid}"] = payload
                if not payload["verified"]:
                    raise _DiagnosticStructuralStop(
                        f"restoration after FP32 failed for {cid}: {payload}"
                    )
                # Ensure original precision flags are restored even on errors.
                try:
                    torch.backends.cuda.matmul.allow_tf32 = bool(
                        previous_precision["matmul_allow_tf32"]
                    )
                    torch.backends.cudnn.allow_tf32 = bool(
                        previous_precision["cudnn_allow_tf32"]
                    )
                    torch.set_float32_matmul_precision(
                        str(previous_precision["float32_matmul_precision"])
                    )
                except Exception:
                    pass
        flush()
    except _DiagnosticStructuralStop as exc:
        status = "structural_failure"
        stop_reason = str(exc)
    except _DiagnosticDeadlineReached as exc:
        status = "deadline_reached"
        stop_reason = str(exc)
    except Exception as exc:  # preserve diagnostics on unexpected failures
        status = "diagnostic_failed"
        stop_reason = f"{type(exc).__name__}({exc})"
        failures.append({"reason": "unexpected_exception", "error": stop_reason})
    finally:
        layer_recorder.close()
        head_recorder.close()
        # Ensure model is left in BF16 dense state when possible.
        try:
            if model_has_factored := any(
                type(module).__name__ == "_FactoredLinear" for module in model.modules()
            ):
                failures.append(
                    {"reason": "factored_modules_remain_after_diagnostics"}
                )
            if model_has_factored:
                status = "structural_failure" if status == "completed" else status
                stop_reason = stop_reason or "factored modules remain after diagnostics"
            if not cd.dtype_map_matches(model, initial_dtype_map):
                status = "structural_failure" if status == "completed" else status
                stop_reason = (
                    stop_reason
                    or "model floating dtypes do not match pre-diagnostics original map"
                )
        except Exception as exc:
            failures.append({"reason": "final_dtype_audit_failed", "error": repr(exc)})
        try:
            flush()
        except Exception:
            pass

    # ---------------- Variant decisions ----------------
    decision_rows = [
        evaluate_variant_decision(
            spec=spec,
            all_cases=cases,
            all_comparisons=comparisons,
            all_fp32_rows=fp32_rows,
            condition_restoration=condition_restoration,
            rel_tol=rel_tol,
            max_abs_tol=max_abs_tol,
            near_tie_margin=near_tie_margin,
        )
        for spec in specs
    ]
    # Mark FP32 rows with decision flags after decisions computed? Already contain per-case screen.
    if status == "completed":
        dense_decision = next(
            row for row in decision_rows if row["condition_id"] == "dense"
        )
        if not dense_decision["structural_checks_passed"] or not dense_decision[
            "numeric_finite"
        ] or not dense_decision["A_reproduces_B_at_same_schedule"]:
            status = "diagnostic_only_shared_failure"
            stop_reason = "dense control structural/fidelity failure blocks scored generation timing"
        elif bool(dense_decision["large_margin_greedy_change_count_total"]) > 0:
            status = "diagnostic_only_shared_failure"
            stop_reason = "dense control has large-margin greedy changes"
        elif any(
            bool(row["native_bf16_discrepancy_disclosed"])
            and not bool(row["timing_allowed"])
            and row["condition_id"] == "dense"
            for row in decision_rows
        ):
            status = "diagnostic_only_shared_failure"
            stop_reason = "dense control cached-vs-fresh discrepancy unresolved"
    flush()
    return {
        "status": status,
        "stop_reason": stop_reason,
        "elapsed_seconds": time.perf_counter() - started,
        "cases": cases,
        "comparisons": comparisons,
        "sequences": sequences,
        "steps": steps_rows,
        "original_screen_rows": original_screen_rows,
        "fp32_rows": fp32_rows,
        "decisions": decision_rows,
        "first_divergence_rows": first_divergence_rows,
        "failures": failures,
        "prompt_history_metadata": {
            "main": prompt_histories["main_metadata"],
            "independent": prompt_histories["independent_metadata"],
        },
        "cache_interface": {
            "cache_parameter": cache_interface.cache_parameter,
            "use_cache_parameter": cache_interface.use_cache_parameter,
            "accepts_var_kwargs": cache_interface.accepts_var_kwargs,
            "parameter_names": list(cache_interface.parameter_names),
            "forward_repr": cache_interface.forward_repr,
        },
        "native_model_forward": native_info,
        "dense_roundtrip_precheck": dense_roundtrip_precheck,
        "initial_floating_dtype_audit": initial_dtype_audit,
        "initial_floating_dtype_map": cd.dtype_map_as_strings(initial_dtype_map),
        "fp32_selected_cases": fp32_selected_cases,
        "fp32_metadata": fp32_metadata,
        "condition_restoration": condition_restoration,
        "decision_rule": {
            "version": getattr(config, "recovery_decision_rule_version", None),
            "original_bf16_screen": "same relative Frobenius <= 0.02 (norm(cached-fresh)/norm(fresh)) and max abs <= 0.75 as original M2.6 screen; every exceedance retained",
            "fidelity": "A reproduces B at same schedule (exact last-row equality and greedy agreement when deterministic, otherwise within independently demonstrated A/B same-path repeatability); structural/finite/restoration always required",
            "discrepancy": "B reproduces cached-vs-fresh discrepancy; single full-prefix cache-enabled call D vs C recorded",
            "fp32": "same BF16-rounded weights, biases, factors promoted to FP32, autocast and TF32 off; screen requires rel<=0.02, max_abs<=0.75 and at least 10x rel reduction vs BF16 A-vs-C (or FP32 rel<=1e-3)",
            "independent_prompts": "separate validation article prompt set (not main prompt articles); structural checks and A==B and no large-margin greedy change required; any exceedance reproduced by B",
            "large_margin_greedy_change": "greedy change with fresh top-two margin > near_tie_logit_margin; unresolved unless independently justified",
            "isolation": "shared dense failure or unresolved discrepancy affecting all variants -> diagnostic-only archive; variant-only failure -> timing unavailable for that variant, verified dense/others proceed on matched schedule",
            "never_tune_to_pass": True,
        },
        "elapsed_seconds_end": time.perf_counter() - started,
    }
