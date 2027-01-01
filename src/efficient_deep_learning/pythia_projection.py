"""Single-projection Pythia-1B low-rank pilot (provider-independent).

Heavy dependencies (PyTorch, transformers, datasets, huggingface_hub) are
imported lazily inside the functions that need them. The module separates pure
sampling/planning helpers from numerical analysis and remote orchestration.

Scope: zero-based block 8 MLP expansion projection (before GELU) of
EleutherAI/pythia-1b; train-only activation second moment; validation-only
operator diagnostics; no end-to-end quality, NLL sweep, full-model replacement
or inference timing claims.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from .benchmark_results import create_run_directory, write_json

MODEL_ID = "EleutherAI/pythia-1b"
TOKENIZER_ID = "EleutherAI/pythia-1b"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG_NAME = "wikitext-2-raw-v1"
TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validation"
DEFAULT_BLOCK_INDEX = 8
DEFAULT_IN_FEATURES = 2048
DEFAULT_OUT_FEATURES = 8192
DEFAULT_TRAIN_ROWS = 32768
DEFAULT_VALIDATION_ROWS = 4096
DEFAULT_WINDOW_TOKENS = 512
DEFAULT_SEED = 2027
DEFAULT_RANKS = (512, 768, 1024, 1280, 1536)
DEFAULT_BF16_RANKS = (1024, 1536)
DEFAULT_ALPHA = 1e-3
DEFAULT_BATCH_WINDOWS = 4
DEFAULT_CAPTURE_SLICE_ROWS = 64
DEFAULT_CPU_THREADS = 2
DEFAULT_CPU_SVD_TIME_BOUND_SECONDS = 60.0
DEFAULT_LOAD_DTYPE = "bfloat16"
DEFAULT_DEVICE = "cuda"
MODEL_MODULE_SUFFIX = "mlp.dense_h_to_4h"

# Tolerances for numerical identity checks (recorded in metadata).
ENERGY_IDENTITY_REL_TOL = 1e-3
ENERGY_IDENTITY_ABS_TOL = 1e-6
WEIGHTED_OPTIMALITY_REL_TOL = 1e-3
WEIGHTED_OPTIMALITY_ABS_TOL = 1e-6


class PythiaProjectionError(RuntimeError):
    """Raised with explicit context for pilot configuration/numerical failures."""


@dataclass(frozen=True)
class PythiaProjectionConfig:
    model_id: str = MODEL_ID
    tokenizer_id: str = TOKENIZER_ID
    dataset_id: str = DATASET_ID
    dataset_config_name: str = DATASET_CONFIG_NAME
    model_revision: str | None = None
    tokenizer_revision: str | None = None
    dataset_revision: str | None = None
    block_index: int = DEFAULT_BLOCK_INDEX
    layer_indices: tuple[int, ...] | None = None
    expected_in_features: int = DEFAULT_IN_FEATURES
    expected_out_features: int = DEFAULT_OUT_FEATURES
    train_split: str = TRAIN_SPLIT
    validation_split: str = VALIDATION_SPLIT
    train_rows: int = DEFAULT_TRAIN_ROWS
    validation_rows: int = DEFAULT_VALIDATION_ROWS
    window_tokens: int = DEFAULT_WINDOW_TOKENS
    seed: int = DEFAULT_SEED
    ranks: tuple[int, ...] = DEFAULT_RANKS
    bf16_ranks: tuple[int, ...] = DEFAULT_BF16_RANKS
    alpha: float = DEFAULT_ALPHA
    batch_windows: int = DEFAULT_BATCH_WINDOWS
    capture_slice_rows: int = DEFAULT_CAPTURE_SLICE_ROWS
    cpu_threads: int = DEFAULT_CPU_THREADS
    cpu_svd_time_bound_seconds: float = DEFAULT_CPU_SVD_TIME_BOUND_SECONDS
    load_dtype: str = DEFAULT_LOAD_DTYPE
    device: str = DEFAULT_DEVICE

    def __post_init__(self) -> None:
        for name in ("block_index", "expected_in_features", "expected_out_features", "train_rows", "validation_rows", "window_tokens", "batch_windows", "capture_slice_rows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
            if name == "block_index" and value < 0:
                raise ValueError("block_index must be nonnegative")
            if name != "block_index" and value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.layer_indices is not None:
            normalized_layers: list[int] = []
            for index in self.layer_indices:
                if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                    raise ValueError(f"layer index must be a nonnegative integer, got {index!r}")
                if index in normalized_layers:
                    raise ValueError(f"duplicate layer index {index}")
                normalized_layers.append(index)
            if not normalized_layers:
                raise ValueError("layer_indices must be non-empty when supplied")
            object.__setattr__(self, "layer_indices", tuple(normalized_layers))
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if self.train_split == self.validation_split:
            raise ValueError("train_split and validation_split must be disjoint")
        for split_name in (self.train_split, self.validation_split):
            if not isinstance(split_name, str) or not split_name or split_name == "test":
                raise ValueError("train/validation splits must be non-empty and must not be the test split")
        if not self.ranks:
            raise ValueError("ranks must be non-empty")
        normalized_ranks: list[int] = []
        for rank in self.ranks:
            if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
                raise ValueError(f"rank must be a positive integer, got {rank!r}")
            if rank in normalized_ranks:
                raise ValueError(f"duplicate rank {rank}")
            normalized_ranks.append(rank)
        object.__setattr__(self, "ranks", tuple(normalized_ranks))
        for rank in self.bf16_ranks:
            if rank not in self.ranks:
                raise ValueError(f"bf16 rank {rank} must be included in ranks")
        if not self.bf16_ranks:
            raise ValueError("bf16_ranks must be non-empty")
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
            raise ValueError("alpha must be a finite nonnegative number")
        if not math.isfinite(float(self.alpha)) or float(self.alpha) < 0.0:
            raise ValueError("alpha must be a finite nonnegative number")
        if isinstance(self.cpu_threads, bool) or not isinstance(self.cpu_threads, int) or not (1 <= self.cpu_threads <= 2):
            raise ValueError("cpu_threads must be 1 or 2 to bound local CPU work")
        if isinstance(self.cpu_svd_time_bound_seconds, bool) or not isinstance(self.cpu_svd_time_bound_seconds, (int, float)):
            raise ValueError("cpu_svd_time_bound_seconds must be a number")
        if not math.isfinite(float(self.cpu_svd_time_bound_seconds)) or float(self.cpu_svd_time_bound_seconds) < 0.0:
            raise ValueError("cpu_svd_time_bound_seconds must be finite and nonnegative")
        if self.load_dtype not in ("bfloat16",):
            raise ValueError("load_dtype must be 'bfloat16' for this pilot")
        if not self.model_id or not self.tokenizer_id or not self.dataset_id or not self.dataset_config_name:
            raise ValueError("model/tokenizer/dataset identifiers must be non-empty")

    @property
    def module_name_suffix(self) -> str:
        return f"layers.{self.block_index}.{MODEL_MODULE_SUFFIX}"

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ranks"] = list(self.ranks)
        payload["bf16_ranks"] = list(self.bf16_ranks)
        payload["layer_indices"] = list(self.layer_indices) if self.layer_indices is not None else None
        payload["module_name_suffix"] = self.module_name_suffix
        return payload


# ---------------------------------------------------------------------------
# Pure document/window/sampling policy (no torch, tokenizer or network)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArticleDocument:
    article_id: str
    article_index: int
    title: str
    text: str


@dataclass(frozen=True)
class TokenWindow:
    document_index: int
    start: int
    end: int
    token_ids: tuple[int, ...]
    article_id: str = ""

    @property
    def length(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True)
class WindowPolicy:
    window_tokens: int
    seed: int
    train_rows: int
    validation_rows: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "document_boundary_policy": (
                "raw Wikitext lines are grouped by top-level article titles only; whitespace and "
                "compact heading forms are recognized by counting leading/trailing '=' tokens "
                "(level 1 = top-level article title, level 2/3+ = section/subsection headings); "
                "blank lines are preserved as paragraph breaks inside the article and internal "
                "headings remain in the article text; each article gets a stable identifier "
                "derived from its normalized title (with a duplicate-title occurrence suffix); "
                "tokenization uses add_special_tokens=False"
            ),
            "window_policy": (
                "each tokenized article is split into non-overlapping contiguous windows of "
                "at most window_tokens tokens; no window crosses an article boundary; windows "
                "are selected without replacement; if the final selected window exceeds the "
                "remaining row target, only its prefix is kept; positions are never double-counted. "
                "This window rule is for the projection pilot only and is not the default for later NLL scoring."
            ),
            "mask_policy": (
                "selected windows are padded on the right to window_tokens with pad_token_id; "
                "attention_mask/eligible-row mask is true only for actual document tokens; "
                "all padding positions are excluded from the moment, target counts and metrics"
            ),
            "sampling_policy": (
                "deterministic random.Random(f'{seed}:{role}') permutation of the non-overlapping "
                "window pool; per-role seeds derived from the recorded base seed; train and "
                "validation use separate dataset splits and separate window pools"
            ),
            "seed": self.seed,
            "train_sampling_key": f"{self.seed}:train",
            "validation_sampling_key": f"{self.seed}:validation",
            "window_tokens": self.window_tokens,
            "train_row_target": self.train_rows,
            "validation_row_target": self.validation_rows,
        }


def _parse_wiki_heading(line: str) -> tuple[int, str] | None:
    """Parse a wiki heading line into (level, title) or return None.

    Handles spaced forms ("= Article =", "= = Section = =", "= = = Sub = = =")
    and compact forms ("=Article=", "==Section==", "===Sub===") by counting
    leading/trailing '=' tokens while ignoring surrounding spaces.
    """
    stripped = line.strip()
    if len(stripped) < 2 or not stripped.startswith("=") or not stripped.endswith("="):
        return None
    leading = 0
    index = 0
    while index < len(stripped) and stripped[index] in "= \t":
        if stripped[index] == "=":
            leading += 1
        index += 1
    trailing = 0
    end = len(stripped) - 1
    while end >= index and stripped[end] in "= \t":
        if stripped[end] == "=":
            trailing += 1
        end -= 1
    if leading == 0 or trailing == 0 or leading != trailing or index > end:
        return None
    title = stripped[index : end + 1].strip()
    if not title:
        return None
    return leading, title


def _stable_article_id(title: str, occurrence: int) -> str:
    normalized = " ".join(title.strip().casefold().split())
    if not normalized:
        base = "wikitext2:preamble"
    else:
        digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]
        base = f"wikitext2:{digest}"
    return base if occurrence <= 1 else f"{base}:{occurrence}"


def iter_wikitext_articles(rows: Iterable[Mapping[str, Any]]) -> Iterator[ArticleDocument]:
    """Yield articles split only at top-level article titles (heading level 1).

    Section/subsection headings (level >=2) and blank-line paragraph breaks
    remain inside the current article. Title-less preamble text, if present,
    becomes a preamble article with a stable identifier.
    """
    buffer: list[str] = []
    current_title = ""
    current_article_id = _stable_article_id("", 1)
    article_index = 0
    title_occurrences: dict[str, int] = {}

    def flush() -> Iterator[ArticleDocument]:
        nonlocal buffer, article_index
        if not buffer:
            return
        text = "\n".join(buffer).strip("\n")
        buffer = []
        if not text.strip():
            return
        document = ArticleDocument(
            article_id=current_article_id,
            article_index=article_index,
            title=current_title,
            text=text,
        )
        article_index += 1
        yield document

    for row in rows:
        text = row.get("text", "")
        if not isinstance(text, str):
            raise ValueError("dataset rows must provide a text string")
        if not text.strip():
            if buffer and buffer[-1] != "":
                buffer.append("")
            continue
        for line in text.splitlines():
            parsed = _parse_wiki_heading(line)
            if parsed is not None and parsed[0] == 1:
                yield from flush()
                current_title = parsed[1]
                normalized = " ".join(current_title.strip().casefold().split())
                occurrence = title_occurrences.get(normalized, 0) + 1
                title_occurrences[normalized] = occurrence
                current_article_id = _stable_article_id(current_title, occurrence)
                buffer = [line.strip()]
                continue
            if not line.strip():
                if buffer and buffer[-1] != "":
                    buffer.append("")
            else:
                buffer.append(line.strip())
    yield from flush()


def iter_wikitext_documents(rows: Iterable[Mapping[str, Any]]) -> Iterator[tuple[int, str]]:
    """Backward-compatible (article_index, text) view of :func:`iter_wikitext_articles`."""
    for article in iter_wikitext_articles(rows):
        yield article.article_index, article.text


def build_non_overlapping_window_pool(
    tokenized_documents: Iterable[Sequence[int]],
    window_tokens: int,
    *,
    article_ids: Sequence[str] | None = None,
) -> list[TokenWindow]:
    """Split each tokenized article into non-overlapping windows <= window_tokens."""
    if isinstance(window_tokens, bool) or not isinstance(window_tokens, int) or window_tokens <= 0:
        raise ValueError("window_tokens must be a positive integer")
    documents = list(tokenized_documents)
    if article_ids is None:
        ids = [f"article-{index:04d}" for index in range(len(documents))]
    else:
        ids = [str(value) for value in article_ids]
        if len(ids) != len(documents):
            raise ValueError("article_ids length must match tokenized_documents")
    windows: list[TokenWindow] = []
    for doc_index, tokens in enumerate(documents):
        if len(tokens) == 0:
            continue
        for start in range(0, len(tokens), window_tokens):
            chunk = tuple(int(token) for token in tokens[start : start + window_tokens])
            if chunk:
                windows.append(
                    TokenWindow(
                        document_index=doc_index,
                        start=start,
                        end=start + len(chunk),
                        token_ids=chunk,
                        article_id=ids[doc_index],
                    )
                )
    return windows


def sample_windows(
    windows: Sequence[TokenWindow],
    *,
    target_rows: int,
    seed: int,
    role: str,
) -> list[TokenWindow]:
    """Deterministically select non-overlapping windows to exactly target_rows rows."""
    if isinstance(target_rows, bool) or not isinstance(target_rows, int) or target_rows <= 0:
        raise ValueError("target_rows must be a positive integer")
    if not windows:
        raise ValueError("window pool is empty")
    total_rows = sum(window.length for window in windows)
    if total_rows < target_rows:
        raise ValueError(
            f"requested {target_rows} eligible rows for role {role!r}, but only {total_rows} available"
        )
    indices = list(range(len(windows)))
    rng = random.Random(f"{seed}:{role}")
    rng.shuffle(indices)
    selected: list[TokenWindow] = []
    remaining = target_rows
    for index in indices:
        if remaining == 0:
            break
        window = windows[index]
        take = min(remaining, window.length)
        selected.append(
            TokenWindow(
                document_index=window.document_index,
                start=window.start,
                end=window.start + take,
                token_ids=window.token_ids[:take],
                article_id=window.article_id,
            )
        )
        remaining -= take
    if remaining != 0:
        raise RuntimeError("deterministic window selection did not reach target rows")
    assert sum(window.length for window in selected) == target_rows
    return selected


def validate_window_selection(
    windows: Sequence[TokenWindow], *, target_rows: int | None = None
) -> dict[str, int]:
    """Assert no duplicate/overlapping positions and return compact counts."""
    seen_documents: dict[int, list[tuple[int, int]]] = {}
    total = 0
    for window in windows:
        if window.end - window.start != len(window.token_ids) or window.length <= 0:
            raise ValueError("invalid window token span")
        seen_documents.setdefault(window.document_index, []).append((window.start, window.end))
        total += window.length
    for document_index, intervals in seen_documents.items():
        ordered = sorted(intervals)
        for previous, current in zip(ordered, ordered[1:]):
            if current[0] < previous[1]:
                raise ValueError(
                    f"overlapping window positions in document {document_index}: {previous} and {current}"
                )
    if target_rows is not None and total != target_rows:
        raise ValueError(f"selected rows {total} != target {target_rows}")
    article_ids = sorted(
        {window.article_id or f"doc-{window.document_index:04d}" for window in windows}
    )
    lengths = [window.length for window in windows]
    return {
        "windows": len(windows),
        "eligible_rows": total,
        "articles_touched": len(article_ids),
        "documents_touched": len(seen_documents),
        "window_length_min": min(lengths) if lengths else 0,
        "window_length_max": max(lengths) if lengths else 0,
        "window_length_mean": (sum(lengths) / len(lengths)) if lengths else 0.0,
        "sampled_article_ids": article_ids,
    }


def count_window_pool(tokenized_documents: Sequence[Sequence[int]]) -> dict[str, int]:
    return {
        "documents": len(tokenized_documents),
        "tokens": sum(len(tokens) for tokens in tokenized_documents),
    }


# ---------------------------------------------------------------------------
# Revision resolution and lazy data/model loading
# ---------------------------------------------------------------------------


def _resolve_repo_sha(api: Any, repo_id: str, revision: str, *, kind: str) -> str:
    try:
        if kind == "model":
            info = api.model_info(repo_id, revision=revision)
        elif kind == "dataset":
            info = api.dataset_info(repo_id, revision=revision)
        else:
            raise ValueError(f"unknown revision kind {kind!r}")
    except Exception as exc:  # keep provider API errors explicit
        raise PythiaProjectionError(
            f"failed to resolve {kind} revision for {repo_id!r} at {revision!r}: {exc}"
        ) from exc
    sha = getattr(info, "sha", None)
    if sha is None and isinstance(info, Mapping):
        sha = info.get("sha")
    if not isinstance(sha, str) or not sha:
        raise PythiaProjectionError(f"upstream {kind} revision response had no commit sha for {repo_id!r}")
    return sha


def resolve_revisions(config: PythiaProjectionConfig, *, api: Any = None) -> dict[str, Any]:
    """Resolve exact commit SHAs for model, tokenizer and dataset revisions."""
    if api is None:
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:  # pragma: no cover - remote extra
            raise PythiaProjectionError(
                "huggingface_hub is required to resolve model/dataset revisions"
            ) from exc
        api = HfApi()
    model_requested = config.model_revision or "main"
    dataset_requested = config.dataset_revision or "main"
    model_sha = _resolve_repo_sha(api, config.model_id, model_requested, kind="model")
    if config.tokenizer_id == config.model_id:
        if config.tokenizer_revision is not None and config.tokenizer_revision != model_requested:
            raise PythiaProjectionError(
                "tokenizer_revision must match model_revision when tokenizer and checkpoint share the same Pythia repository"
            )
        tokenizer_requested = model_requested
        tokenizer_sha = model_sha
    else:
        tokenizer_requested = config.tokenizer_revision or "main"
        tokenizer_sha = _resolve_repo_sha(api, config.tokenizer_id, tokenizer_requested, kind="model")
    dataset_sha = _resolve_repo_sha(api, config.dataset_id, dataset_requested, kind="dataset")
    return {
        "model": {
            "repo_id": config.model_id,
            "requested_revision": model_requested,
            "resolved_revision": model_sha,
        },
        "tokenizer": {
            "repo_id": config.tokenizer_id,
            "requested_revision": tokenizer_requested,
            "resolved_revision": tokenizer_sha,
        },
        "dataset": {
            "repo_id": config.dataset_id,
            "config_name": config.dataset_config_name,
            "requested_revision": dataset_requested,
            "resolved_revision": dataset_sha,
        },
    }


def load_tokenizer_reference(config: PythiaProjectionConfig, revisions: Mapping[str, Any]) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - remote extra
        raise PythiaProjectionError("transformers is required for the Pythia pilot") from exc
    tokenizer_info = revisions["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_info["repo_id"], revision=tokenizer_info["resolved_revision"]
    )
    return tokenizer


def _select_split_parquet_files(
    repo_files: Sequence[str], config_name: str, split_name: str
) -> list[str]:
    """Select only split-specific Parquet files for one requested split."""
    prefix = f"{config_name}/{split_name}"
    selected: list[str] = []
    for path in sorted(repo_files):
        if not path.startswith(prefix) or not path.endswith(".parquet"):
            continue
        remainder = path[len(prefix) :]
        if remainder == ".parquet" or (remainder and remainder[0] in "-_"):
            selected.append(path)
    if not selected:
        raise PythiaProjectionError(
            f"no parquet shards found for split {split_name!r} under {config_name}/"
        )
    return selected


def load_dataset_splits(
    config: PythiaProjectionConfig,
    revisions: Mapping[str, Any],
    *,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    hub_api: Any = None,
    download_fn: Callable[..., Any] | None = None,
    parquet_loader: Callable[[Mapping[str, Sequence[str]]], Any] | None = None,
) -> tuple[dict[str, Iterable[Mapping[str, Any]]], dict[str, Any]]:
    """Load only configured train/validation splits; never download test."""
    dataset_info = revisions["dataset"]
    requested = (config.train_split, config.validation_split)
    if dataset_loader is not None:
        splits = {
            split_name: dataset_loader(
                dataset_info["repo_id"],
                dataset_info["config_name"],
                split=split_name,
                revision=dataset_info["resolved_revision"],
            )
            for split_name in requested
        }
        return splits, {
            "mode": "injected_dataset_loader",
            "dataset_repo_id": dataset_info["repo_id"],
            "config_name": dataset_info["config_name"],
            "revision": dataset_info["resolved_revision"],
            "splits_loaded": list(requested),
            "test_split_loaded": False,
            "selected_relative_files": {},
        }
    huggingface_hub = None
    datasets_module = None
    if hub_api is None or download_fn is None:
        try:
            import huggingface_hub as _hf
        except ImportError as exc:  # pragma: no cover - remote extra
            raise PythiaProjectionError(
                "huggingface_hub is required for explicit split parquet selection"
            ) from exc
        huggingface_hub = _hf
    if parquet_loader is None:
        try:
            import datasets as _datasets
        except ImportError as exc:  # pragma: no cover - remote extra
            raise PythiaProjectionError("datasets is required to load parquet splits") from exc
        datasets_module = _datasets
    api = hub_api if hub_api is not None else huggingface_hub.HfApi()
    download = download_fn if download_fn is not None else huggingface_hub.hf_hub_download
    try:
        repo_files = list(
            api.list_repo_files(
                dataset_info["repo_id"],
                repo_type="dataset",
                revision=dataset_info["resolved_revision"],
            )
        )
    except Exception as exc:
        raise PythiaProjectionError(
            f"failed to list dataset files for explicit split selection: {exc}"
        ) from exc
    selected_files = {
        split_name: _select_split_parquet_files(
            repo_files, config.dataset_config_name, split_name
        )
        for split_name in requested
    }
    # Ensure no unrequested/test file is intentionally selected.
    for split_name, files in selected_files.items():
        if split_name not in requested:
            raise PythiaProjectionError("unrequested split selected")
    downloaded_paths: dict[str, list[str]] = {}
    try:
        for split_name in requested:
            downloaded_paths[split_name] = [
                str(
                    download(
                        repo_id=dataset_info["repo_id"],
                        filename=filename,
                        repo_type="dataset",
                        revision=dataset_info["resolved_revision"],
                    )
                )
                for filename in selected_files[split_name]
            ]
    except Exception as exc:
        raise PythiaProjectionError(
            f"failed to download split-specific parquet files: {exc}"
        ) from exc
    data_files = {
        split_name: downloaded_paths[split_name] for split_name in requested
    }
    if parquet_loader is None:
        def _default_loader(files: Mapping[str, Sequence[str]]):
            return datasets_module.load_dataset("parquet", data_files=dict(files))

        loader = _default_loader
    else:
        loader = parquet_loader
    loaded = loader(data_files)
    splits = {split_name: loaded[split_name] for split_name in requested}
    ignored_test_files = [
        path
        for path in repo_files
        if path.startswith(f"{config.dataset_config_name}/test")
        and path.endswith(".parquet")
    ]
    return splits, {
        "mode": "explicit_split_parquet",
        "dataset_repo_id": dataset_info["repo_id"],
        "config_name": dataset_info["config_name"],
        "revision": dataset_info["resolved_revision"],
        "splits_loaded": list(requested),
        "test_split_loaded": False,
        "selected_relative_files": selected_files,
        "repo_parquet_files_ignored_count": len(ignored_test_files),
        "note": "only split-specific Parquet shards for configured train/validation splits are downloaded; test files are never downloaded, read or scored",
    }


def tokenize_and_window_split(
    rows: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    window_tokens: int,
) -> tuple[list[TokenWindow], dict[str, Any]]:
    """Tokenize top-level articles and build non-overlapping article windows."""
    articles = list(iter_wikitext_articles(rows))
    tokenized_docs: list[list[int]] = []
    article_ids: list[str] = []
    empty_articles = 0
    for article in articles:
        encoded = tokenizer.encode(article.text, add_special_tokens=False)
        if not encoded:
            empty_articles += 1
            continue
        tokenized_docs.append([int(token) for token in encoded])
        article_ids.append(article.article_id)
    windows = build_non_overlapping_window_pool(
        tokenized_docs, window_tokens, article_ids=article_ids
    )
    lengths = [window.length for window in windows]
    counts = {
        "articles": len(articles),
        "tokenized_articles": len(tokenized_docs),
        "empty_tokenized_articles": empty_articles,
        "token_count": sum(len(tokens) for tokens in tokenized_docs),
        "window_count": len(windows),
        "window_rows_available": sum(window.length for window in windows),
        "window_length_min": min(lengths) if lengths else 0,
        "window_length_max": max(lengths) if lengths else 0,
        "window_length_mean": (sum(lengths) / len(lengths)) if lengths else 0.0,
    }
    return windows, counts


def prepare_sampled_windows(
    config: PythiaProjectionConfig,
    tokenizer: Any,
    *,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    revisions: Mapping[str, Any] | None = None,
    preloaded_splits: Mapping[str, Iterable[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Load train/validation splits, build non-overlapping windows and sample exact counts."""
    if preloaded_splits is not None:
        splits = preloaded_splits
        dataset_loading = {
            "mode": "preloaded_splits",
            "splits_loaded": [config.train_split, config.validation_split],
            "test_split_loaded": False,
        }
    else:
        if revisions is None:
            raise ValueError("revisions are required when preloaded_splits is not supplied")
        splits, dataset_loading = load_dataset_splits(
            config, revisions, dataset_loader=dataset_loader
        )
    train_pool, train_counts = tokenize_and_window_split(
        splits[config.train_split], tokenizer, window_tokens=config.window_tokens
    )
    validation_pool, validation_counts = tokenize_and_window_split(
        splits[config.validation_split], tokenizer, window_tokens=config.window_tokens
    )
    train_windows = sample_windows(
        train_pool, target_rows=config.train_rows, seed=config.seed, role="train"
    )
    validation_windows = sample_windows(
        validation_pool,
        target_rows=config.validation_rows,
        seed=config.seed,
        role="validation",
    )
    train_meta = validate_window_selection(train_windows, target_rows=config.train_rows)
    validation_meta = validate_window_selection(
        validation_windows, target_rows=config.validation_rows
    )
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is None:
        raise PythiaProjectionError("tokenizer has neither pad_token_id nor eos_token_id")
    return {
        "train_windows": train_windows,
        "validation_windows": validation_windows,
        "train_pool_counts": train_counts,
        "validation_pool_counts": validation_counts,
        "train_selection": train_meta,
        "validation_selection": validation_meta,
        "pad_token_id": int(pad_token_id),
        "pad_token_source": "pad_token_id"
        if getattr(tokenizer, "pad_token_id", None) is not None
        else "eos_token_id",
        "splits_loaded": [config.train_split, config.validation_split],
        "test_split_loaded": False,
        "dataset_loading": dataset_loading,
        "window_policy": WindowPolicy(
            window_tokens=config.window_tokens,
            seed=config.seed,
            train_rows=config.train_rows,
            validation_rows=config.validation_rows,
        ).as_dict(),
    }


# ---------------------------------------------------------------------------
# Target module verification, scoped hooks and capture
# ---------------------------------------------------------------------------


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional extra
        raise RuntimeError(
            "PyTorch is required for the Pythia projection pilot. "
            "Install optional dependencies with `uv sync --extra benchmark`."
        ) from exc
    return torch


def _layer_list(model: Any) -> Any:
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise PythiaProjectionError("could not locate transformer layers on reference model")


def locate_dense_expansion_module(
    model: Any,
    config: PythiaProjectionConfig,
    *,
    expected_module_suffix: str | None = None,
) -> dict[str, Any]:
    """Resolve and verify block-8 MLP expansion module, shape and bias."""
    torch = _torch()
    layers = _layer_list(model)
    if config.block_index >= len(layers):
        raise PythiaProjectionError(
            f"block_index {config.block_index} out of range for {len(layers)} layers"
        )
    layer = layers[config.block_index]
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        raise PythiaProjectionError(f"block {config.block_index} has no mlp submodule")
    target = getattr(mlp, "dense_h_to_4h", None)
    if target is None:
        raise PythiaProjectionError(
            f"block {config.block_index} mlp has no dense_h_to_4h expansion module"
        )
    if not isinstance(target, torch.nn.Linear):
        raise PythiaProjectionError("target dense_h_to_4h is not a torch.nn.Linear module")
    if target.in_features != config.expected_in_features or target.out_features != config.expected_out_features:
        raise PythiaProjectionError(
            "target expansion shape mismatch: expected "
            f"({config.expected_in_features}, {config.expected_out_features}), got "
            f"({target.in_features}, {target.out_features})"
        )
    if tuple(target.weight.shape) != (config.expected_out_features, config.expected_in_features):
        raise PythiaProjectionError(
            f"target stored weight shape mismatch: {tuple(target.weight.shape)}"
        )
    if target.bias is None:
        raise PythiaProjectionError("target dense expansion has no bias; expected original bias")
    if tuple(target.bias.shape) != (config.expected_out_features,):
        raise PythiaProjectionError(f"target bias shape mismatch: {tuple(target.bias.shape)}")
    module_name = None
    for name, module in model.named_modules():
        if module is target:
            module_name = name
            break
    if module_name is None:
        raise PythiaProjectionError("target module not found in model.named_modules()")
    suffix = expected_module_suffix or config.module_name_suffix
    if not (module_name == suffix or module_name.endswith(suffix)):
        raise PythiaProjectionError(
            f"target module name {module_name!r} does not match expected suffix {suffix!r}"
        )
    if hasattr(model, "config"):
        cfg = model.config
        hidden = getattr(cfg, "hidden_size", None)
        intermediate = getattr(cfg, "intermediate_size", None)
        num_layers = getattr(cfg, "num_hidden_layers", None)
        if hidden is not None and int(hidden) != config.expected_in_features:
            raise PythiaProjectionError(f"model config hidden_size mismatch: {hidden}")
        if intermediate is not None and int(intermediate) != config.expected_out_features:
            raise PythiaProjectionError(f"model config intermediate_size mismatch: {intermediate}")
        if num_layers is not None and config.block_index >= int(num_layers):
            raise PythiaProjectionError("block_index out of range for model config")
    return {
        "module_name": module_name,
        "layer_index": config.block_index,
        "layer_class": type(layer).__name__,
        "mlp_class": type(mlp).__name__,
        "module_class": type(target).__name__,
        "in_features": int(target.in_features),
        "out_features": int(target.out_features),
        "stored_weight_shape": list(target.weight.shape),
        "math_weight_shape": [int(target.in_features), int(target.out_features)],
        "bias_present": True,
        "bias_shape": list(target.bias.shape),
        "weight_dtype": str(target.weight.dtype),
        "bias_dtype": str(target.bias.dtype),
        "weight_device": str(target.weight.device),
        "parameters_trainable": bool(target.weight.requires_grad or target.bias.requires_grad),
        "module": target,
    }


def module_forward_pre_hook_count(module: Any) -> int:
    return len(getattr(module, "_forward_pre_hooks", {}))


class scoped_forward_pre_hook:
    """Context manager registering a forward pre-hook and always removing it."""

    def __init__(self, module: Any, callback: Callable[[Any, tuple[Any, ...]], None]) -> None:
        self.module = module
        self.callback = callback
        self._handle: Any = None

    def __enter__(self) -> "scoped_forward_pre_hook":
        def _hook(module: Any, args: tuple[Any, ...]) -> None:
            self.callback(module, args)

        self._handle = self.module.register_forward_pre_hook(_hook)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class _CaptureComplete(Exception):
    """Internal control-flow signal to stop a backbone forward after block-8 capture."""


def accumulate_train_moment_via_hook(
    *,
    model_forward: Callable[[Any, Any], Any],
    target_module: Any,
    batches: Sequence[Mapping[str, Any]],
    device: str,
    in_features: int,
    dtype: Any = None,
    stop_forward_after_capture: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Stream train inputs through a scoped hook into the M2.1 moment accumulator."""
    from .low_rank import InputMomentAccumulator

    torch = _torch()
    accumulator = InputMomentAccumulator(
        in_features,
        dtype=torch.float32 if dtype is None else dtype,
        device=device,
    )
    state: dict[str, Any] = {"mask": None, "batches": 0, "captured": 0}

    def pre_hook(_module: Any, args: tuple[Any, ...]) -> None:
        if not args or not torch.is_tensor(args[0]):
            raise PythiaProjectionError("dense expansion hook did not receive an input tensor")
        mask = state["mask"]
        if mask is None:
            raise PythiaProjectionError("dense expansion hook fired without an active batch mask")
        accumulator.update(args[0], mask)
        state["captured"] += 1
        if stop_forward_after_capture:
            raise _CaptureComplete()

    with torch.inference_mode():
        with scoped_forward_pre_hook(target_module, pre_hook):
            for batch in batches:
                input_ids = batch["input_ids"].to(device=device)
                attention_mask = batch["attention_mask"].to(device=device)
                state["mask"] = attention_mask.bool()
                before_captured = state["captured"]
                try:
                    output = model_forward(input_ids, attention_mask)
                    del output
                except _CaptureComplete:
                    pass
                if state["captured"] == before_captured:
                    state["mask"] = None
                    raise PythiaProjectionError("target expansion hook did not fire during model forward")
                state["mask"] = None
                state["batches"] += 1
    if module_forward_pre_hook_count(target_module) != 0:
        raise PythiaProjectionError("forward pre-hook was not removed after train capture")
    return accumulator, {
        "batches": int(state["batches"]),
        "eligible_rows": int(accumulator.eligible_rows),
        "hook_count_after": module_forward_pre_hook_count(target_module),
        "moment_dtype": str(accumulator.dtype),
        "moment_device": str(accumulator.device),
        "forward_stopped_after_block8_capture": bool(stop_forward_after_capture),
    }


def capture_validation_inputs_via_hook(
    *,
    model_forward: Callable[[Any, Any], Any],
    target_module: Any,
    batches: Sequence[Mapping[str, Any]],
    device: str,
    expected_rows: int | None = None,
    stop_forward_after_capture: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Capture only eligible validation inputs into memory (no activation dump)."""
    torch = _torch()
    chunks: list[Any] = []
    state: dict[str, Any] = {"mask": None, "batches": 0, "captured": 0}

    def pre_hook(_module: Any, args: tuple[Any, ...]) -> None:
        if not args or not torch.is_tensor(args[0]):
            raise PythiaProjectionError("dense expansion hook did not receive an input tensor")
        mask = state["mask"]
        if mask is None:
            raise PythiaProjectionError("dense expansion hook fired without an active batch mask")
        input_tensor = args[0]
        if tuple(mask.shape) != tuple(input_tensor.shape[:-1]):
            raise PythiaProjectionError("validation mask shape does not match captured input")
        chunks.append(input_tensor[mask].detach().clone())
        state["captured"] += 1
        if stop_forward_after_capture:
            raise _CaptureComplete()

    with torch.inference_mode():
        with scoped_forward_pre_hook(target_module, pre_hook):
            for batch in batches:
                input_ids = batch["input_ids"].to(device=device)
                attention_mask = batch["attention_mask"].to(device=device)
                state["mask"] = attention_mask.bool()
                before_captured = state["captured"]
                try:
                    output = model_forward(input_ids, attention_mask)
                    del output
                except _CaptureComplete:
                    pass
                if state["captured"] == before_captured:
                    state["mask"] = None
                    raise PythiaProjectionError("target expansion hook did not fire during validation forward")
                state["mask"] = None
                state["batches"] += 1
    if module_forward_pre_hook_count(target_module) != 0:
        raise PythiaProjectionError("forward pre-hook was not removed after validation capture")
    if not chunks:
        raise PythiaProjectionError("validation capture produced no input rows")
    captured = torch.cat(chunks, dim=0)
    if expected_rows is not None and int(captured.shape[0]) != expected_rows:
        raise PythiaProjectionError(
            f"validation capture rows {captured.shape[0]} != expected {expected_rows}"
        )
    return captured, {
        "batches": int(state["batches"]),
        "rows": int(captured.shape[0]),
        "in_features": int(captured.shape[1]),
        "dtype": str(captured.dtype),
        "device": str(captured.device),
        "hook_count_after": module_forward_pre_hook_count(target_module),
        "forward_stopped_after_block8_capture": bool(stop_forward_after_capture),
    }


def verify_dense_module_equivalence(
    target_module: Any,
    captured_input_slice: Any,
    *,
    expected_uses_bias: bool = True,
) -> dict[str, Any]:
    """Check captured input + original weight/bias reproduce dense module output."""
    torch = _torch()
    if not torch.is_tensor(captured_input_slice) or captured_input_slice.ndim != 2:
        raise PythiaProjectionError("captured input slice must be a 2D tensor")
    if int(captured_input_slice.shape[1]) != int(target_module.in_features):
        raise PythiaProjectionError("captured input slice width does not match module in_features")
    bias = target_module.bias if expected_uses_bias else None
    if expected_uses_bias and target_module.bias is None:
        raise PythiaProjectionError("expected original bias on dense module")
    if module_forward_pre_hook_count(target_module) != 0:
        raise PythiaProjectionError("module equivalence check must run outside capture hook")
    with torch.inference_mode():
        module_output = target_module(captured_input_slice)
        manual_output = torch.nn.functional.linear(
            captured_input_slice, target_module.weight, bias
        )
    if module_forward_pre_hook_count(target_module) != 0:
        raise PythiaProjectionError("module equivalence check left a forward pre-hook registered")
    if module_output.shape != manual_output.shape:
        raise PythiaProjectionError("module/manual dense output shape mismatch")
    if not bool(torch.isfinite(module_output).all().item()) or not bool(
        torch.isfinite(manual_output).all().item()
    ):
        raise PythiaProjectionError("non-finite dense module equivalence output")
    difference = module_output.float() - manual_output.float()
    max_abs = float(difference.abs().max().item())
    denom = max(float(module_output.float().norm().item()), 1e-12)
    relative_frobenius = float(difference.norm().item()) / denom
    dtype_name = str(target_module.weight.dtype)
    tolerance = {
        "torch.bfloat16": 2e-2,
        "torch.float16": 1e-2,
        "torch.float32": 1e-5,
        "torch.float64": 1e-10,
    }.get(dtype_name, 1e-4)
    passed = bool(relative_frobenius <= tolerance and math.isfinite(max_abs))
    result = {
        "rows_checked": int(captured_input_slice.shape[0]),
        "dtype": dtype_name,
        "bias_present": bool(target_module.bias is not None),
        "bias_applied": bool(bias is not None),
        "actual_dense_module_called_outside_hook": True,
        "functional_reference": "torch.nn.functional.linear with original weight and bias",
        "module_eval_mode": not bool(target_module.training),
        "inference_mode": True,
        "hook_count_during_check": 0,
        "max_abs_error": max_abs,
        "relative_frobenius_error": relative_frobenius,
        "tolerance": tolerance,
        "passed": passed,
    }
    if not passed:
        raise PythiaProjectionError(
            f"dense module equivalence check failed: relative={relative_frobenius} > {tolerance}"
        )
    return result


# ---------------------------------------------------------------------------
# CPU vs GPU economy-SVD preparation comparison
# ---------------------------------------------------------------------------


def _rss_bytes_from_rusage() -> int:
    import resource

    rss_raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB; macOS reports bytes.
    return rss_raw * 1024 if sys.platform.startswith("linux") else rss_raw


def _cpu_svd_worker(weight: Any, connection: Any, threads: int) -> None:
    import time

    import torch

    torch.set_num_threads(int(threads))
    baseline_rss = _rss_bytes_from_rusage()
    started = time.perf_counter()
    try:
        _u, s, _vh = torch.linalg.svd(weight, full_matrices=False)
        elapsed = time.perf_counter() - started
        peak_rss = _rss_bytes_from_rusage()
        payload = {
            "status": "completed",
            "elapsed_seconds": elapsed,
            "input_shape": list(weight.shape),
            "input_dtype": str(weight.dtype),
            "threads": int(threads),
            "singular_value_count": int(s.numel()),
            "singular_value_sum": float(s.sum().item()),
            "baseline_rss_bytes_before_svd": baseline_rss,
            "peak_rss_bytes": peak_rss,
            "peak_rss_increment_bytes_approx": max(0, peak_rss - baseline_rss),
            "rss_note": "RSS includes child Python/PyTorch baseline; increment is approximate max-RSS delta",
        }
    except Exception as exc:  # pragma: no cover - defensive worker
        payload = {
            "status": "failed",
            "elapsed_seconds": time.perf_counter() - started,
            "error": repr(exc),
            "threads": int(threads),
        }
    try:
        connection.send(payload)
    finally:
        connection.close()


def measure_cpu_economy_svd(
    weight_cpu: Any,
    *,
    threads: int = DEFAULT_CPU_THREADS,
    timeout_seconds: float = DEFAULT_CPU_SVD_TIME_BOUND_SECONDS,
    start_method: str | None = None,
) -> dict[str, Any]:
    """Run one bounded CPU economy SVD in a child process and report timing/memory."""
    torch = _torch()
    if not torch.is_tensor(weight_cpu):
        raise TypeError("weight_cpu must be a torch.Tensor")
    if weight_cpu.device.type != "cpu":
        raise ValueError("weight_cpu must be on CPU")
    if timeout_seconds <= 0.0:
        return {
            "status": "timeout",
            "elapsed_seconds": 0.0,
            "process_wall_seconds": 0.0,
            "timeout_seconds": float(timeout_seconds),
            "threads": int(threads),
            "input_shape": list(weight_cpu.shape),
            "input_dtype": str(weight_cpu.dtype),
            "start_method": start_method or "not_started",
        }
    start_methods = multiprocessing.get_all_start_methods()
    if start_method is None:
        # Spawn avoids fork-after-threads/CUDA hazards and matches cross-platform behavior;
        # fall back to fork only if spawn is unavailable.
        start_method = "spawn" if "spawn" in start_methods else "fork"
    if start_method == "spawn":
        # Pass via shared memory to avoid fork-after-CUDA hazards; account separately.
        share_started = time.perf_counter()
        worker_weight = weight_cpu.contiguous()
        worker_weight.share_memory_()
        sharing_seconds = time.perf_counter() - share_started
    else:
        worker_weight = weight_cpu
        sharing_seconds = 0.0
    context = multiprocessing.get_context(start_method)
    parent_conn, child_conn = context.Pipe(duplex=False)
    process = context.Process(
        target=_cpu_svd_worker, args=(worker_weight, child_conn, int(threads))
    )
    started = time.perf_counter()
    process.start()
    child_conn.close()
    process.join(float(timeout_seconds))
    wall = time.perf_counter() - started
    if process.is_alive():
        process.terminate()
        process.join(1.0)
        if process.is_alive():
            process.kill()
            process.join(1.0)
        parent_conn.close()
        return {
            "status": "timeout",
            "elapsed_seconds": wall,
            "process_wall_seconds": wall,
            "timeout_seconds": float(timeout_seconds),
            "threads": int(threads),
            "input_shape": list(weight_cpu.shape),
            "input_dtype": str(weight_cpu.dtype),
            "start_method": start_method,
            "input_sharing_seconds": sharing_seconds,
        }
    try:
        payload = parent_conn.recv() if parent_conn.poll() else {
            "status": "failed",
            "error": f"worker exited with code {process.exitcode} without result",
        }
    except EOFError:
        payload = {"status": "failed", "error": "worker closed pipe without result"}
    finally:
        parent_conn.close()
    payload["process_wall_seconds"] = wall
    payload["exitcode"] = process.exitcode
    payload["timeout_seconds"] = float(timeout_seconds)
    payload["start_method"] = start_method
    payload["input_sharing_seconds"] = sharing_seconds
    return payload


def _guarded_cpu_svd_comparison(
    weight_cpu: Any,
    *,
    threads: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Run CPU comparison without allowing timeout/child errors to block GPU results."""
    try:
        return measure_cpu_economy_svd(
            weight_cpu, threads=threads, timeout_seconds=timeout_seconds
        )
    except Exception as exc:
        return {
            "status": "failed",
            "error": repr(exc),
            "threads": int(threads),
            "timeout_seconds": float(timeout_seconds),
            "input_shape": list(weight_cpu.shape) if hasattr(weight_cpu, "shape") else None,
            "note": "CPU comparison failure is recorded; GPU path continues",
        }


def compare_economy_svd_backends(
    weight_fp32: Any,
    *,
    device: str,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    cpu_time_bound_seconds: float = DEFAULT_CPU_SVD_TIME_BOUND_SECONDS,
) -> tuple[dict[str, Any], Any]:
    """Compare one CPU and one GPU economy SVD of the same FP32 W; reuse GPU state.

    Returns ``(preparation_metadata, reusable_truncated_state)``. The CPU path
    runs in a bounded child process on a separately measured device-to-host
    copy; the GPU path is synchronized and its TruncatedSVD object is returned
    for reuse by all ranks.
    """
    from .low_rank import TruncatedSVD

    torch = _torch()
    if not torch.is_tensor(weight_fp32) or weight_fp32.ndim != 2:
        raise TypeError("weight_fp32 must be a 2D torch.Tensor")
    if str(weight_fp32.dtype) != "torch.float32":
        raise ValueError("preparation comparison requires FP32 weight")
    metadata: dict[str, Any] = {
        "scope": "one economy SVD of the same promoted FP32 W per backend; preparation only, not inference performance",
        "weight_shape": list(weight_fp32.shape),
        "weight_dtype": str(weight_fp32.dtype),
        "cpu_threads": int(cpu_threads),
        "cpu_time_bound_seconds": float(cpu_time_bound_seconds),
        "transfer": None,
        "cpu_backend": None,
        "gpu_backend": None,
        "gpu_unavailable": False,
    }
    if str(device).startswith("cuda"):
        if not bool(torch.cuda.is_available()):
            raise PythiaProjectionError("CUDA device requested but torch.cuda.is_available() is False")
        torch.cuda.synchronize()
        transfer_started = time.perf_counter()
        weight_cpu = weight_fp32.detach().to(device="cpu", dtype=torch.float32).contiguous()
        torch.cuda.synchronize()
        transfer_seconds = time.perf_counter() - transfer_started
        metadata["transfer"] = {
            "direction": "device_to_host_weight_for_cpu_comparison",
            "bytes": int(weight_cpu.numel() * weight_cpu.element_size()),
            "elapsed_seconds": transfer_seconds,
            "excluded_from_backend_timings": True,
        }
        metadata["cpu_backend"] = _guarded_cpu_svd_comparison(
            weight_cpu,
            threads=cpu_threads,
            timeout_seconds=cpu_time_bound_seconds,
        )
        if metadata["cpu_backend"].get("input_sharing_seconds"):
            metadata["transfer"]["cpu_shared_memory_setup_seconds"] = metadata["cpu_backend"][
                "input_sharing_seconds"
            ]
        del weight_cpu
        # Warm the GPU path outside the timed SVD without affecting reuse.
        warm = torch.randn(16, 16, dtype=torch.float32, device=device)
        torch.linalg.svd(warm, full_matrices=False)
        del warm
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_before = int(torch.cuda.memory_allocated())
        reserved_before = int(torch.cuda.memory_reserved())
        torch.cuda.synchronize()
        gpu_started = time.perf_counter()
        state = TruncatedSVD(weight_fp32)
        torch.cuda.synchronize()
        gpu_elapsed = time.perf_counter() - gpu_started
        peak_allocated = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
        metadata["gpu_backend"] = {
            "status": "completed",
            "elapsed_seconds": gpu_elapsed,
            "synchronization": "torch.cuda.synchronize before and after timed SVD",
            "input_shape": list(weight_fp32.shape),
            "input_dtype": str(weight_fp32.dtype),
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
            "allocated_before_bytes": allocated_before,
            "reserved_before_bytes": reserved_before,
            "peak_increment_allocated_bytes": max(0, peak_allocated - allocated_before),
            "warmup_performed_outside_timing": True,
            "reused_for_experiment": True,
        }
        return metadata, state
    # CPU-only offline path: time one in-process CPU SVD and reuse its state;
    # no GPU backend exists. Child-process timeout/error handling is exercised
    # on the CUDA path above and by the dedicated CPU helper tests.
    weight_cpu = weight_fp32.detach().to(device="cpu", dtype=torch.float32).contiguous()
    cpu_started = time.perf_counter()
    state = TruncatedSVD(weight_cpu)
    cpu_elapsed = time.perf_counter() - cpu_started
    metadata["cpu_backend"] = {
        "status": "completed",
        "mode": "in_process_cpu_only_fixture",
        "elapsed_seconds": cpu_elapsed,
        "threads": int(cpu_threads),
        "input_shape": list(weight_cpu.shape),
        "input_dtype": str(weight_cpu.dtype),
        "reused_for_experiment": True,
        "note": "CPU-only offline path; child-process timeout handling applies when CUDA comparison runs",
    }
    metadata["gpu_backend"] = {"status": "not_run", "reason": "device is CPU"}
    metadata["gpu_unavailable"] = True
    return metadata, state


# ---------------------------------------------------------------------------
# Numerical analysis (FP32 metrics and BF16 execution diagnostics)
# ---------------------------------------------------------------------------


def _chunked_output_squared_norm(
    *, weight_fp32: Any, inputs_fp32: Any, chunk_rows: int | None = None
) -> float:
    """Return sum||X W||_F^2 over rows using FP64 scalar reductions."""
    torch = _torch()
    rows = int(inputs_fp32.shape[0])
    chunk = int(chunk_rows or min(rows, max(1, 1024)))
    total = 0.0
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        output = inputs_fp32[start:end] @ weight_fp32
        total += float(torch.sum(output.double().square()).item())
    return total


def _chunked_residual_relative_squared_output_error(
    *,
    residual: Any,
    inputs_fp32: Any,
    dense_denominator_squared: float,
    chunk_rows: int | None = None,
) -> dict[str, float]:
    """Return sum||X residual||^2 and its ratio to the dense output energy."""
    torch = _torch()
    if residual.ndim != 2 or residual.shape[0] != inputs_fp32.shape[1]:
        raise ValueError("residual input width and inputs feature width mismatch")
    rows = int(inputs_fp32.shape[0])
    chunk = int(chunk_rows or min(rows, max(1, 1024)))
    numerator = 0.0
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        output = inputs_fp32[start:end] @ residual
        numerator += float(torch.sum(output.double().square()).item())
    return {
        "numerator_squared": numerator,
        "denominator_squared": dense_denominator_squared,
        "relative_squared_error": numerator / dense_denominator_squared
        if dense_denominator_squared > 0.0
        else math.nan,
    }


def _validate_moment_conditioning(
    moment_fp32: Any, *, trace_over_k: float, regularization: float
) -> dict[str, Any]:
    torch = _torch()
    if not torch.isfinite(moment_fp32).all().item():
        raise PythiaProjectionError("train second moment contains non-finite values")
    symmetry_error = float(torch.max(torch.abs(moment_fp32 - moment_fp32.T)).item())
    symmetry_tolerance = 1e-5 * max(1.0, float(torch.max(torch.abs(moment_fp32)).item()))
    if symmetry_error > symmetry_tolerance:
        raise PythiaProjectionError(
            f"train second moment is not symmetric within tolerance: {symmetry_error} > {symmetry_tolerance}"
        )
    symmetric = 0.5 * (moment_fp32 + moment_fp32.T)
    eigenvalues = torch.linalg.eigvalsh(symmetric)
    min_eigenvalue = float(eigenvalues.min().item())
    max_eigenvalue = float(eigenvalues.max().item())
    scale_tolerance = 1e-5 * max(1.0, abs(max_eigenvalue))
    psd_ok = min_eigenvalue >= -scale_tolerance
    if not psd_ok:
        raise PythiaProjectionError(
            f"train second moment has negative eigenvalue beyond tolerance: min={min_eigenvalue}"
        )
    condition_number = None
    if min_eigenvalue > 0.0:
        condition_number = max_eigenvalue / min_eigenvalue
    regularized_min = min_eigenvalue + regularization
    regularized_condition = None
    if regularized_min > 0.0:
        regularized_condition = (max_eigenvalue + regularization) / regularized_min
    return {
        "finite": True,
        "symmetric": True,
        "symmetry_max_abs_error": symmetry_error,
        "symmetry_tolerance": symmetry_tolerance,
        "positive_semidefinite_within_tolerance": True,
        "min_eigenvalue": min_eigenvalue,
        "max_eigenvalue": max_eigenvalue,
        "condition_number": condition_number,
        "singular_or_zero_eigenvalue": bool(min_eigenvalue <= scale_tolerance),
        "regularized_min_eigenvalue": regularized_min,
        "regularized_condition_number": regularized_condition,
        "frobenius_norm_squared": float(torch.sum(symmetric.double().square()).item()),
        "trace_over_k": trace_over_k,
        "eigenvalue_tolerance": scale_tolerance,
    }


def _iteration_metrics_rows(
    *,
    method: str,
    rank: int,
    weight_fp32: Any,
    reconstructed: Any,
    weight_energy_squared: float,
    moment_fp32: Any,
    metric_factor: Any,
    validation_inputs_fp32: Any,
    dense_validation_denominator_squared: float,
) -> dict[str, Any]:
    torch = _torch()
    residual = weight_fp32 - reconstructed
    weight_error_squared = float(torch.sum(residual.double().square()).item())
    regularized_transformed = metric_factor @ residual
    regularized_objective = float(torch.sum(regularized_transformed.double().square()).item())
    validation = _chunked_residual_relative_squared_output_error(
        residual=residual,
        inputs_fp32=validation_inputs_fp32,
        dense_denominator_squared=dense_validation_denominator_squared,
    )
    return {
        "method": method,
        "rank": int(rank),
        "weight_squared_error": weight_error_squared,
        "weight_relative_squared_error": weight_error_squared / weight_energy_squared,
        "train_regularized_objective_squared": regularized_objective,
        "train_regularized_objective_fraction_of_weight_energy": regularized_objective / weight_energy_squared,
        "validation_output_numerator_squared": validation["numerator_squared"],
        "validation_output_denominator_squared": validation["denominator_squared"],
        "relative_squared_validation_output_error": validation["relative_squared_error"],
    }


def _bf16_diagnostics(
    *,
    weight_bf16: Any,
    validation_inputs_bf16: Any,
    factors: Any,
    config: PythiaProjectionConfig,
    chunk_rows: int = 512,
) -> dict[str, Any]:
    """Evaluate actual BF16 two-product forward and separate rounding/execution errors."""
    torch = _torch()
    weight_fp32 = weight_bf16.float()
    inputs_fp32 = validation_inputs_bf16.float()
    reconstructed_fp32 = factors.reconstruct()
    a_bf16 = factors.A.to(dtype=torch.bfloat16).contiguous()
    b_bf16 = factors.B.to(dtype=torch.bfloat16).contiguous()
    a_rounded_fp32 = a_bf16.float()
    b_rounded_fp32 = b_bf16.float()
    rounded_weight_fp32 = a_rounded_fp32 @ b_rounded_fp32
    rounding_residual_total = weight_fp32 - rounded_weight_fp32
    rounding_residual_incremental = reconstructed_fp32 - rounded_weight_fp32
    fp32_approx_residual = weight_fp32 - reconstructed_fp32

    # FP32 approximation, factor-rounding total and factor-rounding incremental errors.
    dense_den_fp32 = _chunked_output_squared_norm(
        weight_fp32=weight_fp32, inputs_fp32=inputs_fp32, chunk_rows=chunk_rows
    )
    fp32_approx = _chunked_residual_relative_squared_output_error(
        residual=fp32_approx_residual,
        inputs_fp32=inputs_fp32,
        dense_denominator_squared=dense_den_fp32,
        chunk_rows=chunk_rows,
    )
    rounding_total = _chunked_residual_relative_squared_output_error(
        residual=rounding_residual_total,
        inputs_fp32=inputs_fp32,
        dense_denominator_squared=dense_den_fp32,
        chunk_rows=chunk_rows,
    )
    rounding_incremental = _chunked_residual_relative_squared_output_error(
        residual=rounding_residual_incremental,
        inputs_fp32=inputs_fp32,
        dense_denominator_squared=dense_den_fp32,
        chunk_rows=chunk_rows,
    )

    rows = int(validation_inputs_bf16.shape[0])
    bf16_total_num = 0.0
    bf16_dense_den = 0.0
    bf16_exec_inc_num = 0.0
    bf16_factored_energy = 0.0
    for start in range(0, rows, chunk_rows):
        end = min(rows, start + chunk_rows)
        x_bf16 = validation_inputs_bf16[start:end]
        dense_bf16 = torch.nn.functional.linear(x_bf16, weight_bf16.T)
        hidden_bf16 = torch.nn.functional.linear(x_bf16, a_bf16.T)
        factored_bf16 = torch.nn.functional.linear(hidden_bf16, b_bf16.T)
        rounded_fp32 = (x_bf16.float() @ a_rounded_fp32) @ b_rounded_fp32
        diff_total = factored_bf16.float() - dense_bf16.float()
        diff_exec_inc = factored_bf16.float() - rounded_fp32
        bf16_total_num += float(torch.sum(diff_total.double().square()).item())
        bf16_exec_inc_num += float(torch.sum(diff_exec_inc.double().square()).item())
        bf16_dense_den += float(torch.sum(dense_bf16.float().double().square()).item())
        bf16_factored_energy += float(torch.sum(factored_bf16.float().double().square()).item())
    return {
        "method": factors.method if hasattr(factors, "method") else None,
        "rank": int(factors.rank),
        "fp32_approx_relative_sq_validation_output_error": fp32_approx["relative_squared_error"],
        "factor_rounding_total_relative_sq_validation_output_error_vs_dense_fp32": rounding_total[
            "relative_squared_error"
        ],
        "factor_rounding_incremental_relative_sq_validation_output_error": rounding_incremental[
            "relative_squared_error"
        ],
        "bf16_two_product_vs_dense_bf16_relative_sq_output_error": bf16_total_num / bf16_dense_den,
        "bf16_execution_incremental_vs_rounded_fp32_relative_sq_output_error": bf16_exec_inc_num / bf16_dense_den,
        "bf16_dense_output_energy_squared": bf16_dense_den,
        "bf16_factored_output_energy_squared": bf16_factored_energy,
        "bf16_validation_rows": rows,
        "bf16_bias_included": False,
        "bf16_gelu_included": False,
    }


def analyze_projection_numerics(
    *,
    weight_bf16: Any,
    bias_bf16: Any,
    train_moment_fp32: Any,
    validation_inputs_bf16: Any,
    config: PythiaProjectionConfig,
    device: str,
    truncated_state: Any = None,
) -> dict[str, Any]:
    """Run FP32 operator and BF16 execution diagnostics across configured ranks."""
    torch = _torch()
    from .low_rank import ActivationAwareSVD, TruncatedSVD

    if not torch.is_tensor(weight_bf16) or weight_bf16.ndim != 2:
        raise PythiaProjectionError("weight_bf16 must be a 2D tensor [K,N]")
    k, n = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    if (k, n) != (config.expected_in_features, config.expected_out_features):
        raise PythiaProjectionError(
            f"weight shape {(k, n)} != expected {(config.expected_in_features, config.expected_out_features)}"
        )
    if str(weight_bf16.dtype) != "torch.bfloat16":
        raise PythiaProjectionError("weight_bf16 must be BF16 (promote explicitly to FP32 for analysis)")
    if not torch.is_tensor(bias_bf16) or tuple(bias_bf16.shape) != (n,):
        raise PythiaProjectionError("bias_bf16 must have shape (N,)")
    max_rank = min(k, n)
    for rank in list(config.ranks) + list(config.bf16_ranks):
        if rank > max_rank:
            raise PythiaProjectionError(
                f"rank {rank} exceeds min(K,N)={max_rank} for weight shape {(k, n)}"
            )

    weight_fp32 = weight_bf16.to(device=device, dtype=torch.float32).contiguous()
    validation_bf16 = validation_inputs_bf16.to(device=device, dtype=torch.bfloat16).contiguous()
    if int(validation_bf16.shape[0]) != config.validation_rows:
        raise PythiaProjectionError(
            f"validation rows {validation_bf16.shape[0]} != configured {config.validation_rows}"
        )
    if int(validation_bf16.shape[1]) != k:
        raise PythiaProjectionError("validation inputs width does not match K")
    validation_fp32 = validation_bf16.float()
    moment_fp32 = train_moment_fp32.to(device=device, dtype=torch.float32).contiguous()
    if tuple(moment_fp32.shape) != (k, k):
        raise PythiaProjectionError(f"train moment shape {tuple(moment_fp32.shape)} != {(k, k)}")

    weight_energy_squared = float(torch.sum(weight_fp32.double().square()).item())
    if not (math.isfinite(weight_energy_squared) and weight_energy_squared > 0.0):
        raise PythiaProjectionError("weight energy is zero or non-finite; cannot normalize errors")
    trace_over_k = float(torch.trace(moment_fp32).item()) / float(k)
    if not (math.isfinite(trace_over_k) and trace_over_k > 0.0):
        raise PythiaProjectionError(
            f"degenerate activation scale tr(C)/K={trace_over_k}; cannot form illustrative lambda"
        )
    lambda_reg = float(config.alpha) * trace_over_k
    if not math.isfinite(lambda_reg):
        raise PythiaProjectionError("non-finite illustrative lambda")
    conditioning = _validate_moment_conditioning(
        moment_fp32, trace_over_k=trace_over_k, regularization=lambda_reg
    )
    # Use the exactly symmetrized moment for factorization; the recorded
    # symmetry error above documents the original FP32 asymmetry.
    moment_symmetric = (0.5 * (moment_fp32 + moment_fp32.T)).contiguous()

    if truncated_state is None:
        truncated_state = TruncatedSVD(weight_fp32)
    else:
        if int(truncated_state.input_features) != k or int(truncated_state.output_features) != n:
            raise PythiaProjectionError("reused TruncatedSVD shape mismatch")
        if truncated_state.singular_spectrum.device != weight_fp32.device:
            raise PythiaProjectionError("reused TruncatedSVD device mismatch")
    try:
        activation_state = ActivationAwareSVD(
            weight_fp32, moment_symmetric, regularization=lambda_reg
        )
    except Exception as exc:
        raise PythiaProjectionError(
            f"activation-aware factorization failed with lambda={lambda_reg!r}: {exc}"
        ) from exc

    r_factor = activation_state.metric_factor
    weight_singular = truncated_state.singular_spectrum
    transformed_singular = activation_state.transformed_singular_spectrum
    weight_energy_total = float(weight_singular.square().sum().item())
    transformed_energy_total = float(transformed_singular.square().sum().item())
    weight_stable_rank = (
        weight_energy_total / float(weight_singular[0].square().item())
        if weight_singular.numel() > 0
        else 0.0
    )
    transformed_stable_rank = (
        transformed_energy_total / float(transformed_singular[0].square().item())
        if transformed_singular.numel() > 0
        else 0.0
    )

    def spectrum_rows(matrix_name: str, values: Any) -> list[dict[str, Any]]:
        total = float(values.square().sum().item())
        running = 0.0
        rows: list[dict[str, Any]] = []
        for index, value in enumerate(values.tolist()):
            squared = float(value) * float(value)
            running += squared
            rows.append(
                {
                    "matrix": matrix_name,
                    "index": index,
                    "singular_value": float(value),
                    "squared_singular_value": squared,
                    "cumulative_squared_energy": running,
                    "cumulative_energy_fraction": (running / total) if total > 0.0 else 1.0,
                }
            )
        return rows

    spectra = spectrum_rows("W", weight_singular) + spectrum_rows("R_W", transformed_singular)

    dense_denominator = _chunked_output_squared_norm(
        weight_fp32=weight_fp32, inputs_fp32=validation_fp32
    )
    if not (math.isfinite(dense_denominator) and dense_denominator > 0.0):
        raise PythiaProjectionError("dense validation output energy is zero or non-finite")

    metrics_rows: list[dict[str, Any]] = []
    bf16_rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    for rank in config.ranks:
        method_rows: dict[str, dict[str, Any]] = {}
        truncated_diag = truncated_state.diagnostics(rank)
        activation_diag = activation_state.diagnostics(rank)
        for method, state in (("truncated_svd", truncated_state), ("activation_aware_svd", activation_state)):
            factors = state.factors(rank)
            reconstructed = factors.reconstruct()
            row = _iteration_metrics_rows(
                method=method,
                rank=rank,
                weight_fp32=weight_fp32,
                reconstructed=reconstructed,
                weight_energy_squared=weight_energy_squared,
                moment_fp32=moment_fp32,
                metric_factor=r_factor,
                validation_inputs_fp32=validation_fp32,
                dense_validation_denominator_squared=dense_denominator,
            )
            if method == "truncated_svd":
                expected_discarded = truncated_diag.discarded_energy
                energy_identity_diff = abs(row["weight_squared_error"] - expected_discarded)
                energy_tol = ENERGY_IDENTITY_ABS_TOL + ENERGY_IDENTITY_REL_TOL * max(
                    1.0, abs(expected_discarded)
                )
                energy_pass = energy_identity_diff <= energy_tol
                checks.append(
                    {
                        "check": "truncated_svd_discarded_energy_identity",
                        "rank": rank,
                        "computed_squared_error": row["weight_squared_error"],
                        "diagnostic_discarded_energy": expected_discarded,
                        "abs_difference": energy_identity_diff,
                        "tolerance": energy_tol,
                        "passed": energy_pass,
                    }
                )
                if not energy_pass:
                    raise PythiaProjectionError(
                        f"truncated SVD energy identity failed at rank {rank}: {energy_identity_diff} > {energy_tol}"
                    )
                row["diagnostic_discarded_energy"] = expected_discarded
                row["retained_energy_fraction"] = truncated_diag.retained_energy_fraction
            else:
                expected_objective = activation_diag.discarded_transformed_energy
                energy_identity_diff = abs(
                    row["train_regularized_objective_squared"] - expected_objective
                )
                energy_tol = ENERGY_IDENTITY_ABS_TOL + ENERGY_IDENTITY_REL_TOL * max(
                    1.0, abs(expected_objective)
                )
                energy_pass = energy_identity_diff <= energy_tol
                checks.append(
                    {
                        "check": "activation_aware_weighted_objective_identity",
                        "rank": rank,
                        "computed_regularized_objective": row["train_regularized_objective_squared"],
                        "diagnostic_discarded_transformed_energy": expected_objective,
                        "abs_difference": energy_identity_diff,
                        "tolerance": energy_tol,
                        "passed": energy_pass,
                    }
                )
                if not energy_pass:
                    raise PythiaProjectionError(
                        f"activation-aware objective identity failed at rank {rank}: {energy_identity_diff} > {energy_tol}"
                    )
                row["diagnostic_discarded_transformed_energy"] = expected_objective
                row["retained_transformed_energy_fraction"] = (
                    activation_diag.retained_transformed_energy_fraction
                )
            row["frozen_config_reused"] = True
            method_rows[method] = row
            metrics_rows.append(row)
            if rank in config.bf16_ranks:
                bf16_row = _bf16_diagnostics(
                    weight_bf16=weight_bf16.to(device=device),
                    validation_inputs_bf16=validation_bf16,
                    factors=factors,
                    config=config,
                )
                bf16_row["method"] = method
                bf16_rows.append(bf16_row)
        activation_objective = method_rows["activation_aware_svd"][
            "train_regularized_objective_squared"
        ]
        truncated_objective = method_rows["truncated_svd"]["train_regularized_objective_squared"]
        optimality_diff = activation_objective - truncated_objective
        optimality_tol = WEIGHTED_OPTIMALITY_ABS_TOL + WEIGHTED_OPTIMALITY_REL_TOL * max(
            1.0, abs(truncated_objective)
        )
        optimality_pass = optimality_diff <= optimality_tol
        checks.append(
            {
                "check": "weighted_optimality_vs_truncated_svd",
                "rank": rank,
                "activation_aware_objective": activation_objective,
                "truncated_objective": truncated_objective,
                "activation_minus_truncated": optimality_diff,
                "tolerance": optimality_tol,
                "passed": optimality_pass,
            }
        )
        if not optimality_pass:
            raise PythiaProjectionError(
                f"weighted optimality failed at rank {rank}: {activation_objective} > {truncated_objective} + {optimality_tol}"
            )

    spectrum_summary = {
        "definitions": {
            "singular_value": "unsquared singular value in descending order",
            "squared_singular_value": "singular value squared (squared Frobenius energy contribution)",
            "total_energy_squared": "sum of squared singular values = squared Frobenius norm",
            "stable_rank": "||A||_F^2 / ||A||_2^2 = (sum squared singular values)/(largest squared singular value)",
            "cumulative_energy_fraction": "cumulative sum of squared singular values / total squared energy",
        },
        "W": {
            "shape": [k, n],
            "max_rank": max_rank,
            "total_energy_squared": weight_energy_total,
            "largest_singular_value": float(weight_singular[0].item()) if weight_singular.numel() else 0.0,
            "stable_rank": weight_stable_rank,
        },
        "R_W": {
            "shape": [k, n],
            "max_rank": max_rank,
            "total_energy_squared": transformed_energy_total,
            "largest_singular_value": float(transformed_singular[0].item())
            if transformed_singular.numel()
            else 0.0,
            "stable_rank": transformed_stable_rank,
            "regularization_lambda": lambda_reg,
        },
    }
    return {
        "weight_shape": [k, n],
        "weight_energy_squared": weight_energy_squared,
        "precision": {
            "model_loading_dtype": config.load_dtype,
            "reference_weight_dtype": str(weight_bf16.dtype),
            "factorization_dtype": "float32",
            "analysis_weight_dtype": str(weight_fp32.dtype),
            "analysis_metric_dtype": str(moment_fp32.dtype),
            "validation_inputs_reference_dtype": str(validation_bf16.dtype),
            "validation_inputs_analysis_dtype": str(validation_fp32.dtype),
            "bf16_inference_dtype": "torch.bfloat16",
            "reduction_scalar_dtype": "float64",
            "bf16_evaluation_dtype": "torch.bfloat16",
            "bf16_bias_in_metrics": False,
            "bf16_gelu_in_metrics": False,
        },
        "activation_metric": {
            "definition": "uncentered C = sum(X.T @ X)/eligible_rows over train tokens before dense block-8 MLP expansion",
            "trace_over_k": trace_over_k,
            "alpha": float(config.alpha),
            "lambda_reg": lambda_reg,
            "lambda_formula": "lambda = alpha * tr(C)/K",
            "regularization_note": "illustrative pilot value only; no production regularization selected",
            "conditioning": conditioning,
        },
        "spectrum_summary": spectrum_summary,
        "spectra": spectra,
        "metrics": metrics_rows,
        "bf16_metrics": bf16_rows,
        "checks": checks,
        "check_tolerances": {
            "energy_identity_rel_tol": ENERGY_IDENTITY_REL_TOL,
            "energy_identity_abs_tol": ENERGY_IDENTITY_ABS_TOL,
            "weighted_optimality_rel_tol": WEIGHTED_OPTIMALITY_REL_TOL,
            "weighted_optimality_abs_tol": WEIGHTED_OPTIMALITY_ABS_TOL,
        },
    }


# ---------------------------------------------------------------------------
# Output writing and orchestration
# ---------------------------------------------------------------------------


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        "true"
                        if row.get(key) is True
                        else (
                            "false"
                            if row.get(key) is False
                            else (f"{row.get(key):.12g}" if isinstance(row.get(key), float) else ("" if row.get(key) is None else row.get(key)))
                        )
                    )
                    for key in fieldnames
                }
            )


def write_pythia_run_outputs(
    run_dir: Path | str,
    *,
    metadata: Mapping[str, Any],
    metrics: Sequence[Mapping[str, Any]],
    bf16_metrics: Sequence[Mapping[str, Any]],
    spectra: Sequence[Mapping[str, Any]],
    train_moment: Any,
) -> dict[str, Any]:
    """Write compact numeric outputs; never write weights, text or private paths."""
    torch = _torch()
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    moment_cpu = train_moment.detach().to(device="cpu", dtype=torch.float32).contiguous()
    moment_path = run_path / "train_moment.pt"
    if moment_path.exists():
        raise FileExistsError("refusing to overwrite train_moment.pt")
    torch.save(moment_cpu, moment_path)
    moment_bytes = moment_path.read_bytes()
    moment_metadata = {
        "file": "train_moment.pt",
        "shape": list(moment_cpu.shape),
        "dtype": "torch.float32",
        "bytes": len(moment_bytes),
        "sha256": hashlib.sha256(moment_bytes).hexdigest(),
        "meaning": "uncentered train second moment C = sum(X.T @ X)/eligible_rows",
    }
    _write_csv(
        run_path / "metrics.csv",
        [
            "method",
            "rank",
            "weight_squared_error",
            "weight_relative_squared_error",
            "train_regularized_objective_squared",
            "train_regularized_objective_fraction_of_weight_energy",
            "validation_output_numerator_squared",
            "validation_output_denominator_squared",
            "relative_squared_validation_output_error",
            "diagnostic_discarded_energy",
            "retained_energy_fraction",
            "diagnostic_discarded_transformed_energy",
            "retained_transformed_energy_fraction",
        ],
        metrics,
    )
    _write_csv(
        run_path / "bf16_metrics.csv",
        [
            "method",
            "rank",
            "fp32_approx_relative_sq_validation_output_error",
            "factor_rounding_total_relative_sq_validation_output_error_vs_dense_fp32",
            "factor_rounding_incremental_relative_sq_validation_output_error",
            "bf16_two_product_vs_dense_bf16_relative_sq_output_error",
            "bf16_execution_incremental_vs_rounded_fp32_relative_sq_output_error",
            "bf16_dense_output_energy_squared",
            "bf16_factored_output_energy_squared",
            "bf16_validation_rows",
            "bf16_bias_included",
            "bf16_gelu_included",
        ],
        bf16_metrics,
    )
    _write_csv(
        run_path / "spectra.csv",
        [
            "matrix",
            "index",
            "singular_value",
            "squared_singular_value",
            "cumulative_squared_energy",
            "cumulative_energy_fraction",
        ],
        spectra,
    )
    payload = dict(metadata)
    payload["train_moment"] = moment_metadata
    payload["files"] = {
        "metadata": "metadata.json",
        "metrics": "metrics.csv",
        "bf16_metrics": "bf16_metrics.csv",
        "spectra": "spectra.csv",
        "train_moment": "train_moment.pt",
    }
    write_json(run_path / "metadata.json", payload)
    return payload


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _configure_precision(torch: Any, cpu_threads: int, device: str) -> dict[str, Any]:
    torch.set_num_threads(int(min(2, max(1, cpu_threads))))
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cuda"):
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    return {
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads())
        if hasattr(torch, "get_num_interop_threads")
        else None,
        "float32_matmul_precision": getattr(torch, "get_float32_matmul_precision", lambda: None)(),
        "cuda_matmul_allow_tf32": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
        else None,
        "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False))
        if hasattr(torch.backends, "cudnn")
        else None,
        "device": str(device),
    }


def _build_batches(
    windows: Sequence[TokenWindow],
    *,
    window_tokens: int,
    pad_token_id: int,
    batch_windows: int,
) -> list[dict[str, Any]]:
    torch = _torch()
    batches: list[dict[str, Any]] = []
    for start in range(0, len(windows), batch_windows):
        chunk = windows[start : start + batch_windows]
        input_ids = torch.full((len(chunk), window_tokens), int(pad_token_id), dtype=torch.long)
        attention_mask = torch.zeros((len(chunk), window_tokens), dtype=torch.long)
        for row_index, window in enumerate(chunk):
            values = list(window.token_ids)
            input_ids[row_index, : len(values)] = torch.tensor(values, dtype=torch.long)
            attention_mask[row_index, : len(values)] = 1
        batches.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "eligible_rows": int(attention_mask.sum().item()),
                "windows": len(chunk),
            }
        )
    return batches


def run_projection_pipeline(
    *,
    config: PythiaProjectionConfig,
    model_forward: Callable[[Any, Any], Any],
    target_module: Any,
    train_windows: Sequence[TokenWindow],
    validation_windows: Sequence[TokenWindow],
    pad_token_id: int,
    data_metadata: Mapping[str, Any],
    revisions: Mapping[str, Any] | None,
    output_dir: Path | str,
    device: str,
    module_name: str | None = None,
    target_verification: Mapping[str, Any] | None = None,
    setup_timings: Mapping[str, Any] | None = None,
    perform_preparation_comparison: bool = True,
) -> dict[str, Any]:
    """Execute hooks, capture, decomposition, diagnostics and compact output writing."""
    torch = _torch()
    started = time.perf_counter()
    precision = _configure_precision(torch, config.cpu_threads, device)
    if not hasattr(target_module, "weight") or not hasattr(target_module, "bias") or target_module.bias is None:
        raise PythiaProjectionError("target module must be a biased torch.nn.Linear")
    if target_module.weight.dtype != torch.bfloat16:
        raise PythiaProjectionError(
            f"dense reference weight must be BF16 before promotion, got {target_module.weight.dtype}"
        )
    if target_module.bias.dtype != torch.bfloat16:
        raise PythiaProjectionError(
            f"dense reference bias must be BF16, got {target_module.bias.dtype}"
        )
    if tuple(target_module.weight.shape) != (config.expected_out_features, config.expected_in_features):
        raise PythiaProjectionError("target stored weight shape mismatch")
    if tuple(target_module.bias.shape) != (config.expected_out_features,):
        raise PythiaProjectionError("target bias shape mismatch")
    weight_math_bf16 = target_module.weight.detach().T.contiguous()
    bias_bf16 = target_module.bias.detach().contiguous()
    if module_forward_pre_hook_count(target_module) != 0:
        raise PythiaProjectionError("target module already has a forward pre-hook before capture")
    if bool(target_module.training):
        raise PythiaProjectionError("target dense module must be in eval/inference mode")

    train_batches = _build_batches(
        train_windows,
        window_tokens=config.window_tokens,
        pad_token_id=pad_token_id,
        batch_windows=config.batch_windows,
    )
    validation_batches = _build_batches(
        validation_windows,
        window_tokens=config.window_tokens,
        pad_token_id=pad_token_id,
        batch_windows=config.batch_windows,
    )
    if sum(batch["eligible_rows"] for batch in train_batches) != config.train_rows:
        raise PythiaProjectionError("train batch mask rows do not match train_rows")
    if sum(batch["eligible_rows"] for batch in validation_batches) != config.validation_rows:
        raise PythiaProjectionError("validation batch mask rows do not match validation_rows")

    capture_started = time.perf_counter()
    accumulator, train_capture_meta = accumulate_train_moment_via_hook(
        model_forward=model_forward,
        target_module=target_module,
        batches=train_batches,
        device=device,
        in_features=config.expected_in_features,
        dtype=torch.float32,
    )
    train_capture_seconds = time.perf_counter() - capture_started
    if accumulator.eligible_rows != config.train_rows:
        raise PythiaProjectionError(
            f"train moment eligible rows {accumulator.eligible_rows} != {config.train_rows}"
        )
    validation_capture_started = time.perf_counter()
    validation_inputs_bf16, validation_capture_meta = capture_validation_inputs_via_hook(
        model_forward=model_forward,
        target_module=target_module,
        batches=validation_batches,
        device=device,
        expected_rows=config.validation_rows,
    )
    validation_capture_seconds = time.perf_counter() - validation_capture_started
    slice_rows = min(config.capture_slice_rows, int(validation_inputs_bf16.shape[0]))
    equivalence = verify_dense_module_equivalence(
        target_module, validation_inputs_bf16[:slice_rows]
    )
    train_moment_fp32 = accumulator.covariance()
    if tuple(train_moment_fp32.shape) != (
        config.expected_in_features,
        config.expected_in_features,
    ):
        raise PythiaProjectionError("train moment shape mismatch")

    preparation_metadata: dict[str, Any] | None = None
    reusable_state = None
    if perform_preparation_comparison:
        preparation_started = time.perf_counter()
        weight_for_prep = weight_math_bf16.to(device=device, dtype=torch.float32).contiguous()
        preparation_metadata, reusable_state = compare_economy_svd_backends(
            weight_for_prep,
            device=device,
            cpu_threads=config.cpu_threads,
            cpu_time_bound_seconds=config.cpu_svd_time_bound_seconds,
        )
        preparation_metadata["elapsed_seconds"] = time.perf_counter() - preparation_started
    analysis_started = time.perf_counter()
    analysis = analyze_projection_numerics(
        weight_bf16=weight_math_bf16,
        bias_bf16=bias_bf16,
        train_moment_fp32=train_moment_fp32,
        validation_inputs_bf16=validation_inputs_bf16,
        config=config,
        device=device,
        truncated_state=reusable_state,
    )
    analysis_seconds = time.perf_counter() - analysis_started
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "created_utc": _now_utc(),
        "status": "completed",
        "scope": "single-projection Pythia-1B block 8 MLP expansion low-rank operator pilot",
        "config": config.as_dict(),
        "revisions": revisions,
        "data": data_metadata,
        "target": {
            key: value
            for key, value in (target_verification or {}).items()
            if key != "module"
        },
        "module_name": module_name,
        "device": str(device),
        "forward_mode": {
            "target_module_eval_mode": not bool(target_module.training),
            "inference_mode": True,
            "cache_disabled": True,
            "vocabulary_logits_computed": False,
            "note": "backbone forward is called in torch.inference_mode with use_cache=False; only block-8 expansion input is captured",
        },
        "precision": {**precision, **analysis["precision"]},
        "counts": {
            "train_rows": int(accumulator.eligible_rows),
            "validation_rows": int(validation_inputs_bf16.shape[0]),
            "train_batches": int(len(train_batches)),
            "validation_batches": int(len(validation_batches)),
            "train_windows": len(train_windows),
            "validation_windows": len(validation_windows),
            "capture_slice_rows": int(slice_rows),
        },
        "capture": {
            "train": train_capture_meta,
            "validation": validation_capture_meta,
            "hook_count_before": 0,
            "hook_count_after": module_forward_pre_hook_count(target_module),
            "module_equivalence": equivalence,
            "train_capture_seconds": train_capture_seconds,
            "validation_capture_seconds": validation_capture_seconds,
        },
        "activation_metric": analysis["activation_metric"],
        "spectrum_summary": analysis["spectrum_summary"],
        "checks": analysis["checks"],
        "check_tolerances": analysis["check_tolerances"],
        "preparation_comparison": preparation_metadata,
        "phase_timings": {
            "setup": dict(setup_timings or {}),
            "train_capture_seconds": train_capture_seconds,
            "validation_capture_seconds": validation_capture_seconds,
            "preparation_comparison_seconds": (
                preparation_metadata.get("elapsed_seconds")
                if preparation_metadata is not None
                else None
            ),
            "numerical_analysis_seconds": analysis_seconds,
            "pipeline_total_seconds": time.perf_counter() - started,
            "note": "preparation/data movement/capture timings are separate from inference performance; no inference benchmark was run",
        },
        "notes": [
            "Fitted factors and spectra are for synthetic/real operator diagnostics only; no end-to-end quality or NLL claim.",
            "No weights, token text, activation dump or private paths are written in these compact outputs.",
            "The train moment and spectra are reusable numeric outputs keyed by the recorded revisions/settings.",
        ],
    }
    write_pythia_run_outputs(
        run_dir,
        metadata=metadata,
        metrics=analysis["metrics"],
        bf16_metrics=analysis["bf16_metrics"],
        spectra=analysis["spectra"],
        train_moment=train_moment_fp32,
    )
    return {
        "status": "completed",
        "run_dir": str(run_dir),
        "metadata": metadata,
        "metrics": analysis["metrics"],
        "bf16_metrics": analysis["bf16_metrics"],
        "spectrum_summary": analysis["spectrum_summary"],
        "checks": analysis["checks"],
        "function_duration_seconds": time.perf_counter() - started,
    }


# ---------------------------------------------------------------------------
# Workspace estimate, dry run and reference model loading
# ---------------------------------------------------------------------------


def estimate_workspace(config: PythiaProjectionConfig) -> dict[str, Any]:
    """Estimate exact projection-tensor sizes and a conservative workspace lower sum."""
    k = config.expected_in_features
    n = config.expected_out_features
    max_rank_min = min(k, n)
    largest_rank = max(config.ranks)
    if largest_rank > max_rank_min:
        raise PythiaProjectionError(
            f"largest configured rank {largest_rank} exceeds min(K,N)={max_rank_min}"
        )
    val_rows = config.validation_rows
    chunk_rows = min(val_rows, 512)
    components = {
        "weight_bf16_bytes": n * k * 2,
        "weight_fp32_bytes": n * k * 4,
        "bias_bf16_bytes": n * 2,
        "train_moment_fp32_bytes": k * k * 4,
        "metric_factor_R_fp32_bytes": k * k * 4,
        "transformed_RW_fp32_bytes": k * n * 4,
        "economy_U_fp32_bytes": k * max_rank_min * 4,
        "economy_Vh_fp32_bytes": max_rank_min * n * 4,
        "max_rank_factors_fp32_bytes": (k * largest_rank + largest_rank * n) * 4,
        "reconstructed_residual_fp32_bytes": k * n * 4,
        "validation_inputs_bf16_bytes": val_rows * k * 2,
        "validation_inputs_fp32_bytes": val_rows * k * 4,
        "validation_output_chunk_fp32_bytes": chunk_rows * n * 4,
        "train_moment_file_bytes": k * k * 4,
    }
    conservative_sum = sum(
        value
        for key, value in components.items()
        if key not in ("train_moment_file_bytes",)
    )
    return {
        "components_bytes": components,
        "largest_configured_rank": largest_rank,
        "economy_svd_output_rank": max_rank_min,
        "conservative_tensor_sum_bytes": conservative_sum,
        "conservative_tensor_sum_mib": conservative_sum / 1024**2,
        "notes": [
            "Byte counts are exact tensor payloads for the configured shape/count, excluding PyTorch allocator overhead, CUDA/cuSOLVER workspaces, autograd (inference mode/no grad), model activations and tokenizer/dataset buffers.",
            "Pythia-1B reference model weights are expected to occupy roughly 2 GiB in BF16 (approximately 1B parameters); the exact parameter count is checked at runtime and model weights are not saved.",
            "CPU comparison adds a CPU copy of FP32 W (~64 MiB for K=2048,N=8192) plus LAPACK workspace in a child process; it is time-bounded and separate from GPU memory.",
            "Train moment file is FP32 C saved to train_moment.pt; spectra.csv and metrics CSVs are small relative to these tensors.",
        ],
    }


def build_dry_run_plan(config: PythiaProjectionConfig | None = None) -> dict[str, Any]:
    """Pure offline dry-run plan; cannot import/contact Modal or fetch assets."""
    config = config or PythiaProjectionConfig()
    workspace = estimate_workspace(config)
    min_windows_train = math.ceil(config.train_rows / config.window_tokens)
    min_windows_val = math.ceil(config.validation_rows / config.window_tokens)
    min_batches_train = math.ceil(min_windows_train / config.batch_windows)
    min_batches_val = math.ceil(min_windows_val / config.batch_windows)
    return {
        "plan_kind": "pythia_projection_offline_dry_run",
        "network_access_performed": False,
        "modal_contacted": False,
        "model_or_dataset_fetched": False,
        "config": config.as_dict(),
        "upstream_inputs": {
            "model_id": config.model_id,
            "tokenizer_id": config.tokenizer_id,
            "dataset_id": config.dataset_id,
            "dataset_config_name": config.dataset_config_name,
            "splits_requested": [config.train_split, config.validation_split],
            "test_split_requested": False,
            "revision_policy": "resolve and record exact commit SHAs via huggingface_hub at remote runtime; requested revision defaults to main",
        },
        "target_projection": {
            "block_index_zero_based": config.block_index,
            "module_suffix": config.module_name_suffix,
            "mathematical_weight_shape": [config.expected_in_features, config.expected_out_features],
            "stored_pytorch_linear_weight_shape": [config.expected_out_features, config.expected_in_features],
            "bias_required": True,
            "precision_at_loading": config.load_dtype,
            "precision_for_numerical_analysis": "float32 (promoted from BF16 reference)",
            "precision_for_bf16_execution_check": "bfloat16",
        },
        "window_and_mask_policy": WindowPolicy(
            window_tokens=config.window_tokens,
            seed=config.seed,
            train_rows=config.train_rows,
            validation_rows=config.validation_rows,
        ).as_dict(),
        "expected_counts_minimum_if_full_windows": {
            "train_rows": config.train_rows,
            "validation_rows": config.validation_rows,
            "train_windows_min": min_windows_train,
            "validation_windows_min": min_windows_val,
            "train_batches_min": min_batches_train,
            "validation_batches_min": min_batches_val,
            "note": "actual window/batch counts and mask counts depend on tokenized document lengths and are recorded at runtime",
        },
        "ranks": list(config.ranks),
        "prespecified_bf16_ranks": list(config.bf16_ranks),
        "regularization": {
            "alpha": config.alpha,
            "lambda_formula": "lambda = alpha * tr(C)/K",
            "note": "illustrative pilot value only; actual lambda and tr(C)/K recorded at runtime; no production value selected",
        },
        "preparation_comparison": {
            "scope": "one economy SVD of same FP32 W on CPU child process and GPU; CPU time-bounded; GPU state reused for analysis",
            "cpu_threads": config.cpu_threads,
            "cpu_svd_time_bound_seconds": config.cpu_svd_time_bound_seconds,
            "gpu_synchronization": "before/after timed GPU SVD",
            "transfers_accounted_separately": True,
            "no_inference_latency_benchmark": True,
        },
        "expected_tensor_sizes": workspace,
        "planned_compact_outputs": [
            "metadata.json",
            "metrics.csv",
            "bf16_metrics.csv",
            "spectra.csv",
            "train_moment.pt",
        ],
        "no_persisted_content": ["model weights", "token text", "activation dump", "private local paths"],
        "proposed_remote_bounds": {
            "provider": "Modal",
            "gpu": "A10",
            "max_containers": 1,
            "retries": 0,
            "proposed_timeout_seconds": 900,
            "estimated_runtime_seconds_range": [120, 360],
            "estimated_gpu_cost_usd_range": [0.03, 0.10],
            "cost_assumptions": [
                "A10 rate assumption $0.99/hour before any rounding/credits; no paid resource was used or contacted in this dry run.",
                "Estimate includes model/dataset download/load, tokenization, capture, bounded CPU SVD (<=60 s), one GPU SVD, one transformed GPU SVD and validation diagnostics; network/cache state may shift it.",
                "Timeout is a bound, not a billing cap; review pricing and authorization before submitting the remote command.",
            ],
        },
        "exact_remote_command_after_authorization": "uv run --extra pilot modal run experiments/modal_a10_pythia_projection.py",
    }


def write_dry_run(output_root: Path | str, config: PythiaProjectionConfig | None = None) -> tuple[Path, dict[str, Any]]:
    plan = build_dry_run_plan(config)
    run_dir = create_run_directory(Path(output_root), "pythia_projection_dry_run")
    payload = {"run_id": run_dir.name, **plan}
    write_json(run_dir / "dry_run.json", payload)
    return run_dir, payload


def load_reference_model(
    config: PythiaProjectionConfig,
    revisions: Mapping[str, Any],
    *,
    device: str,
    model_loader: Callable[..., Any] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load BF16 Pythia backbone only (no LM head/logits) and verify target module."""
    torch = _torch()
    if model_loader is None:
        try:
            from transformers import AutoModel
        except ImportError as exc:  # pragma: no cover - remote extra
            raise PythiaProjectionError("transformers is required for the Pythia pilot") from exc
        model_loader = AutoModel.from_pretrained
    model_info = revisions["model"]
    loading_kwarg = "torch_dtype"
    try:
        model = model_loader(
            model_info["repo_id"],
            revision=model_info["resolved_revision"],
            torch_dtype=torch.bfloat16,
        )
    except TypeError as exc:
        if "torch_dtype" not in str(exc):
            raise
        loading_kwarg = "dtype"
        model = model_loader(
            model_info["repo_id"],
            revision=model_info["resolved_revision"],
            dtype=torch.bfloat16,
        )
    for forbidden_head in ("lm_head", "embed_out"):
        if hasattr(model, forbidden_head):
            raise PythiaProjectionError(
                f"loaded model unexpectedly has {forbidden_head}; refusing vocabulary logits path"
            )
    model.eval()
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    target_info = locate_dense_expansion_module(model, config)
    target_module = target_info["module"]
    if target_module.weight.dtype != torch.bfloat16:
        raise PythiaProjectionError(
            f"loaded target weight dtype is {target_module.weight.dtype}, expected BF16"
        )
    if target_module.bias is None or target_module.bias.dtype != torch.bfloat16:
        raise PythiaProjectionError("loaded target bias is missing or not BF16")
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
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers_version,
        "datasets": datasets_version,
    }
    target_payload = dict(target_info)  # retain 'module' for the orchestrator
    target_payload.update(
        {
            "model_class": type(model).__name__,
            "model_loading_dtype": "torch.bfloat16",
            "bf16_loading_kwarg": loading_kwarg,
            "model_eval_mode": not bool(model.training),
            "parameters_require_grad": bool(
                any(parameter.requires_grad for parameter in model.parameters())
            ),
            "backbone_only_no_lm_head": True,
            "computes_vocabulary_logits": False,
            "software": software,
        }
    )
    return model, target_payload, software


# ---------------------------------------------------------------------------
# Offline tiny synthetic fixture and real remote orchestration
# ---------------------------------------------------------------------------


def offline_synthetic_config() -> PythiaProjectionConfig:
    return PythiaProjectionConfig(
        model_id="synthetic-offline",
        tokenizer_id="synthetic-offline",
        dataset_id="synthetic-offline",
        dataset_config_name="synthetic-offline",
        block_index=0,
        expected_in_features=12,
        expected_out_features=8,
        train_rows=96,
        validation_rows=32,
        window_tokens=8,
        seed=4321,
        ranks=(2, 3, 4),
        bf16_ranks=(2, 3),
        alpha=0.02,
        batch_windows=3,
        capture_slice_rows=4,
        cpu_threads=2,
        cpu_svd_time_bound_seconds=5.0,
        load_dtype="bfloat16",
        device="cpu",
    )


def _make_synthetic_tiny_model(config: PythiaProjectionConfig, *, vocab_size: int = 17) -> Any:
    torch = _torch()
    from types import SimpleNamespace

    generator = torch.Generator().manual_seed(config.seed)
    class _SyntheticMlp(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense_h_to_4h = torch.nn.Linear(
                config.expected_in_features, config.expected_out_features, bias=True
            )

    class _SyntheticLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _SyntheticMlp()

    class _SyntheticBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=config.expected_in_features,
                intermediate_size=config.expected_out_features,
                num_hidden_layers=1,
            )
            self.embed = torch.nn.Embedding(vocab_size, config.expected_in_features)
            self.layers = torch.nn.ModuleList([_SyntheticLayer()])

        def forward(
            self, input_ids: Any, attention_mask: Any = None, use_cache: Any = None
        ) -> Any:
            hidden = self.embed(input_ids)
            return self.layers[0].mlp.dense_h_to_4h(hidden)

    model = _SyntheticBackbone()
    with torch.no_grad():
        # Seeded non-degenerate initialization independent of global RNG state.
        for parameter in model.parameters():
            values = torch.randn(
                parameter.shape, generator=generator, dtype=torch.float32
            ) * (1.0 / math.sqrt(max(1, parameter.shape[-1])))
            parameter.copy_(values)
        model.layers[0].mlp.dense_h_to_4h.weight.mul_(2.0)
    model = model.to(dtype=torch.bfloat16)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _make_offline_synthetic_windows(
    config: PythiaProjectionConfig,
) -> tuple[list[TokenWindow], list[TokenWindow], dict[str, Any]]:
    # Separate train/validation token pools (disjoint token id ranges) and variable
    # document lengths so padding masks are exercised.
    train_rng = random.Random(f"{config.seed}:offline-train-docs")
    val_rng = random.Random(f"{config.seed}:offline-validation-docs")
    train_docs = [
        [train_rng.randrange(1, 8) for _ in range(train_rng.randint(3, 13))]
        for _ in range(32)
    ]
    val_docs = [
        [val_rng.randrange(9, 17) for _ in range(val_rng.randint(3, 13))]
        for _ in range(24)
    ]
    train_ids = [f"offline-train-{index:04d}" for index in range(len(train_docs))]
    val_ids = [f"offline-validation-{index:04d}" for index in range(len(val_docs))]
    train_pool = build_non_overlapping_window_pool(
        train_docs, config.window_tokens, article_ids=train_ids
    )
    val_pool = build_non_overlapping_window_pool(
        val_docs, config.window_tokens, article_ids=val_ids
    )
    train_windows = sample_windows(
        train_pool, target_rows=config.train_rows, seed=config.seed, role="train"
    )
    validation_windows = sample_windows(
        val_pool, target_rows=config.validation_rows, seed=config.seed, role="validation"
    )
    train_sel = validate_window_selection(train_windows, target_rows=config.train_rows)
    val_sel = validate_window_selection(
        validation_windows, target_rows=config.validation_rows
    )
    data_metadata = {
        "synthetic": True,
        "splits_loaded": ["train", "validation"],
        "test_split_loaded": False,
        "roles_disjoint": True,
        "dataset_loading": {
            "mode": "synthetic_offline_fixture",
            "splits_loaded": ["train", "validation"],
            "test_split_loaded": False,
        },
        "train_pool_counts": {
            "articles": len(train_docs),
            "tokenized_articles": len(train_docs),
            "token_count": sum(len(t) for t in train_docs),
            "window_count": len(train_pool),
            "window_rows_available": sum(w.length for w in train_pool),
        },
        "validation_pool_counts": {
            "articles": len(val_docs),
            "tokenized_articles": len(val_docs),
            "token_count": sum(len(t) for t in val_docs),
            "window_count": len(val_pool),
            "window_rows_available": sum(w.length for w in val_pool),
        },
        "train_selection": train_sel,
        "validation_selection": val_sel,
        "pad_token_id": 0,
        "pad_token_source": "synthetic_pad_zero",
        "window_policy": WindowPolicy(
            window_tokens=config.window_tokens,
            seed=config.seed,
            train_rows=config.train_rows,
            validation_rows=config.validation_rows,
        ).as_dict(),
        "model_forward_options": {
            "use_cache": False,
            "eval_mode": True,
            "inference_mode": True,
            "computes_vocabulary_logits": False,
        },
    }
    return train_windows, validation_windows, data_metadata


def run_offline_synthetic_fixture(
    output_root: Path | str,
    *,
    config: PythiaProjectionConfig | None = None,
) -> dict[str, Any]:
    """Exercise the full hook/capture/numerical pipeline on tiny CPU fixtures."""
    torch = _torch()
    config = config or offline_synthetic_config()
    if config.device != "cpu":
        raise PythiaProjectionError("offline synthetic fixture requires device='cpu'")
    setup_started = time.perf_counter()
    torch.manual_seed(config.seed)
    model = _make_synthetic_tiny_model(config)
    target_info = locate_dense_expansion_module(model, config)
    train_windows, validation_windows, data_metadata = _make_offline_synthetic_windows(config)
    setup_seconds = time.perf_counter() - setup_started
    run_dir = create_run_directory(Path(output_root), "pythia_projection_offline")
    revisions = {
        "synthetic": True,
        "model": {"repo_id": config.model_id, "requested_revision": "synthetic", "resolved_revision": "synthetic-local"},
        "tokenizer": {"repo_id": config.tokenizer_id, "requested_revision": "synthetic", "resolved_revision": "synthetic-local"},
        "dataset": {"repo_id": config.dataset_id, "config_name": config.dataset_config_name, "requested_revision": "synthetic", "resolved_revision": "synthetic-local"},
    }
    model_forward = lambda input_ids, attention_mask: model(  # noqa: E731
        input_ids=input_ids, attention_mask=attention_mask
    )
    result = run_projection_pipeline(
        config=config,
        model_forward=model_forward,
        target_module=target_info["module"],
        train_windows=train_windows,
        validation_windows=validation_windows,
        pad_token_id=0,
        data_metadata=data_metadata,
        revisions=revisions,
        output_dir=run_dir,
        device="cpu",
        module_name=target_info["module_name"],
        target_verification={k: v for k, v in target_info.items() if k != "module"},
        setup_timings={"offline_fixture_setup_seconds": setup_seconds},
        perform_preparation_comparison=True,
    )
    result["run_id"] = run_dir.name
    return result


def run_real_pythia_projection(
    config: PythiaProjectionConfig,
    *,
    run_root: Path | str,
    device: str | None = None,
    dataset_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    model_loader: Callable[..., Any] | None = None,
    api: Any = None,
) -> dict[str, Any]:
    """Orchestrate the real Pythia-1B single-projection pilot (remote use)."""
    torch = _torch()
    device = device or config.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise PythiaProjectionError("CUDA device requested but unavailable")
    setup_started = time.perf_counter()
    revisions = resolve_revisions(config, api=api)
    revision_seconds = time.perf_counter() - setup_started
    tokenizer_started = time.perf_counter()
    tokenizer = load_tokenizer_reference(config, revisions)
    tokenizer_seconds = time.perf_counter() - tokenizer_started
    data_started = time.perf_counter()
    prepared = prepare_sampled_windows(
        config,
        tokenizer,
        dataset_loader=dataset_loader,
        revisions=revisions,
    )
    data_seconds = time.perf_counter() - data_started
    model_started = time.perf_counter()
    model, target_info, software = load_reference_model(
        config, revisions, device=device, model_loader=model_loader
    )
    model_seconds = time.perf_counter() - model_started
    data_metadata = {
        "train_pool_counts": prepared["train_pool_counts"],
        "validation_pool_counts": prepared["validation_pool_counts"],
        "train_selection": prepared["train_selection"],
        "validation_selection": prepared["validation_selection"],
        "pad_token_id": prepared["pad_token_id"],
        "pad_token_source": prepared["pad_token_source"],
        "splits_loaded": prepared["splits_loaded"],
        "test_split_loaded": prepared["test_split_loaded"],
        "dataset_loading": prepared.get("dataset_loading"),
        "window_policy": prepared["window_policy"],
        "model_forward_options": {
            "use_cache": False,
            "eval_mode": True,
            "inference_mode": True,
            "computes_vocabulary_logits": False,
        },
    }
    setup_timings = {
        "revision_resolution_seconds": revision_seconds,
        "tokenizer_load_seconds": tokenizer_seconds,
        "dataset_load_tokenize_sample_seconds": data_seconds,
        "model_load_seconds": model_seconds,
        "setup_before_capture_seconds": time.perf_counter() - setup_started,
        "tokenizer_class": type(tokenizer).__name__,
        "software": software,
    }
    run_dir = create_run_directory(Path(run_root), "pythia_projection")
    model_forward = lambda input_ids, attention_mask: model(  # noqa: E731
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False
    )
    result = run_projection_pipeline(
        config=config,
        model_forward=model_forward,
        target_module=target_info["module"],
        train_windows=prepared["train_windows"],
        validation_windows=prepared["validation_windows"],
        pad_token_id=int(prepared["pad_token_id"]),
        data_metadata=data_metadata,
        revisions=revisions,
        output_dir=run_dir,
        device=device,
        module_name=target_info["module_name"],
        target_verification={k: v for k, v in target_info.items() if k != "module"},
        setup_timings=setup_timings,
        perform_preparation_comparison=True,
    )
    result["run_id"] = run_dir.name
    result["revisions"] = revisions
    result["software"] = software
    return result
