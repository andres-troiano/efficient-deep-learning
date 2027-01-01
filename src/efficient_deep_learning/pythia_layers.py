"""Pythia-1B 16-layer MLP expansion low-rank operator comparison (M2.3).

Reuses the M2.2 preprocessing, loading, hook and low-rank operator helpers.
One shared BF16 backbone forward captures all 16 dense expansion inputs per
batch; moments/means are streamed per layer; each layer is decomposed and
evaluated one at a time on the same device. Only compact statistics, spectra
summaries, metrics and checks are saved (no raw C matrices, weights, text or
activations).
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import pythia_projection as pp
from .benchmark_results import create_run_directory, write_json

PINNED_MODEL_REVISION = "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
PINNED_DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DEFAULT_LAYER_INDICES = tuple(range(16))


def layer_study_config(**overrides: Any) -> pp.PythiaProjectionConfig:
    defaults: dict[str, Any] = dict(
        model_id=pp.MODEL_ID,
        tokenizer_id=pp.TOKENIZER_ID,
        dataset_id=pp.DATASET_ID,
        dataset_config_name=pp.DATASET_CONFIG_NAME,
        model_revision=PINNED_MODEL_REVISION,
        tokenizer_revision=PINNED_MODEL_REVISION,
        dataset_revision=PINNED_DATASET_REVISION,
        block_index=8,
        layer_indices=DEFAULT_LAYER_INDICES,
        expected_in_features=pp.DEFAULT_IN_FEATURES,
        expected_out_features=pp.DEFAULT_OUT_FEATURES,
        train_rows=pp.DEFAULT_TRAIN_ROWS,
        validation_rows=pp.DEFAULT_VALIDATION_ROWS,
        window_tokens=pp.DEFAULT_WINDOW_TOKENS,
        seed=pp.DEFAULT_SEED,
        ranks=pp.DEFAULT_RANKS,
        bf16_ranks=pp.DEFAULT_BF16_RANKS,
        alpha=pp.DEFAULT_ALPHA,
        batch_windows=pp.DEFAULT_BATCH_WINDOWS,
        capture_slice_rows=pp.DEFAULT_CAPTURE_SLICE_ROWS,
        cpu_threads=pp.DEFAULT_CPU_THREADS,
        cpu_svd_time_bound_seconds=pp.DEFAULT_CPU_SVD_TIME_BOUND_SECONDS,
        load_dtype=pp.DEFAULT_LOAD_DTYPE,
        device="cuda",
    )
    defaults.update(overrides)
    return pp.PythiaProjectionConfig(**defaults)


def estimate_layer_study_workspace(config: pp.PythiaProjectionConfig) -> dict[str, Any]:
    layer_indices = config.layer_indices or (config.block_index,)
    n_layers = len(layer_indices)
    k, n = config.expected_in_features, config.expected_out_features
    max_rank = min(k, n)
    largest_rank = max(config.ranks)
    val_rows = config.validation_rows
    components = {
        "train_moments_fp32_bytes": n_layers * k * k * 4,
        "train_mean_vectors_fp32_bytes": n_layers * k * 4,
        "validation_inputs_bf16_bytes": n_layers * val_rows * k * 2,
        "model_bf16_weights_note": "Pythia-1B backbone (~2 GiB BF16) loaded once; exact parameter count recorded at runtime",
        "per_layer_analysis_tensors_fp32_bytes": {
            "weight_fp32": k * n * 4,
            "metric_factor_R": k * k * 4,
            "transformed_RW": k * n * 4,
            "economy_U": k * max_rank * 4,
            "economy_Vh": max_rank * n * 4,
            "max_rank_factors": (k * largest_rank + largest_rank * n) * 4,
            "validation_inputs_fp32": val_rows * k * 4,
            "validation_output_chunk_fp32": min(val_rows, 512) * n * 4,
        },
        "no_saved_full_C_matrices": True,
        "saved_outputs_note": "compact per-layer summaries, spectra summaries, metrics/checks CSVs and metadata only; no 256 MiB C matrices or activations returned",
    }
    per_layer = sum(components["per_layer_analysis_tensors_fp32_bytes"].values())
    return {
        "layer_indices": list(layer_indices),
        "layer_count": n_layers,
        "components": components,
        "per_layer_analysis_tensor_sum_mib": per_layer / 1024**2,
        "shared_train_moments_mib": components["train_moments_fp32_bytes"] / 1024**2,
        "shared_validation_inputs_mib": components["validation_inputs_bf16_bytes"] / 1024**2,
        "notes": [
            "Shared capture holds 16 FP32 KxK moments (~256 MiB) and 16 BF16 validation input buffers (~256 MiB) transiently; no raw C matrices are serialized or returned.",
            "One layer's large intermediates are released after its processing; peak CUDA memory is measured at runtime.",
        ],
    }


def build_layer_study_dry_run_plan(config: pp.PythiaProjectionConfig | None = None) -> dict[str, Any]:
    config = config or layer_study_config()
    layer_indices = config.layer_indices or (config.block_index,)
    workspace = estimate_layer_study_workspace(config)
    return {
        "plan_kind": "pythia_layer_study_offline_dry_run",
        "network_access_performed": False,
        "modal_contacted": False,
        "config": config.as_dict(),
        "layer_indices": list(layer_indices),
        "layer_count": len(layer_indices),
        "pinned_revisions": {
            "model": config.model_revision,
            "tokenizer": config.tokenizer_revision,
            "dataset": config.dataset_revision,
        },
        "expected_counts": {
            "train_positions_per_layer": config.train_rows,
            "validation_positions_per_layer": config.validation_rows,
            "layers": len(layer_indices),
            "operator_rows_expected": len(layer_indices) * len(config.ranks) * 2,
            "bf16_rows_expected": len(layer_indices) * len(config.bf16_ranks) * 2,
            "svd_count_expected": len(layer_indices) * 2,
        },
        "workspace": workspace,
        "ranks": list(config.ranks),
        "bf16_ranks": list(config.bf16_ranks),
        "alpha": config.alpha,
        "estimated_runtime_seconds_range": [90, 300],
        "proposed_remote_bounds": {
            "gpu": "A10",
            "max_containers": 1,
            "timeout_seconds": 900,
            "retries": 0,
            "estimated_direct_cost_usd_range": [0.03, 0.10],
            "worst_case_900s_direct_estimate_usd": 0.303,
            "cost_note": "Direct estimate at checked rates (A10 $0.99/h + 2 CPU cores $0.0473/core/h + 16 GiB $0.008/GiB/h); not a billing cap.",
        },
        "exact_remote_command_after_authorization": "uv run --extra pilot modal run experiments/modal_a10_pythia_layers.py",
        "notes": [
            "Preserves M2.2 preprocessing, sampler, seed, window ordering/batching and exact train/validation Parquet restrictions.",
            "Shared 16-layer capture; no block-8 early stop; one W SVD and one R W SVD per layer; no CPU SVD benchmark.",
        ],
    }


def write_layer_study_dry_run(
    output_root: Path | str, config: pp.PythiaProjectionConfig | None = None
) -> tuple[Path, dict[str, Any]]:
    plan = build_layer_study_dry_run_plan(config)
    run_dir = create_run_directory(Path(output_root), "pythia_layer_study_dry_run")
    payload = {"run_id": run_dir.name, **plan}
    write_json(run_dir / "dry_run.json", payload)
    return run_dir, payload


# ---------------------------------------------------------------------------
# Model/layer loading
# ---------------------------------------------------------------------------


def locate_layer_modules(model: Any, config: pp.PythiaProjectionConfig) -> list[dict[str, Any]]:
    indices = config.layer_indices or (config.block_index,)
    infos: list[dict[str, Any]] = []
    for layer_index in indices:
        layer_config = replace(config, block_index=int(layer_index))
        info = pp.locate_dense_expansion_module(
            model,
            layer_config,
            expected_module_suffix=f"layers.{int(layer_index)}.mlp.dense_h_to_4h",
        )
        infos.append(info)
    if len(infos) != len(indices):
        raise pp.PythiaProjectionError("layer module count mismatch")
    return infos


def load_layer_study_model(
    config: pp.PythiaProjectionConfig,
    revisions: Mapping[str, Any],
    *,
    device: str,
    model_loader: Callable[..., Any] | None = None,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    torch = pp._torch()
    if model_loader is None:
        try:
            from transformers import AutoModel
        except ImportError as exc:  # pragma: no cover - remote extra
            raise pp.PythiaProjectionError("transformers is required for the Pythia layer study") from exc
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
            raise pp.PythiaProjectionError(
                f"loaded model unexpectedly has {forbidden_head}; refusing vocabulary logits path"
            )
    model.eval()
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    infos = locate_layer_modules(model, config)
    for info in infos:
        target = info["module"]
        if target.weight.dtype != torch.bfloat16:
            raise pp.PythiaProjectionError(
                f"layer {info['layer_index']} weight dtype {target.weight.dtype} != BF16"
            )
        if target.bias is None or target.bias.dtype != torch.bfloat16:
            raise pp.PythiaProjectionError(
                f"layer {info['layer_index']} bias missing or non-BF16"
            )
        if bool(target.training):
            raise pp.PythiaProjectionError(f"layer {info['layer_index']} is not in eval mode")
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
        "model_class": type(model).__name__,
        "model_loading_dtype": "torch.bfloat16",
        "bf16_loading_kwarg": loading_kwarg,
        "model_eval_mode": not bool(model.training),
        "parameters_require_grad": bool(
            any(parameter.requires_grad for parameter in model.parameters())
        ),
        "backbone_only_no_lm_head": True,
        "computes_vocabulary_logits": False,
    }
    return model, infos, software


# ---------------------------------------------------------------------------
# Shared 16-layer hooks
# ---------------------------------------------------------------------------


def _target_metadata(info: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in info.items() if key != "module"}


def accumulate_train_layer_statistics_via_hook(
    *,
    model_forward: Callable[[Any, Any], Any],
    target_modules: Sequence[Any],
    layer_indices: Sequence[int],
    batches: Sequence[Mapping[str, Any]],
    device: str,
    in_features: int,
    dtype: Any = None,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Shared full forward capturing all layer inputs with streaming C and means."""
    from .low_rank import InputMomentAccumulator

    torch = pp._torch()
    n_layers = len(target_modules)
    if n_layers != len(layer_indices) or n_layers == 0:
        raise pp.PythiaProjectionError("layer/module counts must be positive and equal")
    accumulators = [
        InputMomentAccumulator(
            in_features,
            dtype=torch.float32 if dtype is None else dtype,
            device=device,
        )
        for _ in range(n_layers)
    ]
    sum_rows = [
        torch.zeros(in_features, dtype=torch.float32, device=device)
        for _ in range(n_layers)
    ]
    state: dict[str, Any] = {
        "mask": None,
        "batch_index": -1,
        "capture_counts": [0] * n_layers,
        "per_layer_batch_counts": [[0] * len(batches) for _ in range(n_layers)],
    }

    def make_hook(position: int) -> Callable[[Any, tuple[Any, ...]], None]:
        def pre_hook(_module: Any, args: tuple[Any, ...]) -> None:
            if not args or not torch.is_tensor(args[0]):
                raise pp.PythiaProjectionError(
                    f"layer {layer_indices[position]} hook did not receive an input tensor"
                )
            mask = state["mask"]
            if mask is None:
                raise pp.PythiaProjectionError(
                    f"layer {layer_indices[position]} hook fired without active batch mask"
                )
            input_tensor = args[0]
            if input_tensor.ndim != 3 or int(input_tensor.shape[-1]) != in_features:
                raise pp.PythiaProjectionError(
                    f"layer {layer_indices[position]} unexpected input shape {tuple(input_tensor.shape)}"
                )
            if tuple(input_tensor.shape[:-1]) != tuple(mask.shape):
                raise pp.PythiaProjectionError(
                    f"layer {layer_indices[position]} mask/input shape mismatch"
                )
            accumulators[position].update(input_tensor, mask)
            selected = input_tensor[mask]
            sum_rows[position].add_(selected.to(dtype=torch.float32).sum(dim=0))
            batch_index = int(state["batch_index"])
            state["capture_counts"][position] += 1
            state["per_layer_batch_counts"][position][batch_index] += 1

        return pre_hook

    batch_count = 0
    with torch.inference_mode():
        with contextlib.ExitStack() as stack:
            for position, module in enumerate(target_modules):
                if pp.module_forward_pre_hook_count(module) != 0:
                    raise pp.PythiaProjectionError(
                        f"layer {layer_indices[position]} already has a forward pre-hook"
                    )
                stack.enter_context(
                    pp.scoped_forward_pre_hook(module, make_hook(position))
                )
            for batch_index, batch in enumerate(batches):
                input_ids = batch["input_ids"].to(device=device)
                attention_mask = batch["attention_mask"].to(device=device)
                state["mask"] = attention_mask.bool()
                state["batch_index"] = batch_index
                before = list(state["capture_counts"])
                output = model_forward(input_ids, attention_mask)
                del output
                after = state["capture_counts"]
                for position, layer_index in enumerate(layer_indices):
                    if after[position] - before[position] != 1:
                        raise pp.PythiaProjectionError(
                            f"layer {layer_index} capture count delta "
                            f"{after[position] - before[position]} != 1 in batch {batch_index}"
                        )
                state["mask"] = None
                batch_count += 1
    hook_counts_after = [
        pp.module_forward_pre_hook_count(module) for module in target_modules
    ]
    if any(count != 0 for count in hook_counts_after):
        raise pp.PythiaProjectionError("a shared layer forward pre-hook was not removed")
    for position, layer_index in enumerate(layer_indices):
        if state["per_layer_batch_counts"][position] != [1] * batch_count:
            raise pp.PythiaProjectionError(
                f"layer {layer_index} was not captured exactly once per batch"
            )
    return accumulators, sum_rows, {
        "shared_forward": True,
        "forward_stop_after_capture": False,
        "batches": batch_count,
        "layer_indices": list(layer_indices),
        "capture_calls_by_layer": list(state["capture_counts"]),
        "capture_once_per_batch_all_layers": True,
        "hook_counts_after": hook_counts_after,
        "moment_dtype": "torch.float32",
        "sum_rows_dtype": "torch.float32",
    }


def capture_validation_layer_inputs_via_hook(
    *,
    model_forward: Callable[[Any, Any], Any],
    target_modules: Sequence[Any],
    layer_indices: Sequence[int],
    batches: Sequence[Mapping[str, Any]],
    device: str,
    expected_rows: int | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Shared full forward capturing eligible validation inputs for all layers."""
    torch = pp._torch()
    n_layers = len(target_modules)
    if n_layers != len(layer_indices) or n_layers == 0:
        raise pp.PythiaProjectionError("layer/module counts must be positive and equal")
    chunks: list[list[Any]] = [[] for _ in range(n_layers)]
    state: dict[str, Any] = {
        "mask": None,
        "batch_index": -1,
        "capture_counts": [0] * n_layers,
        "per_layer_batch_counts": [[0] * len(batches) for _ in range(n_layers)],
    }

    def make_hook(position: int) -> Callable[[Any, tuple[Any, ...]], None]:
        def pre_hook(_module: Any, args: tuple[Any, ...]) -> None:
            if not args or not torch.is_tensor(args[0]):
                raise pp.PythiaProjectionError(
                    f"layer {layer_indices[position]} hook did not receive an input tensor"
                )
            mask = state["mask"]
            if mask is None:
                raise pp.PythiaProjectionError(
                    f"layer {layer_indices[position]} hook fired without active batch mask"
                )
            input_tensor = args[0]
            if input_tensor.ndim != 3 or tuple(input_tensor.shape[:-1]) != tuple(mask.shape):
                raise pp.PythiaProjectionError(
                    f"layer {layer_indices[position]} validation mask/input shape mismatch"
                )
            chunks[position].append(input_tensor[mask].detach().clone())
            batch_index = int(state["batch_index"])
            state["capture_counts"][position] += 1
            state["per_layer_batch_counts"][position][batch_index] += 1

        return pre_hook

    batch_count = 0
    with torch.inference_mode():
        with contextlib.ExitStack() as stack:
            for position, module in enumerate(target_modules):
                if pp.module_forward_pre_hook_count(module) != 0:
                    raise pp.PythiaProjectionError(
                        f"layer {layer_indices[position]} already has a forward pre-hook"
                    )
                stack.enter_context(
                    pp.scoped_forward_pre_hook(module, make_hook(position))
                )
            for batch_index, batch in enumerate(batches):
                input_ids = batch["input_ids"].to(device=device)
                attention_mask = batch["attention_mask"].to(device=device)
                state["mask"] = attention_mask.bool()
                state["batch_index"] = batch_index
                before = list(state["capture_counts"])
                output = model_forward(input_ids, attention_mask)
                del output
                after = state["capture_counts"]
                for position, layer_index in enumerate(layer_indices):
                    if after[position] - before[position] != 1:
                        raise pp.PythiaProjectionError(
                            f"layer {layer_index} validation capture delta "
                            f"{after[position] - before[position]} != 1 in batch {batch_index}"
                        )
                state["mask"] = None
                batch_count += 1
    hook_counts_after = [
        pp.module_forward_pre_hook_count(module) for module in target_modules
    ]
    if any(count != 0 for count in hook_counts_after):
        raise pp.PythiaProjectionError("a shared validation forward pre-hook was not removed")
    for position, layer_index in enumerate(layer_indices):
        if state["per_layer_batch_counts"][position] != [1] * batch_count:
            raise pp.PythiaProjectionError(
                f"layer {layer_index} validation capture not exactly once per batch"
            )
    captured_layers: list[Any] = []
    rows_by_layer: list[int] = []
    shapes: list[list[int]] = []
    dtypes: list[str] = []
    for position, layer_index in enumerate(layer_indices):
        if not chunks[position]:
            raise pp.PythiaProjectionError(f"layer {layer_index} captured no validation rows")
        captured = torch.cat(chunks[position], dim=0)
        if expected_rows is not None and int(captured.shape[0]) != expected_rows:
            raise pp.PythiaProjectionError(
                f"layer {layer_index} validation rows {captured.shape[0]} != {expected_rows}"
            )
        captured_layers.append(captured)
        rows_by_layer.append(int(captured.shape[0]))
        shapes.append(list(captured.shape))
        dtypes.append(str(captured.dtype))
    return captured_layers, {
        "shared_forward": True,
        "forward_stop_after_capture": False,
        "batches": batch_count,
        "layer_indices": list(layer_indices),
        "rows_by_layer": rows_by_layer,
        "shapes_by_layer": shapes,
        "dtypes_by_layer": dtypes,
        "capture_calls_by_layer": list(state["capture_counts"]),
        "capture_once_per_batch_all_layers": True,
        "hook_counts_after": hook_counts_after,
    }


# ---------------------------------------------------------------------------
# Per-layer numerical analysis
# ---------------------------------------------------------------------------

METRIC_FIELDS = [
    "layer_index",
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
    "direct_weight_energy_squared",
    "spectral_total_energy_squared",
    "spectral_matrix",
]

BF16_FIELDS = [
    "layer_index",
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
]

MATRIX_SUMMARY_FIELDS = [
    "layer_index",
    "matrix",
    "rows",
    "cols",
    "max_rank",
    "total_squared_energy",
    "largest_singular_value",
    "top_singular_energy_share",
    "stable_rank",
    "cumulative_squared_energy_r512",
    "cumulative_squared_energy_r768",
    "cumulative_squared_energy_r1024",
    "cumulative_squared_energy_r1280",
    "cumulative_squared_energy_r1536",
    "cumulative_energy_fraction_r512",
    "cumulative_energy_fraction_r768",
    "cumulative_energy_fraction_r1024",
    "cumulative_energy_fraction_r1280",
    "cumulative_energy_fraction_r1536",
    "direct_squared_frobenius_norm",
    "spectral_squared_energy_sum",
    "spectral_singular_value_sum",
    "direct_minus_spectral_squared_energy",
    "direct_vs_spectral_relative_difference",
    "regularization_lambda",
]


def _matrix_summary(
    *,
    layer_index: int,
    matrix_name: str,
    spectrum: Any,
    direct_squared_norm: float,
    config: pp.PythiaProjectionConfig,
    regularization_lambda: float | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    values = spectrum.detach().to(dtype=torch.float64)
    squared = values.square()
    total = float(squared.sum().item())
    largest = float(values[0].item()) if values.numel() else 0.0
    top_share = (largest * largest / total) if total > 0.0 else 0.0
    stable_rank = (total / (largest * largest)) if largest > 0.0 else 0.0
    row: dict[str, Any] = {
        "layer_index": int(layer_index),
        "matrix": matrix_name,
        "rows": int(config.expected_in_features),
        "cols": int(config.expected_out_features),
        "max_rank": int(min(config.expected_in_features, config.expected_out_features)),
        "total_squared_energy": total,
        "largest_singular_value": largest,
        "top_singular_energy_share": top_share,
        "stable_rank": stable_rank,
        "direct_squared_frobenius_norm": float(direct_squared_norm),
        "spectral_squared_energy_sum": total,
        "spectral_singular_value_sum": float(values.sum().item()),
        "direct_minus_spectral_squared_energy": float(direct_squared_norm) - total,
        "direct_vs_spectral_relative_difference": (
            (float(direct_squared_norm) - total) / total if total > 0.0 else None
        ),
        "regularization_lambda": regularization_lambda,
    }
    for rank in config.ranks:
        retained = float(squared[:rank].sum().item())
        row[f"cumulative_squared_energy_r{rank}"] = retained
        row[f"cumulative_energy_fraction_r{rank}"] = (
            retained / total if total > 0.0 else 1.0
        )
    return row


def analyze_layer_numerics(
    *,
    layer_index: int,
    weight_bf16: Any,
    bias_bf16: Any,
    train_moment_fp32: Any,
    train_mean_fp32: Any,
    validation_inputs_bf16: Any,
    config: pp.PythiaProjectionConfig,
    device: str,
) -> dict[str, Any]:
    """One layer: conditioning/mean diagnostic, one W SVD, one RW SVD, all ranks."""
    torch = pp._torch()
    from .low_rank import ActivationAwareSVD, TruncatedSVD

    layer_started = time.perf_counter()
    if not torch.is_tensor(weight_bf16) or weight_bf16.ndim != 2:
        raise pp.PythiaProjectionError(f"layer {layer_index} weight must be 2D")
    k, n = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    if (k, n) != (config.expected_in_features, config.expected_out_features):
        raise pp.PythiaProjectionError(
            f"layer {layer_index} weight shape {(k, n)} != expected {(config.expected_in_features, config.expected_out_features)}"
        )
    if str(weight_bf16.dtype) != "torch.bfloat16":
        raise pp.PythiaProjectionError(f"layer {layer_index} weight must be BF16")
    if not torch.is_tensor(bias_bf16) or tuple(bias_bf16.shape) != (n,):
        raise pp.PythiaProjectionError(f"layer {layer_index} bias shape mismatch")
    max_rank = min(k, n)
    for rank in list(config.ranks) + list(config.bf16_ranks):
        if rank > max_rank:
            raise pp.PythiaProjectionError(
                f"layer {layer_index} rank {rank} exceeds min(K,N)={max_rank}"
            )
    weight_bf16_dev = weight_bf16.to(device=device)
    weight_fp32 = weight_bf16_dev.to(dtype=torch.float32).contiguous()
    validation_bf16 = validation_inputs_bf16.to(device=device, dtype=torch.bfloat16).contiguous()
    if int(validation_bf16.shape[0]) != config.validation_rows or int(validation_bf16.shape[1]) != k:
        raise pp.PythiaProjectionError(
            f"layer {layer_index} validation input shape {tuple(validation_bf16.shape)} mismatch"
        )
    validation_fp32 = validation_bf16.float()
    moment_fp32 = train_moment_fp32.to(device=device, dtype=torch.float32).contiguous()
    if tuple(moment_fp32.shape) != (k, k):
        raise pp.PythiaProjectionError(f"layer {layer_index} moment shape mismatch")
    mean_fp32 = train_mean_fp32.to(device=device, dtype=torch.float32).reshape(k).contiguous()
    if not bool(torch.isfinite(mean_fp32).all().item()):
        raise pp.PythiaProjectionError(f"layer {layer_index} mean is non-finite")
    weight_energy_squared = float(torch.sum(weight_fp32.double().square()).item())
    if not (math.isfinite(weight_energy_squared) and weight_energy_squared > 0.0):
        raise pp.PythiaProjectionError(f"layer {layer_index} weight energy is zero/non-finite")
    trace_over_k = float(torch.trace(moment_fp32).item()) / float(k)
    if not (math.isfinite(trace_over_k) and trace_over_k > 0.0):
        raise pp.PythiaProjectionError(
            f"layer {layer_index} degenerate activation scale tr(C)/K={trace_over_k}"
        )
    lambda_reg = float(config.alpha) * trace_over_k
    if not math.isfinite(lambda_reg):
        raise pp.PythiaProjectionError(f"layer {layer_index} non-finite lambda")

    conditioning_started = time.perf_counter()
    conditioning = pp._validate_moment_conditioning(
        moment_fp32, trace_over_k=trace_over_k, regularization=lambda_reg
    )
    conditioning_seconds = time.perf_counter() - conditioning_started
    moment_symmetric = (0.5 * (moment_fp32 + moment_fp32.T)).contiguous()

    mean_started = time.perf_counter()
    mu_w = mean_fp32 @ weight_fp32
    mean_numerator = float(torch.sum(mu_w.double().square()).item())
    cw = moment_symmetric @ weight_fp32
    mean_denominator = float(torch.sum(weight_fp32.double() * cw.double()).item())
    mean_ratio_valid = bool(math.isfinite(mean_denominator) and mean_denominator > 0.0)
    mean_share = mean_numerator / mean_denominator if mean_ratio_valid else None
    del mu_w, cw
    mean_seconds = time.perf_counter() - mean_started

    w_svd_started = time.perf_counter()
    truncated_state = TruncatedSVD(weight_fp32)
    w_svd_seconds = time.perf_counter() - w_svd_started
    rw_svd_started = time.perf_counter()
    activation_state = ActivationAwareSVD(weight_fp32, moment_symmetric, regularization=lambda_reg)
    rw_svd_seconds = time.perf_counter() - rw_svd_started

    weight_singular = truncated_state.singular_spectrum
    transformed_singular = activation_state.transformed_singular_spectrum
    r_factor = activation_state.metric_factor
    transformed_direct = r_factor @ weight_fp32
    direct_rw_energy = float(torch.sum(transformed_direct.double().square()).item())
    del transformed_direct

    matrix_summary_rows = [
        _matrix_summary(
            layer_index=layer_index,
            matrix_name="W",
            spectrum=weight_singular,
            direct_squared_norm=weight_energy_squared,
            config=config,
        ),
        _matrix_summary(
            layer_index=layer_index,
            matrix_name="R_W",
            spectrum=transformed_singular,
            direct_squared_norm=direct_rw_energy,
            config=config,
            regularization_lambda=lambda_reg,
        ),
    ]

    evaluation_started = time.perf_counter()
    dense_denominator = pp._chunked_output_squared_norm(
        weight_fp32=weight_fp32, inputs_fp32=validation_fp32
    )
    if not (math.isfinite(dense_denominator) and dense_denominator > 0.0):
        raise pp.PythiaProjectionError(f"layer {layer_index} dense validation denominator invalid")

    metrics_rows: list[dict[str, Any]] = []
    bf16_rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    weight_squared_spectrum = weight_singular.square()
    transformed_squared_spectrum = transformed_singular.square()
    for rank in config.ranks:
        truncated_factors = truncated_state.factors(rank)
        activation_factors = activation_state.factors(rank)
        method_rows: dict[str, dict[str, Any]] = {}
        for method, factors, state, squared_spectrum in (
            ("truncated_svd", truncated_factors, truncated_state, weight_squared_spectrum),
            ("activation_aware_svd", activation_factors, activation_state, transformed_squared_spectrum),
        ):
            reconstructed = factors.reconstruct()
            row = pp._iteration_metrics_rows(
                method=method,
                rank=rank,
                weight_fp32=weight_fp32,
                reconstructed=reconstructed,
                weight_energy_squared=weight_energy_squared,
                moment_fp32=moment_symmetric,
                metric_factor=r_factor,
                validation_inputs_fp32=validation_fp32,
                dense_validation_denominator_squared=dense_denominator,
            )
            row["layer_index"] = int(layer_index)
            row["direct_weight_energy_squared"] = weight_energy_squared
            retained = float(squared_spectrum[:rank].sum().item())
            discarded = float(squared_spectrum[rank:].sum().item())
            total_spectral = retained + discarded
            fraction = retained / total_spectral if total_spectral > 0.0 else 1.0
            row["spectral_total_energy_squared"] = float(squared_spectrum.sum().item())
            row["spectral_matrix"] = "W" if method == "truncated_svd" else "R_W"
            if method == "truncated_svd":
                row["diagnostic_discarded_energy"] = discarded
                row["retained_energy_fraction"] = fraction
                row["diagnostic_discarded_transformed_energy"] = None
                row["retained_transformed_energy_fraction"] = None
                diff = abs(row["weight_squared_error"] - discarded)
                tol = pp.ENERGY_IDENTITY_ABS_TOL + pp.ENERGY_IDENTITY_REL_TOL * max(
                    1.0, abs(discarded)
                )
                passed = diff <= tol
                checks.append(
                    {
                        "layer_index": int(layer_index),
                        "check": "truncated_svd_discarded_energy_identity",
                        "rank": int(rank),
                        "passed": bool(passed),
                        "computed_value": row["weight_squared_error"],
                        "diagnostic_value": discarded,
                        "abs_difference": diff,
                        "tolerance": tol,
                        "activation_minus_truncated": None,
                    }
                )
            else:
                row["diagnostic_discarded_energy"] = None
                row["retained_energy_fraction"] = None
                row["diagnostic_discarded_transformed_energy"] = discarded
                row["retained_transformed_energy_fraction"] = fraction
                diff = abs(row["train_regularized_objective_squared"] - discarded)
                tol = pp.ENERGY_IDENTITY_ABS_TOL + pp.ENERGY_IDENTITY_REL_TOL * max(
                    1.0, abs(discarded)
                )
                passed = diff <= tol
                checks.append(
                    {
                        "layer_index": int(layer_index),
                        "check": "activation_aware_weighted_objective_identity",
                        "rank": int(rank),
                        "passed": bool(passed),
                        "computed_value": row["train_regularized_objective_squared"],
                        "diagnostic_value": discarded,
                        "abs_difference": diff,
                        "tolerance": tol,
                        "activation_minus_truncated": None,
                    }
                )
            method_rows[method] = row
            metrics_rows.append(row)
            if rank in config.bf16_ranks:
                bf16_row = pp._bf16_diagnostics(
                    weight_bf16=weight_bf16_dev,
                    validation_inputs_bf16=validation_bf16,
                    factors=factors,
                    config=config,
                )
                bf16_row["layer_index"] = int(layer_index)
                bf16_row["method"] = method
                bf16_rows.append(bf16_row)
            del reconstructed, factors
        activation_objective = method_rows["activation_aware_svd"]["train_regularized_objective_squared"]
        truncated_objective = method_rows["truncated_svd"]["train_regularized_objective_squared"]
        diff = activation_objective - truncated_objective
        tol = pp.WEIGHTED_OPTIMALITY_ABS_TOL + pp.WEIGHTED_OPTIMALITY_REL_TOL * max(
            1.0, abs(truncated_objective)
        )
        checks.append(
            {
                "layer_index": int(layer_index),
                "check": "weighted_optimality_vs_truncated_svd",
                "rank": int(rank),
                "passed": bool(diff <= tol),
                "computed_value": activation_objective,
                "diagnostic_value": truncated_objective,
                "abs_difference": None,
                "tolerance": tol,
                "activation_minus_truncated": diff,
            }
        )
    evaluation_seconds = time.perf_counter() - evaluation_started
    moment_stats = {
        "layer_index": int(layer_index),
        "train_rows": int(config.train_rows),
        "eligible_rows": int(config.train_rows),
        "mean_l2_norm": float(torch.linalg.vector_norm(mean_fp32).item()),
        "trace": trace_over_k * float(k),
        "trace_over_k": trace_over_k,
        "alpha": float(config.alpha),
        "lambda_reg": lambda_reg,
        "finite": conditioning["finite"],
        "symmetric": conditioning["symmetric"],
        "symmetry_max_abs_error": conditioning["symmetry_max_abs_error"],
        "symmetry_tolerance": conditioning["symmetry_tolerance"],
        "positive_semidefinite_within_tolerance": conditioning["positive_semidefinite_within_tolerance"],
        "min_eigenvalue": conditioning["min_eigenvalue"],
        "max_eigenvalue": conditioning["max_eigenvalue"],
        "condition_number": conditioning["condition_number"],
        "singular_or_zero_eigenvalue": conditioning["singular_or_zero_eigenvalue"],
        "regularized_min_eigenvalue": conditioning["regularized_min_eigenvalue"],
        "regularized_condition_number": conditioning["regularized_condition_number"],
        "frobenius_norm_squared": conditioning["frobenius_norm_squared"],
        "eigenvalue_tolerance": conditioning["eigenvalue_tolerance"],
        "mean_output_numerator_squared": mean_numerator,
        "mean_output_denominator_squared": mean_denominator,
        "mean_output_energy_share": mean_share,
        "mean_output_ratio_valid": mean_ratio_valid,
    }
    timings = {
        "layer_index": int(layer_index),
        "conditioning_seconds": conditioning_seconds,
        "mean_diagnostic_seconds": mean_seconds,
        "w_svd_seconds": w_svd_seconds,
        "rw_svd_seconds": rw_svd_seconds,
        "evaluation_seconds": evaluation_seconds,
        "layer_total_seconds": time.perf_counter() - layer_started,
    }
    return {
        "metrics": metrics_rows,
        "bf16_metrics": bf16_rows,
        "checks": checks,
        "matrix_summary": matrix_summary_rows,
        "moment_stats": moment_stats,
        "timings": timings,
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
                            else (
                                f"{row.get(key):.12g}"
                                if isinstance(row.get(key), float)
                                else ("" if row.get(key) is None else row.get(key))
                            )
                        )
                    )
                    for key in fieldnames
                }
            )


def write_layer_study_outputs(
    run_dir: Path | str,
    *,
    metadata: Mapping[str, Any],
    target_rows: Sequence[Mapping[str, Any]],
    moment_rows: Sequence[Mapping[str, Any]],
    matrix_rows: Sequence[Mapping[str, Any]],
    operator_rows: Sequence[Mapping[str, Any]],
    bf16_rows: Sequence[Mapping[str, Any]],
    check_rows: Sequence[Mapping[str, Any]],
    timing_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    target_fields = [
        "layer_index", "module_name", "layer_class", "mlp_class", "module_class",
        "in_features", "out_features", "stored_weight_shape", "math_weight_shape",
        "bias_present", "bias_shape", "weight_dtype", "bias_dtype", "weight_device",
        "parameters_trainable", "module_equivalence_rows", "module_equivalence_max_abs_error",
        "module_equivalence_relative_frobenius_error", "module_equivalence_tolerance",
        "module_equivalence_passed", "module_equivalence_bias_applied",
        "module_equivalence_actual_dense_module_called_outside_hook",
        "module_equivalence_module_eval_mode", "module_equivalence_inference_mode",
    ]
    moment_fields = [
        "layer_index", "train_rows", "eligible_rows", "mean_l2_norm", "trace",
        "trace_over_k", "alpha", "lambda_reg", "finite", "symmetric",
        "symmetry_max_abs_error", "symmetry_tolerance",
        "positive_semidefinite_within_tolerance", "min_eigenvalue", "max_eigenvalue",
        "condition_number", "singular_or_zero_eigenvalue", "regularized_min_eigenvalue",
        "regularized_condition_number", "frobenius_norm_squared", "eigenvalue_tolerance",
        "mean_output_numerator_squared", "mean_output_denominator_squared",
        "mean_output_energy_share", "mean_output_ratio_valid",
    ]
    check_fields = [
        "layer_index", "check", "rank", "passed", "computed_value", "diagnostic_value",
        "abs_difference", "tolerance", "activation_minus_truncated",
    ]
    timing_fields = [
        "layer_index", "conditioning_seconds", "mean_diagnostic_seconds", "w_svd_seconds",
        "rw_svd_seconds", "evaluation_seconds", "layer_total_seconds", "layer_loop_seconds",
    ]
    ranks = list(metadata.get("config", {}).get("ranks", []))
    matrix_fields = [
        "layer_index", "matrix", "rows", "cols", "max_rank",
        "total_squared_energy", "largest_singular_value",
        "top_singular_energy_share", "stable_rank",
        *[f"cumulative_squared_energy_r{rank}" for rank in ranks],
        *[f"cumulative_energy_fraction_r{rank}" for rank in ranks],
        "direct_squared_frobenius_norm", "spectral_squared_energy_sum",
        "spectral_singular_value_sum", "direct_minus_spectral_squared_energy",
        "direct_vs_spectral_relative_difference", "regularization_lambda",
    ]
    _write_csv(run_path / "layer_targets.csv", target_fields, target_rows)
    _write_csv(run_path / "layer_moment_stats.csv", moment_fields, moment_rows)
    _write_csv(run_path / "layer_matrix_summary.csv", matrix_fields, matrix_rows)
    _write_csv(run_path / "operator_metrics.csv", METRIC_FIELDS, operator_rows)
    _write_csv(run_path / "bf16_metrics.csv", BF16_FIELDS, bf16_rows)
    _write_csv(run_path / "checks.csv", check_fields, check_rows)
    _write_csv(run_path / "layer_timings.csv", timing_fields, timing_rows)
    payload = dict(metadata)
    payload["files"] = {
        "metadata": "metadata.json",
        "layer_targets": "layer_targets.csv",
        "layer_moment_stats": "layer_moment_stats.csv",
        "layer_matrix_summary": "layer_matrix_summary.csv",
        "operator_metrics": "operator_metrics.csv",
        "bf16_metrics": "bf16_metrics.csv",
        "checks": "checks.csv",
        "layer_timings": "layer_timings.csv",
    }
    write_json(run_path / "metadata.json", payload)
    return payload


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_layer_study_pipeline(
    *,
    config: pp.PythiaProjectionConfig,
    model_forward: Callable[[Any, Any], Any],
    target_infos: Sequence[Mapping[str, Any]],
    train_windows: Sequence[pp.TokenWindow],
    validation_windows: Sequence[pp.TokenWindow],
    pad_token_id: int,
    data_metadata: Mapping[str, Any],
    revisions: Mapping[str, Any] | None,
    output_dir: Path | str,
    device: str,
    setup_timings: Mapping[str, Any] | None = None,
    software: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    torch = pp._torch()
    started = time.perf_counter()
    layer_indices = tuple(config.layer_indices or (config.block_index,))
    if len(target_infos) != len(layer_indices):
        raise pp.PythiaProjectionError("target info count does not match layer_indices")
    modules = [info["module"] for info in target_infos]
    precision = pp._configure_precision(torch, config.cpu_threads, device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        baseline_allocated = int(torch.cuda.memory_allocated())
        baseline_reserved = int(torch.cuda.memory_reserved())
    else:
        baseline_allocated = None
        baseline_reserved = None
    for info, module in zip(target_infos, modules):
        if bool(module.training):
            raise pp.PythiaProjectionError(f"target layer {info['layer_index']} is not in eval mode")
        if pp.module_forward_pre_hook_count(module) != 0:
            raise pp.PythiaProjectionError(f"target layer {info['layer_index']} already has a pre-hook")
        if module.weight.dtype != torch.bfloat16 or module.bias is None or module.bias.dtype != torch.bfloat16:
            raise pp.PythiaProjectionError(f"target layer {info['layer_index']} is not BF16 bias+weight")

    train_batches = pp._build_batches(
        train_windows,
        window_tokens=config.window_tokens,
        pad_token_id=pad_token_id,
        batch_windows=config.batch_windows,
    )
    validation_batches = pp._build_batches(
        validation_windows,
        window_tokens=config.window_tokens,
        pad_token_id=pad_token_id,
        batch_windows=config.batch_windows,
    )
    if sum(batch["eligible_rows"] for batch in train_batches) != config.train_rows:
        raise pp.PythiaProjectionError("train batch mask rows do not match train_rows")
    if sum(batch["eligible_rows"] for batch in validation_batches) != config.validation_rows:
        raise pp.PythiaProjectionError("validation batch mask rows do not match validation_rows")

    capture_started = time.perf_counter()
    accumulators, sum_rows, train_capture_meta = accumulate_train_layer_statistics_via_hook(
        model_forward=model_forward,
        target_modules=modules,
        layer_indices=layer_indices,
        batches=train_batches,
        device=device,
        in_features=config.expected_in_features,
        dtype=torch.float32,
    )
    train_capture_seconds = time.perf_counter() - capture_started
    for position, layer_index in enumerate(layer_indices):
        if accumulators[position].eligible_rows != config.train_rows:
            raise pp.PythiaProjectionError(
                f"layer {layer_index} train rows {accumulators[position].eligible_rows} != {config.train_rows}"
            )
    validation_capture_started = time.perf_counter()
    validation_inputs_by_layer, validation_capture_meta = capture_validation_layer_inputs_via_hook(
        model_forward=model_forward,
        target_modules=modules,
        layer_indices=layer_indices,
        batches=validation_batches,
        device=device,
        expected_rows=config.validation_rows,
    )
    validation_capture_seconds = time.perf_counter() - validation_capture_started

    equivalence_by_layer: list[dict[str, Any]] = []
    slice_rows = min(config.capture_slice_rows, config.validation_rows)
    for position, (info, module) in enumerate(zip(target_infos, modules)):
        validation_slice = validation_inputs_by_layer[position][:slice_rows]
        equivalence = pp.verify_dense_module_equivalence(module, validation_slice)
        equivalence_by_layer.append(equivalence)
        if not equivalence["passed"]:
            raise pp.PythiaProjectionError(
                f"layer {info['layer_index']} dense module equivalence failed"
            )
    if any(pp.module_forward_pre_hook_count(module) != 0 for module in modules):
        raise pp.PythiaProjectionError("forward pre-hook remained after module equivalence check")

    target_rows: list[dict[str, Any]] = []
    for info, equivalence in zip(target_infos, equivalence_by_layer):
        row = _target_metadata(info)
        row.update(
            {
                "module_equivalence_rows": equivalence["rows_checked"],
                "module_equivalence_max_abs_error": equivalence["max_abs_error"],
                "module_equivalence_relative_frobenius_error": equivalence["relative_frobenius_error"],
                "module_equivalence_tolerance": equivalence["tolerance"],
                "module_equivalence_passed": equivalence["passed"],
                "module_equivalence_bias_applied": equivalence["bias_applied"],
                "module_equivalence_actual_dense_module_called_outside_hook": equivalence[
                    "actual_dense_module_called_outside_hook"
                ],
                "module_equivalence_module_eval_mode": equivalence["module_eval_mode"],
                "module_equivalence_inference_mode": equivalence["inference_mode"],
            }
        )
        target_rows.append(row)

    moment_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    operator_rows: list[dict[str, Any]] = []
    bf16_rows: list[dict[str, Any]] = []
    check_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    layer_processing_started = time.perf_counter()
    for position, (layer_index, info, module) in enumerate(zip(layer_indices, target_infos, modules)):
        layer_loop_started = time.perf_counter()
        weight_math_bf16 = module.weight.detach().T.contiguous()
        bias_bf16 = module.bias.detach().contiguous()
        moment_fp32 = accumulators[position].covariance()
        mean_fp32 = sum_rows[position] / float(accumulators[position].eligible_rows)
        analysis = analyze_layer_numerics(
            layer_index=int(layer_index),
            weight_bf16=weight_math_bf16,
            bias_bf16=bias_bf16,
            train_moment_fp32=moment_fp32,
            train_mean_fp32=mean_fp32,
            validation_inputs_bf16=validation_inputs_by_layer[position],
            config=config,
            device=device,
        )
        moment_rows.append(analysis["moment_stats"])
        matrix_rows.extend(analysis["matrix_summary"])
        operator_rows.extend(analysis["metrics"])
        bf16_rows.extend(analysis["bf16_metrics"])
        check_rows.extend(analysis["checks"])
        timing = dict(analysis["timings"])
        timing["layer_loop_seconds"] = time.perf_counter() - layer_loop_started
        timing_rows.append(timing)
        # Release this layer's large intermediates before moving on.
        del moment_fp32, mean_fp32, weight_math_bf16, bias_bf16
        validation_inputs_by_layer[position] = None
        accumulators[position] = None
        sum_rows[position] = None
        del analysis
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    layer_processing_seconds = time.perf_counter() - layer_processing_started
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        peak_allocated = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
        final_allocated = int(torch.cuda.memory_allocated())
        final_reserved = int(torch.cuda.memory_reserved())
        memory = {
            "baseline_before_capture_allocated_bytes": baseline_allocated,
            "baseline_before_capture_reserved_bytes": baseline_reserved,
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
            "final_allocated_bytes": final_allocated,
            "final_reserved_bytes": final_reserved,
            "peak_increment_allocated_bytes": max(0, peak_allocated - int(baseline_allocated or 0)),
            "note": "CUDA allocator peak from reset before shared capture through all per-layer processing; includes model weights and transient validation/moment buffers",
        }
    else:
        memory = {
            "baseline_before_capture_allocated_bytes": None,
            "baseline_before_capture_reserved_bytes": None,
            "peak_allocated_bytes": None,
            "peak_reserved_bytes": None,
            "final_allocated_bytes": None,
            "final_reserved_bytes": None,
            "peak_increment_allocated_bytes": None,
            "note": "CPU fixture; no CUDA memory stats",
        }
    failures = [row for row in check_rows if not row["passed"]]
    metadata = {
        "created_utc": _now_utc(),
        "status": "completed",
        "scope": "Pythia-1B 16-layer MLP expansion low-rank operator comparison (matched validation sample)",
        "config": config.as_dict(),
        "layer_indices": list(layer_indices),
        "layer_count": len(layer_indices),
        "revisions": revisions,
        "software": dict(software or {}),
        "device": str(device),
        "precision": {
            **precision,
            **{
                "model_loading_dtype": "bfloat16",
                "reference_weight_dtype": "torch.bfloat16",
                "factorization_dtype": "float32",
                "analysis_metric_dtype": "torch.float32",
                "validation_inputs_reference_dtype": "torch.bfloat16",
                "validation_inputs_analysis_dtype": "torch.float32",
                "reduction_scalar_dtype": "float64",
                "bf16_evaluation_dtype": "torch.bfloat16",
                "bf16_bias_in_metrics": False,
                "bf16_gelu_in_metrics": False,
            },
        },
        "forward_mode": {
            "targets_eval_mode": all(not bool(module.training) for module in modules),
            "inference_mode": True,
            "cache_disabled": True,
            "vocabulary_logits_computed": False,
            "shared_dense_forward": True,
            "early_stop_removed": True,
            "note": "One full backbone forward per batch with all 16 layer pre-hooks; no block-8 early stop and no vocabulary logits",
        },
        "data": data_metadata,
        "targets": {
            "count": len(target_rows),
            "all_verified": True,
            "layer_indices": list(layer_indices),
            "module_equivalence_all_passed": all(row["module_equivalence_passed"] for row in target_rows),
            "module_equivalence_max_relative_error": max(
                float(row["module_equivalence_relative_frobenius_error"]) for row in target_rows
            ),
            "hook_count_after": [
                pp.module_forward_pre_hook_count(module) for module in modules
            ],
        },
        "capture": {
            "train": train_capture_meta,
            "validation": validation_capture_meta,
            "train_capture_seconds": train_capture_seconds,
            "validation_capture_seconds": validation_capture_seconds,
            "module_equivalence_by_layer": [
                {"layer_index": int(index), **eq}
                for index, eq in zip(layer_indices, equivalence_by_layer)
            ],
        },
        "counts": {
            "layers": len(layer_indices),
            "train_positions_per_layer": int(config.train_rows),
            "validation_positions_per_layer": int(config.validation_rows),
            "operator_rows": len(operator_rows),
            "bf16_rows": len(bf16_rows),
            "checks": len(check_rows),
            "checks_passed": len(check_rows) - len(failures),
            "checks_failed": len(failures),
            "svd_count_expected": len(layer_indices) * 2,
        },
        "checks_summary": {
            "total": len(check_rows),
            "passed": len(check_rows) - len(failures),
            "failed": len(failures),
            "all_passed": not failures,
            "failures": failures,
            "tolerances": {
                "energy_identity_rel_tol": pp.ENERGY_IDENTITY_REL_TOL,
                "energy_identity_abs_tol": pp.ENERGY_IDENTITY_ABS_TOL,
                "weighted_optimality_rel_tol": pp.WEIGHTED_OPTIMALITY_REL_TOL,
                "weighted_optimality_abs_tol": pp.WEIGHTED_OPTIMALITY_ABS_TOL,
            },
        },
        "memory": memory,
        "timings": {
            "setup": dict(setup_timings or {}),
            "shared_train_capture_seconds": train_capture_seconds,
            "shared_validation_capture_seconds": validation_capture_seconds,
            "layer_processing_total_seconds": layer_processing_seconds,
            "per_layer_timings_file": "layer_timings.csv",
            "pipeline_total_seconds": time.perf_counter() - started,
            "note": "Shared capture and sequential per-layer processing timings; not inference latency",
        },
        "notes": [
            "Real Pythia-1B weights and actual WikiText-2 Raw validation inputs; matched validation sample; local pre-bias, pre-GELU operator diagnostic, not model-quality/NLL evidence.",
            "Only compact per-layer summaries, spectra summaries, operator/BF16 metrics and checks are saved; no full C matrices, weights, text, per-token activations or secrets are returned.",
            "alpha=1e-3 fixed; lambda_l=alpha*tr(C_l)/2048; no hyperparameter search, CPU SVD benchmark, or test split access.",
        ],
    }
    run_path = Path(output_dir)
    write_layer_study_outputs(
        run_path,
        metadata=metadata,
        target_rows=target_rows,
        moment_rows=moment_rows,
        matrix_rows=matrix_rows,
        operator_rows=operator_rows,
        bf16_rows=bf16_rows,
        check_rows=check_rows,
        timing_rows=timing_rows,
    )
    return {
        "status": "completed",
        "run_dir": str(run_path),
        "metadata": metadata,
        "operator_rows": operator_rows,
        "bf16_rows": bf16_rows,
        "checks": check_rows,
        "matrix_summary": matrix_rows,
        "moment_stats": moment_rows,
        "timings": timing_rows,
        "function_duration_seconds": time.perf_counter() - started,
    }


def run_real_pythia_layer_study(
    config: pp.PythiaProjectionConfig,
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
        raise pp.PythiaProjectionError("CUDA device requested but unavailable")
    setup_started = time.perf_counter()
    revisions = pp.resolve_revisions(config, api=api)
    if config.model_revision is not None and revisions["model"]["resolved_revision"] != config.model_revision:
        raise pp.PythiaProjectionError("model resolved revision does not match pinned revision")
    if config.tokenizer_revision is not None and revisions["tokenizer"]["resolved_revision"] != config.tokenizer_revision:
        raise pp.PythiaProjectionError("tokenizer resolved revision does not match pinned revision")
    if config.dataset_revision is not None and revisions["dataset"]["resolved_revision"] != config.dataset_revision:
        raise pp.PythiaProjectionError("dataset resolved revision does not match pinned revision")
    revision_seconds = time.perf_counter() - setup_started
    tokenizer_started = time.perf_counter()
    tokenizer = pp.load_tokenizer_reference(config, revisions)
    tokenizer_seconds = time.perf_counter() - tokenizer_started
    data_started = time.perf_counter()
    prepared = pp.prepare_sampled_windows(
        config, tokenizer, dataset_loader=dataset_loader, revisions=revisions
    )
    data_seconds = time.perf_counter() - data_started
    model_started = time.perf_counter()
    model, target_infos, software = load_layer_study_model(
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
            "shared_16_layer_capture": True,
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
    run_dir = create_run_directory(Path(run_root), "pythia_layer_study")
    model_forward = lambda input_ids, attention_mask: model(  # noqa: E731
        input_ids=input_ids, attention_mask=attention_mask, use_cache=False
    )
    result = run_layer_study_pipeline(
        config=config,
        model_forward=model_forward,
        target_infos=target_infos,
        train_windows=prepared["train_windows"],
        validation_windows=prepared["validation_windows"],
        pad_token_id=int(prepared["pad_token_id"]),
        data_metadata=data_metadata,
        revisions=revisions,
        output_dir=run_dir,
        device=device,
        setup_timings=setup_timings,
        software=software,
    )
    result["run_id"] = run_dir.name
    result["revisions"] = revisions
    result["software"] = software
    return result
