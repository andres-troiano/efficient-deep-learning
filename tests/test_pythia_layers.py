"""Offline focused tests for the M2.3 16-layer Pythia-1B layer study."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pythia_layers.py"
CLI_SCRIPT = REPO_ROOT / "experiments" / "pythia_projection.py"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_config():
    return pl.layer_study_config(
        model_id="synthetic-model",
        tokenizer_id="synthetic-model",
        dataset_id="synthetic-dataset",
        dataset_config_name="synthetic-config",
        model_revision=None,
        tokenizer_revision=None,
        dataset_revision=None,
        block_index=0,
        layer_indices=(0, 1, 2),
        expected_in_features=12,
        expected_out_features=8,
        train_rows=48,
        validation_rows=18,
        window_tokens=4,
        seed=77,
        ranks=(2, 3, 4),
        bf16_ranks=(2, 3),
        alpha=0.02,
        batch_windows=2,
        capture_slice_rows=2,
        cpu_threads=2,
        cpu_svd_time_bound_seconds=5.0,
        device="cpu",
    )


def _make_multilayer_model(config):
    torch = pytest.importorskip("torch")
    k, n = config.expected_in_features, config.expected_out_features
    vocab = 17
    generator = torch.Generator().manual_seed(config.seed)

    class _Mlp(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense_h_to_4h = torch.nn.Linear(k, n, bias=True)

    class _Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _Mlp()

    class _Backbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=k,
                intermediate_size=n,
                num_hidden_layers=len(config.layer_indices),
            )
            self.embed = torch.nn.Embedding(vocab, k)
            self.down = torch.nn.Linear(n, k, bias=False)
            self.layers = torch.nn.ModuleList([_Layer() for _ in config.layer_indices])

        def forward(self, input_ids, attention_mask=None, use_cache=None):
            hidden = self.embed(input_ids)
            output = hidden
            for index, layer in enumerate(self.layers):
                output = layer.mlp.dense_h_to_4h(hidden)
                if index < len(self.layers) - 1:
                    hidden = self.down(output)
            return output

    model = _Backbone()
    with torch.no_grad():
        for parameter in model.parameters():
            values = torch.randn(
                parameter.shape, generator=generator, dtype=torch.float32
            ) * (1.0 / math.sqrt(max(1, parameter.shape[-1])))
            parameter.copy_(values)
    model = model.to(dtype=torch.bfloat16)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _make_windows(config):
    train_rng = random.Random(f"{config.seed}:train")
    val_rng = random.Random(f"{config.seed}:val")
    train_docs = [
        [train_rng.randrange(1, 8) for _ in range(train_rng.randint(3, 12))]
        for _ in range(24)
    ]
    val_docs = [
        [val_rng.randrange(9, 17) for _ in range(val_rng.randint(3, 12))]
        for _ in range(16)
    ]
    train_ids = [f"synthetic-train-{i:03d}" for i in range(len(train_docs))]
    val_ids = [f"synthetic-val-{i:03d}" for i in range(len(val_docs))]
    train_pool = pp.build_non_overlapping_window_pool(
        train_docs, config.window_tokens, article_ids=train_ids
    )
    val_pool = pp.build_non_overlapping_window_pool(
        val_docs, config.window_tokens, article_ids=val_ids
    )
    train_windows = pp.sample_windows(
        train_pool, target_rows=config.train_rows, seed=config.seed, role="train"
    )
    validation_windows = pp.sample_windows(
        val_pool, target_rows=config.validation_rows, seed=config.seed, role="validation"
    )
    data_metadata = {
        "synthetic": True,
        "splits_loaded": ["train", "validation"],
        "test_split_loaded": False,
        "train_selection": pp.validate_window_selection(
            train_windows, target_rows=config.train_rows
        ),
        "validation_selection": pp.validate_window_selection(
            validation_windows, target_rows=config.validation_rows
        ),
        "pad_token_id": 0,
        "pad_token_source": "synthetic",
        "window_policy": {"seed": config.seed},
        "dataset_loading": {"mode": "synthetic", "splits_loaded": ["train", "validation"], "test_split_loaded": False},
    }
    return train_windows, validation_windows, data_metadata


def test_layer_study_dry_run_is_pure_and_pinned() -> None:
    config = pl.layer_study_config()
    assert config.layer_indices == tuple(range(16))
    assert config.model_revision == pl.PINNED_MODEL_REVISION
    assert config.tokenizer_revision == pl.PINNED_MODEL_REVISION
    assert config.dataset_revision == pl.PINNED_DATASET_REVISION
    assert config.train_rows == 32768 and config.validation_rows == 4096
    plan = pl.build_layer_study_dry_run_plan()
    assert plan["layer_count"] == 16
    assert plan["expected_counts"]["operator_rows_expected"] == 160
    assert plan["expected_counts"]["bf16_rows_expected"] == 64
    assert plan["expected_counts"]["svd_count_expected"] == 32
    assert plan["workspace"]["shared_train_moments_mib"] == pytest.approx(256.0)
    assert plan["workspace"]["shared_validation_inputs_mib"] == pytest.approx(256.0)
    assert plan["proposed_remote_bounds"]["timeout_seconds"] == 900
    assert plan["proposed_remote_bounds"]["max_containers"] == 1
    assert plan["proposed_remote_bounds"]["retries"] == 0
    code = (
        "import sys; from efficient_deep_learning import pythia_layers as pl; "
        "pl.build_layer_study_dry_run_plan(); "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "assert 'datasets' not in sys.modules; "
        "assert 'modal' not in sys.modules; print('ok')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    cli = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), "layer-dry-run", "--output-root", "/private/var/folders/r1/7g1s33ds0210wjth2g108lhc0000gn/T/opencode/layer_cli_dry"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == 0, cli.stderr
    assert "operator rows expected=160" in cli.stdout


def test_shared_capture_matches_separate_capture_means_and_moments(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_config()
    model = _make_multilayer_model(config)
    infos = pl.locate_layer_modules(model, config)
    modules = [info["module"] for info in infos]
    assert [info["module_name"] for info in infos] == [
        f"layers.{i}.mlp.dense_h_to_4h" for i in range(3)
    ]
    train_windows, validation_windows, _ = _make_windows(config)
    train_batches = pp._build_batches(
        train_windows,
        window_tokens=config.window_tokens,
        pad_token_id=0,
        batch_windows=config.batch_windows,
    )
    validation_batches = pp._build_batches(
        validation_windows,
        window_tokens=config.window_tokens,
        pad_token_id=0,
        batch_windows=config.batch_windows,
    )
    forward = lambda ids, mask: model(input_ids=ids, attention_mask=mask, use_cache=False)  # noqa: E731
    accumulators, sum_rows, train_meta = pl.accumulate_train_layer_statistics_via_hook(
        model_forward=forward,
        target_modules=modules,
        layer_indices=config.layer_indices,
        batches=train_batches,
        device="cpu",
        in_features=config.expected_in_features,
        dtype=torch.float32,
    )
    captured_val, val_meta = pl.capture_validation_layer_inputs_via_hook(
        model_forward=forward,
        target_modules=modules,
        layer_indices=config.layer_indices,
        batches=validation_batches,
        device="cpu",
        expected_rows=config.validation_rows,
    )
    assert train_meta["shared_forward"] is True
    assert train_meta["forward_stop_after_capture"] is False
    assert train_meta["capture_calls_by_layer"] == [len(train_batches)] * 3
    assert train_meta["capture_once_per_batch_all_layers"] is True
    assert train_meta["hook_counts_after"] == [0, 0, 0]
    assert val_meta["capture_calls_by_layer"] == [len(validation_batches)] * 3
    assert val_meta["capture_once_per_batch_all_layers"] is True
    assert val_meta["hook_counts_after"] == [0, 0, 0]
    assert val_meta["rows_by_layer"] == [config.validation_rows] * 3
    assert all(pp.module_forward_pre_hook_count(module) == 0 for module in modules)

    # Separate full forwards (one hook per layer) reproduce shared validation inputs
    # and train moment/mean statistics.
    with torch.inference_mode():
        for layer_position, module in enumerate(modules):
            shared_val = captured_val[layer_position]
            separate_chunks = []
            train_x_selected = []
            for batches, target_list in ((validation_batches, separate_chunks), (train_batches, [])):
                for batch in batches:
                    mask = batch["attention_mask"].bool()
                    captured = []
                    with pp.scoped_forward_pre_hook(
                        module,
                        lambda mod, args, c=captured: c.append(args[0].detach().clone()),
                    ):
                        model(input_ids=batch["input_ids"], attention_mask=mask, use_cache=False)
                    assert len(captured) == 1
                    selected = captured[0][mask]
                    if batches is validation_batches:
                        target_list.append(selected)
                    else:
                        train_x_selected.append(selected.float())
            separate_val = torch.cat(separate_chunks, dim=0)
            assert torch.allclose(shared_val.float(), separate_val.float(), rtol=1e-5, atol=1e-6)
            expected_train = torch.cat(train_x_selected, dim=0)
            expected_moment = expected_train.T @ expected_train / expected_train.shape[0]
            expected_mean = expected_train.mean(dim=0)
            assert torch.allclose(
                accumulators[layer_position].covariance(), expected_moment, rtol=1e-5, atol=1e-5
            )
            assert torch.allclose(
                sum_rows[layer_position] / accumulators[layer_position].eligible_rows,
                expected_mean,
                rtol=1e-5,
                atol=1e-5,
            )
            assert accumulators[layer_position].eligible_rows == config.train_rows


def test_shared_hook_cleanup_on_forward_exception() -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_config()
    model = _make_multilayer_model(config)
    infos = pl.locate_layer_modules(model, config)
    modules = [info["module"] for info in infos]

    def failing_forward(ids, mask):
        raise RuntimeError("boom")

    batches = pp._build_batches(
        _make_windows(config)[0],
        window_tokens=config.window_tokens,
        pad_token_id=0,
        batch_windows=config.batch_windows,
    )
    with pytest.raises(RuntimeError, match="boom"):
        pl.accumulate_train_layer_statistics_via_hook(
            model_forward=failing_forward,
            target_modules=modules,
            layer_indices=config.layer_indices,
            batches=batches,
            device="cpu",
            in_features=config.expected_in_features,
            dtype=torch.float32,
        )
    assert all(pp.module_forward_pre_hook_count(module) == 0 for module in modules)


def test_layer_pipeline_roundtrip_direct_errors_reuse_and_artifact_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_config()
    model = _make_multilayer_model(config)
    infos = pl.locate_layer_modules(model, config)
    modules = [info["module"] for info in infos]
    train_windows, validation_windows, data_metadata = _make_windows(config)
    forward = lambda ids, mask: model(input_ids=ids, attention_mask=mask, use_cache=False)  # noqa: E731
    original_svd = torch.linalg.svd
    svd_counter = {"count": 0}

    def counting_svd(*args, **kwargs):
        svd_counter["count"] += 1
        return original_svd(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", counting_svd)
    run_dir = tmp_path / "layer_run"
    result = pl.run_layer_study_pipeline(
        config=config,
        model_forward=forward,
        target_infos=infos,
        train_windows=train_windows,
        validation_windows=validation_windows,
        pad_token_id=0,
        data_metadata=data_metadata,
        revisions={"synthetic": True},
        output_dir=run_dir,
        device="cpu",
        setup_timings={"synthetic_setup_seconds": 0.01},
        software={"torch": torch.__version__},
    )
    # One W SVD and one R W SVD per layer (not per rank).
    assert svd_counter["count"] == len(config.layer_indices) * 2
    assert result["status"] == "completed"
    assert len(result["operator_rows"]) == len(config.layer_indices) * len(config.ranks) * 2
    assert len(result["bf16_rows"]) == len(config.layer_indices) * len(config.bf16_ranks) * 2
    assert len(result["checks"]) == len(config.layer_indices) * len(config.ranks) * 3
    assert all(check["passed"] for check in result["checks"])
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["counts"]["layers"] == 3
    assert metadata["counts"]["checks_failed"] == 0
    assert metadata["capture"]["train"]["capture_once_per_batch_all_layers"] is True
    assert metadata["capture"]["validation"]["capture_once_per_batch_all_layers"] is True
    assert metadata["targets"]["module_equivalence_all_passed"] is True
    assert metadata["targets"]["hook_count_after"] == [0, 0, 0]
    assert metadata["forward_mode"]["shared_dense_forward"] is True
    assert metadata["forward_mode"]["early_stop_removed"] is True
    assert all(pp.module_forward_pre_hook_count(module) == 0 for module in modules)
    expected_files = [
        "bf16_metrics.csv",
        "checks.csv",
        "layer_matrix_summary.csv",
        "layer_moment_stats.csv",
        "layer_targets.csv",
        "layer_timings.csv",
        "metadata.json",
        "operator_metrics.csv",
    ]
    assert sorted(path.name for path in run_dir.iterdir()) == expected_files
    # No weights, full C matrices, activations or token text are saved.
    assert not any(path.suffix in (".pt", ".pth", ".npy") for path in run_dir.iterdir())

    operator_rows = list(csv.DictReader((run_dir / "operator_metrics.csv").open(newline="")))
    assert len(operator_rows) == 18
    bf16_rows = list(csv.DictReader((run_dir / "bf16_metrics.csv").open(newline="")))
    assert len(bf16_rows) == 12
    matrix_rows = list(csv.DictReader((run_dir / "layer_matrix_summary.csv").open(newline="")))
    assert len(matrix_rows) == 6
    moment_rows = list(csv.DictReader((run_dir / "layer_moment_stats.csv").open(newline="")))
    assert len(moment_rows) == 3
    target_rows = list(csv.DictReader((run_dir / "layer_targets.csv").open(newline="")))
    assert len(target_rows) == 3
    checks_rows = list(csv.DictReader((run_dir / "checks.csv").open(newline="")))
    assert len(checks_rows) == 27
    # All numeric CSV values finite.
    for rows in (operator_rows, bf16_rows, matrix_rows, moment_rows, checks_rows):
        for row in rows:
            for key, value in row.items():
                if key in ("method", "matrix", "check", "layer_index", "module_name", "module_class", "layer_class", "mlp_class", "weight_dtype", "bias_dtype", "weight_device", "spectral_matrix"):
                    continue
                if value in ("", "true", "false"):
                    continue
                assert math.isfinite(float(value)), (key, value)
    # Verify one direct relative validation error against manual computation.
    layer_zero = 0
    row_match = next(
        row
        for row in operator_rows
        if int(row["layer_index"]) == layer_zero
        and row["method"] == "activation_aware_svd"
        and int(row["rank"]) == 2
    )
    from efficient_deep_learning.low_rank import ActivationAwareSVD

    validation = validation_windows
    # Capture validation inputs manually for layer zero using the model hook path.
    val_batches = pp._build_batches(
        validation,
        window_tokens=config.window_tokens,
        pad_token_id=0,
        batch_windows=config.batch_windows,
    )
    captured_layers, _ = pl.capture_validation_layer_inputs_via_hook(
        model_forward=forward,
        target_modules=modules,
        layer_indices=config.layer_indices,
        batches=val_batches,
        device="cpu",
        expected_rows=config.validation_rows,
    )
    x_val = captured_layers[0].float()
    w_bf16 = modules[0].weight.detach().T.contiguous()
    w_fp32 = w_bf16.float()
    # Recreate C0 from the shared capture helper.
    train_batches = pp._build_batches(
        train_windows,
        window_tokens=config.window_tokens,
        pad_token_id=0,
        batch_windows=config.batch_windows,
    )
    accumulators, _, _ = pl.accumulate_train_layer_statistics_via_hook(
        model_forward=forward,
        target_modules=modules,
        layer_indices=config.layer_indices,
        batches=train_batches,
        device="cpu",
        in_features=config.expected_in_features,
        dtype=torch.float32,
    )
    moment = accumulators[0].covariance()
    lambda_reg = config.alpha * float(torch.trace(moment).item()) / config.expected_in_features
    state = ActivationAwareSVD(w_fp32, 0.5 * (moment + moment.T), regularization=lambda_reg)
    approx = state.factors(2).reconstruct()
    residual = w_fp32 - approx
    manual_num = float(torch.sum((x_val @ residual).double().square()).item())
    manual_den = float(torch.sum((x_val @ w_fp32).double().square()).item())
    assert float(row_match["relative_squared_validation_output_error"]) == pytest.approx(
        manual_num / manual_den, rel=1e-5, abs=1e-7
    )
    # Moment stats mean diagnostic definition check for layer 0.
    moment_row = moment_rows[0]
    assert float(moment_row["trace_over_k"]) > 0.0
    assert float(moment_row["lambda_reg"]) == pytest.approx(
        config.alpha * float(moment_row["trace_over_k"]), rel=1e-6
    )
    assert bool(moment_row["mean_output_ratio_valid"]) in (True, False)
    if bool(moment_row["mean_output_ratio_valid"]):
        assert float(moment_row["mean_output_energy_share"]) >= 0.0
    # Matrix summary distinguishes direct norm and spectral energy, and reports five ranks.
    for mrow in matrix_rows:
        assert float(mrow["direct_squared_frobenius_norm"]) > 0.0
        assert float(mrow["spectral_squared_energy_sum"]) > 0.0
        assert float(mrow["top_singular_energy_share"]) >= 0.0
        for rank in config.ranks:
            assert f"cumulative_squared_energy_r{rank}" in mrow
    # Artifact JSON round-trip and no local path leakage inside outputs.
    for path in run_dir.iterdir():
        if path.suffix == ".csv" or path.suffix == ".json":
            text = path.read_text(encoding="utf-8")
            assert str(tmp_path) not in text


def test_load_layer_study_model_returns_all_modules() -> None:
    config = _tiny_config()
    model = _make_multilayer_model(config)
    revisions = {
        "model": {"repo_id": config.model_id, "requested_revision": "main", "resolved_revision": "sha"}
    }
    loaded_model, infos, software = pl.load_layer_study_model(
        config, revisions, device="cpu", model_loader=lambda *a, **k: model
    )
    assert loaded_model is model
    assert len(infos) == 3
    assert [info["layer_index"] for info in infos] == [0, 1, 2]
    assert all("module" in info for info in infos)
    assert software["model_eval_mode"] is True
    assert software["parameters_require_grad"] is False


def test_modal_layer_entry_is_bounded_and_scoped() -> None:
    modal = pytest.importorskip("modal")
    module = _load_module("modal_a10_pythia_layers_test", MODAL_SCRIPT)
    assert module.PILOT_GPU == "A10"
    assert module.PILOT_TIMEOUT_SECONDS == 900
    assert module.PILOT_MAX_CONTAINERS == 1
    assert module.PILOT_RETRIES == 0
    assert module.PILOT_EXPECTED_GPU_CAPABILITY == "8.6"
    assert isinstance(module.run_a10_pythia_layers, modal.Function)
    assert module.run_a10_pythia_layers._spec_.gpus == "A10"
    assert callable(module.main)
    source = MODAL_SCRIPT.read_text(encoding="utf-8")
    assert "timeout=PILOT_TIMEOUT_SECONDS" in source
    assert "max_containers=PILOT_MAX_CONTAINERS" in source
    assert "retries=PILOT_RETRIES" in source
    assert "gpu=PILOT_GPU" in source
    assert "modal.Secret" not in source
    assert "modal.Volume" not in source
    assert "transformers" in source and "datasets" in source and "huggingface_hub" in source


def test_real_layer_orchestrator_with_actual_loader_and_tiny_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    config = pl.layer_study_config(
        model_id="synthetic-model",
        tokenizer_id="synthetic-model",
        dataset_id="synthetic-dataset",
        dataset_config_name="synthetic-config",
        block_index=0,
        layer_indices=(0, 1, 2),
        expected_in_features=12,
        expected_out_features=8,
        train_rows=48,
        validation_rows=18,
        window_tokens=4,
        seed=77,
        ranks=(2, 3, 4),
        bf16_ranks=(2, 3),
        alpha=0.02,
        batch_windows=2,
        capture_slice_rows=2,
        cpu_threads=2,
        cpu_svd_time_bound_seconds=5.0,
        device="cpu",
    )
    model = _make_multilayer_model(config)
    train_windows, validation_windows, data_metadata = _make_windows(config)
    revisions = {
        "model": {"repo_id": config.model_id, "requested_revision": pl.PINNED_MODEL_REVISION, "resolved_revision": pl.PINNED_MODEL_REVISION},
        "tokenizer": {"repo_id": config.tokenizer_id, "requested_revision": pl.PINNED_MODEL_REVISION, "resolved_revision": pl.PINNED_MODEL_REVISION},
        "dataset": {"repo_id": config.dataset_id, "config_name": config.dataset_config_name, "requested_revision": pl.PINNED_DATASET_REVISION, "resolved_revision": pl.PINNED_DATASET_REVISION},
    }
    monkeypatch.setattr(pp, "resolve_revisions", lambda config, api=None: revisions)
    monkeypatch.setattr(pp, "load_tokenizer_reference", lambda config, revs: object())
    prepared = {
        "train_windows": train_windows,
        "validation_windows": validation_windows,
        "train_pool_counts": {"articles": 24, "token_count": 100},
        "validation_pool_counts": {"articles": 16, "token_count": 80},
        "train_selection": data_metadata["train_selection"],
        "validation_selection": data_metadata["validation_selection"],
        "pad_token_id": 0,
        "pad_token_source": "synthetic",
        "splits_loaded": ["train", "validation"],
        "test_split_loaded": False,
        "dataset_loading": data_metadata["dataset_loading"],
        "window_policy": data_metadata["window_policy"],
    }
    monkeypatch.setattr(pp, "prepare_sampled_windows", lambda *a, **k: prepared)
    result = pl.run_real_pythia_layer_study(
        config,
        run_root=tmp_path,
        device="cpu",
        model_loader=lambda *a, **k: model,
    )
    assert result["status"] == "completed"
    run_dir = Path(result["run_dir"])
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["revisions"] == revisions
    assert metadata["layer_count"] == 3
    assert metadata["counts"]["operator_rows"] == 18
    assert metadata["counts"]["bf16_rows"] == 12
    assert metadata["counts"]["checks_failed"] == 0
    assert metadata["data"]["test_split_loaded"] is False
    assert metadata["targets"]["count"] == 3
    assert metadata["targets"]["module_equivalence_all_passed"] is True

    # Pinned revision mismatch is rejected before loading data/model.
    bad = dict(revisions)
    bad["dataset"] = dict(revisions["dataset"], resolved_revision="wrong")
    monkeypatch.setattr(pp, "resolve_revisions", lambda config, api=None: bad)
    with pytest.raises(pp.PythiaProjectionError, match="dataset resolved revision"):
        pl.run_real_pythia_layer_study(config, run_root=tmp_path, device="cpu", model_loader=lambda *a, **k: model)
