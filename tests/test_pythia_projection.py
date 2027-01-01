"""Focused offline tests for the single-projection Pythia pilot."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from efficient_deep_learning import pythia_projection as pp

REPO_ROOT = Path(__file__).resolve().parents[1]
DRY_RUN_SCRIPT = REPO_ROOT / "experiments" / "pythia_projection.py"
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pythia_projection.py"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _small_config(**overrides):
    defaults = dict(
        model_id="synthetic-model",
        tokenizer_id="synthetic-tokenizer",
        dataset_id="synthetic-dataset",
        dataset_config_name="synthetic-config",
        block_index=0,
        expected_in_features=12,
        expected_out_features=8,
        train_rows=12,
        validation_rows=6,
        window_tokens=4,
        seed=7,
        ranks=(2, 3, 4),
        bf16_ranks=(2, 3),
        alpha=0.02,
        batch_windows=2,
        capture_slice_rows=2,
        cpu_threads=2,
        cpu_svd_time_bound_seconds=5.0,
        load_dtype="bfloat16",
        device="cpu",
    )
    defaults.update(overrides)
    return pp.PythiaProjectionConfig(**defaults)


def test_dry_run_is_pure_and_writes_plan_without_heavy_imports(tmp_path: Path) -> None:
    code = (
        "import json, sys; "
        "from pathlib import Path; "
        "from efficient_deep_learning import pythia_projection as pp; "
        "plan = pp.build_dry_run_plan(); "
        "run_dir, payload = pp.write_dry_run(Path(sys.argv[1])); "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "assert 'datasets' not in sys.modules; "
        "assert 'modal' not in sys.modules; "
        "assert payload['network_access_performed'] is False; "
        "assert payload['modal_contacted'] is False; "
        "assert payload['config']['train_rows'] == 32768; "
        "assert payload['config']['validation_rows'] == 4096; "
        "assert payload['ranks'] == [512, 768, 1024, 1280, 1536]; "
        "assert payload['prespecified_bf16_ranks'] == [1024, 1536]; "
        "assert payload['target_projection']['mathematical_weight_shape'] == [2048, 8192]; "
        "assert payload['expected_tensor_sizes']['components_bytes']['train_moment_fp32_bytes'] == 2048*2048*4; "
        "assert payload['expected_tensor_sizes']['components_bytes']['weight_fp32_bytes'] == 2048*8192*4; "
        "assert payload['proposed_remote_bounds']['proposed_timeout_seconds'] == 900; "
        "assert (run_dir / 'dry_run.json').is_file(); "
        "print(json.dumps({'status': 'ok', 'run_dir': str(run_dir), 'plan_kind': plan['plan_kind']}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "dry")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["status"] == "ok"
    assert payload["plan_kind"] == "pythia_projection_offline_dry_run"
    # Also exercise CLI dry-run with an explicit output root.
    cli = subprocess.run(
        [sys.executable, str(DRY_RUN_SCRIPT), "dry-run", "--output-root", str(tmp_path / "cli")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == 0, cli.stderr
    assert len(list((tmp_path / "cli").rglob("dry_run.json"))) == 1


def test_config_validation_and_revision_resolution() -> None:
    with pytest.raises(ValueError, match="cpu_threads"):
        _small_config(cpu_threads=4)
    with pytest.raises(ValueError, match="test split"):
        _small_config(validation_split="test")
    with pytest.raises(ValueError, match="disjoint"):
        _small_config(train_split="train", validation_split="train")
    with pytest.raises(ValueError, match="bf16 rank"):
        _small_config(bf16_ranks=(2, 5))
    with pytest.raises(ValueError, match="alpha"):
        _small_config(alpha=-0.1)

    calls: list[tuple[str, str, str]] = []

    class FakeApi:
        def model_info(self, repo_id: str, revision: str = "main"):
            calls.append(("model", repo_id, revision))
            return SimpleNamespace(sha=f"model-sha-{repo_id}")

        def dataset_info(self, repo_id: str, revision: str = "main"):
            calls.append(("dataset", repo_id, revision))
            return SimpleNamespace(sha=f"dataset-sha-{repo_id}")

    config = _small_config(model_revision="main", dataset_revision="release")
    revisions = pp.resolve_revisions(config, api=FakeApi())
    assert revisions["model"]["resolved_revision"] == "model-sha-synthetic-model"
    assert revisions["tokenizer"]["resolved_revision"] == "model-sha-synthetic-tokenizer"
    assert revisions["dataset"]["resolved_revision"] == "dataset-sha-synthetic-dataset"
    assert revisions["dataset"]["config_name"] == "synthetic-config"
    assert ("model", "synthetic-model", "main") in calls
    assert ("model", "synthetic-tokenizer", "main") in calls
    assert ("dataset", "synthetic-dataset", "release") in calls

    class BadApi:
        def model_info(self, repo_id: str, revision: str = "main"):
            return SimpleNamespace(sha=None)

        def dataset_info(self, repo_id: str, revision: str = "main"):
            return SimpleNamespace(sha="x")

    with pytest.raises(pp.PythiaProjectionError, match="no commit sha"):
        pp.resolve_revisions(config, api=BadApi())


def test_wikitext_parser_top_level_articles_nested_headings_and_stable_ids() -> None:
    rows = [
        {"text": " = Article One = "},
        {"text": "first line"},
        {"text": ""},
        {"text": "paragraph two"},
        {"text": " = = Section One = = "},
        {"text": "section body"},
        {"text": "= = = Subsection A = = ="},
        {"text": "subsection body"},
        {"text": "==Compact Section=="},
        {"text": "compact body"},
        {"text": ""},
        {"text": " final paragraph "},
        {"text": " = "},
        {"text": " = Article Two = "},
        {"text": "second article body"},
        {"text": "  = = Nested = =  "},
        {"text": "nested body"},
        {"text": "=== Compact Sub ==="},
        {"text": "compact nested body"},
    ]
    articles = list(pp.iter_wikitext_articles(rows))
    assert len(articles) == 2
    first, second = articles
    assert first.title == "Article One"
    assert second.title == "Article Two"
    assert first.article_id != second.article_id
    assert first.article_id.startswith("wikitext2:")
    # Repeated parsing yields stable identifiers; duplicate titles get occurrence suffix.
    articles_again = list(pp.iter_wikitext_articles(rows))
    assert [a.article_id for a in articles_again] == [a.article_id for a in articles]
    duplicate = list(
        pp.iter_wikitext_articles(
            [{"text": "= Same =\nbody one"}, {"text": "= Same =\nbody two"}]
        )
    )
    assert len(duplicate) == 2
    assert duplicate[0].article_id != duplicate[1].article_id
    assert duplicate[1].article_id.endswith(":2")
    # Internal headings and blank-line paragraph breaks remain inside Article One.
    assert "Article One" in first.text
    assert "paragraph two" in first.text
    assert "Section One" in first.text and "subsection body" in first.text
    assert "compact body" in first.text
    assert "\n\n" in first.text
    assert "Article Two" not in first.text and "second article body" not in first.text
    assert "Article One" not in second.text
    assert "Nested" in second.text and "compact nested body" in second.text

    # Parse precedence: top-level spaced/compact article titles vs nested headings.
    assert pp._parse_wiki_heading("= Article =") == (1, "Article")
    assert pp._parse_wiki_heading(" = = Section = = ") == (2, "Section")
    assert pp._parse_wiki_heading("= = = Sub = = =") == (3, "Sub")
    assert pp._parse_wiki_heading("=Article=") == (1, "Article")
    assert pp._parse_wiki_heading("==Section==") == (2, "Section")
    assert pp._parse_wiki_heading("===Sub===") == (3, "Sub")
    assert pp._parse_wiki_heading("not a heading") is None


def test_document_boundaries_window_sampling_and_masks() -> None:
    rows = [
        {"text": "= Article One =\nfirst line\nsecond line"},
        {"text": ""},
        {"text": "paragraph two\ncontinues"},
        {"text": "   "},
        {"text": "= = Section = =\nsection body"},
        {"text": "= Article Two =\nmore text"},
    ]
    docs = list(pp.iter_wikitext_documents(rows))
    assert [index for index, _ in docs] == [0, 1]
    assert "Article One" in docs[0][1] and "paragraph two" in docs[0][1]
    assert "Section" in docs[0][1] and "Article Two" not in docs[0][1]
    assert "Article Two" in docs[1][1]

    token_docs = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11, 12], [13, 14]]
    pool = pp.build_non_overlapping_window_pool(token_docs, 4)
    assert [(w.document_index, w.start, w.end) for w in pool] == [
        (0, 0, 4),
        (0, 4, 5),
        (1, 0, 4),
        (1, 4, 7),
        (2, 0, 2),
    ]
    selected_a = pp.sample_windows(pool, target_rows=9, seed=11, role="train")
    selected_b = pp.sample_windows(pool, target_rows=9, seed=11, role="train")
    assert [(w.document_index, w.start, w.end) for w in selected_a] == [
        (w.document_index, w.start, w.end) for w in selected_b
    ]
    counts = pp.validate_window_selection(selected_a, target_rows=9)
    assert counts["eligible_rows"] == 9
    selected_other_role = pp.sample_windows(pool, target_rows=9, seed=11, role="validation")
    assert [(w.document_index, w.start, w.end) for w in selected_a] != [
        (w.document_index, w.start, w.end) for w in selected_other_role
    ]
    with pytest.raises(ValueError, match="only 14 available"):
        pp.sample_windows(pool, target_rows=15, seed=11, role="train")
    overlapping = [
        pp.TokenWindow(0, 0, 4, (1, 2, 3, 4)),
        pp.TokenWindow(0, 3, 5, (4, 5)),
    ]
    with pytest.raises(ValueError, match="overlapping"):
        pp.validate_window_selection(overlapping)

    torch = pytest.importorskip("torch")
    batches = pp._build_batches(selected_a, window_tokens=4, pad_token_id=0, batch_windows=2)
    assert len(batches) == (len(selected_a) + 1) // 2
    assert sum(batch["eligible_rows"] for batch in batches) == 9
    for batch in batches:
        input_ids = batch["input_ids"]
        mask = batch["attention_mask"]
        assert input_ids.shape == mask.shape
        assert mask.dtype == torch.long
        # Only right-padded rows have 0s; padded token IDs are the pad token (0).
        lengths = mask.sum(dim=1)
        for row_index, length in enumerate(lengths.tolist()):
            assert length > 0
            assert bool((input_ids[row_index, :length] != 0).all())
            assert bool((input_ids[row_index, length:] == 0).all())


def test_prepare_windows_loads_only_train_and_validation_splits() -> None:
    train_rows = [{"text": "= A =\n" + " ".join(f"t{i}" for i in range(30))}]
    validation_rows = [{"text": "v " * 40}]
    calls: list[tuple[str, str, str, str]] = []

    def loader(repo_id: str, config_name: str, *, split: str, revision: str):
        calls.append((repo_id, config_name, split, revision))
        if split == "train":
            return train_rows
        if split == "validation":
            return validation_rows
        raise AssertionError(f"unexpected split loaded: {split}")

    class FakeTokenizer:
        pad_token_id = None
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False):
            assert add_special_tokens is False
            return [1 + (ord(ch) % 5) for ch in text if not ch.isspace()]

    config = _small_config()
    revisions = {
        "train": "ignored",
        "dataset": {
            "repo_id": "synthetic-dataset",
            "config_name": "synthetic-config",
            "requested_revision": "main",
            "resolved_revision": "ds-sha",
        },
    }
    prepared = pp.prepare_sampled_windows(
        config, FakeTokenizer(), dataset_loader=loader, revisions=revisions
    )
    assert [call[2] for call in calls] == ["train", "validation"]
    assert prepared["splits_loaded"] == ["train", "validation"]
    assert prepared["test_split_loaded"] is False
    assert prepared["dataset_loading"]["mode"] == "injected_dataset_loader"
    assert prepared["train_selection"]["articles_touched"] >= 1
    assert prepared["train_selection"]["window_length_min"] >= 1
    assert prepared["validation_selection"]["window_length_min"] >= 1
    assert prepared["train_selection"]["eligible_rows"] == config.train_rows
    assert prepared["validation_selection"]["eligible_rows"] == config.validation_rows
    assert prepared["pad_token_id"] == 0
    assert prepared["pad_token_source"] == "eos_token_id"
    assert sum(w.length for w in prepared["train_windows"]) == config.train_rows
    assert sum(w.length for w in prepared["validation_windows"]) == config.validation_rows


def test_explicit_split_parquet_selection_never_downloads_test() -> None:
    files = [
        "wikitext-2-raw-v1/train-00000-of-00001.parquet",
        "wikitext-2-raw-v1/validation-00000-of-00001.parquet",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "README.md",
    ]
    calls = {"list": [], "download": [], "load": []}

    class FakeHubApi:
        def list_repo_files(self, repo_id, *, repo_type, revision):
            calls["list"].append((repo_id, repo_type, revision))
            return files

    def fake_download(*, repo_id, filename, repo_type, revision):
        calls["download"].append((repo_id, filename, repo_type, revision))
        return f"/synthetic/cache/{filename}"

    def fake_parquet_loader(data_files):
        calls["load"].append(dict(data_files))
        return {split: [{"text": f"{split} row"}] for split in data_files}

    config = _small_config(
        model_id="EleutherAI/pythia-1b",
        tokenizer_id="EleutherAI/pythia-1b",
        dataset_id="Salesforce/wikitext",
        dataset_config_name="wikitext-2-raw-v1",
    )
    revisions = {
        "dataset": {
            "repo_id": "Salesforce/wikitext",
            "config_name": "wikitext-2-raw-v1",
            "requested_revision": "main",
            "resolved_revision": "dataset-sha",
        }
    }
    splits, metadata = pp.load_dataset_splits(
        config,
        revisions,
        hub_api=FakeHubApi(),
        download_fn=fake_download,
        parquet_loader=fake_parquet_loader,
    )
    assert set(splits) == {"train", "validation"}
    assert calls["list"] == [("Salesforce/wikitext", "dataset", "dataset-sha")]
    downloaded = [call[1] for call in calls["download"]]
    assert downloaded == [
        "wikitext-2-raw-v1/train-00000-of-00001.parquet",
        "wikitext-2-raw-v1/validation-00000-of-00001.parquet",
    ]
    assert all("test" not in name for name in downloaded)
    assert set(calls["load"][0]) == {"train", "validation"}
    assert all("test" not in path for paths in calls["load"][0].values() for path in paths)
    assert metadata["mode"] == "explicit_split_parquet"
    assert metadata["test_split_loaded"] is False
    assert metadata["splits_loaded"] == ["train", "validation"]
    assert metadata["repo_parquet_files_ignored_count"] == 1
    assert "test" not in str(metadata["selected_relative_files"])


def test_pythia_tokenizer_uses_same_resolved_revision_as_checkpoint() -> None:
    calls = []

    class FakeApi:
        def model_info(self, repo_id, revision="main"):
            calls.append((repo_id, revision))
            return SimpleNamespace(sha="same-pythia-sha")

        def dataset_info(self, repo_id, revision="main"):
            return SimpleNamespace(sha="dataset-sha")

    config = _small_config(
        model_id="EleutherAI/pythia-1b",
        tokenizer_id="EleutherAI/pythia-1b",
        dataset_id="Salesforce/wikitext",
        dataset_config_name="wikitext-2-raw-v1",
    )
    revisions = pp.resolve_revisions(config, api=FakeApi())
    assert calls == [("EleutherAI/pythia-1b", "main")]
    assert revisions["model"]["resolved_revision"] == "same-pythia-sha"
    assert revisions["tokenizer"]["resolved_revision"] == "same-pythia-sha"
    with pytest.raises(pp.PythiaProjectionError, match="tokenizer_revision"):
        bad = _small_config(
            model_id="EleutherAI/pythia-1b",
            tokenizer_id="EleutherAI/pythia-1b",
            tokenizer_revision="other",
        )
        pp.resolve_revisions(bad, api=FakeApi())


def test_scoped_hook_cleanup_and_capture_mask_selection() -> None:
    torch = pytest.importorskip("torch")
    module = torch.nn.Linear(5, 3, bias=True)
    inputs = torch.randn(4, 5)
    seen: list[torch.Tensor] = []
    with pp.scoped_forward_pre_hook(module, lambda mod, args: seen.append(args[0].clone())):
        output = module(inputs)
    assert len(seen) == 1 and torch.allclose(seen[0], inputs)
    assert output.shape == (4, 3)
    assert pp.module_forward_pre_hook_count(module) == 0
    with pytest.raises(RuntimeError, match="boom"):
        with pp.scoped_forward_pre_hook(
            module, lambda mod, args: (_ for _ in ()).throw(RuntimeError("boom"))
        ):
            module(inputs)
    assert pp.module_forward_pre_hook_count(module) == 0

    config = pp.offline_synthetic_config()
    model = pp._make_synthetic_tiny_model(config)
    target_info = pp.locate_dense_expansion_module(model, config)
    target = target_info["module"]
    train_windows, validation_windows, data_meta = pp._make_offline_synthetic_windows(config)
    train_batches = pp._build_batches(
        train_windows, window_tokens=config.window_tokens, pad_token_id=0, batch_windows=config.batch_windows
    )
    validation_batches = pp._build_batches(
        validation_windows,
        window_tokens=config.window_tokens,
        pad_token_id=0,
        batch_windows=config.batch_windows,
    )
    forward_calls = {"count": 0}

    def model_forward(input_ids, attention_mask):
        forward_calls["count"] += 1
        return model(input_ids=input_ids, attention_mask=attention_mask)

    accumulator, train_meta = pp.accumulate_train_moment_via_hook(
        model_forward=model_forward,
        target_module=target,
        batches=train_batches,
        device="cpu",
        in_features=config.expected_in_features,
        dtype=torch.float32,
    )
    assert train_meta["eligible_rows"] == config.train_rows
    assert train_meta["hook_count_after"] == 0
    assert pp.module_forward_pre_hook_count(target) == 0
    # Expected covariance from manually selected padded-mask rows.
    selected = []
    with torch.inference_mode():
        for batch in train_batches:
            hidden = model.embed(batch["input_ids"])
            selected.append(hidden[batch["attention_mask"].bool()].float())
    expected_x = torch.cat(selected, dim=0)
    expected_cov = expected_x.T @ expected_x / expected_x.shape[0]
    assert torch.allclose(accumulator.covariance(), expected_cov, rtol=1e-5, atol=1e-6)

    captured, validation_meta = pp.capture_validation_inputs_via_hook(
        model_forward=model_forward,
        target_module=target,
        batches=validation_batches,
        device="cpu",
        expected_rows=config.validation_rows,
    )
    assert validation_meta["rows"] == config.validation_rows
    assert validation_meta["hook_count_after"] == 0
    assert pp.module_forward_pre_hook_count(target) == 0
    expected_validation = []
    with torch.inference_mode():
        for batch in validation_batches:
            hidden = model.embed(batch["input_ids"])
            expected_validation.append(
                hidden[batch["attention_mask"].bool()].to(dtype=torch.bfloat16)
            )
    expected_val = torch.cat(expected_validation, dim=0)
    assert torch.allclose(captured.float(), expected_val.float(), rtol=1e-6, atol=1e-6)
    equivalence = pp.verify_dense_module_equivalence(target, captured[: config.capture_slice_rows])
    assert equivalence["passed"] is True
    assert equivalence["bias_applied"] is True
    # Bias placement check for factored forward: original bias only after second product.
    from efficient_deep_learning.low_rank import LowRankFactors

    k, n, r = config.expected_in_features, config.expected_out_features, 2
    factors = LowRankFactors(
        A=torch.randn(k, r, dtype=torch.float32),
        B=torch.randn(r, n, dtype=torch.float32),
        rank=r,
        input_features=k,
        output_features=n,
    )
    bias = torch.randn(n, dtype=torch.float32)
    x_slice = captured[:config.capture_slice_rows].float()
    expected_bias_forward = (x_slice @ factors.A) @ factors.B + bias
    assert torch.allclose(factors.forward(x_slice, bias), expected_bias_forward)
    assert torch.allclose(factors.forward(x_slice), (x_slice @ factors.A) @ factors.B)


def test_target_module_validation_and_reference_model_loader_mock() -> None:
    torch = pytest.importorskip("torch")
    config = pp.offline_synthetic_config()
    model = pp._make_synthetic_tiny_model(config)
    info = pp.locate_dense_expansion_module(model, config)
    assert info["module_name"] == "layers.0.mlp.dense_h_to_4h"
    assert info["stored_weight_shape"] == [8, 12]
    assert info["math_weight_shape"] == [12, 8]
    assert info["bias_present"] is True
    bad_config = _small_config(block_index=1)
    with pytest.raises(pp.PythiaProjectionError, match="out of range"):
        pp.locate_dense_expansion_module(model, bad_config)
    bad_shape = _small_config(expected_in_features=11)
    with pytest.raises(pp.PythiaProjectionError, match="shape mismatch"):
        pp.locate_dense_expansion_module(model, bad_shape)

    revisions = {
        "model": {
            "repo_id": config.model_id,
            "requested_revision": "main",
            "resolved_revision": "resolved-model-sha",
        }
    }
    loader_calls = []

    def fake_loader(repo_id: str, **kwargs):
        loader_calls.append((repo_id, kwargs))
        return model

    loaded_model, target_info, software = pp.load_reference_model(
        config, revisions, device="cpu", model_loader=fake_loader
    )
    assert loaded_model is model
    assert loader_calls[0][0] == config.model_id
    assert loader_calls[0][1]["revision"] == "resolved-model-sha"
    assert loader_calls[0][1]["torch_dtype"] is torch.bfloat16
    assert target_info["stored_weight_shape"] == [8, 12]
    assert "module" in target_info and target_info["module"] is info["module"]
    assert target_info["bf16_loading_kwarg"] == "torch_dtype"
    assert target_info["model_eval_mode"] is True
    assert target_info["parameters_require_grad"] is False
    assert "torch" in software and "python" in software

    class ModelWithHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(2, 2)

    with pytest.raises(pp.PythiaProjectionError, match="lm_head"):
        pp.load_reference_model(
            config, revisions, device="cpu", model_loader=lambda *a, **k: ModelWithHead()
        )


def test_numerics_match_direct_formulas_decomposition_reuse_and_bf16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(123)
    k, n = 12, 8
    config = _small_config(ranks=(2, 3, 4), bf16_ranks=(2, 3))
    weight_bf16 = (
        torch.randn(k, n, dtype=torch.float32, generator=generator).to(torch.bfloat16)
    )
    bias_bf16 = torch.randn(n, dtype=torch.float32, generator=generator).to(torch.bfloat16)
    train_inputs = torch.randn(
        config.train_rows, k, dtype=torch.float32, generator=generator
    ).to(torch.bfloat16)
    validation_inputs = torch.randn(
        config.validation_rows, k, dtype=torch.float32, generator=generator
    ).to(torch.bfloat16)
    from efficient_deep_learning.low_rank import InputMomentAccumulator, regularized_weighted_error

    accumulator = InputMomentAccumulator(k, dtype=torch.float32)
    accumulator.update(train_inputs)
    moment = accumulator.covariance()
    lambda_reg = config.alpha * float(torch.trace(moment).item()) / k

    original_svd = torch.linalg.svd
    call_count = {"count": 0}

    def counting_svd(*args, **kwargs):
        call_count["count"] += 1
        return original_svd(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", counting_svd)
    result = pp.analyze_projection_numerics(
        weight_bf16=weight_bf16,
        bias_bf16=bias_bf16,
        train_moment_fp32=moment,
        validation_inputs_bf16=validation_inputs,
        config=config,
        device="cpu",
    )
    # One economy SVD of W and one of R W reused over all ranks/methods.
    assert call_count["count"] == 2
    assert len(result["metrics"]) == 6
    assert len(result["bf16_metrics"]) == 4
    assert all(check["passed"] for check in result["checks"])
    assert result["spectrum_summary"]["W"]["stable_rank"] <= min(k, n)
    assert result["spectrum_summary"]["R_W"]["stable_rank"] <= min(k, n)
    assert len(result["spectra"]) == 2 * min(k, n)

    weight_fp32 = weight_bf16.float()
    inputs_fp32 = validation_inputs.float()
    denom = float(torch.sum((inputs_fp32 @ weight_fp32).double().square()).item())
    for row in result["metrics"]:
        rank = row["rank"]
        method = row["method"]
        # Recompute direct metrics from the same low-rank operator states.
        if method == "truncated_svd":
            from efficient_deep_learning.low_rank import TruncatedSVD

            state = TruncatedSVD(weight_fp32)
            factors = state.factors(rank)
        else:
            from efficient_deep_learning.low_rank import ActivationAwareSVD

            state = ActivationAwareSVD(weight_fp32, moment, regularization=lambda_reg)
            factors = state.factors(rank)
        approx = factors.reconstruct()
        residual = weight_fp32 - approx
        direct_weight_sq = float(torch.sum(residual.double().square()).item())
        direct_num = float(torch.sum((inputs_fp32 @ residual).double().square()).item())
        assert row["weight_squared_error"] == pytest.approx(direct_weight_sq, rel=1e-6, abs=1e-8)
        assert row["validation_output_numerator_squared"] == pytest.approx(direct_num, rel=1e-5, abs=1e-8)
        assert row["relative_squared_validation_output_error"] == pytest.approx(
            direct_num / denom, rel=1e-5, abs=1e-8
        )
        direct_objective = regularized_weighted_error(
            weight_fp32, approx, moment, regularization=lambda_reg
        )
        assert row["train_regularized_objective_squared"] == pytest.approx(
            direct_objective, rel=1e-5, abs=1e-8
        )

    # Direct BF16 two-product error against the dense BF16 output (before bias/GELU).
    from efficient_deep_learning.low_rank import TruncatedSVD

    rank = 2
    trunc_state = TruncatedSVD(weight_fp32)
    factors = trunc_state.factors(rank)
    a_bf16 = factors.A.to(torch.bfloat16)
    b_bf16 = factors.B.to(torch.bfloat16)
    dense_bf16 = torch.nn.functional.linear(validation_inputs, weight_bf16.T)
    hidden_bf16 = torch.nn.functional.linear(validation_inputs, a_bf16.T)
    fact_bf16 = torch.nn.functional.linear(hidden_bf16, b_bf16.T)
    direct_bf16_rel = float(
        torch.sum((fact_bf16.float() - dense_bf16.float()).double().square()).item()
        / torch.sum(dense_bf16.float().double().square()).item()
    )
    bf16_row = [
        row
        for row in result["bf16_metrics"]
        if row["method"] == "truncated_svd" and row["rank"] == rank
    ][0]
    assert bf16_row["bf16_two_product_vs_dense_bf16_relative_sq_output_error"] == pytest.approx(
        direct_bf16_rel, rel=1e-5, abs=1e-9
    )
    assert bf16_row["bf16_bias_included"] is False
    assert bf16_row["bf16_gelu_included"] is False
    assert bf16_row["fp32_approx_relative_sq_validation_output_error"] >= 0.0
    assert bf16_row["factor_rounding_incremental_relative_sq_validation_output_error"] >= 0.0


def test_offline_full_fixture_writes_compact_outputs_without_weights_or_text(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    config = pp.offline_synthetic_config()
    result = pp.run_offline_synthetic_fixture(tmp_path, config=config)
    run_dir = Path(result["run_dir"])
    assert result["status"] == "completed"
    files = sorted(path.name for path in run_dir.iterdir())
    assert files == [
        "bf16_metrics.csv",
        "metadata.json",
        "metrics.csv",
        "spectra.csv",
        "train_moment.pt",
    ]
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert metadata["counts"]["train_rows"] == config.train_rows
    assert metadata["counts"]["validation_rows"] == config.validation_rows
    assert metadata["capture"]["hook_count_after"] == 0
    assert metadata["capture"]["module_equivalence"]["passed"] is True
    assert metadata["capture"]["module_equivalence"]["bias_applied"] is True
    assert metadata["data"]["train_selection"]["eligible_rows"] == config.train_rows
    assert metadata["data"]["validation_selection"]["eligible_rows"] == config.validation_rows
    assert metadata["data"]["test_split_loaded"] is False
    assert metadata["data"]["dataset_loading"]["splits_loaded"] == ["train", "validation"]
    assert metadata["data"]["train_selection"]["articles_touched"] >= 1
    assert metadata["data"]["validation_selection"]["articles_touched"] >= 1
    assert metadata["data"]["train_selection"]["window_length_min"] >= 1
    assert metadata["data"]["validation_selection"]["window_length_max"] <= config.window_tokens
    assert metadata["forward_mode"]["target_module_eval_mode"] is True
    assert metadata["forward_mode"]["cache_disabled"] is True
    assert metadata["capture"]["module_equivalence"]["actual_dense_module_called_outside_hook"] is True
    assert metadata["capture"]["module_equivalence"]["module_eval_mode"] is True
    assert metadata["preparation_comparison"]["cpu_backend"]["reused_for_experiment"] is True
    assert metadata["activation_metric"]["lambda_reg"] > 0.0
    assert metadata["activation_metric"]["alpha"] == pytest.approx(config.alpha)
    assert metadata["preparation_comparison"]["cpu_backend"]["status"] == "completed"
    assert metadata["preparation_comparison"]["gpu_backend"]["status"] == "not_run"
    assert metadata["preparation_comparison"]["gpu_unavailable"] is True
    assert all(check["passed"] for check in metadata["checks"])
    assert metadata["precision"]["reference_weight_dtype"] == "torch.bfloat16"
    assert metadata["precision"]["analysis_weight_dtype"] == "torch.float32"
    assert metadata["spectrum_summary"]["W"]["stable_rank"] > 0.0
    assert metadata["spectrum_summary"]["R_W"]["stable_rank"] > 0.0
    assert metadata["train_moment"]["shape"] == [12, 12]
    assert metadata["train_moment"]["dtype"] == "torch.float32"
    assert len(metadata["train_moment"]["sha256"]) == 64
    moment = torch.load(run_dir / "train_moment.pt", weights_only=True)
    assert moment.shape == (12, 12) and moment.dtype is torch.float32
    metrics_rows = list(csv.DictReader((run_dir / "metrics.csv").open(newline="")))
    assert len(metrics_rows) == 6
    bf16_rows = list(csv.DictReader((run_dir / "bf16_metrics.csv").open(newline="")))
    assert len(bf16_rows) == 4
    spectra_rows = list(csv.DictReader((run_dir / "spectra.csv").open(newline="")))
    assert len(spectra_rows) == 2 * min(config.expected_in_features, config.expected_out_features)
    assert {row["matrix"] for row in spectra_rows} == {"W", "R_W"}
    # Compact outputs must not contain private/local paths or activation/text dumps.
    for path in run_dir.iterdir():
        if path.suffix in (".json", ".csv"):
            text = path.read_text(encoding="utf-8")
            assert str(tmp_path) not in text
            assert "/Users/" not in text
            assert "andrestroiano" not in text


def test_cpu_svd_preparation_comparison_and_spawn_path(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    weight = torch.randn(8, 5, dtype=torch.float32)
    completed = pp.measure_cpu_economy_svd(weight, threads=2, timeout_seconds=10.0)
    assert completed["status"] == "completed"
    assert completed["singular_value_count"] == 5
    assert completed["elapsed_seconds"] >= 0.0
    assert completed["peak_rss_bytes"] >= completed["baseline_rss_bytes_before_svd"]
    timed_out = pp.measure_cpu_economy_svd(weight, threads=2, timeout_seconds=0.0)
    assert timed_out["status"] == "timeout"
    spawned = pp.measure_cpu_economy_svd(
        weight, threads=2, timeout_seconds=30.0, start_method="spawn"
    )
    assert spawned["status"] == "completed", spawned
    assert spawned["start_method"] == "spawn"

    metadata, reusable_state = pp.compare_economy_svd_backends(
        weight, device="cpu", cpu_threads=2, cpu_time_bound_seconds=10.0
    )
    assert reusable_state is not None
    assert reusable_state.input_features == 8 and reusable_state.output_features == 5
    assert metadata["gpu_unavailable"] is True
    assert metadata["gpu_backend"]["status"] == "not_run"
    assert metadata["cpu_backend"]["status"] == "completed"
    assert metadata["cpu_backend"]["mode"] == "in_process_cpu_only_fixture"
    assert metadata["cpu_backend"]["reused_for_experiment"] is True
    assert metadata["transfer"] is None
    assert metadata["weight_shape"] == [8, 5]
    assert metadata["weight_dtype"] == "torch.float32"

    # A CPU child-process exception/timeout is isolated from GPU continuation logic.
    original_measure = pp.measure_cpu_economy_svd
    monkeypatch.setattr(
        pp,
        "measure_cpu_economy_svd",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("child failed")),
    )
    guarded = pp._guarded_cpu_svd_comparison(
        weight, threads=2, timeout_seconds=1.0
    )
    assert guarded["status"] == "failed"
    assert "child failed" in guarded["error"]
    monkeypatch.setattr(pp, "measure_cpu_economy_svd", original_measure)


def test_real_orchestrator_uses_train_validation_roles_and_records_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    config = pp.offline_synthetic_config()
    model = pp._make_synthetic_tiny_model(config)
    target_info = pp.locate_dense_expansion_module(model, config)
    train_windows, validation_windows, _ = pp._make_offline_synthetic_windows(config)
    fake_revisions = {
        "model": {"repo_id": config.model_id, "requested_revision": "main", "resolved_revision": "m-sha"},
        "tokenizer": {"repo_id": config.tokenizer_id, "requested_revision": "main", "resolved_revision": "t-sha"},
        "dataset": {"repo_id": config.dataset_id, "config_name": config.dataset_config_name, "requested_revision": "main", "resolved_revision": "d-sha"},
    }
    monkeypatch.setattr(pp, "resolve_revisions", lambda config, api=None: fake_revisions)
    monkeypatch.setattr(pp, "load_tokenizer_reference", lambda config, revisions: object())
    prepared = {
        "train_windows": train_windows,
        "validation_windows": validation_windows,
        "train_pool_counts": {"documents": 1, "window_count": 10, "window_rows_available": 100},
        "validation_pool_counts": {"documents": 1, "window_count": 10, "window_rows_available": 100},
        "train_selection": {"eligible_rows": config.train_rows},
        "validation_selection": {"eligible_rows": config.validation_rows},
        "pad_token_id": 0,
        "pad_token_source": "eos_token_id",
        "splits_loaded": ["train", "validation"],
        "test_split_loaded": False,
        "dataset_loading": {"mode": "test", "splits_loaded": ["train", "validation"], "test_split_loaded": False},
        "window_policy": {"seed": config.seed},
    }
    monkeypatch.setattr(pp, "prepare_sampled_windows", lambda *a, **k: prepared)
    monkeypatch.setattr(
        pp,
        "load_reference_model",
        lambda config, revisions, device, model_loader=None: (
            model,
            target_info,
            {"torch": "fake"},
        ),
    )
    captured_call = {}

    def fake_pipeline(**kwargs):
        captured_call.update(kwargs)
        Path(kwargs["output_dir"]).mkdir(parents=True, exist_ok=True)
        return {
            "status": "completed",
            "run_dir": str(kwargs["output_dir"]),
            "metadata": {"counts": {"train_rows": config.train_rows}},
            "metrics": [],
            "bf16_metrics": [],
            "spectrum_summary": {},
            "checks": [],
            "function_duration_seconds": 0.0,
        }

    monkeypatch.setattr(pp, "run_projection_pipeline", fake_pipeline)
    # Target module identity must match for the stub pipeline path.
    monkeypatch.setattr(
        pp,
        "locate_dense_expansion_module",
        lambda model, config: target_info,
    )
    result = pp.run_real_pythia_projection(config, run_root=tmp_path, device="cpu")
    assert result["status"] == "completed"
    assert captured_call["config"] == config
    assert captured_call["pad_token_id"] == 0
    assert captured_call["perform_preparation_comparison"] is True
    assert captured_call["revisions"] == fake_revisions
    assert captured_call["data_metadata"]["test_split_loaded"] is False
    assert captured_call["data_metadata"]["splits_loaded"] == ["train", "validation"]
    assert captured_call["data_metadata"]["dataset_loading"]["test_split_loaded"] is False
    assert captured_call["data_metadata"]["model_forward_options"]["use_cache"] is False
    assert captured_call["setup_timings"]["model_load_seconds"] >= 0.0
    assert result["revisions"] == fake_revisions


def test_real_orchestrator_with_actual_load_reference_model_and_tiny_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    config = pp.offline_synthetic_config()
    model = pp._make_synthetic_tiny_model(config)
    train_windows, validation_windows, data_meta = pp._make_offline_synthetic_windows(config)
    fake_revisions = {
        "model": {"repo_id": config.model_id, "requested_revision": "synthetic", "resolved_revision": "m-sha"},
        "tokenizer": {"repo_id": config.tokenizer_id, "requested_revision": "synthetic", "resolved_revision": "m-sha"},
        "dataset": {"repo_id": config.dataset_id, "config_name": config.dataset_config_name, "requested_revision": "synthetic", "resolved_revision": "d-sha"},
    }
    monkeypatch.setattr(pp, "resolve_revisions", lambda config, api=None: fake_revisions)
    monkeypatch.setattr(pp, "load_tokenizer_reference", lambda config, revisions: object())
    prepared = {
        "train_windows": train_windows,
        "validation_windows": validation_windows,
        "train_pool_counts": data_meta["train_pool_counts"],
        "validation_pool_counts": data_meta["validation_pool_counts"],
        "train_selection": data_meta["train_selection"],
        "validation_selection": data_meta["validation_selection"],
        "pad_token_id": 0,
        "pad_token_source": "synthetic_pad_zero",
        "splits_loaded": ["train", "validation"],
        "test_split_loaded": False,
        "dataset_loading": data_meta["dataset_loading"],
        "window_policy": data_meta["window_policy"],
    }
    monkeypatch.setattr(pp, "prepare_sampled_windows", lambda *a, **k: prepared)
    result = pp.run_real_pythia_projection(
        config,
        run_root=tmp_path,
        device="cpu",
        model_loader=lambda *a, **k: model,
    )
    assert result["status"] == "completed"
    run_dir = Path(result["run_dir"])
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["counts"]["train_rows"] == config.train_rows
    assert metadata["counts"]["validation_rows"] == config.validation_rows
    assert metadata["data"]["dataset_loading"]["mode"] == "synthetic_offline_fixture"
    assert metadata["target"]["module_name"] == "layers.0.mlp.dense_h_to_4h"
    assert metadata["capture"]["module_equivalence"]["passed"] is True
    assert all(check["passed"] for check in metadata["checks"])


def test_modal_entry_is_bounded_and_offline_safe() -> None:
    modal = pytest.importorskip("modal")
    module = _load_module("modal_a10_pythia_projection_test", MODAL_SCRIPT)
    assert module.PILOT_GPU == "A10"
    assert module.PILOT_TIMEOUT_SECONDS == 900
    assert module.PILOT_MAX_CONTAINERS == 1
    assert module.PILOT_RETRIES == 0
    assert module.PILOT_EXPECTED_GPU_CAPABILITY == "8.6"
    assert module.PILOT_GPU == "A10"
    assert isinstance(module.run_a10_pythia_projection, modal.Function)
    assert module.run_a10_pythia_projection._spec_.gpus == "A10"
    assert callable(module.main)
    source = MODAL_SCRIPT.read_text(encoding="utf-8")
    assert "timeout=PILOT_TIMEOUT_SECONDS" in source
    assert "max_containers=PILOT_MAX_CONTAINERS" in source
    assert "retries=PILOT_RETRIES" in source
    assert "gpu=PILOT_GPU" in source
    assert "modal.Secret" not in source
    assert "modal.Volume" not in source
    assert "transformers" in source and "datasets" in source
    assert "huggingface_hub" in source
