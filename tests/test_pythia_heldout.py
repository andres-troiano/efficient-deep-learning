"""Offline focused tests for M2.7 final held-out Pythia-1B evaluation."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from efficient_deep_learning import pythia_full_model as fm
from efficient_deep_learning import pythia_heldout as ho
from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_tokenizer():
    vocab = 17

    class _Tokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def encode(self, text, add_special_tokens=False):
            ids = []
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("=") and stripped.endswith("="):
                    continue
                for word in stripped.split():
                    if word.startswith("t") and word[1:].isdigit():
                        ids.append(int(word[1:]) % vocab)
                    else:
                        ids.append(1 + (sum(ord(ch) for ch in word) % (vocab - 1)))
            return ids

        def decode(self, tokens, skip_special_tokens=False):
            return " ".join(f"t{int(token)}" for token in tokens)

    return _Tokenizer()


def _make_tiny_heldout_lm(k=8, n=12, layers=2, vocab=17, seed=123):
    torch = pytest.importorskip("torch")

    class _Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.dense_h_to_4h = torch.nn.Linear(k, n, bias=True)
            self.mlp.dense_4h_to_h = torch.nn.Linear(n, k, bias=True)

        def forward(self, hidden, attention_mask=None, **kwargs):
            mask = (
                attention_mask.to(dtype=hidden.dtype).unsqueeze(-1)
                if attention_mask is not None
                else torch.ones_like(hidden[..., :1])
            )
            denom = torch.clamp(torch.cumsum(mask, dim=1), min=1.0)
            causal = torch.cumsum(hidden * mask, dim=1) / denom
            mlp = self.mlp.dense_4h_to_h(
                torch.nn.functional.gelu(self.mlp.dense_h_to_4h(causal))
            )
            return hidden + mlp

    class _Backbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_in = torch.nn.Embedding(vocab, k)
            self.layers = torch.nn.ModuleList([_Layer() for _ in range(layers)])

        def forward(self, input_ids, attention_mask=None, use_cache=False, **kwargs):
            hidden = self.embed_in(input_ids)
            for layer in self.layers:
                hidden = layer(hidden, attention_mask=attention_mask)
            return SimpleNamespace(last_hidden_state=hidden, cache=None)

    class _LM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gpt_neox = _Backbone()
            self.lm_head = torch.nn.Linear(k, vocab, bias=False)
            self.config = SimpleNamespace(
                hidden_size=k,
                intermediate_size=n,
                num_hidden_layers=layers,
                vocab_size=vocab,
                tie_word_embeddings=False,
                _attn_implementation="sdpa",
            )

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, attention_mask=None, use_cache=False, **kwargs):
            hidden = self.gpt_neox(
                input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).last_hidden_state
            return SimpleNamespace(logits=self.lm_head(hidden), cache=None)

    model = _LM()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.copy_(
                    torch.randn(module.weight.shape, generator=gen, dtype=torch.float32)
                    * 0.2
                )
                if module.bias is not None:
                    module.bias.copy_(
                        torch.randn(module.bias.shape, generator=gen, dtype=torch.float32)
                        * 0.05
                    )
            elif isinstance(module, torch.nn.Embedding):
                module.weight.copy_(
                    torch.randn(module.weight.shape, generator=gen, dtype=torch.float32)
                    * 0.2
                )
    model = model.to(dtype=torch.bfloat16)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _tiny_base(**overrides):
    defaults = dict(
        model_id="synthetic-model",
        tokenizer_id="synthetic-model",
        dataset_id="synthetic-dataset",
        dataset_config_name="synthetic-config",
        model_revision=None,
        tokenizer_revision=None,
        dataset_revision=None,
        layer_indices=(0, 1),
        expected_in_features=8,
        expected_out_features=12,
        train_rows=8,
        train_window_tokens=4,
        seed=17,
        alpha=0.02,
        methods=("truncated_svd", "activation_aware_svd"),
        ranks=(2, 4),
        expected_validation_articles=2,
        expected_exclusions=0,
        excluded_validation_article_ids=(),
        eval_window_tokens=4,
        eval_stride_tokens=2,
        eval_batch_windows=2,
        head_position_chunk=4,
        kl_max_positions=4,
        model_check_tokens=5,
        train_batch_windows=2,
        cpu_threads=2,
        device="cpu",
    )
    defaults.update(overrides)
    return fm.full_model_config(**defaults)


def _tiny_heldout_config(**overrides):
    base_overrides = overrides.pop("base", {})
    defaults = dict(
        partial_layers=(0,),
        bootstrap_resamples=100,
        bootstrap_seed=2027,
        relative_ppl_tolerance=0.05,
        test_split="test",
    )
    defaults.update(overrides)
    return ho.HeldoutConfig(base=_tiny_base(**base_overrides), **defaults)


def _tiny_rows():
    train_rows = [
        {
            "text": "= Train A =\n"
            + "\n".join(
                ["t1 t2 t3 t4 t5 t6 t7 t8"] * 4
            )
        }
    ]
    test_rows = [
        {"text": "= Test A =\nt1 t2 t3 t4 t5"},
        {"text": "= Test B =\nt2 t3 t4 t5 t6 t7 t8 t9 t10"},
        {"text": "= Test C =\nt3 t4"},
    ]
    return train_rows, test_rows


def test_fixed_six_conditions_and_static_weight_savings() -> None:
    config = ho.default_heldout_config(device="cuda")
    specs = ho.condition_specs(config)
    assert [s["condition_id"] for s in specs] == [
        "dense",
        "activation_aware_svd_r1024",
        "truncated_svd_r1024",
        "activation_aware_svd_r1536",
        "truncated_svd_r1536",
        "activation_aware_svd_r1536_layers0_7",
    ]
    assert [s["method"] for s in specs] == [
        "dense",
        "activation_aware_svd",
        "truncated_svd",
        "activation_aware_svd",
        "truncated_svd",
        "activation_aware_svd",
    ]
    assert all(s["alpha"] == pytest.approx(1e-3) for s in specs if s["method"] == "activation_aware_svd")
    assert all(s["alpha"] is None for s in specs if s["method"] == "truncated_svd")
    assert specs[-1]["selected_on_validation"] is True
    assert specs[-1]["replaced_layers"] == tuple(range(8))
    assert all(s["replaced_layers"] == tuple(range(16)) for s in specs[1:5])
    savings = {
        s["condition_id"]: ho.static_weight_savings(config, s)["static_bf16_savings_mib"]
        for s in specs
    }
    assert savings["dense"] == pytest.approx(0.0)
    assert savings["activation_aware_svd_r1024"] == pytest.approx(192.0)
    assert savings["truncated_svd_r1024"] == pytest.approx(192.0)
    assert savings["activation_aware_svd_r1536"] == pytest.approx(32.0)
    assert savings["truncated_svd_r1536"] == pytest.approx(32.0)
    assert savings["activation_aware_svd_r1536_layers0_7"] == pytest.approx(16.0)
    plan = ho.build_analysis_plan(config)
    assert plan["recorded_before_test_download"] is True
    assert plan["test_values_unseen_at_recording"] is True
    assert [c["rank"] for c in plan["h3_primary_contrasts"]] == [1024, 1536]
    assert plan["bootstrap"]["resamples"] == 5000
    assert plan["bootstrap"]["seed"] == 2027
    assert plan["bootstrap"]["unit"] == "whole articles"
    assert plan["calibration"]["no_test_inputs_in_calibration_or_fitting"] is True
    assert plan["scoring"]["no_kl_study"] is True


def test_tokenize_all_test_articles_includes_every_article_and_exact_target_counts() -> None:
    tokenizer = _tiny_tokenizer()
    train_rows, test_rows = _tiny_rows()
    articles, metadata = ho.tokenize_all_test_articles(test_rows, tokenizer)
    assert [a.length for a in articles] == [5, 9, 2]
    assert metadata["article_count"] == 3
    assert metadata["token_count"] == 16
    assert metadata["total_eligible_targets"] == 13
    assert [row["target_count"] for row in metadata["per_article_target_counts"]] == [4, 8, 1]
    assert metadata["excluded_by_outcome_or_length"] is False
    # Length-zero/one articles are retained with zero eligible targets.
    class _OneTokenTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1] if "One" in text else []
    rows = [{"text": "= Zero =\nignore"}, {"text": "= One =\nignore"}]
    articles2, metadata2 = ho.tokenize_all_test_articles(rows, _OneTokenTokenizer())
    assert [a.length for a in articles2] == [0, 1]
    assert [row["target_count"] for row in metadata2["per_article_target_counts"]] == [0, 0]
    assert metadata2["total_eligible_targets"] == 0
    # Train-only fixed article tokenization never sees test rows.
    train_articles = ho.tokenize_train_fixed_articles(train_rows, tokenizer)
    assert train_articles and all(a.article_id.startswith("wikitext2:") for a in train_articles)
    train_ids = {a.article_id for a in train_articles}
    test_ids = {a.article_id for a in articles}
    assert train_ids.isdisjoint(test_ids)


def test_analyze_heldout_rows_weighted_nll_contrasts_bootstrap_and_thresholds() -> None:
    conditions = [
        "dense",
        "activation_aware_svd_r1024",
        "truncated_svd_r1024",
        "activation_aware_svd_r1536",
        "truncated_svd_r1536",
        "activation_aware_svd_r1536_layers0_7",
    ]
    counts = [10, 20, 30]
    rows = []
    for i, count in enumerate(counts):
        rows.append(
            {
                "condition_id": "dense",
                "article_index": i,
                "article_id": f"wikitext2:a{i}",
                "target_count": count,
                "nll_sum": 2.0 * count,
            }
        )
    # AA1024 better than T1024; candidate +2.5% PPL; T1024 huge.
    for cid, base_per_token, offset in (
        ("activation_aware_svd_r1024", 2.0, 0.0),
        ("truncated_svd_r1024", 3.0, 0.0),
        ("activation_aware_svd_r1536", 2.02, 0.0),
        ("truncated_svd_r1536", 2.1, 0.0),
        ("activation_aware_svd_r1536_layers0_7", 2.0 + math.log(1.025), 0.0),
    ):
        for i, count in enumerate(counts):
            rows.append(
                {
                    "condition_id": cid,
                    "article_index": i,
                    "article_id": f"wikitext2:a{i}",
                    "target_count": count,
                    "nll_sum": base_per_token * count + offset,
                }
            )
    analysis = ho.analyze_heldout_rows(
        rows,
        condition_ids=conditions,
        resamples=200,
        seed=2027,
        tolerance=0.05,
    )
    assert analysis["n_articles"] == 3
    assert analysis["total_tokens"] == sum(counts)
    dense = analysis["points"]["dense"]
    assert dense["mean_nll_nats"] == pytest.approx(2.0)
    assert analysis["points"]["activation_aware_svd_r1024"]["mean_nll_nats"] == pytest.approx(2.0)
    assert analysis["points"]["truncated_svd_r1024"]["mean_nll_nats"] == pytest.approx(3.0)
    assert analysis["points"]["activation_aware_svd_r1536_layers0_7"]["percent_perplexity_change_vs_dense"] == pytest.approx(2.5, rel=1e-9)
    assert analysis["tolerance_table"]["activation_aware_svd_r1536_layers0_7"]["interval_status"] == "completely_below"
    assert analysis["tolerance_table"]["truncated_svd_r1024"]["interval_status"] == "completely_above"
    # Contrasts: AA1024 differs from T1024 by -1 nats/token with zero-width CI.
    c1024 = analysis["contrasts"]["activation_aware_minus_truncated_r1024"]
    assert c1024["point_nll_delta_activation_minus_truncated"] == pytest.approx(-1.0)
    assert c1024["negative_favors_activation_aware"] is True
    assert c1024["interval_crosses_zero"] is False
    c1536 = analysis["contrasts"]["activation_aware_minus_truncated_r1536"]
    assert c1536["point_nll_delta_activation_minus_truncated"] == pytest.approx(-0.08)
    assert c1536["negative_favors_activation_aware"] is True
    # Deterministic paired bootstrap.
    analysis_repeat = ho.analyze_heldout_rows(
        rows, condition_ids=conditions, resamples=200, seed=2027, tolerance=0.05
    )
    assert analysis_repeat["intervals"] == analysis["intervals"]
    assert analysis_repeat["contrasts"] == analysis["contrasts"]
    # Mismatched target counts across conditions are rejected.
    broken = [dict(row) for row in rows]
    broken[-1] = {**broken[-1], "target_count": broken[-1]["target_count"] + 1, "nll_sum": broken[-1]["nll_sum"] + 1.0}
    with pytest.raises(ho.PythiaHeldoutError, match="paired target counts"):
        ho.analyze_heldout_rows(broken, condition_ids=conditions, resamples=20, seed=1)


def test_release_table_keeps_test_validation_and_m26_timing_distinct() -> None:
    config = _tiny_heldout_config()
    specs = ho.condition_specs(config)
    conditions = [s["condition_id"] for s in specs]
    rows = []
    for i, cid in enumerate(conditions):
        rows.append(
            {
                "condition_id": cid,
                "article_index": 0,
                "article_id": "wikitext2:a0",
                "target_count": 10,
                "nll_sum": (2.0 + 0.01 * i) * 10,
            }
        )
    analysis = ho.analyze_heldout_rows(rows, condition_ids=conditions, resamples=50, seed=2027)
    validation = {
        cid: {
            "source": "validation synthetic",
            "percent_ppl": float(i),
            "ci_low": float(i) - 0.5,
            "ci_high": float(i) + 0.5,
        }
        for i, cid in enumerate(conditions)
    }
    speedups = {
        cid: {
            str(batch): {
                "wall_ratio_of_sums_speedup": 1.0 - 0.01 * i,
                "ci95_low": 0.95,
                "ci95_high": 1.02,
                "median_wall_request_seconds": 0.6,
            }
            for batch in (1, 8)
        }
        for i, cid in enumerate(conditions)
    }
    release = ho.build_release_table_rows(
        analysis,
        config,
        validation_quality=validation,
        m26_speedups=speedups,
    )
    assert len(release) == 6
    assert all(row["timing_evidence_label"] == "M2.6 validation-prompt timing (not test timing)" for row in release)
    assert release[0]["test_percent_ppl_change_vs_dense"] == pytest.approx(0.0)
    assert release[0]["validation_percent_ppl_change_vs_dense"] == pytest.approx(0.0)
    assert release[-1]["static_bf16_savings_mib"] == pytest.approx(32.0 / 1024**2)  # tiny 8x12 config, one layer


def test_full_tiny_heldout_pipeline_pretest_order_local_analysis_and_artifacts(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    config = _tiny_heldout_config()
    train_rows, test_rows = _tiny_rows()
    tokenizer = _tiny_tokenizer()
    model = _make_tiny_heldout_lm()
    run_dir = tmp_path / "heldout_run"
    calls: list[tuple[str, dict[str, bool]]] = []

    class _FakeApi:
        def model_info(self, repo_id, revision):
            return SimpleNamespace(sha=ho.PINNED_MODEL_REVISION)

        def dataset_info(self, repo_id, revision):
            return SimpleNamespace(sha=ho.PINNED_DATASET_REVISION)

    def dataset_loader(repo_id, config_name, split, revision):
        snapshot = {
            "analysis_plan": (run_dir / "analysis_plan.json").is_file(),
            "pre_test_checks": (run_dir / "pre_test_checks.json").is_file(),
            "factor_checks": (run_dir / "factor_checks.csv").is_file(),
            "pretest_progress": (
                json.loads((run_dir / "run_progress.json").read_text()).get("stage")
                == "pretest_completed_before_test_download"
                if (run_dir / "run_progress.json").is_file()
                else False
            ),
        }
        calls.append((split, snapshot))
        if split == "train":
            assert snapshot["pre_test_checks"] is False
            assert snapshot["factor_checks"] is False
            return train_rows
        assert split == "test"
        assert snapshot["analysis_plan"] is True
        assert snapshot["pre_test_checks"] is True
        assert snapshot["factor_checks"] is True
        assert snapshot["pretest_progress"] is True
        return test_rows

    def model_loader(repo_id, revision=None, **kwargs):
        return model, {"missing_keys": [], "unexpected_keys": []}

    result = ho.run_real_pythia_heldout(
        config,
        run_root=tmp_path / "runs",
        device="cpu",
        dataset_loader=dataset_loader,
        model_loader=model_loader,
        tokenizer_loader=lambda proj_config, revisions: tokenizer,
        api=_FakeApi(),
        run_dir=run_dir,
        enforce_production_grid=False,
    )
    assert result["status"] == "completed"
    assert [call[0] for call in calls] == ["train", "test"]
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["precision"]["attention_backend_actual"] == "sdpa"
    assert metadata["model"]["attention_implementation"] == "sdpa"
    assert metadata["data"]["test_split_opened_after_pretest_checks"] is True
    assert metadata["data"]["validation_split_loaded"] is False
    assert metadata["data"]["test_articles"]["article_count"] == 3
    assert metadata["data"]["test_articles"]["total_eligible_targets"] == 13
    assert metadata["counts"]["conditions"] == 6
    assert metadata["counts"]["per_article_rows"] == 18
    assert metadata["checks_summary"]["all_passed"] is True
    assert "sdpa" in json.dumps(metadata)
    # Per-article data are compact and all six conditions share identical target counts.
    per_article = list(csv.DictReader((run_dir / "per_article_results.csv").open()))
    assert len(per_article) == 18
    assert list(per_article[0].keys()) == ho.PER_ARTICLE_FIELDS
    assert all("text" not in key for key in per_article[0].keys())
    counts_by_condition: dict[str, list[int]] = {}
    for row in per_article:
        counts_by_condition.setdefault(row["condition_id"], []).append(int(row["target_count"]))
    assert all(counts == [4, 8, 1] for counts in counts_by_condition.values())
    analysis = json.loads((run_dir / "heldout_analysis.json").read_text())
    assert set(analysis["contrasts"]) == {
        "activation_aware_minus_truncated_r2",
        "activation_aware_minus_truncated_r4",
    }
    assert analysis["total_tokens"] == 13
    # Local verification recomputes metrics/bootstrap identically.
    local = ho.analyze_heldout_run(
        run_dir,
        m24_run_dir=tmp_path / "no_m24",
        m25_run_dir=tmp_path / "no_m25",
        m26_run_dir=tmp_path / "no_m26",
    )
    assert local["verified"] is True
    assert local["max_abs_diff_vs_remote"] == 0.0
    assert (run_dir / "verification.json").is_file()
    assert (run_dir / "release_table.csv").is_file()
    assert local["test_coverage"]["article_count"] == 3
    assert local["test_coverage"]["total_eligible_targets"] == 13


def test_heldout_dry_run_plan_is_pure_and_fixed(tmp_path: Path) -> None:
    code = (
        "import sys; from efficient_deep_learning import pythia_heldout as ho; "
        "plan=ho.build_heldout_dry_run_plan(); assert plan['condition_count']==6; "
        "assert plan['pinned_revisions']['model']=='f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2'; "
        "assert plan['pinned_revisions']['dataset']=='b08601e04326c79dfdd32d625aee71d232d685c3'; "
        "assert plan['test_split_accessed'] is False; "
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules; "
        "assert 'datasets' not in sys.modules and 'modal' not in sys.modules and 'numpy' not in sys.modules; "
        "print('ok')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        env={
            **__import__("os").environ,
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "PYTHONPATH": str(REPO_ROOT / "src"),
        },
    )
    assert completed.stdout.strip() == "ok"
    run_dir, plan = ho.write_heldout_dry_run(tmp_path / "dry", ho.default_heldout_config())
    assert (run_dir / "dry_run.json").is_file()
    assert plan["data_policy"]["test_opened_after_pretest_checks"] is True
    assert plan["data_policy"]["validation_split_loaded"] is False
    assert plan["precision_and_scoring"]["bootstrap"]["resamples"] == 5000


def test_modal_a10_pythia_heldout_entry_and_archive_roundtrip(tmp_path: Path) -> None:
    modal = pytest.importorskip("modal")
    import importlib.util
    import io
    import tarfile

    modal_script = REPO_ROOT / "experiments" / "modal_a10_pythia_heldout.py"
    spec = importlib.util.spec_from_file_location(
        "modal_a10_pythia_heldout_test", modal_script
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.PILOT_GPU == "A10"
    assert module.PILOT_TIMEOUT_SECONDS == 900
    assert module.PILOT_MAX_CONTAINERS == 1
    assert module.PILOT_RETRIES == 0
    assert module.PILOT_EXPECTED_GPU_CAPABILITY == "8.6"
    assert isinstance(module.run_a10_pythia_heldout, modal.Function)
    assert module.run_a10_pythia_heldout._spec_.gpus == "A10"
    assert callable(module.main)
    source = modal_script.read_text(encoding="utf-8")
    for token in (
        "timeout=PILOT_TIMEOUT_SECONDS",
        "max_containers=PILOT_MAX_CONTAINERS",
        "retries=PILOT_RETRIES",
        "gpu=PILOT_GPU",
        "recorded UTC".replace("recorded UTC", "analysis_plan"),
        "run_real_pythia_heldout",
        "analyze_heldout_run",
    ):
        assert token in source
    assert "modal.Secret" not in source and "modal.Volume" not in source
    assert 'str(REPO_ROOT / "src")' in source
    assert 'str(REPO_ROOT / "artifacts")' not in source
    run_dir = tmp_path / "remote_run"
    run_dir.mkdir()
    (run_dir / "metadata.json").write_text('{"status":"completed"}', encoding="utf-8")
    (run_dir / "per_article_results.csv").write_text(
        "condition_id,article_index,article_id,target_count,nll_sum\ndense,0,wikitext2:a,4,8\n",
        encoding="utf-8",
    )
    archive = module._archive_run_dir(run_dir)
    raw = __import__("base64").b64decode(archive["archive_b64"])
    import hashlib

    assert hashlib.sha256(raw).hexdigest() == archive["archive_sha256"]
    extracted = module._extract_archive_bytes(raw, tmp_path / "extracted")
    assert extracted["extracted_file_count"] == 2
    bad_buffer = io.BytesIO()
    with tarfile.open(fileobj=bad_buffer, mode="w:gz") as bad:
        info = tarfile.TarInfo("../escape.txt")
        data = b"bad"
        info.size = len(data)
        bad.addfile(info, io.BytesIO(data))
    with pytest.raises(RuntimeError, match="unsafe archive member"):
        module._extract_archive_bytes(bad_buffer.getvalue(), tmp_path / "unsafe")
