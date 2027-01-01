"""Offline focused tests for the M2.4 Pythia-1B full-model validation study."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from efficient_deep_learning import pythia_full_model as fm
from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pythia_full_model.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_config(**overrides):
    defaults = dict(
        model_id="synthetic-model",
        tokenizer_id="synthetic-model",
        dataset_id="synthetic-dataset",
        dataset_config_name="synthetic-config",
        model_revision=None,
        tokenizer_revision=None,
        dataset_revision=None,
        layer_indices=(0, 1, 2),
        expected_in_features=8,
        expected_out_features=12,
        train_rows=16,
        train_window_tokens=4,
        seed=17,
        alpha=0.02,
        methods=("truncated_svd", "activation_aware_svd"),
        ranks=(2, 3, 4),
        expected_validation_articles=4,
        expected_exclusions=0,
        excluded_validation_article_ids=(),
        eval_window_tokens=4,
        eval_stride_tokens=2,
        eval_batch_windows=2,
        head_position_chunk=3,
        kl_max_positions=5,
        model_check_tokens=5,
        train_batch_windows=2,
        cpu_threads=2,
        device="cpu",
    )
    defaults.update(overrides)
    return fm.full_model_config(**defaults)


def _make_tiny_lm(config, dtype=None, seed=123, vocab_size=17):
    torch = pytest.importorskip("torch")
    dtype = torch.float32 if dtype is None else dtype
    k = config.expected_in_features
    n = config.expected_out_features
    n_layers = len(config.layer_indices)

    class _MLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense_h_to_4h = torch.nn.Linear(k, n, bias=True)
            self.dense_4h_to_h = torch.nn.Linear(n, k, bias=True)

        def forward(self, x):
            h = self.dense_h_to_4h(x)
            h = torch.nn.functional.gelu(h)
            return self.dense_4h_to_h(h)

    class _Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _MLP()

        def forward(self, hidden, mask):
            mask_f = mask.to(hidden.dtype)
            x = hidden * mask_f.unsqueeze(-1)
            cs = torch.cumsum(x, dim=1)
            denom = torch.cumsum(mask_f.unsqueeze(-1), dim=1).clamp_min(1.0)
            context = cs / denom
            mixed = hidden + 0.05 * context
            out = mixed + self.mlp(mixed)
            return out * mask_f.unsqueeze(-1)

    class _Backbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_in = torch.nn.Embedding(vocab_size, k)
            self.layers = torch.nn.ModuleList([_Layer() for _ in range(n_layers)])
            self.final_layer_norm = torch.nn.LayerNorm(k)

        def forward(self, input_ids, attention_mask=None, use_cache=None):
            if attention_mask is None:
                mask = torch.ones_like(input_ids, dtype=torch.long)
            else:
                mask = attention_mask.to(torch.long)
            hidden = self.embed_in(input_ids)
            for layer in self.layers:
                hidden = layer(hidden, mask)
            hidden = self.final_layer_norm(hidden)
            return SimpleNamespace(last_hidden_state=hidden)

    class _CausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gpt_neox = _Backbone()
            self.embed_out = torch.nn.Linear(k, vocab_size, bias=False)
            self.config = SimpleNamespace(
                hidden_size=k,
                intermediate_size=n,
                num_hidden_layers=n_layers,
                vocab_size=vocab_size,
                tie_word_embeddings=False,
            )

        def get_output_embeddings(self):
            return self.embed_out

        def forward(self, input_ids, attention_mask=None, use_cache=None):
            hidden = self.gpt_neox(
                input_ids, attention_mask=attention_mask, use_cache=False
            ).last_hidden_state
            logits = self.embed_out(hidden)
            return SimpleNamespace(logits=logits)

    model = _CausalLM()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.copy_(
                    torch.randn(module.weight.shape, generator=generator, dtype=torch.float32)
                    * 0.25
                )
                if module.bias is not None:
                    module.bias.copy_(
                        torch.randn(module.bias.shape, generator=generator, dtype=torch.float32)
                        * 0.05
                    )
            elif isinstance(module, torch.nn.Embedding):
                module.weight.copy_(
                    torch.randn(module.weight.shape, generator=generator, dtype=torch.float32)
                    * 0.25
                )
    model = model.to(dtype=dtype)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _make_articles():
    return [
        fm.ValidationArticle(0, "short-1", (1,)),
        fm.ValidationArticle(1, "short-2", (2, 3)),
        fm.ValidationArticle(2, "exact-4", (4, 5, 6, 7)),
        fm.ValidationArticle(3, "long-9", (8, 1, 2, 3, 4, 5, 6, 7, 9)),
    ]


def _tiny_revisions():
    return {
        "model": {
            "repo_id": "synthetic-model",
            "requested_revision": fm.PINNED_MODEL_REVISION,
            "resolved_revision": fm.PINNED_MODEL_REVISION,
        },
        "tokenizer": {
            "repo_id": "synthetic-model",
            "requested_revision": fm.PINNED_MODEL_REVISION,
            "resolved_revision": fm.PINNED_MODEL_REVISION,
        },
        "dataset": {
            "repo_id": "synthetic-dataset",
            "config_name": "synthetic-config",
            "requested_revision": fm.PINNED_DATASET_REVISION,
            "resolved_revision": fm.PINNED_DATASET_REVISION,
        },
    }


def test_dry_run_plan_is_pure_pinned_and_uses_exclusion_metadata(tmp_path: Path) -> None:
    import subprocess
    import sys

    code = (
        "import sys; from efficient_deep_learning import pythia_full_model as fm; "
        "fm.build_full_model_dry_run_plan(); "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "assert 'datasets' not in sys.modules; "
        "assert 'modal' not in sys.modules; "
        "assert 'numpy' not in sys.modules; print('ok')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
    meta = {
        "data": {
            "validation_selection": {
                "sampled_article_ids": [f"wikitext2:{i:016x}" for i in range(8)]
            }
        }
    }
    meta_path = tmp_path / "m23_metadata.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    exclusions = fm.load_validation_exclusions_from_m23_metadata(meta_path)
    assert len(exclusions) == 8 and len(set(exclusions)) == 8
    config = _tiny_config(
        expected_validation_articles=60,
        expected_exclusions=8,
        excluded_validation_article_ids=exclusions,
    )
    plan = fm.build_full_model_dry_run_plan(config)
    assert plan["variant_count"] == 7
    assert [item["name"] for item in plan["variants"]] == [
        "dense",
        "truncated_svd_r2",
        "activation_aware_svd_r2",
        "truncated_svd_r3",
        "activation_aware_svd_r3",
        "truncated_svd_r4",
        "activation_aware_svd_r4",
    ]
    assert plan["validation_policy"]["excluded_article_count"] == 8
    assert plan["validation_policy"]["remaining_articles"] == 52
    assert plan["proposed_remote_bounds"]["gpu"] == "A10"
    assert plan["proposed_remote_bounds"]["timeout_seconds"] == 900
    assert plan["proposed_remote_bounds"]["max_containers"] == 1
    assert plan["proposed_remote_bounds"]["retries"] == 0
    production_plan = fm.build_full_model_dry_run_plan()
    assert production_plan["workspace"]["bf16_factor_cache_total_mib"] == pytest.approx(2400.0)
    assert production_plan["workspace"]["factor_bytes_all16_mib"] == {
        "1024": pytest.approx(320.0),
        "1280": pytest.approx(400.0),
        "1536": pytest.approx(480.0),
    }
    plan_from_metadata = fm.build_full_model_dry_run_plan(
        fm.full_model_config(expected_validation_articles=60), m23_metadata_path=meta_path
    )
    assert plan_from_metadata["validation_policy"]["excluded_article_count"] == 8
    assert plan_from_metadata["validation_policy"]["remaining_articles"] == 52


def test_validation_article_exclusion_counts_and_overlap() -> None:
    class _Tok:
        pad_token_id = 0
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False):
            return [1] * (len(text.split()) + 1)

    rows = [{"text": f"= Article {i} =\nword " * (1 + (i % 3))} for i in range(60)]
    tokenizer = _Tok()
    parser_articles = list(pp.iter_wikitext_articles(rows))
    assert len(parser_articles) == 60
    exclusions = tuple(article.article_id for article in parser_articles[:8])
    selected = fm.select_validation_articles(
        rows,
        tokenizer,
        excluded_article_ids=exclusions,
        expected_validation_articles=60,
        expected_exclusions=8,
    )
    meta = selected["metadata"]
    assert meta["excluded_count"] == 8
    assert meta["excluded_unique_count"] == 8
    assert meta["remaining_article_count"] == 52
    assert meta["zero_overlap"] is True
    assert set(meta["remaining_article_ids"]).isdisjoint(set(exclusions))
    assert meta["validation_pool_counts"]["articles"] == 60
    with pytest.raises(fm.PythiaFullModelError):
        fm.select_validation_articles(
            rows,
            tokenizer,
            excluded_article_ids=exclusions[:7],
            expected_validation_articles=60,
            expected_exclusions=8,
        )
    with pytest.raises(fm.PythiaFullModelError):
        fm.select_validation_articles(
            rows,
            tokenizer,
            excluded_article_ids=tuple(list(exclusions[:7]) + [exclusions[0]]),
            expected_validation_articles=60,
            expected_exclusions=8,
        )


def test_scoring_plan_short_exact_long_overlap_partial_and_kl_selection() -> None:
    articles = _make_articles()
    plan = fm.build_scoring_plan(
        articles, window_tokens=4, stride_tokens=2, kl_max_positions=5
    )
    assert [a.eligible_target_count for a in plan.articles] == [0, 1, 3, 8]
    assert plan.total_targets == 12
    assert len(plan.windows) == 6
    # Long article (length 9): windows [0,4),[2,6),[4,8),[6,9) with unseen targets.
    long_windows = [w for w in plan.windows if w.article_id == "long-9"]
    assert [(w.article_start, w.article_end) for w in long_windows] == [
        (0, 4),
        (2, 6),
        (4, 8),
        (6, 9),
    ]
    assert [w.target_positions for w in long_windows] == [
        (1, 2, 3),
        (4, 5),
        (6, 7),
        (8,),
    ]
    assert long_windows[-1].token_ids == (6, 7, 9)  # final partial window
    assert all(
        w.logit_local_positions[i] >= 0
        and w.logit_local_positions[i] <= len(w.token_ids) - 2
        for w in plan.windows
        for i in range(len(w.target_positions))
    )
    all_positions = [
        (w.article_id, p)
        for w in plan.windows
        for p in w.target_positions
    ]
    assert len(all_positions) == len(set(all_positions)) == 12
    kl_positions = plan.kl_positions()
    assert len(kl_positions) == 5
    assert [entry["scored_index"] for entry in kl_positions] == [0, 1, 2, 3, 4]
    assert [entry["article_id"] for entry in kl_positions] == [
        "short-2",
        "exact-4",
        "exact-4",
        "exact-4",
        "long-9",
    ]
    assert [entry["token_position"] for entry in kl_positions] == [1, 1, 2, 3, 1]


def test_scoring_matches_explicit_shifted_ce_chunked_head_and_kl() -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_config()
    model = _make_tiny_lm(config, dtype=torch.float32, seed=123)
    backbone, _ = fm.get_backbone(model)
    head, _ = fm.get_lm_head(model)
    articles = _make_articles()
    plan = fm.build_scoring_plan(
        articles, window_tokens=4, stride_tokens=2, kl_max_positions=5
    )
    result = fm.score_validation_variant(
        backbone=backbone,
        head=head,
        plan=plan,
        pad_token_id=0,
        device="cpu",
        batch_windows=2,
        head_chunk_positions=3,
        variant_name="dense",
        collect_dense_reference=True,
        kl_position_count=5,
    )
    assert result["article_token_counts"] == [0, 1, 3, 8]
    assert result["total_token_count"] == 12
    assert result["kl_count"] == 5
    assert result["dense_self_kl_abs"] <= fm.DENSE_SELF_KL_TOL
    assert abs(result["mean_forward_kl_nats"]) <= fm.DENSE_SELF_KL_TOL
    # Naive explicit shifted-CE reference over the same window plan: each
    # window is forwarded alone (no padding), then only its eligible target
    # logits are gathered; overlap context is used but targets are not repeated.
    expected_sums = [0.0] * len(articles)
    expected_counts = [0] * len(articles)
    for window in plan.windows:
        input_ids = torch.tensor([list(window.token_ids)], dtype=torch.long)
        mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            logits = fm.call_lm_forward(model, input_ids, mask)
            logp = torch.log_softmax(logits[0].float(), dim=-1)
        for local_pos, target_id in zip(
            window.logit_local_positions, window.target_token_ids
        ):
            expected_sums[window.article_index] += float(
                -logp[local_pos, target_id].item()
            )
            expected_counts[window.article_index] += 1
    assert expected_counts == [max(len(a.tokens) - 1, 0) for a in articles]
    assert result["article_nll_sums"] == pytest.approx(
        expected_sums, rel=2e-5, abs=2e-5
    )
    # Single-window short/exact articles also match ordinary shifted CE directly.
    for article, observed_sum in zip(articles[:3], result["article_nll_sums"][:3]):
        tokens = list(article.tokens)
        if len(tokens) < 2:
            assert observed_sum == pytest.approx(0.0, abs=1e-12)
            continue
        input_ids = torch.tensor([tokens], dtype=torch.long)
        with torch.inference_mode():
            logits = fm.call_lm_forward(model, input_ids, input_ids.new_ones(input_ids.shape))
            logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
            expected = float(
                -logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).sum().item()
            )
        assert observed_sum == pytest.approx(expected, rel=2e-5, abs=2e-5)
    # Batch size 1 yields the same coverage and NLL sums.
    single = fm.score_validation_variant(
        backbone=backbone,
        head=head,
        plan=plan,
        pad_token_id=0,
        device="cpu",
        batch_windows=1,
        head_chunk_positions=2,
        variant_name="dense_single",
        kl_position_count=0,
    )
    assert single["article_token_counts"] == result["article_token_counts"]
    assert single["article_nll_sums"] == pytest.approx(result["article_nll_sums"], rel=1e-6)
    # Chunked head path matches ordinary LM forward and dense slice shifted CE.
    fixed = fm.build_fixed_slice(articles, pad_token_id=0, max_tokens=5, max_sequences=2)
    fixed["pad_token_id"] = 0
    check = fm.validate_fixed_slice_and_head(
        model=model,
        backbone=backbone,
        head=head,
        fixed_slice=fixed,
        pad_token_id=0,
        device="cpu",
        head_chunk_positions=3,
    )
    assert check["head_logits_finite"] is True
    assert check["chunked_head_matches_ordinary_lm_forward"] is True
    assert check["dense_slice_matches_model_shifted_loss"] is True
    # A different model gives positive finite forward KL on the same reference positions.
    other = _make_tiny_lm(config, dtype=torch.float32, seed=456)
    other_backbone, _ = fm.get_backbone(other)
    other_head, _ = fm.get_lm_head(other)
    dense_reference = result["dense_reference"]
    variant = fm.score_validation_variant(
        backbone=other_backbone,
        head=other_head,
        plan=plan,
        pad_token_id=0,
        device="cpu",
        batch_windows=2,
        head_chunk_positions=3,
        variant_name="other",
        dense_reference=dense_reference,
        collect_dense_reference=False,
        kl_position_count=5,
    )
    assert variant["kl_count"] == 5
    assert math.isfinite(variant["mean_forward_kl_nats"])
    assert variant["mean_forward_kl_nats"] > 0.0
    assert variant["article_token_counts"] == result["article_token_counts"]


def _tiny_factor_list(model, config, rank, dtype):
    torch = pytest.importorskip("torch")
    from efficient_deep_learning.low_rank import TruncatedSVD

    layers = pp._layer_list(model)
    factors = []
    for index in config.layer_indices:
        module = layers[index].mlp.dense_h_to_4h
        weight_math = module.weight.detach().T.to(
            dtype=torch.float32 if dtype == torch.bfloat16 else dtype
        )
        state = TruncatedSVD(weight_math)
        f = state.factors(rank)
        factors.append(
            (
                f.A.T.contiguous().to(dtype=dtype),
                f.B.T.contiguous().to(dtype=dtype),
            )
        )
    return factors


def test_replacement_real_propagation_and_exact_restoration_bf16() -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_config()
    model = _make_tiny_lm(config, dtype=torch.bfloat16, seed=123)
    infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config))
    assert len(infos) == 3
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        baseline_logits = fm.call_lm_forward(model, input_ids, mask)
    factors = _tiny_factor_list(model, config, rank=2, dtype=torch.bfloat16)
    other_modules_before = {
        name: module
        for name, module in model.named_modules()
        if name.endswith("dense_4h_to_h") or name.endswith("final_layer_norm") or name == "embed_out"
    }
    install = fm.install_variant(
        model,
        infos,
        factors,
        method="truncated_svd",
        rank=2,
        require_bfloat16=True,
    )
    assert install["replaced_count"] == 3
    assert install["factored_module_count"] == 3
    assert install["all_replacements_bfloat16"] is True
    for info, replacement in zip(infos, install["replacements"]):
        assert replacement.bias is info["module"].bias
        assert replacement.in_features == config.expected_in_features
        assert replacement.out_features == config.expected_out_features
    for name, module in other_modules_before.items():
        assert model.get_submodule(name) is module
    with torch.inference_mode():
        compressed_logits = fm.call_lm_forward(model, input_ids, mask)
    assert bool(torch.isfinite(compressed_logits).all().item())
    assert all(module.forward_calls == 1 for module in install["replacements"])
    difference = (compressed_logits.float() - baseline_logits.float()).abs().max().item()
    assert difference > 1e-3  # nonzero rank truncation propagates through remaining blocks
    # Forward a second batch: real compressed forward uses every replacement again.
    with torch.inference_mode():
        _ = fm.call_lm_forward(model, input_ids, mask)
    assert all(module.forward_calls == 2 for module in install["replacements"])
    restore = fm.restore_variant(model, infos, install["originals"])
    assert restore["restored_count"] == 3
    assert restore["factored_module_count_after_restore"] == 0
    assert not any(fm.is_factored_linear(module) for module in model.modules())
    for info in infos:
        assert (
            model.get_submodule(info["module_name"]) is info["module"]
        )
    restored_check = fm.verify_restored_dense_logits(
        model, baseline_logits, input_ids, mask
    )
    assert restored_check["passed"] is True
    with torch.inference_mode():
        restored_logits = fm.call_lm_forward(model, input_ids, mask)
    assert bool(torch.equal(restored_logits, baseline_logits))


def test_dense_vs_full_rank_equivalence_high_precision() -> None:
    torch = pytest.importorskip("torch")
    from efficient_deep_learning.low_rank import ActivationAwareSVD, TruncatedSVD

    config = _tiny_config()
    model = _make_tiny_lm(config, dtype=torch.float64, seed=321)
    infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config))
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        baseline = fm.call_lm_forward(model, input_ids, mask)
    # Truncated full-rank factors (rank = min(K,N) = 8).
    factors = _tiny_factor_list(model, config, rank=min(8, 12), dtype=torch.float64)
    install = fm.install_variant(
        model,
        infos,
        factors,
        method="truncated_svd",
        rank=8,
        require_bfloat16=False,
    )
    with torch.inference_mode():
        factored = fm.call_lm_forward(model, input_ids, mask)
    rel = fm.evaluate_logits_relative(factored, baseline)
    assert rel["max_abs_error"] < 1e-10
    assert rel["relative_frobenius_error"] < 1e-10
    # Bias is applied only after the second linear map, no intermediate activation.
    module0 = install["replacements"][0]
    x = torch.randn(3, 4, config.expected_in_features, dtype=torch.float64)
    manual = torch.nn.functional.linear(
        torch.nn.functional.linear(x, module0.weight_a), module0.weight_b, module0.bias
    )
    assert torch.allclose(module0(x), manual, rtol=1e-12, atol=1e-12)
    fm.restore_variant(model, infos, install["originals"])
    # Activation-aware full-rank reconstruction in float64 with SPD metric.
    layers = pp._layer_list(model)
    act_factors = []
    for index in config.layer_indices:
        module = layers[index].mlp.dense_h_to_4h
        weight = module.weight.detach().T.contiguous()
        k = weight.shape[0]
        a = torch.randn(k, k, dtype=torch.float64)
        metric = (a @ a.T) / k + 0.1 * torch.eye(k, dtype=torch.float64)
        state = ActivationAwareSVD(weight, metric, regularization=0.03)
        f = state.factors(min(8, 12))
        act_factors.append(
            (f.A.T.contiguous().to(dtype=torch.float64), f.B.T.contiguous().to(dtype=torch.float64))
        )
    install_act = fm.install_variant(
        model,
        infos,
        act_factors,
        method="activation_aware_svd",
        rank=8,
        require_bfloat16=False,
    )
    with torch.inference_mode():
        factored_act = fm.call_lm_forward(model, input_ids, mask)
    rel_act = fm.evaluate_logits_relative(factored_act, baseline)
    assert rel_act["max_abs_error"] < 1e-8
    assert rel_act["relative_frobenius_error"] < 1e-8
    fm.restore_variant(model, infos, install_act["originals"])


def test_analyze_per_article_rows_paired_bootstrap_and_tolerance() -> None:
    articles = ["a1", "a2", "a3", "a4"]
    token_counts = [10, 20, 30, 40]
    variants = [
        "dense",
        "truncated_svd_r1024",
        "activation_aware_svd_r1024",
        "truncated_svd_r1280",
        "activation_aware_svd_r1280",
        "truncated_svd_r1536",
        "activation_aware_svd_r1536",
    ]
    rows = []
    # Per-article NLL rates deliberately vary in weight so token weighting matters.
    for article_index, (article, count) in enumerate(zip(articles, token_counts)):
        for variant in variants:
            if variant == "dense":
                rate = 2.0 + 0.1 * article_index
            elif variant.startswith("truncated"):
                rank = int(variant.rsplit("r", 1)[1])
                rate = 2.2 + 0.1 * article_index + (1536 - rank) / 100000.0
            else:
                rank = int(variant.rsplit("r", 1)[1])
                rate = 2.15 + 0.1 * article_index + (1536 - rank) / 100000.0
            rows.append(
                {
                    "article_id": article,
                    "variant": variant,
                    "nll_sum": rate * count,
                    "token_count": count,
                }
            )
    analysis = fm.analyze_per_article_rows(
        rows, variant_order=variants, resamples=400, seed=11
    )
    assert analysis["total_tokens"] == 100
    dense_mean = sum((2.0 + 0.1 * i) * c for i, c in enumerate(token_counts)) / 100
    assert analysis["points"]["dense"]["mean_nll_nats"] == pytest.approx(dense_mean)
    # Token-weighted mean is ratio of summed NLL to summed tokens, not article mean.
    rates = [2.0 + 0.1 * i for i in range(4)]
    assert dense_mean != pytest.approx(sum(rates) / len(rates))
    assert analysis["points"]["dense"]["perplexity"] == pytest.approx(math.exp(dense_mean))
    rel = analysis["points"]["activation_aware_svd_r1024"][
        "relative_perplexity_change_vs_dense"
    ]
    assert rel == pytest.approx(
        math.exp(
            analysis["points"]["activation_aware_svd_r1024"]["mean_nll_nats"] - dense_mean
        )
        - 1.0
    )
    assert analysis["points"]["dense"]["within_5pct_relative_perplexity_point"] is True
    # Dense vs dense interval is exactly zero.
    dense_interval = analysis["intervals"]["dense"]["relative_perplexity_change_vs_dense"]
    assert dense_interval["ci95_low"] == pytest.approx(0.0, abs=1e-15)
    assert dense_interval["ci95_high"] == pytest.approx(0.0, abs=1e-15)
    contrast = analysis["contrasts"]["activation_aware_minus_truncated_r1024"]
    assert contrast["point_nll_delta_activation_minus_truncated"] < 0.0
    assert contrast["negative_favors_activation_aware"] is True
    assert contrast["ci95_low"] <= contrast["point_nll_delta_activation_minus_truncated"] <= contrast["ci95_high"]
    assert "activation_aware_r1280_minus_truncated_r1536" in analysis["contrasts"]
    # Same seed deterministic.
    analysis_again = fm.analyze_per_article_rows(
        rows, variant_order=variants, resamples=400, seed=11
    )
    assert analysis_again["intervals"] == analysis["intervals"]
    # Token count mismatch is rejected.
    broken = [dict(row) for row in rows]
    broken[1]["token_count"] += 1
    with pytest.raises(ValueError, match="paired token counts"):
        fm.analyze_per_article_rows(broken, variant_order=variants, resamples=10)


def test_load_causal_lm_verifies_head_and_all_layers() -> None:
    config = _tiny_config()
    model = _make_tiny_lm(config, dtype=__import__("torch").bfloat16, seed=123)
    revisions = _tiny_revisions()
    loaded, infos, software, info = fm.load_causal_lm(
        config,
        revisions,
        device="cpu",
        model_loader=lambda *a, **k: (
            model,
            {"missing_keys": [], "unexpected_keys": []},
        ),
    )
    assert loaded is model
    assert len(infos) == 3
    assert info["head"]["head_loaded_verified"] is True
    assert info["head"]["weight_dtype"] == "torch.bfloat16"
    assert info["head"]["vocab_size"] == 17
    assert info["dense_expansion_modules"]["count"] == 3
    assert info["all_parameters_bfloat16"] is True
    assert software["head_loaded_with_pretrained_vocabulary"] is True
    # Missing head key is rejected.
    with pytest.raises(fm.PythiaFullModelError, match="head appears missing"):
        fm.load_causal_lm(
            config,
            revisions,
            device="cpu",
            model_loader=lambda *a, **k: (
                _make_tiny_lm(config, dtype=__import__("torch").bfloat16, seed=123),
                {"missing_keys": ["embed_out.weight"], "unexpected_keys": []},
            ),
        )


def test_full_pipeline_and_compact_artifact_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_config(
        expected_validation_articles=4,
        expected_exclusions=0,
        kl_max_positions=4,
        model_check_tokens=5,
        eval_window_tokens=4,
        eval_stride_tokens=2,
        eval_batch_windows=2,
        head_position_chunk=3,
    )
    model = _make_tiny_lm(config, dtype=torch.bfloat16, seed=123)
    infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config))
    # Synthetic train batches matching config.train_rows=16 and 512-like policy.
    model_forward = lambda ids, mask: fm.call_backbone(model.gpt_neox, ids, mask)
    train_windows = [
        pp.TokenWindow(
            document_index=0,
            start=0,
            end=4,
            token_ids=(1, 2, 3, 4),
            article_id="train-a",
        ),
        pp.TokenWindow(
            document_index=1,
            start=0,
            end=4,
            token_ids=(5, 6, 7, 8),
            article_id="train-b",
        ),
        pp.TokenWindow(
            document_index=2,
            start=0,
            end=4,
            token_ids=(9, 10, 11, 12),
            article_id="train-c",
        ),
        pp.TokenWindow(
            document_index=3,
            start=0,
            end=4,
            token_ids=(13, 14, 15, 16),
            article_id="train-d",
        ),
    ]
    train_batches = pp._build_batches(
        train_windows,
        window_tokens=4,
        pad_token_id=0,
        batch_windows=2,
    )
    assert sum(int(batch["eligible_rows"]) for batch in train_batches) == config.train_rows
    articles = [
        fm.ValidationArticle(0, "v1", (1, 2, 3, 4, 5, 6)),
        fm.ValidationArticle(1, "v2", (7, 8, 9, 10, 11, 12, 13)),
        fm.ValidationArticle(2, "v3", (14, 15, 16, 1, 2, 3, 4, 5)),
        fm.ValidationArticle(3, "v4", (9, 10, 11, 12, 13, 14)),
    ]
    plan = fm.build_scoring_plan(
        articles,
        window_tokens=config.eval_window_tokens,
        stride_tokens=config.eval_stride_tokens,
        kl_max_positions=config.kl_max_positions,
    )
    assert plan.total_targets > 4
    SVD = torch.linalg.svd
    svd_count = {"n": 0}

    def counting_svd(*args, **kwargs):
        svd_count["n"] += 1
        return SVD(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", counting_svd)
    run_dir = tmp_path / "run"
    data_metadata = {
        "validation": {"remaining_article_count": 4, "zero_overlap": True},
        "test_split_loaded": False,
    }
    result = fm.run_full_model_pipeline(
        config=config,
        model=model,
        target_infos=infos,
        train_batches=train_batches,
        validation_articles=articles,
        plan=plan,
        pad_token_id=0,
        data_metadata=data_metadata,
        revisions={"synthetic": True},
        output_dir=run_dir,
        device="cpu",
        setup_timings={"synthetic_setup_seconds": 0.01},
        software={"torch": torch.__version__},
        model_info={"total_parameters": 1, "head": {"vocab_size": 17}},
    )
    assert result["status"] == "completed"
    assert svd_count["n"] == 2 * len(config.layer_indices)
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["counts"]["variants"] == 7
    assert metadata["counts"]["validation_articles"] == 4
    assert metadata["counts"]["total_scored_targets"] == plan.total_targets
    assert metadata["counts"]["factor_check_rows"] == len(config.layer_indices) * len(config.ranks) * 3
    assert metadata["checks_summary"]["all_validation_checks_passed"] is True
    assert metadata["memory"]["factor_cache_bytes"] == pytest.approx(
        2 * sum(config.ranks) * (8 + 12) * len(config.layer_indices) * len(config.methods)
    )
    files = sorted(path.name for path in run_dir.iterdir())
    expected = sorted(
        [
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
    )
    assert files == expected
    assert not any(path.suffix in (".pt", ".pth", ".npy", ".bin") for path in run_dir.iterdir())
    rows = list(csv.DictReader((run_dir / "per_article_nll.csv").open(newline="")))
    assert len(rows) == 4 * 7
    assert all(math.isfinite(float(row["nll_sum"])) for row in rows)
    # Local extraction/verification recomputes aggregates and checks coverage.
    verification = fm.verify_extracted_run(run_dir)
    assert verification["verified"] is True
    assert verification["article_count"] == 4
    assert verification["validation_checks_passed"] == verification["validation_checks_total"]


def test_modal_full_model_entry_is_bounded_and_archive_roundtrip(
    tmp_path: Path,
) -> None:
    modal = pytest.importorskip("modal")
    module = _load_module("modal_a10_pythia_full_model_test", MODAL_SCRIPT)
    assert module.PILOT_GPU == "A10"
    assert module.PILOT_TIMEOUT_SECONDS == 900
    assert module.PILOT_MAX_CONTAINERS == 1
    assert module.PILOT_RETRIES == 0
    assert module.PILOT_EXPECTED_GPU_CAPABILITY == "8.6"
    assert module.EXPECTED_EXCLUSIONS == 8
    assert isinstance(module.run_a10_pythia_full_model, modal.Function)
    assert module.run_a10_pythia_full_model._spec_.gpus == "A10"
    assert callable(module.main)
    source = MODAL_SCRIPT.read_text(encoding="utf-8")
    for token in (
        "timeout=PILOT_TIMEOUT_SECONDS",
        "max_containers=PILOT_MAX_CONTAINERS",
        "retries=PILOT_RETRIES",
        "gpu=PILOT_GPU",
        "excluded_validation_article_ids=list(exclusions)",
        "load_validation_exclusions_from_m23_metadata",
        "verify_extracted_run",
    ):
        assert token in source
    assert "modal.Secret" not in source and "modal.Volume" not in source
    assert 'str(REPO_ROOT / "src")' in source
    assert 'str(REPO_ROOT / "artifacts")' not in source
    assert "transformers" in source and "datasets" in source and "huggingface_hub" in source
    # Archive pack/extract/checksum round trip with compact files only.
    run_dir = tmp_path / "remote_run"
    run_dir.mkdir()
    (run_dir / "metadata.json").write_text('{"status":"completed"}', encoding="utf-8")
    (run_dir / "per_article_nll.csv").write_text("article_id,variant,nll_sum,token_count\na,dense,1.0,2\n", encoding="utf-8")
    archive = module._archive_run_dir(run_dir)
    raw = __import__("base64").b64decode(archive["archive_b64"])
    import hashlib

    assert hashlib.sha256(raw).hexdigest() == archive["archive_sha256"]
    assert archive["archive_size_bytes"] == len(raw)
    destination = tmp_path / "extracted"
    extracted = module._extract_archive_bytes(raw, destination)
    assert extracted["extracted_file_count"] == 2
    assert (destination / "metadata.json").read_text(encoding="utf-8") == '{"status":"completed"}'
    # Unsafe member path is rejected.
    import io
    import tarfile

    bad_buffer = io.BytesIO()
    with tarfile.open(fileobj=bad_buffer, mode="w:gz") as bad:
        info = tarfile.TarInfo("../escape.txt")
        data = b"bad"
        info.size = len(data)
        bad.addfile(info, io.BytesIO(data))
    with pytest.raises(RuntimeError, match="unsafe archive member"):
        module._extract_archive_bytes(bad_buffer.getvalue(), tmp_path / "unsafe")
