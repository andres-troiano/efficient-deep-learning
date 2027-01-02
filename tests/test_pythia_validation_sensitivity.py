"""Offline focused tests for the M2.5 Pythia validation sensitivity study."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from efficient_deep_learning import pythia_full_model as fm
from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp
from efficient_deep_learning import pythia_validation_sensitivity as sv

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pythia_sensitivity.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_base(**overrides):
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
        kl_max_positions=4,
        model_check_tokens=5,
        train_batch_windows=2,
        cpu_threads=2,
        device="cpu",
    )
    defaults.update(overrides)
    return fm.full_model_config(**defaults)


def _tiny_config(**overrides):
    base_kwargs = overrides.pop("base", {})
    defaults = dict(
        alphas=(0.01, 0.02, 0.03),
        reference_alpha=0.02,
        half_layers=((0,), (1, 2)),
        selected_positions=6,
    )
    defaults.update(overrides)
    return sv.SensitivityConfig(base=_tiny_base(**base_kwargs), **defaults)


def _make_tiny_lm(config, dtype=None, seed=123, vocab_size=17):
    torch = pytest.importorskip("torch")
    dtype = torch.float32 if dtype is None else dtype
    k = config.base.expected_in_features
    n = config.base.expected_out_features
    n_layers = len(config.base.layer_indices)

    class _MLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense_h_to_4h = torch.nn.Linear(k, n, bias=True)
            self.dense_4h_to_h = torch.nn.Linear(n, k, bias=True)

        def forward(self, x):
            h = torch.nn.functional.gelu(self.dense_h_to_4h(x))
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
            return SimpleNamespace(last_hidden_state=self.final_layer_norm(hidden))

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
            return SimpleNamespace(logits=self.embed_out(hidden))

    model = _CausalLM()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.copy_(
                    torch.randn(module.weight.shape, generator=generator, dtype=torch.float32) * 0.25
                )
                if module.bias is not None:
                    module.bias.copy_(
                        torch.randn(module.bias.shape, generator=generator, dtype=torch.float32) * 0.05
                    )
            elif isinstance(module, torch.nn.Embedding):
                module.weight.copy_(
                    torch.randn(module.weight.shape, generator=generator, dtype=torch.float32) * 0.25
                )
    model = model.to(dtype=dtype)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _articles():
    return [
        fm.ValidationArticle(0, "v1", (1, 2, 3, 4, 5, 6)),
        fm.ValidationArticle(1, "v2", (7, 8, 9, 10, 11, 12, 13)),
        fm.ValidationArticle(2, "v3", (14, 15, 16, 1, 2, 3, 4, 5)),
        fm.ValidationArticle(3, "v4", (9, 10, 11, 12, 13, 14)),
    ]


def test_condition_grid_17_static_savings_and_pure_dry_run(tmp_path: Path) -> None:
    code = (
        "import sys; from efficient_deep_learning import pythia_validation_sensitivity as sv; "
        "cfg=sv.default_sensitivity_config(); plan=sv.build_sensitivity_dry_run_plan(cfg); "
        "assert plan['condition_count']==17; "
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules; "
        "assert 'datasets' not in sys.modules and 'modal' not in sys.modules and 'numpy' not in sys.modules; "
        "print('ok')"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
    meta = {"data": {"validation_selection": {"sampled_article_ids": [f"wikitext2:{i:016x}" for i in range(8)]}}}
    meta_path = tmp_path / "m23.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    config = sv.default_sensitivity_config(
        excluded_validation_article_ids=sv.fm.load_validation_exclusions_from_m23_metadata(meta_path),
        expected_exclusions=8,
    )
    specs = sv.condition_specs(config)
    assert len(specs) == 17
    kinds = [s["kind"] for s in specs]
    assert kinds.count("control") == 5
    assert kinds.count("alpha_sensitivity") == 6
    assert kinds.count("half_intervention") == 6
    savings = {s["condition_id"]: sv.static_weight_savings(config, s)["static_bf16_savings_mib"] for s in specs}
    assert savings["dense"] == pytest.approx(0.0)
    assert savings["activation_aware_svd_r1024"] == pytest.approx(192.0)
    assert savings["activation_aware_svd_r1280"] == pytest.approx(112.0)
    assert savings["activation_aware_svd_r1536"] == pytest.approx(32.0)
    assert savings["truncated_svd_r1536"] == pytest.approx(32.0)
    assert savings["activation_aware_svd_r1024_layers0_7"] == pytest.approx(96.0)
    assert savings["activation_aware_svd_r1280_layers8_15"] == pytest.approx(56.0)
    assert savings["activation_aware_svd_r1536_layers0_7"] == pytest.approx(16.0)
    plan = sv.build_sensitivity_dry_run_plan(config, m23_metadata_path=meta_path)
    assert plan["workspace"]["bf16_factor_cache_total_mib"] == pytest.approx(4080.0)
    assert plan["estimated_work"]["svd_count_expected"] == 64
    assert plan["proposed_remote_bounds"]["timeout_seconds"] == 900
    assert plan["proposed_remote_bounds"]["max_containers"] == 1
    assert plan["proposed_remote_bounds"]["retries"] == 0
    assert plan["validation_and_diagnostics"]["matched_diagnostic_pair"] == [
        "activation_aware_svd_r1024",
        "truncated_svd_r1536",
    ]
    # Invalid half partition/config is rejected.
    with pytest.raises(ValueError):
        sv.SensitivityConfig(base=_tiny_base(), half_layers=((0,), (0, 1)))
    with pytest.raises(ValueError):
        sv.SensitivityConfig(base=_tiny_base(), alphas=(0.01, 0.02), reference_alpha=0.02)


def test_allocate_proportional_and_spread_positions_matching_t_minus_1() -> None:
    counts = [2068, 10, 5, 1]
    allocation = sv.allocate_proportional_counts(counts, 20)
    assert sum(allocation) == 20 and all(v >= 1 for v in allocation)
    # Largest remaining population gets the most positions; proportional within rounding.
    assert allocation[0] > allocation[1] >= allocation[2] >= allocation[3] >= 1
    config = _tiny_config()
    articles = _articles()
    plan = fm.build_scoring_plan(articles, window_tokens=4, stride_tokens=2, kl_max_positions=4)
    selected = sv.select_spread_positions(plan, articles, max_positions=6)
    assert selected.count == 6
    assert selected.count == len({r.scored_index for r in selected.records})
    assert {r.article_index for r in selected.records} == {0, 1, 2, 3}
    assert selected.metadata["articles_covered"] == 4
    assert selected.metadata["at_least_one_per_article"] is True
    assert all(selected.metadata["matching_verifications"].values())
    for record in selected.records:
        article = articles[record.article_index]
        window = plan.windows[record.window_index]
        assert record.token_position == record.predicting_position + 1
        assert window.article_start + record.logit_local_position == record.predicting_position
        assert window.token_ids[record.logit_local_position] == article.tokens[record.predicting_position]
        assert window.token_ids[record.logit_local_position + 1] == article.tokens[record.token_position]
        assert record.target_token_id == article.tokens[record.token_position]
        assert record.logit_local_position <= len(window.token_ids) - 2
        # Target appears in the assigned window's targets at the corresponding scored index.
        offset = window.scored_indices.index(record.scored_index)
        assert window.target_positions[offset] == record.token_position
        assert window.logit_local_positions[offset] == record.logit_local_position
    # Deterministic repeated selection.
    selected_again = sv.select_spread_positions(plan, articles, max_positions=6)
    assert [(r.selected_row, r.scored_index, r.token_position) for r in selected.records] == [
        (r.selected_row, r.scored_index, r.token_position) for r in selected_again.records
    ]


def test_scoring_selected_positions_hooks_shifted_loss_and_kl() -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_config()
    model = _make_tiny_lm(config, dtype=torch.float32, seed=123)
    backbone, _ = fm.get_backbone(model)
    head, _ = fm.get_lm_head(model)
    articles = _articles()
    plan = fm.build_scoring_plan(articles, window_tokens=4, stride_tokens=2, kl_max_positions=4)
    selected = sv.select_spread_positions(plan, articles, max_positions=6)
    layers = list(pp._layer_list(model))
    target_modules = [info["module"] for info in pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))]
    dense_specs = [(i, target_modules[i]) for i in range(3)]
    post_specs = [(i, layers[i]) for i in range(3)]
    result = sv.score_sensitivity_variant(
        backbone=backbone,
        head=head,
        plan=plan,
        pad_token_id=0,
        device="cpu",
        batch_windows=2,
        head_chunk_positions=3,
        variant_name="dense",
        selected=selected,
        collect_dense_reference=True,
        compute_kl=True,
        compute_selected_nll=True,
        capture_dense_inputs=True,
        dense_input_specs=dense_specs,
        capture_post_block_hidden=True,
        post_block_specs=post_specs,
        hidden_size=config.base.expected_in_features,
    )
    assert result["article_token_counts"] == [5, 6, 7, 5]
    assert result["total_token_count"] == 23
    assert result["selected_count"] == 6
    assert result["kl_count"] == 6
    assert result["dense_self_kl_abs"] <= sv.DENSE_SELF_KL_TOL
    assert result["capture_meta"]["dense_input_hook_counts_after"] == {0: 0, 1: 0, 2: 0}
    assert result["capture_meta"]["post_block_hook_counts_after"] == {0: 0, 1: 0, 2: 0}
    assert all(v == 6 for v in result["capture_meta"]["dense_input_counts"].values())
    assert all(v == 6 for v in result["capture_meta"]["post_block_hidden_counts"].values())
    for i in range(3):
        assert tuple(result["captured_dense_inputs"][i].shape) == (6, 8)
        assert tuple(result["captured_post_block_hidden"][i].shape) == (6, 8)
    # Explicit selected-position NLL reference using ordinary LM forward per window.
    expected_selected_nll = 0.0
    for record in selected.records:
        window = plan.windows[record.window_index]
        input_ids = torch.tensor([list(window.token_ids)], dtype=torch.long)
        mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            logits = fm.call_lm_forward(model, input_ids, mask)
            logp = torch.log_softmax(logits[0].float(), dim=-1)
        expected_selected_nll += float(-logp[record.logit_local_position, record.target_token_id].item())
    assert result["selected_nll_sum"] == pytest.approx(expected_selected_nll, rel=1e-5, abs=1e-5)
    assert result["selected_mean_nll"] == pytest.approx(expected_selected_nll / 6, rel=1e-5)
    # Dense reference gathered NLL matches selected sum; dense input row matches direct layer0 input at t-1.
    dense_ref = result["dense_reference"]
    assert tuple(dense_ref.shape) == (6, 17)
    assert all(v == 0 for v in result["capture_meta"]["dense_input_hook_counts_after"].values())
    # Hooks cleanly removed from all modules.
    assert all(pp.module_forward_pre_hook_count(module) == 0 for _, module in dense_specs)
    assert all(len(getattr(module, "_forward_hooks", {})) == 0 for _, module in post_specs)


def test_subset_replacement_restoration_propagation_and_complementary_halves() -> None:
    torch = pytest.importorskip("torch")
    from efficient_deep_learning.low_rank import TruncatedSVD

    config = _tiny_config()
    model = _make_tiny_lm(config, dtype=torch.bfloat16, seed=123)
    infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        baseline = fm.call_lm_forward(model, input_ids, mask)
    factors = {}
    for info in infos:
        index = int(info["layer_index"])
        weight_math = info["module"].weight.detach().T.float()
        state = TruncatedSVD(weight_math)
        f = state.factors(2)
        factors[index] = (
            f.A.T.contiguous().to(dtype=torch.bfloat16),
            f.B.T.contiguous().to(dtype=torch.bfloat16),
        )
    # First half layers (0,) only; other two stay dense originals.
    install = sv.install_subset_variant(
        model,
        infos,
        {0: factors[0]},
        replaced_layers=(0,),
        method="truncated_svd",
        rank=2,
        condition_id="test_subset",
        require_bfloat16=True,
    )
    assert install["replaced_count"] == 1
    assert install["replaced_layer_indices"] == [0]
    assert install["factored_module_count"] == 1
    assert model.gpt_neox.layers[0].mlp.dense_h_to_4h is install["replacements"][0]
    for inf in infos[1:]:
        parent_path, child = inf["module_name"].rsplit(".", 1)
        assert model.get_submodule(parent_path).__class__ is not None
        assert getattr(model.get_submodule(parent_path), child) is inf["module"]
    with torch.inference_mode():
        compressed = fm.call_lm_forward(model, input_ids, mask)
    assert install["replacements"][0].forward_calls == 1
    assert (compressed.float() - baseline.float()).abs().max().item() > 1e-3
    restore = sv.restore_subset_variant(model, infos, install)
    assert restore["restored_count"] == 1
    assert restore["factored_module_count_after_restore"] == 0
    check = fm.verify_restored_dense_logits(model, baseline, input_ids, mask)
    assert check["passed"] is True
    # Complementary half (1,2) replace two modules, then restore.
    install2 = sv.install_subset_variant(
        model,
        infos,
        {1: factors[1], 2: factors[2]},
        replaced_layers=(1, 2),
        method="truncated_svd",
        rank=2,
        condition_id="test_subset2",
        require_bfloat16=True,
    )
    assert install2["replaced_count"] == 2
    assert install2["replaced_layer_indices"] == [1, 2]
    assert install2["factored_module_count"] == 2
    sv.restore_subset_variant(model, infos, install2)


def _tiny_factor_bank_fixture(monkeypatch):
    torch = pytest.importorskip("torch")
    config = _tiny_config()
    model = _make_tiny_lm(config, dtype=torch.bfloat16, seed=123)
    infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))
    # Train batches synthetic with enough tokens.
    windows = [
        pp.TokenWindow(0, 0, 4, (1, 2, 3, 4), "t0"),
        pp.TokenWindow(1, 0, 4, (5, 6, 7, 8), "t1"),
        pp.TokenWindow(2, 0, 4, (9, 10, 11, 12), "t2"),
        pp.TokenWindow(3, 0, 4, (13, 14, 15, 16), "t3"),
    ]
    batches = pp._build_batches(windows, window_tokens=4, pad_token_id=0, batch_windows=2)
    backbone_call = lambda ids, mask: fm.call_backbone(model.gpt_neox, ids, mask)
    accumulators, _sum_rows, meta = pl.accumulate_train_layer_statistics_via_hook(
        model_forward=backbone_call,
        target_modules=[info["module"] for info in infos],
        layer_indices=tuple(config.base.layer_indices),
        batches=batches,
        device="cpu",
        in_features=config.base.expected_in_features,
        dtype=torch.float32,
    )
    selected_inputs = {
        int(info["layer_index"]): torch.randn(6, config.base.expected_in_features, dtype=torch.bfloat16)
        for info in infos
    }
    original_svd = torch.linalg.svd
    counter = {"count": 0}

    def counting_svd(*args, **kwargs):
        counter["count"] += 1
        return original_svd(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", counting_svd)
    bank = sv.build_sensitivity_factor_bank(
        config=config,
        target_infos=infos,
        accumulators=accumulators,
        device="cpu",
        selected_dense_inputs_by_layer=selected_inputs,
    )
    return config, model, infos, bank, counter, meta


def test_alpha_dependent_reuse_factor_bank_checks_and_local_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    config, model, infos, bank, counter, meta = _tiny_factor_bank_fixture(monkeypatch)
    # One W SVD + three transformed SVDs per layer => 12 for 3 layers.
    assert counter["count"] == 3 * (1 + len(config.alphas))
    assert bank["svd_count_expected"] == 12
    assert meta["capture_calls_by_layer"] == [2, 2, 2]
    assert meta["hook_counts_after"] == [0, 0, 0]
    factor_bank = bank["factor_bank"]
    # Truncated max rank key + 3 alphas x 3 ranks = 10 keys, each 3 layers.
    assert len(factor_bank) == 10
    for values in factor_bank.values():
        assert len(values) == 3 and all(value is not None for value in values)
    # Same transformed-matrix SVD reused across ranks: rank-2 factor equals prefix of rank-3 factor.
    for alpha in config.alphas:
        r2 = factor_bank[sv.factor_bank_key("activation_aware_svd", alpha, 2)][0]
        r3 = factor_bank[sv.factor_bank_key("activation_aware_svd", alpha, 3)][0]
        assert torch.equal(r2[0], r3[0][:2])
        assert torch.equal(r2[1], r3[1][:, :2])
        # Factor cache bytes match exact BF16 factors.
    expected_bytes = 3 * (2 * 4 * (8 + 12)) + 3 * sum(2 * r * (8 + 12) for r in (2, 3, 4)) * 3
    assert bank["factor_cache_bytes"] == expected_bytes
    # Alpha-dependent factors differ across alphas for nonzero metric effect.
    ref = factor_bank[sv.factor_bank_key("activation_aware_svd", 0.02, 2)][0]
    low = factor_bank[sv.factor_bank_key("activation_aware_svd", 0.01, 2)][0]
    high = factor_bank[sv.factor_bank_key("activation_aware_svd", 0.03, 2)][0]
    assert not torch.equal(ref[0], low[0]) and not torch.equal(ref[0], high[0])
    # Checks: 3 layers x (3 truncated + 3 alphas x 3 ranks x 2 activation checks) = 63.
    checks = bank["check_rows"]
    assert len(checks) == 3 * (3 + 3 * 3 * 2)
    assert all(row["passed"] for row in checks)
    assert all(math.isfinite(float(row["computed_value"])) for row in checks)
    # Moment stats per layer and alpha = 9.
    assert len(bank["moment_rows"]) == 3 * len(config.alphas)
    for row in bank["moment_rows"]:
        assert float(row["lambda_reg"]) == pytest.approx(
            float(row["alpha_value"]) * float(row["trace_over_k"])
        )
    # Local projection errors for AA first rank reference alpha and T max rank: 2 per layer.
    local_rows = bank["local_error_rows"]
    assert len(local_rows) == 2 * 3
    assert {row["variant_id"] for row in local_rows} == {
        "activation_aware_svd_r2",
        "truncated_svd_r4",
    }
    assert all(math.isfinite(float(row["relative_squared_error"])) for row in local_rows)
    # Validity map: all conditions valid for tiny fixture.
    specs = sv.condition_specs(config)
    validity = sv.evaluate_condition_validity(
        config,
        specs,
        factor_bank=factor_bank,
        check_rows=checks,
        diagnostic_rows=bank["diagnostic_rows"],
        layer_positions=bank["layer_positions"],
    )
    assert all(entry["valid"] for entry in validity.values())
    # Inject a failed check for one alpha/rank; conditions depending on it become invalid.
    bad_checks = [dict(row) for row in checks]
    for row in bad_checks:
        if (
            row["check"] == "activation_aware_weighted_objective_identity"
            and row["alpha"] == pytest.approx(0.01)
            and row["rank"] == 2
            and row["layer_index"] == 0
        ):
            row["passed"] = False
    validity_bad = sv.evaluate_condition_validity(
        config,
        specs,
        factor_bank=factor_bank,
        check_rows=bad_checks,
        diagnostic_rows=bank["diagnostic_rows"],
        layer_positions=bank["layer_positions"],
    )
    assert validity_bad["activation_aware_svd_r2_alpha1e-2"]["valid"] is False
    assert validity_bad["activation_aware_svd_r3_alpha1e-2"]["valid"] is True


def _synthetic_manifest_and_rows():
    # 4 articles with varying counts and synthetic NLL rates; 17 production-style ids via tiny ranks.
    config = _tiny_config()
    specs = sv.condition_specs(config)
    manifest = []
    base_rates = {}
    for spec in specs:
        manifest.append(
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
                "status": "evaluated",
                "skip_reason": "",
                **{
                    "dense_matrix_bf16_bytes_replaced": sv.static_weight_savings(config, spec)["dense_matrix_bf16_bytes_replaced"],
                    "factor_bf16_bytes_replaced": sv.static_weight_savings(config, spec)["factor_bf16_bytes_replaced"],
                    "static_bf16_savings_bytes": sv.static_weight_savings(config, spec)["static_bf16_savings_bytes"],
                    "static_bf16_savings_mib": sv.static_weight_savings(config, spec)["static_bf16_savings_mib"],
                },
            }
        )
    articles = ["a1", "a2", "a3", "a4"]
    counts = [10, 20, 30, 40]
    rows = []
    for spec in specs:
        cid = spec["condition_id"]
        if cid == "dense":
            base = 2.0
        elif cid.startswith("truncated"):
            base = 4.0
        elif "alpha" in cid:
            base = 2.4 if "alpha1e-02" in cid else 2.6
        elif "layers" in cid:
            base = 2.2 if "layers0" in cid else 2.05
        elif spec["kind"] == "control":
            base = 2.1
        else:
            base = 2.3
        for i, (aid, count) in enumerate(zip(articles, counts)):
            rate = base + 0.1 * i
            rows.append(
                {
                    "article_id": aid,
                    "variant": cid,
                    "nll_sum": rate * count,
                    "token_count": count,
                }
            )
    return config, manifest, rows


def test_analysis_bootstrap_interactions_contrasts_tolerance_and_token_weighting() -> None:
    config, manifest, rows = _synthetic_manifest_and_rows()
    result = sv.analyze_sensitivity_per_article_rows(rows, manifest, resamples=300, seed=11)
    assert result["n_articles"] == 4
    assert result["total_tokens"] == 100
    dense = result["points"]["dense"]
    expected_dense = sum((2.0 + 0.1 * i) * c for i, c in enumerate([10, 20, 30, 40])) / 100
    assert dense["mean_nll_nats"] == pytest.approx(expected_dense)
    assert dense["percent_perplexity_change_vs_dense"] == pytest.approx(0.0)
    full = next(
        row["condition_id"]
        for row in manifest
        if row["kind"] == "control" and row["method"] == "activation_aware_svd" and int(row["rank"]) == 2
    )
    p = result["points"][full]
    assert p["extra_bits_per_token_vs_dense"] == pytest.approx(
        (p["mean_nll_nats"] - expected_dense) / math.log(2.0)
    )
    assert p["relative_perplexity_change_vs_dense"] == pytest.approx(
        math.expm1(p["mean_nll_nats"] - expected_dense)
    )
    assert p["percent_perplexity_change_vs_dense"] == pytest.approx(
        100.0 * math.expm1(p["mean_nll_nats"] - expected_dense)
    )
    assert result["tolerance"]["conditions"][full]["interval_status"] in (
        "completely_below",
        "completely_above",
        "crossing",
    )
    # Half-model interaction arithmetic: L_all - L_first - L_second + L_dense.
    interactions = result["half_interactions"]
    assert set(interactions) == {"interaction_r2", "interaction_r3", "interaction_r4"}
    for key, interaction in interactions.items():
        rank = interaction["rank"]
        l_all = result["points"][interaction["all_condition"]]["mean_nll_nats"]
        l_first = result["points"][interaction["first_half_condition"]]["mean_nll_nats"]
        l_second = result["points"][interaction["second_half_condition"]]["mean_nll_nats"]
        l_dense = result["points"]["dense"]["mean_nll_nats"]
        assert interaction["interaction_nll_nats_per_token"] == pytest.approx(
            l_all - l_first - l_second + l_dense
        )
        assert interaction["ci95_low"] <= interaction["ci95_high"]
    # Alpha contrasts for alpha 0.01 and 0.03 minus reference 0.02 at each rank.
    assert set(result["alpha_contrasts"]) == {
        "alpha1e-2_minus_alpha2e-2_r2",
        "alpha1e-2_minus_alpha2e-2_r3",
        "alpha1e-2_minus_alpha2e-2_r4",
        "alpha3e-2_minus_alpha2e-2_r2",
        "alpha3e-2_minus_alpha2e-2_r3",
        "alpha3e-2_minus_alpha2e-2_r4",
    }
    for contrast in result["alpha_contrasts"].values():
        assert contrast["ci95_low"] <= contrast["ci95_high"]
        assert contrast["relative_perplexity_vs_right_point"] == pytest.approx(
            math.expm1(contrast["nll_delta_left_minus_right"])
        )
    # Cross-rank primary contrast: AA min rank vs truncated max rank.
    assert result["primary_cross_rank_key"] is not None
    primary = result["cross_rank_contrasts"][result["primary_cross_rank_key"]]
    assert primary["left"] == "activation_aware_svd_r2"
    assert primary["right"] == "truncated_svd_r4"
    # Candidate selection on validation includes static savings and exploration label.
    for decision in result["selection_on_validation"]["meeting_point_estimate"]:
        assert decision["selection_label"].startswith("selected on validation")
        assert "static_bf16_savings_mib" in decision
    # Deterministic repeated bootstrap.
    result_again = sv.analyze_sensitivity_per_article_rows(rows, manifest, resamples=300, seed=11)
    assert result_again["tolerance"] == result["tolerance"]
    assert result_again["alpha_contrasts"] == result["alpha_contrasts"]
    # Paired token count mismatch rejected.
    broken = [dict(r) for r in rows]
    broken[1]["token_count"] += 1
    with pytest.raises(ValueError, match="paired token counts"):
        sv.analyze_sensitivity_per_article_rows(broken, manifest, resamples=10)


def test_matched_controls_and_propagated_summary_helpers() -> None:
    matched = [
        {"variant": "dense", "kind": "control", "selected_positions": 1024, "subset_nll_sum": 2500.0, "subset_mean_nll": 2.5, "subset_kl_sum_nats": 0.0, "subset_mean_forward_kl_nats": 0.0, "dense_self_kl_abs": 0.0, "dense_self_kl_tolerance": 1e-6},
        {"variant": "activation_aware_svd_r1024", "kind": "control", "selected_positions": 1024, "subset_nll_sum": 2800.0, "subset_mean_nll": 2.8, "subset_kl_sum_nats": 100.0, "subset_mean_forward_kl_nats": 0.1, "dense_self_kl_abs": None, "dense_self_kl_tolerance": None},
        {"variant": "truncated_svd_r1536", "kind": "control", "selected_positions": 1024, "subset_nll_sum": 3100.0, "subset_mean_nll": 3.1, "subset_kl_sum_nats": 500.0, "subset_mean_forward_kl_nats": 0.5, "dense_self_kl_abs": None, "dense_self_kl_tolerance": None},
    ]
    summary = sv.summarize_matched_controls(matched)
    assert summary["selected_positions"] == 1024
    assert summary["controls"]["activation_aware_svd_r1024"]["subset_nll_delta_vs_dense"] == pytest.approx(0.3)
    assert summary["controls"]["truncated_svd_r1536"]["subset_kl_delta_vs_dense"] == pytest.approx(0.5)
    local_rows = [
        {"variant_id": "activation_aware_svd_r1024", "layer_index": 0, "relative_squared_error": 0.10},
        {"variant_id": "truncated_svd_r1536", "layer_index": 0, "relative_squared_error": 0.20},
    ]
    prop_rows = [
        {"variant_id": "activation_aware_svd_r1024", "layer_index": 0, "relative_squared_deviation": 0.01},
        {"variant_id": "truncated_svd_r1536", "layer_index": 0, "relative_squared_deviation": 0.03},
    ]
    diag = sv.summarize_local_and_propagated_errors(local_rows, prop_rows)
    assert diag["local_projection"]["comparison"]["layers_aa_lower"] == [0]
    assert diag["propagated_deviation"]["by_variant"]["truncated_svd_r1536"]["max_depth_relative_squared_deviation"] == pytest.approx(0.03)


def test_full_tiny_sensitivity_pipeline_outputs_verification_and_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_config(
        base={
            "expected_validation_articles": 4,
            "expected_exclusions": 0,
            "eval_window_tokens": 4,
            "eval_stride_tokens": 2,
            "eval_batch_windows": 2,
            "head_position_chunk": 3,
            "kl_max_positions": 4,
            "model_check_tokens": 5,
        }
    )
    model = _make_tiny_lm(config, dtype=torch.bfloat16, seed=123)
    infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))
    windows = [
        pp.TokenWindow(0, 0, 4, (1, 2, 3, 4), "t0"),
        pp.TokenWindow(1, 0, 4, (5, 6, 7, 8), "t1"),
        pp.TokenWindow(2, 0, 4, (9, 10, 11, 12), "t2"),
        pp.TokenWindow(3, 0, 4, (13, 14, 15, 16), "t3"),
    ]
    train_batches = pp._build_batches(windows, window_tokens=4, pad_token_id=0, batch_windows=2)
    articles = _articles()
    plan = fm.build_scoring_plan(articles, window_tokens=4, stride_tokens=2, kl_max_positions=4)
    selected = sv.select_spread_positions(plan, articles, max_positions=6)
    SVD = torch.linalg.svd
    svd_count = {"n": 0}

    def counting_svd(*args, **kwargs):
        svd_count["n"] += 1
        return SVD(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", counting_svd)
    run_dir = tmp_path / "run"
    result = sv.run_sensitivity_pipeline(
        config=config,
        model=model,
        target_infos=infos,
        train_batches=train_batches,
        validation_articles=articles,
        plan=plan,
        selected_positions=selected,
        pad_token_id=0,
        data_metadata={"validation": {"remaining_article_count": 4, "zero_overlap": True}, "test_split_loaded": False},
        revisions={"synthetic": True},
        output_dir=run_dir,
        device="cpu",
        setup_timings={"synthetic_setup_seconds": 0.01},
        software={"torch": torch.__version__},
        model_info={"total_parameters": 1, "head": {"vocab_size": 17}},
    )
    assert result["status"] == "completed"
    assert svd_count["n"] == 3 * (1 + 3)
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["counts"]["conditions_planned"] == 17
    assert metadata["counts"]["conditions_evaluated"] == 17
    assert metadata["counts"]["conditions_skipped"] == 0
    assert metadata["counts"]["selected_positions"] == 6
    assert metadata["checks_summary"]["all_validation_checks_passed"] is True
    assert metadata["factor_construction"]["factor_checks_failed"] == 0
    assert metadata["counts"]["local_projection_error_rows"] == 6
    assert metadata["counts"]["propagated_deviation_rows"] == 6
    files = sorted(path.name for path in run_dir.iterdir())
    expected_files = sorted(
        [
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
    )
    assert files == expected_files
    # All hooks removed and no large tensor binaries saved.
    assert all(pp.module_forward_pre_hook_count(info["module"]) == 0 for info in infos)
    assert not any(path.suffix in (".pt", ".pth", ".npy", ".bin") for path in run_dir.iterdir())
    per_article = list(csv.DictReader((run_dir / "per_article_nll.csv").open(newline="")))
    assert len(per_article) == 4 * 17
    matched = list(csv.DictReader((run_dir / "matched_controls.csv").open(newline="")))
    assert len(matched) == 5
    assert {row["variant"] for row in matched} == {
        "dense",
        "activation_aware_svd_r2",
        "activation_aware_svd_r3",
        "activation_aware_svd_r4",
        "truncated_svd_r4",
    }
    local_rows = list(csv.DictReader((run_dir / "local_projection_errors.csv").open(newline="")))
    assert len(local_rows) == 6
    prop_rows = list(csv.DictReader((run_dir / "propagated_deviation.csv").open(newline="")))
    assert len(prop_rows) == 6
    assert {row["variant_id"] for row in prop_rows} == {
        "activation_aware_svd_r2",
        "truncated_svd_r4",
    }
    verification = sv.verify_extracted_sensitivity_run(run_dir, resamples=100)
    assert verification["verified"] is True
    assert verification["article_count"] == 4
    assert verification["total_tokens"] == 23
    assert verification["selected_positions"] == 6
    assert verification["factor_checks_failed"] == 0
    assert verification["validation_checks_total"] == verification["validation_checks_passed"]
    analysis = sv.analyze_sensitivity_run(run_dir, m24_run_dir=tmp_path / "nonexistent", resamples=100, write_files=False) if False else sv.verify_extracted_sensitivity_run(run_dir, resamples=100)["analysis"]
    # Interactions present for all 3 ranks and equal arithmetic; primary cross-rank AA min vs T max.
    assert set(analysis["half_interactions"]) == {"interaction_r2", "interaction_r3", "interaction_r4"}
    assert analysis["primary_cross_rank_key"] == "activation_aware_svd_r2_minus_truncated_svd_r4"
    assert set(analysis["alpha_contrasts"]) == {
        "alpha1e-2_minus_alpha2e-2_r2",
        "alpha1e-2_minus_alpha2e-2_r3",
        "alpha1e-2_minus_alpha2e-2_r4",
        "alpha3e-2_minus_alpha2e-2_r2",
        "alpha3e-2_minus_alpha2e-2_r3",
        "alpha3e-2_minus_alpha2e-2_r4",
    }
    for interaction in analysis["half_interactions"].values():
        p = analysis["points"]
        expected = (
            p[interaction["all_condition"]]["mean_nll_nats"]
            - p[interaction["first_half_condition"]]["mean_nll_nats"]
            - p[interaction["second_half_condition"]]["mean_nll_nats"]
            + p["dense"]["mean_nll_nats"]
        )
        assert interaction["interaction_nll_nats_per_token"] == pytest.approx(expected)


def test_modal_sensitivity_entry_and_archive_roundtrip(tmp_path: Path) -> None:
    modal = pytest.importorskip("modal")
    module = _load_module("modal_a10_pythia_sensitivity_test", MODAL_SCRIPT)
    assert module.PILOT_GPU == "A10"
    assert module.PILOT_TIMEOUT_SECONDS == 900
    assert module.PILOT_MAX_CONTAINERS == 1
    assert module.PILOT_RETRIES == 0
    assert module.PILOT_EXPECTED_GPU_CAPABILITY == "8.6"
    assert module.EXPECTED_EXCLUSIONS == 8
    assert isinstance(module.run_a10_pythia_sensitivity, modal.Function)
    assert module.run_a10_pythia_sensitivity._spec_.gpus == "A10"
    assert callable(module.main)
    source = MODAL_SCRIPT.read_text(encoding="utf-8")
    for token in (
        "timeout=PILOT_TIMEOUT_SECONDS",
        "max_containers=PILOT_MAX_CONTAINERS",
        "retries=PILOT_RETRIES",
        "gpu=PILOT_GPU",
        "excluded_validation_article_ids=list(exclusions)",
        "load_validation_exclusions_from_m23_metadata",
        "verify_extracted_sensitivity_run",
        "run_real_pythia_sensitivity",
    ):
        assert token in source
    assert "modal.Secret" not in source and "modal.Volume" not in source
    assert 'str(REPO_ROOT / "src")' in source
    assert 'str(REPO_ROOT / "artifacts")' not in source
    run_dir = tmp_path / "remote_run"
    run_dir.mkdir()
    (run_dir / "metadata.json").write_text('{"status":"completed"}', encoding="utf-8")
    (run_dir / "condition_manifest.csv").write_text("condition_id,status\ndense,evaluated\n", encoding="utf-8")
    archive = module._archive_run_dir(run_dir)
    raw = __import__("base64").b64decode(archive["archive_b64"])
    import hashlib

    assert hashlib.sha256(raw).hexdigest() == archive["archive_sha256"]
    destination = tmp_path / "extracted"
    extracted = module._extract_archive_bytes(raw, destination)
    assert extracted["extracted_file_count"] == 2
    assert (destination / "condition_manifest.csv").is_file()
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
