"""Offline focused tests for the M3A.3a full greedy request experiment."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from efficient_deep_learning import pythia_cached_decoding as cd
from efficient_deep_learning import pythia_cuda_graph_request as cr
from efficient_deep_learning import pythia_full_model as fm
from efficient_deep_learning import pythia_h4_timing as h4
from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp
from efficient_deep_learning import pythia_validation_sensitivity as sv

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pythia_cuda_graph_request.py"


def _load_h4_test_helpers():
    path = REPO_ROOT / "tests" / "test_pythia_h4_timing.py"
    spec = importlib.util.spec_from_file_location("m3a3a_h4_test_helpers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_full_request_config(**overrides):
    base_defaults = dict(
        model_id="synthetic-model",
        tokenizer_id="synthetic-model",
        dataset_id="synthetic-dataset",
        dataset_config_name="synthetic-config",
        model_revision=None,
        tokenizer_revision=None,
        dataset_revision=None,
        layer_indices=(0, 1),
        expected_in_features=4,
        expected_out_features=6,
        train_rows=8,
        train_window_tokens=4,
        seed=17,
        alpha=0.02,
        methods=("truncated_svd", "activation_aware_svd"),
        ranks=(2, 3),
        expected_validation_articles=9,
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
    base_overrides = overrides.pop("base", {})
    base_defaults.update(base_overrides)
    defaults = dict(
        prompt_length=128,
        generated_tokens=64,
        prompt_start_offset=0,
        prompt_article_count=9,
        target_request_sets=1,
        matched_prompt_count=2,
        target_blocks=10,
        warmup_iterations_per_cell_prompt=1,
        capture_warmup_iterations=1,
        near_tie_logit_margin=0.25,
        correctness_rel_frobenius_tol=2e-2,
        correctness_max_abs_tol=0.75,
        distinguish_relative_threshold=1e-6,
        max_total_seconds=900,
        safety_margin_seconds=90,
        partial_layers=(0,),
    )
    defaults.update(overrides)
    return cr.FullRequestConfig(
        base=fm.full_model_config(**base_defaults), **defaults
    )


def _synthetic_rows(
    *,
    blocks=10,
    prompts=5,
    times=None,
    perturb=0.002,
):
    times = times or {
        "dense_eager": 0.64,
        "dense_replay": 0.32,
        "aa1024_eager": 0.68,
        "aa1024_replay": 0.29,
        "aa1536_layers0_7_eager": 0.65,
        "aa1536_layers0_7_replay": 0.28,
    }
    rows = []
    for block in range(blocks):
        for prompt in range(prompts):
            for cell_index, cell in enumerate(cr.CELL_IDS):
                base = float(times[cell])
                wall = base * (1.0 + perturb * block + 0.0005 * prompt)
                request_event = wall * 0.998
                first = wall * 0.05
                staging = wall * 0.02
                decode = wall - first - staging
                rep = cell.rsplit("_", 1)[0]
                mode = cell.rsplit("_", 1)[1]
                rows.append(
                    {
                        "cell_id": cell,
                        "representation": rep,
                        "condition_id": f"cond_{rep}",
                        "mode": mode,
                        "method": "dense" if rep == "dense" else "activation_aware_svd",
                        "rank": None if rep == "dense" else (1024 if rep == "aa1024" else 1536),
                        "alpha": None if rep == "dense" else 0.001,
                        "replaced_layers": "",
                        "block_index": block,
                        "prompt_id": prompt,
                        "prompt_ids": str(prompt),
                        "prompt_article_id": f"a{prompt}",
                        "cell_order_in_prompt": cell_index,
                        "request_order_in_block": block * 30 + prompt * 6 + cell_index,
                        "prompt_tokens": 128,
                        "generated_tokens": 64,
                        "decode_steps": 63,
                        "output_tokens_total": 64,
                        "wall_request_seconds": wall,
                        "request_event_seconds": request_event,
                        "first_token_availability_seconds": first,
                        "post_prefill_staging_seconds": staging,
                        "decode_total_seconds": decode,
                        "event_phase_residual_seconds": request_event - wall,
                        "output_tokens_per_second_wall": 64.0 / wall,
                        "output_tokens_per_second_event": 64.0 / request_event,
                        "final_cache_length": 191,
                        "mode_is_real_cuda_graph": True,
                        "event_clock": "test",
                        "timing_domain": "warm_full_greedy_request_128prompt_64output",
                    }
                )
    return rows


def test_dry_run_plan_pure_prediction_savings_and_bounds() -> None:
    code = (
        "import sys; from efficient_deep_learning import pythia_cuda_graph_request as cr; "
        "plan=cr.build_full_request_dry_run_plan(); "
        "assert plan['cell_count']==6; "
        "assert [c['cell_id'] for c in plan['cells']]==list(cr.CELL_IDS); "
        "assert plan['request_protocol']['expected_scored_rows']==300; "
        "assert plan['request_protocol']['expected_warmup_rows']==60; "
        "assert plan['request_protocol']['decode_steps_after_prefill']==63; "
        "assert 'AA1024 has lower' in plan['prediction']['primary_prediction']; "
        "assert '1.05x' in plan['prediction']['practical_comparison_separate']; "
        "assert plan['graph_protocol']['long_graph_first_no_chunking_in_initial_implementation'] is True; "
        "assert plan['proposed_remote_bounds']['timeout_seconds']==900; "
        "assert plan['proposed_remote_bounds']['retries']==0; "
        "assert plan['proposed_remote_bounds']['worst_case_full_timeout_direct_estimate_usd']<0.50; "
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules; "
        "assert 'datasets' not in sys.modules and 'modal' not in sys.modules and 'numpy' not in sys.modules; "
        "print('ok')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
    plan = cr.build_full_request_dry_run_plan()
    savings = {c["cell_id"]: c["static_bf16_savings_mib"] for c in plan["cells"]}
    assert savings["dense_eager"] == 0.0
    assert savings["aa1024_eager"] == pytest.approx(192.0)
    assert savings["aa1536_layers0_7_eager"] == pytest.approx(16.0)
    assert plan["representations"]["aa1536_layers0_7"]["replaced_layers"] == list(range(8))
    assert plan["representations"]["aa1536_layers0_7"]["unreplaced_layers"] == list(range(8, 16))
    assert plan["workspace"]["aa1024_factor_mib"] == pytest.approx(320.0)
    assert plan["workspace"]["aa1536_layers0_7_factor_mib"] == pytest.approx(240.0)
    assert plan["proposed_remote_bounds"]["authorized_submissions"] == 3


def test_plan_coverage_and_warmup_balance() -> None:
    config = cr.default_full_request_config()
    cells = cr.cell_specs(config)
    assert [c["cell_id"] for c in cells] == list(cr.CELL_IDS)
    warmups = cr.balanced_warmup_plan(config, cells)
    assert len(warmups) == 6 * 5 * 2
    counts = {}
    for entry in warmups:
        key = (entry["cell_id"], entry["prompt_id"])
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 30
    assert set(counts.values()) == {2}
    plan = cr.build_scoring_plan(config, cells, seed=2027)
    assert plan["expected_rows"] == 300
    assert len(plan["blocks"]) == 10
    for block in plan["blocks"]:
        assert len(block["entries"]) == 30
        keys = {(e["cell_id"], e["prompt_id"]) for e in block["entries"]}
        assert len(keys) == 30
        assert sorted(e["request_order_in_block"] for e in block["entries"]) == list(range(30))
    assert cr.build_scoring_plan(config, cells, seed=2027) == plan


def test_analysis_arithmetic_joint_bootstrap_and_practical_target() -> None:
    config = cr.default_full_request_config()
    rows = _synthetic_rows()
    analysis = cr.analyze_full_request_rows(
        rows, config=config, resamples=200, seed=11
    )
    assert analysis["rows_verified"] == 300
    wall = analysis["metrics"]["wall_request_seconds"]
    assert wall["primary"] is True
    # Ratio of sums / matched means.
    assert wall["derived"]["aa1024_eager_dense_ratio"]["point_ratio_of_sums"] == pytest.approx(0.68 / 0.64, rel=1e-3)
    assert wall["derived"]["aa1024_replay_dense_ratio"]["point_ratio_of_sums"] == pytest.approx(0.29 / 0.32, rel=1e-3)
    expected_R = ((0.29 / 0.32) / (0.68 / 0.64))
    assert wall["derived"]["R_aa1024_full"]["point_ratio_of_sums"] == pytest.approx(expected_R, rel=1e-3)
    assert (
        wall["derived"]["R_aa1024_full"]["ci95_low"] - 1e-12
        <= wall["derived"]["R_aa1024_full"]["point_ratio_of_sums"]
        <= wall["derived"]["R_aa1024_full"]["ci95_high"] + 1e-12
    )
    assert wall["derived"]["dense_eager_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(2.0, rel=1e-3)
    assert wall["derived"]["aa1024_eager_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(0.68 / 0.29, rel=1e-3)
    assert wall["derived"]["aa1536_layers0_7_eager_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(0.65 / 0.28, rel=1e-3)
    assert len(wall["block_estimates"]) == 10
    assert "R_aa1024_full" in wall["block_spread_pct_of_median"]
    assert wall["spread_above_5pct"]["R_aa1024_full"] is False
    assert wall["absolute"]["dense_eager"]["observations"] == 50
    assert wall["absolute"]["dense_eager"]["median_output_tokens_per_second_wall"] > 0
    # Prediction checks.
    assert analysis["prediction_checks"]["opposite_ordering_prediction_supported"] is True
    # Practical AA1536 replay speedup: dense_replay / aa1536_replay = 0.32/0.28=1.1429.
    practical = analysis["practical_comparison"]
    assert practical["speedup"]["point_ratio_of_sums"] == pytest.approx(0.32 / 0.28, rel=1e-3)
    assert practical["point_reaches_1_05"] is True
    assert practical["interval_clears_1_05"] is True
    # Decode metric also has R_decode aliases.
    decode = analysis["metrics"]["decode_total_seconds"]
    assert "R_aa1024_decode" in decode["derived"]
    assert decode["derived"]["R_aa1024_decode"]["point_ratio_of_sums"] == pytest.approx(expected_R, rel=1e-3)
    # Point reaching 1.05 but interval not clearing: add block noise to AAR replay.
    rows_noisy = _synthetic_rows()
    for row in rows_noisy:
        if row["cell_id"] == "aa1536_layers0_7_replay":
            block = row["block_index"]
            row["wall_request_seconds"] *= 0.5 if block < 5 else 1.5
    analysis_noisy = cr.analyze_full_request_rows(
        rows_noisy, config=config, resamples=100, seed=5
    )
    practical_noisy = analysis_noisy["practical_comparison"]
    assert practical_noisy["point_reaches_1_05"] is True
    assert practical_noisy["interval_clears_1_05"] is False
    # Invalid coverage / duplicate / bad timing rejected.
    missing = [r for r in rows if not (r["cell_id"] == "dense_eager" and r["block_index"] == 0 and r["prompt_id"] == 0)]
    with pytest.raises(cr.PythiaFullRequestError):
        cr.analyze_full_request_rows(missing, config=config, resamples=20)
    duplicate = rows + [dict(rows[0])]
    with pytest.raises(cr.PythiaFullRequestError):
        cr.analyze_full_request_rows(duplicate, config=config, resamples=20)
    bad = [dict(r) for r in rows]
    bad[0]["wall_request_seconds"] = -1.0
    with pytest.raises(cr.PythiaFullRequestError):
        cr.analyze_full_request_rows(bad, config=config, resamples=20)


def test_invalid_replay_and_storage_checks() -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    config = _tiny_full_request_config()
    model = helpers._make_tiny_cached_lm(k=4, n=6, layers=2, vocab=11, seed=123)
    backbone, _ = fm.get_backbone(model)
    interface = cd.resolve_backbone_cache_interface(backbone)
    head, _ = fm.get_lm_head(model)
    buffers = cr._make_buffers(
        config=config,
        device="cpu",
        torch=torch,
        vocab_size=11,
        logits_dtype=head.weight.dtype,
        with_probes=False,
    )
    prompt = torch.randint(1, 11, (1, 128), generator=torch.Generator().manual_seed(3))
    with pytest.raises(cr.PythiaFullRequestError, match="real CUDA graph handle"):
        cr.execute_full_request(
            model=model,
            backbone=backbone,
            interface=interface,
            head=head,
            buffers=buffers,
            prompt_tokens=prompt,
            mode="replay",
            handle={"is_real_cuda_graph": False},
            config=config,
            torch=torch,
            device="cpu",
        )
    # Storage audit catches wrong placement/metadata.
    target_infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))
    dense_spec = next(s for s in cr.cell_specs(config) if s["representation"] == "dense")
    audit = cr.verify_representation_storage(
        model=model, target_infos=target_infos, config=config, spec=dense_spec
    )
    assert audit["measured_bytes_match_expected"] is True
    assert audit["factored_module_count"] == 0
    wrong_spec = dict(dense_spec)
    wrong_spec["representation"] = "aa1024"
    wrong_spec["method"] = "activation_aware_svd"
    wrong_spec["rank"] = 2
    wrong_spec["replaced_layers"] = (0,)
    with pytest.raises(cr.PythiaFullRequestError):
        cr.verify_representation_storage(
            model=model, target_infos=target_infos, config=config, spec=wrong_spec
        )


class _SimpleDynamicCache:
    def __init__(self, layers):
        self.layers = layers

    def __len__(self):
        return len(self.layers)

    def get_seq_length(self, layer_idx=0):
        layer = self.layers[int(layer_idx or 0)]
        return int(layer.keys.shape[-2]) if layer.keys is not None else 0

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.get_seq_length(layer_idx) + int(query_length), 0

    def update(self, key_states, value_states, layer_idx=None, *args, **kwargs):
        torch = pp._torch()
        idx = 0 if layer_idx is None else int(layer_idx)
        layer = self.layers[idx]
        if layer.keys is None or layer.keys.numel() == 0:
            layer.keys = key_states
            layer.values = value_states
        else:
            layer.keys = torch.cat([layer.keys, key_states], dim=-2)
            layer.values = torch.cat([layer.values, value_states], dim=-2)
        return layer.keys, layer.values


class _FakeCudaGraphObject:
    def __init__(self, replay_fn):
        self._replay_fn = replay_fn

    def replay(self):
        self._replay_fn()


class _FakeRequestGraphBackend:
    """CPU fixture substitute for torch.cuda.CUDAGraph; exercises orchestration only."""

    is_real_cuda_graph = True

    def capture_request_graph(
        self,
        *,
        segment_fn,
        build_scratch_state_fn,
        token_buffer,
        mask_full,
        tokens_out,
        probes_buffer,
        probe_map,
        warmup_iterations,
    ):
        initial_cache, scratch_first = build_scratch_state_fn()
        token_buffer.copy_(scratch_first.view(1, 1))
        tokens_out[0].copy_(scratch_first[0])
        initial_kv = cd.cache_layer_tensors(initial_cache)
        initial_lengths = cd.get_cache_lengths_per_layer(initial_cache)
        past_final = segment_fn(
            initial_cache, token_buffer, mask_full, tokens_out, probes_buffer
        )
        final_kv = cd.cache_layer_tensors(past_final)
        final_lengths = cd.get_cache_lengths_per_layer(past_final)
        handle = {
            "backend": "fake_request_graph_fixture",
            "is_real_cuda_graph": True,
            "initial_kv": list(initial_kv),
            "final_kv": final_kv,
            "past_final_cache": past_final,
            "token_buffer": token_buffer,
            "mask_full": mask_full,
            "tokens_out": tokens_out,
            "probes_buffer": probes_buffer,
            "probe_map": dict(probe_map) if probe_map is not None else None,
            "initial_cache_lengths": initial_lengths,
            "captured_final_cache_lengths": final_lengths,
            "warmup_iterations": int(warmup_iterations),
            "warmup_seconds": 0.0,
            "capture_seconds": 0.0,
            "total_capture_seconds": 0.0,
            "side_stream_warmup_ordered": True,
        }

        def _replay():
            layers = [
                SimpleNamespace(keys=k.clone(), values=v.clone())
                for k, v in handle["initial_kv"]
            ]
            cache = _SimpleDynamicCache(layers)
            past = segment_fn(cache, token_buffer, mask_full, tokens_out, probes_buffer)
            final_now = cd.cache_layer_tensors(past)
            for (fk, fv), (nk, nv) in zip(handle["final_kv"], final_now):
                fk.copy_(nk)
                fv.copy_(nv)

        handle["graph"] = _FakeCudaGraphObject(_replay)
        return handle


def test_full_tiny_orchestration_with_patched_loaders_and_fake_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    config = _tiny_full_request_config()
    dense_model = helpers._make_tiny_cached_lm(k=4, n=6, layers=2, vocab=11, seed=123, dtype=torch.bfloat16)
    aa1024_model = helpers._make_tiny_cached_lm(k=4, n=6, layers=2, vocab=11, seed=123, dtype=torch.bfloat16)
    aa1536_model = helpers._make_tiny_cached_lm(k=4, n=6, layers=2, vocab=11, seed=123, dtype=torch.bfloat16)
    validation_articles = [
        fm.ValidationArticle(
            article_index=i,
            article_id=f"v{i}",
            tokens=tuple(1 + ((i * 3 + j) % 10) for j in range(220)),
        )
        for i in range(9)
    ]
    revisions = {
        "model": {"resolved_revision": "synthetic-model-sha"},
        "tokenizer": {"resolved_revision": "synthetic-model-sha"},
        "dataset": {"resolved_revision": "synthetic-dataset-sha"},
    }
    train_windows = [
        pp.TokenWindow(0, 0, 4, (1, 2, 3, 4), "t0"),
        pp.TokenWindow(1, 0, 4, (5, 6, 7, 8), "t1"),
    ]
    models_to_load = [dense_model, aa1024_model, aa1536_model]
    load_index = {"value": 0}

    def fake_load_model(_config, _revisions, *, device, model_loader=None):
        model = models_to_load[load_index["value"]]
        load_index["value"] += 1
        infos = pl.locate_layer_modules(
            model, fm.projection_config_for_data(_config.base)
        )
        return (
            model,
            infos,
            {"torch": torch.__version__},
            {
                "total_parameters": 1,
                "head": {"vocab_size": 11},
                "attention_implementation": "eager",
                "attention_implementation_requested": "eager",
                "attention_fallback_reason": None,
            },
        )

    monkeypatch.setattr(pp, "resolve_revisions", lambda cfg, api=None: revisions)
    monkeypatch.setattr(
        pp, "load_tokenizer_reference", lambda cfg, revs: helpers._TinyTokenizer()
    )
    monkeypatch.setattr(
        pp,
        "load_dataset_splits",
        lambda cfg, revs, dataset_loader=None: (
            {"train": [], "validation": []},
            {
                "mode": "injected",
                "test_split_loaded": False,
                "splits_loaded": ["train", "validation"],
            },
        ),
    )
    monkeypatch.setattr(
        fm,
        "prepare_train_calibration_windows",
        lambda _rows, _tok, _cfg: {
            "train_windows": train_windows,
            "train_pool_counts": {},
            "train_selection": {},
            "pad_token_id": 0,
            "pad_token_source": "pad_token_id",
        },
    )
    monkeypatch.setattr(
        fm,
        "select_validation_articles",
        lambda _rows, _tok, **_kw: {
            "articles": validation_articles,
            "metadata": {
                "remaining_article_count": 9,
                "zero_overlap": True,
                "remaining_article_ids": [a.article_id for a in validation_articles],
            },
        },
    )
    monkeypatch.setattr(h4, "load_h4_causal_lm", fake_load_model)

    def failing_profiler_factory(_activities):
        raise RuntimeError("injected_launch_check_failure")

    run_dir = tmp_path / "run_full_request"
    result = cr.run_real_pythia_full_request(
        config,
        run_root=tmp_path,
        device="cpu",
        run_dir=run_dir,
        reference_evidence=None,
        graph_backend=_FakeRequestGraphBackend(),
        native_cache_factory=lambda m: m._new_native_cache(),
        profiler_factory=failing_profiler_factory,
    )
    assert result["status"] == "completed"
    assert load_index["value"] == 3
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["correctness_preflight"]["status"] == "passed"
    assert metadata["counts"]["scored_rows"] == 120  # 6 cells * 2 prompts * 10 blocks
    assert metadata["counts"]["warmup_rows"] == 12
    assert metadata["storage_audit"]["aa1024"]["measured_bytes_match_expected"] is True
    assert metadata["storage_audit"]["aa1536_layers0_7"]["measured_bytes_match_expected"] is True
    assert metadata["storage_audit"]["aa1536_layers0_7"]["replaced_layers"] == [0]
    assert metadata["graph_capture"]["scored_graph_count"] == 3
    assert metadata["launch_check_status"] in ("failed_or_partial", "completed")
    assert metadata["clean_results_saved_before_optional_diagnostics"] is True
    preflight = json.loads((run_dir / "correctness_preflight.json").read_text(encoding="utf-8"))
    assert preflight["status"] == "passed"
    paths = {r["path"] for r in preflight["rows"]}
    assert "eager_vs_native" in paths
    assert "scored_replay_graph_vs_native" in paths
    assert "diagnostic_probe_replay_vs_native_and_main_graph" in paths
    assert "A_B_A_stale_state_and_distinguishable_prompts" in paths
    assert "repeated_replay_no_restage_no_accumulation" in paths
    assert "genuine_generated_token_feedback_all_prompts" in paths
    for row in preflight["rows"]:
        assert row["passed"] is True
    # Models restored, no hooks, no forbidden binary types.
    assert all(not fm.is_factored_linear(m) for m in aa1024_model.modules())
    assert all(not fm.is_factored_linear(m) for m in aa1536_model.modules())
    for path in run_dir.rglob("*"):
        if path.is_file():
            assert path.suffix not in (".pt", ".pth", ".npy", ".bin", ".safetensors")
    # Local analysis verifies clean evidence even though injected launch check failed.
    analysis = cr.analyze_full_request_run(run_dir, resamples=40, seed=7)
    assert analysis["verified"] is True
    assert analysis["rows_verified"] == 120
    assert analysis["warmup_rows"] == 12
    assert analysis["lightweight_launch_check_valid"] is False
    assert analysis["analysis"]["observations_per_cell"] == 20
    for name in (
        "analysis.json",
        "verification.json",
        "clean_summary.csv",
        "raw_scored_requests.csv",
        "raw_warmup_requests.csv",
        "lightweight_launch_check.json",
    ):
        assert (run_dir / name).is_file(), name
    for row in csv.DictReader((run_dir / "raw_scored_requests.csv").open(newline="")):
        assert int(row["prompt_tokens"]) == 128
        assert int(row["generated_tokens"]) == 64
        assert int(row["decode_steps"]) == 63
        assert int(row["final_cache_length"]) == 191
        assert float(row["wall_request_seconds"]) > 0.0
        assert float(row["first_token_availability_seconds"]) > 0.0
        assert float(row["post_prefill_staging_seconds"]) > 0.0
        assert float(row["decode_total_seconds"]) > 0.0


def test_modal_entry_bounds_partial_archive_and_retrieval(tmp_path: Path) -> None:
    modal = pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("modal_cuda_graph_request_test", MODAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.PILOT_GPU == "A10"
    assert module.PILOT_TIMEOUT_SECONDS == 900
    assert module.PILOT_MAX_CONTAINERS == 1
    assert module.PILOT_RETRIES == 0
    assert module.PILOT_CPU_CORES == 2.0
    assert module.PILOT_MEMORY_MIB == 16384
    assert module.EXPECTED_EXCLUSIONS == 8
    assert isinstance(module.run_a10_pythia_cuda_graph_request, modal.Function)
    assert module.run_a10_pythia_cuda_graph_request._spec_.gpus == "A10"
    source = MODAL_SCRIPT.read_text(encoding="utf-8")
    for token in (
        "timeout=PILOT_TIMEOUT_SECONDS",
        "max_containers=PILOT_MAX_CONTAINERS",
        "retries=PILOT_RETRIES",
        "gpu=PILOT_GPU",
        "cpu=PILOT_CPU_CORES",
        "memory=PILOT_MEMORY_MIB",
        "load_validation_exclusions_from_m23_metadata",
        "reference_evidence",
        "analyze_full_request_run",
        "run_real_pythia_full_request",
    ):
        assert token in source
    assert "modal.Secret" not in source and "modal.Volume" not in source
    assert 'str(REPO_ROOT / "src")' in source
    assert 'str(REPO_ROOT / "artifacts")' not in source
    partial_remote = tmp_path / "remote_partial"
    partial_remote.mkdir()
    (partial_remote / "raw_scored_requests.csv").write_text(
        "cell_id,block_index\ndense_eager,0\n", encoding="utf-8"
    )
    (partial_remote / "failure_diagnostics.json").write_text(
        json.dumps({"error": "injected capture failure"}), encoding="utf-8"
    )
    (partial_remote / "modal_run.log").write_text("partial log\n", encoding="utf-8")
    archive = module._archive_run_dir(partial_remote)
    raw = base64.b64decode(archive["archive_b64"])
    assert hashlib.sha256(raw).hexdigest() == archive["archive_sha256"]
    result = {
        "status": "pilot_failed",
        "run_id": "synthetic_remote_run",
        "run_dir": str(partial_remote),
        "function_duration_seconds": 1.0,
        "diagnostics": {"error": "injected capture failure"},
        "archive": archive,
    }
    retrieved = module._retrieve_remote_result(
        result,
        local_run_root=tmp_path / "local_runs",
        excluded_validation_article_ids=[f"e{i}" for i in range(8)],
        client_elapsed_seconds=1.1,
        write_analysis=False,
    )
    local_dir = Path(retrieved["local_dir"])
    assert retrieved["status"] == "pilot_failed"
    assert retrieved["archive_retrieved"] is True
    assert (local_dir / "raw_scored_requests.csv").is_file()
    assert (local_dir / "failure_diagnostics.json").is_file()
    assert (local_dir / "retrieval.json").is_file()
    assert (local_dir / "summary.json").is_file()
    assert (local_dir / "modal_run.log").is_file()
    bad_buffer = io.BytesIO()
    with tarfile.open(fileobj=bad_buffer, mode="w:gz") as bad:
        info = tarfile.TarInfo("../escape.txt")
        data = b"bad"
        info.size = len(data)
        bad.addfile(info, io.BytesIO(data))
    with pytest.raises(RuntimeError, match="unsafe archive member"):
        module._extract_archive_bytes(bad_buffer.getvalue(), tmp_path / "unsafe")
    bounds = cr.build_full_request_dry_run_plan()["proposed_remote_bounds"]
    expected_cost = (900 / 3600) * (0.99 + 2 * 0.0473 + 16 * 0.008)
    assert bounds["worst_case_full_timeout_direct_estimate_usd"] == pytest.approx(
        expected_cost, abs=1e-5
    )
    assert expected_cost < 0.50
