"""Offline focused tests for the M3A.3b CUDA Graph workload map."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import json
import math
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from efficient_deep_learning import pythia_cached_decoding as cd
from efficient_deep_learning import pythia_cuda_graph_workload_map as wm
from efficient_deep_learning import pythia_full_model as fm
from efficient_deep_learning import pythia_h4_timing as h4
from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pythia_cuda_graph_workload_map.py"


def _load_h4_test_helpers():
    path = REPO_ROOT / "tests" / "test_pythia_h4_timing.py"
    spec = importlib.util.spec_from_file_location("m3a3b_h4_test_helpers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_workload_config(**overrides):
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
        ranks=(2,),
        expected_validation_articles=18,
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
        prompt_article_count=18,
        prompt_start_offset=0,
        matched_prompt_count=2,
        target_blocks=1,
        warmup_iterations_per_cell_prompt=1,
        capture_warmup_iterations=1,
        near_tie_logit_margin=0.25,
        correctness_rel_frobenius_tol=2e-2,
        correctness_max_abs_tol=0.75,
        distinguish_relative_threshold=1e-6,
        max_total_seconds=900,
        safety_margin_seconds=90,
    )
    defaults.update(overrides)
    return wm.WorkloadMapConfig(base=fm.full_model_config(**base_defaults), **defaults)


def _synthetic_workload_rows(
    *,
    workload_id: str,
    config: wm.WorkloadMapConfig,
    times: dict[str, float] | None = None,
    perturb: float = 0.002,
) -> list[dict[str, object]]:
    spec = wm.workload_spec_by_id(workload_id)
    batch = int(spec["batch_size"])
    prompt = int(spec["prompt_length"])
    generated = int(spec["generated_tokens"])
    if times is None:
        times = {
            "dense_eager": 0.80 if prompt == 1024 else (0.70 if batch == 1 else 0.65),
            "dense_replay": 0.40 if prompt == 1024 else 0.34,
            "aa1024_eager": 0.90 if prompt == 1024 else 0.75,
            "aa1024_replay": 0.35 if prompt == 1024 else 0.31,
        }
        if generated == 4:
            times = {k: v * 0.08 for k, v in times.items()}
    rows: list[dict[str, object]] = []
    for block in range(int(config.target_blocks)):
        for pid in range(int(config.matched_prompt_count)):
            for cell_index, cid in enumerate(wm.CELL_IDS):
                rep, mode = cid.rsplit("_", 1)
                wall = float(times[cid]) * (1.0 + perturb * block + 0.0005 * pid)
                first = wall * 0.05
                staging = wall * 0.01
                decode = wall - first - staging
                event = wall * 0.998
                rows.append(
                    {
                        "workload_id": workload_id,
                        "batch_size": batch,
                        "cell_id": cid,
                        "representation": rep,
                        "condition_id": f"cond_{rep}",
                        "mode": mode,
                        "method": "dense" if rep == "dense" else "activation_aware_svd",
                        "rank": None if rep == "dense" else 1024,
                        "alpha": None if rep == "dense" else 0.001,
                        "replaced_layers": "",
                        "block_index": block,
                        "prompt_id": pid,
                        "prompt_ids": str(pid),
                        "prompt_article_ids": f"a{pid}",
                        "prompt_kind": spec["prompt_domain"],
                        "cell_order_in_prompt": cell_index,
                        "request_order_in_block": 0,
                        "prompt_tokens": prompt,
                        "generated_tokens": generated,
                        "decode_steps": generated - 1,
                        "sequences_per_request": batch,
                        "output_tokens_total": batch * generated,
                        "wall_request_seconds": wall,
                        "request_event_seconds": event,
                        "first_token_availability_seconds": first,
                        "post_prefill_staging_seconds": staging,
                        "decode_total_seconds": decode,
                        "event_phase_residual_seconds": event - (first + staging + decode),
                        "output_tokens_per_second_wall": float(batch * generated) / wall,
                        "output_tokens_per_second_event": float(batch * generated) / event,
                        "final_cache_length": prompt + generated - 1,
                        "first_token_fraction_of_wall": first / wall,
                        "decode_fraction_of_wall": decode / wall,
                        "replay_used_real_cuda_graph": mode == "replay",
                        "event_clock": "test",
                        "timing_domain": "test",
                    }
                )
    return rows


def test_dry_run_plan_pure_prediction_bounds_and_probe_schedules() -> None:
    code = (
        "import sys; from efficient_deep_learning import pythia_cuda_graph_workload_map as wm; "
        "plan=wm.build_workload_map_dry_run_plan(); "
        "assert plan['workload_count']==5; "
        "assert [w['workload_id'] for w in plan['workloads']]==list(wm.WORKLOAD_IDS); "
        "assert plan['process_priority_order']==['A','B','C','E','D']; "
        "assert plan['expected_total_scored_rows']==500; "
        "assert plan['expected_total_warmup_rows']==200; "
        "assert plan['estimated_work']['expected_capture_count']==20; "
        "assert plan['workloads'][1]['probe_labels']==['prefill_first_token','early_decode_step0','middle_decode_step1','final_decode_step2']; "
        "assert plan['workloads'][0]['probe_steps']=={'0':1,'31':2,'32':3,'62':4}; "
        "assert 'eager loss' in plan['prediction']['predictions']['A_recurrence']; "
        "assert 'exploratory' in plan['prediction']['predictions']['exploratory_interactions']; "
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
    plan = wm.build_workload_map_dry_run_plan()
    assert plan["cells_common_specs"][0]["static_bf16_savings_mib"] == 0.0
    assert plan["cells_common_specs"][2]["static_bf16_savings_mib"] == pytest.approx(192.0)
    assert plan["representations"]["aa1024"]["rank"] == 1024
    assert plan["representations"]["aa1024"]["replaced_layers"] == list(range(16))
    assert plan["workspace"]["aa1024_factor_mib"] == pytest.approx(320.0)
    assert plan["estimated_work"]["estimated_runtime_seconds_range"] == [360.0, 650.0]
    assert plan["estimated_work"]["estimated_expected_direct_cost_usd_range"][1] < 0.50
    assert plan["workspace"]["per_workload_graph_storage_estimates"]["E"][
        "graph_initial_kv_bytes_per_graph_estimate"
    ] == pytest.approx(134_217_728)
    assert plan["workspace"]["per_workload_graph_storage_estimates"]["C"][
        "graph_initial_kv_bytes_per_graph_estimate"
    ] == pytest.approx(134_217_728)
    assert wm.probe_schedule(4)["steps"] == {0: 1, 1: 2, 2: 3}
    assert wm.probe_schedule(4)["labels"] == (
        "prefill_first_token",
        "early_decode_step0",
        "middle_decode_step1",
        "final_decode_step2",
    )
    assert wm.probe_schedule(64)["steps"] == {0: 1, 31: 2, 32: 3, 62: 4}
    # Context capacity helper.
    spec = wm.workload_spec_by_id("D")
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=2048))
    assert wm.check_model_context_capacity(model, spec)["supported"] is True
    model_too_small = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512))
    assert wm.check_model_context_capacity(model_too_small, spec)["supported"] is False
    assert wm.check_model_context_capacity(SimpleNamespace(config=SimpleNamespace()), spec)[
        "supported"
    ] is True


def test_prompt_selection_long_alignment_fallback_and_batch8_sets() -> None:
    config = _tiny_workload_config()
    articles = []
    for i in range(18):
        length = 200 if i < 2 else 1100
        tokens = tuple(1 + ((i * 3 + j) % 10) for j in range(length))
        articles.append(fm.ValidationArticle(i, f"v{i}", tokens))
    selection = wm.select_workload_prompts(config, articles)
    short_meta = selection["short_metadata"]
    long_meta = selection["long_metadata"]
    assert len(short_meta["prompts"]) == 18
    assert short_meta["request_sets"][0]["batch8_prompt_ids"] == [2, 3, 4, 5, 6, 7, 8, 9]
    assert short_meta["request_sets"][1]["batch8_prompt_ids"] == [10, 11, 12, 13, 14, 15, 16, 17]
    overlap = long_meta["overlap_summary"]
    assert overlap["requested_short_prompt_count"] == 2
    assert overlap["same_article_same_start_count"] == 0
    assert overlap["fallback_distinct_article_count"] == 2
    assert overlap["all_long_prompts_distinct"] is True
    assert long_meta["prompts"][0]["alignment_status"] == "fallback_distinct_article"
    assert long_meta["prompts"][0]["article_id"] == "v2"
    assert long_meta["prompts"][1]["article_id"] == "v3"
    assert "token_ids" not in json.dumps(selection["prompts_metadata"]).lower()
    # If the short articles are long enough, alignment uses the same article/start.
    long_articles = [
        fm.ValidationArticle(
            i,
            f"w{i}",
            tuple(1 + ((i * 3 + j) % 10) for j in range(1100)),
        )
        for i in range(18)
    ]
    aligned = wm.select_workload_prompts(config, long_articles)
    assert aligned["long_metadata"]["overlap_summary"]["same_article_same_start_count"] == 2
    assert aligned["long_metadata"]["overlap_summary"]["fallback_distinct_article_count"] == 0
    assert aligned["long_metadata"]["prompts"][0]["article_id"] == "w0"
    for wid in wm.WORKLOAD_IDS:
        sets = wm.build_workload_prompt_sets(
            workload_id=wid,
            config=config,
            short_tokens=selection["short_prompts_tokens"],
            long_tokens=selection["long_prompts_tokens"],
            short_metadata=short_meta,
            long_metadata=long_meta,
        )
        spec = wm.workload_spec_by_id(wid)
        assert len(sets) == config.matched_prompt_count
        for pset in sets:
            assert len(pset["tokens"]) == int(spec["batch_size"])
            assert all(len(row) == int(spec["prompt_length"]) for row in pset["tokens"])
    assert wm.build_workload_prompt_sets(
        workload_id="E",
        config=config,
        short_tokens=selection["short_prompts_tokens"],
        long_tokens=selection["long_prompts_tokens"],
        short_metadata=short_meta,
        long_metadata=long_meta,
    )[0]["prompt_ids"] == [2, 3, 4, 5, 6, 7, 8, 9]
    # Reference-evidence path exercises prompt_start_offset/base config fields.
    ref_evidence = {
        "available": True,
        "prompt_rows": short_meta["prompts"],
        "history_sha256_main": {},
        "history_max_length": 191,
    }
    checked = wm.select_workload_prompts(
        config, articles, reference_evidence=ref_evidence
    )
    assert checked["prompt_reference_check"]["passed"] is True
    assert checked["prompt_reference_check"]["prompt_rows_actual"] == 18


def test_workload_analysis_arithmetic_bootstrap_contrasts_costs_and_rejection() -> None:
    config = wm.default_workload_map_config(device="cpu")
    rows_by = {
        wid: _synthetic_workload_rows(workload_id=wid, config=config)
        for wid in wm.WORKLOAD_IDS
    }
    result = wm.analyze_workload_map_rows(
        rows_by, config=config, resamples=120, seed=11
    )
    assert result["complete_configured_set"] is True
    assert result["available_workloads"] == list(wm.WORKLOAD_IDS)
    assert set(result["contrasts"]) == {
        "A_vs_B",
        "B_vs_C",
        "A_vs_D",
        "C_vs_D",
        "A_vs_E",
    }
    a = result["workloads"]["A"]
    wall = a["metrics"]["wall_request_seconds"]
    assert wall["primary"] is True
    assert a["rows_verified"] == 100
    assert a["observations_per_cell"] == 25
    derived = wall["derived"]
    assert derived["aa1024_eager_dense_ratio"]["point_ratio_of_sums"] == pytest.approx(
        0.75 / 0.70, rel=1e-3
    )
    assert derived["aa1024_replay_dense_ratio"]["point_ratio_of_sums"] == pytest.approx(
        0.31 / 0.34, rel=1e-3
    )
    expected_R = (0.31 / 0.34) / (0.75 / 0.70)
    assert derived["R_aa1024_full"]["point_ratio_of_sums"] == pytest.approx(
        expected_R, rel=1e-3
    )
    assert derived["aa1024_eager_dense_pct_latency_change"]["point_ratio_of_sums"] == pytest.approx(
        100.0 * (0.75 / 0.70 - 1.0), rel=1e-3
    )
    assert (
        derived["R_aa1024_full"]["ci95_low"] - 1e-12
        <= derived["R_aa1024_full"]["point_ratio_of_sums"]
        <= derived["R_aa1024_full"]["ci95_high"] + 1e-12
    )
    assert derived["dense_eager_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(
        0.70 / 0.34, rel=1e-3
    )
    assert len(wall["block_estimates"]) == 5
    assert wall["spread_above_5pct"]["R_aa1024_full"] is False
    assert wall["absolute"]["dense_eager"]["median_output_tokens_per_second_wall"] == pytest.approx(
        64.0 / (0.70 * (1.0 + 0.002 * 2 + 0.0005 * 2)), rel=0.02
    )
    assert wall["absolute"]["dense_eager"]["first_token_fraction_of_wall_mean"] == pytest.approx(
        0.05, rel=1e-9
    )
    decode = a["metrics"]["decode_total_seconds"]
    assert "R_aa1024_decode" in decode["derived"]
    assert decode["derived"]["R_aa1024_decode"]["point_ratio_of_sums"] == pytest.approx(
        expected_R, rel=1e-3
    )
    assert decode["absolute"]["aa1024_replay"]["per_decode_step_mean_seconds"] == pytest.approx(
        0.31 * 0.94 / 63.0, rel=0.02
    )
    # Additive breakdown reconciles phases and wall/event boundaries.
    eager_add = a["additive_breakdown"]["eager"]
    assert eager_add["phases"]["wall_request_seconds"]["aa_minus_dense_ms"] > 0.0
    assert eager_add["reconciliation_boundary"]["event_minus_phase_sum_ms"] == pytest.approx(
        0.0, abs=1e-6
    )
    assert abs(
        eager_add["reconciliation_boundary"]["wall_minus_phase_sum_ms"]
    ) < 1.0
    # Batch-8 aggregate output tokens/s uses B*G=512.
    e_wall = result["workloads"]["E"]["metrics"]["wall_request_seconds"]["absolute"]
    assert e_wall["dense_eager"]["mean_output_tokens_per_second_wall"] == pytest.approx(
        512.0 / (0.65 * (1.0 + 0.002 * 2 + 0.0005 * 2)), rel=0.02
    )
    # Prediction checks.
    checks = result["prediction_checks"]
    assert checks["A_recurrence_prediction_supported"] is True
    assert checks["A_vs_B_absolute_replay_advantage_reduced"] is True
    assert checks["C_vs_A_dense_eager_replay_speedup_smaller"] is True
    assert checks["A_replay_advantage_ms"] > 0.0
    assert checks["absolute_replay_advantage_reduction_ms"] > 0.0
    # Normalized cost formula.
    cost_a = result["normalized_warm_compute_costs"]["A"]
    wall_sum_a = sum(r["wall_request_seconds"] for r in rows_by["A"])
    expected_cost = wall_sum_a / 3600.0 * wm.COMBINED_USD_PER_HOUR
    assert cost_a["warm_compute_cost_usd_excluding_setup"] == pytest.approx(expected_cost)
    assert cost_a["warm_scored_output_tokens_total"] == 100 * 64
    assert cost_a["usd_per_million_output_tokens"] == pytest.approx(
        expected_cost / (6400 / 1e6)
    )
    cost_e = result["normalized_warm_compute_costs"]["E"]
    assert cost_e["warm_scored_output_tokens_total"] == 100 * 8 * 64
    # Cross-workload contrast arithmetic and A/E output token ratio.
    a_vs_b = result["contrasts"]["A_vs_B"]
    effect = a_vs_b["effect_ratios_w2_over_w1"]["aa1024_replay_dense_ratio_w2_over_w1"]
    assert effect["point_ratio"] == pytest.approx(1.0, rel=1e-9)
    cell_change = a_vs_b["cell_wall_contrasts"]["dense_eager"]
    assert cell_change["mean_wall_change_ms"] < 0.0  # B is much shorter than A
    assert (
        cell_change["mean_wall_change_ci95_low_ms"]
        <= cell_change["mean_wall_change_ms"]
        <= cell_change["mean_wall_change_ci95_high_ms"]
    )
    # Partial set gives only available workload and available contrast.
    partial = wm.analyze_workload_map_rows(
        {"A": rows_by["A"], "B": rows_by["B"]},
        config=config,
        resamples=50,
        seed=3,
    )
    assert partial["available_workloads"] == ["A", "B"]
    assert partial["missing_configured_workloads"] == ["C", "D", "E"]
    assert set(partial["contrasts"]) == {"A_vs_B"}
    assert partial["prediction_checks"]["C_vs_A_dense_eager_replay_speedup_smaller"] is None
    # Invalid coverage / duplicate / negative / false graph replay rejected.
    missing = [r for r in rows_by["A"] if not (r["cell_id"] == "dense_eager" and r["block_index"] == 0 and r["prompt_id"] == 0)]
    with pytest.raises(wm.PythiaWorkloadMapError):
        wm.analyze_workload_rows(
            missing,
            config=config,
            workload_spec=wm.workload_spec_by_id("A"),
            resamples=20,
        )
    duplicate = list(rows_by["B"]) + [dict(rows_by["B"][0])]
    with pytest.raises(wm.PythiaWorkloadMapError):
        wm.analyze_workload_rows(
            duplicate,
            config=config,
            workload_spec=wm.workload_spec_by_id("B"),
            resamples=20,
        )
    bad = [dict(r) for r in rows_by["C"]]
    bad[0]["wall_request_seconds"] = -1.0
    with pytest.raises(wm.PythiaWorkloadMapError):
        wm.analyze_workload_rows(
            bad,
            config=config,
            workload_spec=wm.workload_spec_by_id("C"),
            resamples=20,
        )
    bad_replay = [dict(r) for r in rows_by["A"]]
    for row in bad_replay:
        if row["mode"] == "replay":
            row["replay_used_real_cuda_graph"] = False
    with pytest.raises(wm.PythiaWorkloadMapError, match="replay row"):
        wm.analyze_workload_rows(
            bad_replay,
            config=config,
            workload_spec=wm.workload_spec_by_id("A"),
            resamples=20,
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


class _FakeWorkloadGraphBackend:
    """CPU fixture substitute exercising orchestration for arbitrary B/P/G."""

    is_real_cuda_graph = True

    def __init__(self):
        self.captures: list[dict[str, int]] = []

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
        torch = pp._torch()
        batch = int(token_buffer.shape[0])
        generated = int(tokens_out.shape[0])
        total_len = int(mask_full.shape[1])
        prompt_length = total_len - generated + 1
        probe_count = int(probes_buffer.shape[0]) if probes_buffer is not None else 0
        self.captures.append(
            {
                "batch": batch,
                "prompt_length": prompt_length,
                "generated": generated,
                "probe_count": probe_count,
            }
        )
        initial_cache, scratch_first = build_scratch_state_fn()
        first = scratch_first.reshape(-1)
        token_buffer.copy_(first.view(batch, 1))
        tokens_out[0].copy_(first)
        initial_kv = cd.cache_layer_tensors(initial_cache)
        initial_lengths = cd.get_cache_lengths_per_layer(initial_cache)
        past_final = segment_fn(
            initial_cache, token_buffer, mask_full, tokens_out, probes_buffer
        )
        final_kv = cd.cache_layer_tensors(past_final)
        final_lengths = cd.get_cache_lengths_per_layer(past_final)
        handle = {
            "backend": "fake_workload_graph_fixture",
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


def test_full_tiny_workload_map_orchestration_shape_changes_and_partial_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    config = _tiny_workload_config()
    dense_model = helpers._make_tiny_cached_lm(
        k=4, n=6, layers=2, vocab=11, seed=123, dtype=torch.bfloat16
    )
    aa1024_model = helpers._make_tiny_cached_lm(
        k=4, n=6, layers=2, vocab=11, seed=123, dtype=torch.bfloat16
    )
    dense_model.config.max_position_embeddings = 2048
    aa1024_model.config.max_position_embeddings = 2048
    validation_articles = []
    for i in range(18):
        length = 200 if i < 2 else 1100
        validation_articles.append(
            fm.ValidationArticle(
                article_index=i,
                article_id=f"v{i}",
                tokens=tuple(1 + ((i * 3 + j) % 10) for j in range(length)),
            )
        )
    revisions = {
        "model": {"resolved_revision": "synthetic-model-sha"},
        "tokenizer": {"resolved_revision": "synthetic-model-sha"},
        "dataset": {"resolved_revision": "synthetic-dataset-sha"},
    }
    train_windows = [
        pp.TokenWindow(0, 0, 4, (1, 2, 3, 4), "t0"),
        pp.TokenWindow(1, 0, 4, (5, 6, 7, 8), "t1"),
    ]
    models_to_load = [dense_model, aa1024_model]
    load_index = {"value": 0}

    def fake_load_model(_config, _revisions, *, device, model_loader=None):
        model = models_to_load[load_index["value"]]
        load_index["value"] += 1
        infos = pl.locate_layer_modules(model, fm.projection_config_for_data(_config.base))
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
                "remaining_article_count": len(validation_articles),
                "zero_overlap": True,
                "remaining_article_ids": [a.article_id for a in validation_articles],
            },
        },
    )
    monkeypatch.setattr(h4, "load_h4_causal_lm", fake_load_model)

    def failing_profiler_factory(_activities):
        raise RuntimeError("injected_launch_check_failure")

    backend = _FakeWorkloadGraphBackend()
    run_dir = tmp_path / "run_workload_map"
    result = wm.run_real_pythia_workload_map(
        config,
        run_root=tmp_path,
        device="cpu",
        run_dir=run_dir,
        reference_evidence=None,
        graph_backend=backend,
        native_cache_factory=lambda m: m._new_native_cache(),
        profiler_factory=failing_profiler_factory,
    )
    assert result["status"] == "completed"
    assert load_index["value"] == 2
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert metadata["completed_workloads"] == list(wm.WORKLOAD_IDS)
    assert metadata["missing_workloads"] == []
    assert metadata["counts"]["workloads_completed"] == 5
    assert metadata["counts"]["scored_rows_completed"] == 40  # 5 * 4 cells * 2 prompts * 1 block
    assert metadata["counts"]["warmup_rows_completed"] == 40
    assert metadata["counts"]["factor_checks"] == 6  # 2 layers * 3 checks at one rank
    assert metadata["storage_audit"]["aa1024"]["measured_bytes_match_expected"] is True
    assert metadata["checks_summary"]["common_validation_checks_passed"] == metadata["checks_summary"]["common_validation_checks_total"]
    # Captures: 4 per workload (probe+main per rep), shapes change between workloads, priority order A,B,C,E,D.
    assert len(backend.captures) == 20
    assert sum(1 for c in backend.captures if c["probe_count"] > 0) == 10
    assert sum(1 for c in backend.captures if c["probe_count"] == 0) == 10
    shaped = {
        (c["batch"], c["prompt_length"], c["generated"], c["probe_count"])
        for c in backend.captures
    }
    assert shaped == {
        (1, 128, 64, 5),
        (1, 128, 64, 0),
        (1, 128, 4, 4),
        (1, 128, 4, 0),
        (1, 1024, 4, 4),
        (1, 1024, 4, 0),
        (8, 128, 64, 5),
        (8, 128, 64, 0),
        (1, 1024, 64, 5),
        (1, 1024, 64, 0),
    }
    # First four captures belong to workload A; next four to B; then C; E; D.
    assert [c["generated"] for c in backend.captures[0:4]] == [64, 64, 64, 64]
    assert [c["generated"] for c in backend.captures[4:8]] == [4, 4, 4, 4]
    assert [c["prompt_length"] for c in backend.captures[4:8]] == [128] * 4
    assert [c["prompt_length"] for c in backend.captures[8:12]] == [1024] * 4
    assert [c["batch"] for c in backend.captures[12:16]] == [8] * 4
    assert [c["prompt_length"] for c in backend.captures[16:20]] == [1024] * 4
    prompts_meta = json.loads((run_dir / "prompts.json").read_text(encoding="utf-8"))
    assert prompts_meta["long"]["overlap_summary"]["fallback_distinct_article_count"] == 2
    per_workload_expectations = {
        "A": (1, 128, 64, 191, 5),
        "B": (1, 128, 4, 131, 4),
        "C": (1, 1024, 4, 1027, 4),
        "D": (1, 1024, 64, 1087, 5),
        "E": (8, 128, 64, 191, 5),
    }
    for wid, (batch, prompt, generated, final_len, probe_count) in per_workload_expectations.items():
        wdir = run_dir / "workloads" / wid
        wmeta = json.loads((wdir / "metadata.json").read_text(encoding="utf-8"))
        assert wmeta["status"] == "completed"
        assert wmeta["resources_released_before_next_workload"] is True
        assert wmeta["correctness_preflight"]["status"] == "passed"
        assert wmeta["correctness_preflight"]["row_count"] == 22
        assert wmeta["graph_capture"]["scored_graph_count"] == 2
        assert set(wmeta["graph_capture"]["main_scored_graphs"]) == {"dense", "aa1024"}
        assert wmeta["launch_check_status"] == "failed_or_partial"
        assert len(wmeta["workload_spec"]["prompt_sets"]) == config.matched_prompt_count
        preflight = json.loads((wdir / "correctness_preflight.json").read_text(encoding="utf-8"))
        assert preflight["status"] == "passed"
        assert preflight["policy"]["final_cache_length"] == final_len
        assert len(preflight["policy"]["probe_labels"]) == probe_count
        assert preflight["policy"]["workload_spec"]["batch_size"] == batch
        for row in preflight["rows"]:
            assert row["passed"] is True
        for row in csv.DictReader((wdir / "raw_scored_requests.csv").open(newline="")):
            assert int(row["batch_size"]) == batch
            assert int(row["prompt_tokens"]) == prompt
            assert int(row["generated_tokens"]) == generated
            assert int(row["decode_steps"]) == generated - 1
            assert int(row["sequences_per_request"]) == batch
            assert int(row["output_tokens_total"]) == batch * generated
            assert int(row["final_cache_length"]) == final_len
            assert float(row["wall_request_seconds"]) > 0.0
            assert float(row["first_token_availability_seconds"]) > 0.0
            assert float(row["post_prefill_staging_seconds"]) > 0.0
            assert float(row["decode_total_seconds"]) > 0.0
        # Model restored/clean no forbidden raw tensor files.
        assert "token_ids" not in (wdir / "raw_scored_requests.csv").read_text()
    assert all(not fm.is_factored_linear(m) for m in aa1024_model.modules())
    assert all(not fm.is_factored_linear(m) for m in dense_model.modules())
    for path in run_dir.rglob("*"):
        if path.is_file():
            assert path.suffix not in (".pt", ".pth", ".npy", ".bin", ".safetensors")
    # Local recomputation/verification.
    analysis = wm.analyze_workload_map_run(run_dir, resamples=40, seed=7)
    assert analysis["verified"] is True
    assert analysis["rows_verified"] == 40
    assert analysis["warmup_rows"] == 40
    assert analysis["available_workloads"] == list(wm.WORKLOAD_IDS)
    assert analysis["missing_workloads"] == []
    assert analysis["lightweight_launch_check_valid"] is False
    assert set(analysis["analysis"]["contrasts"]) == {
        "A_vs_B",
        "B_vs_C",
        "A_vs_D",
        "C_vs_D",
        "A_vs_E",
    }
    assert analysis["job_resource_and_cost_estimate"]["available"] is True
    for name in (
        "analysis.json",
        "verification.json",
        "workload_map_summary.csv",
    ):
        assert (run_dir / name).is_file(), name
    for wid in wm.WORKLOAD_IDS:
        assert (run_dir / "workloads" / wid / "analysis.json").exists() is False
        for rep in wm.REPRESENTATIONS:
            amort = analysis["capture_amortization"][wid][rep]
            assert "requests_to_amortize_rounded_up" in amort
            if amort["positive_savings"]:
                assert amort["requests_to_amortize_rounded_up"] is not None
            else:
                assert amort["requests_to_amortize_rounded_up"] is None
    # Partial retrieval: copy completed evidence, keep only A/B workloads and mark partial.
    modal = pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("modal_workload_map_test", MODAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    modal_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modal_module
    spec.loader.exec_module(modal_module)
    partial_remote = tmp_path / "partial_remote"
    shutil.copytree(run_dir, partial_remote)
    for wid in ("C", "D", "E"):
        shutil.rmtree(partial_remote / "workloads" / wid)
    partial_meta = json.loads((partial_remote / "metadata.json").read_text(encoding="utf-8"))
    partial_meta["status"] = "completed_partial"
    partial_meta["completed_workloads"] = ["A", "B"]
    partial_meta["missing_workloads"] = ["C", "D", "E"]
    partial_meta["workloads"] = {
        wid: partial_meta["workloads"][wid] for wid in ("A", "B")
    }
    (partial_remote / "metadata.json").write_text(
        json.dumps(partial_meta, indent=2), encoding="utf-8"
    )
    archive = modal_module._archive_run_dir(partial_remote)
    retrieved = modal_module._retrieve_remote_result(
        {
            "status": "completed_partial",
            "run_id": "synthetic_partial",
            "run_dir": str(partial_remote),
            "function_duration_seconds": 12.0,
            "archive": archive,
        },
        local_run_root=tmp_path / "retrieved",
        excluded_validation_article_ids=[],
        client_elapsed_seconds=12.5,
        write_analysis=True,
    )
    assert retrieved["status"] == "completed_partial"
    assert retrieved["archive_retrieved"] is True
    assert retrieved["analysis"] is not None
    assert retrieved["analysis"]["available_workloads"] == ["A", "B"]
    assert retrieved["analysis"]["missing_workloads"] == ["C", "D", "E"]
    assert set(retrieved["analysis"]["analysis"]["contrasts"]) == {"A_vs_B"}


def test_modal_entry_bounds_partial_failure_archive_and_safe_extraction(
    tmp_path: Path,
) -> None:
    modal = pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("modal_workload_map_static", MODAL_SCRIPT)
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
    assert isinstance(module.run_a10_pythia_cuda_graph_workload_map, modal.Function)
    assert module.run_a10_pythia_cuda_graph_workload_map._spec_.gpus == "A10"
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
        "analyze_workload_map_run",
        "run_real_pythia_workload_map",
    ):
        assert token in source
    assert "modal.Secret" not in source and "modal.Volume" not in source
    assert 'str(REPO_ROOT / "src")' in source
    assert 'str(REPO_ROOT / "artifacts")' not in source
    partial_remote = tmp_path / "remote_partial"
    partial_remote.mkdir()
    (partial_remote / "workloads" / "A").mkdir(parents=True)
    (partial_remote / "workloads" / "A" / "raw_scored_requests.csv").write_text(
        "workload_id,cell_id,block_index\nA,dense_eager,0\n", encoding="utf-8"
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
    assert (local_dir / "workloads" / "A" / "raw_scored_requests.csv").is_file()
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
    bounds = wm.build_workload_map_dry_run_plan()["proposed_remote_bounds"]
    expected_cost = (900 / 3600) * (0.99 + 2 * 0.0473 + 16 * 0.008)
    assert bounds["worst_case_full_timeout_direct_estimate_usd"] == pytest.approx(
        expected_cost, abs=1e-5
    )
    assert expected_cost < 0.50
