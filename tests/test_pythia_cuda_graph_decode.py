"""Offline focused tests for the M3A.2 CUDA Graph decode mechanism experiment."""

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
from efficient_deep_learning import pythia_cuda_graph_decode as cg
from efficient_deep_learning import pythia_decode_profiling as dp
from efficient_deep_learning import pythia_full_model as fm
from efficient_deep_learning import pythia_h4_timing as h4
from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp
from efficient_deep_learning import pythia_validation_sensitivity as sv

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pythia_cuda_graph_decode.py"


def _load_h4_test_helpers():
    path = REPO_ROOT / "tests" / "test_pythia_h4_timing.py"
    spec = importlib.util.spec_from_file_location("m3a2_h4_test_helpers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_graph_config(**overrides):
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
        prompt_start_offset=0,
        prompt_article_count=9,
        target_request_sets=1,
        fixed_slice_prefix_length=159,
        fixed_slice_tokens=8,
        history_count=5,
        target_blocks=10,
        warmup_iterations_per_cell_history=1,
        capture_warmup_iterations=1,
        near_tie_logit_margin=0.25,
        correctness_rel_frobenius_tol=2e-2,
        correctness_max_abs_tol=0.75,
        history_distinguish_relative_threshold=1e-6,
        max_total_seconds=900,
        safety_margin_seconds=90,
    )
    defaults.update(overrides)
    return cg.GraphDecodeConfig(
        base=fm.full_model_config(**base_defaults), **defaults
    )


def _synthetic_graph_rows(
    *,
    blocks=10,
    histories=5,
    times=None,
    perturb=0.002,
):
    cells = list(cg.CELL_IDS)
    times = times or {
        "dense_eager": 1.0,
        "dense_replay": 0.8,
        "aa1024_eager": 1.06,
        "aa1024_replay": 0.9,
    }
    rows = []
    for block in range(blocks):
        for history in range(histories):
            for cell_index, cell in enumerate(cells):
                base = float(times[cell])
                wall = base * (1.0 + perturb * block + 0.0005 * history)
                staging = 0.02 * (1.0 + 0.01 * block)
                event = wall * 0.995
                rows.append(
                    {
                        "cell_id": cell,
                        "condition_id": "dense" if cell.startswith("dense") else "activation_aware_svd_r1024",
                        "representation": "dense" if cell.startswith("dense") else "aa1024",
                        "mode": "eager" if cell.endswith("eager") else "replay",
                        "block_index": block,
                        "history_id": history,
                        "article_id": f"v{history}",
                        "history_sha256": "a" * 64,
                        "cell_order_in_history": cell_index,
                        "request_order_in_block": block * 20 + history * 4 + cell_index,
                        "prefix_cache_length": 159,
                        "slice_length": 8,
                        "final_cache_length": 167,
                        "mode_is_real_cuda_graph": True,
                        "staging_ops": "test",
                        "staging_wall_seconds": staging,
                        "staging_event_seconds": staging,
                        "wall_seconds": wall,
                        "event_seconds": event,
                        "per_step_wall_seconds": wall / 8.0,
                        "per_step_event_seconds": event / 8.0,
                        "timing_domain": "forced_8step_diagnostic_segment_not_end_to_end",
                    }
                )
    return rows


def test_dry_run_plan_pure_prediction_and_bounds() -> None:
    code = (
        "import sys; from efficient_deep_learning import pythia_cuda_graph_decode as cg; "
        "plan=cg.build_cuda_graph_dry_run_plan(); "
        "assert plan['cell_count']==4; "
        "assert [c['cell_id'] for c in plan['cells']]==list(cg.CELL_IDS); "
        "assert plan['measurement_protocol']['expected_scored_rows']==200; "
        "assert plan['measurement_protocol']['blocks']==10; "
        "assert plan['measurement_protocol']['history_count']==5; "
        "assert plan['measurement_protocol']['fixed_history_prefix_cache_length']==159; "
        "assert plan['measurement_protocol']['fixed_history_forced_tokens']==8; "
        "assert 'R < 1' in plan['prediction']['prediction']; "
        "assert plan['capture_protocol']['no_compilation'] is True; "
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
    plan = cg.build_cuda_graph_dry_run_plan()
    assert plan["workspace"]["activation_aware_factor_mib"] == pytest.approx(320.0)
    assert plan["proposed_remote_bounds"]["aggregate_budget_limit_usd"] == 0.50
    assert plan["proposed_remote_bounds"]["authorized_submissions"] == 3


def test_plan_coverage_and_warmup_balance() -> None:
    config = _tiny_graph_config()
    cells = cg.cell_specs(config)
    warmups = cg.balanced_warmup_plan(config, cells)
    counts = {}
    for entry in warmups:
        key = (entry["cell_id"], entry["history_id"])
        counts[key] = counts.get(key, 0) + 1
    assert len(warmups) == 4 * 5
    assert set(counts.values()) == {1}
    assert len(counts) == 4 * 5
    plan = cg.build_scoring_plan(config, cells, seed=2027)
    assert plan["expected_rows"] == 200
    assert len(plan["entries"]) == 200
    assert len(plan["blocks"]) == 10
    for block in plan["blocks"]:
        assert len(block["entries"]) == 20
        keys = {(e["cell_id"], e["history_id"]) for e in block["entries"]}
        assert len(keys) == 20
        assert sorted(e["request_order_in_block"] for e in block["entries"]) == list(range(20))
    assert cg.build_scoring_plan(config, cells, seed=2027) == plan


def test_analysis_arithmetic_ratios_R_and_joint_block_bootstrap() -> None:
    config = _tiny_graph_config()
    rows = _synthetic_graph_rows()
    analysis = cg.analyze_graph_segment_rows(
        rows, config=config, resamples=200, seed=11
    )
    block = analysis["by_metric"]["wall_seconds"]
    assert block["primary"] is True
    abs_stats = block["absolute"]
    assert abs_stats["dense_eager"]["observations"] == 50
    assert abs_stats["dense_eager"]["mean_per_step_seconds"] == pytest.approx(
        abs_stats["dense_eager"]["mean_seconds"] / 8.0
    )
    assert abs_stats["dense_eager"]["staging_mean_seconds"] > 0
    derived = block["bootstrap_joint"]["derived"]
    expected_R = (0.9 / 0.8) / (1.06 / 1.0)
    assert derived["R"]["point_ratio_of_sums"] == pytest.approx(expected_R, rel=1e-3)
    assert derived["aa_dense_eager_ratio"]["point_ratio_of_sums"] == pytest.approx(1.06, rel=1e-3)
    assert derived["aa_dense_replay_ratio"]["point_ratio_of_sums"] == pytest.approx(0.9 / 0.8, rel=1e-3)
    assert derived["dense_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(1.25, rel=1e-3)
    assert derived["aa_replay_speedup"]["point_ratio_of_sums"] == pytest.approx(1.06 / 0.9, rel=1e-3)
    assert derived["R"]["ci95_low"] <= derived["R"]["point_ratio_of_sums"] <= derived["R"]["ci95_high"]
    assert derived["eager_penalty_recurred_point"] is True
    assert derived["prediction_R_less_than_one_point"] is False
    assert len(block["block_estimates"]) == 10
    assert "R" in block["block_spread_pct_of_median"]
    assert block["spread_above_5pct"]["R"] is False
    assert block["bootstrap_joint"]["derived"]["R"]["bootstrap_unit"].startswith("matched whole blocks")
    # Event clock also analyzed.
    assert "event_seconds" in analysis["by_metric"]
    # A second synthetic set with R < 1 and AA faster under replay.
    rows2 = _synthetic_graph_rows(
        histories=5,
        times={
            "dense_eager": 1.0,
            "dense_replay": 0.8,
            "aa1024_eager": 1.06,
            "aa1024_replay": 0.82,
        },
    )
    analysis2 = cg.analyze_graph_segment_rows(rows2, config=config, resamples=80, seed=5)
    derived2 = analysis2["by_metric"]["wall_seconds"]["bootstrap_joint"]["derived"]
    assert derived2["R"]["point_ratio_of_sums"] < 1.0
    assert derived2["prediction_R_less_than_one_point"] is True
    assert derived2["aa_beats_dense_under_replay_point"] is False  # 0.82/0.8 = 1.025
    # Coverage, duplicate and timing errors rejected.
    missing = [r for r in rows if not (r["cell_id"] == "dense_eager" and r["block_index"] == 0 and r["history_id"] == 0)]
    with pytest.raises(cg.PythiaCudaGraphError):
        cg.analyze_graph_segment_rows(missing, config=config, resamples=20)
    duplicate = rows + [dict(rows[0])]
    with pytest.raises(cg.PythiaCudaGraphError):
        cg.analyze_graph_segment_rows(duplicate, config=config, resamples=20)
    bad = [dict(r) for r in rows]
    bad[0]["wall_seconds"] = 0.0
    with pytest.raises(cg.PythiaCudaGraphError):
        cg.analyze_graph_segment_rows(bad, config=config, resamples=20)


def test_corrected_trace_graph_launch_annotations_and_interval_recomputation() -> None:
    from types import SimpleNamespace

    def ev(**kwargs):
        return SimpleNamespace(
            device_type=kwargs.get("device_type", "DeviceType.CPU"),
            name=kwargs["name"],
            time_range=SimpleNamespace(start=kwargs["start"], end=kwargs["end"]),
            is_user_annotation=kwargs.get("is_user_annotation", False),
            activity_type=kwargs.get("activity_type"),
            device_resource_id=kwargs.get("stream"),
            device_index=0,
            id=kwargs.get("event_id", 0),
            linked_correlation_id=kwargs.get("linked", 0),
            external_id=0,
            cpu_parent=None,
            self_cpu_time_total=kwargs.get("self_cpu", 0.0),
            thread=1,
        )

    events = [
        ev(
            name=cg.TRACE_WINDOW_ANNOTATION,
            start=0.0,
            end=1000.0,
            is_user_annotation=True,
        ),
        ev(
            device_type="DeviceType.CUDA",
            name=cg.TRACE_WINDOW_ANNOTATION,
            start=0.0,
            end=1000.0,
            is_user_annotation=True,
            activity_type="gpu_user_annotation",
            stream=7,
        ),
        ev(
            name=dp.MODULE_RANGE_ANNOTATION,
            start=10.0,
            end=200.0,
            is_user_annotation=True,
        ),
        ev(name="aten::linear", start=20.0, end=40.0, event_id=1, self_cpu=5.0),
        ev(
            name="cudaGraphLaunch",
            start=25.0,
            end=30.0,
            event_id=3,
            self_cpu=1.0,
        ),
        ev(
            device_type="DeviceType.CUDA",
            name="void gemm_kernel",
            start=30.0,
            end=100.0,
            activity_type="kernel",
            event_id=10,
            linked=1,
            stream=0,
        ),
        ev(
            device_type="DeviceType.CUDA",
            name="void copy_kernel",
            start=120.0,
            end=150.0,
            activity_type="kernel",
            event_id=11,
            linked=0,
            stream=1,
        ),
    ]
    records = dp.extract_trace_records(events)
    summary, excerpt, interval_record = cg._summarize_graph_trace(
        trace_id="trace_01",
        representation="dense",
        condition_id="dense",
        trace_kind="plain_replay",
        records=records,
        window_annotation=cg.TRACE_WINDOW_ANNOTATION,
        profiled_wall_seconds=0.2,
        cuda_tracing_supported=True,
        module_ranges_enabled=False,
        active_target_metadata=[],
        hook_cost=None,
    )
    assert summary["status"] == "completed"
    assert summary["event_count_device_annotations"] == 1
    assert summary["gpu_kernel_event_count"] == 2
    assert summary["gpu_busy_seconds"] == pytest.approx(100.0e-6)
    assert summary["leading_seconds"] == pytest.approx(30.0e-6)
    assert summary["trailing_seconds"] == pytest.approx(850.0e-6)
    assert summary["internal_gap_seconds"] == pytest.approx(20.0e-6)
    assert summary["graph_launch_event_count"] == 1
    assert summary["graph_launch_event_names"] == ["cudaGraphLaunch"]
    assert interval_record is not None
    recomputed = cg.recompute_union_summary_from_intervals(interval_record)
    assert recomputed["gpu_busy_seconds"] == pytest.approx(summary["gpu_busy_seconds"])
    assert recomputed["leading_seconds"] == pytest.approx(summary["leading_seconds"])
    assert recomputed["trailing_seconds"] == pytest.approx(summary["trailing_seconds"])
    assert recomputed["internal_gap_seconds"] == pytest.approx(summary["internal_gap_seconds"])
    assert summary["cpu_runtime_graph_launch_event_count"] == 1
    # Kernel multisets.
    counts = cg._kernel_name_multiset(records)
    assert counts["void gemm_kernel"] == 1 and counts["void copy_kernel"] == 1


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


class _FakeCudaGraphBackend:
    """CPU fixture substitute for torch.cuda.CUDAGraph; exercises orchestration only."""

    is_real_cuda_graph = True

    def capture_segment(
        self,
        *,
        segment_fn,
        build_initial_cache,
        initial_cache,
        initial_kv,
        token_buffer,
        mask_full,
        logits_out,
        tokens_out,
        warmup_iterations,
    ):
        past_final = segment_fn(initial_cache, token_buffer, mask_full, logits_out, tokens_out)
        final_kv = cd.cache_layer_tensors(past_final)

        handle = {
            "backend": "fake_torch_cuda_graph_fixture",
            "is_real_cuda_graph": True,
            "graph": None,
            "initial_kv": list(initial_kv),
            "final_kv": final_kv,
            "past_final_cache": past_final,
            "warmup_iterations": int(warmup_iterations),
            "side_stream_warmup_ordered": True,
        }

        def _replay():
            layers = [
                SimpleNamespace(keys=k.clone(), values=v.clone())
                for k, v in handle["initial_kv"]
            ]
            cache = _SimpleDynamicCache(layers)
            past = segment_fn(cache, token_buffer, mask_full, logits_out, tokens_out)
            final_now = cd.cache_layer_tensors(past)
            for (fk, fv), (nk, nv) in zip(handle["final_kv"], final_now):
                fk.copy_(nk)
                fv.copy_(nv)

        handle["replay"] = _replay
        return handle

    def replay_segment(self, handle):
        handle["replay"]()


def test_full_tiny_orchestration_with_fake_graph_backend_and_analysis(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    config = _tiny_graph_config()
    dense_model = helpers._make_tiny_cached_lm(k=4, n=6, layers=2, vocab=11, seed=123, dtype=torch.bfloat16)
    aa_model = helpers._make_tiny_cached_lm(k=4, n=6, layers=2, vocab=11, seed=123, dtype=torch.bfloat16)
    dense_target_infos = pl.locate_layer_modules(dense_model, fm.projection_config_for_data(config.base))
    aa_target_infos = pl.locate_layer_modules(aa_model, fm.projection_config_for_data(config.base))
    validation_articles = [
        fm.ValidationArticle(
            article_index=i,
            article_id=f"v{i}",
            tokens=tuple(1 + ((i * 3 + j) % 10) for j in range(220)),
        )
        for i in range(9)
    ]
    selection = h4.select_validation_prompts(config, validation_articles)
    histories = cg.select_forced_histories(validation_articles, config)
    assert len(histories) == 5
    # Fixed dense slice tensors and AA dense baseline.
    fixed_slice = fm.build_fixed_slice(
        validation_articles, 0, max_tokens=5, max_sequences=2
    )
    fixed_ids, fixed_mask = fm.prepare_fixed_slice_tensors(fixed_slice, "cpu")
    with torch.no_grad():
        aa_dense_fixed_logits = fm.call_lm_forward(aa_model, fixed_ids, fixed_mask)
    dense_initial_map = cd.record_floating_dtypes(dense_model)
    aa_initial_map = cd.record_floating_dtypes(aa_model)
    fp32_buffers = [
        name
        for name, tensor in dense_model.named_buffers()
        if str(tensor.dtype) == "torch.float32"
    ]
    # Install compatible synthetic factors on the AA model.
    gen = torch.Generator().manual_seed(17)
    rank = 2
    factors_by_layer = {
        layer: (
            (torch.randn((rank, 4), generator=gen) * 0.1).to(torch.bfloat16),
            (torch.randn((6, rank), generator=gen) * 0.1).to(torch.bfloat16),
        )
        for layer in range(2)
    }
    install_info = sv.install_subset_variant(
        aa_model,
        aa_target_infos,
        factors_by_layer,
        replaced_layers=(0, 1),
        method="activation_aware_svd",
        rank=rank,
        condition_id=cg.AA_CONDITION_ID,
        require_bfloat16=True,
    )
    tokenizer = helpers._TinyTokenizer()
    factor_rows = [
        {"layer_index": 0, "passed": True},
        {"layer_index": 1, "passed": True},
    ]
    run_dir = tmp_path / "run"
    result = cg.run_graph_decode_pipeline(
        config=config,
        dense_model=dense_model,
        dense_target_infos=dense_target_infos,
        aa_model=aa_model,
        aa_target_infos=aa_target_infos,
        aa_install_info=install_info,
        factor_check_rows=factor_rows,
        factor_rows=[{"layer_index": 0}, {"layer_index": 1}],
        moment_rows=[{"layer_index": 0}, {"layer_index": 1}],
        factor_timings=[
            {"layer_index": 0, "layer_total_seconds": 0.1},
            {"layer_index": 1, "layer_total_seconds": 0.1},
        ],
        train_batches=[],
        validation_articles=validation_articles,
        prompts_tokens=selection["prompts_tokens"],
        prompt_metadata=selection["metadata"],
        histories=histories,
        tokenizer=tokenizer,
        data_metadata={
            "validation": {"remaining_article_count": 9, "zero_overlap": True},
            "test_split_loaded": False,
        },
        revisions={"synthetic": True},
        output_dir=run_dir,
        device="cpu",
        setup_timings={"setup_before_pipeline_seconds": 0.01, "train_capture_seconds": 0.0},
        software={"torch": torch.__version__},
        dense_model_info={
            "total_parameters": 1,
            "head": {"vocab_size": 11},
            "attention_implementation": "eager",
            "attention_implementation_requested": "eager",
            "attention_fallback_reason": None,
        },
        aa_model_info={
            "total_parameters": 1,
            "head": {"vocab_size": 11},
            "attention_implementation": "eager",
            "attention_implementation_requested": "eager",
            "attention_fallback_reason": None,
        },
        reference_prompt_check=None,
        aa_dense_fixed_logits=aa_dense_fixed_logits,
        fixed_input_ids=fixed_ids,
        fixed_attention_mask=fixed_mask,
        dense_initial_dtype_map=dense_initial_map,
        aa_initial_dtype_map=aa_initial_map,
        original_fp32_buffer_names=fp32_buffers,
        graph_backend=_FakeCudaGraphBackend(),
        profiler_factory=None,
    )
    assert result["status"] in ("completed", "completed_partial")
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["correctness_preflight"]["status"] == "passed"
    assert metadata["counts"]["scored_rows"] == 200
    assert metadata["checks_summary"]["all_passed"] is True
    assert metadata["clean_results_saved_before_profiling"] is True
    preflight = json.loads((run_dir / "correctness_preflight.json").read_text(encoding="utf-8"))
    assert preflight["status"] == "passed"
    assert any(r["path"] == "replay" for r in preflight["rows"])
    assert any(r["path"] == "A_B_A_replay" for r in preflight["rows"])
    assert any(r["path"] == "repeated_replay_no_restore" for r in preflight["rows"])
    assert any(r["path"] == "reference_outputs_distinguishable" for r in preflight["rows"])
    for row in preflight["rows"]:
        assert "token_ids_returned" not in json.dumps(row.get("logits", {})) or row.get("logits", {}).get("token_ids_returned") is False
        assert row.get("logits", {}).get("token_ids_returned", False) is False or "logits" not in row
    # Captured replay metadata shows real graph flag from fixture and no fallback.
    assert metadata["capture_metadata"]["dense"]["is_real_cuda_graph"] is True
    assert metadata["capture_metadata"]["aa1024"]["is_real_cuda_graph"] is True
    # Clean outputs saved before trace; analysis verifies clean even with CPU-only/missing-CUDA trace.
    manifest = json.loads((run_dir / "clean_results_manifest.json").read_text(encoding="utf-8"))
    assert manifest["clean_results_saved_before_profiling"] is True
    trace_summary = json.loads((run_dir / "trace_summary.json").read_text(encoding="utf-8"))
    assert len(trace_summary["traces"]) == 6, trace_summary.get("failures") or trace_summary.get("error")
    module_range_traces = [
        t
        for t in trace_summary["traces"]
        if t.get("trace_kind") == "module_range_eager"
        and t.get("status") in ("completed", "cuda_kernel_events_missing")
    ]
    assert {t["representation"] for t in module_range_traces} == {"dense", "aa1024"}
    for t in module_range_traces:
        assert int(t.get("module_range_annotation_count", 0)) > 0
        if t["representation"] == "aa1024":
            assert all(m["is_factored_linear"] for m in t["active_target_modules"])
    analysis = cg.analyze_cuda_graph_run(run_dir, resamples=60, seed=11)
    assert analysis["verified"] is True
    assert analysis["rows_verified"] == 200
    assert analysis["warmup_rows"] == 20
    derived = analysis["analysis"]["by_metric"]["wall_seconds"]["bootstrap_joint"]["derived"]
    assert "R" in derived
    assert len(analysis["analysis"]["by_metric"]["wall_seconds"]["block_estimates"]) == 10
    for name in (
        "analysis.json",
        "verification.json",
        "clean_summary.csv",
        "trace_summary.json",
        "trace_excerpt.json",
        "trace_intervals.json",
        "raw_scored_segments.csv",
        "raw_warmup_segments.csv",
    ):
        assert (run_dir / name).is_file(), name
    # Hooks removed and model restored to dense; no tensors/logits/token IDs stored.
    assert all(not fm.is_factored_linear(m) for m in aa_model.modules())
    assert all(
        pp.module_forward_pre_hook_count(info["module"]) == 0
        and len(info["module"]._forward_hooks) == 0
        for info in dp._active_target_infos(aa_model, aa_target_infos)
    )
    for path in run_dir.rglob("*"):
        if path.is_file():
            assert path.suffix not in (".pt", ".pth", ".npy", ".bin", ".safetensors")
    for row in csv.DictReader((run_dir / "raw_scored_segments.csv").open(newline="")):
        assert int(row["prefix_cache_length"]) == 159
        assert int(row["slice_length"]) == 8
        assert int(row["final_cache_length"]) == 167


def test_run_real_orchestration_tiny_with_patched_loaders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    config = _tiny_graph_config()
    dense_model = helpers._make_tiny_cached_lm(k=4, n=6, layers=2, vocab=11, seed=123, dtype=torch.bfloat16)
    aa_model = helpers._make_tiny_cached_lm(k=4, n=6, layers=2, vocab=11, seed=123, dtype=torch.bfloat16)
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
    models_to_load = [dense_model, aa_model]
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
    run_dir = tmp_path / "run_real"
    result = cg.run_real_pythia_cuda_graph_decode(
        config,
        run_root=tmp_path,
        device="cpu",
        run_dir=run_dir,
        reference_evidence=None,
        graph_backend=_FakeCudaGraphBackend(),
        profiler_factory=None,
    )
    assert result["status"] in ("completed", "completed_partial")
    assert load_index["value"] == 2
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["correctness_preflight"]["status"] == "passed"
    assert metadata["counts"]["factor_checks"] == 6  # 2 layers * 3 checks at rank 2
    assert metadata["counts"]["scored_rows"] == 200
    assert all(not fm.is_factored_linear(m) for m in aa_model.modules())
    analysis = cg.analyze_cuda_graph_run(run_dir, resamples=40, seed=3)
    assert analysis["verified"] is True
    assert analysis["rows_verified"] == 200


def test_modal_entry_bounds_partial_archive_and_retrieval(tmp_path: Path) -> None:
    modal = pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("modal_cuda_graph_test", MODAL_SCRIPT)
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
    assert isinstance(module.run_a10_pythia_cuda_graph_decode, modal.Function)
    assert module.run_a10_pythia_cuda_graph_decode._spec_.gpus == "A10"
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
        "analyze_cuda_graph_run",
        "run_real_pythia_cuda_graph_decode",
    ):
        assert token in source
    assert "modal.Secret" not in source and "modal.Volume" not in source
    assert 'str(REPO_ROOT / "src")' in source
    assert 'str(REPO_ROOT / "artifacts")' not in source
    partial_remote = tmp_path / "remote_partial"
    partial_remote.mkdir()
    (partial_remote / "raw_scored_segments.csv").write_text(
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
    assert (local_dir / "raw_scored_segments.csv").is_file()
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
    bounds = cg.build_cuda_graph_dry_run_plan()["proposed_remote_bounds"]
    expected_cost = (900 / 3600) * (0.99 + 2 * 0.0473 + 16 * 0.008)
    assert bounds["worst_case_full_timeout_direct_estimate_usd"] == pytest.approx(
        expected_cost, abs=1e-5
    )
    assert expected_cost < 0.50
