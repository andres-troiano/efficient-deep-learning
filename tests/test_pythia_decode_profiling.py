"""Offline focused tests for the M3A.1 Pythia-1B decode profiling diagnostic."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import json
import math
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from efficient_deep_learning import pythia_cached_decoding as cd
from efficient_deep_learning import pythia_decode_profiling as dp
from efficient_deep_learning import pythia_full_model as fm
from efficient_deep_learning import pythia_h4_diagnostics as h4d
from efficient_deep_learning import pythia_h4_timing as h4
from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp
from efficient_deep_learning import pythia_validation_sensitivity as sv

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pythia_decode_profiling.py"


def _load_h4_test_helpers():
    path = REPO_ROOT / "tests" / "test_pythia_h4_timing.py"
    spec = importlib.util.spec_from_file_location("m3a1_h4_test_helpers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_profiling_config(**overrides):
    base_defaults = dict(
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
        generated_tokens=64,
        batches=(1, 8),
        prompt_article_count=9,
        prompt_start_offset=0,
        target_blocks=1,
        target_request_sets=1,
        warmup_iterations_per_condition_batch=2,
        prefix_positions=(8, 32, 64, 128),
        diagnostic_cached_prefix_lengths=(129, 159, 191),
        near_tie_logit_margin=0.25,
        correctness_rel_frobenius_tol=2e-2,
        correctness_max_abs_tol=0.75,
        fixed_slice_prefix_length=159,
        fixed_slice_tokens=8,
        prefill_trace_batch=8,
        max_total_seconds=900,
        safety_margin_seconds=90,
        diagnostic_budget_seconds=120.0,
    )
    defaults.update(overrides)
    return dp.DecodeProfilingConfig(
        base=fm.full_model_config(**base_defaults), **defaults
    )


def _synthetic_clean_rows(*, condition_ids, blocks=5, sets=5):
    rows = []
    for batch in (1, 8):
        for block in range(blocks):
            for set_id in range(sets):
                base = 1.0 + 0.01 * block + 0.001 * set_id
                for cid_index, cid in enumerate(condition_ids):
                    speed = 1.0 if cid == "dense" else 0.92
                    wall = base / speed
                    ttft = wall * 0.2 / (1.0 if cid == "dense" else 1.05)
                    decode_total = wall * 0.8
                    decode_per_token = decode_total / 63.0
                    request_event = wall * 0.999
                    rows.append(
                        {
                            "condition_id": cid,
                            "batch_size": batch,
                            "block_index": block,
                            "request_set_id": set_id,
                            "prompt_ids": f"p{set_id}",
                            "condition_order_in_block": cid_index,
                            "request_order_in_block": block * sets + set_id,
                            "selected_on_validation": False,
                            "prompt_tokens": 128,
                            "generated_tokens": 64,
                            "decode_steps_after_first_token": 63,
                            "output_tokens_total": batch * 64,
                            "ttft_event_seconds": ttft,
                            "decode_total_event_seconds": decode_total,
                            "decode_per_token_event_seconds": decode_per_token,
                            "request_event_seconds": request_event,
                            "wall_request_seconds": wall,
                            "output_tokens_per_second_wall": batch * 64 / wall,
                            "output_tokens_per_second_event": batch * 64 / request_event,
                            "attn_implementation": "eager",
                            "cache_type": "DynamicCache",
                            "final_cache_length": 191,
                            "fresh_cache_started": True,
                            "early_stop_enabled": False,
                        }
                    )
    return rows


def _fake_event(
    *,
    device_type,
    name,
    start,
    end,
    is_user_annotation=False,
    activity_type=None,
    event_id=0,
    linked=0,
    stream=None,
    self_cpu=0.0,
    thread=1,
):
    return SimpleNamespace(
        device_type=device_type,
        name=name,
        time_range=SimpleNamespace(start=start, end=end),
        is_user_annotation=is_user_annotation,
        activity_type=activity_type,
        device_resource_id=stream,
        device_index=0,
        id=event_id,
        linked_correlation_id=linked,
        external_id=0,
        cpu_parent=None,
        self_cpu_time_total=self_cpu,
        thread=thread,
    )


def test_dry_run_plan_is_pure_and_pinned_with_prior_directions_and_budget() -> None:
    code = (
        "import sys; from efficient_deep_learning import pythia_decode_profiling as dp; "
        "plan=dp.build_decode_profiling_dry_run_plan(); "
        "assert plan['condition_count']==2; "
        "assert [c['condition_id'] for c in plan['conditions']]==['dense','activation_aware_svd_r1024']; "
        "assert plan['measurement_policy']['expected_scored_rows_if_complete']==100; "
        "assert plan['measurement_policy']['randomized_paired_blocks']==5; "
        "assert plan['measurement_policy']['matched_request_sets_per_block']==5; "
        "assert plan['diagnostic_profiling_policy']['fixed_history_prefix_cache_length']==159; "
        "assert plan['diagnostic_profiling_policy']['fixed_history_slice_tokens']==8; "
        "assert plan['prior_evidence']['prior_values']['batch1_decode_phase_speedup']==0.9212; "
        "assert plan['prior_evidence']['prior_values']['batch8_prefill_phase_speedup']==1.0886; "
        "assert plan['proposed_remote_bounds']['timeout_seconds']==900; "
        "assert plan['proposed_remote_bounds']['retries']==0; "
        "assert plan['proposed_remote_bounds']['max_containers']==1; "
        "assert plan['proposed_remote_bounds']['worst_case_full_timeout_direct_estimate_usd']<0.50; "
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules; "
        "assert 'datasets' not in sys.modules and 'modal' not in sys.modules and 'numpy' not in sys.modules; "
        "print('ok')"
    )
    completed = subprocess_run = __import__("subprocess").run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
    plan = dp.build_decode_profiling_dry_run_plan()
    assert plan["prior_evidence"]["aa1024_quality_status"].startswith("AA1024 already failed")
    assert plan["workspace"]["activation_aware_factor_mib"] == pytest.approx(320.0)
    assert plan["proposed_remote_bounds"]["cost_formula"].startswith("(timeout_s/3600)")


def test_balanced_warmup_clean_plan_and_timing_arithmetic() -> None:
    config = dp.default_decode_profiling_config()
    warmups = dp.balanced_warmup_plan(config)
    counts = {}
    for entry in warmups:
        key = (entry["condition_id"], entry["batch_size"])
        counts[key] = counts.get(key, 0) + 1
    assert len(warmups) == 8
    assert set(counts.values()) == {2}
    assert set(counts.keys()) == {
        ("dense", 1),
        ("dense", 8),
        ("activation_aware_svd_r1024", 1),
        ("activation_aware_svd_r1024", 8),
    }
    plan = dp.build_clean_request_plan(config)
    assert plan["expected_rows"] == 100
    assert len(plan["entries"]) == 100
    assert len(plan["blocks"]) == 5
    for block in plan["blocks"]:
        assert sorted(block["condition_order"]) == [
            "activation_aware_svd_r1024",
            "dense",
        ]
        assert block["batch_order"] in ([1, 8], [8, 1])
        keys = {(e["condition_id"], e["batch_size"], e["request_set_id"]) for e in block["request_order"]}
        assert len(keys) == 2 * 2 * 5
        assert sorted(e["request_order_in_block"] for e in block["request_order"]) == list(range(20))
    # Deterministic seed reproduces plan.
    assert dp.build_clean_request_plan(config) == plan
    rows = _synthetic_clean_rows(
        condition_ids=["dense", "activation_aware_svd_r1024"], blocks=5, sets=5
    )
    analysis = dp.analyze_clean_request_rows(
        rows,
        condition_ids=["dense", "activation_aware_svd_r1024"],
        config=config,
        resamples=200,
        seed=11,
    )
    effects = {
        (e["condition_id"], e["batch_size"], e["metric"]): e
        for e in analysis["effects"]
    }
    variant = effects[("activation_aware_svd_r1024", 1, "wall_request_seconds")]
    assert variant["ratio_of_sums_speedup"] == pytest.approx(0.92, rel=1e-9)
    assert variant["percent_time_change_ratio_of_sums"] == pytest.approx(
        100.0 * (1.0 / 0.92 - 1.0), rel=1e-9
    )
    assert len(variant["block_estimates"]) == 5
    assert variant["observations"] == 25
    assert variant["ratio_of_sums_ci95_low"] <= variant["ratio_of_sums_speedup"] <= variant["ratio_of_sums_ci95_high"]
    assert variant["percent_time_change_ci95_low"] <= variant["percent_time_change_ratio_of_sums"] <= variant["percent_time_change_ci95_high"]
    assert variant["median_output_tokens_per_second_wall"] > 0
    assert analysis["prior_direction_comparison"]["batch1_decode_phase"]["prior_direction_recurred"] is True
    assert dp.percent_time_change(1.0) == 0.0
    assert dp.percent_time_change(0.8) == pytest.approx(25.0)
    # Coverage and pairing failures are rejected.
    missing = [r for r in rows if not (r["condition_id"] == "dense" and r["batch_size"] == 1 and r["block_index"] == 0 and r["request_set_id"] == 0)]
    with pytest.raises(Exception):
        dp.analyze_clean_request_rows(
            missing,
            condition_ids=["dense", "activation_aware_svd_r1024"],
            config=config,
            resamples=20,
        )
    broken = [dict(r) for r in rows]
    for row in broken:
        if row["condition_id"] == "activation_aware_svd_r1024" and row["batch_size"] == 1 and row["block_index"] == 0 and row["request_set_id"] == 0:
            row["prompt_ids"] = "drift"
    with pytest.raises(ValueError, match="pairing errors"):
        dp.analyze_clean_request_rows(
            broken,
            condition_ids=["dense", "activation_aware_svd_r1024"],
            config=config,
            resamples=20,
        )


def test_interval_union_overlapping_streams_clipping_and_gaps() -> None:
    summary = dp.compute_interval_summary(
        [(-5.0, 2.0), (1.0, 4.0), (3.0, 5.0), (8.0, 12.0)],
        window_start=0.0,
        window_end=10.0,
    )
    assert summary["gpu_busy_seconds"] == pytest.approx(7.0e-6)
    assert summary["leading_seconds"] == pytest.approx(0.0)
    assert summary["trailing_seconds"] == pytest.approx(0.0)
    assert summary["internal_gap_seconds"] == pytest.approx(3.0e-6)
    assert summary["merged_interval_count"] == 2
    # Leading, trailing and internal gaps.
    gap = dp.compute_interval_summary(
        [(2.0, 4.0), (5.0, 7.0)], window_start=0.0, window_end=10.0
    )
    assert gap["gpu_busy_seconds"] == pytest.approx(4.0e-6)
    assert gap["leading_seconds"] == pytest.approx(2.0e-6)
    assert gap["trailing_seconds"] == pytest.approx(3.0e-6)
    assert gap["internal_gap_seconds"] == pytest.approx(1.0e-6)
    # Nested/overlapping intervals do not double count.
    nested = dp.compute_interval_summary(
        [(1.0, 9.0), (2.0, 3.0), (4.0, 5.0)], window_start=0.0, window_end=10.0
    )
    assert nested["gpu_busy_seconds"] == pytest.approx(8.0e-6)
    # Intervals outside window give zero union and undefined gaps.
    outside = dp.compute_interval_summary(
        [(20.0, 30.0)], window_start=0.0, window_end=10.0
    )
    assert outside["gpu_busy_seconds"] == 0.0
    assert outside["leading_seconds"] is None
    assert outside["trailing_seconds"] is None
    assert outside["internal_gap_seconds"] is None
    with pytest.raises(ValueError):
        dp.compute_interval_summary([(1.0, 2.0)], window_start=5.0, window_end=5.0)
    merged = dp.compute_interval_union([(5.0, 7.0), (1.0, 3.0), (2.0, 6.0)])
    assert merged == [(1.0, 7.0)]


def test_trace_summary_missing_cuda_events_and_family_attribution() -> None:
    # Missing CUDA events: device metrics must be explicit None, not zeros.
    cpu_only = dp.extract_trace_records(
        [
            _fake_event(
                device_type="DeviceType.CPU",
                name=dp.TRACE_WINDOW_ANNOTATION,
                start=0.0,
                end=100.0,
                is_user_annotation=True,
            ),
            _fake_event(
                device_type="DeviceType.CPU",
                name="aten::linear",
                start=10.0,
                end=20.0,
                event_id=1,
                self_cpu=10.0,
            ),
        ]
    )
    missing = dp.summarize_trace_records(cpu_only)
    assert missing["status"] == "cuda_kernel_events_missing"
    assert missing["cuda_kernel_events_present"] is False
    assert missing["gpu_busy_seconds"] is None
    assert missing["leading_seconds"] is None
    assert missing["trailing_seconds"] is None
    assert missing["internal_gap_seconds"] is None
    assert missing["gpu_event_counts_by_family"] is None
    assert missing["gpu_duration_sum_seconds_by_family"] is None
    assert missing["gpu_kernel_event_count"] is None
    assert missing["device_activity_event_count_observed"] == 0
    assert missing["cpu_op_event_counts_by_family"]["other_linear"] == 1
    # Missing declared window.
    no_window = dp.summarize_trace_records(
        dp.extract_trace_records(
            [
                _fake_event(
                    device_type="DeviceType.CPU",
                    name="aten::linear",
                    start=10.0,
                    end=20.0,
                    event_id=1,
                )
            ]
        )
    )
    assert no_window["status"] == "trace_window_missing"
    assert no_window["gpu_busy_seconds"] is None
    # Valid CUDA events: module-range attribution, overlaps, clipping, runtime/copy/unassigned.
    events = [
        _fake_event(
            device_type="DeviceType.CPU",
            name=dp.TRACE_WINDOW_ANNOTATION,
            start=0.0,
            end=1000.0,
            is_user_annotation=True,
        ),
        # CUDA user-annotation range record: must not count as a device kernel/busy interval.
        _fake_event(
            device_type="DeviceType.CUDA",
            name=dp.TRACE_WINDOW_ANNOTATION,
            start=0.0,
            end=1000.0,
            is_user_annotation=True,
            activity_type="gpu_user_annotation",
            stream=7,
        ),
        _fake_event(
            device_type="DeviceType.CPU",
            name=dp.MODULE_RANGE_ANNOTATION,
            start=10.0,
            end=200.0,
            is_user_annotation=True,
        ),
        _fake_event(
            device_type="DeviceType.CPU",
            name="aten::linear",
            start=20.0,
            end=40.0,
            event_id=1,
            self_cpu=5.0,
        ),
        _fake_event(
            device_type="DeviceType.CPU",
            name="cudaLaunchKernel",
            start=25.0,
            end=30.0,
            event_id=3,
            self_cpu=1.0,
        ),
        _fake_event(
            device_type="DeviceType.CPU",
            name="aten::softmax",
            start=210.0,
            end=230.0,
            event_id=2,
            self_cpu=3.0,
        ),
        _fake_event(
            device_type="DeviceType.CPU",
            name="aten::cat",
            start=250.0,
            end=260.0,
            event_id=4,
            self_cpu=1.0,
        ),
        _fake_event(
            device_type="DeviceType.CPU",
            name="aten::linear",
            start=270.0,
            end=280.0,
            event_id=5,
            self_cpu=2.0,
        ),
        _fake_event(
            device_type="DeviceType.CUDA",
            name="void gemm_kernel",
            start=30.0,
            end=80.0,
            activity_type="kernel",
            event_id=10,
            linked=1,
            stream=0,
        ),
        _fake_event(
            device_type="DeviceType.CUDA",
            name="void softmax_kernel",
            start=70.0,
            end=100.0,
            activity_type="kernel",
            event_id=11,
            linked=2,
            stream=1,
        ),
        _fake_event(
            device_type="DeviceType.CUDA",
            name="Memcpy DtoD",
            start=120.0,
            end=1100.0,
            activity_type="gpu_memcpy",
            event_id=12,
            linked=0,
            stream=0,
        ),
        _fake_event(
            device_type="DeviceType.CUDA",
            name="void unknown_kernel",
            start=900.0,
            end=950.0,
            activity_type="kernel",
            event_id=13,
            linked=0,
            stream=1,
        ),
    ]
    records = dp.extract_trace_records(events)
    valid = dp.summarize_trace_records(records, include_excerpt=True, excerpt_limit=5)
    assert valid["status"] == "completed"
    assert valid["cuda_kernel_events_present"] is True
    assert valid["event_count_device_annotations"] == 1
    assert valid["gpu_kernel_event_count"] == 3
    assert valid["gpu_copy_event_count"] == 1
    assert valid["gpu_event_counts_by_family"]["mlp_expansion_linear"] == 1
    assert valid["gpu_event_counts_by_family"]["attention"] == 1
    assert valid["gpu_event_counts_by_family"]["copy"] == 1
    assert valid["gpu_event_counts_by_family"]["unassigned"] == 1
    assert valid["gpu_busy_seconds"] == pytest.approx(950.0e-6)
    assert valid["leading_seconds"] == pytest.approx(30.0e-6)
    assert valid["trailing_seconds"] == pytest.approx(0.0)
    assert valid["internal_gap_seconds"] == pytest.approx(20.0e-6)
    assert valid["gpu_duration_sum_seconds_all_events"] == pytest.approx(1010.0e-6)
    assert valid["overlap_excess_seconds"] == pytest.approx(60.0e-6)
    assert valid["unassigned_gpu_event_count"] == 1
    assert valid["linked_device_event_count"] == 2
    assert valid["cpu_ops_with_linked_gpu_events_count"] == 2
    assert valid["cpu_op_event_counts_by_family"]["mlp_expansion_linear"] == 1
    assert valid["cpu_op_event_counts_by_family"]["attention"] == 1
    assert valid["cpu_op_event_counts_by_family"]["cache"] == 1
    assert valid["cpu_op_event_counts_by_family"]["other_linear"] == 1
    assert valid["cpu_runtime_launch_kernel_event_count"] == 1
    assert valid["gpu_launch_to_kernel_ratio"] == pytest.approx(3.0)
    assert len(valid["excerpt"]) <= 5
    for item in valid["excerpt"]:
        assert set(item.keys()) == {"kind", "family", "name", "duration_us", "stream"}
        assert "token" not in json.dumps(item).lower()
        assert "logits" not in json.dumps(item).lower()
    # JSON-safe.
    json.dumps(valid)


def test_fixed_history_slice_cache_isolation_module_ranges_and_cpu_profiler() -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    config = _tiny_profiling_config()
    model = helpers._make_tiny_cached_lm(k=8, n=12, layers=3, vocab=17, seed=123)
    backbone, _ = fm.get_backbone(model)
    interface = cd.resolve_backbone_cache_interface(backbone)
    gen = torch.Generator().manual_seed(41)
    history = torch.randint(1, 17, (1, 167), generator=gen, dtype=torch.long)
    prefix = history[:, :159]
    slice_tokens = history[:, 159:167]
    mask = torch.ones((1, 167), dtype=torch.long)
    original = dp.call_backbone_cached_with_interface
    calls: list[tuple[int, bool]] = []

    def wrapped(*args, **kwargs):
        past = args[4] if len(args) > 4 else kwargs.get("past_key_values")
        calls.append((id(past) if past is not None else -1, id(past) if past is not None else -1))
        return original(*args, **kwargs)

    dp.call_backbone_cached_with_interface = wrapped
    try:
        run1 = dp._make_forced_history_slice(
            model=model,
            interface=interface,
            config=config,
            prefix_tokens=prefix,
            slice_tokens=slice_tokens,
            full_mask=mask,
            device="cpu",
            profiled=False,
            torch=torch,
            profiler_factory=None,
            activities=[torch.profiler.ProfilerActivity.CPU],
        )
        run1_calls = list(calls)
        calls.clear()
        run2 = dp._make_forced_history_slice(
            model=model,
            interface=interface,
            config=config,
            prefix_tokens=prefix,
            slice_tokens=slice_tokens,
            full_mask=mask,
            device="cpu",
            profiled=False,
            torch=torch,
            profiler_factory=None,
            activities=[torch.profiler.ProfilerActivity.CPU],
        )
        run2_calls = list(calls)
    finally:
        dp.call_backbone_cached_with_interface = original
    # Each run starts with past=None and uses its own cache object ids.
    assert run1_calls[0][1] == -1 and run2_calls[0][1] == -1
    ids1 = {cid for cid, _ in run1_calls if cid != -1}
    ids2 = {cid for cid, _ in run2_calls if cid != -1}
    assert ids1 and ids2 and ids1.isdisjoint(ids2)
    for run in (run1, run2):
        assert run["prefix_cache_length"] == 159
        assert run["final_cache_length"] == 167
        assert run["slice_token_positions_zero_based"] == list(range(159, 167))
        assert run["cache_lengths_after"] == list(range(160, 168))
        assert tuple(run["logits_stack"].shape) == (8, 17)
        assert run["fresh_prefix_cache_built"] is True
        assert run["shared_cache_with_other_pass"] is False
    # Independent rebuild gives identical outputs in this tiny deterministic CPU fixture.
    assert torch.equal(run1["logits_stack"], run2["logits_stack"])
    # CPU profiler trace (no CUDA): device metrics remain explicit null values.
    profiled = dp._make_forced_history_slice(
        model=model,
        interface=interface,
        config=config,
        prefix_tokens=prefix,
        slice_tokens=slice_tokens,
        full_mask=mask,
        device="cpu",
        profiled=True,
        torch=torch,
        profiler_factory=None,
        activities=[torch.profiler.ProfilerActivity.CPU],
    )
    summary = dp.summarize_trace_records(profiled["trace_records"])
    assert summary["status"] == "cuda_kernel_events_missing"
    assert summary["gpu_busy_seconds"] is None
    assert summary["cuda_kernel_events_present"] is False
    # Module-range hooks are removed even on exception.
    target_infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))
    with pytest.raises(RuntimeError):
        with dp._module_range_hooks(torch, target_infos, dp.MODULE_RANGE_ANNOTATION):
            raise RuntimeError("injected")
    for info in target_infos:
        module = info["module"]
        assert __import__("efficient_deep_learning.pythia_projection", fromlist=["module_forward_pre_hook_count"]).module_forward_pre_hook_count(module) == 0
        assert len(module._forward_hooks) == 0


def test_module_range_hooks_attach_to_active_installed_modules() -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    model = helpers._make_tiny_cached_lm(k=8, n=12, layers=3, vocab=17, seed=123)
    target_infos = pl.locate_layer_modules(model, fm.projection_config_for_data(_tiny_profiling_config().base))
    gen = torch.Generator().manual_seed(9)
    rank = 2
    factors_by_layer = {
        0: (
            torch.randn((rank, 8), generator=gen) * 0.1,
            torch.randn((12, rank), generator=gen) * 0.1,
        )
    }
    install = sv.install_subset_variant(
        model,
        target_infos,
        factors_by_layer,
        replaced_layers=(0,),
        method="activation_aware_svd",
        rank=rank,
        condition_id="activation_aware_svd_r2",
        require_bfloat16=False,
    )
    try:
        active = dp._active_target_infos(model, target_infos)
        assert active[0]["module"] is not target_infos[0]["module"]
        assert fm.is_factored_linear(active[0]["module"])
        x = torch.randn((2, 8), generator=gen)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=False,
            with_stack=False,
        ) as prof:
            with dp._module_range_hooks(torch, active, dp.MODULE_RANGE_ANNOTATION):
                y = active[0]["module"](x)
        assert tuple(y.shape) == (2, 12)
        records = dp.extract_trace_records(prof.events())
        module_ranges = [
            r
            for r in records
            if r["kind"] == "cpu_annotation" and r["name"] == dp.MODULE_RANGE_ANNOTATION
        ]
        assert module_ranges
        for info in active:
            module = info["module"]
            assert pp.module_forward_pre_hook_count(module) == 0
            assert len(module._forward_hooks) == 0
    finally:
        sv.restore_subset_variant(model, target_infos, install)
    assert all(not fm.is_factored_linear(m) for m in model.modules())


def test_prompt_reference_match_and_drift_detection(tmp_path: Path) -> None:
    config = _tiny_profiling_config()
    articles = [
        fm.ValidationArticle(
            article_index=i,
            article_id=f"v{i}",
            tokens=tuple(1 + ((i * 3 + j) % 16) for j in range(220)),
        )
        for i in range(9)
    ]
    selection = h4.select_validation_prompts(config, articles)
    metadata = selection["metadata"]
    prompts_tokens = selection["prompts_tokens"]
    rows = [
        {
            "prompt_id": int(row["prompt_id"]),
            "article_id": str(row["article_id"]),
            "token_start": int(row["token_start"]),
            "prompt_length": int(row["prompt_length"]),
            "padded": False,
        }
        for row in metadata["prompts"]
    ]
    # Compute a matching history hash for prompt 0 using the same rule as diagnostics.
    full = list(prompts_tokens[0]) + list(articles[0].tokens[128:191])
    matching_hash = dp._tensor_shape_bytes_sha256(full)
    # Cross-check byte-for-byte against the existing M2.6 history hash helper.
    import torch as _torch

    assert matching_hash == h4d._history_sha256(
        _torch.tensor(full, dtype=_torch.long), _torch
    )
    reference = {
        "available": True,
        "prompt_rows": rows,
        "history_max_length": 191,
        "history_sha256_main": {"0": matching_hash},
        "decode_capture_article_ids_by_batch": {"1": ["v0"], "8": [f"v{i}" for i in range(8)]},
        "source_run_id": "synthetic",
    }
    check = dp.verify_prompt_reference(
        config=config,
        prompt_metadata=metadata,
        prompts_tokens=prompts_tokens,
        validation_articles=articles,
        reference_evidence=reference,
    )
    assert check["passed"] is True
    assert check["drift_detected"] is False
    assert check["history_hashes_matched"] == 1
    bad_reference = json.loads(json.dumps(reference))
    bad_reference["history_sha256_main"]["0"] = "0" * 64
    drift = dp.verify_prompt_reference(
        config=config,
        prompt_metadata=metadata,
        prompts_tokens=prompts_tokens,
        validation_articles=articles,
        reference_evidence=bad_reference,
    )
    assert drift["passed"] is False
    assert drift["drift_detected"] is True
    assert any("history_hash_mismatch" in reason for reason in drift["drift_reasons"])
    # load_reference_prompt_evidence from compact temp files without tokens.
    ref_dir = tmp_path / "m26"
    ref_dir.mkdir()
    (ref_dir / "metadata.json").write_text(
        json.dumps(
            {
                "prompts": {"prompts": rows},
                "data": {"decode_capture_prefix": {"article_ids_by_batch": {"1": ["v0"]}}},
            }
        ),
        encoding="utf-8",
    )
    (ref_dir / "diagnostic_prompt_histories.json").write_text(
        json.dumps(
            {
                "main_prompt_set": {
                    "max_history_length": 191,
                    "prompts": [{"prompt_id": 0, "history_sha256": matching_hash}],
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = dp.load_reference_prompt_evidence(ref_dir)
    assert loaded["available"] is True
    assert loaded["history_sha256_main"]["0"] == matching_hash
    assert "tokens" not in json.dumps(loaded).lower()


def test_profiling_stage_records_missing_cuda_on_cpu_and_trace_failure_without_hooks(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    config = _tiny_profiling_config()
    model = helpers._make_tiny_cached_lm(k=8, n=12, layers=3, vocab=17, seed=123)
    target_infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))
    gen = torch.Generator().manual_seed(5)
    history = torch.randint(1, 17, (1, 167), generator=gen, dtype=torch.long)
    validation_articles = [
        fm.ValidationArticle(
            article_index=i,
            article_id=f"v{i}",
            tokens=tuple(1 + ((i * 3 + j) % 16) for j in range(200)),
        )
        for i in range(9)
    ]
    selection = h4.select_validation_prompts(config, validation_articles)
    prompt_sets = h4.build_prompt_sets_with_tensors(
        config=config, prompts_tokens=selection["prompts_tokens"], device="cpu"
    )
    specs = dp.condition_specs(config)
    dense_spec = specs[0]
    result_dir = tmp_path / "profiling_ok"
    result = dp._run_profiling_stage(
        model=model,
        config=config,
        target_infos=target_infos,
        specs=[dense_spec],
        history_tokens=history,
        prompt_sets_by_batch=prompt_sets,
        install_condition=lambda spec: None,
        restore_condition=lambda info: {"ok": True},
        device="cpu",
        run_path=result_dir,
        profiler_factory=None,
    )
    assert result["status"] in (
        "completed_cpu_only_no_cuda_trace",
        "cuda_events_missing",
    )
    assert result["cuda_tracing_supported"] is False
    assert result["cuda_kernel_events_present_any"] is False
    assert result["fixed_slice_metadata"]["prefix_cache_length"] == 159
    assert result["fixed_slice_metadata"]["slice_length"] == 8
    assert result["fixed_slice_metadata"]["token_positions_zero_based"] == list(range(159, 167))
    for trace in result["traces"]:
        assert trace["gpu_busy_seconds"] is None
        assert trace["gpu_event_counts_by_family"] is None
    assert result["output_comparisons"]
    for comp in result["output_comparisons"]:
        assert comp["same_model_only"] is True
        assert comp["token_ids_returned"] is False
        assert comp["logits_returned"] is False
        assert "argmax_ref" not in comp and "argmax_other" not in comp
    for info in target_infos:
        module = info["module"]
        assert __import__("efficient_deep_learning.pythia_projection", fromlist=["module_forward_pre_hook_count"]).module_forward_pre_hook_count(module) == 0
        assert len(module._forward_hooks) == 0
    # Injected profiler failure is caught per pass and never leaves hooks behind.
    failure_dir = tmp_path / "profiling_failed"

    def failing_factory(_activities):
        raise RuntimeError("injected_profiler_failure")

    failed = dp._run_profiling_stage(
        model=model,
        config=config,
        target_infos=target_infos,
        specs=[dense_spec],
        history_tokens=history,
        prompt_sets_by_batch=prompt_sets,
        install_condition=lambda spec: None,
        restore_condition=lambda info: {"ok": True},
        device="cpu",
        run_path=failure_dir,
        profiler_factory=failing_factory,
    )
    assert failed["status"] == "trace_failed"
    assert failed["failures"]
    assert all("injected_profiler_failure" in f["error"] for f in failed["failures"])
    for trace in failed["traces"]:
        if trace["status"] == "trace_failed":
            assert trace["gpu_busy_seconds"] is None
            assert trace["missing_metrics"]
    json.dumps(failed)
    for info in target_infos:
        module = info["module"]
        assert __import__("efficient_deep_learning.pythia_projection", fromlist=["module_forward_pre_hook_count"]).module_forward_pre_hook_count(module) == 0
        assert len(module._forward_hooks) == 0


def test_full_tiny_pipeline_recoverable_trace_failure_analysis_and_artifacts(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    config = _tiny_profiling_config()
    model = helpers._make_tiny_cached_lm(k=8, n=12, layers=3, vocab=17, seed=123, dtype=torch.bfloat16)
    target_infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))
    validation_articles = [
        fm.ValidationArticle(
            article_index=i,
            article_id=f"v{i}",
            tokens=tuple(1 + ((i * 3 + j) % 16) for j in range(200)),
        )
        for i in range(9)
    ]
    selection = h4.select_validation_prompts(config, validation_articles)
    prompts_tokens = selection["prompts_tokens"]
    train_windows = [
        pp.TokenWindow(0, 0, 4, (1, 2, 3, 4), "t0"),
        pp.TokenWindow(1, 0, 4, (5, 6, 7, 8), "t1"),
    ]
    train_batches = pp._build_batches(
        train_windows, window_tokens=4, pad_token_id=0, batch_windows=2
    )
    tokenizer = helpers._TinyTokenizer()
    run_dir = tmp_path / "run"

    def failing_factory(_activities):
        raise RuntimeError("injected_profiler_failure_for_recovery_test")

    result = dp.run_decode_profiling_pipeline(
        config=config,
        model=model,
        target_infos=target_infos,
        train_batches=train_batches,
        validation_articles=validation_articles,
        prompts_tokens=prompts_tokens,
        prompt_metadata=selection["metadata"],
        tokenizer=tokenizer,
        data_metadata={"validation": {"remaining_article_count": 9, "zero_overlap": True}, "test_split_loaded": False},
        revisions={"synthetic": True},
        output_dir=run_dir,
        device="cpu",
        setup_timings={"synthetic_setup_seconds": 0.01},
        software={"torch": torch.__version__},
        model_info={
            "total_parameters": 1,
            "head": {"vocab_size": 17},
            "attention_implementation": "eager",
            "attention_implementation_requested": "eager",
            "attention_fallback_reason": None,
        },
        native_cache_factory=lambda m: m._new_native_cache(),
        profiler_factory=failing_factory,
    )
    assert result["status"] == "completed_partial"
    assert result["profiling_status"] == "trace_failed"
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["clean_results_saved_before_profiling"] is True
    assert metadata["counts"]["clean_requests"] == 4
    assert metadata["counts"]["warmup_rows"] == 8
    assert metadata["checks_summary"]["all_passed"] is True
    clean_manifest = json.loads((run_dir / "clean_results_manifest.json").read_text(encoding="utf-8"))
    assert clean_manifest["clean_results_saved_before_profiling"] is True
    for name in (
        "prior_directions.json",
        "raw_clean_requests.csv",
        "raw_warmup_requests.csv",
        "clean_analysis.json",
        "clean_effects.csv",
        "block_estimates.json",
        "trace_summary.json",
        "trace_excerpt.json",
        "validation_checks.csv",
        "diagnostics/diagnostic_summary.json",
        "diagnostics/diagnostic_variant_decisions.csv",
        "diagnostics/raw_correctness_checks.csv",
    ):
        assert (run_dir / name).is_file(), name
    # Token-ID-bearing diagnostic files must not be retained.
    assert not (run_dir / "diagnostics" / "diagnostic_sequences.csv").exists()
    assert not (run_dir / "diagnostics" / "diagnostic_steps.csv").exists()
    assert not (run_dir / "diagnostics" / "diagnostic_fp32_cases.csv").exists()
    trace_summary = json.loads((run_dir / "trace_summary.json").read_text(encoding="utf-8"))
    assert trace_summary["status"] == "trace_failed"
    assert trace_summary["cuda_kernel_events_present_any"] is False
    assert trace_summary["diagnostic_timings_not_scored"] is True
    # Clean analysis verifies despite trace failure and writes derived outputs.
    analysis = dp.analyze_decode_profiling_run(run_dir, resamples=80, seed=11)
    assert analysis["verified"] is True
    assert analysis["raw_clean_request_rows"] == 4
    assert analysis["trace_evidence_valid"] is False
    assert analysis["trace_status"] == "trace_failed"
    assert analysis["clean_results_saved_before_profiling"] is True
    for name in (
        "clean_request_summary.csv",
        "analysis.json",
        "verification.json",
        "clean_effects.json",
        "block_estimates.json",
    ):
        assert (run_dir / name).is_file(), name
    # No logits/tensors/token-ID arrays saved as binary or forbidden keys in trace comparisons.
    for path in run_dir.rglob("*"):
        if path.is_file():
            assert path.suffix not in (".pt", ".pth", ".npy", ".bin", ".safetensors")
    for comp in trace_summary.get("output_comparisons", []):
        assert "argmax_ref" not in comp and "argmax_other" not in comp
    # Clean rows have no profiler/hook instrumentation and preserve 128/64/63 counts.
    for row in csv.DictReader((run_dir / "raw_clean_requests.csv").open(newline="")):
        assert int(row["prompt_tokens"]) == 128
        assert int(row["generated_tokens"]) == 64
        assert int(row["decode_steps_after_first_token"]) == 63
        assert row["fresh_cache_started"] == "true"
        assert row["early_stop_enabled"] == "false"


def test_run_real_orchestration_uses_prompt_reference_and_stops_on_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    helpers = _load_h4_test_helpers()
    config = _tiny_profiling_config()
    model = helpers._make_tiny_cached_lm(k=8, n=12, layers=3, vocab=17, seed=123, dtype=torch.bfloat16)
    target_infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))
    validation_articles = [
        fm.ValidationArticle(
            article_index=i,
            article_id=f"v{i}",
            tokens=tuple(1 + ((i * 3 + j) % 16) for j in range(200)),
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

    def fake_prepare(_rows, _tokenizer, _config):
        return {
            "train_windows": train_windows,
            "train_pool_counts": {},
            "train_selection": {},
            "pad_token_id": 0,
            "pad_token_source": "pad_token_id",
        }

    def fake_select(_rows, _tokenizer, **_kwargs):
        return {
            "articles": validation_articles,
            "metadata": {
                "remaining_article_count": 9,
                "zero_overlap": True,
                "remaining_article_ids": [a.article_id for a in validation_articles],
            },
        }

    model_loaded = {"called": False}

    def fake_load_model(_config, _revisions, *, device, model_loader=None):
        model_loaded["called"] = True
        return (
            model,
            target_infos,
            {"torch": torch.__version__},
            {
                "total_parameters": 1,
                "head": {"vocab_size": 17},
                "attention_implementation": "eager",
                "attention_implementation_requested": "eager",
                "attention_fallback_reason": None,
            },
        )

    captured: dict[str, object] = {}

    monkeypatch.setattr(pp, "resolve_revisions", lambda cfg, api=None: revisions)
    monkeypatch.setattr(pp, "load_tokenizer_reference", lambda cfg, revs: helpers._TinyTokenizer())
    monkeypatch.setattr(
        pp,
        "load_dataset_splits",
        lambda cfg, revs, dataset_loader=None: (
            {"train": [], "validation": []},
            {"mode": "injected", "test_split_loaded": False, "splits_loaded": ["train", "validation"]},
        ),
    )
    monkeypatch.setattr(fm, "prepare_train_calibration_windows", fake_prepare)
    monkeypatch.setattr(fm, "select_validation_articles", fake_select)
    monkeypatch.setattr(h4, "load_h4_causal_lm", fake_load_model)

    def failing_factory(_activities):
        raise RuntimeError("injected_profiler_failure_for_real_orchestration")

    selection = h4.select_validation_prompts(config, validation_articles)
    expected_rows = [
        {
            "prompt_id": int(row["prompt_id"]),
            "article_id": str(row["article_id"]),
            "token_start": int(row["token_start"]),
            "prompt_length": int(row["prompt_length"]),
            "padded": False,
        }
        for row in selection["metadata"]["prompts"]
    ]
    hash_map = {}
    for prompt_id, tokens in enumerate(selection["prompts_tokens"]):
        article = validation_articles[prompt_id]
        full = list(tokens) + list(article.tokens[128:191])
        hash_map[str(prompt_id)] = h4d._history_sha256(
            torch.tensor(full, dtype=torch.long), torch
        )
    matching_reference = {
        "available": True,
        "prompt_rows": expected_rows,
        "history_max_length": 191,
        "history_sha256_main": hash_map,
        "decode_capture_article_ids_by_batch": {
            "1": ["v0"],
            "8": [f"v{i}" for i in range(8)],
        },
        "source_run_id": "synthetic",
    }
    run_dir = tmp_path / "run_ok"
    result = dp.run_real_decode_profiling(
        config,
        run_root=tmp_path,
        device="cpu",
        run_dir=run_dir,
        reference_evidence=matching_reference,
        native_cache_factory=lambda m: m._new_native_cache(),
        profiler_factory=failing_factory,
        diagnostic_budget_seconds=120.0,
    )
    assert result["status"] == "completed_partial"
    assert result["profiling_status"] == "trace_failed"
    assert model_loaded["called"] is True
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["reference_prompt_check"]["status"] == "matched"
    assert metadata["reference_prompt_check"]["passed"] is True
    assert metadata["counts"]["clean_requests"] == 4
    assert (run_dir / "clean_results_manifest.json").is_file()
    analysis = dp.analyze_decode_profiling_run(run_dir, resamples=60, seed=11)
    assert analysis["verified"] is True
    assert analysis["trace_evidence_valid"] is False
    # Drift in reference prompt hash stops before model loading/timing.
    model_loaded["called"] = False
    drift_reference = json.loads(json.dumps(matching_reference))
    drift_reference["history_sha256_main"]["0"] = "0" * 64
    with pytest.raises(dp.PythiaDecodeProfilingError, match="prompt reference drift"):
        dp.run_real_decode_profiling(
            config,
            run_root=tmp_path,
            device="cpu",
            run_dir=tmp_path / "run_drift",
            reference_evidence=drift_reference,
            native_cache_factory=lambda m: m._new_native_cache(),
            profiler_factory=failing_factory,
            diagnostic_budget_seconds=120.0,
        )
    assert model_loaded["called"] is False


def test_modal_entry_bounds_partial_archive_and_retrieval(tmp_path: Path) -> None:
    modal = pytest.importorskip("modal")
    spec = importlib.util.spec_from_file_location("modal_decode_profiling_test", MODAL_SCRIPT)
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
    assert module.PILOT_EXPECTED_GPU_CAPABILITY == "8.6"
    assert module.EXPECTED_EXCLUSIONS == 8
    assert isinstance(module.run_a10_pythia_decode_profiling, modal.Function)
    assert module.run_a10_pythia_decode_profiling._spec_.gpus == "A10"
    source = MODAL_SCRIPT.read_text(encoding="utf-8")
    for token in (
        "timeout=PILOT_TIMEOUT_SECONDS",
        "max_containers=PILOT_MAX_CONTAINERS",
        "retries=PILOT_RETRIES",
        "gpu=PILOT_GPU",
        "cpu=PILOT_CPU_CORES",
        "memory=PILOT_MEMORY_MIB",
        "excluded_validation_article_ids=list(exclusions)",
        "load_validation_exclusions_from_m23_metadata",
        "reference_evidence",
        "analyze_decode_profiling_run",
        "run_real_decode_profiling",
    ):
        assert token in source
    assert "modal.Secret" not in source and "modal.Volume" not in source
    assert 'str(REPO_ROOT / "src")' in source
    assert 'str(REPO_ROOT / "artifacts")' not in source
    # Partial archive retrieval preserves clean rows and failure diagnostics/logs.
    partial_remote = tmp_path / "remote_partial"
    partial_remote.mkdir()
    (partial_remote / "raw_clean_requests.csv").write_text(
        "condition_id,batch_size\ndense,1\n", encoding="utf-8"
    )
    (partial_remote / "failure_diagnostics.json").write_text(
        json.dumps({"error": "injected failure"}), encoding="utf-8"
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
        "diagnostics": {"error": "injected failure"},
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
    assert (local_dir / "raw_clean_requests.csv").is_file()
    assert (local_dir / "failure_diagnostics.json").is_file()
    assert (local_dir / "retrieval.json").is_file()
    assert (local_dir / "summary.json").is_file()
    assert (local_dir / "modal_run.log").is_file()
    retrieval = json.loads((local_dir / "retrieval.json").read_text(encoding="utf-8"))
    assert retrieval["archive_sha256"] == archive["archive_sha256"]
    assert retrieval["excluded_validation_article_ids"] == [f"e{i}" for i in range(8)]
    # Unsafe archive member rejected.
    bad_buffer = io.BytesIO()
    with tarfile.open(fileobj=bad_buffer, mode="w:gz") as bad:
        info = tarfile.TarInfo("../escape.txt")
        data = b"bad"
        info.size = len(data)
        bad.addfile(info, io.BytesIO(data))
    with pytest.raises(RuntimeError, match="unsafe archive member"):
        module._extract_archive_bytes(bad_buffer.getvalue(), tmp_path / "unsafe")
    # Budget arithmetic at checked rates.
    bounds = dp.build_decode_profiling_dry_run_plan()["proposed_remote_bounds"]
    expected_cost = (900 / 3600) * (0.99 + 2 * 0.0473 + 16 * 0.008)
    assert bounds["worst_case_full_timeout_direct_estimate_usd"] == pytest.approx(
        expected_cost, abs=1e-5
    )
    assert expected_cost < 0.50
