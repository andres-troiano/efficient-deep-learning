"""Offline tests for cached-decoding diagnostics and recovery decision rules."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from efficient_deep_learning import pythia_cached_decoding as cd
from efficient_deep_learning import pythia_full_model as fm
from efficient_deep_learning import pythia_h4_diagnostics as h4d


def _case_row(
    condition_id: str,
    prompt_set: str = "main_prompt_set",
    batch_size: int = 1,
    schedule_kind: str = "short_original_prefill_minus_1_decode_1",
    prefix_length: int = 8,
    *,
    structural: bool = True,
    large_margin_changes: int = 0,
) -> dict:
    row = {
        "condition_id": condition_id,
        "method": "truncated_svd" if "truncated" in condition_id else "activation_aware_svd",
        "rank": 1024 if "r1024" in condition_id else 1536,
        "replaced_layers": "0",
        "prompt_set": prompt_set,
        "batch_size": batch_size,
        "schedule_kind": schedule_kind,
        "prefix_length": prefix_length,
        "structural_ok_A": structural,
        "structural_ok_B": structural,
        "structural_ok_C": structural,
        "structural_ok_D": structural,
        "all_positions_ok_A": structural,
        "all_positions_ok_B": structural,
        "all_positions_ok_C": structural,
        "all_positions_ok_D": structural,
        "all_masks_ok_A": structural,
        "all_masks_ok_B": structural,
        "all_masks_ok_C": structural,
        "all_masks_ok_D": structural,
        "all_cache_lengths_match_A": structural,
        "all_cache_lengths_match_B": structural,
        "all_cache_lengths_match_C": structural,
        "all_cache_lengths_match_D": structural,
        "logits_finite_all_paths": structural,
        "history_matches_expected_A": structural,
        "history_matches_expected_B": structural,
        "history_matches_expected_C": structural,
        "history_matches_expected_D": structural,
        "large_margin_greedy_change_count": large_margin_changes,
    }
    return row


def _comparison_row(
    condition_id: str,
    comparison: str,
    *,
    rel: float,
    max_abs: float,
    exact: bool = True,
    prompt_set: str = "main_prompt_set",
    batch_size: int = 1,
    schedule_kind: str = "short_original_prefill_minus_1_decode_1",
    prefix_length: int = 8,
    near_tie_mismatch: int = 0,
    large_margin_mismatch: int = 0,
    greedy_mismatch: int = 0,
) -> dict:
    rel_tol = 0.02
    max_abs_tol = 0.75
    return {
        "condition_id": condition_id,
        "comparison": comparison,
        "prompt_set": prompt_set,
        "batch_size": batch_size,
        "schedule_kind": schedule_kind,
        "prefix_length": prefix_length,
        "relative_frobenius_error": rel,
        "max_abs_error": max_abs,
        "greedy_mismatch_count": greedy_mismatch,
        "near_tie_mismatch_count": near_tie_mismatch,
        "large_margin_greedy_change_count": large_margin_mismatch,
        "exact_equal_raw_logits": exact,
        "passed_original_bf16_screen": rel <= rel_tol and max_abs <= max_abs_tol,
    }


def _fp32_row(
    condition_id: str,
    comparison: str,
    *,
    rel: float,
    max_abs: float,
    passed: bool,
    substantial: bool,
    reduction: float,
) -> dict:
    return {
        "condition_id": condition_id,
        "row_level": "aggregate",
        "comparison": comparison,
        "prompt_set": "main_prompt_set",
        "batch_size": 1,
        "schedule_kind": "short_original_prefill_minus_1_decode_1",
        "prefix_length": 8,
        "relative_frobenius_error": rel,
        "max_abs_error": max_abs,
        "fp32_screen_passed": passed,
        "fp32_substantial_reduction_passed": substantial,
        "fp32_bf16_rel_reduction_factor": reduction,
    }


def _decision_material():
    condition_id = "truncated_svd_r1024"
    spec = {
        "condition_id": condition_id,
        "method": "truncated_svd",
        "rank": 1024,
        "replaced_layers": (0, 1),
    }
    cases = [
        _case_row(condition_id, "main_prompt_set"),
        _case_row(condition_id, "independent_prompt_set"),
    ]
    comparisons = []
    for prompt_set in ("main_prompt_set", "independent_prompt_set"):
        comparisons.extend(
            [
                _comparison_row(
                    condition_id,
                    "A_vs_B",
                    rel=0.0,
                    max_abs=0.0,
                    exact=True,
                    prompt_set=prompt_set,
                ),
                _comparison_row(
                    condition_id,
                    "B_vs_C",
                    rel=0.0216767,
                    max_abs=0.234375,
                    exact=False,
                    prompt_set=prompt_set,
                ),
                _comparison_row(
                    condition_id,
                    "A_vs_C",
                    rel=0.0216767,
                    max_abs=0.234375,
                    exact=False,
                    prompt_set=prompt_set,
                ),
                _comparison_row(
                    condition_id,
                    "D_vs_C",
                    rel=0.0,
                    max_abs=0.0,
                    exact=True,
                    prompt_set=prompt_set,
                ),
                _comparison_row(
                    condition_id,
                    "A_repeat",
                    rel=0.0,
                    max_abs=0.0,
                    exact=True,
                    prompt_set=prompt_set,
                ),
                _comparison_row(
                    condition_id,
                    "B_repeat",
                    rel=0.0,
                    max_abs=0.0,
                    exact=True,
                    prompt_set=prompt_set,
                ),
                _comparison_row(
                    condition_id,
                    "C_repeat",
                    rel=0.0,
                    max_abs=0.0,
                    exact=True,
                    prompt_set=prompt_set,
                ),
            ]
        )
    fp32_rows = [
        _fp32_row(
            condition_id,
            comparison,
            rel=0.0002,
            max_abs=0.01,
            passed=True,
            substantial=True,
            reduction=108.0,
        )
        for comparison in ("A_vs_C", "B_vs_C")
    ]
    return spec, cases, comparisons, fp32_rows


def test_recovery_decision_flagged_case_requires_fidelity_b_reproduction_fp32_and_independent() -> None:
    spec, cases, comparisons, fp32_rows = _decision_material()
    decision = h4d.evaluate_variant_decision(
        spec=spec,
        all_cases=cases,
        all_comparisons=comparisons,
        all_fp32_rows=fp32_rows,
        condition_restoration={spec["condition_id"]: {"verified": True}},
        rel_tol=0.02,
        max_abs_tol=0.75,
        near_tie_margin=0.25,
    )
    assert decision["original_bf16_screen_passed"] is False
    assert decision["original_bf16_screen_exceeded_count"] == 2
    assert decision["A_reproduces_B_at_same_schedule"] is True
    assert decision["B_reproduces_cached_vs_fresh_discrepancy"] is True
    assert decision["fp32_screen_passed_all_tested"] is True
    assert decision["fp32_substantial_reduction_passed_all_tested"] is True
    assert decision["independent_prompt_supported"] is True
    assert decision["timing_allowed"] is True
    assert decision["decision"] == "verified_native_equiv_timing_allowed_with_bf16_screen_exceedance"
    assert decision["original_screen_exceeded_label"] == "exceeded_original_screen_but_fidelity_established"
    assert decision["native_bf16_discrepancy_disclosed"] is True

    # Failure of the FP32 control blocks timing for the variant.
    bad_fp32 = [dict(row, fp32_substantial_reduction_passed=False) for row in fp32_rows]
    decision_bad_fp32 = h4d.evaluate_variant_decision(
        spec=spec,
        all_cases=cases,
        all_comparisons=comparisons,
        all_fp32_rows=bad_fp32,
        condition_restoration={spec["condition_id"]: {"verified": True}},
        rel_tol=0.02,
        max_abs_tol=0.75,
        near_tie_margin=0.25,
    )
    assert decision_bad_fp32["timing_allowed"] is False

    # Large-margin greedy changes block timing even when FP32 reduces the numeric delta.
    greedy_comparisons = [
        dict(
            row,
            large_margin_greedy_change_count=1 if row["comparison"] == "A_vs_C" and row["prompt_set"] == "main_prompt_set" else row.get("large_margin_greedy_change_count", 0),
        )
        for row in comparisons
    ]
    decision_greedy = h4d.evaluate_variant_decision(
        spec=spec,
        all_cases=cases,
        all_comparisons=greedy_comparisons,
        all_fp32_rows=fp32_rows,
        condition_restoration={spec["condition_id"]: {"verified": True}},
        rel_tol=0.02,
        max_abs_tol=0.75,
        near_tie_margin=0.25,
    )
    assert decision_greedy["timing_allowed"] is False
    assert decision_greedy["decision"] == "unresolved_large_margin_greedy_change"

    # A non-exact A vs B with deterministic repeats fails the fidelity test.
    nonexact_comparisons = [
        dict(
            row,
            relative_frobenius_error=0.0005 if row["comparison"] == "A_vs_B" else row["relative_frobenius_error"],
            exact_equal_raw_logits=False if row["comparison"] == "A_vs_B" else row["exact_equal_raw_logits"],
        )
        for row in comparisons
    ]
    decision_fidelity = h4d.evaluate_variant_decision(
        spec=spec,
        all_cases=cases,
        all_comparisons=nonexact_comparisons,
        all_fp32_rows=fp32_rows,
        condition_restoration={spec["condition_id"]: {"verified": True}},
        rel_tol=0.02,
        max_abs_tol=0.75,
        near_tie_margin=0.25,
    )
    assert decision_fidelity["timing_allowed"] is False
    assert decision_fidelity["decision"] == "unresolved_A_B_fidelity_failure"


def test_cache_snapshot_and_dtype_promotion_helpers() -> None:
    torch = pytest.importorskip("torch")

    class _Layer:
        def __init__(self, key, value):
            self.keys = key
            self.values = value

        def get_seq_length(self):
            return int(self.keys.shape[-2])

    class _Cache:
        def __init__(self, key, value):
            self.layers = [_Layer(key, value), _Layer(key, value)]

        def get_seq_length(self, layer_idx=0):
            return self.layers[layer_idx].get_seq_length()

    key = torch.ones(1, 2, 3, 4)
    value = torch.ones(1, 2, 3, 4) * 2
    cache = _Cache(key, value)
    assert cd.get_cache_lengths_per_layer(cache) == [3, 3]
    assert cd.get_cache_length(cache) == 3
    snapshot = cd.make_immutable_cache_snapshot(cache)
    assert isinstance(snapshot, cd.ImmutableCacheSnapshot)
    before = (cache.layers[0].keys.clone(), cache.layers[0].values.clone())
    new_key, new_value = snapshot.update(torch.zeros(1, 2, 1, 4), torch.zeros(1, 2, 1, 4), layer_idx=0)
    assert tuple(new_key.shape) == (1, 2, 4, 4)
    assert tuple(new_value.shape) == (1, 2, 4, 4)
    assert torch.equal(cache.layers[0].keys, before[0])
    assert torch.equal(cache.layers[0].values, before[1])
    snap_kwargs = cd.snapshot_cache_kwargs({"layer_past": cache, "other": 1})
    assert isinstance(snap_kwargs["layer_past"], cd.ImmutableCacheSnapshot)
    assert snap_kwargs["other"] == 1

    # Dtype promotion/restoration includes FactoredLinear.bias (plain tensor attr).
    weight_a = torch.ones(2, 4, dtype=torch.bfloat16)
    weight_b = torch.ones(3, 2, dtype=torch.bfloat16)
    bias = torch.ones(3, dtype=torch.bfloat16)
    factored = fm.make_factored_linear(
        weight_a,
        weight_b,
        bias,
        layer_index=0,
        method="truncated_svd",
        rank=2,
    )
    module = torch.nn.Sequential(factored)
    hub = SimpleNamespace(parameters=lambda: [], buffers=lambda: [])
    # Wrap directly as a named module model-like object for audit/promote.
    model = torch.nn.Module()
    model.add_module("layer", module)
    promoted = cd.promote_model_floating_dtype(model, torch.float32)
    assert promoted["audit"]["all_floating_float32"] is True
    assert factored.bias.dtype == torch.float32
    assert factored.weight_a.dtype == torch.float32
    assert factored.weight_b.dtype == torch.float32
    with torch.inference_mode():
        out = factored(torch.ones(1, 4, dtype=torch.float32))
    assert out.dtype == torch.float32
    restored = cd.promote_model_floating_dtype(model, torch.bfloat16)
    assert restored["audit"]["all_floating_bfloat16"] is True
    assert factored.bias.dtype == torch.bfloat16


def test_shifted_position_verification_is_detected() -> None:
    torch = pytest.importorskip("torch")
    batch_size, q_len, kv_len = 1, 4, 4
    allowed = torch.tril(torch.ones(batch_size, 1, q_len, kv_len, dtype=torch.bool))
    mask = torch.where(
        allowed,
        torch.zeros((), dtype=torch.float32),
        torch.tensor(torch.finfo(torch.float32).min, dtype=torch.float32),
    )
    # Observed positions shifted by +1 should fail expected 0..3.
    record = {
        "positions": torch.arange(1, 5).unsqueeze(0),
        "mask_shape": tuple(mask.shape),
        "mask_ndim": 4,
        "mask_allowed_counts": allowed.to(torch.int64).sum(dim=-1),
    }
    verification = h4d._verify_position_and_mask(
        record=record,
        expected_positions=[0, 1, 2, 3],
        expected_q_len=4,
        expected_kv_len=4,
        expected_2d_mask_shape=(1, 4),
        batch_size=1,
        torch=torch,
    )
    assert verification["positions_ok"] is False
    assert verification["mask_ok"] is True
    assert verification["mask_allowed_counts_ok"] is True
    # A mask with wrong causal visibility is also detected.
    shifted_allowed = torch.tensor(
        [[[[True, True, False, False], [True, True, True, False], [True, True, True, True], [True, True, True, True]]]],
        dtype=torch.bool,
    )
    bad_mask = torch.where(
        shifted_allowed,
        torch.zeros((), dtype=torch.float32),
        torch.tensor(torch.finfo(torch.float32).min, dtype=torch.float32),
    )
    bad_record = {
        "positions": torch.arange(4).unsqueeze(0),
        "mask_shape": tuple(bad_mask.shape),
        "mask_ndim": 4,
        "mask_allowed_counts": shifted_allowed.to(torch.int64).sum(dim=-1),
    }
    bad_verification = h4d._verify_position_and_mask(
        record=bad_record,
        expected_positions=[0, 1, 2, 3],
        expected_q_len=4,
        expected_kv_len=4,
        expected_2d_mask_shape=(1, 4),
        batch_size=1,
        torch=torch,
    )
    assert bad_verification["positions_ok"] is True
    assert bad_verification["mask_ok"] is False
    assert bad_verification["mask_allowed_counts_ok"] is False

def test_dtype_preserving_promotion_keeps_original_fp32_buffers() -> None:
    torch = pytest.importorskip("torch")

    class _Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
            self.register_buffer("rope_inv_freq", torch.ones(2, dtype=torch.float32))

    model = _Tiny()
    original = cd.record_floating_dtypes(model)
    assert original["param:weight"] == torch.bfloat16
    assert original["buffer:rope_inv_freq"] == torch.float32
    promo = cd.promote_bf16_tensors_to_float32(model, original)
    assert promo["audit"]["all_floating_float32"] is True
    assert promo["audit"]["bf16_floating_tensor_count"] == 0
    assert model.weight.dtype == torch.float32
    assert model.rope_inv_freq.dtype == torch.float32
    restored = cd.restore_floating_dtypes_from_map(model, original)
    assert restored["audit"]["floating_tensor_counts"] == {"torch.bfloat16": 1, "torch.float32": 1}
    assert model.weight.dtype == torch.bfloat16
    assert model.rope_inv_freq.dtype == torch.float32
    assert cd.dtype_map_matches(model, original) is True
