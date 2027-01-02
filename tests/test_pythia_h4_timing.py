"""Offline focused tests for the M2.6 Pythia-1B H4 timing pilot."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from efficient_deep_learning import pythia_full_model as fm
from efficient_deep_learning import pythia_h4_timing as h4
from efficient_deep_learning import pythia_layers as pl
from efficient_deep_learning import pythia_projection as pp
from efficient_deep_learning import pythia_validation_sensitivity as sv

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pythia_h4_timing.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _TinyCachedLayer:
    pass


def _make_tiny_cached_lm(k=8, n=12, layers=3, vocab=17, seed=123, dtype=None):
    torch = pytest.importorskip("torch")
    dtype = torch.float32 if dtype is None else dtype

    class _TinyDynamicLayer:
        def __init__(self) -> None:
            self.keys = None
            self.values = None

        def get_seq_length(self) -> int:
            if self.keys is None or self.keys.numel() == 0:
                return 0
            return int(self.keys.shape[-2])

        def update(self, key_states, value_states, layer_idx=None, *args, **kwargs):
            if self.keys is None:
                self.keys = key_states
                self.values = value_states
            else:
                self.keys = torch.cat([self.keys, key_states], dim=-2)
                self.values = torch.cat([self.values, value_states], dim=-2)
            return self.keys, self.values

    class _TinyDynamicCache:
        def __init__(self, num_layers: int) -> None:
            self.layers = [_TinyDynamicLayer() for _ in range(int(num_layers))]

        def __len__(self) -> int:
            return len(self.layers)

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.layers[int(layer_idx)].get_seq_length()

        def get_mask_sizes(self, query_length: int, layer_idx: int = 0):
            return self.get_seq_length(layer_idx) + int(query_length), 0

        def update(self, key_states, value_states, layer_idx=None, *args, **kwargs):
            idx = 0 if layer_idx is None else int(layer_idx)
            return self.layers[idx].update(key_states, value_states, idx)

        def __iter__(self):
            for layer in self.layers:
                yield layer.keys, layer.values, None

    class _MLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense_h_to_4h = torch.nn.Linear(k, n, bias=True)
            self.dense_4h_to_h = torch.nn.Linear(n, k, bias=True)

        def forward(self, x):
            return self.dense_4h_to_h(
                torch.nn.functional.gelu(self.dense_h_to_4h(x))
            )

    class _AttnMLP(torch.nn.Module):
        def __init__(self, layer_index: int) -> None:
            super().__init__()
            self.layer_index = int(layer_index)
            self.norm1 = torch.nn.LayerNorm(k)
            self.q = torch.nn.Linear(k, k, bias=True)
            self.key = torch.nn.Linear(k, k, bias=True)
            self.val = torch.nn.Linear(k, k, bias=True)
            self.out = torch.nn.Linear(k, k, bias=True)
            self.norm2 = torch.nn.LayerNorm(k)
            self.mlp = _MLP()

        def forward(
            self,
            hidden_states=None,
            attention_mask=None,
            position_ids=None,
            layer_past=None,
            use_cache=False,
            output_attentions=False,
            **kwargs,
        ):
            if hidden_states is None:
                hidden_states = kwargs.get("hidden_states")
            residual = hidden_states
            x = self.norm1(hidden_states)
            q = self.q(x)
            kk = self.key(x)
            vv = self.val(x)
            if layer_past is not None:
                kk, vv = layer_past.update(kk, vv, self.layer_index)
            attn_weights = torch.matmul(q, kk.transpose(-1, -2)) / math.sqrt(k)
            if attention_mask is not None:
                mask = attention_mask
                if mask.ndim == 4:
                    mask = mask[:, 0, :, :]
                if mask.dtype == torch.bool:
                    attn_weights = attn_weights.masked_fill(~mask, -1e9)
                else:
                    attn_weights = attn_weights + mask.to(attn_weights.dtype)
            attn_probs = torch.softmax(attn_weights.float(), dim=-1).to(q.dtype)
            attn_out = self.out(torch.matmul(attn_probs, vv))
            hidden_states = residual + attn_out
            residual2 = hidden_states
            hidden_states = residual2 + self.mlp(self.norm2(hidden_states))
            if output_attentions:
                return hidden_states, attn_probs
            return hidden_states

    class _Backbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_in = torch.nn.Embedding(vocab, k)
            self.layers = torch.nn.ModuleList([_AttnMLP(i) for i in range(layers)])
            self.final_layer_norm = torch.nn.LayerNorm(k)

        def forward(
            self,
            input_ids,
            attention_mask=None,
            position_ids=None,
            cache=None,
            use_cache=False,
            **kwargs,
        ):
            hidden = self.embed_in(input_ids)
            batch_size, seq_len, _ = hidden.shape
            if use_cache and cache is None:
                cache = _TinyDynamicCache(len(self.layers))
            past_len = cache.get_seq_length() if cache is not None else 0
            if position_ids is None:
                position_ids = (
                    torch.arange(seq_len, device=hidden.device) + past_len
                ).unsqueeze(0)
            kv_total = past_len + seq_len
            q_positions = position_ids.view(1, -1)
            kv_positions = torch.arange(kv_total, device=hidden.device).view(1, -1)
            allowed = kv_positions.unsqueeze(1) <= q_positions.unsqueeze(-1)
            # allowed shape [1, q_len, kv_total] -> [B,1,q,kv]
            allowed = allowed.unsqueeze(0).expand(batch_size, 1, seq_len, kv_total)
            if attention_mask is not None and attention_mask.ndim == 2:
                padding = attention_mask.to(torch.bool).view(batch_size, 1, 1, kv_total)
                allowed = allowed & padding
            min_dtype = torch.finfo(hidden.dtype).min
            causal_mask = torch.where(
                allowed,
                torch.zeros((), dtype=hidden.dtype, device=hidden.device),
                torch.tensor(min_dtype, dtype=hidden.dtype, device=hidden.device),
            )
            for layer in self.layers:
                hidden = layer(
                    hidden,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    layer_past=cache,
                    use_cache=use_cache,
                )
            hidden = self.final_layer_norm(hidden)
            return SimpleNamespace(
                last_hidden_state=hidden,
                cache=cache if use_cache else None,
            )

    class _CausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gpt_neox = _Backbone()
            self.embed_out = torch.nn.Linear(k, vocab, bias=False)
            self.config = SimpleNamespace(
                hidden_size=k,
                intermediate_size=n,
                num_hidden_layers=layers,
                vocab_size=vocab,
                tie_word_embeddings=False,
                _attn_implementation="eager",
            )

        def get_output_embeddings(self):
            return self.embed_out

        def _new_native_cache(self):
            return _TinyDynamicCache(layers)

        def forward(
            self,
            input_ids,
            attention_mask=None,
            position_ids=None,
            cache=None,
            use_cache=False,
            logits_to_keep=0,
            **kwargs,
        ):
            output = self.gpt_neox(
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
            )
            hidden = output.last_hidden_state
            if isinstance(logits_to_keep, int) and logits_to_keep > 0:
                hidden = hidden[:, -int(logits_to_keep) :, :]
            logits = self.embed_out(hidden)
            return SimpleNamespace(logits=logits, cache=output.cache)

    model = _CausalLM()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.copy_(
                    torch.randn(module.weight.shape, generator=gen, dtype=torch.float32) * 0.2
                )
                if module.bias is not None:
                    module.bias.copy_(
                        torch.randn(module.bias.shape, generator=gen, dtype=torch.float32) * 0.05
                    )
            elif isinstance(module, torch.nn.Embedding):
                module.weight.copy_(
                    torch.randn(module.weight.shape, generator=gen, dtype=torch.float32) * 0.2
                )
    model = model.to(dtype=dtype)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model

class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        if not text.strip():
            return []
        return [int(part[1:]) for part in text.split()]

    def decode(self, tokens, skip_special_tokens=False):
        return " ".join(f"t{int(t)}" for t in tokens)

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            torch = pytest.importorskip("torch")
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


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
        train_rows=8,
        train_window_tokens=4,
        seed=17,
        alpha=0.02,
        methods=("truncated_svd", "activation_aware_svd"),
        ranks=(2, 4),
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
    defaults.update(overrides)
    return fm.full_model_config(**defaults)


def _tiny_timing_config(**overrides):
    base_overrides = overrides.pop("base", {})
    defaults = dict(
        prompt_length=128,
        generated_tokens=64,
        batches=(1, 8),
        prompt_article_count=9,
        prompt_start_offset=0,
        prefix_positions=(8, 32, 64, 128),
        target_blocks=1,
        target_request_sets=1,
        local_observations=4,
        local_blocks=2,
        block_observations=4,
        block_blocks=2,
        f_runs_per_batch=1,
        text_path_blocks=1,
        max_total_seconds=900,
        safety_margin_seconds=90,
        near_tie_logit_margin=0.25,
        correctness_rel_frobenius_tol=2e-2,
        correctness_max_abs_tol=0.75,
        partial_layers=(0,),
        decode_capture_prefix_tokens=159,
    )
    defaults.update(overrides)
    return h4.H4TimingConfig(base=_tiny_base(**base_overrides), **defaults)


def test_condition_grid_six_and_selected_label() -> None:
    config = _tiny_timing_config()
    specs = h4.condition_specs(config)
    assert len(specs) == 6
    ids = [s["condition_id"] for s in specs]
    assert ids == [
        "dense",
        "activation_aware_svd_r2",
        "truncated_svd_r2",
        "activation_aware_svd_r4",
        "truncated_svd_r4",
        "activation_aware_svd_r4_layers0_0",
    ]
    assert specs[-1]["selected_on_validation"] is True
    assert specs[-1]["replaced_layers"] == (0,)
    assert all(s["selected_on_validation"] is False for s in specs[:-1])
    production = h4.default_h4_timing_config()
    prod_specs = h4.condition_specs(production)
    assert [s["condition_id"] for s in prod_specs] == [
        "dense",
        "activation_aware_svd_r1024",
        "truncated_svd_r1024",
        "activation_aware_svd_r1536",
        "truncated_svd_r1536",
        "activation_aware_svd_r1536_layers0_7",
    ]
    savings = {
        s["condition_id"]: h4.static_weight_savings(production, s)["static_bf16_savings_mib"]
        for s in prod_specs
    }
    assert savings["dense"] == pytest.approx(0.0)
    assert savings["activation_aware_svd_r1024"] == pytest.approx(192.0)
    assert savings["truncated_svd_r1024"] == pytest.approx(192.0)
    assert savings["activation_aware_svd_r1536"] == pytest.approx(32.0)
    assert savings["activation_aware_svd_r1536_layers0_7"] == pytest.approx(16.0)


def test_amdahl_arithmetic_and_prediction_table() -> None:
    assert h4.compute_amdahl_speedup(0.0, 2.0) == pytest.approx(1.0)
    assert h4.compute_amdahl_speedup(1.0, 2.0) == pytest.approx(2.0)
    assert h4.compute_amdahl_speedup(0.2, 2.0) == pytest.approx(1.0 / (0.8 + 0.1))
    with pytest.raises(ValueError):
        h4.compute_amdahl_speedup(1.1, 2.0)
    with pytest.raises(ValueError):
        h4.compute_amdahl_speedup(0.2, 0.0)
    config = _tiny_timing_config()
    clean = {
        1: {"ttft_seconds": 0.1, "decode_total_seconds": 0.8},
        8: {"ttft_seconds": 0.2, "decode_total_seconds": 1.0},
    }
    f_values = {
        "1": {
            "prefill": {"f_all_layers": 0.25, "f_layers0_0": 0.10},
            "decode": {"f_all_layers": 0.15, "f_layers0_0": 0.05},
        },
        "8": {
            "prefill": {"f_all_layers": 0.30, "f_layers0_0": 0.12},
            "decode": {"f_all_layers": 0.20, "f_layers0_0": 0.08},
        },
    }
    # Synthetic local summaries: ratio of sums per condition/batch/phase/group.
    local_summary = {}
    for cid in [
        "activation_aware_svd_r2",
        "truncated_svd_r2",
        "activation_aware_svd_r4",
        "truncated_svd_r4",
    ]:
        local_summary[cid] = {}
        for b in (1, 8):
            sp = 1.1 if "activation" in cid else 0.9
            local_summary[cid][str(b)] = {
                "prefill": {
                    "layers0_0": {"dense_seconds_sum": 100.0, "factored_seconds_sum": 100.0 / sp},
                    "layers1_2": {"dense_seconds_sum": 100.0, "factored_seconds_sum": 100.0 / sp},
                },
                "decode": {
                    "layers0_0": {"dense_seconds_sum": 50.0, "factored_seconds_sum": 50.0 / sp},
                    "layers1_2": {"dense_seconds_sum": 50.0, "factored_seconds_sum": 50.0 / sp},
                },
            }
    predictions = h4.compute_h4_predictions(
        config=config,
        clean_dense_phase=clean,
        f_values=f_values,
        local_replay_summary=local_summary,
    )
    phase_rows = predictions["phase_predictions"]
    request_rows = predictions["request_predictions"]
    assert len(phase_rows) == 6 * 2 * 2
    assert len(request_rows) == 6 * 2
    dense_phase = next(
        row
        for row in phase_rows
        if row["condition_id"] == "dense" and row["batch_size"] == 1 and row["phase"] == "prefill"
    )
    assert dense_phase["S_pred_amdahl"] == pytest.approx(1.0)
    partial_phase = next(
        row
        for row in phase_rows
        if row["condition_id"] == "activation_aware_svd_r4_layers0_0"
        and row["batch_size"] == 1
        and row["phase"] == "prefill"
    )
    assert partial_phase["f_dense_fraction"] == pytest.approx(0.10)
    assert partial_phase["S_local_replay"] == pytest.approx(1.1)
    assert partial_phase["S_pred_amdahl"] == pytest.approx(1.0 / (0.9 + 0.1 / 1.1))
    # Combining phase predictions adds predicted durations, not averaging ratios.
    partial_request = next(
        row
        for row in request_rows
        if row["condition_id"] == "activation_aware_svd_r4_layers0_0"
        and row["batch_size"] == 1
    )
    expected_prefill = 0.1 / partial_phase["S_pred_amdahl"]
    partial_phase_decode = next(
        row
        for row in phase_rows
        if row["condition_id"] == "activation_aware_svd_r4_layers0_0"
        and row["batch_size"] == 1
        and row["phase"] == "decode"
    )
    expected_decode = 0.8 / partial_phase_decode["S_pred_amdahl"]
    assert partial_request["predicted_request_seconds"] == pytest.approx(
        expected_prefill + expected_decode
    )
    assert partial_request["predicted_request_speedup"] == pytest.approx(
        (0.1 + 0.8) / (expected_prefill + expected_decode)
    )


def test_choose_request_plan_symmetric_and_independent_of_wins() -> None:
    config = _tiny_timing_config(
        target_blocks=5,
        target_request_sets=5,
        text_path_blocks=5,
        prompt_article_count=45,
    )
    # Fits comfortably.
    plan = h4.choose_request_plan(
        warmup_times_by_batch={1: 0.2, 8: 0.3}, elapsed_seconds=100.0, config=config
    )
    assert plan["blocks"] == 5 and plan["request_sets_per_block"] == 5
    assert plan["symmetric_reduction_applied"] is False
    assert plan["independent_of_method_wins"] is True
    # Tight budget reduces blocks and sets symmetrically.
    tight = h4.choose_request_plan(
        warmup_times_by_batch={1: 3.0, 8: 3.0}, elapsed_seconds=500.0, config=config
    )
    assert tight["blocks"] == tight["request_sets_per_block"]
    assert tight["blocks"] < 5
    assert tight["symmetric_reduction_applied"] is True
    # Too tight is flagged infeasible rather than silently overrunning.
    infeasible = h4.choose_request_plan(
        warmup_times_by_batch={1: 200.0, 8: 200.0}, elapsed_seconds=800.0, config=config
    )
    assert infeasible["feasible"] is False


def test_cached_fixture_generation_cache_reset_lengths_last_token_and_correctness() -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_timing_config()
    model = _make_tiny_cached_lm()
    backbone, _ = fm.get_backbone(model)
    head, _ = fm.get_lm_head(model)
    gen = torch.Generator().manual_seed(7)
    prompt = torch.randint(1, 17, (1, 128), generator=gen, dtype=torch.long)
    result = h4.generate_greedy_request(
        model=model,
        config=config,
        prompt_tokens=prompt,
        device="cpu",
        collect_tokens=True,
    )
    assert result["prompt_tokens"] == 128
    assert result["generated_tokens"] == 64
    assert result["decode_steps_after_first_token"] == 63
    assert tuple(result["generated_token_ids"].shape) == (1, 64)
    assert result["fresh_cache_started"] is True
    assert result["early_stop_enabled"] is False
    assert result["final_cache_length"] == 128 + 63
    assert result["cache_type"] == "_TinyDynamicCache"
    second = h4.generate_greedy_request(
        model=model,
        config=config,
        prompt_tokens=prompt,
        device="cpu",
        collect_tokens=False,
    )
    assert second["final_cache_length"] == 191
    assert second["fresh_cache_started"] is True
    # Last-token head projection only produces [B,1,V].
    with torch.inference_mode():
        hidden, past = h4.call_backbone_cached(
            backbone, prompt, torch.ones_like(prompt), None, use_cache=True
        )
        logits = h4.last_token_logits(head, hidden, torch)
        assert tuple(logits.shape) == (1, 1, 17)
        assert h4.get_cache_length(past) == 128
    # Fresh full-prefix logits vs cached step logits for several prefix positions.
    check = h4.cached_next_token_ok_check(
        model=model,
        config=config,
        prompt_tokens=prompt,
        prefix_length=32,
        device="cpu",
    )
    assert check["passed_logits_tolerance"] is True
    assert check["prefill_cache_length"] == 31
    assert check["relative_frobenius_error"] < 1e-6
    assert check["max_abs_error"] < 1e-5
    assert check["greedy_mismatch_count"] == 0
    # Batch 8 cached/fresh check.
    prompt8 = torch.randint(1, 17, (8, 128), generator=gen, dtype=torch.long)
    check8 = h4.cached_next_token_ok_check(
        model=model,
        config=config,
        prompt_tokens=prompt8,
        prefix_length=128,
        device="cpu",
    )
    assert check8["passed_logits_tolerance"] is True
    assert check8["sequences"] == 8
    assert check8["prefill_cache_length"] == 127


def test_raw_data_analysis_pairing_bootstrap_blocks_and_spread() -> None:
    condition_ids = [
        "dense",
        "activation_aware_svd_r1024",
        "truncated_svd_r1024",
        "activation_aware_svd_r1536",
        "truncated_svd_r1536",
        "activation_aware_svd_r1536_layers0_7",
    ]
    rows = []
    for batch in (1, 8):
        for block in range(5):
            for set_id in range(2):
                for cid_index, cid in enumerate(condition_ids):
                    base = 1.0 + 0.01 * block + 0.001 * set_id
                    speed = 1.0 if cid == "dense" else (1.08 if cid_index % 2 == 1 else 0.97)
                    wall = base / speed
                    rows.append(
                        {
                            "condition_id": cid,
                            "batch_size": batch,
                            "block_index": block,
                            "request_set_id": set_id,
                            "prompt_ids": f"p{set_id}",
                            "selected_on_validation": cid.endswith("layers0_7"),
                            "prompt_tokens": 128,
                            "generated_tokens": 64,
                            "decode_steps_after_first_token": 63,
                            "ttft_event_seconds": wall * 0.2 / 1.05,
                            "decode_per_token_event_seconds": wall * 0.8 / 63.0,
                            "request_event_seconds": wall,
                            "wall_request_seconds": wall,
                            "output_tokens_per_second_wall": batch * 64 / wall,
                            "output_tokens_per_second_event": batch * 64 / wall,
                            "attn_implementation": "eager",
                            "cache_type": "tuple",
                            "final_cache_length": 191,
                            "fresh_cache_started": True,
                            "early_stop_enabled": False,
                        }
                    )
    analysis = h4.analyze_request_rows(
        rows,
        condition_ids=condition_ids,
        resamples=300,
        seed=11,
    )
    assert analysis["pairing_valid"] is True
    summaries = {(r["condition_id"], r["batch_size"]): r for r in analysis["summaries"]}
    dense = summaries[("dense", 1)]
    assert dense["metrics"]["wall_request_seconds"]["ratio_of_sums_speedup"] == pytest.approx(1.0)
    variant = summaries[("activation_aware_svd_r1024", 1)]
    metric = variant["metrics"]["wall_request_seconds"]
    assert metric["ratio_of_sums_speedup"] == pytest.approx(1.08, rel=1e-3)
    assert len(metric["block_estimates"]) == 5
    assert metric["bootstrap_unit"] == "matched whole blocks"
    assert metric["ratio_of_sums_ci95_low"] <= metric["ratio_of_sums_speedup"] <= metric["ratio_of_sums_ci95_high"]
    # Local microbenchmark analysis: paired ratios, block estimates, spread flag, block bootstrap.
    local_rows = []
    for block in range(5):
        for obs in range(4):
            dense_t = 1.0 + 0.001 * block
            factored_t = dense_t / (1.10 if block < 4 else 1.00)
            local_rows.append(
                {
                    "condition_id": "activation_aware_svd_r1024",
                    "phase": "prefill",
                    "batch_size": 1,
                    "group_id": "layers0_7",
                    "block_index": block,
                    "observation_index": obs,
                    "pair_order": "dense_first" if obs % 2 == 0 else "factored_first",
                    "group_size": 2,
                    "dense_seconds": dense_t,
                    "factored_seconds": factored_t,
                    "timing_domain": "cuda_event_device_seconds",
                }
            )
    mb = h4.analyze_microbenchmark_rows(
        local_rows,
        group_fields=["condition_id", "phase", "batch_size", "group_id"],
        resamples=300,
        seed=11,
    )
    assert len(mb) == 1
    row = mb[0]
    assert row["blocks"] == 5
    assert len(row["block_estimates"]) == 5
    assert row["spread_above_5pct"] is True
    assert row["bootstrap_unit"] == "matched blocks"
    assert row["ratio_of_sums_speedup"] > 1.0
    assert row["ratio_of_sums_ci95_low"] <= row["ratio_of_sums_ci95_high"]
    assert row["pair_order_dense_first_count"] == 10
    assert row["pair_order_factored_first_count"] == 10
    # Pairing mutation is rejected.
    broken = [dict(r) for r in rows]
    broken = [r for r in broken if not (r["block_index"] == 0 and r["request_set_id"] == 0 and r["condition_id"] == "dense" and r["batch_size"] == 1)]
    with pytest.raises(ValueError, match="pairing errors"):
        h4.analyze_request_rows(broken, condition_ids=condition_ids, resamples=10)


def test_full_tiny_h4_pipeline_capture_replay_analysis_and_artifacts(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    config = _tiny_timing_config()
    model = _make_tiny_cached_lm(dtype=torch.bfloat16)
    target_infos = pl.locate_layer_modules(model, fm.projection_config_for_data(config.base))
    # Tiny validation articles: 9 articles, length 200 for prompts and decode prefix 159.
    validation_articles = [
        fm.ValidationArticle(
            article_index=i,
            article_id=f"v{i}",
            tokens=tuple(1 + ((i * 3 + j) % 16) for j in range(200)),
        )
        for i in range(9)
    ]
    prompts_tokens = [list(article.tokens[:128]) for article in validation_articles]
    prompt_selection = h4.select_validation_prompts(config, validation_articles)
    assert prompt_selection["metadata"]["prompt_article_count"] == 9
    # Two train windows of 4 tokens = 8 eligible rows (base train_rows=8).
    train_windows = [
        pl.TokenWindow(0, 0, 4, (1, 2, 3, 4), "t0") if hasattr(pl, "TokenWindow") else pp.TokenWindow(0, 0, 4, (1, 2, 3, 4), "t0"),
        pp.TokenWindow(1, 0, 4, (5, 6, 7, 8), "t1"),
    ]
    # pp has TokenWindow; pl imports pp so use pp.TokenWindow explicitly.
    train_windows = [
        pp.TokenWindow(0, 0, 4, (1, 2, 3, 4), "t0"),
        pp.TokenWindow(1, 0, 4, (5, 6, 7, 8), "t1"),
    ]
    train_batches = pp._build_batches(train_windows, window_tokens=4, pad_token_id=0, batch_windows=2)
    decode_prefixes = {
        b: torch.tensor([list(validation_articles[i].tokens[:159]) for i in range(b)], dtype=torch.long, device="cpu")
        for b in config.batches
    }
    decode_steps = {
        b: torch.tensor([[validation_articles[i].tokens[159]] for i in range(b)], dtype=torch.long, device="cpu")
        for b in config.batches
    }
    tokenizer = _TinyTokenizer()
    run_dir = tmp_path / "run"
    result = h4.run_h4_timing_pipeline(
        config=config,
        model=model,
        target_infos=target_infos,
        train_batches=train_batches,
        validation_articles=validation_articles,
        prompts_tokens=prompts_tokens,
        prompt_metadata=prompt_selection["metadata"],
        decode_prefixes_by_batch=decode_prefixes,
        decode_step_tokens_by_batch=decode_steps,
        tokenizer=tokenizer,
        data_metadata={"validation": {"remaining_article_count": 9, "zero_overlap": True}, "test_split_loaded": False},
        revisions={"synthetic": True},
        output_dir=run_dir,
        device="cpu",
        setup_timings={"synthetic_setup_seconds": 0.01},
        software={"torch": torch.__version__},
        native_cache_factory=lambda m: m._new_native_cache(),
        model_info={
            "total_parameters": 1,
            "head": {"vocab_size": 17},
            "attention_implementation": "eager",
            "attention_implementation_requested": "eager",
            "attention_fallback_reason": None,
        },
    )
    assert result["status"] == "completed"
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["counts"]["conditions"] == 6
    assert metadata["counts"]["requests"] == 6 * 1 * 1 * 2
    assert metadata["counts"]["validation_checks"] > 0
    assert metadata["checks_summary"]["all_passed"] is True
    assert metadata["predictions"]["predictions_saved_before_scored_compressed_timings"] is True
    assert metadata["request_plan"]["blocks"] == 1
    assert metadata["request_plan"]["request_sets_per_block"] == 1
    assert metadata["counts"]["local_replay_rows"] == 4 * 4 * 2 * 4
    assert metadata["counts"]["block_replay_rows"] == 2 * 4 * 4
    assert metadata["counts"]["text_path_rows"] == 6
    for name in (
        "predictions_phases.csv",
        "predictions_requests.csv",
        "predictions_manifest.json",
        "request_plan.json",
        "raw_local_replay.csv",
        "raw_block_replay.csv",
        "raw_requests.csv",
        "raw_correctness_checks.csv",
        "raw_text_path.csv",
        "metadata.json",
    ):
        assert (run_dir / name).is_file(), name
    assert not any(p.suffix in (".pt", ".pth", ".npy", ".bin") for p in run_dir.iterdir())
    analysis = h4.analyze_h4_timing_run(
        run_dir, resamples=80, seed=11, write_files=True
    )
    assert analysis["verified"] is True
    assert len(analysis["request_analysis"]["summaries"]) == 12
    assert len(analysis["prediction_comparison"]) == 6 * 2 * 2 + 6 * 2 * 2
    assert analysis["raw_counts"]["requests"] == 12
    assert (run_dir / "request_summary.csv").is_file()
    assert (run_dir / "analysis.json").is_file()
    # Pairing and prompt counts verified.
    for row in csv.DictReader((run_dir / "raw_requests.csv").open(newline="")):
        assert int(row["prompt_tokens"]) == 128
        assert int(row["generated_tokens"]) == 64
        assert int(row["decode_steps_after_first_token"]) == 63
    # No generated text or logits stored in returned files.
    all_text = " ".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in run_dir.iterdir()
        if p.suffix in (".json", ".csv")
    )
    assert "decoded_text" not in all_text or "decoded_text_returned" in all_text


def test_modal_h4_timing_entry_and_archive_roundtrip(tmp_path: Path) -> None:
    modal = pytest.importorskip("modal")
    module = _load_module("modal_a10_pythia_h4_timing_test", MODAL_SCRIPT)
    assert module.PILOT_GPU == "A10"
    assert module.PILOT_TIMEOUT_SECONDS == 900
    assert module.PILOT_MAX_CONTAINERS == 1
    assert module.PILOT_RETRIES == 0
    assert module.PILOT_EXPECTED_GPU_CAPABILITY == "8.6"
    assert module.EXPECTED_EXCLUSIONS == 8
    assert isinstance(module.run_a10_pythia_h4_timing, modal.Function)
    assert module.run_a10_pythia_h4_timing._spec_.gpus == "A10"
    assert callable(module.main)
    source = MODAL_SCRIPT.read_text(encoding="utf-8")
    for token in (
        "timeout=PILOT_TIMEOUT_SECONDS",
        "max_containers=PILOT_MAX_CONTAINERS",
        "retries=PILOT_RETRIES",
        "gpu=PILOT_GPU",
        "excluded_validation_article_ids=list(exclusions)",
        "load_validation_exclusions_from_m23_metadata",
        "analyze_h4_timing_run",
        "run_real_pythia_h4_timing",
    ):
        assert token in source
    assert "modal.Secret" not in source and "modal.Volume" not in source
    assert 'str(REPO_ROOT / "src")' in source
    assert 'str(REPO_ROOT / "artifacts")' not in source
    run_dir = tmp_path / "remote_run"
    run_dir.mkdir()
    (run_dir / "metadata.json").write_text('{"status":"completed"}', encoding="utf-8")
    (run_dir / "raw_requests.csv").write_text("condition_id,batch_size\ndense,1\n", encoding="utf-8")
    archive = module._archive_run_dir(run_dir)
    raw = __import__("base64").b64decode(archive["archive_b64"])
    import hashlib

    assert hashlib.sha256(raw).hexdigest() == archive["archive_sha256"]
    destination = tmp_path / "extracted"
    extracted = module._extract_archive_bytes(raw, destination)
    assert extracted["extracted_file_count"] == 2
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


def test_dry_run_plan_is_pure_and_pinned(tmp_path: Path) -> None:
    code = (
        "import sys; from efficient_deep_learning import pythia_h4_timing as h4; "
        "plan=h4.build_h4_dry_run_plan(); assert plan['condition_count']==6; "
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
    config = h4.default_h4_timing_config(
        excluded_validation_article_ids=h4.fm.load_validation_exclusions_from_m23_metadata(meta_path),
        expected_exclusions=8,
    )
    plan = h4.build_h4_dry_run_plan(config, m23_metadata_path=meta_path)
    assert plan["condition_count"] == 6
    assert plan["pinned_revisions"]["model"] == h4.PINNED_MODEL_REVISION
    assert plan["pinned_revisions"]["dataset"] == h4.PINNED_DATASET_REVISION
    assert plan["measurement_policy"]["prompt_length"] == 128
    assert plan["measurement_policy"]["generated_tokens"] == 64
    assert plan["measurement_policy"]["decode_steps_after_first_token"] == 63
    assert plan["workspace"]["bf16_factor_cache_mib"] == pytest.approx(1600.0)
    assert plan["proposed_remote_bounds"]["timeout_seconds"] == 900
    assert plan["proposed_remote_bounds"]["max_containers"] == 1
    assert plan["proposed_remote_bounds"]["retries"] == 0



def test_call_backbone_cached_supports_new_cache_parameter_alias() -> None:
    torch = pytest.importorskip("torch")

    class _FakeBackbone(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None, use_cache=False, cache=None):
            hidden = input_ids.to(torch.float32).unsqueeze(-1)
            new_cache = None
            if use_cache:
                if cache is None:
                    new_cache = (torch.ones(1, input_ids.shape[1], 2), torch.ones(1, input_ids.shape[1], 2))
                else:
                    new_cache = (torch.cat([cache[0], torch.ones(1, input_ids.shape[1], 2)], dim=1), torch.cat([cache[1], torch.ones(1, input_ids.shape[1], 2)], dim=1))
            return SimpleNamespace(last_hidden_state=hidden, cache=new_cache)

    backbone = _FakeBackbone()
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    hidden1, cache1 = h4.call_backbone_cached(backbone, ids, mask, None, use_cache=True)
    assert tuple(hidden1.shape) == (1, 3, 1)
    assert h4.get_cache_length(cache1) == 3
    hidden2, cache2 = h4.call_backbone_cached(
        backbone, torch.tensor([[4]]), torch.ones((1, 4), dtype=torch.long), cache1, use_cache=True
    )
    assert tuple(hidden2.shape) == (1, 1, 1)
    assert h4.get_cache_length(cache2) == 4
