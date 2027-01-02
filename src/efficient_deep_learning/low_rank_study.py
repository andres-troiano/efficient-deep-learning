"""Self-contained public study builder and evidence extractor.

The public study under ``results/low_rank_study/`` is built offline from a
small allowlisted set of anonymized public inputs.  The ``derive`` path is a
separate maintainer utility that extracts those allowlisted inputs from saved
run evidence; it is never used by ``build`` or ``verify``.

Public reproduction commands read only ``results/low_rank_study/data/`` and
public repository code.  No raw archives, logs, model weights, corpus text,
prompts, token IDs, hidden states or logits are needed or included.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from efficient_deep_learning import pythia_h4_timing as h4
from efficient_deep_learning import pythia_heldout as ph

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_SUBPATH = Path("results") / "low_rank_study"
DEFAULT_DATA_DIR = REPO_ROOT / RESULTS_SUBPATH / "data"
DEFAULT_RESULTS_DIR = REPO_ROOT / RESULTS_SUBPATH
DEFAULT_PNG_DIR = REPO_ROOT / "artifacts" / "figures"

CONDITION_ORDER = [
    "dense",
    "activation_aware_svd_r1024",
    "truncated_svd_r1024",
    "activation_aware_svd_r1536",
    "truncated_svd_r1536",
    "activation_aware_svd_r1536_layers0_7",
]
CONDITION_LABELS = {
    "dense": "Dense BF16",
    "activation_aware_svd_r1024": "Activation-aware SVD r=1024 (all 16 layers)",
    "truncated_svd_r1024": "Truncated SVD r=1024 (all 16 layers)",
    "activation_aware_svd_r1536": "Activation-aware SVD r=1536 (all 16 layers)",
    "truncated_svd_r1536": "Truncated SVD r=1536 (all 16 layers)",
    "activation_aware_svd_r1536_layers0_7": "Activation-aware SVD r=1536 (layers 0-7 only)",
}
CONDITION_SHORT_LABELS = {
    "dense": "Dense",
    "activation_aware_svd_r1024": "AA 1024",
    "truncated_svd_r1024": "T 1024",
    "activation_aware_svd_r1536": "AA 1536",
    "truncated_svd_r1536": "T 1536",
    "activation_aware_svd_r1536_layers0_7": "AA 1536 partial",
}
CONDITION_COLORS = {
    "dense": "#222222",
    "activation_aware_svd_r1024": "#0072B2",
    "truncated_svd_r1024": "#7B3294",
    "activation_aware_svd_r1536": "#E69F00",
    "truncated_svd_r1536": "#C0392B",
    "activation_aware_svd_r1536_layers0_7": "#009E73",
}

SENSITIVITY_CONDITION_ORDER = [
    "dense",
    "activation_aware_svd_r1024",
    "activation_aware_svd_r1280",
    "activation_aware_svd_r1536",
    "truncated_svd_r1536",
    "activation_aware_svd_r1024_alpha1e-4",
    "activation_aware_svd_r1280_alpha1e-4",
    "activation_aware_svd_r1536_alpha1e-4",
    "activation_aware_svd_r1024_alpha1e-2",
    "activation_aware_svd_r1280_alpha1e-2",
    "activation_aware_svd_r1536_alpha1e-2",
    "activation_aware_svd_r1024_layers0_7",
    "activation_aware_svd_r1280_layers0_7",
    "activation_aware_svd_r1536_layers0_7",
    "activation_aware_svd_r1024_layers8_15",
    "activation_aware_svd_r1280_layers8_15",
    "activation_aware_svd_r1536_layers8_15",
]

DENSE_CONDITION = "dense"
RELATIVE_PPL_TOLERANCE = 0.05
PERCENT_PPL_THRESHOLD = 5.0
SPEEDUP_TARGET = 1.05
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 2027

EXPECTED_TEST_ARTICLES = 62
EXPECTED_TEST_TARGETS = 287215
EXPECTED_VALIDATION_ARTICLES = 52
EXPECTED_VALIDATION_TARGETS = 185722
EXPECTED_SENSITIVITY_CONDITIONS = 17
EXPECTED_REQUEST_ROWS = 300
EXPECTED_REQUEST_BLOCKS = 5
EXPECTED_REQUEST_SETS_PER_BLOCK = 5
EXPECTED_REQUESTS_PER_CONDITION_BATCH = 25
EXPECTED_REPLAY_LOCAL_ROWS = 3200
EXPECTED_REPLAY_BLOCK_ROWS = 800
EXPECTED_TEXT_PATH_ROWS = 30
EXPECTED_WARMUP_ROWS = 24
EXPECTED_PROFILE_RUNS = 12
EXPECTED_MEMORY_PROBE_ROWS = 12
EXPECTED_FP32_CONTROLS = 6

# Saved summary CSV files carry about 12 significant digits (and NLL sums are
# printed to 6 decimal places).  Agreement is checked far below the reported
# precision: absolute 1e-8 + relative 1e-11 of the saved value.
REF_ABS_TOL = 1e-8
REF_REL_TOL = 1e-11

PUBLIC_DATA_FILES = [
    "study_provenance.json",
    "condition_metadata.csv",
    "heldout_test_per_article.csv",
    "saved_heldout_condition_summary.csv",
    "saved_heldout_contrasts.csv",
    "validation_per_article.csv",
    "saved_validation_summary.csv",
    "validation_sensitivity_conditions.csv",
    "local_projection_errors.csv",
    "matched_controls.csv",
    "propagated_deviation.csv",
    "generation_requests.csv",
    "generation_request_block_order.csv",
    "saved_generation_request_summary.csv",
    "generation_predictions_phases.csv",
    "generation_predictions_requests.csv",
    "saved_generation_prediction_comparison.csv",
    "saved_generation_compressed_errors.csv",
    "saved_generation_pooled_prediction_error.json",
    "generation_local_replay.csv",
    "generation_block_replay.csv",
    "saved_generation_local_replay_combined.csv",
    "saved_generation_block_replay_summary.csv",
    "generation_text_path.csv",
    "generation_warmup_requests.csv",
    "generation_request_plan.json",
    "generation_profile_runs.csv",
    "saved_generation_profiling_summary.json",
    "generation_dense_clean_baseline.csv",
    "generation_memory_probe.csv",
    "saved_generation_memory_summary.json",
    "generation_bf16_diagnostics_summary.csv",
    "generation_fp32_controls.csv",
    "generation_diagnostics_context.json",
]


# ---------------------------------------------------------------------------
# Basic CSV/JSON helpers
# ---------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value {value!r}")
        return repr(float(value))
    if isinstance(value, (list, tuple)):
        return ";".join(_format_cell(item) for item in value)
    return str(value)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _format_cell(row.get(field, "")) for field in fieldnames})


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")


def _as_float(value: Any) -> float:
    return float(str(value).strip())


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"not a boolean: {value!r}")


def _source_rows(path: Path, columns: Sequence[str], *, expected_rows: int | None = None) -> list[dict[str, str]]:
    rows = _read_csv(path)
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(f"{path.name}: expected {expected_rows} rows, found {len(rows)}")
    if rows:
        missing = [column for column in columns if column not in rows[0]]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
    return [{column: row[column] for column in columns} for row in rows]


def _copy_allowlisted(
    source: Path,
    destination: Path,
    columns: Sequence[str],
    *,
    expected_rows: int | None = None,
    rename: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    rows = _source_rows(source, columns, expected_rows=expected_rows)
    if rename:
        rows = [{rename.get(key, key): value for key, value in row.items()} for row in rows]
    _write_csv(destination, list(rows[0].keys()) if rows else list(columns), rows)
    return rows


# ---------------------------------------------------------------------------
# Private extraction (maintainer utility, separate from public build)
# ---------------------------------------------------------------------------


def extract_public_inputs(
    *,
    output_data_dir: Path | str,
    m24_run_dir: Path | str,
    m25_run_dir: Path | str,
    m26_run_dir: Path | str,
    m27_run_dir: Path | str,
) -> dict[str, Any]:
    """Extract allowlisted anonymized public inputs from saved run evidence.

    This maintainer path is intentionally separate from the public ``build``
    and ``verify`` commands.  It copies only explicit columns from saved compact
    evidence and writes curated provenance; it never writes run IDs, paths,
    account details, timestamps, raw logs, text, token IDs, weights or logits.
    """
    out = Path(output_data_dir)
    out.mkdir(parents=True, exist_ok=True)
    m24 = Path(m24_run_dir)
    m25 = Path(m25_run_dir)
    m26 = Path(m26_run_dir)
    m27 = Path(m27_run_dir)

    counts: dict[str, int] = {}

    # 1. Provenance (curated from saved metadata; no run IDs/timestamps/paths).
    m24_md = json.loads((m24 / "metadata.json").read_text())
    m26_md = json.loads((m26 / "metadata.json").read_text())
    m27_md = json.loads((m27 / "metadata.json").read_text())
    for metadata in (m24_md, m26_md, m27_md):
        revisions = metadata["revisions"]
        assert revisions["model"]["resolved_revision"] == "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
        assert revisions["dataset"]["resolved_revision"] == "b08601e04326c79dfdd32d625aee71d232d685c3"
    assert m27_md["status"] == "completed"
    provenance = {
        "schema_version": 1,
        "title": "When Does Low-Rank Compression Accelerate Transformer Inference?",
        "description": "First self-contained study of low-rank MLP expansion factorization on Pythia-1B: projection latency prediction, full-model held-out quality, synchronized request timing and where local projection gains disappear.",
        "upstreams": {
            "model": {
                "name": "EleutherAI/pythia-1b",
                "revision": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
                "declared_license": "Apache-2.0 (as declared by the upstream checkpoint)",
                "attribution": "Pythia-1B by EleutherAI; model weights are not redistributed here.",
            },
            "tokenizer": {
                "name": "EleutherAI/pythia-1b",
                "revision": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
            },
            "dataset": {
                "name": "Salesforce/wikitext",
                "config": "wikitext-2-raw-v1",
                "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
                "license": "CC BY-SA 3.0 (upstream dataset)",
                "attribution": "WikiText-2 Raw by Salesforce; no corpus text, prompts or token IDs are bundled here.",
            },
        },
        "software": {
            "python": m26_md["software"]["python"],
            "torch": m26_md["software"]["torch"],
            "transformers": m26_md["software"]["transformers"],
            "datasets": m26_md["software"]["datasets"],
            "cuda": "13.2",
            "cudnn": "92801",
            "model_class": "GPTNeoXForCausalLM",
        },
        "device": {
            "gpu": "NVIDIA A10",
            "compute_capability": "8.6",
            "memory_gib": 23.7,
            "multiprocessors": 72,
            "native_bfloat16": True,
            "scope_note": "Single A10 device run per study stage; no cross-device or run-to-run replication.",
        },
        "precision": {
            "model_parameters": "bfloat16",
            "lm_head": "bfloat16",
            "factors": "bfloat16",
            "factor_construction": "float32",
            "test_log_probabilities": "float32",
            "test_nll_accumulation": "float64",
            "attention_backend_test_teacher_forcing": m27_md["precision"]["attention_backend_actual"],
            "attention_backend_generation_timing": m26_md["software"]["attn_implementation_achieved"],
            "attention_backend_note": "The held-out test path reused the earlier full-model loader without an attention override and recorded sdpa at runtime; the earlier loader metadata did not record a backend. Generation timing used eager attention with a K/V cache. Quality and timing were therefore not collected under one matched attention backend.",
            "cache_type": "DynamicCache",
            "torch_num_threads": 2,
            "torch_num_interop_threads": 1,
            "float32_matmul_precision": "highest",
            "tf32_matmul": False,
            "tf32_cudnn": False,
        },
        "model_geometry": {
            "layers": 16,
            "hidden_size": 2048,
            "mlp_expansion": 8192,
            "in_features": 2048,
            "out_features": 8192,
            "dtype_bytes": 2,
            "vocabulary_size": 50304,
            "total_parameters": 1011781632,
            "total_parameter_bytes": 2023563264,
            "total_parameter_mib": 1929.8203125,
            "replaced_module": "gpt_neox.layers.i.mlp.dense_h_to_4h",
        },
        "compression_definition": {
            "methods": ["truncated_svd", "activation_aware_svd"],
            "alpha": 0.001,
            "lambda_rule": "lambda_l = alpha * trace(C_l) / 2048",
            "calibration": "train-only uncentered second moment C_l = X_l^T X_l / n; 32,768 eligible positions from 70 windows touching 63 train articles; window 512, seed 2027; 18 batches; one shared dense pass per batch; no validation or test inputs in calibration or fitting.",
            "factor_construction": "one FP32 economy SVD of W and one of R W per layer (32 SVDs); reused across ranks 1024/1536 and layer subsets; BF16 factors cached during evaluation; no dense weight reconstruction during compressed inference.",
            "forward_map": "Y = (X A^T) B^T + b using two BF16 linear maps with no intermediate activation; original bias applied only after the second map; original GELU, attention, residuals and LM head unchanged; each variant propagates its own hidden states.",
            "static_savings_note": "Static BF16 matrix bytes actually replaced; unchanged biases excluded; not an allocator peak, deployment memory or measured latency.",
        },
        "quality_evaluation": {
            "primary_split": "WikiText-2 Raw test; explicit test Parquet only; validation split not loaded during test scoring.",
            "test_articles": 62,
            "test_tokenized_tokens": 287277,
            "test_eligible_targets": 287215,
            "test_windows": 532,
            "test_article_length_min": 31,
            "test_article_length_max": 16247,
            "test_article_length_mean": 4633.5,
            "test_parquet_rows": 4358,
            "windowing": "1024-token windows, stride 512, no cross-article context; padding masked by position; each eligible next token scored once; max(article_length - 1, 0) targets per article.",
            "scoring": "Teacher forcing over the full vocabulary; FP32 log probabilities; FP64 NLL sums; token-weighted ratios of sums; all 62 articles included with no outcome or length exclusion.",
            "bootstrap": "5,000 paired whole-article resamples, seed 2027, same article draws across all six conditions; ratios of sums recomputed within each draw; 95% percentile intervals describe article-level uncertainty only, not run or hardware uncertainty.",
            "validation_articles": 52,
            "validation_pool_articles": 60,
            "validation_pool_tokens": 251245,
            "validation_excluded_articles": 8,
            "validation_excluded_tokens": 65471,
            "validation_tokens": 185774,
            "validation_eligible_targets": 185722,
            "validation_windows": 338,
            "exploratory_selection_note": "The blocks 0-7 rank 1536 candidate was selected by screening a reused validation set. Its held-out test result is an exploratory validation-selected evaluation; the equal-rank activation-aware minus truncated contrasts were prespecified. No test-based selection, tuning or reranking was performed.",
        },
        "generation_timing": {
            "evidence_label": "Validation-prompt generation timing on one A10 (not test timing).",
            "prompt_source": "Unpadded 128-token prefixes from the 52 valid validation articles; 45 distinct prompt slots across batch 1 and batch 8 request sets.",
            "prompt_tokens": 128,
            "generated_tokens": 64,
            "decode_steps_after_first_token": 63,
            "decoding": "Greedy decoding, GPU argmax, no early stop, fresh cache per request, final observed cache length 191; last-token-only projection through the pretrained LM head; no tokenization or per-token host sync inside timed device-resident requests.",
            "batches": [1, 8],
            "blocks": 5,
            "request_sets_per_block": 5,
            "paired_requests_per_condition_per_batch": 25,
            "total_scored_requests": 300,
            "warmup_rows": 24,
            "warmup_rule": "2 to 3 unscored warmup requests per condition/batch until the last two are within 15% or max 3; 2 used here.",
            "pairing": "Matched request sets across all six conditions within each block; condition execution order randomized per block; dense/factored variant ordering interleaved.",
            "metrics": "Synchronized wall request latency is the primary end-to-end metric; CUDA request event time is a cross-check on the same observations, not a second independent request sample; TTFT and decode time per token are CUDA-event phase timings; aggregate output tokens/s reported for wall and event.",
            "speedup_definition": "Dense time divided by variant time. Primary estimate is the ratio of sums over 25 matched requests per condition and batch; paired block bootstrap resamples the five matched whole blocks (5,000 resamples, seed 2027, 95% percentile interval). Block spread is the range of the five block ratio-of-sums estimates relative to their median; a >5% spread is flagged.",
            "text_path": "Separate batch-1 raw-text path (tokenization, host-device transfer, generation, transfer back and decoding), 5 blocks x 6 conditions = 30 rows; kept distinct from the device-resident main metric.",
            "single_job_scope": "All timing observations come from one timing job with five within-job randomized blocks. Block intervals describe within-job block variation, not independent job, GPU or hardware uncertainty.",
        },
        "practical_target": {
            "fewer_static_weight_bytes": True,
            "max_relative_perplexity_increase_percent": 5.0,
            "min_synchronized_wall_request_speedup_batch1": 1.05,
            "primary_batch": 1,
            "secondary_batch": 8,
            "note": "A practical decision requires all three components on the stated workload and platform. Batch 8 is reported separately and is not pooled with batch 1.",
        },
        "public_data_policy": {
            "bundled_content": "Only anonymized sufficient statistics, paired timing observations, saved predictions, replay observations, compact diagnostic summaries and curated provenance are included.",
            "excluded_content": "No corpus text, prompts, token IDs, model weights, logits, hidden states, raw archives, logs, secrets or machine-specific metadata are included.",
            "note": "Anonymized article IDs are opaque upstream hashes; prompt_ids are small request-set slot labels, not token IDs.",
        },
    }
    _write_json(out / "study_provenance.json", provenance)
    counts["study_provenance.json"] = 1

    # 2. Fixed six-condition metadata.
    manifest_m26 = {row["condition_id"]: row for row in _read_csv(m26 / "condition_manifest.csv")}
    manifest_m27 = {row["condition_id"]: row for row in _read_csv(m27 / "condition_manifest.csv")}
    condition_rows = []
    for cid in CONDITION_ORDER:
        source = manifest_m26[cid]
        source27 = manifest_m27[cid]
        assert source["method"] == source27["method"]
        assert source["rank"] == source27["rank"]
        assert int(source["replaced_layer_count"]) == int(source27["replaced_layer_count"])
        assert source["selected_on_validation"].lower() == source27["selected_on_validation"].lower()
        condition_rows.append(
            {
                "condition_id": cid,
                "method": source["method"],
                "rank": source["rank"],
                "alpha": source["alpha"],
                "replaced_layer_count": source["replaced_layer_count"],
                "replaced_layers": source["replaced_layers"],
                "selected_on_validation": source["selected_on_validation"].lower(),
                "selection_note": (
                    "exploratory selection on reused validation; not selected on test"
                    if cid == "activation_aware_svd_r1536_layers0_7"
                    else ("baseline reference" if cid == "dense" else "")
                ),
            }
        )
    _write_csv(
        out / "condition_metadata.csv",
        [
            "condition_id",
            "method",
            "rank",
            "alpha",
            "replaced_layer_count",
            "replaced_layers",
            "selected_on_validation",
            "selection_note",
        ],
        condition_rows,
    )
    counts["condition_metadata.csv"] = len(condition_rows)

    # 3. Held-out test per-article sufficient statistics and saved references.
    _copy_allowlisted(
        m27 / "per_article_results.csv",
        out / "heldout_test_per_article.csv",
        ["condition_id", "article_index", "article_id", "target_count", "nll_sum"],
        expected_rows=372,
    )
    counts["heldout_test_per_article.csv"] = 372
    _copy_allowlisted(
        m27 / "heldout_condition_summary.csv",
        out / "saved_heldout_condition_summary.csv",
        [
            "condition_id",
            "total_nll",
            "total_targets",
            "mean_nll_nats",
            "perplexity",
            "extra_bits_per_token_vs_dense",
            "percent_perplexity_change_vs_dense",
            "percent_ppl_ci_low",
            "percent_ppl_ci_high",
            "point_within_5pct_ppl",
            "interval_status_5pct_ppl",
            "interval_completely_below_5pct_ppl",
        ],
        expected_rows=6,
    )
    counts["saved_heldout_condition_summary.csv"] = 6
    _copy_allowlisted(
        m27 / "heldout_contrasts.csv",
        out / "saved_heldout_contrasts.csv",
        [
            "contrast_id",
            "rank",
            "activation_variant",
            "truncated_variant",
            "point_nll_delta_activation_minus_truncated",
            "ci95_low",
            "ci95_high",
            "negative_favors_activation_aware",
            "interval_crosses_zero",
            "percent_perplexity_activation_vs_truncated_point",
        ],
        expected_rows=2,
    )
    counts["saved_heldout_contrasts.csv"] = 2

    # 4. Validation per-article rows (17 sensitivity-study conditions plus T r=1024).
    article_summary = _read_csv(m24 / "article_summary.csv")
    article_order = [
        (int(row["article_index"]), row["article_id"], int(row["eligible_target_count"]))
        for row in article_summary
    ]
    assert len(article_order) == EXPECTED_VALIDATION_ARTICLES
    assert sum(item[2] for item in article_order) == EXPECTED_VALIDATION_TARGETS
    m25_rows = _read_csv(m25 / "per_article_nll.csv")
    m24_rows = _read_csv(m24 / "per_article_nll.csv")
    nll_lookup: dict[tuple[str, str], tuple[str, int]] = {}
    for row in m25_rows:
        nll_lookup[(row["variant"], row["article_id"])] = (row["nll_sum"], int(row["token_count"]))
    for row in m24_rows:
        if row["variant"] == "truncated_svd_r1024":
            nll_lookup[(row["variant"], row["article_id"])] = (row["nll_sum"], int(row["token_count"]))
    validation_conditions = list(SENSITIVITY_CONDITION_ORDER) + ["truncated_svd_r1024"]
    validation_rows: list[dict[str, Any]] = []
    for cid in validation_conditions:
        for article_index, article_id, target_count in article_order:
            nll_text, token_count = nll_lookup[(cid, article_id)]
            if token_count != target_count:
                raise ValueError(f"validation target count mismatch {cid}/{article_id}")
            validation_rows.append(
                {
                    "condition_id": cid,
                    "article_index": article_index,
                    "article_id": article_id,
                    "target_count": target_count,
                    "nll_sum": nll_text,
                }
            )
    _write_csv(
        out / "validation_per_article.csv",
        ["condition_id", "article_index", "article_id", "target_count", "nll_sum"],
        validation_rows,
    )
    counts["validation_per_article.csv"] = len(validation_rows)

    # Saved validation summary reference (18 conditions: 17 sensitivity + T r=1024).
    m24_analysis = json.loads((m24 / "analysis.json").read_text())["analysis"]
    m25_condition_summary = {row["condition_id"]: row for row in _read_csv(m25 / "condition_summary.csv")}
    validation_summary_rows: list[dict[str, Any]] = []
    for cid in SENSITIVITY_CONDITION_ORDER:
        row = m25_condition_summary[cid]
        validation_summary_rows.append(
            {
                "condition_id": cid,
                "source": "validation_sensitivity_study",
                "mean_nll_nats": row["mean_nll_nats"],
                "perplexity": row["perplexity"],
                "percent_perplexity_change_vs_dense": row["percent_perplexity_change_vs_dense"],
                "percent_ppl_ci_low": row["percent_ppl_ci_low"],
                "percent_ppl_ci_high": row["percent_ppl_ci_high"],
                "interval_status_5pct_ppl": row["interval_status_5pct_ppl"],
            }
        )
    t1024 = m24_analysis["points"]["truncated_svd_r1024"]
    t1024_interval = m24_analysis["intervals"]["truncated_svd_r1024"]["relative_perplexity_change_vs_dense"]
    t1024_low = float(t1024_interval["ci95_low"])
    t1024_high = float(t1024_interval["ci95_high"])
    if t1024_high <= RELATIVE_PPL_TOLERANCE:
        t1024_status = "completely_below"
    elif t1024_low > RELATIVE_PPL_TOLERANCE:
        t1024_status = "completely_above"
    else:
        t1024_status = "crossing"
    validation_summary_rows.append(
        {
            "condition_id": "truncated_svd_r1024",
            "source": "full_model_validation_study",
            "mean_nll_nats": repr(float(t1024["mean_nll_nats"])),
            "perplexity": repr(float(t1024["perplexity"])),
            "percent_perplexity_change_vs_dense": repr(float(t1024_interval["point"]) * 100.0),
            "percent_ppl_ci_low": repr(t1024_low * 100.0),
            "percent_ppl_ci_high": repr(t1024_high * 100.0),
            "interval_status_5pct_ppl": t1024_status,
        }
    )
    _write_csv(
        out / "saved_validation_summary.csv",
        [
            "condition_id",
            "source",
            "mean_nll_nats",
            "perplexity",
            "percent_perplexity_change_vs_dense",
            "percent_ppl_ci_low",
            "percent_ppl_ci_high",
            "interval_status_5pct_ppl",
        ],
        validation_summary_rows,
    )
    counts["saved_validation_summary.csv"] = len(validation_summary_rows)

    sensitivity_condition_rows = []
    for cid in SENSITIVITY_CONDITION_ORDER:
        row = m25_condition_summary[cid]
        sensitivity_condition_rows.append(
            {
                "condition_id": cid,
                "kind": row["kind"],
                "method": row["method"],
                "rank": row["rank"],
                "alpha": row["alpha"],
                "replaced_layer_count": row["replaced_layer_count"],
                "replaced_layers": row["replaced_layers"],
                "exploratory": row["exploratory"].lower(),
            }
        )
    _write_csv(
        out / "validation_sensitivity_conditions.csv",
        [
            "condition_id",
            "kind",
            "method",
            "rank",
            "alpha",
            "replaced_layer_count",
            "replaced_layers",
            "exploratory",
        ],
        sensitivity_condition_rows,
    )
    counts["validation_sensitivity_conditions.csv"] = len(sensitivity_condition_rows)

    # 5. Matched local diagnostic inputs.
    _copy_allowlisted(
        m25 / "local_projection_errors.csv",
        out / "local_projection_errors.csv",
        [
            "layer_index",
            "variant_id",
            "method",
            "rank",
            "alpha",
            "selected_rows",
            "numerator_squared",
            "denominator_squared",
            "relative_squared_error",
        ],
        expected_rows=32,
    )
    counts["local_projection_errors.csv"] = 32
    _copy_allowlisted(
        m25 / "matched_controls.csv",
        out / "matched_controls.csv",
        [
            "variant",
            "kind",
            "selected_positions",
            "subset_nll_sum",
            "subset_mean_nll",
            "subset_kl_sum_nats",
            "subset_mean_forward_kl_nats",
            "dense_self_kl_abs",
            "dense_self_kl_tolerance",
        ],
        expected_rows=5,
    )
    counts["matched_controls.csv"] = 5
    _copy_allowlisted(
        m25 / "propagated_deviation.csv",
        out / "propagated_deviation.csv",
        [
            "variant_id",
            "layer_index",
            "depth",
            "selected_rows",
            "numerator_squared",
            "denominator_squared",
            "relative_squared_deviation",
        ],
        expected_rows=32,
    )
    counts["propagated_deviation.csv"] = 32

    # 6. Generation timing public inputs (validation prompts; not test timing).
    _copy_allowlisted(
        m26 / "raw_requests.csv",
        out / "generation_requests.csv",
        [
            "condition_id",
            "batch_size",
            "block_index",
            "request_set_id",
            "prompt_ids",
            "condition_order_in_block",
            "request_order_in_block",
            "prompt_tokens",
            "generated_tokens",
            "decode_steps_after_first_token",
            "output_tokens_total",
            "ttft_event_seconds",
            "decode_total_event_seconds",
            "decode_per_token_event_seconds",
            "request_event_seconds",
            "wall_request_seconds",
            "output_tokens_per_second_wall",
            "output_tokens_per_second_event",
            "attn_implementation",
            "cache_type",
            "final_cache_length",
            "fresh_cache_started",
            "early_stop_enabled",
            "main_practical_metric_flag",
        ],
        expected_rows=EXPECTED_REQUEST_ROWS,
    )
    counts["generation_requests.csv"] = EXPECTED_REQUEST_ROWS

    block_order_rows = []
    for block in m26_md["timings"]["request_block_order"]:
        for position, cid in enumerate(block["variant_order"]):
            block_order_rows.append(
                {
                    "block_index": int(block["block_index"]),
                    "position": position,
                    "condition_id": cid,
                }
            )
    _write_csv(
        out / "generation_request_block_order.csv",
        ["block_index", "position", "condition_id"],
        block_order_rows,
    )
    counts["generation_request_block_order.csv"] = len(block_order_rows)

    _copy_allowlisted(
        m26 / "request_summary.csv",
        out / "saved_generation_request_summary.csv",
        [
            "condition_id",
            "batch_size",
            "observations",
            "blocks",
            "sets_per_block",
            "selected_on_validation",
            "median_ttft_event_seconds",
            "median_decode_per_token_event_seconds",
            "median_request_event_seconds",
            "median_wall_request_seconds",
            "median_output_tokens_per_second_wall",
            "median_output_tokens_per_second_event",
            "wall_request_ratio_of_sums_speedup",
            "wall_request_median_paired_speedup",
            "wall_request_ci95_low",
            "wall_request_ci95_high",
            "wall_request_block_spread_pct",
            "wall_request_spread_above_5pct",
            "wall_request_near_noise",
            "wall_request_win_near_noise",
            "request_event_ratio_of_sums_speedup",
            "request_event_median_paired_speedup",
            "request_event_ci95_low",
            "request_event_ci95_high",
            "request_event_block_spread_pct",
            "request_event_spread_above_5pct",
            "request_event_near_noise",
            "request_event_win_near_noise",
            "ttft_event_ratio_of_sums_speedup",
            "ttft_event_median_paired_speedup",
            "ttft_event_ci95_low",
            "ttft_event_ci95_high",
            "ttft_event_block_spread_pct",
            "ttft_event_spread_above_5pct",
            "ttft_event_near_noise",
            "ttft_event_win_near_noise",
            "decode_per_token_event_ratio_of_sums_speedup",
            "decode_per_token_event_median_paired_speedup",
            "decode_per_token_event_ci95_low",
            "decode_per_token_event_ci95_high",
            "decode_per_token_event_block_spread_pct",
            "decode_per_token_event_spread_above_5pct",
            "decode_per_token_event_near_noise",
            "decode_per_token_event_win_near_noise",
        ],
        expected_rows=12,
    )
    counts["saved_generation_request_summary.csv"] = 12

    _copy_allowlisted(
        m26 / "predictions_phases.csv",
        out / "generation_predictions_phases.csv",
        [
            "condition_id",
            "batch_size",
            "phase",
            "replaced_group",
            "f_dense_fraction",
            "S_local_replay",
            "S_pred_amdahl",
            "dense_phase_seconds",
            "predicted_phase_seconds",
            "predicted_phase_speedup",
        ],
        expected_rows=24,
    )
    counts["generation_predictions_phases.csv"] = 24
    _copy_allowlisted(
        m26 / "predictions_requests.csv",
        out / "generation_predictions_requests.csv",
        [
            "condition_id",
            "batch_size",
            "replaced_group",
            "f_prefill",
            "S_local_prefill",
            "S_pred_prefill",
            "f_decode",
            "S_local_decode",
            "S_pred_decode",
            "dense_prefill_seconds",
            "dense_decode_seconds",
            "dense_request_event_seconds",
            "predicted_prefill_seconds",
            "predicted_decode_seconds",
            "predicted_request_seconds",
            "predicted_request_speedup",
        ],
        expected_rows=12,
    )
    counts["generation_predictions_requests.csv"] = 12

    _copy_allowlisted(
        m26 / "prediction_comparison.csv",
        out / "saved_generation_prediction_comparison.csv",
        [
            "condition_id",
            "batch_size",
            "comparison_level",
            "phase",
            "timing_domain",
            "predicted_speedup",
            "observed_speedup_ratio_of_sums",
            "observed_median_paired_speedup",
            "predicted_minus_observed",
            "absolute_error",
            "relative_error_vs_observed",
            "observed_ci95_low",
            "observed_ci95_high",
            "predictions_provisional_due_to_f",
        ],
        expected_rows=48,
    )
    counts["saved_generation_prediction_comparison.csv"] = 48

    clarification = json.loads((m26 / "m2_6_completion_clarification.json").read_text())
    compressed_rows = []
    for domain in ("prefill", "decode", "wall_request", "cuda_request_crosscheck"):
        item = clarification["compressed_only_prediction_errors"][domain]
        compressed_rows.append(
            {
                "timing_domain": domain,
                "n": item["n"],
                "mae_speedup": item["mae"],
                "signed_bias_pred_minus_obs": item["signed_bias"],
                "mare_observed_denominator": item["mare"],
                "predicted_gain_gt1": item["predicted_gain_gt1"],
                "observed_gain_gt1": item["observed_gain_gt1"],
                "both_gain_gt1": item["both_gain_gt1"],
                "both_not_gain": item["both_not_gain"],
            }
        )
    _write_csv(
        out / "saved_generation_compressed_errors.csv",
        [
            "timing_domain",
            "n",
            "mae_speedup",
            "signed_bias_pred_minus_obs",
            "mare_observed_denominator",
            "predicted_gain_gt1",
            "observed_gain_gt1",
            "both_gain_gt1",
            "both_not_gain",
        ],
        compressed_rows,
    )
    counts["saved_generation_compressed_errors.csv"] = 4
    _write_json(
        out / "saved_generation_pooled_prediction_error.json",
        clarification["historical_pooled_prediction_error"],
    )
    counts["saved_generation_pooled_prediction_error.json"] = 1

    _copy_allowlisted(
        m26 / "raw_local_replay.csv",
        out / "generation_local_replay.csv",
        [
            "condition_id",
            "phase",
            "batch_size",
            "input_rows_m",
            "group_id",
            "layer_count",
            "block_index",
            "observation_index",
            "global_observation_index",
            "pair_order",
            "group_size",
            "dense_seconds",
            "factored_seconds",
            "timing_domain",
        ],
        expected_rows=EXPECTED_REPLAY_LOCAL_ROWS,
    )
    counts["generation_local_replay.csv"] = EXPECTED_REPLAY_LOCAL_ROWS
    _copy_allowlisted(
        m26 / "raw_block_replay.csv",
        out / "generation_block_replay.csv",
        [
            "condition_id",
            "phase",
            "batch_size",
            "layer_index",
            "block_index",
            "cache_length_before",
            "cache_length_after",
            "observation_index",
            "global_observation_index",
            "pair_order",
            "group_size",
            "dense_seconds",
            "factored_seconds",
            "timing_domain",
            "block_copy_bias_preserved",
            "dense_block_mutated",
        ],
        expected_rows=EXPECTED_REPLAY_BLOCK_ROWS,
    )
    counts["generation_block_replay.csv"] = EXPECTED_REPLAY_BLOCK_ROWS

    _copy_allowlisted(
        m26 / "local_replay_combined_all_layers.csv",
        out / "saved_generation_local_replay_combined.csv",
        [
            "condition_id",
            "phase",
            "batch_size",
            "observations",
            "blocks",
            "ratio_of_sums_speedup",
            "median_paired_speedup",
            "mean_paired_speedup",
            "dense_seconds_sum",
            "factored_seconds_sum",
            "ratio_of_sums_ci95_low",
            "ratio_of_sums_ci95_high",
            "block_spread_pct_of_median_block_speedup",
            "spread_above_5pct",
            "near_noise",
        ],
        expected_rows=16,
    )
    counts["saved_generation_local_replay_combined.csv"] = 16
    _copy_allowlisted(
        m26 / "block_replay_summary.csv",
        out / "saved_generation_block_replay_summary.csv",
        [
            "condition_id",
            "phase",
            "batch_size",
            "layer_index",
            "observations",
            "blocks",
            "ratio_of_sums_speedup",
            "median_paired_speedup",
            "dense_seconds_sum",
            "factored_seconds_sum",
            "ratio_of_sums_ci95_low",
            "ratio_of_sums_ci95_high",
            "block_spread_pct_of_median_block_speedup",
            "spread_above_5pct",
            "near_noise",
        ],
        expected_rows=8,
    )
    counts["saved_generation_block_replay_summary.csv"] = 8

    _copy_allowlisted(
        m26 / "raw_text_path.csv",
        out / "generation_text_path.csv",
        [
            "condition_id",
            "batch_size",
            "block_index",
            "condition_order_in_block",
            "prompt_id",
            "raw_text_token_roundtrip_exact",
            "prompt_length",
            "generated_tokens",
            "decode_steps_after_first_token",
            "tokenization_seconds",
            "transfer_seconds",
            "generation_wall_seconds",
            "generation_event_seconds",
            "generation_ttft_event_seconds",
            "generation_decode_total_event_seconds",
            "device_to_host_seconds",
            "decode_text_seconds",
            "total_wall_seconds",
            "decoded_text_length",
            "decoded_text_returned",
            "cache_type",
            "final_cache_length",
            "fresh_cache_started",
            "early_stop_enabled",
        ],
        expected_rows=EXPECTED_TEXT_PATH_ROWS,
    )
    counts["generation_text_path.csv"] = EXPECTED_TEXT_PATH_ROWS

    _copy_allowlisted(
        m26 / "raw_warmup_requests.csv",
        out / "generation_warmup_requests.csv",
        [
            "condition_id",
            "batch_size",
            "warmup_iteration",
            "request_set_id",
            "ttft_event_seconds",
            "decode_total_event_seconds",
            "decode_per_token_event_seconds",
            "request_event_seconds",
            "wall_request_seconds",
            "output_tokens_per_second_wall",
            "cache_type",
            "final_cache_length",
            "stable_after",
        ],
        expected_rows=EXPECTED_WARMUP_ROWS,
    )
    counts["generation_warmup_requests.csv"] = EXPECTED_WARMUP_ROWS

    request_plan = json.loads((m26 / "request_plan.json").read_text())
    predictions_manifest = json.loads((m26 / "predictions_manifest.json").read_text())
    _write_json(
        out / "generation_request_plan.json",
        {
            "blocks": request_plan["blocks"],
            "target_blocks": request_plan["target_blocks"],
            "request_sets_per_block": request_plan["request_sets_per_block"],
            "target_request_sets": request_plan["target_request_sets"],
            "text_path_blocks": request_plan["text_path_blocks"],
            "symmetric_reduction_applied": request_plan["symmetric_reduction_applied"],
            "overhead_factor": request_plan["overhead_factor"],
            "independent_of_method_wins": request_plan["independent_of_method_wins"],
            "feasible": request_plan["feasible"],
            "reason": request_plan["reason"],
            "warmup_times_used_seconds": request_plan["warmup_times_used_seconds"],
            "warmup_rule": m26_md["runtime_settings"]["warmup_stability_stop_rule"],
            "predictions_saved_before_scored_compressed_timings": predictions_manifest[
                "predictions_saved_before_scored_compressed_timings"
            ],
            "predictions_provisional_due_to_f_attribution": predictions_manifest[
                "predictions_provisional_due_to_f_attribution"
            ],
            "f_attribution_reliable": predictions_manifest["f_attribution_reliable"],
            "S_source": predictions_manifest["S_source"],
            "f_source": predictions_manifest["f_source"],
            "amdahl_formula": predictions_manifest["am_dahl_formula"],
        },
    )
    counts["generation_request_plan.json"] = 1

    _copy_allowlisted(
        m26 / "raw_f_summary_runs.csv",
        out / "generation_profile_runs.csv",
        [
            "batch_size",
            "phase",
            "run_index",
            "request_set_id",
            "projection_all_layers_seconds",
            "projection_partial_layers_seconds",
            "projection_other_layers_seconds",
            "clean_dense_phase_seconds",
            "instrumented_phase_seconds",
            "f_all_layers",
            "f_partial_layers",
            "f_other_layers",
            "f_all_instrumented_denominator",
            "instrumented_over_clean_phase_ratio",
            "timing_domain",
        ],
        expected_rows=EXPECTED_PROFILE_RUNS,
    )
    counts["generation_profile_runs.csv"] = EXPECTED_PROFILE_RUNS

    profile = m26_md["dense_fraction_profile"]
    curated_profile = {
        "f_attribution_reliable": profile["f_attribution_reliable"],
        "never_flop_or_weight_fraction": profile["never_flop_or_weight_fraction"],
        "uncertainty_note": "f is the instrumented dense-expansion CUDA-event layer time divided by the clean dense phase CUDA-event time; instrumented/clean ratios and ranges are reported, and predictions are labeled provisional if the ratio is far from 1.",
        "by_batch": {},
    }
    for batch in ("1", "8"):
        curated_profile["by_batch"][batch] = {}
        for phase in ("prefill", "decode"):
            item = profile["by_batch"][batch][phase]
            curated_profile["by_batch"][batch][phase] = {
                "clean_dense_phase_seconds": item["clean_dense_phase_seconds"],
                "instrumented_phase_seconds_median": item["instrumented_phase_seconds_median"],
                "f_all_layers": item["f_all_layers"],
                "f_all_layers_min": item["f_all_layers_min"],
                "f_all_layers_max": item["f_all_layers_max"],
                "f_layers0_7": item["f_layers0_7"],
                "f_layers0_7_min": item["f_layers0_7_min"],
                "f_layers0_7_max": item["f_layers0_7_max"],
                "f_other_layers": item["f_other_layers"],
                "f_all_instrumented_denominator_median": item["f_all_instrumented_denominator_median"],
                "instrumented_over_clean_phase_ratio_median": item["instrumented_over_clean_phase_ratio_median"],
                "instrumented_over_clean_phase_ratio_range": item["instrumented_over_clean_phase_ratio_range"],
                "f_attribution_reliable": item["f_attribution_reliable"],
            }
    _write_json(out / "saved_generation_profiling_summary.json", curated_profile)
    counts["saved_generation_profiling_summary.json"] = 1

    _copy_allowlisted(
        m26 / "raw_dense_clean_baseline.csv",
        out / "generation_dense_clean_baseline.csv",
        [
            "batch_size",
            "request_set_id",
            "prompt_tokens",
            "generated_tokens",
            "decode_steps_after_first_token",
            "output_tokens_total",
            "ttft_event_seconds",
            "decode_total_event_seconds",
            "decode_per_token_event_seconds",
            "request_event_seconds",
            "wall_request_seconds",
            "output_tokens_per_second_wall",
            "output_tokens_per_second_event",
            "final_cache_length",
            "fresh_cache_started",
            "early_stop_enabled",
        ],
        expected_rows=6,
    )
    counts["generation_dense_clean_baseline.csv"] = 6

    _copy_allowlisted(
        m26 / "raw_memory_probe.csv",
        out / "generation_memory_probe.csv",
        [
            "condition_id",
            "batch_size",
            "shared_baseline_allocated_bytes",
            "shared_baseline_reserved_bytes",
            "baseline_before_request_allocated_bytes",
            "baseline_before_request_reserved_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
            "incremental_peak_above_shared_baseline_allocated_bytes",
            "incremental_peak_above_shared_baseline_reserved_bytes",
        ],
        expected_rows=EXPECTED_MEMORY_PROBE_ROWS,
    )
    counts["generation_memory_probe.csv"] = EXPECTED_MEMORY_PROBE_ROWS

    memory = m26_md["memory"]
    _write_json(
        out / "saved_generation_memory_summary.json",
        {
            "baseline_model_allocated_bytes_before_factors": memory["baseline_model_allocated_bytes_before_factors"],
            "baseline_model_reserved_bytes_before_factors": memory["baseline_model_reserved_bytes_before_factors"],
            "after_factor_cache_allocated_bytes": memory["after_factor_cache_allocated_bytes"],
            "after_factor_cache_reserved_bytes": memory["after_factor_cache_reserved_bytes"],
            "factor_build_peak_allocated_bytes": memory["factor_build_peak_allocated_bytes"],
            "factor_build_peak_reserved_bytes": memory["factor_build_peak_reserved_bytes"],
            "shared_baseline_allocated_bytes": memory["shared_baseline_allocated_bytes"],
            "shared_baseline_reserved_bytes": memory["shared_baseline_reserved_bytes"],
            "per_request_max_peak_allocated_bytes": memory["per_request_max_peak_allocated_bytes"],
            "per_request_max_peak_reserved_bytes": memory["per_request_max_peak_reserved_bytes"],
            "final_allocated_bytes": memory["final_allocated_bytes"],
            "final_reserved_bytes": memory["final_reserved_bytes"],
            "note": "Pilot process allocator probe; original dense weights and all cached variant factor sets remained resident for comparison. This is not deployment memory and is separate from static weight savings.",
        },
    )
    counts["saved_generation_memory_summary.json"] = 1

    _copy_allowlisted(
        m26 / "diagnostic_variant_decisions.csv",
        out / "generation_bf16_diagnostics_summary.csv",
        [
            "condition_id",
            "original_bf16_screen_passed",
            "original_bf16_screen_exceeded_count",
            "structural_checks_passed",
            "numeric_finite",
            "A_B_exact_equal_all_cases",
            "A_repeatability_exact_all_cases",
            "B_repeatability_exact_all_cases",
            "C_repeatability_exact_all_cases",
            "D_vs_C_single_full_call_cache_enabled_max_rel",
            "greedy_mismatch_count_total",
            "near_tie_mismatch_count_total",
            "large_margin_greedy_change_count_total",
            "max_A_vs_C_relative_frobenius_error",
            "max_B_vs_C_relative_frobenius_error",
            "independent_prompt_supported",
            "model_restoration_verified",
            "timing_allowed",
            "decision",
            "original_screen_exceeded_label",
            "native_bf16_discrepancy_disclosed",
        ],
        expected_rows=6,
    )
    counts["generation_bf16_diagnostics_summary.csv"] = 6

    fp32_rows = _read_csv(m26 / "diagnostic_fp32_cases.csv")
    aggregate_a_vs_c = {
        (
            row["condition_id"],
            row["prompt_set"],
            int(row["batch_size"]),
            row["schedule_kind"],
            int(row["prefix_length"]),
        ): row
        for row in fp32_rows
        if row["row_level"] == "aggregate" and row["comparison"] == "A_vs_C"
    }
    assert len(aggregate_a_vs_c) == EXPECTED_FP32_CONTROLS
    fp32_controls = []
    for key in sorted(aggregate_a_vs_c, key=lambda k: (CONDITION_ORDER.index(k[0]), k[2], k[4], k[1])):
        row = aggregate_a_vs_c[key]
        reason = row["case_selection_reason"]
        if reason.startswith("dense_control"):
            role = "dense_control"
        elif reason.startswith("original_failing_case"):
            role = "original_failure_reproduction"
        elif "independent_prompt" in reason:
            role = "flagged_variant_independent_prompt"
        else:
            role = "flagged_variant_representative"
        fp32_controls.append(
            {
                "condition_id": row["condition_id"],
                "prompt_set": row["prompt_set"],
                "batch_size": int(row["batch_size"]),
                "schedule_kind": row["schedule_kind"],
                "prefix_length": int(row["prefix_length"]),
                "case_role": role,
                "bf16_A_vs_C_relative_frobenius_error": row["bf16_reference_relative_frobenius"],
                "bf16_A_vs_C_max_abs_error": row["bf16_reference_max_abs"],
                "fp32_A_vs_C_relative_frobenius_error": row["relative_frobenius_error"],
                "fp32_A_vs_C_max_abs_error": row["max_abs_error"],
                "fp32_bf16_relative_reduction_factor": row["fp32_bf16_rel_reduction_factor"],
                "fp32_screen_passed": row["fp32_screen_passed"],
                "fp32_substantial_reduction_passed": row["fp32_substantial_reduction_passed"],
                "autocast_disabled": row["autocast_disabled"],
                "tf32_matmul_disabled": row["tf32_matmul_disabled"],
                "tf32_cudnn_disabled": row["tf32_cudnn_disabled"],
                "float32_matmul_precision": row["float32_matmul_precision"],
                "all_floating_tensors_float32": row["all_floating_tensors_float32"],
                "no_bf16_floating_tensors": row["no_bf16_floating_tensors"],
                "logits_and_hidden_float32": row["logits_and_hidden_float32"],
                "original_bf16_restored_exact_output": row["original_bf16_restored_exact_output"],
                "original_bf16_restored_dtype_audit_ok": row["original_bf16_restored_dtype_audit_ok"],
            }
        )
    _write_csv(
        out / "generation_fp32_controls.csv",
        list(fp32_controls[0].keys()),
        fp32_controls,
    )
    counts["generation_fp32_controls.csv"] = len(fp32_controls)

    pre = json.loads((m26 / "diagnostic_dense_roundtrip_precheck.json").read_text())
    tiny = json.loads((m26 / "diagnostic_tiny_gpt_neox.json").read_text())
    diagnostic_cases = _read_csv(m26 / "diagnostic_cases.csv")
    diagnostic_comparisons = _read_csv(m26 / "diagnostic_comparisons.csv")
    diagnostic_sequences = _read_csv(m26 / "diagnostic_sequences.csv")
    diagnostic_steps = _read_csv(m26 / "diagnostic_steps.csv")
    decision_rows = _read_csv(m26 / "diagnostic_variant_decisions.csv")
    context = {
        "tiny_gpt_neox_checks_passed": tiny["checks_passed"],
        "tiny_gpt_neox_checks_total": tiny["checks_total"],
        "tiny_gpt_neox_all_passed": tiny["all_passed"],
        "bf16_grid_cases": len(diagnostic_cases),
        "bf16_grid_comparisons": len(diagnostic_comparisons),
        "bf16_grid_sequences": len(diagnostic_sequences),
        "bf16_grid_steps": len(diagnostic_steps),
        "original_bf16_screen_relative_frobenius_tolerance": 0.02,
        "original_bf16_screen_max_abs_tolerance": 0.75,
        "near_tie_logit_margin": 0.25,
        "original_screen_exceedances_total": sum(
            int(row["original_bf16_screen_exceeded_count"]) for row in decision_rows
        ),
        "greedy_mismatches_total": sum(int(row["greedy_mismatch_count_total"]) for row in decision_rows),
        "near_tie_greedy_mismatches_total": sum(
            int(row["near_tie_mismatch_count_total"]) for row in decision_rows
        ),
        "large_margin_greedy_changes_total": sum(
            int(row["large_margin_greedy_change_count_total"]) for row in decision_rows
        ),
        "A_vs_B_exact_all_variants": all(
            _as_bool(row["A_B_exact_equal_all_cases"]) for row in decision_rows
        ),
        "D_vs_C_exact_all_variants": all(
            float(row["D_vs_C_single_full_call_cache_enabled_max_rel"]) == 0.0
            for row in decision_rows
        ),
        "fp32_selected_cases": len(fp32_controls),
        "fp32_all_selected_screens_passed": all(
            _as_bool(row["fp32_screen_passed"]) for row in fp32_controls
        ),
        "fp32_all_selected_substantial_reductions": all(
            _as_bool(row["fp32_substantial_reduction_passed"]) for row in fp32_controls
        ),
        "fp32_all_selected_restored_exact_output": all(
            _as_bool(row["original_bf16_restored_exact_output"]) for row in fp32_controls
        ),
        "fp32_all_selected_restored_dtype_map": all(
            _as_bool(row["original_bf16_restored_dtype_audit_ok"]) for row in fp32_controls
        ),
        "dense_roundtrip_precheck_passed": _as_bool(pre["passed"]),
        "dense_roundtrip_initial_bf16_tensors": int(
            pre["initial_floating_tensor_counts"]["torch.bfloat16"]
        ),
        "dense_roundtrip_initial_fp32_buffers": int(
            pre["initial_floating_tensor_counts"]["torch.float32"]
        ),
        "dense_roundtrip_restored_bf16_tensors": int(
            pre["restored_floating_tensor_counts"]["torch.bfloat16"]
        ),
        "dense_roundtrip_restored_fp32_buffers": int(
            pre["restored_floating_tensor_counts"]["torch.float32"]
        ),
        "dense_roundtrip_restored_dtype_map_exact": _as_bool(pre["restored_dtype_map_exact"]),
        "dense_roundtrip_restored_max_abs_vs_baseline": float(
            pre["restored_max_abs_vs_supplied_bf16_baseline"]
        ),
        "note": "BF16 cache-path screen exceedances were retained and showed native BF16 cached-vs-fresh rounding; production and native paths were bitwise identical. Selected FP32 controls covered only the predeclared cases; the remaining screen cases were not rerun in FP32.",
    }
    _write_json(out / "generation_diagnostics_context.json", context)
    counts["generation_diagnostics_context.json"] = 1

    return {
        "output_data_dir": str(out),
        "file_count": len(PUBLIC_DATA_FILES),
        "row_counts": counts,
    }


# ---------------------------------------------------------------------------
# Reference comparison helpers
# ---------------------------------------------------------------------------


def _key_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _normalize_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"true", "false"}:
        return text.lower()
    return text


def _compare_rows(
    label: str,
    recomputed_rows: Sequence[Mapping[str, Any]],
    saved_rows: Sequence[Mapping[str, str]],
    *,
    key_fields: Sequence[str],
    numeric_fields: Sequence[str],
    string_fields: Sequence[str] = (),
) -> dict[str, Any]:
    saved_index = {
        tuple(_key_value(row[field]) for field in key_fields): row for row in saved_rows
    }
    recomputed_index = {
        tuple(_key_value(row[field]) for field in key_fields): row for row in recomputed_rows
    }
    failures: list[dict[str, Any]] = []
    if set(saved_index) != set(recomputed_index):
        failures.append(
            {
                "field": "keys",
                "missing_in_recomputed": sorted(set(saved_index) - set(recomputed_index))[:5],
                "missing_in_saved": sorted(set(recomputed_index) - set(saved_index))[:5],
            }
        )
    max_abs = 0.0
    max_rel = 0.0
    worst: dict[str, Any] | None = None
    comparisons = 0
    for key in sorted(set(saved_index) & set(recomputed_index)):
        saved = saved_index[key]
        recomputed = recomputed_index[key]
        for field in numeric_fields:
            raw_a = _normalize_text(recomputed[field])
            raw_b = _normalize_text(saved[field])
            if raw_a == "" and raw_b == "":
                comparisons += 1
                continue
            if raw_a == "" or raw_b == "":
                comparisons += 1
                if len(failures) < 10:
                    failures.append(
                        {
                            "key": list(key),
                            "field": field,
                            "recomputed": raw_a,
                            "saved": raw_b,
                            "abs_diff": None,
                            "allowed": REF_ABS_TOL,
                        }
                    )
                continue
            a = float(raw_a)
            b = float(raw_b)
            diff = abs(a - b)
            rel = diff / max(abs(b), 1e-300)
            allowed = REF_ABS_TOL + REF_REL_TOL * abs(b)
            comparisons += 1
            if diff > max_abs:
                max_abs = diff
                worst = {
                    "key": list(key),
                    "field": field,
                    "recomputed": a,
                    "saved": b,
                    "abs_diff": diff,
                    "rel_diff": rel,
                }
            max_rel = max(max_rel, rel)
            if diff > allowed and len(failures) < 10:
                failures.append(
                    {
                        "key": list(key),
                        "field": field,
                        "recomputed": a,
                        "saved": b,
                        "abs_diff": diff,
                        "allowed": allowed,
                    }
                )
        for field in string_fields:
            comparisons += 1
            a = _normalize_text(recomputed.get(field, ""))
            b = _normalize_text(saved.get(field, ""))
            if a != b and len(failures) < 10:
                failures.append(
                    {"key": list(key), "field": field, "recomputed": a, "saved": b}
                )
    return {
        "label": label,
        "rows": len(saved_index),
        "comparisons": comparisons,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "abs_tolerance": REF_ABS_TOL,
        "rel_tolerance": REF_REL_TOL,
        "passed": not failures,
        "failures": failures,
        "worst": worst,
    }


def _compare_json_fields(
    label: str,
    recomputed: Mapping[str, Any],
    saved: Mapping[str, Any],
    numeric_fields: Sequence[str],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    max_abs = 0.0
    max_rel = 0.0
    worst = None
    for field in numeric_fields:
        a = float(recomputed[field])
        b = float(saved[field])
        diff = abs(a - b)
        rel = diff / max(abs(b), 1e-300)
        allowed = REF_ABS_TOL + REF_REL_TOL * abs(b)
        if diff > max_abs:
            max_abs = diff
            worst = {"field": field, "recomputed": a, "saved": b, "abs_diff": diff}
        max_rel = max(max_rel, rel)
        if diff > allowed:
            failures.append({"field": field, "recomputed": a, "saved": b, "abs_diff": diff})
    return {
        "label": label,
        "comparisons": len(numeric_fields),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "abs_tolerance": REF_ABS_TOL,
        "rel_tolerance": REF_REL_TOL,
        "passed": not failures,
        "failures": failures,
        "worst": worst,
    }


def _static_savings(geometry: Mapping[str, Any], condition: Mapping[str, Any]) -> dict[str, Any]:
    if condition["method"] == "dense":
        return {
            "dense_matrix_bytes_replaced": 0,
            "factor_bytes_replaced": 0,
            "static_bf16_savings_bytes": 0,
            "static_bf16_savings_mib": 0.0,
        }
    k = int(geometry["in_features"])
    n = int(geometry["out_features"])
    dtype_bytes = int(geometry["dtype_bytes"])
    layers = int(condition["replaced_layer_count"])
    rank = int(condition["rank"])
    dense_bytes = layers * k * n * dtype_bytes
    factor_bytes = layers * rank * (k + n) * dtype_bytes
    savings = dense_bytes - factor_bytes
    return {
        "dense_matrix_bytes_replaced": dense_bytes,
        "factor_bytes_replaced": factor_bytes,
        "static_bf16_savings_bytes": savings,
        "static_bf16_savings_mib": savings / (1024.0 * 1024.0),
    }


# ---------------------------------------------------------------------------
# Public analysis (reads allowlisted public inputs only)
# ---------------------------------------------------------------------------


def analyze_public_study(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    data = Path(data_dir)
    missing = [name for name in PUBLIC_DATA_FILES if not (data / name).is_file()]
    if missing:
        raise FileNotFoundError(f"public study inputs missing: {missing}")
    provenance = json.loads((data / "study_provenance.json").read_text(encoding="utf-8"))
    checks: dict[str, Any] = {}

    # Conditions and static savings.
    condition_rows = _read_csv(data / "condition_metadata.csv")
    if [row["condition_id"] for row in condition_rows] != CONDITION_ORDER:
        raise ValueError("condition metadata is not in the fixed six-condition order")
    geometry = provenance["model_geometry"]
    conditions: list[dict[str, Any]] = []
    for row in condition_rows:
        cid = row["condition_id"]
        method = row["method"]
        layers = int(row["replaced_layer_count"])
        replaced = [int(v) for v in row["replaced_layers"].split(";") if v != ""]
        if cid == DENSE_CONDITION:
            if method != "dense" or layers != 0 or replaced:
                raise ValueError("invalid dense condition metadata")
        else:
            if layers != len(replaced):
                raise ValueError(f"replaced layer list mismatch {cid}")
            if method not in {"activation_aware_svd", "truncated_svd"}:
                raise ValueError(f"unexpected method {method}")
        savings = _static_savings(geometry, row)
        conditions.append(
            {
                "condition_id": cid,
                "label": CONDITION_LABELS[cid],
                "short_label": CONDITION_SHORT_LABELS[cid].replace("\n", " "),
                "method": method,
                "rank": row["rank"],
                "alpha": row["alpha"],
                "replaced_layer_count": layers,
                "replaced_layers": row["replaced_layers"],
                "selected_on_validation": _as_bool(row["selected_on_validation"]),
                "selection_note": row["selection_note"],
                **savings,
            }
        )
    expected_savings = {
        "dense": 0.0,
        "activation_aware_svd_r1024": 192.0,
        "truncated_svd_r1024": 192.0,
        "activation_aware_svd_r1536": 32.0,
        "truncated_svd_r1536": 32.0,
        "activation_aware_svd_r1536_layers0_7": 16.0,
    }
    savings_ok = all(
        abs(item["static_bf16_savings_mib"] - expected_savings[item["condition_id"]]) < 1e-12
        for item in conditions
    )
    if not savings_ok:
        raise ValueError("static savings arithmetic mismatch")
    checks["static_savings_computed_from_geometry"] = {
        "passed": True,
        "values_mib": {item["condition_id"]: item["static_bf16_savings_mib"] for item in conditions},
    }

    # Held-out test per-article sufficient statistics.
    heldout_raw = _read_csv(data / "heldout_test_per_article.csv")
    if len(heldout_raw) != len(CONDITION_ORDER) * EXPECTED_TEST_ARTICLES:
        raise ValueError("held-out row count mismatch")
    by_condition_articles: dict[str, list[tuple[int, str, int, str]]] = {
        cid: [] for cid in CONDITION_ORDER
    }
    for row in heldout_raw:
        cid = row["condition_id"]
        if cid not in by_condition_articles:
            raise ValueError(f"unexpected held-out condition {cid}")
        by_condition_articles[cid].append(
            (int(row["article_index"]), row["article_id"], int(row["target_count"]), row["nll_sum"])
        )
    article_indices = [0, 1, 2]
    reference_indices = [item[0] for item in by_condition_articles[CONDITION_ORDER[0]]]
    reference_ids = [item[1] for item in by_condition_articles[CONDITION_ORDER[0]]]
    reference_counts = [item[2] for item in by_condition_articles[CONDITION_ORDER[0]]]
    if reference_indices != list(range(EXPECTED_TEST_ARTICLES)):
        raise ValueError("held-out article index order is not 0..61")
    if len(set(reference_ids)) != EXPECTED_TEST_ARTICLES:
        raise ValueError("held-out article IDs are not unique")
    for cid in CONDITION_ORDER:
        entries = by_condition_articles[cid]
        if len(entries) != EXPECTED_TEST_ARTICLES:
            raise ValueError(f"held-out article count mismatch {cid}")
        if [item[0] for item in entries] != reference_indices:
            raise ValueError(f"held-out article order mismatch {cid}")
        if [item[1] for item in entries] != reference_ids:
            raise ValueError(f"held-out article IDs mismatch {cid}")
        if [item[2] for item in entries] != reference_counts:
            raise ValueError(f"held-out target counts mismatch {cid}")
    if sum(reference_counts) != EXPECTED_TEST_TARGETS:
        raise ValueError("held-out target total mismatch")
    heldout_analysis = ph.analyze_heldout_rows(
        heldout_raw,
        condition_ids=CONDITION_ORDER,
        dense_id=DENSE_CONDITION,
        resamples=resamples,
        seed=seed,
        tolerance=RELATIVE_PPL_TOLERANCE,
    )
    if heldout_analysis["n_articles"] != EXPECTED_TEST_ARTICLES or heldout_analysis["total_tokens"] != EXPECTED_TEST_TARGETS:
        raise ValueError("held-out analysis coverage mismatch")
    if heldout_analysis["article_ids"] != reference_ids:
        raise ValueError("held-out analysis article ordering mismatch")
    checks["heldout_coverage"] = {
        "passed": True,
        "conditions": len(CONDITION_ORDER),
        "rows": len(heldout_raw),
        "articles_per_condition": EXPECTED_TEST_ARTICLES,
        "targets_per_condition": {cid: heldout_analysis["total_tokens"] for cid in CONDITION_ORDER},
        "identical_target_counts_across_conditions": True,
        "article_ids_matched_and_ordered": True,
    }

    saved_heldout_summary = _read_csv(data / "saved_heldout_condition_summary.csv")
    heldout_reference_rows = []
    for cid in CONDITION_ORDER:
        point = heldout_analysis["points"][cid]
        interval = heldout_analysis["intervals"][cid]["percent_perplexity_change_vs_dense"]
        tol = heldout_analysis["tolerance_table"][cid]
        heldout_reference_rows.append(
            {
                "condition_id": cid,
                "total_nll": point["nll_sum"],
                "total_targets": point["token_count"],
                "mean_nll_nats": point["mean_nll_nats"],
                "perplexity": point["perplexity"],
                "extra_bits_per_token_vs_dense": point["extra_bits_per_token_vs_dense"],
                "percent_perplexity_change_vs_dense": point["percent_perplexity_change_vs_dense"],
                "percent_ppl_ci_low": interval["ci95_low"],
                "percent_ppl_ci_high": interval["ci95_high"],
                "point_within_5pct_ppl": tol["point_within_tolerance"],
                "interval_status_5pct_ppl": tol["interval_status"],
                "interval_completely_below_5pct_ppl": tol["interval_completely_below_tolerance"],
            }
        )
    checks["heldout_summary_vs_saved"] = _compare_rows(
        "held-out condition summary vs saved summary",
        heldout_reference_rows,
        saved_heldout_summary,
        key_fields=["condition_id"],
        numeric_fields=[
            "total_nll",
            "total_targets",
            "mean_nll_nats",
            "perplexity",
            "extra_bits_per_token_vs_dense",
            "percent_perplexity_change_vs_dense",
            "percent_ppl_ci_low",
            "percent_ppl_ci_high",
        ],
        string_fields=[
            "point_within_5pct_ppl",
            "interval_status_5pct_ppl",
            "interval_completely_below_5pct_ppl",
        ],
    )

    saved_contrasts = _read_csv(data / "saved_heldout_contrasts.csv")
    contrast_rows = []
    for rank in (1024, 1536):
        key = f"activation_aware_minus_truncated_r{rank}"
        contrast = heldout_analysis["contrasts"][key]
        contrast_rows.append(
            {
                "contrast_id": key,
                "rank": rank,
                "activation_variant": contrast["activation_variant"],
                "truncated_variant": contrast["truncated_variant"],
                "point_nll_delta_activation_minus_truncated": contrast[
                    "point_nll_delta_activation_minus_truncated"
                ],
                "ci95_low": contrast["ci95_low"],
                "ci95_high": contrast["ci95_high"],
                "negative_favors_activation_aware": contrast["negative_favors_activation_aware"],
                "interval_crosses_zero": contrast["interval_crosses_zero"],
                "percent_perplexity_activation_vs_truncated_point": contrast[
                    "percent_perplexity_activation_vs_truncated_point"
                ],
            }
        )
    checks["heldout_contrasts_vs_saved"] = _compare_rows(
        "held-out paired contrasts vs saved summary",
        contrast_rows,
        saved_contrasts,
        key_fields=["contrast_id"],
        numeric_fields=[
            "rank",
            "point_nll_delta_activation_minus_truncated",
            "ci95_low",
            "ci95_high",
            "percent_perplexity_activation_vs_truncated_point",
        ],
        string_fields=[
            "activation_variant",
            "truncated_variant",
            "negative_favors_activation_aware",
            "interval_crosses_zero",
        ],
    )

    # Validation per-article rows (final six conditions plus exploratory sensitivity grid).
    validation_raw = _read_csv(data / "validation_per_article.csv")
    validation_by_condition: dict[str, list[dict[str, str]]] = {}
    for row in validation_raw:
        validation_by_condition.setdefault(row["condition_id"], []).append(row)
    expected_validation_conditions = set(CONDITION_ORDER) | set(SENSITIVITY_CONDITION_ORDER)
    if set(validation_by_condition) != expected_validation_conditions:
        raise ValueError("validation condition set mismatch")
    if len(validation_raw) != len(expected_validation_conditions) * EXPECTED_VALIDATION_ARTICLES:
        raise ValueError("validation per-article row count mismatch")
    validation_article_ids = [row["article_id"] for row in validation_by_condition["dense"]]
    validation_indices = [int(row["article_index"]) for row in validation_by_condition["dense"]]
    validation_counts = [int(row["target_count"]) for row in validation_by_condition["dense"]]
    if validation_indices != list(range(EXPECTED_VALIDATION_ARTICLES)):
        raise ValueError("validation article order mismatch")
    if sum(validation_counts) != EXPECTED_VALIDATION_TARGETS:
        raise ValueError("validation target total mismatch")
    for cid, rows in validation_by_condition.items():
        if [row["article_id"] for row in rows] != validation_article_ids:
            raise ValueError(f"validation article order mismatch {cid}")
        if [int(row["target_count"]) for row in rows] != validation_counts:
            raise ValueError(f"validation target counts mismatch {cid}")

    def ordered_validation_rows(order: Sequence[str]) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for cid in order:
            rows.extend(validation_by_condition[cid])
        return rows

    final_validation_analysis = ph.analyze_heldout_rows(
        ordered_validation_rows(CONDITION_ORDER),
        condition_ids=CONDITION_ORDER,
        dense_id=DENSE_CONDITION,
        resamples=resamples,
        seed=seed,
        tolerance=RELATIVE_PPL_TOLERANCE,
    )
    sensitivity_validation_analysis = ph.analyze_heldout_rows(
        ordered_validation_rows(SENSITIVITY_CONDITION_ORDER),
        condition_ids=SENSITIVITY_CONDITION_ORDER,
        dense_id=DENSE_CONDITION,
        resamples=resamples,
        seed=seed,
        tolerance=RELATIVE_PPL_TOLERANCE,
    )
    if final_validation_analysis["n_articles"] != EXPECTED_VALIDATION_ARTICLES:
        raise ValueError("validation article coverage mismatch")
    checks["validation_coverage"] = {
        "passed": True,
        "rows": len(validation_raw),
        "conditions_total": len(expected_validation_conditions),
        "articles_per_condition": EXPECTED_VALIDATION_ARTICLES,
        "eligible_targets_per_condition": EXPECTED_VALIDATION_TARGETS,
        "final_six_conditions": len(CONDITION_ORDER),
        "exploratory_sensitivity_conditions": len(SENSITIVITY_CONDITION_ORDER),
    }

    saved_validation_summary = _read_csv(data / "saved_validation_summary.csv")
    validation_reference_rows = []
    for cid in CONDITION_ORDER:
        point = final_validation_analysis["points"][cid]
        interval = final_validation_analysis["intervals"][cid]["percent_perplexity_change_vs_dense"]
        status = final_validation_analysis["tolerance_table"][cid]["interval_status"]
        validation_reference_rows.append(
            {
                "condition_id": cid,
                "mean_nll_nats": point["mean_nll_nats"],
                "perplexity": point["perplexity"],
                "percent_perplexity_change_vs_dense": point["percent_perplexity_change_vs_dense"],
                "percent_ppl_ci_low": interval["ci95_low"],
                "percent_ppl_ci_high": interval["ci95_high"],
                "interval_status_5pct_ppl": status,
            }
        )
    for cid in SENSITIVITY_CONDITION_ORDER:
        point = sensitivity_validation_analysis["points"][cid]
        interval = sensitivity_validation_analysis["intervals"][cid]["percent_perplexity_change_vs_dense"]
        status = sensitivity_validation_analysis["tolerance_table"][cid]["interval_status"]
        validation_reference_rows.append(
            {
                "condition_id": cid,
                "mean_nll_nats": point["mean_nll_nats"],
                "perplexity": point["perplexity"],
                "percent_perplexity_change_vs_dense": point["percent_perplexity_change_vs_dense"],
                "percent_ppl_ci_low": interval["ci95_low"],
                "percent_ppl_ci_high": interval["ci95_high"],
                "interval_status_5pct_ppl": status,
            }
        )
    saved_validation_by_id = {row["condition_id"]: row for row in saved_validation_summary}
    if set(saved_validation_by_id) != set(expected_validation_conditions):
        raise ValueError("saved validation summary coverage mismatch")
    checks["validation_summary_vs_saved"] = _compare_rows(
        "recomputed validation summary vs saved validation evidence",
        validation_reference_rows,
        saved_validation_summary,
        key_fields=["condition_id"],
        numeric_fields=[
            "mean_nll_nats",
            "perplexity",
            "percent_perplexity_change_vs_dense",
            "percent_ppl_ci_low",
            "percent_ppl_ci_high",
        ],
        string_fields=["interval_status_5pct_ppl"],
    )

    sensitivity_conditions = _read_csv(data / "validation_sensitivity_conditions.csv")
    if [row["condition_id"] for row in sensitivity_conditions] != SENSITIVITY_CONDITION_ORDER:
        raise ValueError("validation sensitivity condition order mismatch")
    sensitivity_rows = []
    for row in sensitivity_conditions:
        cid = row["condition_id"]
        savings = _static_savings(geometry, row)
        point = sensitivity_validation_analysis["points"][cid]
        interval = sensitivity_validation_analysis["intervals"][cid]["percent_perplexity_change_vs_dense"]
        tol = sensitivity_validation_analysis["tolerance_table"][cid]
        sensitivity_rows.append(
            {
                **row,
                "rank": int(row["rank"]) if row["rank"] != "" else "",
                "alpha": float(row["alpha"]) if row["alpha"] != "" else "",
                "replaced_layer_count": int(row["replaced_layer_count"]),
                "exploratory": _as_bool(row["exploratory"]),
                "static_bf16_savings_mib": savings["static_bf16_savings_mib"],
                "nll_sum": point["nll_sum"],
                "token_count": point["token_count"],
                "mean_nll_nats": point["mean_nll_nats"],
                "perplexity": point["perplexity"],
                "extra_bits_per_token_vs_dense": point["extra_bits_per_token_vs_dense"],
                "percent_perplexity_change_vs_dense": point["percent_perplexity_change_vs_dense"],
                "percent_ppl_ci_low": interval["ci95_low"],
                "percent_ppl_ci_high": interval["ci95_high"],
                "point_within_5pct_ppl": tol["point_within_tolerance"],
                "interval_status_5pct_ppl": tol["interval_status"],
                "interval_completely_below_5pct": tol["interval_completely_below_tolerance"],
            }
        )
    validation_candidate_ids = [
        row["condition_id"]
        for row in sensitivity_rows
        if row["replaced_layer_count"] > 0 and _as_bool(row["interval_completely_below_5pct"])
    ]
    checks["validation_exploratory_candidate"] = {
        "passed": validation_candidate_ids == ["activation_aware_svd_r1536_layers0_7"],
        "only_interval_below_5pct_compressed_condition": validation_candidate_ids,
        "exploratory_conditions": sum(1 for row in sensitivity_rows if _as_bool(row["exploratory"])),
        "controls": sum(1 for row in sensitivity_rows if not _as_bool(row["exploratory"])),
    }

    # Generation request observations (validation prompts; not test timing).
    request_rows = _read_csv(data / "generation_requests.csv")
    if len(request_rows) != EXPECTED_REQUEST_ROWS:
        raise ValueError("generation request row count mismatch")
    request_keys = set()
    per_condition_batch: dict[tuple[str, int], int] = {}
    per_batch_block_set: dict[tuple[int, int, int], set[str]] = {}
    prompt_ids_by_key: dict[tuple[int, int, int], set[str]] = {}
    for row in request_rows:
        cid = row["condition_id"]
        batch = int(row["batch_size"])
        block = int(row["block_index"])
        set_id = int(row["request_set_id"])
        if cid not in CONDITION_ORDER:
            raise ValueError(f"unexpected request condition {cid}")
        key = (cid, batch, block, set_id)
        if key in request_keys:
            raise ValueError(f"duplicate request key {key}")
        request_keys.add(key)
        per_condition_batch[(cid, batch)] = per_condition_batch.get((cid, batch), 0) + 1
        per_batch_block_set.setdefault((batch, block, set_id), set()).add(cid)
        prompt_ids_by_key.setdefault((batch, block, set_id), set()).add(row["prompt_ids"])
        if int(row["prompt_tokens"]) != 128 or int(row["generated_tokens"]) != 64:
            raise ValueError("unexpected prompt/generated counts")
        if int(row["decode_steps_after_first_token"]) != 63:
            raise ValueError("unexpected decode steps")
        if row["attn_implementation"] != "eager" or row["cache_type"] != "DynamicCache":
            raise ValueError("unexpected generation runtime path")
        if int(row["final_cache_length"]) != 191 or not _as_bool(row["fresh_cache_started"]):
            raise ValueError("unexpected cache state")
        if _as_bool(row["early_stop_enabled"]):
            raise ValueError("early stop unexpectedly enabled")
    if set(per_condition_batch) != {(cid, b) for cid in CONDITION_ORDER for b in (1, 8)}:
        raise ValueError("missing condition/batch request coverage")
    if set(per_condition_batch.values()) != {EXPECTED_REQUESTS_PER_CONDITION_BATCH}:
        raise ValueError("request pairing count per condition/batch mismatch")
    if len(per_batch_block_set) != 2 * EXPECTED_REQUEST_BLOCKS * EXPECTED_REQUEST_SETS_PER_BLOCK:
        raise ValueError("batch/block/set key count mismatch")
    for key, conds in per_batch_block_set.items():
        if conds != set(CONDITION_ORDER):
            raise ValueError(f"unpaired request key {key}")
        if len(prompt_ids_by_key[key]) != 1:
            raise ValueError(f"prompt set mismatch at {key}")
    for batch in (1, 8):
        for block in range(EXPECTED_REQUEST_BLOCKS):
            for set_id in range(EXPECTED_REQUEST_SETS_PER_BLOCK):
                if (batch, block, set_id) not in per_batch_block_set:
                    raise ValueError(f"missing request set {batch}/{block}/{set_id}")

    block_order_rows = _read_csv(data / "generation_request_block_order.csv")
    block_orders: dict[int, list[str]] = {}
    for row in block_order_rows:
        block_orders.setdefault(int(row["block_index"]), []).append(row["condition_id"])
    if sorted(block_orders) != list(range(EXPECTED_REQUEST_BLOCKS)):
        raise ValueError("request block index set mismatch")
    for block, order in block_orders.items():
        if len(order) != len(CONDITION_ORDER) or set(order) != set(CONDITION_ORDER):
            raise ValueError(f"block {block} is not a condition permutation")
    distinct_block_orders = len({tuple(order) for order in block_orders.values()})
    if distinct_block_orders != EXPECTED_REQUEST_BLOCKS:
        raise ValueError("request block condition orders are not all distinct")
    for row in request_rows:
        block = int(row["block_index"])
        cid = row["condition_id"]
        expected_position = block_orders[block].index(cid)
        if int(row["condition_order_in_block"]) != expected_position:
            raise ValueError("request condition order does not match recorded block order")

    generation_analysis = h4.analyze_request_rows(
        request_rows,
        condition_ids=CONDITION_ORDER,
        dense_condition_id=DENSE_CONDITION,
        resamples=resamples,
        seed=seed,
    )
    request_summary_by_key = {
        (item["condition_id"], int(item["batch_size"])): item
        for item in generation_analysis["summaries"]
    }
    checks["generation_request_coverage"] = {
        "passed": True,
        "rows": len(request_rows),
        "conditions": len(CONDITION_ORDER),
        "batches": [1, 8],
        "blocks": EXPECTED_REQUEST_BLOCKS,
        "request_sets_per_block": EXPECTED_REQUEST_SETS_PER_BLOCK,
        "matched_requests_per_condition_per_batch": EXPECTED_REQUESTS_PER_CONDITION_BATCH,
        "all_paired_keys_complete": True,
        "prompt_set_ids_match_within_key": True,
        "distinct_condition_order_permutations": distinct_block_orders,
        "condition_order_matches_recorded_block_order": True,
        "runtime_all_eager_dynamiccache_final_cache_191": True,
        "five_blocks_single_job_note": "Five within-job randomized blocks; intervals describe within-job block variation only.",
    }

    condition_selected = {item["condition_id"]: item["selected_on_validation"] for item in conditions}
    request_summary_rows = []
    request_reference_rows = []
    for cid in CONDITION_ORDER:
        for batch in (1, 8):
            item = request_summary_by_key[(cid, batch)]
            metrics = item["metrics"]
            wall = metrics["wall_request_seconds"]
            event = metrics["request_event_seconds"]
            ttft = metrics["ttft_event_seconds"]
            decode = metrics["decode_per_token_event_seconds"]
            row = {
                "condition_id": cid,
                "batch_size": batch,
                "observations": item["observations"],
                "blocks": item["blocks"],
                "sets_per_block": item["sets_per_block"],
                "selected_on_validation": condition_selected[cid],
                "median_ttft_event_seconds": item["median_ttft_event_seconds"],
                "median_decode_per_token_event_seconds": item["median_decode_per_token_event_seconds"],
                "median_request_event_seconds": item["median_request_event_seconds"],
                "median_wall_request_seconds": item["median_wall_request_seconds"],
                "median_output_tokens_per_second_wall": item["median_output_tokens_per_second_wall"],
                "median_output_tokens_per_second_event": item["median_output_tokens_per_second_event"],
                "wall_request_ratio_of_sums_speedup": wall["ratio_of_sums_speedup"],
                "wall_request_median_paired_speedup": wall["median_paired_speedup"],
                "wall_request_ci95_low": wall["ratio_of_sums_ci95_low"],
                "wall_request_ci95_high": wall["ratio_of_sums_ci95_high"],
                "wall_request_block_spread_pct": wall["block_spread_pct_of_median_block_speedup"],
                "wall_request_spread_above_5pct": wall["spread_above_5pct"],
                "wall_request_near_noise": wall["near_noise"],
                "wall_request_win_near_noise": wall["win_near_noise"],
                "request_event_ratio_of_sums_speedup": event["ratio_of_sums_speedup"],
                "request_event_median_paired_speedup": event["median_paired_speedup"],
                "request_event_ci95_low": event["ratio_of_sums_ci95_low"],
                "request_event_ci95_high": event["ratio_of_sums_ci95_high"],
                "request_event_block_spread_pct": event["block_spread_pct_of_median_block_speedup"],
                "request_event_spread_above_5pct": event["spread_above_5pct"],
                "request_event_near_noise": event["near_noise"],
                "request_event_win_near_noise": event["win_near_noise"],
                "ttft_event_ratio_of_sums_speedup": ttft["ratio_of_sums_speedup"],
                "ttft_event_median_paired_speedup": ttft["median_paired_speedup"],
                "ttft_event_ci95_low": ttft["ratio_of_sums_ci95_low"],
                "ttft_event_ci95_high": ttft["ratio_of_sums_ci95_high"],
                "ttft_event_block_spread_pct": ttft["block_spread_pct_of_median_block_speedup"],
                "ttft_event_spread_above_5pct": ttft["spread_above_5pct"],
                "ttft_event_near_noise": ttft["near_noise"],
                "ttft_event_win_near_noise": ttft["win_near_noise"],
                "decode_per_token_event_ratio_of_sums_speedup": decode["ratio_of_sums_speedup"],
                "decode_per_token_event_median_paired_speedup": decode["median_paired_speedup"],
                "decode_per_token_event_ci95_low": decode["ratio_of_sums_ci95_low"],
                "decode_per_token_event_ci95_high": decode["ratio_of_sums_ci95_high"],
                "decode_per_token_event_block_spread_pct": decode[
                    "block_spread_pct_of_median_block_speedup"
                ],
                "decode_per_token_event_spread_above_5pct": decode["spread_above_5pct"],
                "decode_per_token_event_near_noise": decode["near_noise"],
                "decode_per_token_event_win_near_noise": decode["win_near_noise"],
            }
            request_reference_rows.append(dict(row))
            # Descriptive per-block median ranges (within-run spread support).
            matching = [
                r
                for r in request_rows
                if r["condition_id"] == cid and int(r["batch_size"]) == batch
            ]
            block_ranges = {}
            for metric, label in (
                ("wall_request_seconds", "wall_latency"),
                ("ttft_event_seconds", "ttft"),
                ("decode_per_token_event_seconds", "decode_per_token"),
                ("output_tokens_per_second_wall", "output_tokens_per_second_wall"),
            ):
                medians = []
                for block in range(EXPECTED_REQUEST_BLOCKS):
                    values = [
                        float(r[metric])
                        for r in matching
                        if int(r["block_index"]) == block
                    ]
                    medians.append(statistics.median(values))
                block_ranges[f"{label}_block_median_min"] = min(medians)
                block_ranges[f"{label}_block_median_max"] = max(medians)
            row.update(block_ranges)
            request_summary_rows.append(row)

    saved_request_summary = _read_csv(data / "saved_generation_request_summary.csv")
    request_numeric_fields = [
        "batch_size",
        "observations",
        "blocks",
        "sets_per_block",
        "median_ttft_event_seconds",
        "median_decode_per_token_event_seconds",
        "median_request_event_seconds",
        "median_wall_request_seconds",
        "median_output_tokens_per_second_wall",
        "median_output_tokens_per_second_event",
        "wall_request_ratio_of_sums_speedup",
        "wall_request_median_paired_speedup",
        "wall_request_ci95_low",
        "wall_request_ci95_high",
        "wall_request_block_spread_pct",
        "request_event_ratio_of_sums_speedup",
        "request_event_median_paired_speedup",
        "request_event_ci95_low",
        "request_event_ci95_high",
        "request_event_block_spread_pct",
        "ttft_event_ratio_of_sums_speedup",
        "ttft_event_median_paired_speedup",
        "ttft_event_ci95_low",
        "ttft_event_ci95_high",
        "ttft_event_block_spread_pct",
        "decode_per_token_event_ratio_of_sums_speedup",
        "decode_per_token_event_median_paired_speedup",
        "decode_per_token_event_ci95_low",
        "decode_per_token_event_ci95_high",
        "decode_per_token_event_block_spread_pct",
    ]
    request_string_fields = [
        "selected_on_validation",
        "wall_request_spread_above_5pct",
        "wall_request_near_noise",
        "wall_request_win_near_noise",
        "request_event_spread_above_5pct",
        "request_event_near_noise",
        "request_event_win_near_noise",
        "ttft_event_spread_above_5pct",
        "ttft_event_near_noise",
        "ttft_event_win_near_noise",
        "decode_per_token_event_spread_above_5pct",
        "decode_per_token_event_near_noise",
        "decode_per_token_event_win_near_noise",
    ]
    checks["generation_request_summary_vs_saved"] = _compare_rows(
        "recomputed request summary vs saved summary",
        request_reference_rows,
        saved_request_summary,
        key_fields=["condition_id", "batch_size"],
        numeric_fields=request_numeric_fields,
        string_fields=request_string_fields,
    )

    # Saved predictions and prediction comparison.
    prediction_phases = _read_csv(data / "generation_predictions_phases.csv")
    prediction_requests = _read_csv(data / "generation_predictions_requests.csv")
    request_plan = json.loads((data / "generation_request_plan.json").read_text(encoding="utf-8"))
    phase_prediction = {
        (row["condition_id"], int(row["batch_size"]), row["phase"]): row
        for row in prediction_phases
    }
    request_prediction = {
        (row["condition_id"], int(row["batch_size"])): row for row in prediction_requests
    }
    if len(phase_prediction) != 24 or len(request_prediction) != 12:
        raise ValueError("saved prediction coverage mismatch")
    for cid in CONDITION_ORDER:
        for batch in (1, 8):
            if (cid, batch, "prefill") not in phase_prediction or (cid, batch, "decode") not in phase_prediction:
                raise ValueError("missing saved phase prediction")
            if (cid, batch) not in request_prediction:
                raise ValueError("missing saved request prediction")

    comparison_rows = []
    for cid in CONDITION_ORDER:
        for batch in (1, 8):
            item = request_summary_by_key[(cid, batch)]
            mapping = [
                (
                    "full_model_phase",
                    "prefill",
                    prediction_phases,
                    "predicted_phase_speedup",
                    float(phase_prediction[(cid, batch, "prefill")]["predicted_phase_speedup"]),
                    item["metrics"]["ttft_event_seconds"],
                    "cuda_event_device_time",
                ),
                (
                    "full_model_phase",
                    "decode",
                    prediction_phases,
                    "predicted_phase_speedup",
                    float(phase_prediction[(cid, batch, "decode")]["predicted_phase_speedup"]),
                    item["metrics"]["decode_per_token_event_seconds"],
                    "cuda_event_device_time",
                ),
                (
                    "full_model_request",
                    "request_event_device",
                    prediction_requests,
                    "predicted_request_speedup",
                    float(request_prediction[(cid, batch)]["predicted_request_speedup"]),
                    item["metrics"]["request_event_seconds"],
                    "cuda_event_device_time",
                ),
                (
                    "full_model_request",
                    "request_wall_synchronized",
                    prediction_requests,
                    "predicted_request_speedup",
                    float(request_prediction[(cid, batch)]["predicted_request_speedup"]),
                    item["metrics"]["wall_request_seconds"],
                    "synchronized_wall_time",
                ),
            ]
            for level, phase, _source, _field, predicted, metric, domain in mapping:
                observed = metric["ratio_of_sums_speedup"]
                diff = predicted - observed
                comparison_rows.append(
                    {
                        "condition_id": cid,
                        "batch_size": batch,
                        "comparison_level": level,
                        "phase": phase,
                        "timing_domain": domain,
                        "predicted_speedup": predicted,
                        "observed_speedup_ratio_of_sums": observed,
                        "observed_median_paired_speedup": metric["median_paired_speedup"],
                        "predicted_minus_observed": diff,
                        "absolute_error": abs(diff),
                        "relative_error_vs_observed": diff / observed,
                        "observed_ci95_low": metric["ratio_of_sums_ci95_low"],
                        "observed_ci95_high": metric["ratio_of_sums_ci95_high"],
                        "predictions_provisional_due_to_f": bool(
                            request_plan["predictions_provisional_due_to_f_attribution"]
                        ),
                    }
                )
    saved_comparison = _read_csv(data / "saved_generation_prediction_comparison.csv")
    checks["generation_prediction_comparison_vs_saved"] = _compare_rows(
        "recomputed prediction comparison vs saved summary",
        comparison_rows,
        saved_comparison,
        key_fields=["condition_id", "batch_size", "comparison_level", "phase"],
        numeric_fields=[
            "predicted_speedup",
            "observed_speedup_ratio_of_sums",
            "observed_median_paired_speedup",
            "predicted_minus_observed",
            "absolute_error",
            "relative_error_vs_observed",
            "observed_ci95_low",
            "observed_ci95_high",
        ],
        string_fields=[
            "timing_domain",
            "predictions_provisional_due_to_f",
        ],
    )

    domain_map = {
        "prefill": ("full_model_phase", "prefill"),
        "decode": ("full_model_phase", "decode"),
        "wall_request": ("full_model_request", "request_wall_synchronized"),
        "cuda_request_crosscheck": ("full_model_request", "request_event_device"),
    }
    compressed_error_rows = []
    for domain in ("prefill", "decode", "wall_request", "cuda_request_crosscheck"):
        level, phase = domain_map[domain]
        pairs = [
            (row["predicted_speedup"], row["observed_speedup_ratio_of_sums"])
            for row in comparison_rows
            if row["condition_id"] != DENSE_CONDITION
            and row["comparison_level"] == level
            and row["phase"] == phase
        ]
        errors = [p - o for p, o in pairs]
        n = len(pairs)
        compressed_error_rows.append(
            {
                "timing_domain": domain,
                "n": n,
                "mae_speedup": sum(abs(e) for e in errors) / n,
                "signed_bias_pred_minus_obs": sum(errors) / n,
                "mare_observed_denominator": sum(
                    abs(e) / o for (p, o), e in zip(pairs, errors)
                )
                / n,
                "predicted_gain_gt1": sum(1 for p, o in pairs if p > 1.0),
                "observed_gain_gt1": sum(1 for p, o in pairs if o > 1.0),
                "both_gain_gt1": sum(1 for p, o in pairs if p > 1.0 and o > 1.0),
                "both_not_gain": sum(1 for p, o in pairs if p <= 1.0 and o <= 1.0),
            }
        )
    saved_compressed = _read_csv(data / "saved_generation_compressed_errors.csv")
    checks["compressed_prediction_errors_vs_saved"] = _compare_rows(
        "compressed-only prediction errors vs saved clarification",
        compressed_error_rows,
        saved_compressed,
        key_fields=["timing_domain"],
        numeric_fields=[
            "n",
            "mae_speedup",
            "signed_bias_pred_minus_obs",
            "mare_observed_denominator",
            "predicted_gain_gt1",
            "observed_gain_gt1",
            "both_gain_gt1",
            "both_not_gain",
        ],
    )

    pooled_errors = [
        row["predicted_speedup"] - row["observed_speedup_ratio_of_sums"]
        for row in comparison_rows
    ]
    pooled_rel = [
        error / row["observed_speedup_ratio_of_sums"]
        for error, row in zip(pooled_errors, comparison_rows)
    ]
    absolute = [abs(error) for error in pooled_errors]
    pooled_row = {
        "count": len(comparison_rows),
        "mae_speedup": sum(absolute) / len(absolute),
        "median_absolute_error_speedup": statistics.median(absolute),
        "max_absolute_error_speedup": max(absolute),
        "mean_signed_error_speedup": sum(pooled_errors) / len(pooled_errors),
        "mean_relative_error": sum(pooled_rel) / len(pooled_rel),
        "median_relative_error": statistics.median(pooled_rel),
    }
    saved_pooled = json.loads(
        (data / "saved_generation_pooled_prediction_error.json").read_text(encoding="utf-8")
    )
    pooled_map = {
        "count": pooled_row["count"],
        "mae_speedup": pooled_row["mae_speedup"],
        "median_absolute_error_speedup": pooled_row["median_absolute_error_speedup"],
        "max_absolute_error_speedup": pooled_row["max_absolute_error_speedup"],
        "mean_signed_error_speedup": pooled_row["mean_signed_error_speedup"],
        "mean_relative_error": pooled_row["mean_relative_error"],
        "median_relative_error": pooled_row["median_relative_error"],
    }
    saved_pooled_map = {
        "count": saved_pooled["count"],
        "mae_speedup": saved_pooled["mean_absolute_error_speedup"],
        "median_absolute_error_speedup": saved_pooled["median_absolute_error_speedup"],
        "max_absolute_error_speedup": saved_pooled["max_absolute_error_speedup"],
        "mean_signed_error_speedup": saved_pooled["mean_signed_error_speedup"],
        "mean_relative_error": saved_pooled["mean_relative_error"],
        "median_relative_error": saved_pooled["median_relative_error"],
    }
    checks["pooled_prediction_error_vs_saved"] = _compare_json_fields(
        "historical pooled prediction error (48 rows including dense) vs saved clarification",
        pooled_map,
        saved_pooled_map,
        list(pooled_map.keys()),
    )

    # Replay analyses: isolated layer-aggregated projection replay and block-8 replay.
    local_replay_rows = _read_csv(data / "generation_local_replay.csv")
    block_replay_rows = _read_csv(data / "generation_block_replay.csv")
    if len(local_replay_rows) != EXPECTED_REPLAY_LOCAL_ROWS:
        raise ValueError("local replay row count mismatch")
    if len(block_replay_rows) != EXPECTED_REPLAY_BLOCK_ROWS:
        raise ValueError("block replay row count mismatch")
    local_nonpositive = [
        r for r in local_replay_rows if float(r["dense_seconds"]) <= 0 or float(r["factored_seconds"]) <= 0
    ]
    block_nonpositive = [
        r for r in block_replay_rows if float(r["dense_seconds"]) <= 0 or float(r["factored_seconds"]) <= 0
    ]
    if local_nonpositive or block_nonpositive:
        raise ValueError("non-positive replay duration")
    if any(not _as_bool(r["block_copy_bias_preserved"]) or _as_bool(r["dense_block_mutated"]) for r in block_replay_rows):
        raise ValueError("block replay structural flag failed")
    local_summary = h4.analyze_microbenchmark_rows(
        local_replay_rows,
        group_fields=("condition_id", "phase", "batch_size"),
        resamples=resamples,
        seed=seed,
    )
    block_summary = h4.analyze_microbenchmark_rows(
        block_replay_rows,
        group_fields=("condition_id", "phase", "batch_size", "layer_index"),
        resamples=resamples,
        seed=seed,
    )
    local_summary.sort(
        key=lambda row: (
            list(CONDITION_ORDER).index(row["condition_id"]) if row["condition_id"] in CONDITION_ORDER else 99,
            row["phase"],
            int(row["batch_size"]),
        )
    )
    block_summary.sort(
        key=lambda row: (
            list(CONDITION_ORDER).index(row["condition_id"]) if row["condition_id"] in CONDITION_ORDER else 99,
            row["phase"],
            int(row["batch_size"]),
            int(row["layer_index"]),
        )
    )
    if len(local_summary) != 16 or len(block_summary) != 8:
        raise ValueError("replay summary group count mismatch")
    local_reference_rows = [
        {
            "condition_id": row["condition_id"],
            "phase": row["phase"],
            "batch_size": row["batch_size"],
            "observations": row["observations"],
            "blocks": row["blocks"],
            "ratio_of_sums_speedup": row["ratio_of_sums_speedup"],
            "median_paired_speedup": row["median_paired_speedup"],
            "mean_paired_speedup": row["mean_paired_speedup"],
            "dense_seconds_sum": row["dense_seconds_sum"],
            "factored_seconds_sum": row["factored_seconds_sum"],
            "ratio_of_sums_ci95_low": row["ratio_of_sums_ci95_low"],
            "ratio_of_sums_ci95_high": row["ratio_of_sums_ci95_high"],
            "block_spread_pct_of_median_block_speedup": row[
                "block_spread_pct_of_median_block_speedup"
            ],
            "spread_above_5pct": row["spread_above_5pct"],
            "near_noise": row["near_noise"],
        }
        for row in local_summary
    ]
    checks["local_replay_vs_saved"] = _compare_rows(
        "recomputed layer-aggregated projection replay vs saved summary",
        local_reference_rows,
        _read_csv(data / "saved_generation_local_replay_combined.csv"),
        key_fields=["condition_id", "phase", "batch_size"],
        numeric_fields=[
            "batch_size",
            "observations",
            "blocks",
            "ratio_of_sums_speedup",
            "median_paired_speedup",
            "mean_paired_speedup",
            "dense_seconds_sum",
            "factored_seconds_sum",
            "ratio_of_sums_ci95_low",
            "ratio_of_sums_ci95_high",
            "block_spread_pct_of_median_block_speedup",
        ],
        string_fields=["spread_above_5pct", "near_noise"],
    )
    block_reference_rows = [
        {
            "condition_id": row["condition_id"],
            "phase": row["phase"],
            "batch_size": row["batch_size"],
            "layer_index": row["layer_index"],
            "observations": row["observations"],
            "blocks": row["blocks"],
            "ratio_of_sums_speedup": row["ratio_of_sums_speedup"],
            "median_paired_speedup": row["median_paired_speedup"],
            "dense_seconds_sum": row["dense_seconds_sum"],
            "factored_seconds_sum": row["factored_seconds_sum"],
            "ratio_of_sums_ci95_low": row["ratio_of_sums_ci95_low"],
            "ratio_of_sums_ci95_high": row["ratio_of_sums_ci95_high"],
            "block_spread_pct_of_median_block_speedup": row[
                "block_spread_pct_of_median_block_speedup"
            ],
            "spread_above_5pct": row["spread_above_5pct"],
            "near_noise": row["near_noise"],
        }
        for row in block_summary
    ]
    checks["block_replay_vs_saved"] = _compare_rows(
        "recomputed block-8 replay vs saved summary",
        block_reference_rows,
        _read_csv(data / "saved_generation_block_replay_summary.csv"),
        key_fields=["condition_id", "phase", "batch_size", "layer_index"],
        numeric_fields=[
            "batch_size",
            "layer_index",
            "observations",
            "blocks",
            "ratio_of_sums_speedup",
            "median_paired_speedup",
            "dense_seconds_sum",
            "factored_seconds_sum",
            "ratio_of_sums_ci95_low",
            "ratio_of_sums_ci95_high",
            "block_spread_pct_of_median_block_speedup",
        ],
        string_fields=["spread_above_5pct", "near_noise"],
    )
    checks["replay_coverage"] = {
        "passed": True,
        "local_replay_rows": len(local_replay_rows),
        "local_replay_groups": len(local_summary),
        "local_replay_observations_per_group": sorted({row["observations"] for row in local_summary}),
        "block_replay_rows": len(block_replay_rows),
        "block_replay_groups": len(block_summary),
        "block_replay_observations_per_group": sorted({row["observations"] for row in block_summary}),
        "block_replay_layer": sorted({int(row["layer_index"]) for row in block_replay_rows}),
        "block_replay_structural_flags_ok": True,
    }

    # AA r=1024 measurement levels (gain disappearance).
    aa_levels = []
    for batch in (1, 8):
        for phase in ("prefill", "decode"):
            local = next(
                row
                for row in local_summary
                if row["condition_id"] == "activation_aware_svd_r1024"
                and row["phase"] == phase
                and int(row["batch_size"]) == batch
            )
            block = next(
                row
                for row in block_summary
                if row["condition_id"] == "activation_aware_svd_r1024"
                and row["phase"] == phase
                and int(row["batch_size"]) == batch
            )
            predicted_row = phase_prediction[("activation_aware_svd_r1024", batch, phase)]
            observed_metric = request_summary_by_key[("activation_aware_svd_r1024", batch)]["metrics"][
                "ttft_event_seconds" if phase == "prefill" else "decode_per_token_event_seconds"
            ]
            aa_levels.append(
                {
                    "condition_id": "activation_aware_svd_r1024",
                    "batch_size": batch,
                    "phase": phase,
                    "level": "isolated_projection_layer_aggregated",
                    "speedup": local["ratio_of_sums_speedup"],
                    "ci95_low": local["ratio_of_sums_ci95_low"],
                    "ci95_high": local["ratio_of_sums_ci95_high"],
                    "observations": local["observations"],
                    "blocks": local["blocks"],
                    "note": "Isolated dense vs factored linear operator replay over captured dense inputs, aggregated across all 16 layers; 200 paired observations (100 per layer half), 5 blocks, ratio of sums.",
                }
            )
            aa_levels.append(
                {
                    "condition_id": "activation_aware_svd_r1024",
                    "batch_size": batch,
                    "phase": phase,
                    "level": "block8_replay",
                    "speedup": block["ratio_of_sums_speedup"],
                    "ci95_low": block["ratio_of_sums_ci95_low"],
                    "ci95_high": block["ratio_of_sums_ci95_high"],
                    "observations": block["observations"],
                    "blocks": block["blocks"],
                    "note": "Single GPTNeoX block-8 module forward with matched inputs, positions and immutable cache snapshot; 100 paired observations, 5 blocks, ratio of sums; distinct from the layer-aggregated linear-op replay.",
                }
            )
            aa_levels.append(
                {
                    "condition_id": "activation_aware_svd_r1024",
                    "batch_size": batch,
                    "phase": phase,
                    "level": "predicted_full_phase_amdahl",
                    "speedup": float(predicted_row["predicted_phase_speedup"]),
                    "ci95_low": "",
                    "ci95_high": "",
                    "observations": "",
                    "blocks": "",
                    "note": "Saved prediction point from S_pred = 1 / ((1 - f) + f / S); no interval; saved before scored compressed timing. f from instrumented dense pass, S from isolated projection replay.",
                }
            )
            aa_levels.append(
                {
                    "condition_id": "activation_aware_svd_r1024",
                    "batch_size": batch,
                    "phase": phase,
                    "level": "observed_full_phase",
                    "speedup": observed_metric["ratio_of_sums_speedup"],
                    "ci95_low": observed_metric["ratio_of_sums_ci95_low"],
                    "ci95_high": observed_metric["ratio_of_sums_ci95_high"],
                    "observations": 25,
                    "blocks": 5,
                    "note": "Observed full-model phase speedup from CUDA event TTFT (prefill) or decode time per token (decode); ratio of sums over 25 paired requests, 5 blocks.",
                }
            )
        wall_metric = request_summary_by_key[("activation_aware_svd_r1024", batch)]["metrics"][
            "wall_request_seconds"
        ]
        aa_levels.append(
            {
                "condition_id": "activation_aware_svd_r1024",
                "batch_size": batch,
                "phase": "request",
                "level": "observed_wall_request",
                "speedup": wall_metric["ratio_of_sums_speedup"],
                "ci95_low": wall_metric["ratio_of_sums_ci95_low"],
                "ci95_high": wall_metric["ratio_of_sums_ci95_high"],
                "observations": 25,
                "blocks": 5,
                "note": "Observed full-model synchronized wall request speedup; ratio of sums over 25 paired requests, 5 blocks. Batch 8 request is reported separately; not pooled with batch 1.",
            }
        )

    # Separate batch-1 text path.
    text_rows = _read_csv(data / "generation_text_path.csv")
    if len(text_rows) != EXPECTED_TEXT_PATH_ROWS:
        raise ValueError("text path row count mismatch")
    if any(
        int(row["batch_size"]) != 1
        or int(row["prompt_length"]) != 128
        or int(row["generated_tokens"]) != 64
        or int(row["decode_steps_after_first_token"]) != 63
        or int(row["final_cache_length"]) != 191
        or not _as_bool(row["raw_text_token_roundtrip_exact"])
        or _as_bool(row["decoded_text_returned"])
        for row in text_rows
    ):
        raise ValueError("text path coverage or flags invalid")
    text_summary_rows = []
    for cid in CONDITION_ORDER:
        subset = [row for row in text_rows if row["condition_id"] == cid]
        blocks = {int(row["block_index"]) for row in subset}
        if len(subset) != 5 or blocks != set(range(5)):
            raise ValueError(f"text path coverage mismatch {cid}")
        text_summary_rows.append(
            {
                "condition_id": cid,
                "batch_size": 1,
                "observations": len(subset),
                "blocks": len(blocks),
                "all_raw_text_token_roundtrip_exact": True,
                "median_generation_wall_seconds": statistics.median(
                    float(row["generation_wall_seconds"]) for row in subset
                ),
                "median_total_wall_seconds": statistics.median(
                    float(row["total_wall_seconds"]) for row in subset
                ),
                "median_tokenization_seconds": statistics.median(
                    float(row["tokenization_seconds"]) for row in subset
                ),
                "median_transfer_seconds": statistics.median(
                    float(row["transfer_seconds"]) for row in subset
                ),
                "median_device_to_host_seconds": statistics.median(
                    float(row["device_to_host_seconds"]) for row in subset
                ),
                "median_decode_text_seconds": statistics.median(
                    float(row["decode_text_seconds"]) for row in subset
                ),
                "decoded_text_returned": False,
                "note": "Separate batch-1 raw-text path; not the primary device-resident metric and not timed as part of the request matrix.",
            }
        )
    checks["text_path_coverage"] = {
        "passed": True,
        "rows": len(text_rows),
        "conditions": len(CONDITION_ORDER),
        "blocks_per_condition": 5,
        "batch_size": 1,
        "raw_text_token_roundtrip_exact_all": True,
        "decoded_text_returned_any": False,
    }

    # Warm-up and request-plan context.
    warmup_rows = _read_csv(data / "generation_warmup_requests.csv")
    if len(warmup_rows) != EXPECTED_WARMUP_ROWS:
        raise ValueError("warmup row count mismatch")
    warmup_pairs: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in warmup_rows:
        warmup_pairs.setdefault((row["condition_id"], int(row["batch_size"])), []).append(row)
    if set(warmup_pairs) != {(cid, b) for cid in CONDITION_ORDER for b in (1, 8)}:
        raise ValueError("warmup coverage mismatch")
    for key, rows in warmup_pairs.items():
        if len(rows) != 2 or sorted(int(r["warmup_iteration"]) for r in rows) != [0, 1]:
            raise ValueError(f"warmup iterations mismatch {key}")
        if any(int(r["final_cache_length"]) != 191 for r in rows):
            raise ValueError("warmup cache length mismatch")
        if _as_bool(rows[0]["stable_after"]) or not _as_bool(rows[1]["stable_after"]):
            raise ValueError("warmup stability flags unexpected")
    checks["warmup_and_request_plan"] = {
        "passed": True,
        "warmup_rows": len(warmup_rows),
        "warmup_iterations_per_condition_batch": 2,
        "stable_after_second_request_all_pairs": True,
        "blocks": request_plan["blocks"],
        "request_sets_per_block": request_plan["request_sets_per_block"],
        "symmetric_reduction_applied": request_plan["symmetric_reduction_applied"],
        "independent_of_method_wins": request_plan["independent_of_method_wins"],
        "predictions_saved_before_scored_compressed_timings": request_plan[
            "predictions_saved_before_scored_compressed_timings"
        ],
        "predictions_provisional_due_to_f_attribution": request_plan[
            "predictions_provisional_due_to_f_attribution"
        ],
        "f_attribution_reliable": request_plan["f_attribution_reliable"],
        "warmup_rule": request_plan["warmup_rule"],
    }

    # Dense-fraction profiling runs and clean dense baseline.
    profile_runs = _read_csv(data / "generation_profile_runs.csv")
    if len(profile_runs) != EXPECTED_PROFILE_RUNS:
        raise ValueError("profiling run count mismatch")
    profiling_rows = []
    for batch in (1, 8):
        for phase in ("prefill", "decode"):
            subset = [
                row
                for row in profile_runs
                if int(row["batch_size"]) == batch and row["phase"] == phase
            ]
            if len(subset) != 3:
                raise ValueError("profiling runs per batch/phase mismatch")
            f_all = [float(row["f_all_layers"]) for row in subset]
            f_partial = [float(row["f_partial_layers"]) for row in subset]
            ratios = [float(row["instrumented_over_clean_phase_ratio"]) for row in subset]
            clean = [float(row["clean_dense_phase_seconds"]) for row in subset]
            instrumented = [float(row["instrumented_phase_seconds"]) for row in subset]
            profiling_rows.append(
                {
                    "batch_size": batch,
                    "phase": phase,
                    "runs": len(subset),
                    "clean_dense_phase_seconds_median": statistics.median(clean),
                    "instrumented_phase_seconds_median": statistics.median(instrumented),
                    "f_all_layers": statistics.median(f_all),
                    "f_all_layers_min": min(f_all),
                    "f_all_layers_max": max(f_all),
                    "f_layers0_7": statistics.median(f_partial),
                    "f_layers0_7_min": min(f_partial),
                    "f_layers0_7_max": max(f_partial),
                    "f_all_instrumented_denominator_median": statistics.median(
                        float(row["f_all_instrumented_denominator"]) for row in subset
                    ),
                    "instrumented_over_clean_phase_ratio_median": statistics.median(ratios),
                    "instrumented_over_clean_phase_ratio_min": min(ratios),
                    "instrumented_over_clean_phase_ratio_max": max(ratios),
                    "f_attribution_reliable": True,
                    "note": "Instrumented dense pass; perturbation quantified by instrumented/clean ratio; predictions are not refit to observed compressed timings.",
                }
            )
    saved_profiling = json.loads(
        (data / "saved_generation_profiling_summary.json").read_text(encoding="utf-8")
    )
    profiling_failures = []
    max_profile_diff = 0.0
    profile_fields = [
        "clean_dense_phase_seconds",
        "instrumented_phase_seconds_median",
        "f_all_layers",
        "f_all_layers_min",
        "f_all_layers_max",
        "f_layers0_7",
        "f_layers0_7_min",
        "f_layers0_7_max",
        "f_other_layers",
        "f_all_instrumented_denominator_median",
        "instrumented_over_clean_phase_ratio_median",
    ]
    for row in profiling_rows:
        saved = saved_profiling["by_batch"][str(row["batch_size"])][row["phase"]]
        recomputed_map = {
            "clean_dense_phase_seconds": row["clean_dense_phase_seconds_median"],
            "instrumented_phase_seconds_median": row["instrumented_phase_seconds_median"],
            "f_all_layers": row["f_all_layers"],
            "f_all_layers_min": row["f_all_layers_min"],
            "f_all_layers_max": row["f_all_layers_max"],
            "f_layers0_7": row["f_layers0_7"],
            "f_layers0_7_min": row["f_layers0_7_min"],
            "f_layers0_7_max": row["f_layers0_7_max"],
            "f_all_instrumented_denominator_median": row[
                "f_all_instrumented_denominator_median"
            ],
            "instrumented_over_clean_phase_ratio_median": row[
                "instrumented_over_clean_phase_ratio_median"
            ],
        }
        for field in recomputed_map:
            a = recomputed_map[field]
            b = float(saved[field])
            diff = abs(a - b)
            max_profile_diff = max(max_profile_diff, diff)
            if diff > REF_ABS_TOL + REF_REL_TOL * abs(b):
                profiling_failures.append(
                    {"batch": row["batch_size"], "phase": row["phase"], "field": field, "recomputed": a, "saved": b}
                )
        for field in ("f_other_layers",):
            a = statistics.median(
                float(r[field]) for r in profile_runs
                if int(r["batch_size"]) == row["batch_size"] and r["phase"] == row["phase"]
            )
            b = float(saved[field])
            max_profile_diff = max(max_profile_diff, abs(a - b))
            if abs(a - b) > REF_ABS_TOL + REF_REL_TOL * abs(b):
                profiling_failures.append(
                    {"batch": row["batch_size"], "phase": row["phase"], "field": field, "recomputed": a, "saved": b}
                )
        ratio_range = saved["instrumented_over_clean_phase_ratio_range"]
        a_low, a_high = row["instrumented_over_clean_phase_ratio_min"], row["instrumented_over_clean_phase_ratio_max"]
        b_low, b_high = float(ratio_range[0]), float(ratio_range[1])
        for a, b in ((a_low, b_low), (a_high, b_high)):
            max_profile_diff = max(max_profile_diff, abs(a - b))
            if abs(a - b) > REF_ABS_TOL + REF_REL_TOL * abs(b):
                profiling_failures.append(
                    {"batch": row["batch_size"], "phase": row["phase"], "field": "ratio_range", "recomputed": a, "saved": b}
                )
    # Saved predictions' f must equal the profiled medians used for all/partial.
    for row in prediction_phases:
        cid = row["condition_id"]
        batch = int(row["batch_size"])
        phase = row["phase"]
        profile = next(
            item for item in profiling_rows if item["batch_size"] == batch and item["phase"] == phase
        )
        expected_f = (
            0.0
            if cid == DENSE_CONDITION
            else (
                profile["f_layers0_7"]
                if row["replaced_group"] == "layers0_7"
                else profile["f_all_layers"]
            )
        )
        if abs(float(row["f_dense_fraction"]) - expected_f) > REF_ABS_TOL + REF_REL_TOL * abs(expected_f):
            profiling_failures.append(
                {"condition_id": cid, "batch": batch, "phase": phase, "field": "prompt_f_dense_fraction"}
            )
    checks["profiling_vs_saved"] = {
        "passed": not profiling_failures,
        "rows": len(profiling_rows),
        "max_abs_diff": max_profile_diff,
        "abs_tolerance": REF_ABS_TOL,
        "rel_tolerance": REF_REL_TOL,
        "failures": profiling_failures[:10],
    }

    clean_baseline_rows = _read_csv(data / "generation_dense_clean_baseline.csv")
    if len(clean_baseline_rows) != 6:
        raise ValueError("dense clean baseline row count mismatch")
    baseline_failures = []
    baseline_summary = []
    for batch in (1, 8):
        subset = [row for row in clean_baseline_rows if int(row["batch_size"]) == batch]
        if len(subset) != 3:
            raise ValueError("dense clean baseline coverage mismatch")
        medians = {
            "prefill": statistics.median(float(row["ttft_event_seconds"]) for row in subset),
            "decode": statistics.median(float(row["decode_total_event_seconds"]) for row in subset),
        }
        baseline_summary.append(
            {
                "batch_size": batch,
                "observations": len(subset),
                "median_ttft_event_seconds": medians["prefill"],
                "median_decode_total_event_seconds": medians["decode"],
                "median_request_event_seconds": statistics.median(
                    float(row["request_event_seconds"]) for row in subset
                ),
                "median_wall_request_seconds": statistics.median(
                    float(row["wall_request_seconds"]) for row in subset
                ),
            }
        )
        for phase in ("prefill", "decode"):
            saved_pred = float(phase_prediction[(DENSE_CONDITION, batch, phase)]["dense_phase_seconds"])
            if abs(saved_pred - medians[phase]) > REF_ABS_TOL + REF_REL_TOL * abs(saved_pred):
                baseline_failures.append(
                    {"batch": batch, "phase": phase, "saved_prediction_dense_phase_seconds": saved_pred, "recomputed_median": medians[phase]}
                )
            saved_profile = float(saved_profiling["by_batch"][str(batch)][phase]["clean_dense_phase_seconds"])
            if abs(saved_profile - medians[phase]) > REF_ABS_TOL + REF_REL_TOL * abs(saved_profile):
                baseline_failures.append(
                    {"batch": batch, "phase": phase, "saved_profile_clean_phase_seconds": saved_profile, "recomputed_median": medians[phase]}
                )
    checks["dense_clean_baseline"] = {
        "passed": not baseline_failures,
        "rows": len(clean_baseline_rows),
        "failures": baseline_failures[:10],
    }

    # Memory probe (pilot allocator context, separate from static savings).
    memory_rows = _read_csv(data / "generation_memory_probe.csv")
    if len(memory_rows) != EXPECTED_MEMORY_PROBE_ROWS:
        raise ValueError("memory probe row count mismatch")
    memory_table_rows = []
    for row in memory_rows:
        memory_table_rows.append(
            {
                "condition_id": row["condition_id"],
                "batch_size": int(row["batch_size"]),
                "shared_baseline_allocated_mib": int(row["shared_baseline_allocated_bytes"]) / (1024.0 * 1024.0),
                "shared_baseline_reserved_mib": int(row["shared_baseline_reserved_bytes"]) / (1024.0 * 1024.0),
                "baseline_before_request_allocated_mib": int(row["baseline_before_request_allocated_bytes"]) / (1024.0 * 1024.0),
                "peak_allocated_mib": int(row["peak_allocated_bytes"]) / (1024.0 * 1024.0),
                "peak_reserved_mib": int(row["peak_reserved_bytes"]) / (1024.0 * 1024.0),
                "incremental_peak_above_shared_baseline_allocated_mib": int(
                    row["incremental_peak_above_shared_baseline_allocated_bytes"]
                )
                / (1024.0 * 1024.0),
            }
        )
    saved_memory = json.loads(
        (data / "saved_generation_memory_summary.json").read_text(encoding="utf-8")
    )
    shared_values = {
        int(row["shared_baseline_allocated_bytes"]) for row in memory_rows
    }
    shared_reserved = {
        int(row["shared_baseline_reserved_bytes"]) for row in memory_rows
    }
    memory_failures = []
    if len(shared_values) != 1 or list(shared_values)[0] != int(saved_memory["shared_baseline_allocated_bytes"]):
        memory_failures.append({"field": "shared_baseline_allocated_bytes"})
    if len(shared_reserved) != 1 or list(shared_reserved)[0] != int(saved_memory["shared_baseline_reserved_bytes"]):
        memory_failures.append({"field": "shared_baseline_reserved_bytes"})
    max_peak_allocated = max(int(row["peak_allocated_bytes"]) for row in memory_rows)
    max_peak_reserved = max(int(row["peak_reserved_bytes"]) for row in memory_rows)
    if max_peak_allocated != int(saved_memory["per_request_max_peak_allocated_bytes"]):
        memory_failures.append({"field": "per_request_max_peak_allocated_bytes"})
    if max_peak_reserved != int(saved_memory["per_request_max_peak_reserved_bytes"]):
        memory_failures.append({"field": "per_request_max_peak_reserved_bytes"})
    checks["memory_probe_vs_saved"] = {
        "passed": not memory_failures,
        "rows": len(memory_rows),
        "failures": memory_failures,
    }

    # Diagnostics summary (BF16 cache checks and selected FP32 controls).
    diagnostics_rows = _read_csv(data / "generation_bf16_diagnostics_summary.csv")
    fp32_rows = _read_csv(data / "generation_fp32_controls.csv")
    diagnostics_context = json.loads(
        (data / "generation_diagnostics_context.json").read_text(encoding="utf-8")
    )
    if len(diagnostics_rows) != 6 or len(fp32_rows) != EXPECTED_FP32_CONTROLS:
        raise ValueError("diagnostics coverage mismatch")
    diag_failures = []
    if sum(int(row["original_bf16_screen_exceeded_count"]) for row in diagnostics_rows) != int(
        diagnostics_context["original_screen_exceedances_total"]
    ):
        diag_failures.append({"field": "original_screen_exceedances_total"})
    if sum(int(row["greedy_mismatch_count_total"]) for row in diagnostics_rows) != int(
        diagnostics_context["greedy_mismatches_total"]
    ):
        diag_failures.append({"field": "greedy_mismatches_total"})
    if sum(int(row["near_tie_mismatch_count_total"]) for row in diagnostics_rows) != int(
        diagnostics_context["near_tie_greedy_mismatches_total"]
    ):
        diag_failures.append({"field": "near_tie_greedy_mismatches_total"})
    if sum(int(row["large_margin_greedy_change_count_total"]) for row in diagnostics_rows) != int(
        diagnostics_context["large_margin_greedy_changes_total"]
    ):
        diag_failures.append({"field": "large_margin_greedy_changes_total"})
    if not all(
        _as_bool(row["original_bf16_screen_passed"]) is False
        or int(row["original_bf16_screen_exceeded_count"]) == 0
        or _as_bool(row["native_bf16_discrepancy_disclosed"])
        for row in diagnostics_rows
    ):
        diag_failures.append({"field": "screen_disclosure"})
    fp32_by_variant: dict[str, int] = {}
    for row in fp32_rows:
        fp32_by_variant[row["condition_id"]] = fp32_by_variant.get(row["condition_id"], 0) + 1
    if len(fp32_rows) != int(diagnostics_context["fp32_selected_cases"]):
        diag_failures.append({"field": "fp32_selected_cases"})
    for row in fp32_rows:
        if not all(
            _as_bool(row[field])
            for field in (
                "fp32_screen_passed",
                "fp32_substantial_reduction_passed",
                "autocast_disabled",
                "tf32_matmul_disabled",
                "tf32_cudnn_disabled",
                "all_floating_tensors_float32",
                "no_bf16_floating_tensors",
                "logits_and_hidden_float32",
                "original_bf16_restored_exact_output",
                "original_bf16_restored_dtype_audit_ok",
            )
        ):
            diag_failures.append(
                {"field": "fp32_control_flags", "condition_id": row["condition_id"]}
            )
    if not (
        _as_bool(diagnostics_context["tiny_gpt_neox_all_passed"])
        and int(diagnostics_context["tiny_gpt_neox_checks_passed"])
        == int(diagnostics_context["tiny_gpt_neox_checks_total"])
        and _as_bool(diagnostics_context["dense_roundtrip_precheck_passed"])
        and _as_bool(diagnostics_context["dense_roundtrip_restored_dtype_map_exact"])
        and int(diagnostics_context["dense_roundtrip_initial_bf16_tensors"]) == 196
        and int(diagnostics_context["dense_roundtrip_initial_fp32_buffers"]) == 2
        and int(diagnostics_context["dense_roundtrip_restored_bf16_tensors"]) == 196
        and int(diagnostics_context["dense_roundtrip_restored_fp32_buffers"]) == 2
    ):
        diag_failures.append({"field": "context_flags"})
    diagnostics_table_rows = []
    for row in diagnostics_rows:
        cid = row["condition_id"]
        diagnostics_table_rows.append(
            {
                **row,
                "fp32_selected_case_count": fp32_by_variant.get(cid, 0),
            }
        )
    checks["diagnostics_summary"] = {
        "passed": not diag_failures,
        "bf16_variants": len(diagnostics_rows),
        "fp32_selected_cases": len(fp32_rows),
        "screen_exceedances_total": diagnostics_context["original_screen_exceedances_total"],
        "greedy_mismatches_total": diagnostics_context["greedy_mismatches_total"],
        "near_tie_greedy_mismatches_total": diagnostics_context["near_tie_greedy_mismatches_total"],
        "large_margin_greedy_changes_total": diagnostics_context["large_margin_greedy_changes_total"],
        "A_vs_B_exact_all_variants": diagnostics_context["A_vs_B_exact_all_variants"],
        "D_vs_C_exact_all_variants": diagnostics_context["D_vs_C_exact_all_variants"],
        "fp32_screen_all_passed": diagnostics_context["fp32_all_selected_screens_passed"],
        "fp32_restoration_all_exact": diagnostics_context["fp32_all_selected_restored_exact_output"]
        and diagnostics_context["fp32_all_selected_restored_dtype_map"],
        "failures": diag_failures,
    }

    # Matched local diagnostic (1,024 spread validation positions).
    local_error_rows = _read_csv(data / "local_projection_errors.csv")
    matched_controls_rows = _read_csv(data / "matched_controls.csv")
    propagated_rows = _read_csv(data / "propagated_deviation.csv")
    if len(local_error_rows) != 32 or len(matched_controls_rows) != 5 or len(propagated_rows) != 32:
        raise ValueError("local diagnostic row counts mismatch")
    local_by_key = {(row["variant_id"], int(row["layer_index"])): row for row in local_error_rows}
    comparison_by_layer = []
    aa_lower_layers = 0
    t_lower_layers = 0
    for layer in range(16):
        aa = local_by_key[("activation_aware_svd_r1024", layer)]
        tt = local_by_key[("truncated_svd_r1536", layer)]
        aa_err = float(aa["relative_squared_error"])
        t_err = float(tt["relative_squared_error"])
        recomputed_ratio = float(aa["numerator_squared"]) / float(aa["denominator_squared"])
        if abs(recomputed_ratio - aa_err) > REF_ABS_TOL + REF_REL_TOL * abs(aa_err):
            raise ValueError("local projection error recomputation mismatch")
        paired_change = (aa_err - t_err) / t_err * 100.0
        if aa_err < t_err:
            aa_lower_layers += 1
        elif t_err < aa_err:
            t_lower_layers += 1
        comparison_by_layer.append(
            {
                "layer_index": layer,
                "activation_aware_svd_r1024_relative_squared_error": aa_err,
                "truncated_svd_r1536_relative_squared_error": t_err,
                "paired_percent_change_aa_minus_truncated": paired_change,
                "lower_error_variant": (
                    "activation_aware_svd_r1024"
                    if aa_err < t_err
                    else ("truncated_svd_r1536" if t_err < aa_err else "tie")
                ),
            }
        )
    matched_by_variant = {row["variant"]: row for row in matched_controls_rows}
    subset_dense = float(matched_by_variant["dense"]["subset_mean_nll"])
    aa_subset = float(matched_by_variant["activation_aware_svd_r1024"]["subset_mean_nll"])
    t_subset = float(matched_by_variant["truncated_svd_r1536"]["subset_mean_nll"])
    checks["local_diagnostic"] = {
        "passed": aa_lower_layers + t_lower_layers == 16,
        "layers": 16,
        "selected_positions": 1024,
        "validation_articles": EXPECTED_VALIDATION_ARTICLES,
        "aa1024_lower_local_error_layers": aa_lower_layers,
        "t1536_lower_local_error_layers": t_lower_layers,
        "ties": 16 - aa_lower_layers - t_lower_layers,
        "aa1024_median_local_error": statistics.median(
            float(row["relative_squared_error"])
            for row in local_error_rows
            if row["variant_id"] == "activation_aware_svd_r1024"
        ),
        "t1536_median_local_error": statistics.median(
            float(row["relative_squared_error"])
            for row in local_error_rows
            if row["variant_id"] == "truncated_svd_r1536"
        ),
        "subset_dense_mean_nll": subset_dense,
        "aa1024_subset_mean_nll": aa_subset,
        "t1536_subset_mean_nll": t_subset,
        "aa1024_subset_kl_nats": float(
            matched_by_variant["activation_aware_svd_r1024"]["subset_mean_forward_kl_nats"]
        ),
        "t1536_subset_kl_nats": float(
            matched_by_variant["truncated_svd_r1536"]["subset_mean_forward_kl_nats"]
        ),
    }

    # Release table and H3 tables.
    release_rows = []
    validation_summary_rows = []
    for cid in CONDITION_ORDER:
        condition = next(item for item in conditions if item["condition_id"] == cid)
        point = heldout_analysis["points"][cid]
        interval = heldout_analysis["intervals"][cid]["percent_perplexity_change_vs_dense"]
        tol = heldout_analysis["tolerance_table"][cid]
        validation_point = final_validation_analysis["points"][cid]
        validation_interval = final_validation_analysis["intervals"][cid][
            "percent_perplexity_change_vs_dense"
        ]
        validation_tol = final_validation_analysis["tolerance_table"][cid]
        validation_summary_rows.append(
            {
                "condition_id": cid,
                "mean_nll_nats": validation_point["mean_nll_nats"],
                "perplexity": validation_point["perplexity"],
                "extra_bits_per_token_vs_dense": validation_point["extra_bits_per_token_vs_dense"],
                "percent_perplexity_change_vs_dense": validation_point[
                    "percent_perplexity_change_vs_dense"
                ],
                "percent_ppl_ci95_low": validation_interval["ci95_low"],
                "percent_ppl_ci95_high": validation_interval["ci95_high"],
                "point_within_5pct_ppl": validation_tol["point_within_tolerance"],
                "interval_status_5pct_ppl": validation_tol["interval_status"],
            }
        )
        wall1 = request_summary_by_key[(cid, 1)]["metrics"]["wall_request_seconds"]
        wall8 = request_summary_by_key[(cid, 8)]["metrics"]["wall_request_seconds"]
        meets_savings = condition["static_bf16_savings_bytes"] > 0
        meets_ppl = tol["interval_status"] == "completely_below" and point[
            "percent_perplexity_change_vs_dense"
        ] <= PERCENT_PPL_THRESHOLD
        meets_speed1 = wall1["ratio_of_sums_speedup"] >= SPEEDUP_TARGET
        meets_speed8 = wall8["ratio_of_sums_speedup"] >= SPEEDUP_TARGET
        release_rows.append(
            {
                "condition_id": cid,
                "label": condition["label"],
                "method": condition["method"],
                "rank": condition["rank"],
                "alpha": condition["alpha"],
                "replaced_layer_count": condition["replaced_layer_count"],
                "replaced_layers": condition["replaced_layers"],
                "selected_on_validation": condition["selected_on_validation"],
                "selection_note": condition["selection_note"],
                "static_bf16_savings_bytes": condition["static_bf16_savings_bytes"],
                "static_bf16_savings_mib": condition["static_bf16_savings_mib"],
                "test_total_nll": point["nll_sum"],
                "test_total_targets": point["token_count"],
                "test_mean_nll_nats": point["mean_nll_nats"],
                "test_perplexity": point["perplexity"],
                "test_extra_bits_per_token_vs_dense": point["extra_bits_per_token_vs_dense"],
                "test_percent_ppl_change_vs_dense": point["percent_perplexity_change_vs_dense"],
                "test_percent_ppl_ci95_low": interval["ci95_low"],
                "test_percent_ppl_ci95_high": interval["ci95_high"],
                "test_point_within_5pct_ppl": tol["point_within_tolerance"],
                "test_interval_status_5pct_ppl": tol["interval_status"],
                "validation_percent_ppl_change_vs_dense": validation_interval["point"]
                if "point" in validation_interval
                else validation_point["percent_perplexity_change_vs_dense"],
                "validation_percent_ppl_ci95_low": validation_interval["ci95_low"],
                "validation_percent_ppl_ci95_high": validation_interval["ci95_high"],
                "validation_interval_status_5pct_ppl": validation_tol["interval_status"],
                "wall_speedup_batch1": wall1["ratio_of_sums_speedup"],
                "wall_speedup_batch1_ci95_low": wall1["ratio_of_sums_ci95_low"],
                "wall_speedup_batch1_ci95_high": wall1["ratio_of_sums_ci95_high"],
                "wall_speedup_batch1_median_paired": wall1["median_paired_speedup"],
                "wall_speedup_batch1_block_spread_pct": wall1[
                    "block_spread_pct_of_median_block_speedup"
                ],
                "wall_speedup_batch1_spread_above_5pct": wall1["spread_above_5pct"],
                "wall_speedup_batch8": wall8["ratio_of_sums_speedup"],
                "wall_speedup_batch8_ci95_low": wall8["ratio_of_sums_ci95_low"],
                "wall_speedup_batch8_ci95_high": wall8["ratio_of_sums_ci95_high"],
                "wall_speedup_batch8_median_paired": wall8["median_paired_speedup"],
                "wall_speedup_batch8_block_spread_pct": wall8[
                    "block_spread_pct_of_median_block_speedup"
                ],
                "wall_speedup_batch8_spread_above_5pct": wall8["spread_above_5pct"],
                "timing_evidence_label": provenance["generation_timing"]["evidence_label"],
                "meets_fewer_static_weight_bytes": meets_savings,
                "meets_5pct_test_ppl": meets_ppl,
                "meets_1.05x_wall_speedup_batch1": meets_speed1,
                "meets_1.05x_wall_speedup_batch8": meets_speed8,
                "meets_all_three_targets_batch1": meets_savings and meets_ppl and meets_speed1,
                "meets_all_three_targets_batch8": meets_savings and meets_ppl and meets_speed8,
            }
        )
    for row in release_rows:
        if row["condition_id"] == DENSE_CONDITION:
            # Validation point is zero; use computed dictionary directly for clarity.
            validation_point = final_validation_analysis["points"][DENSE_CONDITION]
            row["validation_percent_ppl_change_vs_dense"] = validation_point[
                "percent_perplexity_change_vs_dense"
            ]

    h3_rows = []
    for row in contrast_rows:
        h3_rows.append(
            {
                **row,
                "test_articles": EXPECTED_TEST_ARTICLES,
                "test_total_targets": EXPECTED_TEST_TARGETS,
                "bootstrap_resamples": resamples,
                "bootstrap_seed": seed,
                "bootstrap_unit": "whole articles paired across all six conditions",
                "interval_type": "95% percentile",
            }
        )

    # Overall release decision checks.
    meet_all_batch1 = [row["condition_id"] for row in release_rows if _as_bool(row["meets_all_three_targets_batch1"])]
    meet_all_batch8 = [row["condition_id"] for row in release_rows if _as_bool(row["meets_all_three_targets_batch8"])]
    quality_pass = [
        row["condition_id"]
        for row in release_rows
        if _as_bool(row["meets_fewer_static_weight_bytes"]) and _as_bool(row["meets_5pct_test_ppl"])
    ]
    checks["practical_target_decision"] = {
        "passed": True,
        "conditions_meeting_all_three_batch1": meet_all_batch1,
        "conditions_meeting_all_three_batch8": meet_all_batch8,
        "compressed_conditions_meeting_test_quality_target": quality_pass,
        "no_compressed_condition_meets_all_three": len(meet_all_batch1) == 0 and len(meet_all_batch8) == 0,
    }

    # Reference summary comparison checks should all pass.
    reference_checks = {
        key: value
        for key, value in checks.items()
        if isinstance(value, dict) and "passed" in value and "vs_saved" in key
    }
    all_reference_passed = all(item["passed"] for item in reference_checks.values())
    all_checks_passed = all(
        bool(value.get("passed", True)) for value in checks.values() if isinstance(value, dict)
    )
    verification = {
        "study": "low_rank_study",
        "public_inputs_only": True,
        "input_data_file_count": len(PUBLIC_DATA_FILES),
        "condition_order": CONDITION_ORDER,
        "bootstrap": {
            "resamples": resamples,
            "seed": seed,
            "article_unit": "paired whole articles, common draws across all six conditions",
            "timing_unit": "matched whole blocks",
            "interval": "95% percentile",
        },
        "reference_agreement_policy": {
            "abs_tolerance": REF_ABS_TOL,
            "rel_tolerance": REF_REL_TOL,
            "justification": "Saved reference summaries are serialized to about 12 significant digits (NLL sums to 6 decimals); tolerances are below the stated printed precision of all reported values.",
        },
        "reference_checks_passed": all_reference_passed,
        "all_checks_passed": all_checks_passed,
        "checks": checks,
    }
    if not all_checks_passed:
        failed = [key for key, value in checks.items() if isinstance(value, dict) and not value.get("passed", True)]
        raise ValueError(f"public study verification checks failed: {failed}")

    return {
        "provenance": provenance,
        "conditions": conditions,
        "heldout_analysis": heldout_analysis,
        "heldout_contrast_rows": contrast_rows,
        "validation_final_analysis": final_validation_analysis,
        "validation_sensitivity_analysis": sensitivity_validation_analysis,
        "validation_summary_rows": validation_summary_rows,
        "validation_sensitivity_rows": sensitivity_rows,
        "release_rows": release_rows,
        "h3_rows": h3_rows,
        "generation_analysis": generation_analysis,
        "request_summary_rows": request_summary_rows,
        "prediction_comparison_rows": comparison_rows,
        "compressed_error_rows": compressed_error_rows,
        "pooled_prediction_error": pooled_row,
        "local_replay_summary": local_summary,
        "block_replay_summary": block_summary,
        "aa1024_levels": aa_levels,
        "text_path_rows": text_summary_rows,
        "warmup_rows": warmup_rows,
        "profiling_rows": profiling_rows,
        "clean_baseline_rows": baseline_summary,
        "memory_probe_rows": memory_table_rows,
        "memory_summary": saved_memory,
        "diagnostics_rows": diagnostics_table_rows,
        "fp32_control_rows": fp32_rows,
        "diagnostics_context": diagnostics_context,
        "local_projection_comparison_rows": comparison_by_layer,
        "local_projection_error_rows": [
            {
                "layer_index": int(row["layer_index"]),
                "variant_id": row["variant_id"],
                "method": row["method"],
                "rank": row["rank"],
                "alpha": row["alpha"],
                "selected_rows": int(row["selected_rows"]),
                "numerator_squared": float(row["numerator_squared"]),
                "denominator_squared": float(row["denominator_squared"]),
                "relative_squared_error": float(row["relative_squared_error"]),
            }
            for row in local_error_rows
        ],
        "matched_controls_rows": matched_controls_rows,
        "propagated_deviation_rows": [
            {
                "variant_id": row["variant_id"],
                "layer_index": int(row["layer_index"]),
                "depth": int(row["depth"]),
                "selected_rows": int(row["selected_rows"]),
                "relative_squared_deviation": float(row["relative_squared_deviation"]),
            }
            for row in propagated_rows
        ],
        "verification": verification,
    }


# ---------------------------------------------------------------------------
# Figure rendering (public figures; SVG canonical, optional PNG preview)
# ---------------------------------------------------------------------------


def _render_main_figure(analysis: Mapping[str, Any], svg_path: Path, png_path: Path | None) -> None:
    """Main trade-off figure: held-out test quality vs synchronized wall speedup."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.85, bottom=0.30)

    release = {row["condition_id"]: row for row in analysis["release_rows"]}
    target_green = "#2ca02c"
    y_min = -1.5
    y_max = 16000.0
    x_min = 0.885
    x_max = 1.085

    # Shade only the joint target intersection: speedup >= 1.05x and PPL increase <= +5%.
    ax.fill_between(
        [SPEEDUP_TARGET, x_max],
        [y_min, y_min],
        [PERCENT_PPL_THRESHOLD, PERCENT_PPL_THRESHOLD],
        color=target_green,
        alpha=0.12,
        linewidth=0,
        zorder=0,
    )
    ax.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0, zorder=1)
    ax.axvline(SPEEDUP_TARGET, color="#2E7D32", linestyle="--", linewidth=1.2, zorder=1)
    ax.axhline(PERCENT_PPL_THRESHOLD, color="#2E7D32", linestyle="--", linewidth=1.2, zorder=1)

    label_specs = {
        "dense": (8, -12, "left", "center"),
        "activation_aware_svd_r1024": (10, 12, "left", "bottom"),
        "truncated_svd_r1024": (0, 12, "center", "bottom"),
        "activation_aware_svd_r1536": (10, 10, "left", "bottom"),
        "truncated_svd_r1536": (10, 12, "left", "bottom"),
        "activation_aware_svd_r1536_layers0_7": (-8, 12, "right", "bottom"),
    }

    for cid in CONDITION_ORDER:
        row = release[cid]
        color = CONDITION_COLORS[cid]
        y = float(row["test_percent_ppl_change_vs_dense"])
        y_lo = float(row["test_percent_ppl_ci95_low"])
        y_hi = float(row["test_percent_ppl_ci95_high"])
        x1 = float(row["wall_speedup_batch1"])
        x1_lo = float(row["wall_speedup_batch1_ci95_low"])
        x1_hi = float(row["wall_speedup_batch1_ci95_high"])
        x8 = float(row["wall_speedup_batch8"])
        x8_lo = float(row["wall_speedup_batch8_ci95_low"])
        x8_hi = float(row["wall_speedup_batch8_ci95_high"])
        if cid == DENSE_CONDITION:
            ax.scatter([x1], [y], marker="*", s=165, color=color, zorder=6)
        else:
            # Quality (vertical article-bootstrap CI) drawn once per condition; both
            # batch markers share the same test-quality point and interval.
            ax.errorbar(
                [x1],
                [y],
                yerr=[[max(0.0, y - y_lo)], [max(0.0, y_hi - y)]],
                fmt="none",
                ecolor=color,
                elinewidth=1.2,
                capsize=5.0,
                capthick=1.2,
                alpha=0.95,
                zorder=2,
            )
            # Timing (horizontal block-bootstrap CIs) for each batch separately.
            ax.errorbar(
                [x1],
                [y],
                xerr=[[x1 - x1_lo], [x1_hi - x1]],
                fmt="none",
                ecolor=color,
                elinewidth=1.35,
                capsize=5.0,
                capthick=1.35,
                zorder=3,
            )
            ax.errorbar(
                [x8],
                [y],
                xerr=[[x8 - x8_lo], [x8_hi - x8]],
                fmt="none",
                ecolor=color,
                elinewidth=1.05,
                capsize=4.8,
                capthick=1.05,
                alpha=0.8,
                zorder=3,
            )
            ax.plot(
                [x1],
                [y],
                marker="o",
                markersize=5.6,
                markerfacecolor=color,
                markeredgecolor=color,
                linestyle="none",
                zorder=5,
            )
            ax.plot(
                [x8],
                [y],
                marker="D",
                markersize=5.2,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.25,
                linestyle="none",
                zorder=5,
            )
            # Short direct labels, rounded for display; full precision is in tables.
            dx, dy, ha, va = label_specs[cid]
            pct_text = f"{y:+.1f}%" if abs(y) < 100.0 else f"{y:+.0f}%"
            ax.annotate(
                f"{CONDITION_SHORT_LABELS[cid]} ({pct_text})",
                xy=(x1, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.2,
                color=color,
                zorder=7,
            )
        if cid == DENSE_CONDITION:
            ax.annotate(
                "Dense",
                xy=(x1, y),
                xytext=(8, -12),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.2,
                color=color,
                zorder=7,
            )

    ax.set_yscale("symlog", linthresh=5.0, linscale=1.2)
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(x_min, x_max)
    ax.set_yticks([0.0, 2.5, 5.0, 10.0, 50.0, 200.0, 1000.0, 4000.0])
    ax.set_yticklabels(["0%", "+2.5%", "+5%", "+10%", "+50%", "+200%", "+1000%", "+4000%"])
    ax.tick_params(axis="both", labelsize=8.5)
    ax.set_xlabel("Synchronized wall request speedup (dense / variant; ratio of sums)", fontsize=9.2)
    ax.set_ylabel("Held-out test relative perplexity change vs dense (symlog %)", fontsize=9.2)
    ax.set_title(
        "Held-out test quality vs validation-prompt request speed\nPythia-1B, one NVIDIA A10, BF16; batches 1 and 8",
        fontsize=10.5,
    )
    ax.grid(alpha=0.22, which="major")

    legend_handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor="0.3", markeredgecolor="0.3", markersize=6.2, label="Batch 1 (primary)"),
        Line2D([], [], marker="D", color="none", markerfacecolor="white", markeredgecolor="0.3", markeredgewidth=1.2, markersize=5.8, label="Batch 8"),
        Line2D([], [], marker="*", color="none", markerfacecolor="#222222", markeredgecolor="#222222", markersize=9, label="Dense reference (both batches: 1.000x, 0%)"),
        Line2D([], [], color="0.3", marker="|", markersize=8, linestyle="-", linewidth=1.2, label="95% block CI (wall speedup)"),
        Line2D([], [], color="0.3", marker="_", markersize=8, linestyle="-", linewidth=1.2, label="95% article CI (test PPL)"),
        Line2D([], [], color="#2E7D32", linestyle="--", linewidth=1.2, label="Thresholds: 1.05x speed, +5% PPL"),
        Patch(facecolor=target_green, alpha=0.12, edgecolor="none", label="Joint speed/quality target (≥1.05x and ≤+5% PPL)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.095),
        ncol=3,
        fontsize=7.4,
        frameon=False,
        columnspacing=1.2,
        handlelength=2.0,
    )
    fig.text(
        0.5,
        0.052,
        "AA = activation-aware SVD; T = truncated SVD; partial = AA 1536 on blocks 0-7 only (selected on validation).",
        ha="center",
        fontsize=7.4,
        color="0.25",
    )
    fig.text(
        0.5,
        0.018,
        "Quality: held-out test (teacher forcing, SDPA). Timing: validation prompts (eager attention, KV cache; one job, five blocks), not test-set timing.",
        ha="center",
        fontsize=7.1,
        color="0.35",
    )
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["svg.hashsalt"] = "low-rank-study-v1"
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=250, facecolor="white")
    plt.close(fig)


def _render_h3_figure(analysis: Mapping[str, Any], svg_path: Path, png_path: Path | None = None) -> None:
    """Separate paired H3 contrast chart; notes live below the axes, not over markers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.80, bottom=0.27)
    h3_rows = analysis["h3_rows"]
    x = np.arange(len(h3_rows))
    deltas = np.array([float(row["point_nll_delta_activation_minus_truncated"]) for row in h3_rows])
    lows = np.array([float(row["ci95_low"]) for row in h3_rows])
    highs = np.array([float(row["ci95_high"]) for row in h3_rows])
    yerr = np.vstack([deltas - lows, highs - deltas])
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=1)
    ax.errorbar(
        x,
        deltas,
        yerr=yerr,
        fmt="none",
        color="#0072B2",
        ecolor="#0072B2",
        elinewidth=1.7,
        capsize=6,
        capthick=1.7,
        zorder=2,
    )
    ax.plot(x, deltas, marker="o", markersize=7, color="#0072B2", linestyle="none", zorder=3)
    for xi, delta, low, high in zip(x, deltas, lows, highs):
        above = delta < -2.0
        ax.annotate(
            f"{delta:.3f}\n[{low:.3f}, {high:.3f}]",
            xy=(xi, delta),
            xytext=(0, 16) if above else (0, -34),
            textcoords="offset points",
            ha="center",
            va="bottom" if above else "top",
            fontsize=8.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"Rank {int(row['rank'])}\n(AA - T)" for row in h3_rows], fontsize=9)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-4.0, 0.75)
    ax.set_ylabel("Paired NLL difference, AA - T (nats/token)", fontsize=9.3)
    ax.set_title(
        "H3: activation-aware vs truncated SVD at equal rank\nHeld-out WikiText-2 Raw test (62 articles, 287,215 targets)",
        fontsize=10,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="y", labelsize=8.5)
    fig.text(
        0.5,
        0.055,
        "Negative values favor activation-aware SVD. Bars: 95% paired whole-article bootstrap CI (5,000 draws, seed 2027).",
        ha="center",
        fontsize=7.0,
        color="0.25",
    )
    fig.text(
        0.5,
        0.018,
        "Ranks are reported separately; no pooling.",
        ha="center",
        fontsize=7.0,
        color="0.25",
    )
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["svg.hashsalt"] = "low-rank-study-v1"
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=250, facecolor="white")
    plt.close(fig)


def _render_gain_disappearance_figure(analysis: Mapping[str, Any], svg_path: Path, png_path: Path | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    levels = [
        ("isolated_projection_layer_aggregated", "Isolated projection replay\n(all 16 layers, aggregated)"),
        ("block8_replay", "Block-8 replay\n(block 8 only)"),
        ("predicted_full_phase_amdahl", "Predicted full phase\n(saved Amdahl point)"),
        ("observed_full_phase", "Measured full phase\n(CUDA event ratio of sums)"),
        ("observed_wall_request", "Measured synchronized wall request\n(whole-request ratio of sums)"),
    ]
    cases = [(1, "decode", "AA 1024, batch 1 decode"), (8, "prefill", "AA 1024, batch 8 prefill")]
    level_colors = {
        "isolated_projection_layer_aggregated": "#1f77b4",
        "block8_replay": "#2ca02c",
        "predicted_full_phase_amdahl": "#ff7f0e",
        "observed_full_phase": "#9467bd",
        "observed_wall_request": "#d62728",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), sharex=True)
    fig.subplots_adjust(left=0.22, right=0.985, top=0.82, bottom=0.275, wspace=0.22)
    aa_rows = analysis["aa1024_levels"]
    y_positions = np.arange(len(levels))
    for ax, (batch, phase, title) in zip(axes, cases):
        ax.axvline(1.0, color="#555555", linestyle=":", linewidth=1.0)
        ax.axvline(SPEEDUP_TARGET, color="#2ca02c", linestyle="--", linewidth=1.1)
        for yi, (level, _label) in enumerate(levels):
            search_phase = "request" if level == "observed_wall_request" else phase
            row = next(
                item
                for item in aa_rows
                if int(item["batch_size"]) == batch
                and item["phase"] == search_phase
                and item["level"] == level
            )
            speedup = float(row["speedup"])
            color = level_colors[level]
            if row["ci95_low"] != "":
                low = float(row["ci95_low"])
                high = float(row["ci95_high"])
                ax.errorbar(
                    [speedup],
                    [yi],
                    xerr=[[speedup - low], [high - speedup]],
                    fmt="o",
                    markersize=7.5,
                    markerfacecolor=color,
                    markeredgecolor=color,
                    ecolor=color,
                    elinewidth=1.5,
                    capsize=4,
                )
                text = f"{speedup:.3f}x  [{low:.3f}, {high:.3f}]"
                if level == "isolated_projection_layer_aggregated":
                    ax.annotate(
                        text,
                        xy=(low, yi),
                        xytext=(-8, 0),
                        textcoords="offset points",
                        ha="right",
                        va="center",
                        fontsize=7.3,
                        color="#222222",
                    )
                else:
                    ax.annotate(
                        text,
                        xy=(high, yi),
                        xytext=(8, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        fontsize=7.3,
                        color="#222222",
                    )
            else:
                ax.scatter([speedup], [yi], marker="D", s=65, color=color, zorder=4)
                ax.annotate(
                    f"{speedup:.3f}x",
                    xy=(speedup, yi),
                    xytext=(8, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=7.3,
                    color="#222222",
                )
        ax.set_yticks(y_positions)
        if ax is axes[0]:
            ax.set_yticklabels([label for _level, label in levels], fontsize=8)
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlim(0.87, 1.56)
        ax.set_ylim(len(levels) - 0.45, -0.65)
        ax.set_xlabel("Speedup (dense time / variant time; ratio of sums)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.25)
    handles = [
        Line2D([], [], color="#555555", linestyle=":", linewidth=1.0, label="parity (1.0x)"),
        Line2D([], [], color="#2ca02c", linestyle="--", linewidth=1.1, label="1.05x request target"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.115), ncol=2, fontsize=7.2, frameon=False)
    fig.suptitle(
        "Where a local projection gain disappears: AA 1024 on one NVIDIA A10 (BF16, eager attention)",
        fontsize=10.5,
    )
    fig.text(
        0.5,
        0.065,
        "Layer-aggregated isolated replay (all 16 layers) and block-8 module replay are distinct measurements; saved Amdahl points use measured dense fraction f and isolated replay S.",
        ha="center",
        fontsize=7.3,
        color="0.25",
    )
    fig.text(
        0.5,
        0.025,
        "Bars: 95% block-bootstrap CI over five within-job blocks (predicted point has no interval). No causal attribution of the slowdown to a specific kernel or launch overhead is claimed.",
        ha="center",
        fontsize=7.3,
        color="0.25",
    )
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["svg.hashsalt"] = "low-rank-study-v1"
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=250, facecolor="white")
    plt.close(fig)

def _render_local_error_figure(analysis: Mapping[str, Any], svg_path: Path, png_path: Path | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = analysis["local_projection_comparison_rows"]
    layers = [int(row["layer_index"]) for row in rows]
    aa = [float(row["activation_aware_svd_r1024_relative_squared_error"]) for row in rows]
    tt = [float(row["truncated_svd_r1536_relative_squared_error"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(left=0.08, right=0.985, top=0.83, bottom=0.26, wspace=0.28)
    ax = axes[0]
    ax.plot(layers, aa, marker="o", markersize=4.5, color="#0072B2", linewidth=1.4, label="AA 1024")
    ax.plot(layers, tt, marker="s", markersize=4.2, color="#C0392B", linewidth=1.4, label="T 1536")
    ax.set_yscale("log")
    ax.set_xticks(layers)
    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("Relative squared output error (log)")
    ax.set_title("Local projection error, 1,024 spread positions across 52 validation articles", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.text(
        0.98,
        0.04,
        "AA 1024 lower in 5/16 layers (0, 1, 3, 6, 7)\nT 1536 lower in 11/16 layers\nMedian: AA 0.0268 vs T 0.0203",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        bbox={"facecolor": "white", "edgecolor": "#999999", "alpha": 0.9},
    )

    ax = axes[1]
    diag = analysis["verification"]["checks"]["local_diagnostic"]
    validation = {row["condition_id"]: row for row in analysis["validation_summary_rows"]}
    test = {row["condition_id"]: row for row in analysis["release_rows"]}
    labels = ["Matched subset\n(1,024 positions)", "Full validation\n(52 articles)", "Held-out test\n(62 articles)"]
    aa_vals = [
        diag["aa1024_subset_mean_nll"],
        float(validation["activation_aware_svd_r1024"]["mean_nll_nats"]),
        float(test["activation_aware_svd_r1024"]["test_mean_nll_nats"]),
    ]
    tt_vals = [
        diag["t1536_subset_mean_nll"],
        float(validation["truncated_svd_r1536"]["mean_nll_nats"]),
        float(test["truncated_svd_r1536"]["test_mean_nll_nats"]),
    ]
    x = np.arange(len(labels))
    width = 0.34
    ax.bar(x - width / 2, aa_vals, width, color="#0072B2", label="AA 1024")
    ax.bar(x + width / 2, tt_vals, width, color="#C0392B", label="T 1536")
    for xi, a, b in zip(x, aa_vals, tt_vals):
        ax.text(xi - width / 2, a + 0.06, f"{a:.3f}", ha="center", fontsize=7.0)
        ax.text(xi + width / 2, b + 0.06, f"{b:.3f}", ha="center", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0.0, max(tt_vals) * 1.22)
    ax.set_ylabel("Mean NLL (nats/token)")
    ax.set_title("AA 1024 has larger local error in most layers\nyet much lower full-model NLL", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.02,
        0.96,
        f"Matched subset KL vs dense: AA {diag['aa1024_subset_kl_nats']:.3f}, T {diag['t1536_subset_kl_nats']:.3f}",
        transform=ax.transAxes,
        fontsize=7.1,
        va="top",
        bbox={"facecolor": "white", "edgecolor": "#999999", "alpha": 0.9},
    )
    fig.suptitle(
        "Local reconstruction error does not rank full-model quality: matched 1,024-position validation diagnostic",
        fontsize=10.3,
    )
    fig.text(
        0.5,
        0.11,
        "Local error: pre-bias/pre-GELU relative squared output error on identical dense inputs using original FP32 factors before BF16 rounding; 1,024 deterministic spread positions across all 52 articles.",
        ha="center",
        fontsize=7.2,
        color="0.25",
    )
    fig.text(
        0.5,
        0.055,
        "Two models on one diagnostic sample; this is a counterexample to ranking by local error, not a general quality predictor or causal decomposition.",
        ha="center",
        fontsize=7.2,
        color="0.25",
    )
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["svg.hashsalt"] = "low-rank-study-v1"
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=250, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public table assembly and verification
# ---------------------------------------------------------------------------


def _build_tables(analysis: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    tables: dict[str, dict[str, Any]] = {}

    def add_csv(name: str, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
        tables[name] = {"kind": "csv", "fields": list(fields), "rows": [dict(row) for row in rows]}

    release_rows = analysis["release_rows"]
    add_csv(
        "condition_release_table.csv",
        [
            "condition_id",
            "label",
            "method",
            "rank",
            "alpha",
            "replaced_layer_count",
            "replaced_layers",
            "selected_on_validation",
            "selection_note",
            "static_bf16_savings_bytes",
            "static_bf16_savings_mib",
            "test_total_nll",
            "test_total_targets",
            "test_mean_nll_nats",
            "test_perplexity",
            "test_extra_bits_per_token_vs_dense",
            "test_percent_ppl_change_vs_dense",
            "test_percent_ppl_ci95_low",
            "test_percent_ppl_ci95_high",
            "test_point_within_5pct_ppl",
            "test_interval_status_5pct_ppl",
            "validation_percent_ppl_change_vs_dense",
            "validation_percent_ppl_ci95_low",
            "validation_percent_ppl_ci95_high",
            "validation_interval_status_5pct_ppl",
            "wall_speedup_batch1",
            "wall_speedup_batch1_ci95_low",
            "wall_speedup_batch1_ci95_high",
            "wall_speedup_batch1_median_paired",
            "wall_speedup_batch1_block_spread_pct",
            "wall_speedup_batch1_spread_above_5pct",
            "wall_speedup_batch8",
            "wall_speedup_batch8_ci95_low",
            "wall_speedup_batch8_ci95_high",
            "wall_speedup_batch8_median_paired",
            "wall_speedup_batch8_block_spread_pct",
            "wall_speedup_batch8_spread_above_5pct",
            "timing_evidence_label",
            "meets_fewer_static_weight_bytes",
            "meets_5pct_test_ppl",
            "meets_1.05x_wall_speedup_batch1",
            "meets_1.05x_wall_speedup_batch8",
            "meets_all_three_targets_batch1",
            "meets_all_three_targets_batch8",
        ],
        release_rows,
    )
    add_csv(
        "h3_contrasts.csv",
        [
            "contrast_id",
            "rank",
            "activation_variant",
            "truncated_variant",
            "point_nll_delta_activation_minus_truncated",
            "ci95_low",
            "ci95_high",
            "negative_favors_activation_aware",
            "interval_crosses_zero",
            "percent_perplexity_activation_vs_truncated_point",
            "test_articles",
            "test_total_targets",
            "bootstrap_resamples",
            "bootstrap_seed",
            "bootstrap_unit",
            "interval_type",
        ],
        analysis["h3_rows"],
    )
    add_csv(
        "validation_summary.csv",
        [
            "condition_id",
            "mean_nll_nats",
            "perplexity",
            "extra_bits_per_token_vs_dense",
            "percent_perplexity_change_vs_dense",
            "percent_ppl_ci95_low",
            "percent_ppl_ci95_high",
            "point_within_5pct_ppl",
            "interval_status_5pct_ppl",
        ],
        analysis["validation_summary_rows"],
    )
    add_csv(
        "validation_sensitivity_summary.csv",
        [
            "condition_id",
            "kind",
            "method",
            "rank",
            "alpha",
            "replaced_layer_count",
            "replaced_layers",
            "exploratory",
            "static_bf16_savings_mib",
            "nll_sum",
            "token_count",
            "mean_nll_nats",
            "perplexity",
            "extra_bits_per_token_vs_dense",
            "percent_perplexity_change_vs_dense",
            "percent_ppl_ci_low",
            "percent_ppl_ci_high",
            "point_within_5pct_ppl",
            "interval_status_5pct_ppl",
            "interval_completely_below_5pct",
        ],
        analysis["validation_sensitivity_rows"],
    )
    add_csv(
        "validation_local_projection_errors.csv",
        [
            "layer_index",
            "variant_id",
            "method",
            "rank",
            "alpha",
            "selected_rows",
            "numerator_squared",
            "denominator_squared",
            "relative_squared_error",
        ],
        analysis["local_projection_error_rows"],
    )
    add_csv(
        "validation_local_projection_comparison.csv",
        [
            "layer_index",
            "activation_aware_svd_r1024_relative_squared_error",
            "truncated_svd_r1536_relative_squared_error",
            "paired_percent_change_aa_minus_truncated",
            "lower_error_variant",
        ],
        analysis["local_projection_comparison_rows"],
    )
    add_csv(
        "validation_matched_controls.csv",
        [
            "variant",
            "kind",
            "selected_positions",
            "subset_nll_sum",
            "subset_mean_nll",
            "subset_kl_sum_nats",
            "subset_mean_forward_kl_nats",
            "dense_self_kl_abs",
            "dense_self_kl_tolerance",
        ],
        analysis["matched_controls_rows"],
    )
    add_csv(
        "validation_propagated_deviation.csv",
        [
            "variant_id",
            "layer_index",
            "depth",
            "selected_rows",
            "relative_squared_deviation",
        ],
        analysis["propagated_deviation_rows"],
    )

    request_rows = []
    for row in analysis["request_summary_rows"]:
        enriched = dict(row)
        enriched["timing_evidence_label"] = analysis["provenance"]["generation_timing"]["evidence_label"]
        request_rows.append(enriched)
    add_csv(
        "h4_condition_summary.csv",
        [
            "condition_id",
            "batch_size",
            "observations",
            "blocks",
            "sets_per_block",
            "selected_on_validation",
            "timing_evidence_label",
            "median_wall_request_seconds",
            "median_ttft_event_seconds",
            "median_decode_per_token_event_seconds",
            "median_request_event_seconds",
            "median_output_tokens_per_second_wall",
            "median_output_tokens_per_second_event",
            "wall_request_ratio_of_sums_speedup",
            "wall_request_ci95_low",
            "wall_request_ci95_high",
            "wall_request_median_paired_speedup",
            "wall_request_block_spread_pct",
            "wall_request_spread_above_5pct",
            "wall_request_near_noise",
            "wall_request_win_near_noise",
            "request_event_ratio_of_sums_speedup",
            "request_event_ci95_low",
            "request_event_ci95_high",
            "request_event_median_paired_speedup",
            "request_event_block_spread_pct",
            "request_event_spread_above_5pct",
            "request_event_near_noise",
            "request_event_win_near_noise",
            "ttft_event_ratio_of_sums_speedup",
            "ttft_event_ci95_low",
            "ttft_event_ci95_high",
            "ttft_event_median_paired_speedup",
            "ttft_event_block_spread_pct",
            "ttft_event_spread_above_5pct",
            "ttft_event_near_noise",
            "ttft_event_win_near_noise",
            "decode_per_token_event_ratio_of_sums_speedup",
            "decode_per_token_event_ci95_low",
            "decode_per_token_event_ci95_high",
            "decode_per_token_event_median_paired_speedup",
            "decode_per_token_event_block_spread_pct",
            "decode_per_token_event_spread_above_5pct",
            "decode_per_token_event_near_noise",
            "decode_per_token_event_win_near_noise",
            "wall_latency_block_median_min",
            "wall_latency_block_median_max",
            "ttft_block_median_min",
            "ttft_block_median_max",
            "decode_per_token_block_median_min",
            "decode_per_token_block_median_max",
            "output_tokens_per_second_wall_block_median_min",
            "output_tokens_per_second_wall_block_median_max",
        ],
        request_rows,
    )
    add_csv(
        "h4_prediction_comparison.csv",
        [
            "condition_id",
            "batch_size",
            "comparison_level",
            "phase",
            "timing_domain",
            "predicted_speedup",
            "observed_speedup_ratio_of_sums",
            "observed_median_paired_speedup",
            "predicted_minus_observed",
            "absolute_error",
            "relative_error_vs_observed",
            "observed_ci95_low",
            "observed_ci95_high",
            "predictions_provisional_due_to_f",
        ],
        analysis["prediction_comparison_rows"],
    )
    add_csv(
        "h4_compressed_prediction_error_summary.csv",
        [
            "timing_domain",
            "n",
            "mae_speedup",
            "signed_bias_pred_minus_obs",
            "mare_observed_denominator",
            "predicted_gain_gt1",
            "observed_gain_gt1",
            "both_gain_gt1",
            "both_not_gain",
        ],
        analysis["compressed_error_rows"],
    )
    add_csv(
        "h4_pooled_prediction_error.csv",
        [
            "count",
            "mae_speedup",
            "median_absolute_error_speedup",
            "max_absolute_error_speedup",
            "mean_signed_error_speedup",
            "mean_relative_error",
            "median_relative_error",
        ],
        [analysis["pooled_prediction_error"]],
    )
    replay_fields = [
        "condition_id",
        "phase",
        "batch_size",
        "observations",
        "blocks",
        "dense_seconds_sum",
        "factored_seconds_sum",
        "ratio_of_sums_speedup",
        "median_paired_speedup",
        "mean_paired_speedup",
        "ratio_of_sums_ci95_low",
        "ratio_of_sums_ci95_high",
        "block_spread_pct_of_median_block_speedup",
        "spread_above_5pct",
        "near_noise",
        "win_near_noise",
        "pair_order_dense_first_count",
        "pair_order_factored_first_count",
        "bootstrap_resamples",
        "bootstrap_seed",
        "bootstrap_unit",
        "note",
    ]
    local_rows = []
    for row in analysis["local_replay_summary"]:
        local_rows.append(
            {
                **{field: row.get(field, "") for field in replay_fields if field != "note"},
                "note": "Isolated dense vs factored linear operator replay aggregated across all 16 layers; 200 paired observations (100 per layer half), 5 blocks; distinct from block-8 module replay.",
            }
        )
    add_csv("h4_local_replay_combined.csv", replay_fields, local_rows)
    block_rows_table = []
    for row in analysis["block_replay_summary"]:
        block_rows_table.append(
            {
                **{field: row.get(field, "") for field in replay_fields if field not in {"note"}},
                "layer_index": row.get("layer_index", ""),
                "note": "Single GPTNeoX block-8 module forward with matched inputs, positions and immutable cache; 100 paired observations, 5 blocks. Layer index here is the transformer block index (8).",
            }
        )
    add_csv(
        "h4_block_replay_summary.csv",
        ["layer_index"] + replay_fields,
        block_rows_table,
    )
    add_csv(
        "h4_aa1024_levels.csv",
        [
            "condition_id",
            "batch_size",
            "phase",
            "level",
            "speedup",
            "ci95_low",
            "ci95_high",
            "observations",
            "blocks",
            "note",
        ],
        analysis["aa1024_levels"],
    )
    add_csv(
        "h4_text_path_summary.csv",
        [
            "condition_id",
            "batch_size",
            "observations",
            "blocks",
            "all_raw_text_token_roundtrip_exact",
            "median_generation_wall_seconds",
            "median_total_wall_seconds",
            "median_tokenization_seconds",
            "median_transfer_seconds",
            "median_device_to_host_seconds",
            "median_decode_text_seconds",
            "decoded_text_returned",
            "note",
        ],
        analysis["text_path_rows"],
    )
    add_csv(
        "h4_allocator_probe_by_condition.csv",
        [
            "condition_id",
            "batch_size",
            "shared_baseline_allocated_mib",
            "shared_baseline_reserved_mib",
            "baseline_before_request_allocated_mib",
            "peak_allocated_mib",
            "peak_reserved_mib",
            "incremental_peak_above_shared_baseline_allocated_mib",
        ],
        analysis["memory_probe_rows"],
    )
    memory_context_rows = []
    for key, value in analysis["memory_summary"].items():
        if key.endswith("_bytes"):
            memory_context_rows.append(
                {
                    "metric": key[: -len("_bytes")],
                    "bytes": int(value),
                    "mib": int(value) / (1024.0 * 1024.0),
                    "note": "Pilot process allocator probe; includes original dense weights plus all cached variant factor sets for comparison. Not deployment memory and separate from static weight savings.",
                }
            )
        elif key == "note":
            continue
    add_csv(
        "h4_pilot_memory_context.csv",
        ["metric", "bytes", "mib", "note"],
        memory_context_rows,
    )
    add_csv(
        "h4_profiling_summary.csv",
        [
            "batch_size",
            "phase",
            "runs",
            "clean_dense_phase_seconds_median",
            "instrumented_phase_seconds_median",
            "f_all_layers",
            "f_all_layers_min",
            "f_all_layers_max",
            "f_layers0_7",
            "f_layers0_7_min",
            "f_layers0_7_max",
            "f_all_instrumented_denominator_median",
            "instrumented_over_clean_phase_ratio_median",
            "instrumented_over_clean_phase_ratio_min",
            "instrumented_over_clean_phase_ratio_max",
            "f_attribution_reliable",
            "note",
        ],
        analysis["profiling_rows"],
    )
    add_csv(
        "h4_dense_clean_baseline_summary.csv",
        [
            "batch_size",
            "observations",
            "median_ttft_event_seconds",
            "median_decode_total_event_seconds",
            "median_request_event_seconds",
            "median_wall_request_seconds",
        ],
        analysis["clean_baseline_rows"],
    )
    diagnostics_fields = list(analysis["diagnostics_rows"][0].keys())
    add_csv("h4_bf16_diagnostics_summary.csv", diagnostics_fields, analysis["diagnostics_rows"])
    add_csv(
        "h4_fp32_controls.csv",
        list(analysis["fp32_control_rows"][0].keys()),
        analysis["fp32_control_rows"],
    )
    tables["h4_diagnostics_summary.json"] = {
        "kind": "json",
        "payload": analysis["diagnostics_context"],
    }
    return tables


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def write_public_outputs(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    *,
    png_dir: Path | str | None = DEFAULT_PNG_DIR,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Rebuild all public study tables, verification and figures offline."""
    data = Path(data_dir)
    results = Path(results_dir)
    table_dir = results / "tables"
    figure_dir = results / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    analysis = analyze_public_study(data, resamples=resamples, seed=seed)
    verification = dict(analysis["verification"])
    verification["public_input_sha256"] = {
        name: _sha256_file(data / name) for name in PUBLIC_DATA_FILES
    }
    tables = _build_tables(analysis)
    for name, entry in tables.items():
        if entry["kind"] == "csv":
            _write_csv(table_dir / name, entry["fields"], entry["rows"])
        else:
            _write_json(table_dir / name, entry["payload"])
    _write_json(results / "verification.json", verification)

    png_root = Path(png_dir) if png_dir is not None and str(png_dir) != "" else None
    main_svg = figure_dir / "study_overview.svg"
    h3_svg = figure_dir / "h3_contrasts.svg"
    gain_svg = figure_dir / "gain_disappearance.svg"
    local_svg = figure_dir / "local_error_counterexample.svg"
    _render_main_figure(
        analysis,
        main_svg,
        (png_root / "low_rank_study_main_preview.png") if png_root is not None else None,
    )
    _render_h3_figure(analysis, h3_svg, None)
    _render_gain_disappearance_figure(analysis, gain_svg, None)
    _render_local_error_figure(analysis, local_svg, None)
    return {
        "data_dir": str(data),
        "results_dir": str(results),
        "tables_written": len(tables),
        "figures_written": 4,
        "png_preview_dir": str(png_root) if png_root is not None else None,
        "all_checks_passed": verification["all_checks_passed"],
        "reference_checks_passed": verification["reference_checks_passed"],
        "verification": verification,
    }


def verify_public_study(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Verify public inputs against saved references and existing generated tables."""
    data = Path(data_dir)
    results = Path(results_dir)
    analysis = analyze_public_study(data, resamples=resamples, seed=seed)
    verification = dict(analysis["verification"])
    verification["public_input_sha256"] = {
        name: _sha256_file(data / name) for name in PUBLIC_DATA_FILES
    }
    existing_checks: list[dict[str, Any]] = []
    tables = _build_tables(analysis)
    table_dir = results / "tables"
    for name, entry in tables.items():
        path = table_dir / name
        if not path.is_file():
            existing_checks.append({"file": name, "exists": False, "matches_recomputed": False})
            continue
        if entry["kind"] == "csv":
            saved_rows = _read_csv(path)
            recomputed_rows = entry["rows"]
            key_fields = [entry["fields"][0]]
            if name == "h4_condition_summary.csv":
                key_fields = ["condition_id", "batch_size"]
            if name == "h4_prediction_comparison.csv":
                key_fields = ["condition_id", "batch_size", "comparison_level", "phase"]
            if name == "h4_local_replay_combined.csv":
                key_fields = ["condition_id", "phase", "batch_size"]
            if name == "h4_block_replay_summary.csv":
                key_fields = ["condition_id", "phase", "batch_size", "layer_index"]
            if name == "h4_aa1024_levels.csv":
                key_fields = ["condition_id", "batch_size", "phase", "level"]
            if name == "h4_profiling_summary.csv":
                key_fields = ["batch_size", "phase"]
            if name == "h4_dense_clean_baseline_summary.csv":
                key_fields = ["batch_size"]
            if name == "h4_allocator_probe_by_condition.csv":
                key_fields = ["condition_id", "batch_size"]
            string_fields = [
                field
                for field in entry["fields"]
                if field not in key_fields
                and (
                    not saved_rows
                    or any(
                        str(row.get(field, "")).strip().lower() in {"true", "false", ""}
                        or not _is_numeric_text(str(row.get(field, "")))
                        for row in saved_rows[:1]
                    )
                )
            ]
            numeric_fields = [
                field
                for field in entry["fields"]
                if field not in key_fields and field not in string_fields
            ]
            comparison = _compare_rows(
                f"existing table {name} vs recomputed",
                recomputed_rows,
                saved_rows,
                key_fields=key_fields,
                numeric_fields=numeric_fields,
                string_fields=string_fields,
            )
            comparison["exists"] = True
            comparison["matches_recomputed"] = comparison["passed"]
            existing_checks.append(comparison)
        else:
            saved_payload = json.loads(path.read_text(encoding="utf-8"))
            matches = saved_payload == entry["payload"]
            existing_checks.append(
                {"file": name, "exists": True, "matches_recomputed": matches, "kind": "json"}
            )
    verification_path = results / "verification.json"
    if verification_path.is_file():
        saved_verification = json.loads(verification_path.read_text(encoding="utf-8"))
        verification_match = saved_verification == verification
    else:
        verification_match = False
    tables_present = all(
        (table_dir / name).is_file() for name in tables
    )
    result = {
        "verified": bool(
            verification["all_checks_passed"]
            and (
                not tables_present
                or (all(item["matches_recomputed"] for item in existing_checks) and verification_match)
            )
        ),
        "reference_checks_passed": verification["reference_checks_passed"],
        "all_checks_passed": verification["all_checks_passed"],
        "tables_present": tables_present,
        "tables_checked": len(existing_checks),
        "tables_matching_recomputed": sum(1 for item in existing_checks if item["matches_recomputed"]),
        "verification_json_matches_recomputed": verification_match,
        "existing_table_checks": existing_checks,
        "verification": verification,
    }
    return result


def _is_numeric_text(text: str) -> bool:
    text = text.strip()
    if text == "":
        return False
    try:
        float(text)
    except ValueError:
        return False
    return True
