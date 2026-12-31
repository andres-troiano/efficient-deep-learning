"""Analytical performance predictions for dense and low-rank projections.

This experiment applies the analytical model in
``efficient_deep_learning.projections`` and ``efficient_deep_learning.roofline``
to one transformer MLP expansion projection with Pythia-1B dimensions
(K = 2048 -> N = 8192, BF16) on the nominal NVIDIA A10 BF16 dense configuration.

Nothing is executed on a GPU and no empirical parameters are fitted. The primary
grid contains 36 configurations: for each of six workload sizes M, one dense
baseline and five factored variants at ranks 512, 768, 1024, 1280 and 1536.
A separate diagnostic grid of six configurations (M in {224, 256}, dense baseline
plus ranks 512 and 1600 at each workload) probes predictor disagreement near the
nominal dense memory/compute transition; it is not part of the primary design.
Per-product fixed overheads of 0, 2, 4 and 10 microseconds are illustrative
assumptions only; they have not been measured on an A10.

Outputs (written under ``results/analytical`` by default):

* ``primary_predictions.csv``: the 36 primary configurations with exact counts,
  per-product quantities, nominal times, speedups and overhead margins.
* ``product_breakdown.csv``: one row per individual matrix product (66 rows).
* ``overhead_sensitivity.csv``: the 30 factored primary configurations at each
  illustrative per-product overhead (120 rows).
* ``diagnostic_predictions.csv``: the six diagnostic configurations near the
  dense ridge crossing, using the same schema as the primary predictions.
* ``figures/*.svg``: four analytical figures (canonical SVG outputs).

Each figure is also exported from the same Matplotlib figure object as a
250 DPI PNG with a white background under ``artifacts/figures`` (ignored by
Git; override with ``--png-dir``).

Run with::

    uv run python experiments/analytical_performance_model.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from efficient_deep_learning.projections import (
    ProjectionComparison,
    compare_projection,
    dense_projection_counts,
    factored_projection_counts,
)
from efficient_deep_learning.roofline import (
    NOMINAL_A10_BF16,
    ProjectionTiming,
    ProductTiming,
    compute_memory_workload_crossover,
    model_projection_timing,
    overhead_margin_s,
    predict_speedups,
    ridge_point,
    roofline_time,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "analytical"
DEFAULT_PNG_DIR = REPO_ROOT / "artifacts" / "figures"

# Motivating projection: Pythia-1B MLP expansion (K = 2048 -> N = 8192).
IN_FEATURES = 2048
OUT_FEATURES = 8192
BYTES_PER_ELEMENT = 2  # BF16
HARDWARE = NOMINAL_A10_BF16

# Primary grid from the first study design.
WORKLOAD_ROWS = (1, 8, 128, 512, 1024, 2048)
RANKS = (512, 768, 1024, 1280, 1536)

# Separate diagnostic grid near the nominal dense memory/compute transition.
# These are candidate future evaluation shapes, not calibration data.
DIAGNOSTIC_WORKLOAD_ROWS = (224, 256)
DIAGNOSTIC_RANKS = (512, 1600)

PNG_DPI = 250

# Illustrative assumptions, not A10 measurements.
ILLUSTRATIVE_PER_PRODUCT_OVERHEADS_US = (0.0, 2.0, 4.0, 10.0)
OVERHEAD_BASIS = "illustrative_assumption_not_measured"

# Continuous workload grid used only for curves; primary grid stays discrete.
CURVE_WORKLOADS = tuple(
    sorted({int(round(m)) for m in (1.0 * (2048.0 ** (i / 399)) for i in range(400))})
)

PRODUCT_FIELDS = (
    "rows",
    "inner",
    "cols",
    "weight_elements",
    "flops",
    "logical_bytes",
    "arithmetic_intensity_flops_per_byte",
    "limiting_resource",
    "compute_time_us",
    "memory_time_us",
    "roofline_time_us",
)

PRIMARY_FIELDS = (
    "configuration_id",
    "variant",
    "rank",
    "workload_rows",
    "in_features",
    "out_features",
    "bytes_per_element",
    "device",
    "precision",
    "peak_compute_flops_per_s",
    "bandwidth_bytes_per_s",
    "ridge_point_flops_per_byte",
    "product_count",
    "weight_elements",
    "weight_bytes",
    "flops",
    "logical_elements",
    "logical_bytes",
    "aggregate_arithmetic_intensity_flops_per_byte",
    "limiting_resources",
    "nominal_roofline_time_us",
    *(f"product_1_{name}" for name in PRODUCT_FIELDS),
    *(f"product_2_{name}" for name in PRODUCT_FIELDS),
    "dense_weight_elements",
    "dense_flops",
    "dense_logical_bytes",
    "dense_arithmetic_intensity_flops_per_byte",
    "dense_limiting_resource",
    "dense_nominal_roofline_time_us",
    "weight_reduction_elements",
    "weight_reduction_fraction",
    "flop_reduction",
    "flop_reduction_fraction",
    "logical_traffic_reduction_bytes",
    "logical_traffic_reduction_fraction",
    "intermediate_write_read_bytes",
    "strict_weight_saving",
    "strict_flop_saving",
    "strict_logical_traffic_saving",
    "weight_break_even_rank",
    "arithmetic_break_even_rank",
    "logical_traffic_break_even_rank",
    "logical_traffic_workload_crossover_rows",
    "flop_only_speedup",
    "nominal_roofline_speedup",
    "nominal_roofline_speedup_gt_one",
    "overhead_margin_us",
)

PRODUCT_BREAKDOWN_FIELDS = (
    "configuration_id",
    "variant",
    "rank",
    "workload_rows",
    "product_index",
    "product_label",
    "rows",
    "inner",
    "cols",
    "bytes_per_element",
    "device",
    "precision",
    "weight_elements",
    "flops",
    "logical_bytes",
    "arithmetic_intensity_flops_per_byte",
    "limiting_resource",
    "compute_time_us",
    "memory_time_us",
    "roofline_time_us",
)

OVERHEAD_FIELDS = (
    "workload_rows",
    "in_features",
    "out_features",
    "rank",
    "bytes_per_element",
    "device",
    "precision",
    "per_product_overhead_us",
    "per_product_overhead_s",
    "overhead_basis",
    "dense_time_us",
    "factored_time_us",
    "roofline_speedup",
    "factored_faster",
    "overhead_margin_us",
    "remaining_margin_us",
)


# ---------------------------------------------------------------------------
# CSV row construction
# ---------------------------------------------------------------------------


def _format_number(value: object) -> object:
    """Format floats compactly and deterministically for CSV output."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.9g}"
    return value


def _product_fields(prefix: str, timing: ProductTiming) -> dict[str, object]:
    counts = timing.counts
    values: dict[str, object] = {
        "rows": counts.rows,
        "inner": counts.inner,
        "cols": counts.cols,
        "weight_elements": counts.weight_elements,
        "flops": counts.flops,
        "logical_bytes": counts.logical_bytes,
        "arithmetic_intensity_flops_per_byte": counts.arithmetic_intensity,
        "limiting_resource": timing.limiting_resource,
        "compute_time_us": timing.compute_time_s * 1e6,
        "memory_time_us": timing.memory_time_s * 1e6,
        "roofline_time_us": timing.roofline_time_s * 1e6,
    }
    return {f"{prefix}_{name}": value for name, value in values.items()}


def _empty_fields(names: tuple[str, ...]) -> dict[str, object]:
    return {name: "" for name in names}


def _configuration_id(rows: int, rank: int | None) -> str:
    if rank is None:
        return f"M{rows}_dense"
    return f"M{rows}_r{rank}"


def _base_row(
    *,
    rows: int,
    rank: int | None,
    timing: ProjectionTiming,
    dense_timing: ProjectionTiming,
) -> dict[str, object]:
    counts = timing.counts
    variant = "factored" if rank is not None else "dense"
    row: dict[str, object] = {
        "configuration_id": _configuration_id(rows, rank),
        "variant": variant,
        "rank": "" if rank is None else rank,
        "workload_rows": rows,
        "in_features": IN_FEATURES,
        "out_features": OUT_FEATURES,
        "bytes_per_element": BYTES_PER_ELEMENT,
        "device": HARDWARE.device,
        "precision": HARDWARE.precision,
        "peak_compute_flops_per_s": HARDWARE.peak_compute_flops_per_s,
        "bandwidth_bytes_per_s": HARDWARE.bandwidth_bytes_per_s,
        "ridge_point_flops_per_byte": ridge_point(HARDWARE),
        "product_count": len(timing.product_timings),
        "weight_elements": counts.weight_elements,
        "weight_bytes": counts.weight_bytes,
        "flops": counts.flops,
        "logical_elements": counts.logical_elements,
        "logical_bytes": counts.logical_bytes,
        "aggregate_arithmetic_intensity_flops_per_byte": counts.arithmetic_intensity,
        "limiting_resources": ";".join(timing.limiting_resources),
        "nominal_roofline_time_us": timing.estimated_time_s * 1e6,
        **_product_fields("product_1", timing.product_timings[0]),
        **(
            _product_fields("product_2", timing.product_timings[1])
            if len(timing.product_timings) == 2
            else _empty_fields(tuple(f"product_2_{name}" for name in PRODUCT_FIELDS))
        ),
        "dense_weight_elements": dense_timing.counts.weight_elements,
        "dense_flops": dense_timing.counts.flops,
        "dense_logical_bytes": dense_timing.counts.logical_bytes,
        "dense_arithmetic_intensity_flops_per_byte": (
            dense_timing.counts.arithmetic_intensity
        ),
        "dense_limiting_resource": dense_timing.limiting_resources[0],
        "dense_nominal_roofline_time_us": dense_timing.estimated_time_s * 1e6,
    }
    if rank is None:
        row.update(
            _empty_fields(
                (
                    "weight_reduction_elements",
                    "weight_reduction_fraction",
                    "flop_reduction",
                    "flop_reduction_fraction",
                    "logical_traffic_reduction_bytes",
                    "logical_traffic_reduction_fraction",
                    "intermediate_write_read_bytes",
                    "strict_weight_saving",
                    "strict_flop_saving",
                    "strict_logical_traffic_saving",
                    "weight_break_even_rank",
                    "arithmetic_break_even_rank",
                    "logical_traffic_break_even_rank",
                    "logical_traffic_workload_crossover_rows",
                    "flop_only_speedup",
                    "nominal_roofline_speedup",
                    "nominal_roofline_speedup_gt_one",
                    "overhead_margin_us",
                )
            )
        )
    return row


def _comparison_fields(
    comparison: ProjectionComparison,
    dense_timing: ProjectionTiming,
    factored_timing: ProjectionTiming,
) -> dict[str, object]:
    predictions = predict_speedups(
        comparison.dense, comparison.factored, HARDWARE, fixed_overhead_s=0.0
    )
    return {
        "weight_reduction_elements": comparison.weight_reduction.absolute,
        "weight_reduction_fraction": comparison.weight_reduction.relative,
        "flop_reduction": comparison.flop_reduction.absolute,
        "flop_reduction_fraction": comparison.flop_reduction.relative,
        "logical_traffic_reduction_bytes": comparison.logical_traffic_reduction.absolute,
        "logical_traffic_reduction_fraction": comparison.logical_traffic_reduction.relative,
        "intermediate_write_read_bytes": comparison.intermediate_write_read_bytes,
        "strict_weight_saving": comparison.weight_reduction.absolute > 0,
        "strict_flop_saving": comparison.flop_reduction.absolute > 0,
        "strict_logical_traffic_saving": comparison.logical_traffic_reduction.absolute
        > 0,
        "weight_break_even_rank": comparison.weight_break_even_rank,
        "arithmetic_break_even_rank": comparison.arithmetic_break_even_rank,
        "logical_traffic_break_even_rank": (
            comparison.logical_traffic_break_even_rank
        ),
        "logical_traffic_workload_crossover_rows": (
            comparison.logical_traffic_workload_crossover
        ),
        "flop_only_speedup": predictions.flop_only,
        "nominal_roofline_speedup": (
            dense_timing.estimated_time_s / factored_timing.estimated_time_s
        ),
        "nominal_roofline_speedup_gt_one": predictions.factored_faster_at_zero_overhead,
        "overhead_margin_us": predictions.overhead_margin_s * 1e6,
    }


def _build_rows(
    workloads: tuple[int, ...], ranks: tuple[int, ...]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for workload in workloads:
        dense = dense_projection_counts(
            workload, IN_FEATURES, OUT_FEATURES, BYTES_PER_ELEMENT
        )
        dense_timing = model_projection_timing(dense, HARDWARE)
        rows.append(
            _base_row(
                rows=workload,
                rank=None,
                timing=dense_timing,
                dense_timing=dense_timing,
            )
        )
        for rank in ranks:
            comparison = compare_projection(
                workload, IN_FEATURES, OUT_FEATURES, rank, BYTES_PER_ELEMENT
            )
            factored_timing = model_projection_timing(comparison.factored, HARDWARE)
            row = _base_row(
                rows=workload,
                rank=rank,
                timing=factored_timing,
                dense_timing=dense_timing,
            )
            row.update(_comparison_fields(comparison, dense_timing, factored_timing))
            rows.append(row)
    return rows


def build_primary_rows() -> list[dict[str, object]]:
    """Return the 36 primary configurations (6 dense baselines + 30 factored)."""
    return _build_rows(WORKLOAD_ROWS, RANKS)


def build_diagnostic_rows() -> list[dict[str, object]]:
    """Return the six diagnostic configurations (2 dense baselines + 4 factored).

    The diagnostic grid is separate from the primary grid and uses the same
    analytical functions and output schema.
    """
    return _build_rows(DIAGNOSTIC_WORKLOAD_ROWS, DIAGNOSTIC_RANKS)


def build_product_rows() -> list[dict[str, object]]:
    """Return one row per individual matrix product (6 dense + 60 factored)."""
    rows: list[dict[str, object]] = []
    for workload in WORKLOAD_ROWS:
        dense = dense_projection_counts(
            workload, IN_FEATURES, OUT_FEATURES, BYTES_PER_ELEMENT
        )
        dense_timing = model_projection_timing(dense, HARDWARE)
        configs: list[tuple[int | None, ProjectionTiming]] = [(None, dense_timing)]
        for rank in RANKS:
            factored = factored_projection_counts(
                workload, IN_FEATURES, OUT_FEATURES, rank, BYTES_PER_ELEMENT
            )
            configs.append((rank, model_projection_timing(factored, HARDWARE)))
        for rank, timing in configs:
            variant = "factored" if rank is not None else "dense"
            labels = ("XA", "ZB") if rank is not None else ("XW",)
            for index, (label, product_timing) in enumerate(
                zip(labels, timing.product_timings, strict=True), start=1
            ):
                counts = product_timing.counts
                rows.append(
                    {
                        "configuration_id": _configuration_id(workload, rank),
                        "variant": variant,
                        "rank": "" if rank is None else rank,
                        "workload_rows": workload,
                        "product_index": index,
                        "product_label": label,
                        "rows": counts.rows,
                        "inner": counts.inner,
                        "cols": counts.cols,
                        "bytes_per_element": BYTES_PER_ELEMENT,
                        "device": HARDWARE.device,
                        "precision": HARDWARE.precision,
                        "weight_elements": counts.weight_elements,
                        "flops": counts.flops,
                        "logical_bytes": counts.logical_bytes,
                        "arithmetic_intensity_flops_per_byte": counts.arithmetic_intensity,
                        "limiting_resource": product_timing.limiting_resource,
                        "compute_time_us": product_timing.compute_time_s * 1e6,
                        "memory_time_us": product_timing.memory_time_s * 1e6,
                        "roofline_time_us": product_timing.roofline_time_s * 1e6,
                    }
                )
    return rows


def build_overhead_rows() -> list[dict[str, object]]:
    """Return the 30 factored primary configurations at four illustrative overheads."""
    rows: list[dict[str, object]] = []
    for workload in WORKLOAD_ROWS:
        for rank in RANKS:
            comparison = compare_projection(
                workload, IN_FEATURES, OUT_FEATURES, rank, BYTES_PER_ELEMENT
            )
            margin_s = overhead_margin_s(
                comparison.dense, comparison.factored, HARDWARE
            )
            for overhead_us in ILLUSTRATIVE_PER_PRODUCT_OVERHEADS_US:
                overhead_s = overhead_us * 1e-6
                predictions = predict_speedups(
                    comparison.dense,
                    comparison.factored,
                    HARDWARE,
                    fixed_overhead_s=overhead_s,
                )
                dense_time = model_projection_timing(
                    comparison.dense, HARDWARE, fixed_overhead_s=overhead_s
                ).estimated_time_s
                factored_time = model_projection_timing(
                    comparison.factored, HARDWARE, fixed_overhead_s=overhead_s
                ).estimated_time_s
                rows.append(
                    {
                        "workload_rows": workload,
                        "in_features": IN_FEATURES,
                        "out_features": OUT_FEATURES,
                        "rank": rank,
                        "bytes_per_element": BYTES_PER_ELEMENT,
                        "device": HARDWARE.device,
                        "precision": HARDWARE.precision,
                        "per_product_overhead_us": overhead_us,
                        "per_product_overhead_s": overhead_s,
                        "overhead_basis": OVERHEAD_BASIS,
                        "dense_time_us": dense_time * 1e6,
                        "factored_time_us": factored_time * 1e6,
                        "roofline_speedup": predictions.roofline_with_overhead,
                        "factored_faster": predictions.factored_faster_with_overhead,
                        "overhead_margin_us": margin_s * 1e6,
                        "remaining_margin_us": margin_s * 1e6 - overhead_us,
                    }
                )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, lineterminator="\n", extrasaction="raise"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _format_number(value) for key, value in row.items()})


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

DENSE_COLOR = "#222222"
FIRST_COLOR = "#0072B2"
SECOND_COLOR = "#D55E00"
RIDGE_COLOR = "#4d4d4d"
UNITY_COLOR = "#6b6b6b"
RANK_COLORS = {512: "#009E73", 1024: "#CC79A7", 1536: "#E69F00"}


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial", "sans-serif"],
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#dcdcdc",
            "grid.linewidth": 0.6,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "lines.linewidth": 1.8,
            "svg.fonttype": "none",
            "svg.hashsalt": "efficient-deep-learning",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )
    return plt


def _style_workload_axis(ax, plt) -> None:
    from matplotlib.ticker import NullLocator

    ax.set_xscale("log")
    ax.set_xlim(0.9, 2300.0)
    ax.set_xticks(WORKLOAD_ROWS)
    ax.set_xticklabels([str(m) for m in WORKLOAD_ROWS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Workload rows $M$ (batch × tokens in prefill, active sequences in decode)")


def _save_figure(
    fig, stem: str, figure_dir: Path, png_dir: Path, plt
) -> tuple[Path, Path]:
    """Save one Matplotlib figure as canonical SVG and a 250 DPI white-bg PNG."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    svg_path = figure_dir / f"{stem}.svg"
    png_path = png_dir / f"{stem}.png"
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    fig.savefig(
        png_path,
        format="png",
        dpi=PNG_DPI,
        facecolor="white",
        edgecolor="none",
        transparent=False,
    )
    plt.close(fig)
    return svg_path, png_path


def plot_arithmetic_intensity(
    plt, figure_dir: Path, png_dir: Path
) -> tuple[Path, Path]:
    import numpy as np

    ridge = ridge_point(HARDWARE)
    workloads = np.array(CURVE_WORKLOADS)
    dense_ai = np.array(
        [
            dense_projection_counts(int(m), IN_FEATURES, OUT_FEATURES, BYTES_PER_ELEMENT)
            .arithmetic_intensity
            for m in workloads
        ]
    )
    ai_by_rank = {}
    for rank in (1024, 1536):
        first, second = [], []
        for m in workloads:
            factored = factored_projection_counts(
                int(m), IN_FEATURES, OUT_FEATURES, rank, BYTES_PER_ELEMENT
            )
            first.append(factored.products[0].arithmetic_intensity)
            second.append(factored.products[1].arithmetic_intensity)
        ai_by_rank[rank] = (np.array(first), np.array(second))

    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.9, 2300.0)
    ax.set_ylim(0.45, 3200.0)

    ax.axhspan(0.45, ridge, color="#e9f2f9", zorder=0)
    ax.axhspan(ridge, 3200.0, color="#fdf3e8", zorder=0)
    ax.axhline(ridge, color=RIDGE_COLOR, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(
        2230.0,
        ridge * 0.93,
        f"A10 BF16 ridge\n{ridge:.1f} FLOP/byte",
        ha="right",
        va="top",
        fontsize=8.2,
        color=RIDGE_COLOR,
    )
    ax.text(2230.0, 22.0, "memory-bound region (nominal)", fontsize=8.5, color="#3d5a73", ha="right")
    ax.text(2230.0, 2700.0, "compute-bound region (nominal)", fontsize=8.5, color="#8a5a2b", ha="right", va="top")

    ax.plot(workloads, dense_ai, color=DENSE_COLOR, linewidth=2.0, label="dense (one product)")
    for rank, alpha, style in ((1536, 1.0, "-"), (1024, 0.9, "--")):
        first, second = ai_by_rank[rank]
        ax.plot(
            workloads,
            first,
            color=FIRST_COLOR,
            linestyle=style,
            linewidth=1.8,
            label=f"factored first, $XA$ (r={rank})",
        )
        ax.plot(
            workloads,
            second,
            color=SECOND_COLOR,
            linestyle=style,
            linewidth=1.8,
            label=f"factored second, $ZB$ (r={rank})",
        )
    for m in WORKLOAD_ROWS:
        ax.plot([m], [dense_projection_counts(m, IN_FEATURES, OUT_FEATURES, BYTES_PER_ELEMENT).arithmetic_intensity], "o", color=DENSE_COLOR, markersize=3.2)

    # Ridge crossings: arithmetic intensity equals the ridge point.
    crossings = {"dense": compute_memory_workload_crossover(IN_FEATURES, OUT_FEATURES, HARDWARE)}
    for rank in (1536, 1024):
        crossings[f"r={rank} first"] = compute_memory_workload_crossover(
            IN_FEATURES, rank, HARDWARE
        )
        crossings[f"r={rank} second"] = compute_memory_workload_crossover(
            rank, OUT_FEATURES, HARDWARE
        )
    for value in crossings.values():
        if value is not None:
            ax.plot([value], [ridge], "o", color="white", markeredgecolor="#222222", markersize=4.2, zorder=5)
    crossing_text = (
        "Ridge crossings (rows): "
        f"dense {crossings['dense']:.0f}, "
        f"r=1536 first {crossings['r=1536 first']:.0f}, second {crossings['r=1536 second']:.0f}; "
        f"r=1024 first {crossings['r=1024 first']:.0f}, second {crossings['r=1024 second']:.0f}."
    )
    ax.text(
        0.99,
        0.03,
        crossing_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cfcfcf", "alpha": 0.92},
    )

    ax.set_xticks(WORKLOAD_ROWS)
    ax.set_xticklabels([str(m) for m in WORKLOAD_ROWS])
    from matplotlib.ticker import NullLocator

    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([1, 10, 100, 208.3, 1000])
    ax.set_yticklabels(["1", "10", "100", "208.3", "1000"])
    ax.set_xlabel("Workload rows $M$ (log scale)")
    ax.set_ylabel("Arithmetic intensity (FLOPs per logical byte, log scale)")
    ax.set_title("Arithmetic intensity versus workload: dense and factored products", loc="left")
    ax.legend(loc="upper left", ncol=1, handlelength=2.4, borderaxespad=0.4)
    fig.tight_layout()
    return _save_figure(fig, "arithmetic_intensity_vs_workload", figure_dir, png_dir, plt)


def plot_roofline(plt, figure_dir: Path, png_dir: Path) -> tuple[Path, Path]:
    import numpy as np

    peak_tflops = HARDWARE.peak_compute_flops_per_s / 1e12
    bandwidth_tflops_per_ai = HARDWARE.bandwidth_bytes_per_s / 1e12
    ridge = ridge_point(HARDWARE)
    x = np.geomspace(0.5, 3000.0, 400)
    roof = np.minimum(peak_tflops, x * bandwidth_tflops_per_ai)

    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 3000.0)
    ax.set_ylim(0.2, 320.0)
    ax.fill_between(x, 0.2, roof, color="#eef4f8", zorder=0)
    ax.plot(x, roof, color="#1d3557", linewidth=2.2, label="nominal attainable throughput", zorder=3)
    ax.axvline(ridge, color=RIDGE_COLOR, linestyle=":", linewidth=1.0, zorder=1)
    ax.plot([ridge], [peak_tflops], "o", color="white", markeredgecolor="#1d3557", markersize=6.0, zorder=5)
    ax.annotate(
        f"ridge point\n{ridge:.1f} FLOP/byte, {peak_tflops:.0f} TFLOP/s",
        xy=(ridge, peak_tflops),
        xytext=(ridge * 1.02, peak_tflops * 1.48),
        fontsize=8,
        color="#1d3557",
        arrowprops={"arrowstyle": "->", "color": "#1d3557", "linewidth": 0.9},
        ha="left",
        va="bottom",
    )
    ax.text(2.4, 0.3, "bandwidth-limited\ntime = bytes / bandwidth\nthroughput = AI × BW", fontsize=8.2, color="#3d5a73")
    ax.text(2600.0, 30.0, "compute-limited\nthroughput = peak compute", fontsize=8.2, color="#8a5a2b", ha="right")

    # Representative dense and factored operations at r = 1536.
    marker_by_kind = {"dense": ("o", DENSE_COLOR), "first": ("^", FIRST_COLOR), "second": ("s", SECOND_COLOR)}
    for workload, label in ((1, "decode (M=1)"), (1024, "prefill (M=1024)")):
        dense = dense_projection_counts(workload, IN_FEATURES, OUT_FEATURES, BYTES_PER_ELEMENT)
        factored = factored_projection_counts(workload, IN_FEATURES, OUT_FEATURES, 1536, BYTES_PER_ELEMENT)
        entries = (("dense", dense.products[0]), ("first", factored.products[0]), ("second", factored.products[1]))
        for kind, product in entries:
            ai = product.arithmetic_intensity
            throughput = min(HARDWARE.peak_compute_flops_per_s, ai * HARDWARE.bandwidth_bytes_per_s) / 1e12
            marker, color = marker_by_kind[kind]
            ax.plot(
                [ai],
                [throughput],
                marker=marker,
                color=color,
                markersize=7.0,
                markeredgecolor="white",
                markeredgewidth=0.7,
                linestyle="none",
                zorder=6,
            )
    ax.annotate(
        "decode (M=1): dense, first and\nsecond products coincide near AI ≈ 1",
        xy=(1.0, 0.6),
        xytext=(0.6, 150.0),
        fontsize=8,
        color="#333333",
        arrowprops={"arrowstyle": "->", "color": "#555555", "linewidth": 0.9},
        ha="left",
        va="bottom",
    )
    ax.annotate(
        "prefill (M=1024): dense, first and\nsecond all reach the compute ceiling",
        xy=(550.0, peak_tflops),
        xytext=(11.0, 158.0),
        fontsize=8,
        color="#333333",
        arrowprops={"arrowstyle": "->", "color": "#555555", "linewidth": 0.9},
        ha="left",
        va="bottom",
    )

    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    handles = [
        Line2D([0], [0], color=DENSE_COLOR, marker="o", linestyle="none", markersize=6.5, label="dense $XW$"),
        Line2D([0], [0], color=FIRST_COLOR, marker="^", linestyle="none", markersize=7.0, label="factored first $XA$ (r=1536)"),
        Line2D([0], [0], color=SECOND_COLOR, marker="s", linestyle="none", markersize=6.5, label="factored second $ZB$ (r=1536)"),
    ]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.5, borderaxespad=0.6)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Arithmetic intensity (FLOPs per logical byte)")
    ax.set_ylabel("Attainable throughput (TFLOP/s, nominal roof)")
    ax.set_title("Classical Roofline on the nominal A10 BF16 roof (analytical, not measured)", loc="left", fontsize=9.8)
    fig.tight_layout()
    return _save_figure(fig, "roofline_diagram", figure_dir, png_dir, plt)


def plot_break_even_rank(
    plt, figure_dir: Path, png_dir: Path
) -> tuple[Path, Path]:
    import numpy as np

    from efficient_deep_learning.projections import (
        arithmetic_break_even_rank,
        logical_traffic_break_even_rank,
    )

    arithmetic = arithmetic_break_even_rank(IN_FEATURES, OUT_FEATURES)
    workloads = np.geomspace(1.0, 2048.0, 400)
    traffic = (IN_FEATURES * OUT_FEATURES) / (
        IN_FEATURES + OUT_FEATURES + 2.0 * workloads
    )

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.set_xscale("log")
    ax.set_xlim(0.9, 2300.0)
    ax.set_ylim(420.0, 1760.0)
    ax.fill_between(workloads, traffic, arithmetic, color="#fbe3cf", alpha=0.75, zorder=0)
    ax.plot(workloads, traffic, color=FIRST_COLOR, linewidth=2.0, label="logical-traffic threshold $KN/(K+N+2M)$", zorder=3)
    ax.axhline(arithmetic, color=DENSE_COLOR, linewidth=1.8, label=f"weight / FLOP threshold $KN/(K+N)$ = {arithmetic:.1f}", zorder=3)

    for rank in RANKS:
        ax.axhline(rank, color="#7a7a7a", linestyle=":", linewidth=1.0, zorder=2)
        ax.text(
            1.015,
            rank,
            f"r = {rank}",
            transform=ax.get_yaxis_transform(),
            fontsize=8,
            color="#444444",
            va="center",
            ha="left",
            clip_on=False,
        )

    for workload in WORKLOAD_ROWS:
        rank_value = logical_traffic_break_even_rank(workload, IN_FEATURES, OUT_FEATURES)
        ax.plot([workload], [rank_value], "o", color=FIRST_COLOR, markersize=3.8, zorder=5)

    crossover = compare_projection(1, IN_FEATURES, OUT_FEATURES, 1536, BYTES_PER_ELEMENT).logical_traffic_workload_crossover
    ax.plot([crossover], [1536.0], "o", color="#111111", markersize=5.0, zorder=6)
    ax.annotate(
        f"r = 1536 crosses at\n$M^*$ = {crossover:.1f} rows",
        xy=(crossover, 1536.0),
        xytext=(42.0, 1405.0),
        fontsize=8,
        color="#222222",
        arrowprops={"arrowstyle": "->", "color": "#444444", "linewidth": 0.9},
        ha="left",
        va="top",
    )
    ax.text(
        650.0,
        1175.0,
        "weights, FLOPs and\nlogical traffic all fall",
        fontsize=8.2,
        color="#24506e",
        ha="center",
        va="center",
    )
    ax.text(2.2, 1685.0, "all three grow", fontsize=8.0, color="#555555")

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullLocator

    handles = [
        Line2D([0], [0], color=DENSE_COLOR, linewidth=1.8, label=f"weight / FLOP threshold = {arithmetic:.1f}"),
        Line2D([0], [0], color=FIRST_COLOR, linewidth=2.0, label="logical-traffic threshold $KN/(K+N+2M)$"),
        Line2D([0], [0], color="#7a7a7a", linestyle=":", linewidth=1.0, label="proposed experimental ranks"),
        Patch(facecolor="#fbe3cf", edgecolor="none", label="FLOPs and weights fall, logical traffic rises"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.165),
        ncol=2,
        frameon=False,
        fontsize=7.8,
        borderaxespad=0.0,
        columnspacing=1.3,
        handlelength=2.2,
    )
    ax.set_xticks(WORKLOAD_ROWS)
    ax.set_xticklabels([str(m) for m in WORKLOAD_ROWS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Workload rows $M$ (log scale)")
    ax.set_ylabel("Continuous break-even rank $r^*$")
    ax.set_title("Break-even ranks versus workload (K = 2048, N = 8192)", loc="left")
    fig.tight_layout(rect=(0.0, 0.0, 0.89, 1.0))
    return _save_figure(fig, "break_even_rank_vs_workload", figure_dir, png_dir, plt)


def _zero_overhead_speedup_at_continuous_rows(rows: float, rank: int) -> float:
    """Zero-overhead nominal Roofline speedup at a continuous (non-integer) M."""
    k = IN_FEATURES
    n = OUT_FEATURES
    b = BYTES_PER_ELEMENT
    dense_time = roofline_time(
        2.0 * rows * k * n, b * (rows * k + k * n + rows * n), HARDWARE
    )
    first_time = roofline_time(
        2.0 * rows * k * rank, b * (rows * k + k * rank + rows * rank), HARDWARE
    )
    second_time = roofline_time(
        2.0 * rows * rank * n, b * (rows * rank + rank * n + rows * n), HARDWARE
    )
    return dense_time / (first_time + second_time)


def plot_predicted_speedup(
    plt, figure_dir: Path, png_dir: Path
) -> tuple[Path, Path]:
    import numpy as np

    workloads = np.array(CURVE_WORKLOADS)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.5))

    # Panel (a): FLOP-only and zero-overhead nominal Roofline speedups.
    for rank in (512, 1024, 1536):
        color = RANK_COLORS[rank]
        flop_speedups = []
        roofline_speedups = []
        for m in workloads:
            dense = dense_projection_counts(int(m), IN_FEATURES, OUT_FEATURES, BYTES_PER_ELEMENT)
            factored = factored_projection_counts(int(m), IN_FEATURES, OUT_FEATURES, rank, BYTES_PER_ELEMENT)
            predictions = predict_speedups(dense, factored, HARDWARE, 0.0)
            flop_speedups.append(predictions.flop_only)
            roofline_speedups.append(predictions.roofline_zero_overhead)
        ax_a.plot(workloads, flop_speedups, color=color, linestyle="--", linewidth=1.4)
        ax_a.plot(workloads, roofline_speedups, color=color, linestyle="-", linewidth=1.9, label=f"r = {rank}")
    dense_crossing = compute_memory_workload_crossover(
        IN_FEATURES, OUT_FEATURES, HARDWARE
    )
    assert dense_crossing is not None
    r512_min_speedup = _zero_overhead_speedup_at_continuous_rows(dense_crossing, 512)
    ax_a.axvline(dense_crossing, color="#555555", linestyle=":", linewidth=1.0, zorder=1)
    ax_a.plot(
        [dense_crossing],
        [r512_min_speedup],
        marker="o",
        markersize=4.2,
        color=RANK_COLORS[512],
        markeredgecolor="white",
        markeredgewidth=0.6,
        linestyle="none",
        zorder=7,
    )
    ax_a.text(
        dense_crossing * 0.93,
        3.67,
        f"dense ridge crossing: M ≈ {dense_crossing:.1f} rows\n"
        f"r = 512 minimum ≈ {r512_min_speedup:.3f} (nominal)",
        ha="right",
        va="top",
        fontsize=7.2,
        color="#333333",
    )
    ax_a.axhline(1.0, color=UNITY_COLOR, linestyle=":", linewidth=1.1)
    ax_a.text(1900.0, 1.012, "unity (no gain)", fontsize=7.8, color=UNITY_COLOR, ha="right", va="bottom")
    _style_workload_axis(ax_a, plt)
    ax_a.set_xlim(0.9, 2300.0)
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.97, 3.7)
    ax_a.set_yticks([1.0, 1.25, 1.6, 2.0, 2.5, 3.2])
    ax_a.set_yticklabels(["1.0", "1.25", "1.6", "2.0", "2.5", "3.2"])
    ax_a.set_ylabel("Predicted speedup, dense time / factored time (log scale)")
    ax_a.set_title("(a) Nominal zero-overhead speedup: FLOP-only vs Roofline", loc="left", fontsize=9.8)
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter, NullLocator

    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    handles = [
        Line2D([0], [0], color=RANK_COLORS[512], linewidth=1.9, label="r = 512, Roofline"),
        Line2D([0], [0], color=RANK_COLORS[1024], linewidth=1.9, label="r = 1024, Roofline"),
        Line2D([0], [0], color=RANK_COLORS[1536], linewidth=1.9, label="r = 1536, Roofline"),
        Line2D([0], [0], color="#666666", linewidth=1.4, linestyle="--", label="FLOP-only (dashed, rank color)"),
    ]
    ax_a.legend(
        handles=handles,
        loc="center right",
        fontsize=7.5,
        borderaxespad=0.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.95,
    )

    # Panel (b): illustrative per-product fixed overhead.
    overhead_us = np.linspace(0.0, 10.0, 101)
    configs = (
        (1, 1536, "#D55E00"),
        (128, 1536, "#E69F00"),
        (1024, 1536, "#0072B2"),
        (1, 1024, "#009E73"),
    )
    for workload, rank, color in configs:
        dense = dense_projection_counts(workload, IN_FEATURES, OUT_FEATURES, BYTES_PER_ELEMENT)
        factored = factored_projection_counts(workload, IN_FEATURES, OUT_FEATURES, rank, BYTES_PER_ELEMENT)
        speedups = [
            predict_speedups(dense, factored, HARDWARE, float(us) * 1e-6).roofline_with_overhead
            for us in overhead_us
        ]
        ax_b.plot(overhead_us, speedups, color=color, linewidth=1.8, label=f"M = {workload}, r = {rank}")
        marked = [
            predict_speedups(dense, factored, HARDWARE, float(us) * 1e-6).roofline_with_overhead
            for us in ILLUSTRATIVE_PER_PRODUCT_OVERHEADS_US
        ]
        ax_b.plot(
            ILLUSTRATIVE_PER_PRODUCT_OVERHEADS_US,
            marked,
            linestyle="none",
            marker="o",
            markersize=4.5,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )
    ax_b.axhline(1.0, color=UNITY_COLOR, linestyle=":", linewidth=1.1)
    ax_b.text(10.25, 0.995, "unity (no gain)", fontsize=7.8, color=UNITY_COLOR, ha="right", va="top")
    ax_b.set_xlim(-0.2, 10.4)
    ax_b.set_ylim(0.88, 1.67)
    ax_b.set_xticks(ILLUSTRATIVE_PER_PRODUCT_OVERHEADS_US)
    ax_b.set_xlabel("Hypothetical overhead per matrix product (µs); illustrative, not A10 measurements")
    ax_b.set_ylabel("Predicted Roofline speedup (linear scale)")
    ax_b.set_title("(b) Effect of illustrative fixed overhead (not measured)", loc="left", fontsize=9.8)
    ax_b.legend(loc="upper right", fontsize=7.8, borderaxespad=0.4)

    fig.tight_layout(w_pad=2.2)
    return _save_figure(fig, "predicted_speedup", figure_dir, png_dir, plt)


def generate_figures(
    output_dir: Path, png_dir: Path = DEFAULT_PNG_DIR
) -> list[tuple[Path, Path]]:
    """Generate the four analytical figures as SVG and matching 250 DPI PNGs."""
    plt = _setup_matplotlib()
    figure_dir = Path(output_dir) / "figures"
    png_dir = Path(png_dir)
    return [
        plot_arithmetic_intensity(plt, figure_dir, png_dir),
        plot_roofline(plt, figure_dir, png_dir),
        plot_break_even_rank(plt, figure_dir, png_dir),
        plot_predicted_speedup(plt, figure_dir, png_dir),
    ]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_experiment(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    png_dir: Path = DEFAULT_PNG_DIR,
) -> dict[str, Path]:
    """Write curated CSV/SVG outputs under ``output_dir`` and PNG copies under ``png_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    primary_path = output_dir / "primary_predictions.csv"
    product_path = output_dir / "product_breakdown.csv"
    overhead_path = output_dir / "overhead_sensitivity.csv"
    diagnostic_path = output_dir / "diagnostic_predictions.csv"
    _write_csv(primary_path, build_primary_rows(), PRIMARY_FIELDS)
    _write_csv(product_path, build_product_rows(), PRODUCT_BREAKDOWN_FIELDS)
    _write_csv(overhead_path, build_overhead_rows(), OVERHEAD_FIELDS)
    _write_csv(diagnostic_path, build_diagnostic_rows(), PRIMARY_FIELDS)
    outputs: dict[str, Path] = {
        "primary_predictions": primary_path,
        "product_breakdown": product_path,
        "overhead_sensitivity": overhead_path,
        "diagnostic_predictions": diagnostic_path,
    }
    for svg_path, png_path in generate_figures(output_dir, png_dir):
        outputs[svg_path.stem] = svg_path
        outputs[f"{svg_path.stem}_png"] = png_path
    return outputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV and SVG outputs (default: results/analytical).",
    )
    parser.add_argument(
        "--png-dir",
        type=Path,
        default=DEFAULT_PNG_DIR,
        help="Directory for 250 DPI PNG copies of figures (default: artifacts/figures).",
    )
    args = parser.parse_args(argv)
    outputs = run_experiment(args.output_dir, args.png_dir)
    print(f"Wrote {len(outputs)} analytical outputs:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
