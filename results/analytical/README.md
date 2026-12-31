# Curated analytical outputs

Analytical predictions for the Pythia-1B MLP expansion projection ($K = 2048$, $N = 8192$, BF16) on the nominal NVIDIA A10 BF16 dense configuration ($125$ TFLOP/s dense peak, $600$ GB/s, $2$ bytes per element). **Everything here is modeled, not measured on a GPU.**

Regenerate all files with:

```bash
uv run python experiments/analytical_performance_model.py
```

## Files

| File | Contents |
|---|---|
| `primary_predictions.csv` | 36 primary configurations: six workloads $M \in \{1, 8, 128, 512, 1024, 2048\}$, each with one dense baseline (`variant=dense`, empty `rank`) and five factored variants at ranks 512, 768, 1024, 1280 and 1536. Includes exact counts, per-product quantities, limiting resources, nominal times in microseconds, signed reductions (fractions are dimensionless: 0.0625 = 6.25%), speedups and overhead margins. |
| `product_breakdown.csv` | One row per individual matrix product (6 dense `XW` products and 60 factored `XA`/`ZB` products) with shapes, counts, arithmetic intensity, limiting resource and Roofline times. |
| `overhead_sensitivity.csv` | The 30 factored primary configurations at hypothetical per-product fixed overheads of 0, 2, 4 and 10 µs. Each matrix product in both paths pays the overhead: dense once, factored twice. The `overhead_basis` column labels these as illustrative assumptions, not A10 measurements. |
| `diagnostic_predictions.csv` | Six separate diagnostic configurations near the nominal dense ridge crossing: $M \in \{224, 256\}$, each with a dense baseline and factored ranks 512 and 1600. Same schema as `primary_predictions.csv`. These are candidate future evaluation shapes, not calibration data and not part of the 36-configuration primary grid. |
| `figures/arithmetic_intensity_vs_workload.svg` | Arithmetic intensity of dense and selected factored products versus workload, with the A10 BF16 ridge point (208.3 FLOPs/byte) and ridge crossings. |
| `figures/roofline_diagram.svg` | Classical Roofline on the nominal roof with analytical decode ($M = 1$) and prefill ($M = 1024$) operations. |
| `figures/break_even_rank_vs_workload.svg` | Constant weight/FLOP break-even rank, workload-dependent logical-traffic break-even rank and proposed experimental ranks. |
| `figures/predicted_speedup.svg` | FLOP-only versus nominal Roofline speedups across workloads (with the dense ridge crossing and the $r = 512$ nominal minimum marked), and the effect of illustrative per-product fixed overheads. |

SVG is the canonical version-controlled figure format. Each figure is also exported at 250 DPI with a white background as a PNG copy under `artifacts/figures/` (ignored by Git).

## Reading the CSV files

- Times are in microseconds (`_us`), byte counts in bytes (`_bytes`), element/operation counts are exact integers.
- `flop_only_speedup` is rank-specific and independent of workload: for the primary ranks 512, 768, 1024, 1280 and 1536 it is 3.2, 2.1333..., 1.6, 1.28 and 1.0667...; it is not 3.2 for every rank.
- `weight_reduction_fraction`, `flop_reduction_fraction` and `logical_traffic_reduction_fraction` are signed relative reductions $(dense - factored) / dense$; negative values mean the factored form is larger. `weight_reduction_elements`, `flop_reduction` and `logical_traffic_reduction_bytes` are signed absolute savings.
- `limiting_resources` lists the nominal limiting resource of each product in order (`compute` or `memory`, joined by `;` for the two factored products). Ties at the ridge point count as `compute`.
- `nominal_roofline_time_us` is the sum of per-product Roofline times with zero overhead. `dense_nominal_roofline_time_us` is the matching dense baseline time for each row.
- `overhead_margin_us` is the dense minus factored nominal zero-overhead time: the per-product fixed overhead at which predicted speedup reaches one. It is signed. It describes sensitivity under the assumed nominal hardware rates and per-product overhead model, not a measured launch cost; actual performance also depends on kernel efficiency, cache behavior, scheduling and other implementation effects.
- `logical_traffic_workload_crossover_rows` is the continuous workload where dense and factored logical traffic are equal at that rank.
- Dense baseline rows have empty `rank`, empty `product_2_*` columns and empty comparison fields; they are never encoded as a rank-zero factorization.

For the diagnostic grid, the nominal zero-overhead Roofline speedups at rank 1600 are 0.98332 at $M = 224$ (FLOP-only predicts 1.024) and 1.01472 at $M = 256$ (FLOP-only 1.024): the predicted direction reverses across the dense ridge crossing, and at $M = 224$ the two predictors disagree in sign.

The full methodology, worked example, regime derivation and interpretation of the figures are in [`../../docs/analytical_performance_model.md`](../../docs/analytical_performance_model.md).
