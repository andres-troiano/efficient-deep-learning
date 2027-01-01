# Empirical projection results: A10 latency calibration and held-out evaluation

This page summarizes a single unprofiled NVIDIA A10 study of synthetic transformer projections. It compares measured dense and low-rank factored latency with three predictors: FLOP-only latency, a zero-overhead nominal Roofline, and a calibrated effective Roofline fitted on separate calibration shapes. Predictions for every evaluation cell were saved before evaluation timing. No refit, retuning, retiming or split change is performed by the public reproduction path.

The original analytical outputs under [`results/analytical/`](../analytical/) are unchanged. Everything below is an empirical measurement on one A10 device for a synthetic projection operation; it is not a language-model quality result and does not use Pythia weights or datasets.

## Device, workload and measurement convention

- **Device:** NVIDIA A10, compute capability 8.6, 72 SMs, native BF16 support `true`; BF16 (`2` bytes per element), eager PyTorch `2.16.0+cu132`, CUDA `13.2`, cuDNN `92801`, one process/device.
- **Projection:** Pythia-1B MLP expansion dimensions `K=2048`, `N=8192`, BF16, no bias or activation in the timed operator. Mathematical layout is `X[M,K]` and `Y = X W + b`; dense stores `W.T[N,K]` and computes `X @ W.T`; the factored path computes `Y = (X @ A.T) @ B.T + b` with rank `r` and two dependent matrix products. Dense and factored paths share the same device, stream, layout, preallocation and input/seeds within a workload cell. Complete factored time is timed with both products back-to-back with no synchronization between them.
- **Reuse modes:** `repeated_weights` uses one fixed weight slot per path; `rotating_weights` rotates a preallocated pool of 8 weight sets on every operator repetition. Modes are reported separately and never pooled.
- **Splits (disjoint):**

| Split | Workloads `M` | Ranks `r` | Paths timed | Role |
|---|---|---|---|---|
| Calibration | 4, 32, 64, 192, 320, 384, 768, 1536 | 512, 768, 1024, 1280, 1536 | dense, complete factored, isolated first, isolated second | Fit only; never scored |
| Primary held-out | 8, 512, 2048 | 512, 768, 1024, 1280, 1536 | dense, complete factored | Held-out evaluation (scored separately) |
| Diagnostic held-out | 224, 256 | 512, 1600 | dense, complete factored | Separate held-out evaluation; includes `r=1600` |
| Development | 1, 128, 1024 | 512, 768, 1024, 1280, 1536 | dense, complete factored | Coverage/drift only; excluded from fit and held-out scores |

The original six analytical `M` values (`1, 8, 128, 512, 1024, 2048`) split across development (`1, 128, 1024`) and primary held-out (`8, 512, 2048`). The diagnostic `r=1600` cells are kept separate throughout.

- **Timing:** CUDA events only; 5 blocks × 20 dense/factored pairs per block × 10 operator repetitions per group (100 paired groups per cell), 20 warm-up executions per path. Contexts and block rounds were reproducibly shuffled; dense/factored pairs stayed adjacent; all five blocks were retained. Timing excludes setup, allocation, warm-up and validation. Profiling and wall timing were disabled for these measurements. A context executes one comparison/mode at a time under a memory budget.
- **Estimators:** `measured_speedup` is the median of the 100 per-pair dense/factored ratios within a cell; `measured_saving` is the median per-pair dense−factored difference in µs. Per-cell dense and factored latencies are marginal medians over their 100 path observations. Block medians are medians of 20 paired ratios within each block; block range is `100 * (max_block_median - min_block_median) / cell_median_speedup`. These are **descriptive within-run variability from five blocks in one process**, not independent run-to-run replication or confidence intervals.
- **Positive definition:** an actual gain means measured median paired speedup **> 1** (the original criterion). The later 1.05 end-to-end target is not used to redefine direction. A speedup exactly equal to 1 is a tie and counts as non-positive.
- **Error notation:** `MdAPE` is the median absolute percentage error across shapes; `MAPE` is the mean absolute percentage error. For dense latency, repeated rank comparisons at the same `M` are collapsed by median into one value per unique `M`. The **primary dense metric covers the three unique workloads M=8, 512, 2048**; the diagnostic dense metric covers the two unique workloads M=224, 256.

## Predictors and effective model parameters

- **FLOP-only:** `T = F / P_nominal` per product, summed over the two sequential products for factored; speedup = dense/factored.
- **Nominal Roofline:** `T = max(F/P_nominal, Q/BW_nominal)` with zero overhead, summed over products; `P_nominal=125 TFLOP/s`, `BW_nominal=600 GB/s` for nominal A10 BF16 and `Q` the modeled logical bytes.
- **Calibrated effective Roofline:** `T_us = tau_us + max(F/(peak_tflops*1e6), Q/(bandwidth_gbs*1e3))` per product, summed over first+second for factored. One triple was fitted per reuse mode on calibration-only path medians (calibration `M` values and ranks above), using equal-weight squared log-latency error; complete-factored timings, speedups, profiler data and evaluation outcomes were excluded. **The fitted rates are effective model parameters, not physical hardware measurements.**

| Mode | `tau_us` | `peak_tflops` | `bandwidth_gbs` | Log RMSE | Converged | Boundary params | Condition no. | Compute / memory obs |
|---|---:|---:|---:|---:|---|---|---:|---|
| repeated_weights | 7.262 | 53.60 | 529.88 | 0.192 | true | none | 21.4 | 55 / 33 |
| rotating_weights | 10.490 | 56.84 | 553.14 | 0.157 | true | none | 20.4 | 55 / 33 |

Both fits had no weak-identification flag and covered compute- and memory-bound calibration observations. Full fit fields are in [`data/fitted_parameters.csv`](data/fitted_parameters.csv). Calibration block-spread gate (flag >5%): 1/80 contexts flagged, **rotating M=32, r=512** (range 5.78%, block medians 2.152, 2.043, 2.168, 2.129, 2.162), isolated rather than widespread, material-defect flag false; all blocks retained. See [`tables/calibration_stability.csv`](tables/calibration_stability.csv) and [`tables/calibration_flagged_contexts.csv`](tables/calibration_flagged_contexts.csv).

## Primary held-out results (15 shapes per mode)

Prevalence (actual positive rate = always-predict-gain accuracy): repeated **0.800** (12/15 gains; 3 non-gains including one exact tie at M=8, r=1536), rotating **0.867** (13/15 gains; 2 losses). Predictions were saved before these timings were collected.

| Mode | Predictor | Factored MdAPE / MAPE / max APE | Dense MdAPE / MAPE (M=8, 512, 2048) | Speedup MdAPE / MAPE | Direction acc. (always-gain) | Balanced acc. | TP/FP/TN/FN | Pred. gains |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Repeated | FLOP-only | 58.1 / 69.1 / 98.0% | 49.2 / 63.9% | 15.6 / 17.4% | 0.800 (0.800) | 0.500 | 12/3/0/0 | 15 |
| Repeated | Nominal Roofline | 52.1 / 49.4 / 61.7% | 45.2 / 41.2% | 15.6 / 17.2% | 0.800 (0.800) | 0.500 | 12/3/0/0 | 15 |
| Repeated | **Calibrated** | **6.0 / 8.3 / 21.6%** | 21.1 / 20.1% | **8.7 / 11.7%** | **0.867** (0.800) | **0.667** | 12/2/1/0 | 14 |
| Rotating | FLOP-only | 58.4 / 69.1 / 98.0% | 49.2 / 63.8% | 16.0 / 17.5% | 0.867 (0.867) | 0.500 | 13/2/0/0 | 15 |
| Rotating | Nominal Roofline | 51.9 / 49.5 / 61.5% | 45.0 / 41.2% | 16.0 / 17.3% | 0.867 (0.867) | 0.500 | 13/2/0/0 | 15 |
| Rotating | **Calibrated** | **7.5 / 7.6 / 18.4%** | 15.6 / 15.9% | **12.8 / 12.7%** | 0.800 (0.867) | 0.462 | 12/2/0/1 | 14 |

- **Confusion errors by cell (positive = measured median paired speedup > 1).** For primary rotating calibrated (TP/FP/TN/FN = 12/2/0/1): false positives are **M=512, r=1536** (measured 0.9847, predicted 1.0276) and **M=2048, r=1536** (measured 0.9812, predicted 1.0564); the false negative is **M=8, r=1536** (measured 1.0027 tiny gain, predicted 0.9132) — this is a missed actual gain, not a missed actual loss, and there are two false positives, not one. No true negatives for rotating calibrated. For primary repeated calibrated (12/2/1/0): the true negative is the exact tie at **M=8, r=1536** (measured exactly 1.0000, predicted 0.9543); its false positives are **M=512, r=1536** (measured 0.9844, predicted 1.0405) and **M=2048, r=1536** (measured 0.9802, predicted 1.0599). FLOP-only and nominal Roofline predict gains at all 15 primary cells (3 FP repeated, 2 FP rotating because every non-gain is called a gain). Every misclassified primary and diagnostic cell is listed in [`tables/classification_errors.csv`](tables/classification_errors.csv).
- **Paired savings (cell-level median paired savings in µs):** primary repeated median of cell medians **45.57**, range **−20.28** (M=2048, r=1536) to **+582.45** (M=2048, r=512); rotating **45.46**, range **−18.89** to **+584.76** (same extrema cells). The loss cells are both r=1536 at M=512 and M=2048; M=8 repeated r=1536 is an exact 0.0 µs tie and rotating r=1536 is +0.21 µs. See [`tables/paired_savings_summary.csv`](tables/paired_savings_summary.csv) and per-cell values in [`tables/primary_outcomes.csv`](tables/primary_outcomes.csv).
- **What calibrated latency does and does not fix:** calibrated factored-latency MdAPE is 6.0% (repeated) and 7.5% (rotating) vs ~52% nominal Roofline and ~58% FLOP-only. Dense latency is still overpredicted at large held-out `M` (repeated measured/predicted: M=8 79.3/70.9 µs, M=512 270.7/327.8 µs, M=2048 1003.2/1289.4 µs; MdAPE 21.1% repeated, 15.6% rotating). Speedup/direction gains are modest and not uniform: rotating calibrated direction accuracy 0.800 is below always-gain 0.867 and balanced accuracy 0.462.

## Diagnostic held-out results (separate; 4 shapes per mode)

Prevalence 2/4 = **0.500** in both modes (two gains at r=512, two losses at r=1600); always-gain accuracy 0.500. The diagnostic dense metric covers the two unique workloads **M=224, 256**.

| Mode | Predictor | Factored MdAPE / MAPE / max APE | Dense MdAPE / MAPE (M=224, 256) | Speedup MdAPE / MAPE | Direction acc. (always-gain) | Balanced acc. | TP/FP/TN/FN | Pred. gains |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Repeated | FLOP-only | 64.9 / 64.0 / 71.7% | 51.9 / 51.9% | 38.5 / 39.0% | 0.500 (0.500) | 0.500 | 2/2/0/0 | 4 |
| Repeated | Nominal Roofline | 58.5 / 58.2 / 61.9% | 50.6 / 50.6% | 18.7 / 19.3% | 0.750 (0.500) | 0.750 | 2/1/1/0 | 3 |
| Repeated | **Calibrated** | **10.6 / 10.2 / 16.6%** | 17.7 / 17.7% | 18.7 / 19.8% | **1.000** (0.500) | **1.000** | 2/0/2/0 | 2 |
| Rotating | FLOP-only | 64.3 / 63.9 / 72.8% | 51.5 / 51.5% | 38.5 / 39.4% | 0.500 (0.500) | 0.500 | 2/2/0/0 | 4 |
| Rotating | Nominal Roofline | 58.2 / 58.2 / 62.5% | 50.2 / 50.2% | 18.8 / 19.6% | 0.750 (0.500) | 0.750 | 2/1/1/0 | 3 |
| Rotating | **Calibrated** | **6.5 / 7.4 / 14.6%** | 14.6 / 14.6% | 11.4 / 12.9% | **1.000** (0.500) | **1.000** | 2/0/2/0 | 2 |

Diagnostic cells and predictions (separately showing `r=1600`):

| Mode | Cell | Measured dense / factored µs | Measured speedup | Calibrated pred. | Nominal Roofline pred. | FLOP-only pred. | Block range |
|---|---|---:|---:|---:|---:|---:|---:|
| Repeated | M=224, r=1600 | 135.12 / 147.05 | 0.919 | **0.974** | 0.983 | 1.024 | 0.41% |
| Repeated | M=256, r=1600 | 134.86 / 146.74 | 0.919 | **0.980** | 1.015 | 1.024 | 0.18% |
| Rotating | M=224, r=1600 | 131.48 / 145.20 | 0.917 | **0.951** | 0.983 | 1.024 | 0.23% |
| Rotating | M=256, r=1600 | 134.86 / 147.05 | 0.917 | **0.959** | 1.015 | 1.024 | 0.06% |
| Repeated | M=224, r=512 | 129.43 / 66.30 | 1.933 | 2.528 | 2.456 | 3.200 | 7.15% |
| Repeated | M=256, r=512 | 135.78 / 71.17 | 1.908 | 2.593 | 2.537 | 3.200 | 0.58% |
| Rotating | M=224, r=512 | 133.17 / 68.97 | 1.935 | 2.291 | 2.456 | 3.200 | 3.60% |
| Rotating | M=256, r=512 | 131.48 / 69.43 | 1.895 | 2.369 | 2.537 | 3.200 | 0.86% |

All four `r=1600` cells are actual losses. Calibrated predicts loss in all four and has direction accuracy 1.000 / balanced 1.000 over the four diagnostic cells; nominal Roofline flips to a predicted gain at M=256 (1.015) and FLOP-only predicts 1.024 everywhere. At `r=512` calibrated preserves sign but overstates speedup (2.29–2.59 vs 1.90–1.94). Diagnostic paired savings median of cell medians: repeated **25.06** µs (range −11.88 at M=224, r=1600 to +64.72 at M=256, r=512); rotating **25.09** µs (range −12.19 to +64.31). Development paired savings (not scored): repeated median 23.35 µs (range −4.81 to +310.53), rotating 24.27 µs (range −3.28 to +312.42). Full cells: [`tables/diagnostic_outcomes.csv`](tables/diagnostic_outcomes.csv), [`tables/development_outcomes.csv`](tables/development_outcomes.csv).

## H2: largest tested rank beating dense across the original six M values

The original six `M` values are shown separately for development (excluded from fit/held-out metrics) and primary held-out rows. Values are the five measured median paired speedups at the five tested ranks. The endpoint remains the original strict rule: a win means median paired speedup **>1**. A `1280–1536` bracket is the adjacent tested-rank interval containing a transition, not an interpolated crossover; for M=8 repeated the transition is from a gain at r=1280 to an exact tie at r=1536 (1.0000), not a strict sign reversal. No exact crossover is estimated and modes are not pooled. All rows are monotone decreasing in speedup across the five tested ranks; no multiple transition intervals occur within the tested grid.

**Development rows (not scored):**

| Mode | M | r=512 | r=768 | r=1024 | r=1280 | r=1536 | Largest tested rank >1 | Crossing bracket(s) among tested ranks |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Repeated | 1 | 2.412 | 1.782 | 1.411 | 1.143 | 0.990 | 1280 | 1280–1536 |
| Repeated | 128 | 1.664 | 1.342 | 1.178 | 1.086 | 0.951 | 1280 | 1280–1536 |
| Repeated | 1024 | 2.552 | 1.710 | 1.430 | 1.163 | 1.010 | 1536 (all five tested ranks >1) | none: all tested ranks >1 |
| Rotating | 1 | 2.414 | 1.787 | 1.406 | 1.148 | 0.990 | 1280 | 1280–1536 |
| Rotating | 128 | 1.659 | 1.359 | 1.186 | 1.090 | 0.966 | 1280 | 1280–1536 |
| Rotating | 1024 | 2.546 | 1.709 | 1.431 | 1.165 | 1.011 | 1536 (all five tested ranks >1) | none: all tested ranks >1 |

**Primary held-out rows:**

| Mode | M | r=512 | r=768 | r=1024 | r=1280 | r=1536 | Largest tested rank >1 | Crossing bracket(s) among tested ranks |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Repeated | 8 | 2.378 | 1.742 | 1.421 | 1.186 | 1.000 | 1280 | 1280–1536 (gain→tie at 1536) |
| Repeated | 512 | 2.385 | 1.707 | 1.445 | 1.069 | 0.984 | 1280 | 1280–1536 |
| Repeated | 2048 | 2.416 | 1.844 | 1.509 | 1.107 | 0.980 | 1280 | 1280–1536 |
| Rotating | 8 | 2.336 | 1.740 | 1.424 | 1.189 | 1.003 | 1536 (all five tested ranks >1) | none: all tested ranks >1 |
| Rotating | 512 | 2.387 | 1.711 | 1.448 | 1.073 | 0.985 | 1280 | 1280–1536 |
| Rotating | 2048 | 2.402 | 1.839 | 1.507 | 1.104 | 0.981 | 1280 | 1280–1536 |

H2 summary: **9 of 12 rows** have largest winning tested rank **1280** (M=1, 128, 512, 2048 in both modes and M=8 repeated, where r=1536 is an exact 1.0000 tie; this is a gain-to-tie transition, not a strict reversal), and **3 of 12 rows** have largest winning tested rank **1536** (all five tested ranks >1): development M=1024 repeated, development M=1024 rotating, and primary held-out M=8 rotating. The three extra r=1536 wins are all inside the existing ±2% near-tie band (margins of only +0.27%, +0.98% and +1.11% above 1; measured 1.0027, 1.0098, 1.0111), and their block ranges are 1.08%, 0.14% and 0.07% respectively; the M=8 repeated r=1536 tie has block range 1.48% with block medians straddling 1. If all five tested ranks win, the data do not locate a crossing: any crossover lies beyond the tested grid (not interpolated and not bracketed above 1536). All rows have at least one winning tested rank (no none-win row occurs); on this grid the largest winning tested rank varies only between 1280 and the top tested rank 1536, and the r=1536 margins are small relative to observed block variability. Full machine-readable rows: [`tables/h2_speedups.csv`](tables/h2_speedups.csv), [`tables/h2_summary.csv`](tables/h2_summary.csv). Diagnostic `r=1600` results are separate above and not merged into this table.

## Five-block medians, spread flags and near-ties

All five block medians for every cell (primary, diagnostic and development) are in [`tables/block_spread_flags.csv`](tables/block_spread_flags.csv) and [`data/block_medians.csv`](data/block_medians.csv); [`tables/primary_outcomes.csv`](tables/primary_outcomes.csv) and [`tables/diagnostic_outcomes.csv`](tables/diagnostic_outcomes.csv) also carry them. A cell is flagged for **>5% spread** when its block range exceeds 5% of the cell median; **straddles 1** means strict `min_block < 1 < max_block`; **near tie** means the measured median is within ±2% of 1 or the five block medians straddle 1.

**Primary held-out block ranges (five block median range shown as min–max; full five values in CSV):**

| Mode | M | r | Measured speedup | Block median range | Range % | Straddles 1 | >5% spread | Near tie |
|---|---:|---:|---:|---|---:|---|---|---|
| Repeated | 8 | 512 | 2.378 | 2.364–2.406 | 1.76 | no | no | no |
| Repeated | 8 | 768 | 1.742 | 1.703–1.746 | 2.44 | no | no | no |
| Repeated | 8 | 1024 | 1.421 | 1.393–1.428 | 2.45 | no | no | no |
| Repeated | 8 | 1280 | 1.186 | 1.185–1.186 | 0.11 | no | no | no |
| Repeated | 8 | 1536 | 1.000 | 0.987–1.002 | 1.48 | **yes** | no | **yes** |
| Repeated | 512 | 512 | 2.385 | 2.375–2.396 | 0.91 | no | no | no |
| Repeated | 512 | 768 | 1.707 | 1.705–1.714 | 0.54 | no | no | no |
| Repeated | 512 | 1024 | 1.445 | 1.442–1.448 | 0.45 | no | no | no |
| Repeated | 512 | 1280 | 1.069 | 1.066–1.081 | 1.41 | no | no | no |
| Repeated | 512 | 1536 | 0.984 | 0.984–0.985 | 0.12 | no | no | **yes** |
| Repeated | 2048 | 512 | 2.416 | 2.407–2.427 | 0.85 | no | no | no |
| Repeated | 2048 | 768 | 1.844 | 1.843–1.847 | 0.20 | no | no | no |
| Repeated | 2048 | 1024 | 1.509 | 1.505–1.510 | 0.36 | no | no | no |
| Repeated | 2048 | 1280 | 1.107 | 1.107–1.108 | 0.11 | no | no | no |
| Repeated | 2048 | 1536 | 0.980 | 0.974–0.981 | 0.73 | no | no | **yes** |
| Rotating | 8 | 512 | 2.336 | 2.229–2.358 | **5.53** | no | **yes** | no |
| Rotating | 8 | 768 | 1.740 | 1.668–1.747 | 4.53 | no | no | no |
| Rotating | 8 | 1024 | 1.424 | 1.399–1.428 | 2.04 | no | no | no |
| Rotating | 8 | 1280 | 1.189 | 1.187–1.190 | 0.20 | no | no | no |
| Rotating | 8 | 1536 | 1.003 | 0.994–1.005 | 1.08 | **yes** | no | **yes** |
| Rotating | 512 | 512 | 2.387 | 2.382–2.393 | 0.46 | no | no | no |
| Rotating | 512 | 768 | 1.711 | 1.708–1.714 | 0.32 | no | no | no |
| Rotating | 512 | 1024 | 1.448 | 1.443–1.450 | 0.54 | no | no | no |
| Rotating | 512 | 1280 | 1.073 | 1.070–1.078 | 0.73 | no | no | no |
| Rotating | 512 | 1536 | 0.985 | 0.983–0.985 | 0.22 | no | no | **yes** |
| Rotating | 2048 | 512 | 2.402 | 2.398–2.412 | 0.57 | no | no | no |
| Rotating | 2048 | 768 | 1.839 | 1.837–1.841 | 0.21 | no | no | no |
| Rotating | 2048 | 1024 | 1.507 | 1.505–1.508 | 0.20 | no | no | no |
| Rotating | 2048 | 1280 | 1.104 | 1.100–1.105 | 0.45 | no | no | no |
| Rotating | 2048 | 1536 | 0.981 | 0.979–0.982 | 0.21 | no | no | **yes** |

**Diagnostic held-out block ranges:**

| Mode | M | r | Measured speedup | Block median range | Range % | Straddles 1 | >5% spread | Near tie |
|---|---:|---:|---:|---|---:|---|---|---|
| Repeated | 224 | 512 | 1.933 | 1.928–2.067 | **7.15** | no | **yes** | no |
| Repeated | 224 | 1600 | 0.919 | 0.918–0.922 | 0.41 | no | no | no |
| Repeated | 256 | 512 | 1.908 | 1.900–1.911 | 0.58 | no | no | no |
| Repeated | 256 | 1600 | 0.919 | 0.919–0.920 | 0.18 | no | no | no |
| Rotating | 224 | 512 | 1.935 | 1.921–1.990 | 3.60 | no | no | no |
| Rotating | 224 | 1600 | 0.917 | 0.916–0.918 | 0.23 | no | no | no |
| Rotating | 256 | 512 | 1.895 | 1.885–1.901 | 0.86 | no | no | no |
| Rotating | 256 | 1600 | 0.917 | 0.917–0.918 | 0.06 | no | no | no |

Within-run block variability summary (median / max range %): primary repeated 0.73 / 2.45 (0 flagged, 1 straddle); primary rotating 0.46 / 5.53 (1 flagged: M=8, r=512; 1 straddle: M=8, r=1536); diagnostic repeated 0.50 / 7.15 (1 flagged: M=224, r=512); diagnostic rotating 0.54 / 3.60 (0 flagged); development repeated 1.27 / 5.15 (2 flagged: M=1, r=512 and M=128, r=1536); development rotating 1.99 / 4.77 (0 flagged). Near ties in the primary grid are both modes at M=8, 512, 2048 with r=1536 (six cells); development also has both modes at M=1 and M=1024 with r=1536 (four cells). The two M=8, r=1536 primary cells are the only cells whose block medians strictly straddle 1; the repeated cell's overall median is exactly 1.0000. Near-ties mean the `>1` direction call is fragile and should not be overread; the five blocks are descriptive within-run variability, not independent replications.

## Focused profiling insight and its scope

A separate focused profiling pass on the same device examined **three contexts only**: M=128, r=512 in repeated and rotating modes, and M=128, r=1024 repeated as a same-workload control. It captured separate `torch.profiler` CPU+CUDA traces of 16 repetitions per path group after warm-up in addition to an unprofiled paired pass; trace durations are perturbed illustrations and were **not** used as performance evidence. Structural kernel events matched CUDA launches by correlation ID; there were no memory copies/memsets in the traced groups; no DRAM, cache, achieved-occupancy or Tensor Core hardware counters were collected.

The main structural insight is that the factored path is **not two GPU kernels per repetition** in these traces: the first product (`X A.T`, r=512) is implemented as a split-K CUTLASS GEMM followed by a separate `cublasLt` `splitKreduce_kernel`, so the complete factored path launches **three kernels per repetition** (first GEMM + split-K reduction + second GEMM), while dense launches one and isolated second one. For both r=512 modes and the r=1024 control, the complete factored path's kernel names, counts and grid/block metadata equal isolated-first + isolated-second; the first product uses a smaller `64×128` tile at r=512 versus `128×128` for dense, isolated second and the r=1024 first product. Kernel-level trace sums were above the zero-overhead nominal times in the traced contexts (dense about 88 µs vs 60.29 µs nominal and factored about 46.8 µs vs 22.28 µs nominal per repetition at M=128, r=512 repeated) and included non-zero inter-kernel gaps, but trace timings are perturbed illustrations, not performance evidence. The scope is limited to those three M=128 contexts on one A10; it supports an extra reduction kernel/launch structure as one reason the calibrated effective model needs overhead, not a full causal decomposition of sub-peak memory/cache/Tensor Core behaviour.

## Figure

![Calibrated predictions vs measured latency and speedup](figures/calibrated_predictions_vs_measured.svg)

Canonical SVG: [`figures/calibrated_predictions_vs_measured.svg`](figures/calibrated_predictions_vs_measured.svg). Top row: calibrated predicted vs measured factored latency (µs, log-log); bottom row: calibrated predicted vs measured median paired speedup (log-log) with parity and speedup=1 guides. Panels separate primary held-out (scored), diagnostic held-out (scored; includes r=1600) and development (not scored; excluded from fit/held-out metrics). Point color encodes rank (r=1600 only in diagnostic), marker size encodes M, and filled/open markers distinguish repeated/rotating weights. The figure is regenerated offline from compact derived data by the public script.

## Observed limitations

- One warm A10 in one process; five blocks × 20 pairs provide descriptive within-run variability only, not independent run-to-run or cross-device uncertainty. Block ranges up to 7.15% (diagnostic M=224, r=512) and dense rank drift across contexts remain visible; the calibration fit collapsed dense rank medians, with calibration rank spreads up to 11.8% at M=320.
- Effective calibrated rates are model parameters fitted to mixed calibration shapes, not physical peak/bandwidth measurements. One triple per mode cannot capture shape-dependent dense efficiency; primary dense latency has 15.6–21.1% MdAPE across M=8, 512, 2048 (underpredicted at M=8 and overpredicted at M=512 and M=2048) even while factored latency is much closer.
- Primary held-out is predominantly positive (prevalence 0.800 repeated, 0.867 rotating), so direction accuracy is easy to inflate; always-gain baseline and balanced accuracy are reported. Calibrated direction is not uniformly better than analytical predictors (rotating 0.800 vs always-gain 0.867). The diagnostic set has only four shapes per mode; its `r=1600` sign result rests on two workloads.
- Near-ties at r=1536 and block ranges straddling 1 make individual sign calls fragile. Direction uses `>1`, not a 1.05 end-to-end target; no claim is made about model-level or end-to-end target attainment.
- All metrics are for a synthetic projection operator with independent synthetic weights in BF16; no quality, perplexity or Pythia weights/data were evaluated. Traces provide structural kernel evidence only and lack hardware counters.

## Files and offline regeneration

All public outputs live under `results/projection_results/`; original `results/analytical/` is untouched. No local absolute paths, account/user details, private report references, run IDs or credentials are included in these public inputs or outputs.

- `data/`: compact anonymized derived inputs sufficient to regenerate public summaries and the figure offline:
  - `cells.csv`: 68 primary/diagnostic/development cells with measured dense/factored/speedup/saving summaries and saved predicted values for all three predictors;
  - `block_medians.csv`: 340 block-level rows (dense/factored medians and median paired speedup per block);
  - `calibration_contexts.csv`: 80 calibration context speedup medians and five block medians;
  - `fitted_parameters.csv`: two per-mode effective parameter triples and fit diagnostics;
  - `study.json`: anonymized device/software/workload/split/timing definitions.
- `tables/`: generated machine-readable summaries: `primary_outcomes.csv`, `diagnostic_outcomes.csv`, `development_outcomes.csv`, `performance_scores.csv`, `h2_speedups.csv`, `h2_summary.csv`, `classification_errors.csv`, `block_spread_flags.csv`, `paired_savings_summary.csv`, `calibration_stability.csv`, `calibration_flagged_contexts.csv`.
- `figures/calibrated_predictions_vs_measured.svg`: canonical public figure. A 250 DPI PNG copy is written under ignored `artifacts/figures/` by default.

Regenerate all tables and the figure **offline from the compact derived data** (does not read private working material or the original raw run directory):

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/projection_results.py build
# optional custom paths:
# OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/projection_results.py \
#   build --data-dir results/projection_results/data \
#   --results-dir results/projection_results --png-dir artifacts/figures
```

Regenerate the compact derived data from a saved raw run directory (expected raw layout: `<RAW_RUN_DIR>/predictions.json`, `<RAW_RUN_DIR>/fitted_parameters.json`, `<RAW_RUN_DIR>/study_metadata.json`, and `<RAW_RUN_DIR>/<phase>/raw_observations.csv` for `calibration`, `primary_heldout`, `diagnostic_heldout`, `development`; raw runs remain under ignored `artifacts/`):

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/projection_results.py \
  derive --raw-run <RAW_RUN_DIR> --data-dir results/projection_results/data
```

Recompute per-cell outcomes and scores from saved paired observations, cross-check against saved summaries/scores and check the original-vs-corrected score difference without overwriting original files:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python experiments/projection_results.py \
  verify --raw-run <RAW_RUN_DIR>
```

Local tests: `uv run pytest`. The public analysis code is [`src/efficient_deep_learning/projection_results.py`](../../src/efficient_deep_learning/projection_results.py) with the runnable CLI [`experiments/projection_results.py`](../../experiments/projection_results.py).
