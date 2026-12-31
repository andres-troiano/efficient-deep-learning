# Analytical performance model for dense and low-rank projections

This document describes the analytical model used to ask a narrow question before running GPU measurements: **when could replacing one dense matrix multiplication with two smaller, dependent matrix multiplications improve inference latency?**

Everything here is analytical. The numbers are predictions from nominal hardware specifications and a logical operation-and-traffic count; they are not measured GPU latencies and say nothing about model quality. The model is implemented in [`src/efficient_deep_learning/projections.py`](../src/efficient_deep_learning/projections.py) and [`src/efficient_deep_learning/roofline.py`](../src/efficient_deep_learning/roofline.py), and the runnable study is [`experiments/analytical_performance_model.py`](../experiments/analytical_performance_model.py).

## Motivating projection

The motivating workload is the first MLP expansion projection of a Pythia-1B transformer block. Its configuration expands $K = 2048$ input features to $N = 8192$ features, a factor of four, in each of 16 blocks ([Pythia-1B model card](https://huggingface.co/EleutherAI/pythia-1b)). The same model is used throughout the repository's first study; no weights or datasets are downloaded or evaluated here.

We analyze one projection in isolation. Let $M$ be the number of rows processed in a call:

- in **prefill**, $M$ is the number of prompt tokens in an unpadded batch (batch size times prompt length);
- in single-token cached **decode**, $M$ is the number of active sequences.

Bias, residual connections and pointwise activations are excluded from all counts. In the full model, attention, the rest of the MLP and all other operations stay unchanged, so any projection-level effect is diluted at model level.

## Dense and factored matrix shapes

A dense projection maps $X \in \mathbb{R}^{M \times K}$ to $Y \in \mathbb{R}^{M \times N}$ through $W \in \mathbb{R}^{K \times N}$:

$$
Y = XW.
$$

A rank-$r$ factored projection replaces $W$ with two factors $A \in \mathbb{R}^{K \times r}$ and $B \in \mathbb{R}^{r \times N}$:

$$
Z = XA \quad (M \times r), \qquad \hat{Y} = ZB \quad (M \times N).
$$

The two matrix products are dependent: the first must produce $Z$ before the second can consume it. Dense baselines are represented with `rank=None`; dense is not a rank-zero factorization.

## Parameters, FLOPs and logical traffic

Let $b$ be bytes per element ($b = 2$ for BF16, $b = 4$ for FP32, $b = 1$ for INT8). One multiply-add counts as two FLOPs. Logical traffic counts one read of each input and weight element and one write of each output element for every matrix product, multiplied by $b$.

| Quantity | Dense $XW$ | Factored $(XA)B$ |
|---|---:|---:|
| Weight elements | $KN$ | $r(K + N)$ |
| Weight bytes | $bKN$ | $br(K + N)$ |
| FLOPs | $2MKN$ | $2Mr(K + N)$ |
| Logical bytes | $b(MK + KN + MN)$ | $b\bigl(MK + r(K+N) + MN + 2Mr\bigr)$ |

For the factored path, the total is the sum of two individual products:

| Product | Shape | FLOPs | Logical elements | Logical bytes |
|---|---|---|---:|---:|
| First, $XA$ | $(M \times K)(K \times r)$ | $2MKr$ | $MK + Kr + Mr$ | $b(MK + Kr + Mr)$ |
| Second, $ZB$ | $(M \times r)(r \times N)$ | $2MrN$ | $Mr + rN + MN$ | $b(Mr + rN + MN)$ |

Summing the two rows gives $2Mr(K+N)$ FLOPs and $b(MK + r(K+N) + MN + 2Mr)$ logical bytes. The $2Mr$ term is the intermediate tensor $Z$: written once by the first product and read once by the second. The implementation stores integer counts where possible and keeps signed reductions: a negative reduction means the factored form is larger than dense.

## Logical traffic model and its assumptions

Logical traffic is a deliberately simple bookkeeping model. It assumes that, for each matrix product, every operand element is read once and every output element is written once. It does **not** model:

- cache reuse across tiles, rows or repeated calls;
- fusion of the two products or of adjacent bias, activation or normalization kernels;
- write-allocate behaviour, memory-transaction granularity, ECC or compression;
- repeated reads caused by tiling, split-K reductions or small batches;
- bias, activation, KV-cache or allocator traffic.

Consequently, logical traffic is not physical device-memory traffic. The Roofline predictions use logical traffic as the modeled byte count; actual GPU performance depends on the memory hierarchy and kernel implementation, as discussed under [Limitations](#limitations).

## Arithmetic intensity and data reuse

Arithmetic intensity is FLOPs per logical byte:

$$
\mathrm{AI} = \frac{\text{FLOPs}}{\text{logical bytes}}.
$$

For the dense product,

$$
\mathrm{AI}_{\text{dense}} = \frac{2MKN}{b(MK + KN + MN)} = \frac{2KN}{b\left(K + N + KN/M\right)}.
$$

As $M$ grows, each weight element is reused across more rows, so intensity rises from roughly $2M/b$ at tiny $M$ toward $2KN / \bigl(b(K+N)\bigr)$ as $M \to \infty$. Each factored product has its own intensity, obtained by substituting its own dimensions: $2Kr / \bigl(b(K+r)\bigr)$ for the first and $2rN / \bigl(b(r+N)\bigr)$ for the second at large $M$.

At $M = 1$ and $b = 2$, all three products have intensity just below $1$ FLOP/byte: the large weight matrix is streamed once and reused once. At $M = 1024$, the dense product reaches $630.15$ FLOPs/byte, while the first and second factored products reach $472.62$ and $571.53$ FLOPs/byte. A single aggregate intensity for the factored projection ($548.57$ FLOPs/byte here) is descriptive only: the two products execute sequentially and are timed separately.

## Break-even conditions

### Weight and FLOP thresholds

Weight elements and FLOPs both fall when

$$
r(K+N) < KN \quad \Longleftrightarrow \quad r < r^\ast_{W}=\frac{KN}{K+N}.
$$

For $K = 2048$, $N = 8192$, this threshold is $r^\ast_W = 1638.4$. It does not depend on $M$, dtype or hardware. Because the same expression governs FLOPs, the weight and arithmetic thresholds coincide.

### Logical traffic threshold

Factored logical traffic is lower than dense when

$$
MK + r(K+N) + MN + 2Mr < MK + KN + MN
\quad \Longleftrightarrow \quad
r < r^\ast_{\mathrm{traffic}}(M) = \frac{KN}{K+N+2M}.
$$

Both $MK$ and $MN$ cancel, as does $b$. At $M = 1024$, the threshold is $r^\ast_{\mathrm{traffic}} = 1365.33$; at $M = 2048$ it falls to $1170.29$. The workload makes the traffic condition strictly tighter than the weight/FLOP condition: for $r^\ast_{\mathrm{traffic}}(M) < r < r^\ast_W$, FLOPs and weights fall while logical traffic rises.

### Workload crossover at fixed rank

Solving the traffic equality for $M$ at fixed $r$ gives

$$
M^\ast = \frac{KN - r(K+N)}{2r}.
$$

A positive crossover exists when $r < KN/(K+N)$. For $r = 1536$, $M^\ast = 341.33$ rows: factored logical traffic is lower than dense below this workload and higher above it. If $r$ equals or exceeds $KN/(K+N)$, no positive crossover exists (at equality, $M^\ast = 0$).

### Continuous thresholds and strict improvements

Thresholds are continuous real numbers, whereas ranks are integers with $1 \le r \le \min(K,N)$. At equality the corresponding reduction is zero, so a **strict** improvement requires $r$ to be strictly below the threshold. For example:

- for weights and FLOPs, the largest strict integer rank below $1638.4$ is $1638$;
- for logical traffic at $M = 1024$, the largest strict integer rank below $1365.33$ is $1365$: rank $1365$ has slightly less traffic than dense, while rank $1366$ has more.

## Roofline model and ridge point

Each matrix product is timed independently with the Roofline model:

$$
T = \tau + \max\left(\frac{F}{P},\ \frac{Q}{BW}\right),
$$

where $F$ is FLOPs, $Q$ is logical bytes, $P$ is peak arithmetic throughput, $BW$ is memory bandwidth and $\tau \ge 0$ is a fixed per-product overhead. The ridge point is

$$
\mathrm{AI}_{\text{ridge}} = \frac{P}{BW}.
$$

Below the ridge, a product is limited by modeled memory traffic; above it, by compute. The nominal attainable throughput is

$$
T_{\text{attain}}(F,Q) = \min\left(P,\ \mathrm{AI}\cdot BW\right),
$$

with $\mathrm{AI} = F/Q$. Ties at $\mathrm{AI} = \mathrm{AI}_{\text{ridge}}$ are classified as compute-bound, matching the roof at and above the ridge point.

The nominal NVIDIA A10 BF16 dense configuration uses the specification values from the [NVIDIA A10 product page](https://www.nvidia.com/en-us/data-center/products/a10-gpu/):

| Parameter | Value |
|---|---:|
| Peak compute $P$ | $125 \times 10^{12}$ FLOPs/s (dense BF16 Tensor Core peak, not sparse) |
| Memory bandwidth $BW$ | $600 \times 10^{9}$ bytes/s |
| Bytes per element $b$ | 2 (BF16) |
| Ridge point $P/BW$ | $208.333\ldots$ FLOPs/byte |

These are nominal specifications, not sustained empirical rates. The sparse Tensor Core peak is intentionally not used.

### Workload crossover between memory- and compute-bound behavior

For a single product $(M \times K)(K \times N)$ with $b$ bytes per element,

$$
\mathrm{AI}(M) = \frac{2MKN}{b\bigl(M(K+N) + KN\bigr)}.
$$

Setting $\mathrm{AI}(M) = P/BW$ and solving for $M$ gives

$$
M^\ast_{\text{regime}} =
\frac{b\,(P/BW)\,KN}{2KN - b\,(P/BW)\,(K+N)}
= \frac{b\,P\,KN}{2KN\cdot BW - b\,P\,(K+N)}.
$$

A finite positive crossover exists only when the denominator is positive. If it is zero or negative, the arithmetic intensity approaches or stays below the ridge point for every finite $M$, so the product is nominally memory-bound for all workloads. On the nominal A10 BF16 configuration:

- dense $K = 2048, N = 8192$ crosses at $M^\ast \approx 238.68$ rows;
- for $r = 1536$, the first product ($2048 \times 1536$) crosses at $M^\ast \approx 273.17$ rows and the second ($1536 \times 8192$) at $M^\ast \approx 248.33$ rows;
- keeping $P$ and $BW$ fixed, $b = 4$ (a hypothetical FP32-sized element) moves the dense crossover to $558.77$ rows, and $b = 1$ to $111.24$ rows. These illustrate the general bytes-per-element dependence rather than a measured A10 FP32 configuration.

## Why dependent products must be modeled separately

The factored latency is the sum of two sequential product estimates, each with its own maximum:

$$
T_{\text{factored}} =
\left[\tau + \max\left(\frac{F_1}{P}, \frac{Q_1}{BW}\right)\right]
+
\left[\tau + \max\left(\frac{F_2}{P}, \frac{Q_2}{BW}\right)\right].
$$

Applying one Roofline maximum to aggregated counts,

$$
\max\left(\frac{F_1+F_2}{P},\ \frac{Q_1+Q_2}{BW}\right),
$$

would treat the two dependent products as if their memory and compute demands overlapped. That understates latency whenever the two products are in different regimes.

A mixed-regime example makes the difference concrete: take $M = 256$, $r = 1536$. The dense product is compute-bound ($68.72$ µs compute versus $64.66$ µs memory). The first factored product is memory-bound ($12.88$ µs compute versus $13.54$ µs memory), while the second is compute-bound ($51.54$ µs compute versus $50.24$ µs memory). Summing the individual estimates gives $13.54 + 51.54 = 65.08$ µs, whereas the aggregate-count Roofline gives $64.42$ µs: a $0.66$ µs understatement of about 1%.

## Fixed overhead

A configurable nonnegative fixed overhead $\tau$ is charged **per matrix product** in both paths: the dense path pays it once and the factored path pays it twice. This represents launch, dispatch and other roughly workload-independent costs; it is not a fitted or measured parameter here.

Three speedup predictors are defined, all as dense time divided by factored time:

1. **FLOP-only:** $F_{\text{dense}} / F_{\text{factored}}$, ignoring memory traffic and overhead. It is exact only when all relevant products are compute-bound and overhead is negligible.
2. **Nominal Roofline:** the per-product Roofline times with $\tau = 0$.
3. **Roofline with fixed overhead:** the same per-product model with a chosen $\tau \ge 0$ applied to every product in both paths.

The **overhead margin** is the dense zero-overhead Roofline time minus the factored zero-overhead Roofline time:

$$
\Delta T_{\tau} = T_{\text{dense}}(0) - T_{\text{factored}}(0).
$$

Because the factored path pays one extra per-product overhead, the speedup exceeds one exactly while $\tau < \Delta T_{\tau}$. At equality the predicted speedup is one. If the margin is negative, the factored path is already slower at zero overhead; the margin is kept signed.

The experiment includes a sensitivity analysis for hypothetical per-product overheads of 0, 2, 4 and 10 µs. **These values are illustrative assumptions, not measurements on an A10.** At $M = 1$, $r = 1536$, the nominal zero-overhead advantage is only $1.0664\times$ with a margin of $3.485$ µs, so a hypothetical 4 µs per-product overhead reverses it to $0.9915\times$. At $M = 1024$, $r = 1536$, the margin is $17.180$ µs and the same 4 µs overhead leaves a predicted speedup of $1.0496\times$. The overhead margin for every primary grid point is recorded in [`primary_predictions.csv`](../results/analytical/primary_predictions.csv).

## Worked example: $M = 1024$, $r = 1536$ (BF16)

Inputs: $K = 2048$, $N = 8192$, $M = 1024$, $r = 1536$, $b = 2$, nominal A10 BF16 dense hardware.

### Weights, FLOPs and traffic

| Quantity | Dense | Factored | Change |
|---|---:|---:|---:|
| Weight elements | 16,777,216 | 15,728,640 | $-1,048,576$ |
| Weight storage | 32 MiB | 30 MiB | $-2$ MiB ($-6.25\%$) |
| FLOPs | 34,359,738,368 | 32,212,254,720 | $-2,147,483,648$ ($-6.25\%$) |
| Logical traffic | 52 MiB | 56 MiB | $+4$ MiB ($+7.69\%$; reduction $-7.69\%$) |

The intermediate tensor $Z$ is written and read again, adding $2 \cdot 1024 \cdot 1536 \cdot 2 = 6$ MiB of logical traffic. Because $r = 1536$ lies between $r^\ast_{\mathrm{traffic}}(1024) = 1365.33$ and $r^\ast_W = 1638.4$, this configuration saves weights and FLOPs but increases logical traffic.

### Roofline timing

| Product | Shape | FLOPs | Logical bytes | AI (FLOPs/byte) | Compute time | Memory time | Roofline time | Limiting resource |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Dense $XW$ | $1024 \times 2048 \times 8192$ | 34,359,738,368 | 54,525,952 | 630.15 | 274.878 µs | 90.877 µs | 274.878 µs | compute |
| First $XA$ | $1024 \times 2048 \times 1536$ | 6,442,450,944 | 13,631,488 | 472.62 | 51.540 µs | 22.719 µs | 51.540 µs | compute |
| Second $ZB$ | $1024 \times 1536 \times 8192$ | 25,769,803,776 | 45,088,768 | 571.53 | 206.158 µs | 75.148 µs | 206.158 µs | compute |
| Factored total | two products | 32,212,254,720 | 58,720,256 | 548.57 (descriptive) | 257.698 µs (sum) | 97.867 µs (sum) | **257.698 µs** | compute, compute |

All three products are above the ridge point of $208.33$ FLOPs/byte, so all are nominally compute-bound:

- dense time: $34{,}359{,}738{,}368 / 125 \times 10^{12} = 274.878$ µs;
- factored time: $51.540 + 206.158 = 257.698$ µs;
- FLOP-only and nominal zero-overhead Roofline speedup: $274.878 / 257.698 = 34{,}359{,}738{,}368 / 32{,}212{,}254{,}720 = 1.06667\times$;
- overhead margin: $274.878 - 257.698 = 17.180$ µs;
- logical traffic is 7.69% higher, yet the nominal time is 6.25% lower because compute, not modeled traffic, is binding.

At $M = 128$, by contrast, all three products are memory-bound, and the nominal Roofline prediction for $r = 1536$ falls to $1.0376\times$ even though the FLOP-only prediction remains $1.0667\times$. At $M \ge 512$ all three primary products are compute-bound for every tested rank, and the nominal Roofline speedup reaches the FLOP-only values. This workload dependence is the main reason a single FLOP-based estimate is insufficient.

### Summary of nominal zero-overhead speedups on the primary grid

Dense time over factored time, nominal A10 BF16 Roofline with zero fixed overhead:

| $M$ | $r=512$ | $r=768$ | $r=1024$ | $r=1280$ | $r=1536$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.1951 | 2.1314 | 1.5991 | 1.2795 | 1.0664 |
| 8 | 3.1613 | 2.1184 | 1.5929 | 1.2763 | 1.0647 |
| 128 | 2.7059 | 1.9301 | 1.5000 | 1.2267 | 1.0376 |
| 512 | 3.2000 | 2.1333 | 1.6000 | 1.2800 | 1.0667 |
| 1024 | 3.2000 | 2.1333 | 1.6000 | 1.2800 | 1.0667 |
| 2048 | 3.2000 | 2.1333 | 1.6000 | 1.2800 | 1.0667 |
| FLOP-only (any $M$) | 3.2000 | 2.1333 | 1.6000 | 1.2800 | 1.0667 |

The full-precision values, per-product breakdowns and illustrative overhead variants are in [`results/analytical/`](../results/analytical/). These are analytical predictions, not observed GPU performance.

## Figures

### A. Arithmetic intensity versus workload

![Arithmetic intensity versus workload](../results/analytical/figures/arithmetic_intensity_vs_workload.svg)

Dense and selected factored products ($r = 1536$ solid, $r = 1024$ dashed) approach the ridge point from below as $M$ grows. The shaded bands mark the nominal memory-bound region below $208.33$ FLOPs/byte and the compute-bound region above it. The continuous ridge crossings are at $M \approx 239$ for dense, $M \approx 273$ (first) and $248$ (second) for $r = 1536$, and $M \approx 300$ (first) and $270$ (second) for $r = 1024$. At $M = 1$ all products sit at roughly 1 FLOP/byte; at large $M$ dense climbs highest, but all products are far above the ridge.

### B. Classical Roofline diagram

![Classical Roofline diagram](../results/analytical/figures/roofline_diagram.svg)

The nominal roof is the minimum of the bandwidth ceiling $\mathrm{AI} \cdot BW$ and the dense BF16 compute ceiling of 125 TFLOP/s, meeting at the ridge point. Overlaid operations are analytical predictions placed on that roof, not measurements. Decode ($M = 1$): the dense, first and second products all coincide near 1 FLOP/byte and about 0.6 TFLOP/s, far below the roof. Prefill ($M = 1024$): the dense product and both products of the $r = 1536$ factorization lie on the compute ceiling at different arithmetic intensities. The figure illustrates why the same projection can be traffic-limited in decode and compute-limited in prefill.

### C. Break-even rank versus workload

![Break-even rank versus workload](../results/analytical/figures/break_even_rank_vs_workload.svg)

The weight/FLOP threshold is constant at $1638.4$, while the logical-traffic threshold falls with $M$. The shaded region between them marks ranks where FLOPs and weights fall but logical traffic rises. All five proposed experimental ranks ($512, 768, 1024, 1280, 1536$) are below the weight/FLOP threshold. The logical-traffic threshold crosses $r = 1536$ at $M^\ast = 341.3$ rows: below that workload the factoring also lowers logical traffic; above it, traffic rises. Points on the blue curve mark the primary workloads.

### D. Predicted projection speedup

![Predicted projection speedup](../results/analytical/figures/predicted_speedup.svg)

Panel (a) compares FLOP-only speedups (dashed horizontal lines) with nominal zero-overhead Roofline speedups (solid curves) for $r = 512, 1024, 1536$. At small workloads all three products are memory-bound, so the Roofline speedup is slightly below the FLOP-only value. At intermediate workloads the dense product crosses the ridge first (at $M \approx 239$), while the factored products cross later (at $M \approx 248$–$273$ for $r = 1536$ and $367$–$424$ for $r = 512$). While at least one factored product remains memory-bound, the Roofline speedup dips further below the FLOP-only value. Once all products are compute-bound (on the primary grid, $M \ge 512$), the Roofline curve rejoins the FLOP-only value. Panel (b) shows the effect of hypothetical per-product fixed overheads (0, 2, 4 and 10 µs, marked with dots) for four representative configurations; these overheads are illustrative assumptions and not A10 measurements. At $M = 1$, $r = 1536$, the nominal advantage is already reversed at 4 µs per product.

## Limitations

The model is intentionally simple and should be read as a first-order analytical bound, not a latency predictor validated on hardware.

- **Logical versus physical traffic.** The model counts each tensor element once per product. Real kernels re-read data across tiles and thread blocks, may reuse weights or activations in L2 cache, and issue memory transactions at cache-line granularity. Measured DRAM traffic differs from logical traffic and can be higher or lower.
- **Cache reuse and persistence.** Repeated weight reads across calls may hit cache; conversely, large weight matrices may exceed cache capacity, especially at decode batch sizes.
- **Kernel implementation and launch overhead.** Two GEMMs may use different cuBLAS heuristics, tile sizes, split-K strategies or fused epilogues than one large GEMM. At small $M$, skinny GEMMs and GEMV-like shapes underutilize Tensor Cores, incur low occupancy and are sensitive to fixed launch and dispatch costs. The illustrative overheads are not measurements.
- **Memory hierarchy, occupancy and quantization effects.** Shared memory, registers, L2, SM count, wave and tile quantization, pointer arithmetic and instruction overhead are not represented. Arithmetic intensity above the ridge is necessary but not sufficient for peak throughput.
- **Nominal hardware rates.** $125$ TFLOP/s dense BF16 and $600$ GB/s are specification ceilings. Sustained rates vary with clocks, power, thermal state, driver, CUDA and library versions.
- **Model-level dilution.** Only one projection is analyzed. Attention, other linear layers, activations, normalization, cache management and sampling are unchanged, and a local projection speedup need not survive at full-model scale.
- **No quality analysis.** This model does not address how much predictive quality a rank-$r$ approximation costs, nor how factor construction affects it. That requires separate numerical and held-out evaluations.
- **Excluded operations.** Bias addition, activations, residual connections and the intermediate tensor's allocation lifetime are not modeled; bias placement and nonlinearities are outside the counts and timings.

## Reproduce

```bash
uv sync
uv run python experiments/analytical_performance_model.py
uv run pytest
```

The experiment is deterministic, uses no private inputs and writes the curated outputs under `results/analytical/`:

- `primary_predictions.csv` — 36 primary configurations (one dense baseline and five factored ranks for each of six workloads);
- `product_breakdown.csv` — individual product counts, intensities, limiting resources and times;
- `overhead_sensitivity.csv` — the 30 factored primary configurations at illustrative per-product overheads of 0, 2, 4 and 10 µs;
- `figures/*.svg` — the four figures shown above.

## References

1. S. Williams, A. Waterman and D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," *Communications of the ACM* 52(4), 65–76, 2009. DOI: [10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785).
2. NVIDIA, "A10 Tensor Core GPU" product page and tensor-core GPU datasheet, [nvidia.com/en-us/data-center/products/a10-gpu](https://www.nvidia.com/en-us/data-center/products/a10-gpu/). Specification values used here: 24 GB GDDR6, 600 GB/s memory bandwidth and 125 TFLOP/s dense BF16 Tensor Core peak (250 TFLOP/s with sparsity).
3. NVIDIA, "Matrix Multiplication Background User's Guide," NVIDIA Deep Learning Performance documentation, [docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html).
4. EleutherAI, "Pythia-1B" model card and configuration, [huggingface.co/EleutherAI/pythia-1b](https://huggingface.co/EleutherAI/pythia-1b).
