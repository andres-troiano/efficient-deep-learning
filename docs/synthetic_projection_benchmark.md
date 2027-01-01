# Synthetic projection benchmark

This document describes the optional PyTorch benchmark for synthetic transformer projections and its prepared, bounded Modal pilot for an NVIDIA A10 run. It is a measurement instrument, not a report of GPU results. Local validation consists of planning/dry-run checks, numerical reconstruction checks, a tiny labelled CPU smoke test and the test suite. A first authorized single A10 pilot invocation has since been executed with this entry point; raw observations, metadata and summaries are stored under ignored `artifacts/modal_pilot_runs/` and are not curated public results.

The benchmark reuses the shapes, configuration identifiers, analytical functions and curated predictions from the [analytical performance model](analytical_performance_model.md). Dense and factored timings are linked back to `results/analytical/primary_predictions.csv` or `diagnostic_predictions.csv`; the benchmark does not implement a second Roofline model.

## Configurations and pilot boundary

| Set | Workloads $M$ | Ranks $r$ | Purpose |
|---|---|---|---|
| Primary (analytical study) | 1, 8, 128, 512, 1024, 2048 | 512, 768, 1024, 1280, 1536 | 30 comparisons, 36 unique projection configurations |
| Diagnostic (separate) | 224, 256 | 512, 1600 | 4 comparisons, 6 unique projection configurations near the dense ridge crossing |
| Bounded A10 pilot | 1, 128, 1024 | 512, 1024, 1536 | 9 paired comparisons, 12 unique projection configurations |

The motivating projection is the Pythia-1B MLP expansion projection ($K = 2048$, $N = 8192$) in BF16 ($2$ bytes per element). The pilot is a subset of the primary grid. Diagnostic configurations are supported by the planning API for separate future analysis but are excluded from the pilot and calibration; the dry-run payload records this explicitly (`diagnostics_in_pilot: false`, `calibration_data: false`). The primary and diagnostic analytical results and figures are unchanged.

The 9 pilot comparisons correspond to 12 unique projection configurations because each workload has one dense baseline shared across the three ranks (3 dense configurations) and nine distinct factored projections (3 workloads × 3 ranks). Dense is nevertheless remeasured inside every paired comparison, so there are 18 comparison/mode contexts (9 comparisons × 2 reuse modes).

## Tensor layout, scaling and seeds

All tensors use standard PyTorch row-major linear layout, eager `torch.inference_mode()`, no bias and no activation:

| Tensor | Shape | Synthetic distribution |
|---|---|---|
| Input `X` | `(M, K)` | $\mathcal{N}(0, 1)$ |
| Dense weight `W` | `(N, K)` | $\mathcal{N}(0, 1/\sqrt{K})$ |
| First factor `A` | `(r, K)` | $\mathcal{N}(0, 1/\sqrt{K})$ |
| Second factor `B` | `(N, r)` | $\mathcal{N}(0, 1/\sqrt{r})$ |

Operations are `X @ W.T` for dense, and `Z = X @ A.T` followed by `Z @ B.T` for the complete factored path. Transposed weight operands are precomputed views (`W.T`, `A.T`, `B.T`); no transpose or allocation happens inside timed groups.

The dense, first and second weights for timing are independent seeded tensors (they are not required to approximate each other for a timing benchmark). Each tensor is generated with a `torch.Generator` on the target device using a stable SHA-256-derived seed from `(seed, comparison_id, tensor_label, slot)`. The same seed and comparison ID produce the same `X` and slot-0 weights in repeated and rotating modes, so mode comparisons share inputs and weights; different slots in the rotating pool use distinct seeds. Generation runs in float32 (or float64 for validation) and is cast to the requested dtype before timing. The optional `shared_dense_input_seeds=True` mode (used by the calibration study) seeds `X` and dense pool weights by workload shape `(M, K, N)` instead, so the same `M` reuses the same inputs and slot-0 dense weights across rank comparisons and reuse modes; factor seeds remain comparison-ID based. Path subsets (`dense`+`factored` together, optionally isolated `first`/`second`) and reproducible context/block shuffling are also available for phase-specific calibration and evaluation runs.

### Untimed numerical reconstruction check

Before warm-up and timing, `run_benchmark` executes a small float64 sanity check on the target device (CPU locally; CUDA in a future GPU run). With `M=3, K=5, N=7, r=3`:

- `W = B @ A` is reconstructed explicitly in `[N, K]` layout;
- dense is checked as `X @ W.T`;
- isolated first product `X @ A.T` is checked against a direct reference;
- isolated second product uses the prepared first-product input and is checked against `(X @ A.T) @ B.T`;
- the complete two-product path is checked against the same reference and against the dense result with reconstructed `W`.

The maximum absolute error, tolerance ($10^{-9}$) and individual errors are recorded under `sanity_check` in run metadata. The run fails before timing if the check fails. The CPU test suite additionally validates the actual prepared operators on a small float64 example with an explicitly reconstructed `W = B @ A` copied into the dense pool.

On a CUDA target, `run_benchmark` also runs an untimed BF16 operator check before warm-up or timing (`bf16_sanity_check`) using the actual prepared operators, transposed views and preallocated buffers on a small fixed shape `M=8, K=32, N=64, r=16`. It verifies finite, correctly shaped outputs and compares them with independent CPU float64 references computed from the same BF16-rounded operands:

- dense and isolated first/second products against float64 references on the rounded operands;
- the complete factored path against a float64 reference that explicitly rounds the first-product intermediate to BF16 before the second product, accounting for intermediate BF16 rounding; the unrounded-chain error is also reported;
- dense and factored outputs use independent synthetic weights and are not required to be equal or to follow BF16 associativity.

Pass tolerance is a relative Frobenius error of at most 2% on the checked rounded-operand references; all errors, shapes, finiteness flags and tolerances are recorded under `bf16_sanity_check`. Failure returns diagnostics and skips timing. A CUDA BF16 request without native BF16 support (`torch.cuda.is_bf16_supported()`) fails clearly with no fallback. The prepared Modal pilot additionally requires an `A10`-named device with capability `8.6` and native BF16 support; unexpected devices or precisions fail with diagnostics and no fallback.

### Device and environment diagnostics

Run metadata records the actual GPU model, compute capability, total memory, multiprocessor count, native BF16 support, PyTorch/CUDA/cuDNN versions, precision settings (float32 matmul precision and TF32 flags), and the CUDA driver version from `nvidia-smi` when that tool is available. CPU runs record the same fields as `None`/CPU values. Peak allocated and reserved CUDA allocator memory, plus device free/total memory, are recorded under `cuda_memory` after the benchmark contexts complete.

## Four paths and paired measurement

For each workload/rank comparison and reuse mode, four paths are prepared and timed:

1. `dense` — one matrix multiplication, `X @ W.T`;
2. `factored` — the complete factorization, two dependent matrix multiplications timed together with no synchronization between them;
3. `first` — isolated `X @ A.T`;
4. `second` — isolated `Z_iso @ B.T`, where `Z_iso` is prepared before timing from `X` and slot-0 `A`.

Within each comparison, dense and complete factored paths are scheduled as a randomized pair (the order within each pair is drawn from a deterministic seeded RNG and recorded). Isolated first and second products are separate, unpaired observations. All paths use the same device, current default stream, input `X`, and preallocation policy; the input, pools, transposed views, output buffers, complete-path intermediate and isolated buffers are allocated before warm-up. No cache clearing occurs between observations.

### Timing method and grouping

Defaults for the future pilot are:

- `warmup_executions`: 20 operator executions per path and comparison/mode context (excluded from timed counts);
- `blocks`: 5 randomized paired blocks;
- `groups_per_block`: 20 pairs per block (so 100 timed observation groups per path per comparison/mode across the 5 blocks);
- `repetitions`: 10 operator repetitions per group, configurable.

Each timed group runs its repetitions back-to-back. One observation is the group's elapsed time divided by its repetition count. Repetitions are not independent samples and are not used as the sample count in summaries; `observations` is the number of timed groups.

On CUDA, each group is bracketed by CUDA events. The group's repetitions run without synchronization, and CUDA synchronization occurs only at block boundaries to read event elapsed times. Setup, transfers, random generation, allocation, warm-up, validation, event creation and serialization are outside timed event intervals. The complete factored dispatch issues both `torch.mm` calls on the same stream with no synchronization between them.

An optional synchronized wall-time pass (`--wall-timing`) runs only on CUDA after the event-timed pass and writes separate rows with `timing_method = cuda_synchronized_wall`; it is summarized separately and excluded from the default timed counts.

CPU smoke runs use `time.perf_counter()` for groups and label every row and summary with `timing_method = cpu_perf_counter_smoke` and `evidence_scope = cpu_smoke_only_not_gpu_evidence`. They validate plumbing, scheduling and the reporting pipeline only; they are not GPU evidence. Requesting a CUDA device when `torch.cuda.is_available()` is false fails with a clear error (`CudaUnavailableError`, CLI exit code 2) before creating a run directory or allocating benchmark tensors.

## Weight reuse and rotation

Both modes use the same dispatch closures and the same precomputed operand groups; only the selected slot differs.

- `repeated_weights`: one fixed weight set per path (slot 0 every repetition).
- `rotating_weights`: a configurable preallocated pool, initially 8 sets. The cursor advances by one slot on **every operator repetition**, including across group boundaries and for isolated first and second paths. Each isolated case starts from a fresh cursor at zero.

With `pool_size=8`, `repetitions=10` and a fresh cursor, two successive groups use slots:

- group 0: `[0, 1, 2, 3, 4, 5, 6, 7, 0, 1]`
- group 1: `[2, 3, 4, 5, 6, 7, 0, 1, 2, 3]`

For the complete factored path, `A` and `B` come from the same slot, both in the operand set and in the actual dispatch. Operand sequences are precomputed outside timing as references to the prepared transposed views (no tensor copies). The timed loop is identical in both modes, with no cursor arithmetic or extra Python work in rotating mode. Tests record the actual dispatch sequence with pool 8, check the two groups above for every path, verify matching `A`/`B` slots and a constant slot 0 in repeated mode, and check that the complete-path output matches the explicitly reconstructed last-slot weight.

Repeated versus rotating modes probe sensitivity to weight working-set size. Rotating does **not** guarantee a cold cache: whether a slot is evicted depends on cache size, kernel access order and other work on the device. No L2 flush or cache-clearing operation is issued.

## Live tensor memory estimate and budget

Before any benchmark tensor is allocated, the runner enforces a configurable live-tensor budget (`--memory-budget-mib`, default 2048 MiB) for every comparison/mode context. The estimate sums:

- input `X`: $M K b$ bytes;
- dense weight pool: $P_{\text{sets}} N K b$ bytes;
- factored weight pool: $P_{\text{sets}} r(K+N) b$ bytes;
- three output buffers (`y_dense`, `y_factored`, `y_second`): $3 M N b$ bytes;
- three intermediate/isolated buffers (`z_factored`, `z_first`, prepared `z_iso`): $3 M r b$ bytes.

Here $P_{\text{sets}} = 1$ for repeated weights and $P_{\text{sets}} = 8$ for rotating weights (the pool size). Transposed views share storage with the stored weights and add no tensor bytes. For the pilot peak context ($M = 1024$, $r = 1536$, BF16, rotating, 8 sets): input 4 MiB + dense pool 256 MiB + factored pool 240 MiB + outputs 48 MiB + intermediates 9 MiB = **557 MiB** (584,056,832 bytes). The same context with repeated weights is 123 MiB. The budget check occurs before allocation and before the sanity check; an oversized plan raises `MemoryBudgetExceeded` without allocating benchmark tensors.

Excluded from the estimate: PyTorch caching allocator reservations and tensor object overhead, CUDA context and cuBLAS/CUDA kernel workspaces, Python objects, CUDA events, metadata/CSV buffers, one-time validation temporaries and random-generator state. Actual peak GPU memory must be measured separately in a future CUDA run.

## Schedule counts for the bounded pilot

Counts are derived from the materialized schedule and checked in the dry run and tests:

| Quantity | Pilot default count |
|---|---:|
| Paired comparisons | 9 |
| Reuse modes | 2 |
| Path cases (comparison × mode × 4 paths) | 72 |
| Timed groups per path per comparison/mode | 100 |
| Timed groups total | 7,200 |
| Operator executions (groups × 10 repetitions) | 72,000 |
| Matrix multiplications (dense/first/second = 1, factored = 2) | 90,000 |
| Warm-up operator executions (excluded) | 1,440 |
| Warm-up matrix multiplications (excluded) | 1,800 |
| Optional synchronized wall-timing groups, if enabled | 7,200 additional |

These are scheduled operator and matrix-multiplication counts, not launch counts from a profiler. Actual CUDA kernel launch counts require a trace and may differ from matrix-multiplication counts (for example due to library internals or split-K kernels).

## Outputs and summaries

Every run creates a new unique directory and refuses to overwrite existing files. Local runs write under ignored `artifacts/` (`artifacts/dry_runs`, `artifacts/cpu_smoke`, `artifacts/benchmarks`; Modal results are saved under `artifacts/modal_pilot_runs`).

- `dry_run.json` — pilot configuration lists, excluded diagnostics, 72 case definitions, derived counts, schedule digest/preview, rotation example, memory estimate and analytical linkage check.
- `metadata.json` — run ID, UTC timestamp, timing method and evidence scope, software/device versions and driver/BF16 diagnostics, pairing and grouping rules, stream, cache policy, precision, layout, reuse modes, pool policy/size, working set estimate and exclusions, seed, tensor scales, warm-up/blocks/groups/repetitions, counts, memory estimates, float64 and BF16 sanity checks, CUDA memory statistics, schedule SHA-256 and schedule preview. Modal runs add device-gate checks, evidence validation, function duration and client elapsed time.
- `raw_observations.csv` — one row per timed group with case ID, comparison ID, linked analytical configuration ID, grid, reuse mode, pool policy and set count, path, workload/rank, block, pair index, order in block, block entry index, per-case group index, paired-with case ID, repetitions, matrix multiplications, per-group pool slot sequence, elapsed time, seconds per repetition, timing method, device, precision, layout, seed, modeled FLOPs, modeled logical bytes, analytical weight bytes, analytical nominal time and limiting resource.
- `summary_cases.csv` — per path case and timing method: observations, blocks, repetitions per group, median and p05/p95 seconds per repetition, between-block range and maximum-deviation percentages, block medians, modeled FLOPs/logical bytes, effective TFLOP/s (modeled FLOPs / median time), modeled logical bandwidth (modeled logical bytes / median time; not a hardware counter), and analytical fields.
- `summary_comparisons.csv` — per comparison and timing method: paired dense/factored speedups (dense time / factored time) with median, p05/p95, between-block range/max deviation and block medians, dense/factored medians, plus the linked analytical FLOP-only speedup, nominal Roofline speedup and overhead margin.

Percentiles use linear interpolation between sorted observations. Observations are group times divided by repetition count. Between-block range is $100(\max_b m_b - \min_b m_b)/m$, where $m_b$ is the median of block $b$ and $m$ is the overall median; maximum deviation is $100\max_b |m_b - m| / m$. Logical traffic and modeled FLOPs are modeled quantities, not hardware counter measurements. CPU smoke summaries carry the smoke timing label and are distinguished from CUDA event summaries.

Before writing outputs, the pilot validates the raw observations for completeness, uniqueness, finite positive times, matched dense/factored pairs, complete block/group coverage, exact expected pool slot coverage (parsed from the recorded per-group slot sequences), and analytical configuration/FLOP/logical-byte linkage. The validation summary is stored under `evidence_validation`; scheduled matrix multiplications remain distinct from profiler kernel launch counts.

## Setup and commands

The analytical path remains lightweight. PyTorch and Modal are optional extras in `pyproject.toml`, imported lazily; plain `uv sync` does not install them.

```bash
# Analytical-only environment and tests (PyTorch/Modal tests skip when extras are absent)
uv sync
uv run pytest

# Optional local benchmark environment (PyTorch CPU)
uv sync --extra benchmark
uv run pytest

# Local pilot dry run: no PyTorch, GPU, credentials or remote service required
uv run python experiments/synthetic_projection_benchmark.py dry-run

# Tiny labelled CPU smoke test (real pilot shapes, reduced schedule; not GPU evidence)
uv run python experiments/synthetic_projection_benchmark.py cpu-smoke

# Local CUDA path for a future machine with CUDA; fails clearly without CUDA
uv run python experiments/synthetic_projection_benchmark.py cuda-run --help

# Optional Modal dependencies (not needed for local tests)
uv sync --extra pilot
```

The dry run writes a new directory under `artifacts/dry_runs/` containing `dry_run.json`; it distinguishes 12 unique projection configurations from 9 paired comparisons for the full pilot plan. The CPU smoke run uses one comparison (`M=1`, rank 512), one block, two groups per block, two repetitions and pool size 2 by default, and writes metadata, raw observations and summaries under `artifacts/cpu_smoke/`.

### Bounded Modal pilot (prepared; first authorized run completed separately)

`experiments/modal_a10_pilot.py` defines one bounded remote Modal function and a local entry point. Local tests never invoke it. A first authorized single invocation was run on 2027-01-01 using the bounded definition below; raw outputs were saved under ignored `artifacts/modal_pilot_runs/` and a private pilot report records the environment, validation, counts, results and cost. The command remains documented for future explicitly authorized runs and must not be run as part of local tests:

```bash
# Future command only after reviewing cost and explicit authorization
uv sync --extra pilot
modal run experiments/modal_a10_pilot.py
```

Prepared remote definition:

- **GPU/bounds:** one `A10` (single GPU), `max_containers=1`, `timeout=1800` seconds, `retries=0`. The function requires an `A10`-named GPU with capability `8.6` and native BF16 support; unexpected devices or unsupported precision fail clearly with no fallback.
- **Environment:** `modal.Image.debian_slim(python_version="3.12")` with `torch==2.16.0` pinned to the local lockfile version and thread environment variables set to 1. The image does not include datasets, model weights or secrets.
- **Source inclusion:** local `src/` copied to `/root/efficient-deep-learning/src` and only the public `results/analytical/primary_predictions.csv` copied to `/root/efficient-deep-learning/results/analytical/primary_predictions.csv`, with `PYTHONPATH` pointing at the remote `src`. Diagnostics and other analytical inputs are not copied into the pilot image.
- **Preflight and schedule:** device gate, untimed float64 reconstruction check, untimed CUDA BF16 operator check with higher-precision rounded-operand references, then the default pilot config (9 comparisons, both reuse modes, 5 blocks, 20 groups per block, 10 repetitions, 20 warm-ups, pool 8) on BF16 with CUDA events only (no optional wall timing or profilers), all in the same remote function. On a check failure the function returns diagnostics and skips timing.
- **Results:** the remote function validates the raw observations, writes to a unique `/tmp` run directory inside the container and returns metadata, raw observations and summaries to the caller; the local entry point saves them to a new unique `artifacts/modal_pilot_runs/` directory and records client elapsed time and remote function duration. No persistent volume or other infrastructure is provisioned.
- **Not provided:** credentials, billing controls, profiling/traces, calibration, model loading or dataset access.

A timeout is not a billing cap. Review current A10 pricing, workspace spending limits and authorization before running the future pilot.

### Focused profiling entry point

A separate bounded profiling entry point targets only `M=128, r=512` (repeated and rotating modes) with `M=128, r=1024` repeated as a same-workload control; diagnostic and held-out shapes are excluded. Local dry run (no PyTorch, GPU, credentials or remote service):

```bash
uv run python experiments/profile_projection.py dry-run
```

`experiments/modal_a10_profile.py` defines one bounded Modal function (`A10`, `max_containers=1`, `timeout=600`, `retries=0`) that first runs an unprofiled, warmed paired CUDA-event pass (existing five-block structure, identifiable new run IDs) in the same invocation, then captures separate `torch.profiler` CPU+CUDA traces with labeled ranges around short groups of prepared operators (16 repetitions covers two pool-8 cycles; no synchronization between the two products of a factored repetition). Profiled trace durations are perturbed illustrations, never performance evidence. Outputs and traces are saved to a new unique ignored directory under `artifacts/modal_profiling_runs/`; `torch.profiler` does not collect DRAM-traffic, occupancy, cache-hit or Tensor Core counters.

### Effective Roofline calibration entry point

`src/efficient_deep_learning/calibration.py` implements the pure split, fit, prediction and scoring logic; `calibration_runner.py` adds the PyTorch orchestration and `experiments/calibration_study.py` provides a local dry run without PyTorch, GPU, credentials or remote service:

```bash
# Split/phase/count/memory/prior-overlap dry run (still works without GPU extras)
uv run python experiments/calibration_study.py dry-run
```

The study fits one effective Roofline triple per reuse mode, $T = \tau + \max(F/P_{\text{eff}}, Q/BW_{\text{eff}})$, to calibration-only path medians using equal-weight squared log-latency error: one dense median per calibration workload after collapsing rank comparisons by median, plus one median per isolated first and second product shape. Complete-factored timings, speedups, profiler data and evaluation outcomes are excluded from fitting. Modeled logical bytes $Q$ are the existing analytical counts, summed over the two sequential products for the factored path; fitted rates are effective parameters, not physical hardware measurements. Parameter bounds, multi-start convergence, boundary flags, local sensitivity/conditioning and compute/memory regime coverage are reported with the fitted values.

Evaluation predictions for all phases are generated from the fitted parameters and saved, with a SHA-256 digest, before any evaluation timing starts. Context order is reproducibly shuffled per phase, dense/factored pairs remain adjacent, block rounds are reshuffled per context, and block order plus coarse context timestamps are recorded outside timed groups. Calibration block spread above 5% is flagged; blocks are never dropped and a material-defect assessment can stop the study before fitting/evaluation while preserving calibration outputs. Calibration timings all four paths; primary held-out (`M=8,512,2048` × five ranks), diagnostic held-out (`M=224,256` × ranks `512,1600`, including `r=1600`) and development (`M=1,128,1024` × five ranks, excluded from fit and held-out scores) time dense and complete factored paths only. Scoring reports factored latency MAPE, dense MAPE collapsed over unique `M`, speedup APE against the median paired ratio, direction accuracy/confusion counts and always-gain baseline, paired savings, block spread and dense drift across ranks.

The bounded Modal entry point `experiments/modal_a10_calibration.py` uses one `A10` function (`max_containers=1`, `timeout=900` seconds, `retries=0`), returns a lossless compressed run archive plus predictions, and extracts it into a new unique ignored directory under `artifacts/modal_calibration_runs/`. Like the earlier Modal entries it must not be invoked by local tests or without explicit authorization after reviewing pricing and spend controls:

```bash
# Future command only after reviewing cost and explicit authorization
uv sync --extra pilot
modal run experiments/modal_a10_calibration.py
```

### What remains unverified

- The first authorized Modal pilot exercised the remote image build and pinned PyTorch/CUDA environment; other future revisions, devices and environments are not verified by that single run.
- No CUDA device is available for local tests on the Mac, so the genuine CUDA pytest test remains skipped locally; CUDA event timing and BF16 tolerances were exercised only by the single remote pilot run.
- Cache sensitivity between repeated and rotating weights is not established: rotating weights do not guarantee cold caches and no hardware counters or traces were collected. Observed differences between modes are small and their cause is unconfirmed.
- Actual CUDA kernel launch counts, hardware-counter traffic and profiler traces require a future profiling run; the reported logical bytes and matrix-multiplication counts are modeled/scheduled quantities.
- Framework allocator and CUDA workspace memory are excluded from the live-tensor budget; peak allocated/reserved memory is now recorded in pilot metadata, but peak headroom must be checked on each target run.
- The benchmark uses independent synthetic weights and does not measure approximation quality, SVD factor quality or model-level latency; those are separate studies.
