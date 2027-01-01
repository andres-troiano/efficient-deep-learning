"""Compact synthetic CPU example for truncated and activation-aware SVD.

The example is deliberately small, seeded and float64. It is synthetic operator
numerics: it uses no model weights, datasets or validation/test data and makes
no claim about held-out error or language-model quality. No production
regularization value is selected; the nonzero lambda below is illustrative.
"""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from efficient_deep_learning import low_rank as lr


def run_example(*, seed: int = 7, rank: int = 1, regularization: float = 0.1) -> dict[str, object]:
    torch = lr._torch()
    torch.set_num_threads(min(2, max(1, int(torch.get_num_threads()))))
    generator = torch.Generator().manual_seed(seed)
    input_features, output_features, rows = 3, 2, 512
    # Known two-direction weight: coordinate row 1 has the largest unweighted
    # singular value (3.0), while rows 0 and 2 share an anisotropic input
    # direction with much larger input variance.
    weight = torch.tensor(
        [[1.0, 0.0], [0.0, 3.0], [0.5, 0.0]], dtype=torch.float64
    )
    input_scales = torch.tensor([6.0, 0.25, 2.0], dtype=torch.float64)
    inputs = torch.randn(rows, input_features, generator=generator, dtype=torch.float64)
    inputs = inputs * input_scales
    accumulator = lr.InputMomentAccumulator(
        input_features, dtype=torch.float64, device="cpu"
    )
    accumulator.update(inputs)
    metric = accumulator.covariance()

    truncated = lr.TruncatedSVD(weight)
    activation = lr.ActivationAwareSVD(weight, metric, regularization=regularization)
    truncated_factors = truncated.factors(rank)
    activation_factors = activation.factors(rank)
    truncated_weight = truncated_factors.reconstruct()
    activation_weight = activation_factors.reconstruct()

    def metrics(approximation: object) -> dict[str, float]:
        residual_weight = weight - approximation
        output_residual = inputs @ residual_weight
        weight_error = float(torch.linalg.matrix_norm(residual_weight, ord="fro").item())
        output_rms = float(
            (torch.linalg.matrix_norm(output_residual, ord="fro") / rows**0.5).item()
        )
        objective = lr.regularized_weighted_error(
            weight, approximation, metric, regularization
        )
        return {
            "weight_frobenius_error": weight_error,
            "weight_squared_frobenius_error": weight_error**2,
            "input_weighted_output_rms_error": output_rms,
            "regularized_weighted_objective_squared": objective,
        }

    return {
        "synthetic": True,
        "note": (
            "Synthetic float64 projection operator; illustrative regularization only. "
            "Not model quality, held-out error, Pythia weights or validation/test data."
        ),
        "seed": seed,
        "dtype": "float64",
        "input_features": input_features,
        "output_features": output_features,
        "rows": rows,
        "rank": rank,
        "regularization": float(regularization),
        "input_metric_trace": float(torch.trace(metric).item()),
        "truncated_svd": {
            "singular_spectrum": [float(v) for v in truncated.singular_spectrum.tolist()],
            "retained_energy_fraction": truncated.diagnostics(rank).retained_energy_fraction,
            **metrics(truncated_weight),
        },
        "activation_aware_svd": {
            "transformed_singular_spectrum": [
                float(v) for v in activation.transformed_singular_spectrum.tolist()
            ],
            "retained_transformed_energy_fraction": activation.diagnostics(rank).retained_transformed_energy_fraction,
            **metrics(activation_weight),
        },
        "definitions": {
            "weight_frobenius_error": "||W - W_hat||_F",
            "input_weighted_output_rms_error": "||X (W - W_hat)||_F / sqrt(rows)",
            "regularized_weighted_objective_squared": (
                "||R (W - W_hat)||_F^2 = tr((W-W_hat).T (C + lambda I) (W-W_hat))"
            ),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--regularization", type=float, default=0.1)
    args = parser.parse_args(argv)
    result = run_example(seed=args.seed, rank=args.rank, regularization=args.regularization)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
