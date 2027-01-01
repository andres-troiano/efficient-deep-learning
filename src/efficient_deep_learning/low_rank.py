"""PyTorch low-rank operator factorization: truncated and activation-aware SVD.

PyTorch is an optional dependency and is imported lazily inside functions and
class constructors. The numerical core works with the projection layout used
throughout this repository (PyTorch linear layout: a linear layer stores
``W.T`` of shape ``[N, K]`` and computes ``X @ W.T + b``).

Mathematical convention
-----------------------
For a weight ``W`` of shape ``[K, N]`` and input ``X`` of shape ``[M, K]``::

    Y = X @ W + bias

PyTorch's ``F.linear(X, weight=W.T, bias=bias)`` stores ``W.T`` of shape
``[N, K]``. Factors are returned as ``A`` of shape ``[K, r]`` and ``B`` of
shape ``[r, N]`` so that the rank-``r`` approximation is ``W_hat = A @ B``.
The equivalent stored layout for two PyTorch linear layers is ``A.T``
(shape ``[r, K]``) followed by ``B.T`` (shape ``[N, r]``). The original bias
is applied only after the second product; no nonlinearity is inserted.

Fitted quantities in this module are synthetic operator diagnostics, not
model-quality or held-out-generalization claims.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LowRankFactors",
    "TruncatedSVD",
    "TruncatedSVDDiagnostics",
    "ActivationAwareSVD",
    "ActivationAwareSVDDiagnostics",
    "InputMomentAccumulator",
    "regularized_weighted_error",
]


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised without optional extra
        raise RuntimeError(
            "PyTorch is required for low-rank operators. "
            "Install the optional benchmark dependencies with `uv sync --extra benchmark`."
        ) from exc
    return torch


def _validate_weight_matrix(weight: Any, *, name: str = "weight") -> tuple[int, int]:
    torch = _torch()
    if not torch.is_tensor(weight):
        raise TypeError(f"{name} must be a torch.Tensor")
    if weight.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {tuple(weight.shape)}")
    if not weight.is_floating_point():
        raise TypeError(f"{name} must be a real floating-point tensor")
    k, n = int(weight.shape[0]), int(weight.shape[1])
    if k <= 0 or n <= 0:
        raise ValueError(f"{name} dimensions must be positive, got shape {tuple(weight.shape)}")
    return k, n


def _validate_rank(rank: Any, max_rank: int) -> int:
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise TypeError(f"rank must be an integer, got {rank!r}")
    if rank < 0 or rank > max_rank:
        raise ValueError(f"rank must satisfy 0 <= rank <= {max_rank}, got {rank}")
    return rank


def _validate_symmetric_metric(metric: Any, in_features: int, weight: Any) -> Any:
    torch = _torch()
    if not torch.is_tensor(metric):
        raise TypeError("metric must be a torch.Tensor")
    if tuple(metric.shape) != (in_features, in_features):
        raise ValueError(
            f"metric must have shape ({in_features}, {in_features}), got {tuple(metric.shape)}"
        )
    if not metric.is_floating_point():
        raise TypeError("metric must be a real floating-point tensor")
    if metric.device != weight.device or metric.dtype != weight.dtype:
        raise ValueError("metric must have the same device and dtype as weight")
    if not bool(torch.allclose(metric, metric.T, rtol=1e-6, atol=1e-10)):
        raise ValueError("metric must be symmetric")
    return 0.5 * (metric + metric.T)


def _validate_regularization(regularization: Any) -> float:
    if isinstance(regularization, bool) or not isinstance(regularization, (int, float)):
        raise TypeError("regularization must be a finite nonnegative number")
    value = float(regularization)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("regularization must be finite and nonnegative")
    return value


def _cholesky_factor(metric: Any, regularization: float) -> Any:
    """Return upper-triangular R with R.T @ R = metric + regularization * I."""
    torch = _torch()
    m = metric + regularization * torch.eye(
        metric.shape[0], dtype=metric.dtype, device=metric.device
    )
    lower, info = torch.linalg.cholesky_ex(m)
    if int(info.item()) != 0:
        message = (
            "activation metric is not positive definite; an unregularized singular "
            "metric requires positive regularization"
            if regularization == 0.0
            else "regularized activation metric is not positive definite; check metric and regularization"
        )
        raise ValueError(message)
    # torch.linalg.cholesky_ex returns lower L with m = L @ L.T.
    # The upper factor R = L.T satisfies R.T @ R = m, which is the orientation
    # required for ||R residual||_F^2 = residual.T @ (metric + lambda I) @ residual.
    return lower.T


@dataclass(frozen=True)
class LowRankFactors:
    """Rank-r factors A[K,r], B[r,N] and the documented PyTorch layout."""

    A: Any
    B: Any
    rank: int
    input_features: int
    output_features: int

    def reconstruct(self) -> Any:
        """Return the explicitly reconstructed weight W_hat = A @ B [K,N]."""
        return self.A @ self.B

    def stored_linear_weight_factors(self) -> tuple[Any, Any]:
        """Return PyTorch linear-layer stored weights ``(A.T, B.T)``.

        The first weight has shape ``[r, K]`` (input features to rank) and the
        second has shape ``[N, r]`` (rank to output features). Applying
        ``F.linear(F.linear(X, A.T), B.T, bias)`` implements the factored
        forward pass with bias only after the second product.
        """
        return self.A.T, self.B.T

    def forward(self, inputs: Any, bias: Any = None) -> Any:
        """Compute ``(inputs @ A) @ B + bias`` using PyTorch linear layout.

        Bias is applied only after the second product and no nonlinearity is
        applied. ``inputs`` has shape ``[..., K]``; the output has shape
        ``[..., N]``.
        """
        torch = _torch()
        if not torch.is_tensor(inputs):
            raise TypeError("inputs must be a torch.Tensor")
        if inputs.ndim < 2 or int(inputs.shape[-1]) != self.input_features:
            raise ValueError(
                f"inputs must have last dimension {self.input_features}, got {tuple(inputs.shape)}"
            )
        if bias is not None:
            if not torch.is_tensor(bias):
                raise TypeError("bias must be a torch.Tensor or None")
            if tuple(bias.shape) != (self.output_features,):
                raise ValueError(
                    f"bias must have shape ({self.output_features},), got {tuple(bias.shape)}"
                )
        hidden = torch.nn.functional.linear(inputs, self.A.T)
        return torch.nn.functional.linear(hidden, self.B.T, bias)


@dataclass(frozen=True)
class TruncatedSVDDiagnostics:
    """Spectrum and squared/unsquared reconstruction diagnostics for truncated SVD."""

    rank: int
    max_rank: int
    singular_values: Any
    squared_singular_values: Any
    total_energy: float
    retained_energy: float
    discarded_energy: float
    retained_energy_fraction: float
    reconstruction_error_squared_frobenius: float
    reconstruction_error_frobenius: float


class TruncatedSVD:
    """Economy SVD of W[K,N] reusable across all ranks of one matrix.

    ``W_r = U_r diag(S_r) Vh_r = (U_r diag(sqrt(S_r))) (diag(sqrt(S_r)) Vh_r)``.
    Singular values ``S`` are unsquared; energies are ``S**2`` (squared
    Frobenius contributions). For a zero-energy matrix, retained energy and
    fractions are defined as: all energies and errors are zero and
    ``retained_energy_fraction = 1.0`` because no energy is discarded.
    ``rank=0`` is valid and returns zero factors; ranks outside
    ``[0, min(K, N)]`` raise ValueError, and non-integer ranks raise TypeError.
    """

    def __init__(self, weight: Any) -> None:
        torch = _torch()
        k, n = _validate_weight_matrix(weight)
        self._weight = weight
        self._input_features = k
        self._output_features = n
        self._max_rank = min(k, n)
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        self._u = u
        self._s = s
        self._vh = vh

    @property
    def input_features(self) -> int:
        return self._input_features

    @property
    def output_features(self) -> int:
        return self._output_features

    @property
    def max_rank(self) -> int:
        return self._max_rank

    @property
    def singular_spectrum(self) -> Any:
        """Full unsquared singular values in descending order, length min(K,N)."""
        return self._s

    @property
    def squared_singular_values(self) -> Any:
        """Squared singular values (squared Frobenius energy contributions)."""
        return self._s.square()

    @property
    def total_energy(self) -> float:
        """Squared Frobenius norm ||W||_F^2 = sum(S**2)."""
        return float(self._s.square().sum().item())

    def factors(self, rank: int) -> LowRankFactors:
        torch = _torch()
        rank = _validate_rank(rank, self._max_rank)
        if rank == 0:
            a = self._weight.new_empty((self._input_features, 0))
            b = self._weight.new_empty((0, self._output_features))
        else:
            root = torch.sqrt(self._s[:rank])
            a = self._u[:, :rank] * root.unsqueeze(0)
            b = root.unsqueeze(1) * self._vh[:rank, :]
        return LowRankFactors(
            A=a,
            B=b,
            rank=rank,
            input_features=self._input_features,
            output_features=self._output_features,
        )

    def diagnostics(self, rank: int) -> TruncatedSVDDiagnostics:
        rank = _validate_rank(rank, self._max_rank)
        squared = self._s.square()
        retained = float(squared[:rank].sum().item())
        discarded = float(squared[rank:].sum().item())
        total = retained + discarded
        fraction = 1.0 if total == 0.0 else retained / total
        return TruncatedSVDDiagnostics(
            rank=rank,
            max_rank=self._max_rank,
            singular_values=self._s,
            squared_singular_values=squared,
            total_energy=total,
            retained_energy=retained,
            discarded_energy=discarded,
            retained_energy_fraction=fraction,
            reconstruction_error_squared_frobenius=discarded,
            reconstruction_error_frobenius=math.sqrt(max(discarded, 0.0)),
        )


@dataclass(frozen=True)
class ActivationAwareSVDDiagnostics:
    """Transformed spectrum, objective and weight-space reconstruction diagnostics."""

    rank: int
    max_rank: int
    regularization: float
    transformed_singular_values: Any
    total_transformed_energy: float
    retained_transformed_energy: float
    discarded_transformed_energy: float
    retained_transformed_energy_fraction: float
    regularized_objective: float
    weight_reconstruction_error_squared_frobenius: float
    weight_reconstruction_error_frobenius: float


class ActivationAwareSVD:
    """Activation-aware truncated SVD using an uncentered input metric.

    Objective (all quantities are squared Frobenius norms)::

        J_lambda(W_hat) = ||R (W - W_hat)||_F^2
                        = tr((W - W_hat).T @ (C + lambda I) @ (W - W_hat))

    where ``C`` is the uncentered input second moment ``X.T @ X / n`` and
    ``R`` is upper triangular with ``R.T @ R = C + lambda I``. The optimum over
    rank-r matrices is obtained by factoring ``R @ W`` with truncated SVD,
    ``(R W)_r = A_trans @ B``, and solving ``R @ A = A_trans`` by a triangular
    solve: ``W_hat = A @ B``. No explicit inverse is formed. The decomposition
    of ``R @ W`` is reused across ranks at fixed ``C`` and ``lambda``.

    Positive ``lambda`` adds a weight-error penalty to the activation objective.
    When ``lambda=0`` and ``C`` is singular, construction fails with ValueError
    rather than falling back to another metric. No production regularization
    value is selected here.
    """

    def __init__(self, weight: Any, metric: Any, regularization: float = 0.0) -> None:
        torch = _torch()
        k, n = _validate_weight_matrix(weight)
        reg = _validate_regularization(regularization)
        metric_sym = _validate_symmetric_metric(metric, k, weight)
        factor = _cholesky_factor(metric_sym, reg)
        transformed = factor @ weight
        u, s, vh = torch.linalg.svd(transformed, full_matrices=False)
        self._weight = weight
        self._metric = metric_sym
        self._regularization = reg
        self._factor = factor
        self._u = u
        self._s = s
        self._vh = vh
        self._input_features = k
        self._output_features = n
        self._max_rank = min(k, n)

    @property
    def input_features(self) -> int:
        return self._input_features

    @property
    def output_features(self) -> int:
        return self._output_features

    @property
    def max_rank(self) -> int:
        return self._max_rank

    @property
    def regularization(self) -> float:
        return self._regularization

    @property
    def metric_factor(self) -> Any:
        """Upper-triangular R satisfying R.T @ R = C + lambda I."""
        return self._factor

    @property
    def transformed_singular_spectrum(self) -> Any:
        """Unsquared singular values of R @ W in descending order."""
        return self._s

    @property
    def total_transformed_energy(self) -> float:
        """Squared Frobenius norm ||R @ W||_F^2."""
        return float(self._s.square().sum().item())

    def factors(self, rank: int) -> LowRankFactors:
        torch = _torch()
        rank = _validate_rank(rank, self._max_rank)
        if rank == 0:
            a = self._weight.new_empty((self._input_features, 0))
            b = self._weight.new_empty((0, self._output_features))
        else:
            root = torch.sqrt(self._s[:rank])
            a_transformed = self._u[:, :rank] * root.unsqueeze(0)
            b = root.unsqueeze(1) * self._vh[:rank, :]
            # Solve R @ A = A_transformed; never form R^{-1}.
            a = torch.linalg.solve_triangular(
                self._factor, a_transformed, upper=True, left=True
            )
        return LowRankFactors(
            A=a,
            B=b,
            rank=rank,
            input_features=self._input_features,
            output_features=self._output_features,
        )

    def weighted_error(self, approximation: Any) -> float:
        """Return ||R (W - approximation)||_F^2 for a [K,N] weight matrix."""
        torch = _torch()
        if not torch.is_tensor(approximation) or tuple(approximation.shape) != tuple(self._weight.shape):
            raise ValueError(f"approximation must be a tensor with shape {tuple(self._weight.shape)}")
        residual = self._weight - approximation
        return float(torch.sum((self._factor @ residual).square()).item())

    def diagnostics(self, rank: int) -> ActivationAwareSVDDiagnostics:
        rank = _validate_rank(rank, self._max_rank)
        squared = self._s.square()
        retained = float(squared[:rank].sum().item())
        discarded = float(squared[rank:].sum().item())
        total = retained + discarded
        fraction = 1.0 if total == 0.0 else retained / total
        torch = _torch()
        approximation = self.factors(rank).reconstruct()
        objective = self.weighted_error(approximation)
        weight_error_squared = float(torch.sum((self._weight - approximation).square()).item())
        return ActivationAwareSVDDiagnostics(
            rank=rank,
            max_rank=self._max_rank,
            regularization=self._regularization,
            transformed_singular_values=self._s,
            total_transformed_energy=total,
            retained_transformed_energy=retained,
            discarded_transformed_energy=discarded,
            retained_transformed_energy_fraction=fraction,
            regularized_objective=objective,
            weight_reconstruction_error_squared_frobenius=weight_error_squared,
            weight_reconstruction_error_frobenius=math.sqrt(max(weight_error_squared, 0.0)),
        )


def regularized_weighted_error(
    weight: Any,
    approximation: Any,
    metric: Any,
    regularization: float = 0.0,
) -> float:
    """Return the squared regularized activation-weighted error.

    ``||R (W - approximation)||_F^2 = tr((W - approximation).T (C + lambda I) (W - approximation))``
    with ``R.T @ R = C + lambda I``. ``metric`` is the uncentered ``C`` matrix.
    Raises ValueError if the metric is asymmetric or not positive definite
    (including singular unregularized metrics).
    """
    _torch()
    k, n = _validate_weight_matrix(weight, name="weight")
    if not _torch().is_tensor(approximation) or tuple(approximation.shape) != (k, n):
        raise ValueError(f"approximation must be a tensor with shape {(k, n)}")
    if approximation.device != weight.device or approximation.dtype != weight.dtype:
        raise ValueError("approximation must have the same device and dtype as weight")
    reg = _validate_regularization(regularization)
    metric_sym = _validate_symmetric_metric(metric, k, weight)
    factor = _cholesky_factor(metric_sym, reg)
    residual = weight - approximation
    torch = _torch()
    return float(torch.sum((factor @ residual).square()).item())


class InputMomentAccumulator:
    """Streaming uncentered input second moment C = sum(X.T @ X) / eligible_rows.

    State consists only of a ``K x K`` cross-product sum and an eligible-row
    count; activations are not retained. Batches may have unequal sizes and
    arbitrary leading dimensions (flattened to rows with last dimension ``K``).
    ``mask`` may be boolean or binary 0/1 with shape matching the batch's
    leading dimensions or the flattened row count. Partial accumulators can be
    merged with :meth:`merge`; :meth:`covariance` rejects zero eligible rows.
    """

    def __init__(self, in_features: int, *, dtype: Any = None, device: Any = None) -> None:
        torch = _torch()
        if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features <= 0:
            raise ValueError("in_features must be a positive integer")
        self.in_features = in_features
        self.dtype = torch.float64 if dtype is None else dtype
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self._cross_product = torch.zeros(
            (in_features, in_features), dtype=self.dtype, device=self.device
        )
        self._eligible_rows = 0

    @property
    def eligible_rows(self) -> int:
        return self._eligible_rows

    @property
    def cross_product_sum(self) -> Any:
        """Partial sum sum(X.T @ X) over eligible rows (not divided by count)."""
        return self._cross_product.clone()

    @staticmethod
    def _normalize_mask(mask: Any, leading_shape: tuple[int, ...], rows: int, device: Any) -> Any:
        torch = _torch()
        if mask is None:
            return torch.ones(rows, dtype=torch.bool, device=device)
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask, device=device)
        else:
            mask = mask.to(device=device)
        if tuple(mask.shape) == tuple(leading_shape):
            flat = mask.reshape(-1)
        elif tuple(mask.shape) == (rows,):
            flat = mask.reshape(-1)
        else:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} must match batch leading dims {leading_shape} or ({rows},)"
            )
        if int(flat.shape[0]) != rows:
            raise ValueError("mask length does not match number of rows")
        if flat.dtype != torch.bool:
            if flat.is_floating_point() and not bool(torch.isfinite(flat).all()):
                raise ValueError("mask must not contain non-finite values")
            if not bool(((flat == 0) | (flat == 1)).all()):
                raise ValueError("numeric mask must contain only binary 0/1 values")
            flat = flat != 0
        return flat

    def update(self, batch: Any, mask: Any = None) -> "InputMomentAccumulator":
        """Accumulate one batch ``[..., K]`` with optional eligibility mask."""
        torch = _torch()
        if not torch.is_tensor(batch):
            raise TypeError("batch must be a torch.Tensor")
        if batch.ndim < 2:
            raise ValueError("batch must have at least two dimensions [..., K]")
        if int(batch.shape[-1]) != self.in_features:
            raise ValueError(
                f"batch last dimension must be {self.in_features}, got {tuple(batch.shape)}"
            )
        if not batch.is_floating_point():
            raise TypeError("batch must be a real floating-point tensor")
        rows = batch.reshape(-1, self.in_features)
        if int(rows.shape[0]) == 0:
            raise ValueError("batch has zero rows")
        mask_bool = self._normalize_mask(mask, tuple(batch.shape[:-1]), int(rows.shape[0]), rows.device)
        eligible = rows[mask_bool]
        if int(eligible.shape[0]) == 0:
            raise ValueError("batch has zero eligible rows")
        eligible = eligible.to(device=self.device, dtype=self.dtype)
        self._cross_product = self._cross_product + eligible.T @ eligible
        self._eligible_rows += int(eligible.shape[0])
        return self

    def merge(self, other: "InputMomentAccumulator") -> "InputMomentAccumulator":
        """Merge another partial accumulator (sums cross products and counts)."""
        if not isinstance(other, InputMomentAccumulator):
            raise TypeError("other must be an InputMomentAccumulator")
        if self.in_features != other.in_features:
            raise ValueError("cannot merge accumulators with different in_features")
        if self.dtype != other.dtype or self.device != other.device:
            raise ValueError("cannot merge accumulators with different dtype or device")
        if other.eligible_rows <= 0:
            raise ValueError("cannot merge a partial state with zero eligible rows")
        self._cross_product = self._cross_product + other._cross_product
        self._eligible_rows += other.eligible_rows
        return self

    def covariance(self) -> Any:
        """Return uncentered C = sum(X.T @ X) / eligible_rows; reject zero rows."""
        if self._eligible_rows <= 0:
            raise ValueError("no eligible rows; cannot form uncentered input metric")
        return self._cross_product / self._eligible_rows
