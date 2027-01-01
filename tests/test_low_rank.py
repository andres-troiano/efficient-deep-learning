"""Focused tests for truncated and activation-aware low-rank operators."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from efficient_deep_learning import low_rank as lr

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_SCRIPT = REPO_ROOT / "experiments" / "low_rank_operators.py"


def _orthonormal(torch, rows: int, cols: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(rows, cols, dtype=torch.float64, generator=generator)
    q, _ = torch.linalg.qr(matrix)
    return q


def test_truncated_svd_known_spectrum_errors_and_rank_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    k, n = 4, 6
    u = _orthonormal(torch, k, k, seed=11)
    v = _orthonormal(torch, n, k, seed=12)
    spectrum = torch.tensor([5.0, 2.5, 1.0, 0.25], dtype=torch.float64)
    weight = u @ torch.diag(spectrum) @ v.T

    original_svd = torch.linalg.svd
    calls = {"count": 0}

    def counting_svd(*args, **kwargs):
        calls["count"] += 1
        return original_svd(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", counting_svd)
    state = lr.TruncatedSVD(weight)
    assert calls["count"] == 1
    assert state.max_rank == 4
    assert state.singular_spectrum.shape == (4,)
    assert torch.allclose(state.singular_spectrum, spectrum, rtol=1e-12, atol=1e-12)
    assert torch.allclose(state.squared_singular_values, spectrum.square(), rtol=1e-12, atol=1e-12)
    assert state.total_energy == pytest.approx(float(weight.square().sum().item()), rel=1e-12)
    assert torch.linalg.matrix_norm(weight, ord="fro").item() ** 2 == pytest.approx(state.total_energy, rel=1e-12)

    for rank in range(0, 5):
        factors = state.factors(rank)
        assert factors.A.shape == (k, rank)
        assert factors.B.shape == (rank, n)
        expected = u[:, :rank] @ torch.diag(spectrum[:rank]) @ v[:, :rank].T
        reconstructed = factors.reconstruct()
        assert torch.allclose(reconstructed, expected, rtol=1e-11, atol=1e-11)
        diagnostics = state.diagnostics(rank)
        assert diagnostics.rank == rank
        assert diagnostics.retained_energy + diagnostics.discarded_energy == pytest.approx(
            state.total_energy, rel=1e-12
        )
        assert diagnostics.discarded_energy == pytest.approx(
            float(spectrum[rank:].square().sum().item()), rel=1e-12
        )
        assert diagnostics.retained_energy_fraction == pytest.approx(
            diagnostics.retained_energy / state.total_energy, rel=1e-12
        )
        actual_error_sq = float(torch.sum((weight - reconstructed).square()).item())
        assert actual_error_sq == pytest.approx(diagnostics.reconstruction_error_squared_frobenius, rel=1e-11, abs=1e-12)
        assert diagnostics.reconstruction_error_frobenius == pytest.approx(
            diagnostics.reconstruction_error_squared_frobenius**0.5, rel=1e-12
        )
    assert calls["count"] == 1  # one economy SVD reused across all ranks
    full = state.factors(4).reconstruct()
    assert torch.allclose(full, weight, rtol=1e-11, atol=1e-11)
    zero_rank = state.factors(0).reconstruct()
    assert torch.count_nonzero(zero_rank).item() == 0
    assert state.diagnostics(0).retained_energy == 0.0

    with pytest.raises(ValueError):
        state.factors(-1)
    with pytest.raises(ValueError):
        state.factors(5)
    with pytest.raises(TypeError):
        state.factors(1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        state.factors(True)  # type: ignore[arg-type]

    zero_state = lr.TruncatedSVD(torch.zeros(3, 5, dtype=torch.float64))
    zero_diag = zero_state.diagnostics(2)
    assert zero_diag.total_energy == 0.0
    assert zero_diag.retained_energy == 0.0
    assert zero_diag.discarded_energy == 0.0
    assert zero_diag.retained_energy_fraction == 1.0
    assert zero_diag.reconstruction_error_squared_frobenius == 0.0
    assert zero_diag.reconstruction_error_frobenius == 0.0
    assert torch.count_nonzero(zero_state.factors(2).reconstruct()).item() == 0
    with pytest.raises(ValueError):
        lr.TruncatedSVD(torch.randn(3, dtype=torch.float64))


def test_low_rank_factor_layout_bias_and_factored_linear_equivalence() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(21)
    k, n, m = 7, 4, 5
    weight = torch.randn(k, n, dtype=torch.float64)
    bias = torch.randn(n, dtype=torch.float64)
    inputs = torch.randn(m, k, dtype=torch.float64)
    expected = torch.nn.functional.linear(inputs, weight.T, bias)

    state = lr.TruncatedSVD(weight)
    factors = state.factors(state.max_rank)
    assert torch.allclose(factors.forward(inputs, bias), expected, rtol=1e-11, atol=1e-11)
    assert torch.allclose(factors.forward(inputs), expected - bias, rtol=1e-11, atol=1e-11)
    manual = (inputs @ factors.A) @ factors.B + bias
    assert torch.allclose(factors.forward(inputs, bias), manual, rtol=1e-11, atol=1e-11)
    a_stored, b_stored = factors.stored_linear_weight_factors()
    assert a_stored.shape == (state.max_rank, k)
    assert b_stored.shape == (n, state.max_rank)
    two_layers = torch.nn.functional.linear(
        torch.nn.functional.linear(inputs, a_stored), b_stored, bias
    )
    assert torch.allclose(two_layers, expected, rtol=1e-11, atol=1e-11)
    # Nonzero bias is applied after the second product; no nonlinearity inserted.
    assert torch.allclose(factors.reconstruct(), weight, rtol=1e-11, atol=1e-11)

    # Activation-aware full rank also reconstructs W and preserves the same forward/bias.
    metric = torch.eye(k, dtype=torch.float64) + 0.05 * torch.outer(
        torch.arange(1, k + 1, dtype=torch.float64), torch.arange(1, k + 1, dtype=torch.float64)
    )
    activation = lr.ActivationAwareSVD(weight, metric, regularization=0.2)
    full = activation.factors(activation.max_rank)
    assert torch.allclose(full.reconstruct(), weight, rtol=1e-10, atol=1e-10)
    assert torch.allclose(full.forward(inputs, bias), expected, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError, match="last dimension"):
        factors.forward(torch.randn(m, k + 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="bias"):
        factors.forward(inputs, torch.randn(n + 1, dtype=torch.float64))


def test_input_moment_accumulator_unequal_batches_masks_and_merge() -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(13)
    k = 5
    x = torch.randn(17, k, dtype=torch.float64, generator=generator)
    mask_second = torch.tensor([True, False, True, False, True, True])
    mask_third = torch.tensor([1, 0, 1, 1, 0, 0, 1], dtype=torch.int64)
    selected_rows = torch.cat(
        [x[:4], x[4:10][mask_second], x[10:][mask_third != 0]]
    )
    expected_covariance = selected_rows.T @ selected_rows / selected_rows.shape[0]

    accumulator = lr.InputMomentAccumulator(k, dtype=torch.float64, device="cpu")
    accumulator.update(x[:4])
    accumulator.update(x[4:10], mask_second)
    accumulator.update(x[10:], mask_third)
    assert accumulator.eligible_rows == selected_rows.shape[0]
    assert accumulator.cross_product_sum.shape == (k, k)
    assert torch.allclose(
        accumulator.cross_product_sum, selected_rows.T @ selected_rows, rtol=1e-12, atol=1e-12
    )
    assert torch.allclose(accumulator.covariance(), expected_covariance, rtol=1e-12, atol=1e-12)

    # Merge partial sums/counts from separate accumulators.
    left = lr.InputMomentAccumulator(k, dtype=torch.float64, device="cpu")
    right = lr.InputMomentAccumulator(k, dtype=torch.float64, device="cpu")
    left.update(x[:4])
    right.update(x[4:10], mask_second)
    right.update(x[10:], mask_third)
    left.merge(right)
    assert left.eligible_rows == selected_rows.shape[0]
    assert torch.allclose(left.covariance(), expected_covariance, rtol=1e-12, atol=1e-12)
    empty = lr.InputMomentAccumulator(k, dtype=torch.float64)
    with pytest.raises(ValueError, match="zero eligible rows"):
        empty.merge(lr.InputMomentAccumulator(k, dtype=torch.float64))

    # Leading-dimension batch/mask flattening keeps the same row selection.
    x3 = torch.randn(2, 6, k, dtype=torch.float64, generator=generator)
    mask3 = torch.tensor([[1, 0, 1, 0, 1, 1], [0, 1, 1, 0, 0, 1]], dtype=torch.bool)
    acc3 = lr.InputMomentAccumulator(k, dtype=torch.float64)
    acc3.update(x3, mask3)
    flat_selected = x3.reshape(-1, k)[mask3.reshape(-1)]
    assert torch.allclose(acc3.covariance(), flat_selected.T @ flat_selected / flat_selected.shape[0])
    # Also accept the flattened mask of length rows.
    acc3b = lr.InputMomentAccumulator(k, dtype=torch.float64)
    acc3b.update(x3, mask3.reshape(-1))
    assert torch.allclose(acc3b.covariance(), acc3.covariance())

    # Reject zero eligible rows, invalid masks, shape mismatch and empty state.
    empty = lr.InputMomentAccumulator(k, dtype=torch.float64)
    with pytest.raises(ValueError, match="no eligible rows"):
        empty.covariance()
    with pytest.raises(ValueError, match="zero eligible rows"):
        empty.update(x[:4], torch.zeros(4, dtype=torch.bool))
    with pytest.raises(ValueError, match="zero rows"):
        empty.update(x[:0])
    with pytest.raises(ValueError, match="binary 0/1"):
        empty.update(x[:4], torch.tensor([0.0, 0.5, 1.0, 0.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="mask shape"):
        empty.update(x[:4], torch.ones(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="last dimension"):
        empty.update(torch.randn(4, k + 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="different in_features"):
        left.merge(lr.InputMomentAccumulator(k + 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="zero eligible rows"):
        lr.InputMomentAccumulator(k, dtype=torch.float64).merge(
            lr.InputMomentAccumulator(k, dtype=torch.float64)
        )


def test_activation_aware_orientation_anisotropic_directions_and_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(7)
    weight = torch.tensor([[1.0, 0.0], [0.0, 3.0], [0.5, 0.0]], dtype=torch.float64)
    scales = torch.tensor([6.0, 0.25, 2.0], dtype=torch.float64)
    inputs = torch.randn(512, 3, dtype=torch.float64, generator=generator) * scales
    accumulator = lr.InputMomentAccumulator(3, dtype=torch.float64)
    accumulator.update(inputs)
    metric = accumulator.covariance()
    regularization = 0.1

    original_svd = torch.linalg.svd
    calls = {"count": 0}

    def counting_svd(*args, **kwargs):
        calls["count"] += 1
        return original_svd(*args, **kwargs)

    def forbidden_inverse(*args, **kwargs):
        raise AssertionError("explicit matrix inverse must not be formed")

    monkeypatch.setattr(torch.linalg, "svd", counting_svd)
    monkeypatch.setattr(torch.linalg, "inv", forbidden_inverse)
    activation = lr.ActivationAwareSVD(weight, metric, regularization=regularization)
    assert calls["count"] == 1
    factor = activation.metric_factor
    assert torch.allclose(factor, torch.triu(factor), rtol=1e-12, atol=1e-12)
    expected_metric = metric + regularization * torch.eye(3, dtype=torch.float64)
    assert torch.allclose(factor.T @ factor, expected_metric, rtol=1e-11, atol=1e-11)
    transformed_spectrum = torch.linalg.svdvals(factor @ weight)
    assert torch.allclose(
        activation.transformed_singular_spectrum, transformed_spectrum, rtol=1e-11, atol=1e-11
    )
    assert activation.total_transformed_energy == pytest.approx(
        float(torch.sum(transformed_spectrum.square()).item()), rel=1e-11
    )

    truncated = lr.TruncatedSVD(weight)
    calls["count"] = 0  # count SVD calls only while reusing decompositions across ranks
    for rank in range(0, 3):
        act_factors = activation.factors(rank)
        trunc_factors = truncated.factors(rank)
        act_diag = activation.diagnostics(rank)
        act_weight = act_factors.reconstruct()
        trunc_weight = trunc_factors.reconstruct()
        act_objective = lr.regularized_weighted_error(
            weight, act_weight, metric, regularization
        )
        trunc_objective = lr.regularized_weighted_error(
            weight, trunc_weight, metric, regularization
        )
        assert act_diag.regularized_objective == pytest.approx(act_objective, rel=1e-10, abs=1e-10)
        assert act_diag.regularized_objective == pytest.approx(
            act_diag.discarded_transformed_energy, rel=1e-10, abs=1e-10
        )
        assert act_objective <= trunc_objective + 1e-9 * (1.0 + trunc_objective)
        bias = torch.tensor([0.3, -0.7], dtype=torch.float64)
        explicit = torch.nn.functional.linear(inputs[:17], act_weight.T, bias)
        assert torch.allclose(act_factors.forward(inputs[:17], bias), explicit, rtol=1e-10, atol=1e-10)
        assert torch.allclose(trunc_factors.forward(inputs[:17], bias), torch.nn.functional.linear(inputs[:17], trunc_weight.T, bias), rtol=1e-10, atol=1e-10)
    assert calls["count"] == 0  # no SVD recomputation while reusing across ranks

    # Rank 1: anisotropic inputs make the activation-aware method choose a
    # different direction: larger weight error but much smaller weighted output error.
    act_rank1 = activation.factors(1)
    trunc_rank1 = truncated.factors(1)
    act_weight = act_rank1.reconstruct()
    trunc_weight = trunc_rank1.reconstruct()
    act_objective = lr.regularized_weighted_error(weight, act_weight, metric, regularization)
    trunc_objective = lr.regularized_weighted_error(weight, trunc_weight, metric, regularization)
    assert act_objective < trunc_objective
    act_weight_error = float(torch.linalg.matrix_norm(weight - act_weight, ord="fro").item())
    trunc_weight_error = float(torch.linalg.matrix_norm(weight - trunc_weight, ord="fro").item())
    assert trunc_weight_error < act_weight_error
    act_output_rms = float(
        (torch.linalg.matrix_norm(inputs @ (weight - act_weight), ord="fro") / 512**0.5).item()
    )
    trunc_output_rms = float(
        (torch.linalg.matrix_norm(inputs @ (weight - trunc_weight), ord="fro") / 512**0.5).item()
    )
    assert act_output_rms < trunc_output_rms

    # Full-rank activation-aware reconstruction recovers W exactly in float64.
    full = activation.factors(2).reconstruct()
    assert torch.allclose(full, weight, rtol=1e-10, atol=1e-10)
    full_diag = activation.diagnostics(2)
    assert full_diag.regularized_objective == pytest.approx(0.0, abs=1e-10)
    assert full_diag.discarded_transformed_energy == pytest.approx(0.0, abs=1e-10)


def test_activation_aware_weighted_optimum_and_singular_metric_failures() -> None:
    torch = pytest.importorskip("torch")
    for seed in (1, 2, 3):
        generator = torch.Generator().manual_seed(seed)
        k, n, m = 4, 5, 24
        weight = torch.randn(k, n, dtype=torch.float64, generator=generator)
        x = torch.randn(m, k, dtype=torch.float64, generator=generator)
        accumulator = lr.InputMomentAccumulator(k, dtype=torch.float64)
        accumulator.update(x)
        metric = accumulator.covariance()
        truncated = lr.TruncatedSVD(weight)
        for regularization in (0.0, 0.4):
            activation = lr.ActivationAwareSVD(weight, metric, regularization=regularization)
            for rank in range(0, min(k, n) + 1):
                act_factors = activation.factors(rank)
                trunc_factors = truncated.factors(rank)
                act_objective = lr.regularized_weighted_error(
                    weight, act_factors.reconstruct(), metric, regularization
                )
                trunc_objective = lr.regularized_weighted_error(
                    weight, trunc_factors.reconstruct(), metric, regularization
                )
                diagnostics = activation.diagnostics(rank)
                assert act_objective <= trunc_objective + 1e-9 * (1.0 + trunc_objective)
                assert diagnostics.regularized_objective == pytest.approx(act_objective, rel=1e-10, abs=1e-10)
                assert diagnostics.regularized_objective == pytest.approx(
                    diagnostics.discarded_transformed_energy, rel=1e-10, abs=1e-10
                )

    weight = torch.randn(3, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    singular_metric = torch.zeros(3, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="positive definite"):
        lr.ActivationAwareSVD(weight, singular_metric, regularization=0.0)
    with pytest.raises(ValueError, match="positive definite"):
        lr.regularized_weighted_error(
            weight, torch.zeros_like(weight), singular_metric, regularization=0.0
        )
    regularized = lr.ActivationAwareSVD(weight, singular_metric, regularization=0.5)
    assert torch.allclose(
        regularized.metric_factor.T @ regularized.metric_factor,
        0.5 * torch.eye(3, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="nonnegative"):
        lr.ActivationAwareSVD(weight, singular_metric, regularization=-0.1)
    asymmetric = torch.tensor([[2.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="symmetric"):
        lr.ActivationAwareSVD(weight, asymmetric, regularization=0.1)
    with pytest.raises(ValueError, match="shape"):
        lr.ActivationAwareSVD(weight, torch.eye(2, dtype=torch.float64), regularization=0.1)


def test_example_runs_and_reports_synthetic_errors() -> None:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE_SCRIPT)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["synthetic"] is True
    assert "illustrative" in payload["note"]
    trunc = payload["truncated_svd"]
    act = payload["activation_aware_svd"]
    assert trunc["weight_frobenius_error"] < act["weight_frobenius_error"]
    assert act["input_weighted_output_rms_error"] < trunc["input_weighted_output_rms_error"]
    assert act["regularized_weighted_objective_squared"] < trunc["regularized_weighted_objective_squared"]
    assert payload["rank"] == 1
    assert payload["dtype"] == "float64"


def test_low_rank_module_imports_without_torch() -> None:
    code = (
        "import sys; import efficient_deep_learning.low_rank; "
        "assert 'torch' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
