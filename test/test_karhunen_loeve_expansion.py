import math

import numpy as np
import pytest

from stochastic_material.random_field.karhunen_loeve_expansion import (
    correlation_eigvals_and_eigvecs, 
    dimension_reduced_kl_expansion
)


def _random_corr_matrix(rng, n):
    m = rng.standard_normal((n, n))
    a = m @ m.T
    d = np.sqrt(np.diag(a))
    return a / np.outer(d, d)


def test_eigendecomposition_reconstructs_input():
    rng = np.random.default_rng(42)
    corr = _random_corr_matrix(rng, 6)

    eigvals, eigvecs = correlation_eigvals_and_eigvecs([corr], dim=1)
    reconstructed = eigvecs[0] @ np.diag(eigvals[0]) @ eigvecs[0].T
    assert np.allclose(reconstructed, corr, atol=1e-10)


def test_isotropic_case_reuses_single_matrix_for_all_axes():
    rng = np.random.default_rng(42)
    corr = _random_corr_matrix(rng, 4)

    eigvals, eigvecs = correlation_eigvals_and_eigvecs([corr], dim=3)
    assert len(eigvals) == 3
    assert len(eigvecs) == 3
    for i in range(1, 3):
        assert np.array_equal(eigvals[0], eigvals[i])
        assert np.array_equal(eigvecs[0], eigvecs[i])


def _extract_axis_samples(fields: np.ndarray, dim: int, axis: int) -> np.ndarray:
    """
    Extract samples varying along spatial axis `axis`, holding all other spatial axes fixed
    at index 0. `fields` has shape (n_realizations,) + (n,) * dim. 
    Returns shape (n_realizations, n).
    """
    index = [slice(None)] + [0] * dim
    index[1 + axis] = slice(None)
    return fields[tuple(index)]


def test_dimension_reduced_kl_expansion_recovers_target_correlation():
    """
    Perform Monte Carlo estimation of marginal field mean and variance and correlation over
    each spatial axis and compare to target values. Here, the same target correlation is
    prescribed for each spatial dimension.
    """
    n = 5
    grid = np.arange(n)
    distances = np.abs(grid[:, np.newaxis] - grid[np.newaxis, :])
    target_corr = 0.6 ** distances

    for dim in (2, 3):
        eigvals, eigvecs = correlation_eigvals_and_eigvecs([target_corr], dim=dim)

        n_realizations = 50_000
        fields = np.stack([
            dimension_reduced_kl_expansion(eigvals, eigvecs, dim=dim)
            for _ in range(n_realizations)
        ])

        # Random variables are standard Normal
        assert fields.mean() == pytest.approx(0.0, abs=1e-1)
        assert fields.var() == pytest.approx(1.0, abs=1e-1)

        # Compare target to Monte Carlo correlation estimate
        # Note: Due to isotropy, samples from each spatial axis should approximately recover target
        for axis in range(dim):
            axis_samples = _extract_axis_samples(fields, dim, axis)
            empirical_corr = np.corrcoef(axis_samples.T)
            assert np.allclose(empirical_corr, target_corr, atol=1e-1)