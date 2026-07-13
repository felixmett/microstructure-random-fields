import numpy as np
import pytest

from stochastic_material.random_field.nearest_correlation_matrix import (
    NearestCorrelationMatrixSettings,
    nearcorr
)


def _is_correlation_matrix(mat: np.ndarray, atol: float) -> bool:
    symmetric = np.allclose(mat, mat.T, atol=atol)
    unit_diag = np.allclose(np.diag(mat), 1.0, atol=atol)
    eigvals = np.linalg.eigvalsh(mat)
    psd = eigvals.min() > -atol
    return symmetric and unit_diag and psd


def test_non_unit_diagonal():
    mat = np.array([
        [2, -1, 0],
        [-1, 2, -1],
        [0, -1, 2],
    ], dtype=float)
    cmat = nearcorr(mat)
    assert _is_correlation_matrix(cmat, atol=1e-6)


def test_leave_valid_correlation_matrix_unchanged():
    mat = np.array([
        [1.0, 0.5, 0.3],
        [0.5, 1.0, 0.2],
        [0.3, 0.2, 1.0],
    ])
    cmat = nearcorr(mat)
    assert _is_correlation_matrix(cmat, atol=1e-6)
    assert np.allclose(cmat, mat, atol=1e-6)


def test_random_symmetric_matrix():
    rng = np.random.default_rng(42)
    n = 8
    m = rng.standard_normal((n, n))
    mat = (m + m.T) / 2
    np.fill_diagonal(mat, 1.0)
    cmat = nearcorr(mat)
    assert _is_correlation_matrix(cmat, atol=1e-6)


def test_full_and_partial_agree():
    rng = np.random.default_rng(42)
    n = 20
    m = rng.standard_normal((n, n))
    mat = (m + m.T) / 2
    np.fill_diagonal(mat, 1.0)

    cmat_full = nearcorr(mat)
    cmat_partial = nearcorr(mat, NearestCorrelationMatrixSettings(use_partial_eigs=True))

    assert _is_correlation_matrix(cmat_full, atol=1e-6)
    assert _is_correlation_matrix(cmat_partial, atol=1e-6)
    assert np.allclose(cmat_full, cmat_partial, atol=1e-6)


def test_weights_change_result():
    rng = np.random.default_rng(42)
    n = 6
    m = rng.standard_normal((n, n))
    mat = (m + m.T) / 2
    np.fill_diagonal(mat, 1.0)

    cmat_unweighted = nearcorr(mat)
    w = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])
    settings = NearestCorrelationMatrixSettings(max_iterations=1000)
    cmat_weighted = nearcorr(mat, settings, w)

    assert _is_correlation_matrix(cmat_unweighted, atol=1e-6)
    assert _is_correlation_matrix(cmat_weighted, atol=1e-6)
    assert not np.allclose(cmat_unweighted, cmat_weighted, atol=1e-6)


def test_non_symmetric_input_raises():
    mat = np.array([
        [1.0, 0.9, 0.0],
        [0.5, 1.0, 0.9],
        [0.0, 0.9, 1.0],
    ])
    with pytest.raises(ValueError, match="Input matrix `mat` must be symmetric."):
        cmat = nearcorr(mat)


def test_max_iterations_exceeded_raises():
    rng = np.random.default_rng(42)
    n = 8
    m = rng.standard_normal((n, n))
    mat = (m + m.T) / 2
    np.fill_diagonal(mat, 1.0)
    with pytest.raises(RuntimeError, match="Stopped after 0 iterations. Try increasing max_iterations."):
        cmat = nearcorr(mat, NearestCorrelationMatrixSettings(max_iterations=0))