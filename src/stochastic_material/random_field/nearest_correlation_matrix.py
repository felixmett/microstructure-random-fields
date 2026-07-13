import logging
from collections.abc import Callable

import numpy as np
from scipy.sparse.linalg import eigsh

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NearestCorrelationMatrixSettings:
    """
    Algorithm settings for computing the nearest correlation matrix.

    Attributes
    ----------
    max_iterations : int, optional
        Maximum iterations (default 100).
    tol : float, optional
        Convergence tolerance for the main loop. The algorithm has converged
        once the largest of the three relative differences drops below this
        value. Defaults to n * eps, where `n` and `eps` are inferred from
        input matrix `mat`. 
    use_partial_eigs : bool, optional
        If given as `True`, use a partial eigendecomposition that only
        computes the top-k eigenpairs, where k is determined from the number
        of eigenvalues that exceed `pos_eig_tol * largest_eigenvalue_found`.
        Defaults to `False`, meaning a full eigendecomposition is performed.
    pos_eig_tol : float, optional
        Only used when `use_partial_eigs` is set as `True`. An eigenvalue is
        kept only if it is greater than `pos_eig_tol * largest_eigenvalue_found`.
        Defaults to copying `tol`.
    """
    max_iterations: int = 100
    tol: float | None = None
    use_partial_eigs: bool = False
    pos_eig_tol: float | None = None


def nearcorr(
        mat: np.ndarray,
        settings: NearestCorrelationMatrixSettings | None = None,
        w: np.ndarray | None = None
) -> np.ndarray:
    """
    Computes the nearest correlation matrix to symmetric matrix `mat`.

    Parameters
    ----------
    mat : np.ndarray
        Symmetric n x n matrix.
    settings : NearestCorrelationMatrixSettings, optional
        Algorithm settings as defined in `NearestCorrelationMatrixSettings`.
        Defaults to default settings specified in `NearestCorrelationMatrixSettings`.
    w : np.ndarray, optional
        Weight vector defining diagonal weight matrix diag(w). Defaults to ones.

    References
    ----------
    N. J. Higham, Computing the Nearest Correlation Matrix - A Problem from Finance,
        IMA J. Numer. Anal. 22 (2002) 329-343, https://doi.org/10.1093/imanum/22.3.329.

    N. J. Higham, The nearest correlation matrix.
        Retrieved from https://nhigham.com/2013/02/13/the-nearest-correlation-matrix/
        (Accessed: August 12, 2025)
    """
    if settings is None:
        settings = NearestCorrelationMatrixSettings()

    if not np.allclose(mat, mat.T, atol=1e-12):
        raise ValueError("Input matrix `mat` must be symmetric.")
    n = mat.shape[0]

    tol = settings.tol
    if tol is None:
        tol = n * np.finfo(mat.dtype).eps

    if w is None:
        w = np.ones(n)
    elif np.isscalar(w):
        w = np.full(n, w)
    else:
        w = np.asarray(w)
        if w.shape != (n,):
            raise ValueError(f"Weight vector `w` must have length {n} (got {w.shape[0]}).")

    projector = build_projector(mat, use_partial_eigs, tol, n_pos_eig)

    # psd_proj / diag_proj follow Higham's X_k / Y_k: alternating projections
    # onto the PSD cone and onto the affine space of unit-diagonal matrices,
    # with d_s the running Dykstra correction between the two.
    psd_proj = mat.copy()
    diag_proj = mat.copy()
    rel_diff_psd = rel_diff_diag = rel_diff_gap = np.inf
    d_s = np.zeros_like(mat)

    w_half = np.sqrt(np.outer(w, w))

    iteration = 0
    while max(rel_diff_psd, rel_diff_diag, rel_diff_gap) > tol[0]:
        psd_proj_prev = psd_proj.copy()
        resid = psd_proj - d_s
        resid_weighted = w_half * resid

        psd_proj = projector(resid_weighted)
        psd_proj = psd_proj / w_half

        d_s = psd_proj - resid
        diag_proj_prev = diag_proj.copy()
        diag_proj = psd_proj.copy()
        np.fill_diagonal(diag_proj, 1.0)

        norm_diag_proj = np.linalg.norm(diag_proj, 'fro')
        rel_diff_psd = np.linalg.norm(psd_proj - psd_proj_prev, 'fro') / np.linalg.norm(psd_proj, 'fro')
        rel_diff_diag = np.linalg.norm(diag_proj - diag_proj_prev, 'fro') / norm_diag_proj
        rel_diff_gap = np.linalg.norm(diag_proj - psd_proj, 'fro') / norm_diag_proj

        # Feed the unit-diagonal projection into the next iteration's PSD step.
        psd_proj = diag_proj.copy()

        iteration += 1
        logger.debug(
            "iter %2d: rel_diff_psd=%.2e rel_diff_diag=%.2e rel_diff_gap=%.2e",
            iteration, rel_diff_psd, rel_diff_diag, rel_diff_gap,
        )

        if iteration > max_iterations:
            raise RuntimeError(
                f"Stopped after {max_iterations} iterations. Try increasing max_iterations."
            )
    return psd_proj


def build_projector(
        mat: np.ndarray,
        use_partial_eigs: bool,
        tol: tuple[float, float],
        n_pos_eig: int | None,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Resolve the projection strategy once, up front, instead of branching
    on it inside every loop iteration.
    """
    if not use_partial_eigs:
        return proj_spd

    if n_pos_eig is None:
        d = np.linalg.eigvalsh(mat)
        n_pos_eig = int(np.sum(d >= tol[1] * d[-1]))
    logger.debug("n = %d, n_pos_eig = %d", mat.shape[0], n_pos_eig)

    def _partial_projector(resid: np.ndarray) -> np.ndarray:
        cmat, n_found = proj_spd_eigs(resid, n_pos_eig, tol[1])
        logger.debug("partial eigs: positive eigenvalues found = %d", n_found)
        return cmat

    return _partial_projector


def proj_spd(mat: np.ndarray) -> np.ndarray:
    """
    Project a symmetric matrix onto the positive semidefinite cone
    using a full eigendecomposition.
    """
    if mat.shape[0] != mat.shape[1]:
        raise ValueError("Matrix must be square.")
    if not np.allclose(mat, mat.T, atol=1e-12):
        raise ValueError("Matrix is not symmetric!")

    d, v = np.linalg.eigh(mat)
    d_clipped = np.clip(d, a_min=0.0, a_max=None)
    mat = v @ np.diag(d_clipped) @ v.T
    mat = (mat + mat.T) / 2
    return mat


def proj_spd_eigs(mat: np.ndarray, n_pos_eig: int, tol: float) -> tuple[np.ndarray, int]:
    """
    Project a symmetric matrix onto the PSD cone using only its largest
    n_pos_eig eigenvalues (plus a safety margin), via a partial
    eigendecomposition. Intended for large `mat` where a full eigh is wasteful.
    """
    if mat.shape[0] != mat.shape[1]:
        raise ValueError("Matrix must be square.")
    if not np.allclose(mat, mat.T, atol=1e-12):
        raise ValueError("Matrix is not symmetric!")

    n = mat.shape[0]
    k = min(n_pos_eig + 10, n)  # safety factor, capped at matrix size

    d, v = eigsh(mat, k=k, which='LA')
    j = d > tol * np.max(d)

    n_pos_eig_found = int(np.sum(j))

    mat = v[:, j] @ np.diag(d[j]) @ v[:, j].T
    mat = (mat + mat.T) / 2

    return mat, n_pos_eig_found


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    def _is_correlation_matrix(mat: np.ndarray, atol: float = 1e-6) -> bool:
        symmetric = np.allclose(mat, mat.T, atol=atol)
        unit_diag = np.allclose(np.diag(mat), 1.0, atol=atol)
        eigvals = np.linalg.eigvalsh(mat)
        psd = eigvals.min() > -atol
        return symmetric and unit_diag and psd

    def test_classic_higham_example():
        # 3x3 example used in Higham's paper / MATLAB nearcorr docs.
        mat = np.array([
            [2, -1, 0],
            [-1, 2, -1],
            [0, -1, 2],
        ], dtype=float)
        cmat = nearcorr(mat)
        assert _is_correlation_matrix(cmat)
        print("test_classic_higham_example passed")

    def test_already_valid_correlation_matrix_is_left_unchanged():
        mat = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.2],
            [0.3, 0.2, 1.0],
        ])
        cmat = nearcorr(mat)
        assert _is_correlation_matrix(cmat)
        assert np.allclose(cmat, mat, atol=1e-6)
        print("test_already_valid_correlation_matrix_is_left_unchanged passed")

    def test_random_symmetric_matrix():
        rng = np.random.default_rng(42)
        n = 8
        m = rng.standard_normal((n, n))
        mat = (m + m.T) / 2
        np.fill_diagonal(mat, 1.0)
        cmat = nearcorr(mat)
        assert _is_correlation_matrix(cmat)
        print("test_random_symmetric_matrix passed")

    def test_full_and_partial_agree():
        rng = np.random.default_rng(0)
        n = 20
        m = rng.standard_normal((n, n))
        mat = (m + m.T) / 2
        np.fill_diagonal(mat, 1.0)

        cmat_full = nearcorr(mat, use_partial_eigs=False)
        cmat_partial = nearcorr(mat, use_partial_eigs=True)

        assert _is_correlation_matrix(cmat_full)
        assert _is_correlation_matrix(cmat_partial)
        assert np.allclose(cmat_full, cmat_partial, atol=1e-4)
        print("test_full_and_partial_agree passed")

    def test_weights_change_result():
        rng = np.random.default_rng(1)
        n = 6
        m = rng.standard_normal((n, n))
        mat = (m + m.T) / 2
        np.fill_diagonal(mat, 1.0)

        cmat_unweighted = nearcorr(mat)
        w = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])
        cmat_weighted = nearcorr(mat, w=w)

        assert _is_correlation_matrix(cmat_unweighted)
        assert _is_correlation_matrix(cmat_weighted)
        assert not np.allclose(cmat_unweighted, cmat_weighted, atol=1e-6)
        print("test_weights_change_result passed")

    def test_non_symmetric_input_raises():
        mat = np.array([
            [1.0, 0.9, 0.0],
            [0.5, 1.0, 0.9],
            [0.0, 0.9, 1.0],
        ])
        try:
            nearcorr(mat)
        except ValueError:
            print("test_non_symmetric_input_raises passed")
        else:
            raise AssertionError("Expected ValueError for non-symmetric input")

    def test_max_iterations_exceeded_raises():
        rng = np.random.default_rng(2)
        n = 10
        m = rng.standard_normal((n, n))
        mat = (m + m.T) / 2
        np.fill_diagonal(mat, 1.0)
        try:
            nearcorr(mat, max_iterations=0)
        except RuntimeError:
            print("test_max_iterations_exceeded_raises passed")
        else:
            raise AssertionError("Expected RuntimeError for max_iterations=0")

    test_classic_higham_example()
    test_already_valid_correlation_matrix_is_left_unchanged()
    test_random_symmetric_matrix()
    test_full_and_partial_agree()
    test_weights_change_result()
    test_non_symmetric_input_raises()
    test_max_iterations_exceeded_raises()

    print("\nAll tests passed.")