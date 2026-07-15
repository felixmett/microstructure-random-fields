import numpy as np
from scipy.stats import norm
 
STANDARD_NORMAL = norm(loc=0, scale=1)


def correlation_eigvals_and_eigvecs(
    gaussian_corr_mats: list[np.ndarray],
    dim: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Computes the non-Gaussian phase indicator autocorrelation value corresponding to a single

    Eigendecompose each per-axis Gaussian correlation matrix.
 
    Assumes each matrix in `gaussian_corr_mats` is already a valid (symmetric, PSD) correlation
    matrix.
 
    If only one correlation matrix is given (isotropic case: the same correlation structure
    applies along every axis), its eigendecomposition is reused for all `dim` axes rather than
    being recomputed.
    """
    eigvals, eigvecs = [], []
    for corr_mat in gaussian_corr_mats:
        vals, vecs = np.linalg.eigh(corr_mat)
        vals = np.clip(vals, a_min=0.0, a_max=None)
        eigvals.append(vals)
        eigvecs.append(vecs)

    if len(eigvals) == 1:
        eigvals *= dim
        eigvecs *= dim

    return eigvals, eigvecs


def dimension_reduced_kl_expansion(
    eigvals: list[np.ndarray],
    eigvecs: list[np.ndarray],
    dim: int
) -> np.ndarray:
    """
    Generate a single Gaussian random field realization via a dimension-reduced Karhunen-Loeve
    expansion.

    For details on the mathematical details see Section 4 found in the reference below.

    Reference
    ----------
    Y. Gao, Y. Jiao and Y. Liu, Ultra-efficient reconstruction of 3D microstructure and
        distribution of properties of random heterogeneous materials containing multiple phases,
        Acta Mater. 204 (2021) 116526, https://doi.org/10.1016/j.actamat.2020.116526.
    """
    size_samples = [ev.shape[-1] for ev in eigvecs]
    eta = STANDARD_NORMAL.rvs(size=size_samples)

    if dim == 2:
        sqrt_eigvals_rx = np.sqrt(eigvals[0]).reshape(1, -1)
        sqrt_eigvals_ry = np.sqrt(eigvals[1]).reshape(-1, 1)
        sqrt_eigvals_tiled = np.tile(sqrt_eigvals_ry, (1, eta.shape[1]))

        ksi_inter = (eta * sqrt_eigvals_rx) @ eigvecs[0].T
        field = eigvecs[1] @ (ksi_inter * sqrt_eigvals_tiled)

    elif dim == 3:
        ksi_inter1 = np.zeros_like(eta)
        ksi_inter2 = np.zeros_like(eta)

        sqrt_eigvals_rx = np.sqrt(eigvals[0]).reshape(1, -1)
        sqrt_eigvals_ry = np.sqrt(eigvals[1]).reshape(-1, 1)
        sqrt_eigvals_rz = np.sqrt(eigvals[2]).reshape(-1, 1)

        for i in range(size_samples[0]):
            tmp = (eta[:, :, i] * sqrt_eigvals_rx) @ eigvecs[0].T
            ksi_inter1[:, :, i] = eigvecs[1] @ (tmp * sqrt_eigvals_ry)

        ksi_inter1 = np.permute_dims(ksi_inter1, axes=(2, 1, 0))
        for i in range(size_samples[0]):
            ksi_inter2[:, :, i] = eigvecs[2] @ (ksi_inter1[:, :, i] * sqrt_eigvals_rz)
        
        field = np.permute_dims(ksi_inter2, axes=(2, 1, 0))

    return field