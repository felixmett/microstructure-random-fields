import numpy as np


def correlation_eigvals_and_eigvecs(
    gaussian_corr_mats: list[np.ndarray], # THIS COULD BE LIST FOR SURE, I CREATE THIS INTERNALLY ANYWAY, NO NEED FOR FLEXIBILITY
    dim: int
) -> tuple(np.ndarray, np.ndarray):
    eigvals, eigvecs = [], []

    # SHOULD I CHECK IF THE gaussian_corr_mats ARE ACTUALLY SPD?
    for corr_mat in gaussian_corr_mats:
        eigs = np.linalg.eigh(corr_mat)
        eigvals.append(eigs[0])
        eigvecs.append(eigs[1])

    if len(eigvals) == 1:
        eigvals *= dim
        eigvecs *= dim

    return eigvals, eigvecs


def dimension_reduced_kl_expansion(
    eigvals: list[np.ndarray],
    eigvecs: list[np.ndarray],
    dim: int
) -> np.ndarray:
    size_samples = [eigvecs.shape[-1] for eigvecs in self.eigvecs]
    # DO I REDEFINE STANDARD_NORMAL IN THIS FILE? 
    eta = STANDARD_NORMAL.rvs(size=size_samples)

    if self.dim == 2:
        sqrt_eigvals_rx = np.sqrt(self.eigvals[0]).reshape(1, -1)
        sqrt_eigvals_ry = np.sqrt(self.eigvals[1]).reshape(-1, 1)
        sqrt_eigvals_tiled = np.tile(sqrt_eigvals_ry, (1, eta.shape[1]))

        ksi_inter = (eta * sqrt_eigvals_rx) @ self.eigvecs[0].T
        w = self.eigvecs[1] @ (ksi_inter * sqrt_eigvals_tiled)
    elif self.dim == 3:
        ksi_inter1 = np.zeros_like(eta)
        ksi_inter2 = np.zeros_like(eta)
        ksi_inter3 = np.zeros_like(eta)

        sqrt_eigvals_rx = np.sqrt(self.eigvals[0]).reshape(1, -1)
        sqrt_eigvals_ry = np.sqrt(self.eigvals[1]).reshape(-1, 1)
        sqrt_eigvals_rz = np.sqrt(self.eigvals[2]).reshape(-1, 1)

        for i in range(size_samples[0]):
            tmp = (eta[:, :, i] * sqrt_eigvals_rx) @ self.eigvecs[0].T
            ksi_inter1[:, :, i] = tmp
            ksi_inter2[:, :, i] = self.eigvecs[1] @ (tmp * sqrt_eigvals_ry)

        ksi_inter2 = np.permute_dims(ksi_inter2, axes=(2, 1, 0))
        for i in range(size_samples[0]):
            ksi_inter3[:, :, i] = self.eigvecs[2] @ (ksi_inter2[:, :, i] * sqrt_eigvals_rz)
        
        w = np.permute_dims(ksi_inter3, axes=(2, 1, 0))
    return w