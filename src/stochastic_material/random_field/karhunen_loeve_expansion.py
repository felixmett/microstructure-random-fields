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