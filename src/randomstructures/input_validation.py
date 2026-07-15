from collections.abc import Sequence

import numpy as np
from scipy.stats._distn_infrastructure import rv_continuous_frozen


def validate_inputs(
        dim: int,
        autocorrelations: np.ndarray | Sequence[np.ndarray],
        mixture_distributions: Sequence[rv_continuous_frozen],
        phase_fractions: Sequence[float],
        phase_indicators: Sequence[float],
) -> tuple[list[np.ndarray], list[rv_continuous_frozen], np.ndarray, np.ndarray]:
    """
    Validate and normalize `RandomFieldGenerator`'s constructor inputs.

    Converts scalar-or-sequence inputs into consistent list / np.ndarray
    forms, so that all downstream code can assume already validated data.

    Returns
    -------
    autocorrelations : list of np.ndarray
    mixture_distributions : list of frozen scipy distributions
    phase_fractions : np.ndarray
    phase_indicators : np.ndarray
    """
    if dim not in (2, 3):
        raise ValueError(f"Random field generator only supports dim in {{2, 3}}, got {dim}.")

    if isinstance(autocorrelations, np.ndarray):
        autocorrelations = [autocorrelations]
    elif isinstance(autocorrelations, Sequence):
        autocorrelations = list(autocorrelations)
    else:
        raise TypeError(
            "`autocorrelations` must be a 1D np.ndarray (the target phase indicator "
            "autocorrelation, evaluated on an integer lag grid) or a sequence of such arrays."
        )

    if not all(isinstance(acf, np.ndarray) for acf in autocorrelations):
        raise TypeError("All elements of `autocorrelations` must be np.ndarray instances.")
    if not all(acf.ndim == 1 for acf in autocorrelations):
        raise ValueError("All arrays in `autocorrelations` must be 1-dimensional.")
    if len(autocorrelations) not in (1, dim):
        raise ValueError(
            f"`autocorrelations` must contain 1 array (isotropic case, reused for every "
            f"axis) or {dim} arrays (one per axis), got {len(autocorrelations)}."
        )

    grid_lengths = {acf.shape[0] for acf in autocorrelations}
    if len(grid_lengths) != 1:
        raise ValueError(
            "All arrays in `autocorrelations` must have the same length: only square "
            "(dim=2) or cubic (dim=3) grids are supported, so every axis's target "
            "autocorrelation must be evaluated on a grid of the same size (got lengths "
            f"{grid_lengths})."
        )

    if not all(np.isclose(acf[0], 1.0) for acf in autocorrelations):
        raise ValueError(
            "Every array in `autocorrelations` must start at 1.0 (the "
            "autocorrelation at zero lag is always 1 by definition), got "
            f"first values {[float(acf[0]) for acf in autocorrelations]}."
        )

    if not (isinstance(mixture_distributions, Sequence) and isinstance(phase_fractions, Sequence)
            and isinstance(phase_indicators, Sequence)):
        raise TypeError(
            "`mixture_distributions`, `phase_fractions`, and `phase_indicators` must "
            "each be given as a sequence (at least 2 phases are required)."
        )
    mixture_distributions = list(mixture_distributions)
    phase_fractions = list(phase_fractions)
    phase_indicators = list(phase_indicators)

    if not (len(mixture_distributions) == len(phase_fractions) == len(phase_indicators)):
        raise ValueError(
            "`mixture_distributions`, `phase_fractions`, and `phase_indicators` must have the same length."
        )

    if len(mixture_distributions) < 2:
        raise ValueError(
            "At least 2 phases are required."
        )

    if not all(isinstance(d, rv_continuous_frozen) for d in mixture_distributions):
        raise TypeError("All elements of `mixture_distributions` must be frozen continuous SciPy distributions.")

    phase_fractions = [float(f) for f in phase_fractions]
    if not (all(0.0 <= f <= 1.0 for f in phase_fractions) and abs(sum(phase_fractions) - 1.0) < 1e-8):
        raise ValueError("`phase_fractions` must be floats between 0 and 1 that sum to 1.")

    try:
        phase_indicators = [float(v) for v in phase_indicators]
    except (TypeError, ValueError) as e:
        raise ValueError("All `phase_indicators` must be convertible to float.") from e

    return (
        autocorrelations,
        mixture_distributions,
        np.array(phase_fractions),
        np.array(phase_indicators),
    )