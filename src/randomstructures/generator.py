from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm

from .input_validation import validate_inputs
from .marginals import build_inverse_cdf
from .translation_process import (
    NumericalIntegrationSettings,
    OptimizationSettings,
    map_to_phase_indicators,
    nearest_gaussian_autocorrelation,
)
from .random_field.nearest_correlation_matrix import NearestCorrelationMatrixSettings
from .random_field.karhunen_loeve_expansion import correlation_eigvals_and_eigvecs, dimension_reduced_kl_expansion

STANDARD_NORMAL = norm(loc=0, scale=1)


@dataclass(frozen=True)
class Realization:
    """
    A single generated random field realization.

    Attributes
    ----------
    property_field : np.ndarray
        Continuous, non-Gaussian property field.
    microstructure : np.ndarray
        Discrete phase-indicator field derived from `property_field`.
    """
    property_field: np.ndarray
    microstructure: np.ndarray
