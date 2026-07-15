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


class RandomFieldGenerator:
    """
    Generates realizations of random multi-phase microstructures and their
    associated continuous property fields, via translation-process theory
    and a dimension-reduced Karhunen-Loeve (KL) expansion.
 
    After calling `fit()`, each `generate()` returns a `Realization`
    containing a continuous `property_field` and a discrete `microstructure`
    obtained by thresholding it according to `phase_fractions`.
 
    Parameters
    ----------
    dim : int
        Number of spatial dimensions; 2 or 3.
    autocorrelations : np.ndarray or sequence of np.ndarray
        The *target* phase indicator autocorrelation of the underlying
        microstructure. Given as one 1D array per axis due to the assumed
        correlation structure used later in the dimension reduced Karhunen-
        Loeve expansion. Autocorrelations must be evaluated on an equidistant
        grid starting at lag 0.

        If a single array is given, isotropy is assumed and it is 
        consequently reused for every axis. In the anisotropic case, one
        array per axis is required. All arrays must be the same length: only
        square (dim=2) / cubic (dim=3) grids are supported.
    mixture_distributions : sequence of frozen scipy distributions
        Continuous property distribution for each material phase.
    phase_fractions : sequence of float
        Phase volume fraction of each phase; between 0 and 1, summing to 1.
    phase_indicators : sequence of float
        Value assigned to each phase in `microstructure`, e.g. `[0.0, 1.0]`
        for a two-phase material.

    References
    ----------
    Y. Gao, Y. Jiao and Y. Liu, Ultra-efficient reconstruction of 3D
        microstructure and distribution of properties of random heterogeneous
        materials containing multiple phases, Acta Mater. 204 (2021) 116526,
        https://doi.org/10.1016/j.actamat.2020.116526.
    """
    def __init__(
            self,
            dim: int,
            autocorrelations,
            mixture_distributions,
            phase_fractions,
            phase_indicators,
    ):
        (
            self.autocorrelations,
            self.mixture_distributions,
            self.phase_fractions,
            self.phase_indicators,
        ) = validate_inputs(dim, autocorrelations, mixture_distributions, phase_fractions, phase_indicators)
        self.dim = dim

        self.is_fitted = False
        self.nearest_gaussian_acfs: list[np.ndarray] = []
        self.inverse_cdf: PchipInterpolator | None = None
        self.eigvals: list[np.ndarray] = []
        self.eigvecs: list[np.ndarray] = []

    def fit(
            self,
            icdf_n_samples: int = int(1e5),
            opt_settings: OptimizationSettings | None = None,
            int_settings: NumericalIntegrationSettings | None = None,
            nearcorr_settings: NearestCorrelationMatrixSettings | None = None,
    ):
        """
        Fit the generator: derive the nearest Gaussian autocorrelation for
        each axis and build the marginal inverse CDF, in preparation for
        `generate()`.
 
        Parameters
        ----------
        icdf_n_samples : int, optional
            Sample count used to build the marginal inverse CDF (see
            `build_inverse_cdf`). Defaults to 1e5.
        opt_settings : OptimizationSettings, optional
            Settings for the `scipy.optimize.minimize` calls during the
            derivation of the neareast Gaussian autocorrelation.
            Defaults to `OptimizationSettings()`.
        int_settings : NumericalIntegrationSettings, optional
            Numerical integration settings for the translation-process
            integral. Defaults to `NumericalIntegrationSettings()`.
        nearcorr_settings : NearestCorrelationMatrixSettings, optional
            Settings for projecting onto the nearest valid correlation
            matrix. Defaults to `NearestCorrelationMatrixSettings()`.
        """
        self.nearest_gaussian_acfs = []
        for target_autocorr in self.autocorrelations:
            nearest_acf = nearest_gaussian_autocorrelation(
                target_autocorr,
                self.phase_fractions,
                self.phase_indicators,
                opt_settings=opt_settings,
                int_settings=int_settings,
                nearcorr_settings=nearcorr_settings,
            )
            self.nearest_gaussian_acfs.append(nearest_acf)

        self.inverse_cdf = build_inverse_cdf(
            self.phase_fractions, self.mixture_distributions, icdf_n_samples
        )
        self.eigvals, self.eigvecs = correlation_eigvals_and_eigvecs(
            self.nearest_gaussian_acfs, self.dim
        )
        self.is_fitted = True
        return

    def generate(self) -> Realization:
        if not self.is_fitted:
            raise RuntimeError("Call `fit` before `generate`.")

        w = dimension_reduced_kl_expansion(self.eigvals, self.eigvecs, self.dim)
        property_field = self.inverse_cdf(STANDARD_NORMAL.cdf(w))
        microstructure = map_to_phase_indicators(w, self.phase_fractions, self.phase_indicators)
        return Realization(property_field=property_field, microstructure=microstructure)