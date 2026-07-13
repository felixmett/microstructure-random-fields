from dataclasses import dataclass, field
import logging

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize, Bounds
from scipy.stats import norm

from stochastic_material.random_field.nearest_correlation_matrix import (
    NearestCorrelationMatrixSettings,
    nearcorr
)

logger = logging.getLogger(__name__)

STANDARD_NORMAL = norm(loc=0, scale=1)


@dataclass(frozen=True)
class NumericalIntegrationSettings:
    """
    Settings for the numerical integration of the double integral over a
    joint Gaussian with zero mean and specified autocorrelation. Integration
    is performed using the trapezoidal rule.

    Attributes
    ----------
    lower_bound : float, optional
        Lower integration limit used in both integrals.
        Defaults to -6.0.
    upper_bound : float, optional
        Upper integration limit used in both integrals.
        Defaults to 6.0. 
    n_integration_points : int, optional
        Number of integration points used in both dimensions.
        Defaults to 128.
    """
    lower_bound: float = -6.0
    upper_bound: float = 6.0
    n_integration_points: int = 128


@dataclass(frozen=True)
class OptimizationSettings:
    """
    Settings for the determination of the Gaussian autocorrelation function
    that best matches the non-Gaussian field's phase indicator autocorrelation
    function.

    Attributes
    ----------
    method : str, optional
        Specifies the optimization algorithm used in scipy's minimize function.
        Defaults to L-BFGS-B.
    tol : float, optional
        Tolerance for termination used inside of scipy's minimize.
        Defaults to 1e-8.
    options : dict, optional
        Extra, method-specific solver options forwarded directly to scipy's
        `minimize(..., options=...)`. Defaults to an empty dict, i.e.
        scipy's own defaults for the chosen method.
    """
    method: str = "L-BFGS-B"
    tol: float = 1e-8
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _IntegrationRequisites:
    """
    Precomputed quantities needed to evaluate `implied_phase_indicator_autocorrelation`.

    Bundles the integration grid, meshgrid, and phase indicator field mean/variance.
    """
    grid: np.ndarray
    meshgrid: tuple[np.ndarray, np.ndarray]
    phase_fractions: np.ndarray
    phase_indicators: np.ndarray
    mean_indicator_field: float
    var_indicator_field: float

    def __init__(
        self,
        int_settings: NumericalIntegrationSettings,
        phase_fractions: np.ndarray,
        phase_indicators: np.ndarray,
    ):
        grid = np.linspace(
            int_settings.lower_bound,
            int_settings.upper_bound,
            int_settings.n_integration_points
        )
        meshgrid = np.meshgrid(grid, grid)
        mean_indicator_field = np.sum(phase_indicators * phase_fractions)
        var_indicator_field = np.sum(((phase_indicators - mean_indicator_field) ** 2) * phase_fractions)

        super().__setattr__('grid', grid)
        super().__setattr__('meshgrid', meshgrid)
        super().__setattr__('phase_fractions', phase_fractions)
        super().__setattr__('phase_indicators', phase_indicators)
        super().__setattr__('mean_indicator_field', mean_indicator_field)
        super().__setattr__('var_indicator_field', var_indicator_field)


def map_to_phase_indicators(
    z: np.ndarray,
    phase_fractions: np.ndarray,
    phase_indicators: np.ndarray
) -> np.ndarray:
    """
    Map a field of standard-Gaussian variables `z` to discrete phase-indicator values.

    Splits `z` into bins specified by phase volume fractions (`phase_fractions`) using the 
    standard-Gaussian CDF and then assigns each point the corresponding `phase_indicators`
    value according to the bin it falls in.
    """
    cdf_vals = STANDARD_NORMAL.cdf(z)
    cdf_bin_edges = np.cumsum(phase_fractions)[:-1]
    bins = np.digitize(cdf_vals, cdf_bin_edges)
    indicator_field = np.zeros_like(cdf_vals)
    for i_indicator in range(len(phase_indicators)):
        indicator_field[bins == i_indicator] = phase_indicators[i_indicator]
    return indicator_field


def implied_phase_indicator_autocorrelation(
    gaussian_autocorr: float,
    reqs: _IntegrationRequisites,
    eps: float
) -> float:
    """
    Computes the non-Gaussian phase indicator autocorrelation value corresponding to a single
    given Gaussian autocorrelation value.

    The phase indicator autocorrelation value is expressed through an integral equation. This
    integral is computed using a translation function of standard Gaussian variables to phase
    indicator values. The integral is evaluated numerically using the trapezoidal rule on a
    discrete integration grid stored in `reqs`.
    """
    gaussian_normalization = 1 / (2 * np.pi * np.sqrt(1 - gaussian_autocorr**2 + eps))
    gaussian_exponent = np.exp(
        -(reqs.meshgrid[0]**2 + reqs.meshgrid[1]**2 - 2 * gaussian_autocorr * reqs.meshgrid[0] * reqs.meshgrid[1]) /
        (2 * (1 - gaussian_autocorr**2 + eps))
    )

    phase_indicators_x = map_to_phase_indicators(
        reqs.meshgrid[0], reqs.phase_fractions, reqs.phase_indicators
    )
    phase_indicators_y = map_to_phase_indicators(
        reqs.meshgrid[1], reqs.phase_fractions, reqs.phase_indicators
    )
    integrand = (phase_indicators_x - reqs.mean_indicator_field) * (phase_indicators_y - reqs.mean_indicator_field)
    integrand /= reqs.var_indicator_field
    integrand *= gaussian_normalization * gaussian_exponent

    integral_y = trapezoid(integrand, reqs.grid, axis=1)
    implied_autocorrelation = trapezoid(integral_y, reqs.grid)
    return implied_autocorrelation


def optimization_objective(
    gaussian_autocorr: np.ndarray,
    target_autocorr: float,
    int_reqs: _IntegrationRequisites,
    eps: float
) -> float:
    """
    Optimization objective function that is passed to scipy's optimize method.

    The objective function first computes the implied phase indicator autocorrelation
    function through translating a Gaussian random field utilizing numerical integration.
    The objective is to minimize the deviation of the target phase indicator autocorrelation
    and the one obtained after translating the Gaussian random field.
    """
    implied_autocorr = implied_phase_indicator_autocorrelation(
        gaussian_autocorr[0], int_reqs, eps
    )
    return abs(implied_autocorr - target_autocorr)


def nearest_gaussian_autocorrelation(
    target_autocorr: np.ndarray,
    phase_fractions: np.ndarray,
    phase_indicators: np.ndarray,
    opt_settings: OptimizationSettings | None = None,
    int_settings: NumericalIntegrationSettings | None = None,
    nearcorr_settings: NearestCorrelationMatrixSettings | None = None
):
    """
    Find the underlying Gaussian autocorrelation matrix whose translation-process
    autocorrelation best matches a target (generally non-Gaussian) phase-indicator
    autocorrelation function, then project it onto the nearest valid correlation matrix.
    """
    opt_settings = opt_settings or OptimizationSettings()
    int_settings = int_settings or NumericalIntegrationSettings()
    nearcorr_settings = nearcorr_settings or NearestCorrelationMatrixSettings()

    n_grid = len(target_autocorr)
    grid = np.arange(n_grid)
    distances = np.abs(grid[:, np.newaxis] - grid[np.newaxis, :])

    int_reqs = _IntegrationRequisites(
        int_settings, phase_fractions=phase_fractions, phase_indicators=phase_indicators
    )
    eps = np.finfo(target_autocorr.dtype).eps
    autocorr_bounds = Bounds(lb=0, ub=1) 

    gaussian_autocorr = np.zeros_like(target_autocorr)
    for i in range(n_grid):
        if i == 0:
            gaussian_autocorr[i] = 1.
            continue
        
        r0 = [target_autocorr[i]]
        res = minimize(
            optimization_objective, r0,
            args=(target_autocorr[i], int_reqs, eps),
            bounds=autocorr_bounds,
            method=opt_settings.method,
            tol=opt_settings.tol,
            options=opt_settings.options
        )

        if not res.success:
            logger.warning(
                "Optimizer did not converge at lag %d (target=%.4g): %s",
                i, target_autocorr[i], res.message,
            )
        logger.debug(
            "lag %3d: target=%.4g -> gaussian_autocorr=%.4g (residual=%.2e)",
            i, target_autocorr[i], res.x[0], res.fun,
        )

        gaussian_autocorr[i] = res.x[0]

    gaussian_autocorr_matrix = gaussian_autocorr[distances]
    nearest_gaussian_autocorr = nearcorr(gaussian_autocorr_matrix, nearcorr_settings)
    return nearest_gaussian_autocorr


if __name__=="__main__":
    PHASE_FRACTIONS = np.array([0.3, 0.7])
    PHASE_INDICATORS = np.array([0.0, 1.0])
    
    
    def _make_reqs(int_settings=None):
        int_settings = int_settings or NumericalIntegrationSettings()
        return _IntegrationRequisites(int_settings, PHASE_FRACTIONS, PHASE_INDICATORS)

    reqs = _make_reqs()
    eps = np.finfo(float).eps
    implied = implied_phase_indicator_autocorrelation(0.0, reqs, eps)

    print(implied)