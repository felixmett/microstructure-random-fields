from dataclasses import dataclass
import logging

import numpy as np
from scipy.stats import norm
from scipy.integrate import trapezoid

logger = logging.getLogger(__name__)

STANDARD_NORMAL = norm(loc=0, scale=1)


@dataclass(frozen=True)
class IntegrationRequisites:
    grid: np.ndarray
    meshgrid: tuple[np.ndarray, np.ndarray]
    phase_fractions: np.ndarray
    phase_indicators: np.ndarray
    mean_indicator_field: float
    var_indicator_field: float
    eps: float

    def __init__(
        self,
        lower_bound: float,
        upper_bound: float,
        n_integration_grid: int,
        phase_fractions: np.ndarray,
        phase_indicators: np.ndarray,
        eps: float
    ):
        grid = np.linspace(lower_bound, upper_bound, n_integration_grid)
        meshgrid = np.meshgrid(grid, grid)
        mean_indicator_field = np.sum(phase_indicators * phase_fractions)
        var_indicator_field = np.sum(((phase_indicators - mean_indicator_field) ** 2) * phase_fractions)

        super().__setattr__('grid', grid)
        super().__setattr__('meshgrid', meshgrid)
        super().__setattr__('phase_fractions', phase_fractions)
        super().__setattr__('phase_indicators', phase_indicators)
        super().__setattr__('mean_indicator_field', mean_indicator_field)
        super().__setattr__('var_indicator_field', var_indicator_field)
        super().__setattr__('eps', eps)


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