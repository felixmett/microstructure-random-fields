import numpy as np
from scipy.stats import norm


STANDARD_NORMAL = norm(loc=0, scale=1)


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


def implied_phase_indicator_autocorrelation():
    pass


# nearest gaussian acf
def nearest_gaussian_autocorrelation():
    pass


if __name__ == "__main__":
    a = 0