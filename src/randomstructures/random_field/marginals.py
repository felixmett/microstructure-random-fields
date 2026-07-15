import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats._distn_infrastructure import rv_continuous_frozen


def _build_inverse_cdf(
    phase_fractions: np.ndarray,
    mixture_distributions: list[rv_continuous_frozen],
    n_samples: int
) -> PchipInterpolator:
    """
    Construct inverse CDF to marginal mixture distribution.

    Starts by drawing samples of the mixture components with weights
    specified by `phase_fractions` and then constructs an empirical
    CDF using the mixture samples. Subsequently fits a monotone cubic
    interpolant `PchipInterpolator` to approximate the inverse CDF.    
    """
    phase_samples = np.random.choice(
        len(phase_fractions), size=n_samples, p=phase_fractions
    )

    mixture_model_samples = np.zeros(n_samples)
    for (phase, dist) in enumerate(mixture_distributions):
        in_phase = (phase_samples == phase)
        mixture_model_samples[in_phase] = dist.rvs(size=in_phase.sum())

    sorted_mixture_samples = np.sort(mixture_model_samples)
    cdf_vals = np.linspace(0, 1, n_samples, endpoint=False)
    return PchipInterpolator(cdf_vals, sorted_mixture_samples)