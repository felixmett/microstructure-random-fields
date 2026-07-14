import numpy as np
import pytest
from scipy.stats import norm

from stochastic_material.random_field.marginals import _build_inverse_cdf


def test_single_phase_matches_known_distribution_quantiles():
    dist = norm(loc=0.0, scale=1.0)
    icdf = _build_inverse_cdf(np.array([1.0]), [dist], n_samples=500_000)
 
    quantiles = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    expected = dist.ppf(quantiles)
    actual = icdf(quantiles)
 
    assert np.allclose(expected, actual, atol=1e-1)
 
 
def test_two_phase_mixture_means():
    phase_fractions = np.array([0.3, 0.7])
    dists = [norm(loc=-10, scale=0.1), norm(loc=10, scale=0.1)]
    icdf = _build_inverse_cdf(phase_fractions, dists, n_samples=500_000)
    
    assert icdf(0.15) == pytest.approx(-10, abs=1e-2)
    assert icdf(0.65) == pytest.approx(10, abs=1e-2)