import numpy as np
import pytest

from stochastic_material.random_field.translation_process import (
    map_to_phase_indicators,
    NumericalIntegrationSettings,
    OptimizationSettings,
    _IntegrationRequisites,
    implied_phase_indicator_autocorrelation,
    nearest_gaussian_autocorrelation,
)


@pytest.mark.parametrize(
    "z, expected_phase",
    [
        (-2.0, 0.0),
        (-0.5, 0.0),
        (0.5, 1.0),
        (2.0, 1.0)
    ]
)


def test_two_phase_split(z, expected_phase):
    result = map_to_phase_indicators(
        np.array([z]), np.array([0.5, 0.5]), np.array([0.0, 1.0])
    )
    assert result[0] == expected_phase


def test_output_only_contains_phase_indicators():
    rng = np.random.default_rng(1)
    z = rng.standard_normal(200)
    phase_indicators = np.array([-1.0, 0.0, 5.0])
    result = map_to_phase_indicators(z, np.array([0.25, 0.25, 0.5]), phase_indicators)
    assert set(np.unique(result)) <= set(phase_indicators)

 
def test_nearest_gaussian_autocorrelation_recovers_known_gaussian_acf():
    # Start from a known, valid Gaussian ACF (exponential decay), push it
    # through the forward map to get the target phase-indicator ACF, then
    # check if nearest_gaussian_autocorrelation recovers the original
    # Gaussian ACF from that target alone.
    phase_fractions = np.array([0.3, 0.7])
    phase_indicators = np.array([0.0, 1.0])

    int_settings = NumericalIntegrationSettings()
    reqs = _IntegrationRequisites(int_settings, phase_fractions, phase_indicators)

    n_grid = 10
    lags = np.arange(n_grid)
    true_gaussian_acf = 0.7 ** lags
    eps = np.finfo(true_gaussian_acf.dtype).eps
   
    target_autocorr = np.array([
        implied_phase_indicator_autocorrelation(r, reqs, eps) for r in true_gaussian_acf
    ])
 
    recovered = nearest_gaussian_autocorrelation(
        target_autocorr, phase_fractions, phase_indicators
    )
 
    test_tol = 1e-12
    
    # Valid correlation matrix.
    assert np.allclose(recovered, recovered.T, atol=test_tol)
    assert np.allclose(np.diag(recovered), 1.0, atol=test_tol)
    assert np.linalg.eigvalsh(recovered).min() > -test_tol
 
    # Recovers the known Gaussian ACF values.
    print(true_gaussian_acf)
    print(recovered[0, :])
    assert np.allclose(recovered[0, :], true_gaussian_acf, atol=test_tol)