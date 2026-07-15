import numpy as np
import pytest
from scipy.stats import norm

from randomstructures import (
    RandomFieldGenerator,
    NearestCorrelationMatrixSettings,
    NumericalIntegrationSettings,
    OptimizationSettings
)
from randomstructures.correlation import (
    gaussian_autocorrelation,
    exponential_autocorrelation,
    matern_autocorrelation
)


def test_default_random_field_generator_isotropic():
    n = 5
    lags = np.arange(n)
    target_corr = gaussian_autocorrelation(2.0)(lags)

    phase_fractions = [0.3, 0.7]
    phase_indicators = [0.0, 1.0]
    mixture_dists = [norm(10, 5), norm(50, 15)]

    for dim in (2, 3):
        generator = RandomFieldGenerator(
            dim, target_corr, mixture_dists,
            phase_fractions, phase_indicators
        )
        generator.fit()
        realization = generator.generate()
        assert realization.property_field.shape == dim * (n,)
        assert realization.microstructure.shape == dim * (n,)


# Warning comes from matern_autocorrelation and is handled in correlation/kernels.py already
@pytest.mark.filterwarnings("ignore:invalid value encountered in multiply")
def test_default_random_field_generator_anisotropic():
    n = 5
    lags = np.arange(n)
    target_corr = [
        gaussian_autocorrelation(2.0)(lags),
        exponential_autocorrelation(2.0)(lags),
        matern_autocorrelation(1.0, 1.5)(lags)
    ]

    phase_fractions = [0.3, 0.7]
    phase_indicators = [0.0, 1.0]
    mixture_dists = [norm(10, 5), norm(50, 15)]

    for dim in (2, 3):
        generator = RandomFieldGenerator(
            dim, target_corr[:dim], mixture_dists,
            phase_fractions, phase_indicators
        )
        generator.fit()
        realization = generator.generate()
        assert realization.property_field.shape == dim * (n,)
        assert realization.microstructure.shape == dim * (n,)


def test_random_field_generator_settings_isotropic():
    n = 5
    lags = np.arange(n)
    target_corr = gaussian_autocorrelation(2.0)(lags)

    phase_fractions = [0.3, 0.7]
    phase_indicators = [0.0, 1.0]
    mixture_dists = [norm(10, 5), norm(50, 15)]

    icdf_n_samples = 200_000
    int_settings = NumericalIntegrationSettings(n_integration_points=64)
    opt_settings = OptimizationSettings(tol=1e-10)
    nearcorr_settings = NearestCorrelationMatrixSettings(max_iterations=50)

    for dim in (2, 3):
        generator = RandomFieldGenerator(
            dim, target_corr, mixture_dists,
            phase_fractions, phase_indicators
        )
        generator.fit(
            icdf_n_samples, opt_settings,
            int_settings, nearcorr_settings
        )
        realization = generator.generate()
        assert realization.property_field.shape == dim * (n,)
        assert realization.microstructure.shape == dim * (n,)


# Warning comes from matern_autocorrelation and is handled in correlation/kernels.py already
@pytest.mark.filterwarnings("ignore:invalid value encountered in multiply")
def test_random_field_generator_settings_anisotropic():
    n = 5
    lags = np.arange(n)
    target_corr = [
        gaussian_autocorrelation(2.0)(lags),
        exponential_autocorrelation(2.0)(lags),
        matern_autocorrelation(1.0, 1.5)(lags)
    ]

    phase_fractions = [0.3, 0.7]
    phase_indicators = [0.0, 1.0]
    mixture_dists = [norm(10, 5), norm(50, 15)]

    icdf_n_samples = 200_000
    int_settings = NumericalIntegrationSettings(n_integration_points=64)
    opt_settings = OptimizationSettings(tol=1e-10)
    nearcorr_settings = NearestCorrelationMatrixSettings(max_iterations=50)

    for dim in (2, 3):
        generator = RandomFieldGenerator(
            dim, target_corr[:dim], mixture_dists,
            phase_fractions, phase_indicators
        )
        generator.fit(
            icdf_n_samples, opt_settings,
            int_settings, nearcorr_settings
        )
        realization = generator.generate()
        assert realization.property_field.shape == dim * (n,)
        assert realization.microstructure.shape == dim * (n,)


