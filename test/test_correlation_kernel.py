import numpy as np
import pytest

from randomstructures.correlation.kernels import (
    _check_lags,
    gaussian_autocorrelation,
    exponential_autocorrelation,
    matern_autocorrelation,
    rational_quadratic_autocorrelation
)


def test__check_lags():
    # Scalar case
    assert _check_lags(1) == 1
    assert _check_lags(1.0) == 1.0

    # Array case
    lags = np.array([0.0, 1.0, 2.0])
    assert np.array_equal(_check_lags(lags), lags)

    # Throws ValueError
    with pytest.raises(ValueError, match="evaluate correlation function at lag smaller than 0"):
        _check_lags(-1)
    
    with pytest.raises(ValueError, match="evaluate correlation function at lag smaller than 0"):
        _check_lags(-1.0)

    with pytest.raises(ValueError, match="evaluate correlation function at lag smaller than 0"):
        _check_lags(lags - 1)


@pytest.mark.parametrize(
    "kernel",
    [
        gaussian_autocorrelation(2.0),
        exponential_autocorrelation(2.0),
        matern_autocorrelation(2.0, 1.5),
        rational_quadratic_autocorrelation(2.0, 0.5),
    ],
)
# Warning comes from matern_autocorrelation and is handled in correlation/kernels.py already
@pytest.mark.filterwarnings("ignore:invalid value encountered in scalar multiply")
def test_autocorrelation_at_zero(kernel):
    assert np.isclose(kernel(0.0), 1.0)


@pytest.mark.parametrize(
    "kernel",
    [
        gaussian_autocorrelation(1.0),
        exponential_autocorrelation(1.0),
        matern_autocorrelation(1.0, 2.5),
        rational_quadratic_autocorrelation(1.0, 0.25),
    ],
)
# Warning comes from matern_autocorrelation and is handled in correlation/kernels.py already
@pytest.mark.filterwarnings("ignore:invalid value encountered in multiply")
def test_autocorrelation_range(kernel):
    lags = np.linspace(0, 5, 100)
    corr = kernel(lags)

    assert np.all(corr <= 1)
    assert np.all(corr >= 0)