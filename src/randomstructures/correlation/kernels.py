import numpy as np
from scipy.special import gamma, kv


def _check_lags(
    lag: int | float | np.ndarray
) -> int | float | np.ndarray:
    """
    Check if lag is strictly positive.

    If lag >= 0, return lag unchanged.
    if lag < 0, raise ValueError.
    """
    lag_as_array = np.array(lag)
    if np.any(lag_as_array < 0):
        raise ValueError("Requested to evaluate correlation function at lag smaller than 0.")

    return lag
    

def gaussian_autocorrelation(l: float):
    """
    Construct a Gaussian autocorrelation function.

    The returned callable evaluates
        R(h) = exp(-(h/l)^2),
    where `h` denotes the lag and `l` is the correlation length.

    Parameters
    ----------
    l : float
        Positive correlation length.

    Returns
    -------
    callable
        Function mapping non-negative lag values to autocorrelation values.
    """
    if l <= 0.0:
        raise ValueError(f"Correlation length must be greater than 0, got {l}.")
    return lambda lag: np.exp(-np.square(_check_lags(lag) / l))


def exponential_autocorrelation(l: float):
    """
    Construct an exponential autocorrelation function.

    The returned callable evaluates
        R(h) = exp(-h/l),
    where `h` denotes the lag and `l` is the correlation length.

    Parameters
    ----------
    l : float
        Positive correlation length.

    Returns
    -------
    callable
        Function mapping non-negative lag values to autocorrelation values.
    """
    if l <= 0.0:
        raise ValueError(f"Correlation length must be greater than 0, got {l}.")
    return lambda lag: np.exp(-np.abs(_check_lags(lag)) / l)


def _evaluate_matern_kernel(
    lag: int | float | np.ndarray,
    fact1: float,
    fact2: float,
    nu: float
) -> float | np.ndarray:
    """
    Evaluate Matérn correlation kernel and handle 0 * inf case occuring at x=0
    """
    lag = fact1 * np.power(fact2 * np.abs(lag), nu) * kv(nu, fact2 * np.abs(lag))
    return np.where(np.isnan(lag), 1.0, lag)


def matern_autocorrelation(l: float, nu: float):
    """
    Construct a Matérn autocorrelation function.

    The smoothness of the correlation is controlled by `nu`. Larger values
    produce smoother realizations. The returned function satisfies R(0) = 1.

    Parameters
    ----------
    l : float
        Positive correlation length.
    nu : float
        Matérn smoothness parameter.

    Returns
    -------
    callable
        Function mapping non-negative lag values to autocorrelation values.
    """
    if l <= 0.0:
        raise ValueError(f"Correlation length must be greater than 0, got {l}.")
    fact1 = np.power(2, (1 - nu)) / gamma(nu)
    fact2 = np.sqrt(2 * nu) / l
    return lambda lag: _evaluate_matern_kernel(_check_lags(lag), fact1, fact2, nu)


def rational_quadratic_autocorrelation(l: float, alpha: float):
    """
    Construct a rational quadratic autocorrelation function.

    The returned callable evaluates
        R(h) = (1 + h^2 / (2*alpha*l^2))^(-alpha),
    where `h` denotes the lag, `l` is the correlation length, and `alpha`
    is the shape parameter.

    Parameters
    ----------
    l : float
        Positive correlation length.
    alpha : float
        Rational quadratic shape parameter.

    Returns
    -------
    callable
        Function mapping non-negative lag values to autocorrelation values.
    """
    if l <= 0.0:
        raise ValueError(f"Correlation length must be greater than 0, got {l}.")
    return lambda lag: np.power(1 + (np.square(_check_lags(lag)) / (2*alpha*l**2)), -alpha)