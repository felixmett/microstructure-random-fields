import numpy as np
from scipy.special import gamma, kv


def gaussian_correlation(l: float):
    return lambda x: np.exp(-np.square(x/l))

def exponential_correlation(l: float):
    return lambda x: np.exp(-np.abs(x)/l)

def matern_correlation(l: float, nu: float):
    fact1 = np.power(2, (1 - nu)) / gamma(nu)
    fact2 = np.sqrt(2 * nu) / l
    return lambda x: fact1 * np.power(fact2 * np.abs(x), nu) * kv(nu, fact2 * np.abs(x))

def rational_quadratic_correlation(l: float, alpha: float):
    return lambda x: np.power(1 + (np.square(x) / (2*alpha*l**2)), -alpha)