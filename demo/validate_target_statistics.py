import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, lognorm, uniform, ecdf

from randomstructures import (
    RandomFieldGenerator,
    NearestCorrelationMatrixSettings
)
from randomstructures.correlation import exponential_autocorrelation


def evaluate_mixture_cdf(x, weights, mixture_dists):
    cdf = np.zeros_like(x)
    for weight, dist in zip(weights, mixture_dists):
        cdf += weight * dist.cdf(x)
    return cdf


def axis_phase_indicator_autocorrelation(fields, dim, axis):
    """
    Compute a Monte Carlo estimate of the spatial autocorrelation over
    a collection of sampled microstructures given in `fields` for a 
    given axis `axis`. This corresponds to the phase indicator
    autocorrelation function.
    `fields` is assumed to be of shape (n_realizations,) + (n,) * dim.
    Returns shape (n,).
    """
    n_samples, n_lags = fields.shape[:2]
    n_lags = fields.shape[-1]

    samples = np.moveaxis(fields, axis + 1, 1)
    mu = samples.mean(axis=0, keepdims=True)
    centered_samples = fields - mu

    cov = np.zeros(n_lags)
    for lag in range(n_lags):
        valid_samples = centered_samples[:, :n_lags-lag]
        lag_apart_samples = centered_samples[:, lag:]
        prod = valid_samples * lag_apart_samples
        cov[lag] = prod.mean()

    return cov / cov[0]


if __name__=="__main__":
    # Specify the number of generated random fields
    # WARNING: Large numbers can lead to significant computation
    # time and memory consumption 
    # (displayed demo figures have been generated with n=50)
    n = 10

    # Use the same settings as in three_phase_microstructure.py
    phase_fractions = [0.2, 0.5, 0.3]
    phase_indicators = [0, 0.5, 1]
    mixture_dists = [
            norm(loc=212, scale=np.sqrt(10)), 
            lognorm(s=0.013748, scale=np.exp(5.4380)), 
            uniform(loc=240, scale=10)
        ]
    
    lags = np.arange(128)
    target_autocorr = exponential_autocorrelation(10.0)(lags)

    generator = RandomFieldGenerator(
            dim=3, 
            autocorrelations=target_autocorr,
            mixture_distributions=mixture_dists,
            phase_fractions=phase_fractions, 
            phase_indicators=phase_indicators
        )

    nearcorr_settings = NearestCorrelationMatrixSettings(
        max_iterations=500
    )
    generator.fit(nearcorr_settings=nearcorr_settings)

    # Generate n realizations
    realizations = [generator.generate() for _ in range(n)]

    # Compare histogram of property field values matches prescribed
    # mixture model
    property_samples = np.stack(
        [
            # Slice realizations to decrease memory
            realization.property_field[::8, ::8, ::8].ravel() 
            for realization in realizations
        ]
    ).ravel()
    estimated_cdf = ecdf(property_samples)
    x_vals = np.linspace(
        property_samples.min(),
        property_samples.max(),
        200
    )
    target_cdf = evaluate_mixture_cdf(
        x_vals, phase_fractions, mixture_dists
    )
    
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(
        x_vals, target_cdf, 
        linestyle="dashed",
        linewidth=3,
        label="Target CDF"
    )
    estimated_cdf.cdf.plot(ax, label="Sample CDF")
    ax.set_xlim([property_samples.min(), property_samples.max()])
    ax.set_ylim([0, 1])
    ax.set_xlabel("Material property")
    ax.set_ylabel("CDF")
    ax.legend(loc="best")
    plt.show()

    # Compare target phase indicator autocorrelation and phase
    # indicator autocorrelation of generated microstructures
    microstructures = np.stack(
        [realization.microstructure for realization in realizations]
    )
    empirical_autocorr = axis_phase_indicator_autocorrelation(
        microstructures, dim=3, axis=0
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(
        lags, target_autocorr,
        linestyle="dashed",
        linewidth=3,
        label="Target autocorrelation"
    )
    ax.plot(lags, empirical_autocorr, label="Sample autocorrelation")
    ax.set_xlim([lags.min(), lags.max()])
    ax.set_ylim([0, 1])
    ax.set_xlabel("Lags")
    ax.set_ylabel("Phase indicator autocorrelation")
    ax.legend(loc="best")
    plt.show()