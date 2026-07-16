import numpy as np
from scipy.stats import norm, lognorm, uniform

from randomstructures import (
    RandomFieldGenerator,
    NearestCorrelationMatrixSettings
)
from randomstructures.correlation import exponential_autocorrelation


import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np


def plot_volume(volume, figsize=(5, 5), colorbar=False):
    nx, ny, nz = volume.shape
    normalizer = Normalize(vmin=volume.min(), vmax=volume.max())
    normalized_volume = normalizer(volume)
    X, Y, Z = np.meshgrid(
        np.arange(nx),
        np.arange(ny),
        -np.arange(nz)
    )

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    ax.contourf(
        X[:, :, 0], Y[:, :, 0], normalized_volume[:, :, 0], 
        zdir='z', offset=0
    )
    ax.contourf(
        X[0, :, :], normalized_volume[0, :, :], Z[0, :, :], 
        zdir='y', offset=0
    )
    ax.contourf(
        normalized_volume[:, -1, :], Y[:, -1, :], Z[:, -1, :], 
        zdir='x', offset=X.max()
    )

    if colorbar:
        sm = ScalarMappable(norm=normalizer, cmap="viridis")
        fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.1)

    ax.set_axis_off()
    ax.view_init(15, -20, 0)
    plt.tight_layout()
    plt.show()
    return


def evaluate_mixture_pdf(x, weights, mixture_dists):
    pdf = np.zeros_like(x)
    for weight, dist in zip(weights, mixture_dists):
        pdf += weight * dist.pdf(x)
    return pdf


if __name__=="__main__":
    # Start by defining phase volume fractions, phase indicator values
    # and property distributions for each material phase
    phase_fractions = [0.2, 0.5, 0.3]
    phase_indicators = [0, 0.5, 1]
    mixture_dists = [
            norm(loc=212, scale=np.sqrt(10)), 
            lognorm(s=0.013748, scale=np.exp(5.4380)), 
            uniform(loc=240, scale=10)
        ]
    
    # Build target phase indicator autocorrelation function. Here we
    # prescribe an isotropic exponential autocorrelation
    lags = np.arange(128)
    target_autocorr = exponential_autocorrelation(10.0)(lags)

    # Create a 3D RandomFieldGenerator object
    generator = RandomFieldGenerator(
            dim=3, 
            autocorrelations=target_autocorr,
            mixture_distributions=mixture_dists,
            phase_fractions=phase_fractions, 
            phase_indicators=phase_indicators
        )

    # Fit the generator through determining the translation function
    # from a standard Gaussian marginal distribution to the mixture 
    # distribution and a Gaussian autocorrelation function that
    # reproduces the target phase indicator autocorrelation after
    # translation
    nearcorr_settings = NearestCorrelationMatrixSettings(
        max_iterations=500
    )
    generator.fit(nearcorr_settings=nearcorr_settings)

    realization = generator.generate()
    plot_volume(realization.property_field, colorbar=True)
    plot_volume(realization.microstructure)
