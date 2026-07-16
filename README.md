[![Build Status](https://github.com/felixmett/microstructure-random-fields/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/felixmett/microstructure-random-fields/actions/workflows/ci.yml?query=branch%3Amaster)

This project is a Python implementation of the mixture random field method proposed by Gao et al. [1] for stochastic
reconstruction of multiphase heterogeneous material property fields.

## Installation

The package can be installed from source:

```bash
git clone https://github.com/felixmett/microstructure-random-fields.git <repository-path>
cd <repository-path>
pip install .
```

## Example

Two demo scripts are provided to demonstrate the workflow:

- [`demo/three_phase_microstructure.py`](demo/three_phase_microstructure.py) demonstrates the generation of a 3D multiphase random field with prescribed phase fractions, phase-specific property distributions, and a target phase indicator autocorrelation function.
- [`demo/validate_target_statistics.py`](demo/validate_target_statistics.py) demonstrates validation of generated realizations by comparing extracted statistics against the prescribed statistical descriptors.


The following example demonstrates the generation workflow.

First, we define the phase volume fractions, the indicator values used to represent the microstructure, and the material property distributions associated with each phase:

```python
from scipy.stats import norm, lognorm, uniform

phase_fractions = [0.2, 0.5, 0.3]
phase_indicators = [0, 0.5, 1]
mixture_dists = [
    norm(loc=212, scale=np.sqrt(10)),
    lognorm(s=0.013748, scale=np.exp(5.4380)),
    uniform(loc=240, scale=10),
]
```

Next, we prescribe the target autocorrelation function of the phase indicator field:

```python
from randomstructures.correlations import exponential_autocorrelation

lags = np.arange(128)
target_autocorr = exponential_autocorrelation(10.0)(lags)
```

Finally, we construct and fit the random field generator before generating a realization:

```python
from randomstructures import RandomFieldGenerator, NearestCorrelationMatrixSettings

generator = RandomFieldGenerator(
    dim=3,
    autocorrelations=target_autocorr,
    mixture_distributions=mixture_dists,
    phase_fractions=phase_fractions,
    phase_indicators=phase_indicators,
)

generator.fit(
    nearcorr_settings=NearestCorrelationMatrixSettings(
        max_iterations=500
    )
)

realization = generator.generate()
```

The generated realization contains both the material property field and the corresponding microstructure:

<p align="center">
    <img src="demo/img/property_field_realization.svg" width="45%">
    <img src="demo/img/microstructure_realization.svg" width="45%">
</p>

### Validation

The generated fields are validated by comparing statistics extracted from multiple realizations against the prescribed statistical descriptors. The empirical CDF agrees with the target marginal property distribution, while the empirical phase indicator autocorrelation reproduces the prescribed spatial correlation behavior up to expected sampling variability.

<p align="center">
    <img src="demo/img/CDF_comparison.svg" width="45%">
    <img src="demo/img/autocorrelation_comparison.svg" width="45%">
</p>


## References
[1] Y. Gao, Y. Jiao and Y. Liu, Ultra-efficient reconstruction of 3D microstructure and distribution of properties
of random heterogeneous materials containing multiple phases, Acta Mater. 204 (2021) 116526,
https://doi.org/10.1016/j.actamat.2020.116526.