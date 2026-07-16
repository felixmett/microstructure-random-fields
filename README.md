This project is a Python implementation of the mixture random field method proposed by Gao et al. for stochastic
reconstruction of multiphase heterogeneous material property fields.

## Installation

```bash
pip install mypackage
```

## Mathematical background

...

## Example

<p align="center">
  <img src="demo/img/CDF_comparison.svg" width="45%">
  <img src="demo/img/autocorrelation.svg" width="45%">
</p>

(code)
```python
from mypackage import gaussian_autocorrelation

R = gaussian_autocorrelation(1.0)
print(R(0.5))
```

## References
[1] Y. Gao, Y. Jiao and Y. Liu, Ultra-efficient reconstruction of 3D microstructure and distribution of properties
of random heterogeneous materials containing multiple phases, Acta Mater. 204 (2021) 116526,
https://doi.org/10.1016/j.actamat.2020.116526.