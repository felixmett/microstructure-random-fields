from collections.abc import Sequence

import numpy as np
from scipy.stats._distn_infrastructure import rv_continuous_frozen


class Generator:
    def __init__(self):
        pass

    def fit(self):
        pass

    @staticmethod
    def _validate_inputs(
        dim: int, 
        autocorrelations: np.ndarray | Sequence[np.ndarray], 
        mixture_distributions: rv_continuous_frozen | Sequence[rv_continuous_frozen], 
        phase_fractions: float | Sequence[float], 
        phase_indicators: float | Sequence[float]
    ) -> tuple[Sequence[Callable], Sequence[rv_continuous_frozen], Sequence, Sequence]:
        if not (dim == 2 or dim == 3):
            raise ValueError(f"Random field generator only supports dim in {{2, 3}}, got {dim}.")

        # Check phase indicator autocorrelation function(s)
        # Values between 0 and 1
        # len is equal, since only square/cubic grids are supported

        # Check given phase-indicator autocorrelation function/s
        if isinstance(acfs, Sequence):
            if not all(callable(acf) for acf in acfs):
                raise TypeError("All elements in the phase-indicator autocorrelation functions list must be callable.")
            if len(acfs) != 1 and len(acfs) != dim:
                raise ValueError(
                    f"List of phase-indicator autocorrelation functions must be length 1 or equal to the number of dimensions ({dim})."
                )
        else:
            if not callable(acfs):
                raise TypeError("Phase-indicator autocorrelation function must be a callable or a list of callables.")
            acfs = [acfs]
        
        # Check consistency and values of mixture distribution elements, volume fractions and indicator function values
        is_seq_md = isinstance(mixture_dists, Sequence)
        is_seq_vf = isinstance(volume_fracs, Sequence)
        is_seq_iv = isinstance(indicator_values, Sequence)

        if len({is_seq_md, is_seq_vf, is_seq_iv}) != 1:
            raise TypeError("Mixture distributions, volume fractions, and indicator values must either all be sequences or all be scalars.")

        if not is_seq_md:
            mixture_dists = [mixture_dists]
            volume_fracs = [volume_fracs]
            indicator_values = [indicator_values]

        if not (len(mixture_dists) == len(volume_fracs) == len(indicator_values)):
            raise ValueError("Mixture distributions, volume fractions, and indicator values must have the same length.")

        if not all(isinstance(d, rv_continuous_frozen) for d in mixture_dists):
            raise TypeError("All elements in mixture distributions must be frozen continuous SciPy distributions.")

        if not (all(isinstance(f, float) and 0 <= f <= 1 for f in volume_fracs) and abs(sum(volume_fracs) - 1.0) < 1e-8):
            raise ValueError("All elements in volume fractions must be floats between 0 and 1, and sum to 1.")

        try:
            indicator_values = [float(val) for val in indicator_values]
        except ValueError as e:
            raise ValueError("All indicator values must be convertible to float.") from e
        
        return acfs, mixture_dists, volume_fracs, indicator_values