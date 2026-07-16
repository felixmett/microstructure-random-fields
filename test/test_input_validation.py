import numpy as np
import pytest
from scipy.stats import norm

from randomstructures.input_validation import validate_inputs


def _valid_kwargs():
    return dict(
        dim=2,
        autocorrelations=np.array([1.0, 0.6, 0.36, 0.216]),
        mixture_distributions=[norm(loc=0, scale=1), norm(loc=5, scale=1)],
        phase_fractions=[0.4, 0.6],
        phase_indicators=[0.0, 1.0],
    )


def test_validate_inputs_normalizes_types():
    autocorrelations, mixture_distributions, phase_fractions, phase_indicators = validate_inputs(
        **_valid_kwargs()
    )

    assert isinstance(autocorrelations, list) and len(autocorrelations) == 1
    assert isinstance(mixture_distributions, list) and len(mixture_distributions) == 2
    assert isinstance(phase_fractions, np.ndarray)
    assert isinstance(phase_indicators, np.ndarray)
    assert np.allclose(phase_fractions, [0.4, 0.6])
    assert np.allclose(phase_indicators, [0.0, 1.0])


def test_validate_inputs_accepts_dim_arrays_for_anisotropic_case():
    kwargs = _valid_kwargs()
    kwargs["dim"] = 3
    kwargs["autocorrelations"] = [
        np.array([1.0, 0.6, 0.36, 0.216]),
        np.array([1.0, 0.5, 0.25, 0.125]),
        np.array([1.0, 0.7, 0.49, 0.343]),
    ]
    autocorrelations, *_ = validate_inputs(**kwargs)
    assert len(autocorrelations) == 3


@pytest.mark.parametrize("overrides, expected_exception, match", [
    # dim
    (dict(dim=4), ValueError, "only supports dim in"),
    # autocorrelations: type
    (dict(autocorrelations="not an array"), TypeError, "must be a 1D np.ndarray"),
    (dict(autocorrelations=[np.array([1.0, 0.5]), "not an array"]), TypeError, "must be a 1D np.ndarray"),
    # autocorrelations: dimensionality
    (dict(autocorrelations=np.ones((3, 3))), ValueError, "must be 1D"),
    # autocorrelations: count (neither 1 nor dim)
    (dict(autocorrelations=[np.array([1.0, 0.5]), np.array([1.0, 0.5]), np.array([1.0, 0.5])]),
     ValueError, "must contain 1 array"),
    # autocorrelations: mismatched lengths
    (dict(dim=3, autocorrelations=[
        np.array([1.0, 0.6, 0.36]), np.array([1.0, 0.5, 0.25, 0.125]), np.array([1.0, 0.7, 0.49]),
    ]), ValueError, "must have the same length"),
    # autocorrelations: doesn't start at 1.0
    (dict(autocorrelations=np.array([0.9, 0.5, 0.2, 0.1])), ValueError, "must start at 1.0"),
    # phase params: scalar instead of sequence
    (dict(mixture_distributions=norm(0, 1), phase_fractions=1.0, phase_indicators=1.0),
     TypeError, "must each be given as a sequence"),
    # phase params: mismatched lengths
    (dict(mixture_distributions=[norm(0, 1), norm(5, 1)], phase_fractions=[0.5, 0.3, 0.2],
          phase_indicators=[0.0, 1.0]), ValueError, "must have the same length"),
    # phase params: single phase rejected
    (dict(mixture_distributions=[norm(0, 1)], phase_fractions=[1.0], phase_indicators=[1.0]),
     ValueError, "At least 2 phases"),
    # mixture_distributions: not frozen scipy distributions
    (dict(mixture_distributions=[norm, norm(5, 1)]), TypeError, "must be frozen continuous SciPy distributions"),
    # phase_fractions: doesn't sum to 1
    (dict(phase_fractions=[0.4, 0.4]), ValueError, "must be floats between 0 and 1 that sum to 1"),
    # phase_fractions: out of [0, 1]
    (dict(phase_fractions=[-0.1, 1.1]), ValueError, "must be floats between 0 and 1 that sum to 1"),
    # phase_indicators: not convertible to float
    (dict(phase_indicators=["a", "b"]), ValueError, "must be convertible to float"),
])
def test_validate_inputs_rejects_invalid_input(overrides, expected_exception, match):
    kwargs = _valid_kwargs()
    kwargs.update(overrides)
    with pytest.raises(expected_exception, match=match):
        validate_inputs(**kwargs)