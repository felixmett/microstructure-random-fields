import numpy as np
import pytest
from stochastic_material.random_field.translation_process import map_to_phase_indicators


@pytest.mark.parametrize(
    "z, expected_phase",
    [
        (-2.0, 0.0),
        (-0.5, 0.0),
        (0.5, 1.0),
        (2.0, 1.0)
    ]
)


def test_two_phase_split(z, expected_phase):
    result = map_to_phase_indicators(
        np.array([z]), np.array([0.5, 0.5]), np.array([0.0, 1.0])
    )
    assert result[0] == expected_phase


def test_output_only_contains_phase_indicators():
    rng = np.random.default_rng(1)
    z = rng.standard_normal(200)
    phase_indicators = np.array([-1.0, 0.0, 5.0])
    result = map_to_phase_indicators(z, np.array([0.25, 0.25, 0.5]), phase_indicators)
    assert set(np.unique(result)) <= set(phase_indicators)