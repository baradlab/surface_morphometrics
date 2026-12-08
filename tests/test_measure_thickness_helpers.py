"""Tests for the pure fitting helpers in measure_thickness (no pycurv/graph-tool)."""
import numpy as np

from surface_morphometrics import measure_thickness as mt


def test_find_mins_locates_left_and_right_minima():
    x = np.linspace(-10, 10, 41)
    # two wells: minima near -5 and +5
    y = -np.exp(-(x + 5) ** 2) - np.exp(-(x - 5) ** 2) + 1.0
    left, right, _ = mt.find_mins(y)
    mid = len(y) // 2
    assert left < mid <= right
    assert abs(x[left] - (-5)) < 1.0
    assert abs(x[right] - 5) < 1.0


def test_monogaussian_and_dual_gaussian():
    x = np.linspace(-5, 5, 100)
    assert np.isclose(mt.monogaussian(1.0, 2.0, 1.0, 1.5), 2.0)  # value at center == height
    expected = mt.monogaussian(x, 1, -1, 1) + mt.monogaussian(x, 1, 1, 1) + 0.5
    assert np.allclose(mt.dual_gaussian(x, 1, -1, 1, 1, 1, 1, 0.5), expected)


