"""Tests for the pure fitting helpers in measure_thickness (no pycurv/graph-tool)."""
import numpy as np

from surface_morphometrics import measure_thickness as mt


def test_bilayer_window_spans_the_two_minima():
    from surface_morphometrics._thickness_worker import bilayer_window
    x = np.linspace(-10, 10, 41)
    # two wells: minima near -5 and +5; the window runs between them, trimmed by 2
    y = -np.exp(-(x + 5) ** 2) - np.exp(-(x - 5) ** 2) + 1.0
    a, b = bilayer_window(x, y)
    assert abs(a[0] - (-5 + 2 * 0.5)) < 1.0 and abs(a[-1] - (5 - 3 * 0.5)) < 1.0
    np.testing.assert_array_equal(b, y[np.searchsorted(x, a)])


def test_monogaussian_and_dual_gaussian():
    x = np.linspace(-5, 5, 100)
    assert np.isclose(mt.monogaussian(1.0, 2.0, 1.0, 1.5), 2.0)  # value at center == height
    expected = mt.monogaussian(x, 1, -1, 1) + mt.monogaussian(x, 1, 1, 1) + 0.5
    assert np.allclose(mt.dual_gaussian(x, 1, -1, 1, 1, 1, 1, 0.5), expected)


