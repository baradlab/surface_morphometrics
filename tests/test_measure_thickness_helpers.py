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




def test_width_summary_survives_one_surface_and_unresolved_averages(tmp_path):
    # one tomogram: OMM's average profile did not resolve (NaN), IMM has one surface,
    # ER has none. This used to crash the violin plot at the end of measure_thickness.
    from surface_morphometrics.measure_thickness import write_width_summary
    widths = {"OMM": [float("nan")], "IMM": [3.75], "ER": []}
    write_width_summary(widths, ["OMM", "IMM", "ER"], str(tmp_path))
    rows = (tmp_path / "violin.csv").read_text().splitlines()
    assert rows == ["IMM,3.75"]
    assert (tmp_path / "violin.svg").exists()


def test_width_summary_with_several_surfaces_per_class(tmp_path):
    from surface_morphometrics.measure_thickness import write_width_summary
    widths = {"OMM": [2.9, 3.0, float("nan")], "IMM": [3.7, 3.9]}
    write_width_summary(widths, ["OMM", "IMM"], str(tmp_path))
    rows = (tmp_path / "violin.csv").read_text().splitlines()
    assert rows == ["OMM,2.9,3.0", "IMM,3.7,3.9"]
