"""Lopsided but well-resolved bilayers: real profiles from two Gram-negative outer
membranes (AGA049 Position_9_2 and Position_11, 1 nm/px), whose leaflets differ about
2x in density (the LPS leaflet is the dense one).

Each surface contributes its whole-surface average profile and 150 random triangles'
neighborhood-averaged profiles, exactly as the pipeline builds them: 25 nm with
alignment (refinement centering) and 12 nm without (thickness). The fixture stores
the raw averages before normalization, so each test hands a triangle its own profile
as its only neighbor and the pipeline's own neighborhood_profile normalizes it.
tests/data/make_unbalanced_bilayer_fixture.py rebuilds it from the tomograms.

The reference bilayer midpoint of each surface was fitted with the leaflet gate lowered
(R^2 0.97 and 0.99), and a triangle's true center is taken as that midpoint plus its
cross-correlation shift against the surface average: on the triangles the dual fit
resolves, this agrees with the dual center to ~0.1 nm.
"""
import os

import numpy as np
import pytest

from surface_morphometrics import _thickness_worker as tw

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "unbalanced_bilayer_profiles.npz")
SURFACES = ["pos9", "pos11"]


@pytest.fixture(scope="module")
def data():
    return np.load(FIXTURE)


def _global(data, tag):
    return tw.normalize_profile(data[f"{tag}_global"].astype(float))


def _prior(data, tag):
    """The prior exactly as refine_mesh and measure_thickness build it."""
    gp = _global(data, tag)
    g = tw.fit_global_bilayer(gp, data["x"])
    return g.as_prior(gp, data["x"]) if g is not None and g.accepted else None


def _as_own_neighbors(data, profiles, prior):
    n = len(profiles)
    tw.init_worker(profiles.astype(float), np.zeros((n, 1)), np.arange(n)[:, None],
                   data["x"], global_fit_params=prior)
    return range(n)


@pytest.mark.parametrize("tag", SURFACES)
def test_fixture_is_a_lopsided_resolved_bilayer(data, tag):
    x = data["x"]
    a, b = tw.bilayer_window(x, _global(data, tag))
    ratio = tw._leaflet_resolution(a, b)
    assert 0.4 < ratio < 0.6, ratio
    assert 3.5 < float(data[f"{tag}_thickness"]) < 4.5


@pytest.mark.parametrize("tag", SURFACES)
def test_global_average_fits_the_lopsided_bilayer(data, tag):
    # pos11's weaker leaflet is 49% of the stronger one: under the per-triangle gate
    # (0.5) the average would be called a single merged peak and never fitted.
    g = tw.fit_global_bilayer(_global(data, tag), data["x"])
    assert g is not None and g.accepted and g.tier == "resolved"
    assert abs(g.center - float(data[f"{tag}_midpoint"])) < 0.2
    assert abs(g.thickness - float(data[f"{tag}_thickness"])) < 0.2


@pytest.mark.parametrize("tag", SURFACES)
def test_refinement_centers_on_the_bilayer_midpoint(data, tag):
    # A third of these triangles do not resolve their weaker leaflet on their own; a
    # single-Gaussian fallback would center them on the dense leaflet, ~2 nm off.
    x, gp = data["x"], _global(data, tag)
    profiles = data[f"{tag}_r25"]
    results = tw.fit_triangle_chunk_offsets(_as_own_neighbors(data, profiles, _prior(data, tag)))
    offsets = np.array([r[0] for r in results])
    truth = float(data[f"{tag}_midpoint"]) + np.array(
        [tw._xcorr_offset(tw.normalize_profile(p.astype(float)), gp, x) for p in profiles])
    off_center = np.abs(offsets - truth) > 0.7
    assert off_center.mean() < 0.05, f"{off_center.mean():.0%} of triangles centered >0.7 nm off"


@pytest.mark.parametrize("tag", SURFACES)
def test_thickness_is_measured_on_most_triangles(data, tag):
    profiles = data[f"{tag}_r12"]
    thickness = np.array([r[0] for r in tw.fit_triangle_chunk(
        _as_own_neighbors(data, profiles, _prior(data, tag)))], dtype=float)
    assert np.isfinite(thickness).mean() >= 0.7
    assert abs(np.nanmedian(thickness) - float(data[f"{tag}_thickness"])) < 0.5


# A single peak plus neighboring density (protein, an adjacent membrane) can pass the
# lowered leaflet gate. These all did before the lopsided-bilayer checks (thickness,
# leaflet width, a dip between leaflets) and none did under the default 0.5 gate.
X = np.arange(-10, 10.0001, 0.25)
FALSE_BILAYERS = [  # (peak width, neighbor width, separation, neighbor height)
    (1.5, 1.0, 4, 0.4),   # dense peak with a narrow neighbor: no dip between them
    (1.5, 2.0, 5, 0.4),
    (1.5, 1.0, 6, 0.3),   # too far apart for a membrane
    (2.0, 1.0, 5, 0.3),   # broad merged peak: leaflets read too wide
    (2.0, 2.0, 6, 0.3),
    (1.5, 3.0, 6, 0.4),
]


def _peak_plus_neighbor(peak_w, nbr_w, sep, height):
    density = (tw._monogaussian(X, 1.0, 0.0, peak_w)
               + tw._monogaussian(X, height, sep, nbr_w))
    return tw.normalize_profile(-density)


@pytest.mark.parametrize("peak_w,nbr_w,sep,height", FALSE_BILAYERS)
def test_peak_plus_neighbor_is_not_a_lopsided_bilayer(peak_w, nbr_w, sep, height):
    fit = tw.fit_global_bilayer(_peak_plus_neighbor(peak_w, nbr_w, sep, height), X)
    assert fit is None or not fit.accepted


@pytest.mark.parametrize("peak_w,nbr_w,sep,height", FALSE_BILAYERS)
def test_lowered_triangle_gate_rejects_peak_plus_neighbor(data, peak_w, nbr_w, sep, height):
    # On a lopsided surface the per-triangle gate drops to ~0.25; a neighborhood that is
    # really one peak plus neighboring density must still not count as a bilayer.
    prior = _prior(data, "pos9")
    assert prior.leaflet_gate < 0.3
    profile = _peak_plus_neighbor(peak_w, nbr_w, sep, height)
    a, b = tw.bilayer_window(X, profile)
    fit = tw.fit_bilayer(a, b, prior, expected_center=tw.template_center(profile, X, prior))
    assert fit is None or not fit.accepted or fit.tier != "resolved"
