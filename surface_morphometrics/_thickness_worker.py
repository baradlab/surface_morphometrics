"""
Worker functions for parallel thickness measurement.

This module is intentionally minimal to avoid importing heavy dependencies
(pycurv, graph_tool) in multiprocessing worker processes.
"""

import numpy as np
from typing import NamedTuple
import scipy.optimize as opt

# Bilayer fit-quality thresholds, shared by the per-triangle and global fits.
R2_THRESHOLD = 0.6
MIN_THICKNESS = 2.0   # nm (minimum accepted peak-to-peak leaflet separation)
MAX_THICKNESS = 7.0   # nm (maximum accepted peak-to-peak leaflet separation)
# A second peak only counts as a real leaflet if it rises at least this fraction
# of the strongest peak's height above the shared solvent baseline. Comparing
# height-above-base (not find_peaks prominence) keeps a merged bilayer's second
# leaflet -- which can have a near-zero saddle and so a tiny prominence -- while
# still rejecting small flanking shoulders (e.g. neighboring protein density).
MIN_LEAFLET_HEIGHT_RATIO = 0.5
# The whole-surface average has far less noise than any neighborhood, so a second peak
# a bilayer thickness away is a real leaflet at a much lower relative height. Lopsided
# bilayers (e.g. a Gram-negative outer membrane, whose LPS leaflet is ~2x denser) sit
# near 0.5 on the average and would otherwise be called a single merged peak.
GLOBAL_LEAFLET_HEIGHT_RATIO = 0.25
# Per-triangle gate when the surface average resolved a bilayer: half the average's own
# leaflet ratio (so a lopsided membrane's noisier neighborhoods still count as resolved),
# capped at MIN_LEAFLET_HEIGHT_RATIO and never below this floor.
MIN_RELATIVE_LEAFLET_GATE = 0.2
# A lower leaflet gate also lets a single peak plus neighboring density (protein, an
# adjacent membrane) through, and from the profile alone the two can look identical.
# So a bilayer whose weaker leaflet is below MIN_LEAFLET_HEIGHT_RATIO must also look
# like a membrane: leaflets no further apart than this, no wider than this (a broad
# merged peak fitted with a flanking density reads wide), and a visible dip between
# them (a resolved bilayer dips; a peak plus shoulder barely does).
MAX_LOPSIDED_THICKNESS = 5.0      # nm
MAX_LOPSIDED_WIDTH = 1.6          # nm (leaflet Gaussian sigma)
MIN_LOPSIDED_SADDLE = 0.15        # dip between leaflets, fraction of the weaker one's height

# "Prior-recovery" tier: when the surface's global average resolves a clean bilayer,
# a triangle whose locally-averaged profile merges into a single peak can still hold a
# real (just blurred) bilayer. Seeded from the global fit, its dual fit is trusted
# only if it is non-degenerate and center-stable -- distinguishing a recovered merged
# bilayer from a genuine single / skewed peak:
MIN_LEAFLET_AMP_RATIO = 0.3       # both leaflets must have comparable amplitude
MAX_CENTER_DISAGREEMENT = 0.7     # nm; dual center must agree with a single-Gaussian fit
PINNED_THICKNESS_EPS = 0.15       # nm above MIN_THICKNESS; reject floor-pinned (fully merged) fits

# Leaflet-width (Gaussian sigma) bounds for the bilayer fit. A fit on the upper bound
# is a blurred profile the model can only match with ever-wider leaflets (it reads
# thick) and is rejected; the lower bound is loose enough that sharp leaflets fit.
MIN_LEAFLET_WIDTH = 0.8           # nm
MAX_LEAFLET_WIDTH = 2.2           # nm
PINNED_WIDTH_EPS = 0.02           # nm below MAX_LEAFLET_WIDTH counts as on the bound


def usable_profile_rows(profiles):
    """Which density profiles are fully inside the tomogram, as a boolean mask.

    ``sample_density`` writes NaN for samples that fall outside the tomogram, so a
    row containing any NaN is a linescan that ran off the edge of the volume. Such a
    profile cannot be fitted, and averaging it into a neighborhood would propagate
    the damage to triangles that are themselves fine -- so every site that averages
    profiles over neighbors filters with this first.
    """
    profiles = np.atleast_2d(profiles)
    return np.all(np.isfinite(profiles), axis=1)


# Sample spacing (nm) the fit bounds were tuned at. Profiles are normalized per nm, then
# expressed on this spacing's scale, so default runs keep their exact values and other
# spacings get peak heights on the same scale (the fit's height bounds are absolute).
REFERENCE_SPACING = 0.25


def sample_spacing(x):
    """Spacing (nm) between the sample positions `x`."""
    return float(x[1] - x[0]) if len(x) > 1 else REFERENCE_SPACING


def normalize_profile(profile, spacing=REFERENCE_SPACING):
    """Invert a (raw or averaged) density profile and scale it for fitting.

    Membrane density is dark in a tomogram, so the profile is negated, shifted so its
    minimum is 0, and scaled to a fixed area per nm: the area it has when it sums to
    81/80 at the REFERENCE_SPACING (the scale the fit bounds were tuned on), so peak
    heights do not depend on the sample spacing. (They still depend on the scan range,
    which sets how much baseline the area includes.) Returns None for a flat profile,
    which has nothing to fit.

    Every profile is AVERAGED FIRST, THEN NORMALIZED (see neighborhood_profile and
    global_profile): averaging is linear, so noise averages down before the
    min-shift and rescale, which on a single noisy linescan would amplify noise.
    """
    dat = profile * -1
    dat = dat - dat.min()
    total = dat.sum()
    if not total > 0:
        return None
    # spacing / REFERENCE_SPACING is exactly 1.0 at the default spacing, so default
    # runs are bit-for-bit what they were before the per-nm scaling.
    return dat / (80 / 81 * total * (spacing / REFERENCE_SPACING))


def neighborhood_profile(values, distances, neighbors, x, align=False, spectra=None):
    """The normalized, distance-weighted average profile of one triangle's neighbors.

    `distances` / `neighbors` are one row of radius_neighbors output (``inf`` marks an
    unused slot); `x` holds the sample positions. Neighbors whose linescan left the
    tomogram are dropped. With `align`, each neighbor is first aligned by
    cross-correlation to the neighborhood average (shift capped at 2 nm), which sharpens
    the bilayer peaks where the membrane position varies within the neighborhood.
    `spectra` optionally holds every row's profile_spectra, so alignment reuses them.
    Returns None when no usable neighbor remains or the average is flat.
    """
    valid = distances != np.inf
    l, nb = distances[valid], neighbors[valid]
    if len(nb) == 0:
        return None
    raw = values[nb]
    inside = usable_profile_rows(raw)
    if not np.any(inside):
        return None
    raw, weights = raw[inside], 1.0 / (1.0 + l[inside])
    avg = np.average(raw, weights=weights, axis=0)
    spacing = sample_spacing(x)
    if align:
        cap = max(1, int(round(2.0 / spacing)))
        if spectra is None:
            found = _xcorr_offsets_batch(raw, avg, x)
        else:
            found = _xcorr_offsets_from_spectra(spectra[nb[inside]], raw.shape[1], avg, x)
        shifts = np.clip(np.round(found / spacing).astype(int), -cap, cap)
        n_cols = raw.shape[1]
        cols = (np.arange(n_cols)[np.newaxis, :] + shifts[:, np.newaxis]) % n_cols
        avg = np.average(raw[np.arange(len(shifts))[:, np.newaxis], cols],
                         weights=weights, axis=0)
    return normalize_profile(avg, spacing)


def global_profile(values, x):
    """The normalized average of every profile fully inside the tomogram (unweighted),
    or None if there is none or it is flat."""
    values = np.asarray(values, dtype=float)
    inside = usable_profile_rows(values)
    if not np.any(inside):
        return None
    # No copy when every row is usable: besides saving memory, a copy changes the
    # summation order (memory layout), and the prior fit is sensitive at that level.
    return normalize_profile((values if inside.all() else values[inside]).mean(axis=0),
                             sample_spacing(x))


def radius_neighbors(xyz, radius, query_xyz=None, max_neighbors=500, seed=0):
    """Triangles within ``radius`` of each query point, padded like ``cKDTree.query``.

    Returns ``(distances, indices)`` of shape (n_query, max_neighbors); unused slots
    hold ``inf`` and ``len(xyz)``, exactly as ``cKDTree.query(..., k=max_neighbors,
    distance_upper_bound=radius)`` would return them.

    A plain k-nearest query silently shrinks the neighborhood on finely meshed
    surfaces: once a ball of ``radius`` holds more than ``max_neighbors`` triangles,
    only the nearest ``max_neighbors`` are kept, so the effective averaging radius is
    smaller than configured (e.g. ~8 nm instead of 12 nm at ~0.4 nm^2 per triangle).
    Instead, when a typical (90th-percentile) ball would overflow, the surface is
    thinned uniformly at random so a ball holds about ``max_neighbors`` triangles,
    keeping the neighborhood spread over the full radius at the same cost. ``seed``
    makes the thinning reproducible.
    """
    from scipy import spatial

    xyz = np.asarray(xyz, dtype=float)
    query = xyz if query_xyz is None else np.asarray(query_xyz, dtype=float)
    tree = spatial.cKDTree(xyz)
    rng = np.random.default_rng(seed)
    probe = query if len(query) <= 2000 else query[rng.choice(len(query), 2000, replace=False)]
    counts = tree.query_ball_point(probe, radius, return_length=True, workers=-1)
    dense = float(np.percentile(counts, 90)) if len(counts) else 0.0
    keep = None
    if dense > max_neighbors:
        keep = np.flatnonzero(rng.random(len(xyz)) < max_neighbors / dense)
        tree = spatial.cKDTree(xyz[keep])
    distances, indices = tree.query(query, k=max_neighbors,
                                    distance_upper_bound=radius, workers=-1)
    if keep is not None:
        missing = indices >= len(keep)
        indices = np.where(missing, len(xyz), keep[np.minimum(indices, len(keep) - 1)])
    return distances, indices


def _monogaussian(x, h, c, w):
    """Single gaussian function."""
    return h * np.exp(-(x - c)**2 / (2 * w**2))


def _dual_gaussian(x, h1, c1, w1, h2, c2, w2, o):
    """Dual gaussian function for curve fitting."""
    return _monogaussian(x, h1, c1, w1) + _monogaussian(x, h2, c2, w2) + o


def _monogaussian_with_offset(x, h, c, w, o):
    """Single Gaussian with offset for curve_fit."""
    return _monogaussian(x, h, c, w) + o


def _dual_gaussian_centered(x, h1, w1, h2, w2, center, half_sep, o):
    """Dual Gaussian parameterized by the bilayer center and half-separation.

    The two leaflet peaks sit at ``center - half_sep`` and ``center + half_sep``,
    so bounding ``half_sep`` to a physical range forces one Gaussian into each
    leaflet -- the fit can never collapse both peaks into the same leaflet (the
    failure mode of seeding both Gaussians at the global-max peak). ``center`` is
    the membrane center (the refinement offset); ``2 * half_sep`` is the thickness.
    """
    return (_monogaussian(x, h1, center - half_sep, w1)
            + _monogaussian(x, h2, center + half_sep, w2) + o)


def _dual_gaussian_shared_width(x, h1, h2, w, center, half_sep, o):
    """Dual Gaussian like :func:`_dual_gaussian_centered` but with one shared width.

    A bilayer's two leaflets have essentially the same width, so tying them to a
    single ``w`` is more physical -- and, critically, removes a centering bias:
    with independent widths the fit absorbs *asymmetric* outer density (a heavier
    flank on one side, CTF ringing) by making one leaflet wider than the other, and
    because both peaks share a single ``center`` that width-tilt is converted into a
    systematic shift of the fitted center toward one side. Sharing the width leaves
    the center free to sit at the true bilayer midpoint.
    """
    return _dual_gaussian_centered(x, h1, w, h2, w, center, half_sep, o)


def _monogaussian_with_offset_jac(x, h, c, w, o):
    """Analytic Jacobian of :func:`_monogaussian_with_offset` (columns h, c, w, o).

    Passing it to curve_fit replaces finite differences (one model evaluation per
    parameter per step), which were about half of the fitting time.
    """
    u = x - c
    e = np.exp(-u**2 / (2 * w**2))
    he = h * e
    return np.column_stack((e, he * u / w**2, he * u**2 / w**3, np.ones_like(x)))


def _dual_gaussian_shared_width_jac(x, h1, h2, w, center, half_sep, o):
    """Analytic Jacobian of :func:`_dual_gaussian_shared_width`
    (columns h1, h2, w, center, half_sep, o)."""
    u1 = x - (center - half_sep)
    u2 = x - (center + half_sep)
    w2 = w**2
    e1 = np.exp(-u1**2 / (2 * w2))
    e2 = np.exp(-u2**2 / (2 * w2))
    g1 = h1 * e1 * u1 / w2
    g2 = h2 * e2 * u2 / w2
    return np.column_stack((e1, e2, (g1 * u1 + g2 * u2) / w, g1 + g2, g2 - g1,
                            np.ones_like(x)))


def _symmetric_fit_window(a, b, center_seed, half_seed, buffer=1.5, min_half_width=2.5):
    """Window the profile symmetrically about ``center_seed`` for the dual fit.

    The window is scaled to the seeded bilayer (``half_seed + buffer``) and kept
    symmetric about the seed: if the profile extends further on one side than the
    other, the window is trimmed to the shorter side so the fit sees an equal x-range
    each way. An asymmetric range would otherwise give the least-squares fit more
    leverage on one side and pull the center off the midpoint. Falls back to the full
    region if the symmetric window would be too small to fit.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    half_width = max(half_seed + buffer, min_half_width)
    half_width = min(half_width, center_seed - float(a.min()), float(a.max()) - center_seed)
    mask = (a >= center_seed - half_width) & (a <= center_seed + half_width)
    if int(mask.sum()) >= 5:
        return a[mask], b[mask]
    return a, b


def _seed_bilayer_center(a, b, default_center=0.0, min_ratio=MIN_LEAFLET_HEIGHT_RATIO):
    """Estimate (center, half_sep, n_resolved) of a bilayer profile region.

    Enumerates every local maximum (no prominence floor), anchors on the tallest
    peak -- the dominant membrane density -- and pairs it with a partner leaflet a
    physical bilayer thickness (MIN..MAX nm) away. The partner is validated by its
    height above the shared solvent baseline (``b.min()``), not by ``find_peaks``
    prominence. This matters for two reasons:

    * A merged/thin bilayer (e.g. an OMM at this resolution) has two real leaflets
      separated by a near-flat saddle, so the shorter leaflet's *prominence* is tiny
      and any prominence floor -- or comparing the two leaflets' prominences -- drops
      it. Height above the common base is independent of saddle depth, so both
      leaflets of a merged bilayer are kept.
    * Comparing height-above-base still rejects small flanking shoulders (neighbouring
      protein density), which sit well below ``MIN_LEAFLET_HEIGHT_RATIO`` of the
      membrane peak, and the MIN..MAX window rejects distant confounders.

    Being permissive here is safe: the caller validates every dual fit by R^2 and
    fitted thickness, so a spurious partner is discarded downstream, whereas a missed
    leaflet would wrongly skip the dual fit entirely. ``n_resolved`` is the number of
    real leaflets (2 -> fit a dual Gaussian; 1 -> a single central peak, fall back to
    a single Gaussian; 0 -> nothing resolved). ``half_sep`` is clamped to the physical
    thickness range. ``min_ratio`` is the partner's required height as a fraction of
    the anchor's (MIN_LEAFLET_HEIGHT_RATIO unless the caller knows better).
    """
    from scipy.signal import find_peaks

    a = np.asarray(a)
    b = np.asarray(b)
    # All strict local maxima. No prominence floor: a merged bilayer's second leaflet
    # has near-zero prominence but is still a real leaflet; it is filtered below by
    # height-above-base and separation instead.
    peaks, _ = find_peaks(b)
    if len(peaks) == 0:
        return default_center, MIN_THICKNESS / 2.0, 0

    positions = a[peaks]
    heights = b[peaks]
    base = float(b.min())
    # Anchor on the tallest peak (dominant membrane density), then look for the
    # partner leaflet: a peak a physical bilayer thickness (MIN..MAX) away whose
    # height above the shared solvent base is a real fraction of the anchor's.
    primary = int(np.argmax(heights))
    primary_rise = float(heights[primary] - base)
    partner = None
    best_partner_rise = 0.0
    for j in range(len(peaks)):
        if j == primary:
            continue
        sep = abs(positions[j] - positions[primary])
        if not (MIN_THICKNESS <= sep <= MAX_THICKNESS):
            continue
        partner_rise = float(heights[j] - base)
        if primary_rise <= 0:
            continue
        if (partner_rise >= min_ratio * primary_rise
                and partner_rise > best_partner_rise):
            partner = j
            best_partner_rise = partner_rise
    if partner is not None:
        p_left, p_right = sorted([positions[primary], positions[partner]])
        center = 0.5 * (p_left + p_right)
        half = float(np.clip(0.5 * (p_right - p_left),
                             MIN_THICKNESS / 2.0, MAX_THICKNESS / 2.0))
        return float(center), half, 2
    # One real peak (a single, possibly unresolved, membrane with weak shoulders).
    return float(positions[primary]), MIN_THICKNESS / 2.0, 1


def _leaflet_resolution(a, b):
    """Continuous bilayer-resolution score in [0, 1] for a profile region.

    This is the continuous form of the resolution gate: the height (above the shared
    solvent base) of the best second leaflet within a physical bilayer distance of the
    dominant one, as a fraction of the dominant leaflet's height. A clearly resolved
    bilayer scores near 1; a profile with only a weak shoulder scores low; a fully
    merged single peak scores 0. The gate accepts a triangle as strictly resolved at
    ``MIN_LEAFLET_HEIGHT_RATIO`` (0.5); below that a thickness is only obtained by
    prior recovery and reads systematically thin, so the score doubles as a
    per-triangle reliability flag for the reported thickness.
    """
    from scipy.signal import find_peaks

    a = np.asarray(a)
    b = np.asarray(b)
    peaks, _ = find_peaks(b)
    if len(peaks) < 2:
        return 0.0
    positions = a[peaks]
    heights = b[peaks]
    base = float(b.min())
    primary = int(np.argmax(heights))
    primary_rise = float(heights[primary] - base)
    if primary_rise <= 0:
        return 0.0
    best = 0.0
    for j in range(len(peaks)):
        if j == primary:
            continue
        if MIN_THICKNESS <= abs(positions[j] - positions[primary]) <= MAX_THICKNESS:
            best = max(best, float(heights[j] - base) / primary_rise)
    return float(min(best, 1.0))


def _leaflet_saddle(a, b, center, half_sep):
    """Depth of the dip between the two fitted leaflets, as a fraction of the weaker
    leaflet's height above the window's base (1 = falls to the base, 0 = no dip)."""
    c1, c2 = center - half_sep, center + half_sep
    between = (a > c1) & (a < c2)
    base = float(b.min())
    weak = min(np.interp(c1, a, b), np.interp(c2, a, b)) - base
    if not between.any() or weak <= 0:
        return 0.0
    return float((weak - (b[between].min() - base)) / weak)


def _lopsided_bilayer_ok(a, b, params):
    """Extra checks for a bilayer seen only through a lowered leaflet gate (its weaker
    leaflet below MIN_LEAFLET_HEIGHT_RATIO): membrane-like thickness and leaflet width,
    and a real dip between the leaflets."""
    return bool(2.0 * params[4] <= MAX_LOPSIDED_THICKNESS
                and params[2] <= MAX_LOPSIDED_WIDTH
                and _leaflet_saddle(a, b, params[3], params[4]) >= MIN_LOPSIDED_SADDLE)


def _dual_recovery_ok(a, b, popt, r2, center_seed, expected_center=None):
    """Accept a global-prior-seeded dual fit on a single-peak (merged) triangle?

    Used only when the surface's global average resolves a bilayer but this triangle's
    local profile shows one peak. The dual fit is trusted only if it is a real,
    non-degenerate, centered bilayer rather than a forced split of a single peak:

    * a good fit with a physical thickness clear of the floor -- a floor-pinned fit
      means the leaflets merged completely, so there is no real separation to report;
    * both leaflets comparable in amplitude (neither Gaussian collapsed to nothing);
    * the dual center agrees with an independent estimate of the center -- a genuine
      skewed single peak splits asymmetrically and the two disagree. The estimate is
      ``expected_center`` (the triangle's cross-correlation against the surface average,
      plus the average's midpoint) when the caller has it, else a single-Gaussian
      center. The single Gaussian sits on the denser leaflet, so on a lopsided bilayer
      it disagrees with every correct center by about half the thickness.

    ``popt`` is the ``_dual_gaussian_shared_width`` result (h1, h2, w, center, half, o).
    """
    thickness = 2.0 * popt[4]
    if not (r2 > R2_THRESHOLD
            and MIN_THICKNESS + PINNED_THICKNESS_EPS < thickness <= MAX_THICKNESS):
        return False
    h1, h2 = popt[0], popt[1]
    if min(h1, h2) < MIN_LEAFLET_AMP_RATIO * max(h1, h2):
        return False
    if expected_center is not None:
        return abs(popt[3] - expected_center) < MAX_CENTER_DISAGREEMENT
    try:
        ps, _ = opt.curve_fit(_monogaussian_with_offset, a, b,
                              [0.03, center_seed, 2.5, 0],
                              bounds=([0.005, center_seed - 6, 1.0, -1],
                                      [0.06, center_seed + 6, 5.0, 1]),
                              jac=_monogaussian_with_offset_jac)
    except Exception:
        return False
    return abs(popt[3] - ps[1]) < MAX_CENTER_DISAGREEMENT


# Fewest window points for the bilayer model: it has 6 parameters, so a window of 5 or
# 6 points cannot determine it (the answer would come from the bounds and the seed).
MIN_DUAL_POINTS = 7


def bilayer_window(x, profile):
    """The fitting region of a normalized profile: between its left- and right-half
    minima, trimmed by 2 samples on each side. Returns (positions, values)."""
    mid = len(profile) // 2
    left = np.argmin(profile[:mid])
    right = np.argmin(profile[mid:]) + mid
    return x[left + 2:right - 2], profile[left + 2:right - 2]


class BilayerPrior(NamedTuple):
    """The surface-average bilayer that per-triangle fits lean on.

    Indexes like the plain ``(c1, w1, c2, w2)`` seed tuple it replaces (a plain tuple is
    still accepted everywhere). ``template`` is the normalized surface-average profile,
    on the same sample positions as the per-triangle profiles: a triangle's
    cross-correlation against it, plus ``center``, is its bilayer center whatever the
    leaflets' relative density (template_center). ``leaflet_gate`` is the per-triangle
    leaflet-height gate (relative_leaflet_gate).
    """
    c1: float
    w1: float
    c2: float
    w2: float
    template: object = None
    leaflet_gate: float = MIN_LEAFLET_HEIGHT_RATIO

    @property
    def center(self):
        return 0.5 * (self.c1 + self.c2)


def relative_leaflet_gate(template, x):
    """Per-triangle leaflet gate for a surface whose average is ``template``: half the
    average's own leaflet ratio, between MIN_RELATIVE_LEAFLET_GATE and
    MIN_LEAFLET_HEIGHT_RATIO. A balanced bilayer (ratio ~0.9) keeps about the default
    gate; a lopsided one (ratio ~0.5) gets ~0.25, so neighborhoods that show its weaker
    leaflet at a third of the stronger one's height still count as resolved."""
    a, b = bilayer_window(x, template)
    if len(a) < MIN_DUAL_POINTS:
        return MIN_LEAFLET_HEIGHT_RATIO
    return float(np.clip(0.5 * _leaflet_resolution(a, b),
                         MIN_RELATIVE_LEAFLET_GATE, MIN_LEAFLET_HEIGHT_RATIO))


def template_center(profile, x, prior):
    """Bilayer center of a normalized profile by cross-correlation against the
    surface average (``prior.template``) plus the average's fitted midpoint, or None
    without a template. Unlike a single Gaussian, which sits on the denser leaflet, this
    lands on the midpoint of a lopsided bilayer."""
    template = getattr(prior, "template", None)
    if template is None or profile is None:
        return None
    return float(_xcorr_offset(profile, template, x) + prior.center)


class BilayerFit(NamedTuple):
    """A shared-width bilayer fit and the verdict of the one acceptance rule.

    ``params`` are (h1, h2, width, center, half_separation, offset) of
    _dual_gaussian_shared_width. ``tier`` is how the fit was reached:

    * ``"resolved"``: two leaflets are visible in the profile; accepted on R^2 and a
      physical thickness.
    * ``"recovered"``: one merged peak, fitted from the global prior; accepted only if
      non-degenerate and center-stable (_dual_recovery_ok).
    * ``"forced"``: one merged peak, no prior, ``force=True`` (the opt-in forced global
      prior); accepted on R^2, a separation clear of the floor and comparable leaflets.
    """
    params: np.ndarray
    r2: float
    tier: str
    accepted: bool

    @property
    def center(self):
        return float(self.params[3])

    @property
    def thickness(self):
        return float(2.0 * self.params[4])

    @property
    def width(self):
        return float(self.params[2])

    def as_prior(self, template=None, x=None):
        """The BilayerPrior per-triangle fits take: (c1, w, c2, w), plus, given the
        surface-average profile this fit came from and its sample positions, the
        template and the per-triangle leaflet gate it sets."""
        c, h, w = self.params[3], self.params[4], self.params[2]
        if template is None or x is None:
            return BilayerPrior(c - h, w, c + h, w)
        return BilayerPrior(c - h, w, c + h, w, np.asarray(template, dtype=float),
                            relative_leaflet_gate(template, x))


def fit_bilayer(a, b, prior=None, force=False, min_ratio=None, expected_center=None):
    """Fit the shared-width bilayer model to a window (a, b) and apply the one
    acceptance rule used everywhere (thickness, refinement, global average).

    `prior` is a (c1, w1, c2, w2) global fit or a BilayerPrior: it seeds the fit and
    enables the "recovered" tier. `min_ratio` is the leaflet-height gate that decides
    whether two leaflets are visible (default: the prior's leaflet_gate, else
    MIN_LEAFLET_HEIGHT_RATIO). `expected_center` is the template center the recovery
    tier checks against (template_center). Returns a BilayerFit, or None when no fit is attempted (fewer
    than MIN_DUAL_POINTS points, or a single peak with neither a prior nor `force`) or
    the optimizer fails. Callers decide which tiers they trust; the thresholds are
    never per-caller.
    """
    if len(a) < MIN_DUAL_POINTS:
        return None
    if min_ratio is None:
        min_ratio = getattr(prior, "leaflet_gate", MIN_LEAFLET_HEIGHT_RATIO)
    center_seed, half_seed, n_resolved = _seed_bilayer_center(a, b, min_ratio=min_ratio)
    if prior is not None:
        c1, w1, c2, _ = tuple(prior)[:4]
        seed_c = 0.5 * (c1 + c2)
        seed_h = float(np.clip(0.5 * (c2 - c1), MIN_THICKNESS / 2.0, MAX_THICKNESS / 2.0))
        seed_w = w1
    else:
        seed_c, seed_h, seed_w = center_seed, half_seed, 1.5
    if n_resolved >= 2:
        tier = "resolved"
    elif prior is not None:
        tier = "recovered"
    elif force:
        tier = "forced"
        seed_h = 0.5 * (MIN_THICKNESS + MAX_THICKNESS) / 2.0   # typical bilayer
    else:
        return None
    try:
        # A window symmetric about the seeded bilayer keeps distant density (adjacent
        # membranes, CTF ringing) out of the fit and cannot bias the center.
        af, bf = _symmetric_fit_window(a, b, seed_c, seed_h)
        p0 = [0.02, 0.02, seed_w, seed_c, seed_h, 0.0]
        p0[2] = float(np.clip(p0[2], MIN_LEAFLET_WIDTH + 1e-3, MAX_LEAFLET_WIDTH - 1e-3))
        bounds = ([0.005, 0.005, MIN_LEAFLET_WIDTH, seed_c - 3.0, MIN_THICKNESS / 2.0, -1],
                  [0.04,  0.04,  MAX_LEAFLET_WIDTH, seed_c + 3.0, MAX_THICKNESS / 2.0,  1])
        params, _ = opt.curve_fit(_dual_gaussian_shared_width, af, bf, p0, bounds=bounds,
                                  jac=_dual_gaussian_shared_width_jac)
    except Exception:
        return None
    r2 = _compute_r_squared(bf, _dual_gaussian_shared_width(af, *params))
    # A bilayer resolved only thanks to a gate below the default must also look like a
    # membrane, and, when there is a template, sit where the template says it is (a
    # peak-plus-neighbor fit puts its center between the two).
    lowered = (tier == "resolved" and min_ratio < MIN_LEAFLET_HEIGHT_RATIO
               and _leaflet_resolution(a, b) < MIN_LEAFLET_HEIGHT_RATIO)
    if lowered and not (_lopsided_bilayer_ok(a, b, params)
                        and (expected_center is None
                             or abs(params[3] - expected_center) < MAX_CENTER_DISAGREEMENT)):
        return BilayerFit(params, float(r2), tier, False)
    accepted = _physical_bilayer(params, af) and (
        r2 > R2_THRESHOLD if tier == "resolved"
        else _dual_recovery_ok(a, b, params, r2, seed_c, expected_center)
        if tier == "recovered"
        else (r2 > R2_THRESHOLD
              and min(params[0], params[1]) >= MIN_LEAFLET_AMP_RATIO * max(params[0], params[1])))
    return BilayerFit(params, float(r2), tier, bool(accepted))


def _physical_bilayer(params, af):
    """The fit-geometry part of the acceptance rule, shared by every tier: the fit is
    not resting on a bound (thickness floor/ceiling, widest leaflets) and both fitted
    leaflets lie within the data it was fitted to. A fit that fails any of these is
    the model compensating for a profile it cannot describe, not a measurement."""
    thickness = 2.0 * params[4]
    c1, c2 = params[3] - params[4], params[3] + params[4]
    return bool(MIN_THICKNESS + PINNED_THICKNESS_EPS < thickness
                < MAX_THICKNESS - PINNED_THICKNESS_EPS
                and params[2] < MAX_LEAFLET_WIDTH - PINNED_WIDTH_EPS
                and af.min() <= c1 and c2 <= af.max())


def fit_global_bilayer(profile, x, force=False):
    """fit_bilayer on a whole-surface average profile (no prior), or None if the
    profile is missing or no fit is possible. Only an accepted "resolved" fit (or an
    accepted "forced" one, when asked for) should be used as a prior or reported.
    The average is nearly noise-free, so its leaflets are gated at
    GLOBAL_LEAFLET_HEIGHT_RATIO rather than the per-triangle gate."""
    if profile is None:
        return None
    a, b = bilayer_window(x, profile)
    return fit_bilayer(a, b, None, force, min_ratio=GLOBAL_LEAFLET_HEIGHT_RATIO)


def _compute_r_squared(y_true, y_pred):
    """Compute R² (coefficient of determination)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1 - (ss_res / ss_tot)


def _weighted_centroid(x, y, center_range=5.0):
    """
    Compute weighted centroid of the profile within center_range of x=0.

    More robust fallback when Gaussian fitting fails.
    """
    central_mask = (x > -center_range) & (x < center_range)
    if not np.any(central_mask):
        return 0.0

    x_central = x[central_mask]
    y_central = y[central_mask]

    # Shift weights to be positive
    weights = y_central - y_central.min()
    weight_sum = weights.sum()

    if weight_sum == 0:
        return 0.0

    return np.average(x_central, weights=weights)


def _xcorr_offset(profile, reference, x_positions):
    """
    Find the offset that best aligns profile with reference using cross-correlation.

    Uses normalized cross-correlation with sub-pixel interpolation for precision.

    Parameters
    ----------
    profile : np.ndarray
        The local density profile to align
    reference : np.ndarray
        The reference profile (e.g., global average)
    x_positions : np.ndarray
        The x positions corresponding to profile samples

    Returns
    -------
    float
        The optimal shift in the same units as x_positions
    """
    # Normalize both signals (zero mean, unit variance)
    prof_norm = profile - np.mean(profile)
    ref_norm = reference - np.mean(reference)

    prof_std = np.std(prof_norm)
    ref_std = np.std(ref_norm)

    if prof_std == 0 or ref_std == 0:
        return 0.0

    prof_norm = prof_norm / prof_std
    ref_norm = ref_norm / ref_std

    # Cross-correlation
    correlation = np.correlate(prof_norm, ref_norm, mode='full')

    # Find peak
    peak_idx = np.argmax(correlation)
    center_idx = len(reference) - 1

    # Sub-pixel interpolation using parabolic fit around peak
    if 1 <= peak_idx < len(correlation) - 1:
        y0 = correlation[peak_idx - 1]
        y1 = correlation[peak_idx]
        y2 = correlation[peak_idx + 1]
        # Parabolic interpolation
        denom = 2 * (2 * y1 - y0 - y2)
        if abs(denom) > 1e-10:
            sub_pixel = (y0 - y2) / denom
        else:
            sub_pixel = 0.0
    else:
        sub_pixel = 0.0

    # Convert to position offset
    sample_spacing = x_positions[1] - x_positions[0] if len(x_positions) > 1 else 1.0
    shift_samples = (peak_idx + sub_pixel) - center_idx
    offset = shift_samples * sample_spacing

    return offset


def _xcorr_offsets_batch(profiles, reference, x_positions):
    """
    Vectorized cross-correlation of N profiles against a single reference.

    Uses FFT-based batch correlation instead of N separate np.correlate calls,
    which is ~10x faster for typical neighborhood sizes (~50 profiles).

    Returns shifts in the same units as x_positions (one value per profile).
    """
    return _xcorr_offsets_from_spectra(profile_spectra(profiles), profiles.shape[1],
                                       reference, x_positions)


def _xcorr_fft_size(L):
    """FFT length for a full (2L-1) linear cross-correlation: the next power of two."""
    return 1 << (2 * L - 2).bit_length()


def profile_spectra(profiles):
    """Spectra of the zero-mean, unit-variance profiles, as `_xcorr_offsets_batch` uses.

    Each row depends only on its own profile, so refinement computes them once for
    the whole surface instead of once per neighborhood a profile appears in.
    """
    L = profiles.shape[1]
    means = profiles.mean(axis=1, keepdims=True)
    prof_norm = profiles - means
    stds = prof_norm.std(axis=1, keepdims=True)
    nonzero = stds.flatten() > 0
    prof_norm[nonzero] /= stds[nonzero]
    return np.fft.rfft(prof_norm, n=_xcorr_fft_size(L), axis=1)   # (N, n_fft//2+1)


def _xcorr_offsets_from_spectra(P, L, reference, x_positions):
    """`_xcorr_offsets_batch` given the profiles' spectra `P` (see profile_spectra)."""
    N = P.shape[0]
    ref_norm = reference - reference.mean()
    ref_std = reference.std()
    if ref_std == 0:
        return np.zeros(N)
    ref_norm = ref_norm / ref_std

    # Batch cross-correlation via FFT: correlate(a, b) = IFFT(FFT(a) * conj(FFT(b)))
    # Use next power-of-2 for FFT efficiency
    n_full = 2 * L - 1
    n_fft = _xcorr_fft_size(L)
    R = np.fft.rfft(ref_norm, n=n_fft)             # (n_fft//2+1,)
    corr = np.fft.irfft(P * np.conj(R)[np.newaxis, :], n=n_fft, axis=1)
    # Full-length slice (same as mode='full' output)
    corr = np.concatenate([corr[:, -(L - 1):], corr[:, :L]], axis=1)  # (N, 2L-1)

    # Find peak and do parabolic sub-pixel refinement (vectorized)
    peak_idx = np.argmax(corr, axis=1)  # (N,)
    center_idx = L - 1
    sub_pixel = np.zeros(N)
    valid_pk = (peak_idx >= 1) & (peak_idx < n_full - 1)
    if np.any(valid_pk):
        rows = np.where(valid_pk)[0]
        pi = peak_idx[rows]
        y0 = corr[rows, pi - 1]
        y1 = corr[rows, pi]
        y2 = corr[rows, pi + 1]
        denom = 2 * (2 * y1 - y0 - y2)
        good = np.abs(denom) > 1e-10
        sub_pixel[rows[good]] = (y0[good] - y2[good]) / denom[good]

    sample_spacing = x_positions[1] - x_positions[0] if len(x_positions) > 1 else 1.0
    shift_samples = (peak_idx + sub_pixel) - center_idx
    return shift_samples * sample_spacing


# Global variables for offset fitting workers (set by initializer)
_worker_thickness_arr = None
_worker_distances = None
_worker_neighbor_indices = None
_worker_x = None
_worker_monolayer = False
_worker_reference = None  # Reference profile for cross-correlation
_worker_use_xcorr = False  # Whether to use cross-correlation method
_worker_global_fit_params = None  # (c1, w1, c2, w2) from global dual Gaussian fit
_worker_spectra = None  # profile_spectra of every row, for neighbor alignment


def init_worker(thickness_arr, distances, neighbor_indices, x, monolayer=False,
                reference=None, use_xcorr=False, global_fit_params=None, spectra=None):
    """Initialize worker process with shared data."""
    global _worker_thickness_arr, _worker_distances, _worker_neighbor_indices
    global _worker_x, _worker_monolayer, _worker_reference, _worker_use_xcorr
    global _worker_global_fit_params, _worker_spectra
    _worker_thickness_arr = thickness_arr
    _worker_distances = distances
    _worker_neighbor_indices = neighbor_indices
    _worker_x = x
    _worker_monolayer = monolayer
    _worker_reference = reference
    _worker_use_xcorr = use_xcorr
    _worker_global_fit_params = global_fit_params
    _worker_spectra = spectra


def fit_triangle_chunk(indices):
    """
    Fit dual gaussian to a chunk of triangles' density profiles.

    Processes multiple triangles per call to reduce multiprocessing overhead.

    Returns
    -------
    list of tuples
        [(thickness, offset, resolution, recovered), ...] for each triangle in chunk.
        ``thickness`` is NaN where no valid bilayer was measured; ``resolution`` is
        the per-triangle bilayer-resolution score in [0, 1] (NaN if there was no
        profile to score) -- a reliability flag for the reported thickness.
        ``recovered`` is 1 if the reported thickness came from the prior-recovery
        tier (the local profile did not resolve two leaflets on its own), else 0.
    """
    results = []
    for i in indices:
        dat = neighborhood_profile(_worker_thickness_arr, _worker_distances[i],
                                   _worker_neighbor_indices[i], _worker_x)
        if dat is None:
            results.append((np.nan, 0, np.nan, 0))
            continue

        a, b = bilayer_window(_worker_x, dat)
        if len(a) < MIN_DUAL_POINTS:
            results.append((np.nan, 0, np.nan, 0))
            continue

        # Per-triangle reliability flag reported alongside every thickness: how clearly
        # the two leaflets are resolved (1 = cleanly separated, 0 = a single merged
        # peak). Strict fits score >= MIN_LEAFLET_HEIGHT_RATIO; prior-recovered fits
        # below it (and read systematically thin), so downstream can weight or filter.
        resolution = _leaflet_resolution(a, b)

        # One acceptance rule (fit_bilayer): a resolved bilayer is accepted on R^2 and a
        # physical thickness; a locally merged one only through the global prior's
        # recovery tier. Without a prior, a single peak has no measurable thickness.
        fit = fit_bilayer(a, b, _worker_global_fit_params,
                          expected_center=template_center(dat, _worker_x,
                                                          _worker_global_fit_params))
        if fit is not None and fit.accepted:
            results.append((fit.thickness, fit.center, resolution,
                            int(fit.tier == "recovered")))
        else:
            results.append((np.nan, 0, resolution, 0))

    return results


def fit_triangle_chunk_offsets(indices):
    """
    Fit gaussian(s) to density profiles and return center offsets and sigmas.

    Two modes available (controlled by _worker_use_xcorr):

    Cross-correlation mode (_worker_use_xcorr=True):
        Uses normalized cross-correlation with reference profile to find
        optimal shift. Very robust to noise and shape variations.

    Gaussian fitting mode (_worker_use_xcorr=False):
        Uses adaptive model selection:
        1. Try the bilayer fit (fit_bilayer: same acceptance rule as thickness,
           including the prior-recovery tier; needs MIN_DUAL_POINTS window points)
        2. If accepted, use its center
        3. Otherwise, when the surface average resolved a bilayer, match the profile
           against it (template_center): the center lands on the bilayer midpoint
           even when one leaflet is much denser than the other
        4. Otherwise (no surface-average bilayer) try a single Gaussian
        5. If that also fails, fall back to weighted centroid

    When _worker_monolayer is True in Gaussian mode, skips dual Gaussian
    and goes straight to single Gaussian fitting.

    Returns
    -------
    list of tuples
        [(offset, sigma1, sigma2, fit_method), ...] for each triangle in chunk.
        fit_method: 0=failed, 1=dual_gaussian, 2=single_gaussian, 3=centroid, 4=xcorr,
        5=template (matched against the surface average)
    """
    # Fit-quality thresholds are module-level constants (R2_THRESHOLD,
    # MIN_THICKNESS, MAX_THICKNESS).

    results = []
    for i in indices:
        # xcorr mode matches the plain neighborhood average against the global
        # reference; Gaussian mode first aligns each neighbor to the neighborhood
        # average, removing positional jitter so the bilayer peaks are sharper.
        dat = neighborhood_profile(_worker_thickness_arr, _worker_distances[i],
                                   _worker_neighbor_indices[i], _worker_x,
                                   align=not _worker_use_xcorr, spectra=_worker_spectra)
        if dat is None:
            results.append((0, np.nan, np.nan, 0))
            continue

        # Cross-correlation mode - use template matching with reference profile
        if _worker_use_xcorr and _worker_reference is not None:
            offset = _xcorr_offset(dat, _worker_reference, _worker_x)
            results.append((offset, np.nan, np.nan, 4))
            continue

        # Find initial peak and the fitting region
        ipk = _worker_x[np.argmax(dat)]
        a, b = bilayer_window(_worker_x, dat)

        if len(a) < 5:  # too few points even for a single Gaussian
            offset = _weighted_centroid(_worker_x, dat)
            results.append((offset, np.nan, np.nan, 3))
            continue

        best_offset = None
        best_sigma1 = np.nan
        best_sigma2 = np.nan
        best_method = 0

        # Step 1: the bilayer fit, under the same acceptance rule as thickness
        # (fit_bilayer): a resolved bilayer, or a locally merged one recovered through
        # the global prior. Skipped in monolayer mode and for windows too short for the
        # 6-parameter model (MIN_DUAL_POINTS), which go to the single Gaussian.
        if not _worker_monolayer:
            expected = template_center(dat, _worker_x, _worker_global_fit_params)
            fit = fit_bilayer(a, b, _worker_global_fit_params, expected_center=expected)
            if fit is not None and fit.accepted:
                best_offset = fit.center
                best_sigma1 = best_sigma2 = fit.width
                best_method = 1
            elif expected is not None:
                # A single Gaussian would sit on the denser leaflet, up to half a
                # bilayer thickness from the midpoint, wherever the leaflets differ.
                best_offset = expected
                best_method = 5

        # Step 2: Try single Gaussian if dual didn't work. For an unresolved triangle
        # the global membrane center (when available) is a more robust seed than this
        # triangle's noisy argmax, which can latch onto a spurious bump; bounds stay
        # wide so a genuinely shifted membrane can still be found.
        if best_method == 0:
            try:
                g = _worker_global_fit_params
                mono_seed = 0.5 * (g[0] + g[2]) if g is not None else ipk
                p0_mono = [0.03, mono_seed, 2.5, 0]
                bounds_mono = ([0.005, mono_seed-6, 1.0, -1],
                               [0.06, mono_seed+6, 5.0, 1])
                p_mono, _ = opt.curve_fit(_monogaussian_with_offset, a, b, p0_mono, bounds=bounds_mono,
                                              jac=_monogaussian_with_offset_jac)

                # Validate fit
                y_pred = _monogaussian_with_offset(a, *p_mono)
                r2 = _compute_r_squared(b, y_pred)

                if r2 > R2_THRESHOLD:
                    best_offset = p_mono[1]
                    best_sigma1 = p_mono[2]
                    best_sigma2 = np.nan
                    best_method = 2
            except Exception:
                pass

        # Step 3: Fall back to weighted centroid
        if best_method == 0:
            best_offset = _weighted_centroid(_worker_x, dat)
            best_sigma1 = np.nan
            best_sigma2 = np.nan
            best_method = 3

        results.append((best_offset, best_sigma1, best_sigma2, best_method))

    return results
