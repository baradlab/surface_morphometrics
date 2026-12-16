#! /usr/bin/env python
"""Spatially-aware comparison of membrane-surface feature distributions.

Triangle values on a membrane are strongly spatially autocorrelated, so the number of
triangles massively overstates the number of independent observations. A naive pooled
two-sample test with n = n_triangles is wildly anticonservative -- it rejects ~90% of
the time even when two conditions are identical (see PLAN_stats_refactor.md, Phase 4).
Two defensible routes are provided.

1. Permutation test (the assumption-light default):
  * permutation_test(...)  -- keeps a distributional effect size (area-weighted KS D or
                             Wasserstein) but gets the p-value by permuting the CONDITION
                             label across an exchangeable unit. Exact under exchangeability;
                             no correlation model, no stationarity, no N_eff. Validated
                             calibrated with full power. The unit is the whole tomogram by
                             default; pass `strata` (tomogram id per unit) to make the unit
                             a connected component/organelle while keeping the p-value's
                             replication level at the tomogram (nested).
  * paired_permutation_test(...) -- two classes measured in the same tomograms (e.g.
                             OMM vs IMM): swaps the class labels within tomograms.
  * intraclass_correlation(...)  -- between-tomogram vs within-tomogram variance of a
                             per-organelle summary; tells you whether organelles can be
                             treated as independent samples (low ICC) or cluster by
                             tomogram/cell (high ICC -> use the nested permutation).

2. Effective sample size N_eff (for a corrected pooled KS a la ks_statistics):
  * kish_neff(areas)                     -- (Σw)²/Σw², the NO-correlation upper bound
  * neff_from_neighbors(n_tri, avg_nbr)  -- n_triangles / pycurv's avg_num_neighbors
  * geodesic_semivariogram(...)  -- γ(h) over geodesic distance on the triangle graph
  * euclidean_semivariogram(...) -- γ(h) over 3D distance, from the per-triangle CSV only
                                    (VariogramSums pools either across surfaces)
  * fit_correlation_length(...)  -- fit γ(h) = c0 + c1(1 - e^{-h/ℓ}) + c2 h², so the
                                    smooth non-stationary drift (c2 h²) is modelled
                                    rather than mistaken for correlation. Returns ℓ.
  * neff_from_correlation_length(A, ℓ) = A / (2π ℓ²)   [integral range A_c = 2π ℓ²,
                                    the same for exponential and Gaussian covariance]
  N_eff is sound GIVEN a correct ℓ, but Type-I error is asymmetrically sensitive to it:
  underestimating ℓ (overestimating N_eff) is anticonservative (ℓ 20% low -> Type-I
  doubles). Prefer a conservative (upper) ℓ, or just use permutation_test.

For confidence intervals on a per-condition summary statistic (tomogram = unit):
  * cluster_t_interval(...)  -- RECOMMENDED for a mean: one summary per tomogram, then a
                             t-interval on those. Best-calibrated at small n.
  * cluster_bootstrap(...)   -- resamples WHOLE tomograms with replacement (for non-mean
                             statistics); under-covers somewhat at small n. Both beat the
                             legacy i.i.d. triangle bootstrap, which assumes independence
                             (coverage ~0.20 at nominal 0.90 -> CIs far too narrow).

Distances are GEODESIC (along the surface), because two membrane sheets can be nm apart
in 3D yet far apart on the surface.
"""

__author__ = "Benjamin Barad"
__email__ = "benjamin.barad@gmail.com"
__license__ = "GPLv3"

import numpy as np


# ---------------------------------------------------------------------------
# Cheap, fit-free estimators
# ---------------------------------------------------------------------------

def kish_neff(areas):
    """Kish effective sample size (Σw)²/Σw² for area weights w.

    This is the effective n IF the observations were independent — i.e. the upper
    bound. Spatial correlation makes the true N_eff much smaller.
    """
    w = np.asarray(areas, dtype=float)
    denom = np.sum(w ** 2)
    return float(w.sum() ** 2 / denom) if denom > 0 else 0.0


def neff_from_neighbors(n_triangles, avg_num_neighbors):
    """N_eff ≈ n_triangles / avg_num_neighbors (pycurv's mean geodesic-disk occupancy).

    A free estimate: pycurv writes avg_num_neighbors to its *_runtimes.csv. Treats one
    radius_hit geodesic disk as one independent patch.
    """
    return float(n_triangles / avg_num_neighbors)


def neff_from_correlation_length(total_area, ell):
    """N_eff = total_area / integral_range, with integral range A_c = 2π ℓ².

    A_c = ∫ρ(h) dA = 2π ∫₀^∞ ρ(h) h dh = 2π ℓ² for both exponential (ρ=e^{-h/ℓ}) and
    Gaussian (ρ=e^{-h²/2ℓ²}) correlation, so this holds regardless of which the
    variogram fit assumed.
    """
    return float(total_area / (2.0 * np.pi * ell ** 2))


# ---------------------------------------------------------------------------
# Geodesic semivariogram
# ---------------------------------------------------------------------------

class VariogramSums:
    """Running area-weighted increment sums per lag bin, poolable across surfaces.

    A semivariogram estimate is a ratio of per-bin sums, so the sums from several
    surfaces (pairs taken WITHIN each surface only) add up to a pooled estimate --
    more stable than any one surface, without inventing cross-surface pairs.
    """

    def __init__(self, max_h=60.0, n_bins=30, robust=True):
        self.max_h = float(max_h)
        self.n_bins = int(n_bins)
        self.robust = bool(robust)
        self.edges = np.linspace(0.0, self.max_h, self.n_bins + 1)
        self.acc = np.zeros(self.n_bins)
        self.wsum = np.zeros(self.n_bins)
        self.cnt = np.zeros(self.n_bins)

    def add(self, seed_value, seed_area, d, target_values, target_areas):
        """Add the increments between one seed and its targets at distances `d`."""
        m = np.isfinite(d) & (d > 0) & (d <= self.max_h) & np.isfinite(target_values)
        if not m.any():
            return
        idx = np.clip(np.digitize(d[m], self.edges) - 1, 0, self.n_bins - 1)
        delta = seed_value - target_values[m]
        w = seed_area * target_areas[m]
        # Robust: accumulate mean(|Δ|^0.5); classical: mean(Δ²)/2. Both area-weighted.
        contrib = np.sqrt(np.abs(delta)) if self.robust else 0.5 * delta ** 2
        np.add.at(self.acc, idx, w * contrib)
        np.add.at(self.wsum, idx, w)
        np.add.at(self.cnt, idx, 1.0)

    def __iadd__(self, other):
        if (other.n_bins, other.max_h, other.robust) != (self.n_bins, self.max_h, self.robust):
            raise ValueError("can only pool VariogramSums with identical binning")
        self.acc += other.acc
        self.wsum += other.wsum
        self.cnt += other.cnt
        return self

    def result(self, min_pairs=30):
        """(h_centers, gamma, counts) for bins with at least `min_pairs` pairs."""
        ok = self.cnt >= min_pairs
        centers = 0.5 * (self.edges[:-1] + self.edges[1:])
        mean = np.divide(self.acc, self.wsum, out=np.zeros_like(self.acc),
                         where=self.wsum > 0)
        if self.robust:
            # Cressie–Hawkins: γ = 0.5 * mean(|Δ|^0.5)^4 / (0.457 + 0.494/N + 0.045/N²)
            N = np.maximum(self.cnt, 1)
            gamma = 0.5 * mean ** 4 / (0.457 + 0.494 / N + 0.045 / N ** 2)
        else:
            gamma = mean
        return centers[ok], gamma[ok], self.cnt[ok]


def _seed_indices(n, mask, n_seeds, rng):
    candidates = np.flatnonzero(mask) if mask is not None else np.arange(n)
    if len(candidates) == 0:
        return candidates
    return rng.choice(candidates, size=min(n_seeds, len(candidates)), replace=False)


def geodesic_semivariogram(graph, values, weights_ep="distance", areas=None,
                           max_h=60.0, n_bins=30, n_seeds=200, robust=True,
                           min_pairs=30, seed=0, mask=None, return_sums=False):
    """Empirical semivariogram γ(h) over geodesic distance on a triangle graph.

    Parameters
    ----------
    graph : graph_tool.Graph
        Triangle graph (vertices = triangles) with an edge-length property.
    values : (n,) array
        Per-triangle feature values.
    weights_ep : str
        Name of the edge property holding geodesic edge lengths (default "distance").
    areas : (n,) array or None
        Per-triangle areas for area-weighted increments; None = unweighted.
    max_h : float
        Maximum geodesic lag to include.
    n_bins, n_seeds : int
        Number of lag bins and random seed triangles.
    robust : bool
        Cressie–Hawkins robust estimator (default) vs the classical Matheron mean.
    min_pairs : int
        Drop lag bins with fewer than this many pairs.
    mask : (n,) bool array or None
        Only triangles where True act as seeds or targets (e.g. a filtered subset). Paths
        still run through masked-out triangles: distance is along the whole surface.
    return_sums : bool
        Also return the poolable :class:`VariogramSums`.

    Returns
    -------
    (h_centers, gamma, counts) for bins that met `min_pairs` (plus the sums if asked).
    """
    from graph_tool.topology import shortest_distance

    values = np.asarray(values, dtype=float)
    n = graph.num_vertices()
    if areas is None:
        areas = np.ones(n)
    areas = np.asarray(areas, dtype=float)
    rng = np.random.default_rng(seed)
    wt = graph.ep[weights_ep]
    target_values = values if mask is None else np.where(mask, values, np.nan)

    sums = VariogramSums(max_h, n_bins, robust)
    for s in _seed_indices(n, mask, n_seeds, rng):
        d = shortest_distance(graph, source=graph.vertex(int(s)), weights=wt,
                              max_dist=max_h).get_array()
        sums.add(values[int(s)], areas[int(s)], d, target_values, areas)
    out = sums.result(min_pairs)
    return (*out, sums) if return_sums else out


def euclidean_semivariogram(xyz, values, areas=None, max_h=60.0, n_bins=30,
                            n_seeds=200, robust=True, min_pairs=30, seed=0, mask=None,
                            return_sums=False):
    """Empirical semivariogram γ(h) over straight-line (3D) distance between triangles.

    Needs only the per-triangle CSV (`xyz_x/y/z` centers), so it runs on any quantified
    surface without graph-tool. Euclidean separation underestimates the along-surface
    (geodesic) separation where the membrane folds back on itself -- two cristae a few
    nm apart in 3D are far apart on the surface -- so keep `max_h` modest on highly
    curved surfaces, or use :func:`geodesic_semivariogram`. Same arguments and return
    as the geodesic version, with `xyz` an (n, 3) array instead of a graph.
    """
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, dtype=float)
    values = np.asarray(values, dtype=float)
    n = len(values)
    if areas is None:
        areas = np.ones(n)
    areas = np.asarray(areas, dtype=float)
    rng = np.random.default_rng(seed)
    keep = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    keep = keep & np.isfinite(values) & np.all(np.isfinite(xyz), axis=1)
    kept = np.flatnonzero(keep)
    sums = VariogramSums(max_h, n_bins, robust)
    if len(kept) >= 2:
        tree = cKDTree(xyz[kept])
        seeds = _seed_indices(len(kept), None, n_seeds, rng)
        neighbors = tree.query_ball_point(xyz[kept[seeds]], r=max_h)
        for s, nbr in zip(seeds, neighbors):
            nbr = np.asarray(nbr, dtype=int)
            gi = kept[nbr]
            d = np.linalg.norm(xyz[gi] - xyz[kept[s]], axis=1)
            sums.add(values[kept[s]], areas[kept[s]], d, values[gi], areas[gi])
    out = sums.result(min_pairs)
    return (*out, sums) if return_sums else out


def summarize_variogram_fit(fit, variance=None, total_area=None):
    """Interpretable quantities from a :func:`fit_correlation_length` result.

    * `structured_fraction` = sill / (nugget + sill): the share of short-range
      variability that is spatially structured rather than nugget (white) variance.
    * `neff` = A / (2πℓ²) when the area is given and ℓ is identifiable.
    * `variance` (the field's area-weighted variance) is echoed for comparison: for a
      stationary field nugget + sill ≈ variance; a large gap means drift dominates.

    The nugget of a NEIGHBORHOOD-AVERAGED field (curvature over radius_hit, thickness
    over average_radius) is artificially suppressed -- neighbors share their averaging
    windows -- so it is NOT a measurement-noise floor. Use a split-half noise estimate
    (`measure_thickness --noise-estimate`) for that.
    """
    nugget, sill, ell = fit.get("nugget", np.nan), fit.get("sill", np.nan), fit.get("ell", np.nan)
    total = nugget + sill
    out = {"nugget": nugget, "sill": sill, "ell": ell,
           "ell_stderr": fit.get("ell_stderr", np.nan), "drift": fit.get("drift", np.nan),
           "ok": bool(fit.get("ok", False)), "model": fit.get("model", "exponential"),
           "structured_fraction": float(sill / total) if total > 0 else np.nan,
           "variance": np.nan if variance is None else float(variance),
           "neff": np.nan}
    if total_area is not None and out["ok"] and ell > 0:
        out["neff"] = neff_from_correlation_length(total_area, ell)
    return out


# ---------------------------------------------------------------------------
# Correlation-length fit
# ---------------------------------------------------------------------------

def _variogram_model(h, c0, c1, ell, c2):
    """Nested model: nugget + short-range exponential residual + smooth drift."""
    return c0 + c1 * (1.0 - np.exp(-h / ell)) + c2 * h ** 2


def _variogram_model_gaussian(h, c0, c1, ell, c2):
    """Nested model with a Gaussian (smooth, parabolic-at-origin) correlated component.

    Neighborhood-averaged fields (curvature, thickness) are smooth at short range, which
    an exponential model can only mimic by trading the nugget away; the Gaussian form
    keeps the nugget estimate honest for them. Same integral range 2πℓ².
    """
    return c0 + c1 * (1.0 - np.exp(-h ** 2 / (2.0 * ell ** 2))) + c2 * h ** 2


VARIOGRAM_MODELS = {"exponential": _variogram_model, "gaussian": _variogram_model_gaussian}


def fit_correlation_length(h, gamma, counts=None, ell0=None, model="exponential"):
    """Fit γ(h) = c0 + c1(1 - ρ(h; ℓ)) + c2 h² and return the correlation length ℓ.

    The c2 h² term absorbs a smooth non-stationary drift, so ℓ reflects only the
    short-range (stationary) structure — the whole point of the nested model.

    `model` picks the correlated component: "exponential" (ρ = e^{-h/ℓ}, the default),
    "gaussian" (ρ = e^{-h²/2ℓ²}, for fields that are smooth at short range), or "auto"
    (fit both, keep the lower weighted residual -- they have the same parameter count).

    Returns a dict: ell, ell_stderr, sill (c1), nugget (c0), drift (c2), params, model,
    and `ok` (False if the fit failed or ℓ is not identifiable).
    """
    if model == "auto":
        fits = [fit_correlation_length(h, gamma, counts, ell0, m)
                for m in ("exponential", "gaussian")]
        fits = [f for f in fits if f["params"] is not None]
        if not fits:
            return fit_correlation_length(h, gamma, counts, ell0, "exponential")
        return min(fits, key=lambda f: f["wsse"])
    if model not in VARIOGRAM_MODELS:
        raise ValueError(f"model must be one of {tuple(VARIOGRAM_MODELS)} or 'auto'")
    model_fn = VARIOGRAM_MODELS[model]
    from scipy.optimize import curve_fit

    h = np.asarray(h, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    good = np.isfinite(h) & np.isfinite(gamma)
    h, gamma = h[good], gamma[good]
    result = {"ell": np.nan, "ell_stderr": np.nan, "sill": np.nan,
              "nugget": np.nan, "drift": np.nan, "params": None, "ok": False,
              "model": model, "wsse": np.inf}
    if len(h) < 5:
        return result

    span = gamma.max() - gamma.min()
    if ell0 is None:
        ell0 = 0.25 * h.max()
    # Drift c2 >= 0: a semivariogram is non-decreasing, so a negative quadratic term is
    # unphysical and lets the optimiser find degenerate fits (ell running to the boundary).
    p0 = [max(gamma.min(), 0.0), max(span, 1e-9), ell0, 0.0]
    bounds = ([0.0, 0.0, h.min() if h.min() > 0 else 1e-3, 0.0],
              [gamma.max() + span, 3 * span + 1e-9, h.max(), np.inf])
    sigma = None
    if counts is not None:
        counts = np.asarray(counts, dtype=float)[good]
        sigma = 1.0 / np.sqrt(np.maximum(counts, 1.0))   # more pairs -> more weight
    try:
        popt, pcov = curve_fit(model_fn, h, gamma, p0=p0, bounds=bounds,
                               sigma=sigma, maxfev=20000)
    except (RuntimeError, ValueError):
        return result
    c0, c1, ell, c2 = popt
    perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else [np.nan] * 4
    resid = (gamma - model_fn(h, *popt)) / (sigma if sigma is not None else 1.0)
    result["wsse"] = float(np.sum(resid ** 2))
    result.update(ell=float(ell), ell_stderr=float(perr[2]), sill=float(c1),
                  nugget=float(c0), drift=float(c2), params=tuple(map(float, popt)),
                  ok=bool(np.isfinite(ell) and ell < 0.99 * h.max() and c1 > 0))
    return result


def estimate_neff(graph, values, total_area, weights_ep="distance", areas=None,
                  max_h=60.0, n_seeds=200, n_bins=30, robust=True, seed=0):
    """End-to-end per-feature N_eff: variogram -> fit ℓ -> A / (2π ℓ²).

    Returns a dict with ell, neff, and the underlying fit/variogram, or ok=False if ℓ
    was not identifiable (caller should fall back to neff_from_neighbors).
    """
    h, gamma, counts = geodesic_semivariogram(
        graph, values, weights_ep=weights_ep, areas=areas, max_h=max_h,
        n_bins=n_bins, n_seeds=n_seeds, robust=robust, seed=seed)
    fit = fit_correlation_length(h, gamma, counts=counts)
    out = {"ok": fit["ok"], "ell": fit["ell"], "neff": np.nan,
           "fit": fit, "h": h, "gamma": gamma, "counts": counts}
    if fit["ok"]:
        out["neff"] = neff_from_correlation_length(total_area, fit["ell"])
    return out


# ---------------------------------------------------------------------------
# Weighted two-sample effect sizes
# ---------------------------------------------------------------------------

def _as_weighted(values, weights):
    values = np.asarray(values, dtype=float)
    if weights is None:
        weights = np.ones(len(values))
    else:
        weights = np.asarray(weights, dtype=float)
        if len(weights) != len(values):
            raise ValueError("values and weights must have the same length")
    return values, weights


def weighted_ks_statistic(values_a, values_b, weights_a=None, weights_b=None):
    """Area-weighted two-sample Kolmogorov-Smirnov D (sup distance between weighted ECDFs).

    With equal weights this reduces to the usual two-sample KS D.
    """
    a, wa = _as_weighted(values_a, weights_a)
    b, wb = _as_weighted(values_b, weights_b)
    oa, ob = np.argsort(a), np.argsort(b)
    a, wa = a[oa], wa[oa]
    b, wb = b[ob], wb[ob]
    grid = np.concatenate([a, b])
    cwa = np.concatenate([[0.0], np.cumsum(wa)]) / wa.sum()
    cwb = np.concatenate([[0.0], np.cumsum(wb)]) / wb.sum()
    cdf_a = cwa[np.searchsorted(a, grid, side="right")]
    cdf_b = cwb[np.searchsorted(b, grid, side="right")]
    return float(np.max(np.abs(cdf_a - cdf_b)))


def weighted_wasserstein(values_a, values_b, weights_a=None, weights_b=None):
    """Area-weighted 1-Wasserstein (earth-mover) distance between two samples."""
    from scipy.stats import wasserstein_distance
    a, wa = _as_weighted(values_a, weights_a)
    b, wb = _as_weighted(values_b, weights_b)
    return float(wasserstein_distance(a, b, wa, wb))


_STATISTICS = {"ks": weighted_ks_statistic, "wasserstein": weighted_wasserstein}


def _shared_grid(unit_values, max_points):
    """Evaluation grid for the pooled ECDFs: every distinct value, or quantiles of them.

    A KS/Wasserstein distance between step functions is determined by the ECDFs at the
    data points, so the exact statistic needs the full set of distinct values. For
    membrane data that is millions of points per condition, so above `max_points` we fall
    back to a quantile grid: the statistic becomes a (very close) approximation, but the
    permutation test stays exactly valid because observed and permuted replicates are
    scored with the SAME grid.
    """
    # One sort serves both the distinct-value count and the quantiles (np.unique and
    # np.quantile would each sort or partition the millions of pooled values again).
    pooled = np.sort(np.concatenate(unit_values))
    distinct = np.empty(len(pooled), dtype=bool)
    distinct[:1] = True
    np.not_equal(pooled[1:], pooled[:-1], out=distinct[1:])
    if np.count_nonzero(distinct) <= max_points:
        return pooled[distinct]
    grid = np.quantile(pooled, np.linspace(0.0, 1.0, max_points))
    return np.unique(grid)


def _ecdf_on_grid(values, weights, grid):
    """A unit's weight-normalized ECDF evaluated on `grid` (weights sum to 1)."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.concatenate([[0.0], np.cumsum(w)])
    return cw[np.searchsorted(v, grid, side="right")] / cw[-1]


# ---------------------------------------------------------------------------
# Tomogram-level permutation test
# ---------------------------------------------------------------------------

def intraclass_correlation(values, groups):
    """ICC(1): the fraction of variance in a per-unit summary that is BETWEEN groups.

    Used to judge whether connected components (organelles) can be treated as
    independent samples. `values` is one summary statistic per unit (organelle),
    `groups` is that unit's grouping label (its tomogram). ICC near 0 means organelles
    within a tomogram are no more alike than across tomograms -> they are ~independent
    and a "flat" per-organelle analysis is justified. ICC near 1 means strong
    tomogram/cell-level clustering -> treating organelles as independent replicates is
    anticonservative; use tomogram-stratified (nested) inference.

    One-way random-effects ICC(1,1) from an ANOVA decomposition; returns 0.0 for a
    negative estimate (no detectable clustering) and NaN if it cannot be computed.
    """
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    k, N = len(uniq), len(values)
    if k < 2 or N <= k:
        return float("nan")
    grand = values.mean()
    ns = np.array([np.sum(groups == g) for g in uniq])
    ssb = float(np.sum([n * (values[groups == g].mean() - grand) ** 2
                        for g, n in zip(uniq, ns)]))
    ssw = float(np.sum([((values[groups == g] - values[groups == g].mean()) ** 2).sum()
                        for g in uniq]))
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - np.sum(ns ** 2) / N) / (k - 1)
    denom = msb + (n0 - 1) * msw
    if denom <= 0:
        return 0.0
    return float(max((msb - msw) / denom, 0.0))


def permutation_test(unit_values, unit_conditions, statistic="ks",
                     unit_weights=None, strata=None, reps=2000, seed=0,
                     grid_points=4096, exact=None):
    """Two-condition comparison whose p-value treats a chosen level as the unit.

    Each "unit" is one surface (a whole tomogram, or one connected component/organelle
    when splitting): a 1D array of per-triangle feature values with optional area
    weights. The observed effect size pools all units within a condition and compares
    the two pooled (weighted) distributions with `statistic`. The null permutes the
    condition label across EXCHANGEABLE BLOCKS:

      * strata=None  -> each unit is its own block (FLAT). Valid when the unit itself is
        the level at which condition is exchangeable -- e.g. organelles when there is no
        tomogram/cell-level clustering (check `intraclass_correlation` first).
      * strata given -> units sharing a stratum move together and the condition is
        permuted at the STRATUM level (NESTED). Use strata = tomogram id when condition
        is assigned per tomogram: the effect size still uses all organelles, but the
        p-value's floor is set by the number of tomograms, not organelles. Condition
        must be constant within a stratum.

    Each unit's weighted ECDF is precomputed once on a shared grid (`grid_points`), so a
    replicate is a cheap weighted mixture of those ECDFs rather than a re-sort of every
    pooled triangle. That is what makes the test usable on real surfaces: at ~6M triangles
    per condition the naive version takes ~40 minutes per comparison, this takes seconds.
    See :func:`_shared_grid` for why the resulting statistic stays a valid test.

    When the number of distinct splits of the blocks between the two conditions is no
    larger than `reps` (e.g. 70 for 4 vs 4 tomograms), every split is scored and the
    p-value is exact (`exact` True); otherwise `reps` random splits are drawn. Pass
    ``exact=False`` to always sample (reproduces results from before exact enumeration
    was added); ``exact=True`` enumerates however many splits there are.

    Returns a dict: statistic, observed, p_value, exact, condition_a/b, n_units_a/b,
    n_blocks_a/b, reps, min_possible_p -- the smallest p-value the design can produce:
    1 / C(n_blocks, n_blocks_a), or 2 / C(...) when the two conditions have the same
    number of blocks (then swapping the labels gives the same symmetric statistic, so
    the observed split always has a twin).
    """
    from math import comb

    if statistic not in _STATISTICS:
        raise ValueError(f"statistic must be one of {tuple(_STATISTICS)}")

    conditions = list(unit_conditions)
    uniq = sorted(set(conditions))
    if len(uniq) != 2:
        raise ValueError(f"need exactly two conditions, got {uniq}")
    ca, cb = uniq

    vals, wts = _unit_arrays(unit_values, unit_weights)

    # Exchangeable blocks: one unit each (flat), or one per stratum (nested).
    if strata is None:
        blocks = [[i] for i in range(len(vals))]
    else:
        strata = list(strata)
        by_stratum = {}
        for i, s in enumerate(strata):
            by_stratum.setdefault(s, []).append(i)
        blocks = list(by_stratum.values())
    block_cond = []
    for b in blocks:
        cs = {conditions[i] for i in b}
        if len(cs) != 1:
            raise ValueError("condition must be constant within a stratum/block")
        block_cond.append(cs.pop())

    blocks_a = [b for b, c in zip(blocks, block_cond) if c == ca]
    blocks_b = [b for b, c in zip(blocks, block_cond) if c == cb]
    if not blocks_a or not blocks_b:
        raise ValueError("each condition needs at least one block")
    all_blocks = blocks_a + blocks_b
    n_blocks_a = len(blocks_a)

    # Precompute each unit's weighted ECDF on a shared grid, plus its total weight. A
    # condition's pooled ECDF is then the weight-weighted mixture of its units' ECDFs, so
    # each permutation is O(n_units x grid) instead of O(n_triangles log n_triangles).
    grid = _shared_grid(vals, grid_points)
    ecdfs = np.array([_ecdf_on_grid(v, w, grid) for v, w in zip(vals, wts)])
    totals = np.array([w.sum() for w in wts])

    # Score splits in batches: a split is a 0/1 row over blocks, its pooled ECDFs are
    # (row @ unit-membership) @ (weight x ECDF) -- one matrix product per batch instead of
    # a Python loop per replicate (~30x faster; same splits, same p-value).
    membership = np.zeros((len(all_blocks), len(vals)))
    for j, b in enumerate(all_blocks):
        membership[j, b] = 1.0
    weighted = totals[:, None] * ecdfs

    def split_stats(rows_a):
        units_a = np.asarray(rows_a, dtype=float) @ membership
        units_b = 1.0 - units_a
        fa = (units_a @ weighted) / (units_a @ totals)[:, None]
        fb = (units_b @ weighted) / (units_b @ totals)[:, None]
        diff = np.abs(fa - fb)
        if statistic == "ks":
            return diff.max(axis=1)
        return np.trapezoid(diff, grid, axis=1)

    def count_at_least(rows_iter, batch=512):
        hits = 0
        rows = []
        for row in rows_iter:
            rows.append(row)
            if len(rows) == batch:
                hits += int(np.sum(split_stats(rows) >= observed - 1e-12))
                rows = []
        if rows:
            hits += int(np.sum(split_stats(rows) >= observed - 1e-12))
        return hits

    def row_for(chosen):
        row = np.zeros(len(all_blocks))
        row[list(chosen)] = 1.0
        return row

    observed = float(split_stats([row_for(range(n_blocks_a))])[0])

    # Few blocks -> few distinct splits: score every one, so the p-value is exact (and
    # can never fall below the design's floor, as a Monte Carlo estimate can).
    n_splits = comb(len(all_blocks), n_blocks_a)
    exact = (n_splits <= reps) if exact is None else bool(exact)
    if exact:
        from itertools import combinations as _combinations
        ge = count_at_least(row_for(c) for c in
                            _combinations(range(len(all_blocks)), n_blocks_a))
        p_value, used = ge / n_splits, n_splits
    else:
        rng = np.random.default_rng(seed)
        ge = count_at_least(row_for(rng.permutation(len(all_blocks))[:n_blocks_a])
                            for _ in range(reps))
        p_value, used = (1 + ge) / (1 + reps), reps
    return {
        "statistic": statistic,
        "observed": observed,
        "p_value": p_value,
        "exact": exact,
        "condition_a": ca, "condition_b": cb,
        "n_units_a": sum(1 for c in conditions if c == ca),
        "n_units_b": sum(1 for c in conditions if c == cb),
        "n_blocks_a": n_blocks_a, "n_blocks_b": len(blocks_b),
        "reps": used,
        "min_possible_p": (2.0 if n_blocks_a == len(blocks_b) else 1.0)
                          / comb(len(all_blocks), n_blocks_a),
    }


def paired_permutation_test(values_a, values_b, weights_a=None, weights_b=None,
                            statistic="ks", reps=5000, seed=0, grid_points=4096,
                            center="median"):
    """Compare two classes measured in the SAME tomograms (a paired design).

    `values_a[i]` and `values_b[i]` are the per-triangle values of class A and class B in
    tomogram i (e.g. the OMM and the IMM of one cell), with optional area weights. The
    effect size pools each class over all tomograms and compares the two weighted
    distributions (area-weighted KS D or Wasserstein). The null hypothesis is that, within
    a tomogram, the two class labels are exchangeable: each replicate swaps A and B in a
    random subset of tomograms. The tomogram remains the unit of replication, and
    tomogram-to-tomogram variation (which both classes share) is held fixed rather than
    counted as noise -- the reason a paired design has more power than comparing the
    classes as independent groups.

    `center` (default ``"median"``) first shifts both classes of each tomogram by that
    tomogram's combined area-weighted median (``"mean"``: mean; None: no shift). This is
    the paired analog of removing each subject's mean. Without it, when tomograms differ
    from one another more than the classes differ within a tomogram, each tomogram's
    A-vs-B difference sits at a different place on the value axis; the pooled KS then
    reports the single largest one whatever the others do, label swaps barely change it,
    and the pairing buys no power. The shift is symmetric in A and B, so the swaps stay
    valid. The effect size then describes the WITHIN-tomogram difference; the uncentered
    pooled statistic is also returned (`observed_uncentered`) for description.

    With n tomograms there are 2^n swap patterns. When 2^n <= `reps` every pattern is
    enumerated and the p-value is exact; otherwise `reps` random patterns are drawn.
    The smallest attainable p is 2 / 2^n (swapping every tomogram reproduces the
    observed split), so few tomograms cannot give a small p however large the effect.

    Returns a dict: statistic, observed, observed_uncentered, p_value, n_pairs, reps,
    exact, min_possible_p, center.
    """
    if statistic not in _STATISTICS:
        raise ValueError(f"statistic must be one of {tuple(_STATISTICS)}")
    if center not in (None, "median", "mean"):
        raise ValueError("center must be 'median', 'mean' or None")
    va = [np.asarray(v, dtype=float) for v in values_a]
    vb = [np.asarray(v, dtype=float) for v in values_b]
    if len(va) != len(vb):
        raise ValueError("values_a and values_b must list the same tomograms")
    n = len(va)
    if n < 1:
        raise ValueError("need at least one paired tomogram")
    va, wa = _unit_arrays(va, weights_a)
    vb, wb = _unit_arrays(vb, weights_b)
    uncentered = _STATISTICS[statistic](np.concatenate(va), np.concatenate(vb),
                                        np.concatenate(wa), np.concatenate(wb))
    if center is not None:
        summarize = _weighted_median if center == "median" else _weighted_mean
        shifts = [summarize(np.concatenate([a, b]), np.concatenate([x, y]))
                  for a, b, x, y in zip(va, vb, wa, wb)]
        va = [v - c for v, c in zip(va, shifts)]
        vb = [v - c for v, c in zip(vb, shifts)]

    grid = _shared_grid(va + vb, grid_points)
    ta = np.array([w.sum() for w in wa])
    tb = np.array([w.sum() for w in wb])
    # Weight-scaled ECDFs per tomogram, so a pooled ECDF is a sum over tomograms / total.
    sa = np.array([t * _ecdf_on_grid(v, w, grid) for v, w, t in zip(va, wa, ta)])
    sb = np.array([t * _ecdf_on_grid(v, w, grid) for v, w, t in zip(vb, wb, tb)])

    def stats_for(swaps):
        # One matrix product per batch of swap patterns (rows: 1 = swap that tomogram).
        x = np.asarray(swaps, dtype=float)
        keep = 1.0 - x
        num_a = keep @ sa + x @ sb
        num_b = keep @ sb + x @ sa
        den_a = keep @ ta + x @ tb
        den_b = keep @ tb + x @ ta
        diff = np.abs(num_a / den_a[:, None] - num_b / den_b[:, None])
        if statistic == "ks":
            return diff.max(axis=1)
        return np.trapezoid(diff, grid, axis=1)

    def count_at_least(patterns, batch=512):
        patterns = np.asarray(patterns, dtype=bool).reshape(-1, n)
        return sum(int(np.sum(stats_for(patterns[i:i + batch]) >= observed - 1e-12))
                   for i in range(0, len(patterns), batch))

    observed = float(stats_for(np.zeros((1, n)))[0])
    exact = 2 ** n <= reps
    if exact:
        patterns = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)
        ge = count_at_least(patterns)
        p_value, used = ge / len(patterns), len(patterns)
    else:
        rng = np.random.default_rng(seed)
        ge = count_at_least([rng.random(n) < 0.5 for _ in range(reps)])
        p_value, used = (1 + ge) / (1 + reps), reps
    return {"statistic": statistic, "observed": observed,
            "observed_uncentered": float(uncentered), "p_value": float(p_value),
            "n_pairs": n, "reps": used, "exact": bool(exact),
            "min_possible_p": min(1.0, 2.0 / 2 ** n), "center": center}


# ---------------------------------------------------------------------------
# Cluster (whole-tomogram) bootstrap
# ---------------------------------------------------------------------------

def _unit_arrays(unit_values, unit_weights=None):
    """Per-unit float arrays of values and weights (weights default to ones)."""
    vals = [np.asarray(v, dtype=float) for v in unit_values]
    if unit_weights is None:
        return vals, [np.ones(len(v)) for v in vals]
    return vals, [np.asarray(w, dtype=float) for w in unit_weights]


def _summary_fn(statistic):
    """A per-unit summary function: a callable, or "mean" / "median"."""
    if callable(statistic):
        return statistic
    if statistic in _SUMMARIES:
        return _SUMMARIES[statistic]
    raise ValueError(f"statistic must be callable or one of {tuple(_SUMMARIES)}")


def _ecdf_distance(abs_diff, grid, statistic):
    """KS (max |F_a - F_b|) or 1-Wasserstein (integral of |F_a - F_b|) on a grid."""
    if statistic == "ks":
        return float(abs_diff.max())
    return float(np.trapezoid(abs_diff, grid))


def t_interval(per_unit, ci=0.90):
    """(mean, low, high): a t confidence interval over per-unit values (n >= 2)."""
    from scipy.stats import t as t_dist
    per_unit = np.asarray(per_unit, dtype=float)
    n = len(per_unit)
    est = float(per_unit.mean())
    half = t_dist.ppf((1 + ci) / 2, n - 1) * float(per_unit.std(ddof=1) / np.sqrt(n))
    return est, est - half, est + half


def weighted_mean(values, weights):
    """Weighted mean (NaN when the weights sum to zero). The package's one weighted
    mean: summaries, CIs, centering, region tables."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    total = weights.sum()
    if total == 0:
        return float("nan")
    return float(np.multiply(values, weights).sum() / total)


def weighted_var(values, weights):
    """Weighted (population) variance: the weighted mean squared deviation."""
    values = np.asarray(values, dtype=float)
    return weighted_mean((values - weighted_mean(values, weights)) ** 2, weights)


_weighted_mean = weighted_mean


def weighted_median(values, weights):
    """Weighted median: the value where the cumulative weight first passes one half.

    When the cumulative weight lands exactly on one half, the two middle values are
    averaged, as for an ordinary median (values [1, 2, 3, 4] with equal weights give
    2.5). This is the one weighted median of the package: per-tomogram summaries,
    confidence intervals and paired centering all use it. Returns NaN when the weights
    sum to zero.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    total = sum(weights)          # sequential sum, as in the original implementation
    if not total > 0:
        return float("nan")
    order = np.argsort(values)
    v = values[order]
    p = np.cumsum(weights[order] / total)
    i = int(np.argmax(p >= 0.5)) if np.any(p >= 0.5) else len(v) - 1
    if p[i] == 0.5 and i + 1 < len(v):
        return np.mean(v[[i, i + 1]])
    return v[i]


def _weighted_median(values, weights):
    return float(weighted_median(values, weights))


_SUMMARIES = {"mean": _weighted_mean, "median": _weighted_median}


def cluster_bootstrap(unit_values, unit_weights=None, statistic="mean",
                      reps=1000, ci=0.90, seed=0):
    """Whole-tomogram bootstrap confidence interval for a pooled summary statistic.

    Resamples the independent units (tomograms) WITH REPLACEMENT and recomputes the
    area-weighted summary of the pooled triangles. This respects within-tomogram
    spatial correlation -- unlike an i.i.d. triangle resample (the legacy
    morphometrics_stats.bootstrap), which assumes independence and produces confidence
    intervals that are far too narrow.

    Parameters
    ----------
    unit_values : list of 1D array-likes, one per tomogram.
    unit_weights : optional list of per-triangle area weights matching unit_values.
    statistic : "mean", "median", or a callable (values, weights) -> float
        (e.g. pass morphometrics_stats.weighted_histogram_peak with functools.partial).
    reps : bootstrap resamples.
    ci : central interval mass (0.90 -> 5th/95th percentiles).
    seed : RNG seed.

    Returns
    -------
    dict: estimate, ci_low, ci_high, ci, reps, n_units.
    """
    stat_fn = _summary_fn(statistic)

    vals, wts = _unit_arrays(unit_values, unit_weights)
    n = len(vals)
    if n < 2:
        raise ValueError("cluster bootstrap needs at least 2 units")

    def pooled(idx):
        return stat_fn(np.concatenate([vals[i] for i in idx]),
                       np.concatenate([wts[i] for i in idx]))

    estimate = pooled(range(n))
    rng = np.random.default_rng(seed)
    boot = np.array([pooled(rng.integers(0, n, n)) for _ in range(reps)])
    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return {
        "estimate": estimate,
        "ci_low": float(np.percentile(boot, lo)),
        "ci_high": float(np.percentile(boot, hi)),
        "ci": ci, "reps": reps, "n_units": n,
    }


def cluster_t_interval(unit_values, unit_weights=None, statistic="mean", ci=0.90):
    """Cluster-level t confidence interval -- the recommended CI for a per-condition mean.

    Each tomogram contributes ONE number (its area-weighted `statistic`); the interval
    is mean +/- t_{n-1} * SE over those per-tomogram values. This treats the tomogram as
    the unit of replication and, at the small tomogram counts typical here (n~6), is
    much better calibrated than the percentile `cluster_bootstrap` (in coverage sims the
    t-interval reaches ~0.86 at nominal 0.90, the percentile bootstrap ~0.77, and the
    legacy i.i.d. triangle bootstrap ~0.20). Tomograms are weighted EQUALLY (the standard
    biological-replicate analysis), so one large surface cannot dominate.

    `statistic` is "mean", "median", or a callable (values, weights) -> float. Use the
    percentile `cluster_bootstrap` only for statistics where a per-unit summary + t is
    not appropriate, and treat its small-n coverage as approximate.

    Returns dict: estimate, ci_low, ci_high, ci, n_units, unit_values (the per-tomogram
    summaries).
    """

    stat_fn = _summary_fn(statistic)

    vals, wts = _unit_arrays(unit_values, unit_weights)
    n = len(vals)
    if n < 2:
        raise ValueError("cluster t-interval needs at least 2 units")

    per_unit = np.array([stat_fn(v, w) for v, w in zip(vals, wts)])
    est, low, high = t_interval(per_unit, ci)
    return {
        "estimate": est,
        "ci_low": low, "ci_high": high,
        "ci": ci, "n_units": n,
        "unit_values": [float(x) for x in per_unit],
    }
