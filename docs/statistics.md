# Statistics in Surface Morphometrics

How the distribution-comparison tools are organized, and — more importantly — *why*
they are built the way they are. Most of the design choices here are consequences of a
single fact about the data, and several were settled by simulation rather than
intuition (the numbers below are from those simulations; see
[Reproducing the validation](#reproducing-the-validation)).

---

## TL;DR — which tool for which question

**If you just want to compare your data,** use the command line and start with
[getting_started.md](getting_started.md): `morphometrics features` shows what can be
compared, `new_study` drafts a study, and `compare_batch` runs every test and writes a
plain-language `report.txt`. You do not need anything else on this page to get a
correct answer; the rest explains *why* the tests are built the way they are, and how to
call them from Python. Complete studies from two papers are in the
[worked examples](https://github.com/baradlab/surface_morphometrics/tree/main/examples).

### From the command line

| You want to… | Use | Unit of replication |
|---|---|---|
| Compare conditions (e.g. treatment vs control), several features at once | `morphometrics compare_batch study.yml` ([dataset.md](dataset.md#morphometrics-compare_batch-many-analyses-n-conditions-one-config)) | tomogram |
| Compare one feature between conditions, quickly | `morphometrics compare config.yml -n <feature> -g condition` ([dataset.md](dataset.md#morphometrics-compare-a-spatially-aware-treatment-comparison)) | tomogram |
| Compare **membrane classes** (OMM vs IMM) or **regions of one class** (IBM vs cristae) within the same tomograms | `compare_batch` with `subsets:`, regions named once under `regions:` ([dataset.md](dataset.md#comparing-subsets-conditions-classes-or-filters-subsets)) | tomogram (paired) |
| Compare treatment only **within each level of another factor** (e.g. within each morphology) | `compare_batch` with `within: morphology` ([dataset.md](dataset.md#choosing-which-comparisons-and-tests-run)); one correction family across levels | tomogram |
| One feature across every membrane class, one point per tomogram | `morphometrics violin -n <feature> --test mwu` (paired Wilcoxon by default; `--unpaired` for independent tests) | tomogram (paired) |
| Same, but one point per **organelle** | `morphometrics violin … --split-components` | organelle (flat; the ICC is reported per class, with a warning when it is high) |
| Ask whether a feature's local variation is **signal or noise**, and at what scale | `morphometrics variogram -n <feature>` (+ `measure_thickness --noise-estimate`) | — (QC) |

### From Python

| You want to… | Use | Unit of replication |
|---|---|---|
| Compare two **full distributions** with your own grouping | `spatial_stats.permutation_test(...)` | tomogram (or organelle, nested via `strata=`) |
| Two classes or regions in the same tomograms | `spatial_stats.paired_permutation_test(...)` | tomogram (paired) |
| A **confidence interval** on a per-condition mean | `spatial_stats.cluster_t_interval(...)` | tomogram |
| A **corrected pooled KS** with an effective-N | `spatial_stats.estimate_neff(...)` then a KS with that N | tomogram-equivalent patches |

Two rules cover almost everything:

1. **The independent unit is the tomogram, not the triangle.** Triangles buy precision
   *within* a surface; they are not extra biological replicates.
2. **When in doubt, use `permutation_test`.** It is the assumption-light default and was
   the most robust option in every simulation.

---

> **Signed features need oriented normals.** Pooling or comparing `mean_curvature_VV`,
> `shape_index_VV`, `kappa_*`, `min`/`max_curvature` or `offset` across tomograms is only
> meaningful after `morphometrics flip_normals`: without it each surface's sign is an
> accident of meshing. See [normals.md](normals.md).

## The one fact that drives everything: spatial autocorrelation

A membrane surface has ~10⁵ triangles, but neighbouring triangles have nearly identical
curvature / distance / thickness. They are **not independent observations**. If you
ignore this and run a pooled two-sample test with *n = number of triangles*, the test
is wildly overconfident:

> In simulation, a pooled KS test with n = n_triangles rejects the null **~89–97 % of
> the time when the two "conditions" are drawn from the *same* distribution** (it should
> reject ~5 %). This is the uncorrected `pbase` p-value.

So a naive p-value is not "a bit optimistic" — it is meaningless. Every tool here exists
to get the unit of replication right.

### Two levels at which you can compare

There are two legitimate but different questions, and the library keeps them separate on
purpose:

- **Summary-statistic level.** Reduce each tomogram to one number (an area-weighted
  mean, median, or histogram-peak/mode of the feature), then compare those ~6 numbers
  per class. `n` = number of tomograms, so the significance floor is honest (6-vs-6
  cannot go below p≈0.002). This is what `morphometrics violin --test` and the legacy
  `statistics()` do. Since every class is measured in the same tomograms, `violin` pairs
  them (Wilcoxon signed-rank on the per-tomogram differences); a tomogram missing one of
  two classes is left out of that pair and named in the log and report.
- **Full-distribution level.** Compare the *pooled* per-triangle distributions, but
  correct for autocorrelation so the p-value still reflects the number of tomograms.
  This is what `spatial_stats` does.

The distinction is important enough that we renamed the KS columns in `statistics()`'s
CSV to `KS_summary_*` — to make explicit that *that* KS compares per-tomogram summary
statistics, **not** the pooled triangle distributions (which need the correction below).

---

## Library map

### `morphometrics_stats.py` — summary-statistic level and plotting
- `pairwise_tests(datasets, labels, ...)` — one shared pairwise tester (Mann-Whitney U,
  Welch t, and a summary-statistic KS) used by both the violin command and `statistics()`.
- `significance_stars(p, ns=, na=)` — one place for the `****/***/**/*` thresholds.
- `adjust_pvalues(p, method)` / `apply_correction(rows, method)` — multiple-comparison
  correction (Holm, Benjamini-Hochberg, Bonferroni); see [Multiple comparisons](#7-multiple-comparisons-adjust-within-a-stated-family).
- `statistics(...)` — the legacy paper-figure function (violins + a pairwise CSV). It now
  delegates the tests to `pairwise_tests`; its CSV output is otherwise unchanged
  (pinned by golden tests).
- `ks_statistics(...)` — the legacy distribution-level KS with the effective-n correction
  (`pmito`, `prad`). Kept as-is; see the N_eff discussion below.
- `bootstrap(...)` — **deprecated for confidence intervals** (see CIs below).

### `feature_violin.py` — the `violin` command
Discovers every surface for each class, reduces each to one summary value, and plots one
violin per class with the points overlaid. `--test` annotates significance stars.
`--split-components` switches the unit from surface to organelle. Since 2.0.0b7 it is a
front end to the `compare_batch` engine (a `compare: classes` analysis), so it writes the
same `report.txt`, `summary.csv`, `tests.csv` and `units.csv` into one folder.

### `spatial_stats.py` — spatially-aware distribution comparison
The statistically load-bearing module.

- `permutation_test(...)` — the recommended full-distribution comparison.
- `paired_permutation_test(...)` — two classes in the same tomograms: swaps the class
  labels within tomograms (after a per-tomogram median shift), exact when 2ⁿ ≤ reps.
- `intraclass_correlation(...)` — diagnostic for whether organelles can be treated as
  independent.
- `weighted_ks_statistic`, `weighted_wasserstein` — area-weighted effect sizes.
- `kish_neff`, `neff_from_neighbors`, `geodesic_semivariogram`,
  `euclidean_semivariogram`, `VariogramSums`, `fit_correlation_length` (exponential /
  gaussian / auto model), `summarize_variogram_fit`, `neff_from_correlation_length`,
  `estimate_neff` — semivariograms and effective sample-size estimation.
- `cluster_t_interval`, `cluster_bootstrap` — confidence intervals.

---

## Design decisions and why

### 1. The permutation test is the default full-distribution comparison

`permutation_test` keeps a real distributional **effect size** (area-weighted KS *D* or
Wasserstein distance between the pooled distributions) but obtains the **p-value by
permuting the condition label across tomograms** and recomputing the pooled statistic.

Why this is the default:

- It is **exact under exchangeability of tomograms** — no correlation model, no
  stationarity assumption, no effective-N to estimate.
- It was **calibrated in every simulation** we ran: Type-I 0.06–0.085 (nominal 0.05)
  across correlation length, covariance shape (smooth Gaussian and rough exponential),
  and unequal group sizes, with **full power** (≈1.0 to detect a mean shift of 0.3σ).
- It is **distribution-free**, so it is unaffected by the one dimension we have *not*
  fully tested (non-Gaussian marginals).

### 2. The effective-N correction is *sound*, but fragile — and not for every feature

We initially suspected the lab's `kstwo.sf(D, N_eff)` correction (`prad`/`pmito`) was a
broken heuristic. **Simulation refuted that**: given a *correct* N_eff it is calibrated
(Type-I 0.03–0.07 across the same configs above). What is broken is only the
*uncorrected* `pbase`. So the correction is not optional decoration — it is essential,
and it works.

But it has two sharp edges, both established empirically:

- **It is asymmetrically sensitive to the correlation length ℓ.** Because
  N_eff = A / (2πℓ²), underestimating ℓ overestimates N_eff and makes the test
  anticonservative: ℓ 20 % too low roughly **doubles** the Type-I error; 30 % too low
  **triples** it. Overestimating ℓ is safe (merely conservative). **Practical rule: use
  a conservative (upper) ℓ, or use the permutation test.**
- **ℓ is not always identifiable.** `estimate_neff` fits a geodesic semivariogram with a
  nested model, γ(h) = c₀ + c₁(1 − e^{−h/ℓ}) + c₂·h² (the c₂·h² term absorbs the smooth
  organelle-scale drift so it is not mistaken for correlation). On real data it recovers
  ℓ cleanly for **rough** features (curvedness: ℓ ≈ 8.6 nm) but **correctly reports
  `ok=False`** for **smooth** features (membrane-to-membrane distance: ℓ runs to the fit
  boundary at every window — the correlation spans the whole organelle, so there is no
  scale separation to fit). It fails loudly rather than returning a wrong ℓ.

**Consequence:** the N_eff path is available for rough, short-correlation features; for
smooth distance fields, `estimate_neff` refuses and the **permutation test is the answer**.
Never use the cheap `neff_from_neighbors` for a smooth feature — it uses the `radius_hit`
disk, which is far smaller than the true correlation patch, so it overstates N_eff (~3×)
and re-creates the anticonservatism.

### 3. Effect size and p-value are reported separately

Following the permutation-test philosophy, the **effect size** (KS *D*, Wasserstein) is
a descriptive quantity that uses all the triangle data, while the **p-value** carries the
(tomogram-level) uncertainty. Wasserstein distance is offered alongside KS *D* because it
is bounded, interpretable in the feature's units, and less sensitive to a single
tail than KS's sup-norm.

### 4. Confidence intervals: cluster the tomograms

The same "tomogram is the unit" principle. Coverage simulation (nominal 90 %):

| Method | Coverage | Notes |
|---|---|---|
| `cluster_t_interval` (per-tomogram summary → t-interval) | **0.86** | recommended for a mean |
| `cluster_bootstrap` (resample whole tomograms) | 0.77 | for non-mean statistics; under-covers a bit at small n |
| legacy `bootstrap` (resample individual triangles i.i.d.) | **0.20** | **broken** — assumes independence |

The legacy triangle-level bootstrap produces intervals ~5× too narrow; it is now
documented as deprecated with a pointer to the cluster methods. For a mean, the t-interval
on per-tomogram means is best-calibrated at the small tomogram counts (~6) typical here.

### 5. Weighting: everything is area-weighted, tomograms count equally

Within a surface, triangles are weighted by area (a large triangle represents more
membrane). Across tomograms, each tomogram counts **equally** (one biological replicate),
so a single large or triangle-dense tomogram cannot dominate. `cluster_t_interval` makes
this explicit; the summary statistics per surface are area-weighted.

---

### 6. What the stars mean

Stars are bins of a p-value, one star per cutoff the p-value falls below; `ns` otherwise,
`n/a` when the test is undefined (e.g. identical groups). Set the cutoffs with
`statistics.star_cutoffs`; every command that draws or writes stars (`violin`,
`compare_batch`, the report) reads it:

| `star_cutoffs` | `*` | `**` | `***` | `****` |
|---|---|---|---|---|
| `standard` (default) | p < 0.05 | p < 0.01 | p < 0.001 | p < 0.0001 |
| `legacy` | p < 0.05 | p < 0.01 | p < 0.005 | p < 0.001 |
| a list, e.g. `[0.05, 0.01, 0.001]` | p < 0.05 | p < 0.01 | p < 0.001 | — |

`standard` is the common convention in biology (GraphPad Prism's default). `legacy` is
this project's convention before 2.0.0b7: use it to reproduce older figures, and say so
in the legend, since a reader will assume the standard cutoffs. Whichever you use, the
report's header line states the cutoffs; copy it into the figure legend. Stars are only
drawn for the per-tomogram summary tests: Mann-Whitney (`stars: mwu`) or Welch
(`stars: ttest`) between conditions, and their paired versions, Wilcoxon or paired t,
between classes or regions of the same tomograms. The pooled-distribution permutation rows
report the p-value with its floor instead.

### 7. Multiple comparisons: adjust within a stated family

Every comparison is a chance for a false positive, and a study runs many: a 5-condition
`compare_batch` with no `reference` is 10 pairs per analysis, times however many
analyses. So `violin`, `compare` and `compare_batch` adjust p-values for multiple
comparisons by default, and the stars use the **adjusted** p. Raw p-values are kept; the
adjusted ones are written alongside (`mwu_p_adj`, `ttest_p_adj`, `ks_p_adj`,
`wilcoxon_p_adj`, `ttest_rel_p_adj`, `p_permutation_adj`), with `correction` and `n_comparisons` columns
recording how.

| Method (`--correction`) | Controls | Use when |
|---|---|---|
| `holm` *(default)* | family-wise error: the chance of **any** false positive | a handful of planned comparisons whose individual claims matter |
| `fdr_bh` | false discovery rate: the expected **fraction** of false positives among the hits | screening many analyses for candidates |
| `bonferroni` | family-wise error, more conservatively than Holm | reproducing an older analysis |
| `none` | nothing | exploratory looks, or when correcting elsewhere |

The **family** is the set of tests corrected together:

- `violin`: every class pair in the figure.
- `compare`: the membrane classes tested in one run (one permutation test each).
- `compare_batch`: by default, the pairs tested within each analysis
  (`comparison.correction_family: analysis`). Set `correction_family: batch` to correct
  across every test in the run, the stricter choice when the analyses are one question
  asked many ways rather than separate questions.

MWU, Welch and KS are alternative tests of the same pairs, so each is corrected
separately rather than pooled into one family, and the summary and pooled-distribution
levels are separate families too. Reduce the family with `reference:` (each condition vs
one control) or `pairs:` (only the comparisons the design calls for). Fewer, planned
comparisons lose less power to correction than all pairs.

Correction interacts with the **permutation floor**: Holm multiplies the smallest p by the
family size, so with few tomograms a real difference can be unable to reach p < 0.05
after correction even at the floor (e.g. a 3-vs-3 floor of 0.1). `at_floor` is reported
on the raw p; when it is set, the fix is more tomograms, not a different correction.

## Connected components (organelles) as units

A connected component is usually one organelle within a tomogram. Splitting by component
gives more units and more power — but it is the *same* unit-of-replication problem, one
level up: organelles in one tomogram share the prep, the cell, the imaging session.

Whether they can be treated as independent samples depends on **what the treatment does**
and on the **intraclass correlation (ICC)**:

- If the biological signal genuinely varies organelle-to-organelle (e.g. a drug shifts the
  *distribution of mitochondrial functional states*, and each mitochondrion is a draw from
  that distribution), the organelle is the right unit — *provided* there is no strong
  cell-level coherence.
- If organelles within a tomogram are alike for a reason unrelated to the treatment
  (a globally stressed cell), that is clustering, and treating them as independent inflates
  false positives.

The library makes this a **data-driven choice** rather than an assumption:

- `intraclass_correlation(per_organelle_summaries, tomogram_ids)` reports the fraction of
  variance that is between-tomogram. **Low ICC → organelles are ~independent → the flat
  analysis is justified. High ICC → use the nested analysis.**
- `permutation_test(..., strata=tomogram_ids)` runs the **nested** test: the effect size
  uses every organelle, but the condition label is permuted at the **tomogram** level, so
  the p-value's floor is set by the number of tomograms. Use this when the condition is
  assigned per tomogram (the usual treatment design). `strata=None` gives the **flat**
  test (organelles fully exchangeable), valid when ICC is low.

`morphometrics violin --split-components` plots one point per organelle, tests the
organelles flat (that is the question being asked; some organelles, such as synaptic
vesicles, can have a low ICC), and reports the ICC, design effect and effective n per
class in the log, `summary.csv` and `report.txt`, with a warning when organelles cluster
by tomogram (ICC ≥ 0.5 or design effect ≥ 1.5). Note that the violin compares *membrane classes*, which are **crossed**
with tomogram (every tomogram has an OMM and an ER surface), so there the split adds
per-organelle resolution plus a flat test plus the ICC check; the nested (tomogram-
stratified) test applies to *treatment* comparisons, where condition is nested in the
tomogram, via `permutation_test(strata=...)`.

---

## Visualizations

The plotting helpers live in `morphometrics_stats.py` (alongside the summary-level stats,
for backward compatibility — see [a note on file organization](#a-note-on-file-organization)).
Three are exposed as `morphometrics` commands; the rest are library functions used by the
paper-figure scripts in `old_scripts/`. **All of them are area-weighted** and write both an
`.svg` and a `.png`.

| Plot | Command / function | What it shows |
|---|---|---|
| Histogram | `morphometrics histogram file.csv -n <feature>` → `histogram()` | Area-weighted, density-normalized histogram of one feature; overlays several datasets, optional log-x and dashed lines at the weighted medians |
| 2D histogram | `morphometrics hist2d file.csv -n1 <a> -n2 <b>` → `twod_histogram()` | Area-weighted 2D histogram of two features, log-scaled color — the joint distribution / correlation |
| Violin | `morphometrics violin config.yml -n <feature>` → `violin()` | One violin per class across the dataset, one point per tomogram (or organelle); see above |
| Bar chart | `barchart()` / `double_barchart()` (library) | Bars with error bars, for one or two paired conditions |

Design notes:

- The **histogram** and **2D histogram** operate on a single CSV (one surface), for
  eyeballing a configuration or answering a reviewer; the **violin** operates across the
  whole dataset and is the one tied to the inferential machinery above (`--test`).
- Histograms use matplotlib's `density=True` normalization so differently-sized surfaces
  are comparable; the vertical lines are the *area-weighted* medians, not the unweighted
  ones.

**Not currently implemented:** kernel-density-estimate (KDE) plots and cumulative /
empirical-CDF plots. The histogram is a binned density, not a smooth KDE. Note that a
weighted ECDF is already computed internally by `spatial_stats.weighted_ks_statistic`, so
an area-weighted CDF/ECDF plot would be cheap to add on top of it if wanted — it just
isn't there yet.

### A note on file organization

Statistics and visualization currently share `morphometrics_stats.py`, and the new,
purely-statistical, simulation-validated core lives separately in `spatial_stats.py`. A
cleaner split would be plots-in-one-file / stats-in-another, but the useful seam here is
**new/validated (`spatial_stats`) vs legacy (`morphometrics_stats`)**, not plots-vs-stats:
external and `old_scripts/` analyses import the plotting functions *by name* from
`morphometrics_stats` (e.g. `from morphometrics_stats import histogram, barchart, …`), and
`statistics()` is intrinsically both (it computes tests *and* draws a violin). So a
plots/stats split would either break those imports or require re-export shims for little
practical gain, and is deliberately deferred.

---

## Spatial QC: is local variation signal or noise?

Distributions and permutation tests say *whether* conditions differ. They do not say
whether the triangle-to-triangle variation in a map of thickness or curvature is real
membrane structure or measurement noise, or at what spatial scale it lives. Two
complementary, opt-in tools answer that.

### `morphometrics variogram` — correlation length, nugget, sill

```bash
morphometrics variogram config.yml -n thickness                 # every class
morphometrics variogram config.yml -n curvedness_VV -c IMM --filter 'IMM:OMM_dist>40'
morphometrics variogram config.yml -n thickness --geodesic      # along-surface distance
```

For each surface it estimates the semivariogram γ(h) (half the mean squared difference
between triangles a distance h apart; robust Cressie–Hawkins estimator, area-weighted) and
fits γ(h) = nugget + sill·(1 − ρ(h; ℓ)) + drift·h². It also pools the per-bin sums across
the surfaces of each class (pairs are only ever taken *within* a surface) for a more stable
class-level fit. The command writes a folder (`--output`, default
`<config dir>/variogram_<feature>/`) holding `variogram.csv`, `report.txt` and one
`<class>_variogram.svg` per class. Rows carry the tomogram's group columns (e.g.
`condition`), so per-condition variograms can be compared directly. A study config can list
variograms under `variograms:`; `compare_batch` then runs them into
`<study output>/variograms/<name>/` ([dataset.md](dataset.md#variograms-in-a-study-variograms)).
Per surface and per class, `variogram.csv` reports:

| Column | Meaning |
|---|---|
| `ell` | correlation length — the scale of the structured variation |
| `nugget` | variance at zero separation (noise + sub-resolution structure) |
| `sill` | structured (spatially correlated) variance |
| `structured_fraction` | sill / (nugget + sill) |
| `drift` | smooth large-scale trend, absorbed so it is not mistaken for correlation |
| `neff` | A / (2πℓ²) — independent patches on the surface |
| `model` | `exponential` or `gaussian` correlated component (`--model auto` keeps the better fit) |
| `ok` | false when ℓ is not identifiable (runs to the max lag) — see design decision 2 |

The default distance is 3D (Euclidean), which needs only the CSV. It underestimates
along-surface separation where a membrane folds back on itself (two cristae a few nm apart
in 3D are far apart on the surface), so keep `--max-h` modest on folded membranes, or use
`--geodesic` (graph-tool and the `.gt` graphs; ~2–3× slower).

**Model choice matters for the nugget.** Neighborhood-averaged fields are smooth at short
range (γ rises parabolically). An exponential model can only follow that by driving the
nugget to zero, so on a synthetic smooth field with a known nugget of 0.25 the exponential
fit returns ≈ 0 and the Gaussian fit ≈ 0.24–0.30. `--model auto` (the command default)
picks whichever fits better; the library default (`fit_correlation_length`) stays
exponential for compatibility.

### The nugget is not a noise floor — use a split-half estimate

Curvature is computed over a `radius_hit` neighborhood, and thickness/offset over an
`average_radius` neighborhood. Neighboring triangles share most of their averaging window,
so their *noise* is correlated too, and the variogram cannot separate it from signal. The
nugget is artificially suppressed. On the example OMM, the thickness nugget fits to ≈ 0
while the split-half noise variance is 0.055 nm².

For the density-fit quantities, `measure_thickness --noise-estimate` measures the noise
directly. For a random sample of triangles (`--noise-samples`, default 5000) it fits the
bilayer twice, each time from a disjoint random half of the neighborhood's density
profiles. The two halves are independent and each has twice the full fit's noise variance,
so **var(A − B) / 4 = noise variance of the reported value**. Results go to
`work_dir/thickness_noise.csv`, one row per surface, for both `thickness` and `offset`:
`*_noise_var` (and a MAD-based `*_noise_var_robust`, since fits throw occasional outliers),
`*_total_var` (the field's area-weighted variance), and `*_reliability` =
1 − noise / total, the fraction of the map's variance that is signal. `variogram` picks this
file up automatically and reports `split_half_noise_var` / `split_half_reliability` next to
the fit.

On the example dataset (`average_radius` 12 nm):

| Surface | thickness noise SD | field SD | reliability (classical / robust) |
|---|---|---|---|
| OMM | 0.23 nm (robust 0.12) | 0.55 nm | 0.82 / 0.95 |
| IMM | 0.26 nm (robust 0.14) | 0.56 nm | 0.79 / 0.94 |

The thickness variogram on the same surfaces gives a Gaussian ℓ ≈ 7 nm.

Caveats: density profiles of adjacent triangles sample overlapping voxels, so the halves are
not perfectly independent and the noise is somewhat **under**estimated. Only triangles where
both halves fit contribute (`*_n_both` of `*_n_sampled`). It costs about two extra fits per
sampled triangle. The split-half applies only to quantities re-fitted from a neighborhood
(thickness, offset), not to curvature or distances.

## Caveats and open items

- **Non-Gaussian marginals** are the one untested dimension of the calibration work — the
  simulated fields are Gaussian, while real curvature/distance fields can be skewed. The
  permutation test is distribution-free and so unaffected; the N_eff-KS deserves a
  non-Gaussian check before it is trusted for a smooth, skewed feature.
- **ℓ for smooth features is genuinely not identifiable** from a single surface (no scale
  separation). This is a property of the data, not a bug; use the permutation test.
- **`morphometrics compare`** is a single-feature front end to `compare_batch`: per-tomogram
  summary tests plus `permutation_test` (with the flat/nested choice and a KS or
  Wasserstein effect size, `--distribution-statistic`) and `cluster_t_interval`, driven by
  the config `groups:` metadata — see [dataset.md](dataset.md#morphometrics-compare-a-spatially-aware-treatment-comparison).
  For designs it does not express, call `spatial_stats` directly on
  `Dataset.collect_feature` output.
- **`ks_statistics` still uses one `rad` for all features.** Per-feature ℓ (from
  `estimate_neff` where identifiable) would fix the anticonservatism for smooth distance
  fields; until then, do not quote `prad` for a smooth feature.

---

## Reproducing the validation

The numbers above come from Monte-Carlo simulations that generate spatially-correlated
Gaussian fields (via FFT, with a known correlation length) and measure how often each
method rejects a *true* null (calibration, robustness sweep, N_eff sensitivity, estimator
validation, bootstrap coverage). Those simulation scripts are not part of the package; ask
the authors if you want to rerun them. The library's own correctness is covered by
`tests/test_spatial_stats.py`,
`tests/test_feature_violin.py`, and the golden-file characterization tests in
`tests/test_statistics_golden.py` (which pin `statistics()`'s CSV output cell for cell, so
the refactor could be shown not to change any number for existing callers).
