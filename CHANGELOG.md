# Changelog

All notable changes to the Surface Morphometrics toolkit are documented here.
This project loosely follows [Keep a Changelog](https://keepachangelog.com/) and
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- **Statistics run about 3x faster.** On the full Drp1 study (`compare_batch`, 10
  analyses, 4 datasets) a run without the parquet cache went from 234 s to 64 s, and a
  warm-cache run from 82 s to about 50 s. Results are unchanged (identical p-values and
  report; other numbers agree to ~1e-14).
  - Surface CSVs are parsed with pandas' pyarrow engine (multithreaded, ~9x faster),
    falling back to the default parser when pyarrow is unavailable.
  - `Dataset.load(tomo, label, columns=[...])` reads and keeps only the columns an
    analysis uses (feature, area, filter properties, component ids); a full load is
    still available without `columns`.
  - The permutation tests (`permutation_test`, `paired_permutation_test`) score
    replicates in batches with one matrix product instead of a Python loop per
    replicate (~30x faster scoring; the same splits, so the same p-values), and the
    evaluation grid sorts the pooled values once instead of twice.
- **Post-curvature steps start faster and write surfaces faster.** Distances,
  thickness, flipping, components and patches no longer import pycurv (~4 s per
  command) just to hold the graph, and the `.vtp` surface is built with array
  operations instead of a per-triangle loop (~4x faster; the same points, triangles
  and arrays). `flip_normals` on a 133k-triangle IMM: 20 s -> 13 s. Sampling CSVs
  from `sample_density` and refinement are written with the shortest exact float
  format (`%.17g`), ~15% smaller and faster.
- **Mesh refinement is ~20% faster** (OMM, 81k triangles, 4 iterations: 616 s ->
  503 s, on top of the ~2x in 2.0.0b7). The bilayer and single-Gaussian fits use
  analytic Jacobians instead of finite differences (~25% faster fitting); each
  profile's spectrum for neighbor alignment is computed once per surface instead of
  once per neighborhood (bitwise-identical profiles); offset smoothing is vectorized
  with a threaded neighbor search (1.5x). Refined vertices agree with the previous
  version to 6e-5 nm, and final curvatures to ~1e-9 (no shape class changed).

### Fixed
- **Fresh conda installs could get a pycurv that doesn't run.** conda-forge now offers
  graph-tool 4, which renames `graph_tool.topology` (pycurv imports it), and on Linux the
  unpinned `environment.yml` already resolved to graph-tool 4.6. On macOS, graph-tool 4
  can only be installed next to conda's pymeshlab and napari by falling back to numpy 1.x,
  and pip then added a scikit-image wheel built for numpy 2. `environment.yml` now pins
  `graph-tool<4`, `numpy>=2.0` and `scikit-image>=0.25`, and lists `vtk` so pip no longer
  installs its own VTK wheel. `environment-ubuntu.yml` (held at graph-tool 2.65 and so
  at numpy 1.x) now installs scikit-image from conda too.
- `refine_mesh --tomogram` with a name that matches no tomogram (for example the
  segmentation's name, `TS_1_labels`) is now an error that suggests the right name,
  instead of printing "No MRC files found" followed by the next-step hint.
- The `np.bool` compatibility shim no longer overwrites numpy 2's own `np.bool`
  (which broke numpy internals such as `np.testing` once a pipeline step had run).

## [2.0.0b7] — beta

Statistics and plotting: a cross-tomogram violin command, a unified pairwise
significance tester, and spatially-aware comparison tools that treat the tomogram
(not the triangle) as the unit of replication. Plus consistent normal orientation
(beta), so curvature signs are comparable between tomograms.

### Added
- `morphometrics flip_normals` (**beta** — the heuristics are not yet validated across
  many datasets; always inspect the result before relying on it) orients each connected
  component's normals away from the estimated inside of the organelle, so curvature
  signs are comparable between tomograms instead of inheriting whichever direction the
  meshing step happened to produce. Every sign-sensitive quantity is flipped to match:
  the principal curvatures **swap as well as negate** (`kappa_1' = -kappa_2`,
  `kappa_2' = -kappa_1`), since pycurv keeps `kappa_1` as the maximum.
  `mean_curvature`(`_VV`), `shape_index_VV`/`_cat`, `min`/`max_curvature` and the
  normals follow; `gauss_curvature`(`_VV`) and `curvedness_VV` are even in the normal and
  are left alone. Orientation follows pycurv's sign convention, in which an outward
  normal on a convex surface gives *negative* mean curvature (measured on a meshed sphere
  of radius 24.99 nm with outward normals: `mean_curvature_VV = -0.0400 = -1/R`).
  Triangle winding is reversed on flipped components too, and the oriented `.vtp`
  publishes explicit normals (`n_v` as the active cell `NORMALS`, plus per-point
  `Normals`), so ChimeraX, ParaView and Blender shade it the same way whether they read
  stored normals or derive them from winding. Connected components are labeled as part
  of the step, so it runs straight after `pycurv` or `accept_refinement`. It works **in
  place**: the surface's own `.AVV_rh<N>.gt`/`.vtp`/`.csv` are updated, so
  `distances_orientations`, `sample_density`, `measure_thickness` and the statistics use
  the oriented surface with no extra configuration, and the originals are kept in
  `<work_dir>/unoriented_backup/`. Adds `component_number`, `normals_flipped` (relative
  to pycurv's original) and `orientation_locked`. Re-running decides from the current
  normals, so it leaves outward components alone and keeps every column later steps
  added; the bilayer `offset` from `measure_thickness` is negated with the normal. New
  docs: `docs/normals.md`.
- `morphometrics manual_flip <work_dir>/<name>.AVV_rh9.gt --labels 3,7` — the correction
  step after inspecting an oriented surface. It works on the file you just inspected, using the
  `component_number` stored in it, so the ids are exactly the ones reported and colored
  in ParaView. It flips **in either direction**, edits `.gt`/`.vtp`/`.csv` in place so
  you can iterate, and is an exact toggle: flipping twice restores every property
  bit-for-bit. The components it flips are locked, so a later `flip_normals` run keeps
  the choice.
- `flip_normals --exclude-labels '[SURFACE:]IDS'` (repeatable) keeps named components in
  pycurv's original orientation. Mainly for scripted reproducibility: once the answer for a dataset is known,
  recorded exclusions let one `flip_normals` call reproduce the corrected result.
  Prefer `manual_flip` interactively.
- `flip_normals --criterion {curvature,centroid}` chooses how outward is decided:
  negative area-weighted mean curvature (default; local, works on open sheets) or
  normals pointing away from the component's center of mass (assumes a star-shaped
  component). Both are always reported with a confidence, and components are flagged
  for manual checking when curvature cancels out or the two criteria disagree. On a
  cristae-rich IMM the two agree on 24 of 28 components, and on a closed OMM on 2 of 5;
  where they differ it is usually a component whose shape breaks the centroid
  assumption. The components that most often need correcting are small, disconnected
  tubes: an isolated crista fragment is oriented by its own tube geometry and can end up
  pointing the opposite way from cristae still attached to the IMM.
- `examples/vilas_2026/`: the Drp1 5-way comparison (Vilas et al. 2026) as one 140-line
  `compare_batch` study config, replacing four near-duplicate scripts (4,807 lines). The
  original 5-way script is in `legacy/` for side-by-side reading. `examples/mitochondria/`
  is renamed `examples/barad_medina_2023/`, and `examples/README.md` compares both
  examples with the scripts they replace.
- Named regions in `compare_batch`: a top-level `regions:` block names a class plus
  filters once; analyses use them as `region: X` or `subsets: [A, B]` (a subset may also
  say `{region: X}`). An analysis's filters add to a region's; regions cannot set a
  condition. Unknown names get a suggestion, region columns are checked against the data
  once, `features` lists each region's area coverage, and `new_study` drafts a commented
  regions block, a region-vs-region comparison and region-restricted analyses, plus
  commented `within:` (named after a second existing group) and `tests:` hints.
- Choosing what `compare_batch` tests: condition analyses accept their own `reference` /
  `pairs` (overriding `comparison:`; `reference: null` means every pair); `within:
  <group>` compares conditions only inside each level of another group (e.g. treatment
  within morphology), with violins grouped by level, a `within` column, and one
  correction family across levels; `tests:` selects among `mann_whitney`, `welch`,
  `ks_summary`, `wilcoxon`, `paired_t` and `permutation` (default all; dropping a test
  never changes another's adjusted p).
- `violin(separator_after=...)` accepts a list of positions.
- Configurable significance-star cutoffs: `statistics.star_cutoffs` takes `standard`
  (default), `legacy`, or a list of p-value thresholds (one star per threshold). Used by
  `violin`, `compare_batch` (violins, `tests.csv` star columns, `report.txt`) and the
  mitochondria extras; the report's header states the cutoffs in use.
  `significance_stars`, `apply_correction`, `pairwise_tests` and `paired_tests` take a
  `cutoffs` argument.
- One structure for every comparison in `compare_batch`: an analysis compares named
  `subsets:` of triangles on one feature, and each subset sets `class`, `filters` and/or
  `condition`. Subsets that differ by condition get the unpaired tests; subsets measured
  in the same tomograms (different classes, or one class split by filters, e.g. IBM vs
  junction vs cristae) get the paired tests. Mixing condition with class or filters is
  refused with an explanation. `class:` (conditions from `comparison:`) and
  `compare: classes` remain as shorthands. Filter subsets warn when their filters overlap
  (reporting the shared area) or when they filter on the feature being compared.
- `morphometrics features config.yml` lists what can be compared: classes, how tomograms
  fall into groups (reporting a broken `groups:` block instead of failing), and each
  class's columns with a one-line meaning and how many surfaces carry them.
- `morphometrics new_study config.yml` appends a starter study to the config: groups
  guessed from shared tomogram-name prefixes, a `comparison:` block, one analysis ready
  to run, and every other comparison the data supports as commented-out lines (including
  class and filter `subsets:` examples). `--print` shows the draft without writing it.
- `compare_batch` writes `report.txt`: each comparison in words, with both values, which
  is higher, the per-tomogram and whole-distribution tests with adjusted p-values, and
  caveats (fewer than 3 tomograms in a group; a p-value at its floor, and whether
  correction then keeps it above 0.05).
- `docs/getting_started.md`, "Your first comparison": `features`, `new_study`,
  `compare_batch`, then the report, with the three kinds of comparison.
- `compare_batch` analyses take `ylim: [low, high]` for the violin's y axis (the top is
  raised if star brackets need room); `morphometrics_stats.violin` gains `ylim=`.
- `compare_batch` can draw significance stars on its violins: `stars: mwu | ttest | none`
  in `comparison:` (default `none`), overridable per analysis. Stars come from the
  per-tomogram summary test (Wilcoxon / paired t for `compare: classes`) and its
  corrected p-value; violins are drawn at the end of the run so a batch-wide correction
  is applied first, and brackets are drawn only for the pairs the design asks for
  (`reference` / `pairs`). The `colors:` map of `compare: classes` analyses is now
  documented and validated.
- Mistakes in a statistics config stop with an explanation instead of running wrongly
  or producing empty output. Unknown settings in `comparison`, `analyses`, `statistics`
  and `datasets` entries are errors with a did-you-mean suggestion (a misspelled
  `filter:` used to run the analysis unfiltered). A feature, class or filter column the
  data does not have names what each class does have and the closest match
  (`compare_batch`, `compare`, `violin`), all problems reported at once; a missing
  comparison group lists the defined groups, or shows a starter `groups:` block.
  Backed by `Dataset.columns` / `MultiDataset.columns` (header-only reads) and
  `dataset.explain_missing`.
- `compare_batch` prints the per-tomogram summary tests for condition analyses (they
  were only in `tests.csv`), and `compare` / `compare_batch` mark exact p-values.
- `compare_batch` analyses with `compare: classes` compare membrane classes against each
  other within one condition (e.g. OMM vs IMM vs ER in vehicle cells). Because every
  tomogram contributes each class, the tests are paired: Wilcoxon signed-rank and paired
  t on the per-tomogram summaries (`morphometrics_stats.paired_tests`), and a permutation
  test that swaps the class labels within tomograms
  (`spatial_stats.paired_permutation_test`; exact when 2ⁿ ≤ reps, floor 2 / 2ⁿ). The
  pooled test shifts each tomogram's classes by their combined median first, so large
  differences between tomograms do not hide the pairing. Supports `classes`,
  `condition`, `reference`, `pairs`, `center`, CIs on the per-tomogram difference, and
  multiple-comparison correction over the class pairs.
- Multiple-comparison correction. `violin --correction`, `compare --correction` and
  `compare_batch` (`--correction` / `comparison.correction`, plus
  `--correction-family` / `comparison.correction_family: analysis | batch`) adjust
  p-values with `holm` (default), `fdr_bh`, `bonferroni`, or `none`. Raw p-values are
  kept; adjusted ones are written alongside (`*_p_adj`, `p_value_adj`,
  `p_permutation_adj`, with `correction` and `n_comparisons`), and stars are computed
  from the adjusted p. Backed by `morphometrics_stats.adjust_pvalues` /
  `apply_correction` (checked against statsmodels) and a `correction=` argument to
  `pairwise_tests`. The legacy `statistics()` output is unchanged.
- Multi-dataset comparisons: a top-level `datasets:` block federates several separately
  processed runs (each its own `work_dir`) into one comparison, via the new
  `surface_morphometrics.multidataset.MultiDataset`. Units are namespaced
  `<dataset>/<tomogram>` (so the nested permutation floor counts tomograms correctly and
  names may repeat across runs), each dataset carries its own validated `groups:`, and every
  tomogram gets an implicit `dataset` group. A dataset with no data is an error unless marked
  `optional: true`. `compare`, `compare_batch` and `variogram` accept such configs.
- `dataset.PickleDataset` serves a legacy `Experiment` pickle through the `Dataset`
  interface (a migration path for runs whose CSVs are gone), loading script-written
  pickles (`__main__.Experiment`) without `__main__` injection; `Dataset.from_work_dir`
  discovers tomograms from surface CSV names when the segmentation folder has moved.
- `morphometrics compare_batch study.yml` — runs a config `analyses:` list across the N
  conditions of a `comparison:` block, at both the per-tomogram summary level (violins,
  Mann-Whitney / Welch / summary KS) and the pooled-distribution level (permutation test
  with its floor + cluster CIs), into tidy `summary.csv` / `tests.csv`. Per-analysis
  `filters`, `statistic`, `ci_statistic`, `distribution_test`, `min_triangles`; `--only`,
  `--conditions`, `--split-components`, fixed seed. Replaces the bespoke Drp1
  `stats_grouped.py` driver, whose 5-way output it reproduces exactly.
- `compare --conditions A B` picks two buckets of a group that has more.
- `groups:` buckets accept a single glob string, and two explicit forms: `"*"` (every
  tomogram) and the reserved word `rest` (every tomogram no other bucket in the group
  claimed; at most one per group).
- `compare_batch` `comparison.pairs` tests exactly the listed condition pairs -- e.g. a
  2x2 design comparing treatment vs vehicle within each morphology.
- `examples/barad_medina_2023/` (was `examples/mitochondria/`): the paper's `old_scripts/mitochondria_statistics.py` (974
  lines) ported to a `compare_batch` study config plus a ~150-line extras script (areas,
  ER-contact fractions, 2D histograms).
- `morphometrics variogram config.yml -n F` — opt-in spatial QC of a per-triangle feature:
  per-surface and per-class pooled semivariograms (3D distance from the CSV, or
  `--geodesic` on the graph), fitted for correlation length, nugget, sill, structured
  fraction, drift and N_eff, written to a `variogram_<feature>/` folder (`variogram.csv`,
  `report.txt`, a plot per class) or, from a study's `variograms:` block, alongside it.
  Backed by new `spatial_stats.euclidean_semivariogram`, poolable `VariogramSums`,
  `summarize_variogram_fit`, and a `model=` choice in `fit_correlation_length`
  (`exponential` default, `gaussian`, or `auto`): an exponential model fits a smooth
  (neighborhood-averaged) field by zeroing the nugget, the Gaussian one recovers it.
- `measure_thickness --noise-estimate` — split-half measurement-noise estimate: a sample of
  triangles (`--noise-samples`, default 5000) is re-fit from two disjoint random halves of
  its neighborhood, and var(A − B)/4 estimates the noise variance of thickness and offset
  (plus a MAD-robust version and reliability = 1 − noise/total). Written per surface to
  `work_dir/thickness_noise.csv` and reported by `variogram`, because the variogram nugget
  of a neighborhood-averaged field is suppressed and is not a noise floor.
- `morphometrics compare config.yml -n F -g GROUP` — a spatially-aware treatment
  comparison of one feature between the conditions of a config `groups:` block, per
  membrane class. Effect size is an area-weighted KS (or `--distribution-statistic
  wasserstein`) between the pooled condition distributions; the p-value comes from a permutation test
  that treats the tomogram as the unit of replication (flat, or nested at the tomogram
  level with `--split-components`), and reports the permutation floor; per-condition means
  come with `cluster_t_interval` CIs. Composes with `--filter` (e.g. compare cristae).
  Writes a `compare_<feature>_<group>/` folder (see "One engine" below). New docs:
  `docs/dataset.md`.
- `dataset.Dataset.collect_feature` — the shared per-unit `(values, areas)` collection now
  backing both `violin` and `compare`, so filtering, selection, and the parquet cache are
  consistent across commands (the `violin` command now reads through it and gains the
  cache). Directly consumable by `spatial_stats` for bespoke comparisons.
- `morphometrics violin config.yml --feature F` — one violin per membrane class, one
  point per tomogram, from an area-weighted mean / median / histogram-peak (mode) of
  the feature per surface. Classes lacking the feature are skipped. `--test {mwu,ttest}`
  annotates significance stars from paired tests between classes (see "One engine"
  below) and writes a `violin_<feature>_<statistic>/` folder.
- `violin --filter '[CLASS:]PROPERTY OP VALUE'` (repeatable, ANDed) keeps only triangles
  matching a per-class comparison before summarizing — e.g. `--filter 'IMM:OMM_dist>=20'`
  isolates cristae; a range is two filters. Mirrored by a `statistics.filters` config
  block, recorded in the plot title and per-unit CSV. Backed by the new
  `surface_morphometrics.surface_filters` module (structured, no `eval`, serializable).
- `violin` unit selection, choosing which surfaces enter the analysis (distinct from
  filtering triangles within them): `--include-tomograms` / `--exclude-tomograms` take
  names or glob patterns (`'TF*'`, `'?E*'`), replacing hardcoded name lists and
  filename-character hacks; `--min-triangles` / `--min-area` drop surfaces or organelles
  too small to be reliable points. Mirrored by `statistics.{include_tomograms,
  exclude_tomograms,min_triangles,min_area}` config keys; dropped-unit counts are
  reported. Backed by the new `surface_morphometrics.surface_selection` module.
- `surface_morphometrics.dataset.Dataset` — a lazy, metadata-aware index of a run's
  surfaces, successor to `morphometrics_stats.Experiment`. Keeps the `dataset[tomo][class]`
  access but reads each surface's CSV on demand (assembling the index only globs
  filenames), and carries per-tomogram metadata from a config `groups:` block that maps
  tomograms to buckets (condition, morphology, ...) by name or glob — replacing the
  hardcoded `conditions = [...]` lists and `key[1] == "F"` filename hacks. Group
  assignment is validated at load (every included tomogram in exactly one bucket per
  group, or a clear error). Metadata-aware selection via
  `dataset.surfaces(label="IMM", condition="Tg")`. Documented `statistics:` / `groups:`
  blocks in `config_template.yml`. `Experiment` stays importable for the pickle scripts.
- `Dataset` parquet parse-cache (opt-in via `statistics.cache` or `Dataset(cache=...)`):
  each surface's parsed table is cached to parquet keyed by the source CSV's path/mtime/
  size, so a later run skips the CSV parse — ~4x faster warm reads on a 400k-triangle
  surface (79 ms vs 309 ms), parquet ~2x smaller than the CSV. The key changes when a
  surface is re-run, so a stale cache is never used, and stale entries are pruned. Cache
  writes degrade gracefully to a warning if pyarrow is unavailable. `Dataset.to_pickle()`
  / `to_experiment()` export a materialized `Experiment` for older pickle-based scripts
  (documented as a convenience snapshot, not the cache, given the numpy-version caveat).
- `surface_morphometrics.spatial_stats` — spatially-aware distribution comparison.
  Triangles are strongly autocorrelated, so a pooled two-sample test with n = n_triangles
  is wildly anticonservative (Type-I ~0.9 under H0 in simulation). Provides:
  - `permutation_test` — assumption-light default; an area-weighted KS D / Wasserstein
    effect size with a p-value from permuting the condition label across tomograms.
    Validated calibrated with full power.
  - Effective sample size: `kish_neff`, `neff_from_neighbors`, a geodesic semivariogram
    with a nested-fit correlation length, and `neff_from_correlation_length` = A/(2πℓ²).
    Works for rough features (e.g. curvedness); reports non-identifiability for smooth
    ones (e.g. IMM-distance), where the permutation test should be used instead.
  - `cluster_t_interval` / `cluster_bootstrap` — confidence intervals that resample /
    summarize whole tomograms (coverage ~0.86 / ~0.77 at nominal 0.90, vs ~0.20 for the
    i.i.d. triangle bootstrap).
- Golden-file characterization tests pinning `statistics()`'s CSV output (raw stats byte-for-byte; pairwise rows cell for
  cell, numbers to 1e-12, so last-digit float noise across scipy versions passes).

- One engine behind `violin`, `compare` and `compare_batch`. `violin` and `compare` now
  build a one-off study in memory and run it through the `compare_batch` engine, so the
  same data and settings give the same numbers in all three, and every command writes the
  same folder: `report.txt`, `summary.csv`, `tests.csv` (only when something was tested),
  `units.csv`, and figures.
  - `units.csv` (new, all three commands): one row per plotted point (tomogram or
    organelle) with its analysis, class/subset, condition, `within` level and value, for
    re-plotting or your own statistics.
  - `violin` gains `--class` (repeatable; default every class with the feature),
    `--condition` (only the tomograms of one bucket of `-g`), `--unpaired`, `--correction`,
    `--seed`, `--output`, and works on multi-dataset configs (all tomograms pooled, or one
    `--condition`). Its report names the tomograms left out of each paired test.
  - `compare` gains `-c/--class` and `-r/--region` (repeatable), `--reference`,
    `--within`, `--tests`, `--stars`, `--distribution-statistic`, `--no-plots`, and any
    number of conditions. `-g` defaults to `condition`.
- New `compare_batch` analysis settings:
  - `paired: false` on a `compare: classes` / `subsets:` analysis tests the subsets as
    independent groups (Mann-Whitney / Welch / summary KS, and a permutation test across
    units) instead of pairing them by tomogram. Use it to reproduce the pre-b7 `violin`
    tests, or when the subsets do not come from the same tomograms.
  - `distribution_statistic: ks | wasserstein` (in `comparison:` or per analysis) chooses
    what the pooled-distribution permutation test measures; `tests.csv` names the column
    after it (`ks` or `wasserstein`).
  - `tests: none` makes an analysis plots-and-`units.csv` only.
  - `bins` (histogram bins for `statistic: peak`, default 100) and `figsize`
    (`[width, height]` of the violin, inches).
- Paired tests report missing classes: when a tomogram has one class of a pair but not
  the other (e.g. no ER segmented), it is left out of that pair; the log and report name
  it, and `tests.csv` gains `n_only_a` / `n_only_b`. When the number of pairs limits how
  small the Wilcoxon p can be (2 / 2^n), a note says so.
- Organelle-level class comparisons (`violin --split-components`, or `paired: false` with
  `--split-components`) report the intraclass correlation, design effect and effective n
  per class (log, `summary.csv`, `report.txt`) and warn when organelles cluster by
  tomogram (ICC ≥ 0.5 or design effect ≥ 1.5). The tests stay flat: one point per
  organelle is the question being asked.
- Variograms in a study: a top-level `variograms:` block (name, feature, classes or
  region, filters, and the `variogram` command's settings) runs with `compare_batch` into
  `<output>/variograms/<name>/`. `--only` accepts variogram names; `--no-variograms`
  skips them. `morphometrics variogram config.yml` without `-n` runs the block. Variogram
  rows now carry the tomogram's group columns (e.g. `condition`).
### Changed
- Documentation website at [baradlab.com/surface_morphometrics](https://baradlab.com/surface_morphometrics/)
  (MkDocs Material, rebuilt on every docs change), with links to the hands-on courses.
  The README is now a short landing page (406 → 81 lines): installation details,
  the step-by-step pipeline guide, patches/components, export and troubleshooting
  moved verbatim into `docs/installation.md`, `docs/pipeline.md`, `docs/patches.md`,
  `docs/export.md` and `docs/troubleshooting.md`. CLI hints now link to the site.
- `examples/barad_medina_2023/` uses `regions:` for the IBM / junction / crista split and
  `within: morphology` instead of hand-built treatment × morphology buckets (the 24
  analyses expand to exactly the previous ones). Its UF3 / TE1 exclusion is now written on
  the datasets that hold them. (Earlier runs of the example included both tomograms,
  because top-level exclusions were ignored by `datasets:` configs; see Fixed.)
- `compare_batch`'s default per-tomogram summary is `median` (was `peak`), which needs no
  histogram range and resists long tails. Analyses that set `statistic` are unchanged.
- In `compare_batch`'s `tests.csv`, condition comparisons name their pair
  `condition_a` / `condition_b` (as `compare` does) instead of `class_a` / `class_b`,
  which in a condition row held conditions while `class` held the membrane class. Paired
  rows name their pair `subset_a` / `subset_b`, with `class_a`/`class_b` and
  `filter_a`/`filter_b` describing each side; their summary rows gain `subset`.
- In `compare_batch`, `reference:` now limits the per-tomogram summary tests too, not
  only the pooled test, so a 5-condition design with a reference runs 4 summary tests
  per analysis instead of 10 and corrects over 4. `comparison.all_summary_pairs: true`
  keeps every pair at the summary level, reproducing earlier output.
- `pyarrow` is now a declared dependency (`pyproject.toml`, both environment files). It
  backs the `Dataset` parquet parse-cache and was already installed everywhere as a
  dependency of `starfile`; declaring it keeps the cache from depending on another
  package's requirements. The cache itself stays opt-in (`statistics.cache`).
- Factored the pairwise significance testing out of the violin command into a shared
  `morphometrics_stats.pairwise_tests()`, and rewrote `statistics()` to delegate to it
  (output verified byte-identical for existing callers).
- `geodesic_semivariogram` accepts a `mask` (filtered subsets; paths still run through the
  whole surface) and can return its poolable sums.
- `measure_thickness` measures every membrane in `segmentation_values` when
  `thickness_measurements.components` is omitted, as distances and refinement already
  did (it used to measure none). An explicit empty list still measures none.
- Docs: a README "Inputs" section (integer label volumes, the pixel size in the MRC
  header, units, matching tomograms), a glossary for `report.txt` in getting_started, and
  a dictionary of every `summary.csv` / `tests.csv` / `units.csv` column in dataset.md.
  The README's patch-analysis section describes the current in-place, prefixed columns,
  and its refinement section says pycurv runs once, at the end.
- More docs for new users:
  - README "Choosing parameters" (`target_area`, `octree_depth`, `radius_hit`, the two
    averaging radii, `cores`) and "Running time" (measured per step on one tomogram).
  - A Troubleshooting section grouped by symptom: missing files, prompts, re-running steps,
    unexpected values.
  - A config for the segmentation-only `example_data/`.
  - getting_started: one-condition studies, and how many tomograms a test needs.
  - statistics.md opens with the command-line tools and moves the Python API to a
    second table.
  - quantifications.md headings are the exact (case-sensitive) column names, with units,
    `avg_normals_*`, and a corrected `average_width`: it is the whole surface's
    thickness, not a per-component width. The never-produced `Subcompartment` entry is
    gone, and `morphometrics features` now describes `average_width` the same way.
  - `Install.md` (an outdated Apple Silicon workaround) is removed.
- "Next:" hints name the config file you actually passed instead of `config.yml`, and
  point to the online docs, since pip installs have no `docs/` folder.
- The pipeline now hands off to the cross-tomogram statistics: the "Next:" hints after
  `distances_orientations`, `measure_thickness` and `stats` point to `morphometrics
  features` and the getting-started guide (not only the pickle and histograms), `compare`,
  `violin` and `variogram` print where their report is, and the README's pipeline table,
  Quick start and statistics section lead with `features` → `new_study` → `compare_batch`
  (`stats` and its pickle are listed as optional, for pandas).
- `compare` and `compare_batch` default to 5000 permutation replicates (`compare` used
  2000). With exact enumeration of small designs this rarely changes a p-value; pass
  `--reps 2000` to match older sampled results.
- Internal consolidation, with no change to any output (the stats regression and the
  pipeline CSVs are byte-identical before and after):
  - Graph writing goes through a new `graph_io` module: `export_csv`, which
    `intradistance_verticality` still re-exports; `save_graph_outputs` for the
    .gt/.vtp/.csv files; and the `np.bool` shim.
  - Segmentation and tomogram listing go through `surface_files.segmentations_in` and
    `tomo_bases_in`. Both are sorted, so batch steps now process files in name order.
  - The cores check is shared by `pycurv` and `curvature`, which both now use the same
    y/N prompt.
  - Statistics config access goes through `config_utils`: `statistics_settings`,
    `base_filters`, `require_analysis_keys` and `config_dir`. Surface iteration goes
    through `multidataset.iter_surfaces`, and weighted mean, variance and t-intervals
    through `spatial_stats`.
  - Leftover `work_dir` fallbacks after `load_config` were removed, along with the
    `thickness_measurements` fallback in `sample_density` (`load_config` already handles
    that legacy setting).

- One density-profile normalization everywhere: profiles are averaged first, then
  inverted, shifted and scaled (`_thickness_worker.normalize_profile`,
  `neighborhood_profile`, `global_profile`).
  - **Thickness:** already worked this way and is unchanged. One difference: the
    surface average now skips linescans that left the tomogram rather than averaging
    whatever samples they have, and the plotting copies skip them too.
  - **Refinement:** used to normalize each profile before averaging. That covered the
    per-triangle Gaussian offsets, the xcorr reference, the global centering fit, and
    the before/after average profiles in the diagnostics.
  - **Why:** normalizing each noisy linescan first (subtracting its own minimum, a
    noise extreme, then rescaling) flattened the average: leaflet heights came out about
    2.5× lower.
  - **Effect on two test membranes:**
    - Split-half precision of the offsets improves by 5–14%.
    - Recovery of a known injected shift is unchanged.
    - Per-triangle offsets move by a median of about 0.02 nm (about 0.01 nm after the
      25 nm offset smoothing).
    - The diagnostic average profiles show taller peaks.
- Profiles are normalized per nm, so fitted peak heights no longer depend on the
  sample spacing.
  - **Before:** at 0.5 nm spacing, the global fit's leaflet heights sat on the fit's
    0.04 upper bound and thickness read about 0.24 nm low.
  - **Now:** IMM matches its 0.25 nm result to within 0.01 nm.
  - Default runs (0.25 nm spacing) are bit-for-bit unchanged.
  - Heights still depend on `scan_range`, which sets how much baseline the profile
    includes.
- One bilayer fit and one acceptance rule everywhere (`_thickness_worker.fit_bilayer`).
  - **The rule:** a bilayer whose two leaflets are visible is accepted on R² > 0.6. A
    locally merged one is accepted only through the global prior's recovery tier.
  - **Fit geometry, every tier:** a fit is rejected when it rests on a bound or
    describes leaflets the data doesn't contain:
    - its thickness is within 0.15 nm of the 2 or 7 nm limit;
    - its leaflet width is on the 2.2 nm upper bound (a blurred profile the model
      can only match with ever-wider leaflets);
    - either fitted leaflet center lies outside the fitted window.
    A fit on the 0.8 nm lower width bound is still accepted: those read normal
    thickness.
  - **Effect on outputs:** this is a pure filter. On the example tomogram it rejects
    2.9% (OMM) and 6.6% (IMM) of previously accepted triangles, mostly the thick tail
    (rejected triangles read 4.3 / 4.9 nm). Mean thickness drops 0.04 / 0.07 nm, SD
    0.61 → 0.51 / 0.63 → 0.54 nm, and the 99th percentile 4.9 → 4.3 / 5.8 → 5.1 nm.
    Every kept triangle's value is unchanged. Rejections concentrate at mesh edges and
    at normals near the missing wedge, and the share of fits with a different but
    equally good solution falls from 0.37 / 0.57% to 0.23 / 0.35%.
  - **Global average:** the prior and the reported `average_width` are now one fit
    under one gate. Previously the prior had no R² or thickness check, so a surface
    could get a prior from a poor fit while its reported width was NaN.
  - **Minimum points:** bilayer fits need at least 7 window points (the model has 6
    parameters). Refinement used to accept 5; those triangles now get their position
    from the single-Gaussian fallback.
  - **Refinement's final thickness readout** now uses the same algorithm, prior and
    averaging radius (`thickness_measurements: average_radius`) as `measure_thickness`,
    so the two numbers agree. Resolved and recovered triangles are reported
    separately: the resolved count still shows whether refinement sharpened the
    bilayer, and the summary histogram shades recovered triangles.
  - **Refinement diagnostics** fit the average profile with this shared fit instead of
    the old separate-width model. The convergence plot shows the leaflet width and
    thickness, and the stats CSV has `avg_profile_width` instead of
    `avg_profile_sigma1/2`.
- Every worker pool goes through `parallel.run_chunks`:
  - It uses spawned workers. `measure_thickness` used to fork on Linux, which can
    deadlock once graph-tool/OpenMP is loaded, and spawn on macOS.
  - The config's `cores` is respected everywhere. `measure_thickness` used every CPU.
  - Large arrays are shared through a memory-mapped temporary file rather than
    copied into each worker. On IMM this took plain spawn from 92 s to 72 s (fork:
    about 60 s).
  - Results are identical.

### Removed
- Unused code:
  - `morphometrics_stats.scatter_regression`;
  - `interdistance_orientation.head_to_head_distance_SURFACE`;
  - `mrc2xyz.convert_mitochondria`;
  - the legacy pycurv workflows in `curvature_calculation` (only `new_workflow` and
    `extract_curvatures_after_new_workflow` remain);
  - the unused thickness helpers `sinc`, `dual_sinc`, `gauss`, `fit_gaussian`, `func`,
    `peak_fit` and `find_two_peaks`;
  - `_thickness_worker.init_worker`'s never-used `raw_average` / `rolling_xcorr`
    options;
  - `feature_violin.collect_feature` (use `Dataset.collect_feature`);
  - `surface_selection.describe_selection`;
  - superseded by the shared fitter: `measure_thickness.find_mins` (now
    `_thickness_worker.bilayer_window`), `_thickness_worker.compute_thickness_chunk`
    and `init_local_thickness_worker`, and `refine_mesh.compute_local_thicknesses_parallel`
    (now `measure_local_thickness`).

### ⚠️ Breaking changes
- Significance stars use the standard cutoffs by default: `*` p < 0.05, `**` p < 0.01,
  `***` p < 0.001, `****` p < 0.0001. Earlier versions used `***` p < 0.005 and `****`
  p < 0.001, so a p between 0.001 and 0.005 now gets `**` instead of `***`, and one
  between 0.0001 and 0.001 gets `***` instead of `****`. p-values are unchanged. Set
  `statistics: {star_cutoffs: legacy}` to reproduce older figures. The legacy
  `statistics()` helper used by the published scripts keeps the old cutoffs.
- `violin --test`, `compare` and `compare_batch` now correct for multiple comparisons
  by default (Holm), so their stars and significance calls are stricter than in earlier
  betas for the same data. Pass `--correction none` for the previous, uncorrected
  behavior.
- An empty `groups:` bucket (`[]` / `null`) is now an error instead of an implicit
  "everything else" bucket (unreleased behavior from earlier on this branch): write `rest`
  for the remainder or `"*"` for every tomogram.
- `statistics()`'s pairwise CSV renames its KS columns `KStest_Stars` / `KS` / `P_KS`
  to `KS_summary_Stars` / `KS_summary_stat` / `P_KS_summary`, to make explicit that this
  KS compares per-tomogram summary statistics, not pooled triangle distributions. Column
  order is unchanged, so positional readers are unaffected.
- **Output folders replace the old file names.** `violin` no longer writes
  `work_dir/<feature>_<statistic>_violin.{svg,png,csv}` and `…_violin_tests.csv`; it writes
  `<config dir>/violin_<feature>_<statistic>/`. `compare` no longer writes
  `work_dir/<feature>_<group>_compare.csv`; it writes `<config dir>/compare_<feature>_<group>/`.
  `variogram` no longer writes `<feature>_variogram.csv` and
  `<feature>_variogram_<class>.svg`; `--output` is now a folder (default
  `<config dir>/variogram_<feature>/`) holding `variogram.csv`, `report.txt` and
  `<class>_variogram.svg`. The columns are those of `compare_batch` (`summary.csv`,
  `tests.csv`, `units.csv`): per-tomogram values are in `units.csv`, test results in
  `tests.csv` with a `level` column. Pass `--output` to choose the folder. Update any
  script that reads the old files.
- **`violin --test` pairs the classes by tomogram.** Every class is measured in the same
  tomograms, so the tests are now a Wilcoxon signed-rank (`--test mwu`) or paired t-test
  (`--test ttest`) on the per-tomogram differences, which is usually more powerful.
  Tomograms missing a class are left out of that pair and named. Pass `--unpaired` (or
  `paired: false` in a study) for the earlier independent Mann-Whitney / Welch tests; with
  `--correction none` they reproduce earlier p-values exactly.
- **`compare` runs the full test set.** Besides the pooled permutation test it reports the
  per-tomogram Mann-Whitney, Welch and summary-KS tests, corrected together across every
  class and pair of the run (one correction family). `--tests permutation` keeps only the
  pooled test. `compare` now compares every condition of the group (or `--conditions`,
  repeatable or comma-separated: `--conditions Ctl,Drug`) instead of exactly two.
- **`compare -s` now chooses the per-tomogram summary** (`median`, `mean`, `peak`, `std`;
  default `median`), as in `violin` and `compare_batch`. The whole-distribution statistic
  moved to `--distribution-statistic ks|wasserstein`. `-s ks` / `-s wasserstein` still work
  in this beta, with a note, and will be removed in the next.
- **`--component-column` is removed** from `compare` and `violin`. Both use
  `component_number`, which is what the pipeline writes.
- `violin --split-components` still tests organelles as independent units (p-values
  unchanged), and now also reports the ICC and warns when it is high (see Added).

### Fixed
- **`refine_mesh` is about twice as fast.** The lightweight graph built between
  iterations set its two vector properties one triangle at a time, which costs ~1 ms per
  triangle with VTK's float32 arrays: 225 s per iteration on an 81k-triangle OMM, half
  of the whole run. It now writes each property in one call (<0.1 s); the graph is
  identical.
- **`refine_mesh` no longer runs out of memory smoothing large meshes** (#65, thanks
  @neumann-alexander). Offset smoothing used to hold every triangle's neighbor list at
  once (over 128 GB on a 960,000-triangle mesh); it now works through the triangles in
  batches, with bit-for-bit identical results. The batch size is
  `mesh_refinement: smoothing_batch_size` (default 128); there is no need to change it.
- **Lopsided bilayers** (one leaflet much denser than the other, such as a Gram-negative
  outer membrane, whose LPS leaflet is about twice as dense) now refine and measure
  correctly. Before, about a third of triangles were centered about 2 nm off, on the
  dense leaflet, and a surface average sitting just under the leaflet threshold was
  called a single peak, so it gave no centering or prior at all. On two outer-membrane
  tomograms:
  - The surface average is gated at a quarter of the stronger leaflet's height rather
    than half (it has far less noise than any neighborhood), so a 2:1 bilayer is fitted
    (R² 0.99, 3.8 nm) rather than called a single peak.
  - Per triangle, the gate becomes half the surface average's own leaflet ratio,
    between 0.2 and 0.5. Balanced membranes keep about 0.5; these outer membranes get
    about 0.25. Thickness is measured on 75% of triangles instead of 66% (Position_9_2).
  - When a triangle's bilayer fit is rejected, refinement centers it by matching its
    profile against the surface average, not with a single Gaussian, which sits on
    the denser leaflet. Triangles centered more than 0.7 nm off: 30–33% before, 0–3%
    now. These show as `template` in the fit-method summary.
  - The recovery tier checks a merged triangle's center against that same template
    match instead of a single Gaussian, which on a lopsided bilayer disagreed with
    every correct center.
  - A bilayer seen only through a lowered gate must also look like a membrane: leaflets
    at most 5 nm apart, no wider than 1.6 nm, with a dip of at least 15% between them;
    per triangle it must also agree with the template center. Without these checks,
    the lower gate turned a single peak beside neighboring density into a bilayer in
    31 more of 180 synthetic cases; with them, it accepts exactly the cases the old gate
    did.
  - Balanced membranes are essentially unchanged: refining a mitochondrial IMM and OMM
    gives the same global fits and convergence, and final surfaces within 0.01 nm
    (median) of the previous release, with no triangle moved more than 1 nm; the
    ~5% of triangles that used to fall back to a single Gaussian now use the template.
  - refine_mesh reports the surface average's leaflet height ratio and the
    per-triangle cutoff it sets, e.g. `Average leaflet height ratio: 0.53
    (per-triangle cutoff 0.26)`.
  - `tests/test_unbalanced_bilayer.py` keeps an eye on this, with real profiles from
    both tomograms (`tests/data/unbalanced_bilayer_profiles.npz`, 180 KB).
- `measure_thickness` no longer crashes at the very end (after every surface's results
  were already saved) when a membrane's surface-average profile does not resolve a
  bilayer, which is common on unrefined surfaces. The summary plot now leaves out
  unresolved surfaces, shows a class with a single surface as a point, and labels only
  the classes it plots; `violin.csv` lists only resolved widths. The t-test runs only
  with at least two surfaces in each of two classes.
- `make_meshes` no longer reports success from a `.ply` left by an earlier run: the old
  file is removed first, and a nonzero exit from the meshing step counts as a failure
  even if it wrote a partial file.
- `distances_orientations` now uses `distance_and_orientation_measurements: tolerance`
  (default 0.1) for intra-surface distances. It was hard-coded to 0.001. On the example
  OMM, 53 of 81,184 triangles (0.07%) gain a `self_dist_min` they previously missed;
  existing values change by at most 0.01 nm.
- `surface_verticality(..., exportcsv=True)` wrote its CSV to a name missing one
  character of the stem (`.gt` was stripped as if it were four characters).
- `refine_mesh --iterations`, `--damping` and `--xcorr` had no effect: the config
  defaults (6 iterations, damping 0.9, cross-correlation on iterations 1–3) always won.
  The command line now overrides the config, which overrides the defaults, and `--help`
  states the real defaults (it advertised 5 / 0.6 / max-offset 5.0 / Laplacian 1 /
  lambda 0.3). Runs that passed these flags got the defaults; rerun them if the flags
  mattered.
- Surfaces are paired with the tomogram whose name is the longest prefix of the
  segmentation's name (as `validate` already reported). `sample_density` and
  `refine_mesh` matched any name starting with the tomogram's, so with `TS_1.mrc` and
  `TS_10.mrc` the `TS_10` surfaces were also sampled against `TS_1`'s density (the last
  one written won). `sample_density` also no longer re-samples leftover
  `_refined_iter*` graphs, and `refine_mesh --tomogram TS_1` no longer also selects
  `TS_10`. Check sampling/thickness results of datasets with such names.
- `measure_thickness` crashed (IndexError) on surfaces whose name has fewer than five
  `_`-separated parts (e.g. `TE1_OMM`), and on longer names filled
  `component_list.csv`'s `Component Number` (and the per-surface fit-plot name) with an
  arbitrary part of the tomogram name. It is now the number ending the surface name, or 1.
  `measure_thickness` also no longer picks up a label that merely ends with another
  (`pOMM` for `OMM`), and a surface whose average profile is flat no longer raises a
  TypeError.
- One weighted median everywhere. `spatial_stats` used a lower median (values
  [1, 2, 3, 4] with equal weights gave 2 instead of 2.5) for `ci_statistic: median`
  confidence intervals and paired `center: median`, while summaries used the averaged
  one. Those two now match the summaries; they change only when the cumulative weight
  lands exactly on one half. The shared implementation is vectorized (faster on large
  surfaces) and bit-identical to the previous `morphometrics_stats.weighted_median`.
- The report's "cannot reach p < 0.05" notes used 0.05 regardless of
  `statistics.star_cutoffs`; they now use its first cutoff. The Mann-Whitney note
  ("fewer than 3 tomograms… cannot reach significance") was wrong for unbalanced designs
  (2 vs 10 tomograms can reach p = 0.03); it now states the exact smallest p for the
  group sizes.
- `features` and `new_study` stopped with a Python traceback (or printed "Tomograms: 0")
  when nothing was found; they now say why: a missing `seg_dir` / `work_dir`, pycurv not
  run yet, or `radius_hit` not matching the files.
- The full config template (`new_config --verbose`) pointed at the repository's test
  data (`./thickness_examples/...`), so `validate` failed in a new project; it now uses
  `./segmentations/`, `./tomograms/`, `./morphometrics/` like the simple template, explains
  how tomograms pair with segmentations, and warns that the OMM/IMM/ER lists must follow
  any renamed labels. The unused `exp_name` setting is gone.
- `compare_batch` ignored `statistics.min_triangles` / `statistics.min_area`; they now
  apply to every analysis that does not set its own, as `violin` always did.
- In a `datasets:` config, top-level `statistics.include_tomograms` /
  `exclude_tomograms` were silently ignored (only per-dataset lists were read). They now
  apply to every dataset as a default, merged with each entry's own lists. The load log
  names the dataset(s) each top-level exclude matched (`top-level exclude 'UF3' ->
  ctrl/UF3, mut/UF3`), warns when a top-level pattern matches no tomogram in any dataset,
  and notes a dataset left with no tomograms by the selection.
- `compare_batch` `statistic: peak` without a `range` binned each tomogram over its own
  min..max, so per-tomogram peaks were read off different bins; it now uses one range
  over every tomogram, as `violin` does. Analyses that set `range` are unchanged.
- `permutation_test` scores every split of the blocks when there are no more than
  `reps` of them, so small designs get exact p-values; a Monte Carlo estimate could fall
  below the design's floor (e.g. p = 0.020 with a 4-vs-4 floor of 0.029). Pass
  `exact=False` (or `comparison.exact: false`) to reproduce earlier sampled results.
- Filters accept spaces around the colon and the operator (`IMM:OMM_dist > 40`).
- `pairwise_tests` reports Mann-Whitney p = 1 ("ns") when every value in both groups is
  identical. scipy >= 1.18 returns NaN there (older versions returned 1.0), which would
  have turned those cells into "n/a" depending on the installed scipy.
- `permutation_test`'s `min_possible_p` (the permutation floor) was 2 / C(n, n_a) for
  every design; that is only right for equal group sizes. For unequal sizes it is
  1 / C(n, n_a), so the floor was overstated 2x (and `AT FLOOR` flags could trigger on
  p-values above the true floor). p-values themselves were unaffected.
- `statistics()` no longer crashes on >12 datasets (color list wrapped) or via a dead
  `except e:` clause.
- `morphometrics_stats.bootstrap` documented as deprecated for confidence intervals
  (i.i.d. triangle resampling assumes independence and under-covers badly); points at the
  `spatial_stats` cluster methods.

## [2.0.0b6] — beta

Mesh generation decoupled from pycurv (in preparation for extracting it into a
standalone importable library), density samples outside the tomogram reported as
missing instead of extrapolated, the batch confirmation prompt moved to
`refine_mesh`, and thickness recovery for poorly resolved bilayers: cubic density
sampling by default, local averaging over the full configured radius, and an opt-in
forced bilayer prior with a per-triangle flag.

### Added
- First test coverage for the meshing path beyond `mrc2xyz`. `tests/test_xyz2ply.py`
  (skipped when pymeshlab is unavailable) checks that Screened Poisson reconstructs a
  known sphere shell, that isotropic remeshing hits the requested triangle area, that a
  degenerate point cloud reports failure, and that every `xyz2ply` command-line option
  reaches `xyz_to_ply`. `tests/test_mesh_wiring.py` needs neither pymeshlab nor vtk, so
  it runs in CI: it pins that every `surface_generation` setting reaches the meshing
  subprocess carrying its configured value, and that every documented setting has a
  consumer — the two guards that would have caught the inert `ultrafine` below.
- `tests/test_version.py` pins `surface_morphometrics.__version__` to `pyproject.toml`'s
  `version`. The two had drifted apart twice (fixed in 2.0.0b3, drifted again at
  2.0.0b5) because a release bumps one and forgets the other.
- `thickness_measurements: force_bilayer_prior` (default `false`; also
  `measure_thickness --force_bilayer_prior`). The prior-recovery tier that measures
  locally merged triangles only switches on when the whole-surface average profile
  resolves two leaflets. On data where the average itself is a single flat-topped peak
  (e.g. OMM at ~1 nm/px) recovery never ran, and most triangles came back NaN. With
  the option on, that average is fitted as a bilayer anyway (accepted only if it passes
  the recovery checks: R², a separation clear of the floor, comparable leaflet
  amplitudes) and used as the prior. On four OMM test surfaces at 9.98 Å/px this took
  the measured fraction from 14–44% to 82–87%. Recovered values are lower-confidence
  (0.3–0.4 nm thinner than the few strict fits on those surfaces, and dependent on
  `average_radius`; in a synthetic blur test the strict survivors read thick and the
  recovered values were closer to the unblurred truth), so they are flagged rather
  than mixed in silently.
- Per-triangle `forced_bilayer_prior` column (1/0) in the surface graph/.vtp/.csv:
  1 where the thickness relies on a forced prior. Together with `bilayer_resolution`
  it identifies low-confidence regions.
- When the surface average does not resolve a bilayer, `measure_thickness` now says so
  and suggests sampling a less-binned tomogram (or the new option).
- `density_sampling: interpolation` (`cubic` default, or `linear`), used by both
  `sample_density` and `refine_mesh`. See Changed.

### Changed
- `vtk` is now a declared dependency in `pyproject.toml` (`vtk>=9`). It was always
  required — `ply2vtp`, `export_obj`, and `refine_mesh` all use it — but was only ever
  installed as a side effect of the conda environment, so a plain `pip install` produced
  a package that failed at runtime. It is pip-resolvable, so it belongs with the pip
  dependencies rather than with the conda-only ones.
- Mesh generation no longer depends on pycurv. `ply2vtp` imported `pycurv_io` and
  `scipy.ndimage.morphology.distance_transform_edt` without ever referencing either;
  the pycurv import was the only thing coupling the segmentation → mesh path to
  pycurv/graph-tool. The three meshing stages now need only mrcfile, numpy, pandas,
  pymeshlab, and vtk.
- `ply2vtp` imports vtk inside `ply_to_vtp` rather than at module scope, as `export_obj`
  already does, so `segmentation_to_meshes` can be imported without vtk installed.
- Dropped the pymeshlab 2022.2.post3 `PercentageValue` compatibility shim, whose only
  user was the removed `ultrafine` branch. This also removes an undeclared dependency on
  `importlib_metadata`; `environment.yml` already requires pymeshlab >= 2023.12.
- The batch "are you sure?" prompt moved from `distances_orientations` to `refine_mesh`.
  Refining every tomogram is the slowest step in the pipeline (hours per tomogram), so
  `morphometrics refine_mesh config.yml` with no `--tomogram` now asks before starting
  (`-f/--force` skips it); `distances_orientations` (~15 minutes on the tutorial data) no
  longer prompts. Its `-f/--force` is kept as a hidden no-op that prints a deprecation
  note, so existing scripts keep working; it will be removed in 2.0.
- `refine_mesh` output says "final round of refinement" rather than "accepted surface"
  (nothing is accepted until `accept_refinement`), and the "not curvature-ready" warning
  now appears only on intermediate rounds, not on the final round that pycurv runs on
  immediately afterwards.
- **Density is now sampled with a cubic B-spline by default** (previously always
  trilinear). Linear interpolation blurs most at points halfway between voxels, and at
  ~1 nm/px that extra, position-dependent blur is enough to merge a bilayer's leaflets.
  On four 9.98 Å/px OMM surfaces cubic sampling raised the strictly measured fraction
  from 14–49% to 25–58%, with medians 0.05–0.27 nm lower; on a well-resolved example
  surface thickness was unchanged (median 2.92 → 2.90 nm) while triangles with clearly
  resolved leaflets rose from 54% to 67%. Spline coefficients are computed only for
  the block of the tomogram the surface spans, so memory and run time are comparable
  to linear. Samples outside the tomogram are still NaN. **Thickness values change
  slightly: don't pool measurements made with and without it**; set
  `interpolation: linear` to reproduce earlier results.
- **Local averaging now uses the full configured radius on finely meshed surfaces.**
  `measure_thickness` and `refine_mesh` gathered neighbors with a k=500 nearest
  query, so once a ball of `average_radius` held more than 500 triangles only the
  nearest 500 were kept and the effective radius silently shrank (e.g. ~8 nm instead
  of 12 nm at ~0.4 nm² per triangle; far below 25 nm for refinement). Neighborhoods
  are now drawn from a reproducibly, uniformly thinned surface so they span the whole
  radius at the same cost (`_thickness_worker.radius_neighbors`). Surfaces whose
  neighborhoods never exceeded 500 triangles are unaffected; on denser meshes
  refinement centering and thickness now average over the radius you configured.

### Removed
- `surface_generation.ultrafine`, superseded by isotropic remeshing (`isotropic_remesh` /
  `target_area`) and by density-guided mesh refinement. It had also been inert for some
  time, by two independent paths: `run_xyz_to_ply` never passed `--ultrafine` to the
  meshing subprocess, and `xyz2ply`'s own click wrapper never forwarded it either, so
  only a direct Python call could reach the branch. Meshing output is unchanged. Configs
  that still set the key keep loading without error.

### Fixed
- **Density samples outside the tomogram were extrapolated instead of reported as
  missing.** `sample_density` called `interpn(..., fill_value=None)`, which is scipy's
  *extrapolate* setting, not its NaN default — so a linescan running off the edge of the
  volume produced invented values (linear extrapolation from the edge is unbounded) that
  the thickness fitter could not distinguish from real density. This is a routine case,
  not an edge case: the default scan range is ±10 nm along the normal, tomograms are thin
  in z, and a membrane lying flat near the top or bottom of the volume scans straight out
  of it. Out-of-bounds samples are now NaN, and `sample_density` reports how many
  triangles are affected.
  - Profiles containing NaN are excluded from neighborhood averaging
    (`_thickness_worker.usable_profile_rows`) at all three sites that average over
    neighbors. Without this the fix would have made things worse: a *single*
    out-of-bounds neighbor turned the weighted average NaN and destroyed the measurement
    for a triangle that was itself well inside the volume. Verified — a good triangle
    with one bad neighbor now measures correctly where it previously returned NaN.
  - A triangle with no usable neighbors reports NaN thickness, which is what the rest of
    the thickness code already expects, rather than a confident number from data that
    does not exist.
  - In `refine_mesh`, such a triangle is marked a failed fit so the existing
    neighbor-interpolation stage fills its offset in from triangles that did fit. A final
    guard replaces any non-finite offset with zero before vertices are displaced, since a
    NaN offset would move a vertex to NaN and corrupt the mesh irrecoverably.
  - `morphometrics_stats.histogram` no longer raises on unmeasured data. An all-NaN
    series previously reached matplotlib's range autodetection and threw
    `ValueError: autodetected range of [nan, nan] is not finite` — at the very end of
    `measure_thickness`, after every per-surface computation and most output files were
    already written. Non-finite values and their paired areas are now dropped per series,
    a series with nothing measured is omitted (with a message naming it), and a plot with
    no measured data at all is skipped rather than crashing. Verified that dropping them
    leaves the area-weighted density unchanged, since they leave both the bin counts and
    the normalization. This protects every caller, not just thickness.
  - `measure_thickness` warns, naming the file, when a surface yields no thickness at
    all, pointing at a surface outside its tomogram or a mismatched tomogram pairing —
    previously this surfaced only as a silently missing series in the summary plots.
  - **This changes results near tomogram boundaries**: thickness values that were
    previously derived from extrapolated density are now NaN. Expect fewer measured
    triangles at the top and bottom of thin tomograms, and treat prior thickness
    distributions from such regions as unreliable.
- `ply2vtp.ply_to_vtp` raised `NameError` when the vtp write failed: the error branch
  called `pexceptions.PySegInputError` but `pexceptions` was never imported, so the
  function's only error path was broken. It now raises `RuntimeError`.
- Removed a stray `print("open")` from `ply_to_vtp` that leaked into `make_meshes` output.

## [2.0.0b5] — beta

Voxel-space OBJ export.

### Added
- `export_obj --scale_to_voxels A_PER_PX` — export the mesh in voxel (pixel) space for
  overlaying on the tomogram, given the tomogram's voxel size in Å/px. The surface's
  native units are read from `surface_generation.angstroms`, so at 5 Å/px an nm-scale
  surface is doubled and an Å-scale one divided by 5. Mutually exclusive with
  `--scale_to_angstroms`.

## [2.0.0b4] — beta

Protein-patch workflow overhaul and a mesh-refinement pycurv speed fix.

### Added
- Protein-to-membrane-edge distances in the patch workflow. When per-triangle
  `thickness` is present, `generate_patches` writes a `<prefix>_headgroup_distance`
  (distance to the true membrane edge = midplane distance − thickness/2, measured
  at the patch's central triangle) per-particle into the annotated STAR, and
  `patch_statistics` reports it per-patch. The effective thickness falls back from
  the central triangle to the patch's distance-weighted mean, then to NaN.
- `patch_statistics` now reports `min_protein_distance` (closest membrane-midplane
  approach) per real patch, and keeps the measurement prefix in `region_type`
  (e.g. `ribo_patch`, `ribo_random_patch`) so multiple patch types can be compared.
- `patch_analysis.measurement_prefix` (default `ribo`): patch measurement columns
  are prefixed, so re-running with a different prefix accumulates a second patch
  type (e.g. `atp`) on the same surface.

### Changed
- **`generate_patches` edits the membrane `.gt`/`.vtp`/`.csv` in place** instead of
  writing a separate `*_patches` file set; `patch_statistics` and `extract_patches`
  default to the in-place `*.AVV_rh*` files. `--output-dir` now only affects the
  annotated STAR.
- Refinement runs pycurv (the final curvature pass) in a **fresh subprocess**. Run
  in-process at the end of a long refinement, pycurv was ~3–4× slower per NVV chunk
  (measured) due to the loaded process's memory/allocator state, not the mesh; a
  clean subprocess restores standalone speed. Refinement also frees large arrays
  and runs `gc.collect()` between iterations/surfaces.

### Fixed
- Patch headgroup distance could exceed the protein distance: it was computed per
  triangle then min-reduced, so the two minima came from different triangles (and
  NaN-thickness triangles dropped out). It is now computed at the central triangle,
  guaranteeing `headgroup_distance ≤ min_protein_distance`.

### Notes
- `generate_patches` supports RELION 3/4 STAR files (absolute tomogram-frame
  coordinates). RELION 5 centered coordinates (`rlnCenteredCoordinate*Angst`) are
  not yet supported; convert to absolute coordinates first.

## [2.0.0b3] — beta

A performance and robustness release for the mesh-refinement step, plus the move of
the repository to the Barad Lab GitHub organization.

### Changed
- **Mesh refinement now runs pycurv only once, on the final surface.** Every
  intermediate iteration (cross-correlation and dual-Gaussian) builds a fast
  lightweight graph from VTK normals and warns that the surface is not
  curvature-ready; a single full pycurv normal-vector-voting pass runs on the
  accepted surface after the loop — on every exit path, including an early
  convergence stop — so the result is always a clean, curvature-ready surface.
  Previously every dual-Gaussian iteration re-ran the slow voting (~28 min on large
  surfaces), which dominated refinement time.
- Mesh-refinement parallel fitting (dual-Gaussian offset centering and local
  thickness) now respects the configured `cores` instead of spawning one worker per
  logical CPU. Benchmarking showed throughput peaks near the configured core count
  and regresses beyond it, so this is both a correctness and a speed improvement.
- `accept_refinement` messages now refer to "intermediate" iterations (any non-final
  iteration may lack a curvature graph), not specifically cross-correlation ones.
- Repository moved to `https://github.com/baradlab/surface_morphometrics`.

### Fixed
- `__version__` in `surface_morphometrics/__init__.py` had drifted a release behind
  `pyproject.toml`; both version strings are now kept in sync.

## [2.0.0b2] — beta

A quality and robustness release on top of 2.0.0b1, focused on the density-profile
bilayer fitting (mesh refinement and thickness measurement), a forgiving centralized
config system, and packaging fixes.

### Added
- Per-triangle `bilayer_resolution` score (0–1) written to the thickness CSV — a
  reliability flag distinguishing strictly-resolved leaflets from prior-recovered
  (slightly thin) measurements.
- `morphometrics new_config --simple` — a minimal, fully-runnable starter config
  (the full annotated template is still available via the default `--verbose`).
- Centralized config defaults: omitted parameter sections fall back to documented
  values (a single source of truth, kept in sync with the template by a test), so
  partial/stripped configs run.
- Per-command required-key validation with one clean error message instead of a
  `KeyError` traceback; directory paths no longer need trailing slashes.
- Distance/orientation measurements default to all-vs-all when `intra`/`inter` are
  omitted (announced; set them explicitly empty to opt out).
- Plugins can contribute `morphometrics` subcommands via a `morphometrics.commands`
  entry point.
- GitHub Actions test workflow and unit tests for the fitting and config helpers.

### Changed
- **Dual-Gaussian bilayer fitting overhaul** (mesh refinement and thickness): leaflet
  detection by height above the shared solvent base (fixes near-universal fallback to
  a single Gaussian on clean bilayers); a shared-width, centered fit over a symmetric
  window (removes a ~0.1 nm centering bias and the collapse failure mode); and a
  two-tier gate that recovers locally-merged bilayers from the global-average prior
  while still rejecting genuine single/skewed peaks. The whole-surface average fit and
  its `_fit.svg` plot use the same model.
- Thickness measurement now applies a real quality gate (resolution + R² + physical
  range) and reports `NaN` for unmeasurable triangles instead of a spurious value.
- `accept_refinement` falls back to a surface's last available iteration (with a
  warning) when it converged before the requested step.
- `mesh_refinement` defaults now match the documented template (the code's omitted-key
  defaults had drifted): `average_radius` 25, `average_radius_min` 12,
  `max_total_offset` 8, `laplacian_iterations` 5, `laplacian_lambda` 0.5,
  `convergence_threshold` 0.05, `xcorr_iterations` [1, 2, 3].
- `export_obj`: `--angstroms` renamed to `--scale_to_angstroms`, with config-aware
  unit conversion.

### Fixed
- pycurv fork deadlock on Linux (cap `OMP_NUM_THREADS=1` before importing pycurv).
- `export_obj` reads legacy / empty VTP surfaces instead of crashing.
- NumPy 2.x compatibility (replace the removed `np.trapz`).
- Deprecated `matplotlib.cm.get_cmap` usage.

## [2.0.0b1] — beta

This release turns the collection of scripts into an installable Python package
driven by a single `morphometrics` command, and adds protein-patch /
connected-component analysis and surface export. It is a **breaking change** to
how the toolkit is invoked.

### ⚠️ Breaking changes
- The pipeline is now run through one grouped command, e.g.
  `morphometrics make_meshes config.yml` instead of `python segmentation_to_meshes.py config.yml`.
  The old `python <script>.py …` calls still work for now via **deprecation shims**
  that warn and forward; they will be removed in a future release. See the
  [migration table](README.md#upgrading-from-older-versions).
- Config keys renamed: `data_dir` → `seg_dir`, and `max_triangles` →
  `simplify_max_triangles` (only used when `simplify: true`). `make_meshes` warns
  if it detects the old names.
- Thickness measurement now writes the per-triangle `thickness`/`offset`/
  `average_width` properties **back into the surface `.gt`/`.vtp`/`.csv` in place**
  rather than creating separate `*_refined.gt`/`.vtp` files.

### Added
- Installable `surface_morphometrics` package with a `morphometrics` console entry
  point (lazy subcommands, grouped/ordered `--help`, next-step hints, shell
  completion).
- `morphometrics new_config` — write a starter `config.yml` into the working dir.
- `morphometrics fetch_example` — download a small cropped tomogram+segmentation
  test set from Zenodo (or point at the full data on EMPIAR-12534).
- Density-guided mesh refinement workflow: `refine_mesh` + `accept_refinement`
  (commit a chosen iteration in place, with `.orig.bak` backups).
- Protein-patch and connected-component analysis: `generate_patches`
  (STAR-driven, with random controls and combined-STAR basename matching),
  `label_components`, `extract_patches`, and `patch_statistics`.
- `morphometrics export_obj` — export a quantified surface to a colormapped
  OBJ + MTL for Blender / MeshLab (with `--nan-color` for unmeasured faces).
- `pyproject.toml` packaging; `pip install -e .` is wired into the conda
  environment files; basic `tests/` for the pure-logic helpers.

### Changed
- Research/paper/one-off scripts moved to `old_scripts/`.
- pycurv no longer prints the "run in parallel / this may take an hour" warnings
  (it is now about as fast as mesh generation); the slow-step note moved to
  `refine_mesh`, which is the slowest, optional step.
- README reorganized (Installation / Quick start / Pipeline / Analysis &
  visualization / Reference / Upgrading) with a table of contents.

[2.0.0b7]: https://github.com/baradlab/surface_morphometrics/releases
[2.0.0b6]: https://github.com/baradlab/surface_morphometrics/releases
[2.0.0b5]: https://github.com/baradlab/surface_morphometrics/releases
[2.0.0b4]: https://github.com/baradlab/surface_morphometrics/releases
[2.0.0b3]: https://github.com/baradlab/surface_morphometrics/releases
[2.0.0b2]: https://github.com/baradlab/surface_morphometrics/releases
[2.0.0b1]: https://github.com/baradlab/surface_morphometrics/releases
