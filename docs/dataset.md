# Datasets, filtering, and grouped comparisons

> **New to the statistics tools?** Start with [Your first comparison](getting_started.md):
> four commands from quantified surfaces to a written report. This page is the reference.

How to select and group surfaces for analysis, and how to run comparisons more complex
than a single violin plot. This is the layer between the raw per-surface CSVs the
pipeline writes and the statistics described in [statistics.md](statistics.md).

Three capabilities, each usable on its own and composable:

- **Filtering** — keep only the triangles you care about (e.g. cristae) before summarizing.
- **Selection** — choose which tomograms and surfaces enter an analysis.
- **Grouping** — attach metadata (condition, morphology, …) to tomograms so a treatment
  comparison flows from the config instead of hand-coded lists.

They are available as config settings (the `statistics:` block and each analysis, for
`compare_batch` and the commands below), as command-line flags on `violin` (`--filter`,
`--include/--exclude-tomograms`, `--min-triangles`, `--min-area`) and `compare`
(`--filter`), across several runs at once via a `datasets:` block, and, for anything bespoke, through the
`Dataset` object in Python. `violin` and `compare` are quick, single-feature front ends
to the `compare_batch` engine: each builds a one-off study and runs it, so the same data
and settings give the same numbers in all three, and each writes the same kind of
output folder (see [Output](#output-one-folder-per-run)).

---

## TL;DR

```bash
# Isolate cristae (IMM far from the OMM junction) and compare their curvedness spread
morphometrics violin config.yml -n curvedness_VV --statistic std --filter 'IMM:OMM_dist>=20'

# Drop known-bad tomograms and tiny surfaces
morphometrics violin config.yml -n thickness --exclude-tomograms UF3 --exclude-tomograms TE1 --min-triangles 500

# Treatment comparison between the conditions defined in the config `groups:` block
morphometrics compare config.yml -n curvedness_VV -g condition

# A whole study: many analyses x N conditions, possibly across several runs
morphometrics compare_batch study.yml
```

`config.yml` is a pipeline config. `study.yml`, used throughout this page, is any config
that holds a study: either that same pipeline config with `groups:` and `analyses:` added
(what `morphometrics new_study` does), or a separate file whose `datasets:` block points
at one or more pipeline runs ([Multi-dataset comparisons](#multi-dataset-comparisons)).
Every command here accepts either kind.

```yaml
# config.yml — all optional
statistics:
  filters: [IMM:OMM_dist>=20]      # triangle filters, ANDed
  exclude_tomograms: [UF3, TE1]    # names or globs
  min_triangles: 500
  cache: true                      # parquet parse-cache for faster re-runs
groups:
  condition:
    Tg:      [TF*, UF*]
    Vehicle: [TE*, UE*]
```

---

## Filtering: choosing triangles

A **filter** keeps only triangles whose per-triangle property satisfies a comparison,
applied to a surface *before* its feature is area-weighted-summarized. The canonical use
is isolating a subcompartment — e.g. mitochondrial cristae are the IMM triangles far from
the OMM contact site, so `IMM:OMM_dist>=20` selects them.

**Syntax**: `[CLASS:]PROPERTY OP VALUE`, with `OP` one of `>= <= == != > <`. Spaces around
the colon and the operator are ignored (`IMM:OMM_dist > 20` works).

| Filter | Meaning |
|---|---|
| `OMM_dist>=20` | every class that has an `OMM_dist` column, triangles ≥ 20 nm |
| `IMM:OMM_dist<12` | only the IMM class |
| `IMM:OMM_dist>=5` **and** `IMM:OMM_dist<=20` | a range — pass two filters |

Filters are **ANDed**, a **range is two filters**, and a filter scoped to a class
(`IMM:…`) leaves other classes untouched. Parsing is structured (a regex + a fixed
operator table), never `eval`, so a filter string is safe to store in a config file.
Semantics: a filter whose property is absent from a surface drops that whole surface, and
`NaN` never satisfies a comparison. A surface left with no triangles is dropped as a unit.

On the command line, `--filter` is repeatable and merged with `statistics.filters`:

```bash
morphometrics violin config.yml -n curvedness_VV --filter 'IMM:OMM_dist>=5' --filter 'IMM:OMM_dist<=20'
```

The active filter is recorded in the plot title and the per-unit CSV, so a figure is
self-documenting.

> Filtering here is **inline** — no files are written. If you instead want a persistent
> filtered surface to run the rest of the pipeline on, use `morphometrics extract_patches`,
> which materializes a new surface file.

---

## Selection: choosing tomograms and surfaces

Distinct from filtering *within* a surface, selection chooses *which units* enter the
analysis at all.

- `--include-tomograms` / `--exclude-tomograms` (`violin`) take names or shell globs (`TF*`, `?E*`,
  `UF3`); **exclude wins over include**. This replaces the hardcoded `if key in [...]`
  and `key[1] == "F"` lists that recur in older analysis scripts.
- `--min-triangles` / `--min-area` (`violin`) drop a surface or organelle that, after
  filtering, is too small to be a reliable data point.

All four are mirrored by `statistics.{include_tomograms, exclude_tomograms, min_triangles,
min_area}` config keys, which every command (`compare` and `compare_batch` included)
reads; command-line values override the config. An analysis's own `min_triangles` /
`min_area` override both. The number of
tomograms excluded and surfaces dropped is reported so a filter's effect is visible.

---

## Grouping: metadata for comparisons

A `groups:` config block maps each tomogram to a **bucket** per group, by name or glob:

```yaml
groups:
  condition:
    Tg:      [TF*, UF*]
    Vehicle: [TE*, UE*]
  morphology:
    fragmented: ["?F*"]
    elongated:  ["?E*"]
```

A bucket is a list of names/globs, a single glob, or one of two explicit forms:

| Bucket spec | Means |
|---|---|
| `"*"` | every tomogram (an ordinary glob — e.g. a dataset that is all one condition) |
| `rest` | every tomogram **no other bucket in this group claimed** — at most one per group |

```yaml
groups:
  drp1:
    Positive: [ts_002, ts_017]     # enumerate only the interesting set...
    Negative: rest                 # ...everything else lands here
```

An empty or missing bucket (`[]`, `null`) is an **error**, not a catch-all: read literally
it would match nothing, and treating it as "the rest" would quietly sweep every leftover
tomogram into it. (`"*"` next to another bucket is also an error — every tomogram would
match two buckets; that is what `rest` is for. A tomogram literally named `rest` can still
be listed as `[rest]`.)

Every included tomogram must land in **exactly one bucket per group** — this is validated
when the dataset loads, and a tomogram that matches zero buckets (unassigned) or more than
one (ambiguous) is a clear error listing the offenders, not a silent mistake. Exclude
tomograms you do not want assigned via `statistics.exclude_tomograms`.

Grouping (metadata) and selection (membership) are orthogonal: selection decides which
tomograms exist; grouping labels the ones that do.

---

## `morphometrics compare`: a spatially-aware treatment comparison

The command form of "is this feature different between conditions?", done correctly. It
compares one feature between the buckets of a group, **per membrane class**:

```bash
morphometrics compare config.yml -n curvedness_VV -g condition
```

```
=== curvedness_VV on IMM [IMM.curvedness_VV] ===
  units: Tg=3, Vehicle=3
  Tg vs Vehicle (per-tomogram median): 0.06 vs 0.0402, Mann-Whitney p=0.1
  Tg vs Vehicle (pooled): KS=0.673  p=0.1000 (floor 0.1, exact)  <-- AT FLOOR: needs more tomograms
      mean Tg: 0.0603 [0.0563, 0.0644]
      mean Vehicle: 0.0404 [0.0371, 0.0438]
```

It is a one-off `compare_batch` study with one analysis per class that carries the
feature (or the classes / regions named with `--class` / `--region`), so everything in
[the batch runner](#morphometrics-compare_batch-many-analyses-n-conditions-one-config)
applies. What it
reports, and why (see [statistics.md](statistics.md) for the full rationale):

- **Per-tomogram summary tests** (Mann-Whitney, Welch, KS on one value per tomogram;
  `--statistic` chooses the summary, `median` by default), drawn as one violin per class.
- **A whole-distribution test**: an area-weighted KS distance between the two *pooled*
  condition distributions (or `--distribution-statistic wasserstein`, in the feature's
  own units). It uses every triangle, so it is sensitive to differences anywhere in the
  distribution, not just the mean.
- **The p-value treats the tomogram as the unit of replication**, via a permutation test
  that shuffles the condition label across tomograms. This is the one thing that makes the
  comparison honest: a pooled test with *n = triangles* would report `p < 10⁻³⁰⁰` for
  almost any pair of conditions, because neighbouring triangles are not independent.
- **Small designs get exact p-values.** When the number of ways to split the tomograms
  between the two conditions is no larger than `--reps` (70 for 4 vs 4, 1,365 for 4 vs 11),
  every split is scored, so the p-value is exact and reproducible (`exact` column).
  Larger designs sample `--reps` random splits (5000 by default). In `compare_batch`,
  `comparison.exact: false` always samples, which reproduces results from before 2.0.0b7.
- **The `floor`** is the smallest p-value the permutation could ever return given the
  number of tomograms (`1 / C(n_a+n_b, n_a)`, doubled when n_a = n_b). With 3 vs 3 tomograms it is 0.1 — so even
  perfectly separated conditions cannot beat p ≈ 0.1. The command flags when p is at the
  floor: the fix is *more tomograms*, not more triangles.
- **Per-condition means** come with `cluster_t_interval` confidence intervals over the
  per-tomogram means, so you see the direction and magnitude, not only significance.
- **Multiple comparisons** are corrected across every class and pair of the run
  (`--correction`, Holm by default).

With `--split-components`, each organelle is a unit (more power for the effect size), but
the condition is permuted at the **tomogram** level (nested), so the p-value floor is
still set by the number of tomograms — organelles within a tomogram are not independent
replicates. `--filter` composes, so comparing *cristae* curvature between conditions is:

```bash
morphometrics compare config.yml -n curvedness_VV -g condition --filter 'IMM:OMM_dist>=20'
```

A group with more than two buckets compares every pair; `--reference Control` compares
each against one, `--conditions Control,Drug` (or `--conditions Control --conditions
Drug`) picks some, and `--within morphology` compares conditions only inside each level
of another group. `--tests permutation` runs only the whole-distribution test.

Results go to `compare_<feature>_<group>/` next to the config (`--output` to change it).

## `morphometrics violin`: one feature across membrane classes

```bash
morphometrics violin config.yml -n IMM_dist                     # plot only
morphometrics violin config.yml -n IMM_dist --test mwu          # paired tests + stars
morphometrics violin study.yml -n curvedness_VV --condition Control --test mwu
```

One violin per class carrying the feature, one point per tomogram (the area-weighted
summary chosen with `--statistic`). It is a one-off `compare: classes` study:

- **Tests are paired by tomogram** (Wilcoxon signed-rank, paired t, and a paired
  permutation test), because every class is measured in the same tomograms. Each pair
  uses the tomograms that have both classes; the ones left out (e.g. tomograms without
  ER) are listed in the log and the report, and a note says when a pair has too few
  tomograms to reach significance. `--test mwu` draws Wilcoxon stars, `--test ttest`
  paired-t stars. `--unpaired` tests the classes as independent groups instead
  (Mann-Whitney / Welch, as before 2.0.0b7).
- **`--split-components`** plots one point per organelle and tests organelles as
  independent groups. Each class's intraclass correlation (ICC) is reported with its
  design effect and effective number of organelles; a warning says when organelles
  cluster by tomogram strongly enough that the stars overstate significance.
- **Multi-dataset configs** work: `--condition X` (a bucket of `-g`, `condition` by
  default) uses one group's tomograms; without it every tomogram is pooled.
- Without `--test` it only plots (and writes the per-tomogram values). A plain
  single-run violin ignores a `groups:` block, so a mislabeled one does not stop it.

Results go to `violin_<feature>_<statistic>/` next to the config.

---

## Multi-dataset comparisons

Real studies often span several independently processed runs — a control dataset, a
treatment dataset, a mutant segmented months later — each with its own `work_dir`. A
**`datasets:`** block federates them into one comparison. Every analysis command
(`compare`, `violin`, `compare_batch`, `variogram`) accepts such a config in place of the usual
`seg_dir`/`work_dir`:

```yaml
# study.yml
classes: [OMM, IMM, ER]          # (or segmentation_values:) -- needed to parse CSV names
statistics:
  cache: true                    # parquet cache under each work_dir
  exclude_tomograms: [ts_bad]    # every dataset; merged with each entry's own list
datasets:
  control:
    work_dir: /data/control/morphometrics/
    groups: {condition: {Control: "*"}}        # "*" = every tomogram of this dataset
  drug:
    work_dir: /data/drug/morphometrics/
    exclude_tomograms: [bad_ts_*]
    groups: {condition: {Drug: "*"}}
  mutant:
    work_dir: /data/mutant/morphometrics/      # used if it holds surface CSVs...
    pickle: ../mutant.pkl                      # ...otherwise this legacy Experiment pickle
    groups:
      condition:
        Mutant positive: [ts_002, ts_017]      # name-split within one dataset
        Mutant negative: rest                  # every tomogram not listed above
```

```bash
morphometrics compare study.yml -n curvedness_VV -g condition --conditions Control,Drug
morphometrics compare study.yml -n IMM_dist -g dataset     # whole datasets, no groups needed
```

How it behaves:

- **Backends.** Each entry loads from its per-surface CSVs when `work_dir` has them,
  otherwise from a legacy `Experiment` `pickle`. Tomograms are discovered from the CSV names
  (or from `seg_dir/*.mrc` when the entry gives a `seg_dir`), so runs whose segmentation
  folder has moved still load. Relative paths resolve against the config file's folder.
- **A dataset with no data is an error**, naming the path that was tried — a silently
  dropped dataset would quietly change a comparison. Mark an entry `optional: true` to skip
  it instead.
- **Identity.** Units are namespaced `<dataset>/<tomogram>`, so two runs may both contain a
  `ts_001` without being confused, and the nested permutation's floor counts tomograms
  correctly.
- **Metadata.** Each entry's `groups:` is merged over any top-level `groups:` and validated
  per dataset (every tomogram in exactly one bucket). Every tomogram also carries an
  implicit **`dataset`** group whose value is its dataset name.
- **Selection.** Top-level `statistics.include_tomograms` / `exclude_tomograms` apply to
  every dataset as a default, merged with that entry's own `include_tomograms` /
  `exclude_tomograms` (exclude still wins over include). Names are matched within each
  dataset, so a top-level `exclude_tomograms: [ts_005]` drops `ts_005` from *every*
  dataset that has one; to drop it from only one, put it on that entry. The load log says
  which dataset(s) each top-level exclude matched, warns about a top-level pattern that
  matches no tomogram anywhere (usually a typo), and notes any dataset the selection
  leaves empty. A top-level `include_tomograms` likewise restricts every dataset; an
  entry's own include patterns are added to it, not substituted for it.
- Entry keys: `work_dir`, `seg_dir`, `pickle`, `groups`, `include_tomograms`,
  `exclude_tomograms`, `classes`, `radius_hit`, `optional`.

In Python, `MultiDataset` has the same collection interface as `Dataset`
(`labels`, `metadata(stratum)`, `collect_feature`), so the `spatial_stats` recipe below
works unchanged on it:

```python
from surface_morphometrics.multidataset import load_for_analysis
ds = load_for_analysis(load_config("study.yml"), "study.yml")   # Dataset or MultiDataset
records, diag = ds.collect_feature("curvedness_VV")              # strata: "control/ts_001"
```

---

## `morphometrics compare_batch`: many analyses, N conditions, one config

`compare` answers one question. A study usually asks a dozen — the same conditions
compared on distances, on the curvature of several subcompartments, on verticality, on
spread. `compare_batch` reads the whole specification from the config and runs each
analysis at **both** levels:

| Level | Unit | Output |
|---|---|---|
| per-unit summary | one area-weighted summary (peak / median / mean / std) per tomogram | violin per condition; pairwise Mann-Whitney, Welch t, summary KS |
| pooled distribution | every triangle, p-value permuted over tomograms | area-weighted KS + permutation p (with its floor) + per-condition cluster CIs |

```yaml
comparison:
  group: condition                 # which groups: block's buckets are compared
  conditions:                      # report/plot order; bare names or dicts
    - {name: Control, short: Ctrl, color: "#D55E00"}
    - {name: Drug, short: Drug, color: "#0072B2"}
    - Mutant negative
    - Mutant positive
  reference: Control               # optional: test each condition vs this one only (both levels)
  # within: morphology             # optional: compare only inside each level of this group
  # tests: [mann_whitney, permutation]   # optional: run only these tests (default: all)
  correction: holm                 # optional: holm (default) | fdr_bh | bonferroni | none
  correction_family: analysis      # optional: analysis (default) | batch
  stars: mwu                       # optional: mwu | ttest | none (default) -- see below
  # pairs: [[Veh-E, Tg-E], [Veh-F, Tg-F]]   # optional: exactly these pairs (overrides reference)
  separator_after: 2               # optional: dashed line after this violin
  reps: 5000                       # permutation replicates (default 5000)
  seed: 0
  output: compare_batch            # relative to the config file
analyses:
  - {name: imm_omm_distance, class: OMM, feature: IMM_dist, statistic: peak,
     range: [5, 25], filters: ["OMM:IMM_dist<40"], ci_statistic: median,
     title: "OMM-IMM distance", xlabel: "Distance (nm)"}
  - {name: crista_curvedness, class: IMM, feature: curvedness_VV, statistic: peak,
     range: [0, 0.1], filters: ["IMM:OMM_dist>40"]}
  - {name: crista_curvedness_spread, class: IMM, feature: curvedness_VV, statistic: std,
     filters: ["IMM:OMM_dist>40"]}            # spread: summary level only (see below)
```

```bash
morphometrics compare_batch study.yml
morphometrics compare_batch study.yml --only crista_curvedness --split-components
morphometrics compare_batch study.yml --conditions Control --conditions Drug   # a 2-way
```

Notes on the analysis fields:

- `statistic` is the per-unit summary for the violin and summary-level tests: `median`
  (the default), `mean`, `peak` (the histogram mode) or `std` (spread); `range` is the
  histogram range (and the binning range for `peak`). Without a `range`, `peak` bins
  every tomogram over one range spanning all of them, so the peaks are comparable.
- `ci_statistic: median` makes the confidence intervals robust to a few tomograms with a
  long tail (a mean is dragged by them).
- `distribution_test: false` skips the pooled test. It defaults to false for
  `statistic: std`: the pooled distribution does not depend on the summary statistic, so a
  spread analysis would only repeat the location analysis's pooled row under another name.
- `min_triangles` / `min_area` drop tiny units, as for `violin`; without them an
  analysis uses `statistics.min_triangles` / `min_area`.
- `bins` (default 100) is the histogram bin count for `statistic: peak`; `figsize:
  [width, height]` sets the violin's size in inches.
- `statistics.filters` (top level) applies to every analysis, e.g. a data-quality cut.
- `stars` (here or in `comparison:`) draws significance brackets on the violin; see below.
- `ylim: [low, high]` fixes the violin's y axis, e.g. to put related figures on one scale
  (`range` is the histogram's x axis). With stars, the top is raised if the brackets
  need more room, so they are never cut off.

**`reference:` and `pairs:` choose the comparisons at both levels.** With a reference,
each condition is tested against it only, in the summary tests and the pooled test alike,
so fewer tests run and each loses less to the multiple-comparison correction (a 5-way
with a reference is 4 tests per level, not 10). `pairs:` lists the comparisons exactly.
`all_summary_pairs: true` in `comparison:` keeps every pair at the summary level, which
reproduces results from before 2.0.0b7.

**Significance stars on the violins.** `stars: mwu` (or `ttest`) in `comparison:` annotates
every violin; an analysis can override it with its own `stars:`. The default is `none`,
so figures stay unannotated unless asked.

- Stars come from the **per-tomogram summary test**, the test that matches what the
  violin shows: Mann-Whitney (`mwu`) or Welch's t (`ttest`) for condition analyses, and
  their paired forms, Wilcoxon signed-rank or the paired t-test, for `compare: classes`.
- They use the **corrected** p-value, the same one written to `tests.csv`. Violins are
  drawn at the end of the run, so `correction_family: batch` is applied before drawing.
- Brackets are drawn for the comparisons tested (`reference:` or `pairs:`, else every
  pair), each labeled with stars or `ns`.
- Cutoffs: by default `*` p < 0.05, `**` p < 0.01, `***` p < 0.001, `****` p < 0.0001.
  Change them with `statistics.star_cutoffs` (`legacy` for the pre-2.0.0b7 cutoffs, or a
  list of thresholds; see [statistics.md](statistics.md#6-what-the-stars-mean)); state
  them in the figure legend.

### Comparing subsets: conditions, classes, or filters (`subsets:`)

Every analysis compares named **subsets** of triangles on one feature. The three common
comparisons differ only in what defines each subset:

| You compare | Subsets differ by | Same tomograms? | Tests |
|---|---|---|---|
| one class under different conditions (Control vs Drug) | `condition` | no | unpaired: Mann-Whitney / Welch; permutation across tomograms |
| different classes (OMM vs IMM) | `class` | yes | paired: Wilcoxon / paired t; labels swapped within tomograms |
| one class split by filters (IBM vs cristae) | `filters` | yes | paired, as for classes |

```yaml
analyses:
  # Subcompartments of the IMM, compared within the vehicle cells (paired)
  - name: imm_subcompartment_curvature
    feature: curvedness_VV
    class: IMM                   # shared by every subset (a subset can set its own)
    condition: Vehicle           # shared; omit to use all tomograms
    subsets:
      IBM:      {filters: ["IMM:OMM_dist<19"]}
      Junction: {filters: ["IMM:OMM_dist>19", "IMM:OMM_dist<40"]}
      Crista:   {filters: ["IMM:OMM_dist>40"]}
    reference: IBM               # optional: test each subset vs this one only
    # pairs: [[IBM, Crista]]     # optional: exactly these pairs
    # colors: {Crista: "#009E73"}

  # Membrane classes, compared within the vehicle cells (paired)
  - name: membrane_curvedness
    feature: curvedness_VV
    condition: Vehicle
    subsets:
      OMM: {class: OMM}
      IMM: {class: IMM}
      ER:  {class: ER}

  # The same cristae under two conditions, with your own names (unpaired)
  - name: crista_curvedness
    feature: curvedness_VV
    class: IMM
    filters: ["IMM:OMM_dist>40"]  # shared by every subset
    subsets:
      Before: {condition: Vehicle}
      After:  {condition: Tg}
```

A subset takes `class`, `filters` and `condition`; whatever it leaves out comes from the
analysis, and analysis-level `filters` apply to every subset. Pairing is decided for you:

- Subsets that differ only by **condition** are independent tomograms, so they get the
  unpaired tests (the same engine as an ordinary condition analysis).
- Subsets that differ by **class or filters** are measured in the same tomograms, so
  they get the paired tests.
- Subsets that differ in condition **and** class or filters are refused: compare one
  thing at a time.

Two shorthands write common subset lists for you, and stay valid:

- `class: IMM` with no `subsets:` compares that class across the conditions of
  `comparison:` (the usual condition analysis).
- `compare: classes` with `classes: [OMM, IMM, ER]` is the class subsets above; a class
  that lacks the feature is dropped with a note instead of stopping the run.

Why paired: tomograms differ from one another (cell state, thickness, defocus), and both
subsets of a tomogram share that variation. A paired test holds it fixed, so a difference
that is small next to the spread between tomograms is still detectable; treating the
subsets as independent groups would count that spread as noise.

Details of the paired tests:

- Only tomograms that have **both** subsets of a pair enter its test (`n_pairs`). The
  log names the tomograms left out (e.g. those without ER), and `tests.csv` counts them
  (`n_only_a`, `n_only_b`). A note says when a pair has too few tomograms for its
  Wilcoxon test to reach p < 0.05 after correction (the smallest possible p is 2 / 2ⁿ).
- The pooled test first shifts both subsets of each tomogram by their combined median
  (`center`), so the effect size describes the within-tomogram difference (column `ks`;
  the plain pooled KS is kept as `ks_uncentered`). Without the shift, large differences
  between tomograms make the pooled KS ignore the pairing.
- With n tomograms the smallest attainable p is 2 / 2ⁿ (0.125 for 4, 0.0039 for 9);
  when 2ⁿ ≤ `reps` every label swap is enumerated and the p-value is exact (`exact`).
  After correction over k comparisons the floor rises about k-fold, so with few
  tomograms a perfectly consistent difference may still not reach p < 0.05; the report
  says so when it happens.
- Each pooled row reports per-subset CIs and a CI on the per-tomogram difference
  (`diff`, `diff_ci_low`, `diff_ci_high`, using `ci_statistic`).
- Organelles of different subsets are not paired, so `--split-components` does not
  apply. `--conditions` skips paired analyses whose `condition` is not listed.
- **`paired: false`** tests the subsets as independent groups instead (Mann-Whitney /
  Welch / KS on per-unit summaries, and a permutation of the unit labels). Use it to
  reproduce an earlier unpaired analysis. With `--split-components` the unit is then the
  organelle, and `summary.csv` reports each subset's ICC, design effect and effective
  number of organelles (see [statistics.md](statistics.md)); the run warns when the
  organelles cluster by tomogram.
- **Filter subsets get two warnings.** If two subsets of one class share triangles
  (overlapping filters such as `OMM_dist<40` and `OMM_dist>19`), the run reports how much
  area they share, since shared triangles blur the comparison. If the subsets are defined
  by filters on the very feature being compared (comparing `OMM_dist` between
  `OMM_dist<19` and `OMM_dist>40`), they differ by construction and the run says so.
- Rows go into `summary.csv` (one per subset, with `subset`, `class` and `filter`) and
  `tests.csv` (levels `per_tomogram_paired_summary` and
  `pooled_distribution_paired_permutation`; `subset_a`/`subset_b` name the pair and
  `class_a`/`class_b`, `filter_a`/`filter_b` describe each side). Condition comparisons
  name their pair `condition_a`/`condition_b`.

### Named regions: define a part of a membrane once (`regions:`)

A study usually compares the same subcompartments on many features (curvature, spacing,
verticality, angle to the OMM). Define each one once, at the top level, and use it by name:

```yaml
regions:
  IBM:      {class: IMM, filters: ["IMM:OMM_dist<19"]}
  Junction: {class: IMM, filters: ["IMM:OMM_dist>19", "IMM:OMM_dist<40"]}
  Crista:   {class: IMM, filters: ["IMM:OMM_dist>40"]}

analyses:
  # Regions against each other, within one condition (paired)
  - {name: imm_regions, feature: curvedness_VV, condition: Vehicle,
     subsets: [IBM, Junction, Crista]}

  # One region across conditions (unpaired)
  - {name: crista_curvature, feature: curvedness_VV, region: Crista}

  # A region plus an extra filter for this analysis only
  - {name: crista_spacing, feature: self_dist_min, region: Crista,
     filters: ["IMM:self_id_min!=-1"]}

  # Named and inline subsets together
  - name: crista_vs_omm
    feature: curvedness_VV
    condition: Vehicle
    subsets:
      Crista: {region: Crista}
      OMM:    {class: OMM}
```

- A region is a `class` plus optional `filters`. It cannot set a condition: a region says
  *where on the membrane*; which cells to compare is chosen per analysis, from `groups:`.
- `region: X` on an analysis stands in for its `class` and `filters`. `subsets: [A, B]`
  (a list of names) compares regions; in the mapping form a subset may say `{region: X}`.
- An analysis's or subset's own `filters` **add to** the region's; they never replace them.
  For a different definition, define another region.
- The region's name is what appears in `summary.csv`, `tests.csv`, the violins and the
  report; its filters stay in the `filter` columns.
- An unknown region name stops the run with the closest defined name. A region's class
  and filter columns are checked against the data once, and a problem names the region.
- `morphometrics features` lists each region with the share of its class's area it
  holds, so a region that selects nothing shows up before any analysis runs.

### Choosing which comparisons and tests run

By default every pair of conditions is compared, with every test. Three settings narrow
the comparisons; each works in `comparison:` (for every analysis) and on an analysis
(for that one only):

| Setting | Compares |
|---|---|
| `reference: X` | each condition (or subset) against X only |
| `pairs: [[A, B], [C, D]]` | exactly these pairs |
| `within: <group>` | conditions only among tomograms that share a level of another group |
| *(none)* | every pair |

An analysis's own setting wins: analysis `pairs` > analysis `reference` > comparison
`pairs` > comparison `reference` > every pair. `reference: null` on an analysis means
every pair for that analysis even when the comparison block sets one.

**`within:`** handles designs such as treatment × morphology, where treatment should be
compared only among cells of the same morphology:

```yaml
groups:
  condition:  {Vehicle: ["U*"], Tg: ["T*"]}
  morphology: {elongated: rest, fragmented: ["?F*"]}

comparison:
  group: condition
  reference: Vehicle
  within: morphology      # Tg vs Vehicle among elongated cells, then among fragmented
```

- Each condition × level gets its own violin, grouped by level with a dashed line between
  groups; significance brackets join conditions within a level only.
- `reference` / `pairs` apply inside each level. A level where fewer than two conditions
  have tomograms is skipped, with a note.
- Rows in `summary.csv` and `tests.csv` gain a `within` column (`morphology=fragmented`),
  and the report has one block per level.
- All of an analysis's tests across levels are **one correction family**: splitting by
  morphology does not reduce the correction.
- `within` does not apply to paired (class / region) analyses, which already look inside
  one condition (choose it with `condition:`).

This replaces building one combined bucket per cell of the design (`Veh elongated`,
`Tg elongated`, ...) in every dataset and listing the pairs by hand; it gives the same
numbers. The worked example in [`examples/barad_medina_2023/`](https://github.com/baradlab/surface_morphometrics/tree/main/examples/barad_medina_2023) ports
the paper's 974-line `mitochondria_statistics.py` this way, with named regions for the
subcompartments: a study config for every feature comparison, plus a short script for
per-tomogram quantities (surface areas, contact-site fractions) and 2D histograms.

**`tests:`** chooses the statistical tests, in `comparison:` or per analysis:

| Name | Level | Applies to |
|---|---|---|
| `mann_whitney` (alias `mwu`) | per-tomogram summary | condition comparisons |
| `welch` | per-tomogram summary | condition comparisons |
| `ks_summary` (alias `ks`) | per-tomogram summary | condition comparisons |
| `wilcoxon` | per-tomogram summary | paired subsets |
| `paired_t` | per-tomogram summary | paired subsets |
| `permutation` | whole distribution | both (unpaired or paired form chosen automatically) |

`ttest` is an alias for `welch` and `paired_t`. The default is every test. A test that
does not apply to an analysis is ignored for it, so one list can serve condition and
paired analyses; an analysis left with no applicable test is an error. Each test's
p-values are corrected on their own, so leaving one out never changes another's adjusted
p. `stars:` must name a test that runs. `distribution_test: false` is shorthand for
leaving out `permutation`. `tests: none` runs no tests at all: the analysis writes its
summaries, per-tomogram values and violin only.

**`distribution_statistic:`** (in `comparison:` or per analysis) chooses what the
whole-distribution permutation test measures: `ks` (default, the area-weighted KS
distance, 0 to 1) or `wasserstein` (the area-weighted earth mover's distance, in the
feature's own units, e.g. nm for a distance). The `tests.csv` column is named after it.

p-values are adjusted for multiple comparisons, by default with Holm over the pairs
tested within each analysis; stars use the adjusted p and the raw p is kept. See
[statistics.md](statistics.md#7-multiple-comparisons-adjust-within-a-stated-family) for
choosing a method and family.

**Mistakes are caught before anything runs.** A misspelled setting (`filter:` for
`filters:`), a feature or class the data does not have, a filter on a column the class
lacks, or a comparison group that is not defined each stop the run with a message that
names what is available and the closest match, for example:

```
Error: fix these settings first:
  unknown setting `filter` in analysis `crista_curv`. Did you mean `filters`?
Error: these analyses would find no data:
  analysis `a`: no column `curvedness` on IMM. Did you mean `curvedness_VV`?
```

### Output: one folder per run

`compare_batch`, `compare` and `violin` all write the same files into one folder next to
the config (`--output` to change it): `comparison.output` or `compare_batch/` for a
study, `compare_<feature>_<group>/` for `compare`, `violin_<feature>_<statistic>/` for
`violin`.

- `report.txt` — every comparison in words: the two values and which is higher, the
  per-tomogram test and the whole-distribution test with their adjusted p-values, and
  the main caveat (too few tomograms, a p-value at its floor). Start here.
- `summary.csv` — one row per analysis × condition (or subset).
- `tests.csv` — one row per test, with a `level` column; every number in the report.
  Absent when no test ran.
- `units.csv` — one row per plotted point: the analysis, the unit (tomogram, or
  organelle), its tomogram, class, filter, condition, subset, `within` level and the
  summary value. Re-plot or re-analyze from this.
- `<name>_violin.svg` / `<name>_hist.svg` figures (`--no-plots` to skip them).
- `variograms/<name>/` for each entry of a `variograms:` block (below).

Runs are reproducible: the permutation seed is fixed.

#### What the columns mean

Every row names its `analysis`, `class`, `feature`, `filter`, and (when they apply)
`condition`, `subset` and `within` level. "Summary" below means each unit's area-weighted
`statistic` (median by default).

**`units.csv`** — one row per plotted point.

| Column | Meaning |
|---|---|
| `unit` | the tomogram, or `<tomogram>#c<component>` with `--split-components` |
| `tomogram` | the tomogram the unit belongs to |
| `statistic`, `value` | the summary used and its value for this unit |

**`summary.csv`** — one row per analysis × condition (or subset).

| Column | Meaning |
|---|---|
| `n_tomograms` / `n_organelles` | number of units |
| `mean`, `sd` | mean and standard deviation of the units' summaries (not of triangles) |
| `icc`, `design_effect`, `n_effective` | organelle-level analyses only: intraclass correlation, the variance inflation it implies (1 + (m − 1)·ICC), and the number of independent points it is worth |

**`tests.csv`** — one row per test. The `level` column says which kind:

| `level` | What was compared |
|---|---|
| `per_tomogram_summary` | per-tomogram summaries between two conditions (or unpaired subsets) |
| `per_organelle_summary` | the same, one point per organelle |
| `per_tomogram_paired_summary` | per-tomogram summaries of two subsets of the same tomograms |
| `pooled_distribution_permutation` | whole pooled distributions, tomograms shuffled between conditions |
| `pooled_distribution_paired_permutation` | whole distributions of two subsets, labels swapped within each tomogram |

| Columns | Meaning |
|---|---|
| `condition_a` / `condition_b`, `subset_a` / `subset_b`, `class_a` / `class_b`, `filter_a` / `filter_b` | the two sides of the comparison |
| `n_a`, `n_b`; `n_pairs`; `n_only_a`, `n_only_b` | units per side; tomograms with both subsets; tomograms left out of a paired test because they have only one side |
| `mean_a`, `mean_b` | summary rows: mean of the units' summaries. Pooled rows: the pooled (`ci_statistic`) estimate over tomograms |
| `ci95_a`, `ci95_b` | summary rows: 1.96 × standard error of the units' summaries |
| `mean_diff` | paired rows: mean per-tomogram difference (a − b) |
| `mwu_U`, `mwu_p` | Mann-Whitney U and p |
| `ttest_t`, `ttest_p` | Welch t and p |
| `ks_stat`, `ks_p` | KS test on the per-unit summaries (not on triangles) |
| `wilcoxon_W`, `wilcoxon_p`; `ttest_rel_t`, `ttest_rel_p` | paired tests |
| `ks` or `wasserstein` | pooled rows: the whole-distribution statistic (named after `distribution_statistic`) |
| `ks_uncentered`, `center` | paired pooled rows: the statistic before each tomogram was shifted by its `center` (median or mean), and that setting |
| `p_permutation` | permutation p-value of the pooled statistic |
| `p_floor`, `at_floor`, `exact` | smallest p the design allows; whether p is at it; whether every shuffle was tried |
| `n_units_a`, `n_units_b`, `n_tomograms_a`, `n_tomograms_b` | pooled rows: units and tomograms per side |
| `ci_statistic`, `ci_a_low`, `ci_a_high`, `ci_b_low`, `ci_b_high` | 90% cluster confidence interval per side, over tomograms |
| `diff`, `diff_ci_low`, `diff_ci_high` | paired pooled rows: mean per-tomogram difference with its 90% interval |
| `*_p_adj` | the p-value after multiple-comparison correction |
| `*_stars` | stars for that test, from its adjusted p (the violins draw those of the test chosen with `stars:`) |
| `correction`, `n_comparisons` | the correction applied and how many tests it covered |

### Variograms in a study (`variograms:`)

Spatial QC (`morphometrics variogram`, see [statistics.md](statistics.md)) can live in
the same study config, next to the analyses:

```yaml
variograms:
  - {name: thickness_qc, feature: thickness, classes: [OMM, IMM], max_h: 60}
  - {name: crista_curvature, feature: curvedness_VV, region: Crista, geodesic: true}
```

An entry takes `feature` (required), `name` (default: the feature), `classes` or a
`region`, `filters`, and the command's settings (`max_h`, `bins`, `seeds`, `min_pairs`,
`min_triangles`, `geodesic`, `classical`, `model`, `seed`). `compare_batch` runs them
after the analyses (`--no-variograms` to skip, `--only <name>` for one), and
`morphometrics variogram study.yml` with no `--feature` runs only them. Each writes
`variograms/<name>/` in the study's output folder: `variogram.csv` (one row per surface,
with that tomogram's groups, plus a pooled row per class), `report.txt`, and a figure
per class.

---

## The `Dataset` object (Python API)

For analyses the commands do not cover, `Dataset` is the programmatic entry point. It is
the successor to `morphometrics_stats.Experiment`: same `dataset[tomogram][class]` access,
but **lazy** (assembling it only globs filenames; each CSV is read on first use and
cached), **metadata-aware** (the `groups:` block), and it feeds the `spatial_stats` tools
directly.

```python
from surface_morphometrics.config_utils import load_config
from surface_morphometrics.dataset import Dataset

config = load_config("config.yml", require=("seg_dir", "work_dir", "segmentation_values"))
ds = Dataset.from_config(config)          # applies selection, reads groups, validates them

ds.tomograms()                            # -> ['TE1', 'TF1', 'UF3', ...]
ds.metadata("TF1")                        # -> {'condition': 'Tg', 'morphology': 'fragmented'}
df = ds["TF1"]["IMM"]                      # a surface's per-triangle DataFrame (lazy, cached)

# Every IMM surface of the Tg tomograms
for surf in ds.surfaces(label="IMM", condition="Tg"):
    print(surf.tomo, surf.metadata, len(surf.load()))
```

### Feeding the statistics tools

`Dataset.collect_feature` returns per-unit `(values, areas)` arrays with all the filtering
and selection applied — exactly what the `spatial_stats` functions consume. This is how to
build a comparison the `compare` command does not express (a custom effect size, a
three-way design reduced to pairs, a non-standard unit, etc.):

```python
from surface_morphometrics import surface_filters as sf
from surface_morphometrics.spatial_stats import permutation_test, cluster_t_interval

# Cristae only, per tomogram
clauses = sf.parse_filters(["IMM:OMM_dist>=20"])
records, diag = ds.collect_feature("curvedness_VV", filters=clauses)
#   records: list of (label, unit, stratum, values, areas)

# Keep the IMM class, tag each unit with its condition, run the permutation test
imm = [(unit, stratum, v, a) for (label, unit, stratum, v, a) in records if label == "IMM"]
values     = [v for _u, _s, v, _a in imm]
areas      = [a for _u, _s, _v, a in imm]
conditions = [ds.metadata(stratum)["condition"] for _u, stratum, _v, _a in imm]

result = permutation_test(values, conditions, statistic="wasserstein",
                          unit_weights=areas, reps=5000)
print(result["observed"], result["p_value"], result["min_possible_p"])
```

Because `records` carry the `stratum` (tomogram), nested designs are a one-line change —
pass `strata=[stratum for …]` to `permutation_test` when the unit is the organelle but the
condition is assigned per tomogram. See [statistics.md](statistics.md#library-map) for the
full menu (`estimate_neff`, `intraclass_correlation`, `cluster_bootstrap`, …).

### Caching

Reading a large run's CSVs repeatedly is the slow part of iterating on an analysis. Set
`statistics.cache: true` (or `Dataset.from_config(config, cache=True)`) to cache each
parsed surface to **parquet**, keyed by the source CSV's path/mtime/size. A later run
reads the parquet instead of re-parsing the CSV — roughly **4× faster** on a
400k-triangle surface, with parquet files about half the size. The key changes whenever a
surface is re-run, so a stale cache is never used. Parquet support comes from `pyarrow`, a
regular dependency; if a cache write ever fails (e.g. an unwritable folder) the cache turns
itself off with a note and analysis continues from the CSVs.

### Compatibility with older scripts

`Dataset.to_experiment()` / `to_pickle()` materialize a classic `Experiment` for the
pickle-based scripts in `old_scripts/`. Treat this as a convenience snapshot, not a
cache: pickles of numpy-backed objects do not load across a numpy major-version change
(the reason the cache is parquet, not pickle). Prefer rebuilding the `Dataset` from the
config.

Going the other way, `PickleDataset.from_pickle("old.pkl", groups=...)` serves an existing
`Experiment` pickle through the `Dataset` interface (filtering, grouping, collection all
work), for datasets whose CSVs no longer exist. It loads pickles written from a script
(whose classes are recorded as `__main__.Experiment`) without any `__main__` injection.
It is a migration path: regenerate the per-surface CSVs while the pickle still loads.

A different backend needs only `exists(tomo, label)` and `load(tomo, label)` overridden on
a `Dataset` subclass; everything else comes from the base class.
