# Your first comparison

From quantified surfaces to a written result in four commands. You need a pipeline run
that has finished at least `pycurv` (and `distances_orientations` or `measure_thickness`
if you want those measurements), and its `config.yml`.

> **Comparing signed curvature?** `mean_curvature_VV`, `shape_index_VV`, `kappa_1`/`kappa_2`
> and the thickness `offset` change sign with the direction of the surface normals, which
> pycurv leaves arbitrary. Run `morphometrics flip_normals config.yml` (and check the
> result; see [normals.md](normals.md)) before comparing them between tomograms.
> `curvedness_VV`, distances and thickness do not depend on it.

```bash
morphometrics features config.yml        # 1. what can I compare?
morphometrics new_study config.yml       # 2. draft a study into config.yml
morphometrics compare_batch config.yml   # 3. run it (edit the draft first)
cat compare_batch/report.txt             # 4. read the results in words
```

## 1. See what you can compare

`morphometrics features config.yml` lists, from your own data:

- the membrane **classes** (the `segmentation_values` names) and how many surfaces each has;
- how your tomograms fall into **groups** (conditions), if the config defines any;
- for each class, the **columns** you can compare, each with its meaning and how many
  surfaces carry it.

```
Classes:   IMM (8 surfaces), OMM (8 surfaces), ER (8 surfaces)
Columns (number of surfaces with each):
  IMM:
    curvedness_VV            8/8   curvature magnitude (1/nm); the preferred curvature measure
    OMM_dist                 8/8   distance to the nearest OMM (nm)
```

Those names are what you write as `class:` and `feature:` below.

## 2. Draft a study

`morphometrics new_study config.yml` appends a starter block to the end of your config
(nothing above it changes):

- **`groups:`** — your conditions, guessed from shared tomogram-name prefixes
  (`ctrl_ts_001`, `drug_ts_002` → `ctrl`, `drug`). The prefix is the text before the
  first `_`, `-` or `.`; a guess is made only when there are 2 to 6 prefixes, each shared
  by at least 2 tomograms. Rename the buckets and check them with
  `morphometrics features`. If the names show no such pattern, every tomogram goes in one
  bucket and you list each condition's names or globs yourself.
- **`comparison:`** — which group to compare, and the multiple-comparison correction,
  with the optional settings commented out: `reference`, `stars`, `within` (named after
  your second group if you have one) and `tests`.
- **`regions:`** (commented) — if one class has a distance to another, two named regions
  that split it near and far, e.g. `IMM_near_OMM` (`OMM_dist < 20` nm) and
  `IMM_far_from_OMM` (`OMM_dist > 40` nm, leaving a gap so the two do not blur into each
  other). These cutoffs are only a starting point: uncomment the regions and set the
  distances that mean something for your membranes.
- **`analyses:`** — one analysis ready to run, plus every other comparison your data
  supports, commented out: class against class, the two regions against each other, every
  class × column, and every column restricted to a region. Delete the `# ` in front of the
  ones you want.

Use `--print` to see the draft without changing the file.

## 3. The three kinds of comparison

Every analysis compares named subsets of triangles on one feature. What changes is how
the subsets differ:

```yaml
analyses:
  # One class under different conditions: the usual treatment comparison
  - name: imm_curvature
    class: IMM
    feature: curvedness_VV

  # Different classes in the same cells
  - name: membrane_curvature
    feature: curvedness_VV
    subsets:
      OMM: {class: OMM}
      IMM: {class: IMM}

  # One class split into regions (here: IMM near vs far from the OMM)
  - name: imm_regions
    feature: curvedness_VV
    subsets: [Boundary, Cristae]

regions:      # top level, next to analyses: -- define each region once
  Boundary: {class: IMM, filters: ["IMM:OMM_dist<19"]}
  Cristae:  {class: IMM, filters: ["IMM:OMM_dist>40"]}
```

A region is a class plus filters, named once and used anywhere: `subsets: [Boundary,
Cristae]` compares them, and `region: Cristae` in an analysis compares the cristae across
conditions. An analysis's own `filters:` add to a region's. See
[dataset.md](dataset.md#named-regions-define-a-part-of-a-membrane-once-regions).

The first compares independent groups of tomograms. The other two compare subsets
measured in the same tomograms, so they use paired tests, which hold the
tomogram-to-tomogram variation fixed. You do not choose this: it follows from what the
subsets differ by.

**Comparing only within a group.** If your design has a second factor, such as
morphology, and treatment should be compared only among cells of the same morphology,
define both groups and add `within: morphology` to `comparison:`. Each analysis then
compares the conditions among elongated cells, then among fragmented cells, and corrects
over both. To test only against a control, add `reference: <control>`; to choose the
statistical tests, add `tests:`. See
[dataset.md](dataset.md#choosing-which-comparisons-and-tests-run).

## 4. Run it and read the report

`morphometrics compare_batch config.yml` checks the whole study before running. A
misspelled setting, a class or column your data does not have, or an undefined group
stops it with a message saying what to type. Then it writes, to `compare_batch/`:

- **`report.txt`** — one short paragraph per comparison:

  ```
  imm_curvature: curvedness_VV on IMM -- per-tomogram median
    ctrl vs drug: 0.0401 vs 0.05022 (drug higher; 4 vs 4 tomograms)
      Per-tomogram medians: Mann-Whitney p = 0.0286 (Holm-adjusted over 1) *
      Whole distributions: KS = 0.38, p = 0.0286 (exact; Holm-adjusted over 1) *
        Before correction, p = 0.0286 is the smallest possible with 4 vs 4 tomograms:
        every tomogram agrees, and only more tomograms can give a smaller p.
  ```

- `summary.csv` and `tests.csv` with every number, `units.csv` with the value of every
  tomogram (the dots on the violins), and a violin and histogram per analysis.

For a quick look at one feature, `morphometrics violin` (classes side by side) and
`morphometrics compare` (conditions side by side) run the same engine on a one-off study
and write the same files.

Each comparison is tested two ways. **Per-tomogram summaries** use one value per tomogram
(the dots on the violin). **Whole distributions** use every triangle, but take the p-value
from shuffling whole tomograms, because triangles of one membrane are not independent.
Either way, the number of tomograms sets how small a p-value can be. When the report
says a p-value is at its floor, more tomograms is the only way to a stronger result.

### Reading the report: the words it uses

- **`0.0401 vs 0.05022`** — the average, over tomograms, of each tomogram's summary (here
  its area-weighted median). The number of tomograms follows.
- **Area-weighted** — every triangle counts in proportion to its area, so a finely meshed
  patch does not outvote a coarse one.
- **Unit of replication** — what counts as one independent observation. Here it is the
  tomogram (or, with `--split-components`, the organelle), never the triangle: triangles
  of one membrane are neighbors and move together.
- **Mann-Whitney / Welch** — tests on the per-tomogram values between conditions (ranks,
  or means). **Wilcoxon / paired t** are their paired versions, used when two classes or
  regions come from the same tomograms; a tomogram missing one of them is left out of that
  pair, and the report says so.
- **KS** (Kolmogorov-Smirnov distance) — how far apart two whole distributions are, from 0
  (identical) to 1 (no overlap). **Wasserstein** (with `distribution_statistic:
  wasserstein`) is the same idea in the feature's own units: how far, on average, one
  distribution must shift to match the other.
- **Exact** — every possible way of shuffling the tomograms between the groups was tried,
  so the p-value has no sampling error. Otherwise `reps` random shuffles are used.
- **Floor** — the smallest p-value the design can produce (all tomograms of one group on
  the same side). With 4 vs 4 tomograms it is 0.029; no effect size can beat it.
- **Holm-adjusted over N** — the p-value after correcting for the N comparisons run
  together (see `correction` in [dataset.md](dataset.md)); the stars use this adjusted
  value. `fdr_bh` is a less strict alternative for large screens.
- **Stars** — `*` p < 0.05, `**` < 0.01, `***` < 0.001, `****` < 0.0001 by default
  (`statistics.star_cutoffs` changes them; the report's header line states the ones used).
- **Confidence intervals** in `[low, high]` are 90% intervals computed over tomograms.
- **ICC** (with `--split-components`) — how much of the variation between organelles is
  really variation between tomograms. Near 0, organelles behave as independent points;
  near 1, organelles from one tomogram are alike, and the effective number of points is
  closer to the number of tomograms. The report warns when it is high.

Every column of `summary.csv`, `tests.csv` and `units.csv` is listed in
[dataset.md](dataset.md#what-the-columns-mean).

## One condition, or only a few tomograms

**No conditions to compare.** If every tomogram is the same condition and you want to
compare membranes or regions (OMM vs IMM, cristae vs boundary membrane), `compare_batch`
still needs a `groups:` block. Put every tomogram in one bucket:

```yaml
groups:
  condition:
    All: ["*"]
```

and write analyses with `subsets:` (section 3). For a quick look at one feature across
every membrane, `morphometrics violin config.yml -n <feature>` needs no groups at all.

**How many tomograms a test needs.** The tomogram is the unit of replication, so the
number of tomograms, not triangles, sets the smallest p-value a design can produce:

| Design | Smallest possible two-sided p |
|---|---|
| Paired (classes or regions in the same tomograms), *n* tomograms | 1 tomogram: 1; 5: 0.0625; **6: 0.031** |
| Two conditions, *n* vs *n* tomograms | 3 vs 3: 0.1; **4 vs 4: 0.029** |

With fewer, the report still gives every value and effect size and says the p-value is at
its floor; treat the result as description, not a test. A single tomogram can be
described (values, histograms, `units.csv`) but not tested.

## Settings worth knowing on day one

| Setting | Where | What it does |
|---|---|---|
| `class`, `feature` | analysis | what to measure (names from `features`) |
| `filters` | analysis or subset | keep only some triangles, e.g. `["IMM:OMM_dist>40"]` |
| `subsets` | analysis | compare classes or regions instead of conditions |
| `reference` | `comparison:` or analysis | test everything against one condition or subset only |
| `within` | `comparison:` or analysis | compare conditions only inside each level of another group (e.g. morphology) |
| `regions` | top level | name parts of a membrane once; use them as `region:` or in `subsets:` |
| `tests` | `comparison:` or analysis | run only some statistical tests |
| `stars: mwu` | `comparison:` | significance stars on the violins |
| `star_cutoffs` | `statistics:` | the p-value cutoffs for the stars (default `standard`: `*` < 0.05 … `****` < 0.0001) |
| `statistic` | analysis | the per-tomogram summary: `median` (default), `mean`, `peak`, `std` |
| `distribution_statistic` | `comparison:` or analysis | what the whole-distribution test measures: `ks` (default) or `wasserstein` |
| `paired: false` | analysis with `subsets:` | test classes or regions as independent groups instead of pairing them by tomogram |
| `variograms` | top level | spatial-correlation QC run with the study ([dataset.md](dataset.md#variograms-in-a-study-variograms)) |

Everything else (several datasets at once, custom pairs, colors, corrections, the
statistical reasoning) is in [dataset.md](dataset.md) and [statistics.md](statistics.md).

For complete, real studies, see the [worked examples](https://github.com/baradlab/surface_morphometrics/tree/main/examples):

- [`barad_medina_2023`](https://github.com/baradlab/surface_morphometrics/tree/main/examples/barad_medina_2023): treatment within morphology, with
  named regions.
- [`vilas_2026`](https://github.com/baradlab/surface_morphometrics/tree/main/examples/vilas_2026): five conditions drawn from four separately
  processed datasets.

Each one sits next to the script it replaces.
