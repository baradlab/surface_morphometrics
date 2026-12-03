# Your first comparison

From quantified surfaces to a written result in four commands. You need a pipeline run
that has finished at least `pycurv` (and `distances_orientations` or `measure_thickness`
if you want those measurements), and its `config.yml`.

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
  (`ctrl_ts_001`, `drug_ts_002` → `ctrl`, `drug`). Rename the buckets and check them with
  `morphometrics features`. If the names show no pattern, every tomogram goes in one
  bucket and you list each condition's names or globs yourself.
- **`comparison:`** — which group to compare, and the multiple-comparison correction.
- **`analyses:`** — one analysis ready to run, plus every other comparison your data
  supports, commented out. Delete the `# ` in front of the ones you want.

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

  # One class split into regions by a filter (here: IMM near vs far from the OMM)
  - name: imm_regions
    feature: curvedness_VV
    class: IMM
    subsets:
      Boundary: {filters: ["IMM:OMM_dist<19"]}
      Cristae:  {filters: ["IMM:OMM_dist>40"]}
```

If you compare the same regions on several features, define them once under `regions:`
and write `region: Crista` or `subsets: [Boundary, Cristae]` instead (see
[dataset.md](dataset.md#named-regions-define-a-part-of-a-membrane-once-regions)).

The first compares independent groups of tomograms. The other two compare subsets
measured in the same tomograms, so they use paired tests, which hold the
tomogram-to-tomogram variation fixed. You do not choose this: it follows from what the
subsets differ by.

## 4. Run it and read the report

`morphometrics compare_batch config.yml` checks the whole study before running. A
misspelled setting, a class or column your data does not have, or an undefined group
stops it with a message saying what to type. Then it writes, to `compare_batch/`:

- **`report.txt`** — one short paragraph per comparison:

  ```
  imm_curvedness_vv: curvedness_VV on IMM -- per-tomogram median
    ctrl vs drug: 0.0401 vs 0.05022 (drug higher; 4 vs 4 tomograms)
      Per-tomogram medians: Mann-Whitney p = 0.0286 (Holm-adjusted over 1) *
      Whole distributions: KS = 0.38, p = 0.0286 (exact; Holm-adjusted over 1) *
        Before correction, p = 0.0286 is the smallest possible with 4 vs 4 tomograms:
        every tomogram agrees, and only more tomograms can give a smaller p.
  ```

- `summary.csv` and `tests.csv` with every number, and a violin and histogram per analysis.

Each comparison is tested two ways. **Per-tomogram summaries** use one value per tomogram
(the dots on the violin). **Whole distributions** use every triangle, but take the p-value
from shuffling whole tomograms, because triangles of one membrane are not independent.
Either way, the number of tomograms sets how small a p-value can be. When the report
says a p-value is at its floor, more tomograms is the only way to a stronger result.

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
| `statistic` | analysis | the per-tomogram summary: `median` (default), `mean`, `peak`, `std` |

Everything else (several datasets at once, custom pairs, colors, corrections, the
statistical reasoning) is in [dataset.md](dataset.md) and [statistics.md](statistics.md).
