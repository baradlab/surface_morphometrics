# Vilas et al. 2026: Drp1

A comparison of five conditions, drawn from four separately processed datasets:
Noncorrelated, Drp1+Mitotracker, Drp1+MFF, and K38A split into Drp1-negative and
Drp1-positive tomograms.

| | Original analysis | Now |
|---|---|---|
| Code | four scripts, `stats_3way.py` (1,125 lines), `stats_4way.py` (1,169), `stats_5way.py` (1,579) and `stats_k38a.py` (934), about 85% identical | one study config, [`drp1_study.yml`](drp1_study.yml) (140 lines, 81 without comments) |
| A different set of conditions | copy a script and edit it | `--conditions A --conditions B ...` on the command line |
| Group membership | a hard-coded `POSITIVE_TOMOS` set, `lambda` filters, and parallel index-coupled lists of labels | declared once under `groups:` and checked on load. A tomogram in no group, or in two, is an error |
| Subcompartments | inline `imm[imm["OMM_dist"] < 19]`, repeated in each section | `filters: ["IMM:OMM_dist<19"]` |
| Adding an analysis | copy a block of about 60 lines | add one YAML entry |
| Full-distribution test | pooled KS with an effective-N correction | permutation test over tomograms |
| Confidence intervals | bootstrap over triangles | cluster (per-tomogram) t-interval |

[`legacy/stats_5way.py`](legacy/stats_5way.py) is the original 5-way script, kept for
side-by-side reading. It is not meant to run from here: it imports the old
`morphometrics_stats` module layout and reads pickles from the working directory.

```bash
morphometrics compare_batch drp1_study.yml                    # the full 5-way
morphometrics compare_batch drp1_study.yml --conditions Noncorrelated \
    --conditions "K38A Negative" --conditions "K38A Positive"    # a 3-way
```

## Scope

The study config covers the per-triangle feature comparisons in the 5-way script:
- OMM-IMM and OMM-ER distance;
- curvedness of the IMM and its IBM, junction and crista regions;
- OMM and ER curvedness;
- OMM verticality.

It adds crista curvedness heterogeneity, which the old scripts could not express.

Several sections of the 5-way script are outside this config:
- surface areas;
- ER contact sites;
- 2D histograms;
- the constriction analyses (section 12).

The [`barad_medina_2024`](../barad_medina_2024/) example shows how to handle those in a
short script that reads the same config. Spacing and relative angle are one entry each
there.

## Reproducing the manuscript numbers

The config pins three settings, so that a re-run matches the manuscript:
- `correction: none`: the manuscript numbers are uncorrected, while `compare_batch`
  applies Holm correction by default.
- `exact: false`: always sample permutations.
- `all_summary_pairs: true`: test every pair at the per-tomogram level.

The OMM-IMM distance analysis drops OMM triangles more than 40 nm from the IMM. That is a
data-quality filter: where the IMM was not segmented, OMM triangles measure the distance
to a far-away IMM. The config explains this in a comment.

## Data

Paths are relative to the config. Point each dataset's `work_dir` at its
`morphometrics` output folder. A dataset that only survives as a legacy `Experiment`
pickle loads through `pickle:`.
