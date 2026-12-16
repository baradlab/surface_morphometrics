# Barad, Medina et al. (JCB 2023): mitochondrial ultrastructure

This example reproduces the statistics of the surface morphometrics paper (Barad, Medina
et al., *J. Cell Biol.* 2023, [doi:10.1083/jcb.202204093](https://doi.org/10.1083/jcb.202204093))
with the comparison tools. The original analysis is
[`old_scripts/mitochondria_statistics.py`](../../old_scripts/mitochondria_statistics.py)
(974 lines). The design is Vehicle vs thapsigargin (Tg), within elongated and fragmented
mitochondria.

| File | What it does |
|---|---|
| [`mitochondria_study.yml`](mitochondria_study.yml) | Every per-triangle feature comparison in the original script, as 24 entries under `analyses:`: distances, curvedness, spacing, verticality and angles, for the OMM, the IMM and its IBM / junction / crista regions, and the ER. |
| [`mitochondria_extras.py`](mitochondria_extras.py) | The outputs that are not feature comparisons: surface areas per tomogram, OMM-ER contact-site areas and fractions, and 2D histograms. It reads the same study config. |

```bash
morphometrics compare_batch mitochondria_study.yml
python mitochondria_extras.py mitochondria_study.yml
```

## What changed from the original script

- **Grouping is declared once.** The tomogram names encode the design (first letter
  untreated/treated, second letter elongated/fragmented). The old script decoded them with
  `key[1] == "F"` inside every loop. The config declares the groups once per dataset and
  checks them when the data loads.
- **Subcompartments are named regions.** The IBM, junction and crista splits are named
  once under `regions:` instead of being repeated as inline filters in every section.
- **"Within each morphology" is one setting.** `within: morphology` replaces building a
  bucket for every combination of treatment and morphology and listing the pairs by hand.
- **Exclusions apply everywhere.** The old script skipped UF3 and TE1 by name in most
  sections, but not in OMM-ER distance or OMM curvature. Here the exclusion is written on
  the dataset that holds each tomogram and applies to every analysis.
- **Statistics:** the tomogram is the unit of replication. The tests are a per-tomogram
  summary test and a permutation test over tomograms, and the confidence intervals are
  cluster (per-tomogram) intervals. The old script compared pooled triangles with a KS test
  and an effective-N correction.

## Data

Set each dataset's `work_dir` to its `morphometrics` output folder. A legacy `Experiment`
pickle also works, through `pickle:`.
