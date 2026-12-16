# Worked examples

Each folder holds the statistics for one paper, written as a `compare_batch` study config
and set beside the script that originally produced them. The configs show how much less
code the comparison tools need. They also show what changes in the statistics: the
tomogram, not the triangle, is the unit of replication.

| Example | Paper | Original analysis | Now |
|---|---|---|---|
| [`barad_medina_2024/`](barad_medina_2024/) | Barad, Medina et al., *J. Cell Biol.* 2023: mitochondrial ultrastructure under ER stress (Vehicle vs thapsigargin, elongated vs fragmented) | [`old_scripts/mitochondria_statistics.py`](../old_scripts/mitochondria_statistics.py), 974 lines | a 162-line study config (24 analyses) plus a 165-line script for the outputs that are not feature comparisons |
| [`vilas_2026/`](vilas_2026/) | Vilas et al. 2026: Drp1 (a 5-way comparison across four separately processed datasets) | four near-duplicate scripts, `stats_3way/4way/5way/k38a.py`, 4,807 lines (the 5-way is in [`vilas_2026/legacy/`](vilas_2026/legacy/)) | a 140-line study config (10 analyses); a 3-way is a command-line flag, not a new script |

The tomograms are not part of this repository. Point each config's `work_dir` (or `pickle`)
paths at your copy of the processed data, then run:

```bash
morphometrics compare_batch <study>.yml
```

New to the comparison tools? Start with [Your first comparison](../docs/getting_started.md).
The config format is documented in [docs/dataset.md](../docs/dataset.md).
