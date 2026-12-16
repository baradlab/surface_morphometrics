# Protein patches and connected components

These tools tag regions of a membrane graph with an integer id so per-region statistics (curvature, thickness, etc.) can be computed and compared. They share the `patch_analysis` section of `config.yml`. `generate_patches` adds its columns to the membrane's own `.gt/.vtp/.csv` in place; `label_components` writes separate `*_components.{gt,vtp,csv}` files. Either way every per-triangle property is available for pandas.

**Protein-centered patches** — `morphometrics generate_patches`. Given a STAR file of particle coordinates (ATP synthase, ribosomes, …) and a membrane graph, places a circular patch (`patch_radius` nm) on the nearest membrane triangle to each particle:
```bash
morphometrics generate_patches config.yml                                    # batch over all tomograms
morphometrics generate_patches config.yml --graph morphometrics/TS1_IMM.AVV_rh9.gt --star TS1.star
morphometrics generate_patches config.yml --no-random                       # skip random control patches
```

- Column names start with `measurement_prefix` (default `ribo`), so several kinds of particle can be patched onto the same membrane by re-running with another prefix. Below, `<p>` is that prefix.
- Each patch is identified by the particle's **STAR line ID** (`<p>_patch_number` / `<p>_patch_center`).
- Triangles in overlapping patches go to the **nearest** center; the deciding distances are stored as `<p>_patch_center_distance` and `<p>_protein_distance`.
- With `generate_random: true`, matched **random control patches** are placed (`random_min_distance`, reproducible via `random_seed`) as `<p>_random_patch_number` / `<p>_random_patch_center`, reusing ids so `<p>_random_patch_number == i` controls for `<p>_patch_number == i`.
- `particle_max_distance` skips particles too far from the membrane (`null` disables).
- **Batch STAR matching:** STAR files live in `star_dir`, matched per tomogram via `star_pattern` (default `"{tomo}.star"`); coordinate/pixel-size columns are configurable and default to RELION conventions.
- **Which particles are used:** by default *every* row in the STAR is used, so each STAR must hold only that tomogram's particles. For a **combined multi-tomogram STAR**, set `star_tomo_column` (e.g. `rlnMicrographName`); rows are matched to the tomogram by **basename** (tolerating paths, `.mrc` extensions, and different pixel-size/bin names like `/data/TS_004.mrc_6.65Apx.mrc`). `patch_id` stays tied to the original STAR row. Single-graph mode: `--star-tomo-column`/`--tomo-name`.
- **Annotated STAR output:** with `annotate_star: true`, writes `{star}_{label}_meshannotated.star` adding `patch_id`, `mesh_distance`, and `mesh_neighbor_id` per particle — useful for particle-side filtering (e.g. selecting cotranslating ribosomes by `mesh_distance`).

**Connected components** — `morphometrics label_components`. Labels each connected component with `component_number` (1..N by size; `min_component_size` drops small ones) and writes `<surface>_components.{gt,vtp,csv}`. Parallels `<p>_patch_number`, so the same per-region math applies:
```bash
morphometrics label_components config.yml                  # all AVV graphs
morphometrics label_components config.yml --graph morphometrics/TS1_IMM.AVV_rh9.gt
```

**Per-region statistics** — `morphometrics patch_statistics`. One property-agnostic, area-weighted aggregator for patches *and* components; reads the per-triangle CSVs and writes one tidy `patch_statistics.csv` (one row per region):
```bash
morphometrics patch_statistics config.yml                              # every membrane CSV (*.AVV_rh<radius_hit>.csv) in work_dir
morphometrics patch_statistics config.yml --pattern "*_components.csv" # components instead
morphometrics patch_statistics config.yml --properties curvedness_VV,thickness --csv TS1_IMM.AVV_rh9.csv
```
Auto-detects whichever label columns are present (`<p>_patch_number`, `<p>_random_patch_number`, `component_number`) and tags each row with `region_type` (e.g. `ribo_patch` / `ribo_random_patch` / `component`) so real patches and controls land in one table. Reports area-weighted mean and median per property (`statistics_properties`), plus `n_triangles` and `total_area`. Zero/NaN values are dropped per property (`--keep-zeros` to keep); region id 0 is always excluded.

**Arbitrary region extractor** — `morphometrics extract_patches`. Splits a graph into independent `.gt/.vtp/.csv` subsets by a label column or by thresholding any vertex property:
```bash
morphometrics extract_patches config.yml --graph morphometrics/TS1_IMM.AVV_rh9.gt --by ribo_patch_number       # one file per patch
morphometrics extract_patches config.yml --graph morphometrics/TS1_ER.AVV_rh9.gt --property OMM_dist --max 30   # ER within 30 nm of OMM
```

> This workflow is ported from [GrotjahnLab/patch_analysis](https://github.com/GrotjahnLab/patch_analysis). Still to come: the flipper-based line-scan sampling.
