# Surface Morphometrics Pipeline
![Workflow Figure](https://raw.githubusercontent.com/baradlab/surface_morphometrics/master/Workflow_title.png)
### Quantification of Membrane Surfaces Segmented from Cryo-ET or other volumetric imaging.
Author: __Benjamin Barad__/*<benjamin.barad@gmail.com>*, developed in close collaboration with Michaela Medina.

A pipeline of tools to generate robust open-mesh surfaces from voxel segmentations of biological membranes
using the Screened Poisson algorithm, calculate morphological features including curvature and membrane–membrane
distance using pycurv's vector-voting framework, and convert these morphological quantities into morphometric insights.

Everything is driven by a single `morphometrics` command plus a `config.yml` file.

🌐 **Documentation website: [baradlab.com/surface_morphometrics](https://baradlab.com/surface_morphometrics/)** — the guides below, searchable, plus links to our hands-on courses.

📖 **[Complete Quantifications Documentation](docs/quantifications.md)** — reference guide for all morphological measurements and their interpretations.

🚀 **[Your first comparison](docs/getting_started.md)** — from quantified surfaces to a written result in four commands: `features`, `new_study`, `compare_batch`, then read `report.txt`.

📊 **[Statistics & Visualization](docs/statistics.md)** — how the distribution-comparison tools are organized and why (unit of replication, permutation tests, effective-N, plots).

🗂️ **[Datasets, filtering & grouped comparisons](docs/dataset.md)** — filter triangles (e.g. cristae), select and group tomograms, combine several runs, run `morphometrics compare` / `compare_batch`, and drive the stats tools from the `Dataset` API.

🧭 **[Normal orientation](docs/normals.md)** — make curvature signs comparable between tomograms, and check the result in ParaView.

## Contents
- [Installation](#installation)
- [Quick start](#quick-start)
- [Example data](#example-data)
- [The pipeline](#the-pipeline)
- [Analysis & visualization](#analysis--visualization)
- [Reference](#reference)
- [Troubleshooting](#troubleshooting)
- [Upgrading from older versions](#upgrading-from-older-versions)
- [Dependencies](#dependencies)
- [Citation](#citation)

---

## Installation

### Option 1: Conda (recommended)
The fastest, easiest starting point for most Linux boxes, and now for Mac as well.
1. Clone the repository: `git clone https://github.com/baradlab/surface_morphometrics.git`
2. Create the environment (this also installs the toolkit and the `morphometrics` command via `pip install -e .`): `conda env create -f environment.yml`
3. Activate it: `conda activate morphometrics`
4. Check the install: `morphometrics --help` should list the pipeline subcommands.
5. *(Optional)* To set up the napari GUI, from the surface_morphometrics folder run `pip install -e ".[gui]"` (the quotes are needed in zsh, the macOS default shell).

> Older Ubuntu installs (and some other Linux distributions) have known issues with graph-tool. If the main environment file fails, try `conda env create -f environment-ubuntu.yml` instead (tested on Ubuntu 22.04 LTS).

> If you pull updates into an existing clone and the `morphometrics` command seems out of date, re-run `pip install -e .` from the repo root inside the activated environment.

### Option 2: Docker
Useful on Windows and other systems where graph-tool or pymeshlab do not play nicely with conda. The image ships with all dependencies pre-installed.
```bash
git clone https://github.com/baradlab/surface_morphometrics.git
cd surface_morphometrics/docker
./sm-up.sh      # build/pull, start, and enter the container
# ... run morphometrics commands inside the container ...
exit            # leave the container
./sm-down.sh    # stop the container
```
Start a later session the same way (`cd surface_morphometrics/docker && ./sm-up.sh`); end it with `exit` then `./sm-down.sh`.

### Shell completion (optional)
`morphometrics` is a [click](https://click.palletsprojects.com/) command, so tab-completion of subcommands and options is available. Add the matching line to your shell startup file:
```bash
# ~/.bashrc  (bash >= 4.4)
eval "$(_MORPHOMETRICS_COMPLETE=bash_source morphometrics)"
# ~/.zshrc
eval "$(_MORPHOMETRICS_COMPLETE=zsh_source morphometrics)"
# ~/.config/fish/completions/morphometrics.fish
_MORPHOMETRICS_COMPLETE=fish_source morphometrics | source
```
For faster shell startup, write the script to a file once (`_MORPHOMETRICS_COMPLETE=zsh_source morphometrics > ~/.morphometrics-complete.zsh`) and `source` that. (macOS ships an old bash 3.2 — use zsh, the macOS default, or install a newer bash.)

---

## Quick start
Once installed, the fastest way to see the whole pipeline run is on the bundled example (a small cropped tomogram + segmentation, ~44 MB, downloaded from Zenodo):
```bash
morphometrics fetch_example          # downloads + extracts surface_morphometrics_example/
cd surface_morphometrics_example     # has tomograms/, segmentations/, and a ready config.yml

morphometrics make_meshes config.yml                 # 1. segmentations -> surface meshes
morphometrics pycurv config.yml                      # 2. curvature
morphometrics flip_normals config.yml                # 2b. orient normals outward (beta; check in ParaView, docs/normals.md)
morphometrics distances_orientations config.yml      # 3. distances & orientations
morphometrics sample_density config.yml              # 4. sample tomogram density (for thickness)
morphometrics measure_thickness config.yml           # 5. membrane thickness

morphometrics features config.yml                    # 6. what can be compared
morphometrics violin config.yml -n thickness         #    one violin per membrane
```
Each command prints what to run next. The example is a single tomogram, so there is nothing
to test yet; with your own data (several tomograms, ideally several conditions), continue
with [Your first comparison](docs/getting_started.md). See [The pipeline](#the-pipeline) for what every step does and how to configure it for your own data.

---

## Example data
Tutorial **segmentations** live in `example_data/`:
```bash
cd example_data
tar -xzvf examples.tar.gz   # -> TE1.mrc, TF1.mrc
```
`TE1.mrc` and `TF1.mrc` are segmentation label volumes — enough to run the curvature and distance/orientation steps. No raw tomograms are included here (they are large), so thickness and refinement need the full-pipeline example below. You can inspect them with `mrcfile`:
```python
import mrcfile
with mrcfile.open('TE1.mrc', permissive=True) as mrc:
    print(mrc.data.shape)  # (312, 928, 960)
```
To run them, make a config with `morphometrics new_config` in the folder above `example_data/` and set:
```yaml
seg_dir: "./example_data/"
work_dir: "./morphometrics/"
segmentation_values:
  OMM: 1
  IMM: 2
  ER: 3
```
then run `make_meshes`, `pycurv` and `distances_orientations` (skip `sample_density`, `measure_thickness` and `refine_mesh`, which need tomograms).

> Some MRC headers are non-standard (e.g. exported from Amira); open them with `permissive=True` and ignore the "file may be corrupt" warning — the toolkit still runs correctly.

**Full-pipeline example (with a raw tomogram).** To exercise `sample_density`, `measure_thickness`, and `refine_mesh`, use `morphometrics fetch_example` (see [Quick start](#quick-start)). The bundle is a cropped IMM+OMM sub-volume with a preconfigured `config.yml` (IMM=1, OMM=2). The full uncropped tomograms are on [EMPIAR-12534](https://www.ebi.ac.uk/empiar/EMPIAR-12534/); `morphometrics fetch_example --source empiar` prints how to retrieve them (hundreds of MB to GB each).

---

## The pipeline
Each step reads a `config.yml` and writes its outputs into the configured `work_dir`. Steps run in order; each command prints a hint for the next one. On a 4-core laptop the tutorial datasets take a few hours end to end (the pycurv and, if used, refinement steps dominate); cluster parallelization brings this down substantially.

| # | Step | Command |
|---|------|---------|
| 0 | Create a config | `morphometrics new_config` |
| – | *(optional)* [Validate the setup](#checking-your-setup-and-progress) | `morphometrics validate config.yml` |
| 1 | Segmentations → meshes | `morphometrics make_meshes config.yml` |
| 2 | Curvature (pycurv) | `morphometrics pycurv config.yml` |
| 3 | *(optional)* [Mesh refinement](#mesh-refinement-optional) | `morphometrics refine_mesh config.yml` → `accept_refinement` |
| – | *(recommended)* [Orient normals](docs/normals.md) | `morphometrics flip_normals config.yml` |
| 4 | Distances & orientations | `morphometrics distances_orientations config.yml` |
| 5 | [Thickness](#data-organization-for-thickness-and-refinement) (needs tomograms) | `morphometrics sample_density config.yml` → `measure_thickness` |
| 6 | [Compare conditions, classes or regions](docs/getting_started.md) | `morphometrics features config.yml` → `new_study` → `compare_batch` |
| – | *(optional, legacy)* Assemble an Experiment pickle for pandas | `morphometrics stats config.yml <name>` |

Most steps also accept a single input (e.g. `morphometrics pycurv config.yml TE1_OMM.surface.vtp`, `morphometrics distances_orientations config.yml TE1.mrc`) so you can parallelize per tomogram on a cluster.

### Configuration
`morphometrics new_config` writes a fully-commented `config.yml` into the current directory (`-o NAME` for a different name); edit it for your project. For a stripped-down starting point, `morphometrics new_config --simple` writes a minimal config with just the most commonly-adjusted settings — directories, `segmentation_values`, cores, the main meshing options, and the thickness/refinement averaging radii; everything omitted falls back to documented defaults, so a partial config still runs. A few starting tips:
- For higher-quality meshes with near-equilateral triangles, set `isotropic_remesh: true` and `simplify: false` in `surface_generation`. `target_area` of 1.0–3.0 nm² works well (smaller = finer but slower).
- Set the directories and labels: `seg_dir`, `tomo_dir`, `work_dir`, and `segmentation_values` (the label value → name mapping for your segmentation). Relative paths are read from the folder you run `morphometrics` in (in a multi-dataset config, `datasets:` paths are read from the config's own folder).
- The membrane names in `segmentation_values` are used everywhere else in the config and in every file name (`TS_001_OMM.AVV_rh9.csv`). The full template lists `OMM` / `IMM` / `ER` under `distance_and_orientation_measurements.intra` / `inter` and `thickness_measurements.components`: if you rename your membranes, edit those lists too, or delete them to measure every membrane (otherwise those measurements are skipped with "No file found").

#### Inputs: what the segmentations must look like
- **Label volumes.** Each segmentation is an MRC whose voxels hold one integer per membrane (0 = background), matching `segmentation_values`. Probability maps or binary masks with one label for everything must be converted first. `morphometrics validate config.yml` reports which configured labels actually occur in each file.
- **Pixel size in the header.** All distances, areas and curvatures are converted to nm using the voxel size stored in the MRC header (in Å). If it is unset, the header says 1 Å and every number downstream is wrong by your pixel size; the pipeline prints a `[WARNING] Voxel size is 1.0 angstrom` line when it sees that. Check with `python -c "import mrcfile; print(mrcfile.open('TS_001.mrc', permissive=True).voxel_size)"` (or IMOD `header`), and fix it in the tool that wrote the file (or with `alterheader` in IMOD) before meshing.
- **Units.** Output is in nm (areas nm², curvature 1/nm) unless `surface_generation.angstroms: true`, which keeps Å throughout.
- **For thickness and refinement**, the raw tomogram in `tomo_dir` must have the same dimensions, binning and pixel size as its segmentation (see below).

#### Choosing parameters
The defaults work for typical mitochondria and ER at 1–2 nm/px. These are the settings worth understanding before you change them:
- **`surface_generation.target_area`** (default 1.0 nm²) — the average triangle size. Smaller triangles follow the segmentation more finely, but every later step scales with the triangle count: halving the area roughly doubles the time and disk use of pycurv, distances and thickness. 1–3 nm² suits most membranes; go larger for big datasets where fine detail does not matter.
- **`surface_generation.octree_depth`** (default 9) — the resolution of the screened Poisson reconstruction that turns segmented voxels into a surface. Each step up doubles the resolution along each axis. Too low gives an over-smoothed surface that cuts corners on tight cristae; too high reproduces voxel stair-steps from the segmentation. Change it one step at a time and look at the surface (e.g. in ParaView or ChimeraX) before running pycurv.
- **`curvature_measurements.radius_hit`** (default 9 nm) — the radius of the neighborhood pycurv uses to estimate curvature, roughly the size of the smallest feature you want to resolve. Smaller values pick up finer bends but are noisier; larger values give smoother curvature and miss small features. 8–15 nm suits mitochondria. Keep it several times larger than the triangle edge (a 1 nm² triangle is about 1.5 nm across). `radius_hit` is part of every downstream file name (`*.AVV_rh9.*`), so changing it means re-running pycurv and every step after it.
- **`thickness_measurements.average_radius`** (default 12 nm) and **`mesh_refinement.average_radius`** (default 25 nm) — both average density profiles over a neighborhood, but they want opposite values. Real thickness varies over ~25–30 nm, so a large thickness radius mostly erases real variation (on test data, going from 10 to 30 nm removed two thirds or more of the real thickness variance), while a small one adds little noise. Membrane *position* varies over much longer distances, so refinement uses a large radius: its noise falls from ~0.2 nm at 10 nm to ~0.05 nm at 20–25 nm with almost no loss of real signal. Keep thickness small (10–12 nm) to map local thickness, and refinement large (20–25 nm).
- **`cores`** (default 6) — worker processes for the parallel steps. A value above the machine's CPU count makes `pycurv` stop and ask before continuing (`morphometrics pycurv -f` answers yes). Refinement's fitting step does not get faster beyond about 6 workers.

### Running time
Measured on an Apple M1 Max laptop (10 cores, 32 GB RAM, `cores: 6`, default `new_config` settings) for one tomogram of a yeast mitochondrion (682 × 960 × 334 voxels at 1 nm/pixel; IMM about 197,000 triangles and OMM about 122,000 at `target_area: 1.0`):

| Step | Time |
|---|---|
| `make_meshes` | 3.5 min |
| `pycurv` | 19 min (IMM 12, OMM 7) |
| `distances_orientations` | 1.5 min |
| `sample_density` | 0.5 min |
| `measure_thickness` | 3 min |
| `label_components` | 0.5 min |
| **Total without refinement** | **about 30 min** |
| `refine_mesh` (optional, 6 iterations) | 110 min (IMM 76, OMM 33), then rerun the measurement steps on the accepted surfaces |

`pycurv` and refinement dominate. Their cost grows with the number of triangles times the neighbors each one has within `radius_hit`, so `target_area: 1.5` roughly halves the `pycurv` time. Times vary by 10–20% from run to run, and much more if other heavy programs are running or the computer sleeps.

Each step processes tomograms one after another, so a dataset takes roughly this per tomogram; run steps for different tomograms in parallel (most commands accept a single input) to go faster.

### Checking your setup and progress
Two read-only helpers make it easy to sanity-check a run:
- `morphometrics validate config.yml` — *before you start*, confirms the input folders exist, that every segmentation has a matching tomogram (using the shared-name-prefix convention the pipeline relies on, so name mismatches surface early), and which configured `segmentation_values` labels actually appear in each segmentation.
- `morphometrics status config.yml` — *at any time*, prints a per-segmentation summary of what has been computed — mesh, curvature, refinement (and the accepted iteration), and which distance / orientation / thickness measurements exist — derived from the files in `work_dir`. Add `-o status.txt` to also write it to a file. For example:
  ```
  YTC041_1_lam4_2_ts_002_labels   [tomogram ✓]
    IMM   mesh ✓  curv ✓  refine accepted@iter4  self-dist ✓  vert ✓  inter OMM  thickness ✓
    OMM   mesh ✓  curv ✓  refine accepted@iter4  self-dist ✓  vert ✓  inter IMM  thickness ✓
  ```

### Data organization for thickness and refinement
Thickness (step 5) and refinement (step 3) read the **raw tomogram** density, not just the segmentation. Three directories in `config.yml` control this:
- `seg_dir` — the segmentation MRC files (label volumes you generate surfaces from).
- `tomo_dir` — the **raw (greyscale) tomogram** MRC files the segmentations were drawn on.
- `work_dir` — the working/output directory where pycurv writes its graphs (`.gt`) and CSVs.

**Each raw tomogram's name (the part before `.mrc`) must be the start of its segmentation's name.** Segmentation `TE1.mrc` (producing `TE1_OMM.AVV_rh9.gt`) pairs with tomogram `TE1.mrc`; segmentation `TE1_labels.mrc` also pairs with `TE1.mrc`. When several tomogram names fit, the longest wins, so `TS_1.mrc` and `TS_10.mrc` each get their own surfaces; zero-padded names (`TS_001`) avoid any doubt. `morphometrics validate` shows the pairing it found for every segmentation. A typical layout:
```
project/
├── segmentations/   # seg_dir  ->  TE1.mrc, TF1.mrc   (label volumes)
├── tomograms/       # tomo_dir ->  TE1.mrc, TF1.mrc   (raw density, matching basenames)
└── morphometrics/   # work_dir ->  TE1_OMM.AVV_rh9.gt, ... (pycurv output + results)
```
A name mismatch is the most common reason thickness or refinement "finds no files" (the tomogram is skipped with a "No graph files" message).

### Mesh refinement (optional)
After pycurv and *before* the distance/thickness steps, `morphometrics refine_mesh config.yml` nudges surface vertices onto the true membrane bilayer center. It samples the raw tomogram density along surface normals and iteratively recenters vertices on the fitted bilayer (or, for high-defocus data, a single Gaussian), then runs pycurv once on the final surface. It needs raw tomograms organized as in [Data organization](#data-organization-for-thickness-and-refinement), and is tuned via the `mesh_refinement` section of `config.yml`.

Refinement **improves every surface**, so it is worth running — but it is **by far the slowest step** (several rounds of density sampling and fitting per surface, plus a full pycurv run at the end; hours per tomogram). For large datasets, process one surface at a time (`--tomogram`/`--mrc`) in parallel on a cluster, or set aside time for the full run.

Refinement does **not** replace your working surfaces automatically. It writes a numbered surface per iteration (`*_refined_iter*.surface.vtp`) plus convergence plots (`*_refinement_convergence.png`, `*_profile_evolution.png`). Inspect those, then commit the best iteration:
```bash
morphometrics accept_refinement config.yml <step>      # <step> = iteration number
```
This backs the originals up to `*.orig.bak`, promotes the chosen iteration to the canonical surface (`*.surface.vtp` and `*.AVV_rh*.gt/.vtp/.csv`), and removes the other iterations and intermediates while keeping the summaries. Options: `--dry-run` previews all changes; `--component_name OMM` / `--tomogram TF1` restrict to a subset.

> When `use_xcorr` is enabled, intermediate cross-correlation iterations are saved with a fast "lightweight" graph (no curvature) — only the final iteration runs full pycurv. If you accept a lightweight iteration, the promoted surface has **no `*.AVV_rh*.gt` graph** and needs pycurv re-run first; `accept_refinement` warns you and prints the exact command.

---

## Analysis & visualization
After the pipeline, per-triangle quantifications live in the `.gt` graphs, `.vtp` surfaces, and `.csv` tables in `work_dir`.

### Statistics & plotting
Cross-tomogram statistics read the per-surface CSVs directly (lazily, with an optional parquet cache), so no pickle is needed. New to them? Follow **[Your first comparison](docs/getting_started.md)**.

- `morphometrics features config.yml` — what can be compared: classes, group assignments, each class's columns with their meaning, and the area each named region covers.
- `morphometrics new_study config.yml` — append a starter study (groups, comparison, regions, analyses) built from your data.
- `morphometrics compare_batch config.yml` — a list of analyses comparing conditions, membrane classes, or regions of one class (`subsets:`; regions can be named once under `regions:`), at both the per-tomogram and pooled-distribution levels, with a plain-language `report.txt`. Choose exactly what is tested with `reference` / `pairs`, `within: <group>` (e.g. treatment within each morphology) and `tests:`. Works across several separately processed runs via a `datasets:` block.
- `morphometrics violin config.yml -n feature` — one violin per membrane class, one point per tomogram (or organelle); `--test` adds paired tests between classes.
- `morphometrics compare config.yml -n feature -g condition` — compare one feature between the conditions of a group, per class: per-tomogram tests plus a permutation test that treats the tomogram as the unit, with cluster CIs.
- `violin` and `compare` are quick single-feature front ends to the `compare_batch` engine: same numbers, same output folder (`report.txt`, `summary.csv`, `tests.csv`, `units.csv`, figures), written next to the config.
- `morphometrics variogram config.yml -n feature` — spatial QC: correlation length, nugget/sill, and (with `measure_thickness --noise-estimate`) split-half measurement noise.

Quick looks and custom analysis:
- `morphometrics histogram filename.csv -n feature` — area-weighted histogram of one feature.
- `morphometrics hist2d filename.csv -n1 feature1 -n2 feature2` — area-weighted 2D histogram of two features.
- `morphometrics stats config.yml <name>` — assemble an Experiment pickle across all tomograms for analysis in pandas (the `Experiment`/`Tomogram` classes and helpers in `surface_morphometrics.morphometrics_stats`). The tools above do not need it.

See [docs/statistics.md](docs/statistics.md) and [docs/dataset.md](docs/dataset.md).

**Worked examples from papers** are in [`examples/`](examples/). Each paper's statistics are written as a `compare_batch` study config, next to the script that originally produced them:
- [`examples/barad_medina_2023/`](examples/barad_medina_2023/): the 974-line `old_scripts/mitochondria_statistics.py` as a 162-line study config plus a short extras script.
- [`examples/vilas_2026/`](examples/vilas_2026/): four Drp1 scripts (4,807 lines) as one 140-line config, which runs any subset of the five conditions from the command line.

The original paper scripts stay in `old_scripts/` and are run directly with `python` from the repo root.

### Protein patch and connected-component analysis (optional)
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

### Exporting surfaces for Blender / visualization
`morphometrics export_obj` converts a quantified surface `.vtp` into a Wavefront **OBJ + MTL** with one quantification baked into the surface color — ready for Blender, MeshLab, etc.
```bash
morphometrics export_obj config.yml TS1_IMM.AVV_rh9.vtp --list-features          # see colorable arrays
morphometrics export_obj config.yml TS1_IMM.AVV_rh9.vtp --feature curvedness_VV  # one surface
morphometrics export_obj config.yml --feature thickness --cmap magma             # batch over work_dir
```
- Writes `<base>_<feature>.obj`, `.mtl`, and `.png` (the colormap image referenced via `map_Kd`).
- Each triangle is flat-colored by its value via per-face UVs that sample a 1D colormap strip, so per-triangle values are preserved exactly.
- Range defaults to the 2nd–98th percentile (`--vmin/--vmax`), any matplotlib `--cmap`; works on any per-triangle (or per-vertex, averaged) array.
- NaN/unmeasured triangles get a distinct swatch (`--nan-color`, default `lightgrey`; `--nan-color none` maps them to the low end instead).
- Output coordinates are in Angstroms by default, since downstream tools that consume the OBJ (ChimeraX, Blender molecular nodes, etc.) work in Å space. The surface's native units are read from `surface_generation.angstroms` and converted only as needed. Pass `--scale_to_angstroms false` to export in nanometres.
- To overlay the mesh on the tomogram itself, `--scale_to_voxels 5.0` exports in voxel (pixel) space for a 5 Å/px tomogram — an nm-scale surface is doubled, an Å-scale one divided by 5. Mutually exclusive with `--scale_to_angstroms`.
- Vector properties are colorable by component (e.g. `--feature n_v_x`, `--feature OMM_dist`).
- In Blender, import the OBJ (MTL/PNG are picked up automatically) and switch to Material Preview/Rendered shading.

---

## Reference

### Package layout and lower-level modules
The toolkit is the `surface_morphometrics` Python package; the pipeline steps are `morphometrics` subcommands, but the underlying modules can also be imported or run with `python -m surface_morphometrics.<module>`:
- **Mesh generation** (`make_meshes`): `mrc2xyz` (segmentation → point cloud), `xyz2ply` (screened-Poisson reconstruction + masking), `ply2vtp` (ply → vtp for pycurv).
- **Morphology extraction**: `curvature` (pycurv, via `pycurv`), `refine_mesh` / `accept_refinement`, `intradistance_verticality` and `interdistance_orientation` (wrapped by `distances_orientations`), `sample_density` + `measure_thickness`.
- **Quantification**: `morphometrics_stats` (pandas classes/helpers; `stats` assembles the Experiment pickle), plus [Paraview](https://www.paraview.org/) for 3D surface mapping. See the **[Quantifications Documentation](docs/quantifications.md)**.

### File types
- `.xyz` — point clouds (flat text `X Y Z` per line), nm or Å scale.
- `.ply` — surface meshes (binary), nm or Å scale; open in [Meshlab](https://www.meshlab.net/) and many tools.
- `.surface.vtp` — the same meshes in [VTK](https://vtk.org/) format; the input pycurv reads to build graphs. Open in [Paraview](https://www.paraview.org/) / [pyvista](https://docs.pyvista.org/).
- `.AVV_rh*.vtp` — pycurv outputs carrying the quantifications; richest for Paraview/pyvista visualization.
- `.gt` — triangle graphs (`graph-tool`); fast neighbor operations, not for manual inspection.
- `.csv` — per-triangle quantification tables; the files you use for statistics and plots.
- `.log` — logs, mostly from pycurv.
- Quantification outputs (plots/tests) are written as csv, svg, and png.

---

## Troubleshooting
**Files not found**
- **"No file found for … Skipping this label"** (`distances_orientations`) — the membrane name in `intra:` / `inter:` is not in `segmentation_values`, that label is absent from this segmentation, or pycurv has not run on it yet. `morphometrics status config.yml` shows what exists for each segmentation.
- **"No graph files" / a tomogram skipped** (`sample_density`, `refine_mesh`) — no tomogram name in `tomo_dir` is the start of the segmentation's name. See [Data organization](#data-organization-for-thickness-and-refinement); `morphometrics validate config.yml` prints the pairing it found.
- **A single-file argument is "not found"** — the positional file arguments of `make_meshes` and `pycurv` are bare file names, not paths: `make_meshes config.yml TE1.mrc` looks in `seg_dir`, and `pycurv config.yml TE1_OMM.surface.vtp` looks in `work_dir`. Everything else (`--graph`, `manual_flip`, `histogram`, …) takes a normal path, e.g. `morphometrics/TE1_IMM.AVV_rh9.gt`.

**Prompts and stalls**
- **pycurv stops with "Continue anyway?"** — `cores` is larger than the machine's CPU count. Lower it, or pass `-f` to continue.
- **refine_mesh asks "Continue? [y/n]"** — it was started without `--tomogram`/`--mrc` and will refine every tomogram. Answer `y`, or pass `-f` (e.g. in a batch script).
- **pycurv seems to hang** — try `cores: 1` in the config.

**Re-running steps**
- Each step overwrites its own outputs. `distances_orientations` and `measure_thickness` add columns to the existing `*.AVV_rh*.gt/.vtp/.csv` files, so they can be re-run on their own.
- Re-running **pycurv** (or accepting a refinement) rewrites those files from the surface, which drops the distance and thickness columns: re-run every later step afterwards.
- **Changing `radius_hit`** changes every downstream file name (`*.AVV_rh9.*` → `*.AVV_rh12.*`): re-run pycurv and every later step. The old files stay in `work_dir` until you delete them.

**Unexpected values**
- **Every distance or curvature is off by a constant factor** — the segmentation's header has the wrong pixel size (see [Inputs](#inputs-what-the-segmentations-must-look-like)).
- **`thickness` is NaN for many triangles** — a triangle gets a thickness only if its local density profile fits a two-leaflet model with a plausible geometry (see [`thickness`](docs/quantifications.md#thickness)). Expect more NaN at mesh edges, where the lamella cuts the membrane, and where the membrane normal points close to the beam (z) axis, inside the missing wedge. If almost every triangle is NaN, check that the tomogram has the same dimensions and pixel size as the segmentation, and look at the `*_Averages.png` profile plots in `work_dir`.

**Harmless messages**
- `Gaussian or Mean curvature of X has a large computation error` — safe to ignore (pycurv cleans these up); they are suppressed by default.
- MRC files from AMIRA (and some other software, e.g. Dragonfly) lack proper machine stamps; open with `mrcfile.open(filename, permissive=True)`.

---

## Upgrading from older versions
The toolkit is now an installable package driven by the single `morphometrics` command (installed by `conda env create`, or `pip install -e .` inside the env). The old `python <script>.py …` invocations still work for now via deprecation shims that warn and forward to the new command; they will be removed in a future release.

Two config keys were also renamed: `data_dir` → `seg_dir`, and `max_triangles` → `simplify_max_triangles` (used only when `simplify: true`). `make_meshes` warns if it detects the old names.

| Old | New |
|---|---|
| `python segmentation_to_meshes.py config.yml` | `morphometrics make_meshes config.yml` |
| `python run_pycurv.py config.yml f.surface.vtp` | `morphometrics pycurv config.yml f.surface.vtp` |
| `python measure_distances_orientations.py config.yml f.mrc` | `morphometrics distances_orientations config.yml f.mrc` |
| `python sample_density.py config.yml` | `morphometrics sample_density config.yml` |
| `python measure_thickness.py config.yml` | `morphometrics measure_thickness config.yml` |
| `python refine_mesh.py config.yml` | `morphometrics refine_mesh config.yml` |
| `python accept_refinement.py config.yml N` | `morphometrics accept_refinement config.yml N` |
| `python morphometrics_stats.py config.yml name` | `morphometrics stats config.yml name` |
| `python single_file_histogram.py f.csv -n feat` | `morphometrics histogram f.csv -n feat` |
| `python single_file_2d.py f.csv -n1 a -n2 b` | `morphometrics hist2d f.csv -n1 a -n2 b` |
| *(new)* | `morphometrics new_config` — write a starter `config.yml` (`--simple` for a minimal one) |
| *(new)* | `morphometrics validate` — check a config and its seg/tomo folders before running |
| *(new)* | `morphometrics status` — summarize what has been computed for each segmentation |

---

## Dependencies
Numpy, Scipy, Pandas, mrcfile, Click, Matplotlib, starfile, Pymeshlab, and [PyCurv](https://github.com/kalemaria/pycurv) (which pulls in Pyto and graph-tool). The conda environment files install everything; see [Installation](#installation).

### Running the tests
```bash
pip install -e .[test]
pytest -q
```
GitHub CI installs with pip, so it has no pycurv, graph-tool or pymeshlab. Tests that need them are skipped there, and the run ends with a **"pycurv not installed"** warning. A green CI run therefore does not cover the pycurv-touching steps (`pycurv`, `refine_mesh`, `accept_refinement`, `distances_orientations`, `flip_normals`): if you change any of them, run the suite locally in the conda environment, where every test runs.

---

## Citation
Please cite the following if you use this toolkit (or extend it!):

> **Quantifying organellar ultrastructure in cryo-electron tomography using a surface morphometrics pipeline.**
> Benjamin A. Barad<sup>†</sup>, Michaela Medina<sup>†</sup>, Daniel Fuentes, R. Luke Wiseman, Danielle A. Grotjahn.
> *Journal of Cell Biology* 2023, 222(4), e202204093; doi: https://doi.org/10.1083/jcb.202204093

Thickness measurement is described in:
> **Surface Morphometrics reveals local membrane thickness variation in organellar subcompartments.**
> Michaela Medina<sup>†</sup>, Ya-Ting Chang<sup>†</sup>, Hamidreza Rahmani, Mark Frank, Zidan Khan, Daniel Fuentes, Frederick A. Heberle, M. Neal Waxham, Benjamin A. Barad<sup>✉</sup>, Danielle A. Grotjahn<sup>✉</sup>.
> *Journal of Cell Biology* 2025, 225(3), e202505059; doi: https://doi.org/10.1083/jcb.202505059

The toolkit relies heavily on [PyCurv](https://github.com/kalemaria/pycurv) for vector-voted curvature and the triangle-graph framework — please also cite:
> **Reliable estimation of membrane curvature for cryo-electron tomography.**
> Maria Salfer, Javier F. Collado, Wolfgang Baumeister, Rubén Fernández-Busnadiego, Antonio Martínez-Sánchez.
> *PLOS Comp Biol* August 2020; doi: https://doi.org/10.1371/journal.pcbi.1007962
