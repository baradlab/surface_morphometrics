# Running the pipeline

Each step reads a `config.yml` and writes its outputs into the configured `work_dir`. Steps run in order; each command prints a hint for the next one. On a 4-core laptop the tutorial datasets take a few hours end to end (the pycurv and, if used, refinement steps dominate); cluster parallelization brings this down substantially.

| # | Step | Command |
|---|------|---------|
| 0 | Create a config | `morphometrics new_config` |
| – | *(optional)* [Validate the setup](#checking-your-setup-and-progress) | `morphometrics validate config.yml` |
| 1 | Segmentations → meshes | `morphometrics make_meshes config.yml` |
| 2 | Curvature (pycurv) | `morphometrics pycurv config.yml` |
| 3 | *(optional)* [Mesh refinement](#mesh-refinement-optional) | `morphometrics refine_mesh config.yml` → `accept_refinement` |
| – | *(recommended)* [Orient normals](normals.md) | `morphometrics flip_normals config.yml` |
| 4 | Distances & orientations | `morphometrics distances_orientations config.yml` |
| 5 | [Thickness](#data-organization-for-thickness-and-refinement) (needs tomograms) | `morphometrics sample_density config.yml` → `measure_thickness` |
| 6 | [Compare conditions, classes or regions](getting_started.md) | `morphometrics features config.yml` → `new_study` → `compare_batch` |
| – | *(optional, legacy)* Assemble an Experiment pickle for pandas | `morphometrics stats config.yml <name>` |

Most steps also accept a single input (e.g. `morphometrics pycurv config.yml TE1_OMM.surface.vtp`, `morphometrics distances_orientations config.yml TE1.mrc`) so you can parallelize per tomogram on a cluster.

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

**Full-pipeline example (with a raw tomogram).** To exercise `sample_density`, `measure_thickness`, and `refine_mesh`, use `morphometrics fetch_example` (see [Quick start](index.md#quick-start)). The bundle is a cropped IMM+OMM sub-volume with a preconfigured `config.yml` (IMM=1, OMM=2). The full uncropped tomograms are on [EMPIAR-12534](https://www.ebi.ac.uk/empiar/EMPIAR-12534/); `morphometrics fetch_example --source empiar` prints how to retrieve them (hundreds of MB to GB each).

## Configuration
`morphometrics new_config` writes a fully-commented `config.yml` into the current directory (`-o NAME` for a different name); edit it for your project. For a stripped-down starting point, `morphometrics new_config --simple` writes a minimal config with just the most commonly-adjusted settings — directories, `segmentation_values`, cores, the main meshing options, and the thickness/refinement averaging radii; everything omitted falls back to documented defaults, so a partial config still runs. A few starting tips:

- For higher-quality meshes with near-equilateral triangles, set `isotropic_remesh: true` and `simplify: false` in `surface_generation`. `target_area` of 1.0–3.0 nm² works well (smaller = finer but slower).
- Set the directories and labels: `seg_dir`, `tomo_dir`, `work_dir`, and `segmentation_values` (the label value → name mapping for your segmentation). Relative paths are read from the folder you run `morphometrics` in (in a multi-dataset config, `datasets:` paths are read from the config's own folder).
- The membrane names in `segmentation_values` are used everywhere else in the config and in every file name (`TS_001_OMM.AVV_rh9.csv`). The full template lists `OMM` / `IMM` / `ER` under `distance_and_orientation_measurements.intra` / `inter` and `thickness_measurements.components`: if you rename your membranes, edit those lists too, or delete them to measure every membrane (otherwise those measurements are skipped with "No file found").

### Inputs: what the segmentations must look like
- **Label volumes.** Each segmentation is an MRC whose voxels hold one integer per membrane (0 = background), matching `segmentation_values`. Probability maps or binary masks with one label for everything must be converted first. `morphometrics validate config.yml` reports which configured labels actually occur in each file.
- **Pixel size in the header.** All distances, areas and curvatures are converted to nm using the voxel size stored in the MRC header (in Å). If it is unset, the header says 1 Å and every number downstream is wrong by your pixel size; the pipeline prints a `[WARNING] Voxel size is 1.0 angstrom` line when it sees that. Check with `python -c "import mrcfile; print(mrcfile.open('TS_001.mrc', permissive=True).voxel_size)"` (or IMOD `header`), and fix it in the tool that wrote the file (or with `alterheader` in IMOD) before meshing.
- **Units.** Output is in nm (areas nm², curvature 1/nm) unless `surface_generation.angstroms: true`, which keeps Å throughout.
- **For thickness and refinement**, the raw tomogram in `tomo_dir` must have the same dimensions, binning and pixel size as its segmentation (see below).

### Choosing parameters
The defaults work for typical mitochondria and ER at 1–2 nm/px. These are the settings worth understanding before you change them:

- **`surface_generation.target_area`** (default 1.0 nm²) — the average triangle size. Smaller triangles follow the segmentation more finely, but every later step scales with the triangle count: halving the area roughly doubles the time and disk use of pycurv, distances and thickness. 1–3 nm² suits most membranes; go larger for big datasets where fine detail does not matter.
- **`surface_generation.octree_depth`** (default 9) — the resolution of the screened Poisson reconstruction that turns segmented voxels into a surface. Each step up doubles the resolution along each axis. Too low gives an over-smoothed surface that cuts corners on tight cristae; too high reproduces voxel stair-steps from the segmentation. Change it one step at a time and look at the surface (e.g. in ParaView or ChimeraX) before running pycurv.
- **`curvature_measurements.radius_hit`** (default 9 nm) — the radius of the neighborhood pycurv uses to estimate curvature, roughly the size of the smallest feature you want to resolve. Smaller values pick up finer bends but are noisier; larger values give smoother curvature and miss small features. 8–15 nm suits mitochondria. Keep it several times larger than the triangle edge (a 1 nm² triangle is about 1.5 nm across). `radius_hit` is part of every downstream file name (`*.AVV_rh9.*`), so changing it means re-running pycurv and every step after it.
- **`thickness_measurements.average_radius`** (default 12 nm) and **`mesh_refinement.average_radius`** (default 25 nm) — both average density profiles over a neighborhood, but they want opposite values. Real thickness varies over ~25–30 nm, so a large thickness radius mostly erases real variation (on test data, going from 10 to 30 nm removed two thirds or more of the real thickness variance), while a small one adds little noise. Membrane *position* varies over much longer distances, so refinement uses a large radius: its noise falls from ~0.2 nm at 10 nm to ~0.05 nm at 20–25 nm with almost no loss of real signal. Keep thickness small (10–12 nm) to map local thickness, and refinement large (20–25 nm).
- **`cores`** (default 6) — worker processes for the parallel steps. A value above the machine's CPU count makes `pycurv` stop and ask before continuing (`morphometrics pycurv -f` answers yes). Refinement's fitting step does not get faster beyond about 6 workers.

## Running time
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

## Checking your setup and progress
Two read-only helpers make it easy to sanity-check a run:

- `morphometrics validate config.yml` — *before you start*, confirms the input folders exist, that every segmentation has a matching tomogram (using the shared-name-prefix convention the pipeline relies on, so name mismatches surface early), and which configured `segmentation_values` labels actually appear in each segmentation.
- `morphometrics status config.yml` — *at any time*, prints a per-segmentation summary of what has been computed — mesh, curvature, refinement (and the accepted iteration), and which distance / orientation / thickness measurements exist — derived from the files in `work_dir`. Add `-o status.txt` to also write it to a file. For example:
  ```
  YTC041_1_lam4_2_ts_002_labels   [tomogram ✓]
    IMM   mesh ✓  curv ✓  refine accepted@iter4  self-dist ✓  vert ✓  inter OMM  thickness ✓
    OMM   mesh ✓  curv ✓  refine accepted@iter4  self-dist ✓  vert ✓  inter IMM  thickness ✓
  ```

## Data organization for thickness and refinement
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

## Mesh refinement (optional)
After pycurv and *before* the distance/thickness steps, `morphometrics refine_mesh config.yml` nudges surface vertices onto the true membrane bilayer center. It samples the raw tomogram density along surface normals and iteratively recenters vertices on the fitted bilayer (or, for high-defocus data, a single Gaussian), then runs pycurv once on the final surface. It needs raw tomograms organized as in [Data organization](#data-organization-for-thickness-and-refinement), and is tuned via the `mesh_refinement` section of `config.yml`.

Refinement **improves every surface**, so it is worth running — but it is **by far the slowest step** (several rounds of density sampling and fitting per surface, plus a full pycurv run at the end; hours per tomogram). For large datasets, process one surface at a time (`--tomogram`/`--mrc`) in parallel on a cluster, or set aside time for the full run.

Refinement does **not** replace your working surfaces automatically. It writes a numbered surface per iteration (`*_refined_iter*.surface.vtp`) plus convergence plots (`*_refinement_convergence.png`, `*_profile_evolution.png`). Inspect those, then commit the best iteration:
```bash
morphometrics accept_refinement config.yml <step>      # <step> = iteration number
```
This backs the originals up to `*.orig.bak`, promotes the chosen iteration to the canonical surface (`*.surface.vtp` and `*.AVV_rh*.gt/.vtp/.csv`), and removes the other iterations and intermediates while keeping the summaries. Options: `--dry-run` previews all changes; `--component_name OMM` / `--tomogram TF1` restrict to a subset.

> When `use_xcorr` is enabled, intermediate cross-correlation iterations are saved with a fast "lightweight" graph (no curvature) — only the final iteration runs full pycurv. If you accept a lightweight iteration, the promoted surface has **no `*.AVV_rh*.gt` graph** and needs pycurv re-run first; `accept_refinement` warns you and prints the exact command.

## After the pipeline: analysis
Per-triangle quantifications live in the `.gt` graphs, `.vtp` surfaces, and `.csv` tables in `work_dir`.

Cross-tomogram statistics read the per-surface CSVs directly (lazily, with an optional parquet cache), so no pickle is needed. New to them? Follow **[Your first comparison](getting_started.md)**.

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

See [Statistics](statistics.md) and [Datasets & study configs](dataset.md).

**Worked examples from papers** are in [`examples/`](https://github.com/baradlab/surface_morphometrics/tree/main/examples). Each paper's statistics are written as a `compare_batch` study config, next to the script that originally produced them:

- [`examples/barad_medina_2023/`](https://github.com/baradlab/surface_morphometrics/tree/main/examples/barad_medina_2023): the 974-line `old_scripts/mitochondria_statistics.py` as a 162-line study config plus a short extras script.
- [`examples/vilas_2026/`](https://github.com/baradlab/surface_morphometrics/tree/main/examples/vilas_2026): four Drp1 scripts (4,807 lines) as one 140-line config, which runs any subset of the five conditions from the command line.

The original paper scripts stay in `old_scripts/` and are run directly with `python` from the repo root.

For per-region statistics (protein patches, connected components) see
[Patches & components](patches.md); to color surfaces for Blender, see
[Exporting surfaces](export.md).

## Reference
### Package layout and lower-level modules
The toolkit is the `surface_morphometrics` Python package; the pipeline steps are `morphometrics` subcommands, but the underlying modules can also be imported or run with `python -m surface_morphometrics.<module>`:

- **Mesh generation** (`make_meshes`): `mrc2xyz` (segmentation → point cloud), `xyz2ply` (screened-Poisson reconstruction + masking), `ply2vtp` (ply → vtp for pycurv).
- **Morphology extraction**: `curvature` (pycurv, via `pycurv`), `refine_mesh` / `accept_refinement`, `intradistance_verticality` and `interdistance_orientation` (wrapped by `distances_orientations`), `sample_density` + `measure_thickness`.
- **Quantification**: `morphometrics_stats` (pandas classes/helpers; `stats` assembles the Experiment pickle), plus [Paraview](https://www.paraview.org/) for 3D surface mapping. See the **[Quantifications Documentation](quantifications.md)**.

### File types
- `.xyz` — point clouds (flat text `X Y Z` per line), nm or Å scale.
- `.ply` — surface meshes (binary), nm or Å scale; open in [Meshlab](https://www.meshlab.net/) and many tools.
- `.surface.vtp` — the same meshes in [VTK](https://vtk.org/) format; the input pycurv reads to build graphs. Open in [Paraview](https://www.paraview.org/) / [pyvista](https://docs.pyvista.org/).
- `.AVV_rh*.vtp` — pycurv outputs carrying the quantifications; richest for Paraview/pyvista visualization.
- `.gt` — triangle graphs (`graph-tool`); fast neighbor operations, not for manual inspection.
- `.csv` — per-triangle quantification tables; the files you use for statistics and plots.
- `.log` — logs, mostly from pycurv.
- Quantification outputs (plots/tests) are written as csv, svg, and png.
