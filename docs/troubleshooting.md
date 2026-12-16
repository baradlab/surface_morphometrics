# Troubleshooting

**Files not found**

- **"No file found for … Skipping this label"** (`distances_orientations`) — the membrane name in `intra:` / `inter:` is not in `segmentation_values`, that label is absent from this segmentation, or pycurv has not run on it yet. `morphometrics status config.yml` shows what exists for each segmentation.
- **"No graph files" / a tomogram skipped** (`sample_density`, `refine_mesh`) — no tomogram name in `tomo_dir` is the start of the segmentation's name. See [Data organization](pipeline.md#data-organization-for-thickness-and-refinement); `morphometrics validate config.yml` prints the pairing it found.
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

- **Every distance or curvature is off by a constant factor** — the segmentation's header has the wrong pixel size (see [Inputs](pipeline.md#inputs-what-the-segmentations-must-look-like)).
- **`thickness` is NaN for many triangles** — a triangle gets a thickness only if its local density profile fits a two-leaflet model with a plausible geometry (see [`thickness`](quantifications.md#thickness)). Expect more NaN at mesh edges, where the lamella cuts the membrane, and where the membrane normal points close to the beam (z) axis, inside the missing wedge. If almost every triangle is NaN, check that the tomogram has the same dimensions and pixel size as the segmentation, and look at the `*_Averages.png` profile plots in `work_dir`.

**Harmless messages**

- `Gaussian or Mean curvature of X has a large computation error` — safe to ignore (pycurv cleans these up); they are suppressed by default.
- MRC files from AMIRA (and some other software, e.g. Dragonfly) lack proper machine stamps; open with `mrcfile.open(filename, permissive=True)`.
