# Installation

## Option 1: Conda (recommended)
The fastest, easiest starting point for most Linux boxes, and now for Mac as well.

1. Clone the repository: `git clone https://github.com/baradlab/surface_morphometrics.git`
2. Create the environment (this also installs the toolkit and the `morphometrics` command via `pip install -e .`): `conda env create -f environment.yml`
3. Activate it: `conda activate morphometrics`
4. Check the install: `morphometrics --help` should list the pipeline subcommands.
5. *(Optional)* To set up the napari GUI, from the surface_morphometrics folder run `pip install -e ".[gui]"` (the quotes are needed in zsh, the macOS default shell).

> Older Ubuntu installs (and some other Linux distributions) have known issues with graph-tool. If the main environment file fails, try `conda env create -f environment-ubuntu.yml` instead (tested on Ubuntu 22.04 LTS).

> If you pull updates into an existing clone and the `morphometrics` command seems out of date, re-run `pip install -e .` from the repo root inside the activated environment.

## Option 2: Docker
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

## Shell completion (optional)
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

## Dependencies
Numpy, Scipy, Pandas, mrcfile, Click, Matplotlib, starfile, Pymeshlab, and [PyCurv](https://github.com/kalemaria/pycurv) (which pulls in Pyto and graph-tool). The conda environment files install everything.

## Running the tests
```bash
pip install -e .[test]
pytest -q
```
GitHub CI installs with pip, so it has no pycurv, graph-tool or pymeshlab. Tests that need them are skipped there, and the run ends with a **"pycurv not installed"** warning. A green CI run therefore does not cover the pycurv-touching steps (`pycurv`, `refine_mesh`, `accept_refinement`, `distances_orientations`, `flip_normals`): if you change any of them, run the suite locally in the conda environment, where every test runs.

---
