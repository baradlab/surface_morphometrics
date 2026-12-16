# Surface Morphometrics Pipeline
![Workflow Figure](https://raw.githubusercontent.com/baradlab/surface_morphometrics/master/Workflow_title.png)
### Quantification of Membrane Surfaces Segmented from Cryo-ET or other volumetric imaging.
Author: __Benjamin Barad__/*<benjamin.barad@gmail.com>*, developed in close collaboration with Michaela Medina.

A pipeline of tools to generate robust open-mesh surfaces from voxel segmentations of biological membranes
using the Screened Poisson algorithm, calculate morphological features including curvature and membrane–membrane
distance using pycurv's vector-voting framework, and convert these morphological quantities into morphometric insights.

Everything is driven by a single `morphometrics` command plus a `config.yml` file.

📚 **Documentation: [baradlab.com/surface_morphometrics](https://baradlab.com/surface_morphometrics/)**, searchable, with links to our hands-on courses. The same pages are in [`docs/`](docs/):

| Guide | What it covers |
|---|---|
| [Installation](docs/installation.md) | Conda and Docker installs, shell completion, upgrading from older versions, running the tests |
| [Running the pipeline](docs/pipeline.md) | Every step, example data, configuration and parameter choices, running times, refinement, file types |
| [Normal orientation](docs/normals.md) | Making curvature signs comparable between tomograms (`flip_normals`, `manual_flip`) |
| [Measurements](docs/quantifications.md) | Every per-triangle quantity and how to interpret it |
| [Your first comparison](docs/getting_started.md) | From quantified surfaces to a written result: `features`, `new_study`, `compare_batch`, `report.txt` |
| [Statistics](docs/statistics.md) | How the comparison tools work and why: unit of replication, permutation tests, effective N |
| [Datasets & study configs](docs/dataset.md) | Filtering, grouping, regions, multiple runs, and the full `compare_batch` reference |
| [Patches & components](docs/patches.md) | Protein-centered patches, connected components, per-region statistics |
| [Exporting surfaces](docs/export.md) | Colored OBJ/MTL export for Blender and other viewers |
| [Troubleshooting](docs/troubleshooting.md) | Missing files, stalls, re-running steps, unexpected values |
| [Worked examples](examples/) | Statistics from two papers as `compare_batch` configs, next to the scripts they replace |

---

## Installation
On Linux or macOS, with conda:
```bash
git clone https://github.com/baradlab/surface_morphometrics.git
cd surface_morphometrics
conda env create -f environment.yml    # also installs the `morphometrics` command
conda activate morphometrics
morphometrics --help
```
For Docker (e.g. on Windows), older Ubuntu, the optional napari GUI, shell completion, and upgrading from the old `python <script>.py` commands, see [Installation](docs/installation.md).

---

## Quick start
Once installed, the fastest way to see the whole pipeline run is on the bundled example (a small cropped tomogram + segmentation, ~44 MB, downloaded from Zenodo):
```bash
morphometrics fetch_example          # downloads + extracts surface_morphometrics_example/
cd surface_morphometrics_example     # has tomograms/, segmentations/, and a ready config.yml

morphometrics make_meshes config.yml                 # 1. segmentations -> surface meshes
morphometrics pycurv config.yml                      # 2. curvature
morphometrics flip_normals config.yml                # 2b. orient normals outward (beta; see docs/normals.md)
morphometrics distances_orientations config.yml      # 3. distances & orientations
morphometrics sample_density config.yml              # 4. sample tomogram density (for thickness)
morphometrics measure_thickness config.yml           # 5. membrane thickness

morphometrics features config.yml                    # 6. what can be compared
morphometrics violin config.yml -n thickness         #    one violin per membrane
```
Each command prints what to run next. The example is a single tomogram, so there is nothing
to test yet; with your own data (several tomograms, ideally several conditions), continue
with [Your first comparison](docs/getting_started.md). [Running the pipeline](docs/pipeline.md)
explains what every step does and how to configure it for your own data.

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
