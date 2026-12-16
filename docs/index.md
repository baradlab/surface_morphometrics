# Surface Morphometrics

![Workflow figure](https://raw.githubusercontent.com/baradlab/surface_morphometrics/main/Workflow_title.png)

**Quantification of membrane surfaces segmented from cryo-ET or other volumetric imaging.**

Surface Morphometrics turns voxel segmentations of membranes into open surface meshes
(Screened Poisson), measures curvature and membrane–membrane distances with pycurv's
vector voting, measures bilayer thickness from the tomogram, and compares conditions
with statistics that treat the tomogram, not the triangle, as the unit of replication.
Everything is driven by one `morphometrics` command and a `config.yml`.

## Start here

| | |
|---|---|
| **New to the toolkit?** | [Install it](installation.md), run the bundled example (below), then follow [Your first comparison](getting_started.md). |
| **Running your own data?** | [Running the pipeline](pipeline.md): every step, configuration, parameter choices and running times. Stuck? [Troubleshooting](troubleshooting.md). |
| **What does a column mean?** | [Measurements](quantifications.md): every per-triangle quantity and how to read it. |
| **Comparing curvature signs?** | [Normal orientation](normals.md): orient normals so signs are comparable between tomograms. |
| **Choosing or justifying a test?** | [Statistics](statistics.md): unit of replication, permutation tests, corrections. |
| **Several runs, filters, regions?** | [Datasets & study configs](dataset.md): the full `compare_batch` config reference. |
| **Want a real study to copy?** | [Worked examples](https://github.com/baradlab/surface_morphometrics/tree/main/examples) from two papers, next to the scripts they replace. |
| **Learning in a workshop?** | [Surface Morphometrics in 2 Hours](https://baradlab.com/morphometrics_2hr/) and the [CryoET Segmentation & Modeling tutorial](https://baradlab.com/michigan_tutorial/). |

## Install

```bash
git clone https://github.com/baradlab/surface_morphometrics.git
cd surface_morphometrics
conda env create -f environment.yml      # also installs the `morphometrics` command
conda activate morphometrics
morphometrics --help
```

Docker, older Ubuntu, the napari GUI and shell completion are covered in
[Installation](installation.md).

## Quick start

```bash
morphometrics fetch_example          # a small example tomogram + segmentation (~44 MB)
cd surface_morphometrics_example

morphometrics make_meshes config.yml             # 1. segmentations -> surface meshes
morphometrics pycurv config.yml                  # 2. curvature
morphometrics flip_normals config.yml            # 2b. orient normals outward (beta)
morphometrics distances_orientations config.yml  # 3. distances & orientations
morphometrics sample_density config.yml          # 4. sample tomogram density
morphometrics measure_thickness config.yml       # 5. membrane thickness
morphometrics features config.yml                # 6. what can be compared
```

Each command prints what to run next. The
[Running the pipeline](pipeline.md) describes every step, its configuration, running
times and refinement.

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
