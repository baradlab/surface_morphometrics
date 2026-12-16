"""refine_mesh: an unmatched --tomogram is an error that names the right tomogram."""

import click
import pytest

pytest.importorskip("graph_tool")
pytest.importorskip("pycurv")

from surface_morphometrics.refine_mesh import refine_mesh  # noqa: E402


def _project(tmp_path):
    (tmp_path / "tomos").mkdir()
    (tmp_path / "segs").mkdir()
    (tmp_path / "work").mkdir()
    (tmp_path / "tomos" / "TS_1.mrc").write_bytes(b"")
    config = tmp_path / "config.yml"
    config.write_text(f"tomo_dir: {tmp_path}/tomos/\nseg_dir: {tmp_path}/segs/\n"
                      f"work_dir: {tmp_path}/work/\nsegmentation_values:\n  OMM: 1\n")
    return config


def test_segmentation_name_suggests_the_tomogram(tmp_path):
    with pytest.raises(click.ClickException, match="did you mean 'TS_1'"):
        refine_mesh(str(_project(tmp_path)), tomogram="TS_1_labels")


def test_unknown_name_lists_the_tomograms(tmp_path):
    with pytest.raises(click.ClickException, match="Tomograms there: TS_1"):
        refine_mesh(str(_project(tmp_path)), tomogram="other")
