"""Pairing surfaces with tomograms (surface_files) and thickness filename parsing."""
import numpy as np
import pandas as pd

from surface_morphometrics.surface_files import (graphs_for_tomogram, split_surface,
                                                 tomogram_for)


def test_split_surface_and_tomogram_for():
    labels = ["OMM", "IMM", "pOMM"]
    assert split_surface("w/TS_1_OMM.AVV_rh9.gt", labels) == ("TS_1", "OMM")
    assert split_surface("TS_1_pOMM.AVV_rh9.gt", labels) == ("TS_1", "pOMM")
    assert split_surface("TS_1_OMM_refined_iter2.AVV_rh9.gt", labels) is None
    assert tomogram_for("TS_10", ["TS_1", "TS_10"]) == "TS_10"
    assert tomogram_for("TS_1_labels", ["TS_1", "TS_10"]) == "TS_1"
    assert tomogram_for("XX", ["TS_1"]) is None


def test_ts_1_does_not_claim_ts_10(tmp_path):
    for name in ("TS_1_OMM", "TS_1_IMM", "TS_10_OMM", "TS_1_OMM_refined_iter1"):
        (tmp_path / f"{name}.AVV_rh9.gt").touch()
    (tmp_path / "TS_1_OMM.AVV_rh12.gt").touch()
    found = graphs_for_tomogram(str(tmp_path), "TS_1", ["TS_1", "TS_10"],
                                ["OMM", "IMM"], radius_hit=9)
    assert [p.split("/")[-1] for p in found] == ["TS_1_IMM.AVV_rh9.gt",
                                                 "TS_1_OMM.AVV_rh9.gt"]
    only = graphs_for_tomogram(str(tmp_path), "TS_1", ["TS_1", "TS_10"],
                               ["OMM", "IMM"], radius_hit=9, label="OMM")
    assert len(only) == 1
    assert len(graphs_for_tomogram(str(tmp_path), "TS_10", ["TS_1", "TS_10"],
                                   ["OMM", "IMM"], radius_hit=9)) == 1


def test_component_number_handles_short_names():
    from surface_morphometrics.measure_thickness import _component_number
    assert _component_number("TE1_OMM") == "1"           # used to raise IndexError
    assert _component_number("TS_001_OMM") == "1"
    assert _component_number("TS1_OMM2") == "2"


def test_flat_average_gives_no_prior():
    from surface_morphometrics.measure_thickness import _global_bilayer_prior
    x = np.linspace(-10, 10, 81)
    flat = pd.DataFrame(np.zeros((5, 81)))
    assert _global_bilayer_prior(flat, x) == (None, False)   # used to raise TypeError


def _cfg(tmp_path, **extra):
    import yaml
    config = {"seg_dir": str(tmp_path / "seg") + "/", "work_dir": str(tmp_path / "work") + "/",
              "segmentation_values": {"OMM": 1}}
    config.update(extra)
    p = tmp_path / "config.yml"
    p.write_text(yaml.safe_dump(config))
    return str(p)


def test_features_and_new_study_explain_when_nothing_is_found(tmp_path):
    from click.testing import CliRunner
    from surface_morphometrics.features import features_cli, new_study_cli
    cfg = _cfg(tmp_path)
    for cli in (features_cli, new_study_cli):
        r = CliRunner().invoke(cli, [cfg])
        assert r.exit_code == 1 and "seg_dir" in r.output and "does not exist" in r.output
        assert "Traceback" not in r.output
    (tmp_path / "seg").mkdir()
    (tmp_path / "seg" / "T1.mrc").touch()
    (tmp_path / "work").mkdir()
    r = CliRunner().invoke(new_study_cli, [cfg])
    assert "run `morphometrics pycurv` first" in r.output
    pd.DataFrame({"area": [1.0]}).to_csv(tmp_path / "work" / "T1_OMM.AVV_rh12.csv")
    r = CliRunner().invoke(features_cli, [cfg])
    assert "radius_hit 12" in r.output and "is 9" in r.output
