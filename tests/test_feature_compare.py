"""Tests for `morphometrics compare` -- the treatment comparison command (phase 5)."""
import glob

import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from surface_morphometrics.feature_compare import compare_cli


def _write_grouped_run(tmp_path, sep=True):
    """A run with Tg (TF*) and Vehicle (TE*) tomograms; sep -> the conditions differ."""
    seg, work = tmp_path / "seg", tmp_path / "work"
    seg.mkdir(); work.mkdir()
    rng = np.random.default_rng(0)
    spec = [("TF1", 0.06), ("TF2", 0.062), ("TF3", 0.058),
            ("TE1", 0.04), ("TE2", 0.042), ("TE3", 0.039)]
    for tomo, mu in spec:
        if not sep:
            mu = 0.05
        (seg / f"{tomo}.mrc").touch()
        for label in ("OMM", "IMM"):
            pd.DataFrame({"curvedness_VV": np.abs(rng.normal(mu, 0.01, 400)),
                          "OMM_dist": rng.uniform(0, 40, 400),
                          "component_number": rng.integers(1, 3, 400),
                          "area": np.ones(400)}
                         ).to_csv(work / f"{tomo}_{label}.AVV_rh9.csv", index=False)
    config = {"seg_dir": str(seg) + "/", "work_dir": str(work) + "/",
              "segmentation_values": {"OMM": 1, "IMM": 2},
              "curvature_measurements": {"radius_hit": 9},
              "groups": {"condition": {"Tg": ["TF*"], "Vehicle": ["TE*"]}}}
    cfgp = tmp_path / "config.yml"
    yaml.safe_dump(config, open(cfgp, "w"))
    return str(cfgp), str(work) + "/"


def _run(args):
    return CliRunner().invoke(compare_cli, args)


def _tables(tmp_path, feature="curvedness_VV", group="condition"):
    """(pooled-permutation rows, per-tomogram summary rows) of a compare run."""
    t = pd.read_csv(tmp_path / f"compare_{feature}_{group}" / "tests.csv")
    return (t[t["level"] == "pooled_distribution_permutation"],
            t[t["level"].str.endswith("_summary")])


def test_compare_detects_difference(tmp_path):
    cfgp, _work = _write_grouped_run(tmp_path, sep=True)
    r = _run([cfgp, "-n", "curvedness_VV", "-g", "condition", "--reps", "2000",
              "--no-plots"])
    assert r.exit_code == 0, r.output
    pooled, summary = _tables(tmp_path)
    assert set(pooled["class"]) == {"OMM", "IMM"}
    row = pooled[pooled["class"] == "IMM"].iloc[0]
    assert row["condition_a"] == "Tg" and row["condition_b"] == "Vehicle"
    assert row["ks"] > 0.5                             # clearly separated distributions
    assert row["n_tomograms_a"] == 3 and row["n_tomograms_b"] == 3
    assert row["mean_a"] > row["mean_b"]               # means in the right order
    assert row["p_permutation"] == pytest.approx(row["p_floor"], abs=0.02)  # at the floor
    # The full test set runs, and correction spans every class (one pair per class).
    assert {"mwu_p", "ttest_p", "ks_p"} <= set(summary.columns)
    assert set(pooled["n_comparisons"]) == {2}
    out = tmp_path / "compare_curvedness_VV_condition"
    for name in ("report.txt", "summary.csv", "units.csv"):
        assert (out / name).exists()


def test_compare_matches_compare_batch(tmp_path):
    """compare is a one-off compare_batch study: same numbers for the same analysis."""
    from surface_morphometrics.batch_compare import compare_batch_cli
    cfgp, _work = _write_grouped_run(tmp_path, sep=True)
    r = _run([cfgp, "-n", "curvedness_VV", "--class", "IMM", "--reps", "300",
              "--no-plots"])
    assert r.exit_code == 0, r.output
    config = yaml.safe_load(open(cfgp))
    # compare corrects across the whole run (every class and pair).
    config["comparison"] = {"group": "condition", "reps": 300, "correction_family": "batch"}
    config["analyses"] = [{"name": "IMM", "class": "IMM", "feature": "curvedness_VV"}]
    yaml.safe_dump(config, open(cfgp, "w"))
    r = CliRunner().invoke(compare_batch_cli, [cfgp, "--no-plots"])
    assert r.exit_code == 0, r.output
    a = pd.read_csv(tmp_path / "compare_curvedness_VV_condition" / "tests.csv")
    b = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    pd.testing.assert_frame_equal(a, b)


def test_compare_split_components_permutes_at_tomogram_level(tmp_path):
    cfgp, _work = _write_grouped_run(tmp_path, sep=True)
    r = _run([cfgp, "-n", "curvedness_VV", "-g", "condition", "--split-components",
              "--reps", "1000", "--no-plots"])
    assert r.exit_code == 0, r.output
    pooled, _summary = _tables(tmp_path)
    row = pooled[pooled["class"] == "IMM"].iloc[0]
    # organelles are the units, but blocks (the p-value floor) are still the 3+3 tomograms
    assert row["n_units_a"] > row["n_tomograms_a"]
    assert row["n_tomograms_a"] == 3 and row["n_tomograms_b"] == 3


def test_compare_with_filter(tmp_path):
    cfgp, _work = _write_grouped_run(tmp_path, sep=True)
    r = _run([cfgp, "-n", "curvedness_VV", "-g", "condition",
              "--filter", "OMM_dist>=20", "--reps", "500", "--no-plots"])
    assert r.exit_code == 0, r.output
    assert "OMM_dist>=20" in r.output


def test_compare_wasserstein_and_old_spelling(tmp_path):
    cfgp, _work = _write_grouped_run(tmp_path, sep=True)
    r = _run([cfgp, "-n", "curvedness_VV", "--distribution-statistic", "wasserstein",
              "--reps", "200", "--no-plots"])
    assert r.exit_code == 0, r.output
    pooled, _summary = _tables(tmp_path)
    assert "wasserstein" in pooled.columns and "ks" not in pooled.columns
    first = pooled["wasserstein"].tolist()
    r = _run([cfgp, "-n", "curvedness_VV", "-s", "wasserstein", "--reps", "200",
              "--no-plots"])
    assert r.exit_code == 0, r.output
    assert "deprecated" in r.output
    pooled, _summary = _tables(tmp_path)
    assert pooled["wasserstein"].tolist() == first


def test_compare_missing_group_errors(tmp_path):
    cfgp, _work = _write_grouped_run(tmp_path)
    r = _run([cfgp, "-n", "curvedness_VV", "-g", "morphology"])
    assert r.exit_code != 0
    assert "no group `morphology`" in r.output


def test_compare_runs_every_pair_or_a_reference(tmp_path):
    cfgp, _work = _write_grouped_run(tmp_path)
    config = yaml.safe_load(open(cfgp))
    config["groups"]["condition"] = {"Tg": ["TF1", "TF2", "TF3"], "Vehicle": ["TE1", "TE2"],
                                     "Other": ["TE3"]}
    yaml.safe_dump(config, open(cfgp, "w"))
    r = _run([cfgp, "-n", "curvedness_VV", "--class", "IMM", "--reps", "100",
              "--no-plots", "--tests", "permutation"])
    assert r.exit_code == 0, r.output
    pooled, summary = _tables(tmp_path)
    assert len(pooled) == 3                             # every pair
    assert "mwu_p" not in summary.columns               # only the permutation test ran
    r = _run([cfgp, "-n", "curvedness_VV", "--class", "IMM", "--reps", "100",
              "--no-plots", "--reference", "Tg", "--conditions", "Tg,Vehicle,Other"])
    assert r.exit_code == 0, r.output
    pooled, _summary = _tables(tmp_path)
    assert sorted(zip(pooled["condition_a"], pooled["condition_b"])) == [
        ("Tg", "Other"), ("Tg", "Vehicle")]


def test_compare_missing_feature_errors(tmp_path):
    cfgp, _work = _write_grouped_run(tmp_path)
    r = _run([cfgp, "-n", "no_such_feature", "-g", "condition"])
    assert r.exit_code != 0
    assert "no class has a `no_such_feature` column" in r.output
    assert "IMM: OMM_dist, area" in r.output            # lists what each class has
    r = _run([cfgp, "-n", "curvedness", "-g", "condition"])
    assert "Did you mean `curvedness_VV`?" in r.output
