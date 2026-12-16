"""The unified `subsets:` structure: conditions, classes and filters compared one way."""
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from surface_morphometrics.batch_compare import (compare_batch_cli, resolve_subsets,
                                                 validate_analyses)


# --- resolving the structure ---

def test_shorthands_resolve_to_the_same_structure():
    assert resolve_subsets({"name": "a", "class": "IMM", "feature": "f"}).kind == "conditions"
    plan = resolve_subsets({"name": "a", "compare": "classes", "classes": ["OMM", "IMM"],
                            "feature": "f", "filters": ["x>1"]})
    assert plan.kind == "paired" and plan.lenient
    assert [(s["name"], s["class"], s["filters"]) for s in plan.subsets] == \
        [("OMM", "OMM", ["x>1"]), ("IMM", "IMM", ["x>1"])]


def test_filter_subsets_are_paired_and_inherit_class_and_shared_filters():
    plan = resolve_subsets({"name": "a", "feature": "f", "class": "IMM",
                            "filters": ["area>0"], "condition": "Ctl",
                            "subsets": {"IBM": {"filters": ["IMM:OMM_dist<19"]},
                                        "Crista": {"filters": ["IMM:OMM_dist>40"]}}})
    assert plan.kind == "paired"
    assert plan.subsets[0] == {"name": "IBM", "class": "IMM", "condition": "Ctl",
                               "filters": ["area>0", "IMM:OMM_dist<19"]}


def test_condition_subsets_are_unpaired():
    plan = resolve_subsets({"name": "a", "feature": "f", "class": "IMM",
                            "subsets": {"Before": {"condition": "Ctl"},
                                        "After": {"condition": "Drug"}}})
    assert plan.kind == "unpaired" and plan.names() == ["Before", "After"]


@pytest.mark.parametrize("subsets, msg", [
    ({"A": {"class": "IMM", "condition": "Ctl"}, "B": {"class": "OMM", "condition": "Drug"}},
     "Compare one thing at a time"),
    ({"A": {"class": "IMM"}, "B": {"class": "IMM"}}, "identical"),
    ({"A": {"class": "IMM"}}, "at least two"),
    ({"A": {"class": "IMM", "condition": "Ctl"}, "B": {"class": "IMM"}}, "each must name"),
    ({"A": {"filters": ["x>1"]}, "B": {"filters": ["x<1"]}}, "has no `class`"),
    ({"A": {"class": "IMM", "filter": ["x>1"]}, "B": {"class": "OMM"}},
     "Did you mean `filters`?"),
])
def test_bad_subsets_explain_themselves(subsets, msg):
    with pytest.raises(ValueError, match=msg):
        resolve_subsets({"name": "a", "feature": "f", "subsets": subsets})


def test_validate_checks_reference_and_pairs_against_subset_names():
    base = {"name": "a", "feature": "f", "class": "IMM",
            "subsets": {"IBM": {"filters": ["x<1"]}, "Crista": {"filters": ["x>2"]}}}
    with pytest.raises(ValueError, match="reference 'OMM' is not one of its subsets"):
        validate_analyses([dict(base, reference="OMM")])
    with pytest.raises(ValueError, match="pairs entry"):
        validate_analyses([dict(base, pairs=[["IBM", "X"]])])
    with pytest.raises(ValueError, match="either `subsets:` or `compare: classes`"):
        validate_analyses([dict(base, compare="classes", classes=["A", "B"])])
    validate_analyses([dict(base, reference="IBM")])


# --- end to end ---

def _write(tmp_path, analyses, comparison=None, **extra):
    """IMM curvature is higher near the OMM (IBM) than in cristae, in every tomogram."""
    seg, work = tmp_path / "seg", tmp_path / "work"
    seg.mkdir(); work.mkdir()
    rng = np.random.default_rng(0)
    for cond, shift in (("ctrl", 0.0), ("drug", 0.01)):
        for i in range(6):
            tomo = f"{cond}_{i}"
            (seg / f"{tomo}.mrc").touch()
            base = 0.05 + rng.normal(0, 0.02) + shift
            dist = rng.uniform(0, 80, 2000)
            curv = np.where(dist < 19, base + 0.01, base) + rng.normal(0, 0.004, 2000)
            pd.DataFrame({"curvedness_VV": curv, "OMM_dist": dist, "area": np.ones(2000)}
                         ).to_csv(work / f"{tomo}_IMM.AVV_rh9.csv", index=False)
            pd.DataFrame({"curvedness_VV": base + rng.normal(0, 0.004, 1000),
                          "area": np.ones(1000)}
                         ).to_csv(work / f"{tomo}_OMM.AVV_rh9.csv", index=False)
    config = {"seg_dir": str(seg) + "/", "work_dir": str(work) + "/",
              "segmentation_values": {"OMM": 1, "IMM": 2},
              "groups": {"condition": {"Ctl": ["ctrl_*"], "Drug": ["drug_*"]}},
              "comparison": dict({"group": "condition"}, **(comparison or {})),
              "analyses": analyses, **extra}
    cfgp = tmp_path / "study.yml"
    yaml.safe_dump(config, open(cfgp, "w"), sort_keys=False)
    return str(cfgp)


def _run(cfgp, *args):
    return CliRunner().invoke(compare_batch_cli, [cfgp, "--reps", "5000", "--no-plots",
                                                  *args])


SUBCOMPARTMENTS = {"name": "imm_regions", "feature": "curvedness_VV", "class": "IMM",
                   "condition": "Ctl",
                   "subsets": {"IBM": {"filters": ["IMM:OMM_dist<19"]},
                               "Junction": {"filters": ["IMM:OMM_dist>19",
                                                        "IMM:OMM_dist<40"]},
                               "Crista": {"filters": ["IMM:OMM_dist>40"]}},
                   "reference": "IBM"}


def test_filter_subsets_detect_the_subcompartment_difference(tmp_path):
    r = _run(_write(tmp_path, [SUBCOMPARTMENTS]))
    assert r.exit_code == 0, r.output
    out = tmp_path / "compare_batch"
    t = pd.read_csv(out / "tests.csv")
    summ = t[t["level"] == "per_tomogram_paired_summary"]
    assert list(zip(summ["subset_a"], summ["subset_b"])) == [("IBM", "Junction"),
                                                             ("IBM", "Crista")]
    assert set(summ["class_a"]) == {"IMM"} and set(summ["filter_a"]) == {"IMM:OMM_dist<19"}
    assert (summ["mean_diff"] > 0).all()
    # 6 tomograms: the smallest two-sided Wilcoxon p is 2/64; Holm over 2 doubles it.
    assert list(summ["wilcoxon_p"]) == pytest.approx([2 / 64, 2 / 64])
    assert list(summ["wilcoxon_p_adj"]) == pytest.approx([4 / 64, 4 / 64])
    perm = t[t["level"] == "pooled_distribution_paired_permutation"]
    assert perm["exact"].all() and (perm["n_pairs"] == 6).all()
    assert list(perm["p_permutation"]) == pytest.approx([2 / 64, 2 / 64])  # all agree
    s = pd.read_csv(out / "summary.csv")
    assert list(s["subset"]) == ["IBM", "Junction", "Crista"]
    assert set(s["condition"]) == {"Ctl"}
    report = (out / "report.txt").read_text()
    assert "curvedness_VV on IMM, IBM (OMM_dist<19) vs Junction" in report
    assert "cannot reach p < 0.05 even with a perfectly consistent difference" in report
    assert "IBM vs Crista" in report and "IBM higher" in report


def test_class_subsets_match_the_compare_classes_shorthand(tmp_path):
    explicit = {"name": "x", "feature": "curvedness_VV", "condition": "Ctl",
                "subsets": {"OMM": {"class": "OMM"}, "IMM": {"class": "IMM"}}}
    short = {"name": "y", "feature": "curvedness_VV", "condition": "Ctl",
             "compare": "classes", "classes": ["OMM", "IMM"]}
    r = _run(_write(tmp_path, [explicit, short]))
    assert r.exit_code == 0, r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    cols = ["subset_a", "subset_b", "mean_diff", "wilcoxon_p", "ks", "p_permutation"]
    x = t[t["analysis"] == "x"][[c for c in cols if c in t]].reset_index(drop=True)
    y = t[t["analysis"] == "y"][[c for c in cols if c in t]].reset_index(drop=True)
    pd.testing.assert_frame_equal(x, y)


def test_condition_subsets_run_through_the_condition_engine(tmp_path):
    a = {"name": "cristae", "feature": "curvedness_VV", "class": "IMM",
         "filters": ["IMM:OMM_dist>40"],
         "subsets": {"Before": {"condition": "Ctl"}, "After": {"condition": "Drug"}},
         "reference": "Before"}
    r = _run(_write(tmp_path, [a]))
    assert r.exit_code == 0, r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    perm = t[t["level"] == "pooled_distribution_permutation"].iloc[0]
    assert (perm["condition_a"], perm["condition_b"]) == ("Ctl", "Drug")
    assert perm["n_tomograms_a"] == 6 and perm["filter"] == "IMM:OMM_dist>40"
    report = (tmp_path / "compare_batch" / "report.txt").read_text()
    assert "Before vs After" in report and "After higher" in report


def test_overlapping_and_circular_filters_warn(tmp_path):
    a = {"name": "overlap", "feature": "OMM_dist", "class": "IMM", "condition": "Ctl",
         "subsets": {"Near": {"filters": ["IMM:OMM_dist<40"]},
                     "Mid": {"filters": ["IMM:OMM_dist>19"]}}}
    r = _run(_write(tmp_path, [a]))
    assert r.exit_code == 0, r.output
    assert "share" in r.output and "their filters overlap" in r.output
    assert "differ in it by construction" in r.output


def test_subset_data_problems_name_the_subset(tmp_path):
    a = dict(SUBCOMPARTMENTS, subsets={"IBM": {"filters": ["IMM:OMM_dst<19"]},
                                       "Crista": {"filters": ["IMM:OMM_dist>40"]}},
             reference=None)
    r = _run(_write(tmp_path, [a]))
    assert r.exit_code != 0
    assert "subset `IBM`" in r.output and "Did you mean `OMM_dist`?" in r.output


def test_unknown_subset_condition_is_rejected(tmp_path):
    a = dict(SUBCOMPARTMENTS, condition="Nope")
    r = _run(_write(tmp_path, [a]))
    assert r.exit_code != 0 and "'Nope' is not a bucket" in r.output


def test_subsets_take_stars_and_colors(tmp_path, monkeypatch):
    from surface_morphometrics import morphometrics_stats as ms
    drawn = []
    monkeypatch.setattr(ms, "violin", lambda *a, **k: drawn.append(k))
    monkeypatch.setattr(ms, "histogram", lambda *a, **k: None)
    a = dict(SUBCOMPARTMENTS, stars="mwu", colors={"Crista": "#009E73"})
    cfgp = _write(tmp_path, [a])
    r = CliRunner().invoke(compare_batch_cli, [cfgp, "--reps", "200"])
    assert r.exit_code == 0, r.output
    (k,) = drawn
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    summ = t[t["level"] == "per_tomogram_paired_summary"]
    assert [text for _, _, text in k["annotations"]] == list(summ["wilcoxon_stars"])
    from matplotlib.colors import to_rgba
    assert k["custom_colors"][2] == list(to_rgba("#009E73", alpha=0.9))
