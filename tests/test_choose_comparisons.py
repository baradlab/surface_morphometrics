"""Choosing exactly which comparisons and which statistical tests compare_batch runs."""
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from surface_morphometrics.batch_compare import compare_batch_cli


def _write(tmp_path, analyses, comparison=None, groups=None, tomos=None, **extra):
    """Three conditions (ctl, a, b) x 4 tomograms; condition shifts IMM curvature."""
    seg, work = tmp_path / "seg", tmp_path / "work"
    seg.mkdir(); work.mkdir()
    rng = np.random.default_rng(1)
    shifts = {"ctl": 0.0, "a": 0.01, "b": 0.02}
    for tomo in tomos or [f"{c}_{m}{i}" for c in shifts for m in "EF" for i in range(2)]:
        (seg / f"{tomo}.mrc").touch()
        base = 0.05 + shifts[tomo.split("_")[0]] + rng.normal(0, 0.002)
        pd.DataFrame({"curvedness_VV": base + rng.normal(0, 0.004, 500),
                      "area": np.ones(500)}).to_csv(work / f"{tomo}_IMM.AVV_rh9.csv",
                                                    index=False)
    config = {"seg_dir": str(seg) + "/", "work_dir": str(work) + "/",
              "segmentation_values": {"IMM": 1},
              "groups": groups or {"condition": {"Ctl": ["ctl_*"], "A": ["a_*"],
                                                 "B": ["b_*"]}},
              "comparison": dict({"group": "condition"}, **(comparison or {})),
              "analyses": analyses, **extra}
    cfgp = tmp_path / "study.yml"
    yaml.safe_dump(config, open(cfgp, "w"), sort_keys=False)
    return str(cfgp)


def _run(cfgp, *args):
    return CliRunner().invoke(compare_batch_cli, [cfgp, "--reps", "200", "--no-plots", *args])


def _pairs(tmp_path, analysis, level="per_tomogram_summary"):
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    t = t[(t["analysis"] == analysis) & (t["level"] == level)]
    return sorted(tuple(sorted(p)) for p in zip(t["condition_a"], t["condition_b"]))


A = {"feature": "curvedness_VV", "class": "IMM"}


# --- B1: which comparisons ---

def test_analysis_reference_and_pairs_override_the_comparison_block(tmp_path):
    analyses = [dict(A, name="inherit"),
                dict(A, name="own_ref", reference="A"),
                dict(A, name="own_pairs", pairs=[["A", "B"]], reference="A"),
                dict(A, name="all", reference=None)]
    r = _run(_write(tmp_path, analyses, comparison={"reference": "Ctl"}))
    assert r.exit_code == 0, r.output
    for level in ("per_tomogram_summary", "pooled_distribution_permutation"):
        assert _pairs(tmp_path, "inherit", level) == [("A", "Ctl"), ("B", "Ctl")]
        assert _pairs(tmp_path, "own_ref", level) == [("A", "B"), ("A", "Ctl")]
        assert _pairs(tmp_path, "own_pairs", level) == [("A", "B")]
        assert _pairs(tmp_path, "all", level) == [("A", "B"), ("A", "Ctl"), ("B", "Ctl")]


def test_analysis_reference_beats_comparison_pairs(tmp_path):
    r = _run(_write(tmp_path, [dict(A, name="x", reference="B")],
                    comparison={"pairs": [["Ctl", "A"]]}))
    assert r.exit_code == 0, r.output
    assert _pairs(tmp_path, "x") == [("A", "B"), ("B", "Ctl")]


@pytest.mark.parametrize("bad, msg", [
    ({"reference": "Control"}, "reference 'Control' is not one of the conditions"),
    ({"pairs": [["Ctl", "Drug"]]}, "pairs entry ['Ctl', 'Drug'] must name two"),
])
def test_bad_analysis_reference_or_pairs_is_rejected(tmp_path, bad, msg):
    r = _run(_write(tmp_path, [dict(A, name="x", **bad)]))
    assert r.exit_code != 0 and msg in r.output


# --- B3: which statistical tests ---

def _tests(tmp_path):
    return pd.read_csv(tmp_path / "compare_batch" / "tests.csv")


def test_default_runs_every_test_as_before(tmp_path):
    r = _run(_write(tmp_path, [dict(A, name="x")]))
    assert r.exit_code == 0, r.output
    t = _tests(tmp_path)
    assert {"mwu_p", "ttest_p", "ks_p"} <= set(t.columns)
    assert "pooled_distribution_permutation" in set(t["level"])


def test_selected_tests_drop_the_others_without_changing_them(tmp_path):
    every = tmp_path / "every"; every.mkdir()
    some = tmp_path / "some"; some.mkdir()
    assert _run(_write(every, [dict(A, name="x")])).exit_code == 0
    r = _run(_write(some, [dict(A, name="x")], comparison={"tests": ["mwu", "permutation"]}))
    assert r.exit_code == 0, r.output
    full, part = _tests(every), _tests(some)
    assert "ttest_p" not in part.columns and "ks_p" not in part.columns
    assert "ttest_stars" not in part.columns and "mwu_p_adj" in part.columns
    shared = [c for c in part.columns if c in full.columns]
    pd.testing.assert_frame_equal(full[shared], part[shared])   # numbers unchanged


def test_analysis_tests_override_and_skip_the_permutation(tmp_path):
    r = _run(_write(tmp_path, [dict(A, name="x", tests=["welch"])],
                    comparison={"tests": ["mann_whitney"]}))
    assert r.exit_code == 0, r.output
    t = _tests(tmp_path)
    assert set(t["level"]) == {"per_tomogram_summary"}
    assert "ttest_p" in t.columns and "mwu_p" not in t.columns
    report = (tmp_path / "compare_batch" / "report.txt").read_text()
    assert "Welch t-test p =" in report and "Mann-Whitney" not in report
    assert "Whole distributions" not in report


def test_paired_tests_follow_the_selection_and_ignore_inapplicable_ones(tmp_path):
    groups = {"condition": {"Ctl": ["ctl_*"], "A": ["a_*"], "B": ["b_*"]},
              "morphology": {"E": ["*_E*"], "F": ["*_F*"]}}
    regions = {"All": {"class": "IMM"},
               "High": {"class": "IMM", "filters": ["IMM:curvedness_VV>0.05"]}}
    a = {"name": "p", "feature": "curvedness_VV", "condition": "Ctl",
         "subsets": ["All", "High"], "tests": ["paired_t", "mann_whitney"]}
    r = _run(_write(tmp_path, [a], groups=groups, regions=regions))
    assert r.exit_code == 0, r.output
    t = _tests(tmp_path)
    assert set(t["level"]) == {"per_tomogram_paired_summary"}
    assert "ttest_rel_p" in t.columns and "wilcoxon_p" not in t.columns
    report = (tmp_path / "compare_batch" / "report.txt").read_text()
    assert "paired: paired t-test p =" in report


@pytest.mark.parametrize("analysis, comparison, msg", [
    ({"tests": ["mann_witney"]}, {}, "unknown test `mann_witney`. Did you mean "
                                     "`mann_whitney`?"),
    ({"tests": ["wilcoxon"]}, {}, "none of its tests apply to a condition comparison"),
    ({"tests": ["permutation"], "stars": "mwu"}, {}, "stars `mwu` come from the "
                                                     "mann_whitney test"),
    ({}, {"tests": ["welch"], "stars": "mwu"}, "does not run"),
    ({"tests": ["permutation"], "distribution_test": False}, {}, "none of its tests"),
])
def test_bad_test_selection_is_rejected(tmp_path, analysis, comparison, msg):
    r = _run(_write(tmp_path, [dict(A, name="x", **analysis)], comparison=comparison))
    assert r.exit_code != 0 and msg in r.output, r.output


def test_distribution_test_false_equals_leaving_out_permutation(tmp_path):
    one = tmp_path / "one"; one.mkdir()
    two = tmp_path / "two"; two.mkdir()
    assert _run(_write(one, [dict(A, name="x", distribution_test=False)])).exit_code == 0
    assert _run(_write(two, [dict(A, name="x", tests=["mann_whitney", "welch",
                                                      "ks_summary"])])).exit_code == 0
    pd.testing.assert_frame_equal(_tests(one), _tests(two))


# --- B2: within ---

GROUPS = {"condition": {"Ctl": ["ctl_*"], "A": ["a_*"], "B": ["b_*"]},
          "morphology": {"elongated": ["*_E*"], "fragmented": ["*_F*"]}}


def test_within_compares_conditions_inside_each_level(tmp_path):
    r = _run(_write(tmp_path, [dict(A, name="x")], groups=GROUPS,
                    comparison={"within": "morphology", "reference": "Ctl"}))
    assert r.exit_code == 0, r.output
    t = _tests(tmp_path)
    for level in ("per_tomogram_summary", "pooled_distribution_permutation"):
        rows = t[t["level"] == level]
        got = sorted(zip(rows["within"], rows["condition_a"], rows["condition_b"]))
        assert got == [("morphology=elongated", "Ctl", "A"),
                       ("morphology=elongated", "Ctl", "B"),
                       ("morphology=fragmented", "Ctl", "A"),
                       ("morphology=fragmented", "Ctl", "B")]
        assert (rows["n_comparisons"] == 4).all()          # one family across levels
    summ = t[t["level"] == "per_tomogram_summary"]
    assert (summ["n_a"] == 2).all() and (summ["n_b"] == 2).all()
    s = pd.read_csv(tmp_path / "compare_batch" / "summary.csv")
    assert len(s) == 6 and set(s["within"]) == {"morphology=elongated",
                                                "morphology=fragmented"}
    report = (tmp_path / "compare_batch" / "report.txt").read_text()
    assert "  Within morphology = elongated:\n    Ctl vs A:" in report
    assert "  Within morphology = fragmented:" in report


def test_within_matches_hand_built_combined_buckets(tmp_path):
    """The old trick (one bucket per condition x level, explicit pairs) gives the same
    numbers as `within:`."""
    w = tmp_path / "w"; w.mkdir()
    h = tmp_path / "h"; h.mkdir()
    assert _run(_write(w, [dict(A, name="x")], groups=GROUPS,
                       comparison={"within": "morphology", "pairs": [["Ctl", "A"]]})
                ).exit_code == 0
    arms = {"arm": {f"{c} {m}": [f"{p}_{m[0].upper()}*"] for c, p in
                    (("Ctl", "ctl"), ("A", "a"), ("B", "b"))
                    for m in ("elongated", "fragmented")}}
    r = _run(_write(h, [dict(A, name="x")], groups=arms,
                    comparison={"group": "arm", "pairs": [["Ctl elongated", "A elongated"],
                                                          ["Ctl fragmented",
                                                           "A fragmented"]]}))
    assert r.exit_code == 0, r.output
    tw, th = _tests(w), _tests(h)
    numbers = ["mwu_p", "mwu_p_adj", "ttest_p", "ks_p", "p_permutation",
               "p_permutation_adj", "mean_a", "mean_b", "ks"]
    for col in numbers:
        assert tw[col].tolist() == pytest.approx(th[col].tolist(), nan_ok=True), col


def test_within_skips_a_level_missing_a_condition(tmp_path):
    tomos = ["ctl_E0", "ctl_E1", "a_E0", "a_E1", "ctl_F0", "ctl_F1"]
    r = _run(_write(tmp_path, [dict(A, name="x")], groups={
        "condition": {"Ctl": ["ctl_*"], "A": ["a_*"]},
        "morphology": {"elongated": ["*_E*"], "fragmented": ["*_F*"]}}, tomos=tomos,
        comparison={"within": "morphology"}))
    assert r.exit_code == 0, r.output
    assert "morphology=fragmented: fewer than two conditions present -- skipped" in r.output
    assert set(_tests(tmp_path)["within"]) == {"morphology=elongated"}


def test_analysis_within_overrides_and_null_disables(tmp_path):
    r = _run(_write(tmp_path, [dict(A, name="split", within="morphology"),
                               dict(A, name="pooled")], groups=GROUPS))
    assert r.exit_code == 0, r.output
    t = _tests(tmp_path)
    assert t[t["analysis"] == "split"]["within"].notna().all()
    assert "within" not in t or t[t["analysis"] == "pooled"]["within"].isna().all()


@pytest.mark.parametrize("comparison, analysis, msg", [
    ({"within": "condition"}, {}, "is the group being compared"),
    ({"within": "morphologi"}, {}, "morphology"),
    ({}, {"within": "morphology", "condition": "Ctl",
          "subsets": {"lo": {"filters": ["IMM:curvedness_VV<0.05"]},
                      "hi": {"filters": ["IMM:curvedness_VV>0.05"]}}},
     "does not apply to a paired"),
])
def test_bad_within_is_rejected(tmp_path, comparison, analysis, msg):
    r = _run(_write(tmp_path, [dict(A, name="x", **analysis)], groups=GROUPS,
                    comparison=comparison))
    assert r.exit_code != 0 and msg in r.output, r.output
