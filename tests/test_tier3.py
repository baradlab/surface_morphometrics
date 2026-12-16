"""One engine behind `violin`, `compare` and `compare_batch` (Tier 3): the violin front
end, unpaired / organelle-level class comparisons, the whole-distribution statistic,
plots-only analyses, units.csv, and how paired tests report missing classes."""
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from surface_morphometrics.batch_compare import compare_batch_cli
from surface_morphometrics.feature_violin import violin_cli


def _write_run(tmp_path, n_tomos=6, no_er=("T5",), groups=None):
    """OMM / IMM / ER in every tomogram (ER missing from `no_er`), two components each."""
    seg, work = tmp_path / "seg", tmp_path / "work"
    seg.mkdir(); work.mkdir()
    rng = np.random.default_rng(3)
    for i in range(n_tomos):
        tomo = f"T{i}"
        (seg / f"{tomo}.mrc").touch()
        for label, mu in (("OMM", 0.040), ("IMM", 0.050), ("ER", 0.045)):
            if label == "ER" and tomo in no_er:
                continue
            n = 200
            pd.DataFrame({"curvedness_VV": rng.normal(mu + 0.002 * i, 0.004, n),
                          "area": np.ones(n), "component_number": rng.integers(1, 3, n),
                          "OMM_dist": rng.uniform(0, 50, n)}
                         ).to_csv(work / f"{tomo}_{label}.AVV_rh9.csv", index=False)
    config = {"seg_dir": str(seg) + "/", "work_dir": str(work) + "/",
              "segmentation_values": {"OMM": 1, "IMM": 2, "ER": 3}}
    if groups:
        config["groups"] = groups
    cfgp = tmp_path / "config.yml"
    yaml.safe_dump(config, open(cfgp, "w"))
    return str(cfgp)


def _violin(cfgp, *args):
    return CliRunner().invoke(violin_cli, [cfgp, "-n", "curvedness_VV", "--reps", "100",
                                           *args])


# --- violin ---

def test_violin_is_paired_by_default_and_names_left_out_tomograms(tmp_path, monkeypatch):
    from surface_morphometrics import morphometrics_stats as ms
    drawn = []
    monkeypatch.setattr(ms, "violin", lambda *a, **k: drawn.append((a, k)))
    cfgp = _write_run(tmp_path)
    r = _violin(cfgp, "--test", "mwu")
    assert r.exit_code == 0, r.output
    out = tmp_path / "violin_curvedness_VV_median"
    t = pd.read_csv(out / "tests.csv")
    summ = t[t["level"] == "per_tomogram_paired_summary"]
    assert len(summ) == 3 and "wilcoxon_p" in summ.columns
    er = summ[(summ["subset_a"] == "ER") | (summ["subset_b"] == "ER")]
    assert set(er["n_pairs"]) == {5}
    assert set(er["n_only_a"] + er["n_only_b"]) == {1}     # T5 has OMM and IMM, no ER
    assert "left out: 1 tomogram(s) with OMM but no ER (T5)" in r.output
    assert "Left out (no pair): 1 with only OMM." in (out / "report.txt").read_text()
    assert "smallest possible Wilcoxon p is 0.0625" in r.output    # 5 pairs: 2/2^5
    # Stars on the figure come from the Wilcoxon (paired) test.
    (args, kw), = drawn
    assert kw["annotations"] and kw["figsize"] == (5.0, 4.0)
    units = pd.read_csv(out / "units.csv")
    assert len(units) == 6 + 6 + 5 and set(units["subset"]) == {"OMM", "IMM", "ER"}


def test_violin_unpaired_reproduces_the_old_independent_tests(tmp_path):
    from surface_morphometrics.morphometrics_stats import pairwise_tests
    cfgp = _write_run(tmp_path)
    r = _violin(cfgp, "--test", "mwu", "--unpaired", "--correction", "none")
    assert r.exit_code == 0, r.output
    out = tmp_path / "violin_curvedness_VV_median"
    units = pd.read_csv(out / "units.csv")
    data = [units.loc[units["class"] == c, "value"].to_numpy() for c in ("OMM", "IMM", "ER")]
    expected = pairwise_tests(data, ["OMM", "IMM", "ER"])
    t = pd.read_csv(out / "tests.csv")
    t = t[t["level"] == "per_tomogram_summary"]
    for e in expected:
        pair = {e["class_a"], e["class_b"]}
        row = t[[{a, b} == pair for a, b in zip(t["subset_a"], t["subset_b"])]].iloc[0]
        assert row["mwu_p"] == pytest.approx(e["mwu_p"])


def test_violin_split_components_tests_organelles_and_reports_icc(tmp_path):
    cfgp = _write_run(tmp_path)
    r = _violin(cfgp, "--test", "mwu", "--split-components")
    assert r.exit_code == 0, r.output
    out = tmp_path / "violin_curvedness_VV_median"
    summary = pd.read_csv(out / "summary.csv")
    assert {"icc", "design_effect", "n_effective", "n_organelles"} <= set(summary.columns)
    assert set(summary["n_organelles"]) == {12, 10}
    t = pd.read_csv(out / "tests.csv")
    assert "per_organelle_summary" in set(t["level"])
    assert "ICC =" in r.output
    # The tomogram means differ a lot here, so organelles cluster: a warning says so.
    assert "cluster by tomogram" in r.output


def test_violin_without_test_plots_only_and_ignores_broken_groups(tmp_path):
    cfgp = _write_run(tmp_path, groups={"condition": {"A": ["T0"], "B": ["T0"]}})
    r = _violin(cfgp)
    assert r.exit_code == 0, r.output
    out = tmp_path / "violin_curvedness_VV_median"
    assert (out / "summary.csv").exists() and (out / "units.csv").exists()
    assert not (out / "tests.csv").exists()
    assert "no tests were run" in r.output


def test_violin_condition_restricts_tomograms(tmp_path):
    cfgp = _write_run(tmp_path, groups={"condition": {"A": ["T0", "T1", "T2"],
                                                      "B": "rest"}})
    r = _violin(cfgp, "--condition", "A", "--test", "ttest")
    assert r.exit_code == 0, r.output
    units = pd.read_csv(tmp_path / "violin_curvedness_VV_median" / "units.csv")
    assert set(units["tomogram"]) == {"T0", "T1", "T2"}
    r = _violin(cfgp, "--condition", "Nope")
    assert r.exit_code != 0 and "Nope" in r.output


def test_violin_on_a_multidataset_config(tmp_path):
    for src, mu in (("a", 0.04), ("b", 0.06)):
        work = tmp_path / src
        work.mkdir()
        rng = np.random.default_rng(len(src))
        for tomo in ("T1", "T2", "T3"):
            for label, shift in (("OMM", 0.0), ("IMM", 0.01)):
                pd.DataFrame({"curvedness_VV": rng.normal(mu + shift, 0.003, 100),
                              "area": np.ones(100)}
                             ).to_csv(work / f"{tomo}_{label}.AVV_rh9.csv", index=False)
    config = {"classes": ["OMM", "IMM"],
              "datasets": {"a": {"work_dir": "a", "groups": {"condition": {"Ctl": "*"}}},
                           "b": {"work_dir": "b", "groups": {"condition": {"Drug": "*"}}}}}
    cfgp = tmp_path / "study.yml"
    yaml.safe_dump(config, open(cfgp, "w"))
    r = _violin(str(cfgp), "--condition", "Drug", "--test", "mwu")
    assert r.exit_code == 0, r.output
    units = pd.read_csv(tmp_path / "violin_curvedness_VV_median" / "units.csv")
    assert set(units["tomogram"]) == {"b/T1", "b/T2", "b/T3"}
    r = _violin(str(cfgp))
    assert r.exit_code == 0, r.output
    assert "Pooling every tomogram of 2 datasets" in r.output


# --- compare_batch engine additions ---

def _study(tmp_path, analyses, **comparison):
    cfgp = _write_run(tmp_path, groups={"condition": {"Ctl": ["T0", "T1", "T2"],
                                                      "Drug": "rest"}})
    config = yaml.safe_load(open(cfgp))
    config["comparison"] = dict({"group": "condition", "reps": 100}, **comparison)
    config["analyses"] = analyses
    yaml.safe_dump(config, open(cfgp, "w"))
    return cfgp


def _batch(cfgp, *args):
    return CliRunner().invoke(compare_batch_cli, [cfgp, "--no-plots", *args])


def test_paired_false_and_distribution_statistic(tmp_path):
    cfgp = _study(tmp_path, [
        {"name": "flat", "compare": "classes", "classes": ["OMM", "IMM"],
         "feature": "curvedness_VV", "paired": False},
        {"name": "omm", "class": "OMM", "feature": "curvedness_VV",
         "distribution_statistic": "wasserstein"}])
    r = _batch(cfgp)
    assert r.exit_code == 0, r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    flat = t[t["analysis"] == "flat"]
    assert set(flat["level"]) == {"per_tomogram_summary", "pooled_distribution_permutation"}
    assert "mwu_p" in flat.columns and "wilcoxon_p" not in flat.columns
    omm = t[(t["analysis"] == "omm") & (t["level"] == "pooled_distribution_permutation")]
    assert omm["wasserstein"].notna().all() and omm["ks"].isna().all()
    assert "Wasserstein = " in (tmp_path / "compare_batch" / "report.txt").read_text()


def test_tests_none_writes_no_tests(tmp_path):
    cfgp = _study(tmp_path, [{"name": "omm", "class": "OMM", "feature": "curvedness_VV",
                              "tests": "none"}])
    r = _batch(cfgp)
    assert r.exit_code == 0, r.output
    out = tmp_path / "compare_batch"
    assert not (out / "tests.csv").exists() and (out / "units.csv").exists()


def test_wilcoxon_floor_note(tmp_path):
    cfgp = _study(tmp_path, [{"name": "ctl", "compare": "classes",
                              "classes": ["OMM", "IMM", "ER"], "condition": "Ctl",
                              "feature": "curvedness_VV"}])
    r = _batch(cfgp)
    assert r.exit_code == 0, r.output
    # 3 tomograms per pair: the smallest possible Wilcoxon p is 2/2^3 = 0.25.
    assert "smallest possible Wilcoxon p is 0.25" in r.output


def test_statistics_min_triangles_applies_to_every_analysis(tmp_path):
    cfgp = _study(tmp_path, [{"name": "omm", "class": "OMM", "feature": "curvedness_VV",
                              "filters": ["OMM:OMM_dist<10"]}])
    config = yaml.safe_load(open(cfgp))
    config["statistics"] = {"min_triangles": 100}     # every filtered surface is ~40
    yaml.safe_dump(config, open(cfgp, "w"))
    r = _batch(cfgp)
    assert r.exit_code == 0, r.output
    assert "no surfaces carry this feature" in r.output


@pytest.mark.parametrize("analysis, msg", [
    ({"name": "x", "class": "OMM", "feature": "curvedness_VV", "paired": True},
     "always unpaired"),
    ({"name": "x", "class": "OMM", "feature": "curvedness_VV", "paired": "no"},
     "paired must be true or false"),
    ({"name": "x", "class": "OMM", "feature": "curvedness_VV",
      "distribution_statistic": "emd"}, "distribution_statistic must be one of"),
    ({"name": "x", "class": "OMM", "feature": "curvedness_VV", "bins": 1}, "bins must be"),
    ({"name": "x", "class": "OMM", "feature": "curvedness_VV", "figsize": [5]},
     "figsize must be"),
])
def test_new_settings_are_validated(tmp_path, analysis, msg):
    r = _batch(_study(tmp_path, [analysis]))
    assert r.exit_code != 0 and msg in r.output, r.output


def test_report_floor_notes_follow_star_cutoffs(tmp_path):
    """The report's 'cannot reach p < x' notes use the first star cutoff, and the
    Mann-Whitney note is the exact floor, so an unbalanced 3-vs-3 design at alpha 0.2
    is not flagged while the default 0.05 is."""
    from surface_morphometrics.batch_compare import _mwu_floor_note
    assert _mwu_floor_note(2, 10, None) is None                 # 2 / C(12, 2) = 0.030
    assert "0.333" in _mwu_floor_note(2, 2, None)
    assert _mwu_floor_note(3, 3, [0.2]) is None                 # 2 / C(6, 3) = 0.1
    assert "p < 0.05" in _mwu_floor_note(3, 3, None)


def test_weighted_median_averages_at_an_exact_half():
    from surface_morphometrics.morphometrics_stats import weighted_median as ms_wm
    from surface_morphometrics.spatial_stats import weighted_median, _SUMMARIES
    x, w = np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4)
    assert weighted_median(x, w) == ms_wm(x, w) == _SUMMARIES["median"](x, w) == 2.5
    assert weighted_median(x, np.array([1.0, 1.0, 1.0, 5.0])) == 4.0
    assert np.isnan(weighted_median(x, np.zeros(4)))
