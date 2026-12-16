"""Significance stars on compare_batch violins (comparison.stars / per-analysis stars)."""
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from surface_morphometrics import morphometrics_stats as ms
from surface_morphometrics.batch_compare import compare_batch_cli


def _write(tmp_path, comparison, analyses):
    seg, work = tmp_path / "seg", tmp_path / "work"
    seg.mkdir(); work.mkdir()
    rng = np.random.default_rng(0)
    for cond, mu in (("A", 0.04), ("B", 0.06), ("C", 0.041)):
        for i in range(5):
            tomo = f"{cond}{i}"
            (seg / f"{tomo}.mrc").touch()
            for label, shift in (("OMM", 0.0), ("IMM", 0.01)):
                pd.DataFrame({"curvedness_VV": rng.normal(mu + shift, 0.005, 200),
                              "area": np.ones(200)}
                             ).to_csv(work / f"{tomo}_{label}.AVV_rh9.csv", index=False)
    config = {"seg_dir": str(seg) + "/", "work_dir": str(work) + "/",
              "segmentation_values": {"OMM": 1, "IMM": 2},
              "groups": {"condition": {"Ctl": ["A*"], "Drug": ["B*"], "Other": ["C*"]}},
              "comparison": dict({"group": "condition"}, **comparison),
              "analyses": analyses}
    cfgp = tmp_path / "study.yml"
    yaml.safe_dump(config, open(cfgp, "w"))
    return str(cfgp)


@pytest.fixture
def drawn(monkeypatch):
    """Record every violin compare_batch draws instead of writing figures."""
    calls = []
    monkeypatch.setattr(ms, "violin", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(ms, "histogram", lambda *a, **k: None)
    return calls


COND = {"name": "imm", "class": "IMM", "feature": "curvedness_VV", "statistic": "median"}


def _run(cfgp, *args):
    return CliRunner().invoke(compare_batch_cli, [cfgp, "--reps", "100", *args])


def test_no_stars_by_default(tmp_path, drawn):
    r = _run(_write(tmp_path, {}, [COND]))
    assert r.exit_code == 0, r.output
    assert len(drawn) == 1 and drawn[0][1]["annotations"] is None


def test_stars_follow_the_tested_pairs_and_corrected_p(tmp_path, drawn):
    r = _run(_write(tmp_path, {"stars": "mwu", "reference": "Ctl"}, [COND]))
    assert r.exit_code == 0, r.output
    (args, kwargs), = drawn
    ann = kwargs["annotations"]
    labels = ["Ctl", "Drug", "Other"]
    assert sorted((labels[i], labels[j]) for i, j, _ in ann) == [("Ctl", "Drug"),
                                                                ("Ctl", "Other")]
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    rows = t[t["level"] == "per_tomogram_summary"].set_index(["condition_a", "condition_b"])
    assert len(rows) == 2                     # reference: only its pairs are tested
    for i, j, text in ann:
        assert text == rows.loc[(labels[i], labels[j]), "mwu_stars"]   # corrected-p stars
    assert dict((labels[j], text) for _, j, text in ann)["Drug"] != "ns"


def test_batch_family_stars_use_the_batch_correction(tmp_path, drawn):
    analyses = [COND, dict(COND, name="omm", **{"class": "OMM"})]
    r = _run(_write(tmp_path, {"stars": "ttest", "correction_family": "batch",
                               "correction": "bonferroni"}, analyses))
    assert r.exit_code == 0, r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    summ = t[t["level"] == "per_tomogram_summary"]
    assert set(summ["n_comparisons"]) == {6}
    expected = [ms.significance_stars(p) for p in summ["ttest_p_adj"]]
    drawn_text = [text for _, k in drawn for _, _, text in k["annotations"]]
    assert sorted(drawn_text) == sorted(expected)


def test_per_analysis_override_and_paired_class_stars(tmp_path, drawn):
    analyses = [dict(COND, stars="none"),
                {"name": "classes", "compare": "classes", "classes": ["OMM", "IMM"],
                 "condition": "Ctl", "feature": "curvedness_VV", "statistic": "median",
                 "colors": {"IMM": "#0072B2"}}]
    r = _run(_write(tmp_path, {"stars": "mwu"}, analyses))
    assert r.exit_code == 0, r.output
    by_name = {k["filename"].split("/")[-1]: k for _, k in drawn}
    assert by_name["imm_violin.svg"]["annotations"] is None
    paired = by_name["classes_violin.svg"]
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    w = t[t["level"] == "per_tomogram_paired_summary"].iloc[0]
    assert paired["annotations"] == [(0, 1, w["wilcoxon_stars"])]
    from matplotlib.colors import to_rgba
    assert paired["custom_colors"][1] == list(to_rgba("#0072B2", alpha=0.9))


@pytest.mark.parametrize("comparison, analysis, msg", [
    ({"stars": "mann-whitney"}, {}, "comparison.stars"),
    ({}, {"stars": "yes"}, "stars must be one of"),
    ({}, {"compare": "classes", "classes": ["OMM", "IMM"], "colors": ["red"]},
     "colors must map"),
])
def test_bad_star_and_color_settings(tmp_path, comparison, analysis, msg):
    a = dict(COND, **analysis)
    if analysis.get("compare") == "classes":
        a.pop("class")
    r = _run(_write(tmp_path, comparison, [a]), "--no-plots")
    assert r.exit_code != 0 and msg in r.output, r.output


# --- reference limits both levels; all_summary_pairs restores every pair ---

def test_reference_limits_summary_tests_and_their_correction(tmp_path, drawn):
    r = _run(_write(tmp_path, {"reference": "Ctl"}, [COND]), "--no-plots")
    assert r.exit_code == 0, r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    summ = t[t["level"] == "per_tomogram_summary"]
    assert sorted(zip(summ["condition_a"], summ["condition_b"])) == [("Ctl", "Drug"), ("Ctl", "Other")]
    assert set(summ["n_comparisons"]) == {2}                  # Holm over 2, not 3


def test_all_summary_pairs_keeps_every_pair(tmp_path, drawn):
    r = _run(_write(tmp_path, {"reference": "Ctl", "all_summary_pairs": True}, [COND]),
             "--no-plots")
    assert r.exit_code == 0, r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    summ = t[t["level"] == "per_tomogram_summary"]
    assert len(summ) == 3 and set(summ["n_comparisons"]) == {3}
    perm = t[t["level"] == "pooled_distribution_permutation"]
    assert len(perm) == 2                                     # pooled level unchanged


# --- ylim ---

def test_ylim_reaches_the_violin(tmp_path, drawn):
    r = _run(_write(tmp_path, {}, [dict(COND, ylim=[0.0, 0.1])]))
    assert r.exit_code == 0, r.output
    assert drawn[0][1]["ylim"] == [0.0, 0.1]


@pytest.mark.parametrize("bad", [[0.1], [0.2, 0.1], ["a", 1], 5])
def test_bad_ylim_is_rejected(tmp_path, bad):
    r = _run(_write(tmp_path, {}, [dict(COND, ylim=bad)]), "--no-plots")
    assert r.exit_code != 0 and "ylim must be [low, high]" in r.output


def _limits_of(monkeypatch, **kwargs):
    import matplotlib.figure
    seen = []
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig",
                        lambda self, *a, **k: seen.append(self.axes[0].get_ylim()))
    from surface_morphometrics.morphometrics_stats import violin as real_violin
    real_violin([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], ["a", "b"], "t", "y", **kwargs)
    return seen[0]


def test_violin_ylim_is_applied(monkeypatch, tmp_path):
    lo, hi = _limits_of(monkeypatch, ylim=(0, 10), filename=str(tmp_path / "v.svg"))
    assert (lo, hi) == (0, 10)


def test_violin_ylim_top_grows_to_fit_brackets(monkeypatch, tmp_path):
    lo, hi = _limits_of(monkeypatch, ylim=(0, 6), annotations=[(0, 1, "*")],
                        filename=str(tmp_path / "v.svg"))
    assert lo == 0 and hi > 6


# --- star cutoffs (statistics.star_cutoffs) ---

def _with_cutoffs(cfgp, cutoffs):
    config = yaml.safe_load(open(cfgp))
    config["statistics"] = {"star_cutoffs": cutoffs}
    yaml.safe_dump(config, open(cfgp, "w"))
    return cfgp


@pytest.mark.parametrize("cutoffs", [None, "legacy", [0.05, 0.01]])
def test_star_cutoffs_reach_tests_csv_and_report(tmp_path, drawn, cutoffs):
    cfgp = _write(tmp_path, {}, [COND])
    if cutoffs is not None:
        _with_cutoffs(cfgp, cutoffs)
    r = _run(cfgp, "--no-plots")
    assert r.exit_code == 0, r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    summ = t[t["level"] == "per_tomogram_summary"]
    expected = [ms.significance_stars(p, cutoffs=cutoffs) for p in summ["mwu_p_adj"]]
    assert list(summ["mwu_stars"].fillna("n/a")) == expected
    report = (tmp_path / "compare_batch" / "report.txt").read_text()
    assert f"Stars: {ms.describe_star_cutoffs(cutoffs)}." in report


def test_bad_star_cutoffs_are_refused(tmp_path, drawn):
    cfgp = _with_cutoffs(_write(tmp_path, {}, [COND]), "prism")
    r = _run(cfgp, "--no-plots")
    assert r.exit_code != 0 and "statistics.star_cutoffs" in r.output, r.output
