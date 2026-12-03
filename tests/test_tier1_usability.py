"""Tier 1 usability fixes: exact small-design p-values, shared peak range, and errors
that explain misspelled settings, missing features, classes, filters and groups."""
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from surface_morphometrics import spatial_stats as ss
from surface_morphometrics import surface_filters as sf
from surface_morphometrics.batch_compare import (_shared_range, check_settings,
                                                 compare_batch_cli)


# --- 2. exact permutation p-values ---

def _separated(n_a, n_b, seed=0):
    rng = np.random.default_rng(seed)
    vals = [rng.normal(0.0, 0.1, 100) for _ in range(n_a)] + \
           [rng.normal(1.0, 0.1, 100) for _ in range(n_b)]
    return vals, ["a"] * n_a + ["b"] * n_b


def test_small_design_is_enumerated_exactly_and_hits_the_floor():
    vals, conds = _separated(4, 4)
    res = ss.permutation_test(vals, conds, reps=500)
    assert res["exact"] and res["reps"] == 70              # C(8, 4)
    assert res["p_value"] == pytest.approx(res["min_possible_p"]) == pytest.approx(2 / 70)


def test_exact_p_is_never_below_the_floor():
    for seed in range(20):
        vals, conds = _separated(3, 5, seed)
        res = ss.permutation_test(vals, conds, reps=1000)
        assert res["exact"] and res["p_value"] >= res["min_possible_p"] - 1e-12


def test_large_design_samples_and_exact_can_be_turned_off():
    vals, conds = _separated(8, 8)                         # C(16, 8) = 12870 splits
    assert not ss.permutation_test(vals, conds, reps=500)["exact"]
    small, c2 = _separated(4, 4)
    forced = ss.permutation_test(small, c2, reps=500, exact=False)
    assert not forced["exact"] and forced["reps"] == 500


def test_exact_matches_a_brute_force_count():
    from itertools import combinations
    rng = np.random.default_rng(3)
    vals = [rng.normal(m, 0.3, 60) for m in (0, 0.2, 0.5, 0.1, 0.4, 0.6)]
    conds = ["a", "a", "a", "b", "b", "b"]
    res = ss.permutation_test(vals, conds, reps=100)
    obs = res["observed"]
    pooled = lambda idx: np.concatenate([vals[i] for i in idx])
    count = 0
    for chosen in combinations(range(6), 3):
        rest = [i for i in range(6) if i not in chosen]
        count += ss.weighted_ks_statistic(pooled(chosen), pooled(rest)) >= obs - 1e-12
    assert res["p_value"] == pytest.approx(count / 20, abs=0.051)   # grid vs exact KS


# --- 1. shared peak range ---

def test_shared_range_spans_every_unit_and_respects_config():
    vals = [np.array([0.0, 1.0]), np.array([5.0, 9.0])]
    assert _shared_range("peak", None, vals) == (0.0, 9.0)
    assert _shared_range("peak", [2, 3], vals) == [2, 3]
    assert _shared_range("median", None, vals) is None


# --- 6. spaces in filters ---

def test_filter_spaces_around_operator_and_colon_are_ignored():
    assert sf.parse_filter("IMM : OMM_dist > 40")["spec"] == "IMM:OMM_dist>40"
    assert sf.parse_filter(" OMM_dist >= 5 ")["op"] == ">="
    with pytest.raises(ValueError):
        sf.parse_filter("OMM dist>5")                     # a space inside a name


# --- 3. misspelled settings ---

def test_check_settings_suggests_the_intended_key():
    problems = check_settings({"grup": "condition"},
                              [{"name": "a", "class": "IMM", "feature": "f", "filter": []},
                               {"name": "b", "class": "IMM", "classes": ["A", "B"]},
                               {"name": "c", "compare": "classes", "class": "IMM"}],
                              {"cach": True})
    text = "\n".join(problems)
    assert "`grup` in comparison. Did you mean `group`?" in text
    assert "`cach` in statistics. Did you mean `cache`?" in text
    assert "`filter` in analysis `a`. Did you mean `filters`?" in text
    assert "add `compare: classes`" in text
    assert "lists `classes: [A, B]`" in text


def test_check_settings_accepts_every_documented_key():
    comparison = {k: None for k in ("group", "conditions", "reference", "pairs",
                                    "separator_after", "correction", "correction_family",
                                    "reps", "seed", "output", "exact")}
    cond = {k: None for k in ("name", "class", "feature", "statistic", "range", "filters",
                              "ci_statistic", "distribution_test", "title", "xlabel",
                              "min_triangles", "min_area", "compare")}
    cls = dict(cond, compare="classes", classes=None, condition=None, reference=None,
               pairs=None, center=None, colors=None)
    del cls["class"]
    assert check_settings(comparison, [cond, cls]) == []


# --- 4/5. the commands explain what is missing ---

def _write_run(tmp_path, analyses, groups=True, extra=None):
    seg, work = tmp_path / "seg", tmp_path / "work"
    seg.mkdir(); work.mkdir()
    rng = np.random.default_rng(0)
    for tomo in ("ctrl_1", "ctrl_2", "ctrl_3", "drug_1", "drug_2", "drug_3"):
        (seg / f"{tomo}.mrc").touch()
        for label in ("OMM", "IMM"):
            df = pd.DataFrame({"curvedness_VV": rng.normal(0.05, 0.01, 100),
                               "area": np.ones(100)})
            if label == "IMM":
                df["OMM_dist"] = rng.uniform(0, 60, 100)
            df.to_csv(work / f"{tomo}_{label}.AVV_rh9.csv", index=False)
    config = {"seg_dir": str(seg) + "/", "work_dir": str(work) + "/",
              "segmentation_values": {"OMM": 1, "IMM": 2}, "analyses": analyses}
    if groups:
        config["groups"] = {"condition": {"Control": ["ctrl_*"], "Drug": ["drug_*"]}}
    config.update(extra or {})
    cfgp = tmp_path / "config.yml"
    yaml.safe_dump(config, open(cfgp, "w"))
    return str(cfgp)


def _run(cfgp, *args):
    return CliRunner().invoke(compare_batch_cli, [cfgp, "--no-plots", "--reps", "100", *args])


@pytest.mark.parametrize("analysis, expected", [
    ({"name": "a", "class": "IMM", "feature": "curvedness"},
     "no column `curvedness` on IMM. Did you mean `curvedness_VV`?"),
    ({"name": "a", "class": "imm", "feature": "curvedness_VV"},
     "Did you mean `IMM`?"),
    ({"name": "a", "class": "OMM", "feature": "curvedness_VV", "filters": ["OMM_dist>40"]},
     "filter `OMM_dist>40` uses `OMM_dist`, which OMM does not have."),
    ({"name": "a", "class": "IMM", "feature": "curvedness_VV", "filters": ["PM:x>1"]},
     "filter `PM:x>1` names class `PM`"),
    ({"name": "a", "class": "IMM", "feature": "curvedness_VV", "filter": ["IMM:OMM_dist>9"]},
     "unknown setting `filter` in analysis `a`. Did you mean `filters`?"),
])
def test_batch_mistakes_stop_with_a_fix(tmp_path, analysis, expected):
    r = _run(_write_run(tmp_path, [analysis]))
    assert r.exit_code != 0 and expected in r.output, r.output


def test_batch_lists_every_problem_at_once(tmp_path):
    r = _run(_write_run(tmp_path, [{"name": "a", "class": "IMM", "feature": "nope"},
                                   {"name": "b", "class": "XX", "feature": "area"}]))
    assert r.exit_code != 0 and "analysis `a`" in r.output and "analysis `b`" in r.output


def test_batch_missing_group_messages(tmp_path):
    analyses = [{"name": "a", "class": "IMM", "feature": "curvedness_VV"}]
    r = _run(_write_run(tmp_path, analyses, groups=False))
    assert r.exit_code != 0 and "has no `groups:` block" in r.output
    sub = tmp_path / "renamed"
    sub.mkdir()
    cfg = _write_run(sub, analyses, groups=False,
                     extra={"groups": {"treatment": {"C": ["ctrl_*"], "D": ["drug_*"]}}})
    r = _run(cfg)
    assert "Defined groups: treatment" in r.output and "comparison.group" in r.output


def test_batch_prints_summary_tests_and_exact_flag(tmp_path):
    cfg = _write_run(tmp_path, [{"name": "a", "class": "IMM", "feature": "curvedness_VV",
                                 "filters": ["IMM:OMM_dist > 30"]}])
    r = _run(cfg, "--reps", "5000")
    assert r.exit_code == 0, r.output
    assert "(per-tomogram median)" in r.output and "Mann-Whitney p=" in r.output
    assert "exact)" in r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    assert t["exact"].dropna().astype(bool).all()


def test_dataset_entry_keys_are_checked(tmp_path):
    from surface_morphometrics.multidataset import MultiDataset
    config = {"classes": ["OMM"], "datasets": {"a": {"workdir": "x"}}}
    with pytest.raises(ValueError, match="`workdir` in dataset `a`. Did you mean `work_dir`?"):
        MultiDataset.from_config(config, base_dir=str(tmp_path))
