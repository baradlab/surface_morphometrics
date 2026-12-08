"""`morphometrics features` / `new_study` and the compare_batch report (Tier 2)."""
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from surface_morphometrics import features as fx
from surface_morphometrics.batch_compare import (compare_batch_cli, expand_regions,
                                                 resolve_subsets)


def _run_dir(tmp_path, tomos=("ctrl_ts_001", "ctrl_ts_002", "drug_ts_001", "drug_ts_002"),
             groups=None):
    seg, work = tmp_path / "seg", tmp_path / "work"
    seg.mkdir(); work.mkdir()
    rng = np.random.default_rng(0)
    for tomo in tomos:
        (seg / f"{tomo}.mrc").touch()
        for label in ("OMM", "IMM"):
            df = pd.DataFrame({"curvedness_VV": rng.normal(0.05, 0.01, 300),
                               "area": np.ones(300), "xyz_x": np.zeros(300),
                               "verticality": rng.uniform(0, 90, 300)})
            if label == "IMM":
                df["OMM_dist"] = rng.uniform(0, 60, 300)
            df.to_csv(work / f"{tomo}_{label}.AVV_rh9.csv", index=False)
    config = {"seg_dir": str(seg) + "/", "work_dir": str(work) + "/",
              "segmentation_values": {"OMM": 1, "IMM": 2}}
    if groups:
        config["groups"] = groups
    cfgp = tmp_path / "config.yml"
    cfgp.write_text(yaml.safe_dump(config, sort_keys=False))
    return str(cfgp)


# --- features ---

def test_features_lists_classes_columns_and_meanings(tmp_path):
    r = CliRunner().invoke(fx.features_cli, [_run_dir(tmp_path)])
    assert r.exit_code == 0, r.output
    assert "Classes:   OMM (4 surfaces), IMM (4 surfaces)" in r.output
    assert "OMM_dist" in r.output and "distance to the nearest OMM (nm)" in r.output
    assert "curvature magnitude" in r.output
    assert "xyz_x" not in r.output                       # bookkeeping hidden...
    other = tmp_path / "all"
    other.mkdir()
    r = CliRunner().invoke(fx.features_cli, [_run_dir(other), "--all-columns"])
    assert "xyz_x" in r.output                           # ...unless asked


def test_features_reports_group_problems_instead_of_crashing(tmp_path):
    cfg = _run_dir(tmp_path, groups={"condition": {"Ctl": ["ctrl_*"]}})
    r = CliRunner().invoke(fx.features_cli, [cfg])
    assert r.exit_code == 0, r.output
    assert "PROBLEM" in r.output and "drug_ts_001" in r.output


def test_column_meaning_handles_class_distance_family():
    assert fx.column_meaning("ER_dist", ["ER"]) == "distance to the nearest ER (nm)"
    assert "degrees" in fx.column_meaning("OMM_orientation", ["OMM"])
    assert fx.column_meaning("weird_col") == ""


# --- new_study ---

def test_suggest_groups_from_name_prefixes():
    assert fx.suggest_groups(["ctrl_1", "ctrl_2", "drug_1", "drug_2"]) == \
        {"ctrl": ["ctrl_*"], "drug": ["drug_*"]}
    assert fx.suggest_groups(["a_1", "b_1", "c_1"]) is None          # singletons
    assert fx.suggest_groups(["x1", "x2"]) is None                    # no separator
    assert fx.suggest_groups(["s1_a", "s1_b"]) is None                # one prefix only


def test_new_study_appends_a_runnable_study(tmp_path):
    cfg = _run_dir(tmp_path)
    before = open(cfg).read()
    r = CliRunner().invoke(fx.new_study_cli, [cfg])
    assert r.exit_code == 0, r.output
    text = open(cfg).read()
    assert text.startswith(before)                       # appended, nothing rewritten
    config = yaml.safe_load(text)
    assert config["groups"]["condition"] == {"ctrl": ["ctrl_*"], "drug": ["drug_*"]}
    assert [a["feature"] for a in config["analyses"]] == ["curvedness_VV"]
    r = CliRunner().invoke(compare_batch_cli, [cfg, "--no-plots", "--reps", "100"])
    assert r.exit_code == 0, r.output


def test_new_study_commented_examples_uncomment_into_valid_analyses(tmp_path):
    cfg = _run_dir(tmp_path)
    r = CliRunner().invoke(fx.new_study_cli, [cfg, "--print"])
    assert r.exit_code == 0, r.output

    def uncomment(line):
        if line.startswith("# regions:") or line.startswith("#   IMM_"):
            return line[2:]
        if line.startswith("  # ") and not line.startswith(("  # More", "  # Add",
                                                              "  # to part", "  # Restricted",
                                                              "  #    ")):
            return line.replace("  # ", "  ", 1)
        return line
    uncommented = "\n".join(uncomment(line) for line in r.output.splitlines())
    config = yaml.safe_load(uncommented)
    assert config["regions"]["IMM_near_OMM"] == {"class": "IMM",
                                                 "filters": ["IMM:OMM_dist<20"]}
    analyses = expand_regions(config["analyses"], config["regions"])
    kinds = {resolve_subsets(a).kind for a in analyses}
    assert kinds == {"conditions", "paired"}
    split = next(a for a in analyses if a["name"].endswith("_by_omm_dist"))
    assert split["subsets"]["IMM_near_OMM"]["filters"] == ["IMM:OMM_dist<20"]
    in_region = [a for a in analyses if a["name"].startswith("imm_far_from_omm_")]
    assert in_region and all(a["class"] == "IMM" and a["filters"] == ["IMM:OMM_dist>40"]
                             for a in in_region)
    assert config["comparison"]["tests"] == list(
        ["mann_whitney", "welch", "ks_summary", "wilcoxon", "paired_t", "permutation"])
    assert "# within: <group>" in r.output


def test_new_study_offers_within_for_a_second_existing_group(tmp_path):
    cfg = _run_dir(tmp_path, groups={"condition": {"ctrl": ["ctrl_*"], "drug": ["drug_*"]},
                                     "batch": {"one": ["*_001"], "two": ["*_002"]}})
    r = CliRunner().invoke(fx.new_study_cli, [cfg, "--print"])
    assert r.exit_code == 0, r.output
    assert "# within: batch" in r.output and "conditions only inside each batch" in r.output


def test_features_lists_regions_with_coverage(tmp_path):
    cfg = _run_dir(tmp_path)
    config = yaml.safe_load(open(cfg))
    config["regions"] = {"Near": {"class": "IMM", "filters": ["IMM:OMM_dist<20"]},
                         "Nowhere": {"class": "IMM", "filters": ["IMM:OMM_dist>1000"]},
                         "Typo": {"class": "IMM", "filters": ["IMM:OMM_dst<20"]}}
    open(cfg, "w").write(yaml.safe_dump(config))
    r = CliRunner().invoke(fx.features_cli, [cfg])
    assert r.exit_code == 0, r.output
    near = next(line for line in r.output.splitlines() if line.strip().startswith("Near"))
    assert "IMM:OMM_dist<20" in near and 25 < float(near.split("%")[0].split()[-1]) < 42
    assert "0.0%" in r.output and "empty on 4 of 4 surfaces" in r.output
    assert "Did you mean `OMM_dist`?" in r.output


def test_new_study_without_clear_groups_drafts_a_class_comparison(tmp_path):
    cfg = _run_dir(tmp_path, tomos=("TS1", "TS2", "TS3"))
    r = CliRunner().invoke(fx.new_study_cli, [cfg])
    assert r.exit_code == 0, r.output
    config = yaml.safe_load(open(cfg).read())
    assert config["groups"] == {"condition": {"All": "*"}}
    (a,) = config["analyses"]
    assert resolve_subsets(a).kind == "paired"
    r = CliRunner().invoke(compare_batch_cli, [cfg, "--no-plots", "--reps", "100"])
    assert r.exit_code == 0, r.output


def test_new_study_refuses_to_overwrite_an_existing_study(tmp_path):
    cfg = _run_dir(tmp_path)
    assert CliRunner().invoke(fx.new_study_cli, [cfg]).exit_code == 0
    r = CliRunner().invoke(fx.new_study_cli, [cfg])
    assert r.exit_code != 0 and "already has" in r.output and "--print" in r.output


# --- report.txt ---

def test_report_reads_like_sentences(tmp_path):
    cfg = _run_dir(tmp_path, groups={"condition": {"Ctl": ["ctrl_*"], "Drug": ["drug_*"]}})
    config = yaml.safe_load(open(cfg))
    config["analyses"] = [{"name": "imm", "class": "IMM", "feature": "curvedness_VV"}]
    open(cfg, "w").write(yaml.safe_dump(config))
    r = CliRunner().invoke(compare_batch_cli, [cfg, "--no-plots", "--reps", "100"])
    assert r.exit_code == 0, r.output
    report = (tmp_path / "compare_batch" / "report.txt").read_text()
    assert "imm: curvedness_VV on IMM -- per-tomogram median" in report
    assert "  Ctl vs Drug: " in report and "; 2 vs 2 tomograms)" in report
    assert "Mann-Whitney p =" in report and "Holm-adjusted over 1" in report
    # 2 vs 2: the smallest exact two-sided Mann-Whitney p is 2 / C(4, 2) = 0.333.
    assert "With 2 vs 2 tomograms, the smallest possible Mann-Whitney p is 0.333" in report


def test_getting_started_example_config_is_valid():
    """The three-kinds-of-comparison block in docs/getting_started.md stays runnable."""
    import pathlib
    import re

    from surface_morphometrics.batch_compare import check_settings, validate_analyses
    doc = (pathlib.Path(__file__).parents[1] / "docs" / "getting_started.md").read_text()
    block = next(b for b in re.findall(r"```yaml\n(.*?)```", doc, re.S) if "regions:" in b)
    config = yaml.safe_load(block)
    assert check_settings({}, config["analyses"], regions=config["regions"]) == []
    analyses = expand_regions(config["analyses"], config["regions"])
    validate_analyses(analyses)
    assert [resolve_subsets(a).kind for a in analyses] == ["conditions", "paired", "paired"]
