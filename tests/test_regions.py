"""Named regions: a class plus filters, defined once under `regions:` and used by name."""
import pandas as pd
import pytest
from test_subsets import SUBCOMPARTMENTS, _run, _write

from surface_morphometrics.batch_compare import (check_regions, check_settings,
                                                 expand_regions, resolve_subsets)

REGIONS = {"IBM": {"class": "IMM", "filters": ["IMM:OMM_dist<19"]},
           "Junction": {"class": "IMM", "filters": ["IMM:OMM_dist>19", "IMM:OMM_dist<40"]},
           "Crista": {"class": "IMM", "filters": ["IMM:OMM_dist>40"]},
           "OMM": {"class": "OMM"}}


# --- expansion ---

def test_region_on_an_analysis_sets_class_and_prepends_its_filters():
    (a,) = expand_regions([{"name": "a", "feature": "f", "region": "Crista",
                            "filters": ["IMM:self_id_min!=-1"]}], REGIONS)
    assert "region" not in a and a["class"] == "IMM"
    assert a["filters"] == ["IMM:OMM_dist>40", "IMM:self_id_min!=-1"]   # added, not replaced
    assert resolve_subsets(a).kind == "conditions"


def test_list_of_region_names_becomes_paired_subsets():
    (a,) = expand_regions([{"name": "a", "feature": "f", "condition": "Ctl",
                            "subsets": ["IBM", "Crista"]}], REGIONS)
    plan = resolve_subsets(a)
    assert plan.kind == "paired" and plan.names() == ["IBM", "Crista"]
    assert plan.subsets[1] == {"name": "Crista", "class": "IMM", "condition": "Ctl",
                               "filters": ["IMM:OMM_dist>40"]}


def test_mapping_form_mixes_regions_and_inline_subsets():
    (a,) = expand_regions([{"name": "a", "feature": "f", "condition": "Ctl", "subsets": {
        "Tips": {"region": "Crista", "filters": ["IMM:curvedness_VV>0.1"]},
        "Outer": {"class": "OMM"}}}], REGIONS)
    plan = resolve_subsets(a)
    assert plan.subsets[0]["filters"] == ["IMM:OMM_dist>40", "IMM:curvedness_VV>0.1"]
    assert plan.subsets[1]["class"] == "OMM" and plan.kind == "paired"


def test_expansion_leaves_the_input_untouched():
    raw = [{"name": "a", "feature": "f", "region": "Crista"}]
    expand_regions(raw, REGIONS)
    assert raw == [{"name": "a", "feature": "f", "region": "Crista"}]


@pytest.mark.parametrize("analysis, msg", [
    ({"region": "Cristae"}, "no region named `Cristae`. Did you mean `Crista`?"),
    ({"region": "Crista", "class": "IMM"}, "either `region` or `class`"),
    ({"subsets": ["IBM", "Cristae"]}, "Did you mean `Crista`"),
    ({"subsets": ["IBM", "IBM"]}, "names a region twice"),
    ({"subsets": ["IBM", {"class": "OMM"}]}, "Use the mapping form"),
    ({"subsets": {"A": {"region": "IBM", "class": "OMM"}, "B": {"region": "Crista"}}},
     "either `region` or `class`"),
    ({"compare": "classes", "classes": ["OMM", "IMM"], "region": "IBM"},
     "cannot be used with `compare: classes`"),
])
def test_bad_region_references_explain_themselves(analysis, msg):
    with pytest.raises(ValueError, match=msg.replace("(", r"\(").replace("?", r"\?")
                       .replace("`", "`")):
        expand_regions([dict({"name": "a", "feature": "f"}, **analysis)], REGIONS)


def test_region_list_without_a_regions_block_says_so():
    with pytest.raises(ValueError, match="no `regions:` block"):
        expand_regions([{"name": "a", "feature": "f", "subsets": ["IBM", "Crista"]}], None)


@pytest.mark.parametrize("regions, msg", [
    ({"X": {"filters": ["IMM:OMM_dist<19"]}}, "region `X` has no `class`"),
    ({"X": {"class": "IMM", "condition": "Ctl"}}, "choose the condition in each analysis"),
    ({"X": {"class": "IMM", "filter": ["a<1"]}}, "Did you mean `filters`?"),
    ({"X": "IMM"}, "must be a mapping"),
    (["IMM"], "must map names"),
])
def test_bad_regions_block_is_reported(regions, msg):
    problems = check_regions(regions)
    assert any(msg in p for p in problems), problems


def test_check_settings_accepts_region_keys():
    assert check_settings({}, [{"name": "a", "feature": "f", "region": "IBM"},
                               {"name": "b", "feature": "f", "subsets": ["IBM", "Crista"],
                                "region": "IBM"}], regions=REGIONS) == []


# --- end to end ---

def test_regions_give_identical_numbers_to_inline_subsets(tmp_path):
    named = {"name": "named", "feature": "curvedness_VV", "condition": "Ctl",
             "subsets": ["IBM", "Junction", "Crista"], "reference": "IBM"}
    inline = dict(SUBCOMPARTMENTS, name="inline")
    r = _run(_write(tmp_path, [named, inline], regions=REGIONS))
    assert r.exit_code == 0, r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    a = t[t["analysis"] == "named"].drop(columns="analysis").reset_index(drop=True)
    b = t[t["analysis"] == "inline"].drop(columns="analysis").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert list(a["subset_a"].unique()) == ["IBM"]
    report = (tmp_path / "compare_batch" / "report.txt").read_text()
    assert "IBM vs Crista" in report


def test_region_in_a_condition_analysis(tmp_path):
    r = _run(_write(tmp_path, [{"name": "crista", "feature": "curvedness_VV",
                                "region": "Crista"}], regions=REGIONS))
    assert r.exit_code == 0, r.output
    t = pd.read_csv(tmp_path / "compare_batch" / "tests.csv")
    assert set(t["filter"].dropna()) == {"IMM:OMM_dist>40"} and set(t["class"].dropna()) == {"IMM"}


def test_region_typo_against_the_data_names_the_region(tmp_path):
    regions = dict(REGIONS, Crista={"class": "IMM", "filters": ["IMM:OMM_dst>40"]})
    r = _run(_write(tmp_path, [{"name": "crista", "feature": "curvedness_VV",
                                "region": "Crista"}], regions=regions))
    assert r.exit_code != 0
    assert "region `Crista`: filter `IMM:OMM_dst>40` uses `OMM_dst`" in r.output
    assert "Did you mean `OMM_dist`?" in r.output


def test_unknown_region_name_stops_the_run(tmp_path):
    r = _run(_write(tmp_path, [{"name": "a", "feature": "curvedness_VV",
                                "subsets": ["IBM", "Cristae"]}], regions=REGIONS))
    assert r.exit_code != 0 and "no region named `Cristae`" in r.output
