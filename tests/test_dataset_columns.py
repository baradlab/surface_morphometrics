"""Dataset.load(columns=...): read and keep only the columns an analysis uses."""
import numpy as np
import pandas as pd
import pytest

from surface_morphometrics.dataset import Dataset, analysis_columns, read_surface_csv
from surface_morphometrics.surface_filters import parse_filters


def _write(tmp_path, n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"index": np.arange(n), "area": rng.random(n) + 0.1,
                       "curvedness_VV": rng.random(n), "OMM_dist": rng.random(n) * 50,
                       "thickness": np.where(rng.random(n) < 0.2, np.nan, rng.random(n)),
                       "component_number": rng.integers(1, 4, n)})
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    df.to_csv(work / "T1_IMM.AVV_rh9.csv", index=False)
    return df, str(work) + "/"


@pytest.mark.parametrize("cache", [False, True])
def test_projected_load_matches_full_load(tmp_path, cache):
    df, work = _write(tmp_path)
    ds = Dataset(work, ["IMM"], ["T1"], cache_dir=str(tmp_path / "c") + "/" if cache else None)
    part = ds.load("T1", "IMM", columns=["thickness", "area", "not_a_column"])
    assert set(part.columns) == {"thickness", "area"}
    for col in part.columns:
        np.testing.assert_allclose(part[col], df[col], rtol=0, atol=1e-12)
    # Asking for more adds to what is held; a full load then returns everything.
    more = ds.load("T1", "IMM", columns=["OMM_dist"])
    assert {"thickness", "area", "OMM_dist"} <= set(more.columns)
    full = ds.load("T1", "IMM")
    assert list(full.columns) == list(df.columns)
    if cache:   # the parquet cache holds the whole table, and serves projections
        ds2 = Dataset(work, ["IMM"], ["T1"], cache_dir=str(tmp_path / "c") + "/")
        assert list(ds2.load("T1", "IMM", columns=["area"]).columns) == ["area"]


def test_collect_feature_reads_only_what_it_needs(tmp_path):
    df, work = _write(tmp_path)
    ds = Dataset(work, ["IMM"], ["T1"])
    clauses = parse_filters(["OMM_dist>20"])
    records, _ = ds.collect_feature("curvedness_VV", filters=clauses)
    keep = (df.OMM_dist > 20).to_numpy()
    np.testing.assert_allclose(records[0][3], df.curvedness_VV.to_numpy()[keep])
    assert set(ds._cache[("T1", "IMM")].columns) == {"curvedness_VV", "area", "OMM_dist"}


def test_analysis_columns_scopes_filters_to_the_class():
    clauses = parse_filters(["IMM:OMM_dist>20", "OMM:ER_dist<10", "thickness>3"])
    assert analysis_columns("curvedness_VV", clauses, "IMM", "component_number") == [
        "curvedness_VV", "area", "OMM_dist", "thickness", "component_number"]


def test_read_surface_csv_matches_default_parser(tmp_path):
    df, work = _write(tmp_path)
    path = work + "T1_IMM.AVV_rh9.csv"
    a, b = pd.read_csv(path), read_surface_csv(path)
    assert list(a.columns) == list(b.columns)
    assert (a.dtypes == b.dtypes).all()
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=1e-12)
