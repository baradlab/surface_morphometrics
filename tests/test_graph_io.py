"""graph_io's surface writer and loader must match pycurv's output exactly."""

import numpy as np
import pytest

pytest.importorskip("graph_tool")
vtk = pytest.importorskip("vtk")
pycurv = pytest.importorskip("pycurv")

from vtk.util.numpy_support import vtk_to_numpy  # noqa: E402

from surface_morphometrics import graph_io  # noqa: E402


@pytest.fixture(scope="module")
def triangle_graph():
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(20.0)
    sphere.SetThetaResolution(24)
    sphere.SetPhiResolution(16)
    sphere.Update()
    tg = pycurv.TriangleGraph()
    tg.build_graph_from_vtk_surface(sphere.GetOutput())
    g = tg.graph
    n = g.num_vertices()
    rng = np.random.default_rng(0)
    values = rng.normal(size=n)
    values[::7] = np.nan
    for name, kind, data in [("double_prop", "double", values),
                             ("int_prop", "int", rng.integers(-5, 5, n)),
                             ("bool_prop", "bool", rng.random(n) < 0.5)]:
        prop = g.new_vertex_property(kind)
        prop.a = data
        g.vp[name] = prop
    vec = g.new_vertex_property("vector<double>")
    vec.set_2d_array(rng.normal(size=(3, n)))
    g.vp["vector_prop"] = vec
    label = g.new_vertex_property("string")
    g.vp["skipped_string"] = label
    return tg


def _cell_arrays(poly):
    data = poly.GetCellData()
    return {data.GetArrayName(i): data.GetArray(i) for i in range(data.GetNumberOfArrays())}


def test_triangle_poly_matches_pycurv(triangle_graph):
    expected = triangle_graph.graph_to_triangle_poly()
    actual = graph_io.triangle_poly(triangle_graph.graph)

    exp_pts = vtk_to_numpy(expected.GetPoints().GetData())
    act_pts = vtk_to_numpy(actual.GetPoints().GetData())
    assert act_pts.dtype == exp_pts.dtype
    np.testing.assert_array_equal(act_pts, exp_pts)
    np.testing.assert_array_equal(vtk_to_numpy(actual.GetPolys().GetConnectivityArray()),
                                  vtk_to_numpy(expected.GetPolys().GetConnectivityArray()))
    np.testing.assert_array_equal(vtk_to_numpy(actual.GetPolys().GetOffsetsArray()),
                                  vtk_to_numpy(expected.GetPolys().GetOffsetsArray()))

    exp_arrays, act_arrays = _cell_arrays(expected), _cell_arrays(actual)
    assert list(act_arrays) == list(exp_arrays)
    assert "skipped_string" not in act_arrays and "points" not in act_arrays
    for name, exp in exp_arrays.items():
        act = act_arrays[name]
        assert act.GetDataType() == exp.GetDataType(), name
        assert act.GetNumberOfComponents() == exp.GetNumberOfComponents(), name
        np.testing.assert_array_equal(vtk_to_numpy(act), vtk_to_numpy(exp), err_msg=name)


def test_save_and_reload_without_pycurv(triangle_graph, tmp_path):
    base = tmp_path / "surface"
    graph_io.save_graph_outputs(triangle_graph, gt=f"{base}.gt", vtp=f"{base}.vtp",
                                csv=f"{base}.csv")
    reloaded = graph_io.load_surface_graph(f"{base}.gt")
    assert reloaded.graph.num_vertices() == triangle_graph.graph.num_vertices()
    np.testing.assert_array_equal(np.asarray(reloaded.graph.vp["double_prop"].a),
                                  np.asarray(triangle_graph.graph.vp["double_prop"].a))

    poly = graph_io.load_poly(f"{base}.vtp")
    assert poly.GetNumberOfCells() == triangle_graph.graph.num_vertices()

    import pandas as pd
    table = pd.read_csv(f"{base}.csv", float_precision="round_trip")
    assert list(table.columns[:1]) == ["index"]
    np.testing.assert_array_equal(table["double_prop"].to_numpy(),
                                  np.asarray(triangle_graph.graph.vp["double_prop"].a))
    assert {"vector_prop_x", "vector_prop_y", "vector_prop_z"} <= set(table.columns)
