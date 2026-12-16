"""build_lightweight_graph: the per-iteration graph refinement samples density from."""
import time

import numpy as np
import pytest

pytest.importorskip("pycurv")
gt = pytest.importorskip("graph_tool")
vtk = pytest.importorskip("vtk")
from vtk.util import numpy_support  # noqa: E402

from surface_morphometrics.refine_mesh import (build_lightweight_graph,  # noqa: E402
                                               recompute_normals)


def _sphere(resolution):
    src = vtk.vtkSphereSource()
    src.SetRadius(20.0)
    src.SetThetaResolution(resolution)
    src.SetPhiResolution(resolution)
    src.Update()
    return recompute_normals(src.GetOutput())


def test_lightweight_graph_matches_surface(tmp_path):
    surf = _sphere(40)
    path = build_lightweight_graph(surf, str(tmp_path / "s.lightweight.gt"))
    g = gt.load_graph(path)

    pts = numpy_support.vtk_to_numpy(surf.GetPoints().GetData())
    cells = numpy_support.vtk_to_numpy(surf.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    normals = numpy_support.vtk_to_numpy(surf.GetCellData().GetNormals())

    assert g.num_vertices() == surf.GetNumberOfCells()
    # VTK hands back float32; the graph stores the same values as float64, exactly as
    # the old row-by-row assignment did.
    np.testing.assert_array_equal(g.vp.xyz.get_2d_array([0, 1, 2]).T,
                                  pts[cells].mean(axis=1).astype(np.float64))
    np.testing.assert_array_equal(g.vp.n_v.get_2d_array([0, 1, 2]).T,
                                  normals.astype(np.float64))


def test_lightweight_graph_is_fast(tmp_path):
    # ~80k triangles, like a real OMM. Row-by-row assignment took minutes at this size.
    surf = _sphere(200)
    assert surf.GetNumberOfCells() > 70_000
    start = time.perf_counter()
    build_lightweight_graph(surf, str(tmp_path / "big.lightweight.gt"))
    assert time.perf_counter() - start < 10
