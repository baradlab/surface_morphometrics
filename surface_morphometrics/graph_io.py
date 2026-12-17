"""Shared readers and writers for pycurv triangle graphs: the .gt graph, .vtp surface,
and .csv table.

Nothing here imports pycurv: the post-curvature steps only read and write the graph
pycurv produced, and importing pycurv costs ~4 s per command.
"""

import numpy as np
import pandas


def enable_numpy_bool_alias():
    """Restore the ``np.bool`` alias that pycurv/graph-tool reference, when it is missing.

    numpy 1.24-1.26 removed it; numpy 2 brought it back as ``np.bool_``, and overwriting
    that with Python's ``bool`` breaks numpy internals (e.g. ``np.testing``).
    """
    if not hasattr(np, "bool"):
        np.bool = bool


class SurfaceGraph:
    """Holds a loaded graph-tool graph as `.graph`, like pycurv's TriangleGraph.

    The analysis steps only use the graph itself, so they need not import pycurv.
    """

    def __init__(self, graph=None):
        self.graph = graph


def load_surface_graph(path):
    """Load a pycurv .gt triangle graph without importing pycurv."""
    from graph_tool import load_graph
    enable_numpy_bool_alias()
    return SurfaceGraph(load_graph(path))


def load_poly(path):
    """Read a .vtp surface as vtkPolyData (as pycurv's io.load_poly)."""
    import vtk
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(path)
    reader.Update()
    return reader.GetOutput()


def _graph_table(graph):
    """{column: array} for every scalar and 3-vector vertex property, as export_csv writes."""
    ## defined scalar types from the graph-tool documentation
    scalars = ["bool", "int16_t", "int32_t", "int64_t", "unsigned long", "double",
               "long double"]
    columns = {}
    vector_properties = []
    for name in graph.vertex_properties.keys():
        kind = graph.vertex_properties[name].value_type()
        if kind in scalars:
            columns[name] = np.asarray(graph.vp[name].get_array())
        elif kind[:6] == "vector":
            vector_properties.append(name)
    for name in vector_properties:
        x, y, z = graph.vp[name].get_2d_array([0, 1, 2])
        columns[name + "_x"], columns[name + "_y"], columns[name + "_z"] = x, y, z
    return columns


def export_csv(tg, csvname):
    """Export all properties in a triangle graph to a CSV with indices for quick visualization with other programs"""
    print(f"Exporting graph data to CSV {csvname}")
    # pandas writes floats with the shortest round-trip repr, so the CSV reads back
    # exactly (pyarrow's CSV writer is faster but drops digits on small values).
    pandas.DataFrame(_graph_table(tg.graph)).to_csv(csvname, index_label="index")


# graph-tool value type -> VTK array class for vector properties, as pycurv's
# TypesConverter maps them (scalars are always written as double, as pycurv does).
_VECTOR_VTK_TYPES = {"bool": "vtkIntArray", "int16_t": "vtkTypeInt16Array",
                     "int32_t": "vtkIntArray", "int64_t": "vtkTypeInt64Array",
                     "double": "vtkFloatArray"}


def triangle_poly(graph):
    """The graph's triangles as vtkPolyData, identical to pycurv's
    `TriangleGraph.graph_to_triangle_poly` but vectorized (~20x faster).

    Points are de-duplicated in first-seen order and stored as float32; every scalar
    vertex property becomes a double cell array and every vector property a cell array
    of pycurv's type, in the graph's property order.
    """
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    n = graph.num_vertices()
    if n == 0:
        print("The graph is empty!")
        return None
    corners = graph.vp.points
    xyz = np.array([corners[i] for i in range(n)], dtype=np.float64).reshape(-1, 3)
    uniq, first, inverse = np.unique(xyz, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")          # first-seen order, as pycurv
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    connectivity = rank[inverse.reshape(-1)]

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(uniq[order], dtype=np.float32),
                                deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * n + 1, 3, dtype=np.int64),
                                          deep=True),
                  numpy_to_vtkIdTypeArray(connectivity.astype(np.int64), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)

    for name in list(graph.vp.keys()):
        prop = graph.vp[name]
        kind = prop.value_type()
        if kind in ("string", "python::object") or name == "points":
            continue
        if kind[:6] != "vector":
            arr = numpy_to_vtk(np.asarray(prop.get_array(), dtype=np.float64), deep=True)
        else:
            inner = kind[7:-1]
            k = len(prop[graph.vertex(0)])
            values = prop.get_2d_array(list(range(k))).T
            arr = getattr(vtk, _VECTOR_VTK_TYPES.get(inner, "vtkDoubleArray"))()
            arr.SetNumberOfComponents(k)
            arr.DeepCopy(numpy_to_vtk(np.ascontiguousarray(
                values, dtype=_vtk_numpy_type(arr)), deep=True))
        arr.SetName(name)
        poly.GetCellData().AddArray(arr)
    return poly


def _vtk_numpy_type(vtk_array):
    from vtk.util.numpy_support import get_numpy_array_type
    return get_numpy_array_type(vtk_array.GetDataType())


def write_vtp(poly, path):
    """Write vtkPolyData to a .vtp file (the same writer settings as pycurv's save_vtp)."""
    import vtk
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(path)
    writer.SetInputData(poly)
    if writer.Write() != 1:
        raise IOError(f"Error writing the file {path}.")


def save_graph_outputs(tg, gt=None, vtp=None, csv=None):
    """Write a TriangleGraph to any of: a .gt graph, a .vtp surface, a .csv table.

    Each argument is an output path; pass None to skip that output.
    """
    if gt is not None:
        tg.graph.save(gt)
    if vtp is not None:
        write_vtp(triangle_poly(tg.graph), vtp)
    if csv is not None:
        export_csv(tg, csv)
