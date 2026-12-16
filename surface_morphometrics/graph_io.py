"""Shared writers for pycurv triangle graphs: the .gt graph, .vtp surface, and .csv table."""

import numpy as np
import pandas


def enable_numpy_bool_alias():
    """Restore the removed ``np.bool`` alias that pycurv/graph-tool still reference."""
    np.bool = bool


def export_csv(tg, csvname):
    """Export all properties in a triangle graph to a CSV with indices for quick visualization with other programs"""
    print(f"Exporting graph data to CSV {csvname}")
    df = pandas.DataFrame()
    vector_properties = []
    scalar_properties = []
    properties = tg.graph.vertex_properties.keys()
    
    ## defined scalar types from the graph-tool documentation
    scalars = ["bool", "int16_t", "int32_t", "int64_t", "unsigned long","double", "long double"]
    
    ## iterative over properties and classify them as scalars or vectors
    for property in properties:
        type = tg.graph.vertex_properties[property].value_type()
        if type in scalars:
            scalar_properties.append(property)
        elif type[:6] == "vector":
            vector_properties.append(property)
    print("Scalar Properties to save: ", scalar_properties)
    print("Vector Properties to save: ", vector_properties)
    for property in scalar_properties:
        df[property] = tg.get_vertex_property_array(property)
    for vector_property in vector_properties:
        x,y,z = tg.graph.vp[vector_property].get_2d_array([0,1,2])
        df[vector_property+"_x"] = x
        df[vector_property+"_y"] = y
        df[vector_property+"_z"] = z
    df.to_csv(csvname, index_label="index")


def save_graph_outputs(tg, gt=None, vtp=None, csv=None):
    """Write a TriangleGraph to any of: a .gt graph, a .vtp surface, a .csv table.

    Each argument is an output path; pass None to skip that output.
    """
    if gt is not None:
        tg.graph.save(gt)
    if vtp is not None:
        from pycurv import io
        io.save_vtp(tg.graph_to_triangle_poly(), vtp)
    if csv is not None:
        export_csv(tg, csv)
