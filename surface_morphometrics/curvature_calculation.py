"""Curvature of a surface with pycurv.

`new_workflow` runs normal-vector voting and curvature estimation on a surface;
`extract_curvatures_after_new_workflow` writes the per-triangle curvature table. Adapted
from the PyCurv example applications by Maria Salfer (Max Planck Institute for
Biochemistry). The examples' PLY / VTK / NIfTI workflows and dataset-specific mains were
never used by this package and were removed in 2.0.0b7; see pycurv for them.
"""
import sys
import time
from os.path import isfile

import numpy as np
import pandas as pd
from graph_tool import load_graph
from scipy import ndimage

from pycurv import (
    pexceptions, normals_directions_and_curvature_estimation, run_gen_surface,
    TriangleGraph, curvature_estimation, MAX_DIST_SURF, THRESH_SIGMA1)
from pycurv import pycurv_io as io

__author__ = 'Maria Salfer'


def new_workflow(
        base_filename, seg_file, fold, pixel_size, radius_hit,
        methods=['VV'], page_curvature_formula=False, area2=True,
        label=1, filled_label=None, unfilled_mask=None, holes=0,
        remove_wrong_borders=True, min_component=100, only_normals=False,
        cores=6, runtimes='', suppress_vtk_warnings=True):
    """
    A script for running all processing steps to estimate membrane curvature.

    The three steps are: 1. signed surface generation, 2. surface cleaning using
    a graph, 3. curvature calculation using a graph generated from the clean
    surface.

    It was written for Javier's data. Segmentation is not split into regions.
    Second pass, consisting of normals and curvature calculations, can run in
    parallel on multiple cores (for RVV and AVV, but not for SSVV).

    Args:
        base_filename (str): base file name for saving the output files
        seg_file (str): membrane segmentation mask, pass '' if surface exists
        fold (str): path where the input membrane segmentation is and where the
            output will be written
        pixel_size (float): pixel size in nanometer of the segmentation
        radius_hit (float): radius in length unit of the graph, e.g. nanometers;
            it should be chosen to correspond to radius of smallest features of
            interest on the surface
        methods (list, optional): all methods to run in the second pass ('VV'
            and 'SSVV' are possible, default is 'VV')
        page_curvature_formula (boolean, optional): if True (default False),
            normal curvature formula from Page et al. is used in VV (see
            collect_curvature_votes)
        area2 (boolean, optional): if True (default), votes are weighted by
            triangle area also in the second step (principle directions and
            curvatures estimation)
        label (int, optional): label to be considered in the membrane mask
            (default 1)
        filled_label (int, optional): if the membrane mask was filled with this
            label (default None), complementing it to a compartment
            segmentation, a better surface generation will be used (with a
            slight smoothing; holes are closed automatically by the filling)
        unfilled_mask (numpy.ndarray, optional): if given (default None), apply
            this mask on the extracted surface using a membrane segmentation,
            instead of the segmentation itself; not used if filled_label is
            given
        holes (int, optional): if > 0, small holes in the membrane segmentation
            are closed with a cube of that size in pixels before curvature
            estimation (default 0); not used if filled_label is given
        remove_wrong_borders (boolean, optional): if True (default), wrong
            artefact surface borders will be removed
        min_component (int, optional): if > 0 (default 100), small
            disconnected surface components having triangles within this number
            will be removed
        only_normals (boolean, optional): if True (default False), only normals
            are estimated, without principal directions and curvatures, only the
            graph with the orientations class, normals or tangents is returned.
        cores (int, optional): number of cores to run VV in parallel (default 6)
        runtimes (str, optional): if given, runtimes and some parameters are
            added to this file (default '')
        suppress_vtk_warnings (boolean, optional): if True (default), VTK
            warnings from curvature calculation are suppressed

    Returns:
        None
    """
    log_file = '{}{}.{}_rh{}.log'.format(
                fold, base_filename, methods[0], radius_hit)
    sys.stdout = open(log_file, 'w')

    if suppress_vtk_warnings:
        print("VTK curvature warnings are suppressed. Set "
              "suppress_vtk_warnings=False to see them.", file=sys.stderr)

    t_begin = time.time()

    surf_file = base_filename + ".surface.vtp"
    if not isfile(fold + surf_file):
        if seg_file == '' or not isfile(fold + seg_file):
            raise pexceptions.PySegInputError(
                expr="new_workflow",
                msg="The segmentation file not given or not found")

        seg = io.load_tomo(fold + seg_file)
        assert(isinstance(seg, np.ndarray))
        data_type = seg.dtype

        if filled_label is not None:  # if lumen segmentation given:
            # Surface generation with compartment segmentation using Marching
            # Cubes algorithm and applying the mask of membrane segmentation.
            print("Generating surface (Marching Cubes)...", file=sys.stderr)
            print("\nMaking membrane and compartment binary segmentations...")
            binary_seg = (seg == label).astype(data_type)
            if not np.any(binary_seg):
                raise pexceptions.PySegInputError(
                    expr="new_workflow",
                    msg="Label not found in the segmentation!")
            # Combine the membrane and lumen segmentations into the compartment
            # (filled) segmentation:
            filled_binary_seg = np.logical_or(
                seg == label, seg == filled_label).astype(data_type)
            print("\nGenerating a surface...")
            surf = run_gen_surface(
                filled_binary_seg, fold + base_filename, lbl=1,
                other_mask=binary_seg, isosurface=True, sg=1, thr=THRESH_SIGMA1)
            # Write the resulting binary segmentations into a file:
            filled_binary_seg_file = "{}{}.filled_binary_seg.mrc".format(
                fold, base_filename)
            io.save_numpy(filled_binary_seg, filled_binary_seg_file)
            binary_seg_file = "{}{}.binary_seg.mrc".format(fold, base_filename)
            io.save_numpy(binary_seg, binary_seg_file)

        else:  # Surface generation with Hoppe's algorithm and applying the mask
            # of membrane segmentation.
            print("Generating surface (Hoppe)...", file=sys.stderr)
            print("\nMaking the segmentation binary...")
            binary_seg = (seg == label).astype(data_type)
            if not np.any(binary_seg):
                raise pexceptions.PySegInputError(
                    expr="new_workflow",
                    msg="Label not found in the segmentation!")
            if holes > 0:  # close (reduce) holes in the segmentation
                cube_size = abs(holes)
                cube = np.ones((cube_size, cube_size, cube_size))
                print("\nReducing holes in the segmentation...")
                binary_seg = ndimage.binary_closing(
                    binary_seg, structure=cube, iterations=1).astype(data_type)
            # Write the resulting binary segmentation into a file:
            binary_seg_file = "{}{}.binary_seg.mrc".format(
                fold, base_filename)
            io.save_numpy(binary_seg, binary_seg_file)
            print("\nGenerating a surface from the binary segmentation...")
            surf = run_gen_surface(binary_seg, fold + base_filename, lbl=1,
                                   other_mask=unfilled_mask)
    else:
        print('Reading in existing surface...', file=sys.stderr)
        print('\nReading in the surface from file...')
        surf = io.load_poly(fold + surf_file)

    clean_graph_file = '{}.scaled_cleaned.gt'.format(base_filename)
    clean_surf_file = '{}.scaled_cleaned.vtp'.format(base_filename)
    if not isfile(fold + clean_graph_file) or not isfile(fold + clean_surf_file):
        print('Building triangle graph and computing VTK curvatures...',
              file=sys.stderr)
        print('\nBuilding a triangle graph from the surface...')
        tg = TriangleGraph()
        scale = (pixel_size, pixel_size, pixel_size)
        tg.build_graph_from_vtk_surface(
            surf, scale, suppress_vtk_warnings=suppress_vtk_warnings)
        if tg.graph.num_vertices() == 0:
            raise pexceptions.PySegInputError(
                expr="new_workflow", msg="The graph is empty!")
        print('The graph has {} vertices and {} edges'.format(
            tg.graph.num_vertices(), tg.graph.num_edges()))

        # Remove the wrong borders (surface generation artefact)
        if remove_wrong_borders:
            print('Removing wrong surface borders...', file=sys.stderr)
            b = MAX_DIST_SURF  # "padding" from masking in surface generation
            print('\nFinding triangles that are {} pixels to surface borders...'
                  .format(b))
            tg.find_vertices_near_border(b * pixel_size, purge=True)
            print('The graph has {} vertices and {} edges'.format(
                tg.graph.num_vertices(), tg.graph.num_edges()))

        # Filter out possibly occurring small disconnected fragments
        if min_component > 0:
            print('Filtering small disconnected components...', file=sys.stderr)
            print('\nFinding small connected components of the graph...')
            tg.find_small_connected_components(
                threshold=min_component, purge=True, verbose=True)
            print('The graph has {} vertices and {} edges'.format(
                tg.graph.num_vertices(), tg.graph.num_edges()))
            if tg.graph.num_vertices() == 0:
                raise pexceptions.PySegInputError(
                    expr="new_workflow",
                    msg="The graph is empty after filtering small components! "
                        "The surface may be too small or entirely below the "
                        "min_component threshold ({}).".format(min_component))

        # Saving the scaled (and cleaned) graph and surface:
        print('Saving cleaned graph and surface...', file=sys.stderr)
        tg.graph.save(fold + clean_graph_file)
        surf_clean = tg.graph_to_triangle_poly()
        io.save_vtp(surf_clean, fold + clean_surf_file)
    else:
        print('Reading in existing cleaned graph and surface...',
              file=sys.stderr)
        print('\nReading in the cleaned graph and surface from files...')
        surf_clean = io.load_poly(fold + clean_surf_file)
        tg = TriangleGraph()
        tg.graph = load_graph(fold + clean_graph_file)

    t_end = time.time()
    duration = t_end - t_begin
    minutes, seconds = divmod(duration, 60)
    print('Surface and graph generation (and cleaning) took: {} min {} s'
          .format(minutes, seconds))

    # Running the modified Normal Vector Voting algorithms:
    print('Running Normal Vector Voting (methods: {})...'.format(
        ', '.join(methods)), file=sys.stderr)
    gt_file1 = '{}{}.NVV_rh{}.gt'.format(fold, base_filename, radius_hit)
    method_tg_surf_dict = {}
    if not isfile(gt_file1):
        if runtimes != '':
            with open(runtimes, 'w') as f:
                f.write("num_v;radius_hit;g_max;avg_num_neighbors;cores;"
                        "duration1;method;duration2\n")
        method_tg_surf_dict = normals_directions_and_curvature_estimation(
            tg, radius_hit, methods=methods, full_dist_map=False,
            graph_file=gt_file1, page_curvature_formula=page_curvature_formula,
            area2=area2, only_normals=only_normals, poly_surf=surf_clean,
            cores=cores, runtimes=runtimes)
    elif only_normals is False:
        if runtimes != '':
            with open(runtimes, 'w') as f:
                f.write("method;duration2\n")
        for method in methods:
            tg_curv, surface_curv = curvature_estimation(
                radius_hit, graph_file=gt_file1, method=method,
                page_curvature_formula=page_curvature_formula, area2=area2,
                poly_surf=surf_clean, cores=cores, runtimes=runtimes)
            method_tg_surf_dict[method] = (tg_curv, surface_curv)

    if only_normals is False:  # Saving the output (graph and surface objects)
        # for later filtering or inspection in ParaView:
        print('Saving output files...', file=sys.stderr)
        for method in list(method_tg_surf_dict.keys()):
            (tg, surf) = method_tg_surf_dict[method]
            if method == 'VV':
                if page_curvature_formula and (area2 is False):
                    method = 'NVV'
                elif page_curvature_formula is False:
                    if area2 is False:
                        method = 'RVV'
                    else:
                        method = 'AVV'

            gt_file = '{}{}.{}_rh{}.gt'.format(
                fold, base_filename, method, radius_hit)
            tg.graph.save(gt_file)
            surf_file = '{}{}.{}_rh{}.vtp'.format(
                fold, base_filename, method, radius_hit)
            io.save_vtp(surf, surf_file)


def extract_curvatures_after_new_workflow(
        fold, base_filename, radius_hit, methods=['VV'],
        page_curvature_formula=False, area2=True,
        exclude_borders=0, categorize_shape_index=False, regions=1):
    """
    Extracts curvature information from a .gt file generated by new_workflow
    into a .csv file. Optionally, values near surface borders can be excluded
    and shape index can be categorized.

    Args:
        fold (str): path where the input membrane segmentation is and where the
            output will be written
        base_filename (str): base file name for saving the output files
        radius_hit (float): radius in length unit of the graph, here nanometers;
            it should be chosen to correspond to radius of smallest features of
            interest on the surface
        methods (list, optional): all methods to run in the second pass ('VV'
            and 'SSVV' are possible, default is 'VV')
        page_curvature_formula (boolean, optional): if True (default False),
            normal curvature formula from Page et al. is used in VV (see
            collect_curvature_votes)
        area2 (boolean, optional): if True (default), votes are weighted by
            triangle area also in the second step (principle directions and
            curvatures estimation)
        exclude_borders (int, optional): if > 0, triangles within this distance
            from borders in dist and corresponding values will be excluded from
            the output files (graph .gt, surface.vtp file and .csv), iteratively
            starting from 0 until maximally this distance (integer by integer)
        categorize_shape_index (boolean, optional): if True (default False),
            shape index categories will be added to the input graph .gt and
            surface .vtp files as well as the output .csv file
        regions (int, optional): if > 1, extracts from all region files
            (numerated from 1 until this number before the extension) to one CSV
            without creating VTP and GT files, if exclude_borders > 0.

    Returns:
        None
    """
    log_file = '{}{}.{}_rh{}.log'.format(
                fold, base_filename, methods[0], radius_hit)
    sys.stdout = open(log_file, 'a')

    for method in methods:
        if method == 'VV':
            if page_curvature_formula and (area2 is False):
                method = 'NVV'
            elif page_curvature_formula is False:
                if area2 is False:
                    method = 'RVV'
                else:
                    method = 'AVV'
        print("Method: {}".format(method))
        # input graph and surface files
        gt_infile = '{}{}.{}_rh{}.gt'.format(
            fold, base_filename, method, radius_hit)
        vtp_infile = '{}{}.{}_rh{}.vtp'.format(
            fold, base_filename, method, radius_hit)
        # output csv, gt and vtp files (without excluding borders)
        csv_outfile = '{}{}.{}_rh{}.csv'.format(
            fold, base_filename, method, radius_hit)
        if categorize_shape_index:  # overwrite the input files
            gt_outfile = gt_infile
            vtp_outfile = vtp_infile
        else:
            gt_outfile = None
            vtp_outfile = None
        for dist in range(exclude_borders + 1):
            print("\nExtracting curvatures without {} nm from border".format(
                dist))
            if dist > 0:
                eb = "_excluding{}borders".format(dist)
                csv_outfile = '{}{}.{}_rh{}{}.csv'.format(
                    fold, base_filename, method, radius_hit, eb)
                if regions == 1:  # not for multiple regions
                    gt_outfile = '{}{}.{}_rh{}{}.gt'.format(
                        fold, base_filename, method, radius_hit, eb)
                    vtp_outfile = '{}{}.{}_rh{}{}.vtp'.format(
                        fold, base_filename, method, radius_hit, eb)

            if regions == 1:  # normal case
                # Create TriangleGraph object and load the graph file
                tg = TriangleGraph()
                tg.graph = load_graph(gt_infile)

                _extract_curvatures_from_graph(
                    tg, csv_outfile, dist, gt_outfile, vtp_outfile,
                    categorize_shape_index=categorize_shape_index)
            else:  # if multiple regions
                csv_region_outfiles = []
                for i in range(1, regions + 1):
                    print("\nRegion {}:".format(i))
                    # correct in/output files for multiple regions
                    gt_region_infile = gt_infile.replace(
                        base_filename, base_filename+str(i))
                    csv_region_outfile = csv_outfile.replace(
                        base_filename, base_filename+str(i))
                    csv_region_outfiles.append(csv_region_outfile)
                    gt_region_outfile = gt_outfile.replace(
                        base_filename, base_filename + str(i))
                    vtp_region_outfile = vtp_outfile.replace(
                        base_filename, base_filename + str(i))

                    # Create TriangleGraph object and load the graph file
                    tg = TriangleGraph()
                    tg.graph = load_graph(gt_region_infile)

                    _extract_curvatures_from_graph(
                        tg, csv_region_outfile, dist,
                        gt_region_outfile, vtp_region_outfile,
                        categorize_shape_index=categorize_shape_index, region=i)

                # join the region CSV files to one
                combined_df = pd.concat(
                    [pd.read_csv(f) for f in csv_region_outfiles])
                combined_df.to_csv(csv_outfile, index=False)


def _extract_curvatures_from_graph(
        sg, csv_file, exclude_borders, gt_file, vtp_file,
        categorize_shape_index, region=0):
    # If don't want to include curvatures near borders, filter out those
    if exclude_borders > 0 and sg.__class__.__name__ == "TriangleGraph":
        sg.find_vertices_near_border(exclude_borders, purge=True)

    # List of shape class labels of all vertices for the csv file:
    shape_index_class = []
    if categorize_shape_index:
        # Add a new property: categorical shape index (one value for class)
        sg.graph.vp.shape_index_cat = sg.graph.new_vertex_property("float")
        for v in sg.graph.vertices():
            si_v = sg.graph.vp.shape_index_VV[v]
            si_cat_v, si_class_v = _shape_index_classifier(si_v)
            sg.graph.vp.shape_index_cat[v] = si_cat_v
            shape_index_class.append(si_class_v)

    # Saving the changes into graph and surface files, if specified:
    if gt_file is not None:
        sg.graph.save(gt_file)
    if vtp_file is not None:
        # Transforming the resulting graph to a surface with triangles:
        surf = sg.graph_to_triangle_poly()
        io.save_vtp(surf, vtp_file)

    # Getting estimated principal curvatures from the output graph:
    kappa_1 = sg.get_vertex_property_array("kappa_1")
    kappa_2 = sg.get_vertex_property_array("kappa_2")
    gauss_curvature = sg.get_vertex_property_array("gauss_curvature_VV")
    mean_curvature = sg.get_vertex_property_array("mean_curvature_VV")
    shape_index = sg.get_vertex_property_array("shape_index_VV")
    curvedness = sg.get_vertex_property_array("curvedness_VV")

    # Writing all the curvature values and errors into a csv file:
    df = pd.DataFrame()
    if region > 0:  # add a column with region number
        df["region"] = [region for i in range(len(kappa_1))]
    df["kappa1"] = kappa_1
    df["kappa2"] = kappa_2
    df["gauss_curvature"] = gauss_curvature
    df["mean_curvature"] = mean_curvature
    df["shape_index"] = shape_index
    if categorize_shape_index:  # want the shape class labels
        df["shape_index_class"] = shape_index_class
    df["curvedness"] = curvedness
    if sg.__class__.__name__ == "TriangleGraph":
        triangle_areas = sg.get_vertex_property_array("area")
        df["triangleAreas"] = triangle_areas
    df.to_csv(csv_file, sep=';')


def _shape_index_classifier(x):
    """
    Maps shape index value to the representative (middle) value of each shape
    class and the class label.

    Args:
        x (float): shape index value, should be in range [-1, 1]

    Returns:
        A tuple of the representative (middle) value of each shape class and
        the class label, e.g. 0, 'Saddle' for values in range [-1/8, +1/8)
    """
    if x < -1:
        return None, None
    elif -1 <= x < -7/8.0:
        return -1, 'Spherical cup'
    elif -7/8.0 <= x < -5/8.0:
        return -0.75, 'Trough'
    elif -5/8.0 <= x < -3/8.0:
        return -0.5, 'Rut'
    elif -3/8.0 <= x < -1/8.0:
        return -0.25, 'Saddle rut'
    elif -1/8.0 <= x < 1/8.0:
        return 0, 'Saddle'
    elif 1/8.0 <= x < 3/8.0:
        return 0.25, 'Saddle ridge'
    elif 3/8.0 <= x < 5/8.0:
        return 0.5, 'Ridge'
    elif 5/8.0 <= x < 7/8.0:
        return 0.75, 'Dome'
    elif 7/8.0 <= x <= 1:
        return 1, 'Spherical cap'
    else:  # x > 1
        return None, None
