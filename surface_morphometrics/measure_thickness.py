"""
Membrane thickness measurement for surface morphometrics pipeline.

Analyze density sampling CSV files to measure membrane thickness by fitting
dual gaussians to density profiles. Writes per-triangle thickness back into the
surface graph/.vtp/.csv in place, and generates summary statistics and plots.

Pipeline Citation: Barad BA*, Medina M*, Fuentes D, Wiseman RL, Grotjahn DA.
Quantifying organellar ultrastructure in cryo-electron tomography using a surface morphometrics pipeline.
J Cell Biol 2023.

Thickness Citation: Medina M, Chang Y-T, Rahmani H, Frank M, Khan Z, Fuentes D, Heberle FA, Waxham MN,
Barad BA, Grotjahn DA. Surface Morphometrics reveals local membrane thickness variation in organellar
subcompartments. J Cell Biol 2025.
"""

import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import scipy.stats as stats
from glob import glob
from pathlib import Path
import os
import click

from .config_utils import load_config
from .parallel import run_chunks

from .morphometrics_stats import histogram

def monogaussian(x, h, c, w):
    """Single Gaussian of height h, center c, and width (sigma) w."""
    return h*np.exp(-(x-c)**2/(2*w**2))

def dual_gaussian(x, h1, c1, w1, h2, c2, w2, o):
    """Sum of two Gaussians plus offset o; params (h, c, w) per peak."""
    return monogaussian(x,h1,c1,w1)+monogaussian(x,h2,c2,w2)+o

from ._thickness_worker import (init_worker, fit_triangle_chunk, radius_neighbors,
                                global_profile, neighborhood_profile, fit_global_bilayer)


def _global_fit(values, x, force=False):
    """Fit the whole-surface average density profile to a bilayer, once.

    Returns ``(fit, prior, forced)``. ``fit`` (a BilayerFit, or None) is also what the
    surface-average width and plot report. ``prior`` is ``(c1, w, c2, w)`` to seed the
    per-triangle fits and enable their recovery tier (so locally merged triangles on a
    clearly-bilayer surface can still be measured), or ``None``. The same acceptance
    rule decides both: only an accepted "resolved" fit is a prior and a reported width.

    With ``force=True``, a surface average that shows a single merged (flat-topped)
    peak is fitted as a bilayer anyway and, if it passes the forced checks (good R^2,
    a separation clear of the floor, comparable leaflet amplitudes), becomes the prior;
    ``forced`` is then True and its width is still not reported. Thicknesses measured
    with it are lower-confidence: when the leaflets are merged, separation trades off
    against leaflet width, so the value leans on the fit model more than on resolved
    density. (A merged average is always fitted, so the plot shows the attempt.)
    """
    profile = global_profile(values, x)
    fit = fit_global_bilayer(profile, x, force=True)
    if fit is None or not fit.accepted or (fit.tier == "forced" and not force):
        return fit, None, False
    return fit, fit.as_prior(profile, x), fit.tier == "forced"


def _global_bilayer_prior(thickness_set, x, force=False):
    """``(prior, forced)`` of :func:`_global_fit` for a sampling table."""
    _, prior, forced = _global_fit(np.asarray(thickness_set), x, force)
    return prior, forced


def split_half_neighbors(distances, neighbor_indices, rows, half_labels):
    """Neighbor tables for two disjoint halves of each sampled triangle's neighborhood.

    `distances` / `neighbor_indices` are cKDTree.query outputs (missing neighbors have
    distance inf and index n). `rows` selects the sampled triangles; `half_labels` (n,)
    assigns every triangle of the surface to half 0 or 1 once, so the two halves of
    every neighborhood are disjoint sets of density profiles. Returns
    (dist_a, idx_a, dist_b, idx_b) restricted to `rows`, with the other half's
    neighbors masked to inf -- directly usable by the thickness fit workers.
    """
    d = distances[rows]
    idx = neighbor_indices[rows]
    n = len(half_labels)
    valid = np.isfinite(d) & (idx < n)
    half = np.where(valid, half_labels[np.minimum(idx, n - 1)], -1)
    dist_a = np.where(half == 0, d, np.inf)
    dist_b = np.where(half == 1, d, np.inf)
    return dist_a, idx, dist_b, idx


def split_half_noise(est_a, est_b, full_values, full_weights=None):
    """Measurement-noise variance of a neighborhood fit from two half-neighborhood fits.

    Each half averages ~half the profiles, so its noise variance is ~2x the full fit's;
    the two halves are independent, so var(A - B) = 4 * noise_var(full). Returns a dict
    with the classical and a MAD-based robust estimate (fits throw occasional outliers),
    the field's total (area-weighted) variance, and the reliability
    1 - noise_var / total_var -- the fraction of the field's variance that is signal.

    Caveats: density profiles of adjacent triangles sample overlapping voxels, so the
    halves are not perfectly independent and the noise is somewhat underestimated; only
    triangles where both halves (and the full fit) succeeded contribute.
    """
    a, b = np.asarray(est_a, dtype=float), np.asarray(est_b, dtype=float)
    both = np.isfinite(a) & np.isfinite(b)
    diff = a[both] - b[both]
    full = np.asarray(full_values, dtype=float)
    w = np.ones_like(full) if full_weights is None else np.asarray(full_weights, dtype=float)
    fm = np.isfinite(full) & np.isfinite(w) & (w > 0)
    out = {"n_sampled": int(len(a)), "n_both": int(both.sum()),
           "noise_var": np.nan, "noise_var_robust": np.nan, "total_var": np.nan,
           "reliability": np.nan, "reliability_robust": np.nan}
    if fm.sum() > 1:
        mu = np.average(full[fm], weights=w[fm])
        out["total_var"] = float(np.average((full[fm] - mu) ** 2, weights=w[fm]))
    if len(diff) >= 10:
        out["noise_var"] = float(np.var(diff, ddof=1) / 4.0)
        mad = np.median(np.abs(diff - np.median(diff)))
        out["noise_var_robust"] = float((1.4826 * mad) ** 2 / 4.0)
        if out["total_var"] > 0:
            out["reliability"] = float(1.0 - out["noise_var"] / out["total_var"])
            out["reliability_robust"] = float(1.0 - out["noise_var_robust"] / out["total_var"])
    return out


def _fit_rows(thickness_arr, distances, neighbor_indices, x, global_fit_params, cores):
    """Run the per-triangle dual-Gaussian fit over every row of the given tables."""
    results = run_chunks(fit_triangle_chunk, len(distances), init_worker,
                         (thickness_arr, distances, neighbor_indices, x,
                          False, None, False, global_fit_params),
                         cores=cores, min_chunk=50)
    return (np.array([r[0] for r in results], dtype=float),
            np.array([r[1] for r in results], dtype=float))


def _component_number(surface):
    """The number at the end of a surface name (`TS1_OMM2` or `TS1_OMM_2` -> "2"), for
    labels that number their components; "1" when there is none. Used only to name the
    per-surface fit plot and the `Component Number` column of component_list.csv."""
    import re
    match = re.search(r"(\d+)$", surface.split("_")[-1]) if "_" in surface else None
    return match.group(1) if match else "1"


def process_single_surface(filename, average_radius, output_dir, force_bilayer_prior=False,
                           noise_samples=0, noise_seed=0, cores=None):
    """
    Process a single thickness sampling file: compute per-triangle thickness,
    generate plots, and write the thickness back into the surface graph/.vtp/.csv
    in place.

    Parameters
    ----------
    filename : str
        Path to the thickness sampling CSV file
    average_radius : float
        Radius for local averaging in thickness calculations
    output_dir : str
        Directory for output files
    force_bilayer_prior : bool
        Fit the whole-surface average as a bilayer even when it shows a single
        merged peak, enabling recovery of merged triangles (flagged per triangle in
        ``forced_bilayer_prior``). Off by default.
    noise_samples : int
        If > 0, also run a split-half noise estimate on this many randomly chosen
        triangles (see :func:`split_half_noise`); the result is returned under
        ``component_info['noise']``. Costs ~2 extra fits per sampled triangle.
    noise_seed : int
        RNG seed for the half assignment and triangle sample.

    Returns
    -------
    tuple
        (component_info_dict, per_surface_thickness, areas, width, x, fig2, ax2)
    """
    # Lazy imports to avoid loading in worker processes
    from pycurv import TriangleGraph
    from graph_tool import load_graph
    from .graph_io import save_graph_outputs

    tsname = Path(filename).stem.split(".")[0]          # <tomogram>_<label>
    comp_num = _component_number(tsname)
    print(f"Processing {tsname}")

    # Load thickness csv file (header contains relative positions)
    thickness_set = pd.read_csv(filename, header=0)

    # Extract x positions from column headers
    x = np.array([float(col) for col in thickness_set.columns])
    graph_file = filename[:-13] + ".gt"
    csv_outfile = filename[:-13] + ".csv"
    # Thickness is written back into the original graph/surface in place
    # (no separate "_refined" copies).
    graph_file_final = graph_file

    tg = TriangleGraph()
    tg.graph = load_graph(graph_file)
    print(tg.graph.vp.points[0], tg.graph.vp.xyz[0])

    areas = tg.graph.vp.area.get_array()
    xyz_2d = tg.graph.vp.xyz.get_2d_array([0, 1, 2])
    xx, yy, zz = xyz_2d
    xyz = xyz_2d.T

    avg_x = np.average(xx, weights=areas)
    avg_y = np.average(yy, weights=areas)
    avg_z = np.average(zz, weights=areas)
    total_area = np.sum(areas)

    curvedness = tg.graph.vp.curvedness_VV.get_array()
    rad_curv = 1.0 / curvedness  # Vectorized
    rad_avg = np.average(rad_curv, weights=areas)
    rad_std = np.sqrt(np.cov(rad_curv, aweights=areas))

    surface_file = filename[:-13] + ".vtp"

    fig2, ax2 = plt.subplots()

    # Pre-convert DataFrame to NumPy for faster access
    thickness_arr = thickness_set.to_numpy()
    n_triangles = len(rad_curv)

    # Batch KDTree query - query all points at once (much faster than per-point)
    print(f"  Running batch KDTree query for {n_triangles} triangles...")
    distances, neighbor_indices = radius_neighbors(xyz, average_radius)

    # Per-triangle thickness calculation using multiprocessing
    print(f"  Fitting dual gaussians using multiprocessing...")

    # Whole-surface average bilayer (prior). When the surface clearly resolves a
    # bilayer, this lets the per-triangle recovery tier measure locally-merged
    # triangles too; each measurement carries a resolution score so the recovered
    # (lower-confidence, slightly thin) values stay distinguishable.
    global_fit, global_fit_params, prior_forced = _global_fit(
        thickness_arr, x, force=force_bilayer_prior)
    if global_fit_params is not None and prior_forced:
        print(f"  WARNING: global average did not resolve a bilayer; forcing a bilayer "
              f"prior (force_bilayer_prior: true, thickness "
              f"{abs(global_fit_params[2] - global_fit_params[0]):.2f} nm). Thicknesses "
              "recovered with it are lower-confidence and flagged in forced_bilayer_prior.")
    elif global_fit_params is not None:
        print(f"  Global average resolved a bilayer; recovery tier enabled "
              f"(thickness {abs(global_fit_params[2] - global_fit_params[0]):.2f} nm).")
    elif force_bilayer_prior:
        print("  Global average did not resolve a bilayer and a forced bilayer fit "
              "failed; per-triangle fits stay strict.")
    else:
        print("  Global average did not resolve a bilayer; per-triangle fits stay strict.\n"
              "  If many triangles come back NaN, the leaflets are likely merged at this "
              "pixel size. Sampling a less-binned tomogram is the best fix; "
              "thickness_measurements: force_bilayer_prior: true recovers more "
              "triangles at lower confidence.")

    results = run_chunks(fit_triangle_chunk, n_triangles, init_worker,
                         (thickness_arr, distances, neighbor_indices, x,
                          False, None, False, global_fit_params),
                         cores=cores, progress="  Fitting triangles")
    per_surface_thickness = [r[0] for r in results]
    per_triangle_offset = [r[1] for r in results]
    per_triangle_resolution = [r[2] for r in results]
    # 1 where the thickness exists only because of a forced (unresolved) global prior.
    per_triangle_forced = [float(r[3] and prior_forced) for r in results]

    noise = None
    if noise_samples and noise_samples > 0:
        rng = np.random.default_rng(noise_seed)
        rows = np.sort(rng.choice(n_triangles, size=min(int(noise_samples), n_triangles),
                                  replace=False))
        half_labels = rng.integers(0, 2, n_triangles)
        dist_a, idx_a, dist_b, idx_b = split_half_neighbors(
            distances, neighbor_indices, rows, half_labels)
        print(f"  Split-half noise estimate on {len(rows)} triangles...")
        thick_a, off_a = _fit_rows(thickness_arr, dist_a, idx_a, x, global_fit_params,
                                   cores)
        thick_b, off_b = _fit_rows(thickness_arr, dist_b, idx_b, x, global_fit_params,
                                   cores)
        full_t = np.asarray(per_surface_thickness, dtype=float)
        # Offsets are reported as 0 where the fit failed; mark those missing.
        off_a = np.where(np.isfinite(thick_a), off_a, np.nan)
        off_b = np.where(np.isfinite(thick_b), off_b, np.nan)
        full_o = np.where(np.isfinite(full_t), np.asarray(per_triangle_offset, float), np.nan)
        noise = {"thickness": split_half_noise(thick_a, thick_b, full_t, areas),
                 "offset": split_half_noise(off_a, off_b, full_o, areas)}
        for name, res in noise.items():
            print(f"    {name}: noise SD {np.sqrt(res['noise_var']):.3f} nm "
                  f"(robust {np.sqrt(res['noise_var_robust']):.3f}), field SD "
                  f"{np.sqrt(res['total_var']):.3f} nm, reliability "
                  f"{res['reliability']:.2f} ({res['n_both']}/{res['n_sampled']} paired)")

    # Plot a sample of profiles for visualization
    for i in range(0, n_triangles, 5000):
        dat = neighborhood_profile(thickness_arr, distances[i], neighbor_indices[i], x)
        if dat is not None:
            ax2.plot(x, dat)

    # Average thickness calculation
    avg = global_profile(thickness_arr, x)
    if avg is None:
        avg = np.zeros(len(x))

    ipk = x[np.argmax(avg)]
    # The surface-average fit IS the prior fit (one fit, one acceptance rule): the
    # shared-width model with a symmetric window, repackaged into the legacy
    # (h1, c1, w1, h2, c2, w2, o) layout for the plot/CSV (with w1 == w2 this equals
    # dual_gaussian exactly). Width is reported only for an accepted resolved bilayer.
    if global_fit is not None:
        h1, h2, w, center, half, o = global_fit.params
        p3 = np.array([h1, center - half, w, h2, center + half, w, o])
    else:
        p3 = np.array([0.0, ipk, 1.0, 0.0, ipk, 1.0, 0.0])
    width = (global_fit.thickness
             if global_fit is not None and global_fit.accepted
             and global_fit.tier == "resolved" else np.nan)

    # Update graph with thickness properties
    average_width_prop = tg.graph.new_vertex_property("float")
    average_width_prop.a = [width] * len(thickness_set)
    thick = tg.graph.new_vertex_property("float")
    thick.a = per_surface_thickness
    offset = tg.graph.new_vertex_property("float")
    offset.a = per_triangle_offset
    # Per-triangle reliability flag for `thickness`: 1 = two leaflets cleanly
    # resolved (high confidence); < MIN_LEAFLET_HEIGHT_RATIO (0.5) = thickness only
    # obtained by prior recovery (lower confidence, reads slightly thin).
    bilayer_resolution = tg.graph.new_vertex_property("float")
    bilayer_resolution.a = per_triangle_resolution
    # 1 = this triangle's thickness relies on a forced whole-surface bilayer prior
    # (force_bilayer_prior); 0 otherwise. Always written so the schema is stable.
    forced_bilayer_prior = tg.graph.new_vertex_property("float")
    forced_bilayer_prior.a = per_triangle_forced

    tg.graph.vp.average_width = average_width_prop
    tg.graph.vp.thickness = thick
    tg.graph.vp.offset = offset
    tg.graph.vp.bilayer_resolution = bilayer_resolution
    tg.graph.vp.forced_bilayer_prior = forced_bilayer_prior
    save_graph_outputs(tg, gt=graph_file_final, vtp=surface_file, csv=csv_outfile)

    del tg

    # Component info for CSV output
    component_info = {
        'tsname': tsname,
        'comp_num': comp_num,
        'avg_x': avg_x,
        'avg_y': avg_y,
        'avg_z': avg_z,
        'total_area': total_area,
        'rad_avg': rad_avg,
        'rad_std': rad_std,
        'width': width,
        'p3': p3,
        'avg': avg,
        'noise': noise,
    }

    return component_info, per_surface_thickness, areas/np.sum(areas), width, x, fig2, ax2


NOISE_CSV = "thickness_noise.csv"


def write_noise_table(rows, path):
    """Upsert per-surface split-half noise rows into `path` (keyed by `surface`)."""
    new = pd.DataFrame(rows)
    if os.path.isfile(path):
        old = pd.read_csv(path)
        old = old[~old["surface"].isin(new["surface"])]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return path


def write_width_summary(widths, components, output_dir):
    """Print and plot the surface-average bilayer width of every surface, per class,
    and write violin.svg / violin.csv. Surfaces whose average profile did not resolve
    a bilayer (NaN width) are counted but left out; a class with a single surface is
    shown as a point, since a violin needs at least two values."""
    # Print summary statistics: one surface-average width per surface. A surface whose
    # average profile did not resolve a bilayer has a NaN width and is left out.
    finite = {c: [w for w in widths[c] if np.isfinite(w)] for c in components}
    shown = [c for c in components if finite[c]]
    for component in shown:
        print(f"{component} - mean: {np.mean(finite[component]):.3f}, "
              f"stdev: {np.std(finite[component]):.3f} ({len(finite[component])} surfaces)")
    for component in components:
        unresolved = len(widths[component]) - len(finite[component])
        if unresolved:
            print(f"{component}: {unresolved} surface(s) without a resolved average bilayer")

    # Statistical test (only meaningful with at least 2 surfaces in each of two classes)
    tested = [c for c in shown if len(finite[c]) >= 2]
    if len(tested) >= 2:
        res = stats.ttest_ind(finite[tested[0]], finite[tested[1]])
        print(f"Student's T Test ({tested[0]} vs {tested[1]}) pval: {res.pvalue}, df: {res.df}")

    # Violin plot of the per-surface widths (points alone where a class has one surface)
    if shown:
        fig4, ax4 = plt.subplots()
        positions = list(range(1, len(shown) + 1))
        many = [(pos, finite[c]) for pos, c in zip(positions, shown) if len(finite[c]) >= 2]
        if many:
            ax4.violinplot([vals for _, vals in many], positions=[pos for pos, _ in many],
                           showmedians=True)
        for pos, c in zip(positions, shown):
            ax4.scatter([pos] * len(finite[c]), finite[c], color="k", s=12, zorder=3)
        ax4.set_xticks(positions)
        ax4.set_xticklabels(shown)
        ax4.set_ylabel("Surface-average thickness (nm)")
        fig4.savefig(os.path.join(output_dir, "violin.svg"))

        with open(os.path.join(output_dir, "violin.csv"), "w") as violin:
            for component in shown:
                vstring = ",".join([str(i) for i in finite[component]])
                violin.write(f"{component},{vstring}\n")


def run_measure_thickness(config, output_dir=None, noise_samples=0, noise_seed=0):
    """
    Main function to run thickness plotting and analysis.

    Parameters
    ----------
    config : dict
        Configuration dictionary loaded from config.yml
    output_dir : str or None
        Output directory for plots (defaults to work_dir)
    noise_samples, noise_seed :
        Split-half noise estimate settings (off when noise_samples == 0); the per-surface
        results are written to ``thickness_noise.csv`` in work_dir.
    """
    # Get settings from config
    work_dir = config.get("work_dir", config.get("seg_dir", "./"))
    if not work_dir.endswith("/"):
        work_dir += "/"

    if output_dir is None:
        output_dir = work_dir
    elif not output_dir.endswith("/"):
        output_dir += "/"

    # Get thickness settings
    thickness_config = config.get("thickness_measurements", {})
    # Omitted -> every membrane in segmentation_values (as for distances and
    # refinement); an explicit empty list measures none.
    components = thickness_config.get("components")
    if components is None:
        components = list((config.get("segmentation_values") or {}).keys())
    average_radius = thickness_config.get("average_radius", 12)
    force_bilayer_prior = bool(thickness_config.get("force_bilayer_prior", False))
    radius_hit = config.get("curvature_measurements", {}).get("radius_hit", 9)
    # Note: nsamples and scan_range are now read from CSV headers (set by sample_density.py)

    if not components:
        print("No components to measure: thickness_measurements.components is empty "
              "(delete it to measure every membrane in segmentation_values)")
        return

    print(f"Thickness plots settings:")
    print(f"  Work directory: {work_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"  Components: {components}")
    print(f"  Average radius: {average_radius}")
    print(f"  Force bilayer prior: {force_bilayer_prior}")
    print(f"  Radius hit: {radius_hit}")

    # Find files for each component
    filenames = {component: [] for component in components}
    for component in components:
        # `_` before the label, so OMM does not also pick up e.g. pOMM surfaces.
        basename = work_dir + f"*_{component}.AVV_rh{radius_hit}_sampling.csv"
        fileset = glob(basename)
        filenames[component].extend(fileset)
        print(f"  Found {len(fileset)} files for {component}")

    # x positions are now read from CSV headers in process_single_surface

    thickness_measurements = {component: [] for component in components}
    area_measurements = {component: [] for component in components}
    widths = {component: [] for component in components}
    noise_rows = []

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    component_list_file = os.path.join(output_dir, "component_list.csv")
    with open(component_list_file, "w") as compfile:
        compfile.write("TS,Component Type,Component Number,Centroid X,Centroid Y,Centroid Z,"
                       "Total Area,Radius of Curvature,Rad_Curv STD,Thickness,"
                       "Peak1 Position,Peak1 Sigma,Peak2 Position,Peak2 Sigma\n")

        for component in components:
            fig, ax = plt.subplots()
            print(f"\nProcessing component: {component}")

            for index, filename in enumerate(filenames[component]):
                info, per_surface_thickness, norm_areas, width, x, fig2, ax2 = \
                    process_single_surface(filename, average_radius, output_dir,
                                           force_bilayer_prior=force_bilayer_prior,
                                           noise_samples=noise_samples,
                                           noise_seed=noise_seed,
                                           cores=config.get("cores"))
                if info.get('noise'):
                    row = {"surface": info['tsname'], "component": component,
                           "average_radius": average_radius}
                    for qty, res in info['noise'].items():
                        row.update({f"{qty}_{k}": v for k, v in res.items()})
                    noise_rows.append(row)

                # A surface whose linescans all left the tomogram yields no thickness at
                # all; say so, naming the file, rather than letting it show up only as a
                # silently missing series in the summary plots.
                measured = int(np.count_nonzero(np.isfinite(np.asarray(per_surface_thickness,
                                                                       dtype=float))))
                if measured == 0:
                    print(f"  WARNING: no thickness could be measured for "
                          f"{os.path.basename(filename)}. If this is unexpected, check that "
                          "the surface lies inside its tomogram and that the right tomogram "
                          "is paired with it.")

                thickness_measurements[component].extend(per_surface_thickness)
                area_measurements[component].extend(norm_areas)
                widths[component].append(width)

                # Write component info
                p3 = info['p3']
                compfile.write(f"{info['tsname']},{component},{info['comp_num']},"
                               f"{info['avg_x']:.1f},{info['avg_y']:.1f},{info['avg_z']:.1f},"
                               f"{info['total_area']:.1f},{info['rad_avg']:.2f},{info['rad_std']:.2f},"
                               f"{width:.2f},{p3[1]:.2f},{p3[2]:.2f},{p3[4]:.2f},{p3[5]:.2f}\n")

                # Generate individual surface plot
                fig3, ax3 = plt.subplots()
                ax.plot(x, info['avg'], label=index)
                ax3.plot(x, info['avg'], label="data")
                ax3.plot(x, dual_gaussian(x, *p3), "-.", label="Dual Gaussian Fit")
                ax3.plot(x, monogaussian(x, *p3[0:3]) + p3[6], "--", label="Gaussian 1")
                ax3.plot(x, monogaussian(x, *p3[3:6]) + p3[6], "--", label="Gaussian 2")
                ax3.axvspan(p3[1], p3[4], facecolor='g', alpha=0.1, label="Dual Gauss Span")
                ax3.legend()
                ax3.set_xlabel("Distance (nm)")
                ax3.set_xlim(x[0], x[-1])
                ax3.set_ylabel("Density")
                ax3.set_title(f"{info['tsname']} - {component} {info['comp_num']}")

                fig2.savefig(os.path.join(output_dir, f"thickness_{component}.png"))
                fig3.savefig(os.path.join(output_dir,
                             f"thickness_average_{info['tsname']}_{component}_{info['comp_num']}_fit.svg"))
                plt.close(fig=fig2)
                plt.close(fig=fig3)

            # Save component summary plot
            ax.set_xlabel("Distance (nm)")
            if 'x' in dir():  # Use x from last processed file
                ax.set_xlim(x[0], x[-1])
            ax.set_ylabel("Density")
            ax.legend()
            ax.set_title(f"{component} - All Curves")
            fig.savefig(os.path.join(output_dir, f"{component}_Averages.png"))
            fig.clear()
            plt.close()

    write_width_summary(widths, components, output_dir)

    # Generate histogram
    thickness_data = [thickness_measurements[c] for c in components if thickness_measurements[c]]
    area_data = [area_measurements[c] for c in components if area_measurements[c]]
    labels_with_data = [c for c in components if thickness_measurements[c]]
    if thickness_data and area_data:
        histogram(data=thickness_data, areas=area_data,
                  labels=labels_with_data, title="Thickness Comparison", xlabel="Thickness (nm)")

    if noise_rows:
        path = write_noise_table(noise_rows, os.path.join(work_dir, NOISE_CSV))
        print(f"Split-half noise estimates written to {path}")

    print(f"\nOutput files written to {output_dir}")


@click.command()
@click.argument('configfile', type=click.Path(exists=True))
@click.option('--output', '-o', type=str, default=None,
              help='Output directory for plots (defaults to work_dir from config)')
@click.option('--average_radius', type=float, default=None,
              help='Radius for local averaging (overrides config)')
@click.option('--noise-estimate', 'noise_estimate', is_flag=True, default=False,
              help='Also estimate per-surface measurement noise of thickness/offset by '
                   'fitting each sampled triangle from two disjoint random halves of its '
                   'neighborhood (var(A-B)/4). Writes thickness_noise.csv to work_dir.')
@click.option('--noise-samples', type=int, default=5000, show_default=True,
              help='Triangles per surface used for --noise-estimate.')
@click.option('--noise-seed', type=int, default=0, show_default=True,
              help='RNG seed for --noise-estimate.')
@click.option('--force_bilayer_prior/--no_force_bilayer_prior', default=None,
              help='Fit the surface-average profile as a bilayer even when it shows a '
                   'single merged peak, recovering more (lower-confidence) triangles. '
                   'Overrides config.')
def measure_thickness_cli(configfile, output, average_radius, noise_estimate,
                          noise_samples, noise_seed, force_bilayer_prior):
    """
    Measure membrane thickness from density sampling data.

    Fits dual gaussians to density profiles to estimate membrane thickness
    for each triangle in the surface mesh. Writes the thickness properties back
    into the surface graph/.vtp/.csv in place, with summary statistics and plots.

    CONFIGFILE: Path to the config.yml file
    """
    config = load_config(configfile, require=("work_dir",))

    # Override config settings if specified on command line
    if average_radius is not None:
        if "thickness_measurements" not in config:
            config["thickness_measurements"] = {}
        config["thickness_measurements"]["average_radius"] = average_radius
    if force_bilayer_prior is not None:
        config.setdefault("thickness_measurements", {})["force_bilayer_prior"] = force_bilayer_prior

    run_measure_thickness(config, output_dir=output,
                          noise_samples=noise_samples if noise_estimate else 0,
                          noise_seed=noise_seed)


if __name__ == "__main__":
    measure_thickness_cli()
